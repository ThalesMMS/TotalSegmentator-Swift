#!/usr/bin/env python3
"""Generate a local-only Dataset297 reference from the largest CT series in a ZIP.

The output contains medical image data. Keep the entire output outside version
control. Identifying DICOM tags and original archive filenames are not exported.
Only single-frame CT with a uniform orthogonal voxel grid is accepted.
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import os
from pathlib import Path
import shutil
import time
import zipfile

os.environ["nnUNet_compile"] = "false"

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy.ndimage import zoom
import torch
from acvl_utils.cropping_and_padding.padding import pad_nd_image
from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.inference.sliding_window_prediction import compute_gaussian, compute_steps_for_sliding_window
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
from nnunetv2.preprocessing.normalization.default_normalization_schemes import CTNormalization
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

from mlx_generate_reference import build_reference
from prepare_mlx_model import MODEL_DIR, TRAINER, UPSTREAM_COMMIT, sha256, write_json


def numbers(reader, tag, count):
    values = np.asarray([float(value) for value in reader.GetMetaData(tag).strip().split("\\")])
    if values.shape != (count,) or not np.isfinite(values).all():
        raise ValueError("Invalid numeric DICOM geometry")
    return values


def extract_and_select(archive, directory):
    directory.mkdir()
    groups = {}
    series_counts = {}
    extracted = 0
    with zipfile.ZipFile(archive) as source:
        for entry in source.infolist():
            if entry.is_dir() or entry.filename.startswith("__MACOSX/") or Path(entry.filename).name.startswith("."):
                continue
            if entry.file_size > 32 * 1024 * 1024 or extracted >= 10000:
                raise ValueError("Archive exceeds the single-frame CT extraction bounds")
            # Numeric local names prevent patient identifiers in paths and avoid
            # trusting directory paths or symlink attributes from the archive.
            path = directory / f"{extracted:05}.dcm"
            with source.open(entry) as incoming, path.open("xb") as outgoing:
                shutil.copyfileobj(incoming, outgoing, 1024 * 1024)
            extracted += 1
            reader = sitk.ImageFileReader()
            reader.SetFileName(str(path))
            reader.SetImageIO("GDCMImageIO")
            reader.ReadImageInformation()
            if reader.HasMetaDataKey("0020|000e"):
                series_id = reader.GetMetaData("0020|000e").strip()
                series_counts[series_id] = series_counts.get(series_id, 0) + 1
            if not reader.HasMetaDataKey("0008|0060") or reader.GetMetaData("0008|0060").strip() != "CT":
                continue
            # Localizers and secondary captures carry no patient geometry; they are not part of a volume.
            if not (reader.HasMetaDataKey("0020|0037") and reader.HasMetaDataKey("0020|0032")):
                continue
            if reader.HasMetaDataKey("0028|0008") and int(reader.GetMetaData("0028|0008")) != 1:
                raise ValueError("Multiframe CT is not supported by this reference generator")
            series = reader.GetMetaData("0020|000e").strip()
            groups.setdefault(series, []).append({
                "path": path, "orientation": numbers(reader, "0020|0037", 6),
                "position": numbers(reader, "0020|0032", 3),
                "pixelSpacing": numbers(reader, "0028|0030", 2),
                "shapeXY": [int(reader.GetMetaData("0028|0011")), int(reader.GetMetaData("0028|0010"))],
                "slope": float(reader.GetMetaData("0028|1053")) if reader.HasMetaDataKey("0028|1053") else 1.,
                "intercept": float(reader.GetMetaData("0028|1052")) if reader.HasMetaDataKey("0028|1052") else 0.,
            })
    if not groups:
        raise ValueError("Archive contains no supported CT series")
    series = max(groups.values(), key=len)
    return series, {"archiveEntries": extracted, "seriesCount": len(series_counts),
                    "seriesFrameCounts": sorted(series_counts.values(), reverse=True), "ctSeriesCount": len(groups),
                    "ctSeriesFrameCounts": sorted(map(len, groups.values()), reverse=True)}


def validate_geometry(frames):
    if len(frames) < 2:
        raise ValueError("A CT volume requires at least two slices")
    first = frames[0]
    row, column = first["orientation"].reshape(2, 3)
    basis = np.column_stack([row, column, np.cross(row, column)])
    if not np.allclose(basis.T @ basis, np.eye(3), atol=1e-5, rtol=0):
        raise ValueError("DICOM orientation must have orthogonal unit axes")
    for frame in frames:
        if frame["shapeXY"] != first["shapeXY"] or not np.allclose(frame["orientation"], first["orientation"], atol=1e-6, rtol=0):
            raise ValueError("Inconsistent slice shape or orientation")
        if not np.allclose(frame["pixelSpacing"], first["pixelSpacing"], atol=1e-6, rtol=0) or np.any(frame["pixelSpacing"] <= 0):
            raise ValueError("Inconsistent or invalid pixel spacing")
        if not np.isfinite([frame["slope"], frame["intercept"]]).all() or frame["slope"] == 0:
            raise ValueError("Invalid rescale slope/intercept")
    frames.sort(key=lambda frame: float(frame["position"] @ basis[:, 2]))
    positions = np.stack([frame["position"] for frame in frames])
    steps = np.diff(positions @ basis[:, 2])
    spacing_z = float(np.median(steps))
    if spacing_z <= 0 or not np.allclose(steps, spacing_z, atol=1e-3, rtol=0):
        raise ValueError("Duplicate or nonuniform CT slice positions")
    expected_positions = positions[0] + np.arange(len(frames))[:, None] * spacing_z * basis[:, 2]
    if not np.allclose(positions, expected_positions, atol=1e-3, rtol=0):
        raise ValueError("CT has a sheared or nonuniform grid")
    spacing = [float(first["pixelSpacing"][1]), float(first["pixelSpacing"][0]), spacing_z]
    affine_lps = np.eye(4)
    affine_lps[:3, :3] = basis * spacing
    affine_lps[:3, 3] = positions[0]
    affine_ras = np.diag([-1., -1., 1., 1.]) @ affine_lps
    return frames, spacing, affine_ras


def prepare(archive, output, source, expected_shape=None):
    output.mkdir(parents=True, exist_ok=False)
    sitk.ProcessObject.GlobalWarningDisplayOff()
    frames, inventory = extract_and_select(archive, output / "source-dicom")
    frames, spacing, affine = validate_geometry(frames)
    shape = frames[0]["shapeXY"] + [len(frames)]
    if expected_shape is not None and shape != expected_shape:
        raise ValueError("Selected CT does not match the requested expected shape")
    reader = sitk.ImageSeriesReader()
    reader.SetImageIO("GDCMImageIO")
    reader.SetOutputPixelType(sitk.sitkFloat32)
    reader.SetFileNames([str(frame["path"]) for frame in frames])
    image = reader.Execute()
    if list(image.GetSize()) != shape or not np.allclose(image.GetSpacing(), spacing, atol=1e-5, rtol=0):
        raise ValueError("GDCM decoded geometry differs from the checked DICOM geometry")
    sitk_affine = np.eye(4)
    sitk_affine[:3, :3] = np.asarray(image.GetDirection()).reshape(3, 3) * image.GetSpacing()
    sitk_affine[:3, 3] = image.GetOrigin()
    if not np.allclose(np.diag([-1., -1., 1., 1.]) @ sitk_affine, affine, atol=1e-3, rtol=0):
        raise ValueError("GDCM decoded affine differs from the checked DICOM geometry")
    hu = sitk.GetArrayViewFromImage(image)
    if hu.dtype != np.float32 or not np.isfinite(hu).all():
        raise ValueError("Expected finite decoded Float32 CT intensities")
    # GDCM applies the DICOM rescale slope and intercept while decoding.
    # Check every slice through the independent 2D reader: intercepts can vary
    # within a series, so sampling only the first frame can miss an HU error.
    for index in range(len(frames)):
        single = sitk.ReadImage(str(frames[index]["path"]), sitk.sitkFloat32, "GDCMImageIO")
        if not np.array_equal(sitk.GetArrayViewFromImage(single).reshape(hu.shape[1:]), hu[index]):
            raise ValueError("Series HU values differ from independent single-slice decoding")
    hu.tofile(output / "source-hu.f32")
    original = nib.Nifti1Image(hu.transpose(2, 1, 0), affine)
    canonical = nib.as_closest_canonical(original)
    canonical_spacing = np.asarray(canonical.header.get_zooms())
    data = canonical.get_fdata()
    resampled = not np.array_equal(canonical_spacing, [3., 3., 3.])
    if resampled:
        data = zoom(data, canonical_spacing / 3., order=1, mode="nearest", grid_mode=False).astype(np.int32)
    data = np.ascontiguousarray(data.transpose(2, 1, 0)[None], dtype=np.float32)
    before_crop = list(data.shape[1:])
    data, segmentation, bounds = crop_to_nonzero(data)
    plans = json.loads((source / "plans.json").read_text())
    stats = plans["foreground_intensity_properties_per_channel"]["0"]
    normalizer = CTNormalization(use_mask_for_norm=False, intensityproperties=stats, target_dtype=np.float32)
    normalized = normalizer.run(data[0], segmentation[0])
    np.ascontiguousarray(normalized, dtype="<f4").tofile(output / "normalized.f32")
    metadata = {
        "format": "ts-mlx-private-dicom-reference-v1", "private": True,
        "sourceArchiveSHA256": sha256(archive), "decoder": "SimpleITK/GDCM",
        "simpleITKVersion": sitk.Version_VersionString(), **inventory,
        "originalShapeXYZ": shape, "originalSpacingXYZ": spacing, "originalAffine": affine.tolist(),
        "originalOrientation": list(nib.aff2axcodes(affine)), "canonicalShapeXYZ": list(canonical.shape),
        "canonicalAffine": canonical.affine.tolist(), "canonicalSpacingXYZ": list(map(float, canonical_spacing)),
        "huFile": "source-hu.f32", "huDType": "float32", "huLayout": "x-fastest",
        "huSHA256": sha256(output / "source-hu.f32"), "huMinimum": float(hu.min()), "huMaximum": float(hu.max()),
        "huIndependentSliceChecks": len(frames),
        "huIndependentSliceMaxAbsoluteError": 0.,
        "rescaleSlopes": sorted(set(frame["slope"] for frame in frames)),
        "rescaleIntercepts": sorted(set(frame["intercept"] for frame in frames)),
        "shapeBeforeCropDHW": before_crop, "cropBoundsDHW": [list(map(int, axis)) for axis in bounds],
        "preprocessedShapeDHW": list(normalized.shape), "preprocessedShapeXYZ": list(reversed(normalized.shape)),
        "normalizedFile": "normalized.f32", "normalizedDType": "float32", "normalizedLayout": "x-fastest",
        "normalizedSHA256": sha256(output / "normalized.f32"),
        "outerInputDType": "float64", "outerOutputCast": "int32" if resampled else "none", "outerOrder": 1,
        "outerGridMode": False, "innerResampling": "identity at 3 mm", "normalization": stats,
        "upstreamCommit": UPSTREAM_COMMIT, "geometryValidated": True, "clinicalValidation": False,
    }
    write_json(output / "metadata.json", metadata)
    print(json.dumps({"stage": "preprocessed", "shapeXYZ": shape,
                      "preprocessedShapeDHW": list(normalized.shape), **inventory}), flush=True)
    return metadata


def infer(source, output, metadata, threads, alias):
    network, plans = build_reference(source)
    dataset = json.loads((source / "dataset.json").read_text())
    manager = PlansManager(plans)
    configuration = manager.get_configuration("3d_fullres")
    predictor = nnUNetPredictor(tile_step_size=.5, use_gaussian=True, use_mirroring=False,
                               perform_everything_on_device=False, device=torch.device("cpu"),
                               verbose=False, allow_tqdm=False)
    predictor.manual_initialization(network, manager, configuration, None, dataset, TRAINER, None)
    path = output / metadata["normalizedFile"]
    if sha256(path) != metadata["normalizedSHA256"]:
        raise ValueError("Normalized data hash changed")
    data = torch.from_numpy(np.fromfile(path, dtype="<f4").reshape(metadata["preprocessedShapeDHW"])[None])
    patch = configuration.patch_size
    padded, undo_padding = pad_nd_image(data, patch, "constant", {"value": 0}, True, None)
    padding = [[int(part.start or 0), int(padded.shape[axis+1] - part.stop)]
               for axis, part in enumerate(undo_padding[1:])]
    starts = compute_steps_for_sliding_window(tuple(padded.shape[1:]), tuple(patch), .5)
    origins = [[int(coordinate) for coordinate in origin] for origin in itertools.product(*starts)]
    del padded
    print(json.dumps({"stage": "inference", "patches": len(origins), "threads": threads}), flush=True)
    started = time.monotonic()
    logits = predictor.predict_sliding_window_return_logits(data)
    seconds = time.monotonic() - started
    if logits.dtype != torch.float16 or not torch.isfinite(logits).all():
        raise ValueError("Expected finite official Float16 accumulation")
    properties = {"spacing": [3., 3., 3.], "shape_before_cropping": metadata["shapeBeforeCropDHW"],
                  "shape_after_cropping_and_before_resampling": metadata["preprocessedShapeDHW"],
                  "bbox_used_for_cropping": metadata["cropBoundsDHW"]}
    model_labels = convert_predicted_logits_to_segmentation_with_correct_shape(
        logits, manager, configuration, manager.get_label_manager(dataset), properties,
        return_probabilities=False, num_threads_torch=threads)
    del logits
    np.ascontiguousarray(model_labels).tofile(output / "model-labels.u8")
    canonical_labels = model_labels.transpose(2, 1, 0)
    if list(canonical_labels.shape) != metadata["canonicalShapeXYZ"]:
        canonical_labels = zoom(canonical_labels.astype(np.float64),
                                np.asarray(metadata["canonicalShapeXYZ"]) / canonical_labels.shape,
                                order=0, mode="nearest", grid_mode=False).astype(np.uint8)
    orientation = nib.orientations.ornt_transform(
        nib.orientations.axcodes2ornt(("R", "A", "S")),
        nib.orientations.io_orientation(np.asarray(metadata["originalAffine"])))
    restored = nib.orientations.apply_orientation(canonical_labels, orientation).astype(np.uint8)
    if list(restored.shape) != metadata["originalShapeXYZ"]:
        raise ValueError("Restored labels do not match the source CT shape")
    np.ascontiguousarray(restored.transpose(2, 1, 0)).tofile(output / "labels.u8")
    gaussian = compute_gaussian(tuple(patch), sigma_scale=1/8, value_scaling_factor=10,
                                dtype=torch.float16, device=torch.device("cpu")).numpy()
    gaussian.tofile(output / "gaussian.f16")
    ids, counts = np.unique(restored, return_counts=True)
    case = {"name": alias, "sourceSHA256": metadata["sourceArchiveSHA256"],
            "originalShapeXYZ": metadata["originalShapeXYZ"], "originalAffine": metadata["originalAffine"],
            "modelShapeDHW": list(model_labels.shape), "paddingDHW": padding, "patchSizeDHW": patch,
            "originsDHW": origins, "patchCount": len(origins), "seconds": seconds,
            "dtype": "uint8", "rawLayout": "x-fastest", "labelsFile": "labels.u8",
            "labelsSHA256": sha256(output / "labels.u8"), "modelLabelsSHA256": sha256(output / "model-labels.u8"),
            "labelVoxelCounts": {str(int(label)): int(count) for label, count in zip(ids, counts)}}
    report = {"format": "ts-mlx-full-volume-reference-v1", "private": True, "task": "total", "profile": "fast",
              "datasetID": 297, "fold": 0, "tta": False, "networkDType": "float32", "accumulatorDType": "float16",
              "backend": "PyTorch CPU / nnunetv2 2.6.2", "threads": threads, "upstreamCommit": UPSTREAM_COMMIT,
              "checkpointSHA256": sha256(source / "fold_0/checkpoint_final.pth"),
              "plansSHA256": sha256(source / "plans.json"), "datasetSHA256": sha256(source / "dataset.json"),
              "gaussian": {"file": "gaussian.f16", "sha256": sha256(output / "gaussian.f16"),
                           "shapeDHW": patch, "dtype": "float16", "sigmaScale": .125, "valueScalingFactor": 10},
              "cases": [case], "clinicalValidation": False}
    write_json(output / "full-volume-manifest.json", report)
    print(json.dumps({"stage": "complete", "seconds": seconds, "patches": len(origins), "labels": len(ids)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dicom-zip", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=Path(".mlx-models/source") / MODEL_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-shape", type=int, nargs=3)
    parser.add_argument("--alias", default="private-ct")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--preprocess-only", action="store_true")
    parser.add_argument("--resume-inference", action="store_true")
    args = parser.parse_args()
    if args.threads < 1 or args.threads > 8 or not args.alias.replace("-", "").replace("_", "").isalnum():
        parser.error("Use 1–8 threads and a nonidentifying alphanumeric alias")
    torch.set_num_threads(args.threads)
    if args.resume_inference:
        metadata = json.loads((args.output / "metadata.json").read_text())
        if metadata["sourceArchiveSHA256"] != sha256(args.dicom_zip) or (args.output / "full-volume-manifest.json").exists():
            raise ValueError("Resume requires the same source and no completed inference")
    else:
        metadata = prepare(args.dicom_zip, args.output, args.source, args.expected_shape)
    gc.collect()
    if not args.preprocess_only:
        infer(args.source, args.output, metadata, args.threads, args.alias)


if __name__ == "__main__":
    main()
