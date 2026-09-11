#!/usr/bin/env python3
"""Run pinned nnU-Net sliding-window inference on the three public CT references."""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import os
from pathlib import Path
import time

os.environ["nnUNet_compile"] = "false"

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom
import torch
from acvl_utils.cropping_and_padding.padding import pad_nd_image
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.inference.sliding_window_prediction import compute_gaussian, compute_steps_for_sliding_window
from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

from mlx_generate_reference import build_reference
from mlx_preprocessing_reference import CASES
from prepare_mlx_model import MODEL_DIR, TRAINER, sha256, write_json


def generate(source, cache, preprocessed, output, *, threads, save_logits=False):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.mkdir(parents=True)
    network, plans = build_reference(source)
    dataset = json.loads((Path(source) / "dataset.json").read_text())
    manager = PlansManager(plans)
    configuration = manager.get_configuration("3d_fullres")
    predictor = nnUNetPredictor(tile_step_size=.5, use_gaussian=True, use_mirroring=False,
                               perform_everything_on_device=False, device=torch.device("cpu"),
                               verbose=False, allow_tqdm=False)
    predictor.manual_initialization(network, manager, configuration, None, dataset, TRAINER, None)
    preparation = json.loads((Path(preprocessed) / "preprocessing-manifest.json").read_text())
    patch = configuration.patch_size
    gaussian = compute_gaussian(tuple(patch), sigma_scale=1/8, value_scaling_factor=10,
                                dtype=torch.float16, device=torch.device("cpu")).numpy()
    gaussian.tofile(output / "gaussian.f16")
    results = []
    for case in preparation["cases"]:
        name = case["name"]
        original = nib.load(Path(cache) / CASES[name][1])
        canonical = nib.as_closest_canonical(original)
        values_file = Path(preprocessed) / case["file"]
        if sha256(values_file) != case["preprocessedSHA256"]:
            raise ValueError(f"Changed preprocessing reference: {name}")
        values = np.fromfile(values_file, dtype="<f4").reshape(case["preprocessedShapeDHW"])[None]
        data = torch.from_numpy(values)
        padded, undo_padding = pad_nd_image(data, patch, "constant", {"value": 0}, True, None)
        padding = [[int(part.start or 0), int(padded.shape[axis+1] - part.stop)]
                   for axis, part in enumerate(undo_padding[1:])]
        starts = compute_steps_for_sliding_window(tuple(padded.shape[1:]), tuple(patch), .5)
        origins = [[int(coordinate) for coordinate in origin] for origin in itertools.product(*starts)]
        del padded
        started = time.monotonic()
        logits = predictor.predict_sliding_window_return_logits(data)
        seconds = time.monotonic() - started
        if logits.dtype != torch.float16 or not torch.isfinite(logits).all():
            raise ValueError("Expected finite official FP16 accumulation")
        properties = {"spacing": [3., 3., 3.], "shape_before_cropping": case["shapeBeforeCropDHW"],
                      "shape_after_cropping_and_before_resampling": case["preprocessedShapeDHW"],
                      "bbox_used_for_cropping": case["cropBoundsDHW"]}
        case_output = output / name
        case_output.mkdir()
        if save_logits:
            np.ascontiguousarray(logits.numpy().transpose(1, 2, 3, 0)).tofile(case_output / "logits.f16")
        model_labels = convert_predicted_logits_to_segmentation_with_correct_shape(
            logits, manager, configuration, manager.get_label_manager(dataset), properties,
            return_probabilities=False, num_threads_torch=threads)
        del logits
        # Inner labels are DHW in the canonical 3 mm grid. TotalSegmentator
        # restores its outer grid with nearest interpolation, then orientation.
        canonical_labels = model_labels.transpose(2, 1, 0)
        if list(canonical_labels.shape) != list(canonical.shape):
            canonical_labels = zoom(canonical_labels.astype(np.float64),
                                    np.array(canonical.shape) / np.array(canonical_labels.shape),
                                    order=0, mode="nearest", grid_mode=False).astype(np.uint8)
        orientation = nib.orientations.ornt_transform(
            nib.orientations.axcodes2ornt(("R", "A", "S")), nib.orientations.io_orientation(original.affine))
        restored = nib.orientations.apply_orientation(canonical_labels, orientation).astype(np.uint8)
        if restored.shape != original.shape:
            raise ValueError("Restored label grid does not match the original CT")
        nifti_file = case_output / "labels.nii.gz"
        nib.save(nib.Nifti1Image(restored, original.affine), nifti_file)
        raw_file = case_output / "labels.u8"
        np.ascontiguousarray(restored.transpose(2, 1, 0)).tofile(raw_file)
        np.ascontiguousarray(model_labels).tofile(case_output / "model-labels.u8")
        ids, counts = np.unique(restored, return_counts=True)
        results.append({"name": name, "sourceURL": case["url"], "sourceSHA256": case["sourceSHA256"],
                        "originalShapeXYZ": list(original.shape), "originalAffine": original.affine.tolist(),
                        "modelShapeDHW": list(model_labels.shape), "paddingDHW": padding,
                        "patchSizeDHW": patch, "originsDHW": origins, "patchCount": len(origins),
                        "seconds": seconds, "dtype": "uint8", "rawLayout": "original voxel axes reversed to DHW",
                        "labelsFile": str(raw_file.relative_to(output)), "labelsSHA256": sha256(raw_file),
                        "labelsNiftiFile": str(nifti_file.relative_to(output)), "labelsNiftiSHA256": sha256(nifti_file),
                        "labelVoxelCounts": {str(int(label)): int(count) for label, count in zip(ids, counts)}})
        print(json.dumps({"case": name, "seconds": seconds, "labels": len(ids), "patches": len(origins)}), flush=True)
        del values, data, model_labels, canonical_labels, restored
        gc.collect()
    report = {"format": "ts-mlx-full-volume-reference-v1", "task": "total", "profile": "fast", "datasetID": 297,
              "fold": 0, "tta": False, "networkDType": "float32", "accumulatorDType": "float16",
              "backend": "PyTorch CPU / nnunetv2 2.6.2", "threads": threads,
              "gaussian": {"file": "gaussian.f16", "dtype": "float16", "shapeDHW": patch,
                           "sigmaScale": .125, "maximum": float(gaussian.max()),
                           "minimumNonzero": float(gaussian[gaussian != 0].min()),
                           "sha256": sha256(output / "gaussian.f16")},
              "cases": results, "clinicalValidation": False,
              "scope": "Three distinct public upstream files. Patient independence has not been established."}
    write_json(output / "full-volume-manifest.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(".mlx-models/source") / MODEL_DIR)
    parser.add_argument("--cache", type=Path, default=Path(".mlx-models/source"))
    parser.add_argument("--preprocessed", type=Path, default=Path(".mlx-models/preprocessing-reference"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--save-logits", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    report = generate(args.source, args.cache, args.preprocessed, args.output,
                      threads=args.threads, save_logits=args.save_logits)
    if args.report:
        write_json(args.report, report)


if __name__ == "__main__":
    main()
