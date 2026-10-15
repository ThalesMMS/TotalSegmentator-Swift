#!/usr/bin/env python3
"""Export public preprocessing references without copying image data to Git.

The default run writes the Dataset297 references. `--plan-cases` runs nnU-Net's own
DefaultPreprocessor and logits export for the plan types of Isis issue #2756: anisotropic
outer spacing, `resample: null` with the plan's inner resampling, ZScore on MR (with and
without the nonzero mask) and a plan transpose.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import tempfile

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom
import torch
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
from nnunetv2.preprocessing.normalization.default_normalization_schemes import CTNormalization
from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

from nnunet_plan import resolve_configuration, translate_plan
from prepare_mlx_model import RAW_BASE, MODEL_DIR, download, sha256, verify_file, write_json

CASES = {
    "example_ct": ("tests/reference_files/example_ct.nii.gz", "example_ct.nii.gz",
                   "dbd3ae6d614d1d7ef3a46925c30c70038ed52da6b37fdd6afdc7b9b71387e3e1"),
    "aorta": ("tests/reference_files/aorta_report/example_ct.nii.gz", "aorta-example_ct.nii.gz",
              "372d98723e3283a8d4a0ae2f0ef1e581c0ad17b673b30b2e8d3e215180cc2a12"),
    "pulmonary": ("tests/reference_files/pulmonary_report/models/ct_cropped.nii.gz", "pulmonary-ct_cropped.nii.gz",
                  "4da078fe43c9aa4d358903ac95105cea4fbe93b029474e4701bdde4db72126eb"),
}


def generate(source, cache, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.mkdir(parents=True)
    plans = json.loads((Path(source) / "plans.json").read_text())
    stats = plans["foreground_intensity_properties_per_channel"]["0"]
    reports = []
    for name, (relative, filename, expected) in CASES.items():
        path = Path(cache) / filename
        download(f"{RAW_BASE}/{relative}", path, expected)
        original = nib.load(path)
        image = nib.as_closest_canonical(original)
        data = image.get_fdata()  # audited TotalSegmentator outer resampling uses Float64
        spacing = np.array(image.header.get_zooms())
        resampled = not np.array_equal(spacing, [3., 3., 3.])
        if resampled:
            data = zoom(data, spacing / 3., order=1, mode="nearest", grid_mode=False).astype(np.int32)
        # NibabelIOWithReorient presents channels + reversed spatial axes.
        data = np.ascontiguousarray(data.transpose(2, 1, 0)[None], dtype=np.float32)
        before = list(data.shape[1:])
        data, segmentation, bounds = crop_to_nonzero(data)
        normalizer = CTNormalization(use_mask_for_norm=False, intensityproperties=stats, target_dtype=np.float32)
        normalized = normalizer.run(data[0], segmentation[0])
        # Inner plans resampling is an identity: both current and target spacing are 3 mm.
        data_file = output / f"{name}-preprocessed.f32"
        np.ascontiguousarray(normalized, dtype="<f4").tofile(data_file)
        reports.append({
            "name": name, "url": f"{RAW_BASE}/{relative}", "sourceSHA256": sha256(path),
            "sourceShapeXYZ": list(original.shape), "sourceSpacingXYZ": list(map(float, original.header.get_zooms())),
            "sourceOrientation": list(nib.aff2axcodes(original.affine)),
            "canonicalShapeXYZ": list(image.shape), "shapeBeforeCropDHW": before,
            "cropBoundsDHW": [list(map(int, axis)) for axis in bounds],
            "preprocessedShapeDHW": list(normalized.shape), "resampled": resampled,
            "outerInputDType": "float64", "outerOutputCast": "int32" if resampled else "none",
            "preprocessedDType": "float32", "layout": "DHW", "file": data_file.name,
            "preprocessedSHA256": sha256(data_file), "bytes": data_file.stat().st_size,
            "minimum": float(normalized.min()), "maximum": float(normalized.max()),
        })
    report = {"format": "ts-mlx-preprocessing-reference-v1", "cases": reports,
              "nnunetVersion": "2.6.2", "innerResampling": "identity at 3 mm",
              "scope": "Three distinct upstream files; independent patient identities have not been established.",
              "license": "Upstream repository Apache-2.0; data remains local pending redistribution review."}
    write_json(output / "preprocessing-manifest.json", report)
    return report


# Upstream test volumes at the pinned local checkout of TotalSegmentator.
UPSTREAM_FILES = {
    "example_ct": ("tests/reference_files/example_ct.nii.gz",
                   "dbd3ae6d614d1d7ef3a46925c30c70038ed52da6b37fdd6afdc7b9b71387e3e1"),
    "example_ct_sm": ("tests/reference_files/example_ct_sm.nii.gz", None),
    "example_mr_sm": ("tests/reference_files/example_mr_sm.nii.gz", None),
    "aorta": ("tests/reference_files/aorta_report/example_ct.nii.gz",
              "372d98723e3283a8d4a0ae2f0ef1e581c0ad17b673b30b2e8d3e215180cc2a12"),
    "pulmonary": ("tests/reference_files/pulmonary_report/models/ct_cropped.nii.gz",
                  "4da078fe43c9aa4d358903ac95105cea4fbe93b029474e4701bdde4db72126eb"),
}


def zscore(use_mask, resample):
    def edit(plans, configuration):
        configuration["normalization_schemes"] = ["ZScoreNormalization"]
        configuration["use_mask_for_norm"] = [use_mask]
        return resample
    return edit


def transposed(forward, spacing):
    def edit(plans, configuration):
        plans["transpose_forward"] = forward
        plans["transpose_backward"] = [forward.index(axis) for axis in range(3)]
        configuration["spacing"] = spacing
        return None
    return edit


# name: (bundle, source, source zooms override, plan edit returning the outer spacing, whether to restore
# synthetic logits). Only the network's number of outputs matters for the logits, so the MR cases edit the
# small 315 plan.
PLAN_CASES = {
    "anisotropic-775": ("775-float32", "aorta", None, None, False),
    "anisotropic-552": ("552-float32", "pulmonary", None, None, False),
    "null-315": ("315-float32", "example_ct", None, None, True),
    "null-315-thick-slices": ("315-float32", "example_ct_sm", (0.8, 0.8, 3.0), None, True),
    "mr-zscore": ("315-float32", "example_mr_sm", None, zscore(False, [1.5, 1.5, 1.5]), False),
    "mr-zscore-mask-null": ("315-float32", "example_mr_sm", None, zscore(True, None), True),
    # Network axes are canonical W, D, H; the plan spacing is listed in that order.
    "transpose-null": ("315-float32", "example_ct_sm", None, transposed([2, 0, 1], [1.5, 3.0, 2.0]), True),
}


def outer_resampling(image, spacing):
    """TotalSegmentator's change_spacing(order=1, dtype=int32) of a canonical image."""
    zooms = np.array(image.header.get_zooms())
    target = np.array(spacing)
    if np.array_equal(zooms, target):
        return image
    factors = zooms / target
    affine = np.copy(image.affine)
    for axis in range(3):
        affine[:3, axis] /= factors[axis]
    data = zoom(image.get_fdata(), factors, order=1, mode="nearest").astype(np.int32)
    return nib.Nifti1Image(data, affine)


def undo_canonical(canonical, original):
    orientation = nib.orientations.io_orientation(original.affine)
    transform = nib.orientations.ornt_transform(nib.orientations.axcodes2ornt("RAS"), orientation)
    return canonical.as_reoriented(transform)


def synthetic_logits(shape, channels, seed):
    """Smooth competing fields, Float16 as nnU-Net's ensemble keeps them."""
    rng = np.random.default_rng(seed)
    grids = np.meshgrid(*[np.linspace(0, 1, size) for size in shape], indexing="ij")
    logits = np.stack([4 * np.sin(2 * np.pi * sum(rng.uniform(.5, 2.5) * grid for grid in grids) + rng.uniform(0, 6))
                       for _ in range(channels)])
    return logits.astype(np.float16)


def generate_plan_cases(bundles, upstream, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.mkdir(parents=True)
    reports = []
    for index, (name, (bundle, source, zooms, edit, restores)) in enumerate(PLAN_CASES.items()):
        relative, expected = UPSTREAM_FILES[source]
        path = Path(upstream) / relative
        measured = sha256(path)
        if expected is not None:
            verify_file(path, expected)
        original = nib.load(path)
        if zooms is not None:
            # Same samples with thick slices: a public stand-in for an anisotropic acquisition.
            affine = np.diag([*[np.sign(original.affine[axis, axis]) * zooms[axis] for axis in range(3)], 1.])
            affine[:3, 3] = original.affine[:3, 3]
            original = nib.Nifti1Image(np.asanyarray(original.dataobj), affine)
            path = output / f"{name}-source.nii.gz"
            nib.save(original, path)
        manifest = json.loads((Path(bundles) / bundle / "mlx-manifest.json").read_text())
        plans = json.loads((Path(bundles) / bundle / "plans.json").read_text())
        dataset_json = json.loads((Path(bundles) / bundle / "dataset.json").read_text())
        outer = manifest["outerResampling"]["spacing"] if manifest["outerResampling"] else None
        configuration_name = manifest["configuration"]
        if edit is not None:
            plans = copy.deepcopy(plans)
            configuration = plans["configurations"][configuration_name]
            configuration.pop("inherits_from", None)
            configuration.update({key: value for key, value in resolve_configuration(plans, configuration_name).items()
                                  if key not in configuration})
            outer = edit(plans, configuration)
        preprocessing = translate_plan(plans, resolve_configuration(plans, configuration_name), dataset_json,
                                       step_fraction=manifest["preprocessing"]["step_fraction"])

        image = nib.as_closest_canonical(original)
        if outer is not None:
            image = outer_resampling(image, outer)
        with tempfile.TemporaryDirectory() as directory:
            written = Path(directory) / "case_0000.nii.gz"
            nib.save(image, written)
            data, properties = NibabelIOWithReorient().read_images([str(written)])
        plans_manager = PlansManager(plans)
        configuration_manager = plans_manager.get_configuration(configuration_name)
        data, _, properties = DefaultPreprocessor(verbose=False).run_case_npy(
            data, None, properties, plans_manager, configuration_manager, dataset_json)
        data_file = output / f"{name}-preprocessed.f32"
        np.ascontiguousarray(data[0], dtype="<f4").tofile(data_file)
        report = {
            "name": name, "bundle": bundle, "source": source,
            # A derived source lies next to the references; the others in the upstream checkout.
            "sourceFile": path.name if zooms is not None else relative, "sourceSHA256": sha256(path),
            "upstreamSHA256": measured, "sourceZoomsOverride": zooms, "outerSpacingXYZ": outer,
            "plan": preprocessing, "spacingDHW": [float(value) for value in properties["spacing"]],
            "shapeBeforeCropDHW": list(properties["shape_before_cropping"]),
            "cropBoundsDHW": [list(map(int, axis)) for axis in properties["bbox_used_for_cropping"]],
            "shapeAfterCropDHW": list(properties["shape_after_cropping_and_before_resampling"]),
            "preprocessedShapeDHW": list(data.shape[1:]), "file": data_file.name,
            "preprocessedSHA256": sha256(data_file)}
        if restores:
            label_manager = plans_manager.get_label_manager(dataset_json)
            channels = label_manager.num_segmentation_heads
            logits = synthetic_logits(data.shape[1:], channels, seed=index)
            # Channels last in the network's axis order, as the MLX session returns scores.
            logits_file = output / f"{name}-logits.f32"
            np.ascontiguousarray(logits.transpose(1, 2, 3, 0), dtype="<f4").tofile(logits_file)
            segmentation = convert_predicted_logits_to_segmentation_with_correct_shape(
                torch.from_numpy(logits), plans_manager, configuration_manager, label_manager, properties)
            # Back to the original grid, X fastest, as TotalSegmentator writes it.
            restored = undo_canonical(nib.Nifti1Image(segmentation.transpose(2, 1, 0).astype(np.uint8),
                                                      image.affine), original)
            labels_file = output / f"{name}-labels.u8"
            np.asarray(restored.dataobj, dtype=np.uint8).ravel(order="F").tofile(labels_file)
            report.update(channels=channels, logitsFile=logits_file.name, labelsFile=labels_file.name,
                          logitsSHA256=sha256(logits_file), labelsSHA256=sha256(labels_file),
                          labelsShapeXYZ=list(original.shape))
        reports.append(report)
    report = {"format": "ts-mlx-plan-preprocessing-reference-v1", "cases": reports,
              "nnunetVersion": "2.6.2", "numpyVersion": np.__version__,
              "reference": "nnU-Net DefaultPreprocessor.run_case_npy and "
                           "convert_predicted_logits_to_segmentation_with_correct_shape",
              "scope": "Public upstream test volumes; synthetic plans and logits where marked.",
              "license": "Upstream repository Apache-2.0; data remains local pending redistribution review."}
    write_json(output / "plan-cases.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=Path(".mlx-models/source") / MODEL_DIR)
    parser.add_argument("--cache", type=Path, default=Path(".mlx-models/source"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--plan-cases", action="store_true", help="Write the #2756 plan-type references")
    parser.add_argument("--bundles", type=Path, default=Path(".mlx-models/v2"))
    parser.add_argument("--upstream", type=Path, default=Path("../../TotalSegmentator"))
    args = parser.parse_args()
    if args.plan_cases:
        report = generate_plan_cases(args.bundles, args.upstream, args.output)
    else:
        report = generate(args.source, args.cache, args.output)
    if args.report:
        write_json(args.report, report)
    print(json.dumps({"cases": len(report["cases"])}))


if __name__ == "__main__":
    main()
