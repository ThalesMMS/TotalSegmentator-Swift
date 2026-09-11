#!/usr/bin/env python3
"""Export public CT preprocessing references without copying image data to Git."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
from nnunetv2.preprocessing.normalization.default_normalization_schemes import CTNormalization

from prepare_mlx_model import RAW_BASE, MODEL_DIR, download, sha256, write_json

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(".mlx-models/source") / MODEL_DIR)
    parser.add_argument("--cache", type=Path, default=Path(".mlx-models/source"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = generate(args.source, args.cache, args.output)
    if args.report:
        write_json(args.report, report)
    print(json.dumps({"cases": len(report["cases"])}))


if __name__ == "__main__":
    main()
