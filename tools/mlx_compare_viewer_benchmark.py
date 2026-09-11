#!/usr/bin/env python3
"""Compare local viewer benchmark exports with a local private CT reference.

The output includes image-derived checksums and must remain outside Git.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from mlx_compare_segmentations import compare
from prepare_mlx_model import sha256, write_json


def compare_normalized(reference_root, native_directory):
    reference_root, native_directory = Path(reference_root), Path(native_directory)
    reference = json.loads((reference_root / "metadata.json").read_text())
    native = json.loads((native_directory / "normalized.json").read_text())
    if (native.get("schema") != "ts-private-viewer-prepared-input-v1" or
            native.get("file") != "normalized.f32" or native.get("dtype") != "float32" or
            native.get("byteOrder") != "little-endian" or native.get("layout") != "DHW-contiguous" or
            native.get("affineLayout") != "row-major-4x4"):
        raise ValueError("Unsupported normalized viewer metadata")
    shape = reference["preprocessedShapeDHW"]
    if len(shape) != 3 or any(value <= 0 for value in shape) or native.get("shapeDHW") != shape:
        raise ValueError("Normalized input shape mismatch")
    affine = np.asarray(reference["canonicalAffine"], dtype=np.float64).copy()
    affine[:3, :3] /= np.asarray(reference["canonicalSpacingXYZ"]) / 3.
    crop_xyz = np.asarray([axis[0] for axis in reference["cropBoundsDHW"]][::-1])
    affine[:3, 3] += affine[:3, :3] @ crop_xyz
    native_affine = np.asarray(native.get("affineRAS"), dtype=np.float64)
    if native_affine.size != 16 or not np.allclose(native_affine.reshape(4, 4), affine, atol=1e-5, rtol=0):
        raise ValueError("Normalized input affine mismatch")
    expected_path = reference_root / reference["normalizedFile"]
    actual_path = native_directory / "normalized.f32"
    count = int(np.prod(shape))
    if expected_path.stat().st_size != count * 4 or actual_path.stat().st_size != count * 4:
        raise ValueError("Normalized input byte count mismatch")
    if sha256(expected_path) != reference["normalizedSHA256"]:
        raise ValueError("Normalized reference checksum mismatch")
    expected = np.memmap(expected_path, mode="r", dtype="<f4", shape=(count,))
    actual = np.memmap(actual_path, mode="r", dtype="<f4", shape=(count,))
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError("Normalized inputs must be finite")
    differences = np.abs(actual - expected)
    changed = int(np.count_nonzero(actual.view("<u4") != expected.view("<u4")))
    return {"shapeDHW": shape, "voxelCount": count, "differentFloat32BitPatterns": changed,
            "maximumAbsoluteError": float(differences.max()), "meanAbsoluteError": float(differences.mean()),
            "nativeSHA256": sha256(actual_path), "referenceSHA256": sha256(expected_path),
            "geometryChecked": True, "absoluteTolerance": 0., "passed": changed == 0}


def compare_viewer(reference_root, native_directory, *, precision, surface_metrics=False):
    reference_root, native_directory = Path(reference_root), Path(native_directory)
    manifest = json.loads((reference_root / "full-volume-manifest.json").read_text())
    if len(manifest["cases"]) != 1:
        raise ValueError("The viewer comparison requires exactly one reference case")
    alias = manifest["cases"][0]["name"]
    if alias in ("", ".", "..") or Path(alias).name != alias:
        raise ValueError("Invalid reference case alias")
    normalized = compare_normalized(reference_root, native_directory)
    # The shared comparator addresses cases by alias. A temporary directory link
    # preserves the exported files and their metadata without copying image data.
    with tempfile.TemporaryDirectory(prefix="ts-viewer-comparison-") as directory:
        (Path(directory) / alias).symlink_to(native_directory.resolve(), target_is_directory=True)
        labels = compare(reference_root, directory, precision=precision, surface_metrics=surface_metrics)
    return {"format": "ts-mlx-viewer-comparison-v1", "private": True,
            "normalized": normalized, "labels": labels,
            "passed": normalized["passed"] and labels["passed"], "clinicalValidation": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--native-directory", type=Path, required=True)
    parser.add_argument("--precision", choices=["fp32", "fp16"], required=True)
    parser.add_argument("--surface-metrics", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare_viewer(args.reference_root, args.native_directory, precision=args.precision,
                            surface_metrics=args.surface_metrics)
    write_json(args.output, report)
    print(json.dumps({"passed": report["passed"], "normalizedPassed": report["normalized"]["passed"],
                      "labelsPassed": report["labels"]["passed"]}))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
