#!/usr/bin/env python3
"""Compare native label volumes with the local public nnU-Net references."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure

from prepare_mlx_model import sha256, write_json

WEIGHT_HASHES = {
    "fp32": "036b0def6204266e07d87dfb81a31633f98295313b5700436e3a1c909637f25e",
    "fp16": "f883c389fb26b8af06583e8fd40097ecbf0c71c4a046c98f8809005c973dc6e4",
}


def orthogonal_spacing_dhw(affine):
    basis = np.asarray(affine, dtype=np.float64)[:3, :3]
    spacing = np.linalg.norm(basis, axis=0)
    if not np.isfinite(basis).all() or np.any(spacing <= 0):
        raise ValueError("Invalid affine for physical surface distances")
    unit_axes = basis / spacing
    if not np.allclose(unit_axes.T @ unit_axes, np.eye(3), atol=1e-6, rtol=0):
        raise ValueError("Surface distances require an orthogonal voxel grid; sheared affines are unsupported")
    return spacing[::-1]


def surface_distances(expected, actual, label, shape_dhw, spacing_dhw):
    reference_count = int(np.count_nonzero(expected == label))
    native_count = int(np.count_nonzero(actual == label))
    if not reference_count or not native_count:
        return {"status": "missing_reference" if not reference_count else "missing_native",
                "asdMM": None, "hd95MM": None}
    locations = np.flatnonzero((expected == label) | (actual == label))
    coordinates = np.unravel_index(locations, shape_dhw)
    bounds = tuple(slice(max(0, int(axis.min()) - 1), min(size, int(axis.max()) + 2))
                   for axis, size in zip(coordinates, shape_dhw))
    del locations, coordinates
    reference_mask = expected.reshape(shape_dhw)[bounds] == label
    native_mask = actual.reshape(shape_dhw)[bounds] == label
    if np.array_equal(reference_mask, native_mask):
        return {"status": "identical", "asdMM": 0., "hd95MM": 0.}
    neighborhood = generate_binary_structure(3, 1)
    reference_surface = reference_mask & ~binary_erosion(reference_mask, structure=neighborhood, border_value=0)
    native_surface = native_mask & ~binary_erosion(native_mask, structure=neighborhood, border_value=0)
    distance_map = distance_transform_edt(~native_surface, sampling=spacing_dhw)
    reference_to_native = distance_map[reference_surface]
    del distance_map
    distance_map = distance_transform_edt(~reference_surface, sampling=spacing_dhw)
    native_to_reference = distance_map[native_surface]
    del distance_map
    distances = np.concatenate([reference_to_native, native_to_reference])
    return {"status": "measured", "asdMM": float(distances.mean()),
            "hd95MM": float(np.percentile(distances, 95)),
            "referenceSurfaceVoxels": int(reference_surface.sum()),
            "nativeSurfaceVoxels": int(native_surface.sum()),
            "cropShapeDHW": list(reference_mask.shape)}


def compare(reference_root, native_root, *, precision, surface_metrics=False):
    if precision not in WEIGHT_HASHES:
        raise ValueError("Expected fp32 or fp16")
    reference_root, native_root = Path(reference_root), Path(native_root)
    reference = json.loads((reference_root / "full-volume-manifest.json").read_text())
    results = []
    for case in reference["cases"]:
        reference_file = reference_root / case["labelsFile"]
        if sha256(reference_file) != case["labelsSHA256"]:
            raise ValueError(f"Changed reference: {case['name']}")
        expected = np.fromfile(reference_file, dtype=np.uint8)
        metadata = json.loads((native_root / case["name"] / "result.json").read_text())
        if metadata.get("networkPrecision") != precision or metadata.get("weightsSHA256") != WEIGHT_HASHES[precision]:
            raise ValueError(f"Missing or inconsistent precision/weight provenance: {case['name']}")
        if metadata.get("accumulation") not in ("referenceFloat16", "float32"):
            raise ValueError(f"Missing or unsupported accumulation precision: {case['name']}")
        candidate = native_root / case["name"] / "labels.nii.gz"
        if candidate.exists():
            image = nib.load(candidate)
            if list(image.shape) != case["originalShapeXYZ"] or not np.allclose(image.affine, case["originalAffine"], atol=1e-5, rtol=0):
                raise ValueError(f"Original-grid geometry mismatch: {case['name']}")
            values = np.asarray(image.dataobj)
            if not np.isfinite(values).all() or not np.equal(values, values.astype(np.uint8)).all():
                raise ValueError("Labels must be finite UInt8 integers")
            actual = np.ascontiguousarray(values.transpose(2, 1, 0), dtype=np.uint8).ravel()
            geometry_checked = True
        else:
            candidate = native_root / case["name"] / "labels.u8"
            actual = np.fromfile(candidate, dtype=np.uint8)
            geometry_checked = False
            cli_format = metadata.get("format") == "ts-mlx-volume-result-v1" and metadata.get("file") == candidate.name
            viewer_format = (metadata.get("schema") == "ts-private-viewer-labels-v1" and
                             metadata.get("labelDtype") == "uint8" and
                             metadata.get("payloadBytes") == actual.nbytes and
                             metadata.get("affineLayout") == "row-major-4x4")
            if not (cli_format or viewer_format) or metadata.get("layout") != "x-fastest":
                raise ValueError(f"Unsupported native raw label metadata: {case['name']}")
            if metadata.get("shapeXYZ") != case["originalShapeXYZ"] or not np.allclose(
                np.asarray(metadata.get("affineRAS")).reshape(4, 4), case["originalAffine"], atol=1e-5, rtol=0
            ):
                raise ValueError(f"Original-grid raw geometry mismatch: {case['name']}")
            geometry_checked = True
        if actual.size != expected.size or actual.max() > 117:
            raise ValueError(f"Invalid label size or IDs: {case['name']}")
        pairs = np.bincount(expected.astype(np.int32) * 118 + actual, minlength=118*118).reshape(118, 118)
        truth = pairs.sum(axis=1)
        predicted = pairs.sum(axis=0)
        foreground = [label for label in range(1, 118) if truth[label] + predicted[label]]
        dice = {str(label): float(2 * pairs[label, label] / (truth[label] + predicted[label])) for label in foreground}
        eligible = [label for label in foreground if truth[label] >= 100]
        vanished = [label for label in foreground if truth[label] > 0 and predicted[label] == 0]
        voxel_volume = float(abs(np.linalg.det(np.asarray(case["originalAffine"])[:3, :3])))
        volumes = {str(label): {"referenceMM3": float(truth[label] * voxel_volume),
                               "nativeMM3": float(predicted[label] * voxel_volume),
                               "differenceMM3": float((predicted[label] - truth[label]) * voxel_volume)}
                   for label in foreground}
        surfaces = None
        if surface_metrics:
            spacing = orthogonal_spacing_dhw(case["originalAffine"])
            shape = tuple(reversed(case["originalShapeXYZ"]))
            surfaces = {
                str(label): ({"status": "identical", "asdMM": 0., "hd95MM": 0.}
                             if pairs[label, label] == truth[label] == predicted[label]
                             else surface_distances(expected, actual, label, shape, spacing))
                for label in foreground
            }
        results.append({"case": case["name"], "nativeSHA256": sha256(candidate),
                        "labelAgreement": float(np.mean(actual == expected)),
                        "differentVoxels": int(np.count_nonzero(actual != expected)),
                        "voxelCount": int(expected.size), "foregroundMeanDice": float(np.mean(list(dice.values()))) if dice else 1.,
                        "foregroundMinimumDice": min(dice.values(), default=1.), "perLabelDice": dice,
                        "minimumDiceForReferenceAtLeast100Voxels": min((dice[str(label)] for label in eligible), default=1.),
                        "vanishedReferenceLabels": vanished,
                        "referenceVoxelCounts": {str(label): int(truth[label]) for label in foreground},
                        "nativeVoxelCounts": {str(label): int(predicted[label]) for label in foreground},
                        "voxelVolumeMM3": voxel_volume, "perLabelVolume": volumes,
                        "perLabelSurface": surfaces,
                        "nativeExecution": {key: metadata[key] for key in ("networkPrecision", "weightsSHA256", "accumulation")},
                        "originalGridGeometryChecked": geometry_checked,
                        "geometryNote": "Original shape and affine checked" if geometry_checked else "Raw UInt8 size checked; affine cannot be verified without result.json"})
    thresholds = {"labelAgreement": .999 if precision == "fp32" else .995,
                  "minimumForegroundDice": .995 if precision == "fp32" else .99,
                  "minimumReferenceVoxelsForDiceGate": 100, "allowVanishedReferenceStructures": False}
    for case in results:
        case["passed"] = (case["labelAgreement"] >= thresholds["labelAgreement"] and
                          case["minimumDiceForReferenceAtLeast100Voxels"] >= thresholds["minimumForegroundDice"] and
                          not case["vanishedReferenceLabels"] and case["originalGridGeometryChecked"])
    return {"format": "ts-mlx-label-comparison-v3", "reference": "official Dataset297 total/fast, CPU no TTA",
            "precision": precision, "thresholds": thresholds, "passed": all(case["passed"] for case in results),
            "surfaceMetricsComputed": surface_metrics,
            "surfaceMethod": "6-neighbor surface voxel centers; pooled bidirectional distances; ASD mean and HD95 percentile 95; orthogonal physical spacing; union bounding box plus 1-voxel padding" if surface_metrics else None,
            "cases": results, "clinicalValidation": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, default=Path(".mlx-models/full-volume-reference"))
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--precision", choices=("fp32", "fp16"), required=True,
                        help="Use the fixed acceptance thresholds from issues 15 and 10; overrides are not accepted")
    parser.add_argument("--surface-metrics", action="store_true", help="Compute physical ASD/HD95 within each label's bounded region")
    args = parser.parse_args()
    report = compare(args.reference_root, args.native_root, precision=args.precision, surface_metrics=args.surface_metrics)
    write_json(args.output, report)
    print(json.dumps({"passed": report["passed"], "cases": len(report["cases"])}))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
