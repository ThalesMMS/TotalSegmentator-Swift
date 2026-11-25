#!/usr/bin/env python3
"""Compare a label map exported by the IsiX app on a device with a PyTorch reference of the same series.

The device map comes from ``ISIS_NATIVE_SEGMENTATION_EXPORT_LABELS=1`` (raw labels, x fastest, next to its
run report); the reference from ``mlx_private_dicom_reference.py`` (``labels.u8``, x fastest, slices along
the series normal). Prints agreement, Dice per structure, structures that vanished and the gates of
``mlx_compare_segmentations.py``. Image data stay local; the output holds aggregate metrics only.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True, help="Device run report JSON")
    parser.add_argument("--reference", type=Path, required=True, help="Reference output directory")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    manifest = json.loads((args.reference / "full-volume-manifest.json").read_text())
    case = manifest["cases"][0]
    shape = report["labels"]["dimensions"]
    if shape != case["originalShapeXYZ"]:
        raise SystemExit(f"Device grid {shape} differs from the reference {case['originalShapeXYZ']}")
    dtype = np.uint16 if report.get("labelStorage") == "uint16" else np.uint8
    device = np.fromfile(args.report.parent / report["labelsFile"], dtype=dtype)
    reference = np.fromfile(args.reference / case["labelsFile"], dtype=np.uint8)
    if device.size != reference.size:
        raise SystemExit("Label payload sizes differ")
    pairs = np.bincount(reference.astype(np.int64) * 118 + device, minlength=118 * 118).reshape(118, 118)
    truth, predicted = pairs.sum(axis=1), pairs.sum(axis=0)
    foreground = [label for label in range(1, 118) if truth[label] + predicted[label]]
    dice = {label: float(2 * pairs[label, label] / (truth[label] + predicted[label])) for label in foreground}
    eligible = [label for label in foreground if truth[label] >= 100]
    vanished = [label for label in foreground if truth[label] > 0 and predicted[label] == 0]
    agreement = float(np.trace(pairs) / reference.size)
    gates = {"fp32": (0.999, 0.995), "fp16": (0.995, 0.99)}[args.precision]
    minimum = min((dice[label] for label in eligible), default=1.0)
    result = {
        "format": "ts-device-label-comparison-v1", "precision": args.precision,
        "shapeXYZ": shape, "voxels": int(reference.size), "differingVoxels": int(reference.size - np.trace(pairs)),
        "labelAgreement": agreement, "minimumEligibleDice": minimum,
        "worstEligibleLabels": sorted(eligible, key=lambda label: dice[label])[:5],
        "referenceStructures": int(sum(truth[1:] > 0)), "deviceStructures": int(sum(predicted[1:] > 0)),
        "vanishedStructures": vanished,
        "deviceLabelsSHA256": report["labels"]["sha256"], "referenceLabelsSHA256": case["labelsSHA256"],
        "gates": {"labelAgreement": gates[0], "minimumEligibleDice": gates[1], "eligibleVoxels": 100},
        "passed": agreement >= gates[0] and minimum >= gates[1] and not vanished,
        "clinicalValidation": False,
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
