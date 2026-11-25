#!/usr/bin/env python3
"""Summarize the IsiX device reports of ``ios_device_isis_protocol.py`` into a shareable JSON.

Only aggregate timings, memory, thermal states and label digests are kept: no study identifiers, paths or
image data. Each run's increment is its sampled peak footprint above the footprint when the run started.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

MIB = 1_048_576


def run_summary(path: Path) -> dict:
    report = json.loads(path.read_text())
    sampling = report.get("sampling", {})
    start = report["memoryAtStart"]["footprintBytes"]
    peak = max(sampling.get("peakFootprintBytes", 0), report["memoryAtEnd"]["footprintBytes"])
    return {
        "status": report["status"].split(" · Saved")[0],
        "completed": report["status"].startswith("Completed"),
        "secondsToPublishedLabels": report["seconds"],
        "footprintAtStartMiB": start / MIB,
        "availableAtStartMiB": report["memoryAtStart"].get("availableBytes", 0) / MIB,
        "peakFootprintMiB": peak / MIB,
        "incrementMiB": (peak - start) / MIB,
        "minimumAvailableMiB": sampling.get("minimumAvailableBytes", 0) / MIB,
        "samples": sampling.get("sampleCount"),
        "largestSampleGapMilliseconds": sampling.get("largestGapMilliseconds"),
        "thermalStates": sorted({event["thermalState"] for event in report.get("events", [])}),
        "labelsSHA256": report.get("labels", {}).get("sha256"),
        "structures": len([key for key in report.get("labels", {}).get("counts", {}) if key != "0"]),
        "device": report["device"], "osVersion": report["osVersion"], "task": report.get("task"),
        "configuration": "Release -O with device-test hooks" if report["configuration"] == "Debug" else report["configuration"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+", help=".mlx-validation/isis/<label> directories")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--executable-sha256", required=True)
    args = parser.parse_args()
    groups = []
    for directory in args.directories:
        reports = sorted((directory / "reports").glob("native-segmentation-[0-9]*.json"))
        discards = sorted((directory / "reports").glob("native-segmentation-discard-*.json"),
                          key=lambda path: int(path.stem.rsplit("-", 1)[1]))
        frames = sorted((directory / "reports").glob("native-segmentation-frames-*.json"))
        launches = json.loads((directory / "launches.json").read_text())
        runs = [run_summary(path) for path in reports]
        completed = [run for run in runs if run["completed"]]
        group = {"label": directory.name, "launches": launches, "runs": runs}
        if completed:
            seconds = [run["secondsToPublishedLabels"] for run in completed]
            group["completedSummary"] = {
                "count": len(completed), "medianSeconds": statistics.median(seconds),
                "minSeconds": min(seconds), "maxSeconds": max(seconds),
                "maxPeakFootprintMiB": max(run["peakFootprintMiB"] for run in completed),
                "maxIncrementMiB": max(run["incrementMiB"] for run in completed),
                "maxSampleGapMilliseconds": max(run["largestSampleGapMilliseconds"] for run in completed),
                "distinctLabelDigests": sorted({run["labelsSHA256"] for run in completed}),
            }
        if discards:
            medians = [json.loads(path.read_text())["medianFootprintBytes"] / MIB for path in discards]
            group["discardMedianFootprintMiB"] = medians
            group["residualAfterLastVersusFirstDiscardMiB"] = medians[-1] - medians[0]
        if frames:
            group["frames"] = [json.loads(path.read_text()) for path in frames]
        groups.append(group)
    summary = {"format": "ts-isis-device-protocol-summary-v1", "appExecutableSHA256": args.executable_sha256,
               "groups": groups, "clinicalValidation": False}
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({group["label"]: group.get("completedSummary") for group in groups}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
