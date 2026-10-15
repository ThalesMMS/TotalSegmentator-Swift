#!/usr/bin/env python3
"""Summarize private physical-viewer reports without study or device identifiers."""
from __future__ import annotations
import argparse
import csv
import json
import statistics
from pathlib import Path

MIB = 1024 ** 2
GIB = 1024 ** 3


def summarize(directory: Path) -> dict:
    report = json.loads((directory / "report.json").read_text())
    if report.get("peakFootprintBytes") is None:
        raise ValueError("Report is missing peakFootprintBytes")
    duration = report.get("durationSeconds")
    if duration is None:
        duration = report.get("lastObservedSeconds")
    runs_path = directory / "runs.json"
    runs = json.loads(runs_path.read_text()) if runs_path.is_file() else []
    rows = []
    samples = directory / "samples.csv"
    if samples.is_file():
        with samples.open() as handle:
            rows = list(csv.DictReader(handle))
    start = report.get("startedAtUptimeSeconds")
    # Earlier exports can remain in the private container after a rejected run.
    if start is not None and duration is not None:
        end = start + duration
        runs = [run for run in runs if start <= run["startedAtUptimeSeconds"] <= end]
    else:
        runs = []
    per_run = []
    for index, run in enumerate(runs):
        offset = run["startedAtUptimeSeconds"] - start if start is not None else None
        before = [row for row in rows if offset is not None and float(row["seconds"]) < offset and row["footprintBytes"]]
        baseline = int(before[-1]["footprintBytes"]) if before else None
        next_start = runs[index + 1]["startedAtUptimeSeconds"] - start if index + 1 < len(runs) and start is not None else float("inf")
        interval = [row for row in rows if offset is not None and offset <= float(row["seconds"]) < next_start and row["footprintBytes"]]
        peak = max((int(row["footprintBytes"]) for row in interval), default=0)
        per_run.append({
            "iteration": run["iteration"], "firstInProcess": run["firstInProcess"],
            "pipelineSeconds": run["inferencePipelineSeconds"],
            "baselineMiB": baseline / MIB if baseline is not None else None,
            "peakMiB": peak / MIB,
            "increaseMiB": (peak - baseline) / MIB if baseline is not None else None,
            "thermalStart": run["thermalStateAtStart"], "thermalEnd": run["thermalStateAtEnd"],
            "mlxActiveBytesAfterRun": run.get("mlxActiveBytesAfterRun"),
            "mlxCacheBytesAfterRun": run.get("mlxCacheBytesAfterRun"),
            "admissionVersion": run.get("admissionVersion", "original")
        })
    residual = None
    if len(runs) > 1 and start is not None:
        first_end = runs[1]["startedAtUptimeSeconds"] - start
        final_end = duration
        windows = [[int(row["footprintBytes"]) for row in rows
                    if end - 1 <= float(row["seconds"]) <= end
                    and row["stage"] == "discard" and row["footprintBytes"]]
                   for end in [first_end, final_end]]
        if all(windows):
            first, final = [statistics.median(window) for window in windows]
            residual = {"definition": "Median phys_footprint of discard-stage samples in the last one second before the first warm call and before final report completion",
                        "warmedBaselineMiB": first / MIB, "finalAfterDiscardMiB": final / MIB,
                        "differenceMiB": (final - first) / MIB,
                        "sampleCounts": [len(window) for window in windows]}
    stages = {}
    for row in rows:
        stage = stages.setdefault(row["stage"], {"sampleCount": 0, "peakFootprintBytes": 0, "observedDurationSeconds": 0.0})
        stage["sampleCount"] += 1
        if row["footprintBytes"]:
            stage["peakFootprintBytes"] = max(stage["peakFootprintBytes"], int(row["footprintBytes"]))
            stage["lastFootprintBytes"] = int(row["footprintBytes"])
    for a, b in zip(rows, rows[1:]):
        stages[a["stage"]]["observedDurationSeconds"] += float(b["seconds"]) - float(a["seconds"])
    gaps = [(float(b["seconds"]) - float(a["seconds"])) * 1000 for a, b in zip(rows, rows[1:])]
    return {"status": report["status"], "inferenceStatus": report.get("inferenceStatus"),
            "appExecutableSHA256": report.get("appExecutableSHA256"),
            "sourceCommits": report.get("sourceCommits"),
            "sourceHadUncommittedChanges": report.get("sourceHadUncommittedChanges"),
            "hostXcode": report.get("hostXcode"), "osVersion": report.get("osVersion"),
            "physicalMemoryBytes": report.get("physicalMemoryBytes"),
            "metalDevice": report.get("metalDevice"), "configuration": report.get("configuration"),
            "peakGiB": report["peakFootprintBytes"] / GIB,
            "durationSeconds": duration,
            "maxGapMilliseconds": max(gaps, default=0), "gapsOver100Milliseconds": sum(gap > 100 for gap in gaps),
            "readFailures": report.get("footprintReadFailures"), "writeFailures": report.get("sampleWriteFailures"),
            "postDiscardResidual": residual, "csvStageSummary": stages,
            "stageTimingDefinition": "Sum of consecutive sample intervals attributed to the earlier row stage; boundary samples preserve transitions",
            "runs": per_run}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {"schema": "ts-sanitized-viewer-protocol-v1", "processes": [summarize(path) for path in args.directories]}
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
