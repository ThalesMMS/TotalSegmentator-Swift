#!/usr/bin/env python3
"""Build and stage the local Isis lab on a physical device; keep all input and logs private."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import uuid

from ios_device_benchmark import ROOT, PRIVATE, run

BUNDLE = "thalesmms.Isis-NativeSegmentationLab"


def annotate_report(report: dict, isis: Path, derived: Path) -> None:
    report["hostXcode"] = subprocess.check_output(["xcodebuild", "-version"], text=True).strip()
    report["sourceCommits"] = {
        name: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
        for name, path in [("core", ROOT), ("isis", isis)]
    }
    report["sourceHadUncommittedChanges"] = {
        name: bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=path, text=True).strip())
        for name, path in [("core", ROOT), ("isis", isis)]
    }
    executable = derived / "Build/Products/Release-iphoneos/Isis DICOM Viewer.app/Isis DICOM Viewer"
    report["appExecutableSHA256"] = hashlib.sha256(executable.read_bytes()).hexdigest()
    report["sourceSnapshotAtCollectionSHA256"] = {
        f"{name}/{file.relative_to(directory)}": hashlib.sha256(file.read_bytes()).hexdigest()
        for name, directory in [("core", ROOT / "Sources"), ("mlx", ROOT / "MLX/Sources"), ("isis", isis / "Packages/Sources")]
        for file in sorted(directory.rglob("*.swift"))
    }


def incomplete_report(directory: Path, launch_log: Path, run_id: str) -> dict:
    rows = []
    samples = directory / "samples.csv"
    if samples.is_file():
        with samples.open() as handle:
            rows = list(csv.DictReader(handle))
    signal = re.search(r"App terminated due to signal (\d+)", launch_log.read_text())
    return {
        "schema": "ts-isis-host-failure-v1", "runID": run_id, "status": "failed",
        "failure": "process-ended-without-completion-report",
        "processTerminationSignal": int(signal.group(1)) if signal else None,
        "sampleCount": len(rows), "lastStage": rows[-1]["stage"] if rows else None,
        "lastObservedSeconds": float(rows[-1]["seconds"]) if rows else None,
        "peakFootprintBytes": max((int(row["footprintBytes"] or 0) for row in rows), default=0),
        "minimumAvailableBytes": min((int(row["availableBytes"]) for row in rows), default=0),
        "maxObservedSampleGapMilliseconds": max((float(b["seconds"]) - float(a["seconds"]) for a, b in zip(rows, rows[1:])), default=0) * 1000,
        "note": "Host-derived failure record from preserved samples; no completed inference is claimed."
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isis", type=Path, default=ROOT.parent / "Isis-DICOM-Viewer-TotalSegmentator-Swift")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--mlx", action="store_true")
    parser.add_argument("--repeat-four", action="store_true")
    parser.add_argument("--iterations", type=int, choices=range(1, 21))
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--preserve-overlay", action="store_true")
    parser.add_argument("--lifecycle", choices=["cancel", "memory-warning", "thermal-serious", "thermal-critical", "external-cancel", "external-background", "external-series"])
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--wait", action="store_true", help="Wait for explicit lab-process exit and collect this run")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.preserve_overlay and args.wait:
        parser.error("--preserve-overlay keeps the viewer open and cannot be combined with --wait")
    if args.lifecycle and not args.mlx:
        parser.error("--lifecycle requires --mlx")
    if not (args.build_only or args.collect) and (args.input is None or not args.input.is_file()):
        parser.error("--input must be an existing local ZIP")
    config_path = PRIVATE / "config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    device = os.environ.get("TS_BENCHMARK_DEVICE_ID", config.get("device", ""))
    team = os.environ.get("TS_BENCHMARK_TEAM", config.get("team", ""))
    if not device or not team:
        parser.error("Configure the private device and signing team first")
    destination = PRIVATE / "isis"
    destination.mkdir(parents=True, exist_ok=True)
    if args.collect:
        run(["xcrun", "devicectl", "device", "copy", "from", "--device", device, "--domain-type", "appDataContainer", "--domain-identifier", BUNDLE, "--source", "Documents/NativeBenchmark", "--destination", str(destination / "collected")], destination / "collect.log")
        print("Collected private Isis report and samples.")
        return 0
    derived = PRIVATE / "IsisDerivedData"
    if not args.skip_build:
        print("Building Isis lab Release for the selected physical device…", flush=True)
        run(["xcodebuild", "-project", str(args.isis / "Isis DICOM Viewer.xcodeproj"), "-scheme", "Isis DICOM Viewer", "-configuration", "Release", "-destination", f"id={device}", "-derivedDataPath", str(derived), "-jobs", "1", "CLANG_ENABLE_CODE_COVERAGE=NO", "CLANG_COVERAGE_MAPPING=NO", "-allowProvisioningUpdates", f"DEVELOPMENT_TEAM={team}", "build"], destination / "build.log", 3600)
    if args.build_only:
        print("Isis physical-device build completed.")
        return 0
    if not args.skip_install:
        run(["xcrun", "devicectl", "device", "install", "app", "--device", device, str(derived / "Build/Products/Release-iphoneos/Isis DICOM Viewer.app")], destination / "install.log")
    staging = destination / "staging"
    input_directory = staging / "NativeInput"
    input_directory.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.input, input_directory / "input.zip")
    model_name = "total-fast-mlx" if args.mlx else "technical-volume-model"
    model = args.model or args.isis / "Tools/NativeSegmentation/Fixtures/technical-volume-model"
    if not model.is_dir():
        parser.error("The local model directory does not exist")
    staged_model = staging / "NativeSegmentationModels" / model_name
    shutil.copytree(model, staged_model, dirs_exist_ok=True)
    for folder in [input_directory, staging / "NativeSegmentationModels"]:
        run(["xcrun", "devicectl", "device", "copy", "to", "--device", device, "--domain-type", "appDataContainer", "--domain-identifier", BUNDLE, "--source", str(folder), "--destination", f"Documents/{folder.name}"], destination / f"copy-{folder.name}.log")
    run_id = str(uuid.uuid4()).upper()
    launch = ["xcrun", "devicectl", "device", "process", "launch", "--device", device, "--terminate-existing"]
    if args.wait:
        launch.append("--console")
    launch.extend([BUNDLE, "--native-benchmark", "--native-run-id", run_id])
    if args.wait:
        launch.append("--native-auto-exit")
    if args.mlx:
        launch.append("--native-mlx")
    if args.repeat_four:
        launch.append("--native-repeat-four")
    if args.iterations:
        launch.extend(["--native-repetitions", str(args.iterations)])
    if args.capture:
        launch.append("--native-capture")
    if args.preserve_overlay:
        launch.append("--native-preserve-overlay")
    if args.lifecycle:
        launch.extend(["--native-lifecycle", args.lifecycle])
    launch_exit = run(launch, destination / f"{run_id}-launch.log", 3600, check=not args.wait)
    if args.wait:
        collected = destination / run_id
        run(["xcrun", "devicectl", "device", "copy", "from", "--device", device, "--domain-type", "appDataContainer", "--domain-identifier", BUNDLE, "--source", "Documents/NativeBenchmark", "--destination", str(collected)], destination / f"{run_id}-collect.log")
        report_path = collected / "report.json"
        report = json.loads(report_path.read_text()) if report_path.is_file() else incomplete_report(collected, destination / f"{run_id}-launch.log", run_id)
        if report.get("runID") != run_id:
            raise RuntimeError("Collected report belongs to an earlier execution")
        annotate_report(report, args.isis, derived)
        report["launchExitCode"] = launch_exit
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(f"Collected private Isis run {run_id}: {report.get('status')}")
        return 0 if report.get("status") == "passed" else 1
    print("Isis launched with private input and model staged. Use --collect after benchmark completion.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Isis benchmark error: {error}", file=sys.stderr)
        sys.exit(1)
