#!/usr/bin/env python3
"""Build, install, run and collect the isolated Release benchmark on a physical iPad.

Device IDs and signing team come from the environment or a private local JSON file.
Raw tool output stays below .mlx-validation/device, never in published reports.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / ".mlx-validation" / "device"
BUNDLE_ID = "org.totalsegmentator.swift.benchmark"


def run(command: list[str], log: Path, timeout: int = 180, check: bool = True) -> int:
    with log.open("w") as handle:
        try:
            result = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, timeout=timeout)
        except subprocess.TimeoutExpired:
            # Tool arguments may contain private device IDs or study paths.
            raise RuntimeError(f"Command timed out; inspect private log {log.relative_to(ROOT)}") from None
    if result.returncode and check:
        raise RuntimeError(f"Command failed ({result.returncode}); inspect private log {log.relative_to(ROOT)}")

    return result.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--case", choices=["baseline", "operators", "golden", "nominal"], default="baseline")
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--golden", type=Path)
    parser.add_argument("--mixed-float16", action="store_true")
    parser.add_argument("--profiled", action="store_true")
    parser.add_argument("--repetitions", type=int, default=4)
    parser.add_argument("--run-prefix", default="baseline")
    args = parser.parse_args()
    if not 1 <= args.iterations <= 20:
        parser.error("--iterations must be between 1 and 20")
    if not 1 <= args.repetitions <= 20:
        parser.error("--repetitions must be between 1 and 20")
    if not args.run_prefix or any(not (c.isalnum() or c in "-_") for c in args.run_prefix):
        parser.error("--run-prefix must contain only letters, digits, hyphens and underscores")
    PRIVATE.mkdir(parents=True, exist_ok=True)
    config_path = PRIVATE / "config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    device = os.environ.get("TS_BENCHMARK_DEVICE_ID", config.get("device", ""))
    team = os.environ.get("TS_BENCHMARK_TEAM", config.get("team", ""))
    if not device or (not args.skip_build and not team):
        parser.error("Set TS_BENCHMARK_DEVICE_ID and TS_BENCHMARK_TEAM, or private .mlx-validation/device/config.json")
    build = PRIVATE / "build"
    if not args.skip_build:
        print("Building isolated benchmark in Release…", flush=True)
        run(["xcodebuild", "-project", "BenchmarkApp/TotalSegmentatorBenchmark.xcodeproj", "-scheme", "TotalSegmentatorBenchmark", "-configuration", "Release", "-destination", f"id={device}", "-derivedDataPath", str(build), "-allowProvisioningUpdates", f"DEVELOPMENT_TEAM={team}", f"SYMROOT={build / 'Build/Products'}", f"OBJROOT={build / 'Build/Intermediates.noindex'}", "build"], PRIVATE / "build.log", 1800)
    if not args.skip_install:
        print("Installing on selected physical device…", flush=True)
        run(["xcrun", "devicectl", "device", "install", "app", "--device", device, str(build / "Build/Products/Release-iphoneos/TotalSegmentatorBenchmark.app")], PRIVATE / "install.log")
    if args.case in ["golden", "nominal"]:
        if not args.model or not args.model.is_dir() or not args.golden or not args.golden.is_dir():
            parser.error("Reference cases require --model and --golden directories")
        for source, name in [(args.model, "Model"), (args.golden, "Golden")]:
            run(["xcrun", "devicectl", "device", "copy", "to", "--device", device, "--domain-type", "appDataContainer", "--domain-identifier", BUNDLE_ID, "--source", str(source), "--destination", f"Documents/{name}"], PRIVATE / f"copy-{name}.log")
    version = subprocess.check_output(["xcodebuild", "-version"], text=True).strip()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    reports = []
    for number in range(args.repetitions):
        run_id = f"{args.run_prefix}-{stamp}-{number + 1}"
        print(f"Running {number + 1}/{args.repetitions}…", flush=True)
        run(["xcrun", "devicectl", "device", "process", "launch", "--device", device, "--terminate-existing", "--console", BUNDLE_ID, "--run-id", run_id, "--case", args.case, "--iterations", str(args.iterations), "--auto-exit"] + (["--mixed-float16"] if args.mixed_float16 else []) + (["--profiled"] if args.profiled else []), PRIVATE / f"{run_id}.log", 300, check=False)
        destination = PRIVATE / run_id
        run(["xcrun", "devicectl", "device", "copy", "from", "--device", device, "--domain-type", "appDataContainer", "--domain-identifier", BUNDLE_ID, "--source", f"Documents/BenchmarkResults/{run_id}", "--destination", str(destination)], PRIVATE / f"{run_id}-copy.log")
        report_path = destination / "report.json"
        report = json.loads(report_path.read_text())
        report["hostXcode"] = version
        report["sourceCommit"] = commit
        report["sourceHadUncommittedChanges"] = dirty
        executable = build / "Build/Products/Release-iphoneos/TotalSegmentatorBenchmark.app/TotalSegmentatorBenchmark"
        report["appExecutableSHA256"] = hashlib.sha256(executable.read_bytes()).hexdigest()
        report["benchmarkSourceSHA256"] = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted((ROOT / "BenchmarkApp").rglob("*")) if path.is_file() and "xcuserdata" not in path.parts}
        report["launchCondition"] = "first-after-install" if number == 0 and not args.skip_install else "repeat-process-launch"
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        reports.append(report)
        print(f"  {report['status']}: peak footprint {report['peakFootprintBytes'] / 1048576:.1f} MiB; {report['sampleCount']} samples", flush=True)
        if report["status"] != "passed":
            raise RuntimeError(f"Benchmark reported failure; see {report_path.relative_to(ROOT)}")
    aggregate = PRIVATE / f"{args.run_prefix}-{stamp}-summary.json"
    aggregate.write_text(json.dumps(reports, indent=2, sort_keys=True) + "\n")
    print(f"Collected {len(reports)} reports in {aggregate.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Benchmark error: {error}", file=sys.stderr)
        sys.exit(1)
