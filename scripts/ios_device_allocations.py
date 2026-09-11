#!/usr/bin/env python3
"""Record a separate private Allocations trace of the installed physical Isis lab.

This is an instrumented diagnostic, never a performance-baseline run. Coordinate
exclusive use of the device before execution. No app rebuild or model copy occurs.
"""
from __future__ import annotations
import argparse
import datetime as dt
import json
import hashlib
from pathlib import Path
import subprocess
import sys
import urllib.parse
import uuid

from ios_device_benchmark import PRIVATE, ROOT, run
from ios_device_isis import BUNDLE


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch-lab", action="store_true", help="Relaunch with the already-staged Float16 model and preserve its overlay")
    parser.add_argument("--duration", type=int, default=40, choices=range(10, 61))
    args = parser.parse_args()
    device = json.loads((PRIVATE / "config.json").read_text())["device"]
    trace_device = json.loads((PRIVATE / "xctrace-device.json").read_text())["device"]
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = PRIVATE / "isis" / f"allocations-{stamp}"
    directory.mkdir(parents=True)
    processes_file = directory / "processes.json"
    run(["xcrun", "devicectl", "device", "info", "processes", "--device", device,
         "--json-output", str(processes_file)], directory / "processes.log")
    processes = json.loads(processes_file.read_text())["result"]["runningProcesses"]
    matches = [process for process in processes if urllib.parse.unquote(process.get("executable", ""))
               .endswith("/Isis DICOM Viewer.app/Isis DICOM Viewer")]
    if len(matches) > 1 or (not args.launch_lab and len(matches) != 1):
        raise RuntimeError("Expected one unambiguous Isis executable; inspect the private process inventory")
    if args.launch_lab:
        if matches:
            run(["xcrun", "devicectl", "device", "process", "terminate", "--device", device,
                 "--pid", str(matches[0]["processIdentifier"])], directory / "terminate.log")
        target = ["--launch", "--", BUNDLE, "--native-benchmark", "--native-run-id", str(uuid.uuid4()),
                  "--native-mlx", "--native-preserve-overlay"]
    else:
        target = ["--attach", str(matches[0]["processIdentifier"])]
    trace = directory / "allocations.trace"
    print("Recording private physical Allocations trace; this run is excluded from the baseline…", flush=True)
    exit_code = run(["xcrun", "xctrace", "record", "--template", "Allocations", "--device", trace_device,
                    "--time-limit", f"{args.duration}s", "--output", str(trace)] + target,
                    directory / "record.log", 180, check=False)
    result = {"schema": "ts-private-allocations-attempt-v1", "instrumented": True,
              "includedInPerformanceBaseline": False, "recordExitCode": exit_code,
              "template": "Allocations", "durationRequestedSeconds": args.duration,
              "targetMode": "instruments-launch" if args.launch_lab else "attach"}
    executable = PRIVATE / "IsisDerivedData/Build/Products/Release-iphoneos/Isis DICOM Viewer.app/Isis DICOM Viewer"
    result["appExecutableSHA256"] = hashlib.sha256(executable.read_bytes()).hexdigest()
    if trace.exists():
        dsym = PRIVATE / "IsisDerivedData/Build/Products/Release-iphoneos/Isis DICOM Viewer.app.dSYM"
        symbolicated = directory / "symbolicated.trace"
        result["symbolicateExitCode"] = run(["xcrun", "xctrace", "symbolicate", "--input", str(trace),
                                            "--output", str(symbolicated), "--dsym", str(dsym)],
                                           directory / "symbolicate.log", 180, check=False)
        export_source = symbolicated if result["symbolicateExitCode"] == 0 and symbolicated.exists() else trace
        result["tocExportExitCode"] = run(["xcrun", "xctrace", "export", "--input", str(export_source), "--toc",
                                          "--output", str(directory / "toc.xml")], directory / "export-toc.log", 120, check=False)
    (directory / "attempt.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"Private trace attempt saved under {directory.relative_to(ROOT)}")
    return exit_code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Allocations diagnostic failed: {error}", file=sys.stderr)
        sys.exit(1)
