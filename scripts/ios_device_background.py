#!/usr/bin/env python3
"""Exercise real app deactivation via CoreDevice after the lab reaches its second inference.

The UIKit/SwiftUI event recorded by the app decides whether background was
observed. Launching Settings alone is not treated as proof of background.
"""
from __future__ import annotations
import argparse
import datetime as dt
import json
from pathlib import Path
import subprocess
import sys
import time

from ios_device_benchmark import PRIVATE, ROOT, run
from ios_device_isis import BUNDLE


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Local authorized DICOM ZIP")
    parser.add_argument("--model", type=Path, default=ROOT / ".mlx-models" / "total-fast-fp16")
    args = parser.parse_args()
    source = args.input.expanduser().resolve()
    model = args.model.expanduser().resolve()
    if not source.is_file() or not model.is_dir():
        parser.error("A local study ZIP and prepared model directory are required")
    config = json.loads((PRIVATE / "config.json").read_text())
    device = config["device"]
    directory = PRIVATE / "isis" / ("background-" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    directory.mkdir(parents=True)
    ready = directory / "ready.json"

    def read_ready() -> dict:
        code = run(["xcrun", "devicectl", "device", "copy", "from", "--device", device,
                    "--domain-type", "appDataContainer", "--domain-identifier", BUNDLE,
                    "--source", "Documents/NativeBenchmark/lifecycle-ready.json", "--destination", str(ready)],
                   directory / "copy-ready.log", check=False)
        return json.loads(ready.read_text()) if code == 0 and ready.is_file() else {}

    previous_uptime = read_ready().get("uptimeSeconds", -1)
    command = [sys.executable, "scripts/ios_device_isis.py", "--input", str(source),
               "--skip-build", "--skip-install", "--mlx", "--model", str(model),
               "--lifecycle", "external-background", "--wait"]
    with (directory / "lab.log").open("w") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        observed_ready = False
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline and process.poll() is None:
            current = read_ready()
            if current.get("kind") == "external-background" and current.get("uptimeSeconds", -1) > previous_uptime:
                observed_ready = True
                break
            time.sleep(1)
        result = {"schema": "ts-private-coredevice-background-v1", "secondInferenceReady": observed_ready,
                  "uiAutomationUsed": False, "networkSettingsChanged": False}
        if observed_ready:
            result["settingsActivationExitCode"] = run(["xcrun", "devicectl", "device", "process", "launch",
                "--device", device, "--activate", "com.apple.Preferences"], directory / "activate-settings.log", check=False)
            # Return to the same Isis process; no simulated UIKit notification or forced termination.
            time.sleep(1)
            result["isisReactivationExitCode"] = run(["xcrun", "devicectl", "device", "process", "launch",
                "--device", device, "--activate", BUNDLE], directory / "reactivate-isis.log", check=False)
        try:
            result["labExitCode"] = process.wait(timeout=360)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            result["labExitCode"] = 124
            result["labTimedOut"] = True
    (directory / "attempt.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"Private background attempt saved under {directory.relative_to(ROOT)}")
    print("Inspect the collected lifecycle.json for actual background, cancellation and mask-preservation evidence.")
    return result["labExitCode"]


if __name__ == "__main__":
    sys.exit(main())
