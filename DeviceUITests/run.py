#!/usr/bin/env python3
"""Build or explicitly run the standalone physical-device UI probe.

Plans, device identifiers, screenshots and AX exports stay under .mlx-validation.
No viewer source, application bundle or model is built by this script.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import plistlib
import subprocess
import uuid

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "DeviceUITests/DeviceUIProbe.xcodeproj"
PRIVATE = ROOT / ".mlx-validation/device-ui"


def build(derived, team=None):
    derived.mkdir(parents=True, exist_ok=True)
    command = ["xcodebuild", "build-for-testing", "-project", str(PROJECT), "-scheme", "DeviceUIProbe",
               "-destination", "generic/platform=iOS", "-derivedDataPath", str(derived), "-jobs", "1"]
    if team:
        command += [f"DEVELOPMENT_TEAM={team}", "-allowProvisioningUpdates"]
    else:
        command += ["CODE_SIGNING_ALLOWED=NO"]
    with (derived.parent / "build.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    files = sorted((derived / "Build/Products").glob("DeviceUIProbe_iphoneos*.xctestrun"),
                   key=lambda path: path.stat().st_mtime)
    if not files:
        raise ValueError("Build produced no physical-device xctestrun")
    return files[-1]


def configuration(source, destination, plan):
    def resolve(value):
        if isinstance(value, str):
            return value.replace("__TESTROOT__", str(source.parent))
        if isinstance(value, list):
            return [resolve(item) for item in value]
        if isinstance(value, dict):
            return {key: resolve(item) for key, item in value.items()}
        return value
    data = resolve(plistlib.loads(source.read_bytes()))
    target = data["DeviceUIProbe"]
    target.setdefault("EnvironmentVariables", {})["TS_UI_PROBE_PLAN"] = json.dumps(plan)
    target["UserAttachmentLifetime"] = "keepAlways"
    target["SystemAttachmentLifetime"] = "keepAlways"
    target["TestTimeoutsEnabled"] = True
    target["DefaultTestExecutionTimeAllowance"] = 1800
    destination.write_bytes(plistlib.dumps(data))


def invoke(source, device, output, name, plan):
    xctestrun = output / (name + ".xctestrun")
    result = output / (name + ".xcresult")
    attachments = output / (name + "-attachments")
    configuration(source, xctestrun, plan)
    command = ["xcodebuild", "test-without-building", "-xctestrun", str(xctestrun),
               "-destination", f"platform=iOS,id={device}", "-resultBundlePath", str(result),
               "-parallel-testing-enabled", "NO", "-maximum-concurrent-test-device-destinations", "1",
               "-test-timeouts-enabled", "YES", "-maximum-test-execution-time-allowance", "1800",
               "-only-testing:DeviceUIProbe/DeviceUIProbe/test_probe"]
    try:
        with (output / (name + ".log")).open("w") as log:
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        return completed.returncode
    finally:
        if result.exists():
            with (output / (name + "-export.log")).open("w") as log:
                subprocess.run(["xcrun", "xcresulttool", "export", "attachments", "--path", str(result),
                                "--output-path", str(attachments)], stdout=log, stderr=subprocess.STDOUT)


def attachment(directory, name):
    manifest = directory / "manifest.json"
    if not manifest.exists():
        return None
    for test in json.loads(manifest.read_text()):
        for item in test.get("attachments", []):
            if Path(item["suggestedHumanReadableName"]).stem == name:
                path = directory / item["exportedFileName"]
                if path.parent.resolve() != directory.resolve():
                    raise ValueError("Unexpected attachment path")
                return json.loads(path.read_text())
    return None


def run_probe(args):
    plan = json.loads(args.plan.read_text())
    if not plan.get("viewerBundleID") or plan.get("mode") not in {
        "observe", "actions", "inspect-network", "offline", "restore-network"
    }:
        raise ValueError("The private plan requires viewerBundleID and a supported mode")
    source = build(args.derived_data, args.team)
    output = PRIVATE / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8])
    output.mkdir(parents=True)
    report = {"mode": plan["mode"], "probeExitCode": None, "restoreExitCode": None}
    try:
        if plan["mode"] == "offline":
            if not plan.get("network"):
                raise ValueError("Offline mode requires controls copied from observed Settings AX")
            before = {**plan, "mode": "inspect-network", "actions": []}
            code = invoke(source, args.device, output, "network-observation", before)
            observed = attachment(output / "network-observation-attachments", "network-observed")
            if code != 0 or not isinstance(observed, dict) or any(type(observed.get(k)) is not bool for k in ("airplane", "wifi")):
                raise ValueError("Could not observe both original radio states; no offline run was started")
            plan["expectedNetwork"] = observed
            (output / "original-network.json").write_text(json.dumps(observed, indent=2) + "\n")
        (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        try:
            report["probeExitCode"] = invoke(source, args.device, output, "probe", plan)
        finally:
            if plan["mode"] == "offline":
                before = attachment(output / "probe-attachments", "network-before")
                if before == plan["expectedNetwork"]:
                    # Independent second attempt/check after XCTest's own defer cleanup.
                    restored = {**plan, "mode": "restore-network", "actions": []}
                    report["restoreExitCode"] = invoke(source, args.device, output, "restore", restored)
                elif before is None:
                    report["restorationUnverified"] = True
                else:
                    report["abortedBeforeMutationBecauseStateChanged"] = True
        return 0 if report["probeExitCode"] == 0 and (plan["mode"] != "offline" or report["restoreExitCode"] == 0) else 1
    finally:
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(str(output))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "run"):
        command = commands.add_parser(name)
        command.add_argument("--derived-data", type=Path, default=PRIVATE / "DerivedData")
        command.add_argument("--team", required=name == "run")
        if name == "run":
            command.add_argument("--device", required=True)
            command.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    args.derived_data = args.derived_data.resolve()
    try:
        if args.command == "build":
            print(build(args.derived_data, args.team))
            return 0
        return run_probe(args)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"UI probe failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
