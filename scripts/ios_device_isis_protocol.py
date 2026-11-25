#!/usr/bin/env python3
"""Run the TotalSegmentator protocol of the IsiX viewer on a physical iPhone and collect its reports.

The IsiX app (``Isis-DICOM-Viewer``, which vendors this package) must already be installed in Release
with its device-test hooks. Each launch imports the fixture ZIP into an isolated storage once, opens its
largest CT series and runs the included ``total fast`` model through the panel (``--uitest-totalsegmentator-
autorun``). The app writes one JSON report per run, sampled every 50 ms, into its container; this script
copies them below ``.mlx-validation/isis/<label>``, which Git ignores. Device IDs stay in the private
``.mlx-validation/device/config.json``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / ".mlx-validation"
BUNDLE = "thalesmms.isis.Isis-DICOM-Viewer"
FIXTURES = "Library/Caches/IsisDeviceFixtures"
REPORTS = "Library/Caches/IsisSegmentationReports"
FINISHED = "[TotalSegmentatorAutorun] protocol finished"


def device_id() -> str:
    config = json.loads((PRIVATE / "device/config.json").read_text())
    return config["device"]


def capture(device: str, path: Path) -> None:
    subprocess.run(["xcrun", "devicectl", "device", "capture", "screenshot", "--device", device,
                    "--destination", str(path)], capture_output=True)


def launch(device: str, environment: dict, arguments: list[str], log: Path, timeout: int) -> bool:
    """Launches the app with its console attached; returns once the protocol line appears or on timeout."""
    command = ["xcrun", "devicectl", "device", "process", "launch", "--device", device, "--terminate-existing",
               "--console", "--environment-variables", json.dumps(environment), BUNDLE, "--", *arguments]
    finished = False
    with log.open("w") as handle:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        deadline = time.monotonic() + timeout
        assert process.stdout
        for line in process.stdout:
            handle.write(line)
            if FINISHED in line:
                finished = True
                break
            # Scenario steps (UITEST_AUTORUN_SCENARIO): the real composed screen after each view step, and
            # a real trip to the background through another app.
            if "[TotalSegmentatorAutorun] view " in line:
                name = line.split("[TotalSegmentatorAutorun] view ", 1)[1].split()[0]
                capture(device, log.parent / f"screen-{name}.png")
            if "[TotalSegmentatorAutorun] background now" in line:
                subprocess.run(["xcrun", "devicectl", "device", "process", "launch", "--device", device,
                                "com.apple.Preferences"], capture_output=True)
                time.sleep(10)
                capture(device, log.parent / "screen-settings-in-front.png")
                subprocess.run(["xcrun", "devicectl", "device", "process", "launch", "--device", device, BUNDLE],
                               capture_output=True)
            if time.monotonic() > deadline:
                break
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
    return finished


def terminate(device: str) -> None:
    listing = subprocess.run(["xcrun", "devicectl", "device", "info", "processes", "--device", device],
                             capture_output=True, text=True).stdout
    for line in listing.splitlines():
        if "Isis DICOM Viewer.app/Isis DICOM Viewer" in line:
            subprocess.run(["xcrun", "devicectl", "device", "process", "terminate", "--device", device,
                            "--pid", line.split()[0], "--kill"], capture_output=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--fixture", type=Path, required=True, help="Study ZIP copied to the app container")
    parser.add_argument("--cold", type=int, default=0, help="Separate processes with one run each")
    parser.add_argument("--warm", type=int, default=0, help="Runs in one process (the first plus repetitions)")
    parser.add_argument("--scroll", action="store_true", help="Scroll the stack while the model runs")
    parser.add_argument("--export-labels", action="store_true")
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--no-seed", action="store_true", help="The study is already in the isolated storage")
    parser.add_argument("--scenario", choices=["visual", "cancel", "series", "background"])
    parser.add_argument("--storage", help="Isolated storage name (default: one per fixture prefix)")
    parser.add_argument("--task", help="Catalog task and profile, for example total.standard; its models must be installed")
    parser.add_argument("--install", type=Path, action="append", default=[],
                        help="Validated bundle to install in the isolated store first, as DATASET-IDENTITY=DIR")
    args = parser.parse_args()
    if not args.label.replace("-", "").isalnum():
        parser.error("--label takes letters, digits and hyphens")
    device = device_id()
    output = PRIVATE / "isis" / args.label
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(["xcrun", "devicectl", "device", "copy", "to", "--device", device, "--domain-type",
                    "appDataContainer", "--domain-identifier", BUNDLE, "--source", str(args.fixture),
                    "--destination", f"{FIXTURES}/{args.fixture.name}"], check=True, capture_output=True)
    prefix = args.fixture.name.split("_")[0]
    base_environment = {
        "UITEST_STORAGE_ROOT": args.storage or f"IsisIOSUITest-TSProtocol-{prefix}",
        "UITEST_SAMPLE_DICOM_DIR": f"~/{FIXTURES}", "UITEST_SAMPLE_FILE_PREFIXES": prefix,
        "ISIS_NATIVE_SEGMENTATION_REPORT_DIR": f"~/{REPORTS}/{args.label}",
    }
    if args.scroll:
        base_environment["UITEST_AUTORUN_SCROLL_DURING_RUN"] = "1"
    if args.scenario:
        base_environment["UITEST_AUTORUN_SCENARIO"] = args.scenario
    if args.task:
        base_environment["UITEST_AUTORUN_TASK"] = args.task
    for item in args.install:
        # The store of the isolated storage: tmp/<UITEST_STORAGE_ROOT>/NativeSegmentationModels/<dataset>-<identity>.
        name, directory = str(item).split("=", 1)
        subprocess.run(["xcrun", "devicectl", "device", "copy", "to", "--device", device, "--domain-type",
                        "appDataContainer", "--domain-identifier", BUNDLE, "--source", directory, "--destination",
                        f"tmp/{base_environment['UITEST_STORAGE_ROOT']}/NativeSegmentationModels/{name}"],
                       check=True, capture_output=True)
    if args.export_labels:
        base_environment["ISIS_NATIVE_SEGMENTATION_EXPORT_LABELS"] = "1"
    arguments = ["-AppleLanguages", "(en)", "-AppleLocale", "en_US",
                 "-settings.autoCleanRule", "<7b226e65766572223a7b7d7d>",
                 "--uitest-isolated-storage", "--uitest-totalsegmentator-autorun"]
    launches = [("cold", 1)] * args.cold + ([("warm", args.warm)] if args.warm else [])
    results = []
    for number, (kind, repeats) in enumerate(launches, 1):
        environment = dict(base_environment, UITEST_AUTORUN_REPEAT=str(repeats))
        log = output / f"launch-{number}-{kind}.log"
        print(f"Launch {number}/{len(launches)} ({kind}, {repeats} run(s))…", flush=True)
        # Only the first launch imports the study; the later ones open it from the same isolated storage.
        seeded = arguments + (["--uitest-seed-sample-study"] if number == 1 and not args.no_seed else [])
        finished = launch(device, environment, seeded, log, args.timeout)
        terminate(device)
        results.append({"launch": number, "kind": kind, "runs": repeats, "finished": finished})
        print(f"  {'finished' if finished else 'did not finish'}", flush=True)
        time.sleep(5)
    subprocess.run(["xcrun", "devicectl", "device", "copy", "from", "--device", device, "--domain-type",
                    "appDataContainer", "--domain-identifier", BUNDLE, "--source", f"{REPORTS}/{args.label}",
                    "--destination", str(output / "reports")], check=True, capture_output=True)
    (output / "launches.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"Reports in {output.relative_to(ROOT)}")
    return 0 if all(result["finished"] for result in results) else 1


if __name__ == "__main__":
    sys.exit(main())
