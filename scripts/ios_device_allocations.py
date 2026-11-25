#!/usr/bin/env python3
"""Record an Allocations trace of one IsiX TotalSegmentator run on the physical iPhone.

Instruments launches the installed IsiX app (Release with its device-test hooks) on the isolated storage
that ``ios_device_isis_protocol.py`` seeded, and the autorun segments the study's largest CT once. The trace
is an instrumented diagnostic, never a timing or memory-baseline run. It stays in the private
``.mlx-validation/isis/<label>``; ``--summarize`` exports its live and largest allocations as aggregate sizes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ElementTree

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / ".mlx-validation"
BUNDLE = "thalesmms.isis.Isis-DICOM-Viewer"


def record(args, device: str, directory: Path) -> int:
    environment = {
        "UITEST_STORAGE_ROOT": f"IsisIOSUITest-TSProtocol-{args.prefix}",
        "UITEST_SAMPLE_DICOM_DIR": "~/Library/Caches/IsisDeviceFixtures", "UITEST_SAMPLE_FILE_PREFIXES": args.prefix,
        "ISIS_NATIVE_SEGMENTATION_REPORT_DIR": f"~/Library/Caches/IsisSegmentationReports/{args.label}",
        "UITEST_AUTORUN_TASK": "total.fast",
    }
    command = ["xcrun", "xctrace", "record", "--template", "Allocations", "--device", device,
               "--time-limit", f"{args.duration}s", "--output", str(directory / "allocations.trace")]
    for key, value in environment.items():
        command += ["--env", f"{key}={value}"]
    command += ["--launch", "--", BUNDLE, "-AppleLanguages", "(en)", "-AppleLocale", "en_US",
                "--uitest-isolated-storage", "--uitest-totalsegmentator-autorun"]
    # The device tunnel can be closed after another tool; a devicectl query reopens it.
    subprocess.run(["xcrun", "devicectl", "device", "info", "details", "--device", device], capture_output=True)
    with (directory / "record.log").open("w") as log:
        return subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=args.duration + 300).returncode


def summarize(directory: Path) -> dict:
    trace = directory / "allocations.trace"
    toc = subprocess.run(["xcrun", "xctrace", "export", "--input", str(trace), "--toc"],
                         capture_output=True, text=True, check=True).stdout
    (directory / "toc.xml").write_text(toc)
    schemas = sorted({table.get("schema") for table in ElementTree.fromstring(toc).iter("table")})
    summary = {"format": "ts-isis-allocations-summary-v1", "instrumented": True,
               "includedInPerformanceBaseline": False, "tables": schemas}
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--prefix", default="Melanix", help="Fixture prefix of the seeded isolated storage")
    parser.add_argument("--duration", type=int, default=420)
    parser.add_argument("--summarize", action="store_true", help="Only export an existing trace")
    args = parser.parse_args()
    device = json.loads((PRIVATE / "device/config.json").read_text())["device"]
    directory = PRIVATE / "isis" / args.label
    directory.mkdir(parents=True, exist_ok=True)
    if not args.summarize:
        code = record(args, device, directory)
        print(f"xctrace record exit {code}")
    summary = summarize(directory)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
