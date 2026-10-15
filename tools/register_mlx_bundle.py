#!/usr/bin/env python3
"""Add converted MLX bundles to the catalog of bundles the app trusts (`ModelBundles.json`).

Each entry records the dataset, the precision, where the bundle comes from (`bundled` with the app, `hosted` in
the published release, `imported` from a local folder only), the license of the tasks it runs (`open` or
`licensed`, from the task catalog; Isis issue #2764), and the SHA-256 and size of every file. Run it after
reviewing a conversion and its equivalence report. `--download-base` records the release that hosts the
`hosted` bundles (Isis issue #2763).

    python3 tools/register_mlx_bundle.py --origin hosted .mlx-models/v2/789-float16
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

RESOURCES = Path(__file__).resolve().parent.parent / "Sources/TotalSegmentatorCore/Resources"
CATALOG = RESOURCES / "ModelBundles.json"
FORMAT = "isis-totalsegmentator-model-bundles-v1"


def entry(bundle: Path, origin: str) -> dict:
    manifest = json.loads((bundle / "mlx-manifest.json").read_text())
    names = ["mlx-manifest.json", *manifest["files"]]
    files = {}
    for name in sorted(names):
        data = (bundle / name).read_bytes()
        files[name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        if name != "mlx-manifest.json" and files[name]["sha256"] != manifest["files"][name]:
            raise ValueError(f"{bundle / name} does not match its manifest")
    return {"dataset": manifest["dataset"], "dtype": manifest["dtype"], "origin": origin, "license": "",
            "files": files}


def licenses() -> dict[int, str]:
    """The license of the tasks whose model is each dataset; a dataset of open and licensed tasks is an error."""
    found: dict[int, set[str]] = {}
    for task in json.loads((RESOURCES / "TaskCatalog.json").read_text())["tasks"]:
        for profile in task.get("profiles", {}).values():
            for dataset in profile["datasets"]:
                found.setdefault(dataset, set()).add(task["license"])
    mixed = sorted(dataset for dataset, values in found.items() if len(values) > 1)
    if mixed:
        raise ValueError(f"datasets of open and licensed tasks: {mixed}")
    return {dataset: values.pop() for dataset, values in found.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundles", type=Path, nargs="*")
    parser.add_argument("--origin", choices=["bundled", "hosted", "imported"])
    parser.add_argument("--download-base", help="https URL of the release that hosts the hosted bundles")
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    args = parser.parse_args()
    catalog = json.loads(args.catalog.read_text()) if args.catalog.exists() else {"format": FORMAT, "bundles": []}
    entries = {(item["dataset"], item["dtype"]): item for item in catalog["bundles"]}
    if args.bundles and not args.origin:
        parser.error("--origin is required with bundles")
    for bundle in args.bundles:
        item = entry(bundle, args.origin)
        entries[(item["dataset"], item["dtype"])] = item
    license_of = licenses()
    for item in entries.values():
        if item["dataset"] not in license_of:
            raise ValueError(f"no task runs dataset {item['dataset']}")
        files = item.pop("files")
        item.update(license=license_of[item["dataset"]], files=files)
    download = catalog.get("download")
    if args.download_base:
        if not args.download_base.startswith("https://") or not args.download_base.endswith("/"):
            parser.error("--download-base is an https URL ending in /")
        download = {"baseURL": args.download_base}
    catalog = {"format": FORMAT, **({"download": download} if download else {}),
               "bundles": [entries[key] for key in sorted(entries)]}
    args.catalog.write_text(json.dumps(catalog, indent=1) + "\n")
    print(f"{args.catalog}: {len(catalog['bundles'])} bundles")


if __name__ == "__main__":
    main()
