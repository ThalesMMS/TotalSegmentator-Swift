#!/usr/bin/env python3
"""Publish the converted MLX bundles of the open tasks to ThalesMMS/TotalSegmentator-MLX (Isis issue #2762).

Every dataset a supported task of the catalog runs, including crop models and the vertebral-body refinement, is
published once per precision, unless `--defer` leaves it out with a reason. Before anything leaves the Mac, each bundle must match its entry in `ModelBundles.json`, the catalog the app trusts, file by file, pass the
app's own model store (`ts-mlx-volume-validate --store-check`, built after the bundles were registered), and have
a passing equivalence report (`validation/mlx/conversion/<dataset>-<dtype>-equivalence.json`) of the same
manifest. The script refuses otherwise.

    python3 tools/publish_mlx_bundles.py --repo-dir <clone of TotalSegmentator-MLX>            # files only
    python3 tools/publish_mlx_bundles.py --repo-dir <clone> --publish                        # commit, release
    python3 tools/publish_mlx_bundles.py --repo-dir <clone> --verify-download REPORT.json    # clean download

The repository holds README.md, LICENSE, NOTICE and index.json. The release `models-<date>-<upstream>` holds
each bundle file as the asset `<dataset>-<dtype>-<file>`, and index.json. Publishing again the same catalog
changes nothing: an asset already there must have the same size and SHA-256, or the script stops.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request

PACKAGE = Path(__file__).resolve().parent.parent
RESOURCES = PACKAGE / "Sources/TotalSegmentatorCore/Resources"
TEMPLATES = Path(__file__).resolve().parent / "model_repository"
REPOSITORY = "ThalesMMS/TotalSegmentator-MLX"
FORMAT = "totalsegmentator-mlx-index-v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def identity(files: dict) -> str:
    """`ModelBundleCatalog.Entry.identity`: SHA-256 over the sorted names and their hashes."""
    text = "".join(f"{name}\n{files[name]['sha256']}\n" for name in sorted(files))
    return hashlib.sha256(text.encode()).hexdigest()


def uses(catalog: dict) -> dict[int, list[dict]]:
    """For each dataset, the supported tasks, profiles and roles that run it."""
    result: dict[int, list[dict]] = {}
    for record in catalog["tasks"]:
        if record["availability"]["status"] != "supported" or record["license"] != "open":
            continue
        for profile, settings in record["profiles"].items():
            for dataset in settings["datasets"]:
                result.setdefault(dataset, []).append({"task": record["task"], "profile": profile, "role": "model"})
        crop = record.get("crop") or {}
        if crop.get("model", {}).get("dataset"):
            result.setdefault(crop["model"]["dataset"], []).append({"task": record["task"], "role": "crop"})
        refinement = (record.get("postprocessing") or {}).get("vertebraeBodyRefinement")
        if refinement:
            result.setdefault(refinement["dataset"], []).append({"task": record["task"], "role": "refinement"})
    return result


def bundle_record(dataset: int, dtype: str, bundles_root: Path, trusted: dict, catalog: dict, pins: dict,
                  tag: str, roles: list[dict]) -> tuple[dict, Path]:
    bundle = bundles_root / f"{dataset}-{dtype}"
    entry = trusted.get((dataset, dtype))
    if entry is None or entry.get("origin") != "hosted":
        sys.exit(f"{dataset}-{dtype} is not hosted in ModelBundles.json; register it after reviewing its report")
    for name, expected in entry["files"].items():
        path = bundle / name
        if not path.is_file() or path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
            sys.exit(f"{path} does not match ModelBundles.json")
    manifest = json.loads((bundle / "mlx-manifest.json").read_text())
    report_path = PACKAGE / f"validation/mlx/conversion/{dataset}-{dtype}-equivalence.json"
    if not report_path.is_file():
        sys.exit(f"No equivalence report for {dataset}-{dtype}")
    report = json.loads(report_path.read_text())
    if not report["passed"] or report["manifestSHA256"] != entry["files"]["mlx-manifest.json"]["sha256"]:
        sys.exit(f"The equivalence report of {dataset}-{dtype} did not pass or is of another manifest")
    source = catalog["datasets"][str(dataset)]
    files = []
    for name in sorted(entry["files"]):
        asset = f"{dataset}-{dtype}-{name}"
        files.append({"name": name, "asset": asset, "bytes": entry["files"][name]["bytes"],
                      "sha256": entry["files"][name]["sha256"],
                      "url": f"https://github.com/{REPOSITORY}/releases/download/{tag}/{asset}"})
    record = {
        "dataset": dataset, "datasetName": manifest["datasetName"], "dtype": dtype,
        "configuration": manifest["configuration"], "trainer": manifest["trainer"],
        "folds": [fold["fold"] for fold in manifest["folds"]], "usedBy": roles,
        "identity": identity(entry["files"]), "bytes": sum(item["bytes"] for item in files), "files": files,
        "source": {"url": source["url"], "release": source["release"],
                   "archiveSHA256": pins[str(dataset)]["archiveSHA256"]},
        "equivalence": {
            "report": f"TotalSegmentator-Swift/validation/mlx/conversion/{report_path.name}",
            "reference": report["reference"]["backend"], "passed": report["passed"],
            "folds": [{"fold": fold["fold"], "patchMaxAbsoluteError": fold["patch"]["maxAbsoluteError"],
                       "agreement": fold["volume"]["agreement"],
                       "minimumEligibleDice": fold["volume"]["minimumEligibleDice"]} for fold in report["folds"]],
        },
    }
    return record, bundle


def build(bundles_root: Path, dtype: str, date: str, deferred: dict[int, str]) -> tuple[dict, dict[str, Path]]:
    catalog = json.loads((RESOURCES / "TaskCatalog.json").read_text())
    trusted_catalog = json.loads((RESOURCES / "ModelBundles.json").read_text())
    trusted = {(item["dataset"], item["dtype"]): item for item in trusted_catalog["bundles"]}
    pins = json.loads((Path(__file__).resolve().parent / "mlx_source_pins.json").read_text())
    upstream = catalog["upstream"]
    tag = f"models-{date}-{upstream['commit'][:7]}"
    base = f"https://github.com/{REPOSITORY}/releases/download/{tag}/"
    if trusted_catalog.get("download", {}).get("baseURL") != base:
        sys.exit(f"ModelBundles.json must download from {base}: register with --download-base {base}")
    records, assets = [], {}
    for dataset, roles in sorted(uses(catalog).items()):
        if dataset in deferred:
            continue
        record, bundle = bundle_record(dataset, dtype, bundles_root, trusted, catalog, pins, tag, roles)
        records.append(record)
        for item in record["files"]:
            assets[item["asset"]] = bundle / item["name"]
    index = {
        "format": FORMAT, "release": tag, "license": "Apache-2.0",
        "upstream": {"repository": upstream["repository"], "commit": upstream["commit"],
                     "describe": upstream["describe"]},
        "trust": "The Isis app accepts a bundle only when every file matches its own compiled catalog "
                 "(ModelBundles.json); this index only says where to download.",
        "clinicalValidation": False,
        "deferred": [{"dataset": dataset, "reason": reason} for dataset, reason in sorted(deferred.items())],
        "bundles": records,
    }
    return index, assets


def store_check(validator: Path, bundles: list[Path]) -> None:
    """Every bundle through `MLXModelStore.bundledModel(at:)`, as the app validates a model."""
    if not validator.is_file():
        sys.exit(f"Build the Release ts-mlx-volume-validate first: {validator}")
    output = subprocess.run([str(validator), "--store-check", *map(str, bundles)], capture_output=True, text=True)
    accepted = [line for line in output.stdout.splitlines() if line.startswith("store-accepted ")]
    if output.returncode != 0 or len(accepted) != len(bundles):
        sys.exit(f"The model store refused a bundle:\n{output.stdout}{output.stderr}")


def write_repository(directory: Path, index: dict, assets: dict[str, Path]) -> None:
    (directory / "index.json").write_text(json.dumps(index, indent=1, sort_keys=True) + "\n")
    shutil.copyfile(TEMPLATES / "NOTICE", directory / "NOTICE")
    # Every bundle carries the upstream license unchanged, so the repository takes it from the first one.
    license_file = next(path for name, path in sorted(assets.items()) if name.endswith("-LICENSE-TotalSegmentator.txt"))
    shutil.copyfile(license_file, directory / "LICENSE")
    rows = "\n".join(
        f"| {record['dataset']} | {record['datasetName']} | "
        f"{', '.join(sorted({use['task'] for use in record['usedBy']}))} | {record['dtype']} | "
        f"{record['bytes'] / 1_048_576:.1f} MiB |" for record in index["bundles"])
    readme = (TEMPLATES / "README.md").read_text().replace("{{RELEASE}}", index["release"]) \
        .replace("{{UPSTREAM}}", index["upstream"]["commit"]).replace("{{BUNDLES}}", rows)
    (directory / "README.md").write_text(readme)


def run(*command: str, cwd: Path | None = None, capture: bool = False) -> str:
    result = subprocess.run(command, cwd=cwd, check=True, text=True, capture_output=capture)
    return result.stdout if capture else ""


def publish(directory: Path, index: dict, assets: dict[str, Path]) -> None:
    run("git", "add", "README.md", "LICENSE", "NOTICE", "index.json", cwd=directory)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=directory).returncode != 0:
        run("git", "commit", "-q", "-m", f"Index the bundles of {index['release']}", cwd=directory)
        run("git", "push", "-q", "origin", "HEAD:main", cwd=directory)
    tag = index["release"]
    existing = subprocess.run(["gh", "release", "view", tag, "-R", REPOSITORY], capture_output=True)
    if existing.returncode != 0:
        run("gh", "release", "create", tag, "-R", REPOSITORY, "--target", "main", "--title", tag, "--notes",
            f"MLX bundles of the open TotalSegmentator tasks at upstream {index['upstream']['commit'][:7]}. "
            "Each file is an asset named <dataset>-<dtype>-<file>; index.json lists sizes, SHA-256 and "
            "equivalence summaries. Not a clinically validated product.")
    listed = json.loads(run("gh", "api", "--paginate", f"repos/{REPOSITORY}/releases/tags/{tag}", capture=True))
    present = {asset["name"]: asset for asset in listed["assets"]}
    with tempfile.TemporaryDirectory() as staging:
        index_path = Path(staging) / "index.json"
        index_path.write_text((directory / "index.json").read_text())
        wanted = {**assets, "index.json": index_path}
        for name, path in sorted(wanted.items()):
            expected = sha256(path)
            if name in present:
                asset = present[name]
                if asset["size"] != path.stat().st_size or asset.get("digest") != f"sha256:{expected}":
                    sys.exit(f"The release already has a different {name}; publish a new release instead")
                continue
            link = Path(staging) / name
            if link != path:
                link.symlink_to(path.resolve())
            run("gh", "release", "upload", tag, str(link), "-R", REPOSITORY)
            print(f"uploaded {name}", flush=True)


def verify_download(index: dict, report_path: Path) -> None:
    """Downloads every asset of the index from its public URL into an empty directory and checks it against the
    app's catalog."""
    trusted_catalog = json.loads((RESOURCES / "ModelBundles.json").read_text())
    trusted = {(item["dataset"], item["dtype"]): item for item in trusted_catalog["bundles"]}
    results, total = [], 0
    with tempfile.TemporaryDirectory() as directory:
        for record in index["bundles"]:
            entry = trusted[(record["dataset"], record["dtype"])]
            for item in record["files"]:
                path = Path(directory) / item["asset"]
                urllib.request.urlretrieve(item["url"], path)
                actual = sha256(path)
                total += path.stat().st_size
                results.append({"asset": item["asset"], "bytes": path.stat().st_size, "sha256": actual,
                                "matchesAppCatalog": actual == entry["files"][item["name"]]["sha256"]})
                path.unlink()
    report = {"format": "totalsegmentator-mlx-download-verification-v1", "release": index["release"],
              "assets": len(results), "bytes": total,
              "allMatchAppCatalog": all(item["matchesAppCatalog"] for item in results), "files": results}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    if not report["allMatchAppCatalog"]:
        sys.exit("A downloaded file does not match the app's catalog")
    print(f"{len(results)} assets, {total / 1_048_576:.1f} MiB, all match the app's catalog")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-dir", type=Path, required=True, help="Clone of ThalesMMS/TotalSegmentator-MLX")
    parser.add_argument("--bundles-root", type=Path, default=PACKAGE / ".mlx-models/v2")
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    parser.add_argument("--defer", action="append", default=[], metavar="DATASET=REASON",
                        help="A dataset of a supported task left out of this release, with the reason")
    parser.add_argument("--validator", type=Path, default=PACKAGE / "Build/Products/Release/ts-mlx-volume-validate")
    parser.add_argument("--date", required=True, help="Release date, YYYY-MM-DD, part of the tag")
    parser.add_argument("--publish", action="store_true", help="Commit the repository files and upload the release")
    parser.add_argument("--verify-download", type=Path, metavar="REPORT",
                        help="Download every asset of the release and write the verification report")
    args = parser.parse_args()
    deferred = {int(item.split("=", 1)[0]): item.split("=", 1)[1] for item in args.defer}
    index, assets = build(args.bundles_root, args.dtype, args.date, deferred)
    store_check(args.validator, sorted({path.parent for path in assets.values()}))
    write_repository(args.repo_dir, index, assets)
    print(f"{index['release']}: {len(index['bundles'])} bundles, {len(assets)} files, "
          f"{sum(path.stat().st_size for path in assets.values()) / 1_048_576:.1f} MiB")
    if args.publish:
        publish(args.repo_dir, index, assets)
    if args.verify_download:
        verify_download(index, args.verify_download)


if __name__ == "__main__":
    main()
