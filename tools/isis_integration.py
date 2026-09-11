#!/usr/bin/env python3
"""Export and recreate the local Isis native MLX integration without changing Git's index."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import tempfile

BASE = "724873fde543b75143788cc93dab2762e3e88ac9"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INTEGRATION = ROOT / "integration"
PATCH_NAME = "isis-native-mlx.patch"
MANIFEST_NAME = "isis-native-mlx.json"
EXCLUDED_PARTS = {".git", ".codex", ".build", ".swiftpm", ".native-build", ".mlx-models",
                  ".mlx-validation", "DerivedData", "build", "__pycache__", ".cache", "private"}
INPUT_SUFFIXES = (".dcm", ".dicom", ".nii", ".nii.gz", ".zip", ".f32", ".u8", ".u16",
                  ".safetensors", ".pth", ".pt", ".npy", ".npz")
# Tiny, reviewed synthetic fixtures required by the existing native lab tests.
SYNTHETIC = {
    "DICOM/synthetic/0.dcm": "3e95cc3ae6a73910b6576c507cee0073450698aa39d8411b5a2f83ede696ab81",
    "DICOM/synthetic/1.dcm": "6fe990ca824553fed0d2fa3f739aad6c73a3278b8fa5597a0ab3973fd5ed7dd4",
    "DICOM/synthetic/2.dcm": "dc75f7a2987db30ffafbe9ac83ed989986b190c4160623ea34109edcfd9db49c",
    "input.nii.gz": "0897bdab80bce3920259c568e62936a366f2321f9bca081532dbb2a104fb8833",
    "model/fold_0/weights.safetensors": "3d1b49b3680ed59987d3761fda816453c83af1251eab80a0800731da87f348f5",
    "dicom-model/fold_0/weights.safetensors": "3d1b49b3680ed59987d3761fda816453c83af1251eab80a0800731da87f348f5",
    "technical-volume-model/fold_0/weights.safetensors": "3d1b49b3680ed59987d3761fda816453c83af1251eab80a0800731da87f348f5",
}
SYNTHETIC = {"Tools/NativeSegmentation/Fixtures/" + name: digest for name, digest in SYNTHETIC.items()}
LICENSE_MATERIALS = {
    "mlx/LICENSE": "ccfab7ccb2ea306f71531c8ca77bb55507606cd90768b1e32b8b52ab5b48cf01",
    "mlx/ACKNOWLEDGMENTS.md": "fbf1078b24ca057b31fef9297390bbe96e001258ecf4c0b108394c764e607799",
    "mlx-c/LICENSE": "44326a4ea062241ae6fc26ee2ec90bdc81af7eb7b9d3966181b733fa69d42057",
    "metal-cpp/LICENSE.txt": "f4e92c7fe2aa066e294c0da9d08683dc9fb741ee6e6debbfad99a0c96e07c1f2",
    "fmt/LICENSE": "07580f2a3b35709ce703d523f447b242f6dfec7582a8c0df102c7fa2849375f8",
    "json/LICENSE.MIT": "86b998c792894ccb911a1cb7994f7a9652894e7a094c0b5e45be2f553f45cf14",
}
LICENSE_MATERIALS = {"Docs/Licenses/MLX/" + name: digest for name, digest in LICENSE_MATERIALS.items()}


def run(command, *, cwd=None, valid=(0,)):
    result = subprocess.run(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode not in valid:
        raise ValueError(result.stderr.decode(errors="replace").strip() or f"Command failed: {command[0]}")
    return result.stdout


def git(source, *arguments, valid=(0,)):
    return run(["git", "-c", "core.quotePath=false", "-C", str(source), *arguments], valid=valid)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def names(data):
    return [name.decode("utf-8") for name in data.split(b"\0") if name]


def safe_path(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Invalid patch path: {name}")
    return path


def excluded(name):
    path = safe_path(name)
    return (bool(set(path.parts) & EXCLUDED_PARTS) or path.name == ".DS_Store"
            or (name.lower().endswith(INPUT_SUFFIXES) and name not in SYNTHETIC))


def file_record(root, name):
    path = root / name
    if path.is_symlink():
        raise ValueError(f"Changed symlinks are not supported: {name}")
    if not path.exists():
        return {"path": name, "sha256": None, "executable": False}
    if not path.is_file():
        raise ValueError(f"Expected a regular source file: {name}")
    sha = digest(path)
    if name in SYNTHETIC and sha != SYNTHETIC[name]:
        raise ValueError(f"Synthetic fixture changed; refusing to package medical input: {name}")
    if name in LICENSE_MATERIALS and sha != LICENSE_MATERIALS[name]:
        raise ValueError(f"Pinned MLX license material changed: {name}")
    return {"path": name, "sha256": sha, "executable": bool(path.stat().st_mode & 0o111)}


def check_base(source):
    actual = git(source, "rev-parse", BASE + "^{commit}").decode().strip()
    if actual != BASE:
        raise ValueError("The original Isis repository does not contain the pinned base commit")


def archive(source, destination):
    check_base(source)
    with tempfile.TemporaryDirectory(prefix="isis-archive-") as temporary:
        tar = Path(temporary) / "base.tar"
        git(source, "archive", "--format=tar", "--output=" + str(tar), BASE)
        with tarfile.open(tar) as contents:
            contents.extractall(destination, filter="data")


def apply_and_verify(destination, patch, manifest):
    run(["git", "apply", "--check", "--binary", str(patch)], cwd=destination)
    run(["git", "apply", "--binary", str(patch)], cwd=destination)
    for expected in manifest["files"]:
        if file_record(destination, expected["path"]) != expected:
            raise ValueError(f"Applied file differs from the exported snapshot: {expected['path']}")


def read_integration(directory):
    manifest = json.loads((directory / MANIFEST_NAME).read_text())
    patch = directory / PATCH_NAME
    if manifest.get("format") != "isis-native-mlx-patch-v1" or manifest.get("baseCommit") != BASE:
        raise ValueError("Unsupported integration manifest or base commit")
    if digest(patch) != manifest.get("patchSHA256"):
        raise ValueError("Integration patch SHA-256 does not match its manifest")
    for entry in manifest["files"]:
        if excluded(entry["path"]):
            raise ValueError(f"Excluded path in integration manifest: {entry['path']}")
    return patch, manifest


def export(source, output):
    source = source.resolve()
    check_base(source)
    changed = names(git(source, "diff", "--no-renames", "--name-only", "-z", BASE, "--"))
    tracked = [name for name in changed if not excluded(name)]
    untracked = names(git(source, "ls-files", "--others", "--exclude-standard", "-z", "--",
                          "Packages/Sources", "Packages/Tests"))
    untracked = [name for name in untracked if name.endswith(".swift") and not excluded(name)]
    notices = names(git(source, "ls-files", "--others", "--exclude-standard", "-z", "--", "Docs/Licenses/MLX"))
    notices = [name for name in notices if name in LICENSE_MATERIALS]
    selected = sorted(set(tracked + untracked + notices))
    if not selected:
        raise ValueError("No source changes to export")
    # This reads the working tree, including staged additions; no add/reset/index operation occurs.
    patch = git(source, "diff", "--binary", "--full-index", "--no-renames", "--no-ext-diff",
                "--no-textconv", BASE, "--", *tracked) if tracked else b""
    for name in sorted(untracked + notices):
        patch += git(source, "diff", "--no-index", "--binary", "--full-index", "--no-ext-diff",
                     "--no-textconv", "--", "/dev/null", name, valid=(0, 1))
    manifest = {
        "format": "isis-native-mlx-patch-v1", "baseCommit": BASE,
        "sourceHead": git(source, "rev-parse", "HEAD").decode().strip(),
        "patchSHA256": hashlib.sha256(patch).hexdigest(),
        "files": [file_record(source, name) for name in selected],
        "excludedTrackedPaths": sorted(set(changed) - set(tracked)),
        "includedUntrackedSwiftPaths": sorted(untracked),
        "includedUntrackedLicensePaths": sorted(notices),
        "coreDependency": "../../TotalSegmentator-Swift",
        "mlxDependency": "../../TotalSegmentator-Swift/MLX",
    }
    # Validate a complete archive before publishing either output. Concurrent edits cause failure.
    with tempfile.TemporaryDirectory(prefix="isis-export-") as temporary:
        temporary = Path(temporary)
        patch_file = temporary / PATCH_NAME
        patch_file.write_bytes(patch)
        checkout = temporary / "checkout"
        checkout.mkdir()
        archive(source, checkout)
        apply_and_verify(checkout, patch_file, manifest)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".isis-export-", dir=output) as temporary:
        temporary = Path(temporary)
        (temporary / PATCH_NAME).write_bytes(patch)
        (temporary / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        for name in (PATCH_NAME, MANIFEST_NAME):
            os.replace(temporary / name, output / name)
    return {"exportedFiles": len(selected), "patchSHA256": manifest["patchSHA256"], "archiveApplyVerified": True}


def verify(source, integration):
    patch, manifest = read_integration(integration)
    with tempfile.TemporaryDirectory(prefix="isis-verify-") as temporary:
        archive(source, Path(temporary))
        apply_and_verify(Path(temporary), patch, manifest)
    return {"verifiedFiles": len(manifest["files"]), "patchSHA256": manifest["patchSHA256"]}


def create(source, destination, integration):
    if destination.exists() or destination.is_symlink():
        raise ValueError("Destination already exists; choose a new directory")
    core = destination.parent / "TotalSegmentator-Swift"
    if not (core / "Package.swift").is_file() or not (core / "MLX/Package.swift").is_file():
        raise ValueError("Destination must be beside TotalSegmentator-Swift, containing Package.swift and MLX/Package.swift")
    patch, manifest = read_integration(integration)
    check_base(source)
    destination.mkdir()  # Atomic refusal if another process creates this path meanwhile.
    try:
        archive(source, destination)
        apply_and_verify(destination, patch, manifest)
    except BaseException:
        shutil.rmtree(destination)
        raise
    return {"created": str(destination), "baseCommit": BASE, "verifiedFiles": len(manifest["files"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    exporter = commands.add_parser("export", help="Snapshot the modified fork; leave its index unchanged")
    exporter.add_argument("--source-fork", type=Path, default=ROOT.parent / "Isis-DICOM-Viewer-TotalSegmentator-Swift")
    exporter.add_argument("--output", type=Path, default=DEFAULT_INTEGRATION)
    for name in ("verify", "create"):
        command = commands.add_parser(name)
        command.add_argument("--source-original", type=Path, default=ROOT.parent / "Isis-DICOM-Viewer")
        command.add_argument("--integration", type=Path, default=DEFAULT_INTEGRATION)
        if name == "create":
            command.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "export":
            result = export(args.source_fork, args.output.resolve())
        elif args.command == "verify":
            result = verify(args.source_original.resolve(), args.integration.resolve())
        else:
            result = create(args.source_original.resolve(), args.destination.absolute(), args.integration.resolve())
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, tarfile.TarError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
