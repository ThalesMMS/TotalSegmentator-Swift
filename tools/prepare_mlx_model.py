#!/usr/bin/env python3
"""Convert an official TotalSegmentator dataset from the task catalog for native MLX inference.

This offline tool never imports a trainer from checkpoint metadata. It admits
only upstream archives and files whose SHA-256 is pinned in
`mlx_source_pins.json`, loads the checkpoints with the restricted PyTorch
loader, and refuses datasets the catalog marks licensed or unpublished and
architectures the MLX backend does not run.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import urllib.request
import zipfile

import numpy as np
import torch
from safetensors.numpy import load_file, save_file

from checkpoint_metadata import architecture_specification, canonicalize_weights
from nnunet_plan import resolve_configuration, translate_plan

PACKAGE = Path(__file__).resolve().parent.parent
CATALOG = PACKAGE / "Sources/TotalSegmentatorCore/Resources/TaskCatalog.json"
PINS = Path(__file__).resolve().parent / "mlx_source_pins.json"
LICENSE = PACKAGE.parent.parent / "TotalSegmentator/LICENSE"
FORMAT = "ts-mlx-bundle-v2"
MLX_PORT_COMMIT = "aa64d4c0b78ad4cd93bdf83bd9fb04ba23cba1af"
LICENSE_SHA256 = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
# numpy constructors the training logs of official checkpoints embed. Anything
# else in a checkpoint's pickle stops the conversion before it is loaded.
SAFE_GLOBALS = {
    "numpy.core.multiarray.scalar": (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
    # The same constructor as pickled by NumPy 2 (Dataset803).
    "numpy._core.multiarray.scalar": np._core.multiarray.scalar,
    "numpy.dtype": np.dtype,
    "numpy.dtypes.Float32DType": np.dtypes.Float32DType,
    "numpy.dtypes.Float64DType": np.dtypes.Float64DType,
}

# The bundled total/fast model, which the bounded reference tools still study.
DATASET297 = 297
TRAINER = "nnUNetTrainer_4000epochs_NoMirroring"
MODEL_DIR = f"Dataset297_TotalSegmentator_total_3mm_1559subj/{TRAINER}__nnUNetPlans__3d_fullres"
UPSTREAM_COMMIT = "a0d35d5996a9c096caed4184cededdbf2ede5268"
RAW_BASE = f"https://raw.githubusercontent.com/wasserth/TotalSegmentator/{UPSTREAM_COMMIT}"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def verify_file(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {Path(path).name}: {actual}")


def download(url, path, expected):
    """Downloads `url` to `path` once; `expected` None only measures it."""
    path = Path(path)
    if path.exists():
        if expected is not None:
            verify_file(path, expected)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open("xb") as output:
            shutil.copyfileobj(response, output)
        if expected is not None:
            verify_file(temporary, expected)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def catalog_source(dataset, catalog_path=CATALOG):
    """What the catalog says about `dataset`: weights, trainer, plans, configuration, folds and its tasks."""
    catalog = json.loads(Path(catalog_path).read_text())
    weights = catalog["datasets"].get(str(dataset))
    if weights is None:
        raise ValueError(f"Dataset {dataset} is not in the task catalog")
    uses = [(record, name, profile) for record in catalog["tasks"]
            for name, profile in record.get("profiles", {}).items() if dataset in profile["datasets"]]
    if not uses:
        raise ValueError(f"No task of the catalog runs dataset {dataset}")
    licensed = sorted({record["task"] for record, _, _ in uses if record["license"] == "licensed"})
    if licensed:
        raise ValueError(f"Dataset {dataset} belongs to licensed tasks ({', '.join(licensed)}); it is not converted")
    if not any(record["availability"]["status"] == "supported" for record, _, _ in uses):
        raise ValueError(f"Dataset {dataset} belongs only to excluded tasks")
    if weights["url"] is None:
        raise ValueError(f"Dataset {dataset} has no published weights")
    keys = ("trainer", "plans", "configuration", "folds", "step", "resample")
    settings = {tuple(json.dumps(profile[key]) for key in keys) for _, _, profile in uses}
    if len(settings) != 1:
        raise ValueError(f"The tasks that run dataset {dataset} disagree on its model settings")
    _, _, profile = uses[0]
    return {
        "dataset": dataset, "folder": weights["folder"], "url": weights["url"], "release": weights["release"],
        **{key: profile[key] for key in keys},
        "tasks": [{"task": record["task"], "profile": name} for record, name, _ in uses],
        "catalog": {"format": catalog["format"], "upstreamCommit": catalog["upstream"]["commit"]},
    }


def model_directory(source):
    return f"{source['folder']}/{source['trainer']}__{source['plans']}__{source['configuration']}"


def folds_in(names, source):
    """The folds to convert: the listed ones, or every `fold_N` of the archive for `all`."""
    prefix = model_directory(source) + "/"
    found = sorted({int(match.group(1)) for name in names
                    if (match := re.fullmatch(re.escape(prefix) + r"fold_(\d+)/checkpoint_final\.pth", name))})
    if source["folds"] == "all":
        if not found:
            raise ValueError(f"The archive has no fold of {model_directory(source)}")
        return found
    missing = sorted(set(source["folds"]) - set(found))
    if missing:
        raise ValueError(f"The archive lacks folds {missing}")
    return list(source["folds"])


def load_pins():
    return json.loads(PINS.read_text()) if PINS.exists() else {}


def fetch_source(dataset, cache, *, pin=False, download_missing=False, catalog_path=CATALOG):
    """Verifies the pinned archive and extracts only its plans, dataset and checkpoints.

    The first conversion of a dataset measures the hashes, which `record_pin` keeps once
    the conversion succeeds. After that, any difference aborts.
    """
    source = catalog_source(dataset, catalog_path)
    cache = Path(cache)
    pins = load_pins()
    pinned = pins.get(str(dataset))
    if pinned is None and not pin:
        raise ValueError(f"Dataset {dataset} has no pinned hashes; review the archive and convert with --pin")
    archive = cache / f"{source['folder']}.zip"
    if download_missing:
        download(source["url"], archive, pinned and pinned["archiveSHA256"])
    if not archive.exists():
        raise FileNotFoundError(f"{archive} is missing; pass --download")
    if pinned is not None:
        verify_file(archive, pinned["archiveSHA256"])
    directory = model_directory(source)
    with zipfile.ZipFile(archive) as container:
        folds = folds_in(container.namelist(), source)
        relatives = ["plans.json", "dataset.json", *(f"fold_{fold}/checkpoint_final.pth" for fold in folds)]
        output = cache / directory
        for relative in relatives:
            path = output / relative
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as stream:
                    stream.write(container.read(f"{directory}/{relative}"))
    measured = {"archiveSHA256": sha256(archive),
                "files": {relative: sha256(output / relative) for relative in relatives}}
    if pinned is not None and measured != pinned:
        raise ValueError(f"Dataset {dataset} does not match its pinned hashes")
    return source, output, folds, measured


def record_pin(dataset, measured):
    pins = load_pins()
    if str(dataset) in pins:
        return
    pins[str(dataset)] = measured
    PINS.write_text(json.dumps(dict(sorted(pins.items(), key=lambda item: int(item[0]))), indent=2) + "\n")


def load_checkpoint(path, expected_sha256, *, trainer, configuration):
    verify_file(path, expected_sha256)
    found = set(torch.serialization.get_unsafe_globals_in_checkpoint(path))
    if found - set(SAFE_GLOBALS):
        raise ValueError(f"Unexpected pickle globals in the checkpoint: {sorted(found - set(SAFE_GLOBALS))}")
    # The dtype classes are rebuilt through `numpy.dtype`, so all reviewed constructors stay admitted.
    with torch.serialization.safe_globals(list(SAFE_GLOBALS.values())):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("trainer_name") != trainer:
        raise ValueError("Unexpected trainer")
    if checkpoint.get("init_args", {}).get("configuration") != configuration:
        raise ValueError("Unexpected configuration")
    return checkpoint, sorted(found)


def load_official_checkpoint(path):
    """The bundled Dataset297 fold 0, for the bounded reference tools."""
    pinned = load_pins()[str(DATASET297)]["files"]["fold_0/checkpoint_final.pth"]
    checkpoint, _ = load_checkpoint(path, pinned, trainer=TRAINER, configuration="3d_fullres")
    return checkpoint


def require_mlx_backend(spec):
    """Refuses what the MLX PlainConvUNet does not run, before anything is written."""
    unsupported = []
    if spec["architecture"] != "PlainConvUNet":
        unsupported.append(f"architecture {spec['architecture']}")
    if spec["input_channels"] != 1:
        unsupported.append(f"{spec['input_channels']} input channels")
    if spec["norm"] != "instance" or not spec["norm_affine"]:
        unsupported.append(f"{spec['norm']} normalization without affine parameters" if spec["norm"] == "instance"
                           else f"{spec['norm']} normalization")
    if spec["nonlinearity"] != "leaky_relu":
        unsupported.append(f"nonlinearity {spec['nonlinearity']}")
    if spec["nonlin_first"]:
        unsupported.append("activation before normalization")
    if not spec["conv_bias"]:
        unsupported.append("convolutions without bias")
    if unsupported:
        raise NotImplementedError("The MLX backend does not run this model: " + "; ".join(unsupported))


def tensor_layout(name, array):
    if array.ndim != 5:
        return np.ascontiguousarray(array), None
    permutation = (1, 2, 3, 4, 0) if name.startswith("decoder.transpconvs.") else (0, 2, 3, 4, 1)
    return np.ascontiguousarray(array.transpose(permutation)), list(permutation)


def expected_shapes(spec, *, include_training_heads=False):
    """Expected PyTorch shapes, independent of checkpoint keys and data."""
    result = {}
    features = spec["features_per_stage"]

    def block(prefix, incoming, outgoing, kernel):
        result[prefix + ".conv.weight"] = [outgoing, incoming, *kernel]
        for suffix in ("conv.bias", "norm.weight", "norm.bias"):
            result[prefix + "." + suffix] = [outgoing]

    incoming = spec["input_channels"]
    for stage, outgoing in enumerate(features):
        for index in range(spec["n_conv_per_stage"][stage]):
            block(f"encoder.stages.{stage}.0.convs.{index}", incoming, outgoing, spec["kernel_sizes"][stage])
            incoming = outgoing
    for stage, outgoing in enumerate(reversed(features[:-1])):
        result[f"decoder.transpconvs.{stage}.weight"] = [incoming, outgoing, *spec["strides"][-1-stage]]
        result[f"decoder.transpconvs.{stage}.bias"] = [outgoing]
        incoming = outgoing * 2
        for index in range(spec["n_conv_per_stage_decoder"][stage]):
            block(f"decoder.stages.{stage}.convs.{index}", incoming, outgoing, spec["kernel_sizes"][-2-stage])
            incoming = outgoing
        if include_training_heads or stage == len(features) - 2:
            result[f"decoder.seg_layers.{stage}.weight"] = [spec["num_classes"], outgoing, 1, 1, 1]
            result[f"decoder.seg_layers.{stage}.bias"] = [spec["num_classes"]]
    return result


def validate_state(state, spec):
    expected = expected_shapes(spec, include_training_heads=True)
    if set(state) != set(expected):
        raise ValueError(f"Unexpected tensor keys: missing={sorted(set(expected)-set(state))}, "
                         f"extra={sorted(set(state)-set(expected))}")
    for name, shape in expected.items():
        value = state[name]
        if list(value.shape) != shape or value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError(f"Invalid tensor shape/dtype/values: {name}")


def model_specification(plans, dataset_json, configuration):
    """Architecture and preprocessing of `configuration`, refused before any output when MLX cannot run it."""
    config = resolve_configuration(plans, configuration)
    labels = dataset_json["labels"]
    channels = dataset_json.get("channel_names", dataset_json.get("modality", {}))
    spec = architecture_specification(config, len(channels), len(labels))
    require_mlx_backend(spec)
    return config, spec


def convert_fold(checkpoint, spec, dtype):
    state, deduplication = canonicalize_weights(checkpoint["network_weights"], spec)
    validate_state(state, spec)
    inference_keys = expected_shapes(spec)
    converted, provenance = {}, {}
    for name in sorted(inference_keys):
        original = state[name].numpy()
        channels_last, permutation = tensor_layout(name, original)
        value = channels_last.astype(dtype)
        if not np.isfinite(value).all():
            raise ValueError(f"Conversion overflow: {name}")
        converted[name] = value
        provenance[name] = {"sourceTensor": name, "sourceShape": list(original.shape),
                            "sourceDType": "float32", "shape": list(value.shape), "dtype": dtype,
                            "permutation": permutation,
                            "sourceTensorSHA256": hashlib.sha256(original.tobytes()).hexdigest(),
                            "tensorSHA256": hashlib.sha256(value.tobytes()).hexdigest()}
    dropped = sorted(set(state) - set(inference_keys))
    return converted, provenance, dropped, deduplication


def notice(source, folds):
    uses = ", ".join(f"{use['task']} {use['profile']}" for use in source["tasks"])
    return (f"TotalSegmentator {source['folder']}, {source['configuration']}, folds {', '.join(map(str, folds))}.\n"
            f"Used by the task(s): {uses}.\n"
            "Original weights: Jakob Wasserthal and TotalSegmentator contributors.\n"
            "TotalSegmentator code and the weights of its open tasks are offered under Apache-2.0; "
            "this is an open task, not a commercially licensed subtask.\n"
            f"Source: {source['url']} (release {source['release']}).\n"
            "Layout conversion follows the documented tensor permutations in shirtlessman/totalsegmentator-mlx.\n"
            f"Reference commit: {MLX_PORT_COMMIT}. No port source code is bundled.\n")


def export_model(source, directory, folds, measured, output, *, dtype, license_path=LICENSE):
    """Writes a v2 bundle to `output` atomically; nothing is left behind when a step fails."""
    directory, output = Path(directory), Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if dtype not in ("float32", "float16"):
        raise ValueError("Expected float32 or float16")
    for relative, expected in measured["files"].items():
        verify_file(directory / relative, expected)
    verify_file(license_path, LICENSE_SHA256)
    plans = json.loads((directory / "plans.json").read_text())
    dataset_json = json.loads((directory / "dataset.json").read_text())
    if plans.get("dataset_name") != source["folder"] or plans.get("plans_name", source["plans"]) != source["plans"]:
        raise ValueError(f"The plans do not describe {source['folder']} with {source['plans']}")
    config, spec = model_specification(plans, dataset_json, source["configuration"])
    preprocessing = translate_plan(plans, config, dataset_json, (), source["step"])

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".mlx-model-", dir=output.parent))
    try:
        fold_records = []
        safe_globals = set()
        for fold in folds:
            relative = f"fold_{fold}/checkpoint_final.pth"
            checkpoint, found = load_checkpoint(directory / relative, measured["files"][relative],
                                                trainer=source["trainer"], configuration=source["configuration"])
            safe_globals.update(found)
            converted, provenance, dropped, deduplication = convert_fold(checkpoint, spec, dtype)
            weights_file = f"weights-fold{fold}.safetensors"
            save_file(converted, str(stage / weights_file))
            restored = load_file(str(stage / weights_file))
            if set(restored) != set(converted) or any(not np.array_equal(restored[k], v)
                                                      for k, v in converted.items()):
                raise ValueError("Safetensors round-trip mismatch")
            mirroring = checkpoint.get("inference_allowed_mirroring_axes")
            fold_records.append({
                "fold": fold, "weightsFile": weights_file, "weightsSHA256": sha256(stage / weights_file),
                "sourceSHA256": measured["files"][relative],
                "checkpointMirrorAxes": list(mirroring) if mirroring is not None else [],
                "droppedTrainingHeads": dropped, **deduplication, "tensorProvenance": provenance})
            del checkpoint, converted, restored
        for filename in ("plans.json", "dataset.json"):
            shutil.copyfile(directory / filename, stage / filename)
        shutil.copyfile(license_path, stage / "LICENSE-TotalSegmentator.txt")
        (stage / "NOTICE.txt").write_text(notice(source, folds))
        resample = source["resample"]
        manifest = {
            "format": FORMAT, "dataset": source["dataset"], "datasetName": source["folder"],
            "tasks": source["tasks"], "catalog": source["catalog"],
            "trainer": source["trainer"], "plans": source["plans"], "configuration": source["configuration"],
            "architecture": {
                "name": spec["architecture"], "inputChannels": spec["input_channels"],
                "outputChannels": spec["num_classes"], "featuresPerStage": spec["features_per_stage"],
                "convolutionsPerStage": spec["n_conv_per_stage"],
                "convolutionsPerDecoderStage": spec["n_conv_per_stage_decoder"],
                "kernels": spec["kernel_sizes"], "strides": spec["strides"],
                "instanceNormEpsilon": spec["norm_epsilon"], "negativeSlope": spec["negative_slope"]},
            "patchSize": preprocessing["patch_size"], "dtype": dtype, "layout": "NDHWC", "convWeightLayout": "ODHWI",
            "canonicalOrientation": "RAS",
            "labels": {str(number): name for name, number in dataset_json["labels"].items()},
            "preprocessing": preprocessing,
            "outerResampling": None if resample is None else
                {"spacing": resample, "order": 1, "dtype": "int32", "restoreLabelsOrder": 0},
            # TotalSegmentator predicts without test-time mirroring, whatever the trainer allows.
            "slidingWindow": {"stepFraction": source["step"], "mirrorAxes": [], "gaussianSigmaScale": .125,
                              "gaussianMaximum": 10., "referenceGaussianDType": "float16",
                              "referenceAccumulationDType": "float16", "candidateAccumulationDType": "float32",
                              "gaussianZeroReplacement": "minimum_nonzero_after_float16_cast"},
            "folds": fold_records,
            "provenance": {"sourceURL": source["url"], "release": source["release"],
                           "archiveSHA256": measured["archiveSHA256"],
                           "sourceSHA256": {name: measured["files"][name] for name in ("plans.json", "dataset.json")},
                           "mlxPortReferenceCommit": MLX_PORT_COMMIT, "weightsOnlyLoader": True,
                           "safeGlobals": sorted(safe_globals)},
            "versions": {name: importlib.metadata.version(name) for name in
                         ("torch", "numpy", "safetensors", "mlx", "nnunetv2", "dynamic-network-architectures")},
            "clinicalValidation": False,
        }
        manifest["files"] = {path.name: sha256(path) for path in sorted(stage.iterdir())}
        write_json(stage / "mlx-manifest.json", manifest)
        if output.exists():
            raise FileExistsError(f"Output appeared during conversion: {output}")
        os.rename(stage, output)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=int, default=DATASET297, help="Dataset of the task catalog")
    parser.add_argument("--cache", type=Path, default=Path(".mlx-models/source"))
    parser.add_argument("--download", action="store_true", help="Download the upstream archive when missing")
    parser.add_argument("--pin", action="store_true",
                        help="Record the hashes of a dataset converted for the first time")
    parser.add_argument("--license", type=Path, default=LICENSE, help="Upstream LICENSE (pinned hash)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dtype", choices=("float32", "float16"), default="float32")
    args = parser.parse_args()
    source, directory, folds, measured = fetch_source(args.dataset, args.cache, pin=args.pin,
                                                      download_missing=args.download)
    manifest = export_model(source, directory, folds, measured, args.output, dtype=args.dtype,
                            license_path=args.license)
    record_pin(args.dataset, measured)
    print(json.dumps({"output": str(args.output), "dataset": args.dataset,
                      "weights": {record["weightsFile"]: record["weightsSHA256"] for record in manifest["folds"]}}))


if __name__ == "__main__":
    main()
