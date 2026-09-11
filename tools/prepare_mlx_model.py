#!/usr/bin/env python3
"""Prepare the pinned official Dataset297 checkpoint for native MLX inference.

This offline tool never imports a trainer from checkpoint metadata. It admits
only the exact reviewed checkpoint hash, using the restricted PyTorch loader.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile

import numpy as np
import torch
from safetensors.numpy import load_file, save_file

from checkpoint_metadata import architecture_specification, canonicalize_weights
from nnunet_plan import translate_plan

UPSTREAM_COMMIT = "a0d35d5996a9c096caed4184cededdbf2ede5268"
MLX_PORT_COMMIT = "aa64d4c0b78ad4cd93bdf83bd9fb04ba23cba1af"
DATASET = "Dataset297_TotalSegmentator_total_3mm_1559subj"
TRAINER = "nnUNetTrainer_4000epochs_NoMirroring"
MODEL_DIR = f"{DATASET}/{TRAINER}__nnUNetPlans__3d_fullres"
WEIGHTS_URL = f"https://github.com/wasserth/TotalSegmentator/releases/download/v2.0.0-weights/{DATASET}.zip"
ARCHIVE_SHA256 = "0baa2c8de2975600eb31801dd5c1825cd2b356f794498659cf3348714c073394"
SOURCE_HASHES = {
    "fold_0/checkpoint_final.pth": "1e38e40356adc2706a662e365405a97f862d62a7da65f6bf81d025aee1b979ac",
    "plans.json": "d1cb3c15f53dc36fdb618e0f9082573d1f50b74a9b5fa73094ac8680845839f1",
    "dataset.json": "e804e08ad8912e3a6f541741c8c78799d75acbd3f4f3f18ff5f211bbd3da961a",
}
RAW_BASE = f"https://raw.githubusercontent.com/wasserth/TotalSegmentator/{UPSTREAM_COMMIT}"
LICENSE_URL = f"{RAW_BASE}/LICENSE"
LICENSE_SHA256 = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"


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
    path = Path(path)
    if path.exists():
        verify_file(path, expected)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open("xb") as output:
            shutil.copyfileobj(response, output)
        verify_file(temporary, expected)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def fetch_source(cache):
    cache = Path(cache)
    archive = cache / f"{DATASET}.zip"
    download(WEIGHTS_URL, archive, ARCHIVE_SHA256)
    # Extract only the three verified inputs; do not unpack executable files.
    source = cache / MODEL_DIR
    with zipfile.ZipFile(archive) as container:
        for relative, expected in SOURCE_HASHES.items():
            path = source / relative
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as output:
                    output.write(container.read(f"{MODEL_DIR}/{relative}"))
            verify_file(path, expected)
    download(LICENSE_URL, cache / "LICENSE-TotalSegmentator.txt", LICENSE_SHA256)
    return source


def load_official_checkpoint(path):
    verify_file(path, SOURCE_HASHES["fold_0/checkpoint_final.pth"])
    # The official training log embeds numpy scalars. Only these constructors
    # are admitted, and only after verifying this one immutable checkpoint.
    allowed_names = {"numpy.dtype", "numpy.core.multiarray.scalar"}
    if set(torch.serialization.get_unsafe_globals_in_checkpoint(path)) != allowed_names:
        raise ValueError("Unexpected pickle globals in the pinned checkpoint")
    allowed = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype,
               np.dtypes.Float32DType, np.dtypes.Float64DType]
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("trainer_name") != TRAINER:
        raise ValueError("Unexpected trainer")
    if checkpoint.get("init_args", {}).get("configuration") != "3d_fullres":
        raise ValueError("Unexpected configuration")
    if checkpoint.get("inference_allowed_mirroring_axes") not in (None, (), []):
        raise ValueError("NoMirroring checkpoint contains mirroring axes")
    return checkpoint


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
        raise ValueError(f"Unexpected tensor keys: missing={sorted(set(expected)-set(state))}, extra={sorted(set(state)-set(expected))}")
    for name, shape in expected.items():
        value = state[name]
        if list(value.shape) != shape or value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError(f"Invalid tensor shape/dtype/values: {name}")


def export_model(source, output, *, dtype):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if dtype not in ("float32", "float16"):
        raise ValueError("Expected float32 or float16")
    for name, expected in SOURCE_HASHES.items():
        verify_file(source / name, expected)
    plans = json.loads((source / "plans.json").read_text())
    dataset = json.loads((source / "dataset.json").read_text())
    config = plans["configurations"]["3d_fullres"]
    preprocessing = translate_plan(plans, config, dataset, (), .5)
    if plans["dataset_name"] != DATASET or sorted(dataset["labels"].values()) != list(range(118)):
        raise ValueError("Expected Dataset297 with background and 117 structures")
    spec = architecture_specification(config, 1, 118)
    checkpoint = load_official_checkpoint(source / "fold_0/checkpoint_final.pth")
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
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".mlx-model-", dir=output.parent))
    try:
        save_file(converted, str(stage / "weights.safetensors"))
        restored = load_file(str(stage / "weights.safetensors"))
        if set(restored) != set(converted) or any(not np.array_equal(restored[k], v) for k, v in converted.items()):
            raise ValueError("Safetensors round-trip mismatch")
        for filename in ("plans.json", "dataset.json"):
            shutil.copyfile(source / filename, stage / filename)
        license_file = source.parents[1] / "LICENSE-TotalSegmentator.txt"
        verify_file(license_file, LICENSE_SHA256)
        shutil.copyfile(license_file, stage / "LICENSE-TotalSegmentator.txt")
        (stage / "NOTICE.txt").write_text(
            "TotalSegmentator Dataset297 total/fast, fold 0.\n"
            "Original weights: Jakob Wasserthal and TotalSegmentator contributors.\n"
            "TotalSegmentator code and non-commercial-task weights are offered under Apache-2.0; "
            "this is the open total task, not a commercially licensed subtask.\n"
            f"Source: {WEIGHTS_URL}\n"
            "Layout conversion follows the documented tensor permutations in shirtlessman/totalsegmentator-mlx.\n"
            f"Reference commit: {MLX_PORT_COMMIT}. No port source code is bundled.\n")
        manifest = {
            "format": "ts-mlx-bundle-v1", "task": "total", "profile": "fast", "datasetID": 297, "fold": 0,
            "architecture": "PlainConvUNet", "inputChannels": 1, "outputChannels": 118,
            "featuresPerStage": spec["features_per_stage"], "convolutionsPerStage": spec["n_conv_per_stage"],
            "convolutionsPerDecoderStage": spec["n_conv_per_stage_decoder"], "kernels": spec["kernel_sizes"],
            "strides": spec["strides"], "patchSize": preprocessing["patch_size"],
            "instanceNormEpsilon": spec["norm_epsilon"], "negativeSlope": spec["negative_slope"],
            "weightsFile": "weights.safetensors", "weightsSHA256": sha256(stage / "weights.safetensors"),
            "dtype": dtype, "layout": "NDHWC", "convWeightLayout": "ODHWI", "canonicalOrientation": "RAS",
            "labels": {str(number): name for name, number in dataset["labels"].items()},
            "preprocessing": preprocessing,
            "outerResampling": {"spacing": [3., 3., 3.], "order": 1, "dtype": "int32", "restoreLabelsOrder": 0},
            "slidingWindow": {"stepFraction": .5, "mirrorAxes": [], "gaussianSigmaScale": .125,
                              "gaussianMaximum": 10., "referenceGaussianDType": "float16",
                              "referenceAccumulationDType": "float16", "candidateAccumulationDType": "float32",
                              "gaussianZeroReplacement": "minimum_nonzero_after_float16_cast"},
            "provenance": {"sourceURL": WEIGHTS_URL, "archiveSHA256": ARCHIVE_SHA256,
                           "upstreamCommit": UPSTREAM_COMMIT, "mlxPortReferenceCommit": MLX_PORT_COMMIT,
                           "sourceSHA256": SOURCE_HASHES, "trainer": TRAINER, "configuration": "3d_fullres",
                           "weightsOnlyLoader": True, "safeGlobals": ["numpy.core.multiarray.scalar", "numpy.dtype",
                               "numpy.dtypes.Float32DType", "numpy.dtypes.Float64DType"],
                           "droppedTrainingHeads": sorted(set(state) - set(inference_keys)), **deduplication},
            "versions": {name: importlib.metadata.version(name) for name in
                         ("torch", "numpy", "safetensors", "mlx", "nnunetv2", "dynamic-network-architectures")},
            "tensorProvenance": provenance, "clinicalValidation": False,
        }
        write_json(stage / "mlx-manifest.json", manifest)
        if output.exists():
            raise FileExistsError(f"Output appeared during conversion: {output}")
        os.rename(stage, output)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Verified extracted official model directory")
    parser.add_argument("--cache", type=Path, default=Path(".mlx-models/source"))
    parser.add_argument("--download", action="store_true", help="Download only pinned official artifacts")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dtype", choices=("float32", "float16"), default="float32")
    args = parser.parse_args()
    source = fetch_source(args.cache) if args.download else args.source
    if source is None:
        parser.error("Specify --source or --download")
    manifest = export_model(source, args.output, dtype=args.dtype)
    print(json.dumps({"output": str(args.output), "tensors": len(manifest["tensorProvenance"]),
                      "weightsSHA256": manifest["weightsSHA256"]}))


if __name__ == "__main__":
    main()
