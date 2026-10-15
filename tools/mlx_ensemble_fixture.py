#!/usr/bin/env python3
"""Build a two-fold test bundle from a converted v2 bundle, to check the MLX fold ensemble.

No open dataset of the task catalog ships more than one fold, so the second fold
is the first one with seeded Gaussian noise on every tensor (`--noise` times the
tensor's standard deviation; 0 repeats the first fold exactly). The bundle is a
local test fixture, outside Git and outside the app's catalog. `--patch-output`
also writes the PyTorch reference of the ensemble: the mean of both folds' logits.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import torch
from safetensors.numpy import save_file

from mlx_bundle_equivalence import PUBLIC_CT, PUBLIC_CT_SHA256, torch_network
from mlx_patch_reference import official_networks, patch_input, reference_logits, write
from prepare_mlx_model import convert_fold, model_specification, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bundle", type=Path, required=True, help="A one-fold v2 bundle")
    parser.add_argument("--cache", type=Path, default=Path(".mlx-models/source"))
    parser.add_argument("--noise", type=float, default=.05)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--patch-output", type=Path)
    parser.add_argument("--shape", help="D,H,W of the reference patch; the trained patch by default")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    manifest = json.loads((args.bundle / "mlx-manifest.json").read_text())
    if len(manifest["folds"]) != 1:
        raise ValueError("Expected a one-fold bundle")
    plans = json.loads((args.bundle / "plans.json").read_text())
    dataset_json = json.loads((args.bundle / "dataset.json").read_text())
    _, spec = model_specification(plans, dataset_json, manifest["configuration"])
    first = official_networks(args.bundle, args.cache, manifest)[0]

    # Perturbing the unique parameters keeps the checkpoint's shared aliases consistent.
    generator = torch.Generator().manual_seed(0)
    second = torch_network(spec)
    second.load_state_dict(first.state_dict(), strict=True)
    with torch.no_grad():
        for parameter in second.parameters():
            if parameter.numel() > 1:
                parameter += args.noise * parameter.std() * torch.randn(parameter.shape, generator=generator)
    converted, provenance, _, _ = convert_fold({"network_weights": second.state_dict()}, spec, manifest["dtype"])

    shutil.copytree(args.bundle, args.output)
    save_file(converted, str(args.output / "weights-fold1.safetensors"))
    fold = dict(manifest["folds"][0], fold=1, weightsFile="weights-fold1.safetensors",
                weightsSHA256=sha256(args.output / "weights-fold1.safetensors"), tensorProvenance=provenance,
                syntheticNoise=args.noise)
    manifest["folds"].append(fold)
    manifest["files"]["weights-fold1.safetensors"] = fold["weightsSHA256"]
    write_json(args.output / "mlx-manifest.json", manifest)

    if args.patch_output:
        shape = [int(value) for value in args.shape.split(",")] if args.shape else manifest["patchSize"]
        patch, start = patch_input(manifest, PUBLIC_CT, PUBLIC_CT_SHA256, shape)
        write(args.patch_output, patch, reference_logits([first, second], patch), {
            "format": "ts-mlx-patch-reference-v1", "dataset": manifest["dataset"], "folds": 2,
            "syntheticNoise": args.noise, "shapeDHW": shape,
            "outputChannels": manifest["architecture"]["outputChannels"],
            "sourceCT": {"file": PUBLIC_CT.name, "sha256": PUBLIC_CT_SHA256, "patchStartDHW": start},
            "reference": "PyTorch CPU float32, mean of both folds' logits"})
    print(json.dumps({"output": str(args.output), "weightsFold1": fold["weightsSHA256"]}))


if __name__ == "__main__":
    main()
