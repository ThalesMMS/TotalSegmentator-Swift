#!/usr/bin/env python3
"""Write a PyTorch patch reference of a v2 bundle for `ts-mlx-validate`.

The input is a patch of a public or local CT, normalized as the plan says; the
reference is the average, over the bundle's folds, of the official networks'
logits, as the nnU-Net ensemble averages them. Both are raw little-endian
Float32, D×H×W and D×H×W×C. They stay outside Git.

    python3 tools/mlx_patch_reference.py --bundle .mlx-models/v2/775-float32 --output .mlx-validation/patches/775
    ts-mlx-validate --model .mlx-models/v2/775-float32 --shape 80,160,160 \\
      --input .mlx-validation/patches/775/input.f32 --reference .mlx-validation/patches/775/logits.f32
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from mlx_bundle_equivalence import PUBLIC_CT, PUBLIC_CT_SHA256, center, normalized, torch_network
from prepare_mlx_model import load_checkpoint, model_specification, sha256, verify_file, write_json


def patch_input(bundle_manifest, ct_path, ct_sha256, shape):
    verify_file(ct_path, ct_sha256)
    image = nib.as_closest_canonical(nib.load(ct_path))
    volume = np.asarray(image.dataobj, dtype=np.float32).transpose(2, 1, 0)
    patch, start = center(normalized(volume, bundle_manifest["preprocessing"]["normalizations"][0]), shape)
    return np.ascontiguousarray(patch, dtype="<f4"), start


def reference_logits(networks, patch):
    """The average of the networks' logits, NDHWC without the batch axis."""
    total = None
    with torch.inference_mode():
        for network in networks:
            logits = network(torch.from_numpy(patch[None, None])).numpy().astype(np.float64)
            total = logits if total is None else total + logits
    mean = (total / len(networks)).astype(np.float32)
    return np.ascontiguousarray(mean[0].transpose(1, 2, 3, 0), dtype="<f4")


def official_networks(bundle, cache, manifest):
    plans = json.loads((bundle / "plans.json").read_text())
    dataset_json = json.loads((bundle / "dataset.json").read_text())
    _, spec = model_specification(plans, dataset_json, manifest["configuration"])
    model = f"{manifest['trainer']}__{manifest['plans']}__{manifest['configuration']}"
    networks = []
    for record in manifest["folds"]:
        path = Path(cache) / manifest["datasetName"] / model / f"fold_{record['fold']}/checkpoint_final.pth"
        checkpoint, _ = load_checkpoint(path, record["sourceSHA256"], trainer=manifest["trainer"],
                                        configuration=manifest["configuration"])
        network = torch_network(spec)
        network.load_state_dict(checkpoint["network_weights"], strict=True)
        networks.append(network)
    return networks


def write(output, patch, logits, report):
    output.mkdir(parents=True, exist_ok=True)
    patch.tofile(output / "input.f32")
    logits.tofile(output / "logits.f32")
    report["files"] = {name: sha256(output / name) for name in ("input.f32", "logits.f32")}
    write_json(output / "patch-reference.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".mlx-models/source"))
    parser.add_argument("--ct", type=Path, default=PUBLIC_CT)
    parser.add_argument("--ct-sha256", default=PUBLIC_CT_SHA256)
    parser.add_argument("--shape", help="D,H,W; the trained patch by default")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    manifest = json.loads((args.bundle / "mlx-manifest.json").read_text())
    shape = [int(value) for value in args.shape.split(",")] if args.shape else manifest["patchSize"]
    patch, start = patch_input(manifest, args.ct, args.ct_sha256, shape)
    logits = reference_logits(official_networks(args.bundle, args.cache, manifest), patch)
    write(args.output, patch, logits, {
        "format": "ts-mlx-patch-reference-v1", "dataset": manifest["dataset"], "folds": len(manifest["folds"]),
        "shapeDHW": shape, "outputChannels": manifest["architecture"]["outputChannels"],
        "sourceCT": {"file": args.ct.name, "sha256": args.ct_sha256, "patchStartDHW": start},
        "reference": "PyTorch CPU float32, mean of the folds' logits"})
    print(json.dumps({"output": str(args.output), "shape": shape, "folds": len(manifest["folds"])}))


if __name__ == "__main__":
    main()
