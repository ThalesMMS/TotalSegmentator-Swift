#!/usr/bin/env python3
"""Equivalence report of a converted v2 bundle against the official checkpoints.

For each fold:
- **Patch:** logits of the Python MLX network with the bundle's weights against the
  official PyTorch network, on a patch of the public upstream CT.
- **Volume:** the official nnU-Net CPU predictor (same preprocessing, Gaussian, FP16
  accumulation and export, no TTA) run twice on a crop of that CT, once with the
  PyTorch network and once with the MLX one; the label maps are compared with the
  full-volume gates of `docs/MLX_MODEL_CONVERSION.md`.

The report holds hashes and metrics only; images stay outside Git.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time

os.environ["nnUNet_compile"] = "false"

import nibabel as nib
import numpy as np
import torch
from dynamic_network_architectures.architectures.unet import PlainConvUNet
from nnunetv2.inference.data_iterators import PreprocessAdapterFromNpy
from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from safetensors.numpy import load_file

from mlx_plain_unet import MLXPlainConvUNet
from prepare_mlx_model import PACKAGE, load_checkpoint, model_specification, sha256, verify_file, write_json

PUBLIC_CT = PACKAGE.parent.parent / "TotalSegmentator/tests/reference_files/example_ct.nii.gz"
PUBLIC_CT_SHA256 = "dbd3ae6d614d1d7ef3a46925c30c70038ed52da6b37fdd6afdc7b9b71387e3e1"
# Full-volume gates by network precision (docs/MLX_MODEL_CONVERSION.md).
GATES = {"float32": {"agreement": .999, "dice": .995}, "float16": {"agreement": .995, "dice": .99}}
MINIMUM_VOXELS = 100


def torch_network(spec):
    network = PlainConvUNet(
        input_channels=spec["input_channels"], n_stages=len(spec["features_per_stage"]),
        features_per_stage=spec["features_per_stage"], conv_op=torch.nn.Conv3d,
        kernel_sizes=spec["kernel_sizes"], strides=spec["strides"],
        n_conv_per_stage=spec["n_conv_per_stage"], num_classes=spec["num_classes"],
        n_conv_per_stage_decoder=spec["n_conv_per_stage_decoder"], conv_bias=True,
        norm_op=torch.nn.InstanceNorm3d, norm_op_kwargs={"eps": spec["norm_epsilon"], "affine": True},
        nonlin=torch.nn.LeakyReLU, nonlin_kwargs={"negative_slope": spec["negative_slope"], "inplace": True},
        deep_supervision=False)
    return network.eval()


class MLXModule(torch.nn.Module):
    """The MLX network behind the interface the nnU-Net predictor calls."""

    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, x):
        logits = self.network(np.ascontiguousarray(x.detach().cpu().numpy().transpose(0, 2, 3, 4, 1), dtype=np.float32))
        return torch.from_numpy(np.ascontiguousarray(logits.transpose(0, 4, 1, 2, 3))).to(x.device)


def normalized(volume, normalization):
    """The patch input: CT windowing, or, for an MR model, ZScore over the patch (the weights are compared, not the
    anatomy, so the public CT serves both)."""
    if normalization["scheme"] == "ZScoreNormalization":
        return ((volume - volume.mean()) / max(volume.std(), 1e-8)).astype(np.float32)
    if normalization["scheme"] != "CTNormalization":
        raise NotImplementedError(f"The report does not normalize {normalization['scheme']}")
    values = np.clip(volume, normalization["lower"], normalization["upper"])
    return ((values - normalization["mean"]) / max(normalization["std"], 1e-8)).astype(np.float32)


def center(volume, shape):
    """`volume` cropped around its center to `shape`, zero-padded where it is smaller."""
    starts = [max(0, (have - want) // 2) for have, want in zip(volume.shape, shape)]
    crop = volume[tuple(slice(start, start + want) for start, want in zip(starts, shape))]
    padding = [(max(0, want - have) // 2, max(0, want - have) - max(0, want - have) // 2)
               for have, want in zip(crop.shape, shape)]
    return np.pad(crop, padding), starts


def patch_comparison(reference, candidate):
    difference = np.abs(reference - candidate)
    return {"maxAbsoluteError": float(difference.max()), "meanAbsoluteError": float(difference.mean()),
            "argmaxAgreement": float(np.mean(reference.argmax(1) == candidate.argmax(1))),
            "finite": bool(np.isfinite(candidate).all())}


def label_comparison(reference, candidate, labels, dtype):
    gates = GATES[dtype]
    structures, missing = {}, []
    for value, name in labels.items():
        value = int(value)
        if value == 0:
            continue
        a, b = reference == value, candidate == value
        count = int(a.sum())
        if count == 0 and not b.any():
            continue
        dice = 2 * float(np.logical_and(a, b).sum()) / (count + int(b.sum()))
        structures[name] = {"referenceVoxels": count, "candidateVoxels": int(b.sum()), "dice": dice}
        if count > 0 and not b.any():
            missing.append(name)
    eligible = [item["dice"] for item in structures.values() if item["referenceVoxels"] >= MINIMUM_VOXELS]
    agreement = float(np.mean(reference == candidate))
    minimum = min(eligible) if eligible else None
    passed = agreement >= gates["agreement"] and not missing and (minimum is None or minimum >= gates["dice"])
    return {"agreement": agreement, "minimumEligibleDice": minimum, "eligibleStructures": len(eligible),
            "disappearingStructures": missing, "structures": structures, "gates": gates, "passed": passed}


def run(bundle, cache, ct_path, ct_sha256, *, volume_scale, threads, device="cpu"):
    bundle = Path(bundle)
    manifest = json.loads((bundle / "mlx-manifest.json").read_text())
    for name, expected in manifest["files"].items():
        verify_file(bundle / name, expected)
    verify_file(ct_path, ct_sha256)
    plans = json.loads((bundle / "plans.json").read_text())
    dataset_json = json.loads((bundle / "dataset.json").read_text())
    _, spec = model_specification(plans, dataset_json, manifest["configuration"])
    model_folder = f"{manifest['trainer']}__{manifest['plans']}__{manifest['configuration']}"
    source = Path(cache) / manifest["datasetName"] / model_folder
    preprocessing = manifest["preprocessing"]
    normalization = preprocessing["normalizations"][0]

    image = nib.as_closest_canonical(nib.load(ct_path))
    volume = np.asarray(image.dataobj, dtype=np.float32).transpose(2, 1, 0)  # z, y, x
    spacing = [float(value) for value in reversed(image.header.get_zooms()[:3])]
    patch_input, patch_start = center(normalized(volume, normalization), preprocessing["patch_size"])
    crop_shape = [min(have, math.ceil(volume_scale * size * model / source_spacing))
                  for have, size, model, source_spacing in
                  zip(volume.shape, preprocessing["patch_size"], preprocessing["spacing"], spacing)]
    crop, crop_start = center(volume, crop_shape)

    plans_manager = PlansManager(plans)
    configuration = plans_manager.get_configuration(manifest["configuration"])
    adapter = PreprocessAdapterFromNpy([crop[None]], [None], [{"spacing": spacing}], [None], plans_manager,
                                       dataset_json, configuration, num_threads_in_multithreaded=1)
    prepared = next(adapter)
    data = prepared["data"]

    folds = []
    for record in manifest["folds"]:
        checkpoint, _ = load_checkpoint(source / f"fold_{record['fold']}/checkpoint_final.pth", record["sourceSHA256"],
                                        trainer=manifest["trainer"], configuration=manifest["configuration"])
        reference_network = torch_network(spec)
        reference_network.load_state_dict(checkpoint["network_weights"], strict=True)
        reference_network.to(device)
        candidate_network = MLXPlainConvUNet(manifest["architecture"], load_file(str(bundle / record["weightsFile"])))

        with torch.inference_mode():
            reference = reference_network(torch.from_numpy(patch_input[None, None]).to(device)).cpu().numpy()
        candidate = candidate_network(patch_input[None, ..., None]).transpose(0, 4, 1, 2, 3)
        patch = patch_comparison(reference, candidate)

        predictor = nnUNetPredictor(tile_step_size=manifest["slidingWindow"]["stepFraction"], use_gaussian=True,
                                    use_mirroring=False, perform_everything_on_device=False,
                                    device=torch.device(device), verbose=False, allow_tqdm=False)
        predictor.manual_initialization(reference_network, plans_manager, configuration, None, dataset_json,
                                        manifest["trainer"], None)
        segmentations, seconds = {}, {}
        for name, network in (("pytorch", reference_network), ("mlx", MLXModule(candidate_network))):
            predictor.network = network
            started = time.monotonic()
            with torch.inference_mode():
                logits = predictor.predict_sliding_window_return_logits(data)
            seconds[name] = time.monotonic() - started
            segmentations[name] = convert_predicted_logits_to_segmentation_with_correct_shape(
                logits, plans_manager, configuration, predictor.label_manager, prepared["data_properties"],
                return_probabilities=False, num_threads_torch=threads)
        volume_result = label_comparison(segmentations["pytorch"], segmentations["mlx"], manifest["labels"],
                                         manifest["dtype"])
        folds.append({"fold": record["fold"], "weightsSHA256": record["weightsSHA256"], "patch": patch,
                      "volume": {**volume_result, "shape": list(segmentations["pytorch"].shape),
                                 "preprocessedShape": list(data.shape[1:]), "seconds": seconds}})
        print(json.dumps({"fold": record["fold"], "patchMaxAbsoluteError": patch["maxAbsoluteError"],
                          "agreement": volume_result["agreement"], "passed": volume_result["passed"]}), flush=True)
        del checkpoint, reference_network, candidate_network

    return {
        "format": "ts-mlx-bundle-equivalence-v1", "dataset": manifest["dataset"],
        "datasetName": manifest["datasetName"], "tasks": manifest["tasks"], "configuration": manifest["configuration"],
        "dtype": manifest["dtype"], "manifestSHA256": sha256(bundle / "mlx-manifest.json"),
        "sourceCT": {"file": ct_path.name, "sha256": ct_sha256, "shapeDHW": list(volume.shape), "spacingDHW": spacing,
                     "patchStartDHW": patch_start, "volumeCropStartDHW": crop_start, "volumeCropShapeDHW": crop_shape},
        "reference": {"backend": f"PyTorch {device.upper()}, nnunetv2 predictor", "tta": False, "threads": threads,
                      "torchVersion": torch.__version__},
        "candidate": {"backend": "Python MLX (tools/mlx_plain_unet.py)", "activations": "float32",
                      "weights": manifest["dtype"]},
        "folds": folds, "passed": all(fold["volume"]["passed"] for fold in folds),
        "clinicalValidation": False,
        "scope": "Converted weights against the official checkpoints, on public CT. Not a clinical validation.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".mlx-models/source"))
    parser.add_argument("--ct", type=Path, default=PUBLIC_CT, help="NIfTI CT; the public upstream CT by default")
    parser.add_argument("--ct-sha256", default=PUBLIC_CT_SHA256)
    parser.add_argument("--volume-scale", type=float, default=1.25,
                        help="Volume crop, in model patches per axis at the model spacing")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu",
                        help="mps where PyTorch's CPU 3D convolutions, without oneDNN, need more memory than the Mac has")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    report = run(args.bundle, args.cache, args.ct, args.ct_sha256, volume_scale=args.volume_scale,
                 threads=args.threads, device=args.device)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.report, report)
    if not report["passed"]:
        raise SystemExit(f"{args.bundle} failed the equivalence gates")


if __name__ == "__main__":
    main()
