#!/usr/bin/env python3
"""Generate raw NDHWC references using official anatomical weights on public CT.

The output directory contains image-derived arrays and must remain outside Git.
Reports copied to validation/ contain hashes and numerical metrics only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import nibabel as nib
import numpy as np
import torch
from dynamic_network_architectures.architectures.unet import PlainConvUNet
from safetensors.numpy import load_file

from checkpoint_metadata import architecture_specification
from prepare_mlx_model import (RAW_BASE, MODEL_DIR, load_official_checkpoint,
                               download, sha256, write_json)

PUBLIC_CT = {
    "example_ct": ("tests/reference_files/example_ct.nii.gz",
                   "dbd3ae6d614d1d7ef3a46925c30c70038ed52da6b37fdd6afdc7b9b71387e3e1"),
}


def build_reference(source):
    source = Path(source)
    plans = json.loads((source / "plans.json").read_text())
    dataset = json.loads((source / "dataset.json").read_text())
    config = plans["configurations"]["3d_fullres"]
    spec = architecture_specification(config, 1, len(dataset["labels"]))
    network = PlainConvUNet(
        input_channels=1, n_stages=len(spec["features_per_stage"]),
        features_per_stage=spec["features_per_stage"], conv_op=torch.nn.Conv3d,
        kernel_sizes=spec["kernel_sizes"], strides=spec["strides"],
        n_conv_per_stage=spec["n_conv_per_stage"], num_classes=spec["num_classes"],
        n_conv_per_stage_decoder=spec["n_conv_per_stage_decoder"], conv_bias=True,
        norm_op=torch.nn.InstanceNorm3d, norm_op_kwargs={"eps": 1e-5, "affine": True},
        nonlin=torch.nn.LeakyReLU, nonlin_kwargs={"negative_slope": .01, "inplace": True},
        deep_supervision=False,
    )
    checkpoint = load_official_checkpoint(source / "fold_0/checkpoint_final.pth")
    network.load_state_dict(checkpoint["network_weights"], strict=True)
    network.eval()
    return network, plans


def save_tensor(directory, name, tensor):
    array = tensor.detach().numpy() if isinstance(tensor, torch.Tensor) else tensor
    ndhwc = np.ascontiguousarray(array.transpose(0, 2, 3, 4, 1), dtype="<f4")
    filename = f"{name}.f32"
    ndhwc.tofile(directory / filename)
    return {"file": filename, "shape": list(ndhwc.shape), "dtype": "float32", "layout": "NDHWC",
            "sha256": sha256(directory / filename), "bytes": ndhwc.nbytes}


def compare(reference, actual):
    difference = np.abs(reference - actual)
    return {"maxAbsoluteError": float(difference.max()), "meanAbsoluteError": float(difference.mean()),
            "labelAgreement": float(np.mean(reference.argmax(1) == actual.argmax(1))),
            "finite": bool(np.isfinite(actual).all())}


def generate(source, bundle, ct, output, size, *, nominal=False, capture_intermediates=False):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.mkdir(parents=True)
    network, plans = build_reference(source)
    image = nib.as_closest_canonical(nib.load(ct))
    if not np.allclose(image.header.get_zooms(), [3., 3., 3.]):
        raise ValueError("This bounded patch reference requires the public 3 mm CT")
    volume = np.asarray(image.dataobj, dtype=np.float32).transpose(2, 1, 0)
    shape = plans["configurations"]["3d_fullres"]["patch_size"] if nominal else [size] * 3
    if not nominal and (any(dimension < size for dimension in volume.shape) or size < 32 or size % 16):
        raise ValueError("Patch must fit the CT, be at least 32, and divisible by 16")
    starts = [max(0, (dimension - target) // 2) for dimension, target in zip(volume.shape, shape)]
    patch = volume[tuple(slice(start, start + target) for start, target in zip(starts, shape))].copy()
    stats = plans["foreground_intensity_properties_per_channel"]["0"]
    np.clip(patch, stats["percentile_00_5"], stats["percentile_99_5"], out=patch)
    patch -= stats["mean"]
    patch /= stats["std"]
    padding = [(max(0, target - current) // 2, max(0, target - current) - max(0, target - current) // 2)
               for current, target in zip(patch.shape, shape)]
    patch = np.pad(patch, padding, mode="constant", constant_values=0)
    tensor = torch.from_numpy(patch[None, None])
    prefix = "patch" + ("x".join(map(str, shape)) if nominal else str(size))
    files = {"input": save_tensor(output, f"{prefix}-input", tensor)}
    intermediates = {}
    modules = {} if nominal and not capture_intermediates else {
        "encoder0": network.encoder.stages[0],
        "bottleneck": network.encoder.stages[-1],
        "decoder0": network.decoder.stages[0],
    }
    handles = []
    for name, module in modules.items():
        handles.append(module.register_forward_hook(
            lambda _, __, value, name=name: intermediates.__setitem__(name, value.detach().clone())))
    started = time.monotonic()
    with torch.inference_mode():
        reference = network(tensor).detach().numpy()
    elapsed = time.monotonic() - started
    for handle in handles:
        handle.remove()
    files["logits"] = save_tensor(output, f"{prefix}-logits", reference)
    for name, value in intermediates.items():
        files[name] = save_tensor(output, f"{prefix}-{name}", value)

    # Independently restore serialized channels-last tensors into the PyTorch
    # network. This tests the exact file consumed by Swift, including save/load.
    metrics = None
    if not nominal:
        exported = load_file(str(Path(bundle) / "weights.safetensors"))
        with torch.no_grad():
            for name, parameter in network.named_parameters():
                if name not in exported:
                    if name.startswith("decoder.seg_layers.") and not name.startswith("decoder.seg_layers.3."):
                        continue
                    raise ValueError(f"Missing exported parameter: {name}")
                value = exported[name]
                if value.ndim == 5:
                    axes = (4, 0, 1, 2, 3) if name.startswith("decoder.transpconvs.") else (0, 4, 1, 2, 3)
                    value = value.transpose(axes)
                parameter.copy_(torch.from_numpy(value.copy()))
            restored = network(tensor).detach().numpy()
        metrics = compare(reference, restored)
        if metrics["maxAbsoluteError"] != 0. or not metrics["finite"]:
            raise ValueError(f"FP32 exported-weight forward mismatch: {metrics}")
    manifest = {
        "format": "ts-mlx-golden-v1", "model": "Dataset297/total/fast/fold0",
        "sourceCT": {"url": f"{RAW_BASE}/{PUBLIC_CT['example_ct'][0]}", "sha256": sha256(ct),
                     "publicUpstreamTestData": True, "sourceShapeDHW": list(volume.shape),
                     "cropStartDHW": starts, "paddingDHW": padding, "spacingDHW": [3., 3., 3.]},
        "patchSize": shape, "nominalModelPatch": nominal, "files": files,
        "reference": {"backend": "PyTorch CPU", "dtype": "float32", "threads": torch.get_num_threads(),
                      "seconds": elapsed, "torchVersion": torch.__version__,
                      "anatomicalCheckpoint": True, "syntheticWeights": False},
        "convertedFP32RoundTripForward": metrics,
        "scope": "Public CT patch through the complete trained network. Not a full-volume or clinical validation.",
    }
    write_json(output / "golden-manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(".mlx-models/source") / MODEL_DIR)
    parser.add_argument("--bundle", type=Path, default=Path(".mlx-models/total-fast-fp32"))
    parser.add_argument("--ct", type=Path, default=Path(".mlx-models/source/example_ct.nii.gz"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--nominal", action="store_true", help="Use the plans' complete 112x112x128 patch with normalized zero padding")
    parser.add_argument("--intermediates", action="store_true", help="Also capture intermediate activations for a nominal patch")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    download(f"{RAW_BASE}/{PUBLIC_CT['example_ct'][0]}", args.ct, PUBLIC_CT["example_ct"][1])
    manifest = generate(args.source, args.bundle, args.ct, args.output, args.size,
                        nominal=args.nominal, capture_intermediates=args.intermediates)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.report, manifest)
    print(json.dumps(manifest["convertedFP32RoundTripForward"]))


if __name__ == "__main__":
    main()
