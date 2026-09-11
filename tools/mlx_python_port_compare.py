#!/usr/bin/env python3
"""Run the pinned, unmodified Python MLX port against a public PyTorch patch.

This is an offline Mac diagnostic. The external port materializes NumPy
activations and is never imported by the Swift runtime or used for its RAM gate.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import numpy as np

from prepare_mlx_model import MLX_PORT_COMMIT, download, sha256, write_json

SOURCES = {
    "mlx_unet.py": "bf418c69e1f9708bc6944c551fa7a477d640605f663b9ff73ce1356f87f165e0",
    "mlx_ops.py": "0af123fc4a4007c24a7af0143098ca5f1b8b3fdd124f4434ea51c511aa48460e",
}


def compare(actual, reference):
    if actual.shape != reference.shape or not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise ValueError("Unexpected shape or non-finite prediction/reference")
    channels = actual.shape[-1]
    actual = actual.reshape(-1, channels)
    reference = reference.reshape(-1, channels)
    failed = np.zeros(channels, dtype=np.int64)
    total_error = 0.0
    maximum = 0.0
    label_differences = 0
    samples = []
    for start in range(0, len(actual), 8192):
        a = actual[start:start + 8192]
        r = reference[start:start + 8192]
        error = np.abs(a - r)
        failed += (error > 1e-4 + 1e-3 * np.abs(r)).sum(axis=0)
        maximum = max(maximum, float(error.max()))
        total_error += error.sum(dtype=np.float64)
        label_differences += int((a.argmax(-1) != r.argmax(-1)).sum())
        samples.append(error.ravel()[::4099])
    return {
        "passed": bool(failed.sum() == 0),
        "finite": True,
        "logitCount": actual.size,
        "atol": 1e-4, "rtol": 1e-3,
        "logitsOutsideTolerance": int(failed.sum()),
        "outsideTolerancePerChannel": failed.tolist(),
        "maximumAbsoluteError": maximum,
        "meanAbsoluteError": float(total_error / actual.size),
        "sampledAbsoluteErrorPercentiles": dict(zip(
            ["p50", "p95", "p99"],
            np.percentile(np.concatenate(samples), [50, 95, 99]).tolist())),
        "percentileSampling": "Every 4099th flattened element in each 8192-voxel block; stride coprime with all 118 Dataset297 channels",
        "voxelCount": len(actual), "labelDifferences": label_differences,
        "labelAgreement": 1 - label_differences / len(actual),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path(".mlx-models/total-fast-fp32"))
    parser.add_argument("--golden", type=Path, default=Path(".mlx-models/golden-public-nominal"))
    parser.add_argument("--cache", type=Path, default=Path(".mlx-validation/python-port"))
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output-logits", type=Path, help="Optional private NDHWC Float32 file for direct Swift comparison")
    args = parser.parse_args()
    manifest = json.loads((args.golden / "golden-manifest.json").read_text())
    if not manifest["sourceCT"].get("publicUpstreamTestData"):
        raise ValueError("This diagnostic accepts only the public reference fixture")
    weights_hash = sha256(args.bundle / "weights.safetensors")
    if weights_hash != "036b0def6204266e07d87dfb81a31633f98295313b5700436e3a1c909637f25e":
        raise ValueError("This comparison requires the reviewed FP32 weights")
    package = args.cache / "mlx_port"
    package.mkdir(parents=True, exist_ok=True)
    for name, digest in SOURCES.items():
        download(f"https://raw.githubusercontent.com/shirtlessman/totalsegmentator-mlx/{MLX_PORT_COMMIT}/mlx_port/{name}", package / name, digest)
    sys.path.insert(0, str(args.cache.resolve()))
    from mlx_port.mlx_unet import MlxUNet

    arrays = {}
    for name in ("input", "logits"):
        spec = manifest["files"][name]
        path = args.golden / spec["file"]
        if sha256(path) != spec["sha256"]:
            raise ValueError(f"Invalid {name} reference hash")
        arrays[name] = np.memmap(path, mode="r", dtype="<f4", shape=tuple(spec["shape"]))
    model = MlxUNet(str(args.bundle / "plans.json"), str(args.bundle / "dataset.json"),
                   str(args.bundle / "weights.safetensors"))
    started = time.monotonic()
    result = model.forward_ncdhw(arrays["input"].transpose(0, 4, 1, 2, 3))
    elapsed = time.monotonic() - started
    if args.output_logits:
        args.output_logits.parent.mkdir(parents=True, exist_ok=True)
        with args.output_logits.open("xb") as stream:
            for slab in result[0].transpose(1, 2, 3, 0):
                stream.write(np.ascontiguousarray(slab, dtype="<f4").tobytes())
    metrics = compare(result.transpose(0, 2, 3, 4, 1), arrays["logits"])
    report = {"schema": "ts-mlx-python-port-comparison-v1", "portCommit": MLX_PORT_COMMIT,
              "sourceHashes": SOURCES, "weightsSHA256": weights_hash,
              "mlxPythonVersion": importlib.metadata.version("mlx"),
              "reference": manifest["reference"], "patchSizeDHW": manifest["patchSize"],
              "portUnmodified": True, "secondsIncludingNumpyTransfers": elapsed,
              "metrics": metrics,
              "scope": "Additional Python-port comparison on a public CT patch; not Swift or iPad memory/performance evidence."}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.report, report)
    print(json.dumps({key: metrics[key] for key in ("passed", "logitsOutsideTolerance", "maximumAbsoluteError", "labelAgreement")}))
    return 0 if metrics["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
