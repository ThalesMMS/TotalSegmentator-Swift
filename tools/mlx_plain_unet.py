"""The PlainConvUNet of a v2 bundle, run in Python MLX from its channels-last weights.

An offline check of the converted tensors against PyTorch, independent of the
Swift runtime: the forward follows dynamic_network_architectures' PlainConvUNet
(stride on each stage's first convolution, upsampled features before the skip,
affine instance normalization and leaky ReLU after every convolution).
"""
from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

# MLX lowers a 3D convolution to one matrix product over the unfolded input, which
# for a full-resolution nnU-Net patch can pass Metal's largest buffer. Outputs are
# computed in depth slabs whose unfolded input stays under this many elements.
UNFOLDED_ELEMENTS_PER_SLAB = 1 << 28


def conv3d(x, weight, stride, padding):
    """`mx.conv3d` over NDHWC input, in depth slabs of the output."""
    kernel = weight.shape[1:4]
    x = mx.pad(x, [(0, 0), *((size, size) for size in padding), (0, 0)])
    output = [(x.shape[1 + axis] - kernel[axis]) // stride[axis] + 1 for axis in range(3)]
    per_row = output[1] * output[2] * math.prod(kernel) * x.shape[-1]
    rows = max(1, UNFOLDED_ELEMENTS_PER_SLAB // per_row)
    slabs = []
    for start in range(0, output[0], rows):
        stop = min(output[0], start + rows)
        source = x[:, start * stride[0]:(stop - 1) * stride[0] + kernel[0]]
        slab = mx.conv3d(source, weight, stride=tuple(stride))
        mx.eval(slab)
        slabs.append(slab)
    return slabs[0] if len(slabs) == 1 else mx.concatenate(slabs, axis=1)


class MLXPlainConvUNet:
    def __init__(self, architecture: dict, weights: dict[str, np.ndarray]):
        if architecture["name"] != "PlainConvUNet":
            raise NotImplementedError(f"Unsupported architecture: {architecture['name']}")
        self.architecture = architecture
        self.weights = {name: mx.array(value.astype(np.float32)) for name, value in weights.items()}

    def _block(self, x, prefix, stride, kernel):
        w = self.weights
        x = conv3d(x, w[prefix + ".conv.weight"], stride, [size // 2 for size in kernel]) + w[prefix + ".conv.bias"]
        mean = mx.mean(x, axis=(1, 2, 3), keepdims=True)
        variance = mx.var(x, axis=(1, 2, 3), keepdims=True)
        x = (x - mean) * mx.rsqrt(variance + self.architecture["instanceNormEpsilon"])
        x = x * w[prefix + ".norm.weight"] + w[prefix + ".norm.bias"]
        return mx.where(x >= 0, x, x * self.architecture["negativeSlope"])

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Logits of an NDHWC float32 batch, NDHWC."""
        a, w = self.architecture, self.weights
        kernels, strides = a["kernels"], a["strides"]
        stages = len(a["featuresPerStage"])
        h = mx.array(x)
        skips = []
        for stage, count in enumerate(a["convolutionsPerStage"]):
            for index in range(count):
                h = self._block(h, f"encoder.stages.{stage}.0.convs.{index}",
                                strides[stage] if index == 0 else [1, 1, 1], kernels[stage])
            skips.append(h)
        for stage, count in enumerate(a["convolutionsPerDecoderStage"]):
            h = mx.conv_transpose3d(h, w[f"decoder.transpconvs.{stage}.weight"],
                                    stride=tuple(strides[-1 - stage])) + w[f"decoder.transpconvs.{stage}.bias"]
            h = mx.concatenate([h, skips[-2 - stage]], axis=-1)
            for index in range(count):
                h = self._block(h, f"decoder.stages.{stage}.convs.{index}", [1, 1, 1], kernels[-2 - stage])
        head = f"decoder.seg_layers.{stages - 2}"
        h = conv3d(h, w[head + ".weight"], [1, 1, 1], [0, 0, 0]) + w[head + ".bias"]
        mx.eval(h)
        return np.array(h, copy=True)
