"""Bounded regression tests for the offline Dataset297 converter."""
import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from prepare_mlx_model import (tensor_layout, expected_shapes, validate_state,
                               load_official_checkpoint)


class MLXConversionTests(unittest.TestCase):
    def test_convolution_layout_preserves_output_and_spatial_axes(self):
        weights = np.arange(2 * 3 * 4 * 5 * 6).reshape(2, 3, 4, 5, 6)
        converted, axes = tensor_layout("encoder.stages.0.0.convs.0.conv.weight", weights)
        self.assertEqual(axes, [0, 2, 3, 4, 1])
        self.assertEqual(converted.shape, (2, 4, 5, 6, 3))
        self.assertEqual(converted[1, 2, 3, 4, 0], weights[1, 0, 2, 3, 4])

    def test_transpose_convolution_swaps_channel_axes(self):
        weights = np.arange(2 * 3 * 4 * 5 * 6).reshape(2, 3, 4, 5, 6)
        converted, axes = tensor_layout("decoder.transpconvs.0.weight", weights)
        self.assertEqual(axes, [1, 2, 3, 4, 0])
        self.assertEqual(converted.shape, (3, 4, 5, 6, 2))
        self.assertEqual(converted[2, 1, 3, 4, 0], weights[0, 2, 1, 3, 4])

    def test_normalization_vector_is_not_transposed(self):
        weights = np.array([2., -1., 4.], dtype=np.float32)
        converted, axes = tensor_layout("encoder.stages.0.0.convs.0.norm.weight", weights)
        self.assertIsNone(axes)
        np.testing.assert_array_equal(weights, converted)

    def test_wrong_checkpoint_fails_before_pickle_load(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pth"
            path.write_bytes(b"not the pinned checkpoint")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_official_checkpoint(path)

    def test_shape_validation_rejects_extra_keys_wrong_axes_and_nonfinite(self):
        spec = {"features_per_stage": [2, 4], "input_channels": 1, "num_classes": 3,
                "n_conv_per_stage": [1, 1], "n_conv_per_stage_decoder": [1],
                "strides": [[1, 1, 1], [2, 2, 2]], "kernel_sizes": [[3, 3, 3], [3, 3, 3]]}
        state = {name: torch.zeros(shape) for name, shape in expected_shapes(spec, include_training_heads=True).items()}
        validate_state(state, spec)
        with self.assertRaisesRegex(ValueError, "Unexpected tensor keys"):
            validate_state({**state, "unknown": torch.zeros(1)}, spec)
        with self.assertRaisesRegex(ValueError, "Invalid tensor"):
            validate_state({**state, "decoder.transpconvs.0.weight": torch.zeros(2, 4, 2, 2, 2)}, spec)
        name = "encoder.stages.0.0.convs.0.conv.bias"
        with self.assertRaisesRegex(ValueError, "Invalid tensor"):
            validate_state({**state, name: torch.full((2,), float("nan"))}, spec)


if __name__ == "__main__":
    unittest.main()
