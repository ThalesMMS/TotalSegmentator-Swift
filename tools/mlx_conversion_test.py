"""Bounded regression tests for the offline catalog-driven converter."""
import copy
import hashlib
import json
import tempfile
from pathlib import Path
import unittest
import zipfile

import mlx.core as mx
import numpy as np
import torch

import mlx_plain_unet
import prepare_mlx_model
from mlx_bundle_equivalence import torch_network
from mlx_plain_unet import MLXPlainConvUNet
from prepare_mlx_model import (tensor_layout, expected_shapes, validate_state, load_official_checkpoint,
                               catalog_source, folds_in, fetch_source, export_model, model_specification,
                               convert_fold)

PLAIN = {"network_class_name": "dynamic_network_architectures.architectures.unet.PlainConvUNet",
         "arch_kwargs": {"n_stages": 3, "features_per_stage": [4, 8, 8], "conv_op": "torch.nn.modules.conv.Conv3d",
                         "kernel_sizes": [[1, 3, 3], [3, 3, 3], [3, 3, 3]],
                         "strides": [[1, 1, 1], [1, 2, 2], [2, 2, 2]],
                         "n_conv_per_stage": [1, 2, 1], "n_conv_per_stage_decoder": [1, 1], "conv_bias": True,
                         "norm_op": "torch.nn.modules.instancenorm.InstanceNorm3d",
                         "norm_op_kwargs": {"eps": 1e-05, "affine": True}, "dropout_op": None,
                         "dropout_op_kwargs": None, "nonlin": "torch.nn.LeakyReLU",
                         "nonlin_kwargs": {"inplace": True}},
         "_kw_requires_import": ["conv_op", "norm_op", "dropout_op", "nonlin"]}
DATASET = {"labels": {"background": 0, "a": 1, "b": 2}, "channel_names": {"0": "CT"}, "file_ending": ".nii.gz"}


def plans_with(architecture):
    return {"dataset_name": "Dataset315_thoraxCT", "plans_name": "nnUNetPlans",
            "configurations": {"3d_fullres": {"architecture": architecture}}}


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

    def test_catalog_gives_the_model_settings_and_refuses_licensed_and_excluded_datasets(self):
        total_fast = catalog_source(297)
        self.assertEqual(total_fast["tasks"], [{"task": "total", "profile": "fast"}])
        self.assertEqual((total_fast["trainer"], total_fast["configuration"], total_fast["folds"]),
                         ("nnUNetTrainer_4000epochs_NoMirroring", "3d_fullres", [0]))
        self.assertEqual((total_fast["step"], total_fast["resample"]), (.5, [3., 3., 3.]))
        self.assertEqual(catalog_source(775)["configuration"], "3d_fullres_high")
        self.assertEqual(catalog_source(315)["folds"], "all")
        with self.assertRaisesRegex(ValueError, "licensed tasks"):
            catalog_source(301)
        with self.assertRaises(ValueError):
            catalog_source(615)

    def test_all_folds_are_those_found_and_listed_folds_must_be_present(self):
        source = {"folder": "D", "trainer": "T", "plans": "P", "configuration": "C", "folds": "all"}
        names = ["D/T__P__C/fold_3/checkpoint_final.pth", "D/T__P__C/fold_0/checkpoint_final.pth",
                 "D/T__P__C/fold_1/debug.json", "D/X__P__C/fold_2/checkpoint_final.pth"]
        self.assertEqual(folds_in(names, source), [0, 3])
        with self.assertRaisesRegex(ValueError, r"lacks folds \[1\]"):
            folds_in(names, {**source, "folds": [0, 1]})

    def test_a_changed_archive_aborts_against_its_pin(self):
        source = catalog_source(298)
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            with zipfile.ZipFile(cache / f"{source['folder']}.zip", "w") as archive:
                archive.writestr("unrelated.txt", "not the upstream archive")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                fetch_source(298, cache)
            with self.assertRaisesRegex(ValueError, "no pinned hashes"):
                original = prepare_mlx_model.PINS
                try:
                    prepare_mlx_model.PINS = cache / "pins.json"
                    fetch_source(298, cache)
                finally:
                    prepare_mlx_model.PINS = original

    def test_both_plan_formats_are_read_and_unsupported_architectures_are_refused(self):
        _, spec = model_specification(plans_with(PLAIN), DATASET, "3d_fullres")
        self.assertEqual((spec["architecture"], spec["strides"][1]), ("PlainConvUNet", [1, 2, 2]))
        legacy = {"dataset_name": "D", "configurations": {"3d_fullres": {
            "UNet_class_name": "PlainConvUNet", "UNet_base_num_features": 4, "unet_max_num_features": 8,
            "n_conv_per_stage_encoder": [1, 1, 1], "n_conv_per_stage_decoder": [1, 1],
            "conv_kernel_sizes": [[3, 3, 3]] * 3, "pool_op_kernel_sizes": [[1, 1, 1], [2, 2, 2], [2, 2, 2]]}}}
        _, spec = model_specification(legacy, DATASET, "3d_fullres")
        self.assertEqual(spec["features_per_stage"], [4, 8, 8])

        residual = copy.deepcopy(PLAIN)
        residual["network_class_name"] = "dynamic_network_architectures.architectures.unet.ResidualEncoderUNet"
        kwargs = residual["arch_kwargs"]
        kwargs["n_blocks_per_stage"] = kwargs.pop("n_conv_per_stage")
        with self.assertRaisesRegex(NotImplementedError, "architecture ResidualEncoderUNet"):
            model_specification(plans_with(residual), DATASET, "3d_fullres")
        batch = copy.deepcopy(PLAIN)
        batch["arch_kwargs"]["norm_op"] = "torch.nn.BatchNorm3d"
        with self.assertRaisesRegex(NotImplementedError, "batch normalization"):
            model_specification(plans_with(batch), DATASET, "3d_fullres")

    def test_an_unsupported_architecture_leaves_no_bundle(self):
        residual = copy.deepcopy(PLAIN)
        residual["network_class_name"] = "dynamic_network_architectures.architectures.unet.ResidualEncoderUNet"
        residual["arch_kwargs"]["n_blocks_per_stage"] = residual["arch_kwargs"].pop("n_conv_per_stage")
        source = {**catalog_source(315), "configuration": "3d_fullres"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = {"plans.json": json.dumps(plans_with(residual)), "dataset.json": json.dumps(DATASET)}
            for name, text in files.items():
                (root / name).write_text(text)
            measured = {"archiveSHA256": "0" * 64,
                        "files": {name: hashlib.sha256(text.encode()).hexdigest() for name, text in files.items()}}
            output = root / "out" / "bundle"
            with self.assertRaises(NotImplementedError):
                export_model(source, root, [0], measured, output, dtype="float16")
            self.assertFalse(output.exists())
            self.assertEqual(list((root / "out").iterdir()) if (root / "out").exists() else [], [])

    def test_mlx_network_matches_pytorch_with_anisotropic_strides(self):
        _, spec = model_specification(plans_with(PLAIN), DATASET, "3d_fullres")
        torch.manual_seed(7)
        network = torch_network(spec)
        with torch.no_grad():
            for parameter in network.parameters():
                parameter.normal_(0, .3)
        converted, _, _, _ = convert_fold({"network_weights": network.state_dict()}, spec, "float32")
        architecture = {"name": "PlainConvUNet", "featuresPerStage": spec["features_per_stage"],
                        "convolutionsPerStage": spec["n_conv_per_stage"],
                        "convolutionsPerDecoderStage": spec["n_conv_per_stage_decoder"],
                        "kernels": spec["kernel_sizes"], "strides": spec["strides"],
                        "instanceNormEpsilon": spec["norm_epsilon"], "negativeSlope": spec["negative_slope"]}
        patch = np.random.default_rng(3).normal(size=(1, 1, 8, 16, 16)).astype(np.float32)
        with torch.inference_mode():
            reference = network(torch.from_numpy(patch)).numpy()
        candidate = MLXPlainConvUNet(architecture, converted)(patch.transpose(0, 2, 3, 4, 1))
        np.testing.assert_allclose(candidate.transpose(0, 4, 1, 2, 3), reference, atol=1e-4)

    def test_depth_slabs_match_one_convolution(self):
        rng = np.random.default_rng(1)
        x = mx.array(rng.normal(size=(1, 9, 10, 11, 3)).astype(np.float32))
        weight = mx.array(rng.normal(size=(4, 3, 3, 3, 3)).astype(np.float32))
        original = mlx_plain_unet.UNFOLDED_ELEMENTS_PER_SLAB
        try:
            mlx_plain_unet.UNFOLDED_ELEMENTS_PER_SLAB = 1000
            for stride in ([1, 1, 1], [2, 2, 2], [1, 2, 2]):
                whole = mx.conv3d(x, weight, stride=tuple(stride), padding=(1, 1, 1))
                np.testing.assert_array_equal(np.array(mlx_plain_unet.conv3d(x, weight, stride, [1, 1, 1])),
                                              np.array(whole))
        finally:
            mlx_plain_unet.UNFOLDED_ELEMENTS_PER_SLAB = original


if __name__ == "__main__":
    unittest.main()
