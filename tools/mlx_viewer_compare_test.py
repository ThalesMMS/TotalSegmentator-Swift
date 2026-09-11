import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from mlx_compare_viewer_benchmark import compare_viewer
from mlx_compare_segmentations import WEIGHT_HASHES
from prepare_mlx_model import sha256, write_json


class ViewerComparisonTests(unittest.TestCase):
    def evaluate(self, *, change_one_ulp=False, change_affine=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference, native = root / "reference", root / "native"
            reference.mkdir()
            native.mkdir()
            expected = np.arange(8, dtype="<f4")
            actual = expected.copy()
            if change_one_ulp:
                actual[1] = np.nextafter(actual[1], np.float32(2))
            expected.tofile(reference / "normalized.f32")
            actual.tofile(native / "normalized.f32")
            affine = np.diag([3., 3., 3., 1.])
            native_affine = affine.copy()
            if change_affine:
                native_affine[0, 3] += .0001
            write_json(reference / "metadata.json", {
                "canonicalAffine": np.diag([1.5, 1.5, 1.5, 1.]).tolist(), "canonicalSpacingXYZ": [1.5] * 3,
                "cropBoundsDHW": [[0, 2]] * 3, "preprocessedShapeDHW": [2] * 3,
                "normalizedFile": "normalized.f32", "normalizedSHA256": sha256(reference / "normalized.f32")})
            write_json(native / "normalized.json", {
                "schema": "ts-private-viewer-prepared-input-v1", "file": "normalized.f32", "dtype": "float32",
                "layout": "DHW-contiguous", "byteOrder": "little-endian", "shapeDHW": [2] * 3,
                "affineRAS": native_affine.ravel().tolist(), "affineLayout": "row-major-4x4"})
            np.ones(8, dtype=np.uint8).tofile(reference / "labels.u8")
            np.ones(8, dtype=np.uint8).tofile(native / "labels.u8")
            write_json(reference / "full-volume-manifest.json", {"cases": [{
                "name": "synthetic", "labelsFile": "labels.u8", "labelsSHA256": sha256(reference / "labels.u8"),
                "originalShapeXYZ": [2] * 3, "originalAffine": affine.tolist()}]})
            write_json(native / "result.json", {
                "schema": "ts-private-viewer-labels-v1", "shapeXYZ": [2] * 3, "affineRAS": affine.ravel().tolist(),
                "affineLayout": "row-major-4x4", "layout": "x-fastest", "labelDtype": "uint8", "payloadBytes": 8,
                "networkPrecision": "fp32", "weightsSHA256": WEIGHT_HASHES["fp32"], "accumulation": "referenceFloat16"})
            return compare_viewer(reference, native, precision="fp32", surface_metrics=True)

    def test_identical_export_passes_both_gates(self):
        report = self.evaluate()
        self.assertTrue(report["passed"])
        self.assertEqual(report["normalized"]["differentFloat32BitPatterns"], 0)
        self.assertTrue(report["labels"]["cases"][0]["originalGridGeometryChecked"])

    def test_one_ulp_input_change_fails_even_with_identical_labels(self):
        report = self.evaluate(change_one_ulp=True)
        self.assertFalse(report["passed"])
        self.assertEqual(report["normalized"]["differentFloat32BitPatterns"], 1)
        self.assertTrue(report["labels"]["passed"])

    def test_changed_prepared_affine_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "affine mismatch"):
            self.evaluate(change_affine=True)


if __name__ == "__main__":
    unittest.main()
