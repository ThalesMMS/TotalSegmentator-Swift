import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from mlx_compare_segmentations import compare, WEIGHT_HASHES, surface_distances, orthogonal_spacing_dhw
from prepare_mlx_model import sha256, write_json


class ComparisonGateTests(unittest.TestCase):
    def evaluate(self, expected, actual, *, precision="fp32", reported_precision="fp32", viewer=False, payload_bytes=None,
                 surface_metrics=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference"
            native = root / "native"
            (reference / "case").mkdir(parents=True)
            (native / "case").mkdir(parents=True)
            expected.astype(np.uint8).tofile(reference / "case/labels.u8")
            actual.astype(np.uint8).tofile(native / "case/labels.u8")
            affine = np.eye(4).tolist()
            write_json(reference / "full-volume-manifest.json", {"cases": [{
                "name": "case", "labelsFile": "case/labels.u8", "labelsSHA256": sha256(reference / "case/labels.u8"),
                "originalShapeXYZ": [len(expected), 1, 1], "originalAffine": affine}]})
            metadata = {
                "format": "ts-mlx-volume-result-v1", "file": "labels.u8", "layout": "x-fastest",
                "shapeXYZ": [len(expected), 1, 1], "affineRAS": np.eye(4).ravel().tolist(),
                "networkPrecision": reported_precision, "weightsSHA256": WEIGHT_HASHES[reported_precision],
                "accumulation": "referenceFloat16"}
            if viewer:
                metadata.pop("format")
                metadata.pop("file")
                metadata.update({"schema": "ts-private-viewer-labels-v1", "labelDtype": "uint8",
                                 "payloadBytes": actual.size if payload_bytes is None else payload_bytes,
                                 "affineLayout": "row-major-4x4"})
            write_json(native / "case/result.json", metadata)
            return compare(reference, native, precision=precision, surface_metrics=surface_metrics)

    def test_accepts_viewer_export_with_complete_geometry_and_provenance(self):
        expected = np.ones(3000, dtype=np.uint8)
        report = self.evaluate(expected, expected, viewer=True, surface_metrics=True)
        self.assertTrue(report["passed"])
        self.assertTrue(report["cases"][0]["originalGridGeometryChecked"])
        self.assertEqual(report["cases"][0]["perLabelSurface"]["1"],
                         {"status": "identical", "asdMM": 0., "hd95MM": 0.})

    def test_rejects_viewer_export_with_inconsistent_payload_size(self):
        expected = np.ones(3000, dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "metadata"):
            self.evaluate(expected, expected, viewer=True, payload_bytes=2999)

    def test_large_structure_dice_fails_even_when_global_agreement_passes(self):
        expected = np.zeros(3000, dtype=np.uint8)
        expected[:120] = 54
        actual = expected.copy()
        actual[:2] = 0
        report = self.evaluate(expected, actual)
        self.assertGreaterEqual(report["cases"][0]["labelAgreement"], .999)
        self.assertFalse(report["passed"])

    def test_disappearing_small_structure_fails(self):
        expected = np.zeros(3000, dtype=np.uint8)
        expected[0] = 54
        actual = expected.copy()
        actual[0] = 0
        report = self.evaluate(expected, actual)
        self.assertEqual(report["cases"][0]["vanishedReferenceLabels"], [54])
        self.assertFalse(report["passed"])

    def test_present_small_structure_records_dice_without_inflating_gate(self):
        expected = np.zeros(3000, dtype=np.uint8)
        expected[:2] = 54
        actual = expected.copy()
        actual[0] = 0
        report = self.evaluate(expected, actual)
        self.assertAlmostEqual(report["cases"][0]["perLabelDice"]["54"], 2/3)
        self.assertTrue(report["passed"])

    def test_precision_cannot_be_relabelled_to_weaken_the_threshold(self):
        expected = np.zeros(3000, dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "precision/weight provenance"):
            self.evaluate(expected, expected, precision="fp16", reported_precision="fp32")

    def test_surface_distances_use_physical_axis_spacing(self):
        expected = np.zeros((5, 5, 5), dtype=np.uint8)
        actual = expected.copy()
        expected[1, 2, 2] = 54
        actual[2, 2, 2] = 54
        result = surface_distances(expected.ravel(), actual.ravel(), 54, expected.shape, [4., 2., 1.])
        self.assertEqual(result["asdMM"], 4.)
        self.assertEqual(result["hd95MM"], 4.)

    def test_missing_structure_has_no_finite_surface_distance(self):
        expected = np.zeros((3, 3, 3), dtype=np.uint8)
        expected[1, 1, 1] = 54
        result = surface_distances(expected.ravel(), np.zeros(27, dtype=np.uint8), 54, expected.shape, [1., 1., 1.])
        self.assertEqual(result["status"], "missing_native")
        self.assertIsNone(result["asdMM"])
        self.assertIsNone(result["hd95MM"])

    def test_surface_spacing_rejects_shear(self):
        affine = np.eye(4)
        affine[0, 1] = .2
        with self.assertRaisesRegex(ValueError, "orthogonal"):
            orthogonal_spacing_dhw(affine)


if __name__ == "__main__":
    unittest.main()
