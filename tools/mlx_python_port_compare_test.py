import unittest

import numpy as np

from mlx_python_port_compare import compare


class PortComparisonTests(unittest.TestCase):
    def test_nonfinite_reference_cannot_pass(self):
        actual = np.zeros((1, 2, 2, 2, 118), dtype=np.float32)
        for value in [np.nan, np.inf, -np.inf]:
            reference = actual.copy()
            reference[0, 0, 0, 0, 1] = value
            with self.assertRaisesRegex(ValueError, "non-finite"):
                compare(actual, reference)

    def test_gate_checks_unsampled_channels_and_all_voxels(self):
        reference = np.zeros((1, 2, 2, 2, 118), dtype=np.float32)
        actual = reference.copy()
        actual[0, 1, 1, 1, 117] = 1.
        report = compare(actual, reference)
        self.assertFalse(report["passed"])
        self.assertEqual(report["logitCount"], 8 * 118)
        self.assertEqual(report["voxelCount"], 8)
        self.assertEqual(report["logitsOutsideTolerance"], 1)
        self.assertEqual(report["outsideTolerancePerChannel"][117], 1)
        self.assertEqual(report["labelDifferences"], 1)
        self.assertEqual(report["labelAgreement"], 7 / 8)

    def test_zero_logits_use_the_absolute_tolerance(self):
        reference = np.zeros((1, 1, 1, 1, 2), dtype=np.float32)
        self.assertTrue(compare(np.full_like(reference, 9e-5), reference)["passed"])
        self.assertFalse(compare(np.full_like(reference, 1.1e-4), reference)["passed"])

    def test_percentile_sample_includes_odd_channels(self):
        reference = np.zeros((1, 1, 1, 8192, 118), dtype=np.float32)
        actual = reference.copy()
        actual[..., 1::2] = 5e-5
        report = compare(actual, reference)
        self.assertTrue(report["passed"])
        self.assertGreater(report["sampledAbsoluteErrorPercentiles"]["p95"], 4.9e-5)


if __name__ == "__main__":
    unittest.main()
