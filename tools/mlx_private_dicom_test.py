#!/usr/bin/env python3
"""Synthetic geometry checks for the private DICOM reference generator."""
import unittest

import numpy as np

from mlx_private_dicom_reference import validate_geometry


def frames():
    return [{"shapeXY": [8, 6], "orientation": np.array([1., 0., 0., 0., 1., 0.]),
             "position": np.array([10., 20., z]), "pixelSpacing": np.array([.8, .7]),
             "slope": 1., "intercept": -1000. - z} for z in [6., 3., 0.]]


class GeometryTests(unittest.TestCase):
    def test_orders_slices_and_converts_lps_to_ras(self):
        ordered, spacing, affine = validate_geometry(frames())
        self.assertEqual([frame["position"][2] for frame in ordered], [0., 3., 6.])
        self.assertEqual(spacing, [.7, .8, 3.])
        np.testing.assert_equal(affine, [[-.7, 0, 0, -10], [0, -.8, 0, -20], [0, 0, 3, 0], [0, 0, 0, 1]])

    def test_rejects_missing_and_duplicate_positions(self):
        for changed_z in [2., 3.]:
            values = frames()
            values[-1]["position"][2] = changed_z
            with self.assertRaisesRegex(ValueError, "nonuniform"):
                validate_geometry(values)

    def test_rejects_in_plane_shift(self):
        values = frames()
        values[1]["position"][0] += .1
        with self.assertRaisesRegex(ValueError, "sheared"):
            validate_geometry(values)

    def test_rejects_changed_orientation(self):
        values = frames()
        values[1]["orientation"] = np.array([0., 1., 0., 1., 0., 0.])
        with self.assertRaisesRegex(ValueError, "orientation"):
            validate_geometry(values)


if __name__ == "__main__":
    unittest.main()
