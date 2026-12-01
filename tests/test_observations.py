# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
import unittest
from unittest.mock import patch

import numpy as np

from cone_policy.observations import admit_cone


class SpatialObservations(unittest.TestCase):
    def setUp(self):
        # Optical right/down/forward axes, translated 20 cm above the ground.
        self.optical_to_base = np.array([[0, 0, 1, 0], [-1, 0, 0, 0],
                                        [0, -1, 0, .2], [0, 0, 0, 1]])
        self.args = dict(class_id="blue_cone", valid=True, optical_xyz_m=(.25, .15, 2.2),
                         box_xywh=(40, 40, 12, 20), score=.9, depth_mm=np.zeros((80, 80), dtype=np.uint16),
                         intrinsics=(50, 0, 40, 0, 50, 40, 0, 0, 1), base_from_camera=self.optical_to_base)

    def test_coordinates_and_evidence(self):
        evidence = []
        self.assertEqual(admit_cone(**self.args, evidence=evidence), [2.2, -.25])
        np.testing.assert_allclose(evidence[0]["xyz_m"], (2.2, -.25, .05))
        self.assertFalse(evidence[0]["flat_floor"])

    def test_invalid_detections_and_raster_floor(self):
        for update in (dict(valid=False), dict(class_id="car"), dict(optical_xyz_m=(0, -.3, 1)),
                       dict(optical_xyz_m=(0, .18, -1)), dict(optical_xyz_m=(0, float("nan"), 1))):
            self.assertIsNone(admit_cone(**(self.args | update)))
        self.args["optical_xyz_m"] = (.25, .2, 1.)
        evidence = []
        with patch("cone_policy.observations.flat_floor_box", return_value=True) as floor:
            self.assertIsNone(admit_cone(**self.args, evidence=evidence))
            floor.assert_called_once()
        self.assertTrue(evidence[0]["flat_floor"])
