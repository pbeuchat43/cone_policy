# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
import unittest
import numpy as np
from cone_policy.cone_geometry import flat_floor_box


class FloorGeometry(unittest.TestCase):
    def setUp(self):
        # Camera looking forward over slightly tilted ground. Optical Y is down.
        u,v = np.meshgrid(np.arange(160),np.arange(120))
        self.K = [140., 0., 80., 0., 140., 45., 0., 0., 1.]
        self.depth = np.rint(1000*.24/((v-45)/140+.14+.03*(u-80)/140)).clip(0,65535).astype(np.uint16)
        self.up = np.array([0.,-1.,0.])
        self.box = (82.,84.,24.,24.)

    def test_detects_flush_floor_on_a_slope(self):
        self.assertTrue(flat_floor_box(self.depth,self.K,self.up,self.box))

    def test_preserves_raised_object_and_incomplete_evidence(self):
        raised = self.depth.copy()
        raised[78:90,78:86] = (raised[78:90,78:86]*.80).astype(np.uint16)
        self.assertFalse(flat_floor_box(raised,self.K,self.up,self.box))
        self.assertFalse(flat_floor_box(self.depth*0,self.K,self.up,self.box))
        self.assertFalse(flat_floor_box(self.depth,self.K,self.up,(3.,84.,24.,24.)))
        self.assertFalse(flat_floor_box(np.full_like(raised,600),self.K,self.up,self.box))

    def test_preserves_small_raised_silhouette_in_an_oversized_box(self):
        raised = self.depth.copy()
        raised[77:80,76:80] = (raised[77:80,76:80]*.80).astype(np.uint16)
        self.assertFalse(flat_floor_box(raised,self.K,self.up,(82.,84.,64.,48.)))
