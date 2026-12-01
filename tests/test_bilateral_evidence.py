# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
"""Near gates establish reusable side labels when a prospective path bends into another fold."""
import unittest

import numpy as np

from cone_policy.policy import REAR_X, ConeEstimate, bilateral_evidence


class BilateralMemoryTest(unittest.TestCase):
    def setUp(self):
        self.cone_estimates = [ConeEstimate(i,np.array([x,y]),np.eye(2)*.001,observation_count=4)
                       for i,(x,y) in enumerate(((.6,.4),(.7,-.4),(1.3,.4),(1.4,-.4),
                                                  (2.4,.4),(3.1,-.4)),1)]
        self.gates = [(1,2),(3,2),(3,4),(5,4),(5,6)]
        self.path = [[REAR_X,0.]] + [((self.cone_estimates[a-1].mean+self.cone_estimates[b-1].mean)/2).tolist()
                                     for a,b in self.gates]

    def evidence(self, previous_width=None, relaxed=False):
        return bilateral_evidence(self.path,self.gates,self.cone_estimates,anchor_horizon=1.75,
                                  relaxed=relaxed,previous_width=previous_width)

    def test_only_near_gates_establish_persistent_side_labels(self):
        anchors,width = self.evidence()
        self.assertEqual(anchors,{1:1,2:-1,3:1,4:-1})
        self.assertAlmostEqual(width,.8)

    def test_large_width_change_requires_near_corroboration(self):
        # A fresh far-right endpoint corroborates the whole path but cannot
        # establish a 0.4 m width change around the turn on its own.
        self.cone_estimates[3].unseen = .6
        self.assertIsNone(self.evidence(1.2,relaxed=True))
        self.assertIsNotNone(self.evidence(.81,relaxed=True))
        self.assertIsNotNone(self.evidence(None,relaxed=True))
        self.cone_estimates[3].unseen = 0.
        self.assertIsNotNone(self.evidence(1.2,relaxed=True))


if __name__ == '__main__':
    unittest.main()
