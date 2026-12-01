# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
"""Local landmark geometry at an entrance that widens before it divides."""
import unittest

import numpy as np

from cone_policy.policy import Policy, ConeEstimate


class ForkPolicy(unittest.TestCase):
    def test_widening_approach_recovers_then_targets_one_passage(self):
        # Reduced D455 frame 495 Kalman state (ID, robot-frame x/y, unseen s).
        # The two near rows were already known. The old approach stopped when
        # its short path lost recent support and the next genuine gates widened.
        landmarks = [(47,.622,.813,.100), (50,1.322,.857,0), (51,.154,-.797,.633),
                     (52,.893,-.911,0), (53,1.982,.860,0), (54,1.537,-1.013,0),
                     (55,2.201,-1.106,0), (56,2.711,.817,0), (57,2.909,-1.197,0),
                     (58,3.181,-.233,0), (59,3.416,.738,0), (60,3.590,-1.292,0)]
        for sign in (-1,1):
            policy = Policy()
            policy.cone_estimates = [ConeEstimate(i,np.array([x,sign*y]),np.eye(2)*.001,observation_count=4,unseen=age)
                             for i,x,y,age in landmarks]
            policy.next_cone_id = 61
            policy.remembered_width = 1.6434
            policy.sides = {47:sign, 50:sign, 51:-sign, 52:-sign}
            observations = [(x,sign*y) for _,x,y,age in landmarks if age==0]
            decision = policy.step((0,0,0),observations,dt=1/30)
            self.assertEqual(decision['path_mode'],'bilateral_delaunay')
            self.assertEqual(decision['gate_search'],'unified')
            positions = {t.cone_id:t.mean for t in policy.cone_estimates}
            self.assertTrue(any(np.linalg.norm(positions[a]-positions[b])>1.776
                                for a,b in decision['gate_cone_ids']))
            self.assertLess(abs(decision['target'][1]),.25)
            gates = decision['gate_cone_ids']
            # ID 58 is the first divider cone. Once selected, all far gates
            # in this capture join it to one outer row. Reflection preserves IDs.
            first_split = next(i for i,g in enumerate(gates) if 58 in g)
            self.assertGreater(first_split,0)
            self.assertGreaterEqual(len(gates)-first_split,2)
            outer = set()
            for a,b in gates[first_split:]:
                self.assertIn(58,(a,b))
                outer.add(b if a==58 else a)
            self.assertTrue(outer <= {53,56,59} or outer <= {54,55,57,60})

    def test_established_row_precedes_an_exceptional_wide_gate(self):
        # Near a rejoin, a distant second row can create a geometrically legal
        # wide path before it supports the normal bilateral handover.
        for sign in (-1,1):
            near = [(x,sign*.60) for x in np.arange(.35,4.4,.55)]
            far = [(x,-sign*1.40) for x in np.arange(.46,4.3,.55)]
            policy = Policy()
            for _ in range(4):
                policy.step((0,0,0),near)
            decision = policy.step((0,0,0),near+far)
            self.assertEqual(decision['path_mode'],'single_boundary')
            self.assertAlmostEqual(decision['steering_rad'],0.,places=5)
            # The same wide lane becomes supported once its opposite endpoints repeat.
            next_decision = policy.step((0,0,0),near+far)
            self.assertEqual(next_decision['path_mode'],'bilateral_delaunay')
            self.assertAlmostEqual(next_decision['measured_width_m'],2.,places=5)


if __name__ == '__main__':
    unittest.main()
