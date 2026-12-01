# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
import math
import unittest

import numpy as np

from cone_policy.policy import Policy, ConeEstimate, preferred_pursuit, single_boundary


class PreferredTarget(unittest.TestCase):
    def test_short_connected_gates_end_at_last_measured_midpoint(self):
        # Three staggered cones on each row put the last gate 0.86 m from the rear axle.
        points = [(x + stagger, y) for y, stagger in ((.55, 0), (-.55, .04))
                  for x in (-.12, .28, .68)]
        decision = Policy().step((0, 0, 0), points)
        self.assertEqual(decision["path_mode"], "bilateral_delaunay")
        self.assertEqual(len(decision["gate_cone_ids"]), 5)
        np.testing.assert_allclose(decision["target"], [.70, 0.])
        self.assertEqual(decision["target"], decision["path"][-1])

    def test_short_connected_gates_still_need_two_fresh_cones_on_each_side(self):
        points = [(x, .55) for x in (-.12, .28, .68)] + [(.32, -.55)]
        self.assertEqual(Policy().step((0, 0, 0), points)["state"], "stopped")

    def test_end_of_markings_slows_then_stops_while_cones_still_visible(self):
        cones = [(x + stagger, y) for y, stagger in ((.55, 0.), (-.55, .04))
                 for x in (-.12, .28, .68)]
        policy = Policy(speed_m_per_s=1.)
        records = []
        for frame in range(7):
            dx = .09
            visible = [(x-frame*dx, y) for x, y in cones if x-frame*dx > -.19]
            records.append(policy.step((dx if frame else 0., 0., 0.), visible, dt=.1))
        speeds = [p["speed_m_per_s"] for p in records]
        self.assertTrue(all(a >= b for a, b in zip(speeds, speeds[1:])))
        self.assertGreater(speeds[0], speeds[3])
        self.assertGreater(speeds[3], 0.)
        self.assertGreater(records[-1]["accepted_observation_count"], 0)
        self.assertEqual(records[-1]["reason"], "insufficient_forward_corridor")
        self.assertEqual((speeds[-1], records[-1]["target"]), (0., None))

    def test_backward_circle_crossing_cannot_validate_nearby_forward_endpoint(self):
        path = [(-.16, 0.), (-1.36, 0.), (.35, 0.)]
        self.assertEqual(preferred_pursuit(path, 1.), (0., None))

    def test_short_row_steers_using_rear_to_target_distance(self):
        # Confirmed cone estimates behind the camera can still anchor the fitted row.
        p = Policy()
        p.cone_estimates = [ConeEstimate(i, np.array([x, .77]), np.eye(2)*.001, observation_count=4)
                    for i, x in enumerate((-.62, -.19, .29, .72), 1)]
        p.next_cone_id = 5
        result = p.step((0, 0, 0), [(.29, .77), (.72, .77)])
        self.assertEqual(result["path_mode"], "single_boundary")
        np.testing.assert_allclose(result["target"], [.72, .17], atol=1e-9)
        self.assertEqual(result["path"][-1], result["target"])
        expected = math.atan2(2*.32*.17, .88**2 + .17**2)
        self.assertAlmostEqual(result["steering_rad"], expected)

    def test_credible_row_can_place_target_more_than_54_percent_sideways(self):
        for sign in (-1, 1):
            points = [(x, sign*1.19) for x in (.16, .66, 1.16, 1.66, 2.16)]
            p = Policy()
            p.step((0, 0, 0), points)
            decision = p.step((0, 0, 0), points)
            self.assertEqual(decision["path_mode"], "single_boundary")
            self.assertAlmostEqual(decision["target"][1], sign*.59)
            self.assertAlmostEqual(decision["steering_rad"], math.atan(2*.32*sign*.59))

    def test_motion_discontinuity_discards_the_row_mode_and_starts_new_cone_estimates(self):
        row = [(x, .7) for x in (.16, .66, 1.16, 1.66, 2.16)]
        for delta, covariance in ((None, None), ((0, 0, 0), -np.eye(3))):
            with self.subTest(delta=delta):
                planner = Policy()
                planner.step((0, 0, 0), row)
                supported = planner.step((0, 0, 0), row)
                self.assertEqual(supported["path_mode"], "single_boundary")
                previous_ids = {cone_estimate["cone_id"] for cone_estimate in supported["cone_estimates"]}

                stopped = planner.step(delta, row, delta_cov=covariance)
                self.assertEqual(stopped["reason"], "missing_or_discontinuous_vo")
                self.assertEqual(planner.previous_mode, "none")
                self.assertEqual(stopped["cone_estimates"], [])
                first = planner.step((0, 0, 0), row)
                self.assertEqual(first["state"], "stopped")
                self.assertTrue(previous_ids.isdisjoint(t["cone_id"] for t in first["cone_estimates"]))
                reacquired = planner.step((0, 0, 0), row)
                self.assertEqual(reacquired["path_mode"], "single_boundary")

    def test_unconfirmed_short_row_cannot_start_the_car(self):
        cone_estimates = [ConeEstimate(i, np.array([x, .65]), np.eye(2)*.001)
                  for i, x in enumerate((-.62, -.19, .29, .72))]
        self.assertIsNone(single_boundary(cone_estimates, {}, allow_cold=True))


if __name__ == "__main__":
    unittest.main()
