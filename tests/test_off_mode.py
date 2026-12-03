# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
"""Drive from one cone exposure when the car has no ego-motion estimate."""
from dataclasses import replace
import unittest

from cone_policy import PolicySession
from cone_policy.policy import Policy
from test_session import LEFT, RIGHT, capture


def off_capture(seq, points, *, generation=0):
    return replace(capture(seq, observations=points),
                   motion=dict(valid=False, delta=None, camera_generation=generation))


class OffModeTests(unittest.TestCase):
    def setUp(self):
        self.session = PolicySession(odometry_mode="off", clock_ns=lambda: 100)

    def test_first_exposure_can_establish_either_side_of_a_row(self):
        for side, y in (("left", .60), ("right", -.60)):
            with self.subTest(side=side):
                self.session.reset()
                row = [(.4, y), (1.0, y), (1.6, y)]
                result = self.session.step(off_capture(1, row))
                decision = result.decision
                self.assertEqual(decision["path_mode"], "single_boundary")
                self.assertEqual(decision["boundary_side"], side)
                self.assertEqual(len(set(decision["boundary_cone_ids"])), 3)
                self.assertTrue(all(e["observation_count"] == 1 for e in decision["cone_estimates"]))
                self.assertGreater(result.output.command["speed_m_per_s"], 0.)

    def test_shifted_returns_replace_previous_positions_ids_and_sides(self):
        initial = self.session.step(off_capture(1, LEFT + RIGHT))
        self.assertEqual(initial.decision["path_mode"], "bilateral_delaunay")
        old_ids = {e["cone_id"] for e in initial.decision["cone_estimates"]}
        row = [(x - .08, y + .03) for x, y in LEFT[:3]]
        result = self.session.step(off_capture(2, row))
        d = result.decision
        self.assertEqual(d["matched_observation_count"], 0)
        self.assertEqual({tuple(e["xy"]) for e in d["cone_estimates"]}, set(row))
        self.assertTrue(old_ids.isdisjoint(e["cone_id"] for e in d["cone_estimates"]))
        self.assertEqual(d["path_mode"], "single_boundary")
        self.assertEqual(d["side_anchor_ids"], [])
        self.assertAlmostEqual(d["speed_reference_m_per_s"], initial.output.command["speed_m_per_s"])

    def test_estimation_only_display_also_replaces_the_previous_exposure(self):
        planner = Policy()
        planner.step(None, LEFT + RIGHT, estimation_only=True, uncompensated_speed_m_per_s=0.)
        result = planner.step(None, [(.34, .78)], estimation_only=True, uncompensated_speed_m_per_s=0.)
        self.assertEqual([e["xy"] for e in result["cone_estimates"]], [[.34, .78]])
        self.assertEqual(result["matched_observation_count"], 0)
        self.assertEqual(result["state"], "stopped")

    def test_previous_path_cannot_supply_missing_distinct_or_expired_observations(self):
        for points, deadline, count in (([], 100, 0), (LEFT[:1], 100, 1), (LEFT[:2] + LEFT[:1], 100, 2),
                                        (LEFT + RIGHT, None, 0), (LEFT + RIGHT, 99, 0)):
            with self.subTest(points=points, deadline=deadline):
                self.session.reset()
                first = self.session.step(off_capture(1, LEFT + RIGHT))
                self.assertGreater(first.output.command["speed_m_per_s"], 0.)
                frame = replace(off_capture(2, points), max_age_ns=deadline)
                result = self.session.step(frame)
                self.assertEqual(result.output.command["speed_m_per_s"], 0.)
                self.assertEqual(result.decision["path"], [])
                self.assertEqual(result.decision["accepted_observation_count"], count)
                self.assertEqual(len(result.decision["cone_estimates"]), count)

    def test_width_carries_into_a_one_sided_exposure_and_resets_with_the_scene(self):
        for restart in ("manual", "generation"):
            with self.subTest(restart=restart):
                self.session.reset()
                first = self.session.step(off_capture(1, LEFT + RIGHT))
                self.assertAlmostEqual(first.decision["remembered_width_m"], 1.60)
                row = self.session.step(off_capture(2, LEFT[:3]))
                self.assertEqual(row.decision["path_mode"], "single_boundary")
                self.assertAlmostEqual(row.decision["boundary_offset_m"], .80)
                if restart == "manual":
                    self.session.reset()
                    following = self.session.step(off_capture(1, LEFT[:3]))
                else:
                    boundary = self.session.step(off_capture(3, LEFT + RIGHT, generation=1))
                    self.assertEqual(boundary.output.command["speed_m_per_s"], 0.)
                    following = self.session.step(off_capture(4, LEFT[:3], generation=1))
                self.assertIsNone(following.decision["remembered_width_m"])
                self.assertEqual(following.decision["path_mode"], "single_boundary")
                self.assertAlmostEqual(following.decision["boundary_offset_m"], .60)


if __name__ == "__main__":
    unittest.main()
