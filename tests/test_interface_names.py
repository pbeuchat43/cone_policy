# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
from dataclasses import replace
import unittest

from cone_policy import Capture, PolicySession
from cone_policy.policy_parameters import PARAMS


class InterfaceNames(unittest.TestCase):
    def test_issued_command_planner_counts_and_default_cruise_share_caller_vocabulary(self):
        session = PolicySession(motion_input="screened", clock_ns=lambda: 100)
        capture = Capture(
            sequence=10, acquisition_ns=100, exposure_ns=50, dt_s=1/30,
            observations=[(x, y) for x in (.6, 1.3, 2.) for y in (-.6, .6)],
            motion={"valid": True, "delta": (0., 0., 0.)}, max_age_ns=10,
            pan_rad=0., rgb_half_fov_rad=.65)
        result = session.step(capture)
        self.assertEqual(set(result.output.command), {"sequence", "speed_m_per_s", "steering_rad", "pan_command"})
        self.assertEqual(result.output.command["speed_m_per_s"], PARAMS.modes.cruise_speed_m_per_s)
        self.assertEqual(result.decision["accepted_observation_count"], 6)
        self.assertEqual(result.decision["new_cone_estimate_count"], 6)
        self.assertGreater(result.decision["triangle_count"], 0)
        cone_ids = {estimate["cone_id"] for estimate in result.decision["cone_estimates"]}
        self.assertEqual(len(cone_ids), 6)
        self.assertEqual({estimate["observation_count"] for estimate in result.decision["cone_estimates"]}, {1})
        self.assertTrue(result.decision["gate_cone_ids"])
        for first_id, second_id in result.decision["gate_cone_ids"]:
            self.assertIn(first_id, cone_ids)
            self.assertIn(second_id, cone_ids)
        repeated = session.step(replace(capture, sequence=11, exposure_ns=60))
        self.assertEqual(repeated.decision["new_cone_estimate_count"], 0)
        missed = session.step(replace(capture, sequence=12, exposure_ns=70, observations=[]))
        for decision in (repeated.decision, missed.decision):
            counts = {estimate["cone_id"]: estimate["observation_count"] for estimate in decision["cone_estimates"]}
            self.assertEqual(counts, dict.fromkeys(cone_ids, 2))
