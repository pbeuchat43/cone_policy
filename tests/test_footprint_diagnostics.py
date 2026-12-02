# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
import unittest
from unittest.mock import patch

import numpy as np

from cone_policy import Capture, PolicySession, policy
from cone_policy.policy import REAR_X, VEHICLE, clear_pursuit_arc


class FootprintDiagnostics(unittest.TestCase):
    def setUp(self):
        self.rows = [(x, side * .54) for x in (.45, 1.05, 1.65) for side in (-1, 1)]
        self.session = PolicySession(motion_input="screened", clock_ns=lambda: 1000)

    def capture(self, sequence, observations, valid=True):
        return self.session.step(Capture(
            sequence=sequence, acquisition_ns=1000, exposure_ns=sequence * 33333333, dt_s=1/30,
            observations=observations, max_age_ns=10000, pan_rad=0., rgb_half_fov_rad=.75,
            motion=dict(valid=valid, delta=(0., 0., 0.) if valid else None)))

    def test_winning_gates_use_the_evidence_already_validated_in_the_search(self):
        with patch.object(policy, 'bilateral_evidence', wraps=policy.bilateral_evidence) as evidence:
            result = self.capture(1, self.rows)
        self.assertEqual(result.decision['path_mode'], 'bilateral_delaunay')
        gates = result.decision['gate_cone_ids']
        self.assertEqual(sum(call.args[1] == gates for call in evidence.call_args_list), 1)

    def test_selected_arc_and_rejected_alternatives_are_separate(self):
        for seq in range(1, 4):
            result = self.capture(seq, self.rows)
        self.assertGreater(result.output.command['speed_m_per_s'], 0)
        self.assertEqual(result.decision['cone_contact']['selected_sweep'], 'clear')
        obstructed = self.capture(4, self.rows + [(0., .17)])
        self.assertEqual(obstructed.output.command['speed_m_per_s'], 0.)
        report = obstructed.decision['cone_contact']
        self.assertIsNone(report['selected_sweep'])
        self.assertGreater(report['rejected_sweeps']['possible_flange_brush'], 0)
        self.assertEqual(report['rejected_sweeps']['cone_center_in_footprint'], 0)
        invalid = self.capture(5, [], valid=False)
        self.assertIsNone(invalid.decision['cone_contact']['selected_sweep'])
        self.assertEqual(sum(invalid.decision['cone_contact']['rejected_sweeps'].values()), 0)

    def test_straight_curved_and_unresolved_sweeps(self):
        counts = dict.fromkeys(('possible_flange_brush', 'cone_center_in_footprint', 'clearance_uncertain'), 0)

        def check(steer, point, kind):
            with self.subTest(steer=steer, point=point):
                before = counts.copy()
                clear = clear_pursuit_arc(steer, .35, np.array([point]), rejected_sweeps=counts)
                self.assertEqual(clear, kind is None)
                if kind is not None:
                    before[kind] += 1
                self.assertEqual(counts, before)

        back = REAR_X - VEHICLE.rear_overhang_m
        for steering in (0., .2, -.2):
            check(steering, (0., 0.), 'cone_center_in_footprint')
            check(steering, (back - .012, 0.), 'possible_flange_brush')
            check(steering, (2., .8), None)
        check(.2, (back - VEHICLE.cone_radius_m - .0001, 0.), 'clearance_uncertain')
        check(0., (back - VEHICLE.cone_radius_m - .0001, 0.), None)
        check(0., (0., VEHICLE.half_width_m + VEHICLE.cone_radius_m), None)
        check(0., (0., VEHICLE.half_width_m), 'cone_center_in_footprint')

    def test_single_boundary_can_report_a_blocked_row(self):
        row = [(.16+i*.5, .7) for i in range(6)]
        for seq in range(1, 4):
            driving = self.capture(seq, row)
        self.assertEqual(driving.decision['path_mode'], 'single_boundary')
        self.assertEqual(driving.decision['cone_contact']['selected_sweep'], 'clear')
        stopped = self.capture(4, row + [(0., 0.)])
        self.assertEqual(stopped.output.command['speed_m_per_s'], 0.)
        self.assertIsNone(stopped.decision['cone_contact']['selected_sweep'])
        self.assertGreater(stopped.decision['cone_contact']['rejected_sweeps']['cone_center_in_footprint'], 0)
