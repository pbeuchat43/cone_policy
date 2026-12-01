# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
import json
import math
import unittest
from unittest.mock import patch

from cone_policy import pursuit_gaze as gaze
from cone_policy.pursuit_gaze import pursuit_gaze


def corner(sign=1):
    # Tangent is horizontal at the target. The steering target itself has zero bearing.
    return dict(path=[(.4, .6*sign), (1., 0.), (1.6, .6*sign)], target=[1., 0.],
                path_mode="bilateral_delaunay", remembered_width_m=1.2)


def cone_estimate(cone_id, xy, age=0., observation_count=3):
    return dict(cone_id=cone_id, xy=xy, unseen_s=age, observation_count=observation_count)


class PursuitGazeTests(unittest.TestCase):
    def setUp(self):
        # These curvature, width and prediction fixtures supply an exact wheel anchor.
        pan = gaze.PARAMS.pan._replace(pursuit_preview_radius_m=0.)
        self.enterContext(patch.object(gaze, "PARAMS", gaze.PARAMS._replace(pan=pan)))

    def test_straight_uses_exact_target_and_physical_pivot(self):
        decision = dict(path=[(-.16, 0.), (.3, 0.), (.3, 0.), (3., 0.)], target=[1.3, 0.])
        bearing, info = pursuit_gaze(decision, None, (.1, .2))
        self.assertAlmostEqual(bearing, math.atan2(-.2, 1.2))
        self.assertEqual(info["lateral_offset_m"], 0.)
        self.assertEqual(info["predicted_target_xy"], decision["target"])

    def test_local_signed_curvature_turns_gaze_inside_mirrored_corner(self):
        for sign in (-1, 1):
            bearing, info = pursuit_gaze(corner(sign), None, (0., 0.))
            self.assertAlmostEqual(info["curvature_per_m"], sign*math.sqrt(2)/.4)
            self.assertAlmostEqual(info["lateral_offset_m"], sign*.60)
            self.assertAlmostEqual(bearing, math.atan2(sign*.60, 1.))

    def test_gentler_turn_uses_gain_before_reaching_width_limit(self):
        path = [(.25, .075), (1., 0.), (1.75, .075)]
        _, info = pursuit_gaze(dict(path=path, target=[1., 0.]), None, (0., 0.))
        self.assertAlmostEqual(info["lateral_offset_m"], .25 * 2 * math.sin(math.atan(.1))/.4)

    def test_skewed_gate_caps_at_selected_inner_cones_normal_distance(self):
        decision = corner()
        decision.update(gate_cone_ids=[(42, 31), (31, 50)], cone_estimates=[
            cone_estimate(31, (1.3, .16)), cone_estimate(42, (.7, -.16)), cone_estimate(50, (1.9, 1.04)),
            cone_estimate(99, (1., .01)),
        ])
        bearing, info = pursuit_gaze(decision, None, (0., 0.))
        self.assertEqual((info["cap_source"], info["boundary_cone_id"]), ("gate", 31))
        self.assertAlmostEqual(info["offset_cap_m"], .16)
        self.assertAlmostEqual(bearing, math.atan2(.16, 1.))

    def test_nearby_gate_constrains_offset_by_its_width_and_its_actual_inner_endpoint(self):
        # At this rising gate the inner cone is .40 m inside; half the width is .20.
        path = [(.4, .6), (1., 0.), (1.2, .2), (1.6, .6)]
        decision = dict(path=path, target=[1., 0.], path_mode="bilateral_delaunay",
                        gate_cone_ids=[(1, 2), (3, 4)], cone_estimates=[
                            cone_estimate(1, (.8, .2), age=.8), cone_estimate(2, (1.2, -.2)),
                            cone_estimate(3, (1.1, .40)), cone_estimate(4, (1.30, 0.)),
                        ])
        _, info = pursuit_gaze(decision, None, (0., 0.))
        self.assertEqual(info["boundary_cone_id"], 3)
        self.assertAlmostEqual(info["lateral_offset_m"], .20)
        # Small zigzags of alternating gate midpoints put the fresh gate center
        # below the target's normal. The inner cone is .10 m inside, half-width .15.
        path = [(.6, .4), (.9, -.05), (1., 0.), (1.1, -.05), (1.4, .4)]
        cone_estimates = []
        gates = []
        for i, (x, y) in enumerate(path[1:]):
            gates.append((2*i, 2*i+1))
            age = 0. if i == 2 else .8
            cone_estimates.extend([cone_estimate(2*i, (x, y+.15), age=age), cone_estimate(2*i+1, (x, y-.15), age=age)])
        decision.update(path=path, gate_cone_ids=gates, cone_estimates=cone_estimates)
        _, info = pursuit_gaze(decision, None, (0., 0.))
        self.assertEqual(info["boundary_cone_id"], 4)
        self.assertAlmostEqual(info["offset_cap_m"], .10)

    def test_row_selection_excludes_outer_stale_unconfirmed_and_remote_cones(self):
        decision = corner()
        decision.update(path_mode="single_boundary", boundary_side="left",
                        boundary_cone_ids=[1, 2, 3, 4], cone_estimates=[
                            cone_estimate(1, (.95, .02), age=.5), cone_estimate(2, (1., .03), observation_count=1),
                            cone_estimate(3, (1.3, .28)), cone_estimate(4, (1.85, .01)), cone_estimate(99, (1., .005)),
                        ])
        bearing, info = pursuit_gaze(decision, None, (0., 0.))
        self.assertEqual((info["cap_source"], info["boundary_cone_id"]), ("row", 3))
        self.assertAlmostEqual(bearing, math.atan2(.28, 1.))
        for updates in (dict(boundary_side="right"), dict(boundary_cone_ids=[1, 2, 4])):
            _, info = pursuit_gaze(dict(decision, remembered_width_m=.8, **updates), None, (0., 0.))
            self.assertEqual(info["cap_source"], "remembered")
            self.assertAlmostEqual(info["lateral_offset_m"], .4)
        _, info = pursuit_gaze(dict(decision, boundary_cone_ids=[], remembered_width_m=None), None, (0., 0.))
        self.assertEqual(info["cap_source"], "nominal")
        self.assertAlmostEqual(info["lateral_offset_m"], .6)

    def test_window_near_short_path_end_still_estimates_signed_bend(self):
        path = [(.70, .12), (.80, .02), (.90, 0.)]
        _, info = pursuit_gaze(dict(path=path, target=path[-1]), None, (0., 0.))
        self.assertGreater(info["curvature_per_m"], 0.)
        self.assertGreater(info["tangent_xy"][0], .9)

    def test_predicts_biased_world_point_then_subtracts_the_pivot(self):
        # Inverse rotation of (.8, .5) by atan2(3,4) gives (.94, -.08).
        for sign in (-1, 1):
            bearing, info = pursuit_gaze(corner(sign), (.2, .1*sign, sign*math.atan2(3, 4)), (.1, .2*sign))
            self.assertTrue(info["prediction_applied"])
            self.assertAlmostEqual(info["predicted_target_xy"][0], .94)
            self.assertAlmostEqual(info["predicted_target_xy"][1], -.08*sign)
            self.assertAlmostEqual(bearing, math.atan2(-.28*sign, .84))
            json.dumps(info, allow_nan=False)

    def test_none_or_invalid_increment_uses_static_offset_target(self):
        for delta in (None, (), [0., 0.], [0., 0., float("nan")], [0., None, 0.]):
            bearing, info = pursuit_gaze(corner(-1), delta, (0., 0.))
            self.assertFalse(info["prediction_applied"])
            self.assertEqual(info["predicted_target_xy"], info["offset_target_xy"])
            self.assertAlmostEqual(bearing, math.atan2(-.6, 1.))
            json.dumps(info, allow_nan=False)

    def test_missing_target_or_degenerate_path_gives_no_bearing(self):
        for view in ({}, dict(path=[(0., 0.), (0., 0.)], target=(0., 0.)), dict(path=corner()["path"])):
            self.assertIsNone(pursuit_gaze(view, None, (0., 0.))[0])

    def test_real_adaptive_planner_target_is_the_anchor_at_each_speed(self):
        from cone_policy.policy import Policy
        cones = [(x+.1*side, side*.6) for x in (.5, 1., 1.5, 2., 2.5, 3.) for side in (-1, 1)]
        for dx, lookahead in ((0., .75), (.23, 1.60)):
            decision = Policy(speed_m_per_s=3., adaptive=True).step((dx, 0., 0.), cones, dt=.1)
            self.assertEqual(decision["lookahead_m"], lookahead)
            self.assertEqual(decision["state"], "driving")
            _, info = pursuit_gaze(decision, None, (0., 0.))
            self.assertEqual(info["pursuit_target_xy"], decision["target"])
            self.assertEqual(info["preview_target_source"], "wheel_target")
            self.assertEqual(info["preview_actual_radius_m"], lookahead)
            self.assertEqual(info["predicted_target_xy"], decision["target"])


class ShippedCameraRadiusTests(unittest.TestCase):
    def test_nominal_camera_matches_fixed_wheels_and_keeps_its_radius_with_adaptive_wheels(self):
        from cone_policy.policy import Policy
        cones = [(x+.1*side, side*.6) for x in (.5, 1., 1.5, 2., 2.5, 3.) for side in (-1, 1)]
        for adaptive, dx, wheel_radius in ((False, 0., 1.), (True, 0., .75), (True, .23, 1.60)):
            with self.subTest(adaptive=adaptive, dx=dx):
                decision = Policy(speed_m_per_s=3., adaptive=adaptive).step((dx, 0., 0.), cones, dt=.1)
                self.assertEqual(decision["lookahead_m"], wheel_radius)
                self.assertEqual(decision["state"], "driving")
                _, info = pursuit_gaze(decision, None, (0., 0.))
                self.assertEqual(info["preview_target_source"], "circle_intersection")
                self.assertEqual(info["preview_requested_radius_m"], 1.)
                self.assertAlmostEqual(info["preview_actual_radius_m"], 1.)
                self.assertAlmostEqual(info["preview_target_xy"][0], .84)
                self.assertAlmostEqual(info["preview_target_xy"][1], 0.)
                if adaptive:
                    self.assertNotEqual(info["preview_target_xy"], decision["target"])
                else:
                    self.assertEqual(info["preview_target_xy"], decision["target"])
