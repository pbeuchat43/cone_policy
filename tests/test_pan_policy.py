# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
import math
import unittest
from unittest.mock import patch

from cone_policy import pan_policy
from cone_policy.pan_policy import PAN_RULES, PanPolicy
from cone_policy.pan_servo import PAN_LIMIT_RAD, PanServo


STRAIGHT = [(0., 0.), (1., 0.), (2., 0.)]
FOV = math.radians(40)


def decision(points=(), path=(), *, age=0., observation_count=3):
    return {"cone_estimates": [{"cone_id": i, "xy": p, "observation_count": observation_count, "unseen_s": age}
                       for i, p in enumerate(points)],
            "state": "driving" if path else "stopped", "path": path,
            "target": path[1] if path else None, "lookahead_m": 1.}


def settled(rule, view, *, pivot_xy=(0., 0.), frames=90, fresh=True):
    policy = PanPolicy(rule)
    angle = 0.
    results = []
    for _ in range(frames):
        info = policy.update(view, 1/30, angle, math.radians(40), pivot_xy=pivot_xy, fresh=fresh)
        angle = info["command"] * PAN_LIMIT_RAD
        results.append(info)
    return results


class PanRulesTests(unittest.TestCase):
    def test_fixed_preserves_center_with_bent_path(self):
        view = decision([(1., 1.)], [(0., 0.), (1., 1.), (2., 1.)])
        self.assertTrue(all(r["command"] == 0. for r in settled("fixed", view)))

    def test_preview_uses_point_two_metres_along_path_and_camera_pivot(self):
        view = decision(path=[(-.16, 0.), (.84, 0.), (.84, 2.), (10., 2.)])
        info = settled("preview", view, pivot_xy=(-.16, 0.))[-1]
        self.assertAlmostEqual(math.degrees(info["preview_rad"]), 45., places=6)
        self.assertGreater(info["command"], .70)
        self.assertLess(info["command"], .76)

    def test_pursuit_preview_uses_predicted_bearing_for_its_command(self):
        policy = PanPolicy("pursuit-preview")
        info = policy.update(decision(path=STRAIGHT), .1, 0., FOV, ego_delta=(0., 0., .1))
        self.assertEqual(info["mode"], "pursuit-preview")
        self.assertAlmostEqual(info["target_rad"], -.1)
        self.assertAlmostEqual(info["preview_rad"], -.1)
        self.assertLess(info["command"], 0.)

    def test_coverage_points_toward_near_row_and_mirrors_with_layout(self):
        pts = [(.55, .8), (1.35, .75), (2.3, .79), (3., .75)]
        left = settled("coverage", decision(pts, STRAIGHT))[-1]
        right = settled("coverage", decision([(x, -y) for x,y in pts], STRAIGHT))[-1]
        self.assertGreater(left["command"], .25)
        self.assertAlmostEqual(right["command"], -left["command"], places=6)
        self.assertEqual(left["scored_cone_estimate_count"], 4)

    def test_symmetric_visible_rows_stay_centered_and_stale_cone_estimates_expire(self):
        points = [(x, side*.60) for x in (1.3, 2., 2.7) for side in (-1,1)]
        self.assertEqual(settled("coverage", decision(points, STRAIGHT))[-1]["command"], 0.)
        out = settled("coverage", decision([(.7, 1.)], STRAIGHT, age=1.8))[-1]
        self.assertEqual(out["scored_cone_estimate_count"], 0)
        self.assertEqual(out["command"], 0.)

    def test_all_rules_search_after_half_second_from_last_supported_exposure(self):
        supported = decision([(.55, -.8)], [(0., 0.), (1., -.5), (2., -.5)])
        for rule in PAN_RULES:
            with self.subTest(rule=rule):
                policy = PanPolicy(rule)
                first = policy.update(supported, .1, 0., FOV)
                # A replayed driving decision on a detector dropout has no fresh support.
                stale = policy.update(supported, .49, first["command"] * PAN_LIMIT_RAD, FOV, fresh=False)
                self.assertEqual(stale["command"], first["command"])
                search = policy.update(supported, .01, stale["command"] * PAN_LIMIT_RAD, FOV, fresh=False)
                self.assertEqual(search["mode"], "search")
                self.assertEqual(search["target_rad"], PAN_LIMIT_RAD)
                self.assertGreater(search["command"], stale["command"])

    def test_first_unsupported_capture_establishes_time_origin(self):
        policy = PanPolicy("preview")
        first = policy.update(decision(), 3., 0., FOV)
        self.assertEqual(first["mode"], "preview")
        almost = policy.update(decision(), .499, 0., FOV)
        self.assertEqual(almost["command"], 0.)
        start = policy.update(decision(), .001, 0., FOV)
        self.assertEqual(start["mode"], "search")

    def test_default_search_holds_at_each_estimated_extreme_then_parks(self):
        dt = .125
        dt_ns = 125_000_000
        policy = PanPolicy("hybrid")
        servo = PanServo(rate_rad_per_s=math.radians(40))
        holds = []
        departures = []
        previous = None
        for frame in range(240):
            now = frame * dt_ns
            # Slow servo and two captures of delivery delay put the command well ahead of the shaft.
            angle = servo.angle_at(now)
            info = policy.update(decision(), dt, angle, FOV)
            servo.submit(now + 2 * dt_ns, info["command"])
            if previous is not None:
                self.assertLessEqual(abs(info["command"] - previous["command"]) * PAN_LIMIT_RAD,
                                     math.radians(75) * dt + 1e-12)
                if info["search_phase"] == "hold" and previous["search_phase"] != "hold":
                    holds.append((frame, angle))
                if previous["search_phase"] == "hold" and info["search_phase"] != "hold":
                    departures.append(frame)
                if previous["mode"] == "parked":
                    self.assertEqual(info["mode"], "parked")
                    self.assertEqual((angle, info["command"]), (0., 0.))
            previous = info
        self.assertEqual([angle for _, angle in holds], [PAN_LIMIT_RAD, -PAN_LIMIT_RAD] * 2)
        self.assertEqual([(end - start) * dt for end, (start, _) in zip(departures, holds)], [1.] * 4)
        self.assertEqual(info["mode"], "parked")
        self.assertEqual(info["search_extrema_completed"], 4)

    def test_one_cycle_and_zero_cycles_are_configurable(self):
        for cycles in (0, 1):
            with self.subTest(cycles=cycles), patch.object(
                    pan_policy, "_PAN", pan_policy._PAN._replace(search_cycles=cycles)):
                out = settled("preview", decision(), frames=600)
                self.assertEqual(out[-1]["search_extrema_completed"], 2 * cycles)
                self.assertEqual(out[-1]["mode"], "parked" if cycles else "preview")
                if cycles == 0:
                    self.assertTrue(all(item["command"] == 0. for item in out))
                    self.assertEqual(out[-1]["search_phase"], "disabled")

    def test_hybrid_favors_chosen_path_over_larger_cluster_on_other_side(self):
        left_points = [(.7, .9), (1.3, 1.), (2.1,.85), (2.8,1.)]
        view = decision(left_points, [(0.,0.),(.6,-.2),(1.4,-.7),(2.,-1.)])
        coverage = settled("coverage",view)[-1]["command"]
        hybrid = settled("hybrid",view)[-1]["command"]
        self.assertLess(hybrid, coverage)

    def test_reacquisition_interrupts_hold_in_all_rules_and_rearms_next_search(self):
        dt = .125
        supported = decision(path=STRAIGHT)
        for rule in PAN_RULES:
            with self.subTest(rule=rule):
                policy = PanPolicy(rule)
                angle = 0.
                for _ in range(20):
                    info = policy.update(decision(), dt, angle, FOV)
                    angle = info["command"] * PAN_LIMIT_RAD
                    if info["search_phase"] == "hold":
                        break
                self.assertEqual(info["search_phase"], "hold")
                info = policy.update(supported, dt, angle, FOV)
                self.assertEqual(info["mode"], rule)
                self.assertEqual(info["target_rad"], 0.)
                self.assertLess(info["command"], 1.)
                self.assertLessEqual(angle - info["command"] * PAN_LIMIT_RAD, math.radians(75) * dt + 1e-12)
                for _ in range(50):
                    info = policy.update(supported, dt, info["command"] * PAN_LIMIT_RAD, FOV)
                if rule == "fixed":
                    self.assertEqual(info["command"], 0.)
                self.assertEqual(policy.update(decision(), .49, 0., FOV)["mode"], rule)
                search = policy.update(decision(), .01, 0., FOV)
                self.assertEqual(search["target_rad"], PAN_LIMIT_RAD)
                self.assertEqual(search["search_extrema_completed"], 0)

    def test_reposition_reset_clears_search_without_jumping_to_center(self):
        obj = PanPolicy("hybrid")
        angle = 0.
        for _ in range(50):
            angle = obj.update(decision(),1/30,angle,math.radians(40))["command"] * math.pi/3
        self.assertGreater(angle, math.radians(20))
        obj.reset_scene()
        info = obj.update(decision(),1/30,angle,math.radians(40))
        self.assertNotEqual(info["mode"], "search")
        self.assertLessEqual(abs(info["command"]*math.pi/3-angle), math.radians(75)/30+1e-10)
