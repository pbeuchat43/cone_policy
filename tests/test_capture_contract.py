# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
"""Contract for admission, command expiry and retrying malformed captures."""
from dataclasses import replace
import unittest

from cone_policy import PolicySession
from cone_policy.command_output import finalize_command
from cone_policy.pan_policy import PanPolicy
from test_session import capture


class CaptureContractTests(unittest.TestCase):
    def test_unavailable_points_cannot_seed_commands_on_the_next_empty_capture(self):
        for mode in ({"motion_input": "screened"}, {"odometry_mode": "vo"}, {},
                     {"odometry_mode": "off"}, {"auto_recover": True}):
            for age, limit in ((-1, 10), (11, 10), (0, None)):
                with self.subTest(mode=mode, age=age, limit=limit):
                    session = PolicySession(clock_ns=lambda: 100, **mode)
                    def tick(sequence, points, age, limit):
                        frame = capture(sequence, observations=points)
                        if mode.get("odometry_mode") == "off":
                            frame = replace(frame, motion=dict(valid=False, delta=None))
                        return session.step(replace(frame, acquisition_ns=100-age, max_age_ns=limit,
                                                    floor=dict(grounded=True, height_error_m=0.)))
                    tick(1, [], 0, 10)
                    held = tick(2, capture(2).observations, age, limit)
                    self.assertFalse(held.output.fresh)
                    self.assertEqual(held.decision["cone_estimates"], [])
                    self.assertEqual(held.output.command["speed_m_per_s"], 0.)
                    following = tick(3, [], 0, 10)
                    self.assertTrue(following.output.fresh)
                    self.assertEqual(following.output.command["speed_m_per_s"], 0.)

    def test_fresh_empty_capture_can_use_valid_previously_seen_cones(self):
        session = PolicySession(motion_input="screened", clock_ns=lambda: 100)
        established = session.step(replace(capture(1), max_age_ns=100))
        self.assertGreater(established.output.command["speed_m_per_s"], 0.)
        empty = session.step(replace(capture(2), max_age_ns=100, observations=[]))
        self.assertEqual(empty.decision["new_cone_estimate_count"], 0)
        self.assertTrue(all(cone_estimate["unseen_s"] > 0 for cone_estimate in empty.decision["cone_estimates"]))
        self.assertGreater(empty.output.command["speed_m_per_s"], 0.)

    def test_clock_catching_up_after_admission_cannot_make_future_input_valid(self):
        # The capture is one nanosecond in the future when its cone evidence is first considered.
        clock = iter(range(99, 120)).__next__
        session = PolicySession(motion_input="screened", clock_ns=clock)
        held = session.step(replace(capture(1), acquisition_ns=100, max_age_ns=10))
        self.assertFalse(held.output.fresh)
        self.assertEqual(held.output.command["speed_m_per_s"], 0.)

    def test_standalone_dispatch_cannot_reenable_a_held_command(self):
        # Replay callers can enter directly at final command checks. The final
        # read can be in range even though there was no usable input for pan.
        session = PolicySession(motion_input="screened", clock_ns=lambda: 0)
        capture_result = session.step(capture(1))
        output = finalize_command(
            2, capture_result.decision, capture_result.motion, odometry_mode="vio",
            detector_age_ns=iter([-1, 0]).__next__, max_age_ns=10,
            pan=PanPolicy("preview"), pan_inputs=dict(dt_s=.05, pan_rad=0., rgb_half_fov_rad=.75))
        self.assertEqual(output.pan_record["mode"], "stale_hold")
        self.assertEqual(output.age_ns, 0)
        self.assertFalse(output.fresh)
        self.assertEqual(output.command["speed_m_per_s"], 0.)

    def test_bad_capture_can_be_corrected_without_consuming_the_sequence_or_resetting_the_scene(self):
        grounded = dict(grounded=True, height_error_m=0.)
        common_errors = [
            dict(pan_rad=float("nan")), dict(rgb_half_fov_rad=0.), dict(dt_s=0),
            dict(acquisition_ns=None), dict(max_age_ns=-1), dict(observations=[["bad", 2]]),
            dict(motion={}), dict(motion=dict(valid=True, delta=[0., 0.])),
        ]
        for mode in ({"motion_input": "screened"}, {"odometry_mode": "vo"}, {"auto_recover": True}):
            session = PolicySession(clock_ns=lambda: 0, **mode)
            frame = replace(capture(1), floor=grounded)
            first = session.step(replace(frame, motion=dict(frame.motion, tracking_epoch="A")))
            frame = replace(capture(2), floor=grounded)
            planner = session.planner
            errors = common_errors.copy()
            if mode.get("auto_recover"):
                errors.extend([dict(imu_samples=[dict(timestamp_ns=70_000_000)]),
                               dict(floor=dict(grounded=True, height_error_m=None)),
                               dict(imu_calibration=dict(rate_hz=0, base_from_imu=[[0.]]))])
            for fields in errors:
                with self.subTest(mode=mode, fields=fields):
                    sample = replace(frame, **fields)
                    candidate = replace(sample, motion=dict(sample.motion, tracking_epoch="B"))
                    with self.assertRaises(ValueError):
                        session.step(candidate)
                    self.assertIs(session.planner, planner)
                    self.assertEqual(session.previous_command, first.output.command)
            accepted = session.step(replace(frame, motion=dict(frame.motion, tracking_epoch="A")))
            self.assertTrue(accepted.motion["valid"])
            self.assertIs(session.planner, planner)
