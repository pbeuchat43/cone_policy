# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
"""One executable capture boundary shared by the simulator, car and replay."""
from dataclasses import replace
from functools import partial
from math import radians
import unittest

from cone_policy import Capture, PolicySession
from cone_policy.policy import Policy


LEFT = [(.40 + .55*i, .80) for i in range(7)]
RIGHT = [(.52 + .86*i, -.80) for i in range(5)]
CALIBRATION = dict(rate_hz=100, base_from_imu=[
    [1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]])


def capture(seq, *, observations=None):
    stamp = seq * 50_000_000
    return Capture(
        sequence=seq, acquisition_ns=0, exposure_ns=stamp, dt_s=.05,
        observations=LEFT + RIGHT if observations is None else observations,
        motion=dict(valid=True, delta=[0., 0., 0.]), max_age_ns=500_000_000,
        imu_calibration=CALIBRATION if seq == 1 else None,
        imu_samples=[dict(timestamp_ns=tick, angular_velocity_rad_per_s=[0., 0., 0.],
                          specific_force_m_per_s2=[0., 0., 9.80665])
                     for tick in range(stamp - 40_000_000, stamp + 1, 10_000_000)],
        pan_rad=0., rgb_half_fov_rad=radians(40))


class SessionTest(unittest.TestCase):
    def test_manual_restart_drops_width_cone_estimates_pan_and_last_issued_speed(self):
        session = PolicySession(motion_input="screened", clock_ns=lambda: 0)
        before = session.step(capture(1))
        self.assertAlmostEqual(before.decision["remembered_width_m"], 1.6)
        self.assertGreater(before.output.command["speed_m_per_s"], 0.)
        pan = session.pan
        session.reset()
        self.assertIsNot(session.pan, pan)
        self.assertEqual(session.previous_command["speed_m_per_s"], 0.)
        initial = session.step(capture(1, observations=LEFT))
        self.assertIsNone(initial.decision["remembered_width_m"])
        self.assertTrue(all(estimate["observation_count"] == 1 for estimate in initial.decision["cone_estimates"]))
        self.assertEqual(initial.output.command["speed_m_per_s"], 0.)
        confirmed = session.step(capture(2, observations=LEFT))
        self.assertEqual(confirmed.decision["path_mode"], "single_boundary")
        self.assertAlmostEqual(confirmed.decision["boundary_offset_m"], .60)
        self.assertGreater(confirmed.output.command["speed_m_per_s"], 0.)
        self.assertGreater(confirmed.output.command["pan_command"], 0.)

    def test_native_screen_and_gravity_handoff_reset_on_manual_restart(self):
        session = PolicySession(clock_ns=lambda: 0)
        anchor = session.step(capture(1))
        self.assertEqual(anchor.motion["reason"], "awaiting_anchor")
        native = capture(2)
        gravity = session.step(replace(native, motion=dict(native.motion, gravity_rig_m_per_s2=[0., 0., -9.8])))
        self.assertEqual(gravity.motion["first_gravity_sequence"], 2)
        self.assertEqual(gravity.motion["source"], "native")
        next_frame = session.step(capture(3))
        self.assertEqual(next_frame.motion["rejection_rule"], "gravity_g_plus_1")
        self.assertNotEqual(next_frame.motion["source"], "native")
        self.assertEqual(next_frame.motion["prior_command"][0], gravity.output.command["speed_m_per_s"])
        # A bad IMU interval latches the motion screen, independently of the planner.
        fault = session.step(replace(capture(4), imu_samples=[]))
        self.assertEqual(fault.motion["reason"], "invalid_gyro_interval")
        self.assertEqual(fault.output.command["speed_m_per_s"], 0.)
        session.reset()
        first = session.step(capture(1))
        self.assertIsNone(first.motion["first_gravity_sequence"])
        self.assertEqual(first.motion["reason"], "awaiting_anchor")

    def test_expiration_during_pan_suppresses_command_and_clears_continuation(self):
        # Two planner timestamps, a fresh detector result, then expiry while panning.
        clock = iter([1, 2, 3, 5, 6]).__next__
        session = PolicySession(motion_input="screened", clock_ns=clock,
                                planner_factory=partial(Policy, continuation_enabled=True))
        result = session.step(replace(capture(1), max_age_ns=4))
        self.assertEqual((result.policy_start_ns, result.policy_end_ns), (1, 2))
        self.assertGreater(result.decision["speed_m_per_s"], 0.)
        self.assertFalse(result.output.fresh)
        self.assertEqual(result.output.age_ns, 6)
        self.assertEqual(result.output.command["speed_m_per_s"], 0.)
        self.assertIsNone(session.planner.supported_path)

    def test_recovery_uses_fresh_observations_only(self):
        session = PolicySession(auto_recover=True, clock_ns=lambda: 10)
        floor = dict(grounded=True, height_error_m=0.)
        result = session.step(replace(capture(1), max_age_ns=None, floor=floor))
        self.assertFalse(result.motion["fresh_cones"])
        self.assertEqual(result.decision["cone_estimates"], [])
        self.assertEqual(result.output.command["speed_m_per_s"], 0.)
        self.assertIsNotNone(result.output.recovery_record)
        session.reset()
        self.assertIsNone(session.recovery)

    def test_explicit_epoch_drops_scene_in_native_raw_and_accepted_motion(self):
        for kwargs in ({}, {"odometry_mode": "vo"}, {"motion_input": "screened"}):
            with self.subTest(kwargs=kwargs):
                session = PolicySession(clock_ns=lambda: 0, **kwargs)
                for seq in (1, 2):
                    frame = capture(seq)
                    before = session.step(replace(frame, motion=dict(frame.motion, tracking_epoch=7)))
                self.assertAlmostEqual(before.decision["remembered_width_m"], 1.6)
                frame = capture(3, observations=LEFT)
                # The new estimator supplied a plausible number across the change.
                changed = session.step(replace(frame, motion=dict(frame.motion, tracking_epoch=8)))
                self.assertTrue(changed.motion["epoch_changed"])
                self.assertIsNone(changed.motion["delta"])
                self.assertEqual(changed.output.command["speed_m_per_s"], 0.)
                self.assertIsNone(changed.decision["remembered_width_m"])
                self.assertEqual(changed.decision["cone_estimates"], [])
                following = session.step(capture(4, observations=LEFT))
                self.assertTrue(following.motion["valid"])
                self.assertTrue(all(estimate["observation_count"] == 1
                                    for estimate in following.decision["cone_estimates"]))

    def test_recovery_waits_for_new_evidence_after_estimator_change_and_preserves_fault(self):
        floor = dict(grounded=True, height_error_m=0.)

        def tick(seq, generation, *, no_gyro=False):
            frame = capture(seq)
            return session.step(replace(
                frame, motion=dict(frame.motion, estimator_generation=generation), floor=floor,
                imu_samples=[] if no_gyro else frame.imu_samples))

        session = PolicySession(auto_recover=True, clock_ns=lambda: 0)
        for seq in range(1, 8):
            previous = tick(seq, "A")
        self.assertGreater(previous.output.command["speed_m_per_s"], 0.)
        self.assertIsNotNone(previous.output.recovery_record["prehandling_floor_m"])
        changed = tick(8, "B")
        self.assertEqual(changed.output.command["speed_m_per_s"], 0.)
        self.assertEqual(changed.output.recovery_record["state"], "waiting")
        self.assertFalse(changed.output.recovery_record["relocated"])
        self.assertIsNone(changed.output.recovery_record["prehandling_floor_m"])
        following = [tick(seq, "B") for seq in range(9, 25)]
        self.assertEqual(following[0].output.command["speed_m_per_s"], 0.)
        self.assertTrue(any(r.output.recovery_record["resume"] for r in following))
        self.assertGreater(following[-1].output.command["speed_m_per_s"], 0.)
        fault = tick(25, "B", no_gyro=True)
        self.assertEqual(fault.output.recovery_record["state"], "fault")
        self.assertEqual(tick(26, "C").output.recovery_record["state"], "fault")

    def test_mismatched_or_reordered_input_can_be_replaced_without_consuming_a_capture(self):
        for kwargs in ({"auto_recover": True}, {"motion_input": "screened"}, {"odometry_mode": "vo"}):
            with self.subTest(kwargs=kwargs):
                session = PolicySession(clock_ns=lambda: 0, **kwargs)
                floor = dict(grounded=True, height_error_m=0.)
                for seq in (1, 2):
                    frame = capture(seq)
                    session.step(replace(frame, floor=floor, motion=dict(frame.motion, tracking_epoch=7)))
                planner = session.planner
                prior = session.previous_command.copy()
                frame = replace(capture(3), floor=floor)
                for fields in (dict(tracking_epoch=8, capture_sequence=4),
                               dict(tracking_epoch=8, first_gravity_sequence=12),
                               dict(tracking_epoch=8, gravity_state="invalid")):
                    with self.assertRaises(ValueError):
                        session.step(replace(frame, motion=dict(frame.motion, **fields)))
                with self.assertRaises(ValueError):
                    session.step(replace(frame, sequence=2))
                self.assertIs(session.planner, planner)
                self.assertEqual(session.previous_command, prior)
                replacement = session.step(replace(frame, motion=dict(frame.motion, tracking_epoch=7)))
                self.assertTrue(replacement.motion["valid"])
                self.assertIs(session.planner, planner)
                self.assertGreater(max(estimate["observation_count"]
                                       for estimate in replacement.decision["cone_estimates"]), 1)

    def test_new_sensor_clock_starts_from_its_own_baseline_and_calibration(self):
        session = PolicySession(clock_ns=lambda: 0, auto_recover=True)
        floor = dict(grounded=True, height_error_m=0.)
        for seq in (10, 11):
            frame = capture(seq)
            session.step(replace(frame, motion=dict(frame.motion, clock_domain="A"),
                                 imu_calibration=CALIBRATION, floor=floor))
        first = capture(1)
        calibration = dict(CALIBRATION, rate_hz=50)
        boundary = session.step(replace(first, motion=dict(first.motion, clock_domain="B"),
                                        imu_calibration=calibration, floor=floor))
        self.assertEqual(boundary.motion["reason"], "odometry_epoch_changed")
        self.assertEqual(boundary.output.command["speed_m_per_s"], 0.)
        self.assertTrue(boundary.output.recovery_record["sensor_interval_ok"])
        # At 50 Hz these actual samples leave a valid gap, longer than the old
        # 100 Hz screen permits. Both the motion and the recovery checks use it.
        frame = capture(2)
        current = session.step(replace(frame, motion=dict(frame.motion, clock_domain="B"),
                                       imu_samples=frame.imu_samples[2::3], floor=floor))
        self.assertTrue(current.motion["valid"])
        self.assertTrue(current.output.recovery_record["sensor_interval_ok"])


if __name__ == "__main__":
    unittest.main()
