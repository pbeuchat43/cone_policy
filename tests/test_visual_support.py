# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
"""Capture-associated visual contribution and native pose continuity."""
from dataclasses import replace
import unittest

from cone_policy import PolicySession
from test_session import capture


def step(session, sequence, support=None, *, observations=None, valid=True, dx=0., floor=None, **metadata):
    frame = capture(sequence, observations=observations)
    motion = dict(valid=valid, delta=[dx, 0., 0.] if valid else None, **metadata)
    if support is not None:
        motion["visual_support"] = support
    return session.step(replace(frame, motion=motion, floor=floor))


class VisualSupportTests(unittest.TestCase):
    def test_raw_motion_requires_two_consecutive_visually_supported_poses(self):
        for mode in ("vo", "vio"):
            for loss in ("visual_loss", "inertial_only", "unknown", None):
                with self.subTest(mode=mode, loss=loss):
                    session = PolicySession(odometry_mode=mode, vio_motion="raw", clock_ns=lambda: 0)
                    first = step(session, 1, "visually_supported")
                    self.assertFalse(first.motion["valid"])
                    driving = step(session, 2, "visually_supported")
                    self.assertGreater(driving.output.command["speed_m_per_s"], 0.)
                    lost = step(session, 3, loss, dx=.01)
                    anchor = step(session, 4, "visually_supported", dx=.03)
                    for held in (lost, anchor):
                        self.assertFalse(held.motion["valid"])
                        self.assertIsNone(held.motion["delta"])
                        self.assertEqual(held.output.command["speed_m_per_s"], 0.)
                    self.assertEqual(lost.motion["visual_support"], loss or "unknown")
                    recovered = step(session, 5, "visually_supported", dx=.01)
                    self.assertEqual(recovered.motion["delta"], [.01, 0., 0.])
                    self.assertGreater(recovered.output.command["speed_m_per_s"], 0.)

    def test_supported_capture_needs_a_pose_to_anchor_even_if_no_delta_is_available(self):
        for pose_available in (False, True):
            with self.subTest(pose_available=pose_available):
                session = PolicySession(odometry_mode="vo", clock_ns=lambda: 0)
                step(session, 1, "visual_loss")
                anchor = step(session, 2, "visually_supported", valid=False, pose_available=pose_available)
                self.assertFalse(anchor.motion["valid"])
                following = step(session, 3, "visually_supported", dx=.01)
                self.assertEqual(following.motion["valid"], pose_available)
                self.assertTrue(step(session, 4, "visually_supported").motion["valid"])

    def test_supported_increment_across_dropped_capture_or_restart_is_ineligible(self):
        for sequence, metadata in ((4, {}), (3, {"tracking_epoch": 2}),
                                   (3, {"native_tracker_restarted": True})):
            with self.subTest(sequence=sequence, metadata=metadata):
                session = PolicySession(odometry_mode="vo", clock_ns=lambda: 0)
                step(session, 1, "visually_supported", tracking_epoch=1)
                step(session, 2, "visually_supported", tracking_epoch=1)
                changed = step(session, sequence, "visually_supported", dx=.03, **metadata)
                self.assertFalse(changed.motion["valid"])
                self.assertEqual(changed.output.command["speed_m_per_s"], 0.)
                self.assertTrue(step(session, sequence + 1, "visually_supported").motion["valid"])

    def test_malformed_support_report_can_be_corrected_on_the_same_capture(self):
        session = PolicySession(odometry_mode="vo", clock_ns=lambda: 0)
        step(session, 1, "visually_supported", tracking_epoch=1)
        invalid = (("OK", {}), ("visually_supported", {"pose_available": "false"}),
                   ("visual_loss", {"native_tracker_restarted": "false"}))
        for support, metadata in invalid:
            with self.subTest(support=support, metadata=metadata), self.assertRaises(ValueError):
                step(session, 2, support, tracking_epoch=2, **metadata)
        self.assertTrue(step(session, 2, "visually_supported", tracking_epoch=1).motion["valid"])

    def test_screen_bridges_loss_and_reacquisition_then_confirms_native(self):
        session = PolicySession(clock_ns=lambda: 0)
        step(session, 1, "visually_supported")
        self.assertEqual(step(session, 2, "visually_supported").motion["source"], "native")
        for seq, support in ((3, "inertial_only"), (4, "visually_supported"), (5, "visually_supported")):
            bridged = step(session, seq, support)
            self.assertTrue(bridged.motion["valid"])
            self.assertEqual(bridged.motion["visual_support"], support)
            self.assertEqual(bridged.motion["source"], "cone_gyro")
        self.assertEqual(step(session, 6, "visually_supported").motion["source"], "native")

    def test_screen_stops_for_dark_cones_or_an_exhausted_bridge_then_keeps_latch(self):
        for observations, last in (([], 3), (None, 6)):
            with self.subTest(last=last):
                session = PolicySession(clock_ns=lambda: 0)
                step(session, 1, "visually_supported")
                step(session, 2, "visually_supported")
                for sequence in range(3, last + 1):
                    failed = step(session, sequence, "inertial_only", observations=observations, dx=.001)
                self.assertFalse(failed.motion["valid"])
                self.assertTrue(failed.motion["latched"])
                self.assertEqual(failed.output.command["speed_m_per_s"], 0.)
                for sequence in (last + 1, last + 2):
                    held = step(session, sequence, "visually_supported")
                    self.assertEqual(held.motion["reason"], "manual_restart_required")
                    self.assertEqual(held.output.command["speed_m_per_s"], 0.)

    def test_gravity_mask_at_reacquisition_bridges_for_both_signs(self):
        for dx in (-.01, .01):
            with self.subTest(dx=dx):
                session = PolicySession(clock_ns=lambda: 0)
                step(session, 1, "visually_supported")
                step(session, 2, "visually_supported")
                lost = step(session, 3, "inertial_only", first_gravity_sequence=3)
                self.assertEqual(lost.motion["source"], "cone_gyro")
                due = step(session, 4, "visually_supported", first_gravity_sequence=3, dx=dx)
                self.assertEqual(due.motion["rejection_rule"], "gravity_g_plus_1")
                self.assertEqual(due.motion["source"], "cone_gyro")
                self.assertEqual(step(session, 5, "visually_supported").motion["source"], "cone_gyro")
                self.assertEqual(step(session, 6, "visually_supported").motion["source"], "native")

    def test_reported_tracker_restart_retires_the_old_gravity_marker(self):
        session = PolicySession(clock_ns=lambda: 0)
        step(session, 1, "visually_supported")
        step(session, 2, "visually_supported", first_gravity_sequence=2)
        restart = step(session, 3, "visually_supported", native_tracker_restarted=True)
        self.assertIsNone(restart.motion["first_gravity_sequence"])
        self.assertNotEqual(restart.motion["source"], "native")
        step(session, 4, "visually_supported", first_gravity_sequence=4)
        due = step(session, 5, "visually_supported", dx=-.01)
        self.assertEqual(due.motion["rejection_rule"], "gravity_g_plus_1")
        self.assertEqual(due.motion["source"], "cone_gyro")

    def test_pickup_recovery_cannot_read_an_unsupported_or_cross_loss_speed(self):
        session = PolicySession(auto_recover=True, clock_ns=lambda: 0)
        floor = dict(grounded=True, height_error_m=0.)
        step(session, 1, "visually_supported", floor=floor)
        tracked = step(session, 2, "visually_supported", floor=floor)
        self.assertEqual(tracked.output.recovery_record["raw_speed_m_per_s"], 0.)
        for sequence, support in ((3, "inertial_only"), (4, "visually_supported")):
            held = step(session, sequence, support, dx=.01, floor=floor)
            self.assertIsNone(held.output.recovery_record["raw_speed_m_per_s"])
            self.assertFalse(held.output.recovery_record["still"])
        recovered = step(session, 5, "visually_supported", dx=.01, floor=floor)
        self.assertAlmostEqual(recovered.output.recovery_record["raw_speed_m_per_s"], .2)

    def test_legacy_unknown_capability_and_already_screened_bridge_remain_usable(self):
        legacy = PolicySession(odometry_mode="vo", clock_ns=lambda: 0)
        self.assertTrue(step(legacy, 1, visual_support_known=False).motion["valid"])
        accepted = PolicySession(motion_input="screened", clock_ns=lambda: 0)
        recorded = step(accepted, 1, "inertial_only", source="cone_gyro", dx=.01)
        self.assertEqual(recorded.motion["source"], "cone_gyro")
        self.assertGreater(recorded.output.command["speed_m_per_s"], 0.)

    def test_new_camera_source_uses_its_own_support_contract(self):
        session = PolicySession(odometry_mode="vo", clock_ns=lambda: 0)
        step(session, 1, "visually_supported", source_id="reporting-camera")
        step(session, 2, "inertial_only", source_id="reporting-camera")
        changed = step(session, 3, source_id="legacy-camera", visual_support_known=False)
        self.assertFalse(changed.motion["valid"])
        new_camera = step(session, 4, source_id="legacy-camera", visual_support_known=False)
        self.assertTrue(new_camera.motion["valid"])
        self.assertGreater(new_camera.output.command["speed_m_per_s"], 0.)
