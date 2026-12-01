# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
"""Acquisition-scoped gravity handoff at the native odometry boundary."""
import unittest

from cone_policy.motion_filter import MotionFilter


class StationaryDrive:
    def __init__(self, mode="screened"):
        calibration = dict(rate_hz=200, base_from_imu=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        self.screen = MotionFilter(1 / 30, calibration, mode=mode)
        self.stamp = 1_000_000_000

    def frame(self, sequence, dx=0., **metadata):
        points = [(0.5, -0.6), (1.5, -0.6), (0.5, 0.6), (1.5, 0.6)]
        samples = [dict(timestamp_ns=self.stamp + offset, angular_velocity_rad_per_s=[0., 0., 0.])
                   for offset in range(5_000_000, 33_333_334, 5_000_000)]
        stamp = self.stamp + 33_333_333
        result = self.screen.update(dict(valid=True, delta=[dx, 0., 0.], **metadata), stamp,
                                    dict(speed_m_per_s=0., steering_rad=0.), samples, points,
                                    sequence=sequence)
        self.stamp = stamp
        return result


class GravityContractTests(unittest.TestCase):
    def test_explicit_first_sequence_masks_only_g_plus_one_for_either_sign(self):
        for dx in (-.01, .01):
            with self.subTest(dx=dx):
                drive = StationaryDrive()
                drive.frame(100, gravity_state="unknown")
                drive.frame(101, gravity_state="unknown")
                self.assertEqual(drive.frame(102, first_gravity_sequence=102)["source"], "native")
                due = drive.frame(103, dx=dx, gravity_state="unknown")
                self.assertEqual((due["first_gravity_sequence"], due["rejection_rule"], due["source"]),
                                 (102, "gravity_g_plus_1", "cone_gyro"))
                self.assertIsNone(drive.frame(104, first_gravity_sequence=102)["rejection_rule"])
                self.assertEqual(drive.frame(105, first_gravity_sequence=102)["source"], "native")

    def test_missing_marker_and_initial_available_never_guess_g(self):
        drive = StationaryDrive()
        for seq, status in enumerate(["unknown", "available", "unavailable", "available"], 41):
            result = drive.frame(seq, gravity_state=status, first_gravity_sequence=None,
                                 gravity_rig_m_per_s2=[0., 0., 9.8] if status == 'available' else None)
            self.assertIsNone(result["first_gravity_sequence"])
            self.assertIsNone(result["rejection_rule"])
        self.assertEqual(result["source"], "native")

    def test_atomic_sequence_is_derived_or_checked_before_mutating_state(self):
        drive = StationaryDrive()
        drive.frame(None, capture_sequence=7, camera_generation="a")
        native = drive.frame(None, capture_sequence=8, first_gravity_sequence=8, camera_generation="a")
        self.assertEqual(native["capture_sequence"], 8)
        with self.assertRaisesRegex(ValueError, "capture_sequence"):
            drive.frame(9, capture_sequence=8, camera_generation="b")
        due = drive.frame(9, capture_sequence=9, camera_generation="a")
        self.assertEqual((due["capture_sequence"], due["rejection_rule"]), (9, "gravity_g_plus_1"))

    def test_late_marker_cannot_rescreen_a_processed_acquisition(self):
        drive = StationaryDrive()
        drive.frame(22, tracking_epoch=1)
        drive.frame(23, tracking_epoch=1)
        with self.assertRaisesRegex(ValueError, "sequence"):
            drive.frame(23, tracking_epoch=1, first_gravity_sequence=22)
        later = drive.frame(24, tracking_epoch=1, first_gravity_sequence=22)
        self.assertIsNone(later["rejection_rule"])
        fresh = drive.frame(0, tracking_epoch=2)
        self.assertEqual(fresh["reason"], "odometry_epoch_changed")

    def test_rejected_metadata_cannot_introduce_an_identity_or_change_the_marker(self):
        drive = StationaryDrive()
        drive.frame(90, capture_sequence=90, first_gravity_sequence=90)
        for invalid in (dict(first_gravity_sequence=89), dict(gravity_state='bad'),
                        dict(first_gravity_sequence=92)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                drive.frame(91, tracking_epoch=5, **invalid)
            self.assertEqual(drive.screen.epoch.identity, {})
            self.assertEqual(drive.screen.capture_sequence, 90)
        due = drive.frame(91, tracking_epoch=6)
        self.assertEqual(due['rejection_rule'], 'gravity_g_plus_1')

    def test_unknown_contract_does_not_use_an_unassociated_gravity_vector(self):
        drive = StationaryDrive()
        drive.frame(100, gravity_state="unknown")
        self.assertIsNone(drive.frame(101, gravity_rig_m_per_s2=[0., 0., 9.8])["first_gravity_sequence"])
        self.assertIsNone(drive.frame(102)["rejection_rule"])

    def test_dropped_capture_and_delayed_report_do_not_move_the_mask(self):
        for first_report, expected in ((303, "gravity_g_plus_1"), (304, None)):
            with self.subTest(first_report=first_report):
                drive = StationaryDrive()
                drive.frame(300)
                drive.frame(301)
                row = drive.frame(first_report, first_gravity_sequence=302)
                self.assertEqual(row["rejection_rule"], expected)
                self.assertIsNone(drive.frame(first_report + 1, first_gravity_sequence=302)["rejection_rule"])
        drive = StationaryDrive()
        drive.frame(400)
        drive.frame(401, first_gravity_sequence=401)
        self.assertIsNone(drive.frame(403)["rejection_rule"])

    def test_epoch_clock_or_generation_change_invalidates_old_pending_marker(self):
        for key, old, new in (("tracking_epoch", 1, 2), ("clock_domain", "a", "b"),
                              ("camera_generation", "one", "two"), ("estimator_generation", "v1", "v2")):
            with self.subTest(key=key):
                drive = StationaryDrive()
                drive.frame(10, **{key: old})
                drive.frame(11, first_gravity_sequence=11, **{key: old})
                fresh = drive.frame(12, gravity_state="unknown", **{key: new})
                self.assertIsNone(fresh["first_gravity_sequence"])
                self.assertIsNone(fresh["rejection_rule"])
                self.assertTrue(fresh["epoch_changed"])
                self.assertEqual((fresh["valid"], fresh["reason"]), (False, "odometry_epoch_changed"))
                drive.frame(13, first_gravity_sequence=13, **{key: new})
                self.assertEqual(drive.frame(14, **{key: new})["rejection_rule"], "gravity_g_plus_1")

    def test_latched_stop_survives_explicit_epoch_change(self):
        drive = StationaryDrive()
        drive.frame(100, tracking_epoch=1)
        drive.frame(101, tracking_epoch=1)
        drive.stamp += 2_000_000_000
        self.assertTrue(drive.frame(102, tracking_epoch=1)["latched"])
        reset = drive.frame(103, tracking_epoch=2)
        self.assertTrue(reset["epoch_changed"])
        self.assertEqual(reset["reason"], "manual_restart_required")
        self.assertTrue(drive.frame(104, tracking_epoch=2)["latched"])

    def test_legacy_screen_never_applies_new_metadata(self):
        drive = StationaryDrive(mode="screened-legacy")
        drive.frame(200)
        drive.frame(201, first_gravity_sequence=201)
        row = drive.frame(202, dx=-.01, first_gravity_sequence=201)
        self.assertEqual(row["source"], "native")
        self.assertNotIn("rejection_rule", row)
