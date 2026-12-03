# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
"""An SDK stereo-pair image event can identify a capture with unknown optical midpoints."""
from dataclasses import replace
import unittest

from cone_policy import PolicySession
from test_session import capture


def sdk_pair(index, original_sequence, **motion):
    frame = capture(index)
    stamp = frame.exposure_ns
    raw = dict(frame.motion, capture_sequence=original_sequence, sdk_image_event_ns=stamp,
               source_id="test-camera", camera_generation="open-A", clock_domain="test-sensor",
               visual_support="visually_supported")
    raw.update(motion)
    return replace(frame, sequence=original_sequence, exposure_ns=None, sdk_image_event_ns=stamp, motion=raw)


class StereoPairEventTests(unittest.TestCase):
    def test_physical_image_event_times_gyro_and_preserves_original_capture_identity(self):
        session = PolicySession(clock_ns=lambda: 0)
        first = sdk_pair(1, 7001)
        self.assertIsNone(first.exposure_ns)
        self.assertFalse(session.step(first).motion["valid"])
        second = sdk_pair(2, 7002)
        issued = session.step(second)
        self.assertEqual((issued.motion["stamp_ns"], issued.motion["sdk_image_event_ns"]),
                         (second.sdk_image_event_ns, second.sdk_image_event_ns))
        self.assertEqual(issued.motion["capture_sequence"], 7002)
        for key in ("source_id", "camera_generation", "clock_domain"):
            self.assertEqual(issued.motion[key], second.motion[key])
        self.assertEqual(issued.output.command["sequence"], 7002)
        self.assertEqual(issued.motion["source"], "native")
        self.assertGreater(issued.output.command["speed_m_per_s"], 0.)

    def test_wrong_id_or_event_is_rejected_before_consuming_the_capture(self):
        session = PolicySession(clock_ns=lambda: 0)
        session.step(sdk_pair(1, 900))
        for changes in (dict(capture_sequence=1), dict(capture_sequence=None), dict(sdk_image_event_ns=999),
                        dict(sdk_image_event_ns=None), dict(source_id=None), dict(camera_generation=None),
                        dict(clock_domain=None)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                session.step(sdk_pair(2, 901, **changes))
        good = sdk_pair(2, 901)
        for changes in (dict(exposure_ns=good.sdk_image_event_ns), dict(sdk_image_event_ns=None)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                session.step(replace(good, **changes))
        self.assertEqual(session.step(good).motion["source"], "native")

    def test_recorded_epoch_can_change_timing_but_a_mismatched_record_cannot_be_relabelled(self):
        replay = PolicySession(motion_input="screened", clock_ns=lambda: 0)
        replay.step(capture(1))
        changed = sdk_pair(2, 850, epoch_changed=True)
        self.assertTrue(replay.step(changed).motion["epoch_changed"])
        with self.assertRaisesRegex(ValueError, "sdk_image_event_ns"):
            replay.step(sdk_pair(3, 851, sdk_image_event_ns=999))
        self.assertTrue(replay.step(sdk_pair(3, 851)).motion["valid"])

    def test_missing_support_on_first_sdk_capture_is_unknown(self):
        session = PolicySession(odometry_mode="vo", clock_ns=lambda: 0)
        first = sdk_pair(1, 228)
        raw = first.motion.copy()
        del raw["visual_support"]
        held = session.step(replace(first, motion=raw))
        self.assertEqual(held.motion["visual_support"], "unknown")
        self.assertFalse(held.motion["valid"])
        self.assertFalse(session.step(sdk_pair(2, 229)).motion["valid"])
        self.assertTrue(session.step(sdk_pair(3, 230)).motion["valid"])

    def test_tracker_restart_cannot_reuse_the_same_physical_capture(self):
        for mode in ("vo", "vio"):
            session = PolicySession(odometry_mode=mode, clock_ns=lambda: 0)
            session.step(sdk_pair(1, 100))
            frame = sdk_pair(2, 101, native_tracker_restarted=True)
            for stamp in (50_000_000, 49_999_999):
                duplicate = replace(frame, sdk_image_event_ns=stamp, motion=dict(frame.motion, sdk_image_event_ns=stamp))
                with self.subTest(mode=mode, stamp=stamp), self.assertRaises(ValueError):
                    session.step(duplicate)
            with self.assertRaises(ValueError):
                session.step(sdk_pair(2, 100, native_tracker_restarted=True))
            self.assertFalse(session.step(frame).motion["valid"])

    def test_simulated_exposure_keeps_its_own_time(self):
        session = PolicySession(clock_ns=lambda: 0)
        session.step(capture(1))
        frame = capture(2)
        motion = session.step(frame).motion
        self.assertEqual(motion["stamp_ns"], frame.exposure_ns)
        self.assertNotIn("sdk_image_event_ns", motion)
