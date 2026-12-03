# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
"""Replay the measured Jah cover/loss intervals with synthetic native increments and capture IDs."""
import unittest

from cone_policy import Capture, PolicySession


# Frame indices and detailed GEN_3 support from the public cover-light scoring ledger:
# https://github.com/pbeuchat43/robot_deployment/blob/12c21dd00dd4fa17453439beb0a7b9eaab73e779/docs/evidence/2026-12-03-zed-usb/gen3-scored.json
LOSS_INTERVALS = {
    "vo": ((822, 823), (828, 1013), (1190, 1466)),
    "vio": ((822, 1016), (1189, 1466)),
}


class JahCoverTest(unittest.TestCase):
    def test_native_visual_support_across_the_recorded_cover(self):
        for mode, intervals in LOSS_INTERVALS.items():
            with self.subTest(mode=mode):
                session = PolicySession(odometry_mode=mode, vio_motion="raw", clock_ns=lambda: 0)
                loss_frames = {i for start, end in intervals for i in range(start, end + 1)}
                anchor_frames = {0} | {end + 1 for _, end in intervals}
                accepted = set()
                for i in range(1500):
                    # All top-level poses were OK. Synthetic VO freezes under cover,
                    # VIO drifts, and both report an offset when vision returns.
                    support = "visually_supported"
                    dx = .020 if i in anchor_frames else .001
                    if i in loss_frames:
                        support = "visual_loss" if mode == "vo" else "inertial_only"
                        dx = 0. if mode == "vo" else .0001
                    sequence = 78000 + i
                    stamp = 1_000_000_000 + i * 1_000_000_000 // 30
                    motion = dict(valid=True, delta=[dx, 0., 0.], pose_status="OK", pose_available=True,
                                  visual_support=support, capture_sequence=sequence, sdk_image_event_ns=stamp,
                                  source_id="fixture-camera", camera_generation="fixture-open",
                                  clock_domain="fixture-clock")
                    result = session.step(Capture(
                        sequence=sequence, acquisition_ns=0, exposure_ns=None, sdk_image_event_ns=stamp,
                        dt_s=1/30, motion=motion, observations=(), max_age_ns=100_000_000,
                        pan_rad=0., rgb_half_fov_rad=.7))
                    if result.motion["valid"]:
                        accepted.add(i)
                    else:
                        self.assertIsNone(result.motion["delta"])
                    if i in anchor_frames:
                        self.assertEqual(result.motion["native_interval_rejection"], "awaiting_visual_anchor")
                dark = set(range(1193, 1459))
                self.assertTrue(accepted.isdisjoint(dark))
                self.assertNotIn(1467, accepted)
                self.assertIn(1468, accepted)
                self.assertEqual(accepted, set(range(1500)) - loss_frames - anchor_frames)
