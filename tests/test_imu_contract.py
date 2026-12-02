# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from cone_policy import PolicySession
from cone_policy.motion_filter import MotionFilter
from cone_policy.pan_imu import ChassisIMU
from cone_policy.pan_servo import PanServo
from test_session import CALIBRATION, capture


class ImuCalibrationTests(unittest.TestCase):
    def test_stdlib_only_sim_launcher_can_use_the_motion_filter(self):
        code = """
import sys
sys.path.insert(0, sys.argv[1])
from cone_policy.motion_filter import FILTER_VERSIONS, MotionFilter
assert FILTER_VERSIONS['screened'] == 2
imu = dict(rate_hz=100, base_from_imu=[[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
assert MotionFilter(.05, imu, mode='screened').axis == (-1., 0., 0.)
"""
        source = Path(__file__).resolve().parents[1] / "src"
        result = subprocess.run([sys.executable, "-I", "-S", "-c", code, str(source)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_rigid_calibration_required_at_both_boundaries(self):
        for label, rotation, row in (
            ("zero axes", np.zeros((3, 3)), [0, 0, 0, 1]),
            ("reflection", np.diag([1, -1, 1]), [0, 0, 0, 1]),
            ("scaled vertical", np.diag([1, 1, 2]), [0, 0, 0, 1]),
            ("shear", [[1., .1, 0.], [0., 1., 0.], [0., 0., 1.]], [0, 0, 0, 1]),
            ("projective transform", np.eye(3), [1, 1, 1, 0]),
            ("nonfinite translation", np.eye(3), [0, 0, 0, 1]),
        ):
            matrix = np.eye(4)
            matrix[:3, :3] = rotation
            matrix[3] = row
            if label == "nonfinite translation":
                matrix[1, 3] = np.nan
            calibration = dict(CALIBRATION, base_from_imu=matrix)
            with self.subTest(label=label, screen="policy session"):
                with self.assertRaisesRegex(ValueError, "base_from_imu"):
                    PolicySession(clock_ns=lambda: 0).step(replace(capture(1), imu_calibration=calibration))
            with self.subTest(label=label, screen="pan compensation"):
                with self.assertRaisesRegex(ValueError, "base_from_imu"):
                    ChassisIMU(calibration, PanServo())

    def test_rotation_only_for_screen_and_measured_lever_for_compensation(self):
        rotation = [[0., -1., 0.], [0., 0., 1.], [-1., 0., 0.]]
        calibration = dict(CALIBRATION, base_from_imu=rotation)
        self.assertEqual(MotionFilter(.05, calibration).axis, tuple(rotation[2]))
        with self.assertRaisesRegex(ValueError, "base_from_imu"):
            ChassisIMU(calibration, PanServo())

        matrix = np.eye(4)
        matrix[:3, :3] = rotation
        matrix[:3, 3] = (.03, .02, .32)
        imu = ChassisIMU(dict(calibration, base_from_imu=matrix), PanServo(), pivot=(0., 0., .30))
        np.testing.assert_allclose(imu.lever, [.03, .02, .02])
        # A calibration supplied as a NumPy array is a startup snapshot.
        matrix[0, 0] = 9.
        np.testing.assert_array_equal(imu.rotation, rotation)

    def test_rejected_epoch_change_preserves_drive_until_corrected_retry(self):
        session = PolicySession(clock_ns=lambda: 0)
        first = capture(1)
        session.step(replace(first, motion=dict(first.motion, tracking_epoch=1)))
        following = capture(2)
        session.step(replace(following, motion=dict(following.motion, tracking_epoch=1)))
        before = session.previous_command.copy()
        planner = session.planner
        third = capture(3)
        third = replace(third, motion=dict(third.motion, tracking_epoch=2))
        invalid = dict(CALIBRATION, base_from_imu=np.diag([1., 1., -1.]))
        with self.assertRaisesRegex(ValueError, "base_from_imu"):
            session.step(replace(third, imu_calibration=invalid))
        self.assertEqual(before, session.previous_command)
        self.assertIs(planner, session.planner)
        corrected = session.step(replace(third, imu_calibration=CALIBRATION))
        self.assertTrue(corrected.motion["epoch_changed"])
        self.assertEqual(corrected.output.command["speed_m_per_s"], 0.)


class ImuBatchTests(unittest.TestCase):
    def test_nonfinite_measured_gyro_reaches_the_motion_fault_latch(self):
        imu = ChassisIMU(CALIBRATION, PanServo())
        session = PolicySession(clock_ns=lambda: 0)
        for sequence in (1, 2, 3, 4):
            frame = capture(sequence)
            samples = list(frame.imu_samples)
            if sequence == 3:
                samples[-1] = dict(samples[-1], angular_velocity_rad_per_s=[0., 0., float("nan")])
            result = session.step(replace(frame, imu_samples=imu.samples(samples)))
            if sequence == 2:
                self.assertGreater(result.output.command["speed_m_per_s"], 0.)
            if sequence == 3:
                self.assertEqual(result.motion["reason"], "invalid_gyro_interval")
            if sequence >= 3:
                self.assertEqual(result.output.command["speed_m_per_s"], 0.)

    def test_sensor_clocks_require_integer_nanoseconds_before_advancing(self):
        sample = dict(timestamp_ns=5_000_000, accel_timestamp_ns=5_000_000,
                      angular_velocity_rad_per_s=[.1, .2, .3], specific_force_m_per_s2=[0., 0., 9.81])
        clean = ChassisIMU(CALIBRATION, PanServo()).samples([sample])
        for field in ("timestamp_ns", "accel_timestamp_ns"):
            for invalid in (None, float("nan"), 4_999_999.5, True):
                with self.subTest(field=field, invalid=invalid):
                    imu = ChassisIMU(CALIBRATION, PanServo())
                    with self.assertRaisesRegex(ValueError, "timestamp"):
                        imu.samples([dict(sample, **{field: invalid})])
                    self.assertEqual(imu.samples([sample]), clean)

    def test_retry_each_malformed_sample_in_moving_multirate_batch(self):
        servo = PanServo()
        servo.submit(10_000_000, .60)
        calibration = dict(CALIBRATION, rate_hz=200, accel_rate_hz=100)
        batches = [[dict(timestamp_ns=i*5_000_000, accel_timestamp_ns=((i-1)//2*2+1)*5_000_000,
                         angular_velocity_rad_per_s=[.04, .02, .15], specific_force_m_per_s2=[.3, .1, 9.7])
                    for i in group] for group in (range(1, 5), range(5, 13), range(13, 17))]
        for index in range(len(batches[1])):
            with self.subTest(index=index):
                imu = ChassisIMU(calibration, servo)
                reference = ChassisIMU(calibration, servo)
                self.assertEqual(imu.samples(batches[0]), reference.samples(batches[0]))
                malformed = batches[1].copy()
                malformed[index] = dict(malformed[index], accel_timestamp_ns=malformed[index]["timestamp_ns"]+1)
                with self.assertRaises(ValueError):
                    imu.samples(malformed)
                for batch in batches[1:]:
                    self.assertEqual(imu.samples(batch), reference.samples(batch))
