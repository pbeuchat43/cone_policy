# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
"""Estimate chassis motion from the panning camera's housing IMU for the motion screen and recovery."""
from math import cos, sin
from numbers import Integral

import numpy as np

from .imu_calibration import base_from_imu
from .pan_servo import PAN_PIVOT_M


def rotate_yaw(angle, vector):
    c, s = cos(angle), sin(angle)
    x, y, z = vector
    return np.array((c*x-s*y, s*x+c*y, z))


class ChassisIMU:
    """Express motion evidence in the neutral IMU axes expected by the existing motion screen.

    The gyroscope averages angular increments and the accelerometer averages changes
    of sensor velocity at its own, possibly slower, native cadence. Remove joint-only
    lever acceleration so panning a stationary chassis gives gravity alone. Vehicle
    accelerations and vehicle/joint coupling while driving remain in the measurement.
    """

    def __init__(self, calibration, servo, pivot=PAN_PIVOT_M):
        neutral = np.asarray(base_from_imu(calibration.get("base_from_imu"), require_translation=True))
        self.rotation = neutral[:3, :3]
        self.lever = neutral[:3, 3] - pivot
        self.gyro_period_ns = round(1e9 / calibration["rate_hz"])
        self.accel_period_ns = round(1e9 / calibration.get("accel_rate_hz", calibration["rate_hz"]))
        self.servo = servo
        self.gyro_stamp = self.accel_stamp = None
        self.accel_velocity = np.zeros(3)
        self.corrected_force = None

    def samples(self, batch):
        """Advance the sensor clock and correction history together after a successful batch."""
        last_gyro_stamp, last_accel_stamp = self.gyro_stamp, self.accel_stamp
        accel_velocity, corrected_force = self.accel_velocity, self.corrected_force
        result = []
        for sample in batch:
            stamp = sample.get("timestamp_ns")
            accel_stamp = sample.get("accel_timestamp_ns", stamp)
            if not all(isinstance(t, Integral) and not isinstance(t, bool) for t in (stamp, accel_stamp)):
                raise ValueError("Pan compensation needs integer gyro and accelerometer timestamps in nanoseconds")
            stamp, accel_stamp = int(stamp), int(accel_stamp)
            previous = last_gyro_stamp if last_gyro_stamp is not None else stamp - self.gyro_period_ns
            angle = self.servo.angle_at(stamp)
            old_angle = self.servo.angle_at(previous)
            dt = (stamp - previous)*1e-9
            if dt <= 0.:
                raise ValueError("Non-increasing pan compensation gyro timestamp")
            gyro = rotate_yaw((old_angle+angle)/2., self.rotation @ sample["angular_velocity_rad_per_s"])
            gyro[2] -= (angle-old_angle)/dt
            last_gyro_stamp = stamp

            if accel_stamp != last_accel_stamp:
                prior = last_accel_stamp if last_accel_stamp is not None else accel_stamp - self.accel_period_ns
                elapsed = (accel_stamp-prior)*1e-9
                if elapsed <= 0. or accel_stamp > stamp:
                    raise ValueError("Invalid pan compensation accelerometer timestamp")
                end_angle = self.servo.angle_at(accel_stamp)
                mid = (end_angle + self.servo.angle_at(prior))/2.
                x, y, _ = rotate_yaw(end_angle, self.lever)
                velocity = self.servo.rate_at(accel_stamp)*np.array((-y, x, 0.))
                force = rotate_yaw(mid, self.rotation @ sample["specific_force_m_per_s2"])
                force -= (velocity-accel_velocity)/elapsed
                corrected_force = (self.rotation.T @ force).tolist()
                last_accel_stamp, accel_velocity = accel_stamp, velocity
            result.append(dict(sample, angular_velocity_rad_per_s=(self.rotation.T @ gyro).tolist(),
                               specific_force_m_per_s2=corrected_force))
        self.gyro_stamp, self.accel_stamp = last_gyro_stamp, last_accel_stamp
        self.accel_velocity, self.corrected_force = accel_velocity, corrected_force
        return result
