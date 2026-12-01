# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
"""Finalize one capture's drive, steering and pan commands before transport."""
from copy import copy
from dataclasses import dataclass

from .pan_policy import PanPolicy


@dataclass
class CommandResult:
    command: dict
    fresh: bool
    age_ns: int
    pan: PanPolicy | None
    pan_record: dict | None
    recovery_record: dict | None


def detection_is_fresh(age_ns, max_age_ns):
    """Both endpoints of the detector's capture-to-use window are inclusive."""
    return max_age_ns is not None and 0 <= age_ns <= max_age_ns


def finalize_command(sequence, decision, motion, *, odometry_mode, detector_age_ns, max_age_ns,
                     pan=None, pan_inputs=None, recovery=None, point_count=0):
    """Read elapsed capture age at each decision boundary; a missing result has no deadline."""
    def check_deadline(still_eligible):
        age = detector_age_ns()
        return age, still_eligible and detection_is_fresh(age, max_age_ns)

    speed, steer = decision["speed_m_per_s"], decision["steering_rad"]
    age, fresh = check_deadline(True)
    recovery_record = pan_record = None
    if recovery is not None:
        speed, steer, recovery_record = recovery.command(decision, motion, fresh, point_count)
        age, fresh = check_deadline(fresh)
        if not fresh:
            recovery.expire_input()

    if pan is not None:
        # Commit one search update per exposure, even if scoring outlives its deadline.
        candidate = copy(pan) if fresh else pan
        pan_record = candidate.update(decision, fresh=fresh, **pan_inputs)
        age, fresh = check_deadline(fresh)
        if fresh:
            pan = candidate
        elif candidate is not pan:
            pan_record = pan.update(decision, fresh=False, **pan_inputs)
            age, fresh = check_deadline(fresh)
        if recovery is not None and not fresh:
            recovery.expire_input()

    if not fresh or (odometry_mode != "off" and not motion["valid"]):
        speed = steer = 0.
    command = dict(sequence=sequence, speed_m_per_s=speed, steering_rad=steer)
    if pan_record is not None:
        command["pan_command"] = pan_record["command"]
    return CommandResult(command, fresh, age, pan, pan_record, recovery_record)
