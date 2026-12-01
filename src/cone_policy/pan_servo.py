# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
"""Position servo on the camera mast. All times use one caller-supplied nanosecond clock."""
from bisect import bisect_right
import math

from .policy_parameters import PARAMS

PAN_LIMIT_RAD = math.radians(PARAMS.pan.limit_deg)
PAN_RATE_RAD_PER_S = PARAMS.pan.servo_rate_rpm * math.tau / 60.
PAN_PIVOT_M = PARAMS.pan.pivot_xyz_m


def pan_enabled(rule, search_cycles):
    """The forward-facing rule needs the moving rig only when it can search."""
    return rule != "fixed" or search_cycles > 0


class PanServo:
    """Piecewise constant target and slew rate, starting centered and at rest."""

    def __init__(self, rate_rad_per_s=PAN_RATE_RAD_PER_S):
        if not math.isfinite(rate_rad_per_s) or rate_rad_per_s <= 0.:
            raise ValueError("Pan slew rate must be finite and positive")
        self.rate_rad_per_s = rate_rad_per_s
        self._starts_ns = []
        self._angles = []
        self._targets = []
        self._last_submit_ns = None

    def submit(self, apply_ns, pan_command):
        if type(pan_command) not in (float, int) or not -1. <= pan_command <= 1.:
            raise ValueError("pan_command must be a finite number in [-1,1]")
        if type(apply_ns) is not int or (self._last_submit_ns is not None and apply_ns < self._last_submit_ns):
            raise ValueError("Pan apply times must be ordered integer nanoseconds")
        self._last_submit_ns = apply_ns
        target = pan_command * PAN_LIMIT_RAD
        if self._targets and self._targets[-1] == target:
            return
        initial = self.angle_at(apply_ns)
        self._starts_ns.append(apply_ns)
        self._angles.append(initial)
        self._targets.append(target)

    def _state_at(self, stamp_ns):
        i = bisect_right(self._starts_ns, stamp_ns) - 1
        if i < 0:
            return 0., 0.
        delta = self._targets[i] - self._angles[i]
        travel = (stamp_ns - self._starts_ns[i]) * 1e-9 * self.rate_rad_per_s
        if travel >= abs(delta):
            return self._targets[i], 0.
        return self._angles[i] + math.copysign(travel, delta), math.copysign(self.rate_rad_per_s, delta)

    def angle_at(self, stamp_ns):
        return self._state_at(stamp_ns)[0]

    def rate_at(self, stamp_ns):
        """Instantaneous right-hand velocity at a command change or arrival."""
        return self._state_at(stamp_ns)[1]

    def discard_before(self, stamp_ns):
        """Keep the active segment and future targets once all older sensor samples are consumed."""
        keep = max(0, bisect_right(self._starts_ns, stamp_ns) - 1)
        if keep:
            del self._starts_ns[:keep]
            del self._angles[:keep]
            del self._targets[:keep]

    def keyframes(self, start_ns, end_ns):
        """Exact corners of the piecewise-linear position curve, including target arrivals."""
        yield start_ns, self.angle_at(start_ns)
        for i, (stamp, angle, target) in enumerate(zip(self._starts_ns,self._angles,self._targets)):
            if stamp >= end_ns:
                break
            if start_ns < stamp:
                yield stamp, angle
            arrival = stamp + abs(target-angle)*1e9/self.rate_rad_per_s
            next_stamp = self._starts_ns[i+1] if i+1 < len(self._starts_ns) else end_ns
            if max(stamp,start_ns) < arrival < min(next_stamp,end_ns):
                yield arrival, target
        if end_ns > start_ns:
            yield end_ns, self.angle_at(end_ns)


def panned_transform(neutral_base_from_sensor, angle_rad, pivot=PAN_PIVOT_M):
    """Chassis-from-sensor transform at the specified yaw about the chassis vertical shaft."""
    import numpy as np

    c, s = math.cos(angle_rad), math.sin(angle_rad)
    rotation = np.array([[c,-s,0.], [s,c,0.], [0.,0.,1.]])
    transform = np.array(neutral_base_from_sensor, dtype=float, copy=True)
    transform[:3, :3] = rotation @ transform[:3, :3]
    transform[:3, 3] = pivot + rotation @ (transform[:3, 3] - pivot)
    return transform
