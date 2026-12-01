# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
"""Choose a normalized, left-positive pan position after each processed capture."""
import math
from numbers import Real

from .pan_servo import PAN_LIMIT_RAD
from .policy_parameters import PARAMS
from .pursuit_gaze import pursuit_gaze

PAN_RULES = ("fixed", "preview", "coverage", "hybrid", "pursuit-preview")
_PAN = PARAMS.pan
_LIMIT = PAN_LIMIT_RAD
_HALF_GRID_STEPS = math.ceil(_PAN.limit_deg / _PAN.grid_max_step_deg)
_GRID = tuple(math.radians(i * _PAN.limit_deg / _HALF_GRID_STEPS)
              for i in range(-_HALF_GRID_STEPS, _HALF_GRID_STEPS + 1))


def validate_pan_inputs(dt_s, pan_rad, rgb_half_fov_rad):
    """Validate the exposure geometry before applying a search or slew update."""
    if (not all(isinstance(value, Real) and math.isfinite(value)
                for value in (dt_s, pan_rad, rgb_half_fov_rad))
            or dt_s <= 0. or not 0. < rgb_half_fov_rad < math.pi / 2):
        raise ValueError("invalid pan timing, angle or horizontal half field of view")


def _preview_bearing(path, pivot):
    if len(path) < 2:
        return None
    remaining = _PAN.preview_distance_m
    x,y = path[0]
    for next_x, next_y in path[1:]:
        dx,dy = next_x-x,next_y-y
        length = math.hypot(dx,dy)
        if length > remaining:
            x += dx*remaining/length
            y += dy*remaining/length
            break
        remaining -= length
        x,y = next_x,next_y
    dx = x-pivot[0]
    return math.atan2(y-pivot[1],dx) if dx > _PAN.min_forward_m else None


def _cone_estimate_bearings(cone_estimates, pivot):
    bearings = []
    for cone_estimate in cone_estimates:
        x = cone_estimate["xy"][0]-pivot[0]
        y = cone_estimate["xy"][1]-pivot[1]
        age = cone_estimate["unseen_s"]
        distance = math.hypot(x,y)
        if (x <= _PAN.min_forward_m
                or not _PAN.cone_estimate_min_range_m <= distance <= _PAN.cone_estimate_max_range_m
                or age > _PAN.cone_estimate_max_unseen_s):
            continue
        reliability = (1. if cone_estimate["observation_count"] >= _PAN.cone_estimate_min_confirmed_observation_count
                       else _PAN.cone_estimate_unconfirmed_weight)
        near_weight = _PAN.near_cone_estimate_weight if x <= _PAN.near_cone_estimate_forward_m else 1.
        weight = reliability * math.exp(-age / _PAN.cone_estimate_decay_s) * near_weight
        bearings.append((math.atan2(y,x),weight))
    return bearings


def _aim_for_cone_estimates(bearings, current, half_fov, preview):
    """Score angular visibility of each distinct cone over the shaft's travel."""
    best_target, best_rank = 0., None
    weight_sum = sum(weight for _,weight in bearings)
    rim = min(math.radians(_PAN.visibility_rim_deg),half_fov)
    for angle in _GRID:
        visible = 0.
        for bearing,weight in bearings:
            error = abs(angle-bearing)
            if error < half_fov:
                edge = min(1., (half_fov-error)/rim)
                visible += weight * edge * (1. - _PAN.off_axis_penalty*(error/half_fov)**2)
        score = visible/weight_sum if weight_sum else 0.
        score -= _PAN.off_center_penalty*(angle/_LIMIT)**2 + _PAN.slew_penalty*abs(angle-current)/_LIMIT
        if preview is not None:
            score -= _PAN.preview_penalty*((angle-preview)/half_fov)**2
        rank = score,-abs(angle-current),-abs(angle)
        if best_rank is None or rank > best_rank:
            best_target,best_rank = angle,rank
    return best_target


class PanPolicy:
    """Uses the planner's current base-frame cone estimates and selected path, plus camera calibration."""

    def __init__(self, rule):
        if rule not in PAN_RULES:
            raise ValueError(f"unknown pan rule {rule}")
        self.rule = rule
        self.command_angle = 0.
        self.reset_scene()

    def reset_scene(self):
        """Forget this loss episode while retaining the issued shaft target."""
        self.lost_s = None  # No exposure timestamp yet in this scene.
        self.extrema_completed = 0
        self.hold_start_s = None

    def _search_step(self, supported, dt_s, pan_rad):
        """Advance once at exposure time. A None target leaves aiming to the selected rule."""
        if supported:
            self.reset_scene()
            self.lost_s = 0.
            return "idle", None

        self.lost_s = 0. if self.lost_s is None else self.lost_s + dt_s
        if not _PAN.search_cycles:
            return "disabled", None
        if self.lost_s + 1e-12 < _PAN.search_delay_s:
            return "waiting", None

        total_extrema = 2 * _PAN.search_cycles
        if self.extrema_completed == total_extrema:
            return ("parked" if pan_rad == self.command_angle == 0. else "recenter"), 0.

        target = _LIMIT if self.extrema_completed % 2 == 0 else -_LIMIT
        # The command-only servo model clamps exactly at its target. With transit
        # delay or a slow shaft the command can reach a stop several captures early.
        if pan_rad != target or self.command_angle != target:
            self.hold_start_s = None
            return "move", target
        if self.hold_start_s is None:
            self.hold_start_s = self.lost_s
        if self.lost_s - self.hold_start_s + 1e-12 < _PAN.search_hold_s:
            return "hold", target

        self.hold_start_s = None
        self.extrema_completed += 1
        if self.extrema_completed == total_extrema:
            return "recenter", 0.
        return "move", -target

    def update(self, decision, dt_s, pan_rad, rgb_half_fov_rad, *, pivot_xy=(0.,0.), fresh=True,
               ego_delta=None):
        validate_pan_inputs(dt_s, pan_rad, rgb_half_fov_rad)
        path = decision.get("path", ()) if fresh else ()
        supported = decision.get("state") == "driving" and len(path) >= 2
        phase, search_target = self._search_step(supported, dt_s, pan_rad)

        debug = {}
        if self.rule == "pursuit-preview":
            preview, debug = pursuit_gaze(decision, ego_delta, pivot_xy) if supported else (None, {})
        else:
            preview = _preview_bearing(path, pivot_xy)
        bearings = _cone_estimate_bearings(decision.get("cone_estimates", ()), pivot_xy) if fresh else []

        mode = self.rule
        if search_target is not None:
            mode = "parked" if phase == "parked" else "search"
            wanted = search_target
        elif not fresh:
            mode, wanted = "stale_hold", self.command_angle
        elif self.rule == "fixed":
            wanted = 0.
        elif self.rule in ("preview", "pursuit-preview"):
            wanted = preview if supported and preview is not None else 0.
        elif bearings:
            preferred = preview if self.rule == "hybrid" and supported else None
            wanted = _aim_for_cone_estimates(bearings, pan_rad, rgb_half_fov_rad, preferred)
        else:
            wanted = preview if self.rule == "hybrid" and supported and preview is not None else 0.

        wanted = max(-_LIMIT, min(_LIMIT, wanted))
        rate_step = math.radians(_PAN.command_rate_deg_per_s) * dt_s
        if search_target is not None or self.rule == "fixed":
            # Reach the mechanical stops and fixed-forward center exactly, at bounded slew.
            self.command_angle = max(self.command_angle - rate_step, min(self.command_angle + rate_step, wanted))
        else:
            delta = wanted - self.command_angle
            if abs(delta) > math.radians(_PAN.command_deadband_deg):
                step = -math.expm1(-dt_s / _PAN.command_filter_s) * delta
                self.command_angle += max(-rate_step, min(rate_step, step))
        return dict(rule=self.rule, mode=mode, command=self.command_angle / _LIMIT, target_rad=wanted,
                    preview_rad=preview, scored_cone_estimate_count=len(bearings), path_supported=supported,
                    lost_s=self.lost_s, search_phase=phase, search_extrema_completed=self.extrema_completed,
                    **debug)
