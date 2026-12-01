# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
"""Load one immutable startup configuration for all cone-driving processes."""
from collections import namedtuple
import math
import os
from pathlib import Path
import tomllib

DEFAULT_FILE = Path(__file__).with_suffix(".toml")
PROFILE_ENV = "CONE_POLICY_PARAMETERS"


# TOML distinguishes 1 from 1.0. The detector and array/range operations
# require stable types even when someone edits the shipped file in place.
# All other scalar settings are real-valued coefficients or measurements.
_INTEGER_KEYS = frozenset("""
    search_cycles fps integration_rate_hz result_cache_depth pre_nms_limit max_detections min_valid_pixels
    floor_min_box_px floor_samples_per_side floor_min_ring_samples cone_estimate_min_confirmed_observation_count
    bottom_crop_px_at_480 min_left_observations min_right_observations tracker_reset_gap_ns
    min_cone_pairs max_bridge_steps native_confirmations sample_columns sample_rows
    min_support_points fit_iterations min_fit_points ride_height_history_samples
    ride_height_history_ns ride_height_min_samples ride_height_min_span_ns return_history_ns
    return_min_span_ns translation_window_ns min_path_points min_confirmed_observation_count min_path_gates
    min_fresh_per_side width_jump_min_anchors_per_side entrance_min_confirmed_per_side
    transition_min_anchors_per_side chains_per_endpoint min_chain_points min_fresh_points
    cold_min_fresh_points fit_window_points min_ahead_points rewarded_anchor_cap
""".split())
_STRING_KEYS = {"camera_model", "odometry", "vio_motion", "pan_rule", "offset_mode", "plant", "class_id"}
_VECTOR_KEYS = {"pivot_xyz_m", "image_x_fraction", "image_y_fraction", "forward_range_m",
                "slide_speed_range_m_per_s", "slide_yaw_rate_range_rad_per_s", "sweep_spacings_m"}


def _number(value, name):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"{name} requires a finite number")
    return float(value)


def _value(value, group, key):
    name = f"{group}.{key}"
    if key in _VECTOR_KEYS:
        if not isinstance(value, list) or not value:
            raise ValueError(f"{name} requires a nonempty array")
        return tuple(_number(item, name) for item in value)
    if key in _INTEGER_KEYS:
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} requires a nonnegative integer")
    elif key in _STRING_KEYS:
        if type(value) is not str or not value:
            raise ValueError(f"{name} requires a nonempty string")
    elif key in {"adaptive", "auto_recover"} or (group, key) == ("continuation", "enabled"):
        if type(value) is not bool:
            raise ValueError(f"{name} requires a boolean")
    else:
        return _number(value, name)
    return value


def _check_keys(section, expected, name):
    if not isinstance(section, dict):
        raise ValueError(f"{name} must be a TOML table")
    missing, extra = expected.keys() - section.keys(), section.keys() - expected.keys()
    if missing or extra:
        raise ValueError(f"{name}: missing {sorted(missing)}, unexpected {sorted(extra)}")


def _validate(p):
    # Structural requirements of the algorithms. Tunable scores and penalties may be zero.
    positive = (
        (p.capture, ("result_cache_depth", "result_poll_s", "discovery_poll_s")),
        (p.vehicle, ("wheelbase_m", "brake_m_per_s2", "accel_m_per_s2", "integration_rate_hz")),
        (p.pan, ("limit_deg", "servo_rate_rpm", "grid_max_step_deg", "cone_estimate_decay_s",
                 "visibility_rim_deg", "command_rate_deg_per_s", "command_filter_s", "curvature_sample_m")),
        (p.pursuit, ("lookahead_m", "adaptive_min_lookahead_m")),
        (p.gates, ("min_width_m", "nominal_width_m", "min_step_m")),
        (p.boundary, ("fit_residual_scale_m", "chains_per_endpoint", "fixed_offset_m", "min_ahead_points")),
        (p.row_evidence, ("width_memory_time_s",)),
        (p.continuation, ("max_duration_s", "max_speed_m_per_s", "max_sigma_m", "max_residual_m")),
        (p.speed, ("preview_spacing_m", "curvature_floor_per_m")),
        (p.cone_estimation, ("observation_x_std_base_m", "observation_y_std_base_m")),
        (p.ground, ("fit_iterations", "sample_rows", "sample_columns", "min_support_points", "min_fit_points")),
        (p.recovery, ("translation_window_ns", "ride_height_history_samples", "ride_height_min_samples")),
        (p.motion, ("native_confirmations", "capture_period_min_ratio", "max_imu_gap_periods")),
    )
    for group, keys in positive:
        for key in keys:
            if getattr(group, key) <= 0:
                raise ValueError(f"{group.__class__.__name__}.{key} must be positive")
    d = p.detector
    bounds = (
        (0 <= d.score_threshold <= 1 and 0 <= d.iou_threshold <= 1, "detector confidence/IoU"),
        (1 <= d.pre_nms_limit <= 8400 and 1 <= d.max_detections <= 100, "detector output limits"),
        (0.01 <= d.roi_fraction <= 1 and 0 <= d.min_valid_fraction <= 1, "detector depth fractions"),
        (0.001 <= d.min_depth_m < d.max_depth_m <= 100, "detector optical depth range"),
        (1 <= d.min_valid_pixels <= 1920 * 1080, "detector.min_valid_pixels"),
        (10 <= d.max_frame_age_ms <= 2000, "detector.max_frame_age_ms"),
        (min(p.speed.max_lateral_accel_m_per_s2, p.speed.horizon_brake_m_per_s2, p.speed.min_braking_distance_m,
             p.speed.max_accel_m_per_s2) >= 0, "adaptive speed limits"),
        (1 <= p.modes.fps <= 60 and p.modes.command_delay_ms >= 0, "modes capture timing"),
        (0 < p.modes.cruise_speed_m_per_s <= p.vehicle.max_command_speed_m_per_s, "modes.cruise_speed_m_per_s"),
        (p.modes.pan_rule in ("fixed","preview","pursuit-preview","coverage","hybrid"), "modes.pan_rule"),
        (p.modes.offset_mode in ("fixed","remembered"), "modes.offset_mode"),
        (p.modes.odometry in ("vo","vio","off"), "modes.odometry"),
        (p.modes.vio_motion in ("raw","screened","screened-legacy"), "modes.vio_motion"),
        (p.modes.plant in ("ideal","limited"), "modes.plant"),
        (0 < p.pursuit.max_steering_rad <= p.vehicle.max_command_steering_rad < math.pi/2, "steering limits"),
        (p.pursuit.adaptive_min_lookahead_m <= p.pursuit.adaptive_max_lookahead_m, "adaptive lookahead range"),
        (len(p.pan.pivot_xyz_m) == 3, "pan.pivot_xyz_m"),
        (p.pan.pursuit_preview_radius_m >= 0, "pan.pursuit_preview_radius_m"),
        (0 <= p.pan.max_lateral_width_fraction <= 0.5, "pan.max_lateral_width_fraction"),
        (p.pan.curvature_gain_m2 >= 0, "pan.curvature_gain_m2"),
        (p.pan.boundary_support_radius_m >= 0, "pan.boundary_support_radius_m"),
        (p.pan.search_delay_s >= 0 and p.pan.search_hold_s >= 0, "pan search timing"),
        (all(h > 0 for h in p.footprint.sweep_spacings_m), "footprint.sweep_spacings_m"),
        (p.boundary.fit_window_points >= 3 and p.boundary.min_chain_points >= 3, "quadratic boundary fit"),
        (p.motion.min_cone_pairs >= 2, "motion.min_cone_pairs"),
        (p.motion.capture_period_max_ratio >= p.motion.capture_period_min_ratio, "motion.capture_period ratios"),
        (0 <= p.gates.interior_end_fraction < 0.5, "gates.interior_end_fraction"),
        (p.observation.floor_min_box_px >= 1 and p.observation.floor_ring_offset >= 0.5
         and 0 <= p.observation.floor_ring_half_span <= p.observation.floor_ring_offset, "observation floor ring"),
        (p.observation.floor_samples_per_side >= 2
         and 3 <= p.observation.floor_min_ring_samples <= 4*p.observation.floor_samples_per_side,
         "observation floor sample counts"),
    )
    for valid, name in bounds:
        if not valid:
            raise ValueError(f"Invalid policy parameter setting for {name}")
    for pair in (p.ground.image_x_fraction, p.ground.image_y_fraction):
        if len(pair) != 2 or not 0 <= pair[0] < pair[1] < 1:
            raise ValueError("ground image fractions require two increasing values in [0, 1)")
    for pair in (p.ground.forward_range_m, p.recovery.slide_speed_range_m_per_s, p.recovery.slide_yaw_rate_range_rad_per_s):
        if len(pair) != 2 or not pair[0] < pair[1]:
            raise ValueError("Ground and slide ranges require two increasing values")


def load_parameters(contents, defaults):
    """Parse a complete TOML profile against the shipped groups and scalar types."""
    selected = tomllib.loads(contents.decode("utf-8"))
    schema = tomllib.loads(defaults.decode("utf-8"))
    if "continuation" in schema and "continuation" not in selected:
        selected["continuation"] = {**schema["continuation"], "enabled": False}
    # Old snapshots include a one-row bearing veto. Current commands use target curvature.
    boundary = selected.get("boundary")
    if isinstance(boundary, dict) and "max_target_lateral_fraction" not in schema["boundary"]:
        boundary.pop("max_target_lateral_fraction", None)
    # Migrate only exact former pan schemas so misspellings still fail.
    obsolete = {"search_direction_deadband_deg", "search_rate_deg_per_s", "search_amplitude_deg"}
    introduced = {"search_cycles", "search_hold_s", "curvature_gain_m2", "curvature_sample_m",
                  "boundary_support_radius_m", "max_lateral_width_fraction"}
    old_pan = selected.get("pan")
    if isinstance(old_pan, dict):
        previous = schema["pan"].keys() - {"pursuit_preview_radius_m"}
        if old_pan.keys() == (previous - introduced) | obsolete:
            old_pan = {**{k: v for k, v in old_pan.items() if k not in obsolete},
                       **{k: schema["pan"][k] for k in introduced}}
        if old_pan.keys() == previous:
            selected["pan"] = {**old_pan, "pursuit_preview_radius_m": 0.0}
    _check_keys(selected, schema, "policy")
    groups = []
    for name, expected in schema.items():
        section = selected[name]
        _check_keys(section, expected, name)
        group_type = namedtuple(name, expected)
        groups.append(group_type(*(_value(section[k], name, k) for k in expected)))
    parameters = namedtuple("PolicyParameters", schema)(*groups)
    _validate(parameters)
    return parameters


PARAMETER_FILE = Path(os.environ.get(PROFILE_ENV, DEFAULT_FILE)).expanduser().resolve()
PARAMETER_BYTES = PARAMETER_FILE.read_bytes()
PARAMS = load_parameters(PARAMETER_BYTES, PARAMETER_BYTES if PARAMETER_FILE == DEFAULT_FILE else DEFAULT_FILE.read_bytes())
