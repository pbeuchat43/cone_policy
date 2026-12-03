# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
"""Run one stateful controller from capture-matched sensor observations."""
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from time import monotonic_ns

import numpy as np

from .command_output import CommandResult, detection_is_fresh, finalize_command
from .motion_filter import (FILTER_VERSIONS, MotionEpoch, MotionFilter, NativeVisualSupport,
                            screen_calibration, validate_motion_metadata)
from .pan_policy import PanPolicy, validate_pan_inputs
from .pan_servo import PAN_PIVOT_M, pan_enabled
from .policy import Policy
from .policy_parameters import PARAMS
from .reposition_recovery import RepositionRecovery


CAMERA_IDENTITY_FIELDS = ("source_id", "camera_generation", "clock_domain")


@dataclass(frozen=True, kw_only=True)
class Capture:
    """One stereo acquisition and its matched detections, expressed in vehicle coordinates.

    observations holds ground-plane (forward, left) cone positions in metres at
    exposure. motion contains valid and delta, with delta = (dx_m, dy_m,
    dyaw_rad) of the chassis axle midpoint in the previous chassis frame.
    Native motion may carry capture_sequence, tracking_epoch, clock_domain,
    camera_generation, estimator_generation, gravity_state and the optional
    first_gravity_sequence marker. The direct binding can supply gravity_rig_m_per_s2.
    Report visual_support on every acquisition when the backend provides detailed
    telemetry. pose_available=True can establish a pose anchor without a delta.

    acquisition_ns is in the clock_ns domain for detector deadlines. Set
    max_age_ns to None when no matched detector result arrived. Supply exposure_ns
    for timed exposures. For a physical SDK IMAGE event with unknown per-eye
    midpoints, set exposure_ns=None and supply sdk_image_event_ns. Either sensor
    time must share the IMU timestamp_ns clock. dt_s is the capture interval.
    IMU samples carry angular_velocity_rad_per_s and specific_force_m_per_s2 in the
    neutral IMU axes, corrected for housing pan when applicable. Screened VIO
    requires rate_hz and base_from_imu in imu_calibration at the first capture.
    Supply the new calibration when either changes across a sensor generation.

    An enabled pan actuator needs the command-estimated shaft angle at exposure
    and the calibrated RGB horizontal half field of view, both in radians.
    Automatic reposition recovery also needs the depth-derived floor estimate
    from reposition_recovery.estimate_floor for this exposure.
    """

    sequence: int
    acquisition_ns: int
    exposure_ns: int | None
    dt_s: float
    observations: Sequence[Sequence[float]]
    motion: dict
    max_age_ns: int | None
    imu_samples: Sequence[dict] = ()
    imu_calibration: dict | None = None
    floor: dict | None = None
    pan_rad: float | None = None
    rgb_half_fov_rad: float | None = None
    sdk_image_event_ns: int | None = None

    @property
    def sensor_event_ns(self) -> int | None:
        """Sensor clock timestamp bounding this capture's IMU integration interval."""
        return self.exposure_ns if self.sdk_image_event_ns is None else self.sdk_image_event_ns

    def validate(self, *, screened_vio, moving_camera, recovery, odometry_off, native_motion=True):
        """Check the adapter's value shapes before consuming the exposure or changing its scene."""
        if type(self.sequence) is not int or self.sequence < 0:
            raise ValueError("the capture needs a nonnegative integer acquisition sequence")
        if type(self.acquisition_ns) is not int:
            raise ValueError("acquisition_ns must be an integer timestamp")
        if ((self.exposure_ns is None) == (self.sdk_image_event_ns is None)
                or type(self.sensor_event_ns) is not int):
            raise ValueError("supply exactly one integer exposure_ns or sdk_image_event_ns")
        if self.max_age_ns is not None and (type(self.max_age_ns) is not int or self.max_age_ns < 0):
            raise ValueError("max_age_ns must be a nonnegative duration or None")
        if not isinstance(self.dt_s, Real) or not isfinite(self.dt_s) or self.dt_s <= 0:
            raise ValueError("dt_s must be finite and positive")
        points = np.asarray(self.observations)
        if (points.dtype.kind not in "fiu" or
                (points.shape != (0,) and (points.ndim != 2 or points.shape[1] != 2)) or
                not np.all(np.isfinite(points))):
            raise ValueError("observations must contain finite (forward, left) pairs in metres")
        if not isinstance(self.motion, Mapping) or type(self.motion.get("valid")) is not bool:
            raise ValueError("motion needs a boolean valid field")
        matched_event = self.motion.get("sdk_image_event_ns")
        if matched_event is not None and (type(matched_event) is not int or matched_event != self.sdk_image_event_ns):
            raise ValueError("motion must match the capture's sdk_image_event_ns")
        if self.sdk_image_event_ns is not None and native_motion and not odometry_off:
            if self.motion.get("capture_sequence") != self.sequence or matched_event is None:
                raise ValueError("native SDK motion needs the original capture_sequence and sdk_image_event_ns")
            if any(self.motion.get(k) in (None, "") for k in CAMERA_IDENTITY_FIELDS):
                raise ValueError("native SDK motion needs source_id, camera_generation and clock_domain")
        if self.motion["valid"]:
            delta = np.asarray(self.motion.get("delta"))
            if odometry_off or delta.shape != (3,) or delta.dtype.kind not in "fiu":
                raise ValueError("valid motion requires enabled odometry and a numeric three-axis delta")
        if moving_camera:
            validate_pan_inputs(self.dt_s, self.pan_rad, self.rgb_half_fov_rad)
        if screened_vio:
            self._validate_imu_samples(recovery)
        if recovery:
            if not isinstance(self.floor, Mapping) or type(self.floor.get("grounded")) is not bool:
                raise ValueError("automatic recovery needs the floor's grounded state")
            height = self.floor.get("height_error_m")
            if ("height_error_m" not in self.floor or
                    not (height is None and not self.floor["grounded"] or isinstance(height, Real) and isfinite(height))):
                raise ValueError("automatic recovery needs a finite measured height or an ungrounded unknown height")

    def _validate_imu_samples(self, recovery):
        # Bad sample coverage or a nonfinite measured rate belongs to the motion screen.
        # Malformed messages cannot be integrated and must be fixed by the adapter.
        if not isinstance(self.imu_samples, Sequence):
            raise ValueError("imu_samples must be an ordered sequence of samples")
        fields = ("angular_velocity_rad_per_s", "specific_force_m_per_s2") if recovery else ("angular_velocity_rad_per_s",)
        for sample in self.imu_samples:
            if not isinstance(sample, Mapping) or type(sample.get("timestamp_ns")) is not int:
                raise ValueError("each IMU sample needs an integer timestamp_ns")
            for field in fields:
                vector = np.asarray(sample.get(field))
                if vector.shape != (3,) or vector.dtype.kind not in "fiu":
                    raise ValueError(f"each IMU sample needs three numeric components for {field}")


@dataclass(frozen=True)
class SessionResult:
    """Planner decision, motion used, transport-ready output and planning timestamps."""

    decision: dict
    motion: dict
    output: CommandResult
    policy_start_ns: int
    policy_end_ns: int


class PolicySession:
    """Own one consecutive drive's planner, motion screen, recovery and pan rule.

    Supply native motion by default. For an accepted-delta replay, select
    motion_input="screened" to begin at the recorded motion-screen output.
    The adapter owns capture matching, the estimator, and physical actuator
    delivery. Use pan_servo.PanServo and pan_imu.ChassisIMU at sensor cadence
    in adapters with a command-only panning camera.
    """

    def __init__(self, *, odometry_mode=PARAMS.modes.odometry, vio_motion=PARAMS.modes.vio_motion,
                 pan_rule=PARAMS.modes.pan_rule, auto_recover=PARAMS.modes.auto_recover,
                 motion_input="native", planner_factory: Callable[[], Policy] = Policy,
                 clock_ns: Callable[[], int] = monotonic_ns):
        if odometry_mode not in ("off", "vo", "vio"):
            raise ValueError(f"Unknown odometry mode {odometry_mode!r}")
        if vio_motion not in FILTER_VERSIONS:
            raise ValueError(f"Unknown VIO motion mode {vio_motion!r}")
        if motion_input not in ("native", "screened"):
            raise ValueError(f"Unknown motion input {motion_input!r}")
        if auto_recover and (odometry_mode, vio_motion, motion_input) != ("vio", "screened", "native"):
            raise ValueError("automatic recovery requires native input to the screened VIO path")
        self.odometry_mode = odometry_mode
        self.vio_motion = vio_motion
        self.pan_rule = pan_rule
        self.auto_recover = auto_recover
        self.motion_input = motion_input
        self._planner_factory = planner_factory
        self._clock_ns = clock_ns
        self.reset()

    def reset(self):
        """Start a manual drive session, forgetting width, cones, search and motion history."""
        self.planner = self._planner_factory()
        self.pan = PanPolicy(self.pan_rule) if pan_enabled(self.pan_rule, PARAMS.pan.search_cycles) else None
        self.motion_filter = None
        self.recovery = None
        self._epoch = MotionEpoch()
        self._visual_support = NativeVisualSupport()
        self._previous_sdk_image_event_ns = None
        self._first_gravity_sequence = None
        self._imu_rate_hz = None
        self.previous_command = dict(speed_m_per_s=0., steering_rad=0.)

    def _reset_scene(self):
        self.planner = self._planner_factory()
        if self.pan is not None:
            self.pan.reset_scene()

    def _screen(self, capture, native, epoch_changed, same_sensor):
        if self.motion_filter is None:
            self.motion_filter = MotionFilter(capture.dt_s, capture.imu_calibration, mode=self.vio_motion)
            self._imu_rate_hz = capture.imu_calibration["rate_hz"]
            if self.auto_recover:
                self.recovery = RepositionRecovery(capture.dt_s, self._imu_rate_hz)
        elif epoch_changed and capture.imu_calibration is not None:
            self.motion_filter.configure(capture.dt_s, capture.imu_calibration)
            self._imu_rate_hz = capture.imu_calibration["rate_hz"]

        if epoch_changed and self.recovery is not None:
            self.recovery = self.recovery.restart_evidence(capture.dt_s, self._imu_rate_hz, same_sensor=same_sensor)
            # A discontinuous native increment cannot establish pickup, slide or rest.
            native = dict(native, valid=False, delta=None)

        if self.recovery is not None and self.recovery.observe(
                capture.sensor_event_ns, native, capture.imu_samples, capture.floor):
            # Handling starts a fresh local map while the native tracker and shaft keep running.
            self.motion_filter.reanchor()
            self._reset_scene()

        screening_ns = self._clock_ns()
        fresh = detection_is_fresh(screening_ns - capture.acquisition_ns, capture.max_age_ns)
        motion = self.motion_filter.update(
            native, capture.sensor_event_ns, self.previous_command, capture.imu_samples,
            capture.observations if fresh else [], sequence=capture.sequence)
        motion.update(fresh_cones=fresh, screening_start_ns=screening_ns, max_frame_age_ns=capture.max_age_ns)
        return motion

    def step(self, capture: Capture) -> SessionResult:
        """Process one acquisition. Send output.command, including any final deadline hold."""
        native_input = self.motion_input == "native" and self.odometry_mode != "off"
        screen = native_input and self.odometry_mode == "vio" and self.vio_motion != "raw"
        capture.validate(screened_vio=screen, moving_camera=self.pan is not None, recovery=self.auto_recover,
                         odometry_off=self.odometry_mode == "off", native_motion=native_input)
        motion = capture.motion
        before = self._epoch.identity
        candidate, epoch_changed = self._epoch.proposed(motion, native=native_input)
        if self.motion_input == "screened" and motion.get("epoch_changed"):
            epoch_changed = True
        same_sensor = all(candidate.identity.get(k) == before[k] for k in CAMERA_IDENTITY_FIELDS if k in before)
        pair_event = capture.sdk_image_event_ns is not None
        previous_sequence = self.previous_command.get("sequence")
        last_event = self._previous_sdk_image_event_ns
        if previous_sequence is not None and not epoch_changed and (last_event is not None) != pair_event:
            raise ValueError("sensor event timing must stay consistent within an epoch")
        if pair_event and last_event is not None and same_sensor and (
                capture.sequence <= previous_sequence or capture.sdk_image_event_ns <= last_event):
            raise ValueError("the original capture sequence and SDK image event time must advance within a camera generation")
        previous_gravity = self.motion_filter.first_gravity_sequence if self.motion_filter else self._first_gravity_sequence
        validate_motion_metadata(motion, capture.sequence,
                                 previous_sequence=None if epoch_changed else previous_sequence,
                                 previous_gravity=None if epoch_changed else previous_gravity)
        if screen and (self.motion_filter is None or epoch_changed and capture.imu_calibration is not None):
            screen_calibration(capture.dt_s, capture.imu_calibration)
        self._epoch = candidate
        self._previous_sdk_image_event_ns = capture.sdk_image_event_ns
        if epoch_changed or motion.get("first_gravity_sequence") is not None:
            self._first_gravity_sequence = motion.get("first_gravity_sequence")
        if epoch_changed:
            self._reset_scene()
        if native_input:
            if "source_id" in before and candidate.identity.get("source_id") != before["source_id"]:
                self._visual_support = NativeVisualSupport()
            motion = self._visual_support.admit(motion, capture.sequence, epoch_changed=epoch_changed,
                                                pair_event=pair_event)
        if screen:
            native = motion
            motion = self._screen(capture, native, epoch_changed, same_sensor)
            if "native_interval_rejection" in native:
                motion.update(visual_support=native["visual_support"],
                              native_interval_rejection=native["native_interval_rejection"])
        elif epoch_changed:
            motion = dict(motion, valid=False, delta=None, source="stop",
                          reason="odometry_epoch_changed", epoch_changed=True)
        if pair_event:
            motion = dict(motion, capture_sequence=capture.sequence, sdk_image_event_ns=capture.sdk_image_event_ns)
            motion.update({k: candidate.identity[k] for k in CAMERA_IDENTITY_FIELDS if k in candidate.identity})
        delta = motion["delta"] if motion["valid"] else None
        policy_start_ns = self._clock_ns()
        fresh = detection_is_fresh(policy_start_ns - capture.acquisition_ns, capture.max_age_ns)
        if screen:
            fresh = fresh and motion["fresh_cones"]
        observations = capture.observations if fresh else ()
        uncompensated_speed = self.previous_command["speed_m_per_s"] if self.odometry_mode == "off" and not epoch_changed else None
        decision = self.planner.step(
            delta=delta, observations=observations, dt=capture.dt_s,
            uncompensated_speed_m_per_s=uncompensated_speed)
        policy_end_ns = self._clock_ns()
        pan_inputs = (dict(dt_s=capture.dt_s, pan_rad=capture.pan_rad, rgb_half_fov_rad=capture.rgb_half_fov_rad,
                           pivot_xy=PAN_PIVOT_M[:2], ego_delta=delta) if self.pan is not None else None)
        output = finalize_command(
            capture.sequence, decision, motion, odometry_mode=self.odometry_mode,
            detector_age_ns=lambda: self._clock_ns() - capture.acquisition_ns,
            max_age_ns=capture.max_age_ns if fresh else None,
            pan=self.pan, pan_inputs=pan_inputs, recovery=self.recovery, point_count=len(observations))
        self.pan = output.pan
        if output.command["speed_m_per_s"] == 0. and getattr(self.planner, "continuation_enabled", False):
            self.planner.supported_path = None
        self.previous_command = output.command.copy()
        return SessionResult(decision, motion, output, policy_start_ns, policy_end_ns)
