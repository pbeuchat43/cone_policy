# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
"""Screen native base-frame camera increments against independent causal motion evidence."""
import math
from collections.abc import Mapping
from numbers import Real
from statistics import median

from .imu_calibration import base_from_imu
from .policy_parameters import PARAMS

MOTION = PARAMS.motion
WHEELBASE_M = PARAMS.vehicle.wheelbase_m
HALF_WHEELBASE_M = WHEELBASE_M / 2
MAX_BRIDGE_S = MOTION.max_bridge_s
MAX_BRIDGE_STEPS = MOTION.max_bridge_steps
MAX_BRIDGE_TRAVEL_M = MOTION.max_bridge_travel_m
CONFIRMATIONS = MOTION.native_confirmations
FILTER_VERSIONS = {'raw':0, 'screened-legacy':1, 'screened':2}


def rotate(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return c*x-s*y, s*x+c*y


def base_delta(distance, yaw):
    """Rear arc to the axle midpoint, all expressed in the preceding base frame."""
    chord = distance * (math.sin(yaw/2)/(yaw/2) if abs(yaw)>1e-9 else 1.)
    x,y = rotate(chord,0.,yaw/2)
    return [x+HALF_WHEELBASE_M*(math.cos(yaw)-1),y+HALF_WHEELBASE_M*math.sin(yaw),yaw]


def rear_signed_speed(d, dt):
    x=d[0]-HALF_WHEELBASE_M*(math.cos(d[2])-1.)
    y=d[1]-HALF_WHEELBASE_M*math.sin(d[2])
    return (x*math.cos(d[2]/2)+y*math.sin(d[2]/2))/dt


def gyro_turn(samples, axis, start, end, max_gap_ns):
    """Integrate body-Z gyro between the two sensor events, including the tail."""
    time=start
    angle=0.
    rate=None
    for sample in samples:
        stamp=sample['timestamp_ns']
        if not time<stamp<=end or stamp-time>max_gap_ns:
            return None
        rate=sum(a*v for a,v in zip(axis,sample['angular_velocity_rad_per_s']))
        if not math.isfinite(rate):
            return None
        angle+=rate*(stamp-time)*1e-9
        time=stamp
    if rate is None or end-time>max_gap_ns:
        return None
    return angle+rate*(end-time)*1e-9


def mutual_cones(previous, current, prior):
    """Get separated, unambiguous, mutual matches around a gyro-constrained local prior."""
    if min(len(previous),len(current)) < MOTION.min_cone_pairs:
        return [], None, None
    rotated=[rotate(*p,prior[2]) for p in current]
    located=[(p[0]+prior[0],p[1]+prior[1]) for p in rotated]
    distances=[[math.dist(a,b) for b in located] for a in previous]
    def winner(values):
        first,second=sorted(range(len(values)),key=values.__getitem__)[:2]
        return first if (values[first] <= MOTION.cone_match_radius_m
                         and values[second]-values[first] >= MOTION.cone_match_margin_m) else None
    columns=[winner(values) for values in zip(*distances)]
    pairs=[(i,j) for i,values in enumerate(distances) if (j:=winner(values)) is not None and columns[j]==i]
    if len(pairs) < MOTION.min_cone_pairs:
        return [], None, None
    offsets=[(previous[i][0]-rotated[j][0],previous[i][1]-rotated[j][1]) for i,j in pairs]
    center=tuple(median(v) for v in zip(*offsets))
    pairs=[p for p,d in zip(pairs,offsets) if math.dist(d,center) <= MOTION.cone_offset_residual_m]
    if (len(pairs) < MOTION.min_cone_pairs
            or max(math.dist(previous[i],previous[j]) for i,_ in pairs for j,_ in pairs) < MOTION.min_cone_span_m):
        return [], None, None
    offsets=[(previous[i][0]-rotated[j][0],previous[i][1]-rotated[j][1]) for i,j in pairs]
    delta=[*(median(v) for v in zip(*offsets)),prior[2]]
    return pairs,delta,median(math.dist(d,delta[:2]) for d in offsets)


def validate_motion_metadata(raw, sequence, *, previous_sequence=None, previous_gravity=None):
    """Validate capture association within one epoch without changing consumer state."""
    reported = raw.get('capture_sequence')
    for name, value in (('sequence', sequence), ('capture_sequence', reported)):
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f'{name} must be a nonnegative acquisition sequence')
    if sequence is not None and reported is not None and sequence != reported:
        raise ValueError('native capture_sequence differs from the enclosing sequence')
    current = reported if sequence is None else sequence
    if current is None:
        raise ValueError('motion metadata needs an acquisition sequence')
    if previous_sequence is not None and current <= previous_sequence:
        raise ValueError('acquisition sequence must increase within the odometry epoch')
    first = raw.get('first_gravity_sequence')
    if first is not None and (type(first) is not int or not 0 <= first <= current):
        raise ValueError('first_gravity_sequence must be a nonnegative acquisition sequence at or before this capture')
    if first is not None and previous_gravity is not None and first != previous_gravity:
        raise ValueError('first_gravity_sequence changed within the odometry epoch')
    if raw.get('gravity_state', 'unknown') not in ('available', 'unavailable', 'unknown'):
        raise ValueError('gravity_state must be available, unavailable or unknown')
    if 'visual_support' in raw and raw['visual_support'] not in (
            'visually_supported', 'inertial_only', 'visual_loss', 'unknown'):
        raise ValueError('unrecognized visual_support state')
    for key in ('pose_available', 'native_tracker_restarted'):
        if key in raw and type(raw[key]) is not bool:
            raise ValueError(f'{key} must be boolean')
    return current


class NativeVisualSupport:
    """Qualify an incremental pose using visual evidence at both of its endpoints."""

    def __init__(self):
        self.reported = False
        self.anchor_sequence = None

    def admit(self, raw, sequence, *, epoch_changed, pair_event):
        self.reported = self.reported or 'visual_support' in raw or pair_event
        if not self.reported:
            return raw
        support = raw.get('visual_support', 'unknown')
        consecutive = not epoch_changed and self.anchor_sequence == sequence - 1
        finite_delta = raw['valid'] and all(map(math.isfinite, raw['delta']))
        has_pose = raw.get('pose_available', finite_delta)
        self.anchor_sequence = sequence if support == 'visually_supported' and has_pose else None

        if support != 'visually_supported':
            rejection = support
        elif not has_pose:
            rejection = 'pose_unavailable'
        elif not consecutive:
            rejection = 'awaiting_visual_anchor'
        elif not finite_delta:
            rejection = 'native_increment_unavailable'
        else:
            return dict(raw, visual_support=support, native_interval_rejection=None)
        return dict(raw, visual_support=support, native_interval_rejection=rejection,
                    valid=False, delta=None, source='stop', reason=rejection)


class MotionEpoch:
    """Compare the known source, clock and estimator identities across captures."""
    def __init__(self):
        self.identity = {}

    def proposed(self, raw, *, native=True):
        """Calculate a prospective identity that can be committed after data validation."""
        candidate = MotionEpoch()
        candidate.identity = self.identity.copy()
        changed = candidate.update(raw)
        return candidate, changed or (native and raw.get('native_tracker_restarted') is True)

    def update(self, raw):
        fields = {key: raw[key] for key in
                  ('source_id', 'camera_generation', 'clock_domain', 'estimator_generation',
                   'association_epoch', 'tracking_epoch') if raw.get(key) is not None}
        for key, alias in (('source_id', 'capture_source_id'), ('camera_generation', 'generation')):
            if key not in fields and raw.get(alias) is not None:
                fields[key] = raw[alias]
        changed = any(key in self.identity and self.identity[key] != value for key, value in fields.items())
        self.identity.update(fields)
        return changed


def screen_calibration(dt_s, calibration):
    """Resolve the neutral vertical gyro projection and maximum IMU gap for an epoch."""
    if not isinstance(dt_s, Real) or not 0 < dt_s <= MOTION.max_capture_interval_s:
        raise ValueError(f"Expected a positive capture period up to {MOTION.max_capture_interval_s:g} s")
    if not isinstance(calibration, Mapping):
        raise ValueError("screened VIO needs imu_calibration")
    rate_hz = calibration.get("rate_hz")
    if not isinstance(rate_hz, Real) or not math.isfinite(rate_hz) or rate_hz <= 0.:
        raise ValueError("imu_calibration.rate_hz must be finite and positive")
    transform = base_from_imu(calibration.get("base_from_imu"))
    return transform[2][:3], MOTION.max_imu_gap_periods * 1e9 / rate_hz


class MotionFilter:
    """One instance per drive. A hard stop remains latched until operator restart."""
    def __init__(self, dt, calibration, *, mode='screened-legacy'):
        # Published fixed-input replays use the original two-argument constructor.
        if mode not in ('screened-legacy','screened'):
            raise ValueError(f"Unknown motion screen {mode}")
        self.mode = mode
        self.epoch = MotionEpoch()
        self.capture_sequence = 0
        self._has_capture = False
        self._explicit_gravity_contract = False
        self.first_gravity_sequence = None
        self.mask_next_gravity_interval = False
        self.configure(dt, calibration)
        self.reanchor()

    def configure(self, dt, calibration):
        """Apply a capture period and neutral IMU calibration for a new sensor generation."""
        axis, max_gap = screen_calibration(dt, calibration)
        self.dt, self.axis, self.max_gyro_gap_ns = dt, axis, max_gap

    def reanchor(self):
        """Start a fresh local drive baseline while preserving the live tracker's gravity epoch."""
        self.stamp=None
        self.points=[]
        self.speed=0.
        self.anchored=False
        self.latched=False
        self.bridge_steps=self.confirmations=0
        self.bridge_s=self.bridge_m=0.

    def _gravity_handoff(self, raw, sequence):
        # A known g only disqualifies the increment that ends at acquisition g+1.
        # A dropped or late delivery does not transfer this decision to another frame.
        due = (self.first_gravity_sequence is not None and sequence == self.first_gravity_sequence + 1
               and self.mask_next_gravity_interval)
        gravity = raw.get('gravity_rig_m_per_s2')
        if any(key in raw for key in ('gravity_state', 'first_gravity_sequence', 'capture_sequence', 'tracking_epoch')):
            self._explicit_gravity_contract = True
        if not self._explicit_gravity_contract and (raw.get('native_tracker_restarted') or
                ('gravity_rig_m_per_s2' in raw and gravity is None and not raw['valid']
                 and raw.get('reason') == 'tracking_lost')):
            self.first_gravity_sequence = None
        first = raw.get('first_gravity_sequence')
        if self.first_gravity_sequence is None:
            if first is not None:
                self.first_gravity_sequence = first
                # Delivery at g+1 is still in time to screen this increment.
                due = due or sequence == first + 1
            elif not self._explicit_gravity_contract and gravity is not None:
                # The original direct binding reports the gravity vector capture by capture.
                self.first_gravity_sequence = sequence
        self.mask_next_gravity_interval = self.first_gravity_sequence == sequence
        return due

    def update(self, raw, stamp, command, samples, points, *, sequence=None):
        """Screen an endpoint-qualified native increment. PolicySession owns visual admission."""
        if sequence is None and raw.get('capture_sequence') is None:
            sequence = self.capture_sequence + 1
        candidate, epoch_changed = self.epoch.proposed(raw)
        current = validate_motion_metadata(
            raw, sequence, previous_sequence=self.capture_sequence if self._has_capture and not epoch_changed else None,
            previous_gravity=None if epoch_changed else self.first_gravity_sequence)
        self.epoch = candidate
        self.capture_sequence = current
        self._has_capture = True
        if epoch_changed:
            # A new native coordinate system cannot provide an increment from the old one.
            was_latched = self.latched
            self.reanchor()
            self.latched = was_latched
            self.first_gravity_sequence = None
            self.mask_next_gravity_interval = False
            self._explicit_gravity_contract = False
        prev,self.points=self.points,points
        old,self.stamp=self.stamp,stamp
        result=dict(valid=False,delta=None,source="stop",reason="awaiting_anchor",
                    prior_command=[command['speed_m_per_s'],command['steering_rad']],stamp_ns=stamp,
                    prior_delta=None,cone_pairs=[],cone_delta=None,cone_residual_m=None)
        combined = self.mode == 'screened'
        mandatory = False
        if combined:
            mandatory = self._gravity_handoff(raw, self.capture_sequence)
            result.update(capture_sequence=self.capture_sequence, first_gravity_sequence=self.first_gravity_sequence,
                          rejection_rule='gravity_g_plus_1' if mandatory else None)
        if epoch_changed:
            result['epoch_changed'] = True
        def finish(source,reason,delta=None):
            result.update(valid=delta is not None,source=source,reason=reason,delta=delta,latched=self.latched,
                          bridge_steps=self.bridge_steps,bridge_s=self.bridge_s,bridge_m=self.bridge_m,
                          native_confirmations=self.confirmations)
            return result
        if self.latched:
            return finish('stop','manual_restart_required')
        if (type(stamp) is not int or stamp<=0 or (old is not None and
                not MOTION.capture_period_min_ratio*self.dt <= (stamp-old)*1e-9
                <= min(MOTION.max_capture_interval_s, MOTION.capture_period_max_ratio*self.dt))):
            self.latched=True
            return finish('stop','discontinuous_sensor_clock')
        if old is None:
            return finish('stop','odometry_epoch_changed' if epoch_changed else 'awaiting_anchor')
        dt=(stamp-old)*1e-9
        yaw=gyro_turn(samples,self.axis,old,stamp,self.max_gyro_gap_ns)
        if yaw is None:
            self.latched=True
            return finish('stop','invalid_gyro_interval')
        target,steer=result['prior_command']
        dv=max(-PARAMS.vehicle.brake_m_per_s2*dt,min(PARAMS.vehicle.accel_m_per_s2*dt,target-self.speed))
        distance=(self.speed+.5*dv)*dt
        prior=base_delta(distance,yaw)
        result.update(prior_delta=prior,command_turn_rad=distance*math.tan(steer)/WHEELBASE_M)
        d=raw['delta'] if raw['valid'] else None
        finite=d is not None and len(d)==3 and all(map(math.isfinite,d))
        displacement_tol=(MOTION.native_position_base_m + MOTION.native_position_travel_gain*abs(distance)
                          + MOTION.native_position_time_gain_m_per_s2*dt*dt)
        yaw_tol=MOTION.native_yaw_base_rad + MOTION.native_yaw_rate_rad_per_s*dt + MOTION.native_yaw_turn_gain*abs(yaw)
        credible=bool(finite and math.dist(d[:2],prior[:2])<=displacement_tol and abs(d[2]-yaw)<=yaw_tol)
        # A command is a target, not measured motion. Abrupt but real motions can be
        # retained when independent raw depth matches and the gyro corroborate them.
        reverse_probe = (combined and not mandatory and finite and rear_signed_speed(d,1.) < 0.
                         and rear_signed_speed(prior,1.) > MOTION.forward_direction_min_m)
        if not credible or self.bridge_steps or mandatory or reverse_probe:
            pairs,observed,residual=mutual_cones(prev,points,prior)
            result.update(cone_pairs=pairs,cone_delta=observed,cone_residual_m=residual)
            cone_tol = MOTION.corroboration_cone_base_m + MOTION.corroboration_cone_travel_gain*abs(distance)
            prior_tol = MOTION.corroboration_prior_base_m + MOTION.corroboration_prior_travel_gain*abs(distance)
            if (not credible and finite and observed is not None and abs(d[2]-yaw)<=yaw_tol
                    and math.dist(d[:2],observed[:2]) <= cone_tol and math.dist(d[:2],prior[:2]) <= prior_tol):
                credible=True
        observed=result['cone_delta']
        bridge_position_tol = MOTION.bridge_position_base_m + MOTION.bridge_position_travel_gain*abs(distance)
        bridge_yaw_tol = (MOTION.bridge_yaw_base_rad + MOTION.bridge_yaw_rate_rad_per_s*dt
                          + MOTION.bridge_yaw_turn_gain*abs(result['command_turn_rad']))
        supported=(observed is not None and math.dist(prior[:2],observed[:2]) <= bridge_position_tol
                   and abs(yaw-result['command_turn_rad']) <= bridge_yaw_tol)
        bridge_in_budget = False
        if supported:
            correction = math.dist(prior[:2], observed[:2])
            scale = min(1., MOTION.bridge_correction_limit_m / max(1e-12, correction))
            delivered = [prior[i] + scale*(observed[i]-prior[i]) for i in (0, 1)] + [yaw]
            next_bridge_steps = self.bridge_steps + 1
            next_bridge_s = self.bridge_s + dt
            next_bridge_m = self.bridge_m + math.hypot(*delivered[:2])
            bridge_in_budget = (next_bridge_steps <= MAX_BRIDGE_STEPS and next_bridge_s <= MAX_BRIDGE_S
                                and next_bridge_m <= MAX_BRIDGE_TRAVEL_M)

        native_confirmed = credible and (self.bridge_steps == 0 or self.confirmations + 1 >= CONFIRMATIONS)
        if mandatory:
            credible = False
        elif (reverse_probe and native_confirmed and self.anchored and bridge_in_budget
              and rear_signed_speed(observed, 1.) > MOTION.forward_direction_min_m):
            # An optional rejection requires a bridge that can actually deliver this interval.
            credible = False
            result['rejection_rule'] = 'forward_direction_conflict'

        if not self.anchored and not credible:
            return finish('stop', 'awaiting_anchor')
        if credible:
            self.anchored = True
            self.confirmations = min(self.confirmations + 1, CONFIRMATIONS)
            if native_confirmed:
                self.bridge_steps = 0
                self.bridge_s = self.bridge_m = 0.
                self._update_speed(rear_signed_speed(d, dt), dt)
                return finish('native', 'consistent_native', list(d))
        else:
            self.confirmations = 0

        if not supported:
            self.latched = True
            return finish('stop', 'insufficient_recovery_support')
        # Keep the attempted interval in the diagnostics when it exhausts the budget.
        self.bridge_steps, self.bridge_s, self.bridge_m = next_bridge_steps, next_bridge_s, next_bridge_m
        if not bridge_in_budget:
            self.latched = True
            return finish('stop', 'recovery_budget_exhausted')
        self._update_speed(rear_signed_speed(delivered, dt), dt)
        return finish('cone_gyro','confirming_native' if credible else 'native_inconsistent',delivered)

    def _update_speed(self, speed, dt):
        limit = MOTION.speed_update_accel_limit_m_per_s2*dt
        correction = max(-limit, min(limit, speed-self.speed))
        self.speed = max(0., self.speed + MOTION.speed_update_weight*correction)
