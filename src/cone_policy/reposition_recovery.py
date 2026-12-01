# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
"""Re-establish a stopped controller from live RGB-D, stereo VIO and IMU evidence."""
import math
from collections import deque
from statistics import median

import numpy as np

from .policy_parameters import PARAMS

GROUND = PARAMS.ground
RECOVERY = PARAMS.recovery
MOTION = PARAMS.motion


def estimate_floor(depth_mm, intrinsics, base_from_camera):
    """Fit height and slope of the dominant lower-image plane in calibrated base coordinates."""
    h,w=depth_mm.shape
    left,right = GROUND.image_x_fraction
    top,bottom = GROUND.image_y_fraction
    u,v=np.meshgrid(np.linspace(left*w,right*w,GROUND.sample_columns).astype(int),
                    np.linspace(top*h,bottom*h,GROUND.sample_rows).astype(int))
    depth=depth_mm[v,u].ravel()*.001
    k=np.asarray(intrinsics).reshape(3,3)
    rays=np.column_stack(((u.ravel()-k[0,2])/k[0,0],(v.ravel()-k[1,2])/k[1,1],np.ones(u.size)))
    xyz=(rays*depth[:,None]) @ base_from_camera[:3,:3].T + base_from_camera[:3,3]
    near,far = GROUND.forward_range_m
    xyz=xyz[(depth>GROUND.min_depth_m)&(xyz[:,0]>near)&(xyz[:,0]<far)&(abs(xyz[:,1])<GROUND.max_abs_lateral_m)]
    result=dict(grounded=False,height_error_m=None,tilt_deg=None,support=0)
    if len(xyz)<GROUND.min_support_points:
        return result
    # The IR floor can contain cones, hood corners and missing pixels. Fit robustly
    # over a spatially distributed patch before judging the intercept at the chassis.
    A=np.column_stack((xyz[:,:2],np.ones(len(xyz))))
    keep=np.ones(len(xyz),dtype=bool)
    for _ in range(GROUND.fit_iterations):
        if np.count_nonzero(keep)<GROUND.min_fit_points:
            return result
        coefficients,_,rank,_=np.linalg.lstsq(A[keep],xyz[keep,2],rcond=None)
        if rank<3:
            return result
        residual=np.abs(A@coefficients-xyz[:,2])
        keep=residual<=max(GROUND.fit_residual_floor_m, GROUND.fit_median_multiplier*np.median(residual))
    keep=residual<=GROUND.final_residual_m
    support=int(np.count_nonzero(keep))
    if (support < max(GROUND.min_support_points, GROUND.min_support_fraction*len(xyz))
            or np.ptp(xyz[keep,0]) < GROUND.min_forward_span_m or np.ptp(xyz[keep,1]) < GROUND.min_lateral_span_m):
        return result
    a,b,intercept=np.linalg.lstsq(A[keep],xyz[keep,2],rcond=None)[0]
    tilt=math.degrees(math.atan(math.hypot(a,b)))
    height=float(-intercept)
    return dict(grounded=abs(height)<=GROUND.grounded_height_tolerance_m and tilt<=GROUND.grounded_tilt_limit_deg,
                height_error_m=height,tilt_deg=tilt,support=support)


class RepositionRecovery:
    """An autonomous stop preserves drive authorization; operator Hold is external."""
    def __init__(self, dt, imu_hz):
        self.dt=dt
        self.max_imu_gap_ns=MOTION.max_imu_gap_periods*1e9/imu_hz
        self.stamp=None
        self.state='driving'
        self.has_driven=False
        self.rested=False
        self.path_since=None
        self.path_key=None
        self.previous_target=None
        self.quiet_since=None
        self.resume_stamp=None
        self.epoch=0
        self.fault=None
        self.record=None
        self.latch_reason=None
        self.elevated_since=None
        self.motion_since=None
        self.net_motion=[0.,0.,0.]
        self.motion_window=deque()
        self.ground_samples=deque(maxlen=RECOVERY.ride_height_history_samples)
        self.prehandling_floor=None
        self.lift_seen=False
        self.relocated=False
        self.return_heights=deque()

    def restart_evidence(self, dt, imu_hz, *, same_sensor):
        """Discard timed evidence at an odometry epoch change and qualify a fresh path."""
        fresh = RepositionRecovery(dt, imu_hz)
        fresh.state = "fault" if self.fault else "handling" if self.relocated else "waiting"
        fresh.fault = self.fault
        fresh.latch_reason = self.latch_reason
        fresh.has_driven = self.has_driven
        fresh.epoch = self.epoch
        fresh.relocated = self.relocated
        fresh.lift_seen = self.lift_seen
        if same_sensor:
            # A tracker restart leaves the physical IMU clock running. Keep its
            # gap check and, for an actual move, the frozen pre-lift height.
            fresh.stamp = self.stamp
            if self.relocated:
                fresh.prehandling_floor = self.prehandling_floor
        return fresh

    def _sample_ride_height(self, stamp, height):
        self.ground_samples.append((stamp,height))
        while self.ground_samples and stamp-self.ground_samples[0][0]>RECOVERY.ride_height_history_ns:
            self.ground_samples.popleft()
        if (len(self.ground_samples)<RECOVERY.ride_height_min_samples
                or stamp-self.ground_samples[0][0]<RECOVERY.ride_height_min_span_ns):
            self.prehandling_floor=None
            return
        values=[z for _,z in self.ground_samples]
        center=median(values)
        self.prehandling_floor=center if median(abs(z-center) for z in values)<=RECOVERY.ride_height_max_mad_m else None

    def _back_at_ride_height(self, stamp, floor):
        """After external motion require a quiet return to the frozen measured floor height."""
        if not self.relocated:
            return True
        if (self.prehandling_floor is None or not floor['grounded']
                or abs(floor['height_error_m']-self.prehandling_floor)>RECOVERY.ride_height_band_m):
            self.return_heights.clear()
            return False
        self.return_heights.append((stamp,floor['height_error_m']))
        while self.return_heights and stamp-self.return_heights[0][0]>RECOVERY.return_history_ns:
            self.return_heights.popleft()
        zs=[z for _,z in self.return_heights]
        return (stamp-self.return_heights[0][0]>=RECOVERY.return_min_span_ns
                and max(zs)-min(zs)<=RECOVERY.return_max_height_range_m)

    def _external_slide(self, stamp, delta):
        if delta is None:
            self.motion_since=None
            self.net_motion=[0.,0.,0.]
            return False
        if self.motion_since is None:
            self.motion_since=stamp
        dx,dy,turn=delta
        yaw=self.net_motion[2]
        self.net_motion[0]+=math.cos(yaw)*dx-math.sin(yaw)*dy
        self.net_motion[1]+=math.sin(yaw)*dx+math.cos(yaw)*dy
        self.net_motion[2]+=turn
        return ((stamp-self.motion_since)*1.e-9>=RECOVERY.slide_min_duration_s
                and (math.hypot(*self.net_motion[:2])>=RECOVERY.slide_min_travel_m
                     or abs(self.net_motion[2])>=RECOVERY.slide_min_turn_rad))

    def _coherent_translation(self, stamp, dt, delta):
        """Read net translation in a common body frame, discounting one arbitrary VIO spike."""
        if delta is None:
            self.motion_window.clear()
            return False
        self.motion_window.append((stamp,dt,delta))
        while stamp-self.motion_window[0][0]>=RECOVERY.translation_window_ns:
            self.motion_window.popleft()
        # Compare all intervals in the first exposure's frame. Dropping the largest
        # translation makes a single native map revision insufficient to signal a slide.
        drop=max(range(len(self.motion_window)),key=lambda i:math.hypot(*self.motion_window[i][2][:2]))
        x=y=yaw=elapsed=0.
        for i,(_,span,(dx,dy,turn)) in enumerate(self.motion_window):
            if i!=drop:
                x+=math.cos(yaw)*dx-math.sin(yaw)*dy
                y+=math.sin(yaw)*dx+math.cos(yaw)*dy
                elapsed+=span
            yaw+=turn
        displacement=math.hypot(x,y)
        return (elapsed>=RECOVERY.translation_min_span_s
                and displacement>max(RECOVERY.translation_min_travel_m, RECOVERY.translation_min_speed_m_per_s*elapsed))

    def observe(self, stamp, raw, samples, floor):
        """Call before filtering this exposure. True starts a new local motion and path history."""
        previous,self.stamp=self.stamp,stamp
        dt=(stamp-previous)*1.e-9 if previous is not None else self.dt
        sensors_ok=(math.isfinite(dt) and MOTION.capture_period_min_ratio*self.dt<=dt
                    <=min(MOTION.max_capture_interval_s, MOTION.capture_period_max_ratio*self.dt) and bool(samples))
        prior_tick=previous
        for s in samples:
            tick=s['timestamp_ns']
            sensors_ok=sensors_ok and (prior_tick is None or 0<tick-prior_tick<=self.max_imu_gap_ns) and tick<=stamp
            sensors_ok=sensors_ok and all(map(math.isfinite, (*s['angular_velocity_rad_per_s'],*s['specific_force_m_per_s2'])))
            prior_tick=tick
        sensors_ok=sensors_ok and prior_tick is not None and stamp-prior_tick<=self.max_imu_gap_ns
        if not sensors_ok:
            self.fault='inconsistent_sensor_interval'
            self.state='fault'
        d=raw.get('delta')
        valid=raw.get('valid') and d is not None and len(d)==3 and all(map(math.isfinite,d)) and dt>0
        speed=math.hypot(*d[:2])/dt if valid else None
        yaw_rate=abs(d[2])/dt if valid else None
        gyro=max((math.hypot(*s['angular_velocity_rad_per_s']) for s in samples),default=math.inf)
        accel=max((abs(math.hypot(*s['specific_force_m_per_s2'])-9.80665) for s in samples),default=math.inf)
        parked=self.state in ('handling','reacquiring') or self.state=='waiting' and self.rested
        drifting=self._coherent_translation(stamp,dt,d if sensors_ok and valid and parked else None)
        still=bool(valid and speed<=RECOVERY.still_max_speed_m_per_s and not drifting
                   and yaw_rate<=RECOVERY.still_max_yaw_rate_rad_per_s and gyro<=RECOVERY.still_max_gyro_rad_per_s
                   and accel<=RECOVERY.still_max_force_error_m_per_s2)
        grounded=floor['grounded']
        if sensors_ok and grounded and not self.relocated:
            if self.state in ('driving','ramping'):
                self._sample_ride_height(stamp,floor['height_error_m'])
            elif self.state=='waiting' and still and self.prehandling_floor is None and self.ground_samples:
                # Use a few stationary samples to complete a short pre-stop history.
                prior=median(z for _,z in self.ground_samples)
                if abs(floor['height_error_m']-prior)<=RECOVERY.ride_height_band_m:
                    self._sample_ride_height(stamp,floor['height_error_m'])
        floor_height=floor['height_error_m']
        parked_departure=(self.state in ('waiting','handling','reacquiring') and floor_height is not None
                          and self.prehandling_floor is not None
                          and abs(floor_height-self.prehandling_floor)>RECOVERY.ride_height_band_m)
        elevated=floor_height is not None and (not grounded or parked_departure)
        self.elevated_since=(self.elevated_since if self.elevated_since is not None else stamp) if elevated else None
        elevated_long_enough=elevated and (stamp-self.elevated_since)*1.e-9>=RECOVERY.lift_min_duration_s
        self.lift_seen|=elevated_long_enough
        min_speed,max_speed = RECOVERY.slide_speed_range_m_per_s
        min_yaw,max_yaw = RECOVERY.slide_yaw_rate_range_rad_per_s
        sliding=(self.state=='reacquiring' or self.state=='waiting' and self.rested) and valid and (
            min_speed<speed<max_speed or min_yaw<yaw_rate<max_yaw)
        fast_slide=self._external_slide(stamp,d if sliding else None)
        moved=fast_slide or drifting and self.state in ('waiting','reacquiring')
        self.relocated|=bool(elevated_long_enough or moved)
        height_returned=self._back_at_ride_height(stamp,floor) and not parked_departure
        stable=bool(sensors_ok and grounded and still and height_returned)
        self.quiet_since=(self.quiet_since if self.quiet_since is not None else stamp) if stable else None
        quiet=(stamp-self.quiet_since)*1.e-9 if stable else 0.
        reset=False
        if self.state!='fault':
            if elevated_long_enough or moved:
                self.state='handling'
            elif not grounded and self.state in ('driving','ramping'):
                self.state='waiting'
                self.rested=False
                self.path_since=None
            elif self.state=='waiting':
                if quiet>=RECOVERY.waiting_rest_s:
                    self.rested=True
            if self.state=='handling' and quiet>=RECOVERY.handling_quiet_s:
                self.state='reacquiring'
                self.path_since=None
                self.previous_target=None
                self.latch_reason=None
                self.epoch+=1
                reset=True
        self.record=dict(state=self.state,epoch=self.epoch,reset_state=reset,resume=False,
                         floor=floor,raw_speed_m_per_s=speed,raw_yaw_rate_rad_per_s=yaw_rate,still=still,
                         coherent_translation=drifting,
                         prehandling_floor_m=self.prehandling_floor,lift_seen=self.lift_seen,relocated=self.relocated,
                         ride_height_returned=height_returned,
                         stable_s=quiet,sensor_interval_ok=sensors_ok,path_stable_s=0.,
                         speed_cap_m_per_s=None,fault=self.fault)
        return reset

    def command(self, decision, motion, fresh, point_count):
        """Apply the authorization, sustained path support and ramp to a normal planner decision."""
        r=self.record
        if motion['latched']:
            if self.latch_reason is None:
                self.latch_reason=motion['reason']
            if self.latch_reason not in ('insufficient_recovery_support','recovery_budget_exhausted'):
                self.state='fault'
                self.fault=self.latch_reason
        supported=fresh and motion['valid'] and decision['speed_m_per_s']>0.
        speed=decision['speed_m_per_s'] if supported else 0.
        steer=decision['steering_rad'] if supported else 0.
        if self.state in ('driving','ramping') and self.has_driven and not supported:
            self.state='waiting'
            self.rested=False
            self.path_since=None
            self.quiet_since=None
        if self.state in ('handling','fault') or not r['floor']['grounded'] or not r['ride_height_returned']:
            speed=steer=0.
            self.path_since=None
        elif self.state in ('waiting','reacquiring'):
            key=(decision['path_mode'],decision.get('boundary_side'))
            target=decision.get('target')
            confirms=(supported and point_count>=RECOVERY.min_path_points and r['still'] and target is not None)
            if confirms:
                if (self.path_since is None or key!=self.path_key
                        or abs(target[1]-self.previous_target)>RECOVERY.max_target_shift_m):
                    self.path_since=self.stamp
                self.path_key=key
                self.previous_target=target[1]
                r['path_stable_s']=(self.stamp-self.path_since)*1.e-9
            else:
                self.path_since=None
            if r['path_stable_s']>=RECOVERY.resume_stable_s and r['stable_s']>=RECOVERY.resume_stable_s:
                self.resume_stamp=self.stamp
                self.state='ramping'
                r['resume']=True
                self.lift_seen=False
                self.relocated=False
                self.return_heights.clear()
            else:
                speed=steer=0.
        if self.state=='ramping':
            cap=RECOVERY.ramp_start_speed_m_per_s + RECOVERY.ramp_accel_m_per_s2*(self.stamp-self.resume_stamp)*1.e-9
            if cap>=decision.get('cruise_speed_m_per_s',decision['speed_m_per_s']) and decision['speed_m_per_s']>0:
                self.state='driving'
            else:
                r['speed_cap_m_per_s']=cap
                speed=min(speed,cap)
        if speed>0:
            self.has_driven=True
        r.update(state=self.state,fault=self.fault)
        return speed,steer,r

    def expire_input(self):
        """An exposure that times out during the final decision cannot qualify a restart."""
        self.path_since=None
        if self.state in ('driving','ramping'):
            self.state='waiting'
            self.rested=False
        self.record.update(state=self.state,resume=False,path_stable_s=0.,speed_cap_m_per_s=None)
