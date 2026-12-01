# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
import math
import unittest
import numpy as np

from cone_policy.reposition_recovery import RepositionRecovery, estimate_floor
from cone_policy.motion_filter import MotionFilter


def depth_frame(z, tilt=0.):
    h,w=240,320
    k=[230.,0.,160.,0.,230.,120.,0.,0.,1.]
    c,s=math.cos(.35),math.sin(.35)
    T=np.array([[0.,-s,c,0.],[-1.,0.,0.,0.],[0.,-c,-s,.34],[0.,0.,0.,1.]])
    x,y=np.meshgrid((np.arange(w)-160)/230.,(np.arange(h)-120)/230.)
    zray=T[2,1]*y+T[2,2]
    forward=T[0,1]*y+T[0,2]
    distance=-(.34+z)/(zray-tilt*forward)
    return np.uint16(np.clip(distance*1000,0,65000)),k,T


class FloorTests(unittest.TestCase):
    def test_ground_raised_tilted_and_missing(self):
        ground=estimate_floor(*depth_frame(0))
        self.assertTrue(ground['grounded'])
        self.assertLess(abs(ground['height_error_m']),.002)
        high=estimate_floor(*depth_frame(.23))
        self.assertFalse(high['grounded'])
        self.assertAlmostEqual(high['height_error_m'],.23,places=2)
        self.assertFalse(estimate_floor(*depth_frame(.0,.21))['grounded'])
        d,k,t=depth_frame(.0)
        self.assertFalse(estimate_floor(d*0,k,t)['grounded'])


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.dt=.033333333
        self.stamp=2_000_000_000
        self.supervisor=RepositionRecovery(self.dt,200.)
        self.moved={'valid':True,'latched':False,'source':'native','reason':'consistent_native'}
        self.floor=dict(grounded=True,height_error_m=0.,tilt_deg=0.,support=80)
        self.path=dict(path_mode='single_boundary',boundary_side='left',target=[1.,0.],speed_m_per_s=1.,steering_rad=.1)

    def tick(self,speed=0.,floor=None,request=True,fresh=True,used=None,gyro_gap=False):
        self.stamp+=33_333_333
        raw=dict(valid=True,delta=[speed*self.dt,0.,0.])
        samples=[dict(timestamp_ns=self.stamp-i*5_000_000,angular_velocity_rad_per_s=[0.,0.,0.],
                      specific_force_m_per_s2=[0.,0.,9.80665]) for i in range(5,-1,-1)]
        action=self.supervisor.observe(self.stamp,raw,samples if not gyro_gap else [],floor or self.floor)
        decision=self.path if request else dict(speed_m_per_s=0.,steering_rad=0.,path_mode='none',target=None)
        v,_,record=self.supervisor.command(decision,used or self.moved,fresh,3)
        return action,v,record

    def watching(self):
        self.tick()
        for _ in range(16): self.tick(request=False)

    def test_stopped_held_then_fresh_one_row_resumes(self):
        self.watching()
        for _ in range(30):
            _,v,_=self.tick(speed=.0,floor=dict(grounded=False,height_error_m=.24,tilt_deg=0.,support=100))
            self.assertEqual(v,0.)
        samples=[self.tick() for _ in range(25)]
        self.assertEqual(sum(r[0] for r in samples),1)
        start=next(i for i,r in enumerate(samples) if r[1]>0)
        self.assertLess(start*self.dt,1.)
        self.assertGreater(start*self.dt,.2)
        self.assertLess(samples[start][1],.4)

    def test_ground_slide_and_motion_latch_remain_zero_until_reposition(self):
        self.watching()
        fail=dict(valid=False,latched=True,source='stop',reason='insufficient_recovery_support')
        for _ in range(45): self.assertEqual(self.tick(used=fail)[1],0.)
        for _ in range(20): self.assertEqual(self.tick(speed=.55,used=fail)[1],0.)
        for _ in range(20): self.assertEqual(self.tick(fresh=False)[1],0.)
        self.assertGreater([self.tick()[1] for _ in range(20)][-1],0.)

    def test_bad_sensor_clock_or_missing_gyro_cannot_be_cleared(self):
        self.watching()
        self.tick(gyro_gap=True)
        for _ in range(20): self.tick(speed=.5)
        for _ in range(20):
            reset,v,r=self.tick()
            self.assertFalse(reset)
            self.assertEqual(v,0.)
            self.assertEqual(r['state'],'fault')

    def test_one_vio_spike_does_not_clear_a_parked_latch(self):
        self.watching()
        fail=dict(valid=False,latched=True,source='stop',reason='insufficient_recovery_support')
        self.tick(used=fail,speed=2.)
        for _ in range(20):
            reset,v,_=self.tick(used=fail)
            self.assertFalse(reset)
            self.assertEqual(v,0.)

    def test_missing_floor_holds_at_start_and_while_parked_without_resetting_history(self):
        missing=dict(grounded=False,height_error_m=None,tilt_deg=None,support=0)
        self.assertEqual(self.tick(floor=missing)[1],0.)
        self.assertEqual(self.tick()[1],0.)
        for _ in range(25): self.tick()
        for _ in range(10): self.assertEqual(self.tick(floor=missing)[1],0.)
        for _ in range(20):
            reset,v,_=self.tick()
            self.assertFalse(reset)
        self.assertGreater(v,0.)

    def test_unrecognized_latch_requires_operator(self):
        self.watching()
        failure=dict(valid=False,latched=True,source='stop',reason='new_sensor_fault')
        self.assertEqual(self.tick(used=failure)[2]['state'],'fault')

    def test_stale_capture_breaks_consecutive_path_evidence(self):
        self.watching()
        for _ in range(6): self.tick()
        self.assertEqual(self.tick(fresh=False)[1],0.)
        for _ in range(7): self.assertEqual(self.tick()[1],0.)
        self.assertGreater([self.tick()[1] for _ in range(10)][-1],0.)

    def test_low_hover_cannot_replace_remembered_ride_height_and_setdown_tolerates_mount_bias(self):
        base=.012
        def floor(offset):
            return dict(height_error_m=base+offset,tilt_deg=0.,support=120,grounded=abs(base+offset)<=.032)
        for _ in range(24): self.tick(floor=floor(0.))
        for _ in range(18): self.tick(floor=floor(0.),request=False)
        for _ in range(20): self.assertEqual(self.tick(floor=floor(.24))[1],0.)
        # Per-frame absolute ground fit alone accepts this plateau.
        for _ in range(60):
            reset,v,r=self.tick(floor=floor(.019))
            self.assertEqual(v,0.)
            self.assertFalse(reset)
            self.assertAlmostEqual(r['prehandling_floor_m'],base)
        xs=[self.tick(floor=floor(.001)) for _ in range(30)]
        first=next(i for i,(_,v,_) in enumerate(xs) if v>0.)
        self.assertLess(first*self.dt,1.)

    def test_detected_lift_with_no_prior_ground_reference_stays_stopped(self):
        for _ in range(22): self.tick(floor=dict(grounded=False,height_error_m=.24,tilt_deg=0.,support=100))
        for _ in range(32):
            reset,v,r=self.tick()
            self.assertFalse(reset)
            self.assertEqual(v,0.)
            self.assertIsNone(r['prehandling_floor_m'])

    def test_unsettled_height_within_return_band_cannot_release(self):
        self.watching()
        for _ in range(15):
            self.tick(floor=dict(grounded=False,height_error_m=.24,tilt_deg=0.,support=140))
        for i in range(45):
            floor=dict(grounded=True,height_error_m=.0035*(-1)**i,tilt_deg=0.,support=140)
            reset,v,r=self.tick(floor=floor)
            self.assertFalse(reset)
            self.assertEqual(v,0.)
            self.assertFalse(r['ride_height_returned'])

    def test_shallow_lift_from_a_parked_car_is_detected_without_any_planar_vio_motion(self):
        self.watching()
        for _ in range(30):
            _,v,r=self.tick(floor=dict(grounded=True,height_error_m=.020,tilt_deg=0.,support=140))
            self.assertEqual(v,0.)
        self.assertTrue(r['lift_seen'])
        self.assertEqual(r['state'],'handling')
        self.assertGreater([self.tick()[1] for _ in range(30)][-1],0.)

    def test_slide_also_requires_return_to_measured_floor(self):
        self.watching()
        for _ in range(12): self.tick(speed=.55,request=False)
        self.assertTrue(self.supervisor.record['relocated'])
        for _ in range(45):
            _,v,r=self.tick(floor=dict(grounded=True,height_error_m=.019,tilt_deg=0.,support=140))
            self.assertEqual(v,0.)
        self.assertGreater([self.tick()[1] for _ in range(30)][-1],0.)

    def test_sustained_slow_slide_never_releases_and_stationary_car_then_restarts(self):
        self.watching()
        for _ in range(40):
            _,speed,r=self.tick(speed=.050)
            self.assertEqual(speed,0.)
        self.assertTrue(r['relocated'])
        samples=[self.tick() for _ in range(32)]
        self.assertEqual(sum(reset for reset,_,_ in samples),1)
        self.assertLess(next(i for i,(_,v,_) in enumerate(samples) if v>0.)*self.dt,1.)

    def test_zero_and_double_steps_keep_a_slow_slide_stopped(self):
        self.watching()
        for i in range(40):
            _,v,r=self.tick(speed=.1 if i%2 else 0.)
            self.assertEqual(v,0.)
        self.assertTrue(r['relocated'])

    def test_stationary_jitter_does_not_create_relocation(self):
        self.watching()
        for i in range(18):
            _,v,r=self.tick(speed=.022*(-1)**i)
            self.assertFalse(r['relocated'])
        self.assertGreater(v,0.)

    def test_filter_reanchors_without_rearming_an_already_initialized_native_tracker(self):
        f=MotionFilter(1/30,dict(base_from_imu=np.eye(4).tolist(),rate_hz=200),mode='screened')
        f.first_gravity_sequence=12; f.capture_sequence=85; f.mask_next_gravity_interval=True
        f.latched=True; f.speed=.6; f.stamp=1234; f.points=[[1.,0.]]
        f.reanchor()
        self.assertFalse(f.latched)
        self.assertIsNone(f.stamp)
        self.assertEqual(f.speed,0.)
        self.assertEqual(f.points,[])
        self.assertEqual((f.first_gravity_sequence,f.capture_sequence,f.mask_next_gravity_interval),(12,85,True))


if __name__=='__main__':
    unittest.main()
