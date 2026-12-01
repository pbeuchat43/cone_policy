# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
"""Reject near-field cone detections when the aligned depth shows continuous floor."""
import numpy as np

from .policy_parameters import PARAMS


def flat_floor_box(depth_mm, intrinsics, optical_up, box):
    """Return true only when the surrounding floor plane extends through the box.

    The camera may face sloped ground. The ring estimates a local plane in
    optical coordinates; its angle to the vehicle's up axis excludes walls.
    """
    cx,cy,w,h = box
    rows,cols = depth_mm.shape
    obs = PARAMS.observation
    offset = obs.floor_ring_offset
    if (min(w,h) < obs.floor_min_box_px or cx-offset*w < 0 or cy-offset*h < 0 or
            cx+offset*w > cols-1 or cy+offset*h > rows-1):
        return False

    def points(dx,dy):
        u = np.rint(cx+w*dx).astype(int)
        v = np.rint(cy+h*dy).astype(int)
        z = .001 * depth_mm[v,u]
        return np.column_stack(((u-intrinsics[2])*z/intrinsics[0],
                                (v-intrinsics[5])*z/intrinsics[4], z))[z>0]

    along = np.linspace(-obs.floor_ring_half_span, obs.floor_ring_half_span, obs.floor_samples_per_side)
    edge = np.full_like(along, offset)
    ring = points(np.r_[along,along,-edge,edge],np.r_[-edge,edge,along,along])
    if len(ring) < obs.floor_min_ring_samples:
        return False
    center = ring.mean(axis=0)
    _,_,axes = np.linalg.svd(ring-center,full_matrices=False)
    normal = axes[-1]
    if (abs(normal@optical_up) < obs.floor_min_up_cosine or
            np.max(np.abs((ring-center)@normal)) > obs.floor_max_ring_residual_m):
        return False
    # Check every pixel. A small or partly occluded cone may occupy just a
    # few pixels between samples in a detector box wider than the object.
    u = np.arange(int(np.ceil(cx-w/2)),int(cx+w/2)+1)
    v = np.arange(int(np.ceil(cy-h/2)),int(cy+h/2)+1)
    inside = depth_mm[v[0]:v[-1]+1,u[0]:u[-1]+1]
    if np.any(inside==0):
        return False
    dot = normal[0]*(u-intrinsics[2])/intrinsics[0] + normal[2]
    dot = dot + normal[1]*(v[:,None]-intrinsics[5])/intrinsics[4]
    return bool(np.max(np.abs(.001*inside*dot-center@normal)) <= obs.floor_max_box_residual_m)
