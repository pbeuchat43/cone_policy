# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
"""Convert a matched spatial detector result to a cone observation for the planner."""
import math

from .cone_geometry import flat_floor_box
from .policy_parameters import PARAMS


def admit_cone(*, class_id, valid, optical_xyz_m, box_xywh, score, depth_mm, intrinsics,
               base_from_camera, evidence=None):
    """Return (forward, left) metres, or None. The depth raster is registered to RGB.

    intrinsics is the row-major RGB 3x3 calibration. base_from_camera is the
    4x4 optical-to-chassis transform at exposure, including commanded camera pan.
    box_xywh gives the RGB box centre and dimensions in pixels.
    """
    obs = PARAMS.observation
    if class_id != obs.class_id or not valid:
        return None
    x, y, h, _ = base_from_camera @ [*optical_xyz_m, 1.]
    if not (all(map(math.isfinite, (x, y, h))) and x > obs.min_forward_m
            and obs.min_height_m <= h <= obs.max_height_m):
        return None
    z = optical_xyz_m[2]
    floor = bool(z <= obs.floor_check_max_depth_m and h <= obs.floor_check_max_height_m and
                 flat_floor_box(depth_mm, intrinsics, base_from_camera[2, :3], box_xywh))
    if evidence is not None:
        evidence.append(dict(xyz_m=[x, y, h], score=score, flat_floor=floor,
                             bbox_xywh=list(box_xywh), optical_depth_m=z))
    return None if floor else [x, y]
