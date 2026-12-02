# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
"""The calibrated rigid pose from the camera housing IMU to the chassis."""
from math import isfinite
from numbers import Real

# Allow rounding of calibrated rotations when exported to a sensor message.
_RIGID_ATOL = 1e-4


def base_from_imu(transform, *, require_translation=False):
    """Return a validated copy. A rotation alone suffices for the gyro projection."""
    try:
        matrix = tuple(tuple(row) for row in transform)
    except TypeError as exc:
        raise ValueError("base_from_imu needs rows of real numbers") from exc
    size = len(matrix)
    if size not in (3, 4) or any(len(row) != size for row in matrix):
        raise ValueError("base_from_imu must be a 3x3 rotation or a 4x4 homogeneous transform")
    if size == 3 and require_translation:
        raise ValueError("base_from_imu needs a 4x4 transform with the IMU translation for pan compensation")
    if not all(isinstance(v, Real) and not isinstance(v, bool) and isfinite(v) for row in matrix for v in row):
        raise ValueError("base_from_imu must contain finite real numbers")
    matrix = tuple(tuple(map(float, row)) for row in matrix)
    rotation = matrix[:3]
    for i in range(3):
        for j in range(i, 3):
            dot = sum(row[i] * row[j] for row in rotation)
            if abs(dot - (1. if i == j else 0.)) > _RIGID_ATOL:
                raise ValueError("base_from_imu rotation must have orthonormal axes")
    a, b, c = rotation
    determinant = (a[0] * (b[1]*c[2] - b[2]*c[1]) - a[1] * (b[0]*c[2] - b[2]*c[0])
                   + a[2] * (b[0]*c[1] - b[1]*c[0]))
    if abs(determinant - 1.) > _RIGID_ATOL:
        raise ValueError("base_from_imu rotation must have determinant +1")
    if size == 4 and any(abs(x - y) > _RIGID_ATOL for x, y in zip(matrix[3], (0., 0., 0., 1.))):
        raise ValueError("base_from_imu homogeneous last row must be [0, 0, 0, 1]")
    return matrix
