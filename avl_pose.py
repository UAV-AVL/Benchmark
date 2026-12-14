"""Explicit camera poses for the released AnyVisLoc attitude convention.

Only NumPy is required. Legacy NPZ pose fields are never modified.
"""

import numpy as np


def make_enu_poses(xyz, euler_deg):
    """Return camera-to-ENU and ENU-to-camera 4x4 transforms in float64.

    ``xyz`` uses the released east/south/up coordinates. ``euler_deg`` is
    [roll, tilt, yaw] in degrees, with tilt measured from nadir and yaw
    clockwise from map north. The released photogrammetric attitude uses
    R_c2enu = Rz(-yaw) @ Rx(tilt) @ Ry(roll) @ diag(1, -1, -1).
    These angles must not be interpreted as a generic ZYX OpenCV rotation
    or as raw DJI gimbal Euler angles.

    ENU is the local projected-map east/north/up frame, not a new geodetic
    datum. Camera axes are OpenCV right/down/forward. This conversion does
    not correct the existing height/DSM datum limitations.
    """
    position = np.asarray(xyz, dtype=np.float64)
    angles = np.asarray(euler_deg, dtype=np.float64)
    if position.shape != (3,) or angles.shape != (3,):
        raise ValueError("xyz and euler_deg must each have shape (3,)")
    if not np.isfinite(position).all() or not np.isfinite(angles).all():
        raise ValueError("xyz and euler_deg must contain finite values")

    roll, tilt, yaw = np.deg2rad(angles)
    cr, sr = np.cos(roll), np.sin(roll)
    ct, st = np.cos(tilt), np.sin(tilt)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, ct, -st], [0.0, st, ct]])
    Ry = np.array([[cr, 0.0, sr], [0.0, 1.0, 0.0], [-sr, 0.0, cr]])
    rotation = Rz @ Rx @ Ry @ np.diag([1.0, -1.0, -1.0])
    center = position * np.array([1.0, -1.0, 1.0])

    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = rotation
    c2w[:3, 3] = center
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = rotation.T
    w2c[:3, 3] = -rotation.T @ center
    return c2w, w2c
