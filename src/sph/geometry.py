"""Rotations and the rounded-box distance function shared by collisions, coupling and rendering."""

from __future__ import annotations

import math

import numpy as np


def rotation_matrix(degrees: tuple[float, float, float]) -> np.ndarray:
    """Rotation by ``degrees`` about x, then y, then z."""
    ax, ay, az = (math.radians(a) for a in degrees)
    cx, sx, cy, sy, cz, sz = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def rounded_box_sdf(local: np.ndarray, half_inner: float, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Signed distance to a rounded cube centred at the origin, and the outward normal (local frame)."""
    q = np.abs(local) - half_inner
    q_pos = np.maximum(q, 0.0)
    outside = np.linalg.norm(q_pos, axis=1)
    inside = np.minimum(q.max(axis=1), 0.0)
    dist = outside + inside - radius

    normal = np.zeros_like(local)
    out = outside > 1e-12
    normal[out] = q_pos[out] / outside[out, None]
    # Deep inside the inner box: leave through the nearest face.
    deep = ~out
    if np.any(deep):
        axis = np.argmax(q[deep], axis=1)
        normal[np.flatnonzero(deep), axis] = 1.0
    normal *= np.where(local < 0.0, -1.0, 1.0)
    return dist, normal
