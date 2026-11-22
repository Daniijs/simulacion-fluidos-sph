"""Boundary and obstacle collision resolution for active particles."""

from __future__ import annotations

import numpy as np

from sph.config import BoxObstacle, CylinderObstacle, SphereObstacle, TankBounds
from sph.particles import ParticleSystem


def resolve_tank_collisions(particles: ParticleSystem, tank: TankBounds) -> None:
    """Clamp particles inside the tank and apply wall restitution and tangential friction."""
    num = particles.count
    if num == 0:
        return

    pos = particles.positions[:num]
    vel = particles.velocities[:num]

    limits = (
        (tank.x_min, tank.x_max),
        (tank.y_min, tank.y_max),
        (tank.z_min, tank.z_max),
    )
    thickness = tank.wall_thickness
    restitution = tank.restitution
    friction = tank.friction

    for axis, (low, high) in enumerate(limits):
        tangent_axes = [a for a in (0, 1, 2) if a != axis]

        below = pos[:, axis] < low + thickness
        if np.any(below):
            pos[below, axis] = low + thickness
            vel[below, axis] *= -restitution
            for t_axis in tangent_axes:
                vel[below, t_axis] *= friction

        above = pos[:, axis] > high - thickness
        if np.any(above):
            pos[above, axis] = high - thickness
            vel[above, axis] *= -restitution
            for t_axis in tangent_axes:
                vel[above, t_axis] *= friction


def resolve_sphere_collision(particles: ParticleSystem, obstacle: SphereObstacle) -> None:
    """Project penetrating particles onto a sphere surface and reflect inward normal velocity."""
    num = particles.count
    if num == 0:
        return

    pos = particles.positions[:num]
    vel = particles.velocities[:num]
    center = np.asarray(obstacle.center, dtype=np.float32)

    rel_pos = pos - center
    dist = np.linalg.norm(rel_pos, axis=1)

    inside = dist < obstacle.radius
    if not np.any(inside):
        return

    normal = rel_pos[inside] / (dist[inside, np.newaxis] + 1e-9)
    pos[inside] = center + normal * (obstacle.radius + 1e-4)

    v_dot_n = np.sum(vel[inside] * normal, axis=1)
    approaching = v_dot_n < 0.0
    if not np.any(approaching):
        return

    hit_indices = np.flatnonzero(inside)[approaching]
    n = normal[approaching]
    v = vel[hit_indices]
    v_normal = v_dot_n[approaching, np.newaxis] * n
    v_tangent = v - v_normal
    vel[hit_indices] = v_tangent * obstacle.friction - v_normal * obstacle.restitution


def resolve_cylinder_collision(particles: ParticleSystem, obstacle: CylinderObstacle) -> None:
    """Resolve collisions against a vertical cylindrical pillar (side wall + top cap)."""
    num = particles.count
    if num == 0:
        return

    pos = particles.positions[:num]
    vel = particles.velocities[:num]

    dx = pos[:, 0] - obstacle.x
    dz = pos[:, 2] - obstacle.z
    radial_dist = np.sqrt(dx * dx + dz * dz)

    in_height = (pos[:, 1] >= obstacle.y_min) & (pos[:, 1] <= obstacle.y_max)
    inside = in_height & (radial_dist < obstacle.radius)
    if not np.any(inside):
        return

    indices = np.flatnonzero(inside)
    pen_side = obstacle.radius - radial_dist[indices]
    pen_top = obstacle.y_max - pos[indices, 1]

    hit_top = pen_top < pen_side
    if np.any(hit_top):
        top_idx = indices[hit_top]
        pos[top_idx, 1] = obstacle.y_max + 1e-4
        falling = vel[top_idx, 1] < 0.0
        if np.any(falling):
            fi = top_idx[falling]
            vel[fi, 1] *= -obstacle.restitution
            vel[fi, 0] *= obstacle.friction
            vel[fi, 2] *= obstacle.friction

    hit_side = ~hit_top
    if np.any(hit_side):
        side_idx = indices[hit_side]
        r_safe = radial_dist[side_idx] + 1e-9
        nx = dx[side_idx] / r_safe
        nz = dz[side_idx] / r_safe

        pos[side_idx, 0] = obstacle.x + nx * (obstacle.radius + 1e-4)
        pos[side_idx, 2] = obstacle.z + nz * (obstacle.radius + 1e-4)

        v_dot_n = vel[side_idx, 0] * nx + vel[side_idx, 2] * nz
        approaching = v_dot_n < 0.0
        if np.any(approaching):
            ai = side_idx[approaching]
            anx = nx[approaching]
            anz = nz[approaching]
            vn = v_dot_n[approaching]
            vx = vel[ai, 0]
            vz = vel[ai, 2]

            vn_x, vn_z = vn * anx, vn * anz
            vt_x, vt_z = vx - vn_x, vz - vn_z

            vel[ai, 0] = vt_x * obstacle.friction - vn_x * obstacle.restitution
            vel[ai, 2] = vt_z * obstacle.friction - vn_z * obstacle.restitution
            vel[ai, 1] *= obstacle.friction


def resolve_box_collision(particles: ParticleSystem, obstacle: BoxObstacle) -> None:
    """Resolve collisions against a solid axis-aligned box by projecting to the nearest face."""
    num = particles.count
    if num == 0:
        return

    pos = particles.positions[:num]
    vel = particles.velocities[:num]
    bmin = np.asarray(obstacle.min_corner, dtype=np.float32)
    bmax = np.asarray(obstacle.max_corner, dtype=np.float32)

    inside = np.all((pos >= bmin) & (pos <= bmax), axis=1)
    if not np.any(inside):
        return

    indices = np.flatnonzero(inside)
    p = pos[indices]

    # Penetration depth to each of the 6 faces: [x_min, x_max, y_min, y_max, z_min, z_max].
    depths = np.stack(
        [
            p[:, 0] - bmin[0],
            bmax[0] - p[:, 0],
            p[:, 1] - bmin[1],
            bmax[1] - p[:, 1],
            p[:, 2] - bmin[2],
            bmax[2] - p[:, 2],
        ],
        axis=1,
    )
    nearest_face = np.argmin(depths, axis=1)

    for face_id in range(6):
        mask = nearest_face == face_id
        if not np.any(mask):
            continue
        fi = indices[mask]
        axis = face_id // 2
        is_max = (face_id % 2) == 1
        tangent_axes = [a for a in (0, 1, 2) if a != axis]

        if is_max:
            pos[fi, axis] = bmax[axis] + 1e-4
            approaching = vel[fi, axis] < 0.0
        else:
            pos[fi, axis] = bmin[axis] - 1e-4
            approaching = vel[fi, axis] > 0.0

        if np.any(approaching):
            ai = fi[approaching]
            vel[ai, axis] *= -obstacle.restitution
            for t_axis in tangent_axes:
                vel[ai, t_axis] *= obstacle.friction
