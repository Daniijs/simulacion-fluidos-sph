"""Rigid ice cubes, two-way coupled with the fluid.

Each cube is a rounded box: an inner box swept by a sphere of radius ``r``,
whose signed distance is

    d(p) = | max(q, 0) | + min(max(q_x, q_y, q_z), 0) - r,    q = |p_local| - b

with ``b`` the inner half-size. That one function answers every question the
solver asks: is a fluid particle inside the cube, and which way is out; does
another cube touch it; where is its surface for rendering.

Coupling with the fluid is momentum-conserving by construction. When the
fluid's collision step pushes a particle out of a cube by ``dx``, the particle
gains momentum ``m dx / dt``; the cube receives the opposite impulse, applied
at the particle, so it also turns. Summed over every particle that touches the
cube, these impulses are buoyancy, drag and splash loads without modelling any
of them separately: a cube of ice (917 kg/m^3) floats in water because the
liquid pushed out from under it each substep outweighs it.

Contacts between cubes, the glass and the floor use the cube's sample points
(corners, edge midpoints and face centres of the inner box, each a sphere of
radius ``r``) with a few Jacobi iterations of position projection and
velocity impulses with restitution and Coulomb friction.
"""

from __future__ import annotations

import math

import numpy as np

from sph.config import IceCubeConfig, SimulationConfig, TumblerConfig
from sph.geometry import rotation_matrix, rounded_box_sdf
from sph.particles import ParticleSystem


def _sample_points(half_inner: float) -> np.ndarray:
    """Corners, edge midpoints and face centres of the inner box (26 points)."""
    g = np.array([-1.0, 0.0, 1.0])
    pts = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3)
    pts = pts[np.any(pts != 0.0, axis=1)]
    return pts * half_inner


class RigidCube:
    """State of one ice cube: pose, momentum and the impulses gathered this substep."""

    def __init__(self, config: IceCubeConfig) -> None:
        self.config = config
        self.size = config.size
        self.radius = config.rounding * config.size
        self.half_inner = 0.5 * config.size - self.radius
        self.mass = config.density * config.size**3
        self.inertia = self.mass * config.size**2 / 6.0  # solid cube, isotropic
        self.center = np.asarray(config.center, dtype=np.float64)
        self.rotation = rotation_matrix(config.rotation)
        self.velocity = np.zeros(3)
        self.angular_velocity = np.zeros(3)
        self.released = config.release_time <= 0.0
        if self.released:
            self.velocity = np.asarray(config.velocity, dtype=np.float64)
            self.angular_velocity = np.asarray(config.angular_velocity, dtype=np.float64)
        self.samples = _sample_points(self.half_inner)
        self.bounding_radius = math.sqrt(3.0) * self.half_inner + self.radius
        self.impulse = np.zeros(3)
        self.angular_impulse = np.zeros(3)

    def sdf(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Signed distance of world ``points`` to the cube and the outward world normal."""
        local = (points - self.center) @ self.rotation
        dist, normal = rounded_box_sdf(local, self.half_inner, self.radius)
        return dist, normal @ self.rotation.T

    def world_samples(self) -> np.ndarray:
        return self.center + self.samples @ self.rotation.T

    def point_velocity(self, points: np.ndarray) -> np.ndarray:
        return self.velocity + np.cross(self.angular_velocity, points - self.center)

    def pose(self) -> np.ndarray:
        """``(4, 3)``: centre, then the three rows of the rotation matrix."""
        return np.vstack([self.center, self.rotation])


FILM_GRID = 5  # points per face edge where film pressure is evaluated


class RigidBodySystem:
    """Advances the ice cubes and exchanges momentum with the fluid."""

    def __init__(self, config: SimulationConfig, iterations: int = 8) -> None:
        self.config = config
        self.bodies = [RigidCube(c) for c in config.ice]
        self.iterations = iterations
        self.restitution = 0.15
        # Face-centred grid on the unit cube, for the pressure of thin films.
        c = (np.arange(FILM_GRID) + 0.5) / FILM_GRID - 0.5
        u, v = (g.ravel() for g in np.meshgrid(c, c, indexing="ij"))
        faces = [(axis, sign) for axis in range(3) for sign in (-1.0, 1.0)]
        self._film_points = np.concatenate([np.insert(np.stack([u, v], 1), a, 0.5 * s, axis=1) for a, s in faces])
        self._film_normals = np.repeat([s * np.eye(3)[a] for a, s in faces], FILM_GRID**2, axis=0)
        self.friction = 0.4
        self.linear_damping = 0.2  # 1/s; air and the fluid's unresolved viscous drag
        self.angular_damping = 1.0

    def __len__(self) -> int:
        return len(self.bodies)

    def poses(self) -> np.ndarray:
        return np.stack([b.pose() for b in self.bodies]) if self.bodies else np.zeros((0, 4, 3))

    # ----------------------------------------------------------------- dynamics
    def step(self, dt: float, time: float) -> None:
        """Integrate free motion over ``dt`` (starting at ``time``) and resolve contacts."""
        g = np.asarray(self.config.gravity, dtype=np.float64)
        for body in self.bodies:
            if not body.released:
                if time + dt < body.config.release_time:
                    continue
                body.released = True
                body.velocity = np.asarray(body.config.velocity, dtype=np.float64)
                body.angular_velocity = np.asarray(body.config.angular_velocity, dtype=np.float64)
            body.velocity = (body.velocity + g * dt) * math.exp(-self.linear_damping * dt)
            body.angular_velocity *= math.exp(-self.angular_damping * dt)
            body.center = body.center + body.velocity * dt
            body.rotation = _rotate(body.rotation, body.angular_velocity * dt)
        for _ in range(self.iterations):
            self._resolve_contacts()

    def apply_fluid_impulses(self) -> None:
        """Turn the impulses the fluid exerted this substep into velocity changes."""
        for body in self.bodies:
            if body.released:
                body.velocity += body.impulse / body.mass
                body.angular_velocity += body.angular_impulse / body.inertia
            body.impulse[:] = 0.0
            body.angular_impulse[:] = 0.0

    # ------------------------------------------------------------ fluid coupling
    def collide_particles(self, particles: ParticleSystem, dt: float, margin: float = 0.0) -> None:
        """Push fluid particles out of every cube and book the reaction on the cube."""
        num = particles.count
        if num == 0 or not self.bodies:
            return
        pos = particles.positions[:num]
        for body in self.bodies:
            near = np.flatnonzero(
                np.sum((pos - body.center.astype(np.float32)) ** 2, axis=1) < (body.bounding_radius + margin) ** 2
            )
            if near.size == 0:
                continue
            p = pos[near].astype(np.float64)
            dist, normal = body.sdf(p)
            inside = dist < margin
            if not np.any(inside):
                continue
            idx = near[inside]
            shift = normal[inside] * (margin - dist[inside])[:, None]
            pos[idx] += shift.astype(np.float32)
            if body.released:
                m = particles.masses[idx].astype(np.float64)[:, None]
                j = -m * shift / dt  # impulse on the cube, opposite to the particles'
                body.impulse += j.sum(axis=0)
                body.angular_impulse += np.cross(p[inside] - body.center, j).sum(axis=0)

    def film_pressure(self, particles: ParticleSystem, dt: float) -> None:
        """Pressure of the liquid film between a cube and the solid it rests on.

        The film is far thinner than a particle, so the solver sees nothing under
        a cube lying flat on the glass and it would stay glued there however deep
        the drink. Where the gap is under one spacing the film gets the
        hydrostatic pressure of the surrounding pool.
        """
        glass, num = self.config.glass, particles.count
        if glass is None or num == 0:
            return
        pos, vel = particles.positions[:num], particles.velocities[:num]
        in_glass = np.hypot(pos[:, 0] - glass.x, pos[:, 2] - glass.z) < glass.inner_radius
        pool = in_glass & (pos[:, 1] < glass.rim) & (np.einsum("ij,ij->i", vel, vel) < 0.6**2)
        if np.count_nonzero(pool) < 50:
            return
        # A pool's particles are spread evenly in height: twice the median depth.
        level = glass.base_top + 2.0 * (float(np.median(pos[pool, 1])) - glass.base_top)
        gravity = -self.config.gravity[1]
        gap_max = self.config.fluid.particle_spacing
        for body in self.bodies:
            if not body.released:
                continue
            points = body.center + self._film_points * body.size @ body.rotation.T
            normals = self._film_normals @ body.rotation.T
            radial = points - (glass.x, 0.0, glass.z)
            radial[:, 1] = 0.0
            rho = np.linalg.norm(radial, axis=1)
            facing_wall = np.einsum("ij,ij->i", normals, radial) > 0.5 * rho
            narrow = (normals[:, 1] < -0.5) & (points[:, 1] - glass.base_top < gap_max)
            narrow |= facing_wall & (glass.inner_radius - rho < gap_max)
            for other in self.bodies:
                if other is not body:
                    narrow |= other.sdf(points)[0] < gap_max
            depth = np.where(narrow, np.maximum(level - points[:, 1], 0.0), 0.0)
            area = body.size**2 / FILM_GRID**2
            j = -(self.config.fluid.rest_density * gravity * depth * area * dt)[:, None] * normals
            body.impulse += j.sum(axis=0)
            body.angular_impulse += np.cross(points - body.center, j).sum(axis=0)

    # ----------------------------------------------------------------- contacts
    def _resolve_contacts(self) -> None:
        for a, body in enumerate(self.bodies):
            if not body.released:
                continue
            pts = body.world_samples()
            r = body.radius
            contacts: list[tuple[np.ndarray, np.ndarray, np.ndarray, RigidCube | None]] = []
            if self.config.glass is not None:
                contacts.extend(_glass_contacts(pts, r, self.config.glass))
            contacts.extend(_tank_contacts(pts, r, self.config.tank))
            for b, other in enumerate(self.bodies):
                if b == a or np.linalg.norm(other.center - body.center) > body.bounding_radius + other.bounding_radius:
                    continue
                dist, normal = other.sdf(pts)
                hit = dist < r
                if np.any(hit):
                    contacts.append((pts[hit], normal[hit], r - dist[hit], other))
            for points, normals, depth, other in contacts:
                _solve_contact(body, other, points, normals, depth, self.restitution, self.friction)


def _rotate(rotation: np.ndarray, rotvec: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-12:
        return rotation
    k = rotvec / angle
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    step = np.eye(3) + math.sin(angle) * kx + (1 - math.cos(angle)) * kx @ kx
    r = step @ rotation
    u, _, vt = np.linalg.svd(r)  # keep it orthonormal
    return u @ vt


def _glass_contacts(pts: np.ndarray, r: float, glass: TumblerConfig):
    rel = pts[:, [0, 2]] - np.array([glass.x, glass.z])
    rho = np.linalg.norm(rel, axis=1)
    out = []
    inside = (rho < glass.inner_radius + r) & (pts[:, 1] < glass.rim + r)
    wall = inside & (rho + r > glass.inner_radius) & (pts[:, 1] > glass.base_top)
    if np.any(wall):
        radial = rel[wall] / np.maximum(rho[wall], 1e-9)[:, None]
        n = np.zeros((int(wall.sum()), 3))
        n[:, 0], n[:, 2] = -radial[:, 0], -radial[:, 1]
        out.append((pts[wall], n, rho[wall] + r - glass.inner_radius, None))
    base = (rho < glass.inner_radius) & (pts[:, 1] - r < glass.base_top)
    if np.any(base):
        n = np.tile([0.0, 1.0, 0.0], (int(base.sum()), 1))
        out.append((pts[base], n, glass.base_top - (pts[base, 1] - r), None))
    return out


def _tank_contacts(pts: np.ndarray, r: float, tank):
    out = []
    for axis, (lo, hi) in enumerate(((tank.x_min, tank.x_max), (tank.y_min, tank.y_max), (tank.z_min, tank.z_max))):
        for bound, sign in ((lo, 1.0), (hi, -1.0)):
            depth = sign * (bound - pts[:, axis]) + r
            hit = depth > 0
            if np.any(hit):
                n = np.zeros((int(hit.sum()), 3))
                n[:, axis] = sign
                out.append((pts[hit], n, depth[hit], None))
    return out


def _solve_contact(body, other, points, normals, depth, restitution, friction) -> None:
    """One Jacobi pass over a batch of contacts: separate the bodies and stop them approaching."""
    k = len(points)
    other_dynamic = other is not None and other.released
    inv_m_a, inv_i_a = 1.0 / body.mass, 1.0 / body.inertia
    inv_m_b, inv_i_b = (1.0 / other.mass, 1.0 / other.inertia) if other_dynamic else (0.0, 0.0)
    share_a = inv_m_a / (inv_m_a + inv_m_b)

    # Position projection along the deepest contact, split by inverse mass.
    deepest = int(np.argmax(depth))
    push = normals[deepest] * depth[deepest] * 0.8
    body.center = body.center + push * share_a
    if other_dynamic:
        other.center = other.center - push * (1.0 - share_a)

    ra = points - body.center
    v_rel = body.point_velocity(points)
    if other_dynamic:
        rb = points - other.center
        v_rel = v_rel - other.point_velocity(points)
    vn = np.einsum("ij,ij->i", v_rel, normals)
    approaching = vn < 0.0
    if not np.any(approaching):
        return
    n = normals[approaching]
    ra_n = np.cross(ra[approaching], n)
    k_eff = inv_m_a + inv_i_a * np.einsum("ij,ij->i", ra_n, ra_n)
    if other_dynamic:
        rb_n = np.cross(rb[approaching], n)
        k_eff += inv_m_b + inv_i_b * np.einsum("ij,ij->i", rb_n, rb_n)
    jn = -(1.0 + restitution) * vn[approaching] / k_eff / k  # Jacobi: share the batch

    vt = v_rel[approaching] - vn[approaching, None] * n
    vt_norm = np.linalg.norm(vt, axis=1)
    t_dir = vt / np.maximum(vt_norm, 1e-12)[:, None]
    jt = np.minimum(friction * jn, vt_norm / k_eff / k)
    impulse = jn[:, None] * n - jt[:, None] * t_dir

    body.velocity = body.velocity + impulse.sum(axis=0) * inv_m_a
    body.angular_velocity = body.angular_velocity + np.cross(ra[approaching], impulse).sum(axis=0) * inv_i_a
    if other_dynamic:
        other.velocity = other.velocity - impulse.sum(axis=0) * inv_m_b
        other.angular_velocity = other.angular_velocity - np.cross(rb[approaching], impulse).sum(axis=0) * inv_i_b
