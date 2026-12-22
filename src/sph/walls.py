"""Solid boundaries that the density constraint can feel.

Clamping particles at a surface keeps them out of a solid, but the solver does
not know the solid is there: a particle at a wall is missing half of its
neighbours, looks under-dense, and more fluid crowds in. The crowded layer makes
a submerged body displace too little fluid, so ice that should float sinks.

Here every solid contributes the part of the kernel that lies inside it, as if
it were filled with fluid at rest density. Locally the surface is a plane at
distance ``d``, so both integrals are closed-form polynomials:

    f(d) = int_{solid} W_poly6 dV            (0.5 at the surface, 0 at d = h)
    A(d) = | int_{solid} grad W_spiky dV |   (towards the solid)

The solid mirrors the particle's own multiplier, giving the correction
``dx = 2 lambda A``. Since ``int_0^h 2 A dd = 1``, a fluid at pressure ``p``
pushes on the solid with exactly ``p`` per unit area; the opposite impulse goes
to the rigid body, and buoyancy follows without being modelled separately.

The plane is a good model for the tank and the glass, but near the edges of an
ice cube it counts solid that is not there. Cubes use :class:`CubeKernelMap`,
the same two integrals over the actual rounded box, tabulated once by FFT.

The kernel's finite reach still makes a small body look larger than it is: the
buoyant force on a cube held still came out 21-26 % too high, whatever the number
of iterations or substeps. The fluid therefore sees each cube ``CUBE_INSET``
particle spacings smaller on every side. The value was fitted on a 20 mm cube at
2.5 mm spacing and leaves the force within about 7 % of Archimedes' there, and
equally for a 28 mm cube and for 2 mm spacing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from sph.config import SimulationConfig
from sph.geometry import rounded_box_sdf

if TYPE_CHECKING:
    from sph.rigid import RigidBodySystem, RigidCube


def solid_fraction(d: np.ndarray, h: float) -> np.ndarray:
    """Integral of the Poly6 kernel over the half-space beyond a plane at distance ``d``."""
    x = np.clip(np.asarray(d, dtype=np.float64) / h, 0.0, 1.0)
    primitive = x - 4 * x**3 / 3 + 6 * x**5 / 5 - 4 * x**7 / 7 + x**9 / 9
    return 315.0 / 256.0 * (128.0 / 315.0 - primitive)


def solid_gradient(d: np.ndarray, h: float) -> np.ndarray:
    """Magnitude of the Spiky-gradient integral over that half-space (1/m)."""
    u = np.clip(1.0 - np.asarray(d, dtype=np.float64) / h, 0.0, 1.0)
    return 30.0 / h * (u**4 / 4 - u**5 / 5)


CUBE_INSET = 0.3


class CubeKernelMap:
    """Kernel integrals over a rounded cube, tabulated in its local frame."""

    def __init__(self, half_inner: float, radius: float, h: float, cells_per_h: int = 8) -> None:
        self.dx = h / cells_per_h
        self.n = int(np.ceil((half_inner + radius + h) / self.dx)) + 2  # nodes at -n..n
        axis = self.dx * np.arange(-self.n, self.n + 1)
        grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
        dist, _ = rounded_box_sdf(grid.reshape(-1, 3), half_inner, radius)
        solid = np.clip(0.5 - dist / self.dx, 0.0, 1.0).reshape(grid.shape[:3])  # antialiased occupancy

        k = self.dx * np.arange(-cells_per_h, cells_per_h + 1)
        offset = np.stack(np.meshgrid(k, k, k, indexing="ij"), axis=-1)
        r = np.linalg.norm(offset, axis=-1)
        poly6 = np.clip(h * h - r * r, 0.0, None) ** 3
        # grad_i W(x_i - x_b) for a solid point at x_b = x_i - offset
        spiky = -np.where(r > 0, np.clip(h - r, 0.0, None) ** 2 / np.maximum(r, 1e-30), 0.0)[..., None] * offset
        spiky *= 45.0 / (np.pi * h**6) * self.dx**3

        shape = [solid.shape[0] + len(k) - 1] * 3
        solid_hat = np.fft.rfftn(solid, shape, axes=(0, 1, 2))
        crop = (slice(cells_per_h, cells_per_h + solid.shape[0]),) * 3

        def convolve(kernel: np.ndarray) -> np.ndarray:
            return np.fft.irfftn(solid_hat * np.fft.rfftn(kernel, shape, axes=(0, 1, 2)), shape, axes=(0, 1, 2))[crop]

        fields = [convolve(poly6 / poly6.sum())] + [convolve(spiky[..., a]) for a in range(3)]
        self.table = np.stack(fields, axis=-1)

    def __call__(self, local: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Trilinear lookup: ``(fraction, gradient)`` at points in the cube's frame."""
        u = np.clip(local / self.dx + self.n, 0.0, 2 * self.n - 1e-9)
        base = u.astype(np.int64)
        f = u - base
        out = np.zeros((len(local), 4))
        for cx in (0, 1):
            for cy in (0, 1):
                for cz in (0, 1):
                    w = (f[:, 0] if cx else 1 - f[:, 0]) * (f[:, 1] if cy else 1 - f[:, 1])
                    w = w * (f[:, 2] if cz else 1 - f[:, 2])
                    out += w[:, None] * self.table[base[:, 0] + cx, base[:, 1] + cy, base[:, 2] + cz]
        return out[:, 0], out[:, 1:]


class SolidBoundary:
    """Evaluates the glass, the tank and the ice cubes around the fluid particles."""

    def __init__(self, config: SimulationConfig, rigid: RigidBodySystem | None = None) -> None:
        self.config = config
        self.h = config.fluid.smoothing_radius
        self.rigid = rigid
        self.inset = CUBE_INSET * config.fluid.particle_spacing
        self._bodies: list[tuple[RigidCube, np.ndarray, np.ndarray]] = []
        self._maps: dict[tuple[float, float], CubeKernelMap] = {}  # one per cube shape

    def evaluate(self, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return each particle's solid kernel fraction and the gradient vector towards the solids."""
        self._pos = pos
        self._bodies = []
        fraction = np.zeros(len(pos))
        gradient = np.zeros((len(pos), 3))

        def add(idx: np.ndarray, dist: np.ndarray, normal: np.ndarray) -> None:
            g = -solid_gradient(dist, self.h)[:, None] * normal
            fraction[idx] += solid_fraction(dist, self.h)
            gradient[idx] += g

        tank, w = self.config.tank, self.config.tank.wall_thickness
        for axis in range(3):
            for bound, sign in ((tank.min_corner[axis] + w, 1.0), (tank.max_corner[axis] - w, -1.0)):
                dist = sign * (pos[:, axis] - bound)
                idx = np.flatnonzero(dist < self.h)
                if idx.size:
                    normal = np.zeros(3)
                    normal[axis] = sign
                    add(idx, dist[idx], normal)

        glass = self.config.glass
        if glass is not None:
            dx, dz = pos[:, 0] - glass.x, pos[:, 2] - glass.z
            rho = np.hypot(dx, dz)
            inside = (rho < glass.inner_radius + 0.5 * glass.wall) & (pos[:, 1] < glass.rim)
            idx = np.flatnonzero(inside & (glass.inner_radius - rho < self.h) & (pos[:, 1] > glass.base_top - self.h))
            if idx.size:
                normal = np.stack([-dx[idx], np.zeros(idx.size), -dz[idx]], axis=1) / rho[idx, None]
                add(idx, glass.inner_radius - rho[idx], normal)
            idx = np.flatnonzero(inside & (np.abs(pos[:, 1] - glass.base_top) < self.h))
            if idx.size:
                add(idx, pos[idx, 1] - glass.base_top, np.array([0.0, 1.0, 0.0]))

        for body in self.rigid.bodies if self.rigid is not None else ():
            near = np.flatnonzero(np.sum((pos - body.center) ** 2, axis=1) < (body.bounding_radius + self.h) ** 2)
            if near.size == 0:
                continue
            radius = max(body.radius - self.inset, 0.0)
            shape = (body.half_inner + body.radius - self.inset - radius, radius)
            if shape not in self._maps:
                self._maps[shape] = CubeKernelMap(*shape, self.h)
            f, g = self._maps[shape]((pos[near] - body.center) @ body.rotation)
            touching = f > 1e-6
            if np.any(touching):
                idx, g = near[touching], g[touching] @ body.rotation.T
                fraction[idx] += f[touching]
                gradient[idx] += g
                self._bodies.append((body, idx, g))
        return fraction, gradient

    def react(self, lam: np.ndarray, masses: np.ndarray, dt: float) -> None:
        """Give every cube the impulse opposite to the one its surface gave the fluid."""
        for body, idx, g in self._bodies:
            if body.released:
                j = -(2.0 * masses[idx] * lam[idx] / dt)[:, None] * g
                body.impulse += j.sum(axis=0)
                body.angular_impulse += np.cross(self._pos[idx] - body.center, j).sum(axis=0)
