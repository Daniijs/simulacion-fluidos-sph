"""Position Based Fluids (Macklin & Müller, SIGGRAPH 2013).

Instead of turning density errors into pressure forces (as WCSPH does), PBF
enforces a *density constraint* per particle directly on positions:

    C_i = rho_i / rho_0 - 1 <= 0

Each substep predicts positions under gravity, then runs a few Jacobi
iterations that solve for a Lagrange multiplier ``lambda_i`` per particle and
move particles by

    dx_i = 1/rho_0 * sum_j m_j (lambda_i + lambda_j + s_corr) grad W_spiky(x_i - x_j)

The constraint is unilateral (only compression is corrected), the artificial
pressure term ``s_corr`` prevents particle clustering at the free surface, and
XSPH velocity smoothing adds a small coherent viscosity. The scheme is
unconditionally stable, so it can take ~4 substeps per frame where WCSPH needs
~15-20, and it keeps the fluid close to incompressible.

``PBFSolver`` is the NumPy reference implementation; ``NumbaPBFSolver``
(in this module) runs the same equations through compiled kernels.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from sph.config import FluidConfig, PBFConfig
from sph.particles import ParticleSystem
from sph.solver import SPHKernels, scatter_pairs
from sph.spatial_hash import SpatialHashGrid
from sph.walls import SolidBoundary


class PBFSolver(SPHKernels):
    """Position Based Fluids solver (pure NumPy)."""

    def __init__(self, config: FluidConfig, pbf: PBFConfig) -> None:
        super().__init__(config)
        self.pbf = pbf
        self.grid = SpatialHashGrid(self.h)

        # Scale-free constants: the relaxation and s_corr strength are expressed
        # relative to the constraint-gradient norm of a particle in a full lattice.
        self.gradient_norm = self._reference_gradient_norm()
        self.epsilon = pbf.relaxation * self.gradient_norm
        self.scorr_k = pbf.scorr_k / self.gradient_norm
        self.scorr_w = float(self.poly6(np.array([(pbf.scorr_dq * self.h) ** 2]))[0])

    def _reference_gradient_norm(self) -> float:
        s = self.config.particle_spacing
        k = int(np.ceil(self.h / s))
        axis = s * np.arange(-k, k + 1)
        lattice = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
        r = np.linalg.norm(lattice, axis=1)
        near = (r > 0) & (r < self.h)
        grads = self.config.particle_mass / self.rest_density * self.spiky_gradient(lattice[near], r[near])
        return float(np.sum(grads * grads) + np.sum(grads.sum(axis=0) ** 2))

    # ------------------------------------------------------------- one Jacobi pass
    def density_and_delta(
        self, pos: np.ndarray, masses: np.ndarray, solid: tuple[np.ndarray, np.ndarray] | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the density, the position correction and the multipliers for one iteration.

        ``solid`` is the ``(fraction, gradient)`` contribution of :class:`sph.walls.SolidBoundary`.
        """
        num = len(pos)
        fraction, solid_grad = solid if solid is not None else (np.zeros(num), np.zeros((num, 3)))
        self.grid.update(pos)
        i, j, r_ij, r2 = self.grid.find_pairs(self.h)
        r_ij = r_ij.astype(np.float64)
        r2 = r2.astype(np.float64)
        r = np.sqrt(r2)

        w = self.poly6(r2)
        density = masses * self._self_density_factor + self.rest_density * fraction
        density += np.bincount(i, weights=masses[j] * w, minlength=num)
        density += np.bincount(j, weights=masses[i] * w, minlength=num)

        grad = self.spiky_gradient(r_ij, r)
        g_ij = (masses[j] / self.rest_density)[:, None] * grad  # dC_i/dx_j (up to sign)
        g_ji = (masses[i] / self.rest_density)[:, None] * grad  # dC_j/dx_i (up to sign)
        grad_sum = np.empty((num, 3))
        for axis in range(3):
            grad_sum[:, axis] = np.bincount(i, weights=g_ij[:, axis], minlength=num) - np.bincount(
                j, weights=g_ji[:, axis], minlength=num
            )
        sum_sq = np.bincount(i, weights=np.einsum("ij,ij->i", g_ij, g_ij), minlength=num)
        sum_sq += np.bincount(j, weights=np.einsum("ij,ij->i", g_ji, g_ji), minlength=num)
        grad_sum += solid_grad
        sum_sq += self.gradient_norm * fraction

        constraint = np.maximum(density / self.rest_density - 1.0, 0.0)
        lam = -constraint / (np.einsum("ij,ij->i", grad_sum, grad_sum) + sum_sq + self.epsilon)

        scorr = -self.scorr_k * (w / self.scorr_w) ** self.pbf.scorr_n
        coef = lam[i] + lam[j] + scorr
        # Uniform-mass form: the pair correction is antisymmetric in (i, j).
        delta_pair = (coef * masses[j] / self.rest_density)[:, None] * grad
        delta = scatter_pairs(i, j, delta_pair, num)
        return density, delta + 2.0 * lam[:, None] * solid_grad, lam

    def xsph(self, pos: np.ndarray, vel: np.ndarray, masses: np.ndarray, density: np.ndarray) -> np.ndarray:
        """XSPH velocity smoothing: v_i += c * sum_j (m_j / rho_j) (v_j - v_i) W_ij."""
        num = len(pos)
        self.grid.update(pos)
        i, j, _, r2 = self.grid.find_pairs(self.h)
        w = self.poly6(r2.astype(np.float64))
        dv = vel[j] - vel[i]
        out = vel.copy()
        for axis in range(3):
            out[:, axis] += self.pbf.xsph * (
                np.bincount(i, weights=w * masses[j] / density[j] * dv[:, axis], minlength=num)
                - np.bincount(j, weights=w * masses[i] / density[i] * dv[:, axis], minlength=num)
            )
        return out

    # ---------------------------------------------------------- surface tension
    def cohesion_spline(self, r: np.ndarray) -> np.ndarray:
        """Akinci et al. (2013) cohesion kernel: attracts beyond h/2, repels closer in."""
        h = self.h
        c = 32.0 / (np.pi * h**9)
        outer = (h - r) ** 3 * r**3
        return c * np.where(2.0 * r > h, outer, 2.0 * outer - h**6 / 64.0) * (r < h)

    def surface_tension(self, pos: np.ndarray, masses: np.ndarray, density: np.ndarray) -> np.ndarray:
        """Acceleration from cohesion and curvature minimisation (Akinci et al. 2013).

        ``n_i = h sum_j m_j / rho_j grad W_ij`` is large only at the free surface;
        pulling neighbouring normals together shrinks the surface area, and the
        cohesion term holds thin streams and drops together. Both are scaled by
        ``K_ij = 2 rho_0 / (rho_i + rho_j)``, which strengthens the pull where the
        surface is under-dense.
        """
        num = len(pos)
        self.grid.update(pos)
        i, j, r_ij, r2 = self.grid.find_pairs(self.h)
        r_ij = r_ij.astype(np.float64)
        r = np.sqrt(r2.astype(np.float64))
        grad = self.spiky_gradient(r_ij, r)
        normals = np.empty((num, 3))
        for axis in range(3):
            normals[:, axis] = np.bincount(i, weights=masses[j] / density[j] * grad[:, axis], minlength=num)
            normals[:, axis] -= np.bincount(j, weights=masses[i] / density[i] * grad[:, axis], minlength=num)
        normals *= self.h

        k = 2.0 * self.rest_density / (density[i] + density[j])
        cohesion = (masses[j] * self.cohesion_spline(r) / r)[:, None] * r_ij
        pair = -self.pbf.surface_tension * k[:, None] * (cohesion + normals[i] - normals[j])
        return scatter_pairs(i, j, pair, num)

    # -------------------------------------------------------------------- substep
    def step(
        self,
        particles: ParticleSystem,
        dt: float,
        gravity: tuple[float, float, float],
        collide: Callable[[ParticleSystem], None],
        walls: SolidBoundary | None = None,
    ) -> None:
        """Advance all particles by ``dt``: predict, project constraints, update velocities."""
        num = particles.count
        if num == 0:
            return
        masses = particles.masses[:num].astype(np.float64)
        x_old = particles.positions[:num].astype(np.float64)

        particles.velocities[:num] += np.asarray(gravity, dtype=np.float32) * dt
        if self.pbf.surface_tension > 0.0:
            rho = particles.densities[:num].astype(np.float64)
            rho = np.where(rho > 0.0, rho, self.rest_density)  # newly emitted particles
            accel = self.surface_tension(x_old, masses, rho)
            particles.velocities[:num] += (accel * dt).astype(np.float32)
        particles.positions[:num] += particles.velocities[:num] * dt
        collide(particles)

        density = np.full(num, self.rest_density)
        for _ in range(self.pbf.iterations):
            pos = particles.positions[:num].astype(np.float64)
            solid = walls.evaluate(pos) if walls is not None else None
            density, delta, lam = self.density_and_delta(pos, masses, solid)
            if walls is not None:
                walls.react(lam, masses, dt)
            particles.positions[:num] += delta
            collide(particles)

        pos = particles.positions[:num].astype(np.float64)
        vel = (pos - x_old) / dt
        if self.pbf.xsph > 0.0:
            vel = self.xsph(pos, vel, masses, density)
        particles.velocities[:num] = vel
        particles.densities[:num] = density
        particles.pressures[:num] = 0.0
        particles.forces[:num] = 0.0


class NumbaPBFSolver(PBFSolver):
    """PBF with compiled, multi-core kernels (same equations as :class:`PBFSolver`)."""

    def __init__(self, config: FluidConfig, pbf: PBFConfig) -> None:
        from sph.solver_numba import require_numba

        require_numba()
        super().__init__(config, pbf)

    def density_and_delta(
        self, pos: np.ndarray, masses: np.ndarray, solid: tuple[np.ndarray, np.ndarray] | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from sph.solver_numba import CellList, _pbf_delta, _pbf_lambda

        num = len(pos)
        fraction, solid_grad = solid if solid is not None else (np.zeros(num), np.zeros((num, 3)))
        cl = CellList(pos, self.h)
        mass = cl.sort(masses)
        args = (cl.cell_xyz, cl.cell_start, cl.cell_end, cl.dims)
        density = np.empty(num)
        lam = np.empty(num)
        _pbf_lambda(
            cl.positions, mass, *args, self.h, self.h2, self._poly6_const,
            self._spiky_grad_const, self.rest_density, self.epsilon,
            cl.sort(fraction), cl.sort(solid_grad), self.gradient_norm, density, lam,
        )
        delta = np.empty((num, 3))
        _pbf_delta(
            cl.positions, mass, lam, *args, self.h, self.h2, self._poly6_const,
            self._spiky_grad_const, self.rest_density, self.scorr_k, float(self.pbf.scorr_n),
            self.scorr_w, delta,
        )
        lam = cl.unsort(lam)
        return cl.unsort(density), cl.unsort(delta) + 2.0 * lam[:, None] * solid_grad, lam

    def xsph(self, pos: np.ndarray, vel: np.ndarray, masses: np.ndarray, density: np.ndarray) -> np.ndarray:
        from sph.solver_numba import CellList, _xsph

        cl = CellList(pos, self.h)
        out = np.empty((len(pos), 3))
        _xsph(
            cl.positions, cl.sort(vel), cl.sort(masses), cl.sort(density),
            cl.cell_xyz, cl.cell_start, cl.cell_end, cl.dims,
            self.h2, self._poly6_const, self.pbf.xsph, out,
        )
        return cl.unsort(out)

    def surface_tension(self, pos: np.ndarray, masses: np.ndarray, density: np.ndarray) -> np.ndarray:
        from sph.solver_numba import CellList, _surface_normals, _surface_tension

        cl = CellList(pos, self.h)
        mass, rho = cl.sort(masses), cl.sort(density)
        args = (cl.cell_xyz, cl.cell_start, cl.cell_end, cl.dims)
        normals = np.empty((len(pos), 3))
        _surface_normals(cl.positions, mass, rho, *args, self.h, self.h2, self._spiky_grad_const, normals)
        out = np.empty((len(pos), 3))
        _surface_tension(
            cl.positions, mass, rho, normals, *args, self.h, self.h2, self.rest_density,
            self.pbf.surface_tension, out,
        )
        return cl.unsort(out)
