"""Optional Numba JIT backend (multi-core, compiled to machine code).

The kernels implement exactly the same equations as the NumPy reference
solvers (:mod:`sph.solver` for WCSPH, :mod:`sph.pbf` for PBF), but instead of
materializing every neighbor pair they walk a sorted cell list with compiled,
``prange``-parallel loops. Each particle *gathers* contributions from its
27-cell neighborhood, so no atomics or locks are needed. Because every pair
term is antisymmetric in ``(i, j)``, internal forces still sum to zero.

Install with ``pip install -e .[fast]``. Use :func:`numba_available` to check.
"""

from __future__ import annotations

import numpy as np

from sph.config import FluidConfig
from sph.particles import ParticleSystem
from sph.solver import SPHKernels
from sph.spatial_hash import SpatialHashGrid

try:  # pragma: no cover - exercised only when numba is installed
    from numba import njit, prange

    _NUMBA_IMPORT_ERROR: Exception | None = None
except ImportError as exc:  # pragma: no cover
    _NUMBA_IMPORT_ERROR = exc


def numba_available() -> bool:
    """Return True if the Numba backend can be used."""
    return _NUMBA_IMPORT_ERROR is None


def require_numba() -> None:
    if _NUMBA_IMPORT_ERROR is not None:
        raise ImportError("Numba is not installed; run `pip install -e .[fast]`") from _NUMBA_IMPORT_ERROR


class CellList:
    """Particles sorted by cell on a padded grid, ready for compiled 27-cell traversal."""

    def __init__(self, positions: np.ndarray, cell_size: float) -> None:
        pos = np.asarray(positions, dtype=np.float64)
        keys = np.floor(pos / cell_size).astype(np.int64)
        k_min = keys.min(axis=0) - 1
        cell_xyz = keys - k_min
        self.dims = (keys.max(axis=0) - k_min + 2).astype(np.int64)
        cell_ids = cell_xyz[:, 0] * (self.dims[1] * self.dims[2]) + cell_xyz[:, 1] * self.dims[2] + cell_xyz[:, 2]

        self.order = np.argsort(cell_ids, kind="stable")
        self.inverse = np.empty_like(self.order)
        self.inverse[self.order] = np.arange(len(self.order))
        sorted_ids = cell_ids[self.order]
        all_cells = np.arange(int(self.dims.prod()))
        self.cell_start = np.searchsorted(sorted_ids, all_cells).astype(np.int64)
        self.cell_end = np.searchsorted(sorted_ids, all_cells, side="right").astype(np.int64)
        self.cell_xyz = np.ascontiguousarray(cell_xyz[self.order])
        self.positions = np.ascontiguousarray(pos[self.order])

    def sort(self, values: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(np.asarray(values, dtype=np.float64)[self.order])

    def unsort(self, values: np.ndarray) -> np.ndarray:
        return values[self.inverse]


if _NUMBA_IMPORT_ERROR is None:

    @njit(parallel=True, fastmath=True, cache=True)
    def _density(
        pos, mass, cell_xyz, cell_start, cell_end, dims, h2, poly6_const, density, neighbor_count,
    ):  # pragma: no cover
        n = pos.shape[0]
        sx = dims[1] * dims[2]
        sy = dims[2]
        for a in prange(n):
            cx, cy, cz = cell_xyz[a, 0], cell_xyz[a, 1], cell_xyz[a, 2]
            rho = mass[a] * poly6_const * h2 * h2 * h2
            count = 0
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    for dz in range(-1, 2):
                        c = (cx + dx) * sx + (cy + dy) * sy + (cz + dz)
                        for b in range(cell_start[c], cell_end[c]):
                            if b == a:
                                continue
                            rx = pos[a, 0] - pos[b, 0]
                            ry = pos[a, 1] - pos[b, 1]
                            rz = pos[a, 2] - pos[b, 2]
                            r2 = rx * rx + ry * ry + rz * rz
                            if r2 < h2 and r2 > 1e-12:
                                d = h2 - r2
                                rho += mass[b] * poly6_const * d * d * d
                                count += 1
            density[a] = rho
            neighbor_count[a] = count

    @njit(parallel=True, fastmath=True, cache=True)
    def _wcsph_forces(
        pos, vel, mass, density, pressure, cell_xyz, cell_start, cell_end, dims,
        h, h2, spiky_grad_const, visc_lap_const, viscosity, rest_density, forces,
    ):  # pragma: no cover
        n = pos.shape[0]
        sx = dims[1] * dims[2]
        sy = dims[2]
        for a in prange(n):
            cx, cy, cz = cell_xyz[a, 0], cell_xyz[a, 1], cell_xyz[a, 2]
            vol_a = mass[a] / max(density[a], rest_density)
            fx = 0.0
            fy = 0.0
            fz = 0.0
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    for dz in range(-1, 2):
                        c = (cx + dx) * sx + (cy + dy) * sy + (cz + dz)
                        for b in range(cell_start[c], cell_end[c]):
                            if b == a:
                                continue
                            rx = pos[a, 0] - pos[b, 0]
                            ry = pos[a, 1] - pos[b, 1]
                            rz = pos[a, 2] - pos[b, 2]
                            r2 = rx * rx + ry * ry + rz * rz
                            if r2 >= h2 or r2 <= 1e-12:
                                continue
                            r = np.sqrt(r2)
                            hr = h - r
                            vol_prod = vol_a * mass[b] / max(density[b], rest_density)
                            coef = -vol_prod * 0.5 * (pressure[a] + pressure[b]) * spiky_grad_const * hr * hr / r
                            fx += coef * rx
                            fy += coef * ry
                            fz += coef * rz
                            vcoef = viscosity * vol_prod * visc_lap_const * hr
                            fx += vcoef * (vel[b, 0] - vel[a, 0])
                            fy += vcoef * (vel[b, 1] - vel[a, 1])
                            fz += vcoef * (vel[b, 2] - vel[a, 2])
            forces[a, 0] = fx
            forces[a, 1] = fy
            forces[a, 2] = fz

    @njit(parallel=True, fastmath=True, cache=True)
    def _pbf_lambda(
        pos, mass, cell_xyz, cell_start, cell_end, dims,
        h, h2, poly6_const, spiky_grad_const, rest_density, epsilon, wall_fraction, wall_gradient, wall_sq,
        density, lam,
    ):  # pragma: no cover
        n = pos.shape[0]
        sx = dims[1] * dims[2]
        sy = dims[2]
        for a in prange(n):
            cx, cy, cz = cell_xyz[a, 0], cell_xyz[a, 1], cell_xyz[a, 2]
            rho = mass[a] * poly6_const * h2 * h2 * h2 + rest_density * wall_fraction[a]
            gx = wall_gradient[a, 0]
            gy = wall_gradient[a, 1]
            gz = wall_gradient[a, 2]
            sum_sq = wall_sq * wall_fraction[a]
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    for dz in range(-1, 2):
                        c = (cx + dx) * sx + (cy + dy) * sy + (cz + dz)
                        for b in range(cell_start[c], cell_end[c]):
                            if b == a:
                                continue
                            rx = pos[a, 0] - pos[b, 0]
                            ry = pos[a, 1] - pos[b, 1]
                            rz = pos[a, 2] - pos[b, 2]
                            r2 = rx * rx + ry * ry + rz * rz
                            if r2 >= h2 or r2 <= 1e-12:
                                continue
                            d = h2 - r2
                            rho += mass[b] * poly6_const * d * d * d
                            r = np.sqrt(r2)
                            coef = mass[b] / rest_density * spiky_grad_const * (h - r) * (h - r) / r
                            gx += coef * rx
                            gy += coef * ry
                            gz += coef * rz
                            sum_sq += coef * coef * r2
            density[a] = rho
            constraint = rho / rest_density - 1.0
            if constraint > 0.0:
                lam[a] = -constraint / (gx * gx + gy * gy + gz * gz + sum_sq + epsilon)
            else:
                lam[a] = 0.0

    @njit(parallel=True, fastmath=True, cache=True)
    def _pbf_delta(
        pos, mass, lam, cell_xyz, cell_start, cell_end, dims,
        h, h2, poly6_const, spiky_grad_const, rest_density, scorr_k, scorr_n, scorr_w, delta,
    ):  # pragma: no cover
        n = pos.shape[0]
        sx = dims[1] * dims[2]
        sy = dims[2]
        for a in prange(n):
            cx, cy, cz = cell_xyz[a, 0], cell_xyz[a, 1], cell_xyz[a, 2]
            ddx = 0.0
            ddy = 0.0
            ddz = 0.0
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    for dz in range(-1, 2):
                        c = (cx + dx) * sx + (cy + dy) * sy + (cz + dz)
                        for b in range(cell_start[c], cell_end[c]):
                            if b == a:
                                continue
                            rx = pos[a, 0] - pos[b, 0]
                            ry = pos[a, 1] - pos[b, 1]
                            rz = pos[a, 2] - pos[b, 2]
                            r2 = rx * rx + ry * ry + rz * rz
                            if r2 >= h2 or r2 <= 1e-12:
                                continue
                            d = h2 - r2
                            w = poly6_const * d * d * d
                            scorr = -scorr_k * (w / scorr_w) ** scorr_n
                            r = np.sqrt(r2)
                            coef = (lam[a] + lam[b] + scorr) * mass[b] / rest_density
                            coef *= spiky_grad_const * (h - r) * (h - r) / r
                            ddx += coef * rx
                            ddy += coef * ry
                            ddz += coef * rz
            delta[a, 0] = ddx
            delta[a, 1] = ddy
            delta[a, 2] = ddz

    @njit(parallel=True, fastmath=True, cache=True)
    def _surface_normals(
        pos, mass, density, cell_xyz, cell_start, cell_end, dims, h, h2, spiky_grad_const, out,
    ):  # pragma: no cover
        n = pos.shape[0]
        sx = dims[1] * dims[2]
        sy = dims[2]
        for a in prange(n):
            cx, cy, cz = cell_xyz[a, 0], cell_xyz[a, 1], cell_xyz[a, 2]
            nx = 0.0
            ny = 0.0
            nz = 0.0
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    for dz in range(-1, 2):
                        c = (cx + dx) * sx + (cy + dy) * sy + (cz + dz)
                        for b in range(cell_start[c], cell_end[c]):
                            if b == a:
                                continue
                            rx = pos[a, 0] - pos[b, 0]
                            ry = pos[a, 1] - pos[b, 1]
                            rz = pos[a, 2] - pos[b, 2]
                            r2 = rx * rx + ry * ry + rz * rz
                            if r2 >= h2 or r2 == 0.0:
                                continue
                            r = np.sqrt(r2)
                            g = spiky_grad_const * (h - r) * (h - r) / r * mass[b] / density[b]
                            nx += g * rx
                            ny += g * ry
                            nz += g * rz
            out[a, 0] = h * nx
            out[a, 1] = h * ny
            out[a, 2] = h * nz

    @njit(parallel=True, fastmath=True, cache=True)
    def _surface_tension(
        pos, mass, density, normals, cell_xyz, cell_start, cell_end, dims, h, h2, rest_density, gamma, out,
    ):  # pragma: no cover
        n = pos.shape[0]
        sx = dims[1] * dims[2]
        sy = dims[2]
        c_const = 32.0 / (np.pi * h**9)
        h6 = h**6
        for a in prange(n):
            cx, cy, cz = cell_xyz[a, 0], cell_xyz[a, 1], cell_xyz[a, 2]
            fx = 0.0
            fy = 0.0
            fz = 0.0
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    for dz in range(-1, 2):
                        c = (cx + dx) * sx + (cy + dy) * sy + (cz + dz)
                        for b in range(cell_start[c], cell_end[c]):
                            if b == a:
                                continue
                            rx = pos[a, 0] - pos[b, 0]
                            ry = pos[a, 1] - pos[b, 1]
                            rz = pos[a, 2] - pos[b, 2]
                            r2 = rx * rx + ry * ry + rz * rz
                            if r2 >= h2 or r2 == 0.0:
                                continue
                            r = np.sqrt(r2)
                            outer = (h - r) ** 3 * r**3
                            if 2.0 * r > h:
                                spline = c_const * outer
                            else:
                                spline = c_const * (2.0 * outer - h6 / 64.0)
                            k = 2.0 * rest_density / (density[a] + density[b])
                            coh = mass[b] * spline / r
                            fx -= gamma * k * (coh * rx + normals[a, 0] - normals[b, 0])
                            fy -= gamma * k * (coh * ry + normals[a, 1] - normals[b, 1])
                            fz -= gamma * k * (coh * rz + normals[a, 2] - normals[b, 2])
            out[a, 0] = fx
            out[a, 1] = fy
            out[a, 2] = fz

    @njit(parallel=True, fastmath=True, cache=True)
    def _xsph(
        pos, vel, mass, density, cell_xyz, cell_start, cell_end, dims, h2, poly6_const, strength, out,
    ):  # pragma: no cover
        n = pos.shape[0]
        sx = dims[1] * dims[2]
        sy = dims[2]
        for a in prange(n):
            cx, cy, cz = cell_xyz[a, 0], cell_xyz[a, 1], cell_xyz[a, 2]
            ax = 0.0
            ay = 0.0
            az = 0.0
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    for dz in range(-1, 2):
                        c = (cx + dx) * sx + (cy + dy) * sy + (cz + dz)
                        for b in range(cell_start[c], cell_end[c]):
                            if b == a:
                                continue
                            rx = pos[a, 0] - pos[b, 0]
                            ry = pos[a, 1] - pos[b, 1]
                            rz = pos[a, 2] - pos[b, 2]
                            r2 = rx * rx + ry * ry + rz * rz
                            if r2 >= h2:
                                continue
                            d = h2 - r2
                            w = poly6_const * d * d * d * mass[b] / density[b]
                            ax += w * (vel[b, 0] - vel[a, 0])
                            ay += w * (vel[b, 1] - vel[a, 1])
                            az += w * (vel[b, 2] - vel[a, 2])
            out[a, 0] = vel[a, 0] + strength * ax
            out[a, 1] = vel[a, 1] + strength * ay
            out[a, 2] = vel[a, 2] + strength * az


class NumbaSPHSolver(SPHKernels):
    """Drop-in replacement for :class:`sph.solver.SPHSolver` using compiled kernels."""

    def __init__(self, config: FluidConfig) -> None:
        require_numba()
        super().__init__(config)

    def compute_forces(self, particles: ParticleSystem, grid: SpatialHashGrid) -> None:
        num = particles.count
        if num == 0:
            return
        cl = CellList(particles.positions[:num], self.h)
        mass = cl.sort(particles.masses[:num])
        vel = cl.sort(particles.velocities[:num])
        args = (cl.cell_xyz, cl.cell_start, cl.cell_end, cl.dims)

        density = np.empty(num)
        nbr = np.empty(num, dtype=np.int32)
        _density(cl.positions, mass, *args, self.h2, self._poly6_const, density, nbr)
        pressure = self.equation_of_state(density)

        forces = np.empty((num, 3))
        _wcsph_forces(
            cl.positions, vel, mass, density, pressure, *args,
            self.h, self.h2, self._spiky_grad_const, self._visc_lap_const,
            self.config.viscosity, self.config.rest_density, forces,
        )

        particles.densities[:num] = cl.unsort(density)
        particles.pressures[:num] = cl.unsort(pressure)
        particles.neighbor_counts[:num] = cl.unsort(nbr)
        self.store_forces(particles, cl.unsort(forces))
