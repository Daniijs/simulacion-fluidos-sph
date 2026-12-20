"""Weakly compressible SPH (WCSPH) solver, vectorized with NumPy.

Equations (Müller et al. 2003 kernels, Becker & Teschner 2007 state equation):

* density   ``rho_i = sum_j m_j W_poly6(r_ij)``
* pressure  ``p_i = B ((rho_i / rho_0)^gamma - 1)``, clamped at 0 (Tait)
* pressure  ``F_i = -sum_j V_i V_j (p_i + p_j) / 2 * grad W_spiky(r_ij)``
* viscosity ``F_i = mu sum_j V_i V_j (v_j - v_i) lap W_visc(r_ij)``

The neighbor search returns every interacting pair ``(i, j)`` once, kernel
values are evaluated for all pairs at once and per-particle sums are
accumulated with ``np.bincount``: there is no per-particle Python loop.
Each pair force is applied with opposite signs to ``i`` and ``j`` (Newton's
third law), so internal forces conserve linear momentum.
"""

from __future__ import annotations

import numpy as np

from sph.config import FluidConfig
from sph.particles import ParticleSystem
from sph.spatial_hash import SpatialHashGrid


class SPHKernels:
    """Precomputed 3D smoothing-kernel constants (Müller et al., 2003)."""

    def __init__(self, config: FluidConfig) -> None:
        self.config = config
        self.h = config.smoothing_radius
        self.h2 = self.h * self.h
        self.rest_density = config.rest_density
        self._poly6_const = 315.0 / (64.0 * np.pi * (self.h ** 9))
        self._spiky_grad_const = -45.0 / (np.pi * (self.h ** 6))
        self._visc_lap_const = 45.0 / (np.pi * (self.h ** 6))
        self._self_density_factor = self._poly6_const * (self.h2 ** 3)

    def poly6(self, r2: np.ndarray) -> np.ndarray:
        """Poly6 density kernel W(r) evaluated from squared distances."""
        return self._poly6_const * np.clip(self.h2 - r2, 0.0, None) ** 3

    def spiky_gradient(self, r_ij: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Gradient of the Spiky kernel with respect to x_i (points from i towards j)."""
        return (self._spiky_grad_const * (self.h - r) ** 2 / r)[:, None] * r_ij

    def equation_of_state(self, density: np.ndarray) -> np.ndarray:
        """Tait equation, clamped at zero to avoid tensile instability at the free surface."""
        ratio = density / self.rest_density
        return np.maximum(0.0, self.config.eos_stiffness * (ratio ** self.config.eos_gamma - 1.0))

    def store_forces(self, particles: ParticleSystem, forces: np.ndarray) -> None:
        """Store forces with a safety limit on the resulting acceleration."""
        num = particles.count
        limit = (self.config.max_acceleration * particles.masses[:num].astype(np.float64))[:, None]
        particles.forces[:num] = np.clip(forces, -limit, limit)


def scatter_pairs(i: np.ndarray, j: np.ndarray, values: np.ndarray, num: int) -> np.ndarray:
    """Accumulate antisymmetric pair vectors: ``+values`` on ``i`` and ``-values`` on ``j``."""
    out = np.empty((num, 3))
    for axis in range(3):
        component = values[:, axis]
        out[:, axis] = np.bincount(i, weights=component, minlength=num) - np.bincount(
            j, weights=component, minlength=num
        )
    return out


class SPHSolver(SPHKernels):
    """Pure NumPy WCSPH reference implementation."""

    def compute_forces(self, particles: ParticleSystem, grid: SpatialHashGrid) -> None:
        """Update particle densities, pressures, neighbor counts, and internal forces."""
        num = particles.count
        if num == 0:
            return

        vel = particles.velocities[:num].astype(np.float64)
        masses = particles.masses[:num].astype(np.float64)

        i, j, r_ij, r2 = grid.find_pairs(self.h)
        r_ij = r_ij.astype(np.float64)
        r2 = r2.astype(np.float64)

        # Pass 1: density (self contribution + symmetric neighbor sums) and pressure.
        w = self.poly6(r2)
        density = masses * self._self_density_factor
        density += np.bincount(i, weights=masses[j] * w, minlength=num)
        density += np.bincount(j, weights=masses[i] * w, minlength=num)
        pressure = self.equation_of_state(density)

        particles.densities[:num] = density
        particles.pressures[:num] = pressure
        particles.neighbor_counts[:num] = np.bincount(i, minlength=num) + np.bincount(j, minlength=num)

        # Pass 2: pair forces acting on i (the force on j is exactly the opposite).
        r = np.sqrt(r2)
        volume = masses / np.maximum(density, self.rest_density)
        vol_prod = volume[i] * volume[j]

        p_avg = 0.5 * (pressure[i] + pressure[j])
        f_pair = -(vol_prod * p_avg)[:, None] * self.spiky_gradient(r_ij, r)

        lap_w = self._visc_lap_const * (self.h - r)
        f_pair += (self.config.viscosity * vol_prod * lap_w)[:, None] * (vel[j] - vel[i])

        self.store_forces(particles, scatter_pairs(i, j, f_pair, num))
