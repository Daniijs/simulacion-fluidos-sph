"""Smoothed Particle Hydrodynamics (SPH) density, pressure, and force solver."""

from __future__ import annotations

import numpy as np

from sph.config import FluidConfig
from sph.particles import ParticleSystem
from sph.spatial_hash import SpatialHashGrid


class SPHSolver:
    """Computes SPH density, pressure, viscosity, and surface cohesion forces."""

    def __init__(self, config: FluidConfig) -> None:
        self.config = config
        self.h = config.smoothing_radius
        self.h2 = self.h * self.h
        self.rest_density = config.rest_density
        self.viscosity = config.viscosity
        self.pressure_stiffness = config.pressure_stiffness
        self.cohesion_coeff = config.cohesion_coeff
        self.max_force = config.max_force

        # Precomputed 3D smoothing kernel constants (Müller et al., 2003).
        self._poly6_const = 315.0 / (64.0 * np.pi * (self.h ** 9))
        self._spiky_grad_const = -45.0 / (np.pi * (self.h ** 6))
        self._visc_lap_const = 45.0 / (np.pi * (self.h ** 6))
        self._self_density_factor = self._poly6_const * (self.h2 ** 3)

    def compute_forces(self, particles: ParticleSystem, grid: SpatialHashGrid) -> None:
        """Update particle densities, pressures, neighbor counts, and internal forces."""
        num = particles.count
        if num == 0:
            return

        pos = particles.positions[:num]
        vel = particles.velocities[:num]
        dens = particles.densities[:num]
        pres = particles.pressures[:num]
        forces = particles.forces[:num]
        masses = particles.masses[:num]
        neighbor_counts = particles.neighbor_counts[:num]

        forces.fill(0.0)
        neighbor_counts.fill(0)

        neighbors_by_cell = grid.build_cell_neighbors()
        keys = grid.particle_keys.tolist()

        # Cache filtered neighbor data from the density pass to reuse in the force pass.
        neighborhood_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = [None] * num

        # Pass 1: density and Tait-like linear pressure state equation.
        for i in range(num):
            key = (keys[i][0], keys[i][1], keys[i][2])
            candidates = neighbors_by_cell.get(key)
            self_density = masses[i] * self._self_density_factor

            if candidates is None or candidates.size <= 1:
                dens[i] = self_density
                pres[i] = max(0.0, self.pressure_stiffness * (self_density - self.rest_density))
                continue

            r_vecs = pos[i] - pos[candidates]
            r2 = np.sum(r_vecs * r_vecs, axis=1)
            valid = (r2 < self.h2) & (candidates != i) & (r2 > 1e-9)
            n_idx = candidates[valid]

            if n_idx.size == 0:
                dens[i] = self_density
                pres[i] = max(0.0, self.pressure_stiffness * (self_density - self.rest_density))
                continue

            r2_valid = r2[valid]
            r_vecs_valid = r_vecs[valid]

            density_i = self_density + float(
                np.sum(masses[n_idx] * self._poly6_const * ((self.h2 - r2_valid) ** 3))
            )
            dens[i] = density_i
            pres[i] = max(0.0, self.pressure_stiffness * (density_i - self.rest_density))
            neighbor_counts[i] = n_idx.size
            neighborhood_cache[i] = (n_idx, r_vecs_valid, r2_valid)

        # Pass 2: pressure gradient, viscosity Laplacian, and simple cohesion.
        for i in range(num):
            cached = neighborhood_cache[i]
            if cached is None:
                continue

            n_idx, r_vecs, r2 = cached
            distances = np.sqrt(r2)
            h_minus_r = self.h - distances

            rho_i = max(float(dens[i]), self.rest_density)
            vol_i = masses[i] / rho_i
            rho_j = np.maximum(dens[n_idx], self.rest_density)
            vol_j = masses[n_idx] / rho_j
            vol_prod = vol_i * vol_j

            # Pressure force (symmetric average pressure with Spiky gradient).
            p_avg = 0.5 * (pres[i] + pres[n_idx])
            grad_w = (self._spiky_grad_const * (h_minus_r ** 2) / distances)[:, np.newaxis] * r_vecs
            f_pressure = -np.sum((vol_prod * p_avg)[:, np.newaxis] * grad_w, axis=0)

            # Viscosity force.
            v_diff = vel[n_idx] - vel[i]
            lap_w = (self._visc_lap_const * h_minus_r)[:, np.newaxis]
            f_viscosity = np.sum(self.viscosity * vol_prod[:, np.newaxis] * v_diff * lap_w, axis=0)

            # Surface cohesion term to reduce stray particle dispersion.
            cohesion_weight = (masses[n_idx] * self.cohesion_coeff * (h_minus_r ** 3))[:, np.newaxis]
            f_cohesion = np.sum(cohesion_weight * (-r_vecs), axis=0)

            f_total = f_pressure + f_viscosity + f_cohesion
            forces[i] = np.clip(f_total, -self.max_force, self.max_force)
