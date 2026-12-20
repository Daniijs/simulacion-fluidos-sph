"""The original per-particle Python-loop WCSPH force pass (kept only for benchmarking).

This mirrors the implementation the project started from: neighbor candidates
are gathered per cell from a Python dict and every particle is processed in a
Python ``for`` loop. It uses the same kernels and equation of state as
:class:`sph.solver.SPHSolver`, so the benchmark compares like with like.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from sph.particles import ParticleSystem
from sph.solver import SPHKernels

_OFFSETS = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]


class LegacyLoopSolver(SPHKernels):
    def compute_forces(self, particles: ParticleSystem, _grid=None) -> None:
        num = particles.count
        pos = particles.positions[:num]
        vel = particles.velocities[:num]
        masses = particles.masses[:num]

        keys = np.floor(pos / self.h).astype(np.int32)
        cells: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        for idx, key in enumerate(map(tuple, keys.tolist())):
            cells[key].append(idx)
        candidates_by_cell = {}
        for (cx, cy, cz) in cells:
            cand: list[int] = []
            for dx, dy, dz in _OFFSETS:
                cand.extend(cells.get((cx + dx, cy + dy, cz + dz), ()))
            candidates_by_cell[(cx, cy, cz)] = np.asarray(cand, dtype=np.int32)

        density = np.empty(num)
        cache = [None] * num
        for i in range(num):
            cand = candidates_by_cell[tuple(keys[i])]
            r_vecs = pos[i] - pos[cand]
            r2 = np.sum(r_vecs * r_vecs, axis=1)
            valid = (r2 < self.h2) & (cand != i) & (r2 > 1e-12)
            n_idx = cand[valid]
            density[i] = masses[i] * self._self_density_factor + float(np.sum(masses[n_idx] * self.poly6(r2[valid])))
            cache[i] = (n_idx, r_vecs[valid], r2[valid])
        pressure = self.equation_of_state(density)

        forces = np.zeros((num, 3))
        for i in range(num):
            n_idx, r_vecs, r2 = cache[i]
            if n_idx.size == 0:
                continue
            r = np.sqrt(r2)
            vol_i = masses[i] / max(density[i], self.rest_density)
            vol_prod = vol_i * masses[n_idx] / np.maximum(density[n_idx], self.rest_density)
            p_avg = 0.5 * (pressure[i] + pressure[n_idx])
            grad = self.spiky_gradient(r_vecs, r)
            forces[i] = -np.sum((vol_prod * p_avg)[:, None] * grad, axis=0)
            lap = self._visc_lap_const * (self.h - r)
            forces[i] += np.sum((self.config.viscosity * vol_prod * lap)[:, None] * (vel[n_idx] - vel[i]), axis=0)

        particles.densities[:num] = density
        particles.pressures[:num] = pressure
        self.store_forces(particles, forces)
