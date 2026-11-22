"""Time integration schemes for particle dynamics."""

from __future__ import annotations

import numpy as np

from sph.particles import ParticleSystem


def step_semi_implicit_euler(
    particles: ParticleSystem,
    dt: float,
    gravity: tuple[float, float, float],
) -> None:
    """Advance particle velocities and positions via semi-implicit (symplectic) Euler."""
    num = particles.count
    if num == 0:
        return

    g = np.asarray(gravity, dtype=np.float32)
    inv_mass = 1.0 / (particles.masses[:num, np.newaxis] + 1e-9)

    acceleration = particles.forces[:num] * inv_mass + g
    particles.velocities[:num] += acceleration * dt
    particles.positions[:num] += particles.velocities[:num] * dt
