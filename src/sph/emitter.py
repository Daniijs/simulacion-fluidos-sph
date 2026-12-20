"""Particle emitters and initial fluid volume generators."""

from __future__ import annotations

import math

import numpy as np

from sph.config import EmitterConfig, FluidConfig, InitialBlockConfig
from sph.particles import ParticleSystem


def generate_fluid_block(
    block: InitialBlockConfig,
    fluid: FluidConfig,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a 3D lattice of fluid particles with subtle deterministic jitter."""
    spacing = fluid.particle_spacing
    xs = np.arange(block.min_corner[0], block.max_corner[0], spacing, dtype=np.float32)
    ys = np.arange(block.min_corner[1], block.max_corner[1], spacing, dtype=np.float32)
    zs = np.arange(block.min_corner[2], block.max_corner[2], spacing, dtype=np.float32)

    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    positions = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]).astype(np.float32)

    if block.jitter_ratio > 0.0 and positions.shape[0] > 0:
        rng = np.random.default_rng(seed)
        amplitude = spacing * block.jitter_ratio
        positions += rng.uniform(-amplitude, amplitude, size=positions.shape).astype(np.float32)

    velocities = np.broadcast_to(
        np.asarray(block.initial_velocity, dtype=np.float32),
        positions.shape,
    ).copy()
    return positions, velocities


class CircularLayerEmitter:
    """Emits circular discs of particles with progressive angular rotation per layer."""

    def __init__(self, emitter: EmitterConfig, fluid: FluidConfig) -> None:
        self.emitter = emitter
        self.fluid = fluid
        self.layers_emitted = 0

        speed = float(np.linalg.norm(emitter.velocity))
        if speed <= 0.0:
            raise ValueError("Emitter velocity magnitude must be positive")

        self.layer_interval = (fluid.particle_spacing / speed) * emitter.interval_scale
        self._time_since_last_layer = self.layer_interval

    def generate_layer(self, theta_offset: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Return `(positions, velocities)` arrays for one circular particle layer."""
        spacing = self.fluid.particle_spacing
        num_rings = int(self.emitter.column_radius / spacing)
        origin = np.asarray(self.emitter.position, dtype=np.float32)

        offsets: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
        for ring_idx in range(1, num_rings + 1):
            radius = ring_idx * spacing
            num_angular = int((2.0 * math.pi * radius) / spacing)
            if num_angular <= 0:
                continue
            step = (2.0 * math.pi) / num_angular
            for k in range(num_angular):
                theta = k * step + theta_offset
                offsets.append((radius * math.cos(theta), 0.0, radius * math.sin(theta)))

        positions = origin + np.asarray(offsets, dtype=np.float32)
        velocities = np.broadcast_to(
            np.asarray(self.emitter.velocity, dtype=np.float32),
            positions.shape,
        ).copy()
        return positions, velocities

    def step(self, particles: ParticleSystem, dt: float) -> bool:
        """Emit a new layer into `particles` if the emission interval has elapsed."""
        emitted = False
        if (
            self.layers_emitted < self.emitter.total_layers
            and self._time_since_last_layer >= self.layer_interval
        ):
            theta = self.layers_emitted * self.emitter.layer_rotation_step
            pos, vel = self.generate_layer(theta_offset=theta)
            particles.add_batch(pos, vel, self.fluid.particle_mass)
            self.layers_emitted += 1
            self._time_since_last_layer = 0.0
            emitted = True

        self._time_since_last_layer += dt
        return emitted

    def estimate_total_particles(self) -> int:
        """Return the exact total number of particles emitted across all layers."""
        pos, _ = self.generate_layer(theta_offset=0.0)
        return int(pos.shape[0]) * self.emitter.total_layers
