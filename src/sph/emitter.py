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
    """Nozzle that emits circular discs of particles, giving a continuous jet.

    Layers are due every ``spacing / speed`` seconds. Simulation substeps do not
    line up with that interval, so each layer is placed where it would be at the
    start of the substep had it left the nozzle exactly on time (slightly
    upstream, inside the nozzle, when it is due later in the substep). The jet
    therefore keeps a uniform particle spacing instead of pulsing at the
    substep rate. Each layer is rotated a little to avoid stacking particles in
    straight lines.
    """

    def __init__(self, emitter: EmitterConfig, fluid: FluidConfig) -> None:
        self.emitter = emitter
        self.fluid = fluid
        self.layers_emitted = 0

        velocity = np.asarray(emitter.velocity, dtype=np.float64)
        speed = float(np.linalg.norm(velocity))
        if speed <= 0.0:
            raise ValueError("Emitter velocity magnitude must be positive")

        self.velocity = velocity
        self.layer_interval = (fluid.particle_spacing / speed) * emitter.interval_scale
        self._clock = 0.0  # simulation time at the start of the current substep
        self._next_due = 0.0  # time at which the next layer leaves the nozzle
        self._rng = np.random.default_rng(1234)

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

        positions = origin + (np.asarray(offsets) @ self._disc_basis()).astype(np.float32)
        velocities = np.broadcast_to(
            np.asarray(self.emitter.velocity, dtype=np.float32),
            positions.shape,
        ).copy()
        return positions, velocities

    def _disc_basis(self) -> np.ndarray:
        """Rows map the layer's (x, ., z) offsets onto the plane perpendicular to the jet."""
        d = np.asarray(self.emitter.velocity, dtype=np.float64)
        d = d / np.linalg.norm(d)
        if abs(d[0]) < 1e-9 and abs(d[2]) < 1e-9:  # vertical jet: the layer stays in the x-z plane
            return np.eye(3)
        u = np.cross(d, [0.0, 1.0, 0.0])
        u /= np.linalg.norm(u)
        w = np.cross(u, d)
        return np.stack([u, np.zeros(3), w])

    def step(self, particles: ParticleSystem, dt: float) -> bool:
        """Emit every layer due during the substep ``[clock, clock + dt)``."""
        emitted = False
        while self.layers_emitted < self.emitter.total_layers and self._next_due < self._clock + dt:
            theta = self.layers_emitted * self.emitter.layer_rotation_step
            pos, vel = self.generate_layer(theta_offset=theta)
            # Negative lead = still inside the nozzle; the solver moves it out this substep.
            lead = self._clock - self._next_due
            pos = pos + (self.velocity * lead).astype(np.float32)
            if self.emitter.axial_jitter > 0.0:
                # Breaks up the visible stacking of discrete layers along the jet.
                axis = (self.velocity / np.linalg.norm(self.velocity)).astype(np.float32)
                amp = self.emitter.axial_jitter * self.fluid.particle_spacing
                pos = pos + np.outer(self._rng.uniform(-amp, amp, len(pos)), axis).astype(np.float32)
            particles.add_batch(pos, vel, self.fluid.particle_mass)
            self.layers_emitted += 1
            self._next_due += self.layer_interval
            emitted = True
        self._clock += dt
        return emitted

    def estimate_total_particles(self) -> int:
        """Return the exact total number of particles emitted across all layers."""
        pos, _ = self.generate_layer(theta_offset=0.0)
        return int(pos.shape[0]) * self.emitter.total_layers
