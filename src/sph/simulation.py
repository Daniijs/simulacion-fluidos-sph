"""Main simulation orchestrator tying together emission, physics, and frame export."""

from __future__ import annotations

import time
from typing import Protocol

from sph.collisions import (
    resolve_box_collision,
    resolve_cylinder_collision,
    resolve_sphere_collision,
    resolve_tank_collisions,
)
from sph.config import SimulationConfig
from sph.emitter import CircularLayerEmitter, generate_fluid_block
from sph.integrator import step_semi_implicit_euler
from sph.particles import ParticleSystem
from sph.solver import SPHSolver
from sph.spatial_hash import SpatialHashGrid


class FrameExporter(Protocol):
    """Protocol implemented by frame exporters (POV-Ray, RealFlow, etc.)."""

    def export_frame(
        self,
        frame_index: int,
        particles: ParticleSystem,
        config: SimulationConfig,
        elapsed_sim_time: float,
    ) -> None: ...


class FluidSimulation:
    """Runs the SPH time-stepping loop and dispatches exported frames."""

    def __init__(
        self,
        config: SimulationConfig,
        exporters: list[FrameExporter] | None = None,
    ) -> None:
        self.config = config
        self.exporters = exporters or []
        self.particles = ParticleSystem(initial_capacity=config.initial_capacity)
        self.grid = SpatialHashGrid(cell_size=config.fluid.smoothing_radius)
        self.solver = SPHSolver(config.fluid)
        self.emitter = (
            CircularLayerEmitter(config.emitter, config.fluid)
            if config.emitter is not None
            else None
        )
        self.sim_time = 0.0

        if config.initial_block is not None:
            pos, vel = generate_fluid_block(config.initial_block, config.fluid)
            self.particles.add_batch(pos, vel, config.fluid.particle_mass)

    def estimate_total_particles(self) -> int:
        total = self.particles.count
        if self.emitter is not None:
            total += self.emitter.estimate_total_particles()
        return total

    def step_substep(self) -> None:
        """Advance the simulation by one integration substep `dt`."""
        if self.emitter is not None:
            self.emitter.step(self.particles, self.config.dt)

        if self.particles.count > 0:
            self.grid.update(self.particles.positions[: self.particles.count])
            self.solver.compute_forces(self.particles, self.grid)
            step_semi_implicit_euler(self.particles, self.config.dt, self.config.gravity)
            resolve_tank_collisions(self.particles, self.config.tank)
            for sphere in self.config.spheres:
                resolve_sphere_collision(self.particles, sphere)
            for cylinder in self.config.cylinders:
                resolve_cylinder_collision(self.particles, cylinder)
            for box in self.config.boxes:
                resolve_box_collision(self.particles, box)

        self.sim_time += self.config.dt

    def step_frame(self, frame_index: int) -> None:
        """Advance one full frame (`substeps * dt`) and invoke all registered exporters."""
        for _ in range(self.config.substeps):
            self.step_substep()

        for exporter in self.exporters:
            exporter.export_frame(frame_index, self.particles, self.config, self.sim_time)

    def run(self, log_every: int = 10) -> None:
        """Execute all configured frames and print periodic progress updates."""
        target_particles = self.estimate_total_particles()
        print(
            f"Starting SPH simulation [{self.config.name}]: {self.config.total_frames} frames, "
            f"{self.config.substeps} substeps/frame (dt={self.config.dt}s), "
            f"target {target_particles} particles"
        )

        start_wall = time.perf_counter()
        for frame in range(self.config.total_frames):
            self.step_frame(frame)

            if log_every > 0 and (frame % log_every == 0 or frame == self.config.total_frames - 1):
                elapsed = time.perf_counter() - start_wall
                ms_per_frame = (elapsed / (frame + 1)) * 1000.0
                print(
                    f"Frame {frame + 1:4d}/{self.config.total_frames} | "
                    f"Particles: {self.particles.count:4d} | "
                    f"Sim time: {self.sim_time:.3f}s | "
                    f"Avg: {ms_per_frame:.1f} ms/frame"
                )

        total_wall = time.perf_counter() - start_wall
        print(f"Simulation finished in {total_wall:.2f}s.")
