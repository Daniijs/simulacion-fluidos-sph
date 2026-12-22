"""Main simulation orchestrator tying together emission, physics, and frame export."""

from __future__ import annotations

import time
from typing import Protocol

import numpy as np

from sph.collisions import (
    in_tumbler,
    resolve_box_collision,
    resolve_cylinder_collision,
    resolve_sphere_collision,
    resolve_tank_collisions,
    resolve_tumbler_collision,
)
from sph.config import SOLVERS, SimulationConfig
from sph.emitter import CircularLayerEmitter, generate_fluid_block
from sph.integrator import step_semi_implicit_euler
from sph.particles import ParticleSystem
from sph.pbf import NumbaPBFSolver, PBFSolver
from sph.rigid import RigidBodySystem
from sph.solver import SPHSolver
from sph.spatial_hash import SpatialHashGrid
from sph.walls import SolidBoundary

BACKENDS = ("auto", "numpy", "numba")


def resolve_backend(backend: str = "auto") -> str:
    """Map ``auto`` to ``numba`` when it is installed, else ``numpy``."""
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend '{backend}'. Expected one of: {', '.join(BACKENDS)}")
    from sph.solver_numba import numba_available

    if backend == "auto":
        return "numba" if numba_available() else "numpy"
    if backend == "numba" and not numba_available():
        raise ImportError("Numba backend requested but numba is not installed (pip install -e .[fast])")
    return backend


def make_solver(config: SimulationConfig, backend: str = "auto"):
    """Create the solver selected by ``config.solver`` for the given backend."""
    if config.solver not in SOLVERS:
        raise ValueError(f"Unknown solver '{config.solver}'. Expected one of: {', '.join(SOLVERS)}")
    backend = resolve_backend(backend)
    if config.solver == "pbf":
        cls = NumbaPBFSolver if backend == "numba" else PBFSolver
        return cls(config.fluid, config.pbf)
    if backend == "numba":
        from sph.solver_numba import NumbaSPHSolver

        return NumbaSPHSolver(config.fluid)
    return SPHSolver(config.fluid)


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
    """Runs the time-stepping loop and dispatches exported frames."""

    def __init__(
        self,
        config: SimulationConfig,
        exporters: list[FrameExporter] | None = None,
        backend: str = "auto",
    ) -> None:
        self.config = config
        self.exporters = exporters or []
        self.backend = resolve_backend(backend)
        self.particles = ParticleSystem(initial_capacity=config.initial_capacity)
        self.grid = SpatialHashGrid(cell_size=config.fluid.smoothing_radius)
        self.solver = make_solver(config, self.backend)
        self.dt, self.substeps = config.time_step()
        self.emitter = (
            CircularLayerEmitter(config.emitter, config.fluid)
            if config.emitter is not None
            else None
        )
        self.sim_time = 0.0
        stands = (sphere.stand(config.tank.y_min) for sphere in config.spheres)
        self._cylinders = config.cylinders + tuple(c for c in stands if c is not None)
        self.rigid = RigidBodySystem(config) if config.ice else None
        # With solid_density the solids push back before contact, so clamping is only a safety net.
        self._solid_margin = (0.15 if config.pbf.solid_density else 0.5) * config.fluid.particle_spacing
        self.walls = SolidBoundary(config, self.rigid) if config.pbf.solid_density else None
        self._contained: np.ndarray | None = None  # particles in the glass at the start of the substep
        self._cube_margin = self._solid_margin - (self.walls.inset if self.walls is not None else 0.0)
        self.particles.body_poses = self.rigid.poses() if self.rigid is not None else None

        if config.initial_block is not None:
            pos, vel = generate_fluid_block(config.initial_block, config.fluid)
            self.particles.add_batch(pos, vel, config.fluid.particle_mass)

    def estimate_total_particles(self) -> int:
        total = self.particles.count
        if self.emitter is not None:
            total += self.emitter.estimate_total_particles()
        return total

    def collide(self, particles: ParticleSystem) -> None:
        """Project particles out of the tank walls and every obstacle."""
        resolve_tank_collisions(particles, self.config.tank)
        for sphere in self.config.spheres:
            resolve_sphere_collision(particles, sphere)
        for cylinder in self._cylinders:
            resolve_cylinder_collision(particles, cylinder)
        for box in self.config.boxes:
            resolve_box_collision(particles, box)
        if self.config.glass is not None:
            resolve_tumbler_collision(particles, self.config.glass, self._solid_margin, self._contained)
        if self.rigid is not None:
            self.rigid.collide_particles(particles, self.dt, self._cube_margin)
            if self.config.glass is not None:  # the glass has the last word
                resolve_tumbler_collision(particles, self.config.glass, self._solid_margin, self._contained)

    def step_substep(self) -> None:
        """Advance the simulation by one substep ``dt``."""
        if self.emitter is not None:
            self.emitter.step(self.particles, self.dt)
        if self.config.glass is not None:
            self._contained = in_tumbler(self.particles, self.config.glass)
        if self.rigid is not None:
            self.rigid.step(self.dt, self.sim_time)

        if self.particles.count > 0:
            if self.config.solver == "pbf":
                self.solver.step(self.particles, self.dt, self.config.gravity, self.collide, self.walls)
            else:
                self.grid.update(self.particles.positions[: self.particles.count])
                self.solver.compute_forces(self.particles, self.grid)
                step_semi_implicit_euler(self.particles, self.dt, self.config.gravity)
                self.collide(self.particles)
        if self.rigid is not None:
            self.rigid.film_pressure(self.particles, self.dt)
            self.rigid.apply_fluid_impulses()

        self.sim_time += self.dt

    def step_frame(self, frame_index: int) -> None:
        """Advance one frame (``substeps * dt``) and invoke all registered exporters."""
        for _ in range(self.substeps):
            self.step_substep()
        if self.rigid is not None:
            self.particles.body_poses = self.rigid.poses()

        for exporter in self.exporters:
            exporter.export_frame(frame_index, self.particles, self.config, self.sim_time)

    def run(self, log_every: int = 10) -> float:
        """Execute all configured frames, print progress and return the wall time."""
        target_particles = self.estimate_total_particles()
        print(
            f"Starting simulation [{self.config.name}]: {self.config.solver.upper()} solver, "
            f"{self.backend} backend, {target_particles} particles, {self.config.total_frames} frames "
            f"x {self.substeps} substeps (dt={self.dt * 1000:.3f} ms)"
        )

        start_wall = time.perf_counter()
        for frame in range(self.config.total_frames):
            self.step_frame(frame)

            if log_every > 0 and (frame % log_every == 0 or frame == self.config.total_frames - 1):
                elapsed = time.perf_counter() - start_wall
                ms_per_frame = (elapsed / (frame + 1)) * 1000.0
                print(
                    f"Frame {frame + 1:4d}/{self.config.total_frames} | "
                    f"Particles: {self.particles.count:5d} | "
                    f"Sim time: {self.sim_time:.3f}s | "
                    f"Avg: {ms_per_frame:.1f} ms/frame"
                )

        total_wall = time.perf_counter() - start_wall
        print(f"Simulation finished in {total_wall:.2f}s.")
        return total_wall
