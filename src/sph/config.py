"""Typed configuration dataclasses and built-in scene presets for the SPH simulator."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class FluidConfig:
    """Physical parameters governing the SPH fluid."""

    particle_spacing: float = 0.024
    particle_mass: float = 0.014
    particle_radius: float = 0.014
    rest_density: float = 1000.0
    viscosity: float = 0.35
    pressure_stiffness: float = 5500.0
    smoothing_radius: float = 0.068
    cohesion_coeff: float = 0.45
    max_force: float = 120.0


@dataclass(frozen=True)
class TankBounds:
    """Axis-aligned bounding box for the fluid container."""

    x_min: float = -1.1
    x_max: float = 1.1
    y_min: float = 0.0
    y_max: float = 1.35
    z_min: float = -0.40
    z_max: float = 0.40
    wall_thickness: float = 0.02
    restitution: float = 0.25
    friction: float = 0.92

    @property
    def min_corner(self) -> tuple[float, float, float]:
        return (self.x_min, self.y_min, self.z_min)

    @property
    def max_corner(self) -> tuple[float, float, float]:
        return (self.x_max, self.y_max, self.z_max)

    @property
    def center(self) -> tuple[float, float, float]:
        return (
            0.5 * (self.x_min + self.x_max),
            0.5 * (self.y_min + self.y_max),
            0.5 * (self.z_min + self.z_max),
        )

    @property
    def size(self) -> tuple[float, float, float]:
        return (
            self.x_max - self.x_min,
            self.y_max - self.y_min,
            self.z_max - self.z_min,
        )


@dataclass(frozen=True)
class SphereObstacle:
    """Static spherical obstacle inside the tank."""

    center: tuple[float, float, float] = (-0.4, 0.6, 0.0)
    radius: float = 0.4
    restitution: float = 0.1
    friction: float = 0.995


@dataclass(frozen=True)
class CylinderObstacle:
    """Static vertical cylindrical pillar inside the tank."""

    x: float
    z: float
    radius: float
    y_min: float = 0.0
    y_max: float = 1.15
    restitution: float = 0.15
    friction: float = 0.98


@dataclass(frozen=True)
class BoxObstacle:
    """Static axis-aligned solid block or deflector step inside the tank."""

    min_corner: tuple[float, float, float]
    max_corner: tuple[float, float, float]
    restitution: float = 0.2
    friction: float = 0.95


@dataclass(frozen=True)
class EmitterConfig:
    """Configuration for the circular layer fluid emitter."""

    position: tuple[float, float, float] = (-0.4, 1.6, 0.0)
    velocity: tuple[float, float, float] = (0.0, -1.2, 0.0)
    column_radius: float = 0.14
    total_layers: int = 25
    layer_rotation_step: float = math.pi / 8.0
    interval_scale: float = 0.95


@dataclass(frozen=True)
class InitialBlockConfig:
    """Initial resting block of fluid (e.g., for dam-break benchmarks)."""

    min_corner: tuple[float, float, float]
    max_corner: tuple[float, float, float]
    initial_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    jitter_ratio: float = 0.08


@dataclass(frozen=True)
class SimulationConfig:
    """Top-level simulation parameters."""

    name: str = "dam-break"
    fluid: FluidConfig = FluidConfig()
    tank: TankBounds = TankBounds()
    spheres: tuple[SphereObstacle, ...] = ()
    cylinders: tuple[CylinderObstacle, ...] = ()
    boxes: tuple[BoxObstacle, ...] = ()
    emitter: EmitterConfig | None = None
    initial_block: InitialBlockConfig | None = None
    gravity: tuple[float, float, float] = (0.0, -9.81, 0.0)
    dt: float = 0.0005
    substeps: int = 10
    total_frames: int = 600
    initial_capacity: int = 10000


def dam_break_config() -> SimulationConfig:
    """3D dam-break wave impacting staggered copper pillars and a low steel weir."""
    return SimulationConfig(
        name="dam-break",
        fluid=FluidConfig(
            particle_spacing=0.052,
            particle_mass=0.141,
            particle_radius=0.028,
            rest_density=1000.0,
            viscosity=0.35,
            pressure_stiffness=5200.0,
            smoothing_radius=0.120,
            cohesion_coeff=0.45,
            max_force=200.0,
        ),
        tank=TankBounds(
            x_min=-1.15,
            x_max=1.15,
            y_min=0.0,
            y_max=1.35,
            z_min=-0.42,
            z_max=0.42,
            wall_thickness=0.02,
            restitution=0.25,
            friction=0.93,
        ),
        cylinders=(
            CylinderObstacle(x=0.02, z=-0.16, radius=0.11, y_min=0.0, y_max=1.10),
            CylinderObstacle(x=0.38, z=0.15, radius=0.11, y_min=0.0, y_max=1.10),
        ),
        boxes=(
            BoxObstacle(min_corner=(0.74, 0.0, -0.40), max_corner=(0.88, 0.24, 0.40)),
        ),
        initial_block=InitialBlockConfig(
            min_corner=(-1.10, 0.04, -0.38),
            max_corner=(-0.44, 0.94, 0.38),
            jitter_ratio=0.08,
        ),
        total_frames=600,
    )


def cascade_config() -> SimulationConfig:
    """Continuous jet cascading across two staggered metallic spheres into a compact tank."""
    return SimulationConfig(
        name="cascade",
        fluid=FluidConfig(
            particle_spacing=0.022,
            particle_mass=0.011,
            particle_radius=0.013,
            rest_density=1000.0,
            viscosity=0.35,
            pressure_stiffness=5000.0,
            smoothing_radius=0.062,
            cohesion_coeff=0.45,
            max_force=110.0,
        ),
        tank=TankBounds(
            x_min=-1.1,
            x_max=1.3,
            y_min=0.0,
            y_max=1.65,
            z_min=-0.45,
            z_max=0.45,
            wall_thickness=0.02,
        ),
        spheres=(
            SphereObstacle(center=(-0.45, 0.92, 0.0), radius=0.28),
            SphereObstacle(center=(0.22, 0.44, 0.06), radius=0.24),
        ),
        boxes=(
            BoxObstacle(min_corner=(0.82, 0.0, -0.43), max_corner=(0.94, 0.22, 0.43)),
        ),
        emitter=EmitterConfig(
            position=(-0.55, 1.52, 0.0),
            velocity=(0.25, -1.25, 0.0),
            column_radius=0.14,
            total_layers=28,
        ),
        total_frames=750,
    )


def classic_config() -> SimulationConfig:
    """Original long-tank jet impacting a single sphere."""
    return SimulationConfig(
        name="classic",
        fluid=FluidConfig(
            particle_spacing=0.02,
            particle_mass=0.008,
            particle_radius=0.012,
            rest_density=1000.0,
            viscosity=0.4,
            pressure_stiffness=5000.0,
            smoothing_radius=0.06,
            cohesion_coeff=0.5,
            max_force=100.0,
        ),
        tank=TankBounds(
            x_min=-1.2,
            x_max=3.2,
            y_min=0.0,
            y_max=1.8,
            z_min=-0.7,
            z_max=0.7,
            wall_thickness=0.02,
            restitution=0.3,
            friction=0.9,
        ),
        spheres=(SphereObstacle(center=(-0.4, 0.6, 0.0), radius=0.4),),
        emitter=EmitterConfig(
            position=(-0.4, 1.6, 0.0),
            velocity=(0.0, -1.2, 0.0),
            column_radius=0.14,
            total_layers=25,
        ),
        total_frames=2000,
    )


SCENE_PRESETS = {
    "dam-break": dam_break_config,
    "cascade": cascade_config,
    "classic": classic_config,
}


def scene_preset(name: str = "dam-break") -> SimulationConfig:
    """Return a built-in simulation scene configuration by name."""
    if name not in SCENE_PRESETS:
        valid = ", ".join(sorted(SCENE_PRESETS))
        raise ValueError(f"Unknown scene '{name}'. Expected one of: {valid}")
    return SCENE_PRESETS[name]()


def default_config() -> SimulationConfig:
    """Return the default hero simulation configuration (`dam-break`)."""
    return dam_break_config()
