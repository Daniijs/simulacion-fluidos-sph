"""3D Smoothed Particle Hydrodynamics (SPH) fluid simulation package."""

from sph.config import (
    BoxObstacle,
    CylinderObstacle,
    EmitterConfig,
    FluidConfig,
    InitialBlockConfig,
    SimulationConfig,
    SphereObstacle,
    TankBounds,
    default_config,
    scene_preset,
)
from sph.particles import ParticleSystem
from sph.simulation import FluidSimulation

__all__ = [
    "BoxObstacle",
    "CylinderObstacle",
    "EmitterConfig",
    "FluidConfig",
    "FluidSimulation",
    "InitialBlockConfig",
    "ParticleSystem",
    "SimulationConfig",
    "SphereObstacle",
    "TankBounds",
    "default_config",
    "scene_preset",
]
