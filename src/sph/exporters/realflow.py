"""RealFlow binary particle cache (`.bin` v9) exporter."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from sph.config import SimulationConfig
from sph.particles import ParticleSystem

_MAGIC = 0xFABADA
_VERSION = 9
_HEADER_NAME = b"SPHFluidSimulation"
_HEADER_NAME_LEN = 250

# Packed little-endian particle record, identical to struct "<3f3f3f3f3fi3fh7fi".
_PARTICLE_DTYPE = np.dtype(
    [
        ("position", "<f4", 3),
        ("velocity", "<f4", 3),
        ("force", "<f4", 3),
        ("vorticity", "<f4", 3),
        ("normal", "<f4", 3),
        ("neighbors", "<i4"),
        ("uvw", "<f4", 3),
        ("info", "<i2"),
        ("age", "<f4"),
        ("isolation_time", "<f4"),
        ("viscosity", "<f4"),
        ("density", "<f4"),
        ("pressure", "<f4"),
        ("mass", "<f4"),
        ("temperature", "<f4"),
        ("id", "<i4"),
    ]
)


class RealFlowExporter:
    """Writes portable little-endian RealFlow `.bin` particle frames (one vectorized write per frame)."""

    def __init__(self, output_dir: str | Path, fps: int = 30) -> None:
        self.output_dir = Path(output_dir)
        self.fps = fps

    def export_frame(
        self,
        frame_index: int,
        particles: ParticleSystem,
        config: SimulationConfig,
        elapsed_sim_time: float,
    ) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        filepath = self.output_dir / f"rf_particles_{frame_index:05d}.bin"
        num = particles.count

        pos = particles.positions[:num]
        vel = particles.velocities[:num]
        forces = particles.forces[:num]
        densities = particles.densities[:num]
        pressures = particles.pressures[:num]
        masses = particles.masses[:num]
        neighbors = particles.neighbor_counts[:num]

        records = np.zeros(num, dtype=_PARTICLE_DTYPE)
        records["position"] = pos
        records["velocity"] = vel
        records["force"] = forces
        records["normal"] = (0.0, 0.0, 1.0)
        records["neighbors"] = neighbors
        records["viscosity"] = config.fluid.viscosity
        records["density"] = densities
        records["pressure"] = pressures
        records["mass"] = masses
        records["id"] = np.arange(num)

        with filepath.open("wb") as f:
            self._write_header(
                f,
                frame_index=frame_index,
                num_particles=num,
                particle_radius=config.fluid.particle_radius,
                elapsed_sim_time=elapsed_sim_time,
            )
            f.write(records.tobytes())

            # End-of-file trailer (no additional RealFlow data blocks).
            f.write(struct.pack("<i2B", 0, 0, 0))

        return filepath

    def _write_header(
        self,
        f,
        frame_index: int,
        num_particles: int,
        particle_radius: float,
        elapsed_sim_time: float,
    ) -> None:
        padded_name = _HEADER_NAME.ljust(_HEADER_NAME_LEN, b"\x00")[:_HEADER_NAME_LEN]
        f.write(struct.pack("<I", _MAGIC))
        f.write(padded_name)
        f.write(
            struct.pack(
                "<hfifiiif18f",
                _VERSION,
                1.0,  # scene scale
                9,  # fluid type
                elapsed_sim_time,
                frame_index,
                self.fps,
                num_particles,
                particle_radius,
                0.0, 0.0, 0.0,  # pressure min, max, avg
                0.0, 0.0, 0.0,  # speed min, max, avg
                0.0, 0.0, 0.0,  # temperature min, max, avg
                0.0, 0.0, 0.0,  # emitter position
                0.0, 0.0, 0.0,  # emitter rotation
                1.0, 1.0, 1.0,  # emitter scale
            )
        )
