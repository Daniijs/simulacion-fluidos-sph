"""RealFlow binary particle cache (`.bin` v9) exporter."""

from __future__ import annotations

import struct
from pathlib import Path

from sph.config import SimulationConfig
from sph.particles import ParticleSystem

_MAGIC = 0xFABADA
_VERSION = 9
_HEADER_NAME = b"SPHFluidSimulation"
_HEADER_NAME_LEN = 250


class RealFlowExporter:
    """Writes portable little-endian RealFlow `.bin` particle frames directly from NumPy arrays."""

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

        particle_struct = struct.Struct("<3f3f3f3f3fi3fh7fi")

        with filepath.open("wb") as f:
            self._write_header(
                f,
                frame_index=frame_index,
                num_particles=num,
                particle_radius=config.fluid.particle_radius,
                elapsed_sim_time=elapsed_sim_time,
            )

            for i in range(num):
                f.write(
                    particle_struct.pack(
                        float(pos[i, 0]), float(pos[i, 1]), float(pos[i, 2]),
                        float(vel[i, 0]), float(vel[i, 1]), float(vel[i, 2]),
                        float(forces[i, 0]), float(forces[i, 1]), float(forces[i, 2]),
                        0.0, 0.0, 0.0,  # vorticity
                        0.0, 0.0, 1.0,  # normal
                        int(neighbors[i]),
                        0.0, 0.0, 0.0,  # UVW texture coords
                        0,  # info bits
                        0.0,  # age
                        0.0,  # isolation time
                        config.fluid.viscosity,
                        float(densities[i]),
                        float(pressures[i]),
                        float(masses[i]),
                        0.0,  # temperature
                        i,  # particle ID
                    )
                )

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
