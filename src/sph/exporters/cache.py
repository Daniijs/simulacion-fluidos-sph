"""Compact particle cache so that simulation and rendering are decoupled.

Each frame is stored as ``frame_XXXX.npz`` (positions and velocities as
float32) next to a ``meta.json`` describing the scene. Rendering, surface
meshing or analysis can then be re-run many times without re-simulating.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from sph.config import SimulationConfig
from sph.particles import ParticleSystem


class CacheExporter:
    """Writes one compressed ``.npz`` file per frame plus scene metadata."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self._meta_written = False

    def export_frame(
        self,
        frame_index: int,
        particles: ParticleSystem,
        config: SimulationConfig,
        elapsed_sim_time: float,
    ) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if not self._meta_written:
            meta = {"scene": config.name, "frame_time": config.frame_time, "config": asdict(config)}
            (self.output_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
            self._meta_written = True
        path = self.output_dir / f"frame_{frame_index:04d}.npz"
        num = particles.count
        extra = {} if particles.body_poses is None else {"bodies": particles.body_poses}
        np.savez_compressed(
            path,
            positions=particles.positions[:num],
            velocities=particles.velocities[:num],
            time=np.float64(elapsed_sim_time),
            **extra,
        )
        return path


def load_meta(cache_dir: str | Path) -> dict:
    return json.loads((Path(cache_dir) / "meta.json").read_text(encoding="utf-8"))


def load_frame(cache_dir: str | Path, frame_index: int) -> tuple[np.ndarray, np.ndarray, float]:
    with np.load(Path(cache_dir) / f"frame_{frame_index:04d}.npz") as data:
        return data["positions"], data["velocities"], float(data["time"])


def load_bodies(cache_dir: str | Path, frame_index: int) -> np.ndarray | None:
    """Rigid-body poses of a frame, ``(n, 4, 3)`` (centre + rotation rows), or None."""
    with np.load(Path(cache_dir) / f"frame_{frame_index:04d}.npz") as data:
        return data["bodies"] if "bodies" in data.files else None


def cached_frames(cache_dir: str | Path) -> list[int]:
    return sorted(int(p.stem.split("_")[1]) for p in Path(cache_dir).glob("frame_*.npz"))
