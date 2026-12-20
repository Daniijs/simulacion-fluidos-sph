"""Command-line interface for running the SPH fluid simulation."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from sph.config import SCENE_PRESETS, SOLVERS, scene_preset
from sph.exporters.cache import CacheExporter
from sph.exporters.povray import PovRayExporter
from sph.exporters.realflow import RealFlowExporter
from sph.simulation import BACKENDS, FluidSimulation, FrameExporter

EXPORTS = ("cache", "pov", "realflow")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sph-sim",
        description="Run the 3D SPH fluid simulation and export particle caches, POV-Ray or RealFlow frames.",
    )
    parser.add_argument(
        "--scene", choices=tuple(SCENE_PRESETS), default="dam-break", help="Scene preset (default: dam-break)."
    )
    parser.add_argument("--solver", choices=SOLVERS, default=None, help="pbf (default) or wcsph.")
    parser.add_argument(
        "--backend",
        choices=BACKENDS,
        default="auto",
        help="Compiled Numba kernels or pure NumPy (default: auto = Numba if installed).",
    )
    parser.add_argument("--frames", type=int, default=None, help="Override the number of frames.")
    parser.add_argument(
        "--export",
        nargs="+",
        choices=(*EXPORTS, "none"),
        default=["cache"],
        help="One or more outputs: cache (for sph-render), pov, realflow, or none (default: cache).",
    )
    parser.add_argument("--out", type=Path, default=Path("output"), help="Root output directory (default: output).")
    parser.add_argument("--preset", choices=("light", "dark"), default="light", help="POV-Ray lighting preset.")
    parser.add_argument("--log-every", type=int, default=20, help="Print progress every N frames (default: 20).")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = scene_preset(args.scene)
    if args.frames is not None:
        config = replace(config, total_frames=args.frames)
    if args.solver is not None:
        config = replace(config, solver=args.solver)

    exporters: list[FrameExporter] = []
    if "cache" in args.export:
        exporters.append(CacheExporter(args.out / "cache"))
    if "pov" in args.export:
        exporters.append(PovRayExporter(args.out / "pov_frames", preset=args.preset))
    if "realflow" in args.export:
        exporters.append(RealFlowExporter(args.out / "rf_frames"))

    sim = FluidSimulation(config=config, exporters=exporters, backend=args.backend)
    sim.run(log_every=args.log_every)


if __name__ == "__main__":
    main()
