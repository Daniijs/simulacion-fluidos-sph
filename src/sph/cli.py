"""Command-line interface for running the SPH fluid simulation."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from sph.config import SCENE_PRESETS, scene_preset
from sph.exporters.povray import PovRayExporter
from sph.exporters.realflow import RealFlowExporter
from sph.simulation import FluidSimulation, FrameExporter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sph-sim",
        description="Run the 3D SPH fluid simulation and export POV-Ray / RealFlow frames.",
    )
    parser.add_argument(
        "--scene",
        choices=tuple(SCENE_PRESETS.keys()),
        default="dam-break",
        help="Built-in simulation scene preset (default: dam-break).",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=None,
        help="Override number of frames to simulate (default: scene preset value).",
    )
    parser.add_argument(
        "--export",
        choices=("pov", "realflow", "both", "none"),
        default="pov",
        help="Frame export format (default: pov).",
    )
    parser.add_argument(
        "--pov-dir",
        type=Path,
        default=Path("output/pov_frames"),
        help="Output directory for POV-Ray .pov files (default: output/pov_frames).",
    )
    parser.add_argument(
        "--rf-dir",
        type=Path,
        default=Path("output/rf_frames"),
        help="Output directory for RealFlow .bin files (default: output/rf_frames).",
    )
    parser.add_argument(
        "--preset",
        choices=("dark", "light"),
        default="dark",
        help="POV-Ray studio lighting preset (default: dark).",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=10,
        help="Print progress every N frames (default: 10).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = scene_preset(args.scene)
    if args.frames is not None:
        config = replace(config, total_frames=args.frames)

    exporters: list[FrameExporter] = []
    if args.export in ("pov", "both"):
        exporters.append(PovRayExporter(args.pov_dir, preset=args.preset))
    if args.export in ("realflow", "both"):
        exporters.append(RealFlowExporter(args.rf_dir))

    sim = FluidSimulation(config=config, exporters=exporters)
    sim.run(log_every=args.log_every)


if __name__ == "__main__":
    main()
