"""`sph-render`: turn a particle cache into ray-traced PNG frames with POV-Ray.

For every cached frame the fluid surface is reconstructed (marching cubes), a
POV-Ray scene is generated, rendered and (by default) deleted again, so disk
usage stays small. Frames that already have a PNG are skipped, which makes long
renders resumable.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import time
from pathlib import Path

from sph.config import scene_preset
from sph.exporters.cache import cached_frames, load_bodies, load_frame, load_meta
from sph.exporters.povray import PovRayExporter


def parse_range(text: str | None, available: list[int]) -> list[int]:
    if not text:
        return available
    start, _, end = text.partition(":")
    lo = int(start) if start else available[0]
    hi = int(end) if end else available[-1] + 1
    return [f for f in available if lo <= f < hi]


def render_frames(
    cache_dir: Path,
    out_dir: Path,
    frames: list[int],
    exporter: PovRayExporter,
    width: int = 1280,
    height: int = 720,
    antialias: float = 0.3,
    aa_depth: int = 3,
    keep_pov: bool = False,
    obj_dir: Path | None = None,
) -> None:
    if shutil.which("povray") is None:
        raise FileNotFoundError("POV-Ray 3.7 (`povray`) was not found on PATH")
    config = scene_preset(load_meta(cache_dir)["scene"])
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    done = 0
    for frame in frames:
        png = out_dir / f"render_{frame:04d}.png"
        if png.exists():
            continue
        positions, _, sim_time = load_frame(cache_dir, frame)
        pov = out_dir / f"render_{frame:04d}.pov"
        text = exporter.scene(positions, config, frame, sim_time, load_bodies(cache_dir, frame))
        pov.write_text(text, encoding="utf-8")
        if obj_dir is not None:
            obj_dir.mkdir(parents=True, exist_ok=True)
            mesh = exporter.surface_mesh(positions, config)
            if mesh is not None:
                (obj_dir / f"fluid_{frame:04d}.obj").write_text(mesh.to_obj(), encoding="utf-8")
        cmd = ["povray", f"+I{pov}", f"+O{png}", f"+W{width}", f"+H{height}", "-D", "+FN"]
        if antialias > 0:
            cmd += [f"+A{antialias}", f"+R{aa_depth}"]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0 or not png.exists():
            raise RuntimeError(f"POV-Ray failed on frame {frame}:\n{result.stderr[-2000:]}")
        if not keep_pov:
            pov.unlink()
        done += 1
        elapsed = time.perf_counter() - start
        print(f"Rendered frame {frame:4d} ({done} this run, {elapsed / done:.1f} s/frame)", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sph-render", description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=Path("output/cache"), help="Particle cache directory.")
    parser.add_argument("--out", type=Path, default=Path("output/frames"), help="Directory for PNG frames.")
    parser.add_argument("--frames", default=None, help="Frame range START:END (end exclusive), e.g. 0:300.")
    parser.add_argument("--preset", choices=("light", "dark"), default="light", help="Studio lighting preset.")
    parser.add_argument("--surface", choices=("mesh", "blob"), default="mesh", help="Water surface representation.")
    parser.add_argument("--caustics", action="store_true", help="Enable photon-mapped caustics (much slower).")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--antialias", type=float, default=0.3, help="POV-Ray AA threshold (0 disables).")
    parser.add_argument("--aa-depth", type=int, default=3, help="AA supersampling depth (2 is ~15%% faster).")
    parser.add_argument("--keep-pov", action="store_true", help="Keep the generated .pov scene files.")
    parser.add_argument("--obj-dir", type=Path, default=None, help="Also write the fluid mesh of each frame as OBJ.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    frames = parse_range(args.frames, cached_frames(args.cache))
    if not frames:
        raise SystemExit(f"No cached frames found in {args.cache}")
    exporter = PovRayExporter(args.out, preset=args.preset, surface=args.surface, caustics=args.caustics)
    render_frames(
        args.cache, args.out, frames, exporter,
        width=args.width, height=args.height, antialias=args.antialias, aa_depth=args.aa_depth,
        keep_pov=args.keep_pov, obj_dir=args.obj_dir,
    )


if __name__ == "__main__":
    main()
