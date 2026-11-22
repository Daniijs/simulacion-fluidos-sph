"""FFmpeg video and GIF assembly utility for rendered POV-Ray frames."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path


def assemble_video(
    frames_dir: Path,
    output_video: Path,
    fps: int = 30,
    crf: int = 18,
    gif_output: Path | None = None,
) -> None:
    """Encode sequential `render_XXXX.png` frames into an H.264 MP4 (and optional GIF)."""
    frames = sorted(frames_dir.glob("render_*.png"))
    if not frames:
        raise FileNotFoundError(
            f"No rendered PNG frames matching 'render_*.png' found in '{frames_dir}'."
        )

    numbers = [
        int(m.group(1))
        for f in frames
        if (m := re.search(r"render_(\d+)\.png$", f.name)) is not None
    ]
    start_frame = min(numbers) if numbers else 0
    print(
        f"Found {len(frames)} frames in '{frames_dir}' "
        f"(render_{start_frame:04d}.png .. render_{max(numbers):04d}.png, "
        f"~{len(frames) / fps:.1f}s at {fps} fps)."
    )

    cmd = [
        "ffmpeg",
        "-y",
        "-framerate", str(fps),
        "-start_number", str(start_frame),
        "-i", str(frames_dir / "render_%04d.png"),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", str(crf),
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        str(output_video),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg failed:\n{result.stderr}")

    print(f"Saved video to '{output_video.resolve()}'.")

    if gif_output is not None:
        gif_cmd = [
            "ffmpeg",
            "-y",
            "-i", str(output_video),
            "-vf", "fps=20,scale=640:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse",
            str(gif_output),
        ]
        gif_res = subprocess.run(gif_cmd, capture_output=True, text=True, check=False)
        if gif_res.returncode != 0:
            raise RuntimeError(f"FFmpeg GIF conversion failed:\n{gif_res.stderr}")
        print(f"Saved GIF to '{gif_output.resolve()}'.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sph-video",
        description="Assemble rendered POV-Ray PNG frames into an MP4 video via FFmpeg.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("output/pov_frames"),
        help="Directory containing render_XXXX.png frames (default: output/pov_frames).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("fluid_simulation.mp4"),
        help="Output MP4 file path (default: fluid_simulation.mp4).",
    )
    parser.add_argument("--fps", type=int, default=30, help="Output framerate (default: 30).")
    parser.add_argument("--crf", type=int, default=18, help="H.264 CRF quality (default: 18).")
    parser.add_argument("--gif", type=Path, default=None, help="Optional output path for a README GIF.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    assemble_video(
        frames_dir=args.input_dir,
        output_video=args.output,
        fps=args.fps,
        crf=args.crf,
        gif_output=args.gif,
    )


if __name__ == "__main__":
    main()
