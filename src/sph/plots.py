"""`sph-plot`: side and top snapshots of a particle cache, coloured by speed.

Each row is one instant; the left panel projects every particle onto the x-y
plane (seen from the front), the right one onto the x-z plane (seen from above).
Obstacles, the nozzle and the tank walls are drawn in neutral grey so the only
colour on the page is the data: one blue ramp, light = slow, dark = fast.

Needs matplotlib (``pip install -e ".[viz]"``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from sph.config import SimulationConfig, scene_preset
from sph.exporters.cache import cached_frames, load_bodies, load_frame, load_meta

# Sequential blue, from the step that still reads on white (resting water
# must stay visible) to the darkest one.
SPEED_RAMP = ("#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e")
INK = "#191919"
INK_2 = "#666666"
AXIS = "#c2c2c2"
SOLID_FILL = "#e4e4e4"
SOLID_EDGE = "#a8a8a8"

SCENE_TITLES = {
    "jet": "Water jet onto a sphere",
    "jet-compact": "Off-centre water jet, compact tank",
    "whisky": "Whisky poured over ice",
    "dam-break": "Dam break around two pillars and a weir",
}


def _frame_for_time(cache_dir: Path, t: float, frame_time: float) -> int:
    frames = cached_frames(cache_dir)
    if not frames:
        raise FileNotFoundError(f"No cached frames in '{cache_dir}'.")
    # Frame i holds the state at t = (i + 1) * frame_time.
    wanted = int(round(t / frame_time)) - 1
    return min(frames, key=lambda f: abs(f - wanted))


def _solids_side(ax, config: SimulationConfig, patches) -> None:
    for sphere in config.spheres:
        cx, cy, _ = sphere.center
        stand = sphere.stand(config.tank.y_min)
        if stand is not None:
            ax.add_patch(
                patches.Rectangle(
                    (cx - stand.radius, stand.y_min), 2 * stand.radius, stand.y_max - stand.y_min, **_solid()
                )
            )
        ax.add_patch(patches.Circle((cx, cy), sphere.radius, **_solid()))
    for cyl in config.cylinders:
        height = cyl.y_max - cyl.y_min
        ax.add_patch(patches.Rectangle((cyl.x - cyl.radius, cyl.y_min), 2 * cyl.radius, height, **_solid()))
    for box in config.boxes:
        (x0, y0, _), (x1, y1, _) = box.min_corner, box.max_corner
        ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, **_solid()))


def _solids_top(ax, config: SimulationConfig, patches) -> None:
    for sphere in config.spheres:
        cx, _, cz = sphere.center
        ax.add_patch(patches.Circle((cx, cz), sphere.radius, **_solid()))
    for cyl in config.cylinders:
        ax.add_patch(patches.Circle((cyl.x, cyl.z), cyl.radius, **_solid()))
    for box in config.boxes:
        (x0, _, z0), (x1, _, z1) = box.min_corner, box.max_corner
        t = config.tank
        z0, z1 = max(z0, t.z_min), min(z1, t.z_max)
        ax.add_patch(patches.Rectangle((x0, z0), x1 - x0, z1 - z0, **_solid()))


def _nozzle(ax, config: SimulationConfig, patches, top_view: bool) -> None:
    emitter = config.emitter
    if emitter is None:
        return
    ex, ey, ez = emitter.position
    r = emitter.column_radius + 0.6 * config.fluid.particle_spacing + 0.014
    if top_view:
        ax.add_patch(patches.Circle((ex, ez), r, fill=False, ec=SOLID_EDGE, lw=0.9, ls=(0, (3, 2)), zorder=4))
    else:
        top = config.tank.y_max + 0.05
        ax.add_patch(patches.Rectangle((ex - r, ey), 2 * r, top - ey, zorder=4, **_solid()))


def _drink(ax, config: SimulationConfig, bodies: np.ndarray | None, patches, top_view: bool) -> None:
    """The tumbler in section and the outline of every ice cube."""
    g = config.glass
    if g is None:
        return
    if top_view:
        for r in (g.inner_radius, g.outer_radius):
            ax.add_patch(patches.Circle((g.x, g.z), r, fill=False, ec=SOLID_EDGE, lw=0.8, zorder=4))
    else:
        r = g.outer_radius
        ax.add_patch(patches.Rectangle((g.x - r, 0.0), 2 * r, g.base_top, zorder=4, **_solid()))
        for x in (g.x - r, g.x + g.inner_radius):
            ax.add_patch(patches.Rectangle((x, g.base_top), g.wall, g.rim - g.base_top, zorder=4, **_solid()))
    if bodies is None:
        return
    from scipy.spatial import ConvexHull

    corners = np.stack(np.meshgrid(*[(-0.5, 0.5)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    for cube, pose in zip(config.ice, bodies, strict=True):
        if pose[0, 1] > _view(config)[1][1]:
            continue  # still waiting above the picture
        flat = (pose[0] + cube.size * corners @ pose[1:].T)[:, [0, 2 if top_view else 1]]
        outline = flat[ConvexHull(flat).vertices]
        ax.add_patch(patches.Polygon(outline, closed=True, fc=(1, 1, 1, 0.45), ec=INK, lw=0.9, zorder=5))


def _view(config: SimulationConfig) -> tuple[np.ndarray, np.ndarray]:
    """Region to draw: the tank, or the surroundings of the glass."""
    g = config.glass
    if g is None:
        return np.array(config.tank.min_corner), np.array(config.tank.max_corner)
    r = 1.45 * g.outer_radius
    return np.array([g.x - r, 0.0, g.z - r]), np.array([g.x + r, 1.5 * g.rim, g.z + r])


def _solid() -> dict:
    return {"fc": SOLID_FILL, "ec": SOLID_EDGE, "lw": 0.8}


def _occlusion_level(config: SimulationConfig, axis: int) -> float | None:
    """Depth at which to draw solids between the particles behind and in front of them."""
    if axis == 2:  # side view: split at the obstacles' depth
        zs = [s.center[2] for s in config.spheres] + [c.z for c in config.cylinders]
        zs += [0.5 * (b.min_corner[2] + b.max_corner[2]) for b in config.boxes]
    else:  # top view: particles above an obstacle's widest point hide it
        zs = [s.center[1] for s in config.spheres] + [c.y_max for c in config.cylinders]
        zs += [b.max_corner[1] for b in config.boxes]
    return float(np.mean(zs)) if zs else None


def snapshot_sheet(
    cache_dir: str | Path,
    times: list[float],
    out: str | Path,
    title: str | None = None,
    vmax: float | None = None,
    dpi: int = 200,
    columns: int = 3,
    block_width: float = 3.4,
) -> Path:
    """Write a figure with one row per instant in ``times`` (seconds) and return its path."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patches
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    cache_dir = Path(cache_dir)
    meta = load_meta(cache_dir)
    config = scene_preset(meta["scene"])
    lower, upper = _view(config)
    small = config.glass is not None  # centimetres instead of metres
    frames = [_frame_for_time(cache_dir, t, meta["frame_time"]) for t in times]
    data = [load_frame(cache_dir, f) for f in frames]
    poses = [load_bodies(cache_dir, f) for f in frames]

    speeds = [np.linalg.norm(v, axis=1) for _, v, _ in data]
    if vmax is None:
        every = np.concatenate([s for s in speeds if s.size])
        vmax = max(0.5, float(np.ceil(np.percentile(every, 99) * 2) / 2)) if every.size else 1.0
    cmap = LinearSegmentedColormap.from_list("speed", SPEED_RAMP)
    norm = Normalize(0.0, vmax)

    sx, sy, sz = upper - lower
    pad = 0.021 * sx
    unit = "cm" if small else "m"
    n = len(times)
    ncols = min(columns, n)
    nrows = -(-n // ncols)
    w = block_width  # inches per block
    side_h = w * (sy + 2 * pad) / (sx + 2 * pad)
    top_h = w * (sz + 2 * pad) / (sx + 2 * pad)
    label_h, inner, gap_x, gap_y = 0.3, 0.1, 0.32, 0.32
    block_h = label_h + side_h + inner + top_h
    left_m, head, foot = 0.62, 0.95, 1.05
    fig_w = left_m + ncols * w + (ncols - 1) * gap_x + 0.2
    fig_h = head + nrows * block_h + (nrows - 1) * gap_y + foot

    plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 8.5})
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    # Marker area so neighbouring particles just touch at the panel's scale.
    pts_per_m = w * 72.0 / (sx + 2 * pad)
    marker = (0.9 * config.fluid.particle_spacing * pts_per_m) ** 2

    for k, ((pos, _, t), speed) in enumerate(zip(data, speeds)):
        r, c = divmod(k, ncols)
        x0 = left_m + c * (w + gap_x)
        y_top = fig_h - head - r * (block_h + gap_y)
        last_row = r == nrows - 1 or k + ncols >= n
        panels = (
            (1, y_top - label_h - side_h, side_h),
            (2, y_top - label_h - side_h - inner - top_h, top_h),
        )
        for axis, bottom, h in panels:
            ax = fig.add_axes((x0 / fig_w, bottom / fig_h, w / fig_w, h / fig_h))
            other = 2 if axis == 1 else 1  # depth coordinate for draw order
            lo, hi = (lower[1], upper[1]) if axis == 1 else (lower[2], upper[2])
            ax.set_xlim(lower[0] - pad, upper[0] + pad)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_aspect("equal")
            if small and axis == 1:
                ax.plot([lower[0], upper[0]], [0, 0], color=AXIS, lw=1.0, zorder=0.5)  # the table
            elif not small:
                ax.add_patch(patches.Rectangle((lower[0], lo), sx, hi - lo, fill=False, ec=AXIS, lw=1.0, zorder=0.5))
            # Far particles first; solids between the particles behind and in front of them.
            order = np.argsort(-pos[:, other] if axis == 1 else pos[:, other])
            split = _occlusion_level(config, other)
            if split is None:
                behind = np.zeros(len(order), dtype=bool)
            elif axis == 1:
                behind = pos[order, other] > split
            else:
                behind = pos[order, other] < split
            for layer, z in ((order[behind], 1), (order[~behind], 3)):
                ax.scatter(
                    pos[layer, 0], pos[layer, axis], s=marker, c=speed[layer], cmap=cmap, norm=norm,
                    lw=0, rasterized=True, zorder=z,
                )
            (_solids_side if axis == 1 else _solids_top)(ax, config, _Z(patches, 2))
            if small:
                _drink(ax, config, poses[k], patches, top_view=axis == 2)
            else:
                _nozzle(ax, config, patches, top_view=axis == 2)

            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.tick_params(colors=INK_2, length=2.5, width=0.6, labelsize=7.5)
            ax.xaxis.set_major_locator(MultipleLocator(0.04 if small else 0.5))
            ax.yaxis.set_major_locator(MultipleLocator(0.04 if small else 0.3 if axis == 2 else 0.5))
            for ticks in (ax.xaxis, ax.yaxis):
                ticks.set_major_formatter(FuncFormatter(lambda v, _: f"{v * (100 if small else 1):g}"))
            if axis == 1 or not last_row:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(f"x ({unit})", color=INK_2, fontsize=7.5, labelpad=2)
            if c == 0:
                ax.set_ylabel(f"{'y' if axis == 1 else 'z'} ({unit})", color=INK_2, fontsize=7.5, labelpad=3)
            else:
                ax.set_yticklabels([])
        fig.text(x0 / fig_w, (y_top - label_h + 0.07) / fig_h, f"t = {t:.2f} s", ha="left", va="bottom",
                 color=INK, fontsize=9.5, fontweight="bold")
        fig.text((x0 + w) / fig_w, (y_top - label_h + 0.07) / fig_h, f"{len(pos):,} particles", ha="right",
                 va="bottom", color=INK_2, fontsize=7.5)

    n_max = max(len(p) for p, _, _ in data)
    fig.text(left_m / fig_w, 1 - 0.28 / fig_h, title or SCENE_TITLES.get(config.name, config.name),
             color=INK, fontsize=13, fontweight="semibold", va="top")
    fig.text(
        left_m / fig_w, 1 - 0.58 / fig_h,
        f"Every particle projected onto two planes, coloured by speed · up to {n_max:,} particles · "
        f"{config.solver.upper()} solver · spacing {config.fluid.particle_spacing * 100:.1f} cm",
        color=INK_2, fontsize=8.5, va="top",
    )
    if small:
        solids = "Grey: glass. Black outlines: ice."
    else:
        solids = "Grey: obstacles" + (" and nozzle (dashed from above)." if config.emitter is not None else ".")
    cax = fig.add_axes((left_m / fig_w, 0.42 / fig_h, 2.2 / fig_w, 0.11 / fig_h))
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=INK_2, length=2, labelsize=7.5)
    bar.set_label("Particle speed (m/s)", color=INK_2, fontsize=7.5, labelpad=3)
    fig.text(
        (left_m + 2.6) / fig_w, 0.49 / fig_h, "Each block: side view (front) above, top view below. " + solids,
        color=INK_2, fontsize=7.5, va="center",
    )

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, facecolor="white")
    plt.close(fig)
    return out


class _Z:
    """``matplotlib.patches`` with every patch put at a fixed z-order."""

    def __init__(self, patches, zorder: float) -> None:
        self._patches, self._z = patches, zorder

    def __getattr__(self, name):
        cls = getattr(self._patches, name)
        return lambda *a, **k: cls(*a, zorder=self._z, **k)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sph-plot", description=__doc__.splitlines()[0])
    parser.add_argument("--cache", default="output/cache", help="Particle cache directory.")
    parser.add_argument("--times", required=True, help="Comma-separated instants in seconds, e.g. 0.25,1,3.")
    parser.add_argument("--out", required=True, help="Output image (PNG or SVG).")
    parser.add_argument("--title", default=None)
    parser.add_argument("--vmax", type=float, default=None, help="Top of the speed scale (default: 99th percentile).")
    parser.add_argument("--dpi", type=int, default=200)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    times = [float(t) for t in args.times.split(",")]
    path = snapshot_sheet(args.cache, times, args.out, title=args.title, vmax=args.vmax, dpi=args.dpi)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
