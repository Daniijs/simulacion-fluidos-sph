"""Fluid surface reconstruction: particles -> smooth scalar field -> triangle mesh.

1. Particles are splatted onto a regular grid with trilinear weights.
2. The splat is convolved (via FFT) with a smooth compact kernel, giving a
   normalized "fluid fraction" field that is ~1 inside the fluid and 0 outside.
3. Marching cubes (scikit-image) extracts the 0.5 iso-surface, with per-vertex
   normals taken from the field gradient for smooth shading.

Rendering this mesh is much faster and cleaner than rendering thousands of
metaballs, and the same mesh can be exported to Blender or any DCC tool.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sph.config import SimulationConfig
from sph.geometry import rounded_box_sdf
from sph.walls import CubeKernelMap, solid_fraction


@dataclass
class SurfaceMesh:
    vertices: np.ndarray  # (V, 3) float
    normals: np.ndarray  # (V, 3) float, unit length, pointing out of the fluid
    faces: np.ndarray  # (F, 3) int

    def to_obj(self) -> str:
        lines = [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in self.vertices]
        lines += [f"vn {x:.4f} {y:.4f} {z:.4f}" for x, y, z in self.normals]
        lines += [f"f {a}//{a} {b}//{b} {c}//{c}" for a, b, c in self.faces + 1]
        return "\n".join(lines) + "\n"


def _fft_convolve(field: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    shape = [f + k - 1 for f, k in zip(field.shape, kernel.shape)]
    axes = (0, 1, 2)
    spectrum = np.fft.rfftn(field, shape, axes=axes) * np.fft.rfftn(kernel, shape, axes=axes)
    full = np.fft.irfftn(spectrum, shape, axes=axes)
    r = [k // 2 for k in kernel.shape]
    return full[r[0] : r[0] + field.shape[0], r[1] : r[1] + field.shape[1], r[2] : r[2] + field.shape[2]]


class SurfaceReconstructor:
    """Builds a watertight triangle mesh of the fluid from particle positions."""

    def __init__(
        self,
        config: SimulationConfig,
        resolution: float = 0.5,
        kernel_radius: float | None = None,
        iso_level: float | None = None,
    ) -> None:
        """``resolution`` and ``kernel_radius`` are multiples of the particle spacing.

        ``kernel_radius`` and ``iso_level`` default to the scene's
        ``surface_kernel_radius`` and ``surface_iso_level``.
        """
        try:
            from skimage.measure import marching_cubes
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Surface meshing needs scikit-image: pip install -e .[render]") from exc
        self._marching_cubes = marching_cubes
        self.config = config
        self.kernel_support = 0.0  # set below, in metres

        if kernel_radius is None:
            kernel_radius = config.surface_kernel_radius
        if iso_level is None:
            iso_level = config.surface_iso_level
        spacing = config.fluid.particle_spacing
        self.cell = spacing * resolution
        self.iso_level = iso_level
        tank = config.tank
        pad = (kernel_radius + 2) * spacing
        self.origin = np.array([tank.x_min, tank.y_min, tank.z_min]) - pad
        upper = np.array([tank.x_max, tank.y_max, tank.z_max]) + pad
        if config.glass is not None:  # mesh the glass and its surroundings, not the whole empty domain
            g, reach = config.glass, 2.2 * config.glass.outer_radius
            self.origin = np.maximum(self.origin, [g.x - reach, tank.y_min - pad, g.z - reach])
            upper = np.minimum(upper, [g.x + reach, 2.2 * g.rim, g.z + reach])
        self.shape = tuple(int(n) for n in np.ceil((upper - self.origin) / self.cell).astype(int) + 1)

        # Smooth compact kernel (Poly6 profile) normalized so a full lattice of
        # particles at the rest spacing produces a field value of exactly 1.
        radius = self.kernel_support = kernel_radius * spacing
        k = int(np.ceil(radius / self.cell))
        offsets = self.cell * np.arange(-k, k + 1)
        ox, oy, oz = np.meshgrid(offsets, offsets, offsets, indexing="ij")
        r2 = ox**2 + oy**2 + oz**2
        kernel = np.clip(1.0 - r2 / radius**2, 0.0, None) ** 3
        self.kernel = kernel * (spacing / self.cell) ** 3 / kernel.sum()
        self._cube_maps: dict[tuple[float, float], CubeKernelMap] = {}

    def field(self, positions: np.ndarray) -> np.ndarray:
        """Fluid-fraction field sampled on the reconstruction grid."""
        u = (np.asarray(positions, dtype=np.float64) - self.origin) / self.cell
        u = u[np.all((u >= 0) & (u < np.array(self.shape) - 1), axis=1)]
        base = np.floor(u).astype(np.int64)
        t = u - base
        size = int(np.prod(self.shape))
        splat = np.zeros(size)
        strides = np.array([self.shape[1] * self.shape[2], self.shape[2], 1])
        for cx in (0, 1):
            wx = t[:, 0] if cx else 1.0 - t[:, 0]
            for cy in (0, 1):
                wy = t[:, 1] if cy else 1.0 - t[:, 1]
                for cz in (0, 1):
                    wz = t[:, 2] if cz else 1.0 - t[:, 2]
                    idx = (base + (cx, cy, cz)) @ strides
                    valid = (idx >= 0) & (idx < size)
                    splat += np.bincount(idx[valid], weights=(wx * wy * wz)[valid], minlength=size)
        return _fft_convolve(splat.reshape(self.shape), self.kernel)

    def sample(self, field: np.ndarray, positions: np.ndarray) -> np.ndarray:
        """Trilinearly interpolate ``field`` at ``positions``."""
        u = (np.asarray(positions, dtype=np.float64) - self.origin) / self.cell
        upper = np.array(self.shape) - 2
        base = np.clip(np.floor(u).astype(np.int64), 0, upper)
        t = np.clip(u - base, 0.0, 1.0)
        out = np.zeros(len(u))
        for cx in (0, 1):
            wx = t[:, 0] if cx else 1.0 - t[:, 0]
            for cy in (0, 1):
                wy = t[:, 1] if cy else 1.0 - t[:, 1]
                for cz in (0, 1):
                    wz = t[:, 2] if cz else 1.0 - t[:, 2]
                    out += wx * wy * wz * field[base[:, 0] + cx, base[:, 1] + cy, base[:, 2] + cz]
        return out

    # ------------------------------------------------- contact with glass and ice
    def wet_solids(self, field: np.ndarray, bodies: np.ndarray | None = None) -> np.ndarray:
        """Make the fluid meet the glass and the ice cleanly.

        Next to a solid the smoothing kernel is partly empty, so the raw surface
        pulls away from the wall and leaves an air gap, which renders as a silver
        mirror. The field is divided by the kernel fraction outside the solids
        and then carried ``overlap`` into them, so that the two refractive
        volumes share the interface.
        """
        s = self.config.fluid.particle_spacing
        inset, overlap = 0.4 * s, 0.5 * s
        out = field.copy()

        def blend(idx: tuple, depth: np.ndarray, source: np.ndarray, fraction: np.ndarray) -> None:
            """``depth`` is how far each cell is inside the solid (negative outside)."""
            value = self.sample(field, source) / np.maximum(1.0 - fraction, 0.3)
            fade = np.clip(1.0 - (depth - 0.5 * overlap) / overlap, 0.0, 1.0)
            # Inside the solid the field only says wet or dry: a constant level keeps
            # the hidden face of the liquid flat instead of imprinting the particles.
            out[idx] = np.where(depth > 0.0, np.minimum(value, 1.25 * self.iso_level), np.minimum(value, 1.0)) * fade

        glass = self.config.glass
        if glass is not None:
            r = glass.outer_radius
            lower = [glass.x - r, glass.base_top - glass.wall, glass.z - r]
            idx, pts = self._cells(lower, [glass.x + r, glass.rim, glass.z + r])
            axis = np.array([glass.x, 0.0, glass.z])
            rel = pts - axis
            rho = np.hypot(rel[:, 0], rel[:, 2])
            wall, floor = rho - glass.inner_radius, glass.base_top - pts[:, 1]
            depth = np.maximum(wall, floor)
            keep = (depth > -self.kernel_support) & (rho < glass.outer_radius - 0.25 * glass.wall)
            idx, rel, rho, depth = tuple(i[keep] for i in idx), rel[keep], rho[keep], depth[keep]
            shrink = np.minimum(1.0, (glass.inner_radius - inset) / np.maximum(rho, 1e-9))
            height = np.maximum(rel[:, 1], glass.base_top + inset)
            src = np.stack([rel[:, 0] * shrink, height, rel[:, 2] * shrink], axis=1)
            gap_wall = glass.inner_radius - rho * shrink
            fraction = solid_fraction(gap_wall, self.kernel_support)
            fraction = 1.0 - (1.0 - fraction) * (1.0 - solid_fraction(height - glass.base_top, self.kernel_support))
            blend(idx, depth, src + axis, fraction)

        if bodies is not None:
            field = out.copy()  # cubes touch liquid that already reaches the glass
            for cube, pose in zip(self.config.ice, bodies, strict=True):
                radius = cube.rounding * cube.size
                half = 0.5 * cube.size - radius
                if (half, radius) not in self._cube_maps:
                    self._cube_maps[half, radius] = CubeKernelMap(half, radius, self.kernel_support)
                reach = 0.87 * cube.size + self.kernel_support
                idx, pts = self._cells(pose[0] - reach, pose[0] + reach)
                local = (pts - pose[0]) @ pose[1:]
                dist, normal = rounded_box_sdf(local, half, radius)
                keep = (dist < self.kernel_support) & (dist > -2.0 * overlap)
                idx, local, dist, normal = tuple(i[keep] for i in idx), local[keep], dist[keep], normal[keep]
                src = local + normal * np.maximum(inset - dist, 0.0)[:, None]
                fraction, _ = self._cube_maps[half, radius](src)
                blend(idx, -dist, src @ pose[1:].T + pose[0], fraction)
                field = out.copy()
        return out

    def snap_to_solids(self, mesh: SurfaceMesh, bodies: np.ndarray | None = None) -> SurfaceMesh:
        """Replace the hidden faces of the liquid by the exact shape of the solid behind them.

        Refraction amplifies every ripple of the mesh, so the vertices that lie
        inside the glass or a cube are moved to a constant depth and given the
        solid's own normal.
        """
        depth = 0.4 * self.config.fluid.particle_spacing
        v, n = mesh.vertices.copy(), mesh.normals.copy()

        def snap(idx: np.ndarray, shift: np.ndarray, into: np.ndarray) -> None:
            """Move vertices along ``into`` (unit, towards the solid) where the surface faces that way."""
            facing = np.einsum("ij,ij->i", n[idx], into) > 0.7
            v[idx[facing]] += shift[facing, None] * into[facing]
            n[idx[facing]] = into[facing]

        glass = self.config.glass
        if glass is not None:
            rel = v - (glass.x, 0.0, glass.z)
            rho = np.hypot(rel[:, 0], rel[:, 2])
            inside = (rho < glass.outer_radius - 0.25 * glass.wall) & (v[:, 1] < glass.rim)
            idx = np.flatnonzero(inside & (rho > glass.inner_radius) & (v[:, 1] > glass.base_top - 2 * depth))
            radial = np.stack([rel[idx, 0], np.zeros(len(idx)), rel[idx, 2]], axis=1) / rho[idx, None]
            snap(idx, glass.inner_radius + depth - rho[idx], radial)
            idx = np.flatnonzero(inside & (v[:, 1] < glass.base_top))
            snap(idx, v[idx, 1] - (glass.base_top - depth), np.tile([0.0, -1.0, 0.0], (len(idx), 1)))
        if bodies is not None:
            for cube, pose in zip(self.config.ice, bodies, strict=True):
                near = np.flatnonzero(np.abs(v - pose[0]).max(axis=1) < cube.size)
                radius = cube.rounding * cube.size
                dist, normal = rounded_box_sdf((v[near] - pose[0]) @ pose[1:], 0.5 * cube.size - radius, radius)
                hit = dist < 0.0
                snap(near[hit], dist[hit] + depth, -normal[hit] @ pose[1:].T)
        return SurfaceMesh(vertices=v, normals=n, faces=mesh.faces)

    def _cells(self, lower, upper) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
        """Indices and positions of the grid nodes inside an axis-aligned box."""
        lo = np.clip(np.floor((np.asarray(lower) - self.origin) / self.cell).astype(int), 0, np.array(self.shape) - 1)
        hi = np.clip(np.ceil((np.asarray(upper) - self.origin) / self.cell).astype(int) + 1, 1, self.shape)
        grid = np.meshgrid(*(np.arange(a, b) for a, b in zip(lo, hi, strict=True)), indexing="ij")
        idx = tuple(g.ravel() for g in grid)
        return idx, self.origin + self.cell * np.stack(idx, axis=1)

    def spray_mask(self, positions: np.ndarray, field: np.ndarray | None = None) -> np.ndarray:
        """Particles far from the meshed fluid: isolated spray drops.

        Particles just under the iso level sit on the mesh boundary and are
        already represented by it, so the cut-off is well below ``iso_level``.
        """
        if len(positions) == 0:
            return np.zeros(0, dtype=bool)
        if field is None:
            field = self.field(positions)
        # A lone particle peaks at the kernel's central value; anything denser
        # than ~1 particle but still unmeshed sits on the mesh boundary.
        lone_peak = float(self.kernel.max())
        cutoff = min(self.iso_level, max(0.35 * self.iso_level, 1.02 * lone_peak))
        return self.sample(field, positions) < cutoff

    def mesh(self, positions: np.ndarray, field: np.ndarray | None = None) -> SurfaceMesh | None:
        """Extract the iso-surface mesh, or ``None`` if there is no fluid."""
        if len(positions) == 0:
            return None
        phi = self.field(positions) if field is None else field
        if phi.max() <= self.iso_level:
            return None
        verts, faces, normals, _ = self._marching_cubes(
            phi, level=self.iso_level, spacing=(self.cell,) * 3, gradient_direction="descent"
        )
        return SurfaceMesh(vertices=verts + self.origin, normals=normals, faces=faces.astype(np.int64))
