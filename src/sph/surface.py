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
        self.shape = tuple(int(n) for n in np.ceil((upper - self.origin) / self.cell).astype(int) + 1)

        # Smooth compact kernel (Poly6 profile) normalized so a full lattice of
        # particles at the rest spacing produces a field value of exactly 1.
        radius = kernel_radius * spacing
        k = int(np.ceil(radius / self.cell))
        offsets = self.cell * np.arange(-k, k + 1)
        ox, oy, oz = np.meshgrid(offsets, offsets, offsets, indexing="ij")
        r2 = ox**2 + oy**2 + oz**2
        kernel = np.clip(1.0 - r2 / radius**2, 0.0, None) ** 3
        self.kernel = kernel * (spacing / self.cell) ** 3 / kernel.sum()

    def field(self, positions: np.ndarray) -> np.ndarray:
        """Fluid-fraction field sampled on the reconstruction grid."""
        u = (np.asarray(positions, dtype=np.float64) - self.origin) / self.cell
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
