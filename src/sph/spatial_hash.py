"""Uniform spatial hash grid for O(N) neighborhood queries in 3D."""

from __future__ import annotations

from collections import defaultdict
import numpy as np

CellKey = tuple[int, int, int]

_NEIGHBOR_OFFSETS: tuple[CellKey, ...] = tuple(
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
)


class SpatialHashGrid:
    """Maps 3D particle positions into cubic cells of side `cell_size`."""

    def __init__(self, cell_size: float) -> None:
        if cell_size <= 0.0:
            raise ValueError("cell_size must be positive")
        self.cell_size = float(cell_size)
        self.cells: dict[CellKey, list[int]] = {}
        self.particle_keys: np.ndarray | None = None

    def update(self, positions: np.ndarray) -> None:
        """Rebuild the hash grid for the given `(N, 3)` array of active positions."""
        self.cells = defaultdict(list)
        num_particles = int(positions.shape[0])
        if num_particles == 0:
            self.particle_keys = None
            return

        # Floor before casting so negative coordinates map to uniform cells around 0.
        keys = np.floor(positions / self.cell_size).astype(np.int32)
        self.particle_keys = keys

        for idx, (kx, ky, kz) in enumerate(keys.tolist()):
            self.cells[(kx, ky, kz)].append(idx)

    def build_cell_neighbors(self) -> dict[CellKey, np.ndarray]:
        """Gather candidate neighbor indices from the 27-cell stencil once per occupied cell."""
        neighbors_by_cell: dict[CellKey, np.ndarray] = {}
        cells = self.cells

        for key in cells:
            cx, cy, cz = key
            candidates: list[int] = []
            for dx, dy, dz in _NEIGHBOR_OFFSETS:
                bucket = cells.get((cx + dx, cy + dy, cz + dz))
                if bucket is not None:
                    candidates.extend(bucket)
            neighbors_by_cell[key] = np.asarray(candidates, dtype=np.int32)

        return neighbors_by_cell
