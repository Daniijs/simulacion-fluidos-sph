"""Uniform-grid neighbor search that returns every interacting particle pair at once.

The grid uses cells of side ``h`` (the smoothing radius), so all neighbors of a
particle lie in its own cell or one of the 26 surrounding cells. Instead of
looping over particles in Python, particles are sorted by a linear cell index
and candidate pairs are generated for the whole system with array operations
(a "cell list" in the CUDA/GPU sense, implemented with NumPy).

Only half of the 27-cell stencil is visited (the cell itself plus 13 "forward"
cells), so every unordered pair ``{i, j}`` is produced exactly once. Solvers can
then apply equal-and-opposite pair forces, which conserves linear momentum.
"""

from __future__ import annotations

import numpy as np

CellKey = tuple[int, int, int]

# The 13 cell offsets that are lexicographically greater than (0, 0, 0).
# Together with the particle's own cell they cover each unordered cell pair once.
_FORWARD_OFFSETS: tuple[CellKey, ...] = tuple(
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if (dx, dy, dz) > (0, 0, 0)
)


class SpatialHashGrid:
    """Cell list with cubic cells of side ``cell_size`` for O(N) pair queries."""

    def __init__(self, cell_size: float) -> None:
        if cell_size <= 0.0:
            raise ValueError("cell_size must be positive")
        self.cell_size = float(cell_size)
        self.particle_keys: np.ndarray | None = None
        self._positions: np.ndarray | None = None

    def update(self, positions: np.ndarray) -> None:
        """Bin the given ``(N, 3)`` array of active positions into grid cells."""
        self._positions = positions
        if positions.shape[0] == 0:
            self.particle_keys = None
            return
        # Floor before casting so negative coordinates map to uniform cells around 0.
        self.particle_keys = np.floor(positions / self.cell_size).astype(np.int64)

    def find_pairs(self, radius: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return all unordered pairs closer than ``radius`` (defaults to the cell size).

        Returns ``(i, j, r_ij, r2)`` where ``i`` and ``j`` are particle indices,
        ``r_ij = x_i - x_j`` and ``r2 = |r_ij|^2``. Each pair appears once.
        Coincident particles (``r2 ~ 0``) are skipped to keep kernel gradients finite.
        """
        empty_idx = np.empty(0, dtype=np.int64)
        empty = (empty_idx, empty_idx, np.empty((0, 3), dtype=np.float32), np.empty(0, dtype=np.float32))
        if self._positions is None or self.particle_keys is None:
            return empty

        radius = self.cell_size if radius is None else float(radius)
        if radius > self.cell_size + 1e-12:
            raise ValueError("radius must not exceed the grid cell size")

        positions = self._positions
        keys = self.particle_keys
        num = positions.shape[0]

        # Linear cell index on a padded box so that +-1 offsets never wrap around.
        k_min = keys.min(axis=0) - 1
        dims = keys.max(axis=0) - k_min + 2
        stride = np.array([dims[1] * dims[2], dims[2], 1], dtype=np.int64)
        cell_ids = (keys - k_min) @ stride

        order = np.argsort(cell_ids, kind="stable")
        sorted_ids = cell_ids[order]
        unique_cells, cell_start, cell_count = np.unique(sorted_ids, return_index=True, return_counts=True)
        cell_slot = np.repeat(np.arange(unique_cells.size), cell_count)
        rank = np.arange(num, dtype=np.int64)

        starts: list[np.ndarray] = []
        counts: list[np.ndarray] = []

        # Same cell: pair each particle with the ones stored after it.
        own_end = cell_start[cell_slot] + cell_count[cell_slot]
        starts.append(rank + 1)
        counts.append(own_end - (rank + 1))

        # Forward neighbor cells: pair with every particle stored in that cell.
        for dx, dy, dz in _FORWARD_OFFSETS:
            target = sorted_ids + (dx * stride[0] + dy * stride[1] + dz * stride[2])
            slot = np.searchsorted(unique_cells, target)
            slot = np.minimum(slot, unique_cells.size - 1)
            found = unique_cells[slot] == target
            starts.append(np.where(found, cell_start[slot], 0))
            counts.append(np.where(found, cell_count[slot], 0))

        start = np.concatenate(starts)
        count = np.concatenate(counts)
        src = np.tile(rank, len(starts))

        total = int(count.sum())
        if total == 0:
            return empty

        # Expand variable-length ranges [start, start + count) without a Python loop.
        nz = count > 0
        start, count, src = start[nz], count[nz], src[nz]
        first = np.cumsum(count) - count
        within = np.arange(total, dtype=np.int64) - np.repeat(first, count)
        a_sorted = np.repeat(src, count)
        b_sorted = np.repeat(start, count) + within

        i = order[a_sorted]
        j = order[b_sorted]
        r_ij = positions[i] - positions[j]
        r2 = np.einsum("ij,ij->i", r_ij, r_ij)
        keep = (r2 < radius * radius) & (r2 > 1e-12)
        return i[keep], j[keep], r_ij[keep], r2[keep]


def brute_force_pairs(positions: np.ndarray, radius: float) -> set[tuple[int, int]]:
    """Reference O(N^2) pair search used to validate the grid in tests."""
    diff = positions[:, None, :] - positions[None, :, :]
    r2 = np.einsum("ijk,ijk->ij", diff, diff)
    i, j = np.nonzero(np.triu((r2 < radius * radius) & (r2 > 1e-12), k=1))
    return set(zip(i.tolist(), j.tolist()))
