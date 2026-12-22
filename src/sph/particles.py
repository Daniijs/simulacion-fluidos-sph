"""Structure-of-Arrays (SoA) particle state container backed by NumPy."""

from __future__ import annotations

import numpy as np


class ParticleSystem:
    """Contiguous NumPy arrays storing the state of active SPH particles."""

    def __init__(self, initial_capacity: int = 10000) -> None:
        if initial_capacity <= 0:
            raise ValueError("initial_capacity must be positive")

        self.capacity = initial_capacity
        self.count = 0

        self.positions = np.zeros((self.capacity, 3), dtype=np.float32)
        self.velocities = np.zeros((self.capacity, 3), dtype=np.float32)
        self.forces = np.zeros((self.capacity, 3), dtype=np.float32)
        self.densities = np.zeros(self.capacity, dtype=np.float32)
        self.pressures = np.zeros(self.capacity, dtype=np.float32)
        self.masses = np.zeros(self.capacity, dtype=np.float32)
        self.neighbor_counts = np.zeros(self.capacity, dtype=np.int32)
        # Poses of rigid bodies coupled to the fluid, (n, 4, 3): centre + rotation rows.
        self.body_poses: np.ndarray | None = None

    def add_batch(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        mass: float,
    ) -> None:
        """Append a batch of particles with uniform mass."""
        batch_size = int(positions.shape[0])
        if batch_size == 0:
            return
        if positions.shape != (batch_size, 3) or velocities.shape != (batch_size, 3):
            raise ValueError("positions and velocities must have shape (N, 3)")

        required = self.count + batch_size
        if required > self.capacity:
            self._grow(required)

        end = self.count + batch_size
        self.positions[self.count : end] = positions
        self.velocities[self.count : end] = velocities
        self.masses[self.count : end] = mass
        self.count = end

    def _grow(self, min_capacity: int) -> None:
        new_capacity = self.capacity
        while new_capacity < min_capacity:
            new_capacity *= 2

        self.positions = self._resize_array(self.positions, (new_capacity, 3))
        self.velocities = self._resize_array(self.velocities, (new_capacity, 3))
        self.forces = self._resize_array(self.forces, (new_capacity, 3))
        self.densities = self._resize_array(self.densities, (new_capacity,))
        self.pressures = self._resize_array(self.pressures, (new_capacity,))
        self.masses = self._resize_array(self.masses, (new_capacity,))
        self.neighbor_counts = self._resize_array(self.neighbor_counts, (new_capacity,))
        self.capacity = new_capacity

    def _resize_array(self, arr: np.ndarray, new_shape: tuple[int, ...]) -> np.ndarray:
        grown = np.zeros(new_shape, dtype=arr.dtype)
        grown[: self.count] = arr[: self.count]
        return grown
