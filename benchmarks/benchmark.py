"""Benchmark the solver backends on a mid-simulation dam-break state.

Usage:  python benchmarks/benchmark.py [--spacing 0.052]

Reports the wall time of one *substep* of each solver/backend and of a whole
frame. Run it on an otherwise idle machine.
"""

from __future__ import annotations

import argparse
import copy
import os
import platform
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from legacy_loop_solver import LegacyLoopSolver  # noqa: E402

from sph import FluidSimulation, scene_preset  # noqa: E402
from sph.pbf import NumbaPBFSolver, PBFSolver  # noqa: E402
from sph.solver import SPHSolver  # noqa: E402
from sph.solver_numba import NumbaSPHSolver, numba_available  # noqa: E402
from sph.spatial_hash import SpatialHashGrid  # noqa: E402


def timed(fn, repeats: int) -> float:
    fn()  # warm-up (JIT compilation, caches)
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - start) / repeats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spacing", type=float, default=None, help="Override particle spacing.")
    args = parser.parse_args()

    cfg = scene_preset("dam-break")
    if args.spacing:
        s = args.spacing
        cfg = replace(cfg, fluid=replace(cfg.fluid, particle_spacing=s, smoothing_radius=2.25 * s))
    sim = FluidSimulation(cfg)
    for f in range(40):  # let the wave develop so neighborhoods are irregular
        sim.step_frame(f)
    particles = sim.particles
    n = particles.count
    pos = particles.positions[:n].astype(np.float64)
    masses = particles.masses[:n].astype(np.float64)

    grid = SpatialHashGrid(cfg.fluid.smoothing_radius)
    grid.update(particles.positions[:n])

    def wcsph(solver):
        return lambda: solver.compute_forces(copy.copy(particles), grid)

    def pbf(solver):
        return lambda: solver.density_and_delta(pos, masses)

    rows = [("WCSPH", "legacy Python loop", wcsph(LegacyLoopSolver(cfg.fluid)), 1)]
    rows.append(("WCSPH", "NumPy (vectorized)", wcsph(SPHSolver(cfg.fluid)), 5))
    if numba_available():
        rows.append(("WCSPH", "Numba (parallel JIT)", wcsph(NumbaSPHSolver(cfg.fluid)), 50))
    rows.append(("PBF", "NumPy (vectorized)", pbf(PBFSolver(cfg.fluid, cfg.pbf)), 5))
    if numba_available():
        rows.append(("PBF", "Numba (parallel JIT)", pbf(NumbaPBFSolver(cfg.fluid, cfg.pbf)), 50))

    print(f"dam-break, {n} particles, {platform.processor() or platform.machine()}, {os.cpu_count()} threads\n")
    print("| Solver | Backend | Time per solver pass | Speed-up vs legacy |")
    print("|---|---|---:|---:|")
    baseline = None
    for solver, backend, fn, repeats in rows:
        t = timed(fn, repeats)
        if solver == "WCSPH" and baseline is None:
            baseline = t
        speedup = f"{baseline / t:.0f}x" if solver == "WCSPH" else "-"
        print(f"| {solver} | {backend} | {t * 1000:.1f} ms | {speedup} |")


if __name__ == "__main__":
    main()
