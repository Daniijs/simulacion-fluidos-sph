"""Unit and physics tests for the SPH fluid simulation package."""

from __future__ import annotations

import copy
import importlib.util
import struct
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from sph.collisions import (
    resolve_box_collision,
    resolve_cylinder_collision,
    resolve_sphere_collision,
    resolve_tank_collisions,
)
from sph.config import (
    SCENE_PRESETS,
    BoxObstacle,
    CylinderObstacle,
    FluidConfig,
    InitialBlockConfig,
    SimulationConfig,
    SphereObstacle,
    TankBounds,
    scene_preset,
)
from sph.emitter import CircularLayerEmitter, generate_fluid_block
from sph.exporters.cache import CacheExporter, cached_frames, load_frame, load_meta
from sph.exporters.povray import PovRayExporter
from sph.exporters.realflow import RealFlowExporter
from sph.integrator import step_semi_implicit_euler
from sph.particles import ParticleSystem
from sph.pbf import NumbaPBFSolver, PBFSolver
from sph.simulation import FluidSimulation
from sph.solver import SPHSolver
from sph.solver_numba import numba_available
from sph.spatial_hash import SpatialHashGrid, brute_force_pairs

try:
    import skimage  # noqa: F401

    HAS_SKIMAGE = True
except ImportError:  # pragma: no cover
    HAS_SKIMAGE = False


def small_tank_config(**overrides) -> SimulationConfig:
    """A 1.5k-particle water column in a small tank: fast enough for unit tests."""
    s = 0.04
    fluid = FluidConfig(particle_spacing=s, particle_radius=0.022, smoothing_radius=2.25 * s, viscosity=5.0)
    tank = TankBounds(x_min=-0.3, x_max=0.3, y_min=0.0, y_max=1.0, z_min=-0.3, z_max=0.3)
    block = InitialBlockConfig(
        min_corner=(-0.28 + s / 2, 0.02 + s / 2, -0.28 + s / 2), max_corner=(0.27, 0.42, 0.27), jitter_ratio=0.05
    )
    return replace(SimulationConfig(name="test", fluid=fluid, tank=tank, initial_block=block), **overrides)


def settled_particles(config: SimulationConfig, frames: int = 15) -> ParticleSystem:
    sim = FluidSimulation(config, backend="numpy")
    for f in range(frames):
        sim.step_frame(f)
    return sim.particles


class TestParticleSystem(unittest.TestCase):
    def test_add_batch_and_auto_grow(self) -> None:
        ps = ParticleSystem(initial_capacity=4)
        pos = np.arange(18, dtype=np.float32).reshape(6, 3)
        vel = np.ones((6, 3), dtype=np.float32)
        ps.add_batch(pos, vel, mass=0.01)

        self.assertEqual(ps.count, 6)
        self.assertGreaterEqual(ps.capacity, 6)
        np.testing.assert_allclose(ps.positions[:6], pos)
        np.testing.assert_allclose(ps.masses[:6], 0.01)


class TestNeighborSearch(unittest.TestCase):
    def test_negative_coordinates_use_floor(self) -> None:
        grid = SpatialHashGrid(cell_size=0.1)
        grid.update(np.array([[-0.05, 0.0, 0.0], [0.05, 0.0, 0.0]], dtype=np.float32))
        self.assertEqual(tuple(grid.particle_keys[0].tolist()), (-1, 0, 0))
        self.assertEqual(tuple(grid.particle_keys[1].tolist()), (0, 0, 0))

    def test_pairs_match_brute_force(self) -> None:
        rng = np.random.default_rng(7)
        positions = rng.uniform(-0.5, 0.5, size=(800, 3)).astype(np.float32)
        radius = 0.09
        grid = SpatialHashGrid(radius)
        grid.update(positions)
        i, j, r_ij, r2 = grid.find_pairs()

        found = set(zip(np.minimum(i, j).tolist(), np.maximum(i, j).tolist()))
        self.assertEqual(len(found), len(i), "each unordered pair must appear exactly once")
        self.assertEqual(found, brute_force_pairs(positions, radius))
        np.testing.assert_allclose(r_ij, positions[i] - positions[j], atol=1e-6)
        np.testing.assert_allclose(r2, np.sum(r_ij * r_ij, axis=1), rtol=1e-5)


class TestCollisions(unittest.TestCase):
    def test_tank_clamps_and_reflects(self) -> None:
        ps = ParticleSystem(initial_capacity=2)
        ps.add_batch(
            np.array([[-5.0, -1.0, 5.0]], dtype=np.float32),
            np.array([[-2.0, -3.0, 4.0]], dtype=np.float32),
            mass=0.01,
        )
        tank = TankBounds(x_min=-1.0, x_max=1.0, y_min=0.0, y_max=2.0, z_min=-1.0, z_max=1.0, wall_thickness=0.05)
        resolve_tank_collisions(ps, tank)

        np.testing.assert_allclose(ps.positions[0], [-0.95, 0.05, 0.95], atol=1e-5)
        self.assertGreater(float(ps.velocities[0, 0]), 0.0)
        self.assertGreater(float(ps.velocities[0, 1]), 0.0)
        self.assertLess(float(ps.velocities[0, 2]), 0.0)

    def test_sphere_pushes_particle_out_and_rebounds(self) -> None:
        ps = ParticleSystem(initial_capacity=2)
        ps.add_batch(np.array([[0.0, 0.2, 0.0]], np.float32), np.array([[0.0, -2.0, 0.0]], np.float32), mass=0.01)
        resolve_sphere_collision(ps, SphereObstacle(center=(0.0, 0.0, 0.0), radius=0.5, restitution=0.5, friction=1.0))
        self.assertGreaterEqual(float(np.linalg.norm(ps.positions[0])), 0.5)
        self.assertGreater(float(ps.velocities[0, 1]), 0.0)

    def test_cylinder_pushes_particle_out_radially(self) -> None:
        ps = ParticleSystem(initial_capacity=2)
        ps.add_batch(np.array([[0.05, 0.4, 0.0]], np.float32), np.array([[-1.5, 0.0, 0.0]], np.float32), mass=0.01)
        cyl = CylinderObstacle(x=0.0, z=0.0, radius=0.2, y_min=0.0, y_max=1.0, restitution=0.5, friction=1.0)
        resolve_cylinder_collision(ps, cyl)
        self.assertGreaterEqual(float(ps.positions[0, 0]), 0.2)
        self.assertGreater(float(ps.velocities[0, 0]), 0.0)

    def test_box_projects_to_nearest_face(self) -> None:
        ps = ParticleSystem(initial_capacity=2)
        ps.add_batch(np.array([[0.1, 0.19, 0.0]], np.float32), np.array([[0.0, -2.0, 0.0]], np.float32), mass=0.01)
        box = BoxObstacle(min_corner=(0.0, 0.0, -0.5), max_corner=(0.5, 0.2, 0.5), restitution=0.5, friction=1.0)
        resolve_box_collision(ps, box)
        self.assertGreaterEqual(float(ps.positions[0, 1]), 0.2)
        self.assertGreater(float(ps.velocities[0, 1]), 0.0)


class TestConfig(unittest.TestCase):
    def test_particle_mass_gives_rest_density_on_lattice(self) -> None:
        cfg = small_tank_config(solver="wcsph")
        ps = ParticleSystem(initial_capacity=4096)
        s = cfg.fluid.particle_spacing
        axis = s * np.arange(-5, 6)
        lattice = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
        ps.add_batch(lattice, np.zeros_like(lattice), cfg.fluid.particle_mass)
        grid = SpatialHashGrid(cfg.fluid.smoothing_radius)
        grid.update(ps.positions[: ps.count])
        SPHSolver(cfg.fluid).compute_forces(ps, grid)
        center = int(np.argmin(np.linalg.norm(lattice, axis=1)))
        self.assertAlmostEqual(float(ps.densities[center]), cfg.fluid.rest_density, delta=1e-3)

    def test_time_step_respects_cfl_for_wcsph(self) -> None:
        cfg = small_tank_config(solver="wcsph")
        dt, substeps = cfg.time_step()
        self.assertLessEqual(dt, 0.4 * cfg.fluid.smoothing_radius / cfg.fluid.speed_of_sound)
        self.assertAlmostEqual(dt * substeps, cfg.frame_time)
        pbf_dt, pbf_substeps = small_tank_config(solver="pbf").time_step()
        self.assertEqual(pbf_substeps, cfg.pbf.substeps)
        self.assertGreater(pbf_dt, dt)


class TestWCSPH(unittest.TestCase):
    def test_internal_forces_conserve_momentum(self) -> None:
        cfg = small_tank_config(solver="wcsph", fluid=replace(small_tank_config().fluid, max_acceleration=1e9))
        ps = copy.deepcopy(settled_particles(cfg, frames=5))
        grid = SpatialHashGrid(cfg.fluid.smoothing_radius)
        grid.update(ps.positions[: ps.count])
        SPHSolver(cfg.fluid).compute_forces(ps, grid)
        forces = ps.forces[: ps.count].astype(np.float64)
        self.assertGreater(np.abs(forces).max(), 0.0)
        self.assertLess(np.abs(forces.sum(axis=0)).max(), 1e-6 * np.abs(forces).sum())

    def test_euler_applies_gravity(self) -> None:
        ps = ParticleSystem(initial_capacity=2)
        ps.add_batch(np.zeros((1, 3), np.float32), np.zeros((1, 3), np.float32), mass=1.0)
        step_semi_implicit_euler(ps, dt=0.1, gravity=(0.0, -10.0, 0.0))
        self.assertAlmostEqual(float(ps.velocities[0, 1]), -1.0, places=5)
        self.assertAlmostEqual(float(ps.positions[0, 1]), -0.1, places=5)

    @unittest.skipUnless(numba_available(), "numba not installed")
    def test_numba_backend_matches_numpy(self) -> None:
        from sph.solver_numba import NumbaSPHSolver

        cfg = small_tank_config(solver="wcsph")
        ps = settled_particles(cfg, frames=5)
        reference, compiled = copy.deepcopy(ps), copy.deepcopy(ps)
        grid = SpatialHashGrid(cfg.fluid.smoothing_radius)
        grid.update(ps.positions[: ps.count])
        SPHSolver(cfg.fluid).compute_forces(reference, grid)
        NumbaSPHSolver(cfg.fluid).compute_forces(compiled, grid)
        n = ps.count
        np.testing.assert_allclose(compiled.densities[:n], reference.densities[:n], rtol=1e-5)
        np.testing.assert_array_equal(compiled.neighbor_counts[:n], reference.neighbor_counts[:n])
        scale = np.abs(reference.forces[:n]).max()
        np.testing.assert_allclose(compiled.forces[:n], reference.forces[:n], atol=1e-4 * scale)


class TestPBF(unittest.TestCase):
    def test_density_constraint_is_enforced(self) -> None:
        cfg = small_tank_config(solver="pbf")
        sim = FluidSimulation(cfg, backend="numpy")
        for f in range(40):
            sim.step_frame(f)
        n = sim.particles.count
        density = sim.particles.densities[:n]
        speed = np.linalg.norm(sim.particles.velocities[:n], axis=1)
        # Unilateral constraint: no particle should be noticeably compressed.
        self.assertLess(float(density.max()), 1.02 * cfg.fluid.rest_density)
        # The column settles instead of "boiling".
        self.assertLess(float(np.sqrt(np.mean(speed**2))), 0.3)
        self.assertTrue(np.all(np.isfinite(sim.particles.positions[:n])))

    def test_position_correction_conserves_momentum(self) -> None:
        cfg = small_tank_config(solver="pbf")
        ps = settled_particles(cfg, frames=3)
        solver = PBFSolver(cfg.fluid, cfg.pbf)
        pos = ps.positions[: ps.count].astype(np.float64)
        pos += np.random.default_rng(1).normal(scale=0.004, size=pos.shape)  # compress locally
        _, delta = solver.density_and_delta(pos, ps.masses[: ps.count].astype(np.float64))
        self.assertGreater(np.abs(delta).max(), 0.0)
        self.assertLess(np.abs(delta.sum(axis=0)).max(), 1e-9 + 1e-8 * np.abs(delta).sum())

    @unittest.skipUnless(numba_available(), "numba not installed")
    def test_numba_backend_matches_numpy(self) -> None:
        cfg = small_tank_config(solver="pbf")
        ps = settled_particles(cfg, frames=3)
        pos = ps.positions[: ps.count].astype(np.float64)
        pos += np.random.default_rng(2).normal(scale=0.004, size=pos.shape)
        masses = ps.masses[: ps.count].astype(np.float64)
        d_ref, x_ref = PBFSolver(cfg.fluid, cfg.pbf).density_and_delta(pos, masses)
        d_jit, x_jit = NumbaPBFSolver(cfg.fluid, cfg.pbf).density_and_delta(pos, masses)
        np.testing.assert_allclose(d_jit, d_ref, rtol=1e-6)
        np.testing.assert_allclose(x_jit, x_ref, atol=1e-6 * np.abs(x_ref).max())


class TestScenesAndExporters(unittest.TestCase):
    def test_all_scene_presets_and_exporters(self) -> None:
        for name in SCENE_PRESETS:
            cfg = replace(scene_preset(name), total_frames=2, substeps=1)
            with tempfile.TemporaryDirectory() as tmp:
                sim = FluidSimulation(
                    config=cfg,
                    exporters=[
                        PovRayExporter(Path(tmp) / "pov", surface="blob"),
                        RealFlowExporter(Path(tmp) / "rf"),
                        CacheExporter(Path(tmp) / "cache"),
                    ],
                )
                sim.run(log_every=0)
                n = sim.particles.count
                self.assertGreater(n, 0)
                self.assertTrue(np.all(np.isfinite(sim.particles.positions[:n])))

                pov_text = (Path(tmp) / "pov" / "render_0001.pov").read_text(encoding="utf-8")
                self.assertIn("blob {", pov_text)
                self.assertIn("fade_power 1001", pov_text)
                self.assertNotIn("photons", pov_text)
                self.assertEqual("// Nozzle" in pov_text, cfg.emitter is not None)
                # Components must precede modifiers such as `sturm` (POV-Ray grammar).
                self.assertLess(pov_text.index("sphere {", pov_text.index("blob {")), pov_text.index("sturm"))

                rf_bytes = (Path(tmp) / "rf" / "rf_particles_00001.bin").read_bytes()
                self.assertEqual(struct.unpack("<I", rf_bytes[:4])[0], 0xFABADA)
                header_size = 4 + 250 + struct.calcsize("<hfifiiif18f")
                record = struct.calcsize("<3f3f3f3f3fi3fh7fi")
                self.assertEqual(len(rf_bytes), header_size + n * record + struct.calcsize("<i2B"))
                first = struct.unpack_from("<3f", rf_bytes, header_size)
                np.testing.assert_allclose(first, sim.particles.positions[0], rtol=1e-6)

                cache = Path(tmp) / "cache"
                self.assertEqual(load_meta(cache)["scene"], name)
                self.assertEqual(cached_frames(cache), [0, 1])
                pos, _, t = load_frame(cache, 1)
                np.testing.assert_allclose(pos, sim.particles.positions[:n])
                self.assertGreater(t, 0.0)

    @unittest.skipUnless(HAS_SKIMAGE, "scikit-image not installed")
    def test_surface_mesh_encloses_fluid_block(self) -> None:
        from sph.surface import SurfaceReconstructor

        cfg = small_tank_config()
        pos, _ = generate_fluid_block(cfg.initial_block, cfg.fluid)
        mesh = SurfaceReconstructor(cfg).mesh(pos)
        self.assertIsNotNone(mesh)
        lo, hi = pos.min(axis=0), pos.max(axis=0)
        s = cfg.fluid.particle_spacing
        np.testing.assert_array_less(mesh.vertices.min(axis=0), lo + 1e-6)
        np.testing.assert_array_less(hi - 1e-6, mesh.vertices.max(axis=0))
        np.testing.assert_array_less(mesh.vertices.max(axis=0), hi + 2 * s)
        np.testing.assert_allclose(np.linalg.norm(mesh.normals, axis=1), 1.0, atol=1e-3)
        # Normals on the top face point up (out of the fluid).
        top = mesh.vertices[:, 1] > hi[1]
        self.assertGreater(float(mesh.normals[top, 1].mean()), 0.8)

    @unittest.skipUnless(HAS_SKIMAGE, "scikit-image not installed")
    def test_isolated_particles_are_spray_and_block_is_not(self) -> None:
        from sph.surface import SurfaceReconstructor

        cfg = small_tank_config()
        block, _ = generate_fluid_block(cfg.initial_block, cfg.fluid)
        drop = np.array([[0.0, cfg.tank.y_max - 0.1, 0.0]], dtype=np.float32)
        pos = np.vstack([block, drop])
        spray = SurfaceReconstructor(cfg).spray_mask(pos)
        self.assertTrue(spray[-1])
        self.assertFalse(spray[:-1].any())


class TestEmitters(unittest.TestCase):
    def test_estimate_matches_emitted_count(self) -> None:
        cfg = scene_preset("classic")
        emitter = CircularLayerEmitter(cfg.emitter, cfg.fluid)
        layer_pos, _ = emitter.generate_layer()
        self.assertEqual(emitter.estimate_total_particles(), layer_pos.shape[0] * cfg.emitter.total_layers)

    def test_layers_are_evenly_spaced_whatever_the_substep(self) -> None:
        cfg = scene_preset("jet")
        emitter_cfg = replace(cfg.emitter, axial_jitter=0.0, total_layers=40)
        speed = float(np.linalg.norm(emitter_cfg.velocity))
        for dt in (0.0013, 0.0021, 0.0050):  # none divides the emission interval
            particles = ParticleSystem(initial_capacity=4096)
            emitter = CircularLayerEmitter(emitter_cfg, cfg.fluid)
            centers = []
            while emitter.layers_emitted < emitter_cfg.total_layers:
                before = particles.count
                emitter.step(particles, dt)
                if particles.count > before:
                    centers.append(before)  # first particle of a layer is its center
                # Ballistic advance without gravity: spacing must stay v * interval.
                particles.positions[: particles.count] += particles.velocities[: particles.count] * dt
            y = particles.positions[centers, 1]
            np.testing.assert_allclose(np.diff(y), speed * emitter.layer_interval, rtol=1e-3)

    def test_free_jet_stays_a_coherent_column(self) -> None:
        cfg = replace(scene_preset("jet"), spheres=())
        sim = FluidSimulation(cfg)
        for frame in range(24):
            sim.step_frame(frame)
        n = sim.particles.count
        pos, vel = sim.particles.positions[:n], sim.particles.velocities[:n]
        falling = (pos[:, 1] > 0.3) & (vel[:, 1] < -1.5)
        ex, _, ez = cfg.emitter.position
        radius = np.hypot(pos[falling, 0] - ex, pos[falling, 2] - ez)
        self.assertGreater(falling.sum(), 500)
        # No sideways spray, and the column does not open up into a cone.
        self.assertLess(np.hypot(vel[falling, 0], vel[falling, 2]).mean(), 0.05)
        self.assertLess(radius.max(), cfg.emitter.column_radius + cfg.fluid.particle_spacing)

    def test_sphere_stand_is_a_real_obstacle(self) -> None:
        cfg = scene_preset("jet")
        sphere = cfg.spheres[0]
        stand = sphere.stand(cfg.tank.y_min)
        self.assertIsNotNone(stand)
        self.assertAlmostEqual(stand.radius, sphere.stand_ratio * sphere.radius)
        self.assertIsNone(replace(sphere, stand_ratio=0.0).stand(cfg.tank.y_min))

        # A particle inside the post is pushed out to its surface, so the
        # water flows around the stand instead of through it.
        sim = FluidSimulation(cfg)
        cx, _, cz = sphere.center
        sim.particles.add_batch(
            np.array([[cx + 0.3 * stand.radius, 0.1, cz]], dtype=np.float32),
            np.array([[-0.5, 0.0, 0.0]], dtype=np.float32),
            cfg.fluid.particle_mass,
        )
        sim.collide(sim.particles)
        x, _, z = sim.particles.positions[0]
        self.assertGreaterEqual(np.hypot(x - cx, z - cz), stand.radius)
        self.assertGreaterEqual(sim.particles.velocities[0, 0], 0.0)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "needs matplotlib")
    def test_snapshot_sheet_from_cache(self) -> None:
        from sph.plots import snapshot_sheet

        cfg = scene_preset("jet")
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            sim = FluidSimulation(cfg, exporters=[CacheExporter(cache)])
            for frame in range(4):
                sim.step_frame(frame)
            out = snapshot_sheet(cache, [0.02, 0.06], Path(tmp) / "sheet.png", dpi=40)
            self.assertTrue(out.exists())
            self.assertGreater(out.stat().st_size, 1000)

    def test_dam_break_block_generation(self) -> None:
        cfg = scene_preset("dam-break")
        pos, vel = generate_fluid_block(cfg.initial_block, cfg.fluid)
        self.assertGreater(pos.shape[0], 10000)
        self.assertEqual(pos.shape, vel.shape)


if __name__ == "__main__":
    unittest.main()
