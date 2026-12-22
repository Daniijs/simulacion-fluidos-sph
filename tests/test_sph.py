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
    resolve_tumbler_collision,
)
from sph.config import (
    SCENE_PRESETS,
    BoxObstacle,
    CylinderObstacle,
    EmitterConfig,
    FluidConfig,
    IceCubeConfig,
    InitialBlockConfig,
    PBFConfig,
    SimulationConfig,
    SphereObstacle,
    TankBounds,
    TumblerConfig,
    scene_preset,
)
from sph.emitter import CircularLayerEmitter, generate_fluid_block
from sph.exporters.cache import CacheExporter, cached_frames, load_frame, load_meta
from sph.exporters.povray import PovRayExporter
from sph.exporters.realflow import RealFlowExporter
from sph.geometry import rotation_matrix
from sph.integrator import step_semi_implicit_euler
from sph.particles import ParticleSystem
from sph.pbf import NumbaPBFSolver, PBFSolver
from sph.rigid import RigidBodySystem, RigidCube
from sph.simulation import FluidSimulation
from sph.solver import SPHSolver
from sph.solver_numba import numba_available
from sph.spatial_hash import SpatialHashGrid, brute_force_pairs
from sph.walls import CubeKernelMap, solid_fraction, solid_gradient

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
        _, delta, _ = solver.density_and_delta(pos, ps.masses[: ps.count].astype(np.float64))
        self.assertGreater(np.abs(delta).max(), 0.0)
        self.assertLess(np.abs(delta.sum(axis=0)).max(), 1e-9 + 1e-8 * np.abs(delta).sum())

    @unittest.skipUnless(numba_available(), "numba not installed")
    def test_numba_backend_matches_numpy(self) -> None:
        cfg = small_tank_config(solver="pbf")
        ps = settled_particles(cfg, frames=3)
        pos = ps.positions[: ps.count].astype(np.float64)
        pos += np.random.default_rng(2).normal(scale=0.004, size=pos.shape)
        masses = ps.masses[: ps.count].astype(np.float64)
        d_ref, x_ref, _ = PBFSolver(cfg.fluid, cfg.pbf).density_and_delta(pos, masses)
        d_jit, x_jit, _ = NumbaPBFSolver(cfg.fluid, cfg.pbf).density_and_delta(pos, masses)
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
                # Drinks are poured from outside the picture, so they show no nozzle.
                self.assertEqual("// Nozzle" in pov_text, cfg.emitter is not None and cfg.glass is None)
                self.assertEqual("// Tumbler" in pov_text, cfg.glass is not None)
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


class TestGlassAndIce(unittest.TestCase):
    """Small-scale scene ingredients: glass, tilted pour, surface tension, rigid ice."""

    def test_tilted_emitter_layer_is_perpendicular_to_the_jet(self) -> None:
        fluid = FluidConfig(particle_spacing=0.002, smoothing_radius=0.0045)
        emitter = CircularLayerEmitter(EmitterConfig(velocity=(0.6, -0.8, 0.1), column_radius=0.006), fluid)
        pos, vel = emitter.generate_layer(theta_offset=0.3)
        offsets = pos - pos[0]
        np.testing.assert_allclose(offsets @ vel[0], 0.0, atol=1e-6)
        self.assertAlmostEqual(np.linalg.norm(offsets, axis=1).max(), 0.006, places=5)

    def test_tumbler_keeps_inside_in_and_outside_out(self) -> None:
        glass = TumblerConfig(inner_radius=0.04, wall=0.004, base_top=0.012, rim=0.09)
        cases = {
            "through the base": ((0.0, 0.0115, 0.0), (0.0, 0.012, 0.0)),
            "through the wall": ((0.041, 0.05, 0.0), (0.040, 0.05, 0.0)),
            # Regression: this used to be sent to the outside of the glass.
            "inner corner": ((0.0405, 0.0115, 0.0), (0.040, 0.012, 0.0)),
            "outside": ((0.0435, 0.05, 0.0), (0.044, 0.05, 0.0)),
            "on the rim": ((0.042, 0.0895, 0.0), (0.042, 0.090, 0.0)),
            "free liquid": ((0.01, 0.05, 0.01), (0.01, 0.05, 0.01)),
        }
        ps = ParticleSystem(initial_capacity=len(cases))
        start = np.array([c[0] for c in cases.values()], dtype=np.float32)
        ps.add_batch(start, np.zeros_like(start), 1e-5)
        resolve_tumbler_collision(ps, glass)
        for k, (name, (_, expected)) in enumerate(cases.items()):
            np.testing.assert_allclose(ps.positions[k], expected, atol=1e-6, err_msg=name)

    def test_contained_liquid_never_crosses_the_glass(self) -> None:
        glass = TumblerConfig(inner_radius=0.04, wall=0.004, base_top=0.012, rim=0.09)
        ps = ParticleSystem(initial_capacity=3)
        # Pushed deep into the wall, right through it, and deep into the base.
        pushed = np.array([[0.0435, 0.05, 0], [0, 0.05, 0.047], [0.01, 0.002, 0]], np.float32)
        ps.add_batch(pushed, np.zeros((3, 3)), 1e-5)
        resolve_tumbler_collision(ps, glass, contained=np.ones(3, dtype=bool))
        expected = [[0.04, 0.05, 0], [0, 0.05, 0.04], [0.01, 0.012, 0]]
        np.testing.assert_allclose(ps.positions[:3], expected, atol=1e-6)

    def test_surface_tension_conserves_momentum_and_backends_agree(self) -> None:
        rng = np.random.default_rng(5)
        fluid = FluidConfig(particle_spacing=0.002, smoothing_radius=0.0045)
        pbf = PBFConfig(surface_tension=0.3)
        axis = 0.002 * np.arange(9)
        pos = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
        pos += rng.uniform(-3e-4, 3e-4, pos.shape)
        masses = np.full(len(pos), fluid.particle_mass)
        density = rng.uniform(900.0, 1050.0, len(pos))
        accel = PBFSolver(fluid, pbf).surface_tension(pos, masses, density)
        self.assertGreater(np.abs(accel).max(), 0.1)
        np.testing.assert_allclose(accel.sum(axis=0), 0.0, atol=1e-6 * np.abs(accel).sum())
        # The corner of the block is pulled inwards.
        self.assertTrue(np.all(accel[0] > 0.0))
        if numba_available():
            compiled = NumbaPBFSolver(fluid, pbf).surface_tension(pos, masses, density)
            np.testing.assert_allclose(compiled, accel, rtol=1e-6)

    def test_surface_tension_rounds_a_free_drop(self) -> None:
        s = 0.002
        cfg = SimulationConfig(
            fluid=FluidConfig(particle_spacing=s, particle_radius=0.6 * s, smoothing_radius=2.25 * s),
            tank=TankBounds(-0.05, 0.05, -0.05, 0.05, -0.05, 0.05, wall_thickness=0.0),
            initial_block=InitialBlockConfig((-0.010, -0.006, -0.006), (0.010, 0.006, 0.006), jitter_ratio=0.0),
            gravity=(0.0, 0.0, 0.0),
            pbf=PBFConfig(surface_tension=0.5, scorr_k=0.0),
            frame_time=0.01,
        )
        sim = FluidSimulation(cfg)

        def elongation() -> float:
            spread = sim.particles.positions[: sim.particles.count].std(axis=0)
            return float(spread[0] / spread[1])

        before = elongation()
        for frame in range(20):
            sim.step_frame(frame)
        self.assertGreater(before, 1.5)
        self.assertAlmostEqual(elongation(), 1.0, delta=0.15)

    def test_rounded_cube_distance(self) -> None:
        cube = RigidCube(IceCubeConfig(center=(0.1, 0.2, 0.3), size=0.03, rotation=(20, 35, 10), rounding=0.2))
        r = rotation_matrix((20, 35, 10))
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
        local = np.array([[0.02, 0, 0], [0, -0.015, 0], [0, 0, 0.010], [0.015, 0.015, 0.015]])
        dist, normal = cube.sdf(cube.center + local @ r.T)
        corner = np.sqrt(3) * (0.015 - 0.009) - 0.006
        np.testing.assert_allclose(dist, [0.005, 0.0, -0.005, corner], atol=1e-12)
        np.testing.assert_allclose(normal[:3] @ r, [[1, 0, 0], [0, -1, 0], [0, 0, 1]], atol=1e-12)

    def test_ice_comes_to_rest_on_the_glass_base(self) -> None:
        glass = TumblerConfig(inner_radius=0.04, base_top=0.012)
        cfg = SimulationConfig(
            tank=TankBounds(-0.1, 0.1, 0.0, 0.3, -0.1, 0.1),
            glass=glass,
            ice=(IceCubeConfig(center=(0.0, 0.05, 0.0), size=0.026, rotation=(8, 0, 5)),),
        )
        rigid = RigidBodySystem(cfg)
        for k in range(1500):
            rigid.step(0.001, k * 0.001)
        cube = rigid.bodies[0]
        self.assertAlmostEqual(cube.center[1], glass.base_top + 0.013, delta=5e-4)
        self.assertLess(np.linalg.norm(cube.velocity), 0.02)

    def test_fluid_impulse_on_ice_balances_the_particles(self) -> None:
        cfg = SimulationConfig(ice=(IceCubeConfig(center=(0.0, 0.5, 0.0), size=0.1, density=500.0),))
        rigid = RigidBodySystem(cfg)
        ps = ParticleSystem(initial_capacity=1)
        ps.add_batch(np.array([[0.01, 0.46, 0.0]], np.float32), np.zeros((1, 3), np.float32), 0.02)
        before = ps.positions[0].copy()
        rigid.collide_particles(ps, dt=0.001)
        gained = 0.02 * (ps.positions[0] - before) / 0.001
        rigid.apply_fluid_impulses()
        cube = rigid.bodies[0]
        self.assertLess(ps.positions[0, 1], 0.45 + 1e-6)
        np.testing.assert_allclose(cube.mass * cube.velocity, -gained, rtol=1e-3, atol=1e-6)

    def test_solid_kernel_integrals(self) -> None:
        h = 0.0045
        d = np.linspace(0.0, h, 2001)
        # Pressure p must push on a flat wall with p per unit area.
        self.assertAlmostEqual(2.0 * solid_gradient(0.5 * (d[1:] + d[:-1]), h).sum() * d[1], 1.0, places=5)
        self.assertAlmostEqual(float(solid_fraction(0.0, h)), 0.5, places=12)
        # Away from its edges a big cube is a flat wall.
        cube = CubeKernelMap(half_inner=0.012, radius=0.003, h=h, cells_per_h=16)
        gap = np.array([0.25, 0.5]) * h
        points = np.stack([0.015 + gap, 0 * gap, 0 * gap], axis=1)
        fraction, gradient = cube(points)
        np.testing.assert_allclose(fraction, solid_fraction(gap, h), rtol=0.05)
        np.testing.assert_allclose(-gradient[:, 0], solid_gradient(gap, h), rtol=0.05)
        np.testing.assert_allclose(gradient[:, 1:], 0.0, atol=1e-6 / h)

    @unittest.skipUnless(numba_available(), "numba not installed")
    def test_solid_density_matches_between_backends(self) -> None:
        cfg = scene_preset("classic")
        rng = np.random.default_rng(9)
        h = cfg.fluid.smoothing_radius
        pos = rng.uniform(0.0, 4.0 * h, (200, 3))
        masses = np.full(200, cfg.fluid.particle_mass)
        solid = (rng.uniform(0.0, 0.5, 200), rng.normal(0.0, 0.5 / h, (200, 3)))
        reference = PBFSolver(cfg.fluid, cfg.pbf).density_and_delta(pos, masses, solid)
        compiled = NumbaPBFSolver(cfg.fluid, cfg.pbf).density_and_delta(pos, masses, solid)
        for ref, jit in zip(reference, compiled, strict=True):
            np.testing.assert_allclose(jit, ref, rtol=1e-5, atol=1e-9)

    @unittest.skipUnless(numba_available(), "too slow without numba")
    def test_ice_floats_at_archimedes_depth(self) -> None:
        s, size, width, height, density = 0.004, 0.032, 0.056, 0.048, 700.0
        cfg = SimulationConfig(
            fluid=FluidConfig(particle_spacing=s, particle_radius=0.6 * s, smoothing_radius=2.25 * s),
            tank=TankBounds(0.0, width, 0.0, 0.15, 0.0, width, wall_thickness=0.0),
            # Released 10 mm too deep.
            ice=(IceCubeConfig(center=(width / 2, height - 0.0164, width / 2), size=size, density=density),),
            pbf=PBFConfig(substeps=6, scorr_k=0.0, solid_density=True),
            frame_time=1 / 120,
        )
        sim = FluidSimulation(cfg)
        cube = sim.rigid.bodies[0]
        axis = np.arange(s / 2, width, s)
        grid = np.meshgrid(axis, np.arange(s / 2, height, s), axis, indexing="ij")
        pos = np.stack(grid, axis=-1).reshape(-1, 3)
        pos = pos[cube.sdf(pos)[0] > s / 2].astype(np.float32)
        sim.particles.add_batch(pos, np.zeros_like(pos), cfg.fluid.particle_mass)
        submerged = []
        for frame in range(80):
            sim.step_frame(frame)
            bottom = cube.center[1] - size / 2
            level = bottom + (len(pos) * s**3 - width**2 * bottom) / (width**2 - size**2)
            submerged.append((level - bottom) / size)
        self.assertAlmostEqual(np.mean(submerged[40:]), density / 1000.0, delta=0.08)

    def test_flat_cube_lifts_off_a_flooded_base(self) -> None:
        cfg = scene_preset("whisky")
        glass, cube_cfg = cfg.glass, cfg.ice[0]
        rigid = RigidBodySystem(replace(cfg, ice=(replace(cube_cfg, center=(0.0, glass.base_top + 0.014, 0.0)),)))
        rng = np.random.default_rng(2)
        ps = ParticleSystem(initial_capacity=2000)
        pos = np.zeros((2000, 3), dtype=np.float32)
        pos[:, 0] = 0.03  # a pool around the cube, 40 mm deep
        pos[:, 1] = rng.uniform(glass.base_top, glass.base_top + 0.040, 2000)
        ps.add_batch(pos, np.zeros_like(pos), 1e-5)
        cube, dt = rigid.bodies[0], 0.001
        rigid.film_pressure(ps, dt)
        expected = cfg.fluid.rest_density * 9.81 * 0.040 * cube.size**2 * dt
        self.assertAlmostEqual(cube.impulse[1] / expected, 1.0, delta=0.05)
        np.testing.assert_allclose(cube.impulse[[0, 2]], 0.0, atol=1e-9)

    @unittest.skipUnless(importlib.util.find_spec("skimage"), "scikit-image not installed")
    def test_liquid_mesh_overlaps_glass_and_ice(self) -> None:
        from sph.surface import SurfaceReconstructor

        cfg = scene_preset("whisky")
        glass, s = cfg.glass, cfg.fluid.particle_spacing
        axis = np.arange(-0.04 + s / 2, 0.04, s)
        grid = np.meshgrid(axis, np.arange(glass.base_top + s / 2, 0.045, s), axis, indexing="ij")
        pos = np.stack(grid, axis=-1).reshape(-1, 3)
        rigid = RigidBodySystem(cfg)
        outside_ice = np.min([b.sdf(pos)[0] for b in rigid.bodies], axis=0) > 0.3 * s
        pos = pos[outside_ice & (np.hypot(pos[:, 0], pos[:, 2]) < glass.inner_radius - 0.3 * s)]
        rec = SurfaceReconstructor(cfg)
        mesh = rec.snap_to_solids(rec.mesh(pos, field=rec.wet_solids(rec.field(pos), rigid.poses())), rigid.poses())
        rho = np.hypot(mesh.vertices[:, 0], mesh.vertices[:, 2])
        at_wall = (rho > glass.inner_radius - 0.002) & (np.abs(mesh.vertices[:, 1] - 0.030) < 0.008)
        np.testing.assert_allclose(rho[at_wall], glass.inner_radius + 0.4 * s, atol=1e-5)
        text = PovRayExporter("unused").scene(pos, cfg, bodies=rigid.poses())
        self.assertEqual(text.count("Round_Box_Merge"), 3)
        self.assertEqual(text.count("{"), text.count("}"))


if __name__ == "__main__":
    unittest.main()
