"""Unit tests for the SPH fluid simulation package."""

from __future__ import annotations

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
    BoxObstacle,
    CylinderObstacle,
    FluidConfig,
    SphereObstacle,
    TankBounds,
    scene_preset,
)
from sph.emitter import CircularLayerEmitter, generate_fluid_block
from sph.exporters.povray import PovRayExporter
from sph.exporters.realflow import RealFlowExporter
from sph.integrator import step_semi_implicit_euler
from sph.particles import ParticleSystem
from sph.simulation import FluidSimulation
from sph.solver import SPHSolver
from sph.spatial_hash import SpatialHashGrid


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


class TestSpatialHashGrid(unittest.TestCase):
    def test_negative_coordinates_use_floor(self) -> None:
        grid = SpatialHashGrid(cell_size=0.1)
        # -0.05 must map to cell -1, while +0.05 maps to cell 0.
        positions = np.array([[-0.05, 0.0, 0.0], [0.05, 0.0, 0.0]], dtype=np.float32)
        grid.update(positions)

        self.assertEqual(tuple(grid.particle_keys[0].tolist()), (-1, 0, 0))
        self.assertEqual(tuple(grid.particle_keys[1].tolist()), (0, 0, 0))
        neighbors = grid.build_cell_neighbors()
        self.assertCountEqual(neighbors[(-1, 0, 0)].tolist(), [0, 1])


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

        self.assertAlmostEqual(float(ps.positions[0, 0]), -0.95, places=5)
        self.assertAlmostEqual(float(ps.positions[0, 1]), 0.05, places=5)
        self.assertAlmostEqual(float(ps.positions[0, 2]), 0.95, places=5)
        self.assertGreater(float(ps.velocities[0, 0]), 0.0)
        self.assertGreater(float(ps.velocities[0, 1]), 0.0)
        self.assertLess(float(ps.velocities[0, 2]), 0.0)

    def test_sphere_pushes_particle_out_and_rebounds(self) -> None:
        ps = ParticleSystem(initial_capacity=2)
        ps.add_batch(
            np.array([[0.0, 0.2, 0.0]], dtype=np.float32),
            np.array([[0.0, -2.0, 0.0]], dtype=np.float32),
            mass=0.01,
        )
        obs = SphereObstacle(center=(0.0, 0.0, 0.0), radius=0.5, restitution=0.5, friction=1.0)
        resolve_sphere_collision(ps, obs)

        self.assertGreaterEqual(float(np.linalg.norm(ps.positions[0])), 0.5)
        self.assertGreater(float(ps.velocities[0, 1]), 0.0)

    def test_cylinder_pushes_particle_out_radially(self) -> None:
        ps = ParticleSystem(initial_capacity=2)
        ps.add_batch(
            np.array([[0.05, 0.4, 0.0]], dtype=np.float32),
            np.array([[-1.5, 0.0, 0.0]], dtype=np.float32),
            mass=0.01,
        )
        cyl = CylinderObstacle(x=0.0, z=0.0, radius=0.2, y_min=0.0, y_max=1.0, restitution=0.5, friction=1.0)
        resolve_cylinder_collision(ps, cyl)

        self.assertGreaterEqual(float(ps.positions[0, 0]), 0.2)
        self.assertGreater(float(ps.velocities[0, 0]), 0.0)

    def test_box_projects_to_nearest_face(self) -> None:
        ps = ParticleSystem(initial_capacity=2)
        ps.add_batch(
            np.array([[0.1, 0.19, 0.0]], dtype=np.float32),
            np.array([[0.0, -2.0, 0.0]], dtype=np.float32),
            mass=0.01,
        )
        box = BoxObstacle(min_corner=(0.0, 0.0, -0.5), max_corner=(0.5, 0.2, 0.5), restitution=0.5, friction=1.0)
        resolve_box_collision(ps, box)

        self.assertGreaterEqual(float(ps.positions[0, 1]), 0.2)
        self.assertGreater(float(ps.velocities[0, 1]), 0.0)


class TestSPHSolverAndScenes(unittest.TestCase):
    def test_symmetric_pair_forces_are_finite_and_opposite(self) -> None:
        fluid = FluidConfig()
        ps = ParticleSystem(initial_capacity=4)
        ps.add_batch(
            np.array([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0]], dtype=np.float32),
            np.zeros((2, 3), dtype=np.float32),
            mass=fluid.particle_mass,
        )
        grid = SpatialHashGrid(fluid.smoothing_radius)
        grid.update(ps.positions[: ps.count])

        solver = SPHSolver(fluid)
        solver.compute_forces(ps, grid)

        self.assertTrue(np.all(np.isfinite(ps.forces[:2])))
        np.testing.assert_allclose(ps.forces[0], -ps.forces[1], atol=1e-4)
        self.assertEqual(int(ps.neighbor_counts[0]), 1)

    def test_euler_applies_gravity(self) -> None:
        ps = ParticleSystem(initial_capacity=2)
        ps.add_batch(np.zeros((1, 3), dtype=np.float32), np.zeros((1, 3), dtype=np.float32), mass=1.0)
        step_semi_implicit_euler(ps, dt=0.1, gravity=(0.0, -10.0, 0.0))
        self.assertAlmostEqual(float(ps.velocities[0, 1]), -1.0, places=5)
        self.assertAlmostEqual(float(ps.positions[0, 1]), -0.1, places=5)

    def test_all_scene_presets_and_exporters(self) -> None:
        for name in ("dam-break", "cascade", "classic"):
            cfg = replace(scene_preset(name), total_frames=2, substeps=1)
            with tempfile.TemporaryDirectory() as tmp:
                pov_dir = Path(tmp) / "pov"
                rf_dir = Path(tmp) / "rf"
                sim = FluidSimulation(
                    config=cfg,
                    exporters=[
                        PovRayExporter(pov_dir, preset="dark"),
                        RealFlowExporter(rf_dir),
                    ],
                )
                sim.run(log_every=0)

                self.assertGreater(sim.particles.count, 0)
                self.assertTrue(np.all(np.isfinite(sim.particles.positions[: sim.particles.count])))

                pov_file = pov_dir / "render_0001.pov"
                self.assertTrue(pov_file.exists())
                pov_text = pov_file.read_text(encoding="utf-8")
                self.assertIn("blob {", pov_text)
                self.assertIn("fade_power 1001", pov_text)

                rf_file = rf_dir / "rf_particles_00001.bin"
                self.assertTrue(rf_file.exists())
                header_bytes = rf_file.read_bytes()[:4]
                self.assertEqual(struct.unpack("<I", header_bytes)[0], 0xFABADA)


class TestEmitters(unittest.TestCase):
    def test_estimate_matches_emitted_count(self) -> None:
        cfg = scene_preset("classic")
        assert cfg.emitter is not None
        emitter = CircularLayerEmitter(cfg.emitter, cfg.fluid)
        layer_pos, _ = emitter.generate_layer()
        self.assertEqual(emitter.estimate_total_particles(), layer_pos.shape[0] * cfg.emitter.total_layers)

    def test_dam_break_block_generation(self) -> None:
        cfg = scene_preset("dam-break")
        assert cfg.initial_block is not None
        pos, vel = generate_fluid_block(cfg.initial_block, cfg.fluid)
        self.assertGreater(pos.shape[0], 3000)
        self.assertEqual(pos.shape, vel.shape)


if __name__ == "__main__":
    unittest.main()
