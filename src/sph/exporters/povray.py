"""POV-Ray 3.7 scene exporter with physical water shading and studio presets."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sph.config import (
    BoxObstacle,
    CylinderObstacle,
    SimulationConfig,
    SphereObstacle,
    TankBounds,
)
from sph.exporters.studio import WHISKY_MATERIAL, studio_scene
from sph.particles import ParticleSystem


class PovRayExporter:
    """Exports each simulation frame as a self-contained POV-Ray `.pov` scene.

    The water surface is either a triangle mesh reconstructed with marching
    cubes (``surface="mesh"``, fast and clean, needs scikit-image) or a metaball
    blob with one component per particle (``surface="blob"``, no extra
    dependency but much slower to trace). Photon-mapped caustics are optional
    because they multiply render time.
    """

    def __init__(
        self,
        output_dir: str | Path,
        preset: str = "light",
        surface: str = "mesh",
        caustics: bool = False,
        droplets: bool = True,
        blob_radius_scale: float = 4.2,
        blob_threshold: float = 0.32,
    ) -> None:
        if preset not in ("dark", "light"):
            raise ValueError("preset must be 'dark' or 'light'")
        if surface not in ("mesh", "blob"):
            raise ValueError("surface must be 'mesh' or 'blob'")
        self.output_dir = Path(output_dir)
        self.preset = preset
        self.surface = surface
        self.caustics = caustics
        self.droplets = droplets
        self.blob_radius_scale = blob_radius_scale
        self.blob_threshold = blob_threshold
        self._reconstructor = None

    def export_frame(
        self,
        frame_index: int,
        particles: ParticleSystem,
        config: SimulationConfig,
        elapsed_sim_time: float,
    ) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        filepath = self.output_dir / f"render_{frame_index:04d}.pov"
        positions = particles.positions[: particles.count]
        text = self.scene(positions, config, frame_index, elapsed_sim_time, particles.body_poses)
        filepath.write_text(text, encoding="utf-8")
        return filepath

    def scene(
        self,
        positions: np.ndarray,
        config: SimulationConfig,
        frame_index: int = 0,
        elapsed_sim_time: float = 0.0,
        bodies: np.ndarray | None = None,
    ) -> str:
        """Return the complete POV-Ray scene text for one frame."""
        if config.glass is not None:  # drinks scenes have their own studio set
            text = self._header_and_camera_block(frame_index, elapsed_sim_time, config)
            text += studio_scene(config, bodies)
            if self.surface == "mesh":
                text += self._mesh_block(positions, config, bodies)
            else:
                text += self._fluid_block(positions, config.fluid.particle_radius, WHISKY_MATERIAL, digits=6)
            return text if self.caustics else _strip_photons(text)
        parts = [
            self._header_and_camera_block(frame_index, elapsed_sim_time, config),
            self._environment_block(config.tank),
            self._tank_block(config.tank),
            self._spheres_block(config.spheres, config.tank.y_min),
            self._cylinders_block(config.cylinders),
            self._boxes_block(config.boxes, config.tank),
            self._nozzle_block(config),
        ]
        if self.surface == "mesh":
            parts.append(self._mesh_block(positions, config))
        else:
            parts.append(self._fluid_block(positions, config.fluid.particle_radius))
        text = "".join(parts)
        if not self.caustics:
            text = _strip_photons(text)
        return text

    def _header_and_camera_block(
        self,
        frame_index: int,
        elapsed_sim_time: float,
        config: SimulationConfig,
    ) -> str:
        tank = config.tank
        cx, cy, cz = tank.center
        sx, sy, sz = tank.size
        if config.camera is not None:
            cam, look, angle = config.camera.location, config.camera.look_at, config.camera.angle
        else:
            # Auto-frame the whole tank from an elevated 3/4 angle in 16:9.
            cam = (cx + sx * 0.42, tank.y_min + sy * 1.75, cz - max(sx * 1.70, sz * 3.6))
            look = (cx + sx * 0.03, tank.y_min + sy * 0.26, cz)
            angle = 43.0
        return (
            f"// Frame {frame_index:04d} | t = {elapsed_sim_time:.4f}s\n"
            '#include "colors.inc"\n'
            '#include "textures.inc"\n'
            '#include "glass.inc"\n\n'
            "global_settings {\n"
            "  assumed_gamma 1.0\n"
            # Nested glass, liquid and ice need more bounces; the bailout drops the ones too dim to see.
            + ("  max_trace_level 10\n" if config.glass is None else "  max_trace_level 16\n  adc_bailout 0.02\n")
            + "  photons { count 120000 autostop 0 jitter 0.4 }\n"
            "}\n\n"
            "camera {\n"
            f"  location <{cam[0]:.3f}, {cam[1]:.3f}, {cam[2]:.3f}>\n"
            f"  look_at <{look[0]:.3f}, {look[1]:.3f}, {look[2]:.3f}>\n"
            "  right x * image_width / image_height\n"
            f"  angle {angle:.1f}\n"
            "}\n\n"
        )

    def _environment_block(self, tank: TankBounds) -> str:
        cx, _, cz = tank.center
        if self.preset == "light":
            return (
                "sky_sphere {\n"
                "  pigment {\n"
                "    gradient y\n"
                "    color_map {\n"
                "      [0.0 color rgb <0.76, 0.78, 0.82>]\n"
                "      [1.0 color rgb <0.90, 0.92, 0.95>]\n"
                "    }\n"
                "  }\n"
                "}\n\n"
                "plane { y, 0\n"
                "  pigment { color rgb <0.72, 0.74, 0.76> }\n"
                "  finish { ambient 0.10 diffuse 0.78 specular 0.08 roughness 0.15 }\n"
                "  photons { collect on }\n"
                "}\n\n"
                f"light_source {{ <{cx + 2.5:.2f}, 8.5, {cz - 5.0:.2f}> color rgb <1.0, 0.98, 0.95>\n"
                "  area_light <2.2, 0, 0>, <0, 0, 2.2>, 3, 3 adaptive 0 jitter\n"
                "  photons { reflection on refraction on }\n"
                "}\n"
                f"light_source {{ <{cx - 4.0:.2f}, 6.0, {cz - 3.5:.2f}> color rgb <0.35, 0.38, 0.44> shadowless }}\n\n"
            )

        # Dark studio preset: engineered slate floor + 3-point lighting for vivid water caustics.
        return (
            "sky_sphere {\n"
            "  pigment {\n"
            "    gradient y\n"
            "    color_map {\n"
            "      [0.00 color rgb <0.03, 0.04, 0.06>]\n"
            "      [0.45 color rgb <0.06, 0.08, 0.12>]\n"
            "      [1.00 color rgb <0.02, 0.03, 0.05>]\n"
            "    }\n"
            "  }\n"
            "}\n\n"
            "plane { y, 0\n"
            "  pigment {\n"
            "    checker color rgb <0.075, 0.085, 0.105>, color rgb <0.090, 0.102, 0.125>\n"
            "    scale 0.35\n"
            "  }\n"
            "  finish {\n"
            "    ambient 0.04\n"
            "    diffuse 0.70\n"
            "    specular 0.22\n"
            "    roughness 0.09\n"
            "    reflection { 0.03, 0.16 fresnel on }\n"
            "  }\n"
            "  photons { collect on }\n"
            "}\n\n"
            "// Warm overhead studio key light (primary caustic source).\n"
            f"light_source {{ <{cx + 1.8:.2f}, 7.5, {cz - 3.8:.2f}> color rgb <1.25, 1.20, 1.12>\n"
            "  area_light <2.0, 0, 0>, <0, 0, 2.0>, 3, 3 adaptive 0 jitter\n"
            "  photons { reflection on refraction on }\n"
            "}\n"
            "// Cool cyan-blue rim light from behind to silhouette splashes and glass edges.\n"
            f"light_source {{ <{cx - 2.6:.2f}, 4.8, {cz + 4.2:.2f}> color rgb <0.48, 0.72, 1.00>\n"
            "  shadowless\n"
            "}\n"
            "// Soft front-left fill to preserve metallic detail on obstacles.\n"
            f"light_source {{ <{cx - 3.5:.2f}, 3.2, {cz - 4.0:.2f}> color rgb <0.22, 0.26, 0.32> shadowless }}\n\n"
        )

    def _tank_block(self, tank: TankBounds) -> str:
        x0, y0, z0 = tank.min_corner
        x1, y1, z1 = tank.max_corner
        t = 0.010  # Thin glass panel thickness
        r = 0.012  # Anodized frame rail radius

        corners = [
            (x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1),
            (x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1),
        ]
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]

        frame_lines = ["// Anodized aluminum tank frame\nunion {\n"]
        for a, b in edges:
            pa, pb = corners[a], corners[b]
            frame_lines.append(
                f"  cylinder {{ <{pa[0]:.3f}, {pa[1]:.3f}, {pa[2]:.3f}>, "
                f"<{pb[0]:.3f}, {pb[1]:.3f}, {pb[2]:.3f}>, {r:.3f} }}\n"
            )
        for p in corners:
            frame_lines.append(f"  sphere {{ <{p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}>, {r:.3f} }}\n")
        frame_lines.append(
            "  pigment { color rgb <0.14, 0.16, 0.19> }\n"
            "  finish { ambient 0.06 diffuse 0.42 specular 0.70 roughness 0.035 metallic }\n"
            "}\n\n"
        )

        # Open-top clear glass panels (bottom + 4 walls).
        glass_lines = [
            "// Clear glass panels (open top)\nunion {\n",
            f"  box {{ <{x0:.3f}, {y0:.3f}, {z0:.3f}>, <{x1:.3f}, {y0 + t:.3f}, {z1:.3f}> }}\n",
            f"  box {{ <{x0:.3f}, {y0:.3f}, {z0:.3f}>, <{x0 + t:.3f}, {y1:.3f}, {z1:.3f}> }}\n",
            f"  box {{ <{x1 - t:.3f}, {y0:.3f}, {z0:.3f}>, <{x1:.3f}, {y1:.3f}, {z1:.3f}> }}\n",
            f"  box {{ <{x0:.3f}, {y0:.3f}, {z0:.3f}>, <{x1:.3f}, {y1:.3f}, {z0 + t:.3f}> }}\n",
            f"  box {{ <{x0:.3f}, {y0:.3f}, {z1 - t:.3f}>, <{x1:.3f}, {y1:.3f}, {z1:.3f}> }}\n",
            "  pigment { color rgbf <0.96, 0.99, 1.0, 0.975> }\n"
            "  finish { specular 0.45 roughness 0.003 reflection { 0.03, 0.16 fresnel on } conserve_energy }\n"
            "  interior { ior 1.50 }\n"
            "  photons { target reflection on refraction on }\n"
            # Thin clear glass casts almost no shadow; with the jittered area
            # light its faint penumbra only shows up as grain on the floor.
            "  no_shadow\n"
            "}\n\n",
        ]
        return "".join(frame_lines) + "".join(glass_lines)

    def _spheres_block(self, spheres: tuple[SphereObstacle, ...], floor_y: float) -> str:
        if not spheres:
            return ""
        blocks = ["// Spherical metallic obstacles\n"]
        for obs in spheres:
            cx, cy, cz = obs.center
            blocks.append(
                f"sphere {{ <{cx:.4f}, {cy:.4f}, {cz:.4f}>, {obs.radius:.4f}\n"
                "  pigment { color rgb <0.78, 0.17, 0.12> }\n"
                "  finish {\n"
                "    ambient 0.05 diffuse 0.55 specular 0.85 roughness 0.02\n"
                "    reflection { 0.06, 0.30 fresnel on }\n"
                "  }\n"
                "  photons { target reflection on refraction on }\n"
                "}\n"
            )
            stand = obs.stand(floor_y)
            if stand is None:
                continue
            # The post has the radius it has in the simulation, plus a thin
            # foot plate so it reads as standing on the floor.
            foot_r, foot_h = 2.4 * stand.radius, 0.012
            base = f"<{cx:.4f}, {floor_y:.4f}, {cz:.4f}>"
            foot_top = f"<{cx:.4f}, {floor_y + foot_h:.4f}, {cz:.4f}>"
            blocks.append(
                "union {\n"
                f"  cylinder {{ {base}, <{cx:.4f}, {cy:.4f}, {cz:.4f}>, {stand.radius:.4f} }}\n"
                f"  cylinder {{ {base}, {foot_top}, {foot_r:.4f} }}\n"
                f"  torus {{ {foot_r - 0.004:.4f}, 0.004 translate {foot_top} }}\n"
                "  pigment { color rgb <0.50, 0.52, 0.55> }\n"
                "  finish { ambient 0.05 diffuse 0.55 specular 0.6 roughness 0.04 metallic\n"
                "           reflection { 0.08, 0.25 } }\n"
                "}\n\n"
            )
        return "".join(blocks)

    def _cylinders_block(self, cylinders: tuple[CylinderObstacle, ...]) -> str:
        if not cylinders:
            return ""
        blocks = ["// Cylindrical brushed-copper pillars\n"]
        for cyl in cylinders:
            bevel = min(0.015, cyl.radius * 0.15)
            blocks.append(
                "union {\n"
                f"  cylinder {{ <{cyl.x:.4f}, {cyl.y_min:.4f}, {cyl.z:.4f}>, "
                f"<{cyl.x:.4f}, {cyl.y_max - bevel:.4f}, {cyl.z:.4f}>, {cyl.radius:.4f} }}\n"
                f"  cylinder {{ <{cyl.x:.4f}, {cyl.y_max - bevel:.4f}, {cyl.z:.4f}>, "
                f"<{cyl.x:.4f}, {cyl.y_max:.4f}, {cyl.z:.4f}>, {cyl.radius - bevel:.4f} }}\n"
                f"  torus {{ {cyl.radius - bevel:.4f}, {bevel:.4f} "
                f"translate <{cyl.x:.4f}, {cyl.y_max - bevel:.4f}, {cyl.z:.4f}> }}\n"
                "  pigment { color rgb <0.80, 0.42, 0.24> }\n"
                "  finish {\n"
                "    ambient 0.06\n"
                "    diffuse 0.50\n"
                "    specular 0.90\n"
                "    roughness 0.025\n"
                "    metallic\n"
                "    reflection { 0.14, 0.46 fresnel on }\n"
                "  }\n"
                "  photons { target reflection on refraction on }\n"
                "}\n\n"
            )
        return "".join(blocks)

    def _boxes_block(self, boxes: tuple[BoxObstacle, ...], tank: TankBounds) -> str:
        if not boxes:
            return ""
        blocks = ["// Machined dark-steel deflector blocks\n"]
        lo = np.array(tank.min_corner) + tank.wall_thickness * 0.5
        hi = np.array(tank.max_corner) - tank.wall_thickness * 0.5
        for b in boxes:
            # Obstacles may extend into the walls to seal them; draw only the inside part.
            x0, y0, z0 = np.maximum(b.min_corner, lo)
            x1, y1, z1 = np.minimum(b.max_corner, hi)
            blocks.append(
                f"box {{ <{x0:.4f}, {y0:.4f}, {z0:.4f}>, <{x1:.4f}, {y1:.4f}, {z1:.4f}>\n"
                "  pigment { color rgb <0.18, 0.21, 0.25> }\n"
                "  finish {\n"
                "    ambient 0.05\n"
                "    diffuse 0.45\n"
                "    specular 0.75\n"
                "    roughness 0.035\n"
                "    metallic\n"
                "    reflection { 0.08, 0.30 fresnel on }\n"
                "  }\n"
                "  photons { target reflection on refraction on }\n"
                "}\n\n"
            )
        return "".join(blocks)

    def _nozzle_block(self, config: SimulationConfig) -> str:
        """Chrome pipe the emitter's jet comes out of, running up out of frame."""
        emitter = config.emitter
        if emitter is None:
            return ""
        s = config.fluid.particle_spacing
        tip = np.asarray(emitter.position, dtype=float)
        up = -np.asarray(emitter.velocity, dtype=float)
        up /= np.linalg.norm(up)
        mouth = tip - up * 0.8 * s  # the meshed jet starts about one spacing below the emitter
        top = tip + up * (config.tank.size[1] + 1.5)
        r_in = emitter.column_radius + 0.6 * s
        r_out = r_in + 0.014
        r_lip = r_out + 0.008

        def v(p):
            return f"<{p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f}>"

        lip_top = mouth + up * 0.03
        return (
            "// Nozzle\n"
            "difference {\n"
            "  union {\n"
            f"    cylinder {{ {v(mouth)}, {v(top)}, {r_out:.4f} }}\n"
            f"    cylinder {{ {v(mouth)}, {v(lip_top)}, {r_lip:.4f} }}\n"
            "  }\n"
            f"  cylinder {{ {v(mouth - up * 0.01)}, {v(top + up * 0.01)}, {r_in:.4f} }}\n"
            "  pigment { color rgb <0.42, 0.44, 0.47> }\n"
            "  finish { ambient 0.04 diffuse 0.55 specular 0.80 roughness 0.015 metallic\n"
            "           reflection { 0.10, 0.30 fresnel on } }\n"
            # The pipe runs metres up out of frame; its long, wide penumbra
            # from the area light only reads as grain on the floor.
            "  no_shadow\n"
            "}\n\n"
        )

    def _surface_reconstructor(self, config: SimulationConfig):
        if self._reconstructor is None:
            from sph.surface import SurfaceReconstructor

            self._reconstructor = SurfaceReconstructor(config)
        return self._reconstructor

    def surface_mesh(self, positions: np.ndarray, config: SimulationConfig):
        """Reconstruct the fluid surface mesh for ``positions`` (cached reconstructor)."""
        return self._surface_reconstructor(config).mesh(positions)

    def _mesh_block(self, positions: np.ndarray, config: SimulationConfig, bodies: np.ndarray | None = None) -> str:
        if len(positions) == 0:
            return ""
        rec = self._surface_reconstructor(config)
        phi = rec.field(positions)
        drink = config.glass is not None
        mesh = rec.mesh(positions, field=rec.wet_solids(phi, bodies) if drink else phi)
        if drink and mesh is not None:
            mesh = rec.snap_to_solids(mesh, bodies)
        material = WHISKY_MATERIAL if drink else _WATER_MATERIAL
        digits, nd = (6, 4) if drink else (4, 3)  # a glass needs finer coordinates than a tank
        parts = []
        if mesh is not None:
            verts = "".join(f"<{x:.{digits}f},{y:.{digits}f},{z:.{digits}f}>," for x, y, z in mesh.vertices)
            norms = "".join(f"<{x:.{nd}f},{y:.{nd}f},{z:.{nd}f}>," for x, y, z in mesh.normals)
            faces = "".join(f"<{a},{b},{c}>," for a, b, c in mesh.faces)
            parts.append(
                "// Water surface: marching-cubes mesh with Beer-Lambert absorption\n"
                "mesh2 {\n"
                f"  vertex_vectors {{ {len(mesh.vertices)}, {verts[:-1]} }}\n"
                f"  normal_vectors {{ {len(mesh.normals)}, {norms[:-1]} }}\n"
                f"  face_indices {{ {len(mesh.faces)}, {faces[:-1]} }}\n" + material + "}\n"
            )
        if self.droplets:
            spray = positions[rec.spray_mask(positions, phi)]
            if len(spray):
                # Small clear drops without refraction: refractive ones multiply the render time.
                r = 0.36 * config.fluid.particle_spacing
                # Top-level objects (not a union) so POV-Ray's bounding hierarchy covers them.
                tail = f"{r:.{digits}f} material {{ Spray }} no_shadow }}\n"
                drops = "".join(
                    f"sphere {{ <{x:.{digits}f},{y:.{digits}f},{z:.{digits}f}>, " + tail for x, y, z in spray
                )
                parts.append(
                    "// Spray: isolated drops away from the meshed fluid\n"
                    "#declare Spray = material { texture {\n" + _SPRAY_MATERIAL + "} }\n" + drops
                )
        return "".join(parts)

    def _fluid_block(
        self, positions: np.ndarray, particle_radius: float, material: str | None = None, digits: int = 4
    ) -> str:
        if len(positions) == 0:
            return ""

        blob_radius = particle_radius * self.blob_radius_scale
        pos = positions
        spheres = [
            f"  sphere {{ <{p[0]:.{digits}f}, {p[1]:.{digits}f}, {p[2]:.{digits}f}>, {blob_radius:.{digits}f}, 1.0 }}\n"
            for p in pos
        ]

        return (
            "// Physical water surface (metaball blob with Beer-Lambert absorption & dispersion)\n"
            "blob {\n"
            f"  threshold {self.blob_threshold:.3f}\n"
            + "".join(spheres)
            + "  sturm\n"
            + (material or _WATER_MATERIAL)
            + "}\n"
        )


_WATER_MATERIAL = (
    "  pigment { color rgbf <0.90, 0.97, 1.00, 0.94> }\n"
    "  finish {\n"
    "    ambient 0.0\n"
    "    diffuse 0.08\n"
    "    specular 1.0\n"
    "    roughness 0.0025\n"
    "    reflection { 0.04, 0.92 fresnel on }\n"
    "    conserve_energy\n"
    "  }\n"
    "  interior {\n"
    "    ior 1.333\n"
    "    fade_distance 0.22\n"
    "    fade_power 1001\n"
    "    fade_color <0.03, 0.48, 0.82>\n"
    "  }\n"
    "  photons { target reflection on refraction on collect off }\n"
)


_SPRAY_MATERIAL = (
    "  pigment { color rgbf <0.88, 0.96, 1.00, 0.80> }\n"
    "  finish { ambient 0.0 diffuse 0.10 specular 1.0 roughness 0.003 reflection { 0.05, 0.60 fresnel on } }\n"
)


def _strip_photons(text: str) -> str:
    """Remove photon-mapping blocks for fast renders without caustics."""
    import re

    text = re.sub(r"\n  photons \{ count[^}]*\}", "", text)
    text = re.sub(r"[ \t]*photons \{[^}]*\}\n?", "", text)
    return text
