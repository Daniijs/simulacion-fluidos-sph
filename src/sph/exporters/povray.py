"""POV-Ray 3.7 scene exporter with physical water shading and studio presets."""

from __future__ import annotations

from pathlib import Path

from sph.config import (
    BoxObstacle,
    CylinderObstacle,
    SimulationConfig,
    SphereObstacle,
    TankBounds,
)
from sph.particles import ParticleSystem


class PovRayExporter:
    """Exports each simulation frame as a self-contained POV-Ray `.pov` scene."""

    def __init__(
        self,
        output_dir: str | Path,
        preset: str = "dark",
        blob_radius_scale: float = 4.2,
        blob_threshold: float = 0.32,
    ) -> None:
        if preset not in ("dark", "light"):
            raise ValueError("preset must be 'dark' or 'light'")
        self.output_dir = Path(output_dir)
        self.preset = preset
        self.blob_radius_scale = blob_radius_scale
        self.blob_threshold = blob_threshold

    def export_frame(
        self,
        frame_index: int,
        particles: ParticleSystem,
        config: SimulationConfig,
        elapsed_sim_time: float,
    ) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        filepath = self.output_dir / f"render_{frame_index:04d}.pov"

        parts = [
            self._header_and_camera_block(frame_index, elapsed_sim_time, config.tank),
            self._environment_block(config.tank),
            self._tank_block(config.tank),
            self._spheres_block(config.spheres, config.tank.y_min),
            self._cylinders_block(config.cylinders),
            self._boxes_block(config.boxes),
            self._fluid_block(particles, config.fluid.particle_radius),
        ]
        filepath.write_text("".join(parts), encoding="utf-8")
        return filepath

    def _header_and_camera_block(
        self,
        frame_index: int,
        elapsed_sim_time: float,
        tank: TankBounds,
    ) -> str:
        cx, cy, cz = tank.center
        sx, sy, sz = tank.size
        # Auto-frame the tank at a tight 3/4 cinematic hero angle in 16:9.
        cam_x = cx + sx * 0.52
        cam_y = tank.y_min + sy * 1.18
        cam_z = cz - max(sx * 1.32, sz * 2.6)
        look_y = tank.y_min + sy * 0.36

        return (
            f"// Frame {frame_index:04d} | t = {elapsed_sim_time:.4f}s\n"
            '#include "colors.inc"\n'
            '#include "textures.inc"\n'
            '#include "glass.inc"\n\n'
            "global_settings {\n"
            "  assumed_gamma 1.0\n"
            "  max_trace_level 20\n"
            "  photons { count 120000 autostop 0 jitter 0.4 }\n"
            "}\n\n"
            "camera {\n"
            f"  location <{cam_x:.3f}, {cam_y:.3f}, {cam_z:.3f}>\n"
            f"  look_at <{cx:.3f}, {look_y:.3f}, {cz:.3f}>\n"
            "  right x * image_width / image_height\n"
            "  angle 36\n"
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
                "  area_light <2.2, 0, 0>, <0, 0, 2.2>, 4, 4 adaptive 1 jitter\n"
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
            "  area_light <2.0, 0, 0>, <0, 0, 2.0>, 5, 5 adaptive 1 jitter\n"
            "  photons { reflection on refraction on }\n"
            "}\n"
            "// Cool cyan-blue rim light from behind to silhouette splashes and glass edges.\n"
            f"light_source {{ <{cx - 2.6:.2f}, 4.8, {cz + 4.2:.2f}> color rgb <0.48, 0.72, 1.00>\n"
            "  area_light <1.6, 0, 0>, <0, 1.6, 0>, 3, 3 adaptive 1 jitter\n"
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
            "}\n\n",
        ]
        return "".join(frame_lines) + "".join(glass_lines)

    def _spheres_block(self, spheres: tuple[SphereObstacle, ...], floor_y: float) -> str:
        if not spheres:
            return ""
        blocks = ["// Spherical metallic obstacles\n"]
        for obs in spheres:
            cx, cy, cz = obs.center
            pedestal_r = obs.radius * 0.14
            blocks.append(
                "union {\n"
                f"  sphere {{ <{cx:.4f}, {cy:.4f}, {cz:.4f}>, {obs.radius:.4f}\n"
                "    pigment { color rgb <0.82, 0.38, 0.22> }\n"
                "    finish {\n"
                "      ambient 0.06 diffuse 0.52 specular 0.90 roughness 0.022\n"
                "      metallic\n"
                "      reflection { 0.14, 0.48 fresnel on }\n"
                "    }\n"
                "  }\n"
                f"  cylinder {{ <{cx:.4f}, {floor_y:.4f}, {cz:.4f}>, <{cx:.4f}, {cy:.4f}, {cz:.4f}>, {pedestal_r:.4f}\n"
                "    pigment { color rgb <0.16, 0.18, 0.21> }\n"
                "    finish { ambient 0.05 diffuse 0.45 specular 0.65 roughness 0.04 metallic }\n"
                "  }\n"
                "  photons { target reflection on refraction on }\n"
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

    def _boxes_block(self, boxes: tuple[BoxObstacle, ...]) -> str:
        if not boxes:
            return ""
        blocks = ["// Machined dark-steel deflector blocks\n"]
        for b in boxes:
            x0, y0, z0 = b.min_corner
            x1, y1, z1 = b.max_corner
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

    def _fluid_block(self, particles: ParticleSystem, particle_radius: float) -> str:
        num = particles.count
        if num == 0:
            return ""

        blob_radius = particle_radius * self.blob_radius_scale
        pos = particles.positions[:num]
        spheres = [
            f"  sphere {{ <{p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f}>, {blob_radius:.4f}, 1.0 }}\n"
            for p in pos
        ]

        return (
            "// Physical water surface (metaball blob with Beer-Lambert absorption & dispersion)\n"
            "blob {\n"
            f"  threshold {self.blob_threshold:.3f}\n"
            "  sturm\n"
            + "".join(spheres)
            + "  pigment { color rgbf <0.90, 0.97, 1.00, 0.94> }\n"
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
            "    dispersion 1.012\n"
            "    dispersion_samples 7\n"
            "    fade_distance 0.22\n"
            "    fade_power 1001\n"
            "    fade_color <0.03, 0.48, 0.82>\n"
            "  }\n"
            "  photons { target reflection on refraction on collect off }\n"
            "}\n"
        )
