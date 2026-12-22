"""Product-shot set for the drinks scenes: tumbler, ice, whisky and studio lighting.

Everything is modelled at true scale (metres), so absorption distances and
refraction are physical. Large emissive panels act as softboxes: glass has no
look of its own, it only shows what it reflects and refracts.
"""

from __future__ import annotations

import numpy as np

from sph.config import IceCubeConfig, SimulationConfig, TumblerConfig

WHISKY_MATERIAL = (
    "  hollow\n  texture {\n"
    "    pigment { color rgbf <1.0, 1.0, 1.0, 1.0> }\n"
    "    finish { ambient 0 diffuse 0 specular 0.25 roughness 0.004 "
    "             reflection { 0.0, 1.0 fresnel on } conserve_energy }\n"
    "  }\n"
    # Beer-Lambert: 4 cm of whisky transmit about 88 / 48 / 9 % of red / green / blue.
    # As media, not fade_color: POV-Ray fades only the last stretch of a ray when
    # interiors overlap, and the liquid overlaps the glass and the ice.
    "  interior { ior 1.36 media { absorption <3.1, 18.0, 60.0> } }\n"
    "  photons { target reflection on refraction on collect off }\n"
)

_SET = """
#include "shapes.inc"

// Backdrop: a warm glow behind the glass that falls off to black.
plane { z, 1.6 hollow
  pigment {
    spherical
    color_map {
      [0.00 color rgb <0.0015, 0.0010, 0.0010>]
      [0.25 color rgb <0.012, 0.005, 0.002>]
      [0.50 color rgb <0.09, 0.034, 0.009>]
      [0.75 color rgb <0.50, 0.21, 0.055>]
      [1.00 color rgb <1.50, 0.80, 0.30>]
    }
    scale <0.62, 0.66, 1> translate <0, -0.04, 1.6>
  }
  finish { ambient 0 diffuse 0 emission 1 }
  photons { collect off }
}

// Out-of-frame reflector cards at the height of the liquid. A full glass is a
// strong cylindrical lens: it looks far to the sides, not at the backdrop behind it.
#declare Card = box { <0.50, -0.60, 1.55>, <2.6, 0.60, 1.56>
  pigment { gradient y color_map {
      [0.00 color rgb <1.5, 1.05, 0.62>]
      [0.42 color rgb <1.3, 0.90, 0.52>]
      [0.56 color rgb <0.22, 0.10, 0.035>]
      [1.00 color rgb <0.03, 0.012, 0.004>] } scale 1.2 translate -0.6*y }
  finish { ambient 0 diffuse 0 emission 1 } photons { collect off } }
object { Card }
object { Card scale <-1, 1, 1> }

// Polished black bar top.
box { <-3, -0.02, -3>, <3, 0, 0.09>
  pigment { color rgb <0.010, 0.008, 0.007> }
  finish { ambient 0 diffuse 0.5 reflection { 0.0, 1.0 fresnel on } conserve_energy }
  interior { ior 1.5 }
  photons { collect on }
}

// Softboxes: two tall side strips that draw the edges of the glass, one overhead.
#declare Softbox = finish { ambient 0 diffuse 0 emission 1 }
box { <-0.5, -0.5, 0>, <0.5, 0.5, 0.001>
  pigment { boxed color_map { [0 color rgb 0] [0.25 color rgb <2.6, 2.5, 2.4>] } scale <0.5, 0.5, 10> }
  finish { Softbox } scale <0.16, 0.62, 1> rotate y*-62 translate <-0.42, 0.30, 0.02> no_shadow }
box { <-0.5, -0.5, 0>, <0.5, 0.5, 0.001>
  pigment { boxed color_map { [0 color rgb 0] [0.25 color rgb <1.5, 1.25, 1.0>] } scale <0.5, 0.5, 10> }
  finish { Softbox } scale <0.10, 0.62, 1> rotate y*62 translate <0.42, 0.30, 0.05> no_shadow }
box { <-0.5, 0, -0.5>, <0.5, 0.001, 0.5>
  pigment { boxed color_map { [0 color rgb 0] [0.3 color rgb <1.9, 1.8, 1.7>] } scale <0.5, 10, 0.5> }
  finish { Softbox } scale <0.55, 1, 0.30> rotate x*20 translate <0, 0.62, 0.12> no_shadow }

// Key from behind and above: highlights, and the amber caustic in front of the glass.
light_source { <0.30, 0.75, 0.70> color rgb <2.0, 1.85, 1.65>
  photons { reflection on refraction on }
}
light_source { <-0.5, 0.5, -0.6> color rgb <0.35, 0.36, 0.40> shadowless }

"""


def studio_header() -> str:
    return _SET


def tumbler_block(glass: TumblerConfig) -> str:
    """Thick-based rocks glass with rounded edges, matching the collision geometry."""
    r_in, r_out, wall = glass.inner_radius, glass.outer_radius, glass.wall
    # A generously rounded foot is a chaotic lens: it renders as white grain.
    foot, lip = 0.2 * wall, 0.5 * wall
    top = glass.rim - lip
    return (
        "// Tumbler\n"
        "merge {\n"
        "  difference {\n"
        "    merge {\n"
        f"      cylinder {{ <0, {foot:.5f}, 0>, <0, {top:.5f}, 0>, {r_out:.5f} }}\n"
        f"      cylinder {{ <0, 0.0002, 0>, <0, {foot + 1e-4:.5f}, 0>, {r_out - foot:.5f} }}\n"
        f"      torus {{ {r_out - foot:.5f}, {foot - 0.0002:.5f} translate y*{foot:.5f} }}\n"
        "    }\n"
        f"    cylinder {{ <0, {glass.base_top:.5f}, 0>, <0, {glass.rim + 0.01:.5f}, 0>, {r_in:.5f} }}\n"
        "  }\n"
        f"  torus {{ {r_in + lip:.5f}, {lip:.5f} translate y*{top:.5f} }}\n"
        "  hollow\n  texture {\n"
        "    pigment { color rgbf <1, 1, 1, 1> }\n"
        "    finish { ambient 0 diffuse 0 specular 0.8 roughness 0.001 "
        "             reflection { 0.0, 1.0 fresnel on } conserve_energy }\n"
        "  }\n"
        "  interior { ior 1.50 fade_power 1001 fade_distance 0.20 fade_color <0.80, 0.90, 0.86> }\n"
        "  photons { target reflection on refraction on collect off }\n"
        f"  translate <{glass.x:.5f}, 0, {glass.z:.5f}>\n"
        "}\n\n"
    )


def ice_block(cube: IceCubeConfig, pose: np.ndarray, index: int) -> str:
    """Clear ice: slightly wavy melted faces and a cloud of tiny trapped air bubbles."""
    a = cube.size / 2
    r = cube.rounding * cube.size
    centre, rot = pose[0], pose[1:]
    rng = np.random.default_rng(100 + index)
    bubbles = rng.normal(0.0, 0.17 * cube.size, (45, 3))
    bubbles = bubbles[np.abs(bubbles).max(axis=1) < 0.36 * cube.size]
    radii = rng.uniform(0.00012, 0.00045, len(bubbles))
    holes = "".join(
        f"    sphere {{ <{x:.5f}, {y:.5f}, {z:.5f}>, {q:.5f} }}\n" for (x, y, z), q in zip(bubbles, radii, strict=True)
    )
    # POV-Ray's row-vector matrix: the rows are the images of the cube's axes.
    m = ", ".join(f"{v:.6f}" for v in np.concatenate([rot.T.ravel(), centre]))
    return (
        f"// Ice cube {index}\n"
        "difference {\n"
        f"  object {{ Round_Box_Merge(<{-a:.5f}, {-a:.5f}, {-a:.5f}>, <{a:.5f}, {a:.5f}, {a:.5f}>, {r:.5f}) }}\n"
        "  merge {\n" + holes + "  }\n"
        "  hollow\n  texture {\n"
        "    pigment { color rgbf <1, 1, 1, 1> }\n"
        f"    normal {{ bumps 0.22 scale 0.007 translate {index * 3.1:.1f} }}\n"
        "    finish { ambient 0 diffuse 0 specular 0.3 roughness 0.004 "
        "             reflection { 0.0, 1.0 fresnel on } conserve_energy }\n"
        "  }\n"
        "  interior { ior 1.31 fade_power 1001 fade_distance 0.25 fade_color <0.80, 0.90, 0.95> }\n"
        "  photons { target reflection on refraction on collect off }\n"
        f"  matrix <{m}>\n"
        "}\n\n"
    )


def studio_scene(config: SimulationConfig, bodies: np.ndarray | None) -> str:
    """Set, glass and ice cubes; the liquid is appended by the exporter."""
    parts = [studio_header()]
    if config.glass is not None:
        parts.append(tumbler_block(config.glass))
    if bodies is not None:
        parts += [ice_block(cube, pose, k) for k, (cube, pose) in enumerate(zip(config.ice, bodies, strict=True))]
    return "".join(parts)
