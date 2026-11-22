# 3D SPH Fluid Simulation

A 3D **Smoothed Particle Hydrodynamics (SPH)** fluid simulator built from scratch in Python and NumPy, featuring multiple benchmark scenes, offline ray-traced rendering via **POV-Ray 3.7** (Beer-Lambert physical water absorption + photon caustics), and binary particle export compatible with **RealFlow**.

![Fluid simulation preview](media/demo.gif)

[Full rendered video (MP4)](media/simulacion_fluidos.mp4)

---

## Features

- **Pure NumPy SoA engine**: Particle state (`positions`, `velocities`, `forces`, `densities`, `pressures`, `masses`) lives in contiguous Structure-of-Arrays buffers with zero visualization library overhead.
- **Full 3D SPH solver**: Poly6 density kernel, Spiky pressure gradient, viscosity Laplacian, and a surface cohesion term to reduce stray particle dispersion.
- **Uniform 3D spatial hashing**: Cell-sized `h` hash grid using `floor` indexing for uniform cells across negative coordinates, computing the 27-cell neighborhood once per occupied cell.
- **Vectorized boundary & obstacle collisions**: Tank walls, spheres, vertical cylindrical pillars, and axis-aligned solid blocks with configurable restitution and friction.
- **Built-in scene presets (`--scene`)**:
  - `dam-break` *(default)*: Classic 3D dam-break wave collapsing into two staggered brushed-copper cylindrical pillars and a dark-steel deflector weir inside a compact tank.
  - `cascade`: Continuous fluid jet cascading across two staggered metallic spheres and a low baffle.
  - `classic`: Original long-tank jet impacting a single sphere.
- **Physical POV-Ray 3.7 studio rendering**: Dark and light studio presets with an open-top framed glass tank, Beer-Lambert water absorption (`ior 1.333`, chromatic dispersion, `fade_power 1001`), 120k photon caustics, and automatic 16:9 HD camera framing.
- **RealFlow `.bin` (v9) export + FFmpeg assembly**: Portable little-endian binary particle cache and CLI tool to stitch PNG sequences into H.264 MP4 and README-ready GIFs.

---

## Architecture

```text
src/sph/
├── config.py             # Typed dataclasses and scene presets (dam-break, cascade, classic)
├── particles.py          # NumPy Structure-of-Arrays (ParticleSystem)
├── spatial_hash.py       # 3D uniform grid for O(N) neighborhood queries
├── solver.py             # SPH density, pressure, viscosity, and cohesion kernels
├── integrator.py         # Vectorized semi-implicit Euler integration
├── collisions.py         # Tank, sphere, cylinder, and box collision resolution
├── emitter.py            # Dam-break block generator and circular layer emitter
├── simulation.py         # Frame loop orchestrator and exporter protocol
├── cli.py                # Command-line entry point
└── exporters/
    ├── povray.py         # POV-Ray scene generator (dark/light studio presets)
    ├── realflow.py       # RealFlow .bin v9 binary exporter
    └── video.py          # FFmpeg MP4 / GIF assembler
```

```text
InitialBlock / Emitter ──► ParticleSystem ──► SpatialHashGrid ──► SPHSolver
                                                                      │
     PovRayExporter / RealFlowExporter ◄── Collisions ◄── Semi-Implicit Euler
```

---

## Quick Start

Requirements: **Python 3.10+**, **NumPy**, and optionally [POV-Ray 3.7](https://www.povray.org/) and [FFmpeg](https://ffmpeg.org/) for ray-traced rendering and video encoding.

```bash
# Install in editable mode
pip install -e .

# 1. Run the default 3D dam-break scene (600 frames = 20s @ 30fps)
sph-sim --scene dam-break --export pov --preset dark

# Or try the two-sphere cascade scene, or export both POV-Ray and RealFlow
sph-sim --scene cascade --export both

# 2. Batch-render frames in 16:9 HD with POV-Ray
cd povray
povray animation.ini

# 3. Assemble rendered PNGs into an MP4 (and optional GIF)
cd ..
sph-video --input-dir output/pov_frames --output fluid_simulation.mp4 --gif media/demo.gif
```

> **Tip:** For a quick visual check of the lighting and water shader, run `sph-sim --scene dam-break --frames 80 --export pov` and render `output/pov_frames/render_0079.pov` directly in POV-Ray before batch-rendering the full sequence.

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## Author

**Daniel Jiménez Soler** · [GitHub](https://github.com/Daniijs) · [LinkedIn](https://www.linkedin.com/in/daniel-jimenez-soler/)
