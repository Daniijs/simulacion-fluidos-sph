# 3D SPH Fluid Simulation

[![tests](https://github.com/Daniijs/simulacion-fluidos-sph/actions/workflows/tests.yml/badge.svg)](https://github.com/Daniijs/simulacion-fluidos-sph/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A particle-based 3D fluid simulator written from scratch in Python: two SPH
solvers (**Position Based Fluids** and **weakly compressible SPH**), a NumPy
reference implementation plus a **multi-core Numba backend**, marching-cubes
surface reconstruction and an offline **POV-Ray** rendering pipeline.

![Water jet onto a sphere, rendered with POV-Ray](media/demo.gif)

▶ Full videos (MP4): [**water jet**](media/jet.mp4) (52,000 particles, 6.5 s of physics, half speed) ·
[**compact jet**](media/jet_compact.mp4) (20,000 particles, the first, off-centre version of the jet scene) ·
[**dam break**](media/dam_break.mp4) (15,400 particles, 3 s) ·
[**whisky**](media/whisky.mp4) (15,500 particles, 3 s, one-third speed) · ray-traced frame by frame

It started as a university assignment on fluid dynamics (a per-particle Python
loop that needed ~23 minutes for a 3-second clip with 3,500 particles). This
version simulates **4× more particles in under a minute and a half**, stays
stable, and produces a reproducible, tested pipeline from physics to final video.

## Highlights

- **Two solvers sharing the same SPH kernels**
  - **PBF** (Macklin & Müller 2013): density constraints solved on positions, unconditionally stable, 4 substeps/frame. Default.
  - **WCSPH** (Müller 2003 kernels + Tait equation of state, Becker & Teschner 2007): explicit forces, CFL-limited time step.
- **Fast without leaving Python**
  - Neighbor search is a sorted **cell list built with array operations only**: every interacting pair is produced once, no per-particle Python loop.
  - Pair forces are applied with opposite signs (Newton's third law), so internal forces **conserve momentum to machine precision** (tested).
  - An optional **Numba** backend runs the same equations as compiled, `prange`-parallel gather loops: **~80× faster** than the original loop solver.
- **Continuous jet emitter**: layers leave the nozzle at their exact emission time (not at the next substep), so the stream keeps a uniform spacing instead of pulsing. The sphere's stand is a real obstacle the water flows around, not just part of the picture.
- **Small-scale scenes too**: surface tension (Akinci et al. 2013), a glass container and **rigid ice cubes two-way coupled** with the liquid. They tumble, collide and float at the depth Archimedes predicts, which is measured, not assumed (see below).
- **Surface reconstruction**: particles → trilinear splat → FFT kernel smoothing → marching cubes, ~0.1 s/frame. Isolated spray particles are rendered as droplets. Meshes can be exported as OBJ for Blender.
- **Decoupled pipeline**: simulate once into a compact particle cache, then render (resumable) as many times as needed with different looks.
- **Tested & linted in CI**: 37 tests, including NumPy-vs-Numba equivalence, momentum conservation, PBF incompressibility, buoyancy, neighbor search vs brute force and binary export formats.

## Pipeline

```mermaid
flowchart LR
    A[Scene preset] --> B[Solver<br/>PBF or WCSPH<br/>NumPy or Numba]
    B --> C[(Particle cache<br/>.npz per frame)]
    B -.-> R[RealFlow .bin]
    C --> D[Surface<br/>marching cubes]
    D --> E[POV-Ray scene<br/>glass, Beer-Lambert water]
    E --> F[PNG frames] --> G[FFmpeg<br/>MP4 / GIF]
    D -.-> O[OBJ meshes]
    C -.-> P[sph-plot<br/>snapshot sheets]
```

## Scenarios

The same engine runs every scene; only the preset changes. Each sheet below is
drawn straight from the particle cache with `sph-plot`: every particle projected
from the front and from above, coloured by speed on one shared scale, with the
obstacles in grey.

**Water jet** (`--scene jet`). A 7.5 cm jet falls 0.4 m onto the top of a sphere,
splits into a bell-shaped sheet, reaches both ends of the 1.9 m tank in about a
second and settles once the flow stops. The top view shows the bell as a ring of
fast particles around the impact.

![Snapshots of the water-jet scene](media/jet_snapshots.png)

**Compact jet** (`--scene jet-compact`). The first version of the jet scene: a
thinner jet lands off the sphere's crown, so the sheet runs mostly to one side
of a smaller tank.

![Snapshots of the compact jet scene](media/jet_compact_snapshots.png)

**Dam break** (`--scene dam-break`). A 0.9 m-high water column collapses, splits around
two pillars and overtops a weir.

![Snapshots of the dam-break scene](media/dam_break_snapshots.png)

**Whisky on the rocks** (`--scene whisky`). What the engine could be used for: a
product shot at true scale. A 1.4 s pour lifts two ice cubes off the bottom of an
8 cm tumbler, then a third one is dropped in. Particles are 2 mm apart, frames are
1/90 s apart for slow motion, and amber comes from light absorption along the path
through the liquid, not from a painted surface.

![Snapshots of the whisky scene](media/whisky_snapshots.png)

## The physics in one screen

Both solvers use the classic Müller et al. (2003) kernels with smoothing radius $h$:
Poly6 for densities, the Spiky gradient for pressure, and the viscosity Laplacian.

$$\rho_i = \sum_j m_j\, W_{\text{poly6}}(\mathbf{x}_i - \mathbf{x}_j, h)$$

**WCSPH** turns density errors into pressure with the Tait equation and integrates forces explicitly (symplectic Euler):

$$p_i = B\left[\left(\tfrac{\rho_i}{\rho_0}\right)^{\gamma} - 1\right],\qquad
\mathbf{F}_i = -\sum_j V_i V_j\,\tfrac{p_i + p_j}{2}\,\nabla W_{\text{spiky}} + \mu \sum_j V_i V_j\,(\mathbf{v}_j - \mathbf{v}_i)\,\nabla^2 W_{\text{visc}}$$

with $B = \rho_0 c^2/\gamma$ and $\Delta t \le 0.4\,h/c$ (CFL).

**PBF** predicts positions under gravity and then iteratively enforces $C_i = \rho_i/\rho_0 - 1 \le 0$:

$$\lambda_i = -\frac{C_i}{\sum_k \lVert \nabla_{\mathbf{x}_k} C_i \rVert^2 + \varepsilon},\qquad
\Delta\mathbf{x}_i = \frac{1}{\rho_0}\sum_j m_j\,(\lambda_i + \lambda_j + s_{\text{corr}})\,\nabla W_{\text{spiky}}(\mathbf{x}_i - \mathbf{x}_j)$$

followed by $\mathbf{v} = (\mathbf{x}^{*} - \mathbf{x})/\Delta t$ and XSPH velocity smoothing. The artificial-pressure term
$s_{\text{corr}}$ prevents particle clustering at the free surface.

## Performance

Time for one solver pass on the 15,400-particle dam-break scene (mid-wave, frame 40), 4-core cloud VM:

| Solver | Backend | Time per pass | Speed-up vs original |
|---|---|---:|---:|
| WCSPH | original per-particle Python loop | 898 ms | 1× |
| WCSPH | NumPy, vectorized pairs | 122 ms | 7× |
| WCSPH | Numba, parallel JIT | 10.9 ms | **82×** |
| PBF | NumPy, vectorized pairs | 162 ms | |
| PBF | Numba, parallel JIT | 13.2 ms | |

End to end, the 15,400-particle dam break (300 frames = 3 s of physics, PBF, Numba) simulates in **84 s**; the original
code needed ~23 min for 3 s of a 3,510-particle scene.
Reproduce with `python benchmarks/benchmark.py` (it includes the original loop solver for comparison).

## Engineering notes

A few problems that were more interesting than they first looked:

- **The fluid never settled.** Particle masses were set to $\rho_0 s^3$, but the SPH density of a regular lattice with that mass is ~1% above $\rho_0$. With a stiff Tait equation that 1% becomes a pressure kick about **5× the hydrostatic pressure** at t = 0. Masses are now calibrated so the initial lattice sits exactly at rest density (covered by a test).
- **Explicit WCSPH vs. walls.** With clamp-style boundaries, particles pile up against walls in sheets and the column loses about a third of its height. I tried boundary *density maps* (voxelized solids convolved with the kernel via FFT) to compensate. They fixed the static density at walls, edges and corners, but the explicit scheme stayed unstable next to the walls, so I implemented PBF, which handles the same simple boundaries robustly:

  ![WCSPH vs PBF on a resting water column](media/solver_comparison.png)

- **The jet opened into a cone.** A free jet should stay a column and thin out as it accelerates; mine widened from 5 to 12 cm in a 40 cm fall. Two separate causes, found by measuring the radius and lateral speed of the falling particles:
  1. PBF's artificial pressure term $s_{\text{corr}}$ is purely repulsive. Inside a pool it prevents clustering, but a free jet has no surface tension to balance it, so it pushes the stream apart. The jet scene turns it off.
  2. Emitted exactly at rest density, the jet sat right at the threshold of PBF's one-sided density constraint, which flickered on and off and kicked particles sideways (with 1 solver iteration the effect vanished, which gave it away). Emitting 10% below rest density removes it; this is now the default and is covered by a test.

- **The ice sank.** With clamp-style boundaries a submerged cube settled on the bottom of the glass whatever its density. Three separate causes:
  1. A particle next to a solid misses half of its neighbours, so it looks under-dense and the liquid crowds in: the cube displaced too little of it. Each solid now contributes the kernel integral over its volume to the density constraint, and the equal and opposite impulse pushes the cube.
  2. Then it floated too high. Holding a cube still and measuring the force gave 1.21-1.26× Archimedes' value, whatever the number of iterations or substeps: the kernel's finite reach makes a small body look bigger. The liquid now sees each cube 0.3 spacings smaller per side, a value fitted on one cube size and checked on another (0.98×) and at another resolution (0.94×). Ice (917 kg/m³) in water ends up 94% submerged; the theory says 92%.
  3. A cube lying flat on the glass never lifted off, because no particle fits under it. Real liquid does, as a thin film, so the film's hydrostatic pressure is added where the gap is under one spacing.
- **Surface tension in real units.** Akinci's coefficient has no direct physical meaning, so I calibrated it: a drop released out of round in zero gravity oscillates with a period that Rayleigh worked out in 1879. A coefficient of 0.29 at 2 mm spacing gives 0.457 s against 0.473 s for water.
- **Rendering cost.** The original metaball shader (thousands of blob components, `sturm`, dispersion, 120k photons) was still running after 10 minutes on a single 640×360 frame, and the exporter wrote invalid POV-Ray syntax (`sturm` before the blob components). Reconstructing a triangle mesh and making caustics optional brought a 720p frame down to ~30 s.

## Quick start

Requires **Python 3.10+**. [POV-Ray 3.7](https://www.povray.org/) and [FFmpeg](https://ffmpeg.org/) are only needed for rendering.

```bash
pip install -e ".[all]"          # numpy + numba, scikit-image, matplotlib, pytest, ruff
```

```bash
# 1. Simulate the dam break into output/cache (about 1.5 min with Numba)
sph-sim --scene dam-break --frames 300
#    ...or the water jet (about 12 min), or the whisky (15-20 min)
sph-sim --scene jet
sph-sim --scene whisky

# 2. Ray-trace frames (resumable; --frames 0:50 for a quick look, --preset dark for a studio look)
sph-render --width 1280 --height 720

# 3. Assemble the video and a README-sized GIF
sph-video --input-dir output/frames --output dam_break.mp4 --gif demo.gif

# 4. Snapshot sheet of the cache (needs the viz extra)
sph-plot --times 0.1,0.3,0.6,1,1.5,3 --out dam_break_snapshots.png
```

Other options: `--solver wcsph`, `--backend numpy`, `--scene jet|jet-compact|whisky|cascade|classic`,
`--export cache pov realflow`, `sph-render --caustics` (photon mapping) and
`sph-render --obj-dir output/meshes` (fluid surface as OBJ, one file per frame).

## Project structure

```text
src/sph/
├── config.py           # Dataclasses: fluid, PBF, tank, obstacles, scene presets, time step / CFL
├── particles.py        # Structure-of-Arrays particle state
├── spatial_hash.py     # Vectorized cell list -> unique interacting pairs
├── solver.py           # WCSPH, NumPy reference (+ shared kernels)
├── pbf.py              # Position Based Fluids, NumPy reference + Numba driver
├── solver_numba.py     # Compiled, parallel kernels (cell list traversal)
├── collisions.py       # Tank, sphere, cylinder, box and tumbler collision projection
├── walls.py            # Solids as part of the density constraint (kernel integrals)
├── rigid.py            # Ice cubes: rigid-body motion, contacts, coupling with the fluid
├── geometry.py         # Rotations and the rounded-box distance function
├── emitter.py          # Dam-break block and continuous jet emitter
├── simulation.py       # Frame loop, solver/backend selection, exporters
├── surface.py          # Splat + FFT smoothing + marching cubes
├── render.py           # sph-render: cache -> POV-Ray -> PNG
├── plots.py            # sph-plot: side/top snapshot sheets of a cache
├── cli.py              # sph-sim
└── exporters/          # Particle cache, POV-Ray scenes and studio set, RealFlow .bin, FFmpeg video
benchmarks/             # Backend benchmark incl. the original loop solver
tests/                  # unittest/pytest suite (run in CI on Python 3.10 and 3.12)
```

## Tests

```bash
pytest -q
ruff check src tests benchmarks
```

## Limitations and next steps

- The water scenes handle walls by position projection only, so particles still compact slightly next to solids. The whisky scene's solid density could be extended to spheres and cylinders.
- PBF leaves a small residual agitation (a few cm/s) in a pool at rest; the whisky scene damps it with stronger XSPH.
- Quantitative validation of the dam-break front against the Martin & Moyce (1952) experiments.
- A GPU backend (CUDA via Numba or Taichi) for 10⁶ particles.

## References

- M. Müller, D. Charypar, M. Gross. *Particle-Based Fluid Simulation for Interactive Applications.* SCA 2003.
- M. Becker, M. Teschner. *Weakly compressible SPH for free surface flows.* SCA 2007.
- M. Macklin, M. Müller. *Position Based Fluids.* ACM TOG (SIGGRAPH) 2013.
- N. Akinci, G. Akinci, M. Teschner. *Versatile Surface Tension and Adhesion for SPH Fluids.* ACM TOG (SIGGRAPH Asia) 2013.
- J. J. Monaghan. *Smoothed Particle Hydrodynamics.* Annu. Rev. Astron. Astrophys. 1992.
- D. Koschier, J. Bender. *Density Maps for Improved SPH Boundary Handling.* SCA 2017.

## Author

**Daniel Jiménez Soler** · [GitHub](https://github.com/Daniijs) · [LinkedIn](https://www.linkedin.com/in/daniel-jimenez-soler/)
