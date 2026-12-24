# 3D SPH Fluid Simulation

[![tests](https://github.com/Daniijs/simulacion-fluidos-sph/actions/workflows/tests.yml/badge.svg)](https://github.com/Daniijs/simulacion-fluidos-sph/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

<p align="center">
  <img src="media/whisky.gif" width="480" alt="Whisky poured over ice cubes in a glass, simulated and ray-traced">
</p>

**This whisky does not exist.** It is 15,540 particles, three rigid ice cubes and
a ray tracer. The ice floats because the liquid pushes it up, and the amber is
light being absorbed on its way through the drink.

Behind it is a particle-based 3D fluid simulator written from scratch in Python:
two SPH solvers (**Position Based Fluids** and **weakly compressible SPH**), a
NumPy reference implementation plus a **multi-core Numba backend**,
marching-cubes surface reconstruction and an offline **POV-Ray** rendering
pipeline.

It started as a university assignment on fluid dynamics: a per-particle Python
loop that needed ~23 minutes for a 3-second clip with 3,500 particles. This
version simulates **4× more particles in under a minute and a half**, stays
stable, and is tested from the physics to the final video.

**[Technical report (PDF, in Spanish)](docs/memoria.pdf)**: the model, the three scenes, how they compare with
theory, and what the simulator does not reproduce yet.

## Three scenes, one engine

Only the preset changes from one scene to the next. They were built in this
order, and each one needed physics that the previous one did not have.

| | Scene | Particles | Spacing | Physics time | Simulation time | What it added |
|---|---|---:|---:|---:|---:|---|
| 1 | [**Dam break**](#1-dam-break) · [video](media/dam_break.mp4) | 15,400 | 3.2 cm | 3 s | 84 s | Incompressible flow, free surface, fixed obstacles |
| 2 | [**Water jet**](#2-water-jet-onto-a-sphere) · [video](media/jet.mp4) | 52,080 | 1.5 cm | 6.5 s | ~12 min | Continuous inflow, free jet, spray |
| 3 | [**Whisky on the rocks**](#3-whisky-on-the-rocks) · [video](media/whisky.mp4) | 15,540 | 2 mm | 3 s | ~15 min | Surface tension, floating rigid bodies, glass |

Simulated on a 4-core cloud VM. The videos play in slow motion: about 3× for the
dam break and the whisky, 2× for the jet.

The diagrams below are drawn straight from the simulation data with `sph-plot`:
every particle projected from the front and from above, coloured by speed on one
shared scale, with the solids in grey.

---

### 1. Dam break

<p align="center">
  <img src="media/dam_break.gif" width="640" alt="A column of water collapses around two pillars and a weir">
</p>

**What happens.** A column of water 0.9 m high is released at one end of a 2.3 m
tank. The front speeds up past 4 m/s, splits around two pillars, climbs over a
weir and hits the far wall. The wave comes back and the water levels out in about
3 seconds.

**What it shows.** The classic test for a free-surface solver: a lot of water, moving
fast, that must keep its volume and end up at rest.

![Snapshots of the dam-break scene](media/dam_break_snapshots.png)

#### Physics introduced here

The fluid is a set of particles, and any quantity at a point is a weighted sum over
its neighbours within a radius $h$ (SPH). Density uses the Poly6 kernel of Müller
et al. (2003), pressure the Spiky gradient, and viscosity its own Laplacian:

```math
\rho_i = \sum_j m_j\, W_{\text{poly6}}(\mathbf{x}_i - \mathbf{x}_j, h)
```

Water barely compresses, so $\rho$ must stay close to $\rho_0$. The two solvers
enforce that in different ways.

**WCSPH** turns density errors into pressure with the Tait equation and integrates
the forces explicitly:

```math
p_i = B\left[\left(\tfrac{\rho_i}{\rho_0}\right)^{\gamma} - 1\right],\qquad
\mathbf{F}_i = -\sum_j V_i V_j\,\tfrac{p_i + p_j}{2}\,\nabla W_{\text{spiky}} + \mu \sum_j V_i V_j\,(\mathbf{v}_j - \mathbf{v}_i)\,\nabla^2 W_{\text{visc}}
```

with $B = \rho_0 c^2/\gamma$ and a time step limited by the speed of sound, $\Delta t \le 0.4\,h/c$ (CFL).

**PBF**, the default, predicts positions under gravity and then moves the particles until
$C_i = \rho_i/\rho_0 - 1 \le 0$ holds:

```math
\lambda_i = -\frac{C_i}{\sum_k \lVert \nabla_{\mathbf{x}_k} C_i \rVert^2 + \varepsilon},\qquad
\Delta\mathbf{x}_i = \frac{1}{\rho_0}\sum_j m_j\,(\lambda_i + \lambda_j + s_{\text{corr}})\,\nabla W_{\text{spiky}}(\mathbf{x}_i - \mathbf{x}_j)
```

The new velocity is the displacement divided by $\Delta t$, smoothed with XSPH. The
artificial pressure $s_{\text{corr}}$ stops particles from clustering at the free surface.

#### What went wrong

- **The fluid never settled.** Particle masses were set to $\rho_0 s^3$, but the SPH
  density of a regular lattice with that mass is ~1% above $\rho_0$. With a stiff Tait
  equation that 1% becomes a pressure kick about **5× the hydrostatic pressure** at
  t = 0. Masses are now calibrated so the initial lattice sits exactly at rest density.
- **Explicit WCSPH vs. walls.** With clamp-style boundaries, particles pile up against
  the walls in sheets and the column loses about a third of its height. Boundary
  *density maps* (voxelized solids convolved with the kernel via FFT) fixed the static
  density at walls, edges and corners, but the explicit scheme stayed unstable next to
  them. So I implemented PBF, which handles the same simple boundaries robustly:

  ![WCSPH vs PBF on a resting water column](media/solver_comparison.png)

---

### 2. Water jet onto a sphere

<p align="center">
  <img src="media/jet.gif" width="640" alt="A vertical water jet hits a sphere and spreads into a bell-shaped sheet">
</p>

**What happens.** A 15 cm wide jet leaves a nozzle at 2 m/s, falls 0.4 m and hits the
top of a sphere. It opens into a bell-shaped sheet that breaks into drops, and reaches
both ends of the 1.9 m tank in under a second. After 4.6 s the flow stops and the
water settles.

**What it shows.** Collisions at speed, and water that keeps arriving: the scene starts
empty and ends with 52,080 particles. In the top view, the bell appears as a ring of
fast particles around the impact.

![Snapshots of the water-jet scene](media/jet_snapshots.png)

#### Physics introduced here

- **Continuous inflow.** Layers of particles leave the nozzle at their exact emission
  time, not at the next substep, so the stream keeps an even spacing instead of pulsing.
- **A free jet.** Nothing holds the column together from the sides. Gravity speeds it
  up, and since the flow rate is constant a real jet gets thinner:

  ```math
  v(y) = \sqrt{v_0^2 + 2 g\,y},\qquad r(y) = r_0\sqrt{v_0 / v(y)}
  ```

  The simulated speed follows this within 0.5%. The radius does not: it stays at 7.5 cm
  where theory gives 5.9 cm, 32 cm below the nozzle. PBF's constraint stops the water from
  compressing but not from spreading out, so the falling jet loses density instead of width.

- **Curved obstacles.** The sphere pushes particles out along its normal, with
  restitution and friction. Its stand is a real obstacle too, not just part of the picture.
- **Spray.** Particles without enough neighbours to form a surface are rendered as
  separate droplets.

#### What went wrong

**The jet opened into a cone.** In the first version it widened from 5 to 12 cm in a
40 cm fall, when it should get thinner. Measuring the radius and the lateral speed of the
falling particles led to two separate causes:

1. The artificial pressure $s_{\text{corr}}$ is purely repulsive. In a pool it prevents
   clustering, but a free jet has no surface tension to balance it, so it pushes the
   stream apart. This scene turns it off.
2. Emitted exactly at rest density, the jet sat right at the threshold of PBF's
   one-sided constraint, which flickered on and off and kicked particles sideways. With
   a single solver iteration the effect vanished, which gave it away. Emitting ~10% below
   rest density removes it.

---

### 3. Whisky on the rocks

<p align="center">
  <img src="media/whisky_still.jpg" width="480" alt="The third ice cube about to hit the whisky">
</p>

**What happens.** A 1.4 s pour fills an 8 cm wide tumbler around two ice cubes, which
come off the bottom and start to float. Then a third one drops in from above, splashes
and comes to rest on the other two. The animation is at the top of this page and the
full video is [here](media/whisky.mp4).

**What it shows.** What the engine could be used for: a product shot, at true scale and
with nothing filmed.

![Snapshots of the whisky scene](media/whisky_snapshots.png)

#### Physics introduced here

A glass is about 25 times smaller than the tanks above, and at that size different
things matter.

**Surface tension** holds the stream and the drops together (Akinci et al. 2013). Particles
attract each other through a cohesion kernel $C$ (and repel when too close), and a second term pulls neighbouring
surface normals $\mathbf{n}$ together, which shrinks the surface:

```math
\mathbf{a}_i = -\gamma \sum_j \frac{2\rho_0}{\rho_i + \rho_j}\left[\, m_j\, C(r_{ij})\,\hat{\mathbf{r}}_{ij} + (\mathbf{n}_i - \mathbf{n}_j) \right],\qquad
\mathbf{n}_i = h \sum_j \frac{m_j}{\rho_j}\,\nabla W_{ij}
```

**Solids that the liquid can feel.** Each solid adds to the density of nearby particles
the part of the kernel that lies inside it, as if it were filled with liquid:

```math
\frac{\rho_i}{\rho_0} = \frac{1}{\rho_0}\sum_j m_j\,W_{ij} + \sum_{\text{solids}} \int_{\text{solid}} W(\mathbf{x}_i - \mathbf{x})\,dV
```

**Two-way coupling.** Whenever a solid pushes a particle, the ice cube receives the
opposite impulse at that point. Buoyancy, drag and splash loads all come out of that sum
instead of being modelled one by one (the only addition is the thin film described below). The cubes are rigid bodies that turn, and that collide
with the glass and each other with friction.

**Light.** The colour is not painted on. Light fades with the distance $d$ it travels through the
liquid (Beer-Lambert), much faster in blue than in red, so thin parts look golden and deep
parts look brown:

```math
I = I_0\,e^{-\alpha d},\qquad \alpha_{\text{red}} = 3.1,\quad \alpha_{\text{green}} = 18,\quad \alpha_{\text{blue}} = 60\ \text{m}^{-1}
```

#### Checked against theory

| Test | Simulation | Theory |
|---|---:|---:|
| Oscillation period of a 3 cm water drop in zero gravity (Rayleigh 1879) | 0.457 s | 0.473 s |
| Submerged part of an ice cube floating in water (Archimedes) | 91.4% | 91.7% |
| Buoyant force on a cube held still under water, relative to Archimedes | 0.98 | 1 |

The drop is how the surface tension coefficient was calibrated, since Akinci's $\gamma$ has
no direct physical meaning: 0.29 at 2 mm spacing stands for water, and whisky uses 0.12.
The floating test was repeated with cubes of 400, 600 and 750 kg/m³; the largest error in the
submerged fraction was 0.014.

#### What went wrong

**The ice sank.** With clamp-style boundaries, a submerged cube settled on the bottom of the
glass whatever its density. Three separate causes:

1. A particle next to a solid misses half of its neighbours, so it looks under-dense and
   the liquid crowds in: the cube displaced too little of it. That is why solids now
   contribute to the density.
2. Then it floated too high. The force on a cube held still was 1.21-1.26× Archimedes'
   value, whatever the number of iterations or substeps: the kernel's finite reach makes a
   small body look bigger. The liquid now sees each cube 0.3 spacings smaller per side, a
   value fitted on one cube size and checked on another (0.98×) and at another
   resolution (0.94×).
3. A cube lying flat on the glass never lifted off, because no particle fits under it. Real
   liquid does, as a thin film, so the film's hydrostatic pressure is added where the gap
   is under one spacing.

---

## How it works

```mermaid
flowchart LR
    A[Scene preset] --> B[Solver<br/>PBF or WCSPH<br/>NumPy or Numba]
    B --> C[(Particle cache<br/>.npz per frame)]
    B -.-> R[RealFlow .bin]
    C --> D[Surface<br/>marching cubes]
    D --> E[POV-Ray scene<br/>glass, Beer-Lambert liquid]
    E --> F[PNG frames] --> G[FFmpeg<br/>MP4 / GIF]
    D -.-> O[OBJ meshes]
    C -.-> P[sph-plot<br/>snapshot sheets]
```

- **Fast without leaving Python.** Neighbor search is a sorted **cell list built with array
  operations only**: every interacting pair is produced once, with no per-particle Python
  loop. The optional **Numba** backend runs the same equations as compiled, parallel loops.
- **Momentum is conserved to machine precision.** Pair forces are applied with opposite
  signs (Newton's third law), and a test checks it.
- **From particles to a surface.** Trilinear splat → FFT kernel smoothing → marching cubes,
  ~0.1 s/frame. Meshes can be exported as OBJ for Blender.
- **Simulation and rendering are decoupled.** Simulate once into a particle cache, then
  render as many times as needed with different looks. Renders are resumable.
- **Affordable rendering.** The original metaball shader (thousands of blob components, 120k
  photons) was still running after 10 minutes on a single 640×360 frame. Rebuilding a
  triangle mesh and making caustics optional brought a 720p frame down to ~30 s.
- **Tested and linted in CI.** 37 tests, including NumPy-vs-Numba equivalence, momentum
  conservation, incompressibility, buoyancy, neighbor search vs brute force and binary
  export formats.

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

## Quick start

Requires **Python 3.10+**. [POV-Ray 3.7](https://www.povray.org/) and [FFmpeg](https://ffmpeg.org/) are only needed for rendering.

```bash
git clone https://github.com/Daniijs/simulacion-fluidos-sph
cd simulacion-fluidos-sph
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
sph-video --input-dir output/frames --output dam_break.mp4 --gif dam_break.gif

# 4. Snapshot sheet of the cache (needs the viz extra)
sph-plot --times 0.1,0.3,0.6,1,1.5,3 --out dam_break_snapshots.png
```

Other options: `--solver wcsph`, `--backend numpy`, `--scene jet|whisky|cascade|classic`,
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
├── integrator.py       # Symplectic Euler step for WCSPH
├── emitter.py          # Dam-break block and continuous jet emitter
├── simulation.py       # Frame loop, solver/backend selection, exporters
├── surface.py          # Splat + FFT smoothing + marching cubes
├── render.py           # sph-render: cache -> POV-Ray -> PNG
├── plots.py            # sph-plot: side/top snapshot sheets of a cache
├── cli.py              # sph-sim
└── exporters/          # Particle cache, POV-Ray scenes and studio set, RealFlow .bin, FFmpeg video
docs/memoria.pdf        # Technical report (Spanish)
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
- The free jet keeps its width instead of getting thinner as it falls. Adding cohesion to that scene could fix it.
- PBF leaves a small residual agitation (a few cm/s) in a pool at rest; the whisky scene damps it with stronger XSPH.
- Quantitative validation of the dam-break front against the Martin & Moyce (1952) experiments.
- A GPU backend (CUDA via Numba or Taichi) for 10⁶ particles.

## References

- M. Müller, D. Charypar, M. Gross. *Particle-Based Fluid Simulation for Interactive Applications.* SCA 2003.
- M. Becker, M. Teschner. *Weakly compressible SPH for free surface flows.* SCA 2007.
- M. Macklin, M. Müller. *Position Based Fluids.* ACM TOG (SIGGRAPH) 2013.
- N. Akinci, G. Akinci, M. Teschner. *Versatile Surface Tension and Adhesion for SPH Fluids.* ACM TOG (SIGGRAPH Asia) 2013.
- Lord Rayleigh. *On the Capillary Phenomena of Jets.* Proc. R. Soc. London 1879.
- J. J. Monaghan. *Smoothed Particle Hydrodynamics.* Annu. Rev. Astron. Astrophys. 1992.
- D. Koschier, J. Bender. *Density Maps for Improved SPH Boundary Handling.* SCA 2017.

## Author

**Daniel Jiménez Soler** · [GitHub](https://github.com/Daniijs) · [LinkedIn](https://www.linkedin.com/in/daniel-jimenez-soler/)
