"""Typed configuration dataclasses and built-in scene presets for the SPH simulator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache


@lru_cache(maxsize=64)
def _lattice_kernel_sum(spacing: float, h: float) -> float:
    """Sum of the Poly6 kernel over a cubic lattice (including the center particle)."""
    k = int(math.ceil(h / spacing))
    total = 0.0
    poly6 = 315.0 / (64.0 * math.pi * h**9)
    for ix in range(-k, k + 1):
        for iy in range(-k, k + 1):
            for iz in range(-k, k + 1):
                r2 = (ix * ix + iy * iy + iz * iz) * spacing * spacing
                if r2 < h * h:
                    total += poly6 * (h * h - r2) ** 3
    return total


@dataclass(frozen=True)
class FluidConfig:
    """Physical and numerical parameters of the weakly compressible SPH fluid.

    The particle mass is calibrated so that the SPH density of an undisturbed
    cubic lattice is exactly ``rest_density``. Using ``rho_0 * spacing^3``
    instead leaves the initial block ~1% over-dense, which with a stiff Tait
    equation becomes a pressure kick several times the hydrostatic pressure.
    """

    particle_spacing: float = 0.024
    particle_radius: float = 0.014
    rest_density: float = 1000.0
    viscosity: float = 5.0
    speed_of_sound: float = 40.0
    eos_gamma: float = 7.0
    smoothing_radius: float = 0.060
    max_acceleration: float = 2000.0

    @property
    def particle_mass(self) -> float:
        return self.rest_density / _lattice_kernel_sum(self.particle_spacing, self.smoothing_radius)

    @property
    def eos_stiffness(self) -> float:
        """Tait bulk modulus ``B = rho_0 c^2 / gamma``."""
        return self.rest_density * self.speed_of_sound**2 / self.eos_gamma


@dataclass(frozen=True)
class PBFConfig:
    """Position Based Fluids parameters (Macklin & Müller, 2013)."""

    substeps: int = 4
    iterations: int = 4
    relaxation: float = 0.01
    scorr_k: float = 0.02
    scorr_n: int = 4
    scorr_dq: float = 0.2
    xsph: float = 0.02
    # Surface tension (Akinci et al. 2013): cohesion + curvature minimisation.
    # 0 disables it; ~1 is a good start at millimetre resolution.
    surface_tension: float = 0.0
    # Let the tank, glass and ice contribute to the fluid's density (sph.walls).
    # Needed for correct buoyancy; off by default to keep the older scenes as they were.
    solid_density: bool = False


@dataclass(frozen=True)
class TankBounds:
    """Axis-aligned bounding box for the fluid container."""

    x_min: float = -1.1
    x_max: float = 1.1
    y_min: float = 0.0
    y_max: float = 1.35
    z_min: float = -0.40
    z_max: float = 0.40
    wall_thickness: float = 0.02
    restitution: float = 0.25
    friction: float = 0.92

    @property
    def min_corner(self) -> tuple[float, float, float]:
        return (self.x_min, self.y_min, self.z_min)

    @property
    def max_corner(self) -> tuple[float, float, float]:
        return (self.x_max, self.y_max, self.z_max)

    @property
    def center(self) -> tuple[float, float, float]:
        return (
            0.5 * (self.x_min + self.x_max),
            0.5 * (self.y_min + self.y_max),
            0.5 * (self.z_min + self.z_max),
        )

    @property
    def size(self) -> tuple[float, float, float]:
        return (
            self.x_max - self.x_min,
            self.y_max - self.y_min,
            self.z_max - self.z_min,
        )


@dataclass(frozen=True)
class SphereObstacle:
    """Static spherical obstacle inside the tank."""

    center: tuple[float, float, float] = (-0.4, 0.6, 0.0)
    radius: float = 0.4
    restitution: float = 0.1
    friction: float = 0.995
    # Radius of the post holding the sphere up, as a fraction of its radius
    # (0 = floating sphere). The post is a real obstacle the water flows around.
    stand_ratio: float = 0.14

    def stand(self, floor_y: float) -> CylinderObstacle | None:
        """The vertical post from the floor to the sphere's centre, if any."""
        if self.stand_ratio <= 0.0:
            return None
        cx, cy, cz = self.center
        return CylinderObstacle(
            x=cx,
            z=cz,
            radius=self.stand_ratio * self.radius,
            y_min=floor_y,
            y_max=cy,
            restitution=self.restitution,
            friction=self.friction,
        )


@dataclass(frozen=True)
class CylinderObstacle:
    """Static vertical cylindrical pillar inside the tank."""

    x: float
    z: float
    radius: float
    y_min: float = 0.0
    y_max: float = 1.15
    restitution: float = 0.15
    friction: float = 0.98


@dataclass(frozen=True)
class BoxObstacle:
    """Static axis-aligned solid block or deflector step inside the tank."""

    min_corner: tuple[float, float, float]
    max_corner: tuple[float, float, float]
    restitution: float = 0.2
    friction: float = 0.95


@dataclass(frozen=True)
class TumblerConfig:
    """A drinking glass standing on the floor: thick base, straight walls, open top.

    The liquid is kept inside (radius < ``inner_radius`` above ``base_top``) and
    whatever spills runs down the outside (radius > ``outer_radius``).
    """

    x: float = 0.0
    z: float = 0.0
    inner_radius: float = 0.04
    wall: float = 0.004
    base_top: float = 0.015
    rim: float = 0.095
    restitution: float = 0.0
    friction: float = 0.99

    @property
    def outer_radius(self) -> float:
        return self.inner_radius + self.wall


@dataclass(frozen=True)
class IceCubeConfig:
    """A rigid ice cube (rounded box), two-way coupled with the liquid.

    ``rotation`` is in degrees about x, y and z (applied in that order). Before
    ``release_time`` the cube is held at its start pose, so a cube can wait out
    of frame and then be dropped with ``velocity``.
    """

    center: tuple[float, float, float]
    size: float = 0.03
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rounding: float = 0.18  # edge radius as a fraction of the size
    density: float = 917.0
    release_time: float = 0.0
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    angular_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class EmitterConfig:
    """Configuration for the circular layer fluid emitter."""

    position: tuple[float, float, float] = (-0.4, 1.6, 0.0)
    velocity: tuple[float, float, float] = (0.0, -1.2, 0.0)
    column_radius: float = 0.14
    total_layers: int = 25
    layer_rotation_step: float = math.pi / 8.0
    # Layer spacing in particle spacings. Slightly above 1 keeps the free jet
    # just under rest density: at (or above) rest density the PBF constraint
    # flickers on and off inside the jet and kicks particles sideways.
    interval_scale: float = 1.1
    axial_jitter: float = 0.0  # random offset along the jet axis, in particle spacings


@dataclass(frozen=True)
class InitialBlockConfig:
    """Initial resting block of fluid (e.g., for dam-break benchmarks)."""

    min_corner: tuple[float, float, float]
    max_corner: tuple[float, float, float]
    initial_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    jitter_ratio: float = 0.08


@dataclass(frozen=True)
class CameraConfig:
    """Fixed render camera; scenes without one are framed automatically."""

    location: tuple[float, float, float]
    look_at: tuple[float, float, float]
    angle: float = 40.0


@dataclass(frozen=True)
class SimulationConfig:
    """Top-level simulation parameters."""

    name: str = "dam-break"
    fluid: FluidConfig = FluidConfig()
    tank: TankBounds = TankBounds()
    spheres: tuple[SphereObstacle, ...] = ()
    cylinders: tuple[CylinderObstacle, ...] = ()
    boxes: tuple[BoxObstacle, ...] = ()
    glass: TumblerConfig | None = None
    ice: tuple[IceCubeConfig, ...] = ()
    emitter: EmitterConfig | None = None
    initial_block: InitialBlockConfig | None = None
    camera: CameraConfig | None = None
    surface_kernel_radius: float = 2.0  # surface-meshing kernel, in particle spacings
    surface_iso_level: float = 0.5  # lower values also mesh thin sheets and streams
    gravity: tuple[float, float, float] = (0.0, -9.81, 0.0)
    solver: str = "pbf"
    pbf: PBFConfig = PBFConfig()
    frame_time: float = 0.01
    substeps: int | None = None
    total_frames: int = 600
    initial_capacity: int = 10000
    show_tank: bool = True  # draw the tank's frame and glass walls when rendering

    def time_step(self) -> tuple[float, int]:
        """Return ``(dt, substeps)`` for one frame with the configured solver.

        PBF is unconditionally stable and uses a fixed number of substeps. WCSPH
        is explicit, so its time step obeys the CFL condition
        ``dt <= 0.4 h / c`` (Monaghan 1992).
        """
        if self.substeps is not None:
            substeps = self.substeps
        elif self.solver == "pbf":
            substeps = self.pbf.substeps
        else:
            dt_cfl = 0.4 * self.fluid.smoothing_radius / (1.1 * self.fluid.speed_of_sound)
            substeps = max(1, math.ceil(self.frame_time / dt_cfl))
        return self.frame_time / substeps, substeps


SOLVERS = ("pbf", "wcsph")


def dam_break_config() -> SimulationConfig:
    """3D dam-break wave impacting staggered copper pillars and a low steel weir."""
    return SimulationConfig(
        name="dam-break",
        fluid=FluidConfig(
            particle_spacing=0.032,
            particle_radius=0.018,
            smoothing_radius=0.072,
            viscosity=5.0,
            speed_of_sound=40.0,
        ),
        tank=TankBounds(
            x_min=-1.15,
            x_max=1.15,
            y_min=0.0,
            y_max=1.35,
            z_min=-0.42,
            z_max=0.42,
            wall_thickness=0.02,
            restitution=0.25,
            friction=0.93,
        ),
        cylinders=(
            CylinderObstacle(x=0.02, z=-0.16, radius=0.11, y_min=0.0, y_max=1.10),
            CylinderObstacle(x=0.38, z=0.15, radius=0.11, y_min=0.0, y_max=1.10),
        ),
        boxes=(
            # The weir spans the full tank width (it extends into the side walls).
            BoxObstacle(min_corner=(0.74, 0.0, -0.45), max_corner=(0.88, 0.24, 0.45)),
        ),
        initial_block=InitialBlockConfig(
            min_corner=(-1.114, 0.036, -0.384),
            max_corner=(-0.44, 0.92, 0.39),
            jitter_ratio=0.08,
        ),
        total_frames=400,
    )


def cascade_config() -> SimulationConfig:
    """Continuous jet cascading across two staggered metallic spheres into a compact tank."""
    return SimulationConfig(
        name="cascade",
        fluid=FluidConfig(
            particle_spacing=0.022,
            particle_radius=0.013,
            smoothing_radius=0.050,
            viscosity=1.0,
            speed_of_sound=40.0,
        ),
        tank=TankBounds(
            x_min=-1.1,
            x_max=1.3,
            y_min=0.0,
            y_max=1.65,
            z_min=-0.45,
            z_max=0.45,
            wall_thickness=0.02,
        ),
        spheres=(
            SphereObstacle(center=(-0.45, 0.92, 0.0), radius=0.28),
            SphereObstacle(center=(0.22, 0.44, 0.06), radius=0.24),
        ),
        boxes=(
            BoxObstacle(min_corner=(0.82, 0.0, -0.48), max_corner=(0.94, 0.22, 0.48)),
        ),
        emitter=EmitterConfig(
            position=(-0.55, 1.52, 0.0),
            velocity=(0.25, -1.25, 0.0),
            column_radius=0.14,
            total_layers=110,
        ),
        total_frames=750,
    )


def classic_config() -> SimulationConfig:
    """Original long-tank jet impacting a single sphere."""
    return SimulationConfig(
        name="classic",
        fluid=FluidConfig(
            particle_spacing=0.02,
            particle_radius=0.012,
            smoothing_radius=0.045,
            viscosity=1.0,
            speed_of_sound=40.0,
        ),
        tank=TankBounds(
            x_min=-1.2,
            x_max=3.2,
            y_min=0.0,
            y_max=1.8,
            z_min=-0.7,
            z_max=0.7,
            wall_thickness=0.02,
            restitution=0.3,
            friction=0.9,
        ),
        spheres=(SphereObstacle(center=(-0.4, 0.6, 0.0), radius=0.4),),
        emitter=EmitterConfig(
            position=(-0.4, 1.6, 0.0),
            velocity=(0.0, -1.2, 0.0),
            column_radius=0.14,
            total_layers=90,
        ),
        total_frames=2000,
    )


def jet_config() -> SimulationConfig:
    """Continuous vertical jet from a nozzle onto the top of a sphere in a long tank.

    The jet is coaxial with the sphere, so the water splits into a sheet over
    it and spreads to both ends of the tank. The nozzle speed is chosen so the
    stream at most doubles its particle spacing before impact (it accelerates
    from 2.2 to ~3.6 m/s), which keeps the column continuous instead of
    breaking into separate layers.
    """
    s = 0.015
    return SimulationConfig(
        name="jet",
        fluid=FluidConfig(
            particle_spacing=s,
            particle_radius=0.6 * s,
            smoothing_radius=2.25 * s,
            viscosity=1.0,
            speed_of_sound=40.0,
        ),
        tank=TankBounds(
            x_min=-0.95,
            x_max=0.95,
            y_min=0.0,
            y_max=1.2,
            z_min=-0.36,
            z_max=0.36,
            wall_thickness=0.02,
            restitution=0.2,
            friction=0.95,
        ),
        spheres=(
            SphereObstacle(center=(0.0, 0.40, 0.0), radius=0.19, restitution=0.05, friction=0.99, stand_ratio=0.22),
        ),
        emitter=EmitterConfig(
            position=(0.0, 1.02, 0.0),
            velocity=(0.0, -2.0, 0.0),
            column_radius=0.075,
            total_layers=560,  # 560 * 1.1 s / 2.0 m/s = 4.6 s of flow
            layer_rotation_step=0.61,
            axial_jitter=0.3,
        ),
        # No artificial pressure: s_corr is purely repulsive and, with no surface
        # tension to balance it, it blows the free jet open into a cone.
        pbf=PBFConfig(substeps=8, scorr_k=0.0),
        frame_time=1.0 / 60.0,
        total_frames=390,
        surface_kernel_radius=2.5,  # smoother free jet
        surface_iso_level=0.3,  # also mesh the sheet that leaves the sphere
        camera=CameraConfig(location=(0.35, 1.2, -2.95), look_at=(0.0, 0.53, 0.0), angle=47.0),
        initial_capacity=48000,
    )


def jet_compact_config() -> SimulationConfig:
    """The first jet scene: an off-centre jet onto a sphere in a compact tank.

    Rendered square (960x960). Kept as its own scenario next to ``jet``.

    The nozzle speed is chosen so the stream at most doubles its particle
    spacing before impact (it accelerates from 2.2 to ~3.6 m/s), which keeps
    the column continuous instead of breaking into separate layers.
    """
    s = 0.015
    return SimulationConfig(
        name="jet-compact",
        fluid=FluidConfig(
            particle_spacing=s,
            particle_radius=0.6 * s,
            smoothing_radius=2.25 * s,
            viscosity=1.0,
            speed_of_sound=40.0,
        ),
        tank=TankBounds(
            x_min=-0.55,
            x_max=0.55,
            y_min=0.0,
            y_max=1.25,
            z_min=-0.36,
            z_max=0.36,
            wall_thickness=0.02,
            restitution=0.2,
            friction=0.95,
        ),
        spheres=(SphereObstacle(center=(-0.10, 0.40, 0.0), radius=0.19, restitution=0.05, friction=0.99),),
        emitter=EmitterConfig(
            position=(-0.065, 1.08, 0.025),
            velocity=(0.0, -2.2, 0.0),
            column_radius=0.05,
            total_layers=550,  # 550 * 1.1 s / 2.2 m/s = 4.1 s of flow
            layer_rotation_step=0.61,
            axial_jitter=0.3,
        ),
        # No artificial pressure: s_corr is purely repulsive and, with no surface
        # tension to balance it, it blows the free jet open into a cone.
        pbf=PBFConfig(substeps=8, scorr_k=0.0),
        frame_time=1.0 / 60.0,
        total_frames=330,
        surface_kernel_radius=2.5,  # smoother free jet
        surface_iso_level=0.3,  # also mesh the sheet that leaves the sphere
        camera=CameraConfig(location=(0.80, 0.85, -2.05), look_at=(-0.03, 0.50, 0.0), angle=39.0),
        initial_capacity=25000,
    )


def whisky_config() -> SimulationConfig:
    """Whisky poured over ice in a tumbler, then one more cube dropped in (true scale).

    The scene is 8 cm wide, where surface tension matters: at this spacing a
    coefficient of 0.29 reproduces the oscillation period of a water drop
    (0.072 N/m), and it scales with the tension, so 0.12 stands for whisky
    (about 0.03 N/m). Frames are 1/90 s apart, for 3x slow motion at 30 fps.
    """
    s = 0.002
    glass = TumblerConfig(inner_radius=0.04, wall=0.004, base_top=0.014, rim=0.095)
    size = 0.028
    rest = glass.base_top + size / 2 + 0.0005
    return SimulationConfig(
        name="whisky",
        fluid=FluidConfig(
            particle_spacing=s,
            particle_radius=0.6 * s,
            smoothing_radius=2.25 * s,
            rest_density=950.0,  # 40 % vol.
        ),
        tank=TankBounds(-0.13, 0.13, 0.0, 0.30, -0.13, 0.13, wall_thickness=0.0, restitution=0.0, friction=0.9),
        glass=glass,
        ice=(
            IceCubeConfig(center=(-0.0185, rest, 0.004), size=size, rotation=(0.0, 24.0, 0.0)),
            IceCubeConfig(center=(0.0175, rest, -0.007), size=size, rotation=(0.0, -31.0, 0.0)),
            IceCubeConfig(
                center=(-0.004, 0.225, 0.012),
                size=size,
                rotation=(28.0, 15.0, 35.0),
                release_time=1.75,
                angular_velocity=(3.0, 1.0, -4.0),
            ),
        ),
        emitter=EmitterConfig(
            position=(0.055, 0.21, 0.004),
            velocity=(-0.35, -0.55, 0.0),
            column_radius=0.0065,
            total_layers=420,  # 420 * 1.1 s / 0.65 m/s = 1.4 s of flow
            layer_rotation_step=0.61,
            axial_jitter=0.3,
        ),
        pbf=PBFConfig(substeps=10, scorr_k=0.0, surface_tension=0.12, xsph=0.1, solid_density=True),
        frame_time=1.0 / 90.0,
        total_frames=270,
        surface_kernel_radius=2.5,
        surface_iso_level=0.35,
        show_tank=False,
        camera=CameraConfig(location=(0.0, 0.082, -0.42), look_at=(0.0, 0.061, 0.0), angle=22.0),
        initial_capacity=24000,
    )


SCENE_PRESETS = {
    "jet": jet_config,
    "jet-compact": jet_compact_config,
    "whisky": whisky_config,
    "dam-break": dam_break_config,
    "cascade": cascade_config,
    "classic": classic_config,
}


def scene_preset(name: str = "dam-break") -> SimulationConfig:
    """Return a built-in simulation scene configuration by name."""
    if name not in SCENE_PRESETS:
        valid = ", ".join(sorted(SCENE_PRESETS))
        raise ValueError(f"Unknown scene '{name}'. Expected one of: {valid}")
    return SCENE_PRESETS[name]()


def default_config() -> SimulationConfig:
    """Return the default hero simulation configuration (`dam-break`)."""
    return dam_break_config()
