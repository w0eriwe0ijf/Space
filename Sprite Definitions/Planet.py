import numpy as np
from opensimplex import OpenSimplex
from CelestialBody import CelestialBody


class Planet(CelestialBody):
  """Orbiting, tilted, spinning planet with a landable noise-displaced surface, gravity well, and reentry atmosphere."""

  def __init__(
      self,
      vertices: np.ndarray,
      faces: np.ndarray,
      convex,
      mesh_id: int,
      spin_speed: float,
      surface_radius: float,
      gravity_mass: float = 2e4,
      G: float = 1.0,
      atmosphere_height: float = 0.0,
      atmosphere_density: float = 1.0,
      landable: bool = True,
      seed: int = 42,
      sea_level: float = 0.0,
      height_scale: float = 0.08,
      noise_frequency: float = 2.2,
      noise_octaves: int = 5,
      axial_tilt_rad: float = 0.0,
      orbit_parent: CelestialBody | None = None,
      orbit_radius: float = 0.0,
      orbit_speed: float | None = None,
      orbit_inclination_rad: float = 0.0,
      initial_orbit_angle: float = 0.0,
      initial_spin_angle: float = 0.0,
      velocity: tuple[float, float, float] | np.ndarray | None = None,
      is_static: bool = False,
      bounding_box=None,
      scale=(1.0, 1.0, 1.0),
      position=(0.0, 0.0, 0.0),
      mass: float | None = np.inf,
  ):
    super().__init__(
        vertices=vertices,
        faces=faces,
        convex=convex,
        mesh_id=mesh_id,
        spin_speed=spin_speed,
        surface_radius=surface_radius,
        gravity_mass=gravity_mass,
        G=G,
        axial_tilt_rad=axial_tilt_rad,
        orbit_parent=orbit_parent,
        orbit_radius=orbit_radius,
        orbit_speed=orbit_speed,
        orbit_inclination_rad=orbit_inclination_rad,
        initial_orbit_angle=initial_orbit_angle,
        initial_spin_angle=initial_spin_angle,
        velocity=velocity,
        is_static=is_static,
        bounding_box=bounding_box,
        scale=scale,
        position=position,
        mass=mass,
    )
    self.atmosphere_height = float(atmosphere_height)
    self.atmosphere_radius = self.surface_radius + self.atmosphere_height
    self.atmosphere_density = float(atmosphere_density)
    self.landable = bool(landable)

    self._noise = OpenSimplex(seed=seed)
    self.sea_level = float(sea_level)
    self.height_scale = float(height_scale)
    self.noise_frequency = float(noise_frequency)
    self.noise_octaves = int(noise_octaves)

  def get_surface_radius_at(self, world_pos: np.ndarray) -> float:
    """Returns exact terrain/ocean radius under world_pos, accounting for planet spin and tilt."""
    rel_pos = world_pos - self.position
    dist = float(np.linalg.norm(rel_pos))
    if dist < 1e-8 or self.height_scale == 0.0:
      return self.surface_radius

    local_dir = (rel_pos / dist) @ self.rot_mat

    elev = 0.0
    amp, freq, norm_amp = 1.0, self.noise_frequency, 0.0
    for _ in range(self.noise_octaves):
      elev += (
          self._noise.noise3(
              float(local_dir[0] * freq),
              float(local_dir[1] * freq),
              float(local_dir[2] * freq),
          )
          * amp
      )
      norm_amp += amp
      amp *= 0.5
      freq *= 2.05
    elev /= norm_amp

    displaced_h = self.sea_level if elev <= self.sea_level else elev
    return self.surface_radius * (1.0 + displaced_h * self.height_scale)

  def sample_atmosphere(
      self, ship_pos: np.ndarray, ship_vel: np.ndarray
  ) -> tuple[float, float, float]:
    rel_pos = ship_pos - self.position
    dist = float(np.linalg.norm(rel_pos))
    local_ground_radius = self.get_surface_radius_at(ship_pos)
    altitude = dist - local_ground_radius

    if self.atmosphere_height <= 0.0 or dist >= self.atmosphere_radius:
      return altitude, 0.0, 0.0

    t = float(np.clip(1.0 - (altitude / self.atmosphere_height), 0.0, 1.0))
    density_ratio = (t * t) * self.atmosphere_density

    air_vel = self.surface_velocity_at(ship_pos)
    rel_airspeed = float(np.linalg.norm(ship_vel - air_vel))
    return altitude, density_ratio, rel_airspeed
