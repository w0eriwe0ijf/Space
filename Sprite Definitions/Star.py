import numpy as np
from CelestialBody import CelestialBody


class Star(CelestialBody):

  def __init__(
      self,
      vertices: np.ndarray,
      faces: np.ndarray,
      convex,
      mesh_id: int,
      spin_speed: float,
      surface_radius: float,
      gravity_mass: float = 5e5,
      G: float = 1.0,
      light_color: tuple[float, float, float] = (1.0, 0.96, 0.88),
      light_intensity: float = 1.0,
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
    self.light_color = np.asarray(light_color, dtype=np.float32)
    self.light_intensity = float(light_intensity)
