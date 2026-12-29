import numpy as np
from CelestialBody import CelestialBody
from Physics import Physics, TWO_PI
from Planet import Planet


class Asteroid(CelestialBody):
  """Small N-body rock that tumbles in 3D and burns up or impacts planets."""

  def __init__(
      self,
      vertices: np.ndarray,
      faces: np.ndarray,
      convex,
      mesh_id: int,
      position: tuple[float, float, float] | np.ndarray,
      velocity: tuple[float, float, float] | np.ndarray,
      surface_radius: float = 0.5,
      angular_vel: tuple[float, float, float] = (0.1, 0.3, 0.0),
      gravity_mass: float = 0.0,
      G: float = 1.0,
      bounding_box=None,
      scale=(1.0, 1.0, 1.0),
      mass: float | None = None,
  ):
    super().__init__(
        vertices=vertices,
        faces=faces,
        convex=convex,
        mesh_id=mesh_id,
        spin_speed=0.0,
        surface_radius=surface_radius,
        gravity_mass=gravity_mass,
        G=G,
        velocity=velocity,
        position=position,
        bounding_box=bounding_box,
        scale=scale,
        mass=mass,
    )
    self.angular_vel = np.asarray(angular_vel, dtype=np.float64).copy()
    self.quat = Physics.identity_quat()
    self.destroyed = False

  def step_spin(self, dt: float):
    # Full 3D tumble instead of single-axis planetary spin
    _, self.quat, self.rot_mat = Physics.integrate_3dof(
        self.position,
        np.zeros(3, dtype=np.float64),
        self.quat,
        self.angular_vel,
        dt,
    )



