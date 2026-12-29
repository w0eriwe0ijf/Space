from Asteroid import Asteroid
from CelestialBody import CelestialBody
import numpy as np

TWO_PI = 2*np.pi
class AsteroidBelt:

  def __init__(
      self,
      central_body: CelestialBody,
      inner_radius: float,
      outer_radius: float,
      count: int,
      mesh_variants: list[tuple[np.ndarray, np.ndarray, object, int]],
      G: float = 1.0,
      inclination_spread: float = 0.06,
      eccentricity_spread: float = 0.08,
      min_scale: float = 0.3,
      max_scale: float = 1.4,
      seed: int = 101,
  ):
    self.asteroids: list[Asteroid] = []
    rng = np.random.default_rng(seed)

    for _ in range(count):
      vertices, faces, convex, mesh_id = mesh_variants[
          int(rng.integers(0, len(mesh_variants)))
      ]

      r = np.sqrt(rng.uniform(inner_radius**2, outer_radius**2))
      theta = rng.uniform(0.0, TWO_PI)
      inc = rng.normal(0.0, inclination_spread)

      offset = np.array([
          np.cos(theta) * r * np.cos(inc),
          np.sin(inc) * r,
          np.sin(theta) * r * np.cos(inc),
      ], dtype=np.float64)
      world_pos = central_body.position + offset

      v_circ = np.sqrt((G * central_body.gravity_mass) / max(r, 1e-4))
      v_speed = v_circ * (1.0 + rng.uniform(-eccentricity_spread, eccentricity_spread))

      tangent = np.array([-np.sin(theta), 0.0, np.cos(theta)], dtype=np.float64)
      radial = np.array([np.cos(theta), 0.0, np.sin(theta)], dtype=np.float64)
      radial_kick = rng.uniform(-eccentricity_spread, eccentricity_spread) * v_circ

      world_vel = central_body.velocity + tangent * v_speed + radial * radial_kick
      s = float(rng.uniform(min_scale, max_scale))

      self.asteroids.append(
          Asteroid(
              vertices=vertices,
              faces=faces,
              convex=convex,
              mesh_id=mesh_id,
              position=world_pos,
              velocity=world_vel,
              surface_radius=0.5 * s,
              angular_vel=rng.uniform(-1.2, 1.2, size=3),
              G=G,
              scale=(s, s, s),
          )
      )
