import numpy as np
import sympy as sp
from Physics import Physics
from Planet import Planet
from Sprite import Sprite


class NPC_Sprite(Sprite):

  def __init__(
      self,
      passive_fuel_cooldown_time: float,
      passive_fuel_func,
      overheat_cooldown_time: float,
      bounding_box,
      hp: float,
      acceleration_func,
      heat_change_func,
      fuel_change_func,
      vertices: np.ndarray,
      faces: np.ndarray,
      convex,
      mesh_id: int,
      atmo_heat_mult_func=None,
      max_heat: float = 1000.0,
      fuel_cap: float = 200.0,
      cooling_rate: float = 15.0,
      scale=(1.0, 1.0, 1.0),
      position=(0.0, 0.0, 0.0),
      mass: float | None = None,
  ):
    super().__init__(
        vertices=vertices,
        faces=faces,
        convex=convex,
        mesh_id=mesh_id,
        bounding_box=bounding_box,
        scale=scale,
        position=position,
        mass=mass,
    )

    self.velocity = np.zeros(3, dtype=np.float64)
    self.angular_vel = np.zeros(3, dtype=np.float64)
    self.quat = Physics.identity_quat()

    self.hp = float(hp)
    self.max_hp = float(hp)
    self.fuel_cap = float(fuel_cap)
    self.max_heat = float(max_heat)
    self.cooling_rate = float(cooling_rate)
    self.speed = 0.0
    self.fuel = float(fuel_cap)
    self.heat = 0.0

    self.overheat_cooldown_time = float(overheat_cooldown_time)
    self.passive_fuel_cooldown_time = float(passive_fuel_cooldown_time)
    self.overheat_cooldown_timer = 0.0
    self.passive_fuel_cooldown_timer = 0.0

    self.acceleration_fn = self._compile_sympy_1d(acceleration_func)
    self.heat_change_fn = self._compile_sympy_1d(heat_change_func)
    self.fuel_change_fn = self._compile_sympy_1d(fuel_change_func)
    self.passive_fuel_fn = self._compile_sympy_1d(passive_fuel_func)

    if atmo_heat_mult_func is None:
      v_sym, rho_sym = sp.symbols("v rho")
      atmo_heat_mult_func = 1 + 40 * rho_sym * (v_sym**3)
    self.atmo_heat_mult_fn = self._compile_sympy_2d(atmo_heat_mult_func)
    self.current_atmo_heat_mult = 1.0

    self.landed_on: Planet | None = None
    self.landed_local_pos = np.zeros(3, dtype=np.float64)
    self.landed_local_quat = Physics.identity_quat()

  @staticmethod
  def _compile_sympy_1d(expr):
    if callable(expr):
      return expr
    if isinstance(expr, (int, float, np.number)):
      val = float(expr)
      return lambda _: val
    if not isinstance(expr, sp.Basic):
      return expr
    syms = list(expr.free_symbols)
    if not syms:
      val = float(expr)
      return lambda _: val
    return sp.lambdify(syms[0], expr, "numpy")

  @staticmethod
  def _compile_sympy_2d(expr):
    if callable(expr):
      return expr
    if isinstance(expr, (int, float, np.number)):
      val = float(expr)
      return lambda _v, _rho: val
    if not isinstance(expr, sp.Basic):
      return expr
    v_sym, rho_sym = sp.symbols("v rho")
    return sp.lambdify((v_sym, rho_sym), expr, "numpy")

  @staticmethod
  def spawn_in_orbit(
      ship: "NPC_Sprite",
      parent: Planet,
      altitude: float,
      angle_rad: float = 0.0,
      inclination_rad: float = 0.0,
      G: float = 1.0,
  ):
    """Places a ship at a given altitude above a planet with circular orbital velocity."""
    r = parent.surface_radius + altitude
    cx, cz = np.cos(angle_rad) * r, np.sin(angle_rad) * r
    tx, tz = -np.sin(angle_rad), np.cos(angle_rad)

    ci, si = np.cos(inclination_rad), np.sin(inclination_rad)
    offset = np.array([cx * ci, cx * si, cz], dtype=np.float64)
    tangent = np.array([tx * ci, tx * si, tz], dtype=np.float64)

    v_orb = np.sqrt((G * parent.gravity_mass) / max(r, 1e-4))
    ship.position = parent.position + offset
    ship.velocity = parent.velocity + tangent * v_orb
    ship.landed_on = None

  def compute_gravity_accel(
      self,
      bodies: list,
      G: float = 1.0,
      softening: float = 1.5,
  ) -> np.ndarray:
    """Computes total gravitational acceleration from all massive stars, planets, and moons."""
    accel = np.zeros(3, dtype=np.float64)
    soft_sq = softening * softening

    for body in bodies:
      if body is self or getattr(body, "gravity_mass", 0.0) <= 0.0:
        continue
      diff = body.position - self.position
      dist_sq = float(np.dot(diff, diff)) + soft_sq
      inv_dist = 1.0 / np.sqrt(dist_sq)
      inv_dist3 = inv_dist * inv_dist * inv_dist
      accel += (G * body.gravity_mass * inv_dist3) * diff

    return accel

  def apply_celestial_gravity(
      self,
      bodies: list,
      dt: float,
      G: float = 1.0,
      softening: float = 1.5,
  ):
    """Pulls the ship toward all massive celestial bodies unless currently landed."""
    if self.landed_on is not None or not bodies or dt <= 0.0:
      return

    accel = self.compute_gravity_accel(bodies, G=G, softening=softening)
    self.velocity += accel * dt

  def apply_planet_environment(
      self,
      planets: list[Planet],
      dt: float,
      ship_radius: float = 1.0,
      max_landing_speed: float = 8.0,
      takeoff_thrust: bool = False,
      G: float = 1.0,
  ):
    if self.landed_on is not None:
      planet = self.landed_on
      if takeoff_thrust and self.overheat_cooldown_timer <= 0.0 and self.fuel > 0.0:
        rel_pos = self.position - planet.position
        dist = float(np.linalg.norm(rel_pos))
        up_normal = (
            rel_pos / dist
            if dist > 1e-8
            else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        )
        surface_g = (G * planet.gravity_mass) / max(planet.surface_radius**2, 1.0)
        launch_speed = max(2.5, surface_g * dt * 2.5 + 2.0)

        self.velocity = (
            planet.surface_velocity_at(self.position) + up_normal * launch_speed
        )
        self.position += up_normal * 0.05
        self.landed_on = None
      else:
        self.position, self.quat, self.rot_mat = Physics.world_from_relative(
            self.landed_local_pos,
            self.landed_local_quat,
            planet.position,
            planet.rot_mat,
        )
        self.velocity[:] = 0.0
        self.angular_vel[:] = 0.0
        self.current_atmo_heat_mult = 1.0
        return

    highest_mult = 1.0
    for planet in planets:
      altitude, density, rel_speed = planet.sample_atmosphere(
          self.position, self.velocity
      )

      if density > 0.0:
        mult = float(self.atmo_heat_mult_fn(rel_speed, density))
        if mult > highest_mult:
          highest_mult = mult

        if rel_speed > 1e-6:
          air_vel = planet.surface_velocity_at(self.position)
          drag = min(0.95, 0.15 * density * rel_speed * dt)
          self.velocity -= (self.velocity - air_vel) * drag

      if altitude <= ship_radius:
        rel_pos = self.position - planet.position
        dist = float(np.linalg.norm(rel_pos))
        up_normal = (
            rel_pos / dist
            if dist > 1e-8
            else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        )
        surface_vel = planet.surface_velocity_at(self.position)
        impact_speed = float(np.linalg.norm(self.velocity - surface_vel))
        ground_r = planet.get_surface_radius_at(self.position)

        self.position = planet.position + up_normal * (ground_r + ship_radius)

        if planet.landable and impact_speed <= max_landing_speed:
          self.landed_on = planet
          self.landed_local_pos, self.landed_local_quat = (
              Physics.relative_transform(
                  self.position, self.quat, planet.position, planet.rot_mat
              )
          )
          self.velocity[:] = 0.0
          self.angular_vel[:] = 0.0
          self.speed = 0.0
        else:
          self.hp = max(
              0.0, self.hp - max(0.0, impact_speed - max_landing_speed) * 15.0
          )
          vn = float(np.dot(self.velocity - surface_vel, up_normal))
          if vn < 0.0:
            self.velocity -= 1.4 * vn * up_normal

    self.current_atmo_heat_mult = highest_mult

  def apply_asteroid_collisions(
      self,
      asteroids: list,
      ship_radius: float = 1.0,
      safe_bump_speed: float = 4.0,
      damage_per_speed: float = 12.0,
      shatter_speed: float = 18.0,
      restitution: float = 0.45,
  ):
    """Handles ship-asteroid impacts: hull damage, elastic bounce, and high-speed shattering."""
    if not asteroids:
      return

    ship_mass = max(float(self.mass) if np.isfinite(self.mass) else 10.0, 1.0)

    for ast in asteroids:
      if getattr(ast, "destroyed", False):
        continue

      diff = self.position - ast.position
      dist = float(np.linalg.norm(diff))
      min_dist = ship_radius + ast.surface_radius

      if dist >= min_dist:
        continue

      normal = (
          diff / dist
          if dist > 1e-8
          else np.array([0.0, 1.0, 0.0], dtype=np.float64)
      )

      penetration = min_dist - dist
      ast_mass = max(
          float(ast.mass)
          if np.isfinite(ast.mass)
          else (ast.surface_radius**3) * 4.0,
          0.5,
      )
      total_mass = ship_mass + ast_mass

      self.position += normal * (penetration * (ast_mass / total_mass))
      ast.position -= normal * (penetration * (ship_mass / total_mass))

      rel_vel = self.velocity - ast.velocity
      vn = float(np.dot(rel_vel, normal))
      if vn >= 0.0:
        continue

      impact_speed = -vn

      if impact_speed > safe_bump_speed:
        size_factor = max(0.5, ast.surface_radius)
        self.hp = max(
            0.0,
            self.hp
            - (impact_speed - safe_bump_speed) * damage_per_speed * size_factor,
        )

      if impact_speed >= shatter_speed and ast.surface_radius <= ship_radius * 2.5:
        ast.destroyed = True
        self.velocity -= normal * (impact_speed * (ast_mass / total_mass) * 0.6)
        continue

      impulse_mag = (
          -(1.0 + restitution) * vn / ((1.0 / ship_mass) + (1.0 / ast_mass))
      )
      impulse = impulse_mag * normal
      self.velocity += impulse / ship_mass
      ast.velocity -= impulse / ast_mass

  def vital_step(self, movement: bool, dt: float):
    if self.overheat_cooldown_timer > 0.0:
      self.overheat_cooldown_timer = max(0.0, self.overheat_cooldown_timer - dt)
      movement = False

    base_heat_gain = float(self.heat_change_fn(self.heat))

    if movement and self.fuel > 0.0:
      self.passive_fuel_cooldown_timer = 0.0
      self.fuel = max(0.0, self.fuel - float(self.fuel_change_fn(self.fuel)) * dt)
      heat_delta = base_heat_gain * self.current_atmo_heat_mult * dt
      self.speed += float(self.acceleration_fn(self.speed)) * dt
    else:
      if self.passive_fuel_cooldown_timer < self.passive_fuel_cooldown_time:
        self.passive_fuel_cooldown_timer += dt
      else:
        self.fuel = min(
            self.fuel_cap, self.fuel + float(self.passive_fuel_fn(self.fuel)) * dt
        )

      if self.current_atmo_heat_mult > 1.0:
        heat_delta = base_heat_gain * (self.current_atmo_heat_mult - 1.0) * dt
      else:
        heat_delta = -self.cooling_rate * dt

    self.heat = max(0.0, self.heat + heat_delta)
    if self.heat >= self.max_heat:
      self.heat = self.max_heat
      self.overheat_cooldown_timer = self.overheat_cooldown_time

  def mesh_step(self, dt: float):
    if self.landed_on is not None:
      return
    self.position, self.quat, self.rot_mat = Physics.integrate_3dof(
        self.position, self.velocity, self.quat, self.angular_vel, dt
    )

  def step(
      self,
      dt: float,
      movement: bool = False,
      planets: list[Planet] | None = None,
      asteroids: list | None = None,
      gravity_bodies: list | None = None,
      G: float = 1.0,
      softening: float = 1.5,
      ship_radius: float = 1.0,
      max_landing_speed: float = 8.0,
  ):
    if gravity_bodies:
      self.apply_celestial_gravity(
          bodies=gravity_bodies,
          dt=dt,
          G=G,
          softening=softening,
      )
    if planets:
      self.apply_planet_environment(
          planets=planets,
          dt=dt,
          ship_radius=ship_radius,
          max_landing_speed=max_landing_speed,
          takeoff_thrust=movement,
          G=G,
      )
    if asteroids:
      self.apply_asteroid_collisions(
          asteroids=asteroids,
          ship_radius=ship_radius,
      )
    self.vital_step(movement, dt)
    self.mesh_step(dt)
