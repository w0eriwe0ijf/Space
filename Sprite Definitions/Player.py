import numpy as np
import pygame as pg
from NPC_Sprite import NPC_Sprite
from Planet import Planet

class Player(NPC_Sprite):
  """Player-controlled 3D spacecraft with crisp WASD/QE attitude and a virtual mouse-joystick."""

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
      turn_accel: float = 3.2,
      max_turn_rate: float = 2.4,
      turn_damping: float = 4.5,
      mouse_sensitivity: float = 0.0035,
      mouse_aim_enabled: bool = True,
      brake_decel: float = 18.0,
      forward_axis: tuple[float, float, float] = (0.0, 0.0, -1.0),
      atmo_heat_mult_func=None,
      max_heat: float = 1000.0,
      fuel_cap: float = 200.0,
      cooling_rate: float = 15.0,
      scale=(1.0, 1.0, 1.0),
      position=(0.0, 0.0, 0.0),
      mass: float | None = None,
  ):
    super().__init__(
        passive_fuel_cooldown_time=passive_fuel_cooldown_time,
        passive_fuel_func=passive_fuel_func,
        overheat_cooldown_time=overheat_cooldown_time,
        bounding_box=bounding_box,
        hp=hp,
        acceleration_func=acceleration_func,
        heat_change_func=heat_change_func,
        fuel_change_func=fuel_change_func,
        vertices=vertices,
        faces=faces,
        convex=convex,
        mesh_id=mesh_id,
        atmo_heat_mult_func=atmo_heat_mult_func,
        max_heat=max_heat,
        fuel_cap=fuel_cap,
        cooling_rate=cooling_rate,
        scale=scale,
        position=position,
        mass=mass,
    )
    self.turn_accel = float(turn_accel)
    self.max_turn_rate = float(max_turn_rate)
    self.turn_damping = float(turn_damping)
    self.mouse_sensitivity = float(mouse_sensitivity)
    self.mouse_aim_enabled = bool(mouse_aim_enabled)
    self.brake_decel = float(brake_decel)

    # Virtual mouse-joystick state: normalized (x, y) inside unit circle
    self.mouse_stick = np.zeros(2, dtype=np.float64)
    self.stick_deadzone = 0.08
    self.invert_y = False

    fwd = np.asarray(forward_axis, dtype=np.float64)
    self.local_forward = fwd / max(float(np.linalg.norm(fwd)), 1e-8)

  def get_world_forward(self) -> np.ndarray:
    """Returns the unit vector the ship's nose is pointing in world space."""
    return self.rot_mat @ self.local_forward

  def recenter_stick(self):
    """Snaps the virtual mouse-joystick back to center."""
    self.mouse_stick[:] = 0.0

  def set_mouse_capture(self, enabled: bool):
    """Locks/hides the OS cursor for flight mouse-aim or unlocks it for UI."""
    self.mouse_aim_enabled = bool(enabled)
    self.recenter_stick()
    pg.event.set_grab(self.mouse_aim_enabled)
    if hasattr(pg.event, "set_keyboard_grab"):
      pg.event.set_keyboard_grab(False)
    pg.mouse.set_visible(not self.mouse_aim_enabled)
    pg.mouse.get_rel()

  def handle_input(
      self,
      keys,
      dt: float,
      mouse_rel: tuple[float, float] | None = None,
  ) -> tuple[bool, bool]:
    """Reads WASD (pitch/yaw), Q/E (roll), virtual mouse-joystick, and Up/Down arrows (thrust/brake)."""
    if dt <= 0.0:
      return False, False

    pitch_input = float(keys[pg.K_w]) - float(keys[pg.K_s])
    yaw_input = float(keys[pg.K_a]) - float(keys[pg.K_d])
    roll_input = float(keys[pg.K_q]) - float(keys[pg.K_e])

    if self.landed_on is None:
      # 1) Update virtual mouse-joystick position
      if self.mouse_aim_enabled:
        dx, dy = mouse_rel if mouse_rel is not None else pg.mouse.get_rel()
        if abs(dx) <= 1.0:
          dx = 0.0
        if abs(dy) <= 1.0:
          dy = 0.0

        if dx != 0.0 or dy != 0.0:
          dx = float(np.clip(dx, -70.0, 70.0))
          dy = float(np.clip(dy, -70.0, 70.0))
          y_sign = -1.0 if self.invert_y else 1.0
          self.mouse_stick[0] += dx * self.mouse_sensitivity * 1.45
          self.mouse_stick[1] += dy * self.mouse_sensitivity * 1.45 * y_sign

          mag = float(np.linalg.norm(self.mouse_stick))
          if mag > 1.0:
            self.mouse_stick /= mag

      # Gently recenter stick when using keyboard attitude controls
      if pitch_input != 0.0 or yaw_input != 0.0:
        self.mouse_stick *= float(np.exp(-8.0 * dt))

      # Compute stick steering command with deadzone + quadratic precision curve
      stick_yaw = 0.0
      stick_pitch = 0.0
      stick_mag = float(np.linalg.norm(self.mouse_stick))
      if self.mouse_aim_enabled and stick_mag > self.stick_deadzone:
        effective = (stick_mag - self.stick_deadzone) / (1.0 - self.stick_deadzone)
        curved = effective * (0.45 + 0.55 * effective)
        dir_xy = self.mouse_stick / stick_mag
        stick_yaw = -dir_xy[0] * curved * self.max_turn_rate
        stick_pitch = -dir_xy[1] * curved * self.max_turn_rate

      # 2) Compute target local angular velocity
      target_pitch = (
          pitch_input * self.max_turn_rate if pitch_input != 0.0 else stick_pitch
      )
      target_yaw = (
          yaw_input * self.max_turn_rate if yaw_input != 0.0 else stick_yaw
      )
      target_roll = roll_input * self.max_turn_rate

      local_ang_vel = self.rot_mat.T @ self.angular_vel
      resp = 1.0 - float(np.exp(-14.0 * dt))
      local_ang_vel[0] += (target_pitch - local_ang_vel[0]) * resp
      local_ang_vel[1] += (target_yaw - local_ang_vel[1]) * resp
      local_ang_vel[2] += (target_roll - local_ang_vel[2]) * resp

      local_ang_vel = np.clip(
          local_ang_vel, -self.max_turn_rate, self.max_turn_rate
      )
      self.angular_vel = self.rot_mat @ local_ang_vel
    else:
      self.recenter_stick()
      if self.mouse_aim_enabled and mouse_rel is None:
        pg.mouse.get_rel()

    thrusting = bool(keys[pg.K_UP])
    braking = bool(keys[pg.K_DOWN])
    return thrusting, braking

  def apply_thruster_forces(
      self,
      thrusting: bool,
      braking: bool,
      dt: float,
      planets: list[Planet] | None = None,
  ):
    """Applies forward thrust along the ship's nose or retro-braking against relative velocity."""
    if self.landed_on is not None or self.overheat_cooldown_timer > 0.0 or dt <= 0.0:
      return

    forward = self.get_world_forward()
    self.speed = float(np.linalg.norm(self.velocity))

    if thrusting and self.fuel > 0.0:
      accel_mag = float(self.acceleration_fn(self.speed))
      self.velocity += forward * (accel_mag * dt)

    if braking and self.fuel > 0.0:
      ref_vel = np.zeros(3, dtype=np.float64)
      if planets:
        nearest = min(
            planets, key=lambda p: float(np.linalg.norm(p.position - self.position))
        )
        if np.linalg.norm(nearest.position - self.position) < nearest.surface_radius * 4.0:
          ref_vel = nearest.surface_velocity_at(self.position)

      rel_vel = self.velocity - ref_vel
      rel_speed = float(np.linalg.norm(rel_vel))

      if rel_speed > 1e-4:
        brake_step = min(rel_speed, self.brake_decel * dt)
        self.velocity -= (rel_vel / rel_speed) * brake_step
        self.fuel = max(0.0, self.fuel - float(self.fuel_change_fn(self.fuel)) * 0.5 * dt)
        self.passive_fuel_cooldown_timer = 0.0

  def step(
      self,
      dt: float,
      keys=None,
      mouse_rel: tuple[float, float] | None = None,
      planets: list[Planet] | None = None,
      asteroids: list | None = None,
      gravity_bodies: list | None = None,
      G: float = 1.0,
      softening: float = 1.5,
      ship_radius: float = 1.0,
      max_landing_speed: float = 8.0,
  ):
    if keys is None:
      keys = pg.key.get_pressed()

    thrusting, braking = self.handle_input(keys, dt, mouse_rel=mouse_rel)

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
          takeoff_thrust=thrusting,
          G=G,
      )

    self.apply_thruster_forces(
        thrusting=thrusting,
        braking=braking,
        dt=dt,
        planets=planets,
    )

    if asteroids:
      self.apply_asteroid_collisions(
          asteroids=asteroids,
          ship_radius=ship_radius,
      )

    self.vital_step(thrusting, dt)
    self.mesh_step(dt)
