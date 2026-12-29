import numpy as np
from CollisionMath import CollisionMath
from RotationMath import RotationMath

TWO_PI = 2.0 * np.pi


class Physics:

  rotation = RotationMath
  collision_math = CollisionMath
  G_CONST = 1.0

  @staticmethod
  def identity_quat() -> np.ndarray:
    return RotationMath.quat_identity()

  @staticmethod
  def integrate_3dof(
      position: np.ndarray,
      velocity: np.ndarray,
      quat: np.ndarray,
      angular_vel: np.ndarray,
      dt: float,
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    new_pos = position + velocity * dt
    dq = RotationMath.quat_from_omega(angular_vel, dt)
    new_quat = RotationMath.quat_mul(quat, dq)
    new_rot_mat = RotationMath.quat_to_mat3(new_quat)
    return new_pos, new_quat, new_rot_mat

  @staticmethod
  def integrate_restricted_axis(
      spin_angle: float,
      spin_speed: float,
      tilt_mat: np.ndarray,
      dt: float,
  ) -> tuple[float, np.ndarray]:
    new_angle = (spin_angle + spin_speed * dt) % TWO_PI
    rot_mat = tilt_mat @ RotationMath.rot_y_mat3(new_angle)
    return new_angle, rot_mat

  @staticmethod
  def build_tilt_matrix(axial_tilt_rad: float) -> np.ndarray:
    if axial_tilt_rad == 0.0:
      return np.eye(3, dtype=np.float64)
    return RotationMath.rot_z_mat3(axial_tilt_rad)

  @staticmethod
  def relative_transform(
      child_pos: np.ndarray,
      child_quat: np.ndarray,
      parent_pos: np.ndarray,
      parent_rot_mat: np.ndarray,
  ) -> tuple[np.ndarray, np.ndarray]:
    local_pos = (child_pos - parent_pos) @ parent_rot_mat
    parent_quat = RotationMath.mat3_to_quat(parent_rot_mat)
    local_quat = RotationMath.quat_mul(
        RotationMath.quat_conjugate(parent_quat), child_quat
    )
    return local_pos, local_quat

  @staticmethod
  def world_from_relative(
      local_pos: np.ndarray,
      local_quat: np.ndarray,
      parent_pos: np.ndarray,
      parent_rot_mat: np.ndarray,
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    world_pos = parent_pos + local_pos @ parent_rot_mat.T
    world_rot_mat = parent_rot_mat @ RotationMath.quat_to_mat3(local_quat)
    world_quat = RotationMath.mat3_to_quat(world_rot_mat)
    return world_pos, world_quat, world_rot_mat

  @staticmethod
  def compute_gravity_accel(
      target_pos: np.ndarray,
      attractors: list,
      g_const: float = G_CONST,
      min_dist_sq: float = 1.0,
  ) -> np.ndarray:
    if not attractors:
      return np.zeros(3, dtype=np.float64)

    att_pos = np.array([a.position for a in attractors], dtype=np.float64)
    att_gm = np.array(
        [getattr(a, "gravity_mass", 0.0) for a in attractors], dtype=np.float64
    )

    diff = att_pos - target_pos[None, :]
    dist_sq = np.einsum("mi,mi->m", diff, diff)
    safe_dist_sq = np.maximum(dist_sq, min_dist_sq)
    inv_dist = 1.0 / np.sqrt(safe_dist_sq)

    accel_factors = (g_const * att_gm) * (inv_dist / safe_dist_sq)
    return np.sum(diff * accel_factors[:, None], axis=0)

  @staticmethod
  def apply_gravity_batch(
      ships: list,
      attractors: list,
      dt: float,
      g_const: float = G_CONST,
      min_dist_sq: float = 1.0,
  ) -> None:
    active_ships = [s for s in ships if getattr(s, "landed_on", None) is None]
    if not active_ships or not attractors:
      return

    ship_pos = np.array([s.position for s in active_ships], dtype=np.float64)
    att_pos = np.array([a.position for a in attractors], dtype=np.float64)
    att_gm = np.array(
        [getattr(a, "gravity_mass", 0.0) for a in attractors], dtype=np.float64
    )

    diff = att_pos[None, :, :] - ship_pos[:, None, :]
    dist_sq = np.einsum("nmi,nmi->nm", diff, diff)
    safe_dist_sq = np.maximum(dist_sq, min_dist_sq)
    inv_dist = 1.0 / np.sqrt(safe_dist_sq)

    accel_factors = (g_const * att_gm[None, :]) * (inv_dist / safe_dist_sq)
    net_accels = np.sum(diff * accel_factors[:, :, None], axis=1)

    for ship, accel in zip(active_ships, net_accels):
      ship.velocity += accel * dt

  @staticmethod
  def collision(
      body_a,
      body_b,
      contact_points,
      normal,
      mass_a: float = 1.0,
      mass_b: float = 1.0,
      restitution: float = 0.7,
      static_friction: float = 0.5,
      dynamic_friction: float = 0.3,
      rot_a: np.ndarray | None = None,
      rot_b: np.ndarray | None = None,
  ):
    return CollisionMath.resolve_impulse(
        body_a=body_a,
        body_b=body_b,
        contact_points=contact_points,
        normal=normal,
        mass_a=mass_a,
        mass_b=mass_b,
        restitution=restitution,
        static_friction=static_friction,
        dynamic_friction=dynamic_friction,
        rot_a=rot_a,
        rot_b=rot_b,
    )

  @staticmethod
  def resolve_sprite_collision(
      sprite_a,
      sprite_b,
      contact_points,
      normal,
      depth: float = 0.0,
      restitution: float = 0.7,
      static_friction: float = 0.5,
      dynamic_friction: float = 0.3,
  ) -> None:
    ang_a = getattr(sprite_a, "angular_vel", np.zeros(3, dtype=np.float64))
    lin_a = getattr(sprite_a, "velocity", np.zeros(3, dtype=np.float64))
    ang_b = getattr(sprite_b, "angular_vel", np.zeros(3, dtype=np.float64))
    lin_b = getattr(sprite_b, "velocity", np.zeros(3, dtype=np.float64))

    mesh_a = {"vertices": sprite_a.vertices, "center": sprite_a.position}
    mesh_b = {"vertices": sprite_b.vertices, "center": sprite_b.position}

    (new_ang_a, new_lin_a), (new_ang_b, new_lin_b) = (
        CollisionMath.resolve_impulse(
            body_a=(mesh_a, ang_a, lin_a),
            body_b=(mesh_b, ang_b, lin_b),
            contact_points=contact_points,
            normal=normal,
            mass_a=sprite_a.mass,
            mass_b=sprite_b.mass,
            restitution=restitution,
            static_friction=static_friction,
            dynamic_friction=dynamic_friction,
            rot_a=sprite_a.rot_mat,
            rot_b=sprite_b.rot_mat,
        )
    )

    inv_a = 0.0 if np.isinf(sprite_a.mass) else 1.0 / sprite_a.mass
    inv_b = 0.0 if np.isinf(sprite_b.mass) else 1.0 / sprite_b.mass
    inv_sum = inv_a + inv_b

    if inv_sum > 0.0 and depth > 0.0:
      n = np.asarray(normal, dtype=np.float64)
      n /= np.linalg.norm(n) + 1e-12
      sprite_a.position -= n * (depth * (inv_a / inv_sum))
      sprite_b.position += n * (depth * (inv_b / inv_sum))

    if hasattr(sprite_a, "velocity") and inv_a > 0.0:
      sprite_a.velocity = new_lin_a
    if hasattr(sprite_a, "angular_vel") and inv_a > 0.0:
      sprite_a.angular_vel = new_ang_a

    if hasattr(sprite_b, "velocity") and inv_b > 0.0:
      sprite_b.velocity = new_lin_b
    if hasattr(sprite_b, "angular_vel") and inv_b > 0.0:
      sprite_b.angular_vel = new_ang_b
