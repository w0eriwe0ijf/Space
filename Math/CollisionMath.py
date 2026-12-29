import numpy as np


class CollisionMath:
  """Rigid-body 3D collision impulse solver with rotational inertia and Coulomb friction."""

  @staticmethod
  def _parse_mesh(convex_mesh):
    if isinstance(convex_mesh, dict):
      verts = np.asarray(convex_mesh["vertices"], dtype=np.float64)
      center = np.asarray(
          convex_mesh.get("center", np.zeros(3)), dtype=np.float64
      )
    elif isinstance(convex_mesh, (tuple, list)):
      verts = np.asarray(convex_mesh[0], dtype=np.float64)
      center = (
          np.asarray(convex_mesh[1], dtype=np.float64)
          if len(convex_mesh) > 1
          else verts.mean(axis=0)
      )
    else:
      verts = np.asarray(
          getattr(convex_mesh, "vertices", convex_mesh), dtype=np.float64
      )
      center = np.asarray(
          getattr(convex_mesh, "center", np.zeros(3)), dtype=np.float64
      )
    return verts.reshape(-1, 3), center.reshape(3)

  @staticmethod
  def _compute_inv_inertia_world(
      local_verts: np.ndarray,
      mass: float,
      rot_mat: np.ndarray | None = None,
  ) -> np.ndarray:
    if np.isinf(mass) or mass <= 0.0 or len(local_verts) == 0:
      return np.zeros((3, 3), dtype=np.float64)

    # Approximate solid inertia tensor from hull vertices relative to body origin
    r = local_verts - local_verts.mean(axis=0)
    r_sq = np.einsum("ij,ij->i", r, r)
    cov = np.einsum("ni,nj->ij", r, r)
    i_local = (mass / max(len(r), 1)) * (
        np.eye(3, dtype=np.float64) * np.sum(r_sq) - cov
    )

    # Regularize degenerate/planar meshes so inversion never fails
    diag_mean = max(float(np.trace(i_local)) / 3.0, 1e-6)
    i_local += np.eye(3, dtype=np.float64) * (diag_mean * 1e-3)

    inv_i_local = np.linalg.inv(i_local)
    if rot_mat is None:
      return inv_i_local

    R = np.asarray(rot_mat, dtype=np.float64)
    return R @ inv_i_local @ R.T

  @classmethod
  def resolve_impulse(
      cls,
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
  ) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    mesh_a, ang_a, lin_a = body_a
    mesh_b, ang_b, lin_b = body_b

    ang_a = np.asarray(ang_a, dtype=np.float64).copy()
    lin_a = np.asarray(lin_a, dtype=np.float64).copy()
    ang_b = np.asarray(ang_b, dtype=np.float64).copy()
    lin_b = np.asarray(lin_b, dtype=np.float64).copy()

    verts_a, center_a = cls._parse_mesh(mesh_a)
    verts_b, center_b = cls._parse_mesh(mesh_b)

    inv_mass_a = 0.0 if np.isinf(mass_a) or mass_a <= 0.0 else 1.0 / mass_a
    inv_mass_b = 0.0 if np.isinf(mass_b) or mass_b <= 0.0 else 1.0 / mass_b
    inv_mass_sum = inv_mass_a + inv_mass_b

    if inv_mass_sum <= 0.0:
      return (ang_a, lin_a), (ang_b, lin_b)

    inv_i_a = cls._compute_inv_inertia_world(verts_a, mass_a, rot_a)
    inv_i_b = cls._compute_inv_inertia_world(verts_b, mass_b, rot_b)

    n = np.asarray(normal, dtype=np.float64)
    n_norm = float(np.linalg.norm(n))
    if n_norm < 1e-12:
      return (ang_a, lin_a), (ang_b, lin_b)
    n /= n_norm

    pts = np.asarray(contact_points, dtype=np.float64).reshape(-1, 3)
    num_pts = len(pts)
    if num_pts == 0:
      return (ang_a, lin_a), (ang_b, lin_b)

    # Distribute manifold impulse across contact points
    weight = 1.0 / num_pts

    for pt in pts:
      ra = pt - center_a
      rb = pt - center_b

      vel_a = lin_a + np.cross(ang_a, ra)
      vel_b = lin_b + np.cross(ang_b, rb)
      rel_vel = vel_b - vel_a

      vn = float(np.dot(rel_vel, n))
      if vn >= 0.0:
        continue

      # 1. Normal restitution impulse
      ra_cross_n = np.cross(ra, n)
      rb_cross_n = np.cross(rb, n)
      ang_denom_n = float(
          np.dot(n, np.cross(inv_i_a @ ra_cross_n, ra))
          + np.dot(n, np.cross(inv_i_b @ rb_cross_n, rb))
      )
      denom_n = inv_mass_sum + ang_denom_n
      if denom_n <= 1e-12:
        continue

      jn = (-(1.0 + restitution) * vn / denom_n) * weight
      jn = max(jn, 0.0)
      impulse_n = jn * n

      lin_a -= impulse_n * inv_mass_a
      ang_a -= inv_i_a @ np.cross(ra, impulse_n)
      lin_b += impulse_n * inv_mass_b
      ang_b += inv_i_b @ np.cross(rb, impulse_n)

      # 2. Tangent Coulomb friction impulse (re-evaluated with updated velocities)
      vel_a = lin_a + np.cross(ang_a, ra)
      vel_b = lin_b + np.cross(ang_b, rb)
      rel_vel = vel_b - vel_a

      tangent = rel_vel - np.dot(rel_vel, n) * n
      t_norm = float(np.linalg.norm(tangent))
      if t_norm > 1e-10:
        t = tangent / t_norm
        ra_cross_t = np.cross(ra, t)
        rb_cross_t = np.cross(rb, t)
        ang_denom_t = float(
            np.dot(t, np.cross(inv_i_a @ ra_cross_t, ra))
            + np.dot(t, np.cross(inv_i_b @ rb_cross_t, rb))
        )
        denom_t = inv_mass_sum + ang_denom_t
        if denom_t > 1e-12:
          jt_raw = (-float(np.dot(rel_vel, t)) / denom_t) * weight
          if abs(jt_raw) <= jn * static_friction:
            jt = jt_raw
          else:
            jt = -jn * dynamic_friction * np.sign(float(np.dot(rel_vel, t)))

          impulse_t = jt * t
          lin_a -= impulse_t * inv_mass_a
          ang_a -= inv_i_a @ np.cross(ra, impulse_t)
          lin_b += impulse_t * inv_mass_b
          ang_b += inv_i_b @ np.cross(rb, impulse_t)

    return (ang_a, lin_a), (ang_b, lin_b)
