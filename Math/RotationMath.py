import numpy as np


class RotationMath:
  """Low-level 3-DOF quaternion and restricted-axis 3x3 matrix helpers."""

  @staticmethod
  def quat_identity() -> np.ndarray:
    return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

  @staticmethod
  def quat_conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)

  @staticmethod
  def quat_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    half = 0.5 * angle
    s = np.sin(half)
    return np.array(
        [axis[0] * s, axis[1] * s, axis[2] * s, np.cos(half)], dtype=np.float64
    )

  @staticmethod
  def quat_from_omega(omega: np.ndarray, dt: float) -> np.ndarray:
    speed = float(np.linalg.norm(omega))
    if speed * dt < 1e-12:
      return RotationMath.quat_identity()
    return RotationMath.quat_from_axis_angle(omega / speed, speed * dt)

  @staticmethod
  def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    q = np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )
    return q / np.linalg.norm(q)

  @staticmethod
  def quat_to_mat3(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )

  @staticmethod
  def mat3_to_quat(m: np.ndarray) -> np.ndarray:
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
      s = 0.5 / np.sqrt(trace + 1.0)
      w = 0.25 / s
      x = (m[2, 1] - m[1, 2]) * s
      y = (m[0, 2] - m[2, 0]) * s
      z = (m[1, 0] - m[0, 1]) * s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
      s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
      w = (m[2, 1] - m[1, 2]) / s
      x = 0.25 * s
      y = (m[0, 1] + m[1, 0]) / s
      z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
      s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
      w = (m[0, 2] - m[2, 0]) / s
      x = (m[0, 1] + m[1, 0]) / s
      y = 0.25 * s
      z = (m[1, 2] + m[2, 1]) / s
    else:
      s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
      w = (m[1, 0] - m[0, 1]) / s
      x = (m[0, 2] + m[2, 0]) / s
      y = (m[1, 2] + m[2, 1]) / s
      z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    return q / np.linalg.norm(q)

  @staticmethod
  def rot_y_mat3(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array(
        [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64
    )

  @staticmethod
  def rot_z_mat3(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
