from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
for folder in PROJECT_ROOT.rglob("*"):
    if folder.is_dir() and str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
import numpy as np
from Star import Star
# 4th-Order Yoshida Symplectic Integrator Constants
_CBRT2 = 2.0 ** (1.0 / 3.0)
_W1 = 1.0 / (2.0 - _CBRT2)
_W0 = -_CBRT2 * _W1
YOSHIDA_C = (0.5 * _W1, 0.5 * (_W0 + _W1), 0.5 * (_W0 + _W1), 0.5 * _W1)
YOSHIDA_D = (_W1, _W0, _W1, 0.0)


def compute_perturbed_accel(
    positions: np.ndarray,
    velocities: np.ndarray,
    masses: np.ndarray,
    spin_axes: np.ndarray,
    radii: np.ndarray,
    j2_coeffs: np.ndarray,
    is_compact: np.ndarray,
    G: float = 1.0,
    c_sim: float = 650.0,
    softening: float = 1.5,
) -> np.ndarray:
    """Computes N-body gravity + J2 oblateness + 1PN general relativity corrections."""
    n = len(positions)
    accel = np.zeros((n, 3), dtype=np.float64)
    soft_sq = softening * softening
    c2 = c_sim * c_sim

    for i in range(n):
        for j in range(n):
            if i == j or masses[j] <= 0.0:
                continue
            r_vec = positions[j] - positions[i]
            r2 = float(np.dot(r_vec, r_vec)) + soft_sq
            r = np.sqrt(r2)
            inv_r3 = 1.0 / (r2 * r)
            gm = G * masses[j]

            # 1. Newtonian monopole gravity
            a_ij = (gm * inv_r3) * r_vec

            # 2. J2 Quadrupole Oblateness (equatorial bulge perturbation on fast-spinning gas giants)
            j2 = j2_coeffs[j]
            if j2 > 0.0:
                pole = spin_axes[j]
                z = float(np.dot(-r_vec, pole))
                sin2_lat = (z * z) / r2
                factor = 1.5 * j2 * (radii[j] ** 2) / r2
                a_j2 = gm * inv_r3 * factor * (
                    (5.0 * sin2_lat - 1.0) * r_vec + 2.0 * z * pole
                )
                a_ij += a_j2

            # 3. 1PN Relativistic Correction (perihelion precession near pulsars/magnetars)
            if is_compact[j]:
                v_rel = velocities[i] - velocities[j]
                v2 = float(np.dot(v_rel, v_rel))
                rdotv = float(np.dot(-r_vec, v_rel))
                a_1pn = (gm / (c2 * r2 * r)) * (
                    (4.0 * gm / r - v2) * r_vec - 4.0 * rdotv * v_rel
                )
                a_ij += a_1pn

            accel[i] += a_ij
    return accel


def step_yoshida_nbody_system(
    bodies: list,
    dt: float,
    G: float = 1.0,
    softening: float = 1.5,
):
    """Advances massive celestial bodies using 4th-order Yoshida symplectic integration + spin."""
    n = len(bodies)
    if n == 0 or dt <= 0.0:
        return

    pos = np.array([b.position for b in bodies], dtype=np.float64)
    vel = np.array([b.velocity for b in bodies], dtype=np.float64)
    masses = np.array([0.0 if b.is_static else b.gravity_mass for b in bodies], dtype=np.float64)
    radii = np.array([b.surface_radius for b in bodies], dtype=np.float64)
    spin_axes = np.array([b.rot_mat[:, 1] for b in bodies], dtype=np.float64)

    j2_coeffs = np.array(
        [
            0.028 if (not isinstance(b, Star) and b.surface_radius >= 26.0) else 0.0
            for b in bodies
        ],
        dtype=np.float64,
    )
    is_compact = np.array(
        [isinstance(b, Star) and b.surface_radius <= 10.0 for b in bodies],
        dtype=bool,
    )

    for step_idx in range(4):
        pos += YOSHIDA_C[step_idx] * vel * dt
        d_coeff = YOSHIDA_D[step_idx]
        if d_coeff != 0.0:
            acc = compute_perturbed_accel(
                pos, vel, masses, spin_axes, radii, j2_coeffs, is_compact, G=G, softening=softening
            )
            vel += d_coeff * acc * dt

    for i, b in enumerate(bodies):
        b.step_spin(dt)
        b.position = pos[i]
        b.velocity = vel[i]


def compute_aero_and_thermal(
    ship_pos: np.ndarray,
    ship_vel: np.ndarray,
    ship_fwd: np.ndarray,
    ship_up: np.ndarray,
    ship_mass: float,
    planets: list,
    stars: list,
) -> tuple[np.ndarray, float]:
    """Computes Angle-of-Attack lift/drag forces and Sutton-Graves convective + stellar heat flux."""
    total_force = np.zeros(3, dtype=np.float64)
    net_heat_rate = 0.0

    for p in planets:
        if getattr(p, "atmosphere_height", 0.0) <= 0.0:
            continue
        _, rho, rel_speed = p.sample_atmosphere(ship_pos, ship_vel)
        if rho <= 0.0 or rel_speed <= 1e-4:
            continue

        air_vel = p.surface_velocity_at(ship_pos)
        v_rel = ship_vel - air_vel
        v_hat = v_rel / rel_speed

        cos_aoa = float(np.clip(np.dot(ship_fwd, v_hat), -1.0, 1.0))
        aoa = float(np.arccos(cos_aoa))

        cd = 0.25 + 1.45 * (np.sin(aoa) ** 2)
        q_dyn = 0.5 * rho * (rel_speed ** 2)
        drag_force = -v_hat * (q_dyn * cd * 1.8)

        lift_dir = ship_up - v_hat * float(np.dot(ship_up, v_hat))
        l_norm = float(np.linalg.norm(lift_dir))
        if l_norm > 1e-5:
            lift_dir /= l_norm
            cl = np.sin(2.0 * aoa) * 0.85
            lift_force = lift_dir * (q_dyn * cl * 1.8)
        else:
            lift_force = np.zeros(3, dtype=np.float64)

        total_force += drag_force + lift_force
        net_heat_rate += 18.0 * np.sqrt(rho) * ((rel_speed * 0.05) ** 3)

    for s in stars:
        r_vec = ship_pos - s.position
        r2 = max(float(np.dot(r_vec, r_vec)), 1.0)
        r = np.sqrt(r2)
        lum = float(getattr(s, "light_intensity", 1.0)) * (float(s.surface_radius) ** 2)
        total_force += (r_vec / r) * (0.015 * lum / r2)
        net_heat_rate += (0.08 * lum) / r2

    return total_force / max(ship_mass, 1.0), net_heat_rate
