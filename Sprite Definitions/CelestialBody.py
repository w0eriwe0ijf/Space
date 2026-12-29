import numpy as np
from Physics import Physics, TWO_PI
from Sprite import Sprite


class CelestialBody(Sprite):
  """Free-flying N-body celestial body pulled by all other gravitating bodies."""

  def __init__(
      self,
      vertices: np.ndarray,
      faces: np.ndarray,
      convex,
      mesh_id: int,
      spin_speed: float,
      surface_radius: float,
      gravity_mass: float = 1e4,
      G: float = 1.0,
      axial_tilt_rad: float = 0.0,
      orbit_parent: "CelestialBody | None" = None,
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
        bounding_box=bounding_box,
        scale=scale,
        position=position,
        mass=mass,
    )
    self.surface_radius = float(surface_radius)
    self.gravity_mass = float(gravity_mass)
    self.G = float(G)
    self.is_static = bool(is_static)

    self.tilt_mat = Physics.build_tilt_matrix(axial_tilt_rad)
    self.world_spin_axis = self.tilt_mat @ np.array(
        [0.0, 1.0, 0.0], dtype=np.float64
    )

    self.spin_angle = float(initial_spin_angle)
    self.spin_speed = float(spin_speed)
    self.spin_angle, self.rot_mat = Physics.integrate_restricted_axis(
        self.spin_angle, self.spin_speed, self.tilt_mat, 0.0
    )

    self.velocity = (
        np.asarray(velocity, dtype=np.float64).copy()
        if velocity is not None
        else np.zeros(3, dtype=np.float64)
    )
    self.accel = np.zeros(3, dtype=np.float64)

    if orbit_parent is not None and orbit_radius > 0.0:
      r = float(orbit_radius)
      ang = float(initial_orbit_angle)
      inc = float(orbit_inclination_rad)

      cx, cz = np.cos(ang) * r, np.sin(ang) * r
      tx, tz = -np.sin(ang), np.cos(ang)

      if inc != 0.0:
        ci, si = np.cos(inc), np.sin(inc)
        offset = np.array([cx * ci, cx * si, cz], dtype=np.float64)
        tangent = np.array([tx * ci, tx * si, tz], dtype=np.float64)
      else:
        offset = np.array([cx, 0.0, cz], dtype=np.float64)
        tangent = np.array([tx, 0.0, tz], dtype=np.float64)

      self.position = orbit_parent.position + offset

      if orbit_speed is not None and orbit_speed > 0.0:
        v_mag = float(orbit_speed) * r
      else:
        v_mag = np.sqrt((self.G * orbit_parent.gravity_mass) / r)

      if velocity is None:
        self.velocity = orbit_parent.velocity + tangent * v_mag

  def surface_velocity_at(self, world_point: np.ndarray) -> np.ndarray:
    rel_pos = world_point - self.position
    return self.velocity + np.cross(
        self.world_spin_axis * self.spin_speed, rel_pos
    )

  def compute_gravity_accel(
      self,
      bodies: list["CelestialBody"],
      softening: float = 1.0,
  ) -> np.ndarray:
    if self.is_static:
      return np.zeros(3, dtype=np.float64)

    acc = np.zeros(3, dtype=np.float64)
    soft_sq = softening * softening

    for other in bodies:
      if other is self or other.gravity_mass <= 0.0:
        continue
      diff = other.position - self.position
      dist_sq = float(np.dot(diff, diff)) + soft_sq
      inv_dist = 1.0 / np.sqrt(dist_sq)
      inv_dist3 = inv_dist * inv_dist * inv_dist
      acc += (self.G * other.gravity_mass * inv_dist3) * diff

    return acc

  def step_spin(self, dt: float):
    self.spin_angle, self.rot_mat = Physics.integrate_restricted_axis(
        self.spin_angle, self.spin_speed, self.tilt_mat, dt
    )

  @staticmethod
  def step_nbody_system(
      bodies: list["CelestialBody"],
      dt: float,
      softening: float = 1.5,
  ):
    if dt <= 0.0 or not bodies:
      return

    for b in bodies:
      b.step_spin(dt)
      if not b.is_static:
        b.velocity += 0.5 * b.accel * dt
        b.position += b.velocity * dt

    for b in bodies:
      if not b.is_static:
        b.accel = b.compute_gravity_accel(bodies, softening=softening)
        b.velocity += 0.5 * b.accel * dt

  @staticmethod
  def stabilize_barycenter(bodies: list["CelestialBody"]):
    total_mass = sum(
        b.gravity_mass for b in bodies if not b.is_static and b.gravity_mass > 0.0
    )
    if total_mass <= 0.0:
      return

    com_vel = sum(
        (b.velocity * b.gravity_mass for b in bodies if not b.is_static),
        np.zeros(3, dtype=np.float64),
    ) / total_mass

    for b in bodies:
      if not b.is_static:
        b.velocity -= com_vel

    # Prime initial accelerations before the first frame
    for b in bodies:
      b.accel = b.compute_gravity_accel(bodies)


  @staticmethod
  def resolve_celestial_collisions(
      bodies: list["CelestialBody"],
      asteroid_cls,
      debris_mesh_variants: list[tuple[np.ndarray, np.ndarray, object, int]],
      G: float = 1.0,
      max_debris_per_impact: int = 12,
      max_total_asteroids: int = 800,
      rng: np.random.Generator | None = None,
  ) -> list["CelestialBody"]:
    """Resolves planet-planet, asteroid-planet, and asteroid-asteroid collisions."""
    if rng is None:
      rng = np.random.default_rng()

    n = len(bodies)
    if n < 2:
      return bodies

    removed: set[int] = set()
    spawned: list["CelestialBody"] = []
    current_asteroid_count = sum(1 for b in bodies if isinstance(b, asteroid_cls))

    for i in range(n):
      if i in removed:
        continue
      b1 = bodies[i]

      for j in range(i + 1, n):
        if j in removed or i in removed:
          continue
        b2 = bodies[j]

        diff = b2.position - b1.position
        dist = float(np.linalg.norm(diff))
        min_dist = b1.surface_radius + b2.surface_radius

        if dist >= min_dist:
          continue

        # Order so `big` is the primary body and `small` is the impactor
        m1 = max(b1.gravity_mass, 1e-3)
        m2 = max(b2.gravity_mass, 1e-3)
        if m1 >= m2:
          big, small, idx_big, idx_small = b1, b2, i, j
        else:
          big, small, idx_big, idx_small = b2, b1, j, i

        rel_vel = small.velocity - big.velocity
        v_rel = float(np.linalg.norm(rel_vel))
        normal = diff / max(dist, 1e-8)
        if big is b2:
          normal = -normal

        # Specific impact energy Q vs gravitational binding energy Q_D*
        mu = (m1 * m2) / (m1 + m2)
        q_impact = 0.5 * mu * (v_rel * v_rel) / (m1 + m2)
        q_binding = (3.0 * G * (m1 + m2)) / (5.0 * max(min_dist, 1e-4))
        disruption_ratio = q_impact / max(q_binding, 1e-6)

        # Case A: Asteroid hits Star or Planet -> Absorb or splash small debris
        if isinstance(small, asteroid_cls) and not isinstance(big, asteroid_cls):
          removed.add(idx_small)

          if not big.is_static and big.gravity_mass > 0.0:
            new_mass = big.gravity_mass + small.gravity_mass
            big.velocity = (
                big.velocity * big.gravity_mass + small.velocity * small.gravity_mass
            ) / new_mass
            big.gravity_mass = new_mass

          # Spawn ejecta splash if high-speed impact on a rocky planet
          if (
              disruption_ratio > 0.4
              and debris_mesh_variants
              and current_asteroid_count + len(spawned) < max_total_asteroids
          ):
            n_frag = min(
                max_debris_per_impact // 2,
                max_total_asteroids - (current_asteroid_count + len(spawned)),
            )
            spawned.extend(
                CelestialBody._spawn_fragments(
                    origin=small.position,
                    base_vel=big.velocity,
                    impact_normal=normal,
                    eject_speed=max(v_rel * 0.35, 2.0),
                    parent_radius=small.surface_radius,
                    count=n_frag,
                    asteroid_cls=asteroid_cls,
                    mesh_variants=debris_mesh_variants,
                    G=G,
                    rng=rng,
                )
            )
          continue

        # Case B: Catastrophic shattering (high-energy planet-planet or asteroid-asteroid)
        if disruption_ratio >= 1.0 and debris_mesh_variants:
          removed.add(idx_small)
          shatter_both = disruption_ratio >= 2.2 and not big.is_static
          if shatter_both:
            removed.add(idx_big)

          com_pos = (big.position * m1 + small.position * m2) / (m1 + m2)
          com_vel = (big.velocity * m1 + small.velocity * m2) / (m1 + m2)
          shattered_mass = (m1 + m2) if shatter_both else small.gravity_mass
          shattered_radius = (
              (big.surface_radius**3 + small.surface_radius**3) ** (1.0 / 3.0)
              if shatter_both
              else small.surface_radius
          )

          if not shatter_both:
            # Surviving core retains 60% of impactor mass
            kept_mass = small.gravity_mass * 0.6
            new_mass = big.gravity_mass + kept_mass
            big.velocity = (
                big.velocity * big.gravity_mass + small.velocity * kept_mass
            ) / new_mass
            big.gravity_mass = new_mass
            CelestialBody._grow_body_radius(big, small.surface_radius * 0.6)

          budget = max_total_asteroids - (current_asteroid_count + len(spawned))
          n_frag = min(max_debris_per_impact, max(0, budget))
          if n_frag > 0:
            spawned.extend(
                CelestialBody._spawn_fragments(
                    origin=com_pos,
                    base_vel=com_vel,
                    impact_normal=normal,
                    eject_speed=max(v_rel * 0.5, 3.0),
                    parent_radius=shattered_radius,
                    count=n_frag,
                    asteroid_cls=asteroid_cls,
                    mesh_variants=debris_mesh_variants,
                    G=G,
                    rng=rng,
                    total_fragment_mass=shattered_mass * 0.4,
                )
            )
          continue

        # Case C: Gentle / Moderate Accretion -> Merge small into big
        removed.add(idx_small)
        if not big.is_static:
          new_mass = big.gravity_mass + small.gravity_mass
          big.position = (
              big.position * big.gravity_mass + small.position * small.gravity_mass
          ) / new_mass
          big.velocity = (
              big.velocity * big.gravity_mass + small.velocity * small.gravity_mass
          ) / new_mass
          big.gravity_mass = new_mass
          CelestialBody._grow_body_radius(big, small.surface_radius)

    surviving = [b for idx, b in enumerate(bodies) if idx not in removed]
    surviving.extend(spawned)
    return surviving

  @staticmethod
  def _grow_body_radius(body: "CelestialBody", absorbed_radius: float):
    """Expands body radius & visual scale by conserved spherical volume."""
    old_r = max(body.surface_radius, 1e-4)
    new_r = (old_r**3 + absorbed_radius**3) ** (1.0 / 3.0)
    ratio = new_r / old_r
    body.surface_radius = new_r
    body.scale = body.scale * ratio
    if hasattr(body, "atmosphere_height") and body.atmosphere_height > 0.0:
      body.atmosphere_radius = new_r + body.atmosphere_height

  @staticmethod
  def _spawn_fragments(
      origin: np.ndarray,
      base_vel: np.ndarray,
      impact_normal: np.ndarray,
      eject_speed: float,
      parent_radius: float,
      count: int,
      asteroid_cls,
      mesh_variants: list[tuple[np.ndarray, np.ndarray, object, int]],
      G: float,
      rng: np.random.Generator,
      total_fragment_mass: float = 0.0,
  ) -> list["CelestialBody"]:
    fragments = []
    frag_mass = total_fragment_mass / max(count, 1)
    frag_radius = max(0.25, parent_radius / (count ** (1.0 / 3.0)) * 0.75)

    for _ in range(count):
      vertices, faces, convex, mesh_id = mesh_variants[
          int(rng.integers(0, len(mesh_variants)))
      ]

      # Random outward direction biased away from impact normal
      rand_dir = rng.normal(0.0, 1.0, size=3)
      rand_dir /= max(float(np.linalg.norm(rand_dir)), 1e-8)
      eject_dir = rand_dir + 0.6 * impact_normal
      eject_dir /= max(float(np.linalg.norm(eject_dir)), 1e-8)

      spawn_pos = origin + eject_dir * (parent_radius * 1.15 + frag_radius)
      spawn_vel = base_vel + eject_dir * (eject_speed * rng.uniform(0.5, 1.4))

      fragments.append(
          asteroid_cls(
              vertices=vertices,
              faces=faces,
              convex=convex,
              mesh_id=mesh_id,
              position=spawn_pos,
              velocity=spawn_vel,
              surface_radius=frag_radius,
              angular_vel=rng.uniform(-2.5, 2.5, size=3),
              gravity_mass=frag_mass,
              G=G,
              scale=(frag_radius * 2.0, frag_radius * 2.0, frag_radius * 2.0),
          )
      )
    return fragments
  @staticmethod
  def resolve_tidal_breakups(
      bodies: list["CelestialBody"],
      asteroid_cls,
      debris_mesh_variants: list[tuple[np.ndarray, np.ndarray, object, int]],
      G: float = 1.0,
      roche_factor: float = 2.44,
      min_secondary_radius: float = 1.2,
      fragments_per_breakup: int = 16,
      max_total_asteroids: int = 800,
      rng: np.random.Generator | None = None,
  ) -> list["CelestialBody"]:
    """Tears apart moons, comets, or large rubble-pile asteroids crossing inside a primary's Roche limit."""
    if rng is None:
      rng = np.random.default_rng()

    n = len(bodies)
    if n < 2 or not debris_mesh_variants:
      return bodies

    removed: set[int] = set()
    spawned: list["CelestialBody"] = []
    current_asteroid_count = sum(1 for b in bodies if isinstance(b, asteroid_cls))

    for i in range(n):
      if i in removed:
        continue
      b1 = bodies[i]

      for j in range(i + 1, n):
        if j in removed or i in removed:
          continue
        b2 = bodies[j]

        m1 = max(b1.gravity_mass, 0.0)
        m2 = max(b2.gravity_mass, 0.0)
        if m1 == m2 or max(m1, m2) <= 0.0:
          continue

        if m1 > m2:
          primary, secondary, idx_sec = b1, b2, j
        else:
          primary, secondary, idx_sec = b2, b1, i

        # Skip static bodies or tiny pebbles already below minimum ring-grain size
        if secondary.is_static or secondary.surface_radius < min_secondary_radius:
          continue

        # Only tidal-disrupt bodies with non-trivial mass (moons, comets, rubble piles)
        m_sec = max(secondary.gravity_mass, 1e-3)
        if primary.gravity_mass < m_sec * 10.0:
          continue

        diff = secondary.position - primary.position
        dist = float(np.linalg.norm(diff))

        # Fluid Roche limit: d = 2.44 * R_sec * (M_pri / M_sec)^(1/3)
        roche_dist = roche_factor * secondary.surface_radius * (
            (primary.gravity_mass / m_sec) ** (1.0 / 3.0)
        )
        # Clamp so tidal disruption triggers outside physical surface impact
        roche_dist = max(roche_dist, primary.surface_radius * 1.15)

        if dist >= roche_dist:
          continue

        removed.add(idx_sec)
        budget = max_total_asteroids - (current_asteroid_count + len(spawned))
        n_frag = min(fragments_per_breakup, max(0, budget))
        if n_frag <= 0:
          continue

        radial_dir = diff / max(dist, 1e-8)
        rel_vel = secondary.velocity - primary.velocity

        # Spread fragments along the orbital stream (tidal stretching) to form rings
        tangent_dir = np.cross(np.array([0.0, 1.0, 0.0]), radial_dir)
        t_norm = float(np.linalg.norm(tangent_dir))
        if t_norm > 1e-6:
          tangent_dir /= t_norm
        else:
          tangent_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)

        frag_radius = max(0.25, secondary.surface_radius / (n_frag ** (1.0 / 3.0)) * 0.8)
        frag_mass = secondary.gravity_mass / n_frag

        for k in range(n_frag):
          vertices, faces, convex, mesh_id = debris_mesh_variants[
              int(rng.integers(0, len(debris_mesh_variants)))
          ]
          # String out fragments along the orbital path with slight radial/vertical dispersion
          stream_offset = ((k / max(n_frag - 1, 1)) - 0.5) * secondary.surface_radius * 4.0
          jitter = rng.normal(0.0, secondary.surface_radius * 0.45, size=3)
          frag_pos = secondary.position + tangent_dir * stream_offset + jitter

          # Differential Keplerian velocity shear creates a natural ring arc over time
          r_frag = max(float(np.linalg.norm(frag_pos - primary.position)), 1e-4)
          kepler_scale = np.sqrt(dist / r_frag)
          frag_vel = primary.velocity + rel_vel * kepler_scale + rng.normal(0.0, 0.35, size=3)

          spawned.append(
              asteroid_cls(
                  vertices=vertices,
                  faces=faces,
                  convex=convex,
                  mesh_id=mesh_id,
                  position=frag_pos,
                  velocity=frag_vel,
                  surface_radius=frag_radius,
                  angular_vel=rng.uniform(-2.0, 2.0, size=3),
                  gravity_mass=frag_mass,
                  G=G,
                  scale=(frag_radius * 2.0, frag_radius * 2.0, frag_radius * 2.0),
              )
          )

    surviving = [b for idx, b in enumerate(bodies) if idx not in removed]
    surviving.extend(spawned)
    return surviving

      
