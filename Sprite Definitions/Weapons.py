import numpy as np
from Asteroid import Asteroid
from Renderer import Renderer

class WeaponSystem:
    """Manages player & enemy HDR plasma bolts, swept-segment collisions, and asteroid shattering."""

    def __init__(
        self,
        renderer: Renderer,
        asteroid_variants: list[tuple[np.ndarray, np.ndarray, object, int]],
        G: float = 1.0,
    ):
        self.renderer = renderer
        self.asteroid_variants = asteroid_variants
        self.G = float(G)
        self.rng = np.random.default_rng(1337)

        # Player cyan-white plasma bolt mesh
        bolt_v, bolt_c, bolt_f, _ = Renderer.generate_planet_mesh(
            subdivisions=1, height_scale=0.0, uniform_color=(95, 235, 255)
        )
        bolt_v = bolt_v * np.array([0.16, 0.16, 1.85], dtype=np.float32)
        self.bolt_mesh = renderer.register_mesh(bolt_v, bolt_c, bolt_f, smooth_normals=False)

        # Enemy crimson-orange plasma bolt mesh
        ebolt_v, ebolt_c, ebolt_f, _ = Renderer.generate_planet_mesh(
            subdivisions=1, height_scale=0.0, uniform_color=(255, 75, 55)
        )
        ebolt_v = ebolt_v * np.array([0.18, 0.18, 1.95], dtype=np.float32)
        self.enemy_bolt_mesh = renderer.register_mesh(ebolt_v, ebolt_c, ebolt_f, smooth_normals=False)

        # Player projectile arrays
        self.positions = np.empty((0, 3), dtype=np.float64)
        self.velocities = np.empty((0, 3), dtype=np.float64)
        self.rotations = np.empty((0, 3, 3), dtype=np.float32)
        self.lifetimes = np.empty((0,), dtype=np.float64)

        # Enemy projectile arrays
        self.enemy_positions = np.empty((0, 3), dtype=np.float64)
        self.enemy_velocities = np.empty((0, 3), dtype=np.float64)
        self.enemy_rotations = np.empty((0, 3, 3), dtype=np.float32)
        self.enemy_lifetimes = np.empty((0,), dtype=np.float64)

        self.fire_cooldown = 0.0
        self.fire_interval = 0.13
        self.muzzle_speed = 260.0
        self.bolt_lifetime = 2.4
        self.heat_per_shot = 14.0

        # Per-NPC cooldown tracking
        self.npc_cooldowns: dict[int, float] = {}
        self.enemy_fire_interval = 0.22
        self.enemy_muzzle_speed = 240.0
        self.enemy_bolt_damage = 6.5

        # HUD feedback state
        self.hit_marker_timer = 0.0
        self.hit_marker_critical = False
        self.destroyed_count = 0

    def _append_bolts(self, is_enemy: bool, spawn_pos: np.ndarray, spawn_vel: np.ndarray, spawn_rot: np.ndarray):
        spawn_life = np.full((len(spawn_pos),), self.bolt_lifetime, dtype=np.float64)
        if is_enemy:
            if len(self.enemy_positions) == 0:
                self.enemy_positions = spawn_pos
                self.enemy_velocities = spawn_vel
                self.enemy_rotations = spawn_rot
                self.enemy_lifetimes = spawn_life
            else:
                self.enemy_positions = np.vstack([self.enemy_positions, spawn_pos])
                self.enemy_velocities = np.vstack([self.enemy_velocities, spawn_vel])
                self.enemy_rotations = np.concatenate([self.enemy_rotations, spawn_rot], axis=0)
                self.enemy_lifetimes = np.concatenate([self.enemy_lifetimes, spawn_life])
        else:
            if len(self.positions) == 0:
                self.positions = spawn_pos
                self.velocities = spawn_vel
                self.rotations = spawn_rot
                self.lifetimes = spawn_life
            else:
                self.positions = np.vstack([self.positions, spawn_pos])
                self.velocities = np.vstack([self.velocities, spawn_vel])
                self.rotations = np.concatenate([self.rotations, spawn_rot], axis=0)
                self.lifetimes = np.concatenate([self.lifetimes, spawn_life])

    def try_fire(self, player, dt: float, firing: bool):
        self.fire_cooldown = max(0.0, self.fire_cooldown - dt)
        self.hit_marker_timer = max(0.0, self.hit_marker_timer - dt)

        if not firing or self.fire_cooldown > 0.0:
            return
        if player.landed_on is not None or player.overheat_cooldown_timer > 0.0:
            return

        self.fire_cooldown = self.fire_interval
        player.heat = min(player.max_heat, player.heat + self.heat_per_shot)
        if player.heat >= player.max_heat:
            player.overheat_cooldown_timer = player.overheat_cooldown_time

        fwd = player.get_world_forward()
        rot = player.rot_mat
        offsets = np.array([[-1.65, -0.04, -0.6], [1.65, -0.04, -0.6]], dtype=np.float64)
        spawn_pos = player.position[None, :] + (offsets @ rot.T)
        spawn_vel = np.broadcast_to(player.velocity + fwd * self.muzzle_speed, (2, 3)).copy()
        spawn_rot = np.broadcast_to(rot.astype(np.float32), (2, 3, 3)).copy()
        self._append_bolts(is_enemy=False, spawn_pos=spawn_pos, spawn_vel=spawn_vel, spawn_rot=spawn_rot)

    def try_npc_fire(self, npc, dt: float, firing: bool):
        """Fires twin crimson bolts from an NPC guard when its brain authorizes weapons release."""
        nid = id(npc)
        cd = max(0.0, self.npc_cooldowns.get(nid, 0.0) - dt)
        self.npc_cooldowns[nid] = cd

        if not firing or cd > 0.0:
            return
        if npc.hp <= 0.0 or npc.landed_on is not None or npc.overheat_cooldown_timer > 0.0:
            return

        self.npc_cooldowns[nid] = self.enemy_fire_interval
        npc.heat = min(npc.max_heat, npc.heat + self.heat_per_shot * 0.85)
        if npc.heat >= npc.max_heat:
            npc.overheat_cooldown_timer = npc.overheat_cooldown_time

        rot = npc.rot_mat
        fwd = rot @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        offsets = np.array([[-1.55, -0.04, -0.6], [1.55, -0.04, -0.6]], dtype=np.float64)
        spawn_pos = npc.position[None, :] + (offsets @ rot.T)
        spawn_vel = np.broadcast_to(npc.velocity + fwd * self.enemy_muzzle_speed, (2, 3)).copy()
        spawn_rot = np.broadcast_to(rot.astype(np.float32), (2, 3, 3)).copy()
        self._append_bolts(is_enemy=True, spawn_pos=spawn_pos, spawn_vel=spawn_vel, spawn_rot=spawn_rot)

    def _spawn_shatter_fragments(self, ast: Asteroid, impact_vel: np.ndarray) -> list[Asteroid]:
        if not self.asteroid_variants or ast.surface_radius < 0.85:
            return []

        n_frags = int(self.rng.integers(2, 4))
        frag_radius = ast.surface_radius * 0.52
        fragments: list[Asteroid] = []

        for _ in range(n_frags):
            verts, faces, convex, mesh_id = self.asteroid_variants[
                int(self.rng.integers(0, len(self.asteroid_variants)))
            ]
            kick = self.rng.normal(0.0, 1.0, size=3)
            kick /= max(float(np.linalg.norm(kick)), 1e-6)
            eject_speed = float(self.rng.uniform(4.0, 11.0))

            frag_pos = ast.position + kick * (ast.surface_radius * 0.85)
            frag_vel = ast.velocity + kick * eject_speed + impact_vel * 0.03

            fragments.append(
                Asteroid(
                    vertices=verts,
                    faces=faces,
                    convex=convex,
                    mesh_id=mesh_id,
                    position=frag_pos,
                    velocity=frag_vel,
                    surface_radius=frag_radius,
                    angular_vel=self.rng.uniform(-2.8, 2.8, size=3),
                    gravity_mass=0.0,
                    G=self.G,
                    scale=(frag_radius * 2.0, frag_radius * 2.0, frag_radius * 2.0),
                )
            )
        return fragments

    def _advance_bolt_pool(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        rotations: np.ndarray,
        lifetimes: np.ndarray,
        dt: float,
        asteroids: list[Asteroid],
        ship_targets: list,
        massive_bodies: list,
        is_enemy_pool: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[Asteroid]]:
        n_bolts = len(positions)
        if n_bolts == 0:
            return positions, velocities, rotations, lifetimes, []

        prev_pos = positions.copy()
        positions = positions + velocities * dt
        lifetimes = lifetimes - dt

        alive = lifetimes > 0.0
        seg = positions - prev_pos
        seg_len_sq = np.einsum("ij,ij->i", seg, seg) + 1e-8

        # 1. Absorbed by Stars or Planets
        if massive_bodies:
            b_pos = np.array([b.position for b in massive_bodies], dtype=np.float64)
            b_rad_sq = np.array([(b.surface_radius + 0.5) ** 2 for b in massive_bodies], dtype=np.float64)
            diff_b = positions[:, None, :] - b_pos[None, :, :]
            d2_b = np.einsum("ijk,ijk->ij", diff_b, diff_b)
            alive &= ~np.any(d2_b < b_rad_sq[None, :], axis=1)

        # 2. Swept-segment hit detection against Ships (Player or NPCs)
        for target_ship in ship_targets:
            if not np.any(alive) or getattr(target_ship, "hp", 1.0) <= 0.0:
                continue
            to_ship = target_ship.position[None, :] - prev_pos
            t = np.clip(np.einsum("ij,ij->i", to_ship, seg) / seg_len_sq, 0.0, 1.0)
            closest = prev_pos + seg * t[:, None]
            dist_sq = np.einsum("ij,ij->i", closest - target_ship.position[None, :], closest - target_ship.position[None, :])
            hits = alive & (dist_sq < 2.2**2)
            if np.any(hits):
                hit_count = int(np.sum(hits))
                alive &= ~hits
                if is_enemy_pool:
                    target_ship.hp = max(0.0, target_ship.hp - self.enemy_bolt_damage * hit_count)
                else:
                    target_ship.hp = max(0.0, target_ship.hp - 12.0 * hit_count)
                    self.hit_marker_timer = 0.22
                    self.hit_marker_critical = False

        # 3. Swept-segment hit detection against Asteroids
        spawned_fragments: list[Asteroid] = []
        if asteroids and np.any(alive):
            ast_pos = np.array([a.position for a in asteroids], dtype=np.float64)
            ast_rad = np.array([a.surface_radius + 0.65 for a in asteroids], dtype=np.float64)

            bolt_center = positions[alive].mean(axis=0)
            near_mask = np.einsum("ij,ij->i", ast_pos - bolt_center[None, :], ast_pos - bolt_center[None, :]) < 500.0**2
            for a_idx in np.flatnonzero(near_mask):
                if not np.any(alive):
                    break
                ast = asteroids[a_idx]
                if getattr(ast, "destroyed", False):
                    continue

                a_p = ast_pos[a_idx]
                r_sq = ast_rad[a_idx] ** 2
                to_ast = a_p[None, :] - prev_pos
                t = np.clip(np.einsum("ij,ij->i", to_ast, seg) / seg_len_sq, 0.0, 1.0)
                closest = prev_pos + seg * t[:, None]
                d_sq = np.einsum("ij,ij->i", closest - a_p[None, :], closest - a_p[None, :])

                hits = alive & (d_sq <= r_sq)
                if np.any(hits):
                    hit_idx = int(np.flatnonzero(hits)[0])
                    alive[hit_idx] = False
                    ast.destroyed = True
                    if not is_enemy_pool:
                        self.destroyed_count += 1
                        self.hit_marker_timer = 0.28
                        self.hit_marker_critical = True
                    spawned_fragments.extend(self._spawn_shatter_fragments(ast, velocities[hit_idx]))

        return (
            positions[alive],
            velocities[alive],
            rotations[alive],
            lifetimes[alive],
            spawned_fragments,
        )

    def step(
        self,
        dt: float,
        asteroids: list[Asteroid],
        npcs: list,
        massive_bodies: list,
        player=None,
    ) -> list[Asteroid]:
        """Advances both player and enemy bolts, applies damage, and returns updated asteroids."""
        if dt <= 0.0:
            return asteroids

        (
            self.positions,
            self.velocities,
            self.rotations,
            self.lifetimes,
            frags_p,
        ) = self._advance_bolt_pool(
            self.positions,
            self.velocities,
            self.rotations,
            self.lifetimes,
            dt,
            asteroids,
            npcs,
            massive_bodies,
            is_enemy_pool=False,
        )

        player_targets = [player] if player is not None else []
        (
            self.enemy_positions,
            self.enemy_velocities,
            self.enemy_rotations,
            self.enemy_lifetimes,
            frags_e,
        ) = self._advance_bolt_pool(
            self.enemy_positions,
            self.enemy_velocities,
            self.enemy_rotations,
            self.enemy_lifetimes,
            dt,
            asteroids,
            player_targets,
            massive_bodies,
            is_enemy_pool=True,
        )

        all_frags = frags_p + frags_e
        if all_frags:
            asteroids = [a for a in asteroids if not getattr(a, "destroyed", False)]
            asteroids.extend(all_frags)
        else:
            asteroids = [a for a in asteroids if not getattr(a, "destroyed", False)]

        return asteroids

    def get_render_batches(self) -> list[tuple[int, np.ndarray]]:
        """Returns a list of (mesh_id, model_matrices) for player and enemy bolts."""
        batches: list[tuple[int, np.ndarray]] = []
        if len(self.positions) > 0:
            p_mats = Renderer.build_model_matrices(
                self.positions.astype(np.float32),
                scales=1.0,
                rotations_3x3=self.rotations,
            )
            batches.append((self.bolt_mesh, p_mats))
        if len(self.enemy_positions) > 0:
            e_mats = Renderer.build_model_matrices(
                self.enemy_positions.astype(np.float32),
                scales=1.0,
                rotations_3x3=self.enemy_rotations,
            )
            batches.append((self.enemy_bolt_mesh, e_mats))
        return batches
