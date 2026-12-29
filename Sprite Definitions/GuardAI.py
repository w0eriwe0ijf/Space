from dataclasses import dataclass, field
import numpy as np
from NPC_Sprite import NPC_Sprite
from Planet import Planet


def fuzzy_trap(x: float, a: float, b: float, c: float, d: float) -> float:
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return (x - a) / max(b - a, 1e-6)
    return (d - x) / max(d - c, 1e-6)


def fuzzy_tri(x: float, a: float, b: float, c: float) -> float:
    return fuzzy_trap(x, a, b, b, c)


@dataclass
class BayesianTargetBelief:
    particles: np.ndarray          
    velocities: np.ndarray         
    weights: np.ndarray            
    confidence: float = 0.0        
    time_since_seen: float = 999.0

    @classmethod
    def create(cls, origin: np.ndarray, n_particles: int = 48) -> "BayesianTargetBelief":
        pts = np.broadcast_to(origin, (n_particles, 3)).astype(np.float64).copy()
        vels = np.zeros((n_particles, 3), dtype=np.float64)
        w = np.full((n_particles,), 1.0 / n_particles, dtype=np.float64)
        return cls(particles=pts, velocities=vels, weights=w)

    def observe_direct(self, pos: np.ndarray, vel: np.ndarray, rng: np.random.Generator):
        n = len(self.particles)
        self.particles = pos[None, :] + rng.normal(0.0, 2.5, size=(n, 3))
        self.velocities = vel[None, :] + rng.normal(0.0, 1.2, size=(n, 3))
        self.weights.fill(1.0 / n)
        self.confidence = 1.0
        self.time_since_seen = 0.0

    def predict_and_prune(
        self,
        dt: float,
        sensor_pos: np.ndarray,
        sensor_fwd: np.ndarray,
        planets: list[Planet],
        gravity_bodies: list,
        G: float,
        rng: np.random.Generator,
    ):
        self.time_since_seen += dt
        self.confidence = float(np.exp(-0.14 * self.time_since_seen))

        mean_pos = self.estimate_position()
        grav_acc = np.zeros(3, dtype=np.float64)
        for b in gravity_bodies:
            gm = getattr(b, "gravity_mass", 0.0)
            if gm <= 0.0:
                continue
            diff = b.position - mean_pos
            r2 = float(np.dot(diff, diff)) + 2.25
            grav_acc += (G * gm / (r2 * np.sqrt(r2))) * diff

        self.velocities += grav_acc[None, :] * dt + rng.normal(0.0, 2.8 * dt, size=self.velocities.shape)
        self.particles += self.velocities * dt
        to_part = self.particles - sensor_pos[None, :]
        dists = np.linalg.norm(to_part, axis=1) + 1e-6
        dirs = to_part / dists[:, None]
        in_cone = (dirs @ sensor_fwd > 0.88) & (dists < 480.0)

        if np.any(in_cone):
            blocked = np.zeros(len(self.particles), dtype=bool)
            for p in planets:
                to_p = p.position - sensor_pos
                proj = dirs @ to_p
                valid = (proj > 0.0) & (proj < dists)
                perp_sq = float(np.dot(to_p, to_p)) - proj * proj
                blocked |= valid & (perp_sq < (p.surface_radius * 1.02) ** 2)

            clear_miss = in_cone & (~blocked)
            self.weights[clear_miss] *= float(np.exp(-3.5 * dt))

        w_sum = float(np.sum(self.weights))
        if w_sum > 1e-12:
            self.weights /= w_sum
        else:
            self.weights.fill(1.0 / len(self.weights))
        ess = 1.0 / float(np.sum(self.weights ** 2))
        if ess < len(self.weights) * 0.35:
            idx = rng.choice(len(self.weights), size=len(self.weights), p=self.weights)
            self.particles = self.particles[idx] + rng.normal(0.0, 4.0, size=self.particles.shape)
            self.velocities = self.velocities[idx] + rng.normal(0.0, 1.5, size=self.velocities.shape)
            self.weights.fill(1.0 / len(self.weights))

    def estimate_position(self) -> np.ndarray:
        return self.weights @ self.particles

    def estimate_velocity(self) -> np.ndarray:
        return self.weights @ self.velocities


class GuardBrain:
    MACRO_STATES = ("PATROL", "INVESTIGATE", "COMBAT", "EVADE_AND_RECOVER")
    COMBAT_TACTICS = (
        "INTERCEPT_JOUST",
        "ORBITAL_BARREL_FLANK",
        "RETRO_SNIPE_KITE",
        "PINCER_ENVELOPMENT",
        "FEINT_BREAKAWAY",
    )

    def __init__(
        self,
        npc: NPC_Sprite,
        home_planet: Planet,
        patrol_alt: float = 24.0,
        phase: float = 0.0,
        callsign: str = "GUARD",
    ):
        self.npc = npc
        self.home_planet = home_planet
        self.patrol_alt = float(patrol_alt)
        self.patrol_angle = float(phase)
        self.callsign = callsign

        self.macro_state = "PATROL"
        self.sub_state = "KEPLERIAN_SWEEP"
        self.combat_tactic = "ORBITAL_BARREL_FLANK"
        self.squad_role = "ALPHA"

        self.rng = np.random.default_rng()
        self.belief = BayesianTargetBelief.create(npc.position, n_particles=48)
        self.alert_level = 0.0
        self.aggression_drive = 0.5
        self.fear_drive = 0.0 
        self.state_lock_timer = 0.0
        self.tactic_timer = 0.0
        self.maneuver_clock = float(phase)

        # Iterated Regret Matching memory over 5 guard strategies
        self.regret_sum = np.zeros(len(self.COMBAT_TACTICS), dtype=np.float64)
        self.strategy_sum = np.zeros(len(self.COMBAT_TACTICS), dtype=np.float64)
        self.current_mix = np.full(len(self.COMBAT_TACTICS), 1.0 / len(self.COMBAT_TACTICS))

    def _ray_planet_occluded(self, target_pos: np.ndarray, planets: list[Planet]) -> bool:
        origin = self.npc.position
        seg = target_pos - origin
        seg_len = float(np.linalg.norm(seg))
        if seg_len < 1e-4:
            return False
        ray = seg / seg_len
        for p in planets:
            to_p = p.position - origin
            proj = float(np.dot(to_p, ray))
            if 0.0 < proj < seg_len:
                perp_sq = float(np.dot(to_p, to_p)) - proj * proj
                if perp_sq < (p.surface_radius * 1.02) ** 2:
                    return True
        return False

    def _mamdani_fuzzy_inference(
        self,
        player,
        planets: list[Planet],
        squad: list["GuardBrain"],
    ) -> dict[str, float]:
        rel_pos = player.position - self.npc.position
        dist = float(np.linalg.norm(rel_pos))
        to_player = rel_pos / max(dist, 1e-6)

        rel_vel = self.npc.velocity - player.velocity
        closing_spd = float(np.dot(rel_vel, to_player))
        p_fwd = player.get_world_forward()
        player_aim_at_me = float(np.dot(p_fwd, -to_player))
        occluded = self._ray_planet_occluded(player.position, planets)
        d_pointblank = fuzzy_trap(dist, -1.0, 0.0, 90.0, 180.0)
        d_combat = fuzzy_tri(dist, 110.0, 240.0, 420.0)
        d_perimeter = fuzzy_tri(dist, 320.0, 520.0, 760.0)
        d_distant = fuzzy_trap(dist, 640.0, 850.0, 5000.0, 99999.0)
        v_charging = fuzzy_trap(closing_spd, 8.0, 30.0, 300.0, 900.0)
        v_retreating = fuzzy_trap(-closing_spd, 8.0, 30.0, 300.0, 900.0)
        aim_hostile = fuzzy_trap(player_aim_at_me, 0.55, 0.85, 1.0, 1.1)
        hp_r = self.npc.hp / max(self.npc.max_hp, 1.0)
        heat_r = self.npc.heat / max(self.npc.max_heat, 1.0)
        fuel_r = self.npc.fuel / max(self.npc.fuel_cap, 1.0)

        hp_crit = fuzzy_trap(hp_r, -0.1, 0.0, 0.22, 0.42)
        hp_healthy = fuzzy_trap(hp_r, 0.55, 0.78, 1.0, 1.2)
        heat_crit = fuzzy_trap(heat_r, 0.68, 0.86, 1.0, 1.2)
        fuel_crit = fuzzy_trap(fuel_r, -0.1, 0.0, 0.12, 0.26)
        nearby_allies = sum(
            1
            for b in squad
            if b is not self
            and b.npc.hp > 15.0
            and float(np.linalg.norm(b.npc.position - self.npc.position)) < 450.0
        )
        outnumbered = fuzzy_trap(float(nearby_allies), -0.5, 0.0, 0.2, 1.2)
        supported = fuzzy_trap(float(nearby_allies), 0.8, 1.8, 10.0, 20.0)
        vis = 0.15 if occluded else 1.0

        threat = vis * max(
            d_pointblank * 0.98,
            min(d_combat, aim_hostile) * 0.95,
            min(d_combat, v_charging) * 0.88,
            d_combat * 0.62,
            min(d_perimeter, v_charging, aim_hostile) * 0.75,
        )

        suspicion = max(
            vis * d_perimeter * 0.78,
            vis * min(d_distant, v_charging) * 0.48,
            (1.0 if occluded else 0.0) * d_combat * 0.65,
        )

        self_preservation = max(
            hp_crit * 0.98,
            heat_crit * 0.92,
            fuel_crit * 0.88,
            min(outnumbered, fuzzy_trap(1.0 - hp_r, 0.35, 0.55, 1.0, 1.2)) * 0.85,
        )

        aggression = min(
            1.0,
            max(
                min(hp_healthy, supported) * 0.92,
                min(hp_healthy, v_retreating) * 0.85,
                hp_healthy * 0.55,
            ) * (1.0 - self_preservation * 0.75),
        )

        return {
            "dist": dist,
            "closing": closing_spd,
            "occluded": float(occluded),
            "aim_at_me": player_aim_at_me,
            "threat": float(np.clip(threat, 0.0, 1.0)),
            "suspicion": float(np.clip(suspicion, 0.0, 1.0)),
            "preservation": float(np.clip(self_preservation, 0.0, 1.0)),
            "aggression": float(np.clip(aggression, 0.0, 1.0)),
            "supported": supported,
        }

    def _assign_stackelberg_roles(self, squad: list["GuardBrain"], est_target_pos: np.ndarray):
        active = [b for b in squad if b.npc.hp > 0.0 and b.macro_state in ("COMBAT", "INVESTIGATE")]
        if not active:
            self.squad_role = "ALPHA"
            return
        def leader_score(brain: "GuardBrain") -> float:
            d = float(np.linalg.norm(brain.npc.position - est_target_pos))
            return (brain.npc.hp / max(brain.npc.max_hp, 1.0)) * 200.0 - d * 0.25

        ordered = sorted(active, key=leader_score, reverse=True)
        roles = ("ALPHA", "BRAVO", "CHARLIE", "DELTA")
        for idx, brain in enumerate(ordered):
            brain.squad_role = roles[idx % len(roles)]

    def _update_game_theory_regret_matching(
        self,
        est_pos: np.ndarray,
        est_vel: np.ndarray,
        fuzzy: dict[str, float],
        squad: list["GuardBrain"],
    ):
        rel_pos = est_pos - self.npc.position
        dist = max(float(np.linalg.norm(rel_pos)), 1e-5)
        to_guard = -rel_pos / dist
        p_spd = float(np.linalg.norm(est_vel))
        align = float(np.dot(est_vel / p_spd, to_guard)) if p_spd > 1.0 else 0.0
        p_joust = fuzzy_trap(align, 0.35, 0.72, 1.0, 1.2)
        p_retreat = fuzzy_trap(-align, 0.35, 0.72, 1.0, 1.2)
        p_cover = 0.85 if fuzzy["occluded"] > 0.5 else fuzzy_trap(dist, 340.0, 520.0, 1200.0, 5000.0) * 0.4
        p_strafe = max(0.08, 1.0 - max(p_joust, p_retreat, p_cover))
        opp_mix = np.array([p_joust, p_strafe, p_retreat, p_cover], dtype=np.float64)
        opp_mix /= np.sum(opp_mix)
        payoff = np.array(
            [
                # JOUST   STRAFE  RETREAT  COVER
                [ 0.40,  -0.45,   0.95,   0.35],  # INTERCEPT_JOUST
                [ 0.88,   0.62,  -0.25,   0.20],  # ORBITAL_BARREL_FLANK
                [ 0.30,   0.78,  -0.60,  -0.30],  # RETRO_SNIPE_KITE
                [ 0.72,   0.85,   0.45,   0.90],  # PINCER_ENVELOPMENT
                [ 0.80,   0.25,  -0.50,   0.40],  # FEINT_BREAKAWAY
            ],
            dtype=np.float64,
        )
        agg = fuzzy["aggression"]
        pres = fuzzy["preservation"]
        payoff[0] += (agg - pres) * 0.85
        payoff[2] += (pres - agg * 0.5) * 0.9
        payoff[4] += pres * 0.75
        if self.squad_role == "ALPHA":
            payoff[0] += 0.35
            payoff[1] += 0.20
        else:
            payoff[3] += 0.65
            payoff[0] -= 0.55
        action_utilities = payoff @ opp_mix
        current_utility = float(np.dot(self.current_mix, action_utilities))
        instant_regret = action_utilities - current_utility
        self.regret_sum = 0.82 * self.regret_sum + instant_regret

        positive_regrets = np.maximum(self.regret_sum, 0.0)
        regret_total = float(np.sum(positive_regrets))
        if regret_total > 1e-6:
            self.current_mix = positive_regrets / regret_total
        else:
            exp_u = np.exp((action_utilities - np.max(action_utilities)) / 0.22)
            self.current_mix = exp_u / np.sum(exp_u)

        self.strategy_sum += self.current_mix
        chosen_idx = int(self.rng.choice(len(self.COMBAT_TACTICS), p=self.current_mix))
        self.combat_tactic = self.COMBAT_TACTICS[chosen_idx]

    def _compute_obstacle_avoidance(
        self,
        planets: list[Planet],
        asteroids: list | None,
    ) -> np.ndarray:
        repulse = np.zeros(3, dtype=np.float64)
        pos = self.npc.position
        vel = self.npc.velocity

        for p in planets:
            diff = pos - p.position
            dist = float(np.linalg.norm(diff))
            safe_r = p.surface_radius + getattr(p, "atmosphere_height", 0.0) + 14.0
            if dist < safe_r and dist > 1e-4:
                radial = diff / dist
                penetration = (safe_r - dist) / safe_r
                closing = max(0.0, -float(np.dot(vel - p.velocity, radial)))
                repulse += radial * (penetration * 65.0 + closing * 1.4)

        if asteroids:
            for a in asteroids:
                diff = pos - a.position
                d2 = float(np.dot(diff, diff))
                avoid_r = a.surface_radius + 10.0
                if d2 < avoid_r * avoid_r and d2 > 1e-6:
                    d = np.sqrt(d2)
                    repulse += (diff / d) * ((avoid_r - d) / avoid_r) * 35.0

        return repulse

    def _fly_toward_velocity(self, desired_vel: np.ndarray, dt: float) -> bool:
        dv = desired_vel - self.npc.velocity
        dv_mag = float(np.linalg.norm(dv))
        if dv_mag < 0.4 or self.npc.fuel <= 0.0 or self.npc.overheat_cooldown_timer > 0.0:
            self.npc.angular_vel *= float(np.exp(-7.0 * dt))
            return False

        desired_dir = dv / dv_mag
        cur_fwd = self.npc.rot_mat @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        axis = np.cross(cur_fwd, desired_dir)
        sin_a = float(np.linalg.norm(axis))
        cos_a = float(np.dot(cur_fwd, desired_dir))

        if sin_a > 1e-6:
            angle = float(np.arctan2(sin_a, cos_a))
            self.npc.angular_vel = (axis / sin_a) * np.clip(angle * 5.2, -2.8, 2.8)
        else:
            self.npc.angular_vel *= 0.8

        if cos_a > 0.68:
            accel = float(self.npc.acceleration_fn(self.npc.speed))
            self.npc.velocity += cur_fwd * (accel * dt)
            return True
        return False

    def step(
        self,
        dt: float,
        player,
        planets: list[Planet],
        asteroids: list | None,
        gravity_bodies: list,
        squad: list["GuardBrain"],
        G: float = 1.0,
    ) -> bool:
        if dt <= 0.0:
            return False

        self.maneuver_clock += dt
        self.state_lock_timer = max(0.0, self.state_lock_timer - dt)
        fuzzy = self._mamdani_fuzzy_inference(player, planets, squad)
        self.aggression_drive = fuzzy["aggression"]
        self.fear_drive = fuzzy["preservation"]

        cur_fwd = self.npc.rot_mat @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        if fuzzy["occluded"] < 0.5 and fuzzy["dist"] < 950.0:
            self.belief.observe_direct(player.position, player.velocity, self.rng)
        else:
            self.belief.predict_and_prune(
                dt, self.npc.position, cur_fwd, planets, gravity_bodies, G, self.rng
            )

        est_pos = self.belief.estimate_position()
        est_vel = self.belief.estimate_velocity()
        if self.belief.confidence < 0.45:
            for ally in squad:
                if ally is not self and ally.belief.confidence > 0.85:
                    if float(np.linalg.norm(ally.npc.position - self.npc.position)) < 850.0:
                        self.belief.observe_direct(ally.belief.estimate_position(), ally.belief.estimate_velocity(), self.rng)
                        self.belief.confidence = 0.72
                        est_pos = self.belief.estimate_position()
                        est_vel = self.belief.estimate_velocity()
                        break
        perceived_stimulus = max(fuzzy["threat"], fuzzy["suspicion"] * 0.8, self.belief.confidence * fuzzy["threat"])
        if perceived_stimulus > self.alert_level:
            self.alert_level = min(1.0, self.alert_level + (perceived_stimulus - self.alert_level) * 3.0 * dt)
        else:
            self.alert_level = max(0.0, self.alert_level - 0.16 * dt)
        if self.state_lock_timer <= 0.0:
            prev_state = self.macro_state
            if fuzzy["preservation"] > 0.74 and self.alert_level > 0.30:
                self.macro_state = "EVADE_AND_RECOVER"
            elif self.macro_state == "EVADE_AND_RECOVER" and fuzzy["preservation"] < 0.38:
                self.macro_state = "PATROL"
            elif self.alert_level >= 0.64 and self.belief.confidence > 0.25:
                self.macro_state = "COMBAT"
            elif self.alert_level >= 0.26 or (self.macro_state == "COMBAT" and self.belief.confidence <= 0.25):
                if self.macro_state != "COMBAT" or self.alert_level < 0.42:
                    self.macro_state = "INVESTIGATE"
            elif self.alert_level < 0.16:
                self.macro_state = "PATROL"

            if self.macro_state != prev_state:
                self.state_lock_timer = 1.2
        self._assign_stackelberg_roles(squad, est_pos)
        firing_weapons = False
        desired_vel = np.zeros(3, dtype=np.float64)

        if self.macro_state == "PATROL":
            r = self.home_planet.surface_radius + self.patrol_alt
            v_orb = np.sqrt((G * self.home_planet.gravity_mass) / max(r, 1.0))
            omega_orb = v_orb / max(r, 1.0)
            self.patrol_angle += omega_orb * dt

            if self.squad_role == "ALPHA":
                self.sub_state = "KEPLERIAN_SWEEP"
                inc = 0.14 * np.sin(self.patrol_angle * 0.5)
                offset = np.array([
                    np.cos(self.patrol_angle) * r,
                    np.sin(inc) * r,
                    np.sin(self.patrol_angle) * r,
                ])
                tangent = np.array([-np.sin(self.patrol_angle), 0.0, np.cos(self.patrol_angle)])
                target_pt = self.home_planet.position + offset
                desired_vel = self.home_planet.velocity + tangent * v_orb + (target_pt - self.npc.position) * 0.75
            else:
                self.sub_state = "SQUAD_ECHELON_ESCORT"
                alpha = next((b for b in squad if b.squad_role == "ALPHA"), self)
                side_sign = -1.0 if self.squad_role == "BRAVO" else 1.0
                alpha_right = alpha.npc.rot_mat @ np.array([1.0, 0.0, 0.0])
                alpha_back = alpha.npc.rot_mat @ np.array([0.0, 0.0, 1.0])
                slot_pos = alpha.npc.position + alpha_right * (16.0 * side_sign) + alpha_back * 12.0
                desired_vel = alpha.npc.velocity + (slot_pos - self.npc.position) * 1.1

        elif self.macro_state == "INVESTIGATE":
            to_est = est_pos - self.npc.position
            dist_est = float(np.linalg.norm(to_est))
            if dist_est > 45.0:
                self.sub_state = "VECTOR_TO_BAYESIAN_PEAK"
                desired_vel = est_vel + (to_est / dist_est) * 34.0
            else:
                self.sub_state = "EXPANDING_LISSAJOUS_SEARCH"
                t = self.maneuver_clock * 1.6
                lissajous = np.array([
                    np.sin(t * 2.0) * 32.0,
                    np.cos(t * 3.0) * 14.0,
                    np.cos(t * 2.0) * 32.0,
                ])
                search_pt = est_pos + lissajous
                desired_vel = est_vel + (search_pt - self.npc.position) * 0.9

        elif self.macro_state == "COMBAT":
            self.tactic_timer -= dt
            if self.tactic_timer <= 0.0:
                self.tactic_timer = 0.45
                self._update_game_theory_regret_matching(est_pos, est_vel, fuzzy, squad)

            self.sub_state = self.combat_tactic
            tof = fuzzy["dist"] / 250.0
            lead_pos = est_pos + est_vel * tof
            to_lead = lead_pos - self.npc.position
            dist_lead = max(float(np.linalg.norm(to_lead)), 1e-5)
            aim_dir = to_lead / dist_lead

            world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            side = np.cross(aim_dir, world_up)
            s_norm = float(np.linalg.norm(side))
            side = side / s_norm if s_norm > 1e-5 else np.array([1.0, 0.0, 0.0])
            ortho_up = np.cross(side, aim_dir)

            if self.combat_tactic == "INTERCEPT_JOUST":
                desired_vel = est_vel + aim_dir * 48.0
            elif self.combat_tactic == "ORBITAL_BARREL_FLANK":
                roll_phase = self.maneuver_clock * 2.4
                spiral = side * np.cos(roll_phase) + ortho_up * np.sin(roll_phase)
                range_corr = (fuzzy["dist"] - 165.0) * 0.25
                desired_vel = est_vel + aim_dir * range_corr + spiral * 38.0
            elif self.combat_tactic == "RETRO_SNIPE_KITE":
                range_corr = (fuzzy["dist"] - 270.0) * 0.45
                desired_vel = est_vel + aim_dir * range_corr + side * 16.0
            elif self.combat_tactic == "PINCER_ENVELOPMENT":
                flank_sign = -1.0 if self.squad_role == "BRAVO" else 1.0
                flank_pt = est_pos + side * (145.0 * flank_sign) - aim_dir * 60.0
                to_flank = flank_pt - self.npc.position
                f_dist = max(float(np.linalg.norm(to_flank)), 1e-5)
                desired_vel = est_vel + (to_flank / f_dist) * 44.0
            else: 
                jink = side * (42.0 if np.sin(self.maneuver_clock * 4.0) > 0 else -42.0)
                desired_vel = est_vel - aim_dir * 28.0 + jink + ortho_up * 18.0

            align_fire = float(np.dot(cur_fwd, aim_dir))
            if (
                fuzzy["occluded"] < 0.5
                and self.belief.confidence > 0.6
                and fuzzy["dist"] < 460.0
                and align_fire > 0.93
            ):
                firing_weapons = True

        elif self.macro_state == "EVADE_AND_RECOVER":
            away = self.npc.position - est_pos
            a_norm = max(float(np.linalg.norm(away)), 1e-5)
            away_dir = away / a_norm
            if planets:
                nearest_p = min(planets, key=lambda p: float(np.linalg.norm(p.position - self.npc.position)))
                p_dist = float(np.linalg.norm(nearest_p.position - self.npc.position))
                if p_dist < 450.0:
                    self.sub_state = "PLANETARY_OCCLUSION_BREAK"
                    p_from_player = nearest_p.position - est_pos
                    p_norm = max(float(np.linalg.norm(p_from_player)), 1e-5)
                    shadow_pt = nearest_p.position + (p_from_player / p_norm) * (nearest_p.surface_radius + 26.0)
                    to_shadow = shadow_pt - self.npc.position
                    s_dist = max(float(np.linalg.norm(to_shadow)), 1e-5)
                    desired_vel = nearest_p.velocity + (to_shadow / s_dist) * 52.0
                else:
                    self.sub_state = "GRAVITY_WELL_SLINGSHOT"
                    desired_vel = away_dir * 58.0
            else:
                self.sub_state = "THERMAL_VENT_DRIFT"
                desired_vel = away_dir * 45.0
        desired_vel += self._compute_obstacle_avoidance(planets, asteroids)
        thrusting = self._fly_toward_velocity(desired_vel, dt)
        self.npc.step(
            dt=dt,
            movement=thrusting,
            planets=planets,
            asteroids=None,
            gravity_bodies=gravity_bodies,
            G=G,
            ship_radius=1.4,
        )
        return firing_weapons
