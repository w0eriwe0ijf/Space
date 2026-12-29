from pathlib import Path
import sys

# Scan parent "new files" directory so sibling folders are importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
for folder in PROJECT_ROOT.rglob("*"):
    if folder.is_dir() and str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np
import pygame as pg

from Asteroid import Asteroid
from CameraControls import CameraController
from CelestialBody import CelestialBody
from HUD import HUDOverlay
from NPC_Sprite import NPC_Sprite
from Planet import Planet
from GuardAI import GuardBrain
from Renderer import Renderer
from Star import Star
from UniverseSetup import build_universe
from AdvancedPhysics import *

from Weapons import WeaponSystem



WARP_KEYS = (
    pg.K_1, pg.K_2, pg.K_3, pg.K_4, pg.K_5, pg.K_6,
    pg.K_7, pg.K_8, pg.K_9, pg.K_0, pg.K_MINUS, pg.K_EQUALS,
)

def step_asteroids_vectorized(
    asteroids: list[Asteroid],
    massive_bodies: list[CelestialBody],
    dt: float,
    G: float = 1.0,
    softening: float = 1.5,
):
    """Vectorized leapfrog N-body gravity + spin step for zero-mass asteroids."""
    if not asteroids or dt <= 0.0:
        return

    n_ast = len(asteroids)
    ast_pos = np.empty((n_ast, 3), dtype=np.float64)
    ast_vel = np.empty((n_ast, 3), dtype=np.float64)
    for i, a in enumerate(asteroids):
        ast_pos[i] = a.position
        ast_vel[i] = a.velocity

    if massive_bodies:
        m_pos = np.array([b.position for b in massive_bodies], dtype=np.float64)
        m_gm = np.array([G * b.gravity_mass for b in massive_bodies], dtype=np.float64)
        soft_sq = softening * softening

        diff = m_pos[None, :, :] - ast_pos[:, None, :]
        dist_sq = np.einsum("ijk,ijk->ij", diff, diff) + soft_sq
        inv_dist3 = dist_sq ** (-1.5)
        accel = np.einsum("ij,ijk->ik", inv_dist3 * m_gm[None, :], diff)
        ast_vel += accel * dt

    ast_pos += ast_vel * dt

    for i, a in enumerate(asteroids):
        a.step_spin(dt)
        a.position = ast_pos[i]
        a.velocity = ast_vel[i]

def resolve_massive_vs_asteroids(
    massive_bodies: list[CelestialBody],
    asteroids: list[Asteroid],
) -> list[Asteroid]:
    """Fast vectorized broad-phase filter so asteroids only collide against stars/planets."""
    if not asteroids or not massive_bodies:
        return asteroids

    n_ast = len(asteroids)
    ast_pos = np.array([a.position for a in asteroids], dtype=np.float64)
    ast_rad = np.array([a.surface_radius for a in asteroids], dtype=np.float64)

    absorbed = np.zeros(n_ast, dtype=bool)
    for big in massive_bodies:
        diff = ast_pos - big.position[None, :]
        dist_sq = np.einsum("ij,ij->i", diff, diff)
        min_r = big.surface_radius + ast_rad
        hits = (~absorbed) & (dist_sq < min_r * min_r)
        if np.any(hits):
            for idx in np.flatnonzero(hits):
                small = asteroids[idx]
                if not big.is_static and big.gravity_mass > 0.0 and small.gravity_mass > 0.0:
                    new_mass = big.gravity_mass + small.gravity_mass
                    big.velocity = (
                        big.velocity * big.gravity_mass + small.velocity * small.gravity_mass
                    ) / new_mass
                    big.gravity_mass = new_mass
            absorbed |= hits

    if not np.any(absorbed):
        return asteroids
    return [a for i, a in enumerate(asteroids) if not absorbed[i]]

def main():
    G = 1.0
    pg.init()
    info = pg.display.Info()
    screen_w = info.current_w if info.current_w > 0 else 1440
    screen_h = info.current_h if info.current_h > 0 else 840

    renderer = Renderer(
        width=screen_w,
        height=screen_h,
        fov_deg=60.0,
        near=0.25,
        far=120000.0,
        title="SPACE IS HARD BRUV — 24-System Interstellar Sandbox",
        bloom_strength=0.72,
        exposure=1.18,
    )
    hud = HUDOverlay(renderer)
    universe = build_universe(renderer, G=G)
    weapons = WeaponSystem(renderer, universe.asteroid_variants, G=G)

    massive_bodies = universe.massive_bodies
    live_asteroids = universe.live_asteroids
    player = universe.player
    npcs = universe.npcs

    # Initialize hyper-complex Guard AI squad around starting planet Aurelia
    home_planet = next(
        (b for name, b, _ in universe.named_bodies if name == "AURELIA"),
        universe.warp_destinations[0][1],
    )
    guard_brains = [
        GuardBrain(
            npc,
            home_planet=home_planet,
            patrol_alt=20.0 + i * 5.0,
            phase=i * 2.1,
            callsign=f"GUARD-{i + 1}",
        )
        for i, npc in enumerate(npcs)
    ]

    if hasattr(pg.event, "set_keyboard_grab"):
        pg.event.set_keyboard_grab(False)

    star_to_sector: dict[Star, str] = {
        star: sec_name
        for sec_name, stars_tuple in universe.system_stars.items()
        for star in stars_tuple
    }

    camera = CameraController(player.position + np.array([0.0, 5.0, 15.0]))
    show_trails = True
    show_hud = True
    planet_trails: dict[int, list[np.ndarray]] = {}
    trail_timer = 0.0
    frame_idx = 0
    cached_pred_pts = np.empty((0, 3), dtype=np.float32)
    active_sector_name = universe.warp_destinations[0][0]
    rng = np.random.default_rng(42)

    def warp_to_system(sys_idx: int):
        nonlocal active_sector_name, cached_pred_pts
        if sys_idx < 0 or sys_idx >= len(universe.warp_destinations):
            return
        sec_name, target_planet, alt = universe.warp_destinations[sys_idx]
        if target_planet not in massive_bodies:
            return
        active_sector_name = sec_name
        NPC_Sprite.spawn_in_orbit(player, target_planet, altitude=alt, angle_rad=0.25, inclination_rad=0.1, G=G)
        player.heat = 0.0
        player.overheat_cooldown_timer = 0.0
        player.recenter_stick()

        for i, brain in enumerate(guard_brains):
            NPC_Sprite.spawn_in_orbit(
                brain.npc,
                target_planet,
                altitude=alt + 3.0 + i * 3.5,
                angle_rad=0.35 + i * 0.12,
                inclination_rad=0.1,
                G=G,
            )
            brain.home_planet = target_planet
            brain.macro_state = "PATROL"
            brain.alert_level = 0.0
            brain.belief.confidence = 0.0
            brain.belief.observe_direct(brain.npc.position, brain.npc.velocity, brain.rng)

        camera.cam_pos = player.position - player.get_world_forward() * 14.0 + np.array([0.0, 4.0, 0.0])
        cached_pred_pts = np.empty((0, 3), dtype=np.float32)

    orig_flip = pg.display.flip
    pg.display.flip = lambda: None

    # Share a single per-frame event list so Renderer.render_instanced() cannot drain keyboard events
    frame_events: list[pg.event.Event] = []
    orig_event_get = pg.event.get
    pg.event.get = lambda *args, **kwargs: list(frame_events)

    try:
        running = True
        while running:
            dt = min(renderer.clock.get_time() * 0.001, 0.05)
            if dt <= 0.0:
                dt = 1.0 / 60.0
            frame_idx += 1

            frame_events[:] = orig_event_get()
            for event in frame_events:
                if event.type == pg.QUIT:
                    running = False
                elif event.type == pg.KEYDOWN:
                    if event.key == pg.K_c:
                        camera.cycle_mode()
                    elif event.key == pg.K_ESCAPE:
                        player.set_mouse_capture(not player.mouse_aim_enabled)
                        if hasattr(pg.event, "set_keyboard_grab"):
                            pg.event.set_keyboard_grab(False)
                    elif event.key == pg.K_t:
                        show_trails = not show_trails
                    elif event.key == pg.K_h:
                        show_hud = not show_hud
                    elif event.key == pg.K_m:
                        hud.toggle_radar_mode()
                    elif event.key == pg.K_x:
                        player.recenter_stick()
                    elif event.key in WARP_KEYS:
                        warp_to_system(WARP_KEYS.index(event.key))
                    elif event.key == pg.K_n:
                        cur_idx = next(
                            (i for i, (name, _, _) in enumerate(universe.warp_destinations) if name == active_sector_name),
                            0,
                        )
                        warp_to_system((cur_idx + 1) % len(universe.warp_destinations))
                    elif event.key == pg.K_b:
                        cur_idx = next(
                            (i for i, (name, _, _) in enumerate(universe.warp_destinations) if name == active_sector_name),
                            0,
                        )
                        warp_to_system((cur_idx - 1) % len(universe.warp_destinations))

            if not running:
                break

            keys = pg.key.get_pressed()
            mouse_rel = pg.mouse.get_rel() if player.mouse_aim_enabled else (0.0, 0.0)
            mouse_buttons = pg.mouse.get_pressed(3)

            # 1) Sector-scoped 120 Hz 4th-order Yoshida symplectic N-body + J2 + 1PN relativity
            sector_r2 = 4500.0 * 4500.0
            local_massive = [
                b for b in massive_bodies
                if float(np.dot(b.position - player.position, b.position - player.position)) < sector_r2
            ]
            local_set = set(local_massive)
            distant_massive = [b for b in massive_bodies if b not in local_set]

            local_asteroids = [
                a for a in live_asteroids
                if float(np.dot(a.position - player.position, a.position - player.position)) < sector_r2
            ]
            local_ast_set = set(local_asteroids)
            distant_asteroids = [a for a in live_asteroids if a not in local_ast_set]

            sub_steps = 2
            sub_dt = dt / sub_steps
            for _ in range(sub_steps):
                step_yoshida_nbody_system(local_massive, sub_dt, G=G, softening=1.5)
                step_asteroids_vectorized(local_asteroids, local_massive, sub_dt, G=G, softening=1.5)

            # 2) Resolve tidal breakups & celestial collisions in active sector
            local_massive = CelestialBody.resolve_tidal_breakups(
                local_massive,
                asteroid_cls=Asteroid,
                debris_mesh_variants=universe.asteroid_variants,
                G=G,
                rng=rng,
            )
            local_massive = CelestialBody.resolve_celestial_collisions(
                local_massive,
                asteroid_cls=Asteroid,
                debris_mesh_variants=universe.asteroid_variants,
                G=G,
                rng=rng,
            )

            new_fragments = [b for b in local_massive if isinstance(b, Asteroid)]
            if new_fragments:
                local_asteroids.extend(new_fragments)
                local_massive = [b for b in local_massive if not isinstance(b, Asteroid)]

            local_asteroids = [
                a for a in resolve_massive_vs_asteroids(local_massive, local_asteroids)
                if not getattr(a, "destroyed", False)
            ]

            massive_bodies = local_massive + distant_massive
            live_asteroids = local_asteroids + distant_asteroids

            live_stars = [b for b in massive_bodies if isinstance(b, Star)]
            local_stars = [b for b in local_massive if isinstance(b, Star)]
            live_planets = [b for b in local_massive if isinstance(b, Planet)]
            live_set = set(massive_bodies)

            # 3) Step Player, Aerodynamic Lift/Drag, Radiative Cooling, Weapons & Guard Squad
            near_player_asteroids = [
                a for a in local_asteroids
                if float(np.dot(a.position - player.position, a.position - player.position)) < 2500.0
            ]
            player.step(
                dt=dt,
                keys=keys,
                mouse_rel=mouse_rel,
                planets=live_planets,
                asteroids=near_player_asteroids,
                gravity_bodies=local_massive,
                G=G,
                ship_radius=1.4,
                max_landing_speed=10.0,
            )

            # Angle-of-Attack Lift/Drag, Solar Radiation Pressure & Sutton-Graves Heating
            if player.landed_on is None:
                aero_acc, heat_flux = compute_aero_and_thermal(
                    ship_pos=player.position,
                    ship_vel=player.velocity,
                    ship_fwd=player.get_world_forward(),
                    ship_up=player.rot_mat[:, 1],
                    ship_mass=player.mass,
                    planets=live_planets,
                    stars=local_stars,
                )
                player.velocity += aero_acc * dt
                # Stefan-Boltzmann nonlinear radiative cooling (~ T^4) + convective/stellar influx
                heat_ratio = player.heat / max(player.max_heat, 1.0)
                rad_cooling = 28.0 * (heat_ratio ** 4)
                player.heat = float(np.clip(player.heat + (heat_flux - rad_cooling) * dt, 0.0, player.max_heat))
                if player.heat >= player.max_heat and player.overheat_cooldown_timer <= 0.0:
                    player.overheat_cooldown_timer = player.overheat_cooldown_time

            # Deep-space Hyperdrive Supercruise (Hold Left Shift + Up Arrow when far from planets)
            supercruise_active = False
            if keys[pg.K_LSHIFT] and keys[pg.K_UP] and player.landed_on is None and player.fuel > 0.0:
                nearest_d = min(
                    (float(np.linalg.norm(p.position - player.position)) - p.surface_radius for p in live_planets),
                    default=9999.0,
                )
                if nearest_d > 95.0:
                    supercruise_active = True
                    player.velocity += player.get_world_forward() * (750.0 * dt)

            firing = bool(keys[pg.K_SPACE] or mouse_buttons[0])
            weapons.try_fire(player, dt, firing)

            for brain in guard_brains:
                if brain.npc.hp > 0.0:
                    npc_wants_fire = brain.step(
                        dt=dt,
                        player=player,
                        planets=live_planets,
                        asteroids=near_player_asteroids,
                        gravity_bodies=local_massive,
                        squad=guard_brains,
                        G=G,
                    )
                    weapons.try_npc_fire(brain.npc, dt, npc_wants_fire)

            live_asteroids = weapons.step(dt, live_asteroids, npcs, local_massive, player=player)

            # 4) Update Camera & Active Sector Name
            cam_pos, cam_target, cam_up = camera.update(
                player=player,
                planets=live_planets,
                dt=dt,
                keys=keys,
                mouse_rel=mouse_rel,
                mouse_buttons=mouse_buttons,
            )

            if live_stars:
                nearest_star = min(
                    live_stars, key=lambda s: float(np.linalg.norm(s.position - player.position))
                )
                active_sector_name = star_to_sector.get(nearest_star, active_sector_name)

            # 5) Record Local Planet Orbit Trails
            trail_timer += dt
            if trail_timer >= 0.35:
                trail_timer = 0.0
                for p in live_planets:
                    buf = planet_trails.setdefault(id(p), [])
                    buf.append(p.position.copy())
                    if len(buf) > 120:
                        buf.pop(0)

            # 6) Build Instanced Render Batches
            sorted_stars = sorted(
                live_stars,
                key=lambda s: float(np.dot(s.position - player.position, s.position - player.position)),
            )
            renderer.set_stars(sorted_stars[: Renderer.MAX_STARS])

            solid_batches: dict[int, list[np.ndarray]] = {}
            corona_batches: dict[int, list[np.ndarray]] = {}
            atmo_batches: dict[int, list[np.ndarray]] = {}
            cloud_batches: dict[int, list[np.ndarray]] = {}
            ring_batches: dict[int, list[np.ndarray]] = {}

            def push_mat(bucket: dict[int, list[np.ndarray]], m_id: int, mat: np.ndarray):
                bucket.setdefault(m_id, []).append(mat)

            for s in live_stars:
                mat = Renderer.build_model_matrices(
                    s.position[None, :], scales=s.scale[None, :], rotations_3x3=s.rot_mat[None, :, :]
                )[0]
                push_mat(solid_batches, s.mesh_id, mat)

                c_mesh = universe.star_corona_map.get(id(s), universe.default_corona_mesh)
                for mult in (1.28, 1.62):
                    c_mat = Renderer.build_model_matrices(
                        s.position[None, :],
                        scales=(s.scale * mult)[None, :],
                        rotations_3x3=s.rot_mat[None, :, :],
                    )[0]
                    push_mat(corona_batches, c_mesh, c_mat)

            render_planets = [
                b for b in massive_bodies
                if isinstance(b, Planet)
                and float(np.dot(b.position - player.position, b.position - player.position)) < 28000.0**2
            ]
            for p in render_planets:
                p_mat = Renderer.build_model_matrices(
                    p.position[None, :], scales=p.scale[None, :], rotations_3x3=p.rot_mat[None, :, :]
                )[0]
                push_mat(solid_batches, p.mesh_id, p_mat)

                if p.atmosphere_height > 0.0:
                    a_mesh = universe.planet_atmo_map.get(id(p), universe.default_atmo_mesh)
                    a_scale = np.full((1, 3), p.atmosphere_radius, dtype=np.float32)
                    a_mat = Renderer.build_model_matrices(
                        p.position[None, :], scales=a_scale, rotations_3x3=p.rot_mat[None, :, :]
                    )[0]
                    push_mat(atmo_batches, a_mesh, a_mat)

                c_mesh = universe.planet_cloud_map.get(id(p))
                if c_mesh is not None:
                    c_scale = np.full((1, 3), p.surface_radius * 1.035, dtype=np.float32)
                    c_mat = Renderer.build_model_matrices(
                        p.position[None, :], scales=c_scale, rotations_3x3=p.rot_mat[None, :, :]
                    )[0]
                    push_mat(cloud_batches, c_mesh, c_mat)

                r_mesh = universe.planet_ring_map.get(id(p))
                if r_mesh is not None:
                    push_mat(ring_batches, r_mesh, p_mat)

            ast_by_mesh: dict[int, list[Asteroid]] = {}
            for a in local_asteroids:
                ast_by_mesh.setdefault(a.mesh_id, []).append(a)
            for m_id, group in ast_by_mesh.items():
                pos_arr = np.array([a.position for a in group], dtype=np.float32)
                scl_arr = np.array([a.scale for a in group], dtype=np.float32)
                rot_arr = np.array([a.rot_mat for a in group], dtype=np.float32)
                solid_batches[m_id] = list(Renderer.build_model_matrices(pos_arr, scl_arr, rot_arr))

            live_npcs = [b.npc for b in guard_brains if b.npc.hp > 0.0]
            visible_ships = ([player] if camera.mode != "cockpit" else []) + live_npcs
            if visible_ships:
                s_pos = np.array([s.position for s in visible_ships], dtype=np.float32)
                s_scl = np.array([s.scale for s in visible_ships], dtype=np.float32)
                s_rot = np.array([s.rot_mat for s in visible_ships], dtype=np.float32)
                solid_batches.setdefault(universe.ship_mesh, []).extend(
                    Renderer.build_model_matrices(s_pos, s_scl, s_rot)
                )

            for b_mesh_id, b_mats in weapons.get_render_batches():
                solid_batches.setdefault(b_mesh_id, []).extend(b_mats)

            plume_instances = None
            if keys[pg.K_UP] and player.fuel > 0.0 and player.overheat_cooldown_timer <= 0.0:
                thrust_factor = (3.8 if supercruise_active else 1.6) + min(player.speed * 0.04, 2.2)
                p_pos = np.array([player.position, player.position], dtype=np.float32)
                p_rot = np.array([player.rot_mat, player.rot_mat], dtype=np.float32)
                left_plume = Renderer.build_plume_matrices(
                    p_pos[:1],
                    p_rot[:1],
                    nozzle_local_offset=(-0.75, 0.12, 1.35),
                    exhaust_local_dir=(0.0, 0.0, 1.0),
                    plume_radius=0.45 if supercruise_active else 0.34,
                    plume_lengths=thrust_factor,
                )
                right_plume = Renderer.build_plume_matrices(
                    p_pos[1:],
                    p_rot[1:],
                    nozzle_local_offset=(0.75, 0.12, 1.35),
                    exhaust_local_dir=(0.0, 0.0, 1.0),
                    plume_radius=0.45 if supercruise_active else 0.34,
                    plume_lengths=thrust_factor,
                )
                plume_instances = {universe.plume_mesh: np.concatenate([left_plume, right_plume], axis=0)}

            reentry_pos, reentry_vel, reentry_rad, reentry_heat = [], [], [], []
            for ship in visible_ships:
                if ship.current_atmo_heat_mult > 1.35:
                    reentry_pos.append(ship.position)
                    reentry_vel.append(ship.velocity)
                    reentry_rad.append(1.55)
                    reentry_heat.append(ship.current_atmo_heat_mult)

            atmo_planets = [p for p in live_planets if p.atmosphere_height > 0.0]
            for a in local_asteroids:
                for p in atmo_planets:
                    r_limit = p.atmosphere_radius + a.surface_radius
                    d_vec = a.position - p.position
                    if float(np.dot(d_vec, d_vec)) < r_limit * r_limit:
                        _, dens, r_spd = p.sample_atmosphere(a.position, a.velocity)
                        if dens > 0.05 and r_spd > 8.0:
                            reentry_pos.append(a.position)
                            reentry_vel.append(a.velocity)
                            reentry_rad.append(a.surface_radius)
                            reentry_heat.append(1.0 + dens * (r_spd**2) * 0.04)
                            break

            reentry_instances = None
            if reentry_pos:
                reentry_instances = {
                    universe.reentry_mesh: Renderer.build_velocity_aligned_matrices(
                        np.array(reentry_pos, dtype=np.float32),
                        np.array(reentry_vel, dtype=np.float32),
                        np.array(reentry_rad, dtype=np.float32),
                        np.array(reentry_heat, dtype=np.float32),
                    )
                }

            orbit_trails = []
            if show_trails:
                for p in live_planets:
                    pts = planet_trails.get(id(p))
                    if pts and len(pts) >= 2:
                        orbit_trails.append((pts, (0.45, 0.72, 0.95)))

                if frame_idx % 3 == 1:
                    cached_pred_pts = Renderer.predict_trajectory(
                        start_pos=player.position,
                        start_vel=player.velocity,
                        attractors=local_massive,
                        steps=90,
                        step_dt=0.5,
                        G=G,
                    )
                if len(cached_pred_pts) >= 2:
                    orbit_trails.append((cached_pred_pts, (0.25, 1.0, 0.65)))

            def pack(bucket: dict[int, list[np.ndarray]]) -> dict[int, np.ndarray] | None:
                return {k: np.asarray(v, dtype=np.float32) for k, v in bucket.items() if v} or None

            fps_now = renderer.clock.get_fps()
            pg.display.set_caption(
                f"SPACE IS HARD BRUV | {active_sector_name} [1-=/N/B Warp] | "
                f"FPS: {fps_now:.0f} | Cam: {camera.mode.upper()} [C]"
            )

            running = renderer.render_instanced(
                camera_pos=cam_pos,
                instances_by_mesh=pack(solid_batches) or {},
                atmosphere_instances=pack(atmo_batches),
                corona_instances=pack(corona_batches),
                ring_instances=pack(ring_batches),
                cloud_instances=pack(cloud_batches),
                reentry_instances=reentry_instances,
                plume_instances=plume_instances,
                emissive_mesh_ids=universe.emissive_mesh_ids | {weapons.bolt_mesh, weapons.enemy_bolt_mesh},
                orbit_trails=orbit_trails,
                camera_target=cam_target,
                up=cam_up,
                fps=60,
            )

            if running and show_hud:
                live_catalog = [(name, body, col) for (name, body, col) in universe.named_bodies if body in live_set]
                local_targets = [
                    (name, body, col)
                    for (name, body, col) in live_catalog
                    if isinstance(body, Star)
                    or float(np.dot(body.position - player.position, body.position - player.position)) < 2500.0**2
                ]

                guard_targets = []
                for b in guard_brains:
                    if b.npc.hp <= 0.0:
                        continue
                    if b.macro_state == "COMBAT":
                        g_col = (255, 85, 85)
                    elif b.macro_state == "INVESTIGATE":
                        g_col = (255, 200, 90)
                    elif b.macro_state == "EVADE_AND_RECOVER":
                        g_col = (195, 130, 255)
                    else:
                        g_col = (120, 255, 175)
                    guard_targets.append((f"{b.callsign} [{b.squad_role}:{b.sub_state}]", b.npc, g_col))

                hud_targets = [*local_targets, *guard_targets]
                hud.draw(
                    player=player,
                    planets=live_planets,
                    targets=hud_targets,
                    all_bodies=live_catalog,
                    npcs=live_npcs,
                    asteroids=local_asteroids,
                    cam_pos=cam_pos,
                    cam_target=cam_target,
                    cam_up=cam_up,
                    camera_mode=camera.mode,
                    sector_name=active_sector_name,
                    fps=fps_now,
                    weapons=weapons,
                )

            orig_flip()

    finally:
        pg.event.get = orig_event_get
        pg.display.flip = orig_flip
        hud.release()
        renderer.close()

if __name__ == "__main__":
    main()
