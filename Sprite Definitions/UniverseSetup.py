from dataclasses import dataclass
import numpy as np

from Asteroid import Asteroid
from AsteroidBelt import AsteroidBelt
from CelestialBody import CelestialBody
from NPC_Sprite import NPC_Sprite
from Planet import Planet
from Player import Player
from Renderer import Renderer
from Star import Star
from UniverseAssets import build_mesh_bank


@dataclass
class UniverseData:
    massive_bodies: list[CelestialBody]
    live_asteroids: list[Asteroid]
    named_bodies: list[tuple[str, CelestialBody, tuple[int, int, int]]]
    warp_destinations: list[tuple[str, Planet, float]]
    system_stars: dict[str, tuple[Star, ...]]
    player: Player
    npcs: list[NPC_Sprite]
    ship_mesh: int
    plume_mesh: int
    reentry_mesh: int
    emissive_mesh_ids: set[int]
    star_corona_map: dict[int, int]
    planet_atmo_map: dict[int, int]
    planet_cloud_map: dict[int, int]
    planet_ring_map: dict[int, int]
    default_corona_mesh: int
    default_atmo_mesh: int
    asteroid_variants: list[tuple[np.ndarray, np.ndarray, object, int]]


def build_universe(renderer: Renderer, G: float = 1.0) -> UniverseData:
    """Constructs 24 distinct star systems spanning an 85,000-unit interstellar map."""
    m = build_mesh_bank(renderer)

    star_corona_map: dict[int, int] = {}
    planet_atmo_map: dict[int, int] = {}
    planet_cloud_map: dict[int, int] = {}
    planet_ring_map: dict[int, int] = {}

    named_bodies: list[tuple[str, CelestialBody, tuple[int, int, int]]] = []
    massive_bodies: list[CelestialBody] = []
    live_asteroids: list[Asteroid] = []
    warp_destinations: list[tuple[str, Planet, float]] = []
    system_stars: dict[str, tuple[Star, ...]] = {}

    def make_barycenter(origin: np.ndarray, total_mass: float) -> CelestialBody:
        return CelestialBody(
            m.star_blue_v,
            m.star_blue_f,
            None,
            m.star_blue_mesh,
            spin_speed=0.0,
            surface_radius=1.0,
            gravity_mass=total_mass,
            G=G,
            position=origin,
            velocity=(0.0, 0.0, 0.0),
        )

    def add_single_star_system(
        sys_name: str,
        origin: tuple[float, float, float],
        star_cfg: tuple,
        planets_cfg: list[dict],
        belt_cfg: tuple[float, float, int, int] | None = None,
        warp_planet_idx: int = 0,
    ):
        orig_arr = np.array(origin, dtype=np.float64)
        s_name, sv, sf, smesh, s_rad, s_mass, s_spin, l_col, l_int, c_mesh, hud_col = star_cfg
        star = Star(
            sv,
            sf,
            None,
            smesh,
            spin_speed=s_spin,
            surface_radius=s_rad,
            gravity_mass=s_mass,
            G=G,
            light_color=l_col,
            light_intensity=l_int,
            position=orig_arr,
            velocity=(0.0, 0.0, 0.0),
            scale=(s_rad, s_rad, s_rad),
        )
        star_corona_map[id(star)] = c_mesh

        sys_bodies: list[CelestialBody] = [star]
        named_bodies.append((s_name, star, hud_col))
        created_planets: list[Planet] = []

        for p_idx, pcfg in enumerate(planets_cfg):
            parent = created_planets[pcfg["parent_idx"]] if "parent_idx" in pcfg else star
            rad = pcfg["radius"]
            planet = Planet(
                pcfg["v"],
                pcfg["f"],
                None,
                pcfg["mesh"],
                spin_speed=pcfg.get("spin", 0.16),
                surface_radius=rad,
                gravity_mass=pcfg["mass"],
                G=G,
                atmosphere_height=pcfg.get("atmo_h", 0.0),
                atmosphere_density=pcfg.get("atmo_d", 1.0),
                landable=pcfg.get("landable", True),
                seed=pcfg.get("seed", 100 + p_idx),
                sea_level=pcfg.get("sea", -0.05),
                height_scale=pcfg.get("h_scale", 0.06),
                noise_frequency=pcfg.get("freq", 2.2),
                noise_octaves=4,
                axial_tilt_rad=pcfg.get("tilt", 0.2),
                orbit_parent=parent,
                orbit_radius=pcfg["orbit_r"],
                orbit_inclination_rad=pcfg.get("inc", 0.03),
                initial_orbit_angle=pcfg.get("angle", p_idx * 1.3),
                scale=(rad, rad, rad),
            )
            if "atmo_mesh" in pcfg:
                planet_atmo_map[id(planet)] = pcfg["atmo_mesh"]
            if "cloud_mesh" in pcfg:
                planet_cloud_map[id(planet)] = pcfg["cloud_mesh"]
            if "ring_mesh" in pcfg:
                planet_ring_map[id(planet)] = pcfg["ring_mesh"]

            sys_bodies.append(planet)
            created_planets.append(planet)
            named_bodies.append((pcfg["name"], planet, pcfg.get("hud_col", (150, 210, 255))))

        if belt_cfg is not None:
            b_in, b_out, b_cnt, b_seed = belt_cfg
            belt = AsteroidBelt(
                star,
                inner_radius=b_in,
                outer_radius=b_out,
                count=b_cnt,
                mesh_variants=m.asteroid_variants,
                G=G,
                inclination_spread=0.06,
                eccentricity_spread=0.07,
                min_scale=0.5,
                max_scale=1.9,
                seed=b_seed,
            )
            live_asteroids.extend(belt.asteroids)

        CelestialBody.stabilize_barycenter(sys_bodies)
        massive_bodies.extend(sys_bodies)
        system_stars[sys_name] = (star,)
        target_p = created_planets[min(warp_planet_idx, len(created_planets) - 1)]
        warp_destinations.append((sys_name, target_p, 16.0))

    # =========================================================================
    # CORE 12 STAR SYSTEMS
    # =========================================================================
    sys1_origin = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    m1_a, m1_b, sep1 = 5.5e5, 2.8e5, 115.0
    r1_a = sep1 * (m1_b / (m1_a + m1_b))
    r1_b = sep1 * (m1_a / (m1_a + m1_b))
    w1 = np.sqrt(G * (m1_a + m1_b) / (sep1**3))

    solara = Star(
        m.star_blue_v, m.star_blue_f, None, m.star_blue_mesh, 0.08, 24.0, m1_a, G,
        (0.82, 0.92, 1.0), 1.25,
        position=sys1_origin + np.array([-r1_a, 0.0, 0.0]),
        velocity=(0.0, 0.0, -w1 * r1_a),
        scale=(24.0, 24.0, 24.0),
    )
    ignis = Star(
        m.star_gold_v, m.star_gold_f, None, m.star_gold_mesh, 0.12, 17.0, m1_b, G,
        (1.0, 0.74, 0.44), 1.05,
        position=sys1_origin + np.array([r1_b, 0.0, 0.0]),
        velocity=(0.0, 0.0, w1 * r1_b),
        scale=(17.0, 17.0, 17.0),
    )
    star_corona_map.update({id(solara): m.corona_blue_mesh, id(ignis): m.corona_gold_mesh})
    bary1 = make_barycenter(sys1_origin, m1_a + m1_b)

    pyros = Planet(m.lava_v, m.lava_f, None, m.lava_mesh, 0.18, 11.0, 6.0e3, G, 1.5, 0.35, True, 19, -0.9, 0.08, 3.1, 4, 0.08, bary1, 235.0, None, 0.04, 0.8, scale=(11.0, 11.0, 11.0))
    aurelia = Planet(m.terra_v, m.terra_f, None, m.terra_mesh, 0.14, 22.0, 2.6e4, G, 4.8, 1.0, True, 42, -0.04, 0.065, 2.3, 5, 0.38, bary1, 440.0, None, 0.02, 0.25, scale=(22.0, 22.0, 22.0))
    selene = Planet(m.moon_v, m.moon_f, None, m.moon_mesh, 0.22, 4.8, 9.5e2, G, 0.0, 0.0, True, 303, -1.0, 0.07, 2.8, 4, 0.0, aurelia, 54.0, None, 0.09, 1.4, scale=(4.8, 4.8, 4.8))
    vespera = Planet(m.gas_gold_v, m.gas_gold_f, None, m.gas_gold_mesh, 0.24, 34.0, 7.5e4, G, 6.5, 1.25, False, 108, -0.65, 0.015, 1.4, 4, 0.44, bary1, 780.0, None, -0.03, 2.35, scale=(34.0, 34.0, 34.0))
    tethys = Planet(m.moon_v, m.moon_f, None, m.moon_mesh, 0.35, 3.6, 4.5e2, G, 0.0, 0.0, True, 409, -1.0, 0.09, 3.0, 3, 0.0, vespera, 102.0, None, 0.03, 0.5, scale=(3.6, 3.6, 3.6))

    planet_atmo_map.update({id(pyros): m.atmo_amber_mesh, id(aurelia): m.atmo_blue_mesh, id(vespera): m.atmo_amber_mesh})
    planet_cloud_map.update({id(aurelia): m.cloud_white_mesh, id(vespera): m.cloud_amber_mesh})
    planet_ring_map[id(vespera)] = m.ring_gold_mesh

    live_asteroids.extend(AsteroidBelt(bary1, 555.0, 655.0, 60, m.asteroid_variants, G, seed=2026).asteroids)
    sys1_bodies = [solara, ignis, pyros, aurelia, selene, vespera, tethys]
    CelestialBody.stabilize_barycenter(sys1_bodies)
    massive_bodies.extend(sys1_bodies)
    named_bodies.extend([
        ("SOLARA", solara, (150, 210, 255)),
        ("IGNIS", ignis, (255, 185, 100)),
        ("PYROS", pyros, (255, 130, 95)),
        ("AURELIA", aurelia, (95, 210, 255)),
        ("SELENE", selene, (200, 205, 215)),
        ("VESPERA", vespera, (245, 205, 145)),
        ("TETHYS", tethys, (190, 195, 205)),
    ])
    system_stars["01: Solara-Ignis Binary"] = (solara, ignis)
    warp_destinations.append(("01: Solara-Ignis Binary", aurelia, 16.0))

    add_single_star_system(
        "02: Nyx Pulsar",
        (9500.0, 650.0, -8200.0),
        ("NYX PULSAR", m.star_pulsar_v, m.star_pulsar_f, m.star_pulsar_mesh, 6.5, 9.5e5, 2.85, (0.76, 0.62, 1.0), 1.45, m.corona_pulsar_mesh, (195, 145, 255)),
        [
            {"name": "STYX", "v": m.lava_v, "f": m.lava_f, "mesh": m.lava_mesh, "radius": 9.5, "mass": 1.4e4, "orbit_r": 145.0, "spin": 0.45, "hud_col": (165, 155, 210)},
            {"name": "EREBUS", "v": m.violet_v, "f": m.violet_f, "mesh": m.violet_mesh, "radius": 19.5, "mass": 3.2e4, "orbit_r": 310.0, "atmo_h": 6.2, "atmo_d": 1.45, "atmo_mesh": m.atmo_violet_mesh, "hud_col": (145, 115, 245)},
        ],
        belt_cfg=(390.0, 470.0, 35, 3033),
        warp_planet_idx=1,
    )

    add_single_star_system(
        "03: Hyperion Supergiant",
        (-11200.0, -700.0, -9600.0),
        ("HYPERION", m.star_hyper_v, m.star_hyper_f, m.star_hyper_mesh, 52.0, 1.45e6, 0.04, (0.75, 0.90, 1.0), 1.55, m.corona_blue_mesh, (140, 205, 255)),
        [
            {"name": "HELIOS", "v": m.terra_v, "f": m.terra_f, "mesh": m.terra_mesh, "radius": 26.0, "mass": 3.8e4, "orbit_r": 460.0, "atmo_h": 5.5, "atmo_mesh": m.atmo_blue_mesh, "cloud_mesh": m.cloud_white_mesh, "hud_col": (110, 215, 245)},
            {"name": "KRONOS", "v": m.gas_blue_v, "f": m.gas_blue_f, "mesh": m.gas_blue_mesh, "radius": 44.0, "mass": 1.1e5, "orbit_r": 860.0, "landable": False, "tilt": 0.48, "atmo_h": 8.0, "atmo_mesh": m.atmo_blue_mesh, "cloud_mesh": m.cloud_white_mesh, "ring_mesh": m.ring_ice_mesh, "hud_col": (165, 210, 255)},
            {"name": "RHEA", "parent_idx": 1, "v": m.moon_v, "f": m.moon_f, "mesh": m.moon_mesh, "radius": 6.2, "mass": 1.5e3, "orbit_r": 130.0, "hud_col": (200, 210, 225)},
            {"name": "BOREAS", "v": m.ice_v, "f": m.ice_f, "mesh": m.ice_mesh, "radius": 18.0, "mass": 1.8e4, "orbit_r": 1280.0, "atmo_h": 3.2, "atmo_mesh": m.atmo_blue_mesh, "hud_col": (175, 225, 255)},
        ],
        warp_planet_idx=0,
    )

    sys4_origin = np.array([1800.0, -520.0, 11800.0], dtype=np.float64)
    m4_a, m4_b, m4_c = 3.2e5, 2.6e5, 1.9e5
    sep4_in, sep4_out = 72.0, 360.0
    r4_a = sep4_in * (m4_b / (m4_a + m4_b))
    r4_b = sep4_in * (m4_a / (m4_a + m4_b))
    w4_in = np.sqrt(G * (m4_a + m4_b) / (sep4_in**3))
    w4_out = np.sqrt(G * (m4_a + m4_b + m4_c) / (sep4_out**3))
    r4_cm = sep4_out * (m4_c / (m4_a + m4_b + m4_c))
    r4_c = sep4_out * ((m4_a + m4_b) / (m4_a + m4_b + m4_c))

    valk_a = Star(
        m.star_red_v, m.star_red_f, None, m.star_red_mesh, 0.16, 15.0, m4_a, G,
        (1.0, 0.42, 0.32), 1.1,
        position=sys4_origin + np.array([-r4_cm - r4_a, 0.0, 0.0]),
        velocity=(0.0, 0.0, -w4_out * r4_cm - w4_in * r4_a),
        scale=(15.0, 15.0, 15.0),
    )
    valk_b = Star(
        m.star_red_v, m.star_red_f, None, m.star_red_mesh, 0.19, 13.5, m4_b, G,
        (1.0, 0.52, 0.36), 1.0,
        position=sys4_origin + np.array([-r4_cm + r4_b, 0.0, 0.0]),
        velocity=(0.0, 0.0, -w4_out * r4_cm + w4_in * r4_b),
        scale=(13.5, 13.5, 13.5),
    )
    valk_c = Star(
        m.star_gold_v, m.star_gold_f, None, m.star_gold_mesh, 0.14, 12.0, m4_c, G,
        (1.0, 0.68, 0.42), 0.95,
        position=sys4_origin + np.array([r4_c, 0.0, 0.0]),
        velocity=(0.0, 0.0, w4_out * r4_c),
        scale=(12.0, 12.0, 12.0),
    )
    star_corona_map.update({id(valk_a): m.corona_red_mesh, id(valk_b): m.corona_red_mesh, id(valk_c): m.corona_gold_mesh})
    bary4 = make_barycenter(sys4_origin, m4_a + m4_b + m4_c)

    oakhaven = Planet(m.terra_v, m.terra_f, None, m.terra_mesh, 0.15, 20.0, 2.4e4, G, 4.5, 1.05, True, 702, -0.02, 0.06, 2.4, 5, 0.31, bary4, 580.0, None, 0.05, 1.6, scale=(20.0, 20.0, 20.0))
    cinder = Planet(m.lava_v, m.lava_f, None, m.lava_mesh, 0.24, 14.0, 1.2e4, G, 2.2, 0.6, True, 701, -0.85, 0.085, 3.2, 4, 0.0, bary4, 820.0, None, -0.07, 4.1, scale=(14.0, 14.0, 14.0))
    planet_atmo_map.update({id(oakhaven): m.atmo_crimson_mesh, id(cinder): m.atmo_crimson_mesh})
    planet_cloud_map[id(oakhaven)] = m.cloud_amber_mesh

    live_asteroids.extend(AsteroidBelt(bary4, 660.0, 745.0, 35, m.asteroid_variants, G, seed=4044).asteroids)
    sys4_bodies = [valk_a, valk_b, valk_c, oakhaven, cinder]
    CelestialBody.stabilize_barycenter(sys4_bodies)
    massive_bodies.extend(sys4_bodies)
    named_bodies.extend([
        ("VALKYRIE-A", valk_a, (255, 105, 85)),
        ("VALKYRIE-B", valk_b, (255, 125, 95)),
        ("VALKYRIE-C", valk_c, (255, 180, 105)),
        ("OAKHAVEN", oakhaven, (255, 155, 120)),
        ("CINDER", cinder, (255, 110, 75)),
    ])
    system_stars["04: Valkyrie Red Trinary"] = (valk_a, valk_b, valk_c)
    warp_destinations.append(("04: Valkyrie Red Trinary", oakhaven, 18.0))

    add_single_star_system(
        "05: Tartarus Red Giant",
        (14500.0, -450.0, 5600.0),
        ("TARTARUS", m.star_red_v, m.star_red_f, m.star_red_mesh, 46.0, 9.2e5, 0.05, (1.0, 0.45, 0.30), 1.35, m.corona_red_mesh, (255, 115, 85)),
        [
            {"name": "CHARON", "v": m.lava_v, "f": m.lava_f, "mesh": m.lava_mesh, "radius": 13.0, "mass": 1.1e4, "orbit_r": 260.0, "atmo_h": 2.0, "atmo_mesh": m.atmo_crimson_mesh, "hud_col": (255, 130, 95)},
            {"name": "PHLEGETHON", "v": m.gas_red_v, "f": m.gas_red_f, "mesh": m.gas_red_mesh, "radius": 31.0, "mass": 6.8e4, "orbit_r": 560.0, "landable": False, "tilt": 0.35, "atmo_h": 6.0, "atmo_mesh": m.atmo_crimson_mesh, "ring_mesh": m.ring_crimson_mesh, "hud_col": (255, 165, 135)},
        ],
        warp_planet_idx=0,
    )

    add_single_star_system(
        "06: Zephyr Emerald",
        (-13800.0, 780.0, 6400.0),
        ("ZEPHYR", m.star_emerald_v, m.star_emerald_f, m.star_emerald_mesh, 22.0, 6.4e5, 0.14, (0.55, 1.0, 0.78), 1.3, m.corona_emerald_mesh, (115, 255, 195)),
        [
            {"name": "VERDANT", "v": m.emerald_v, "f": m.emerald_f, "mesh": m.emerald_mesh, "radius": 21.0, "mass": 2.5e4, "orbit_r": 360.0, "atmo_h": 4.8, "atmo_mesh": m.atmo_emerald_mesh, "cloud_mesh": m.cloud_white_mesh, "hud_col": (115, 255, 185)},
            {"name": "SYLPH", "parent_idx": 0, "v": m.moon_v, "f": m.moon_f, "mesh": m.moon_mesh, "radius": 4.2, "mass": 7.5e2, "orbit_r": 52.0, "hud_col": (195, 235, 215)},
            {"name": "GLADE", "v": m.terra_v, "f": m.terra_f, "mesh": m.terra_mesh, "radius": 16.5, "mass": 1.7e4, "orbit_r": 620.0, "atmo_h": 3.8, "atmo_mesh": m.atmo_emerald_mesh, "hud_col": (135, 235, 175)},
        ],
        belt_cfg=(450.0, 520.0, 35, 6066),
        warp_planet_idx=0,
    )

    sys7_origin = np.array([6800.0, 920.0, 16800.0], dtype=np.float64)
    m7, sep7 = 4.2e5, 95.0
    r7 = sep7 * 0.5
    w7 = np.sqrt(G * (2.0 * m7) / (sep7**3))

    janus_a = Star(
        m.star_gold_v, m.star_gold_f, None, m.star_gold_mesh, 0.14, 19.0, m7, G,
        (1.0, 0.85, 0.52), 1.15,
        position=sys7_origin + np.array([-r7, 0.0, 0.0]),
        velocity=(0.0, 0.0, -w7 * r7),
        scale=(19.0, 19.0, 19.0),
    )
    janus_b = Star(
        m.star_gold_v, m.star_gold_f, None, m.star_gold_mesh, 0.14, 19.0, m7, G,
        (1.0, 0.80, 0.48), 1.15,
        position=sys7_origin + np.array([r7, 0.0, 0.0]),
        velocity=(0.0, 0.0, w7 * r7),
        scale=(19.0, 19.0, 19.0),
    )
    star_corona_map.update({id(janus_a): m.corona_gold_mesh, id(janus_b): m.corona_gold_mesh})
    bary7 = make_barycenter(sys7_origin, 2.0 * m7)

    aether = Planet(m.gas_gold_v, m.gas_gold_f, None, m.gas_gold_mesh, 0.22, 29.0, 6.2e4, G, 5.5, 1.1, False, 707, -0.65, 0.015, 1.4, 4, 0.42, bary7, 450.0, None, 0.03, 0.7, scale=(29.0, 29.0, 29.0))
    caliban = Planet(m.ice_v, m.ice_f, None, m.ice_mesh, 0.17, 15.0, 1.5e4, G, 3.0, 0.8, True, 708, 0.35, 0.06, 2.4, 4, 0.15, bary7, 730.0, None, -0.04, 2.9, scale=(15.0, 15.0, 15.0))
    planet_atmo_map.update({id(aether): m.atmo_amber_mesh, id(caliban): m.atmo_blue_mesh})
    planet_ring_map[id(aether)] = m.ring_gold_mesh

    sys7_bodies = [janus_a, janus_b, aether, caliban]
    CelestialBody.stabilize_barycenter(sys7_bodies)
    massive_bodies.extend(sys7_bodies)
    named_bodies.extend([
        ("JANUS-A", janus_a, (255, 205, 115)),
        ("JANUS-B", janus_b, (255, 195, 105)),
        ("AETHER", aether, (245, 210, 145)),
        ("CALIBAN", caliban, (175, 215, 245)),
    ])
    system_stars["07: Janus Twin Binary"] = (janus_a, janus_b)
    warp_destinations.append(("07: Janus Twin Binary", caliban, 16.0))

    add_single_star_system(
        "08: Chronos White Dwarf",
        (-6400.0, -880.0, 17200.0),
        ("CHRONOS", m.star_white_v, m.star_white_f, m.star_white_mesh, 7.5, 7.8e5, 0.95, (0.92, 0.96, 1.0), 1.5, m.corona_blue_mesh, (235, 245, 255)),
        [
            {"name": "NIFLHEIM", "v": m.ice_v, "f": m.ice_f, "mesh": m.ice_mesh, "radius": 18.5, "mass": 2.1e4, "orbit_r": 270.0, "atmo_h": 3.8, "atmo_mesh": m.atmo_blue_mesh, "hud_col": (185, 225, 255)},
            {"name": "SHARD", "v": m.moon_v, "f": m.moon_f, "mesh": m.moon_mesh, "radius": 8.0, "mass": 4.2e3, "orbit_r": 460.0, "inc": 0.14, "hud_col": (205, 215, 225)},
        ],
        belt_cfg=(160.0, 225.0, 35, 8088),
        warp_planet_idx=0,
    )

    add_single_star_system(
        "09: Aegis Turquoise",
        (18400.0, 610.0, -4800.0),
        ("AEGIS", m.star_blue_v, m.star_blue_f, m.star_blue_mesh, 26.0, 7.2e5, 0.11, (0.68, 0.95, 1.0), 1.35, m.corona_blue_mesh, (135, 225, 255)),
        [
            {"name": "VULCAN", "v": m.lava_v, "f": m.lava_f, "mesh": m.lava_mesh, "radius": 12.5, "mass": 9.5e3, "orbit_r": 240.0, "atmo_h": 2.0, "atmo_mesh": m.atmo_amber_mesh, "hud_col": (255, 145, 95)},
            {"name": "TEMPEST", "v": m.gas_blue_v, "f": m.gas_blue_f, "mesh": m.gas_blue_mesh, "radius": 33.0, "mass": 7.2e4, "orbit_r": 540.0, "landable": False, "tilt": 0.72, "atmo_h": 6.5, "atmo_mesh": m.atmo_blue_mesh, "cloud_mesh": m.cloud_white_mesh, "ring_mesh": m.ring_ice_mesh, "hud_col": (145, 210, 255)},
        ],
        warp_planet_idx=0,
    )

    add_single_star_system(
        "10: Mirage Amber",
        (-18800.0, 490.0, -3900.0),
        ("MIRAGE STAR", m.star_gold_v, m.star_gold_f, m.star_gold_mesh, 20.0, 5.8e5, 0.13, (1.0, 0.78, 0.45), 1.25, m.corona_gold_mesh, (255, 190, 105)),
        [
            {"name": "OASIS", "v": m.terra_v, "f": m.terra_f, "mesh": m.terra_mesh, "radius": 19.5, "mass": 2.2e4, "orbit_r": 350.0, "atmo_h": 4.4, "atmo_mesh": m.atmo_blue_mesh, "cloud_mesh": m.cloud_white_mesh, "hud_col": (110, 215, 255)},
            {"name": "DUNE", "v": m.gas_gold_v, "f": m.gas_gold_f, "mesh": m.gas_gold_mesh, "radius": 27.0, "mass": 5.4e4, "orbit_r": 640.0, "landable": False, "tilt": 0.28, "atmo_h": 5.0, "atmo_mesh": m.atmo_amber_mesh, "ring_mesh": m.ring_gold_mesh, "hud_col": (245, 200, 135)},
        ],
        warp_planet_idx=0,
    )

    add_single_star_system(
        "11: Obsidian Magnetar",
        (3200.0, 1180.0, -18600.0),
        ("OBSIDIAN", m.star_pulsar_v, m.star_pulsar_f, m.star_pulsar_mesh, 8.0, 1.1e6, 2.2, (0.65, 0.52, 1.0), 1.4, m.corona_pulsar_mesh, (180, 130, 255)),
        [
            {"name": "UMBRA", "v": m.violet_v, "f": m.violet_f, "mesh": m.violet_mesh, "radius": 15.0, "mass": 1.9e4, "orbit_r": 230.0, "atmo_h": 4.0, "atmo_mesh": m.atmo_violet_mesh, "hud_col": (165, 135, 255)},
            {"name": "NOCTIS", "v": m.ice_v, "f": m.ice_f, "mesh": m.ice_mesh, "radius": 21.0, "mass": 2.8e4, "orbit_r": 450.0, "atmo_h": 4.5, "atmo_mesh": m.atmo_violet_mesh, "hud_col": (155, 145, 235)},
        ],
        warp_planet_idx=0,
    )

    add_single_star_system(
        "12: Elysium Paradise",
        (-2900.0, -960.0, -19200.0),
        ("ELYSIUM STAR", m.star_white_v, m.star_white_f, m.star_white_mesh, 25.0, 6.9e5, 0.10, (0.98, 0.96, 0.88), 1.35, m.corona_gold_mesh, (255, 240, 195)),
        [
            {"name": "ELYSIUM", "v": m.terra_v, "f": m.terra_f, "mesh": m.terra_mesh, "radius": 21.5, "mass": 2.5e4, "orbit_r": 380.0, "atmo_h": 4.8, "atmo_mesh": m.atmo_blue_mesh, "cloud_mesh": m.cloud_white_mesh, "hud_col": (105, 215, 255)},
            {"name": "ARCADIA", "v": m.emerald_v, "f": m.emerald_f, "mesh": m.emerald_mesh, "radius": 18.5, "mass": 2.0e4, "orbit_r": 590.0, "atmo_h": 4.2, "atmo_mesh": m.atmo_emerald_mesh, "cloud_mesh": m.cloud_white_mesh, "hud_col": (115, 245, 185)},
            {"name": "NEREUS", "v": m.gas_blue_v, "f": m.gas_blue_f, "mesh": m.gas_blue_mesh, "radius": 32.0, "mass": 6.8e4, "orbit_r": 920.0, "landable": False, "tilt": 0.34, "atmo_h": 6.0, "atmo_mesh": m.atmo_blue_mesh, "ring_mesh": m.ring_ice_mesh, "hud_col": (155, 205, 255)},
        ],
        warp_planet_idx=0,
    )

    # =========================================================================
    # OUTER RIM 12 PROCEDURAL STAR SYSTEMS (Systems 13 to 24 out to ±42,000u)
    # =========================================================================
    outer_specs = [
        ("13: Orion Forge", "ORION", (26500.0, 850.0, 14200.0), "red", 36.0, 8.8e5),
        ("14: Lyra Azure", "LYRA", (-25800.0, -920.0, 15600.0), "blue", 24.0, 7.1e5),
        ("15: Cygnus Rift", "CYGNUS", (27200.0, -1100.0, -16400.0), "pulsar", 7.2, 1.05e6),
        ("16: Andromeda Gate", "ANDROMEDA", (-26800.0, 1250.0, -17100.0), "white", 23.0, 6.7e5),
        ("17: Draco Spire", "DRACO", (11500.0, 1450.0, 29800.0), "gold", 28.0, 7.9e5),
        ("18: Phoenix Corona", "PHOENIX", (-12400.0, -1350.0, 30400.0), "red", 42.0, 9.4e5),
        ("19: Cassiopeia Crown", "CASSIOPEIA", (12800.0, -1550.0, -31200.0), "emerald", 21.0, 6.3e5),
        ("20: Perseus Bastion", "PERSEUS", (-13200.0, 1600.0, -30800.0), "blue", 48.0, 1.35e6),
        ("21: Centauri Frontier", "CENTAURI", (38500.0, 420.0, -2400.0), "gold", 22.0, 6.5e5),
        ("22: Vega Zenith", "VEGA", (-39200.0, -610.0, 3100.0), "white", 27.0, 7.6e5),
        ("23: Altair Reach", "ALTAIR", (2200.0, 1850.0, 41200.0), "emerald", 20.0, 6.1e5),
        ("24: Terminus Void", "TERMINUS", (-1800.0, -1950.0, -41800.0), "pulsar", 6.8, 1.2e6),
    ]

    star_presets = {
        "blue": (m.star_blue_v, m.star_blue_f, m.star_blue_mesh, 0.11, (0.78, 0.92, 1.0), 1.35, m.corona_blue_mesh, (140, 210, 255)),
        "gold": (m.star_gold_v, m.star_gold_f, m.star_gold_mesh, 0.14, (1.0, 0.80, 0.48), 1.25, m.corona_gold_mesh, (255, 195, 110)),
        "red": (m.star_red_v, m.star_red_f, m.star_red_mesh, 0.06, (1.0, 0.45, 0.32), 1.30, m.corona_red_mesh, (255, 110, 85)),
        "pulsar": (m.star_pulsar_v, m.star_pulsar_f, m.star_pulsar_mesh, 2.50, (0.72, 0.58, 1.0), 1.45, m.corona_pulsar_mesh, (190, 140, 255)),
        "emerald": (m.star_emerald_v, m.star_emerald_f, m.star_emerald_mesh, 0.13, (0.58, 1.0, 0.78), 1.30, m.corona_emerald_mesh, (115, 255, 190)),
        "white": (m.star_white_v, m.star_white_f, m.star_white_mesh, 0.12, (0.95, 0.97, 1.0), 1.40, m.corona_blue_mesh, (235, 245, 255)),
    }

    planet_archetypes = [
        ("PRIME", m.terra_v, m.terra_f, m.terra_mesh, 20.0, 2.3e4, True, 4.5, m.atmo_blue_mesh, m.cloud_white_mesh, None, (105, 215, 255)),
        ("MAJOR", m.gas_gold_v, m.gas_gold_f, m.gas_gold_mesh, 32.0, 6.8e4, False, 6.2, m.atmo_amber_mesh, m.cloud_amber_mesh, m.ring_gold_mesh, (245, 205, 140)),
        ("FORGE", m.lava_v, m.lava_f, m.lava_mesh, 13.0, 1.1e4, True, 2.0, m.atmo_crimson_mesh, None, None, (255, 135, 95)),
        ("GLACIER", m.ice_v, m.ice_f, m.ice_mesh, 17.5, 1.8e4, True, 3.4, m.atmo_blue_mesh, None, None, (180, 225, 255)),
        ("NEBULA", m.gas_blue_v, m.gas_blue_f, m.gas_blue_mesh, 30.0, 6.4e4, False, 5.8, m.atmo_blue_mesh, None, m.ring_ice_mesh, (155, 210, 255)),
    ]

    for idx, (sys_label, star_name, coords, kind, s_rad, s_mass) in enumerate(outer_specs):
        sv, sf, smesh, s_spin, l_col, l_int, c_mesh, hud_col = star_presets[kind]
        rng_sys = np.random.default_rng(1300 + idx)

        p1_arch = planet_archetypes[idx % len(planet_archetypes)]
        p2_arch = planet_archetypes[(idx + 2) % len(planet_archetypes)]

        def build_p_dict(arch, suffix: str, orbit_r: float, seed_off: int) -> dict:
            _, pv, pf, pmesh, prad, pmass, land, atmo_h, amesh, cmesh, rmesh, pcol = arch
            d = {
                "name": f"{star_name}-{suffix}",
                "v": pv,
                "f": pf,
                "mesh": pmesh,
                "radius": prad,
                "mass": pmass,
                "orbit_r": orbit_r,
                "landable": land,
                "atmo_h": atmo_h,
                "atmo_mesh": amesh,
                "tilt": float(rng_sys.uniform(0.05, 0.55)),
                "angle": float(rng_sys.uniform(0.0, 6.28)),
                "seed": seed_off,
                "hud_col": pcol,
            }
            if cmesh is not None:
                d["cloud_mesh"] = cmesh
            if rmesh is not None:
                d["ring_mesh"] = rmesh
            return d

        p_list = [
            build_p_dict(p1_arch, "I", float(rng_sys.uniform(290.0, 410.0)), 1400 + idx * 10),
            build_p_dict(p2_arch, "II", float(rng_sys.uniform(580.0, 790.0)), 1405 + idx * 10),
        ]

        belt = (450.0, 530.0, 25, 1500 + idx) if idx % 2 == 0 else None
        add_single_star_system(
            sys_label,
            coords,
            (star_name, sv, sf, smesh, s_rad, s_mass, s_spin, l_col, l_int, c_mesh, hud_col),
            p_list,
            belt_cfg=belt,
            warp_planet_idx=0,
        )

    # =========================================================================
    # SPAWN PLAYER & GUARD WINGMEN IN ORBIT ABOVE AURELIA
    # =========================================================================
    player = Player(
        passive_fuel_cooldown_time=2.5,
        passive_fuel_func=8.0,
        overheat_cooldown_time=3.0,
        bounding_box=None,
        hp=100.0,
        acceleration_func=65.0,
        heat_change_func=18.0,
        fuel_change_func=10.0,
        vertices=m.ship_v,
        faces=m.ship_f,
        convex=None,
        mesh_id=m.ship_mesh,
        turn_accel=3.4,
        max_turn_rate=2.5,
        turn_damping=4.8,
        mouse_sensitivity=0.0032,
        mouse_aim_enabled=True,
        brake_decel=35.0,
        max_heat=1000.0,
        fuel_cap=300.0,
        cooling_rate=24.0,
        scale=(1.0, 1.0, 1.0),
        mass=12.0,
    )
    NPC_Sprite.spawn_in_orbit(player, aurelia, altitude=16.0, angle_rad=0.15, inclination_rad=0.12, G=G)
    player.set_mouse_capture(True)

    npcs: list[NPC_Sprite] = []
    for idx in range(3):
        npc = NPC_Sprite(
            passive_fuel_cooldown_time=2.0,
            passive_fuel_func=10.0,
            overheat_cooldown_time=2.5,
            bounding_box=None,
            hp=100.0,
            acceleration_func=24.0,
            heat_change_func=12.0,
            fuel_change_func=8.0,
            vertices=m.ship_v,
            faces=m.ship_f,
            convex=None,
            mesh_id=m.ship_mesh,
            scale=(0.95, 0.95, 0.95),
            mass=10.0,
        )
        NPC_Sprite.spawn_in_orbit(
            npc, aurelia, altitude=18.0 + idx * 4.5, angle_rad=0.22 + idx * 0.14, inclination_rad=0.12, G=G
        )
        npcs.append(npc)

    return UniverseData(
        massive_bodies=massive_bodies,
        live_asteroids=live_asteroids,
        named_bodies=named_bodies,
        warp_destinations=warp_destinations,
        system_stars=system_stars,
        player=player,
        npcs=npcs,
        ship_mesh=m.ship_mesh,
        plume_mesh=m.plume_mesh,
        reentry_mesh=m.reentry_mesh,
        emissive_mesh_ids=m.emissive_mesh_ids,
        star_corona_map=star_corona_map,
        planet_atmo_map=planet_atmo_map,
        planet_cloud_map=planet_cloud_map,
        planet_ring_map=planet_ring_map,
        default_corona_mesh=m.corona_blue_mesh,
        default_atmo_mesh=m.atmo_blue_mesh,
        asteroid_variants=m.asteroid_variants,
    )
