from dataclasses import dataclass
import numpy as np
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
for folder in PROJECT_ROOT.rglob("*"):
    if folder.is_dir() and str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
from Renderer import Renderer

@dataclass
class MeshBank:
    star_blue_v: np.ndarray
    star_blue_f: np.ndarray
    star_blue_mesh: int
    star_gold_v: np.ndarray
    star_gold_f: np.ndarray
    star_gold_mesh: int
    star_pulsar_v: np.ndarray
    star_pulsar_f: np.ndarray
    star_pulsar_mesh: int
    star_hyper_v: np.ndarray
    star_hyper_f: np.ndarray
    star_hyper_mesh: int
    star_red_v: np.ndarray
    star_red_f: np.ndarray
    star_red_mesh: int
    star_emerald_v: np.ndarray
    star_emerald_f: np.ndarray
    star_emerald_mesh: int
    star_white_v: np.ndarray
    star_white_f: np.ndarray
    star_white_mesh: int

    corona_blue_mesh: int
    corona_gold_mesh: int
    corona_pulsar_mesh: int
    corona_red_mesh: int
    corona_emerald_mesh: int

    atmo_blue_mesh: int
    atmo_amber_mesh: int
    atmo_violet_mesh: int
    atmo_crimson_mesh: int
    atmo_emerald_mesh: int

    cloud_white_mesh: int
    cloud_amber_mesh: int

    ring_gold_mesh: int
    ring_ice_mesh: int
    ring_crimson_mesh: int

    terra_v: np.ndarray
    terra_f: np.ndarray
    terra_mesh: int
    lava_v: np.ndarray
    lava_f: np.ndarray
    lava_mesh: int
    gas_gold_v: np.ndarray
    gas_gold_f: np.ndarray
    gas_gold_mesh: int
    gas_blue_v: np.ndarray
    gas_blue_f: np.ndarray
    gas_blue_mesh: int
    gas_red_v: np.ndarray
    gas_red_f: np.ndarray
    gas_red_mesh: int
    violet_v: np.ndarray
    violet_f: np.ndarray
    violet_mesh: int
    ice_v: np.ndarray
    ice_f: np.ndarray
    ice_mesh: int
    emerald_v: np.ndarray
    emerald_f: np.ndarray
    emerald_mesh: int
    moon_v: np.ndarray
    moon_f: np.ndarray
    moon_mesh: int

    ship_v: np.ndarray
    ship_f: np.ndarray
    ship_mesh: int
    plume_mesh: int
    reentry_mesh: int
    asteroid_variants: list[tuple[np.ndarray, np.ndarray, object, int]]
    emissive_mesh_ids: set[int]

def build_ship_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [0.0, 0.08, -2.4],
            [0.0, 0.42, -0.5],
            [0.0, 0.34, 1.15],
            [0.0, -0.26, -0.4],
            [0.0, -0.22, 1.25],
            [-0.55, 0.06, 0.1],
            [0.55, 0.06, 0.1],
            [-2.25, -0.06, 0.85],
            [2.25, -0.06, 0.85],
            [-0.75, 0.12, 1.35],
            [0.75, 0.12, 1.35],
            [-0.45, 0.72, 1.25],
            [0.45, 0.72, 1.25],
        ],
        dtype=np.float32,
    )

    faces = np.array(
        [
            [0, 1, 5], [0, 6, 1], [1, 2, 5], [1, 6, 2],
            [0, 5, 3], [0, 3, 6], [3, 5, 4], [3, 4, 6],
            [5, 7, 9], [5, 9, 4], [6, 10, 8], [6, 4, 10],
            [5, 9, 7], [6, 8, 10], [2, 11, 9], [2, 9, 4],
            [2, 10, 12], [2, 4, 10], [9, 10, 4], [2, 10, 9],
        ],
        dtype=np.int32,
    )

    colors = np.array(
        [
            [235, 242, 250], [65, 195, 255], [185, 198, 215],
            [95, 108, 125], [70, 80, 95], [205, 214, 228],
            [205, 214, 228], [230, 82, 52], [230, 82, 52],
            [115, 128, 148], [115, 128, 148], [230, 82, 52],
            [230, 82, 52],
        ],
        dtype=np.uint8,
    )
    return verts, colors, faces

def build_asteroid_variants(renderer: Renderer, count: int = 3):
    variants = []
    rock_palettes = [(128, 118, 108), (98, 92, 88), (145, 126, 104)]
    for i in range(count):
        verts, _, faces, _ = Renderer.generate_planet_mesh(
            subdivisions=2,
            seed=700 + i * 37,
            sea_level=-1.0,
            height_scale=0.28,
            frequency=1.8,
            octaves=3,
        )
        rng = np.random.default_rng(700 + i)
        verts = verts * rng.uniform(0.75, 1.35, size=(1, 3)).astype(np.float32)
        base_col = np.array(rock_palettes[i % len(rock_palettes)], dtype=np.float32)
        shade = rng.uniform(0.78, 1.18, size=(len(verts), 1)).astype(np.float32)
        colors = np.clip(base_col * shade, 0, 255).astype(np.uint8)
        mesh_id = renderer.register_mesh(verts, colors, faces, smooth_normals=False)
        variants.append((verts, faces, None, mesh_id))
    return variants

def build_mesh_bank(renderer: Renderer) -> MeshBank:
    def make_uniform_sphere(subdiv: int, col: tuple[int, int, int], mode: str | None = None):
        v, c, f, _ = Renderer.generate_planet_mesh(
            subdivisions=subdiv, height_scale=0.0, uniform_color=col
        )
        mid = renderer.register_mesh(v, c, f, shader_mode=mode)
        return v, f, mid

    def make_planet_terrain(seed: int, sea: float, h_scale: float, freq: float, tint=None, banded=False):
        v, c, f, s = Renderer.generate_planet_mesh(
            subdivisions=4, seed=seed, sea_level=sea, height_scale=h_scale, frequency=freq, octaves=4
        )
        if banded:
            lat = np.abs(v[:, 1])
            bands = 0.72 + 0.28 * np.sin(lat * 26.0)
            base = np.array(tint if tint is not None else (225, 195, 150), dtype=np.float32)
            c = np.clip(base[None, :] * bands[:, None], 0, 255).astype(np.uint8)
        elif tint is not None:
            c = np.clip(c.astype(np.float32) * np.array(tint, dtype=np.float32), 0, 255).astype(np.uint8)
        mid = renderer.register_mesh(v, c, f, shininess=s)
        return v, f, mid

    star_blue_v, star_blue_f, star_blue_mesh = make_uniform_sphere(4, (185, 222, 255))
    star_gold_v, star_gold_f, star_gold_mesh = make_uniform_sphere(4, (255, 185, 95))
    star_pulsar_v, star_pulsar_f, star_pulsar_mesh = make_uniform_sphere(4, (210, 175, 255))
    star_hyper_v, star_hyper_f, star_hyper_mesh = make_uniform_sphere(4, (160, 215, 255))
    star_red_v, star_red_f, star_red_mesh = make_uniform_sphere(4, (255, 95, 70))
    star_emerald_v, star_emerald_f, star_emerald_mesh = make_uniform_sphere(4, (125, 255, 195))
    star_white_v, star_white_f, star_white_mesh = make_uniform_sphere(4, (245, 250, 255))

    _, _, corona_blue_mesh = make_uniform_sphere(3, (110, 175, 255), mode="atmosphere")
    _, _, corona_gold_mesh = make_uniform_sphere(3, (255, 145, 55), mode="atmosphere")
    _, _, corona_pulsar_mesh = make_uniform_sphere(3, (185, 115, 255), mode="atmosphere")
    _, _, corona_red_mesh = make_uniform_sphere(3, (255, 65, 45), mode="atmosphere")
    _, _, corona_emerald_mesh = make_uniform_sphere(3, (75, 235, 165), mode="atmosphere")

    _, _, atmo_blue_mesh = make_uniform_sphere(4, (85, 165, 255), mode="atmosphere")
    _, _, atmo_amber_mesh = make_uniform_sphere(4, (245, 195, 130), mode="atmosphere")
    _, _, atmo_violet_mesh = make_uniform_sphere(4, (175, 115, 255), mode="atmosphere")
    _, _, atmo_crimson_mesh = make_uniform_sphere(4, (255, 110, 85), mode="atmosphere")
    _, _, atmo_emerald_mesh = make_uniform_sphere(4, (85, 235, 175), mode="atmosphere")

    cw_v, cw_c, cw_f, cw_d = Renderer.generate_cloud_mesh(subdivisions=4, color=(248, 252, 255), density=0.58)
    cloud_white_mesh = renderer.register_mesh(cw_v, cw_c, cw_f, shininess=cw_d, shader_mode="cloud")

    ca_v, ca_c, ca_f, ca_d = Renderer.generate_cloud_mesh(subdivisions=4, color=(255, 236, 205), density=0.72)
    cloud_amber_mesh = renderer.register_mesh(ca_v, ca_c, ca_f, shininess=ca_d, shader_mode="cloud")

    rg_v, rg_c, rg_f, _ = Renderer.generate_ring_mesh(segments=112, inner_ratio=1.35, outer_ratio=2.65, color=(226, 205, 172))
    ring_gold_mesh = renderer.register_mesh(rg_v, rg_c, rg_f, shader_mode="ring")

    ri_v, ri_c, ri_f, _ = Renderer.generate_ring_mesh(segments=112, inner_ratio=1.35, outer_ratio=2.65, color=(175, 218, 255))
    ring_ice_mesh = renderer.register_mesh(ri_v, ri_c, ri_f, shader_mode="ring")

    rc_v, rc_c, rc_f, _ = Renderer.generate_ring_mesh(segments=112, inner_ratio=1.35, outer_ratio=2.65, color=(245, 155, 125))
    ring_crimson_mesh = renderer.register_mesh(rc_v, rc_c, rc_f, shader_mode="ring")

    terra_v, terra_f, terra_mesh = make_planet_terrain(42, -0.04, 0.065, 2.3)
    lava_v, lava_f, lava_mesh = make_planet_terrain(19, -0.9, 0.08, 3.1, tint=(1.3, 0.68, 0.48))
    gas_gold_v, gas_gold_f, gas_gold_mesh = make_planet_terrain(108, -0.65, 0.015, 1.4, tint=(228, 192, 148), banded=True)
    gas_blue_v, gas_blue_f, gas_blue_mesh = make_planet_terrain(602, -0.65, 0.012, 1.3, tint=(155, 198, 238), banded=True)
    gas_red_v, gas_red_f, gas_red_mesh = make_planet_terrain(801, -0.65, 0.014, 1.5, tint=(235, 145, 120), banded=True)
    violet_v, violet_f, violet_mesh = make_planet_terrain(502, 0.15, 0.05, 2.0, tint=(0.68, 0.58, 0.98))
    ice_v, ice_f, ice_mesh = make_planet_terrain(603, 0.45, 0.055, 2.6, tint=(1.05, 1.15, 1.25))
    emerald_v, emerald_f, emerald_mesh = make_planet_terrain(901, -0.1, 0.06, 2.2, tint=(0.72, 1.18, 0.88))

    moon_v, moon_c, moon_f, _ = Renderer.generate_planet_mesh(subdivisions=3, seed=303, sea_level=-1.0, height_scale=0.07, frequency=2.8, octaves=4)
    moon_c = np.clip(np.mean(moon_c, axis=1, keepdims=True) * np.array([0.95, 0.96, 1.02]), 55, 215).astype(np.uint8)
    moon_mesh = renderer.register_mesh(moon_v, moon_c, moon_f)

    ship_v, ship_c, ship_f = build_ship_mesh()
    ship_mesh = renderer.register_mesh(ship_v, ship_c, ship_f, smooth_normals=False)

    plume_v, plume_c, plume_f, _ = Renderer.generate_plume_mesh(segments=20, rings=10, color=(75, 185, 255))
    plume_mesh = renderer.register_mesh(plume_v, plume_c, plume_f, shader_mode="plume")

    reentry_v, reentry_c, reentry_f, _ = Renderer.generate_reentry_mesh(segments=24, rings=12, color=(255, 215, 175))
    reentry_mesh = renderer.register_mesh(reentry_v, reentry_c, reentry_f, shader_mode="reentry")

    asteroid_variants = build_asteroid_variants(renderer, count=3)

    emissive_mesh_ids = {
        star_blue_mesh, star_gold_mesh, star_pulsar_mesh,
        star_hyper_mesh, star_red_mesh, star_emerald_mesh, star_white_mesh,
    }

    return MeshBank(
        star_blue_v=star_blue_v, star_blue_f=star_blue_f, star_blue_mesh=star_blue_mesh,
        star_gold_v=star_gold_v, star_gold_f=star_gold_f, star_gold_mesh=star_gold_mesh,
        star_pulsar_v=star_pulsar_v, star_pulsar_f=star_pulsar_f, star_pulsar_mesh=star_pulsar_mesh,
        star_hyper_v=star_hyper_v, star_hyper_f=star_hyper_f, star_hyper_mesh=star_hyper_mesh,
        star_red_v=star_red_v, star_red_f=star_red_f, star_red_mesh=star_red_mesh,
        star_emerald_v=star_emerald_v, star_emerald_f=star_emerald_f, star_emerald_mesh=star_emerald_mesh,
        star_white_v=star_white_v, star_white_f=star_white_f, star_white_mesh=star_white_mesh,
        corona_blue_mesh=corona_blue_mesh, corona_gold_mesh=corona_gold_mesh,
        corona_pulsar_mesh=corona_pulsar_mesh, corona_red_mesh=corona_red_mesh,
        corona_emerald_mesh=corona_emerald_mesh,
        atmo_blue_mesh=atmo_blue_mesh, atmo_amber_mesh=atmo_amber_mesh,
        atmo_violet_mesh=atmo_violet_mesh, atmo_crimson_mesh=atmo_crimson_mesh,
        atmo_emerald_mesh=atmo_emerald_mesh,
        cloud_white_mesh=cloud_white_mesh, cloud_amber_mesh=cloud_amber_mesh,
        ring_gold_mesh=ring_gold_mesh, ring_ice_mesh=ring_ice_mesh, ring_crimson_mesh=ring_crimson_mesh,
        terra_v=terra_v, terra_f=terra_f, terra_mesh=terra_mesh,
        lava_v=lava_v, lava_f=lava_f, lava_mesh=lava_mesh,
        gas_gold_v=gas_gold_v, gas_gold_f=gas_gold_f, gas_gold_mesh=gas_gold_mesh,
        gas_blue_v=gas_blue_v, gas_blue_f=gas_blue_f, gas_blue_mesh=gas_blue_mesh,
        gas_red_v=gas_red_v, gas_red_f=gas_red_f, gas_red_mesh=gas_red_mesh,
        violet_v=violet_v, violet_f=violet_f, violet_mesh=violet_mesh,
        ice_v=ice_v, ice_f=ice_f, ice_mesh=ice_mesh,
        emerald_v=emerald_v, emerald_f=emerald_f, emerald_mesh=emerald_mesh,
        moon_v=moon_v, moon_f=moon_f, moon_mesh=moon_mesh,
        ship_v=ship_v, ship_f=ship_f, ship_mesh=ship_mesh,
        plume_mesh=plume_mesh, reentry_mesh=reentry_mesh,
        asteroid_variants=asteroid_variants, emissive_mesh_ids=emissive_mesh_ids,
    )
