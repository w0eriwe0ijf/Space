import moderngl
import numpy as np
import pygame as pg
from Renderer import Renderer

_HUD_VERT = """
#version 330
in vec2 in_pos;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

_HUD_FRAG = """
#version 330
in vec2 v_uv;
uniform sampler2D u_hud_tex;
out vec4 frag_color;
void main() {
    frag_color = texture(u_hud_tex, v_uv);
}
"""

class HUDOverlay:
    """2D sci-fi HUD composited over ModernGL with 3-tier radar, virtual mouse-stick reticle, hit markers, and gauges."""

    def __init__(self, renderer: Renderer):
        self.renderer = renderer
        self.ctx = renderer.ctx
        self.width, self.height = self.ctx.screen.size

        self.surface = pg.Surface((self.width, self.height), pg.SRCALPHA)
        self.font_xs = pg.font.SysFont("consolas", 12)
        self.font_sm = pg.font.SysFont("consolas", 14)
        self.font_md = pg.font.SysFont("consolas", 17, bold=True)

        # 0 = Local Tactical (1,200m), 1 = Regional Cluster (16,000m), 2 = Full 24-System Galaxy (50,000m)
        self.radar_mode = 0

        self._prog = self.ctx.program(vertex_shader=_HUD_VERT, fragment_shader=_HUD_FRAG)
        quad = np.array(
            [
                [-1.0, -1.0, 0.0, 1.0],
                [ 1.0,  1.0, 1.0, 0.0],
                [ 1.0, -1.0, 1.0, 1.0],
                [-1.0, -1.0, 0.0, 1.0],
                [-1.0,  1.0, 0.0, 0.0],
                [ 1.0,  1.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
        self._vbo = self.ctx.buffer(quad.tobytes())
        self._vao = self.ctx.vertex_array(self._prog, [(self._vbo, "2f 2f", "in_pos", "in_uv")])

        self._tex = self.ctx.texture((self.width, self.height), 4)
        self._tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._tex.swizzle = "BGRA"

    def toggle_radar_mode(self):
        self.radar_mode = (self.radar_mode + 1) % 3

    def _project_point(
        self, world_pos: np.ndarray, vp_mat: np.ndarray
    ) -> tuple[int, int, bool]:
        p4 = np.array([world_pos[0], world_pos[1], world_pos[2], 1.0], dtype=np.float32)
        clip = vp_mat @ p4
        in_front = clip[3] > 1e-4
        w = abs(clip[3]) if abs(clip[3]) > 1e-5 else 1e-5
        ndc_x = clip[0] / w
        ndc_y = clip[1] / w
        if not in_front:
            ndc_x = -ndc_x
            ndc_y = -ndc_y

        sx = int((ndc_x * 0.5 + 0.5) * self.width)
        sy = int((1.0 - (ndc_y * 0.5 + 0.5)) * self.height)
        return sx, sy, in_front

    def _draw_gauge(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        label: str,
        value: float,
        max_val: float,
        bar_color: tuple[int, int, int],
        warn_flash: bool = False,
    ):
        ratio = float(np.clip(value / max(max_val, 1e-5), 0.0, 1.0))
        pg.draw.rect(self.surface, (10, 18, 28, 175), (x, y, w, h), border_radius=4)
        pg.draw.rect(self.surface, (70, 130, 180, 180), (x, y, w, h), width=1, border_radius=4)

        fill_w = int((w - 4) * ratio)
        if fill_w > 0:
            col = (255, 65, 65) if warn_flash else bar_color
            pg.draw.rect(self.surface, (*col, 220), (x + 2, y + 2, fill_w, h - 4), border_radius=3)

        txt = self.font_sm.render(f"{label}: {value:5.0f} / {max_val:.0f}", True, (230, 242, 255))
        self.surface.blit(txt, (x + 8, y + (h - txt.get_height()) // 2))

    def _draw_radar(
        self,
        player,
        all_bodies: list[tuple[str, object, tuple[int, int, int]]],
        npcs: list,
        asteroids: list,
    ):
        r_size = 108
        rcx = self.width - r_size - 24
        rcy = r_size + 42

        pg.draw.circle(self.surface, (8, 15, 24, 185), (rcx, rcy), r_size)
        pg.draw.circle(self.surface, (75, 145, 200, 190), (rcx, rcy), r_size, width=2)
        pg.draw.circle(self.surface, (75, 145, 200, 75), (rcx, rcy), int(r_size * 0.66), width=1)
        pg.draw.circle(self.surface, (75, 145, 200, 75), (rcx, rcy), int(r_size * 0.33), width=1)

        pg.draw.line(self.surface, (75, 145, 200, 65), (rcx - r_size, rcy), (rcx + r_size, rcy), 1)
        pg.draw.line(self.surface, (75, 145, 200, 65), (rcx, rcy - r_size), (rcx, rcy + r_size), 1)

        fwd = player.get_world_forward()
        fx, fz = float(fwd[0]), float(fwd[2])
        f_len = max(float(np.hypot(fx, fz)), 1e-5)
        fx, fz = fx / f_len, fz / f_len
        rx, rz = -fz, fx

        sector_map_mode = self.radar_mode > 0
        radar_range = (1200.0, 16000.0, 50000.0)[self.radar_mode]

        def to_radar_xy(world_pos: np.ndarray) -> tuple[int, int, bool]:
            rel = world_pos - player.position
            dx, dz = float(rel[0]), float(rel[2])
            if sector_map_mode:
                lx, lz = dx, dz
            else:
                lx = dx * rx + dz * rz
                lz = -(dx * fx + dz * fz)

            dist_xz = float(np.hypot(lx, lz))
            in_range = dist_xz <= radar_range
            clamped = min(dist_xz, radar_range)
            scale = (r_size - 8) / radar_range
            if dist_xz > 1e-5:
                px = int(rcx + (lx / dist_xz) * clamped * scale)
                py = int(rcy + (lz / dist_xz) * clamped * scale)
            else:
                px, py = rcx, rcy
            return px, py, in_range

        if not sector_map_mode and asteroids:
            ast_pos = np.array([a.position for a in asteroids], dtype=np.float64)
            rel_xz = ast_pos[:, [0, 2]] - player.position[[0, 2]]
            d2 = rel_xz[:, 0] ** 2 + rel_xz[:, 1] ** 2
            near_mask = d2 < (radar_range * radar_range)
            for pos in ast_pos[near_mask][::2]:
                ax, ay, _ = to_radar_xy(pos)
                self.surface.set_at((ax, ay), (155, 165, 175, 160))

        if not sector_map_mode:
            for npc in npcs:
                nx, ny, in_r = to_radar_xy(npc.position)
                if in_r:
                    pg.draw.circle(self.surface, (110, 255, 175, 230), (nx, ny), 3)

        for name, body, col in all_bodies:
            is_star = getattr(body, "light_color", None) is not None
            if sector_map_mode and not is_star:
                continue
            bx, by, in_r = to_radar_xy(body.position)
            if in_r or is_star:
                dot_r = 4 if is_star else 3
                pg.draw.circle(self.surface, (*col, 235 if in_r else 130), (bx, by), dot_r)
                if sector_map_mode and is_star and in_r:
                    short_name = name.split()[0][:7]
                    lbl = self.font_xs.render(short_name, True, (*col, 200))
                    self.surface.blit(lbl, (bx + 6, by - 6))

        if sector_map_mode:
            nose = (int(rcx + fx * 8), int(rcy + fz * 8))
            left = (int(rcx - rx * 5 - fx * 5), int(rcy - rz * 5 - fz * 5))
            right = (int(rcx + rx * 5 - fx * 5), int(rcy + rz * 5 - fz * 5))
            pg.draw.polygon(self.surface, (255, 255, 255, 240), [nose, left, right])
        else:
            pg.draw.polygon(
                self.surface,
                (255, 255, 255, 240),
                [(rcx, rcy - 7), (rcx - 5, rcy + 5), (rcx + 5, rcy + 5)],
            )

        mode_lbl = ("LOCAL RADAR [M]", "REGION MAP [M]", "GALAXY 24-SYS [M]")[self.radar_mode]
        m_surf = self.font_xs.render(mode_lbl, True, (140, 210, 255))
        self.surface.blit(m_surf, (rcx - m_surf.get_width() // 2, rcy + r_size + 6))

    def draw(
        self,
        player,
        planets: list,
        targets: list[tuple[str, object, tuple[int, int, int]]],
        all_bodies: list[tuple[str, object, tuple[int, int, int]]],
        npcs: list,
        asteroids: list,
        cam_pos: np.ndarray,
        cam_target: np.ndarray,
        cam_up: np.ndarray,
        camera_mode: str,
        sector_name: str,
        fps: float,
        weapons=None,
    ):
        self.surface.fill((0, 0, 0, 0))

        view_mat = Renderer._look_at_matrix(cam_pos, cam_target, cam_up)
        vp_mat = self.renderer.proj_mat @ view_mat

        cx, cy = self.width // 2, self.height // 2

        # 1. Center Boresight + Virtual Mouse-Joystick Boundary & Aim Reticle
        ret_col = (110, 220, 255, 165)
        stick_radius = 125
        deadzone_r = max(6, int(stick_radius * getattr(player, "stick_deadzone", 0.08)))

        if getattr(player, "mouse_aim_enabled", False):
            pg.draw.circle(self.surface, (90, 175, 230, 65), (cx, cy), stick_radius, width=1)
            pg.draw.circle(self.surface, (90, 175, 230, 95), (cx, cy), deadzone_r, width=1)

        # Center nose cross
        pg.draw.line(self.surface, ret_col, (cx - 12, cy), (cx - 4, cy), 1)
        pg.draw.line(self.surface, ret_col, (cx + 4, cy), (cx + 12, cy), 1)
        pg.draw.line(self.surface, ret_col, (cx, cy - 12), (cx, cy - 4), 1)
        pg.draw.line(self.surface, ret_col, (cx, cy + 4), (cx, cy + 12), 1)

        # Hit marker flash when plasma bolts connect
        if weapons is not None and getattr(weapons, "hit_marker_timer", 0.0) > 0.0:
            hm_col = (255, 95, 75, 240) if weapons.hit_marker_critical else (110, 255, 185, 230)
            for dx_s, dy_s in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
                pg.draw.line(
                    self.surface,
                    hm_col,
                    (cx + dx_s * 7, cy + dy_s * 7),
                    (cx + dx_s * 17, cy + dy_s * 17),
                    2,
                )

        # Virtual mouse-stick reticle
        stick = getattr(player, "mouse_stick", None)
        if getattr(player, "mouse_aim_enabled", False) and stick is not None:
            sx_pos = int(cx + stick[0] * stick_radius)
            sy_pos = int(cy + stick[1] * stick_radius)
            mag = float(np.linalg.norm(stick))
            active = mag > getattr(player, "stick_deadzone", 0.08)

            if mag > 0.02:
                line_col = (100, 235, 255, 170) if active else (100, 175, 210, 90)
                pg.draw.line(self.surface, line_col, (cx, cy), (sx_pos, sy_pos), 1)

            aim_col = (110, 245, 255, 235) if active else (130, 195, 225, 150)
            pg.draw.circle(self.surface, aim_col, (sx_pos, sy_pos), 7, width=2)
            pg.draw.circle(self.surface, aim_col, (sx_pos, sy_pos), 2)

        # 2. Prograde Velocity Vector Indicator
        speed = float(np.linalg.norm(player.velocity))
        if speed > 0.5:
            prograde_world = player.position + (player.velocity / speed) * 60.0
            px, py, in_front = self._project_point(prograde_world, vp_mat)
            if in_front and 0 <= px < self.width and 0 <= py < self.height:
                p_col = (80, 255, 165, 220)
                pg.draw.circle(self.surface, p_col, (px, py), 8, width=2)
                pg.draw.line(self.surface, p_col, (px - 13, py), (px - 8, py), 2)
                pg.draw.line(self.surface, p_col, (px + 8, py), (px + 13, py), 2)
                pg.draw.line(self.surface, p_col, (px, py - 13), (px, py - 8), 2)

        # 3. 3D Target Markers
        margin = 34
        for name, body, color in targets:
            dist = float(np.linalg.norm(body.position - player.position))
            sx, sy, in_front = self._project_point(body.position, vp_mat)
            on_screen = in_front and (margin <= sx <= self.width - margin) and (margin <= sy <= self.height - margin)

            if on_screen:
                r = 10
                pts = [(sx, sy - r), (sx + r, sy), (sx, sy + r), (sx - r, sy)]
                pg.draw.polygon(self.surface, (*color, 225), pts, width=2)
                lbl = self.font_sm.render(f"{name} [{dist:.0f}m]", True, (*color, 235))
                self.surface.blit(lbl, (sx + 13, sy - 8))
            else:
                dx, dy = sx - cx, sy - cy
                norm = max(float(np.hypot(dx, dy)), 1e-5)
                ux, uy = dx / norm, dy / norm
                scale_x = ((self.width * 0.5) - margin) / max(abs(ux), 1e-4)
                scale_y = ((self.height * 0.5) - margin) / max(abs(uy), 1e-4)
                t = min(scale_x, scale_y)
                ex, ey = int(cx + ux * t), int(cy + uy * t)
                pg.draw.circle(self.surface, (*color, 190), (ex, ey), 5)
                lbl = self.font_sm.render(f"{name} {dist:.0f}m", True, (*color, 190))
                tx = ex - lbl.get_width() - 8 if ex > cx else ex + 8
                self.surface.blit(lbl, (tx, ey - 7))

        # 4. Radar / Sector Map (Top-Right)
        self._draw_radar(player, all_bodies, npcs, asteroids)

        # 5. Bottom-Left Flight Telemetry Panel
        nearest_name = "DEEP SPACE"
        altitude = 0.0
        rel_speed = speed
        if planets:
            nearest = min(planets, key=lambda p: float(np.linalg.norm(p.position - player.position)))
            dist_center = float(np.linalg.norm(player.position - nearest.position))
            altitude = max(0.0, dist_center - nearest.surface_radius)
            rel_speed = float(np.linalg.norm(player.velocity - nearest.surface_velocity_at(player.position)))
            for t_name, t_body, _ in all_bodies:
                if t_body is nearest:
                    nearest_name = t_name
                    break

        panel_x, panel_y = 20, self.height - 155
        pg.draw.rect(self.surface, (10, 18, 28, 175), (panel_x, panel_y, 315, 135), border_radius=6)
        pg.draw.rect(self.surface, (70, 130, 180, 180), (panel_x, panel_y, 315, 135), width=1, border_radius=6)

        status_txt = "LANDED" if player.landed_on is not None else f"CAM: {camera_mode.upper()}"
        lines = [
            (f"SYS : {sector_name}", (255, 215, 120)),
            (f"REF : {nearest_name} ({status_txt})", (120, 210, 255)),
            (f"SPD : {rel_speed:6.1f} m/s", (235, 245, 255)),
            (f"ALT : {altitude:6.1f} m", (235, 245, 255)),
            (f"ATMO: {player.current_atmo_heat_mult:5.2f}x HEAT", (255, 195, 110) if player.current_atmo_heat_mult > 1.2 else (165, 190, 210)),
        ]
        for idx, (text, col) in enumerate(lines):
            surf = self.font_md.render(text, True, col)
            self.surface.blit(surf, (panel_x + 12, panel_y + 8 + idx * 24))

        # 6. Bottom-Right Hull, Fuel & Thermal Heat Gauges
        gx = self.width - 290
        gy = self.height - 135
        overheated = player.overheat_cooldown_timer > 0.0
        self._draw_gauge(gx, gy, 270, 30, "HULL", player.hp, player.max_hp, (70, 215, 130))
        self._draw_gauge(gx, gy + 42, 270, 30, "FUEL", player.fuel, player.fuel_cap, (65, 175, 255))
        self._draw_gauge(
            gx,
            gy + 84,
            270,
            30,
            "HEAT" if not overheated else "OVERHEAT",
            player.heat,
            player.max_heat,
            (255, 145, 55),
            warn_flash=overheated,
        )

        # 7. Top-Left Controls Legend, FPS & Shattered Counter
        fps_surf = self.font_md.render(f"FPS: {fps:4.0f}", True, (110, 255, 170))
        self.surface.blit(fps_surf, (20, 14))

        hint_surf = self.font_sm.render(
            "[Mouse/WASD] Steer  [Space/LMB] Fire  [X] Center Stick  [Shift+Up] Supercruise  [1-=/N/B] Warp  [M] Radar",
            True,
            (175, 195, 215),
        )
        self.surface.blit(hint_surf, (115, 16))

        if weapons is not None:
            kills_surf = self.font_sm.render(
                f"ASTEROIDS SHATTERED: {weapons.destroyed_count}", True, (110, 235, 255)
            )
            self.surface.blit(kills_surf, (20, 42))

        # 8. Upload Pygame Surface to ModernGL Texture and Alpha-Blend over Scene
        raw_pixels = pg.image.tostring(self.surface, "BGRA", False)
        self._tex.write(raw_pixels)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self._tex.use(location=0)
        self._prog["u_hud_tex"].value = 0
        self._vao.render(moderngl.TRIANGLES)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.BLEND)

    def release(self):
        self._vao.release()
        self._vbo.release()
        self._tex.release()
        self._prog.release()
