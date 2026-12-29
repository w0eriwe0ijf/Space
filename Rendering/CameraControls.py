import numpy as np
import pygame as pg
from Planet import Planet
from Player import Player


class CameraController:
    """Multi-mode camera supporting Wide Chase, Cockpit, Right-Click Free Orbit, and Tactical Overview."""

    MODES = ("chase", "cockpit", "orbit", "tactical")

    def __init__(self, start_pos: np.ndarray):
        self.mode_idx = 0
        self.cam_pos = np.asarray(start_pos, dtype=np.float64).copy()
        self.zoom = 1.0
        self.orbit_yaw = 0.45
        self.orbit_pitch = 0.35
        self.orbit_dist = 18.0
        self.tactical_dist = 145.0

    @property
    def mode(self) -> str:
        return self.MODES[self.mode_idx]

    def cycle_mode(self) -> str:
        self.mode_idx = (self.mode_idx + 1) % len(self.MODES)
        return self.mode

    def update(
        self,
        player: Player,
        planets: list[Planet],
        dt: float,
        keys,
        mouse_rel: tuple[float, float],
        mouse_buttons: tuple[bool, bool, bool],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if keys[pg.K_LEFTBRACKET]:
            self.zoom = max(0.4, self.zoom - 0.9 * dt)
        if keys[pg.K_RIGHTBRACKET]:
            self.zoom = min(2.8, self.zoom + 0.9 * dt)

        ship_fwd = player.get_world_forward()
        ship_up = player.rot_mat @ np.array([0.0, 1.0, 0.0], dtype=np.float64)

        nearest = min(
            planets, key=lambda p: float(np.linalg.norm(p.position - player.position))
        )
        radial = player.position - nearest.position
        r_norm = float(np.linalg.norm(radial))
        planet_up = (
            radial / r_norm
            if r_norm > 1e-6
            else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        )

        mode = self.mode
        if mode == "cockpit":
            self.cam_pos = player.position + ship_fwd * 1.25 + ship_up * 0.35
            target = player.position + ship_fwd * 40.0
            return self.cam_pos, target, ship_up

        if mode == "chase":
            dist_back = 13.5 * self.zoom
            height_up = 4.2 * self.zoom
            desired_pos = player.position - ship_fwd * dist_back + ship_up * height_up
            target = player.position + ship_fwd * 16.0
            blend = 1.0 - np.exp(-12.0 * dt)
            self.cam_pos = self.cam_pos + (desired_pos - self.cam_pos) * blend
            return self.cam_pos, target, ship_up

        if mode == "orbit":
            if mouse_buttons[2]:
                dx, dy = mouse_rel
                self.orbit_yaw -= dx * 0.006
                self.orbit_pitch = float(
                    np.clip(self.orbit_pitch + dy * 0.006, -1.35, 1.35)
                )
            r = self.orbit_dist * self.zoom
            cp = np.cos(self.orbit_pitch)
            offset = np.array(
                [
                    np.sin(self.orbit_yaw) * cp * r,
                    np.sin(self.orbit_pitch) * r,
                    np.cos(self.orbit_yaw) * cp * r,
                ],
                dtype=np.float64,
            )
            desired_pos = player.position + offset
            blend = 1.0 - np.exp(-14.0 * dt)
            self.cam_pos = self.cam_pos + (desired_pos - self.cam_pos) * blend
            up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            return self.cam_pos, player.position.copy(), up

        # mode == "tactical"
        dist = self.tactical_dist * self.zoom
        fwd_flat = ship_fwd - planet_up * float(np.dot(ship_fwd, planet_up))
        f_norm = float(np.linalg.norm(fwd_flat))
        fwd_flat = (
            fwd_flat / f_norm
            if f_norm > 1e-5
            else np.array([0.0, 0.0, -1.0], dtype=np.float64)
        )
        desired_pos = player.position + planet_up * dist - fwd_flat * (dist * 0.35)
        blend = 1.0 - np.exp(-8.0 * dt)
        self.cam_pos = self.cam_pos + (desired_pos - self.cam_pos) * blend
        return self.cam_pos, player.position.copy(), fwd_flat
