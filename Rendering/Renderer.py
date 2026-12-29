import io
import moderngl
import numpy as np
from opensimplex import OpenSimplex
import pygame
import Shaders


class Renderer:
    """ModernGL HDR space renderer with ACES tone mapping, bloom, rings, clouds, reentry plasma, and thruster plumes."""

    MAX_STARS = 8
    INSTANCE_STRIDE_BYTES = 16 * 4
    LINE_VERTEX_BYTES = 7 * 4

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        fov_deg: float = 60.0,
        near: float = 0.1,
        far: float = 3000.0,
        bg_color=(4, 6, 12),
        title: str = "SPACE IS HARD BRUV",
        bloom_strength: float = 0.65,
        exposure: float = 1.15,
    ):
        self.width = width
        self.height = height
        self.bg_color = tuple(c / 255.0 for c in bg_color)
        self.bloom_strength = float(bloom_strength)
        self.exposure = float(exposure)
        self._elapsed_time = 0.0

        pygame.init()
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
        pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)

        self.screen = pygame.display.set_mode((width, height), pygame.OPENGL | pygame.DOUBLEBUF)
        pygame.display.set_caption(title)
        self.clock = pygame.time.Clock()

        self.ctx = moderngl.create_context()
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self.ctx.front_face = "cw"

        self.prog = self.ctx.program(vertex_shader=Shaders.VERTEX_SHADER, fragment_shader=Shaders.FRAGMENT_SHADER)
        self.atmo_prog = self.ctx.program(vertex_shader=Shaders.ATMOSPHERE_VERTEX_SHADER, fragment_shader=Shaders.ATMOSPHERE_FRAGMENT_SHADER)
        self.ring_prog = self.ctx.program(vertex_shader=Shaders.RING_VERTEX_SHADER, fragment_shader=Shaders.RING_FRAGMENT_SHADER)
        self.cloud_prog = self.ctx.program(vertex_shader=Shaders.CLOUD_VERTEX_SHADER, fragment_shader=Shaders.CLOUD_FRAGMENT_SHADER)
        self.reentry_prog = self.ctx.program(vertex_shader=Shaders.REENTRY_VERTEX_SHADER, fragment_shader=Shaders.REENTRY_FRAGMENT_SHADER)
        self.plume_prog = self.ctx.program(vertex_shader=Shaders.PLUME_VERTEX_SHADER, fragment_shader=Shaders.PLUME_FRAGMENT_SHADER)
        self.sky_prog = self.ctx.program(vertex_shader=Shaders.SKYBOX_VERTEX_SHADER, fragment_shader=Shaders.SKYBOX_FRAGMENT_SHADER)
        self.line_prog = self.ctx.program(vertex_shader=Shaders.LINE_VERTEX_SHADER, fragment_shader=Shaders.LINE_FRAGMENT_SHADER)
        self.bright_prog = self.ctx.program(vertex_shader=Shaders.QUAD_VERTEX_SHADER, fragment_shader=Shaders.BRIGHT_EXTRACT_FRAGMENT_SHADER)
        self.blur_prog = self.ctx.program(vertex_shader=Shaders.QUAD_VERTEX_SHADER, fragment_shader=Shaders.BLUR_FRAGMENT_SHADER)
        self.comp_prog = self.ctx.program(vertex_shader=Shaders.QUAD_VERTEX_SHADER, fragment_shader=Shaders.COMPOSITE_FRAGMENT_SHADER)

        fb_w, fb_h = self.ctx.screen.size
        self.proj_mat = self._perspective_matrix(fov_deg, fb_w / max(fb_h, 1), near, far)

        quad_verts = np.array([
            [-1.0, -1.0, 0.0, 0.0],
            [ 1.0,  1.0, 1.0, 1.0],
            [ 1.0, -1.0, 1.0, 0.0],
            [-1.0, -1.0, 0.0, 0.0],
            [-1.0,  1.0, 0.0, 1.0],
            [ 1.0,  1.0, 1.0, 1.0],
        ], dtype=np.float32)
        self._quad_vbo = self.ctx.buffer(quad_verts.tobytes())
        self._bright_vao = self.ctx.vertex_array(self.bright_prog, [(self._quad_vbo, "2f 2f", "in_pos", "in_uv")])
        self._blur_vao = self.ctx.vertex_array(self.blur_prog, [(self._quad_vbo, "2f 2f", "in_pos", "in_uv")])
        self._comp_vao = self.ctx.vertex_array(self.comp_prog, [(self._quad_vbo, "2f 2f", "in_pos", "in_uv")])

        self._hdr_tex = self.ctx.texture((fb_w, fb_h), 4, dtype="f4")
        self._hdr_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._hdr_tex.repeat_x = False
        self._hdr_tex.repeat_y = False
        self._hdr_depth = self.ctx.depth_renderbuffer((fb_w, fb_h))
        self._hdr_fbo = self.ctx.framebuffer(color_attachments=[self._hdr_tex], depth_attachment=self._hdr_depth)
        self._hdr_fbo.clear(0.0, 0.0, 0.0, 1.0)

        bw, bh = max(1, fb_w // 2), max(1, fb_h // 2)
        self._bloom_tex_a = self.ctx.texture((bw, bh), 4, dtype="f4")
        self._bloom_tex_b = self.ctx.texture((bw, bh), 4, dtype="f4")
        for tex in (self._bloom_tex_a, self._bloom_tex_b):
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = False
            tex.repeat_y = False
        self._bloom_fbo_a = self.ctx.framebuffer(color_attachments=[self._bloom_tex_a])
        self._bloom_fbo_b = self.ctx.framebuffer(color_attachments=[self._bloom_tex_b])
        self._bloom_fbo_a.clear(0.0, 0.0, 0.0, 1.0)
        self._bloom_fbo_b.clear(0.0, 0.0, 0.0, 1.0)

        sky_verts = np.array([
            [-1, -1, -1], [ 1, -1, -1], [ 1,  1, -1], [-1,  1, -1],
            [-1, -1,  1], [ 1, -1,  1], [ 1,  1,  1], [-1,  1,  1],
        ], dtype=np.float32)
        sky_faces = np.array([
            [0, 1, 2], [0, 2, 3], [5, 4, 7], [5, 7, 6],
            [4, 0, 3], [4, 3, 7], [1, 5, 6], [1, 6, 2],
            [3, 2, 6], [3, 6, 7], [4, 5, 1], [4, 1, 0],
        ], dtype=np.int32)
        self._sky_vbo = self.ctx.buffer(sky_verts[sky_faces].reshape(-1, 3).tobytes())
        self._sky_vao = self.ctx.vertex_array(self.sky_prog, [(self._sky_vbo, "3f", "in_pos")])

        self._line_capacity = self.LINE_VERTEX_BYTES * 2048
        self._line_vbo = self.ctx.buffer(reserve=self._line_capacity, dynamic=True)
        self._line_vao = self.ctx.vertex_array(self.line_prog, [(self._line_vbo, "3f 4f", "in_pos", "in_color")])

        self._meshes = {}
        self._next_mesh_id = 0

        default_pos = np.zeros((self.MAX_STARS, 3), dtype=np.float32)
        default_col = np.zeros((self.MAX_STARS, 3), dtype=np.float32)
        default_col[0] = [1.0, 1.0, 1.0]
        for prog in (self.prog, self.atmo_prog, self.ring_prog, self.cloud_prog):
            prog["u_num_stars"].value = 1
            prog["u_star_positions"].write(default_pos.tobytes())
            prog["u_star_colors"].write(default_col.tobytes())
        self.prog["u_ambient"].value = 0.04
        self.atmo_prog["u_is_corona"].value = 0
    @staticmethod
    def generate_ring_mesh(segments: int = 96, inner_ratio: float = 1.35, outer_ratio: float = 2.65, color: tuple[int, int, int] = (218, 198, 165)):
        angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
        cos_a, sin_a = np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)
        verts = np.zeros((segments * 2, 3), dtype=np.float32)
        verts[0::2, 0], verts[0::2, 2] = cos_a * inner_ratio, sin_a * inner_ratio
        verts[1::2, 0], verts[1::2, 2] = cos_a * outer_ratio, sin_a * outer_ratio
        faces = []
        for i in range(segments):
            nxt = (i + 1) % segments
            i0, o0, i1, o1 = i * 2, i * 2 + 1, nxt * 2, nxt * 2 + 1
            faces.extend([[i0, o0, o1], [i0, o1, i1]])
        faces_arr = np.array(faces, dtype=np.int32)
        return verts, np.full((len(verts), 3), color, dtype=np.uint8), faces_arr, np.zeros(len(verts), dtype=np.float32)

    @staticmethod
    def generate_cloud_mesh(subdivisions: int = 4, color: tuple[int, int, int] = (248, 250, 255), density: float = 0.55):
        verts, colors, faces, _ = Renderer.generate_planet_mesh(subdivisions=subdivisions, height_scale=0.0, uniform_color=color)
        return verts, colors, faces, np.full(len(verts), float(density), dtype=np.float32)

    @staticmethod
    def generate_reentry_mesh(segments: int = 24, rings: int = 12, color: tuple[int, int, int] = (255, 220, 180)):
        verts = []
        for j in range(rings + 1):
            t = j / rings
            z = 1.15 - t * 2.85
            r = np.sin(t * np.pi * 0.72) * (1.0 + t * 0.45) + 0.04
            for i in range(segments):
                ang = (2.0 * np.pi * i) / segments
                verts.append([np.cos(ang) * r, np.sin(ang) * r, z])
        verts_arr = np.array(verts, dtype=np.float32)
        faces = []
        for j in range(rings):
            for i in range(segments):
                nxt = (i + 1) % segments
                a, b, c, d = j * segments + i, j * segments + nxt, (j + 1) * segments + nxt, (j + 1) * segments + i
                faces.extend([[a, d, c], [a, c, b]])
        return verts_arr, np.full((len(verts_arr), 3), color, dtype=np.uint8), np.array(faces, dtype=np.int32), np.ones(len(verts_arr), dtype=np.float32)

    @staticmethod
    def generate_plume_mesh(segments: int = 20, rings: int = 10, color: tuple[int, int, int] = (80, 185, 255)):
        verts = []
        for j in range(rings + 1):
            t = j / rings
            r = (0.35 + 0.65 * np.sin(t * np.pi * 0.85)) * (1.0 - t * 0.78) + 0.02
            for i in range(segments):
                ang = (2.0 * np.pi * i) / segments
                verts.append([np.cos(ang) * r, np.sin(ang) * r, t])
        verts_arr = np.array(verts, dtype=np.float32)
        faces = []
        for j in range(rings):
            for i in range(segments):
                nxt = (i + 1) % segments
                a, b, c, d = j * segments + i, j * segments + nxt, (j + 1) * segments + nxt, (j + 1) * segments + i
                faces.extend([[a, c, d], [a, b, c]])
        return verts_arr, np.full((len(verts_arr), 3), color, dtype=np.uint8), np.array(faces, dtype=np.int32), np.ones(len(verts_arr), dtype=np.float32)

    @staticmethod
    def build_plume_matrices(ship_positions: np.ndarray, ship_rotations: np.ndarray, nozzle_local_offset=(0.0, 0.0, -1.0), exhaust_local_dir=(0.0, 0.0, -1.0), plume_radius: float = 0.45, plume_lengths=2.5) -> np.ndarray:
        n = len(ship_positions)
        mats = np.zeros((n, 4, 4), dtype=np.float32)
        mats[:, 3, 3] = 1.0
        offset_arr = np.asarray(nozzle_local_offset, dtype=np.float32)
        ex_dir = np.asarray(exhaust_local_dir, dtype=np.float32)
        ex_dir /= max(float(np.linalg.norm(ex_dir)), 1e-6)
        up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        alt_ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        ref = alt_ref if abs(float(np.dot(ex_dir, up_ref))) > 0.95 else up_ref
        local_x = np.cross(ref, ex_dir)
        local_x /= max(float(np.linalg.norm(local_x)), 1e-6)
        local_basis = np.column_stack([local_x, np.cross(ex_dir, local_x), ex_dir])
        lengths = np.broadcast_to(np.asarray(plume_lengths, dtype=np.float32), (n,))
        for i in range(n):
            rot = ship_rotations[i]
            mats[i, :3, 3] = ship_positions[i] + rot @ offset_arr
            wb = rot @ local_basis
            mats[i, :3, 0], mats[i, :3, 1], mats[i, :3, 2] = wb[:, 0] * plume_radius, wb[:, 1] * plume_radius, wb[:, 2] * lengths[i]
        return mats

    @staticmethod
    def build_velocity_aligned_matrices(positions: np.ndarray, velocities: np.ndarray, base_radii: np.ndarray, heat_multipliers: np.ndarray) -> np.ndarray:
        n = len(positions)
        mats = np.zeros((n, 4, 4), dtype=np.float32)
        mats[:, 3, 3] = 1.0
        mats[:, :3, 3] = positions
        up_ref, alt_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32), np.array([1.0, 0.0, 0.0], dtype=np.float32)
        for i in range(n):
            vel = np.asarray(velocities[i], dtype=np.float32)
            speed = float(np.linalg.norm(vel))
            fwd = vel / speed if speed > 1e-5 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
            ref = alt_ref if abs(float(np.dot(fwd, up_ref))) > 0.95 else up_ref
            right = np.cross(ref, fwd)
            right /= max(float(np.linalg.norm(right)), 1e-6)
            up = np.cross(fwd, right)
            r = float(base_radii[i]) * 1.35
            stretch = r * (1.2 + min(float(heat_multipliers[i]) - 1.0, 4.0) * 0.45)
            mats[i, :3, 0], mats[i, :3, 1], mats[i, :3, 2] = right * r, up * r, fwd * stretch
        return mats

    @staticmethod
    def predict_trajectory(start_pos: np.ndarray, start_vel: np.ndarray, attractors: list, steps: int = 120, step_dt: float = 0.25, G: float = 1.0, softening: float = 1.5, ignore_body=None) -> np.ndarray:
        massive = [b for b in attractors if b is not ignore_body and getattr(b, "gravity_mass", 0.0) > 0.0]
        if not massive or steps < 2:
            return np.empty((0, 3), dtype=np.float32)
        body_pos = np.array([b.position for b in massive], dtype=np.float64)
        body_gm = np.array([G * b.gravity_mass for b in massive], dtype=np.float64)
        soft_sq = softening * softening
        pos, vel = np.asarray(start_pos, dtype=np.float64).copy(), np.asarray(start_vel, dtype=np.float64).copy()
        pts = np.empty((steps, 3), dtype=np.float32)

        def accel_at(p: np.ndarray) -> np.ndarray:
            diff = body_pos - p
            dist_sq = np.einsum("ij,ij->i", diff, diff) + soft_sq
            return (body_gm * (dist_sq ** (-1.5))) @ diff

        acc = accel_at(pos)
        for k in range(steps):
            pts[k] = pos
            vel += 0.5 * acc * step_dt
            pos += vel * step_dt
            acc = accel_at(pos)
            vel += 0.5 * acc * step_dt
        return pts

    @staticmethod
    def generate_planet_mesh(subdivisions: int = 5, seed: int = 42, sea_level: float = 0.0, height_scale: float = 0.08, frequency: float = 2.2, octaves: int = 5, uniform_color=None):
        t = (1.0 + np.sqrt(5.0)) / 2.0
        verts = np.array([
            [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
            [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
            [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
        ], dtype=np.float32)
        verts /= np.linalg.norm(verts, axis=1, keepdims=True)
        faces = np.array([
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ], dtype=np.int32)

        for _ in range(subdivisions):
            mid_cache, new_verts, new_faces = {}, verts.tolist(), []

            def get_mid(i1: int, i2: int) -> int:
                key = (min(i1, i2), max(i1, i2))
                if key not in mid_cache:
                    mid = 0.5 * (verts[i1] + verts[i2])
                    mid /= np.linalg.norm(mid)
                    mid_cache[key] = len(new_verts)
                    new_verts.append(mid)
                return mid_cache[key]

            for i0, i1, i2 in faces:
                a, b, c = get_mid(i0, i1), get_mid(i1, i2), get_mid(i2, i0)
                new_faces.extend([[i0, a, c], [i1, b, a], [i2, c, b], [a, b, c]])
            verts, faces = np.asarray(new_verts, dtype=np.float32), np.asarray(new_faces, dtype=np.int32)

        shininess = np.zeros(len(verts), dtype=np.float32)
        if height_scale == 0.0 or uniform_color is not None:
            col = uniform_color if uniform_color is not None else (100, 175, 255)
            return verts, np.full((len(verts), 3), col, dtype=np.uint8), faces[:, ::-1], shininess

        gen = OpenSimplex(seed=seed)
        elev = np.zeros(len(verts), dtype=np.float32)
        amp, freq, norm_amp = 1.0, frequency, 0.0
        for _ in range(octaves):
            elev += np.array([gen.noise3(float(x * freq), float(y * freq), float(z * freq)) for x, y, z in verts], dtype=np.float32) * amp
            norm_amp += amp
            amp *= 0.5
            freq *= 2.05
        elev /= norm_amp

        colors = np.zeros((len(verts), 3), dtype=np.float32)
        is_ocean = elev <= sea_level
        latitude = np.abs(verts[:, 1])
        ocean_depth = np.clip((sea_level - elev) / max(1e-4, sea_level + 1.0), 0.0, 1.0)
        colors[is_ocean] = np.array([28.0, 112.0, 192.0]) + (np.array([10.0, 38.0, 115.0]) - np.array([28.0, 112.0, 192.0])) * ocean_depth[is_ocean, None]
        shininess[is_ocean] = 0.9

        land_h = np.clip((elev - sea_level) / max(1e-5, 1.0 - sea_level), 0.0, 1.0)
        sand, desert, forest, highland, snow = np.array([216.0, 198.0, 142.0]), np.array([204.0, 168.0, 108.0]), np.array([42.0, 122.0, 52.0]), np.array([104.0, 98.0, 90.0]), np.array([245.0, 248.0, 255.0])
        for idx in np.flatnonzero(~is_ocean):
            h, lat = land_h[idx], latitude[idx]
            if h < 0.06:
                c = sand
            elif h < 0.45:
                arid = np.exp(-((lat - 0.25) * 6.0) ** 2) * 0.55
                c = forest * (1.0 - arid) + desert * arid
            elif h < 0.72:
                t_rock = (h - 0.45) / 0.27
                c = forest * (1.0 - t_rock) + highland * t_rock
            else:
                t_snow = np.clip((h - 0.72) / 0.20, 0.0, 1.0)
                c = highland * (1.0 - t_snow) + snow * t_snow
            polar_ice = np.clip((lat - 0.76) / 0.14, 0.0, 1.0)
            c = c * (1.0 - polar_ice) + snow * polar_ice
            if polar_ice > 0.5:
                shininess[idx] = 0.35
            colors[idx] = c

        radii = 1.0 + np.where(is_ocean, sea_level, elev) * height_scale
        return verts * radii[:, None], np.clip(colors, 0, 255).astype(np.uint8), faces[:, ::-1], shininess
    @staticmethod
    def ply_to_numpy(source, center: bool = True):
        def get_stream():
            return open(source, "r") if isinstance(source, str) else io.StringIO(source.getvalue())

        num_vertices = num_faces = header_lines = 0
        vertex_props, face_props, current_element = [], [], None
        with get_stream() as f:
            for line in f:
                header_lines += 1
                parts = line.strip().split()
                if not parts:
                    continue
                if parts[0] == "element":
                    current_element = parts[1]
                    if current_element == "vertex":
                        num_vertices = int(parts[2])
                    elif current_element == "face":
                        num_faces = int(parts[2])
                elif parts[0] == "property":
                    if current_element == "vertex":
                        vertex_props.append(parts[-1])
                    elif current_element == "face" and parts[1] != "list":
                        face_props.append(parts[-1])
                elif parts[0] == "end_header":
                    break

        with get_stream() as f:
            raw_verts = np.loadtxt(f, skiprows=header_lines, max_rows=num_vertices, dtype=np.float32)
        vertices = raw_verts[:, [vertex_props.index(k) for k in ("x", "y", "z")]]
        if center and len(vertices) > 0:
            vertices = vertices - vertices.mean(axis=0)

        def find_color_indices(props):
            for keys in (("red", "green", "blue"), ("r", "g", "b"), ("diffuse_red", "diffuse_green", "diffuse_blue")):
                if all(k in props for k in keys):
                    return [props.index(k) for k in keys]
            return None

        v_c_idx, f_c_idx = find_color_indices(vertex_props), find_color_indices(face_props)
        colors = ((raw_verts[:, v_c_idx] * 255.0).astype(np.uint8) if raw_verts[:, v_c_idx].max() <= 1.0 else raw_verts[:, v_c_idx].astype(np.uint8)) if v_c_idx is not None else None
        triangles, face_colors_list = [], []
        with get_stream() as f:
            for _ in range(header_lines + num_vertices):
                next(f)
            for _ in range(num_faces):
                parts = next(f).split()
                v_count = int(parts[0])
                v_indices = [int(x) for x in parts[1 : 1 + v_count]]
                f_col = None
                if f_c_idx is not None:
                    extra = [float(x) for x in parts[1 + v_count :]]
                    raw_fc = [extra[i] for i in f_c_idx]
                    f_col = [int(c * 255) if max(raw_fc) <= 1.0 else int(c) for c in raw_fc]
                if v_count == 3:
                    triangles.append(v_indices)
                    if f_col is not None:
                        face_colors_list.append(f_col)
                elif v_count == 4:
                    triangles.extend([[v_indices[0], v_indices[1], v_indices[2]], [v_indices[0], v_indices[2], v_indices[3]]])
                    if f_col is not None:
                        face_colors_list.extend([f_col, f_col])
        faces = np.array(triangles, dtype=np.int32)
        if colors is None:
            colors = np.array(face_colors_list, dtype=np.uint8) if face_colors_list else np.full((num_vertices, 3), 220, dtype=np.uint8)
        return vertices, colors, faces

    def _create_vao(self, prog, mesh_vbo, inst_vbo):
        if prog is self.ring_prog:
            mesh_layout = (mesh_vbo, "3f 3f 12x 4x", "in_pos", "in_color")
        elif prog in (self.atmo_prog, self.reentry_prog, self.plume_prog):
            mesh_layout = (mesh_vbo, "3f 3f 3f 4x", "in_pos", "in_color", "in_normal")
        else:
            mesh_layout = (mesh_vbo, "3f 3f 3f 1f", "in_pos", "in_color", "in_normal", "in_shininess")
        return self.ctx.vertex_array(
            prog,
            [mesh_layout, (inst_vbo, "4f 4f 4f 4f /i", "in_model_0", "in_model_1", "in_model_2", "in_model_3")],
        )


    def register_mesh(self, vertices: np.ndarray, colors: np.ndarray, faces: np.ndarray, shininess=None, smooth_normals: bool = True, is_atmosphere: bool = False, shader_mode: str | None = None) -> int:
        if shader_mode is None:
            shader_mode = "atmosphere" if is_atmosphere else "standard"
        target_prog = {
            "standard": self.prog,
            "atmosphere": self.atmo_prog,
            "ring": self.ring_prog,
            "cloud": self.cloud_prog,
            "reentry": self.reentry_prog,
            "plume": self.plume_prog,
        }[shader_mode]

        tris_pos = vertices[faces]
        tris_col = np.repeat(colors[:, np.newaxis, :].astype(np.float32) * (1.0 / 255.0), 3, axis=1) if (len(colors) == len(faces) and len(faces) != len(vertices)) else colors[faces].astype(np.float32) * (1.0 / 255.0)
        face_normals = np.cross(tris_pos[:, 1] - tris_pos[:, 0], tris_pos[:, 2] - tris_pos[:, 0])

        if smooth_normals:
            vert_normals = np.zeros_like(vertices, dtype=np.float32)
            for k in range(3):
                np.add.at(vert_normals, faces[:, k], face_normals)
            vert_normals *= (1.0 / np.sqrt(np.einsum("ij,ij->i", vert_normals, vert_normals) + 1e-8))[:, np.newaxis]
            tris_norm = vert_normals[faces]
        else:
            face_normals *= (1.0 / np.sqrt(np.einsum("ij,ij->i", face_normals, face_normals) + 1e-8))[:, np.newaxis]
            tris_norm = np.repeat(face_normals[:, np.newaxis, :], 3, axis=1)

        tris_shine = np.zeros((len(faces), 3, 1), dtype=np.float32) if shininess is None else shininess[faces][:, :, np.newaxis].astype(np.float32)
        num_verts = len(faces) * 3
        vertex_data = np.empty((num_verts, 10), dtype=np.float32)
        vertex_data[:, 0:3], vertex_data[:, 3:6], vertex_data[:, 6:9], vertex_data[:, 9:10] = tris_pos.reshape(-1, 3), tris_col.reshape(-1, 3), tris_norm.reshape(-1, 3), tris_shine.reshape(-1, 1)

        mesh_vbo = self.ctx.buffer(vertex_data.tobytes())
        initial_cap = self.INSTANCE_STRIDE_BYTES * 16
        inst_vbo = self.ctx.buffer(reserve=initial_cap, dynamic=True)
        vao = self._create_vao(target_prog, mesh_vbo, inst_vbo)

        mesh_id = self._next_mesh_id
        self._next_mesh_id += 1
        self._meshes[mesh_id] = {"mesh_vbo": mesh_vbo, "inst_vbo": inst_vbo, "vao": vao, "prog": target_prog, "num_verts": num_verts, "capacity": initial_cap}
        return mesh_id

    def set_stars(self, stars: list) -> None:
        count = min(len(stars), self.MAX_STARS)
        positions = np.zeros((self.MAX_STARS, 3), dtype=np.float32)
        colors = np.zeros((self.MAX_STARS, 3), dtype=np.float32)
        for i in range(count):
            positions[i] = stars[i].position
            colors[i] = stars[i].light_color * stars[i].light_intensity
        for prog in (self.prog, self.atmo_prog, self.ring_prog, self.cloud_prog):
            prog["u_num_stars"].value = count
            prog["u_star_positions"].write(positions.tobytes())
            prog["u_star_colors"].write(colors.tobytes())

    def _draw_mesh_batches(self, batches: dict[int, np.ndarray]) -> None:
        for mesh_id, model_mats in batches.items():
            if model_mats is None or len(model_mats) == 0:
                continue
            entry = self._meshes[mesh_id]
            col_major_bytes = np.ascontiguousarray(np.swapaxes(model_mats, 1, 2)).tobytes()
            if len(col_major_bytes) > entry["capacity"]:
                entry["vao"].release()
                entry["inst_vbo"].release()
                entry["capacity"] = int(len(col_major_bytes) * 1.5)
                entry["inst_vbo"] = self.ctx.buffer(reserve=entry["capacity"], dynamic=True)
                entry["vao"] = self._create_vao(entry["prog"], entry["mesh_vbo"], entry["inst_vbo"])
            entry["inst_vbo"].write(col_major_bytes)
            entry["vao"].render(moderngl.TRIANGLES, vertices=entry["num_verts"], instances=len(model_mats))

    def _draw_orbit_lines(self, orbit_trails: list, vp_bytes: bytes) -> None:
        if not orbit_trails:
            return
        segments = []
        for pts, color in orbit_trails:
            pts_arr = np.asarray(pts, dtype=np.float32)
            if len(pts_arr) < 2:
                continue
            alphas = np.linspace(0.05, 0.75, len(pts_arr), dtype=np.float32)
            seg_verts = np.empty(((len(pts_arr) - 1) * 2, 7), dtype=np.float32)
            seg_verts[0::2, :3], seg_verts[1::2, :3] = pts_arr[:-1], pts_arr[1:]
            seg_verts[:, 3:6] = color
            seg_verts[0::2, 6], seg_verts[1::2, 6] = alphas[:-1], alphas[1:]
            segments.append(seg_verts)
        if not segments:
            return

        packed = np.concatenate(segments, axis=0)
        raw_bytes = packed.tobytes()
        if len(raw_bytes) > self._line_capacity:
            self._line_vao.release()
            self._line_vbo.release()
            self._line_capacity = int(len(raw_bytes) * 1.5)
            self._line_vbo = self.ctx.buffer(reserve=self._line_capacity, dynamic=True)
            self._line_vao = self.ctx.vertex_array(self.line_prog, [(self._line_vbo, "3f 4f", "in_pos", "in_color")])

        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        self.line_prog["u_vp"].write(vp_bytes)
        self._line_vbo.write(raw_bytes)
        self._line_vao.render(moderngl.LINES, vertices=len(packed))
        self.ctx.disable(moderngl.BLEND)

    def _run_bloom_postprocess(self) -> None:
        fb_w, fb_h = self.ctx.screen.size
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)

        self._bloom_fbo_a.use()
        self.ctx.viewport = (0, 0, self._bloom_tex_a.width, self._bloom_tex_a.height)
        self._hdr_tex.use(location=0)
        self.bright_prog["u_scene"].value = 0
        self.bright_prog["u_threshold"].value = 1.05
        self._bright_vao.render(moderngl.TRIANGLES)

        for _ in range(2):
            self._bloom_fbo_b.use()
            self._bloom_tex_a.use(location=0)
            self.blur_prog["u_tex"].value = 0
            self.blur_prog["u_direction"].value = (1.0, 0.0)
            self._blur_vao.render(moderngl.TRIANGLES)

            self._bloom_fbo_a.use()
            self._bloom_tex_b.use(location=0)
            self.blur_prog["u_tex"].value = 0
            self.blur_prog["u_direction"].value = (0.0, 1.0)
            self._blur_vao.render(moderngl.TRIANGLES)

        self.ctx.screen.use()
        self.ctx.viewport = (0, 0, fb_w, fb_h)
        self._hdr_tex.use(location=0)
        self._bloom_tex_a.use(location=1)
        self.comp_prog["u_scene"].value = 0
        self.comp_prog["u_bloom"].value = 1
        self.comp_prog["u_bloom_strength"].value = self.bloom_strength
        self.comp_prog["u_exposure"].value = self.exposure
        self._comp_vao.render(moderngl.TRIANGLES)

        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)

    @staticmethod
    def build_model_matrices(positions: np.ndarray, scales=1.0, rotations_3x3: np.ndarray | None = None) -> np.ndarray:
        n = len(positions)
        mats = np.zeros((n, 4, 4), dtype=np.float32)
        mats[:, 3, 3] = 1.0
        mats[:, :3, 3] = positions

        scale_arr = np.asarray(scales, dtype=np.float32)
        if scale_arr.ndim == 0:
            scale_mat = np.broadcast_to(np.eye(3, dtype=np.float32) * scale_arr, (n, 3, 3))
        elif scale_arr.ndim == 1:
            if scale_arr.shape[0] == 3 and n != 3:
                scale_mat = np.broadcast_to(np.diag(scale_arr), (n, 3, 3))
            else:
                scale_mat = np.zeros((n, 3, 3), dtype=np.float32)
                scale_mat[:, 0, 0] = scale_arr
                scale_mat[:, 1, 1] = scale_arr
                scale_mat[:, 2, 2] = scale_arr
        else:
            scale_mat = np.zeros((n, 3, 3), dtype=np.float32)
            scale_mat[:, 0, 0], scale_mat[:, 1, 1], scale_mat[:, 2, 2] = scale_arr[:, 0], scale_arr[:, 1], scale_arr[:, 2]

        mats[:, :3, :3] = (rotations_3x3 @ scale_mat) if rotations_3x3 is not None else scale_mat
        return mats

    def render_instanced(
        self,
        camera_pos,
        instances_by_mesh: dict[int, np.ndarray],
        atmosphere_instances: dict[int, np.ndarray] | None = None,
        corona_instances: dict[int, np.ndarray] | None = None,
        ring_instances: dict[int, np.ndarray] | None = None,
        cloud_instances: dict[int, np.ndarray] | None = None,
        reentry_instances: dict[int, np.ndarray] | None = None,
        plume_instances: dict[int, np.ndarray] | None = None,
        emissive_mesh_ids: set[int] | None = None,
        orbit_trails: list | None = None,
        camera_target=(0.0, 0.0, 0.0),
        up=(0.0, 1.0, 0.0),
        fps: int = 60,
    ) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False

        dt_sec = self.clock.get_time() * 0.001
        self._elapsed_time += dt_sec if dt_sec > 0.0 else (1.0 / max(fps, 1))

        fb_w, fb_h = self.ctx.screen.size
        self._hdr_fbo.use()
        self.ctx.viewport = (0, 0, fb_w, fb_h)
        self.ctx.clear(*self.bg_color, 1.0)

        view_mat = self._look_at_matrix(camera_pos, camera_target, up)
        vp_mat = self.proj_mat @ view_mat
        vp_bytes = np.ascontiguousarray(vp_mat.T).tobytes()
        cam_tuple = tuple(np.asarray(camera_pos, dtype=np.float32))

        view_rot_only = view_mat.copy()
        view_rot_only[:3, 3] = 0.0
        vp_rot = self.proj_mat @ view_rot_only
        self.ctx.depth_func = "<="
        self.ctx.depth_mask = False
        self.ctx.disable(moderngl.CULL_FACE)
        self.sky_prog["u_vp_rot_only"].write(np.ascontiguousarray(vp_rot.T).tobytes())
        self._sky_vao.render(moderngl.TRIANGLES)
        self.ctx.enable(moderngl.CULL_FACE)
        self.ctx.depth_mask = True
        self.ctx.depth_func = "<"

        if orbit_trails:
            self._draw_orbit_lines(orbit_trails, vp_bytes)

        self.prog["u_vp"].write(vp_bytes)
        self.prog["u_camera_pos"].value = cam_tuple

        emissive_ids = emissive_mesh_ids or set()
        emissive_batches = {k: v for k, v in instances_by_mesh.items() if k in emissive_ids}
        solid_batches = {k: v for k, v in instances_by_mesh.items() if k not in emissive_ids}

        if emissive_batches:
            self.prog["u_ambient"].value = 1.0
            self._draw_mesh_batches(emissive_batches)

        if solid_batches:
            self.prog["u_ambient"].value = 0.04
            self._draw_mesh_batches(solid_batches)

        if cloud_instances or ring_instances:
            self.ctx.enable(moderngl.BLEND)
            self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            self.ctx.depth_mask = False

            if cloud_instances:
                self.cloud_prog["u_vp"].write(vp_bytes)
                self.cloud_prog["u_camera_pos"].value = cam_tuple
                self.cloud_prog["u_time"].value = float(self._elapsed_time)
                self._draw_mesh_batches(cloud_instances)

            if ring_instances:
                self.ctx.disable(moderngl.CULL_FACE)
                self.ring_prog["u_vp"].write(vp_bytes)
                self.ring_prog["u_camera_pos"].value = cam_tuple
                self._draw_mesh_batches(ring_instances)
                self.ctx.enable(moderngl.CULL_FACE)

            self.ctx.depth_mask = True
            self.ctx.disable(moderngl.BLEND)

        if corona_instances or atmosphere_instances or reentry_instances or plume_instances:
            self.ctx.enable(moderngl.BLEND)
            self.ctx.blend_func = (moderngl.ONE, moderngl.ONE)
            self.ctx.depth_mask = False

            if corona_instances or atmosphere_instances:
                self.ctx.cull_face = "front"
                self.atmo_prog["u_vp"].write(vp_bytes)
                self.atmo_prog["u_camera_pos"].value = cam_tuple

                if corona_instances:
                    self.atmo_prog["u_is_corona"].value = 1
                    self._draw_mesh_batches(corona_instances)

                if atmosphere_instances:
                    self.atmo_prog["u_is_corona"].value = 0
                    self._draw_mesh_batches(atmosphere_instances)

                self.ctx.cull_face = "back"

            if reentry_instances:
                self.ctx.disable(moderngl.CULL_FACE)
                self.reentry_prog["u_vp"].write(vp_bytes)
                self.reentry_prog["u_camera_pos"].value = cam_tuple
                self.reentry_prog["u_time"].value = float(self._elapsed_time)
                self._draw_mesh_batches(reentry_instances)
                self.ctx.enable(moderngl.CULL_FACE)

            if plume_instances:
                self.ctx.disable(moderngl.CULL_FACE)
                self.plume_prog["u_vp"].write(vp_bytes)
                self.plume_prog["u_camera_pos"].value = cam_tuple
                self.plume_prog["u_time"].value = float(self._elapsed_time)
                self._draw_mesh_batches(plume_instances)
                self.ctx.enable(moderngl.CULL_FACE)

            self.ctx.depth_mask = True
            self.ctx.disable(moderngl.BLEND)

        self._run_bloom_postprocess()
        pygame.display.flip()
        if fps > 0:
            self.clock.tick(fps)
        return True

    def close(self):
        for obj in (
            self._sky_vao, self._sky_vbo, self._line_vao, self._line_vbo,
            self._bright_vao, self._blur_vao, self._comp_vao, self._quad_vbo,
            self._hdr_fbo, self._hdr_tex, self._hdr_depth,
            self._bloom_fbo_a, self._bloom_fbo_b, self._bloom_tex_a, self._bloom_tex_b,
        ):
            obj.release()
        for entry in self._meshes.values():
            entry["vao"].release()
            entry["mesh_vbo"].release()
            entry["inst_vbo"].release()
        self.ctx.release()
        pygame.quit()

    @staticmethod
    def _perspective_matrix(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
        f = 1.0 / np.tan(np.radians(fov_deg) / 2.0)
        return np.array([
            [f / aspect, 0, 0, 0],
            [0, f, 0, 0],
            [0, 0, (far + near) / (near - far), (2 * far * near) / (near - far)],
            [0, 0, -1, 0],
        ], dtype=np.float32)

    @staticmethod
    def _look_at_matrix(eye, target, up=(0.0, 1.0, 0.0)) -> np.ndarray:
        eye_arr, target_arr, up_arr = np.asarray(eye, dtype=np.float32), np.asarray(target, dtype=np.float32), np.asarray(up, dtype=np.float32)
        forward = target_arr - eye_arr
        f_norm = np.linalg.norm(forward)
        forward = (forward / f_norm) if f_norm >= 1e-8 else np.array([0.0, 0.0, -1.0], dtype=np.float32)
        right = np.cross(forward, up_arr)
        r_norm = np.linalg.norm(right)
        if r_norm < 1e-8:
            fallback = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(forward[1]) > 0.99 else up_arr
            right = np.cross(forward, fallback)
            r_norm = np.linalg.norm(right)
        right /= r_norm
        true_up = np.cross(right, forward)
        view = np.eye(4, dtype=np.float32)
        view[0, :3], view[1, :3], view[2, :3] = right, true_up, -forward
        view[0, 3], view[1, 3], view[2, 3] = -np.dot(right, eye_arr), -np.dot(true_up, eye_arr), np.dot(forward, eye_arr)
        return view
