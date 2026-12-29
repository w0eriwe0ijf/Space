import heapq
from jaxtyping import Float, Int
import numpy as np
from scipy.spatial import ConvexHull


class MeshHelper:
    def __init__(self):
        pass

    @staticmethod
    def get_volume(vertices: Float[np.ndarray, "N 3"], faces: Int[np.ndarray, "M 3"]) -> float:
        if len(vertices) == 0 or len(faces) == 0:
            return 0.0

        vertices_f64 = vertices.astype(np.float64, copy=True)
        vertices_f64 -= vertices_f64[0]

        v0 = vertices_f64[faces[:, 0]]
        v1 = vertices_f64[faces[:, 1]]
        v2 = vertices_f64[faces[:, 2]]

        crossed = np.cross(v1, v2)
        dotted = np.sum(crossed * v0, axis=1)
        return float(abs(np.sum(dotted)) / 6.0)

    @staticmethod
    def clean_up(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(vertices) == 0 or len(faces) == 0:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int32)

        tolerance = 1e-7
        grid_keys = np.round(vertices / tolerance).astype(np.int64)
        _, unique_indices, inverse_indices = np.unique(
            grid_keys, axis=0, return_index=True, return_inverse=True
        )
        non_duplicates = vertices[unique_indices]
        new_faces = inverse_indices[faces]

        valid = (
            (new_faces[:, 0] != new_faces[:, 1])
            & (new_faces[:, 1] != new_faces[:, 2])
            & (new_faces[:, 0] != new_faces[:, 2])
        )
        clean_faces = new_faces[valid]
        if len(clean_faces) == 0:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int32)

        used_vertices = np.unique(clean_faces)
        final_vertices = non_duplicates[used_vertices]

        remap = np.zeros(len(non_duplicates), dtype=np.int32)
        remap[used_vertices] = np.arange(len(used_vertices), dtype=np.int32)
        final_faces = remap[clean_faces]

        return final_vertices, final_faces

    @staticmethod
    def bounding_sphere(vertices: np.ndarray) -> tuple[np.ndarray, float]:
        if len(vertices) == 0:
            return np.zeros(3, dtype=np.float64), 0.0

        p0 = vertices[0]
        diff0 = vertices - p0
        p1_idx = int(np.argmax(np.einsum("ij,ij->i", diff0, diff0)))
        p1 = vertices[p1_idx]

        diff1 = vertices - p1
        p2_idx = int(np.argmax(np.einsum("ij,ij->i", diff1, diff1)))
        p2 = vertices[p2_idx]

        center = 0.5 * (p1 + p2)
        radius = 0.5 * float(np.linalg.norm(p1 - p2))

        while True:
            diff = vertices - center
            dist_sq = np.einsum("ij,ij->i", diff, diff)
            max_idx = int(np.argmax(dist_sq))
            max_dist = float(np.sqrt(dist_sq[max_idx]))

            if max_dist <= radius + 1e-12:
                break

            new_radius = 0.5 * (radius + max_dist)
            unit_dir = diff[max_idx] / max_dist
            center = center + unit_dir * (new_radius - radius)
            radius = new_radius

        return center, radius


class SlicingHelper:
    def __init__(self):
        pass

    @staticmethod
    def _ear_clip_2d(pts2d: np.ndarray, loop_indices: list[int]) -> list[list[int]]:
        poly = list(loop_indices)
        area = 0.0
        for i in range(len(poly)):
            p1, p2 = pts2d[poly[i]], pts2d[poly[(i + 1) % len(poly)]]
            area += p1[0] * p2[1] - p2[0] * p1[1]
        if area < 0.0:
            poly.reverse()

        def cross2d(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

        def point_in_tri(p, a, b, c):
            return (
                cross2d(a, b, p) >= -1e-10
                and cross2d(b, c, p) >= -1e-10
                and cross2d(c, a, p) >= -1e-10
            )

        tris = []
        guard = 0
        max_iters = len(poly) * len(poly)
        while len(poly) > 3 and guard < max_iters:
            guard += 1
            ear_found = False
            n = len(poly)
            for i in range(n):
                i_prev = poly[(i - 1) % n]
                i_curr = poly[i]
                i_next = poly[(i + 1) % n]
                a, b, c = pts2d[i_prev], pts2d[i_curr], pts2d[i_next]

                if cross2d(a, b, c) <= 1e-10:
                    continue
                if any(
                    point_in_tri(pts2d[p], a, b, c)
                    for p in poly
                    if p not in (i_prev, i_curr, i_next)
                ):
                    continue

                tris.append([i_prev, i_curr, i_next])
                poly.pop(i)
                ear_found = True
                break
            if not ear_found:
                break

        if len(poly) == 3:
            tris.append(poly)
        return tris

    @staticmethod
    def cap_cut_loops(
        vertices: np.ndarray,
        cut_edges: list[tuple[int, int]],
        plane_point: np.ndarray,
        plane_normal: np.ndarray,
    ) -> np.ndarray:
        if not cut_edges:
            return np.empty((0, 3), dtype=np.int32)

        tol = 1e-7
        key_to_id = {}

        def canonical(idx: int) -> int:
            key = tuple(np.round(vertices[idx] / tol).astype(np.int64))
            return key_to_id.setdefault(key, idx)

        next_vert = {}
        for u, v in cut_edges:
            cu, cv = canonical(u), canonical(v)
            if cu != cv:
                next_vert[cu] = cv

        helper = (
            np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if abs(plane_normal[0]) < 0.9
            else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        )
        u_axis = np.cross(plane_normal, helper)
        u_axis /= np.linalg.norm(u_axis) + 1e-12
        v_axis = np.cross(plane_normal, u_axis)

        rel = vertices - plane_point
        pts2d = np.column_stack([rel @ u_axis, rel @ v_axis])

        visited = set()
        cap_tris = []
        for start in list(next_vert.keys()):
            if start in visited:
                continue
            loop = []
            curr = start
            while curr not in visited and curr in next_vert:
                visited.add(curr)
                loop.append(curr)
                curr = next_vert[curr]

            if len(loop) >= 3:
                for tri in SlicingHelper._ear_clip_2d(pts2d, loop):
                    n = np.cross(
                        vertices[tri[1]] - vertices[tri[0]],
                        vertices[tri[2]] - vertices[tri[0]],
                    )
                    if np.dot(n, -plane_normal) < 0.0:
                        tri = [tri[0], tri[2], tri[1]]
                    cap_tris.append(tri)

        return (
            np.asarray(cap_tris, dtype=np.int32)
            if cap_tris
            else np.empty((0, 3), dtype=np.int32)
        )

    @staticmethod
    def slice_halfspace(
        vertices: np.ndarray,
        faces: np.ndarray,
        plane_point: np.ndarray,
        plane_normal: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if len(vertices) == 0 or len(faces) == 0:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int32)

        norm_len = float(np.linalg.norm(plane_normal))
        if norm_len < 1e-12:
            return vertices.copy(), faces.copy()
        n = plane_normal / norm_len

        d = (vertices - plane_point) @ n
        tri_d = d[faces]
        kept_counts = np.sum(tri_d >= 0.0, axis=1)

        full_kept_faces = faces[kept_counts == 3]
        straddle_faces = faces[(kept_counts == 1) | (kept_counts == 2)]

        if len(full_kept_faces) == 0 and len(straddle_faces) == 0:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int32)

        out_verts = vertices.tolist()
        split_faces = []
        cut_edges = []

        for tri in straddle_faces:
            i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
            d0, d1, d2 = float(d[i0]), float(d[i1]), float(d[i2])

            poly = []
            exit_pt = None
            entry_pt = None
            corners = ((i0, d0), (i1, d1), (i2, d2))

            for k in range(3):
                a, da = corners[k]
                b, db = corners[(k + 1) % 3]

                if da >= 0.0:
                    poly.append(a)

                if (da >= 0.0) != (db >= 0.0):
                    t = da / (da - db)
                    pt = vertices[a] + t * (vertices[b] - vertices[a])
                    out_verts.append(pt)
                    new_idx = len(out_verts) - 1
                    poly.append(new_idx)

                    if da >= 0.0:
                        exit_pt = new_idx
                    else:
                        entry_pt = new_idx

            if len(poly) >= 3:
                split_faces.append([poly[0], poly[1], poly[2]])
            if len(poly) == 4:
                split_faces.append([poly[0], poly[2], poly[3]])

            if exit_pt is not None and entry_pt is not None and exit_pt != entry_pt:
                cut_edges.append((exit_pt, entry_pt))

        verts_arr = np.asarray(out_verts, dtype=np.float64)
        face_blocks = [full_kept_faces] if len(full_kept_faces) > 0 else []
        if split_faces:
            face_blocks.append(np.asarray(split_faces, dtype=np.int32))

        cap_faces = SlicingHelper.cap_cut_loops(verts_arr, cut_edges, plane_point, n)
        if len(cap_faces) > 0:
            face_blocks.append(cap_faces)

        if not face_blocks:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int32)

        faces_arr = np.vstack(face_blocks)
        return MeshHelper.clean_up(verts_arr, faces_arr)


class NumpyArrayToConvex:
    def __init__(
        self,
        vertices: Float[np.ndarray, "N 3"],
        faces: Int[np.ndarray, "M 3"],
        proxy_grid: int = 64,
    ):
        verts_f64 = np.asarray(vertices, dtype=np.float64)
        faces_i32 = np.asarray(faces, dtype=np.int32)
        self.vertices, self.faces = MeshHelper.clean_up(verts_f64, faces_i32)
        self.past_conversions: dict[float, list[dict]] = {}

    @staticmethod
    def _extract_clean_hull(vertices: np.ndarray, hull: ConvexHull) -> tuple[np.ndarray, np.ndarray]:
        used = np.unique(hull.simplices)
        hull_verts = vertices[used]

        remap = np.zeros(len(vertices), dtype=np.int32)
        remap[used] = np.arange(len(used), dtype=np.int32)
        hull_faces = remap[hull.simplices].astype(np.int32)

        centroid = hull_verts.mean(axis=0)
        v0 = hull_verts[hull_faces[:, 0]]
        v1 = hull_verts[hull_faces[:, 1]]
        v2 = hull_verts[hull_faces[:, 2]]
        normals = np.cross(v1 - v0, v2 - v0)
        face_centers = (v0 + v1 + v2) / 3.0
        inward = np.einsum("ij,ij->i", normals, face_centers - centroid) < 0.0
        hull_faces[inward] = hull_faces[inward][:, ::-1]

        return hull_verts, hull_faces

    @staticmethod
    def _split_connected_components(vertices: np.ndarray, faces: np.ndarray) -> list[np.ndarray]:
        """Separates disconnected parts (e.g., floating blocks + main ship) into separate vertex sets."""
        n_verts = len(vertices)
        parent = np.arange(n_verts, dtype=np.int32)

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for f in faces:
            r0, r1, r2 = find(int(f[0])), find(int(f[1])), find(int(f[2]))
            if r0 != r1:
                parent[r1] = r0
            if r0 != r2:
                parent[r2] = r0

        comps: dict[int, list[int]] = {}
        for idx in range(n_verts):
            root = find(idx)
            comps.setdefault(root, []).append(idx)

        return [vertices[idxs] for idxs in comps.values() if len(idxs) >= 4]

    @staticmethod
    def _voxelize_points(pts: np.ndarray, grid_res: int) -> tuple[np.ndarray, float]:
        """Converts surface points into a solid-filled 3D voxel grid + voxel volume."""
        b_min = pts.min(axis=0)
        b_max = pts.max(axis=0)
        span = np.maximum(b_max - b_min, 1e-6)
        voxel_size = float(np.max(span)) / grid_res

        coords = np.floor((pts - b_min) / voxel_size).astype(np.int32)
        coords = np.clip(coords, 0, grid_res - 1)
        occ = np.zeros((grid_res, grid_res, grid_res), dtype=bool)
        occ[coords[:, 0], coords[:, 1], coords[:, 2]] = True

        # Fill interior along X, Y, Z scanlines so hollow shells become solid voxel volumes
        for axis in range(3):
            csum_fwd = np.cumsum(occ, axis=axis) > 0
            csum_bwd = np.flip(np.cumsum(np.flip(occ, axis=axis), axis=axis) > 0, axis=axis)
            occ |= (csum_fwd & csum_bwd)

        filled_idx = np.argwhere(occ)
        voxel_centers = b_min + (filled_idx + 0.5) * voxel_size
        return voxel_centers, voxel_size

    @staticmethod
    def _split_voxel_islands(vox_pts: np.ndarray, vox_size: float) -> list[np.ndarray]:
        """Separates disconnected voxel clusters after a cut so hulls never bridge empty gaps."""
        if len(vox_pts) <= 4:
            return [vox_pts]
        grid_coords = np.round((vox_pts - vox_pts.min(axis=0)) / vox_size).astype(np.int32)
        coord_to_idx = {tuple(c): i for i, c in enumerate(grid_coords)}
        visited = np.zeros(len(vox_pts), dtype=bool)
        islands = []

        neighbors = [
            (dx, dy, dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
            if (dx, dy, dz) != (0, 0, 0)
        ]

        for start in range(len(vox_pts)):
            if visited[start]:
                continue
            stack = [start]
            visited[start] = True
            comp = []
            while stack:
                curr = stack.pop()
                comp.append(curr)
                cx, cy, cz = grid_coords[curr]
                for dx, dy, dz in neighbors:
                    nb = coord_to_idx.get((cx + dx, cy + dy, cz + dz))
                    if nb is not None and not visited[nb]:
                        visited[nb] = True
                        stack.append(nb)
            if len(comp) >= 1:
                islands.append(vox_pts[comp])

        return islands if len(islands) > 1 else [vox_pts]


    def get_convex_pieces(self, accuracy: float = 0.5, max_hulls: int = 0) -> list[dict]:
        acc = float(np.clip(accuracy, 0.0, 1.0))
        cache_key = round(acc, 3)
        if cache_key in self.past_conversions:
            return self.past_conversions[cache_key]

        if len(self.vertices) < 4:
            return []

        # 0% -> 1 single outer bounding hull
        if acc <= 0.0:
            hull = ConvexHull(self.vertices, qhull_options="QJ")
            h_verts, h_faces = self._extract_clean_hull(self.vertices, hull)
            center, radius = MeshHelper.bounding_sphere(h_verts)
            res = [{"vertices": h_verts, "faces": h_faces, "center": center, "radius": radius}]
            self.past_conversions[cache_key] = res
            return res

        # Ultra-dense surface sampling so thin wings, fins, and small parts have zero gaps
        v0, v1, v2 = (
            self.vertices[self.faces[:, 0]],
            self.vertices[self.faces[:, 1]],
            self.vertices[self.faces[:, 2]],
        )
        tri_centers = (v0 + v1 + v2) / 3.0
        edge_mids = np.vstack([0.5 * (v0 + v1), 0.5 * (v1 + v2), 0.5 * (v0 + v2)])
        q_pts = np.vstack([
            0.5 * (v0 + tri_centers),
            0.5 * (v1 + tri_centers),
            0.5 * (v2 + tri_centers),
        ])
        dense_pts = np.vstack([self.vertices, tri_centers, edge_mids, q_pts])

        components = self._split_connected_components(self.vertices, self.faces)
        if not components:
            components = [self.vertices]

        # At 100%, use a 140^3 voxel grid + 11 swept planes across both world and PCA axes
        grid_res = 24 if acc < 0.4 else (48 if acc < 0.99 else 140)
        unlimited_hulls = max_hulls <= 0
        target_hulls = float("inf") if unlimited_hulls else max(8, int(acc * max_hulls))

        concavity_tol = 0.0 if acc >= 1.0 else (0.35 * (1.0 - acc) ** 2.5 + 0.015)
        split_fracs = (
            (0.3, 0.5, 0.7)
            if acc < 0.6
            else (np.linspace(0.15, 0.85, 7) if acc < 0.99 else np.linspace(0.1, 0.9, 11))
        )

        heap = []
        counter = 0

        def make_voxel_node(vox_pts: np.ndarray, vox_size: float):
            nonlocal counter
            if len(vox_pts) == 0:
                return None
            half = 0.5 * vox_size
            offsets = np.array([
                [-half, -half, -half], [half, -half, -half],
                [-half,  half, -half], [half,  half, -half],
                [-half, -half,  half], [half, -half,  half],
                [-half,  half,  half], [half,  half,  half],
            ])
            corners = (vox_pts[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
            try:
                hull = ConvexHull(corners, qhull_options="QJ")
            except Exception:
                return None
            solid_vol = len(vox_pts) * (vox_size ** 3)
            vol_loss = max(0.0, float(hull.volume) - solid_vol)
            counter += 1
            return (-vol_loss, counter, vox_pts, vox_size, hull, solid_vol)

        total_solid_vol = 0.0
        total_loss = 0.0
        for comp_verts in components:
            bmin, bmax = comp_verts.min(axis=0) - 1e-5, comp_verts.max(axis=0) + 1e-5
            mask = np.all((dense_pts >= bmin) & (dense_pts <= bmax), axis=1)
            comp_dense = dense_pts[mask] if np.any(mask) else comp_verts
            vox_pts, vox_size = self._voxelize_points(comp_dense, grid_res)
            for island in self._split_voxel_islands(vox_pts, vox_size):
                node = make_voxel_node(island, vox_size)
                if node is not None:
                    total_loss += -node[0]
                    total_solid_vol += node[5]
                    heapq.heappush(heap, node)

        allowed_loss = total_solid_vol * concavity_tol
        world_axes = [
            np.array([1.0, 0.0, 0.0], dtype=np.float64),
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
        ]

        step = 0
        while heap and total_loss > allowed_loss and len(heap) < target_hulls:
            step += 1
            if step % 10 == 0:
                try:
                    import pygame
                    if pygame.get_init():
                        pygame.event.pump()
                except Exception:
                    pass

            neg_loss, _, vox_pts, vox_size, hull, solid_vol = heapq.heappop(heap)
            parent_loss = -neg_loss
            voxel_vol = vox_size ** 3

            # Stop only when excess volume is smaller than 0.1 of a single voxel
            stop_floor = voxel_vol * (0.1 if acc >= 1.0 else 0.5)
            if -neg_loss <= stop_floor or parent_loss <= stop_floor:
                counter += 1
                heapq.heappush(heap, (0.0, counter, vox_pts, vox_size, hull, solid_vol))
                break

            # Test both world axes AND diagonal PCA axes at 100% so angled wings cut cleanly
            candidate_normals = list(world_axes)
            if acc >= 0.85 and len(vox_pts) >= 8:
                centered = vox_pts - vox_pts.mean(axis=0)
                _, _, vh = np.linalg.svd(centered, full_matrices=False)
                candidate_normals.extend([vh[0], vh[1], vh[2]])

            best_children = None
            best_child_loss = parent_loss * (1.0 - 1e-6 if acc >= 1.0 else 0.97)

            for normal in candidate_normals:
                norm = float(np.linalg.norm(normal))
                if norm < 1e-12:
                    continue
                n = normal / norm
                proj = vox_pts @ n
                c_min, c_max = float(proj.min()), float(proj.max())
                if c_max - c_min < vox_size * 1.05:
                    continue

                for frac in split_fracs:
                    split_val = c_min + float(frac) * (c_max - c_min)
                    left_mask = proj <= split_val
                    right_mask = ~left_mask
                    if not np.any(left_mask) or not np.any(right_mask):
                        continue

                    child_nodes = []
                    c_loss = 0.0
                    valid = True
                    for side_pts in (vox_pts[left_mask], vox_pts[right_mask]):
                        for island in self._split_voxel_islands(side_pts, vox_size):
                            nd = make_voxel_node(island, vox_size)
                            if nd is None:
                                valid = False
                                break
                            child_nodes.append(nd)
                            c_loss += -nd[0]
                        if not valid:
                            break

                    if valid and c_loss < best_child_loss:
                        best_child_loss = c_loss
                        best_children = child_nodes

            if best_children is None:
                counter += 1
                heapq.heappush(heap, (0.0, counter, vox_pts, vox_size, hull, solid_vol))
                continue

            total_loss = max(0.0, total_loss - parent_loss + best_child_loss)
            for ch in best_children:
                heapq.heappush(heap, ch)

        # Snap each voxel cluster back to the exact original mesh surface points inside it
        raw_hulls = []
        for _, _, vox_pts, vox_size, hull, _ in heap:
            final_hull = hull
            if acc >= 0.85:
                margin = vox_size * 0.75
                bmin = vox_pts.min(axis=0) - margin
                bmax = vox_pts.max(axis=0) + margin
                in_box = dense_pts[np.all((dense_pts >= bmin) & (dense_pts <= bmax), axis=1)]
                if len(in_box) >= 4:
                    # Keep only surface points that actually lie inside this voxel cluster's hull
                    eq = hull.equations
                    inside_hull = np.all((in_box @ eq[:, :3].T + eq[:, 3]) <= vox_size * 0.5, axis=1)
                    snapped_pts = in_box[inside_hull]
                    if len(snapped_pts) >= 4:
                        try:
                            final_hull = ConvexHull(snapped_pts, qhull_options="QJ")
                        except Exception:
                            final_hull = hull
            raw_hulls.append((final_hull, float(final_hull.volume)))

        # Strict lossless merge pass: combine adjacent hulls only if union adds near-zero volume
        merge_tol = 1.00005 if acc >= 1.0 else 1.002
        merged = True
        while merged and len(raw_hulls) > 1:
            merged = False
            for i in range(len(raw_hulls)):
                h_a, vol_a = raw_hulls[i]
                pts_a = h_a.points[np.unique(h_a.simplices)]
                bmin_a, bmax_a = pts_a.min(axis=0) - 1e-4, pts_a.max(axis=0) + 1e-4

                for j in range(i + 1, len(raw_hulls)):
                    h_b, vol_b = raw_hulls[j]
                    pts_b = h_b.points[np.unique(h_b.simplices)]
                    if np.any(pts_b.max(axis=0) < bmin_a) or np.any(pts_b.min(axis=0) > bmax_a):
                        continue
                    try:
                        union_hull = ConvexHull(np.vstack([pts_a, pts_b]), qhull_options="QJ")
                    except Exception:
                        continue
                    if float(union_hull.volume) <= (vol_a + vol_b) * merge_tol:
                        raw_hulls[i] = (union_hull, float(union_hull.volume))
                        raw_hulls.pop(j)
                        merged = True
                        break
                if merged:
                    break

        pieces = []
        for hull, _ in raw_hulls:
            h_verts, h_faces = self._extract_clean_hull(hull.points, hull)
            center, radius = MeshHelper.bounding_sphere(h_verts)
            pieces.append({
                "vertices": h_verts,
                "faces": h_faces,
                "center": center,
                "radius": radius,
            })

        self.past_conversions[cache_key] = pieces
        return pieces


    def pregenerate_presets(
        self,
        presets: tuple[float, ...] = (0.0, 0.5, 1.0),
        max_hulls: int = 64,
    ) -> dict[float, list[dict]]:
        results = {}
        for acc in presets:
            key = round(float(np.clip(acc, 0.0, 1.0)), 3)
            results[key] = self.get_convex_pieces(accuracy=key, max_hulls=max_hulls)
        return results

    def save_presets(self, filepath: str) -> None:
        payload = {}
        preset_keys = sorted(self.past_conversions.keys())
        payload["preset_keys"] = np.asarray(preset_keys, dtype=np.float64)

        for p_idx, key in enumerate(preset_keys):
            pieces = self.past_conversions[key]
            payload[f"p{p_idx}_count"] = np.asarray([len(pieces)], dtype=np.int32)
            for h_idx, piece in enumerate(pieces):
                prefix = f"p{p_idx}_h{h_idx}"
                payload[f"{prefix}_verts"] = piece["vertices"]
                payload[f"{prefix}_faces"] = piece["faces"]
                payload[f"{prefix}_center"] = piece["center"]
                payload[f"{prefix}_radius"] = np.asarray([piece["radius"]], dtype=np.float64)

        np.savez_compressed(filepath, **payload)

    def load_presets(self, filepath: str) -> bool:
        try:
            with np.load(filepath) as data:
                preset_keys = data["preset_keys"].tolist()
                for p_idx, key in enumerate(preset_keys):
                    count = int(data[f"p{p_idx}_count"][0])
                    pieces = []
                    for h_idx in range(count):
                        prefix = f"p{p_idx}_h{h_idx}"
                        pieces.append({
                            "vertices": data[f"{prefix}_verts"],
                            "faces": data[f"{prefix}_faces"],
                            "center": data[f"{prefix}_center"],
                            "radius": float(data[f"{prefix}_radius"][0]),
                        })
                    self.past_conversions[round(float(key), 3)] = pieces
            return True
        except Exception:
            return False


class NarrowPhaseGJK:
    @staticmethod
    def _support(
        verts_a: np.ndarray,
        pos_a: np.ndarray,
        rot_a: np.ndarray,
        verts_b: np.ndarray,
        pos_b: np.ndarray,
        rot_b: np.ndarray,
        direction: np.ndarray,
    ) -> np.ndarray:
        local_dir_a = direction @ rot_a
        local_dir_b = (-direction) @ rot_b

        idx_a = int(np.argmax(verts_a @ local_dir_a))
        idx_b = int(np.argmax(verts_b @ local_dir_b))

        pt_a = pos_a + verts_a[idx_a] @ rot_a.T
        pt_b = pos_b + verts_b[idx_b] @ rot_b.T
        return pt_a - pt_b

    @staticmethod
    def _handle_simplex(simplex: list[np.ndarray], direction: np.ndarray) -> bool:
        if len(simplex) == 2:
            b, a = simplex[0], simplex[1]
            ab = b - a
            ao = -a
            ab_perp = np.cross(np.cross(ab, ao), ab)
            if np.dot(ab_perp, ab_perp) < 1e-16:
                ab_perp = np.cross(ab, np.array([1.0, 0.0, 0.0]))
                if np.dot(ab_perp, ab_perp) < 1e-16:
                    ab_perp = np.cross(ab, np.array([0.0, 1.0, 0.0]))
            direction[:] = ab_perp
            return False

        if len(simplex) == 3:
            c, b, a = simplex[0], simplex[1], simplex[2]
            ab = b - a
            ac = c - a
            ao = -a
            abc = np.cross(ab, ac)

            if np.dot(np.cross(abc, ac), ao) > 0.0:
                simplex[:] = [c, a]
                direction[:] = np.cross(np.cross(ac, ao), ac)
                return False

            if np.dot(np.cross(ab, abc), ao) > 0.0:
                simplex[:] = [b, a]
                direction[:] = np.cross(np.cross(ab, ao), ab)
                return False

            if np.dot(abc, ao) > 0.0:
                direction[:] = abc
            else:
                simplex[:] = [b, c, a]
                direction[:] = -abc
            return False

        if len(simplex) == 4:
            d, c, b, a = simplex[0], simplex[1], simplex[2], simplex[3]
            ab = b - a
            ac = c - a
            ad = d - a
            ao = -a

            abc = np.cross(ab, ac)
            acd = np.cross(ac, ad)
            adb = np.cross(ad, ab)

            if np.dot(abc, ao) > 0.0:
                simplex[:] = [c, b, a]
                direction[:] = abc
                return False

            if np.dot(acd, ao) > 0.0:
                simplex[:] = [d, c, a]
                direction[:] = acd
                return False

            if np.dot(adb, ao) > 0.0:
                simplex[:] = [b, d, a]
                direction[:] = adb
                return False

            return True

        return False

    @classmethod
    def gjk_intersect(
        cls,
        verts_a: np.ndarray,
        pos_a: np.ndarray,
        rot_a: np.ndarray,
        verts_b: np.ndarray,
        pos_b: np.ndarray,
        rot_b: np.ndarray,
        max_iters: int = 32,
    ) -> tuple[bool, list[np.ndarray]]:
        direction = pos_b - pos_a
        if np.dot(direction, direction) < 1e-12:
            direction = np.array([1.0, 0.0, 0.0], dtype=np.float64)

        support_pt = cls._support(verts_a, pos_a, rot_a, verts_b, pos_b, rot_b, direction)
        simplex = [support_pt]
        direction = -support_pt

        for _ in range(max_iters):
            if np.dot(direction, direction) < 1e-16:
                return True, simplex

            new_pt = cls._support(verts_a, pos_a, rot_a, verts_b, pos_b, rot_b, direction)
            if np.dot(new_pt, direction) < 0.0:
                return False, []

            simplex.append(new_pt)
            if cls._handle_simplex(simplex, direction):
                return True, simplex

        return False, []

    @classmethod
    def epa_penetration(
        cls,
        simplex: list[np.ndarray],
        verts_a: np.ndarray,
        pos_a: np.ndarray,
        rot_a: np.ndarray,
        verts_b: np.ndarray,
        pos_b: np.ndarray,
        rot_b: np.ndarray,
        max_iters: int = 32,
        tol: float = 1e-5,
    ) -> tuple[np.ndarray, float]:
        if len(simplex) < 4:
            return np.array([0.0, 1.0, 0.0], dtype=np.float64), 0.0

        polytope = [pt.copy() for pt in simplex]
        faces = [
            [0, 1, 2],
            [0, 3, 1],
            [0, 2, 3],
            [1, 3, 2],
        ]

        def face_normals(pts, tris):
            normals = []
            for i0, i1, i2 in tris:
                n = np.cross(pts[i1] - pts[i0], pts[i2] - pts[i0])
                length = float(np.linalg.norm(n))
                if length < 1e-12:
                    n = np.array([0.0, 1.0, 0.0], dtype=np.float64)
                    dist = float("inf")
                else:
                    n /= length
                    dist = float(np.dot(n, pts[i0]))
                    if dist < 0.0:
                        n = -n
                        dist = -dist
                normals.append((n, dist))
            return normals

        for _ in range(max_iters):
            normals = face_normals(polytope, faces)
            min_idx = int(np.argmin([d for _, d in normals]))
            min_normal, min_dist = normals[min_idx]

            support_pt = cls._support(verts_a, pos_a, rot_a, verts_b, pos_b, rot_b, min_normal)
            s_dist = float(np.dot(min_normal, support_pt))

            if s_dist - min_dist < tol:
                return min_normal, min_dist

            unique_edges = []
            surviving_faces = []
            for f_idx, (n, _) in enumerate(normals):
                tri = faces[f_idx]
                if np.dot(n, support_pt - polytope[tri[0]]) > 0.0:
                    for e in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                        rev = (e[1], e[0])
                        if rev in unique_edges:
                            unique_edges.remove(rev)
                        else:
                            unique_edges.append(e)
                else:
                    surviving_faces.append(tri)

            new_idx = len(polytope)
            polytope.append(support_pt)
            for u, v in unique_edges:
                surviving_faces.append([u, v, new_idx])
            faces = surviving_faces

        normals = face_normals(polytope, faces)
        min_normal, min_dist = min(normals, key=lambda x: x[1])
        return min_normal, min_dist


class CompoundCollider:
    def __init__(self, pieces: list[dict]):
        self.pieces = pieces
        if pieces:
            all_verts = np.vstack([p["vertices"] for p in pieces])
            self.outer_center, self.outer_radius = MeshHelper.bounding_sphere(all_verts)
            self.local_piece_centers = np.asarray([p["center"] for p in pieces], dtype=np.float64)
            self.piece_radii = np.asarray([p["radius"] for p in pieces], dtype=np.float64)
        else:
            self.outer_center = np.zeros(3, dtype=np.float64)
            self.outer_radius = 0.0
            self.local_piece_centers = np.empty((0, 3), dtype=np.float64)
            self.piece_radii = np.empty((0,), dtype=np.float64)

    def outer_world_center(self, pos: np.ndarray, rot_3x3: np.ndarray) -> np.ndarray:
        return pos + self.outer_center @ rot_3x3.T

    def piece_world_centers(self, pos: np.ndarray, rot_3x3: np.ndarray) -> np.ndarray:
        return pos + self.local_piece_centers @ rot_3x3.T

    def check_collisions(
        self,
        focused_idx: int,
        all_positions: np.ndarray,
        all_rotations: np.ndarray,
        all_colliders: list["CompoundCollider"] | np.ndarray | None = None,
        compute_mtv: bool = True,
    ) -> list[dict]:
        num_entities = len(all_positions)
        if not self.pieces or num_entities <= 1:
            return []

        pos_a = np.asarray(all_positions[focused_idx], dtype=np.float64)
        rot_a = np.asarray(all_rotations[focused_idx], dtype=np.float64)
        outer_a = self.outer_world_center(pos_a, rot_a)

        # Tier 1: Vectorized outer-sphere check against all N entities at once
        if all_colliders is None:
            outer_centers = all_positions + np.einsum("nij,j->ni", all_rotations, self.outer_center)
            outer_radii = np.full(num_entities, self.outer_radius, dtype=np.float64)
        else:
            local_outers = np.asarray([c.outer_center for c in all_colliders], dtype=np.float64)
            outer_centers = all_positions + np.einsum("nij,nj->ni", all_rotations, local_outers)
            outer_radii = np.asarray([c.outer_radius for c in all_colliders], dtype=np.float64)

        diff_outer = outer_centers - outer_a[None, :]
        dist_outer_sq = np.einsum("ni,ni->n", diff_outer, diff_outer)
        r_outer_sum = self.outer_radius + outer_radii

        broad_mask = dist_outer_sq <= (r_outer_sum * r_outer_sum)
        broad_mask[focused_idx] = False
        candidate_entities = np.flatnonzero(broad_mask)

        if len(candidate_entities) == 0:
            return []

        centers_a = self.piece_world_centers(pos_a, rot_a)
        radii_a = self.piece_radii[:, None]

        hits = []
        for other_idx in candidate_entities:
            idx_b = int(other_idx)
            col_b = self if all_colliders is None else all_colliders[idx_b]
            if not col_b.pieces:
                continue

            pos_b = np.asarray(all_positions[idx_b], dtype=np.float64)
            rot_b = np.asarray(all_rotations[idx_b], dtype=np.float64)

            # Tier 2: Inner piece bounding sphere matrix check
            centers_b = col_b.piece_world_centers(pos_b, rot_b)
            radii_b = col_b.piece_radii[None, :]

            delta = centers_b[None, :, :] - centers_a[:, None, :]
            dist_sq = np.einsum("ijk,ijk->ij", delta, delta)
            piece_pairs = np.argwhere(dist_sq <= (radii_a + radii_b) ** 2)

            if len(piece_pairs) == 0:
                continue

            # Tier 3: Narrow-phase GJK (+ optional EPA) on overlapping piece pairs
            pair_contacts = []
            for i, j in piece_pairs:
                va = self.pieces[int(i)]["vertices"]
                vb = col_b.pieces[int(j)]["vertices"]

                hit, simplex = NarrowPhaseGJK.gjk_intersect(va, pos_a, rot_a, vb, pos_b, rot_b)
                if not hit:
                    continue

                contact = {"piece_a": int(i), "piece_b": int(j)}
                if compute_mtv:
                    normal, depth = NarrowPhaseGJK.epa_penetration(
                        simplex, va, pos_a, rot_a, vb, pos_b, rot_b
                    )
                    contact["normal"] = normal
                    contact["depth"] = depth
                pair_contacts.append(contact)

            if pair_contacts:
                hits.append({
                    "other_idx": idx_b,
                    "contacts": pair_contacts,
                })

        return hits

    def check_all_collisions(
        self,
        all_positions: np.ndarray,
        all_rotations: np.ndarray,
        all_colliders: list["CompoundCollider"] | None = None,
        compute_mtv: bool = False,
    ) -> list[dict]:
        """Checks all unique pairs (i < j) across the batch."""
        all_hits = []
        n = len(all_positions)
        for i in range(n - 1):
            col_i = self if all_colliders is None else all_colliders[i]
            sub_positions = all_positions[i:]
            sub_rotations = all_rotations[i:]
            sub_colliders = None if all_colliders is None else all_colliders[i:]

            hits_i = col_i.check_collisions(
                focused_idx=0,
                all_positions=sub_positions,
                all_rotations=sub_rotations,
                all_colliders=sub_colliders,
                compute_mtv=compute_mtv,
            )
            for h in hits_i:
                all_hits.append({
                    "idx_a": i,
                    "idx_b": i + h["other_idx"],
                    "contacts": h["contacts"],
                })
        return all_hits
