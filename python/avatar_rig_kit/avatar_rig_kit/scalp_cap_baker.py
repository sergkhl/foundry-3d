"""Reproducible Duplicate & Shrinkwrap Scalp_Cap baker and hairline seating QA.

Extracts the cranial/scalp surface region from a base Head mesh with snug
0.3 to 1.0 mm radial clearance (never a hovering 10 to 22 mm helmet shell),
computes an overlap-free crown-centered UVMap, smooth Hair_Growth weights
fading to 0 along the hairline, temples, sideburns, and nape, and a per-vertex
radial_offset_m attribute. Pure-NumPy core runs without Blender; headless
Blender entrypoints use Blender's SHRINKWRAP modifier natively.
"""

from __future__ import annotations

import argparse
import heapq
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._gltf import ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER, Document
from ._tooling import read_glb, read_primitive, require, smoothstep, unit, write_json
from ._wearable_geometry import TriangleIndex, dot, face_normals, triangles, vertices
from .cage_baker import _closest_weights, _nearest_faces
from .wearable_bvh_qa import check_bvh_intersections

MIN_RADIAL_OFFSET_M = 0.0003
MAX_RADIAL_OFFSET_M = 0.0010
DEFAULT_RADIAL_OFFSET_M = 0.0005
DEFAULT_MAX_GAP_M = 0.0025


@dataclass(frozen=True, eq=False)
class ScalpCapBakeResult:
    """Baked Scalp_Cap geometry, UVMap, Hair_Growth weight, and clearance attributes."""

    vertices: np.ndarray
    normals: np.ndarray
    triangles: np.ndarray
    uv: np.ndarray
    hair_growth: np.ndarray
    radial_offset_m: np.ndarray
    source_vertex_indices: np.ndarray
    center: np.ndarray
    radius_m: float


def _weld_map(verts: np.ndarray, tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Weld coincident positions (such as UV seam splits) into canonical vertex IDs."""
    quantized = np.rint(verts / tol).astype(np.int64)
    _, first, inverse = np.unique(quantized, axis=0, return_index=True, return_inverse=True)
    return first, inverse.ravel()


def _smooth_vertex_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Compute area-weighted unit vertex normals across welded coincident seam vertices."""
    _, inv = _weld_map(verts)
    n_unique = int(inv.max()) + 1
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    accum = np.zeros((n_unique, 3), dtype=np.float64)
    for col in range(3):
        np.add.at(accum, inv[tris[:, col]], fn)
    return unit(accum)[inv]


def _estimate_cranial_frame(head_verts: np.ndarray, head_center: Sequence[float] | None = None) -> tuple[np.ndarray, float]:
    """Estimate cranial sphere center and radius proportionally from head geometry."""
    lo = head_verts.min(axis=0)
    hi = head_verts.max(axis=0)
    ext = np.maximum(hi - lo, 1e-6)
    horiz_span = max(float(ext[0]), float(ext[2]))
    if head_center is not None:
        center = np.asarray(head_center, dtype=np.float64)
        require(center.shape == (3,) and np.isfinite(center).all(), "head_center must be a finite XYZ vector")
    else:
        cx = 0.5 * float(lo[0] + hi[0])
        if ext[1] <= 1.15 * horiz_span:
            cy = 0.5 * float(lo[1] + hi[1])
            cz = 0.5 * float(lo[2] + hi[2])
        else:
            top_mask = head_verts[:, 1] >= lo[1] + 0.45 * ext[1]
            top_pts = head_verts[top_mask] if top_mask.any() else head_verts
            cz = float(np.median(top_pts[:, 2]))
            cy = float(hi[1]) - 0.48 * horiz_span
        center = np.array([cx, cy, cz], dtype=np.float64)

    upper = head_verts[head_verts[:, 1] >= center[1]]
    sample = upper if len(upper) else head_verts
    radius = float(np.median(np.linalg.norm(sample - center, axis=1)))
    require(radius > 1e-4, "Degenerate head cranial radius")
    return center, radius


def _scalp_boundary_elevation(dx: np.ndarray, dz: np.ndarray) -> np.ndarray:
    """Proportional anatomical hairline/temple/above-ear/nape threshold on unit sphere."""
    front_factor = smoothstep(-0.45, 0.55, dz)
    # Natural upward arch clearing ears and post-auricular creases on the lateral sides.
    ear_arch = 0.24 * np.exp(-0.5 * ((dz + 0.14) / 0.38) ** 2) * smoothstep(0.50, 0.85, np.abs(dx))
    return -0.24 + 0.56 * front_factor + ear_arch


def _largest_connected_component(tris: np.ndarray, weld_inv: np.ndarray | None = None) -> np.ndarray:
    """Return boolean mask keeping only the largest vertex-connected face component."""
    n = len(tris)
    if n <= 1:
        return np.ones(n, dtype=bool)
    wf = tris if weld_inv is None else weld_inv[tris]
    vert_to_faces: dict[int, list[int]] = {}
    for f_idx, (a, b, c) in enumerate(wf.tolist()):
        vert_to_faces.setdefault(a, []).append(f_idx)
        vert_to_faces.setdefault(b, []).append(f_idx)
        vert_to_faces.setdefault(c, []).append(f_idx)

    visited = np.zeros(n, dtype=bool)
    best_comp: list[int] = []
    for seed in range(n):
        if visited[seed]:
            continue
        stack = [seed]
        visited[seed] = True
        comp: list[int] = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for v in wf[cur].tolist():
                for nbr in vert_to_faces[v]:
                    if not visited[nbr]:
                        visited[nbr] = True
                        stack.append(nbr)
        if len(comp) > len(best_comp):
            best_comp = comp
    keep = np.zeros(n, dtype=bool)
    keep[best_comp] = True
    return keep


def _boundary_vertices(tris: np.ndarray, n_verts: int, weld_inv: np.ndarray | None = None) -> np.ndarray:
    """Identify vertices on open mesh boundary edges (ignoring interior UV seam splits)."""
    wf = tris if weld_inv is None else weld_inv[tris]
    edge_counts: dict[tuple[int, int], int] = {}
    for a, b, c in wf.tolist():
        for u, v in ((a, b), (b, c), (c, a)):
            if u == v:
                continue
            key = (u, v) if u < v else (v, u)
            edge_counts[key] = edge_counts.get(key, 0) + 1
    if weld_inv is None:
        mask = np.zeros(n_verts, dtype=bool)
        for (u, v), count in edge_counts.items():
            if count == 1:
                mask[u] = True
                mask[v] = True
        return mask
    n_u = int(weld_inv.max()) + 1
    u_mask = np.zeros(n_u, dtype=bool)
    for (u, v), count in edge_counts.items():
        if count == 1:
            u_mask[u] = True
            u_mask[v] = True
    return u_mask[weld_inv]


def _geodesic_distance_from_boundary(verts: np.ndarray, tris: np.ndarray, boundary_mask: np.ndarray) -> np.ndarray:
    """Multi-source Dijkstra edge-length distance from open boundary vertices."""
    n = len(verts)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    seen_edges: set[tuple[int, int]] = set()
    for a, b, c in tris.tolist():
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            if key in seen_edges:
                continue
            seen_edges.add(key)
            dist = float(np.linalg.norm(verts[u] - verts[v]))
            adj[u].append((v, dist))
            adj[v].append((u, dist))

    distances = np.full(n, np.inf, dtype=np.float64)
    heap: list[tuple[float, int]] = []
    for idx in np.flatnonzero(boundary_mask).tolist():
        distances[idx] = 0.0
        heapq.heappush(heap, (0.0, idx))

    if not heap:
        return np.ones(n, dtype=np.float64)

    while heap:
        d_cur, u = heapq.heappop(heap)
        if d_cur > distances[u]:
            continue
        for v, w in adj[u]:
            cand = d_cur + w
            if cand < distances[v]:
                distances[v] = cand
                heapq.heappush(heap, (cand, v))
    return np.where(np.isfinite(distances), distances, 0.0)


def _compute_crown_uv(verts: np.ndarray, tris: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Compute crown-centered azimuthal equidistant UVMap in [0, 1]^2 with 0 overlaps."""
    dirs = unit(verts - center)
    pole = unit(dirs.mean(axis=0))
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(pole, ref))) > 0.9:
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    forward = unit(np.cross(pole, ref))
    right = unit(np.cross(forward, pole))

    cos_a = np.clip(dot(dirs, np.broadcast_to(pole, dirs.shape)), -1.0, 1.0)
    angle = np.arccos(cos_a)
    max_angle = max(float(angle.max()), 1e-4)
    scale = 0.45 / max_angle

    tx = dot(dirs, np.broadcast_to(right, dirs.shape))
    tz = dot(dirs, np.broadcast_to(forward, dirs.shape))
    r_tan = np.hypot(tx, tz)
    ux = np.where(r_tan > 1e-12, tx / np.maximum(r_tan, 1e-12), 0.0)
    uz = np.where(r_tan > 1e-12, tz / np.maximum(r_tan, 1e-12), 0.0)

    u = 0.5 + scale * angle * ux
    v = 0.5 - scale * angle * uz
    uv = np.column_stack((u, v))

    # Ensure positive 2D winding on the majority of triangles.
    p0, p1, p2 = uv[tris[:, 0]], uv[tris[:, 1]], uv[tris[:, 2]]
    area2 = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    if float(np.median(area2)) < 0.0:
        uv[:, 1] = 1.0 - uv[:, 1]
    return np.clip(uv, 0.0, 1.0).astype(np.float32)


def _segments_properly_intersect_2d(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> bool:
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    o1 = orient(a0, a1, b0)
    o2 = orient(a0, a1, b1)
    o3 = orient(b0, b1, a0)
    o4 = orient(b0, b1, a1)
    eps = 1e-11
    return (o1 * o2 < -eps) and (o3 * o4 < -eps)


def _point_strictly_in_tri_2d(pt: np.ndarray, tri: np.ndarray) -> bool:
    a, b, c = tri[0], tri[1], tri[2]
    v0, v1, v2 = c - a, b - a, pt - a
    d00 = float(np.dot(v0, v0))
    d01 = float(np.dot(v0, v1))
    d02 = float(np.dot(v0, v2))
    d11 = float(np.dot(v1, v1))
    d12 = float(np.dot(v1, v2))
    denom = d00 * d11 - d01 * d01
    if abs(denom) <= 1e-16:
        return False
    u = (d11 * d02 - d01 * d12) / denom
    v = (d00 * d12 - d01 * d02) / denom
    eps = 1e-8
    return u > eps and v > eps and (u + v) < 1.0 - eps


def _tris_overlap_2d(t1: np.ndarray, t2: np.ndarray) -> bool:
    for i in range(3):
        a0, a1 = t1[i], t1[(i + 1) % 3]
        for j in range(3):
            b0, b1 = t2[j], t2[(j + 1) % 3]
            if _segments_properly_intersect_2d(a0, a1, b0, b1):
                return True
    return bool(
        _point_strictly_in_tri_2d(t1.mean(axis=0), t2) or _point_strictly_in_tri_2d(t2.mean(axis=0), t1)
    )


def count_overlapping_uv_triangles(uv: np.ndarray, tris: np.ndarray) -> tuple[int, int]:
    """Count flipped/degenerate UV faces and overlapping 2D UV triangle pairs."""
    uv_arr = np.asarray(uv, dtype=np.float64)
    f = triangles(tris, "tris", len(uv_arr))
    require(uv_arr.ndim == 2 and uv_arr.shape[1] == 2 and np.isfinite(uv_arr).all(), "Invalid UV array")

    t2d = uv_arr[f]
    area2 = (t2d[:, 1, 0] - t2d[:, 0, 0]) * (t2d[:, 2, 1] - t2d[:, 0, 1]) - (
        t2d[:, 1, 1] - t2d[:, 0, 1]
    ) * (t2d[:, 2, 0] - t2d[:, 0, 0])
    flipped = int(np.count_nonzero(area2 <= 1e-12))

    # Reuse 3D TriangleIndex broad phase with z=0.
    t3d = np.concatenate((t2d, np.zeros((len(f), 3, 1), dtype=np.float64)), axis=2)
    index = TriangleIndex(t3d)
    overlaps = 0
    for i, j in index.pairs(t3d.min(axis=1), t3d.max(axis=1)):
        keep = (i < j) & ~(f[i, :, None] == f[j, None, :]).any(axis=(1, 2))
        for a_idx, b_idx in zip(i[keep].tolist(), j[keep].tolist(), strict=True):
            if _tris_overlap_2d(t2d[a_idx], t2d[b_idx]):
                overlaps += 1
    return overlaps, flipped


def _shrinkwrap_to_head(
    points: np.ndarray,
    head_verts: np.ndarray,
    head_tris: np.ndarray,
    head_vn: np.ndarray,
    offsets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project points onto the nearest surface of head_verts/head_tris and offset outward."""
    tris_xyz = head_verts[head_tris]
    _, valid = face_normals(tris_xyz)
    require(valid.any(), "Head mesh has no valid triangles")
    valid_ids = np.flatnonzero(valid)
    nearest_local = _nearest_faces(points, tris_xyz[valid])
    face_ids = valid_ids[nearest_local]
    bary = _closest_weights(points, tris_xyz[face_ids])
    anchors = np.einsum("ij,ijk->ik", bary, tris_xyz[face_ids])
    interp_n = unit(np.einsum("ij,ijk->ik", bary, head_vn[head_tris[face_ids]]))
    wrapped = anchors + interp_n * offsets[:, None]
    return wrapped, interp_n


def extract_scalp_cap(
    head_verts: np.ndarray,
    head_tris: np.ndarray,
    *,
    head_center: Sequence[float] | None = None,
    radial_offset_m: float = DEFAULT_RADIAL_OFFSET_M,
    hairline_offset_m: float = MIN_RADIAL_OFFSET_M,
    face_mask: np.ndarray | None = None,
    smooth_iterations: int = 1,
    shrinkwrap: bool = True,
) -> ScalpCapBakeResult:
    """Duplicate, smooth, and shrinkwrap a snug Scalp_Cap from a base Head mesh.

    Clearance offsets are strictly bounded to [0.3 mm, 1.0 mm] so floating helmet
    shells are impossible.
    """
    hv = vertices(head_verts, "head_verts")
    hf = triangles(head_tris, "head_tris", len(hv))
    require(
        MIN_RADIAL_OFFSET_M <= radial_offset_m <= MAX_RADIAL_OFFSET_M,
        f"radial_offset_m must be in [{MIN_RADIAL_OFFSET_M}, {MAX_RADIAL_OFFSET_M}] m",
    )
    require(
        MIN_RADIAL_OFFSET_M <= hairline_offset_m <= radial_offset_m,
        f"hairline_offset_m must be in [{MIN_RADIAL_OFFSET_M}, {radial_offset_m}] m",
    )
    require(smooth_iterations >= 0, "smooth_iterations must be >= 0")

    center, radius = _estimate_cranial_frame(hv, head_center)
    head_vn = _smooth_vertex_normals(hv, hf)
    head_fn, head_fvalid = face_normals(hv[hf])
    _, head_weld = _weld_map(hv)

    if face_mask is not None:
        selected_faces = np.asarray(face_mask, dtype=bool)
        require(selected_faces.shape == (len(hf),), "face_mask length must match head_tris")
    else:
        rel = hv - center
        dist = np.linalg.norm(rel, axis=1)
        dirs = unit(rel)
        y_thresh = _scalp_boundary_elevation(dirs[:, 0], dirs[:, 2])
        outward = dot(head_vn, dirs) > 0.25
        outer_shell = dist >= 0.72 * radius
        vert_in_scalp = (dirs[:, 1] >= y_thresh) & outward & outer_shell
        face_dirs = unit(hv[hf].mean(axis=1) - center)
        star_shaped = head_fvalid & (dot(head_fn, face_dirs) > 0.30)
        selected_faces = vert_in_scalp[hf].all(axis=1) & star_shaped

    require(selected_faces.any(), "No scalp faces matched the cranial extraction region")
    raw_tris = hf[selected_faces]
    comp_mask = _largest_connected_component(raw_tris, weld_inv=head_weld)
    kept_tris = raw_tris[comp_mask]

    # Weld coincident UV-split vertices so the extracted Scalp_Cap is a clean continuous disk.
    kept_welded = head_weld[kept_tris]
    unique_w, inverse = np.unique(kept_welded.ravel(), return_inverse=True)
    head_first, _ = _weld_map(hv)
    src_verts = head_first[unique_w]
    scalp_tris = inverse.reshape(-1, 3).astype(np.uint32)
    scalp_verts = hv[src_verts].copy()

    # Smooth Hair_Growth falloff: 0 at hairline/temples/sideburns/nape rim -> 1 on crown.
    boundary = _boundary_vertices(scalp_tris, len(scalp_verts))
    geo_dist = _geodesic_distance_from_boundary(scalp_verts, scalp_tris, boundary)
    transition_band = max(0.28 * radius, 1e-4)
    hair_growth = smoothstep(0.0, transition_band, geo_dist).astype(np.float32)

    # Radial clearance tapers smoothly from hairline_offset_m at rim to radial_offset_m at crown.
    per_vert_offset = (
        hairline_offset_m + (radial_offset_m - hairline_offset_m) * hair_growth.astype(np.float64)
    )
    scalp_n = head_vn[src_verts]
    scalp_verts = scalp_verts + scalp_n * per_vert_offset[:, None]

    # Optional interior tangential smoothing followed by exact shrinkwrap projection.
    if smooth_iterations > 0 and len(scalp_verts) > 3:
        adj: list[set[int]] = [set() for _ in range(len(scalp_verts))]
        for a, b, c in scalp_tris.tolist():
            adj[a].update((b, c))
            adj[b].update((a, c))
            adj[c].update((a, b))
        for _ in range(smooth_iterations):
            updated = scalp_verts.copy()
            for v_idx in range(len(scalp_verts)):
                if boundary[v_idx] or not adj[v_idx]:
                    continue
                nbr_pts = scalp_verts[list(adj[v_idx])]
                updated[v_idx] = 0.70 * scalp_verts[v_idx] + 0.30 * nbr_pts.mean(axis=0)
            scalp_verts = updated

    if shrinkwrap:
        scalp_verts, _ = _shrinkwrap_to_head(scalp_verts, hv, hf, head_vn, per_vert_offset)

    # Verify triangle chord centroids and BVH clearance against the curved skull without sagging.
    tris_xyz = hv[hf]
    _, valid = face_normals(tris_xyz)
    valid_ids = np.flatnonzero(valid)
    head_index = TriangleIndex(tris_xyz[valid])
    for _ in range(4):
        centroids = scalp_verts[scalp_tris].mean(axis=1)
        c_face = valid_ids[_nearest_faces(centroids, tris_xyz[valid])]
        c_bary = _closest_weights(centroids, tris_xyz[c_face])
        c_anchor = np.einsum("ij,ijk->ik", c_bary, tris_xyz[c_face])
        c_n = unit(np.einsum("ij,ijk->ik", c_bary, head_vn[hf[c_face]]))
        c_gap = dot(centroids - c_anchor, c_n)
        sagging = set(np.flatnonzero(c_gap < 0.00018).tolist())

        # Also identify any scalp triangles currently intersecting head triangles.
        st = scalp_verts[scalp_tris]
        sn, sv_ok = face_normals(st)
        hn, _ = face_normals(tris_xyz[valid])
        if sv_ok.any():
            from .wearable_bvh_qa import _intersections

            st_ok = st[sv_ok]
            sn_ok = sn[sv_ok]
            s_ids = np.flatnonzero(sv_ok)
            for i_pair, j_pair in head_index.pairs(st_ok.min(axis=1), st_ok.max(axis=1)):
                if _intersections(st_ok[i_pair], tris_xyz[valid][j_pair], sn_ok[i_pair], hn[j_pair]) > 0:
                    # Lift individual intersecting faces.
                    for loc_i, loc_j in zip(i_pair.tolist(), j_pair.tolist(), strict=True):
                        if _intersections(
                            st_ok[loc_i : loc_i + 1],
                            tris_xyz[valid][loc_j : loc_j + 1],
                            sn_ok[loc_i : loc_i + 1],
                            hn[loc_j : loc_j + 1],
                        ):
                            sagging.add(int(s_ids[loc_i]))
        if not sagging:
            break
        bump = np.zeros(len(scalp_verts), dtype=np.float64)
        for f_idx in sagging:
            needed = max(0.00022, 0.00030 - float(c_gap[f_idx]))
            for v_idx in scalp_tris[f_idx].tolist():
                bump[v_idx] = max(bump[v_idx], needed)
        new_offset = np.minimum(per_vert_offset + bump, MAX_RADIAL_OFFSET_M)
        if np.allclose(new_offset, per_vert_offset, atol=1e-7):
            break
        per_vert_offset = new_offset
        if shrinkwrap:
            scalp_verts, _ = _shrinkwrap_to_head(scalp_verts, hv, hf, head_vn, per_vert_offset)
        else:
            scalp_verts = scalp_verts + scalp_n * bump[:, None]

    out_normals = _smooth_vertex_normals(scalp_verts, scalp_tris).astype(np.float32)
    uv = _compute_crown_uv(scalp_verts, scalp_tris, center)

    return ScalpCapBakeResult(
        vertices=scalp_verts.astype(np.float32),
        normals=out_normals,
        triangles=scalp_tris,
        uv=uv,
        hair_growth=hair_growth,
        radial_offset_m=per_vert_offset.astype(np.float32),
        source_vertex_indices=src_verts.astype(np.int64),
        center=center,
        radius_m=radius,
    )


def verify_scalp_cap(
    scalp_verts: np.ndarray,
    scalp_tris: np.ndarray,
    head_verts: np.ndarray,
    head_tris: np.ndarray,
    *,
    max_gap_m: float = DEFAULT_MAX_GAP_M,
    min_clearance_m: float = 0.0,
    uv: np.ndarray | None = None,
    hair_growth: np.ndarray | None = None,
    radial_offset_m: np.ndarray | None = None,
    backend: str = "auto",
) -> dict:
    """Fail-closed audit verifying 0 floating gaps > max_gap_m and 0 skull penetrations."""
    sv = vertices(scalp_verts, "scalp_verts")
    sf = triangles(scalp_tris, "scalp_tris", len(sv))
    hv = vertices(head_verts, "head_verts")
    hf = triangles(head_tris, "head_tris", len(hv))
    require(np.isfinite(max_gap_m) and max_gap_m > 0.0, "max_gap_m must be finite and > 0")

    head_vn = _smooth_vertex_normals(hv, hf)
    tris_xyz = hv[hf]
    _, valid = face_normals(tris_xyz)
    require(valid.any(), "Head mesh has no valid triangles")
    valid_ids = np.flatnonzero(valid)

    def signed_clearance(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        face_ids = valid_ids[_nearest_faces(pts, tris_xyz[valid])]
        bary = _closest_weights(pts, tris_xyz[face_ids])
        anchors = np.einsum("ij,ijk->ik", bary, tris_xyz[face_ids])
        normals = unit(np.einsum("ij,ijk->ik", bary, head_vn[hf[face_ids]]))
        delta = pts - anchors
        dist = np.linalg.norm(delta, axis=1)
        signed = dot(delta, normals)
        return signed, dist

    v_signed, v_dist = signed_clearance(sv)
    c_signed, _ = signed_clearance(sv[sf].mean(axis=1))

    floating_count = int(np.count_nonzero(v_dist > max_gap_m))
    penetrating_verts = int(np.count_nonzero(v_signed < min_clearance_m - 1e-6))
    penetrating_centroids = int(np.count_nonzero(c_signed < min_clearance_m - 1e-6))
    bvh_hits = int(
        check_bvh_intersections(sv, sf, hv, hf, check_corners=False, backend=backend)
    )

    failures: list[str] = []
    if floating_count:
        failures.append(
            f"{floating_count} scalp vertex(es) exceed max gap {max_gap_m * 1000.0:.2f} mm "
            f"(max={float(v_dist.max()) * 1000.0:.2f} mm)"
        )
    if penetrating_verts:
        failures.append(
            f"{penetrating_verts} scalp vertex(es) penetrate inward into Head "
            f"(min signed gap={float(v_signed.min()) * 1000.0:.3f} mm)"
        )
    if penetrating_centroids:
        failures.append(
            f"{penetrating_centroids} scalp triangle centroid(s) penetrate inward into Head "
            f"(min centroid gap={float(c_signed.min()) * 1000.0:.3f} mm)"
        )
    if bvh_hits:
        failures.append(f"{bvh_hits} triangle intersection(s) between Scalp_Cap and Head")

    uv_overlaps = 0
    uv_flipped = 0
    if uv is not None:
        uv_arr = np.asarray(uv, dtype=np.float64)
        if uv_arr.shape != (len(sv), 2) or not np.isfinite(uv_arr).all():
            failures.append("Invalid UVMap shape or nonfinite UVs")
        elif float(uv_arr.min()) < -1e-6 or float(uv_arr.max()) > 1.0 + 1e-6:
            failures.append("UVMap coordinates outside [0, 1]")
        else:
            uv_overlaps, uv_flipped = count_overlapping_uv_triangles(uv_arr, sf)
            if uv_overlaps or uv_flipped:
                failures.append(f"UVMap has {uv_overlaps} overlapping pair(s) and {uv_flipped} flipped face(s)")

    if hair_growth is not None:
        hg = np.asarray(hair_growth, dtype=np.float64)
        if hg.shape != (len(sv),) or not np.isfinite(hg).all() or float(hg.min()) < -1e-6 or float(hg.max()) > 1.0 + 1e-6:
            failures.append("Hair_Growth weights must be finite and in [0, 1]")

    if radial_offset_m is not None:
        ro = np.asarray(radial_offset_m, dtype=np.float64)
        if ro.shape != (len(sv),) or not np.isfinite(ro).all():
            failures.append("radial_offset_m must be finite and match scalp vertex count")
        elif float(ro.min()) < MIN_RADIAL_OFFSET_M - 1e-6 or float(ro.max()) > MAX_RADIAL_OFFSET_M + 1e-6:
            failures.append(
                f"radial_offset_m range [{float(ro.min()) * 1000.0:.2f}, {float(ro.max()) * 1000.0:.2f}] mm "
                f"outside [{MIN_RADIAL_OFFSET_M * 1000.0:.1f}, {MAX_RADIAL_OFFSET_M * 1000.0:.1f}] mm"
            )

    return {
        "ok": len(failures) == 0,
        "vertex_count": len(sv),
        "triangle_count": len(sf),
        "min_signed_gap_m": float(min(v_signed.min(), c_signed.min())),
        "max_gap_m": float(v_dist.max()),
        "max_allowed_gap_m": float(max_gap_m),
        "floating_vertex_count": floating_count,
        "penetrating_vertex_count": penetrating_verts,
        "penetrating_centroid_count": penetrating_centroids,
        "bvh_intersections": bvh_hits,
        "uv_overlap_count": uv_overlaps,
        "uv_flipped_count": uv_flipped,
        "failures": failures,
    }


def write_scalp_cap_glb(path: str | Path, result: ScalpCapBakeResult, *, name: str = "Scalp_Cap") -> None:
    """Write a self-contained Scalp_Cap GLB with UVMap, _HAIR_GROWTH, and _RADIAL_OFFSET_M."""
    doc = Document()
    pos_acc = doc.add(result.vertices.astype(np.float32), "VEC3", 5126, target=ARRAY_BUFFER, bounds=True)
    nrm_acc = doc.add(result.normals.astype(np.float32), "VEC3", 5126, target=ARRAY_BUFFER)
    uv_acc = doc.add(result.uv.astype(np.float32), "VEC2", 5126, target=ARRAY_BUFFER)
    hg_acc = doc.add(result.hair_growth.astype(np.float32), "SCALAR", 5126, target=ARRAY_BUFFER)
    off_acc = doc.add(result.radial_offset_m.astype(np.float32), "SCALAR", 5126, target=ARRAY_BUFFER)
    idx_type = 5123 if len(result.vertices) <= 65535 else 5125
    idx_acc = doc.add(result.triangles.ravel(), "SCALAR", idx_type, target=ELEMENT_ARRAY_BUFFER)
    doc.data["meshes"].append(
        {
            "name": name,
            "primitives": [
                {
                    "attributes": {
                        "POSITION": pos_acc,
                        "NORMAL": nrm_acc,
                        "TEXCOORD_0": uv_acc,
                        "_HAIR_GROWTH": hg_acc,
                        "_RADIAL_OFFSET_M": off_acc,
                    },
                    "indices": idx_acc,
                    "mode": 4,
                }
            ],
        }
    )
    doc.data["nodes"].append({"name": name, "mesh": 0})
    doc.data["scenes"][0]["nodes"] = [0]
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.write(out)


def _blender_to_gltf_xyz(pts: np.ndarray) -> np.ndarray:
    """Convert Blender Z-up (-Y forward) positions to glTF Y-up (+Z forward)."""
    return np.column_stack((pts[:, 0], pts[:, 2], -pts[:, 1]))


def bake_scalp_cap_in_blender(
    head_obj,
    *,
    name: str = "Scalp_Cap",
    offset_m: float = DEFAULT_RADIAL_OFFSET_M,
    hairline_offset_m: float = MIN_RADIAL_OFFSET_M,
    smooth_iterations: int = 2,
    scalp_vertex_group: str | None = "Scalp",
    export_glb_path: str | Path | None = None,
    head_center: Sequence[float] | None = None,
) -> tuple[object, dict]:
    """Duplicate & Shrinkwrap a Scalp_Cap from a Blender Head mesh object.

    Uses Blender's SHRINKWRAP modifier (NEAREST_SURFACEPOINT, OUTSIDE_SURFACE)
    with smooth clearance, preserves skinning vertex groups, populates UVMap,
    Hair_Growth vertex group, and radial_offset_m point attribute, and runs
    fail-closed verify_scalp_cap QA before optional GLB export.
    """
    import bmesh
    import bpy

    require(
        MIN_RADIAL_OFFSET_M <= offset_m <= MAX_RADIAL_OFFSET_M,
        f"offset_m must be in [{MIN_RADIAL_OFFSET_M}, {MAX_RADIAL_OFFSET_M}] m",
    )
    require(head_obj is not None and head_obj.type == "MESH", "head_obj must be a Blender MESH object")

    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_head = head_obj.evaluated_get(depsgraph)
    head_mesh = eval_head.to_mesh()
    try:
        head_mesh.calc_loop_triangles()
        world_m = head_obj.matrix_world
        head_bl = np.array([tuple(world_m @ v.co) for v in head_mesh.vertices], dtype=np.float64)
        head_tris = np.array([tuple(tri.vertices) for tri in head_mesh.loop_triangles], dtype=np.int64)
    finally:
        eval_head.to_mesh_clear()

    head_gltf = _blender_to_gltf_xyz(head_bl)
    center, radius = _estimate_cranial_frame(head_gltf, head_center)

    # Duplicate head_obj while preserving all vertex groups (skinning weights).
    scalp_data = head_obj.data.copy()
    scalp_data.name = name
    scalp_obj = head_obj.copy()
    scalp_obj.name = name
    scalp_obj.data = scalp_data
    bpy.context.collection.objects.link(scalp_obj)
    scalp_obj.modifiers.clear()

    # Select scalp faces (prefer explicit vertex group if present, else proportional cranial dome).
    src_bl = np.array([tuple(head_obj.matrix_world @ v.co) for v in scalp_data.vertices], dtype=np.float64)
    src_gltf = _blender_to_gltf_xyz(src_bl)
    vg = scalp_obj.vertex_groups.get(scalp_vertex_group) if scalp_vertex_group else None
    keep_vert = np.zeros(len(scalp_data.vertices), dtype=bool)
    if vg is not None:
        vg_idx = vg.index
        for v in scalp_data.vertices:
            for g in v.groups:
                if g.group == vg_idx and g.weight > 0.25:
                    keep_vert[v.index] = True
                    break
    if not keep_vert.any():
        rel = src_gltf - center
        dist = np.linalg.norm(rel, axis=1)
        dirs = unit(rel)
        y_thresh = _scalp_boundary_elevation(dirs[:, 0], dirs[:, 2])
        # Compute vertex normal alignment in glTF space.
        src_vn = _blender_to_gltf_xyz(np.array([tuple(v.normal) for v in scalp_data.vertices], dtype=np.float64))
        keep_vert = (dirs[:, 1] >= y_thresh) & (dist >= 0.70 * radius) & (dot(unit(src_vn), dirs) > 0.10)

    bm = bmesh.new()
    bm.from_mesh(scalp_data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    to_delete = [face for face in bm.faces if not all(keep_vert[v.index] for v in face.verts)]
    if to_delete:
        bmesh.ops.delete(bm, geom=to_delete, context="FACES")
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(scalp_data)
    bm.free()
    scalp_data.update()

    # Apply SMOOTH + SHRINKWRAP (NEAREST_SURFACEPOINT, OUTSIDE_SURFACE) preserving vertex groups.
    bpy.ops.object.select_all(action="DESELECT")
    scalp_obj.select_set(True)
    bpy.context.view_layer.objects.active = scalp_obj

    if smooth_iterations > 0:
        sm = scalp_obj.modifiers.new(name="ScalpSmooth", type="SMOOTH")
        sm.factor = 0.5
        sm.iterations = int(smooth_iterations)
        bpy.ops.object.modifier_apply(modifier=sm.name)

    sw = scalp_obj.modifiers.new(name="ScalpShrinkwrap", type="SHRINKWRAP")
    sw.wrap_method = "NEAREST_SURFACEPOINT"
    sw.wrap_mode = "OUTSIDE_SURFACE"
    sw.target = head_obj
    sw.offset = float(offset_m)
    bpy.ops.object.modifier_apply(modifier=sw.name)

    # Extract final scalp geometry in glTF bind space for UVMap, Hair_Growth, radial_offset_m, and QA.
    scalp_data.calc_loop_triangles()
    scalp_bl = np.array([tuple(scalp_obj.matrix_world @ v.co) for v in scalp_data.vertices], dtype=np.float64)
    scalp_gltf = _blender_to_gltf_xyz(scalp_bl)
    scalp_tris = np.array([tuple(tri.vertices) for tri in scalp_data.loop_triangles], dtype=np.int64)

    boundary = _boundary_vertices(scalp_tris, len(scalp_gltf))
    geo_dist = _geodesic_distance_from_boundary(scalp_gltf, scalp_tris, boundary)
    hair_growth = smoothstep(0.0, max(0.28 * radius, 1e-4), geo_dist).astype(np.float32)
    per_vert_offset = (
        hairline_offset_m + (offset_m - hairline_offset_m) * hair_growth.astype(np.float64)
    ).astype(np.float32)
    uv = _compute_crown_uv(scalp_gltf, scalp_tris, center)

    # Write UVMap.
    uv_layer = scalp_data.uv_layers.get("UVMap") or scalp_data.uv_layers.new(name="UVMap")
    scalp_data.uv_layers.active = uv_layer
    for poly in scalp_data.polygons:
        for loop_idx in poly.loop_indices:
            v_idx = scalp_data.loops[loop_idx].vertex_index
            uv_layer.data[loop_idx].uv = (float(uv[v_idx, 0]), float(uv[v_idx, 1]))

    # Write Hair_Growth vertex group.
    hg_vg = scalp_obj.vertex_groups.get("Hair_Growth") or scalp_obj.vertex_groups.new(name="Hair_Growth")
    for v_idx, weight in enumerate(hair_growth.tolist()):
        hg_vg.add([v_idx], float(weight), "REPLACE")

    # Write radial_offset_m float point attribute.
    if "radial_offset_m" in scalp_data.attributes:
        scalp_data.attributes.remove(scalp_data.attributes["radial_offset_m"])
    attr = scalp_data.attributes.new(name="radial_offset_m", type="FLOAT", domain="POINT")
    attr.data.foreach_set("value", per_vert_offset.tolist())
    scalp_data.update()

    # Run deterministic fail-closed verification.
    qa = verify_scalp_cap(
        scalp_gltf,
        scalp_tris,
        head_gltf,
        head_tris,
        max_gap_m=DEFAULT_MAX_GAP_M,
        uv=uv,
        hair_growth=hair_growth,
        radial_offset_m=per_vert_offset,
        backend="auto",
    )
    if not qa["ok"]:
        raise ValueError(f"Baked Scalp_Cap failed verification: {'; '.join(qa['failures'])}")

    if export_glb_path is not None:
        out_path = Path(export_glb_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.object.select_all(action="DESELECT")
        scalp_obj.select_set(True)
        bpy.context.view_layer.objects.active = scalp_obj
        bpy.ops.export_scene.gltf(
            filepath=str(out_path),
            export_format="GLB",
            use_selection=True,
            export_apply=True,
            export_attributes=True,
        )

    return scalp_obj, qa


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bake and verify a snug Scalp_Cap GLB from a base Head GLB.")
    parser.add_argument("--head-glb", required=True, help="Path to base avatar GLB containing Head mesh")
    parser.add_argument("--out-glb", required=True, help="Output Scalp_Cap GLB path")
    parser.add_argument("--mesh", default="Head", help="Head mesh name inside GLB (default: Head)")
    parser.add_argument(
        "--offset-mm",
        type=float,
        default=0.5,
        help="Crown radial offset in mm in [0.3, 1.0] (default: 0.5)",
    )
    parser.add_argument(
        "--hairline-offset-mm",
        type=float,
        default=0.3,
        help="Hairline rim offset in mm in [0.3, offset-mm] (default: 0.3)",
    )
    parser.add_argument("--max-gap-mm", type=float, default=2.5, help="Max allowed scalp gap in mm (default: 2.5)")
    parser.add_argument("--json-out", default=None, help="Optional verification JSON output path")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    doc = read_glb(args.head_glb)
    attrs, head_tris, _ = read_primitive(doc, args.mesh)
    head_verts = attrs["POSITION"].astype(np.float64)
    baked = extract_scalp_cap(
        head_verts,
        head_tris,
        radial_offset_m=args.offset_mm * 0.001,
        hairline_offset_m=args.hairline_offset_mm * 0.001,
    )
    qa = verify_scalp_cap(
        baked.vertices,
        baked.triangles,
        head_verts,
        head_tris,
        max_gap_m=args.max_gap_mm * 0.001,
        uv=baked.uv,
        hair_growth=baked.hair_growth,
        radial_offset_m=baked.radial_offset_m,
    )
    if qa["ok"]:
        write_scalp_cap_glb(args.out_glb, baked)
    if args.json_out:
        write_json(args.json_out, qa)
    print(json.dumps(qa, indent=2))
    return 0 if qa["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
