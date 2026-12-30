"""Deterministic, fail-closed shoulder/armpit deformation and head normal QA gate.

Evaluates linear blend skinning (LBS) or direct rest-vs-posed meshes in pure
NumPy (< 2 s per GLB + clip suite) without requiring Blender. Regions are
derived proportionally from joint positions or mesh bounding boxes with no
hardcoded millimeter world coordinates.
"""

from __future__ import annotations

import argparse
import io
import json
import struct
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from ._tooling import image_bytes, read_glb, require, unit, write_json
from ._wearable_geometry import TriangleIndex, dot, face_normals, triangles, vertices
from .pis_weights import Skeleton, _rotation, skin_vertices, unpack_weights
from .trait_basis import _intersecting

_KTX2_MAGIC = b"\xabKTX 20\xbb\r\n\x1a\n"

# Deterministic anatomical stress poses covering lowered rest arms, 83 deg
# T-pose elevation (matching pis_weights ShoulderElevation), 150 deg anatomical
# overhead reach (+60 deg above T-pose), and 90 deg forward reach.
STANDARD_SHOULDER_POSES: dict[str, tuple[tuple[str, str, float], ...]] = {
    "lowered_arm_idle": (
        ("leftShoulder", "Z", -8.0),
        ("rightShoulder", "Z", 8.0),
        ("leftUpperArm", "Z", -75.0),
        ("rightUpperArm", "Z", 75.0),
    ),
    "arm_elevation_83deg": (
        ("leftShoulder", "Z", 18.0),
        ("rightShoulder", "Z", -18.0),
        ("leftUpperArm", "Z", 65.0),
        ("rightUpperArm", "Z", -65.0),
    ),
    "arm_overhead_150deg": (
        ("leftShoulder", "Z", 15.0),
        ("rightShoulder", "Z", -15.0),
        ("leftUpperArm", "Z", 45.0),
        ("rightUpperArm", "Z", -45.0),
    ),
    "arm_forward_90deg": (
        ("leftShoulder", "Y", 10.0),
        ("rightShoulder", "Y", -10.0),
        ("leftUpperArm", "Y", 80.0),
        ("rightUpperArm", "Y", -80.0),
    ),
}


def quat_xyzw_to_matrix(quat_xyzw: np.ndarray) -> np.ndarray:
    """Convert unit (x, y, z, w) quaternions of shape (..., 4) to (..., 3, 3) matrices."""
    q = np.asarray(quat_xyzw, dtype=np.float64)
    require(q.ndim >= 1 and q.shape[-1] == 4 and np.isfinite(q).all(), "Expected finite (..., 4) quaternions")
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    safe = np.where(norm > 1e-12, q / np.maximum(norm, 1e-12), np.array([0.0, 0.0, 0.0, 1.0]))
    x, y, z, w = safe[..., 0], safe[..., 1], safe[..., 2], safe[..., 3]
    out = np.empty((*safe.shape[:-1], 3, 3), dtype=np.float64)
    out[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    out[..., 0, 1] = 2.0 * (x * y - w * z)
    out[..., 0, 2] = 2.0 * (x * z + w * y)
    out[..., 1, 0] = 2.0 * (x * y + w * z)
    out[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    out[..., 1, 2] = 2.0 * (y * z - w * x)
    out[..., 2, 0] = 2.0 * (x * z - w * y)
    out[..., 2, 1] = 2.0 * (y * z + w * x)
    out[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return out


def build_standard_pose_transforms(
    skeleton: Skeleton,
    pose_names: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    """Compute world-space LBS matrices for standard shoulder/armpit stress poses."""
    names = tuple(STANDARD_SHOULDER_POSES) if pose_names is None else tuple(pose_names)
    ids = {name: i for i, name in enumerate(skeleton.names)}
    result: dict[str, np.ndarray] = {}
    for label in names:
        require(label in STANDARD_SHOULDER_POSES, f"Unknown standard pose: {label}")
        local = np.broadcast_to(np.eye(3), (len(skeleton.names), 3, 3)).copy()
        for joint_name, axis, degrees in STANDARD_SHOULDER_POSES[label]:
            if joint_name in ids:
                local[ids[joint_name]] = _rotation(axis, degrees)
        result[label] = skeleton.transforms(local)
    return result


def load_npz_clip_transforms(
    clip_path: str | Path,
    skeleton: Skeleton,
    *,
    max_frames: int = 12,
) -> list[tuple[str, np.ndarray]]:
    """Load representative frames from a VRM-Core NPZ clip into LBS matrices."""
    require(max_frames >= 1, "max_frames must be >= 1")
    path = Path(clip_path)
    with np.load(path, allow_pickle=False) as archive:
        require("rot_xyzw" in archive and "bone_names" in archive, f"Invalid clip archive {path.name}")
        rot_xyzw = np.asarray(archive["rot_xyzw"], dtype=np.float64)
        clip_bones = [str(name) for name in archive["bone_names"].tolist()]
        clip_name = str(archive["clip_name"]) if "clip_name" in archive else path.stem
    require(
        rot_xyzw.ndim == 3 and rot_xyzw.shape[1] == len(clip_bones) and rot_xyzw.shape[2] == 4,
        f"Unexpected rot_xyzw shape {rot_xyzw.shape} in {path.name}",
    )
    frame_count = rot_xyzw.shape[0]
    require(frame_count >= 1, f"Empty clip {path.name}")

    skel_idx = {name: i for i, name in enumerate(skeleton.names)}
    mapped = [(c_idx, skel_idx[name]) for c_idx, name in enumerate(clip_bones) if name in skel_idx]

    chosen: set[int] = {0}
    if frame_count <= max_frames:
        chosen.update(range(frame_count))
    else:
        for bone in ("leftUpperArm", "rightUpperArm"):
            if bone in clip_bones:
                b_idx = clip_bones.index(bone)
                angles = 2.0 * np.arccos(np.clip(np.abs(rot_xyzw[:, b_idx, 3]), 0.0, 1.0))
                z_comp = rot_xyzw[:, b_idx, 2]
                chosen.add(int(np.argmax(angles)))
                chosen.add(int(np.argmax(z_comp)))
                chosen.add(int(np.argmin(z_comp)))
        remaining = max(1, max_frames - len(chosen))
        grid = np.linspace(0, frame_count - 1, num=remaining + len(chosen), dtype=int)
        for frame in grid.tolist():
            if len(chosen) >= max_frames:
                break
            chosen.add(frame)

    frames_out: list[tuple[str, np.ndarray]] = []
    for frame in sorted(chosen):
        local = np.broadcast_to(np.eye(3), (len(skeleton.names), 3, 3)).copy()
        mats = quat_xyzw_to_matrix(rot_xyzw[frame])
        for c_idx, s_idx in mapped:
            local[s_idx] = mats[c_idx]
        frames_out.append((f"{clip_name}:f{frame}", skeleton.transforms(local)))
    return frames_out


def _weld_vertices(rest_verts: np.ndarray, tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Weld coincident rest vertices (e.g. UV seam splits) into canonical representatives."""
    quantized = np.rint(rest_verts / tol).astype(np.int64)
    _, first, inverse = np.unique(quantized, axis=0, return_index=True, return_inverse=True)
    return first[inverse.ravel()], inverse.ravel()


def _vertex_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Compute area-weighted unit vertex normals."""
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    accum = np.zeros_like(verts, dtype=np.float64)
    for col in range(3):
        np.add.at(accum, tris[:, col], fn)
    return unit(accum)


def _build_welded_adjacency(weld_ids: np.ndarray, tris: np.ndarray, n_unique: int) -> list[set[int]]:
    """Build 1-ring vertex adjacency in welded vertex index space."""
    adj: list[set[int]] = [set() for _ in range(n_unique)]
    wf = weld_ids[tris]
    for a, b, c in wf.tolist():
        if a != b:
            adj[a].add(b)
            adj[b].add(a)
        if b != c:
            adj[b].add(c)
            adj[c].add(b)
        if c != a:
            adj[c].add(a)
            adj[a].add(c)
    return adj


def _derive_proportional_masks(
    rest_verts: np.ndarray,
    tris: np.ndarray,
    joint_positions: Mapping[str, Sequence[float]] | None,
    skin_weights: np.ndarray | None,
    bone_names: Sequence[str] | None,
    region_face_mask: np.ndarray | None,
    torso_face_mask: np.ndarray | None,
    arm_face_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Derive chest/axilla/shoulder/upper-arm face masks proportionally.

    Returns (zone_mask, torso_mask, left_arm_mask, right_arm_mask, x_mid, span_x).
    """
    n_faces = len(tris)
    centroids = rest_verts[tris].mean(axis=1)
    lo = rest_verts.min(axis=0)
    hi = rest_verts.max(axis=0)
    ext = np.maximum(hi - lo, 1e-6)
    x_mid = 0.5 * float(lo[0] + hi[0])
    span_x = float(ext[0])

    if joint_positions:
        jp = {k: np.asarray(v, dtype=np.float64) for k, v in joint_positions.items()}
        sh_l = jp.get("leftUpperArm", jp.get("leftShoulder"))
        sh_r = jp.get("rightUpperArm", jp.get("rightShoulder"))
        if sh_l is not None and sh_r is not None:
            x_mid = 0.5 * float(sh_l[0] + sh_r[0])
            sh_span = max(abs(float(sh_l[0] - sh_r[0])), 0.1 * float(ext[0]))
            span_x = sh_span
            y_sh = 0.5 * float(sh_l[1] + sh_r[1])
            hips = jp.get("hips")
            chest = jp.get("chest", jp.get("spine"))
            if hips is not None and y_sh > float(hips[1]) + 1e-4:
                torso_h = y_sh - float(hips[1])
            elif chest is not None and y_sh > float(chest[1]) + 1e-4:
                torso_h = (y_sh - float(chest[1])) * 2.2
            else:
                torso_h = 0.30 * float(ext[1])
            low_l = jp.get("leftLowerArm")
            arm_len = float(np.linalg.norm(low_l - sh_l)) if low_l is not None else 0.75 * sh_span
            y_lo = y_sh - 0.50 * torso_h
            y_hi = y_sh + 0.24 * torso_h
            ax = np.abs(centroids[:, 0] - x_mid)
            in_band_y = (centroids[:, 1] >= y_lo) & (centroids[:, 1] <= y_hi)
            auto_zone = in_band_y & (ax <= 0.5 * sh_span + 0.65 * arm_len)
            auto_torso = in_band_y & (ax <= 0.5 * sh_span * 1.05)
            auto_left_arm = (
                in_band_y
                & ((centroids[:, 0] - x_mid) > 0.5 * sh_span * 1.05)
                & (ax <= 0.5 * sh_span + 0.70 * arm_len)
            )
            auto_right_arm = (
                in_band_y
                & ((centroids[:, 0] - x_mid) < -0.5 * sh_span * 1.05)
                & (ax <= 0.5 * sh_span + 0.70 * arm_len)
            )
        else:
            auto_zone = np.ones(n_faces, dtype=bool)
            auto_torso = np.ones(n_faces, dtype=bool)
            auto_left_arm = np.zeros(n_faces, dtype=bool)
            auto_right_arm = np.zeros(n_faces, dtype=bool)
    else:
        # Proportional, scale-invariant bounding-box fallback (T-pose body, standing body, or local patch).
        is_3d_volume = ext[2] > 0.05 * max(ext[0], ext[1])
        has_tpose_arms = is_3d_volume and (ext[0] > 2.5 * ext[2]) and (ext[1] > 3.0 * ext[2])
        is_tall_body = is_3d_volume and (ext[1] > 4.0 * ext[2])
        ax = np.abs(centroids[:, 0] - x_mid)
        if has_tpose_arms:
            y_lo = lo[1] + 0.58 * ext[1]
            y_hi = lo[1] + 0.88 * ext[1]
            in_band_y = (centroids[:, 1] >= y_lo) & (centroids[:, 1] <= y_hi)
            auto_zone = in_band_y & (ax <= 0.42 * ext[0])
            auto_torso = in_band_y & (ax <= 0.16 * ext[0])
            auto_left_arm = in_band_y & ((centroids[:, 0] - x_mid) > 0.16 * ext[0]) & (ax <= 0.42 * ext[0])
            auto_right_arm = in_band_y & ((centroids[:, 0] - x_mid) < -0.16 * ext[0]) & (ax <= 0.42 * ext[0])
        elif is_tall_body:
            y_lo = lo[1] + 0.58 * ext[1]
            y_hi = lo[1] + 0.88 * ext[1]
            in_band_y = (centroids[:, 1] >= y_lo) & (centroids[:, 1] <= y_hi)
            auto_zone = in_band_y
            auto_torso = in_band_y
            auto_left_arm = np.zeros(n_faces, dtype=bool)
            auto_right_arm = np.zeros(n_faces, dtype=bool)
        else:
            auto_zone = np.ones(n_faces, dtype=bool)
            auto_torso = np.ones(n_faces, dtype=bool)
            auto_left_arm = np.zeros(n_faces, dtype=bool)
            auto_right_arm = np.zeros(n_faces, dtype=bool)

    # Refine arm vs torso partition when skin weights and bone names are known.
    if skin_weights is not None and bone_names is not None:
        name_to_idx = {name: i for i, name in enumerate(bone_names)}
        face_w = skin_weights[tris].mean(axis=1)
        left_arm_cols = [
            name_to_idx[n]
            for n in ("leftUpperArm", "leftUpperArmTwist", "leftLowerArm", "leftLowerArmTwist")
            if n in name_to_idx
        ]
        right_arm_cols = [
            name_to_idx[n]
            for n in ("rightUpperArm", "rightUpperArmTwist", "rightLowerArm", "rightLowerArmTwist")
            if n in name_to_idx
        ]
        torso_cols = [
            name_to_idx[n] for n in ("hips", "spine", "chest", "upperChest", "neck") if n in name_to_idx
        ]
        if left_arm_cols and right_arm_cols and torso_cols:
            w_la = face_w[:, left_arm_cols].sum(axis=1)
            w_ra = face_w[:, right_arm_cols].sum(axis=1)
            w_torso = face_w[:, torso_cols].sum(axis=1)
            auto_left_arm = auto_zone & (w_la > 0.65)
            auto_right_arm = auto_zone & (w_ra > 0.65)
            auto_torso = auto_zone & (w_torso >= 0.45) & (w_la < 0.40) & (w_ra < 0.40)

    zone = auto_zone if region_face_mask is None else np.asarray(region_face_mask, dtype=bool)
    torso = auto_torso if torso_face_mask is None else np.asarray(torso_face_mask, dtype=bool)
    if arm_face_mask is not None:
        arm = np.asarray(arm_face_mask, dtype=bool)
        left_arm = arm & (centroids[:, 0] >= x_mid)
        right_arm = arm & (centroids[:, 0] < x_mid)
    else:
        left_arm = auto_left_arm
        right_arm = auto_right_arm

    require(zone.shape == (n_faces,), "region_face_mask length must match triangle count")
    require(torso.shape == (n_faces,), "torso_face_mask length must match triangle count")
    if not zone.any():
        zone = np.ones(n_faces, dtype=bool)
    if not torso.any():
        torso = zone.copy()
    return zone, torso, left_arm, right_arm, x_mid, span_x


def _expected_normals_from_lbs(
    rest_normals: np.ndarray,
    tris: np.ndarray,
    skin_weights: np.ndarray,
    bone_transforms: np.ndarray,
    zone_ids: np.ndarray,
) -> np.ndarray:
    """Transform rest face normals by the polar SO(3) factor of face-blended LBS."""
    # Vertex blended 3x3 linear matrices: (N, 3, 3)
    lin = bone_transforms[:, :3, :3].reshape(len(bone_transforms), 9)
    vert_lin = (skin_weights @ lin).reshape(len(skin_weights), 3, 3)
    face_lin = vert_lin[tris[zone_ids]].mean(axis=1)
    u, _, vt = np.linalg.svd(face_lin)
    rot = u @ vt
    det = np.linalg.det(rot)
    flip = det < 0.0
    if np.any(flip):
        u_fix = u[flip].copy()
        u_fix[:, :, -1] *= -1.0
        rot[flip] = u_fix @ vt[flip]
    return unit(np.einsum("nij,nj->ni", rot, rest_normals[zone_ids]))


def _direct_normal_dots(
    rest_verts: np.ndarray,
    posed_verts: np.ndarray,
    tris: np.ndarray,
    rest_normals: np.ndarray,
    posed_normals: np.ndarray,
    zone_ids: np.ndarray,
    weld_ids: np.ndarray,
    adj: list[set[int]],
) -> np.ndarray:
    """Compute local-frame-aware normal dots when bone transforms are not supplied."""
    n_unique = len(adj)
    rep = np.empty(n_unique, dtype=np.intp)
    rep[weld_ids] = np.arange(len(rest_verts))
    rest_u = rest_verts[rep]
    posed_u = posed_verts[rep]

    # Precompute 2-ring neighborhoods only for welded vertices touched by zone faces.
    wf_zone = weld_ids[tris[zone_ids]]
    n_zone = len(zone_ids)
    dots = np.empty(n_zone, dtype=np.float64)

    for idx in range(n_zone):
        f = int(zone_ids[idx])
        corners = wf_zone[idx]
        ring: set[int] = set(corners.tolist())
        for c in corners.tolist():
            ring.update(adj[c])
        ring2 = set(ring)
        for v in ring:
            ring2.update(adj[v])
        if len(ring2) < 4:
            dots[idx] = float(np.dot(rest_normals[f], posed_normals[f]))
            continue
        nbr_arr = np.fromiter(ring2, dtype=np.intp, count=len(ring2))
        x = rest_u[nbr_arr]
        y = posed_u[nbr_arr]
        x_c = x - x.mean(axis=0)
        y_c = y - y.mean(axis=0)
        sx = np.linalg.svd(x_c, compute_uv=False)
        if sx[0] <= 1e-12 or sx[-1] / sx[0] < 0.05:
            # Planar or nearly planar patch: compare directly against rest normal.
            dots[idx] = float(np.dot(rest_normals[f], posed_normals[f]))
            continue
        h = x_c.T @ y_c
        u, _, vt = np.linalg.svd(h)
        rot = vt.T @ u.T
        if np.linalg.det(rot) < 0.0:
            # Local reflection/inversion of the 3D neighborhood.
            dots[idx] = -1.0
            continue
        residual = np.sqrt(np.mean(np.sum((x_c @ rot.T - y_c) ** 2, axis=1)))
        radius = float(np.sqrt(np.mean(np.sum(x_c**2, axis=1))))
        if residual > 0.30 * max(radius, 1e-6):
            dots[idx] = float(np.dot(rest_normals[f], posed_normals[f]))
        else:
            expected = unit(rot @ rest_normals[f])
            dots[idx] = float(np.dot(expected, posed_normals[f]))
    return dots


def _pair_intersections(
    verts: np.ndarray,
    tris: np.ndarray,
    weld_ids: np.ndarray,
    faces_a: np.ndarray,
    faces_b: np.ndarray,
    *,
    same_set: bool = False,
) -> list[tuple[int, int]]:
    """Return non-adjacent intersecting triangle pairs between faces_a and faces_b."""
    if len(faces_a) == 0 or len(faces_b) == 0:
        return []
    ta = verts[tris[faces_a]]
    tb = verts[tris[faces_b]]
    wa = weld_ids[tris[faces_a]]
    wb = weld_ids[tris[faces_b]]
    _, va = face_normals(ta)
    _, vb = face_normals(tb)
    if not va.any() or not vb.any():
        return []
    fa_ok = faces_a[va]
    fb_ok = faces_b[vb]
    ta_ok = ta[va]
    tb_ok = tb[vb]
    wa_ok = wa[va]
    wb_ok = wb[vb]

    index = TriangleIndex(tb_ok)
    hits: list[tuple[int, int]] = []
    for i, j in index.pairs(ta_ok.min(axis=1), ta_ok.max(axis=1)):
        gi = fa_ok[i]
        gj = fb_ok[j]
        if same_set:
            order_ok = gi < gj
        else:
            order_ok = gi != gj
        shared = (wa_ok[i, :, None] == wb_ok[j, None, :]).any(axis=(1, 2))
        keep = order_ok & (~shared)
        if not keep.any():
            continue
        ii, jj = i[keep], j[keep]
        hit = _intersecting(ta_ok[ii], tb_ok[jj])
        if hit.any():
            hits.extend(zip(fa_ok[ii[hit]].tolist(), fb_ok[jj[hit]].tolist(), strict=True))
    return hits


class _ZoneIndex:
    """Refit closed leaf boxes to every pose, retaining the rest partition."""

    def __init__(self, xyz, faces, weld):
        class Leaves(TriangleIndex):
            _WIDTH = 16

        self.width = Leaves._WIDTH
        self.faces = faces
        self.order = Leaves(xyz[faces]).order
        self.weld = weld[faces]

    def pairs(self, xyz, valid):
        w = self.width
        tri = xyz[self.faces]
        xyz = tri[self.order]
        n = (len(xyz) + w - 1) // w
        lo = np.full((n * w, 3), np.inf)
        hi = np.full((n * w, 3), -np.inf)
        lo[: len(xyz)] = xyz.min(axis=1)
        hi[: len(xyz)] = xyz.max(axis=1)
        lo = lo.reshape(n, w, 3)
        hi = hi.reshape(n, w, 3)
        l, h = lo.min(1), hi.max(1)
        for base in range(0, n, 512):
            end = min(n, base + 512)
            chunk = slice(base, end)
            mask = l[chunk, 0, None] <= h[:, 0]
            for k in range(3):
                if k:
                    mask &= l[chunk, k, None] <= h[:, k]
                mask &= h[chunk, k, None] >= l[:, k]
            mask &= np.arange(base, end)[:, None] <= np.arange(n)
            a, b = np.nonzero(mask)
            a += base
            for start in range(0, len(a), 8192):
                x, y = a[start : start + 8192], b[start : start + 8192]
                inside = lo[x, :, 0, None] <= hi[y, None, :, 0]
                for k in range(3):
                    if k:
                        inside &= lo[x, :, k, None] <= hi[y, None, :, k]
                    inside &= hi[x, :, k, None] >= lo[y, None, :, k]
                ix, r, c = np.nonzero(inside)
                i, j = x[ix] * w + r, y[ix] * w + c
                keep = i < j
                i, j = self.order[i[keep]], self.order[j[keep]]
                good = valid[i] & valid[j]
                u, v = self.weld[i], self.weld[j]
                for k in range(3):
                    good &= (u[:, k] != v[:, 0]) & (u[:, k] != v[:, 1]) & (u[:, k] != v[:, 2])
                i, j = i[good], j[good]
                if len(i):
                    hit = _intersecting(tri[i], tri[j])
                    if hit.any():
                        yield i[hit], j[hit]


def audit_shoulder_armpit_deformation(
    rest_verts: np.ndarray,
    posed_verts: np.ndarray,
    tris: np.ndarray,
    *,
    joint_positions: Mapping[str, Sequence[float]] | None = None,
    skin_weights: np.ndarray | None = None,
    bone_transforms: np.ndarray | None = None,
    bone_names: Sequence[str] | None = None,
    pose_name: str = "posed",
    region_face_mask: np.ndarray | None = None,
    torso_face_mask: np.ndarray | None = None,
    arm_face_mask: np.ndarray | None = None,
    max_crater_depth_m: float = 0.012,
    min_normal_dot: float = 0.0,
    check_self_intersection: bool = True,
) -> dict:
    """Audit shoulder/armpit concavity, inverted triangles, and fold-over in pure NumPy.

    Flags FAIL when:
      1. Any triangle in the chest/axilla/shoulder zone inverts (nDot < min_normal_dot).
      2. Any torso/ribcage/axilla vertex caves inward deeper than max_crater_depth_m
         along the rest outward normal, or crosses the torso midline ribcage plane.
      3. Non-adjacent medial upper-arm faces intersect lateral ribcage faces, or
         axilla/shoulder faces fold over and self-intersect.
    """
    evaluate = _prepare_audit(
        rest_verts,
        tris,
        joint_positions,
        skin_weights,
        bone_names,
        region_face_mask,
        torso_face_mask,
        arm_face_mask,
        max_crater_depth_m,
        min_normal_dot,
        check_self_intersection,
    )
    return evaluate(posed_verts, bone_transforms, pose_name)


def _prepare_audit(
    rest_verts,
    tris,
    joint_positions,
    skin_weights,
    bone_names,
    region_face_mask,
    torso_face_mask,
    arm_face_mask,
    max_crater_depth_m,
    min_normal_dot,
    check_self_intersection,
):
    """Build pose-independent topology and anatomical selections once per mesh."""
    rv = vertices(rest_verts, "rest_verts")
    f = triangles(tris, "tris", len(rv))
    require(np.isfinite(max_crater_depth_m) and max_crater_depth_m > 0.0, "max_crater_depth_m must be > 0")
    require(np.isfinite(min_normal_dot), "min_normal_dot must be finite")

    w_mat = None if skin_weights is None else np.asarray(skin_weights, dtype=np.float64)
    if w_mat is not None:
        require(w_mat.ndim == 2 and w_mat.shape[0] == len(rv), "skin_weights shape mismatch")
    zone_mask, torso_mask, left_arm_mask, right_arm_mask, x_mid, span_x = _derive_proportional_masks(
        rv,
        f,
        joint_positions,
        w_mat,
        bone_names,
        region_face_mask,
        torso_face_mask,
        arm_face_mask,
    )
    zone_ids = np.flatnonzero(zone_mask)
    torso_ids = np.flatnonzero(torso_mask)
    left_arm_ids = np.flatnonzero(left_arm_mask)
    right_arm_ids = np.flatnonzero(right_arm_mask)

    _, weld_ids = _weld_vertices(rv)
    n_unique = int(weld_ids.max()) + 1
    adj = _build_welded_adjacency(weld_ids, f, n_unique)

    # 1. Inverted triangle check (nDot < min_normal_dot) in axilla/chest/shoulder zone.
    rest_n, rest_valid = face_normals(rv[f])
    usable_zone = zone_ids[rest_valid[zone_ids]]
    if len(usable_zone) == 0:
        raise ValueError("Selected shoulder/armpit zone has no non-degenerate triangles")

    vn_rest = _vertex_normals(rv, f)
    torso_verts = np.unique(f[torso_ids].ravel())
    if w_mat is not None and bone_names is not None:
        name_to_idx = {name: i for i, name in enumerate(bone_names)}
        arm_cols = [
            name_to_idx[n]
            for n in (
                "leftUpperArm",
                "rightUpperArm",
                "leftUpperArmTwist",
                "rightUpperArmTwist",
                "leftLowerArm",
                "rightLowerArm",
            )
            if n in name_to_idx
        ]
        if arm_cols:
            arm_w = w_mat[torso_verts][:, arm_cols].sum(axis=1)
            filtered = torso_verts[arm_w < 0.75]
            if len(filtered):
                torso_verts = filtered

    # Compact the welded 1-rings. A collapsed ring contributes zero.
    rep = np.empty(n_unique, dtype=np.intp)
    rep[weld_ids] = np.arange(len(rv))
    rings = [adj[i] for i in weld_ids[torso_verts]]
    degree = np.array([len(ring) for ring in rings], dtype=np.intp)
    valid_ring = degree > 0
    offsets = np.cumsum(degree) - degree
    neighbors = rep[np.array([u for ring in rings for u in ring], dtype=np.intp)]
    centers = rep[weld_ids[torso_verts]]

    def laplacian(v):
        lap = np.zeros((len(centers), 3))
        total = np.add.reduceat(v[neighbors], offsets[valid_ring], axis=0)
        lap[valid_ring] = total / degree[valid_ring, None] - v[centers[valid_ring]]
        return lap

    lap_rest = laplacian(rv)
    # In the standard skin-weight partition both masks are subsets of
    # zone. Classify the actual hits instead of traversing two more BVHs.
    arms = left_arm_mask | right_arm_mask
    contained = not np.any((arms | torso_mask) & ~zone_mask)
    index = _ZoneIndex(rv, f[zone_ids], weld_ids) if check_self_intersection else None

    def evaluate(posed_verts, bone_transforms, pose_name):
        pv = vertices(posed_verts, "posed_verts")
        require(rv.shape == pv.shape, "rest_verts and posed_verts must have identical shapes")
        b_mats = None if bone_transforms is None else np.asarray(bone_transforms, dtype=np.float64)
        if b_mats is not None:
            require(
                w_mat is not None and b_mats.shape == (w_mat.shape[1], 4, 4) and np.isfinite(b_mats).all(),
                "bone_transforms must match skin_weights joint count",
            )
        posed_n, posed_valid = face_normals(pv[f])
        if b_mats is not None and w_mat is not None:
            expected_n = _expected_normals_from_lbs(rest_n, f, w_mat, b_mats, usable_zone)
            ndots = dot(expected_n, posed_n[usable_zone])
        else:
            ndots = _direct_normal_dots(rv, pv, f, rest_n, posed_n, usable_zone, weld_ids, adj)

        collapsed = ~posed_valid[usable_zone]
        ndots = np.where(collapsed, -1.0, ndots)
        inv_local = np.flatnonzero(ndots < min_normal_dot)
        inverted_faces = usable_zone[inv_local].tolist()
        min_ndot = float(ndots.min())

        # 2. Inward ribcage / armpit concavity crater check.
        pv_torso = pv.copy()
        if b_mats is not None and bone_names is not None:
            name_to_idx = {name: i for i, name in enumerate(bone_names)}
            ref_bone = next((b for b in ("upperChest", "chest", "spine", "hips") if b in name_to_idx), None)
            if ref_bone is not None:
                inv_torso = np.linalg.inv(b_mats[name_to_idx[ref_bone]])
                pv_torso = (pv @ inv_torso[:3, :3].T) + inv_torso[:3, 3]

        disp = pv_torso[torso_verts] - rv[torso_verts]
        inward = -dot(disp, vn_rest[torso_verts])

        concavity_spikes = dot(laplacian(pv_torso) - lap_rest, vn_rest[torso_verts])

        crater_mask = inward > max_crater_depth_m
        crater_verts = torso_verts[crater_mask]
        max_crater_observed = float(np.max(inward)) if len(inward) else 0.0
        max_concavity_spike = float(np.max(concavity_spikes)) if len(concavity_spikes) else 0.0

        # Ribcage midline crossing check (lateral ribcage folding across x_mid).
        dx_rest = rv[torso_verts, 0] - x_mid
        dx_posed = pv_torso[torso_verts, 0] - x_mid
        lateral = np.abs(dx_rest) > 0.12 * max(span_x, 1e-4)
        crossed = lateral & ((dx_rest * dx_posed) < 0.0)
        ribcage_crossings = torso_verts[crossed]

        # 3. Upper-arm medial vs ribcage and zone fold-over self-intersections.
        arm_torso_hits: list[tuple[int, int]] = []
        zone_self_hits: list[tuple[int, int]] = []
        if index is not None:
            for a, b in index.pairs(pv, posed_valid[zone_ids]):
                i, j = zone_ids[a], zone_ids[b]
                zone_self_hits.extend(zip(i.tolist(), j.tolist(), strict=True))
                if contained:
                    for x, y in ((i, j), (j, i)):
                        keep = arms[x] & torso_mask[y]
                        arm_torso_hits.extend(zip(x[keep].tolist(), y[keep].tolist(), strict=True))
            if not contained:
                for selected in (left_arm_ids, right_arm_ids):
                    arm_torso_hits.extend(_pair_intersections(pv, f, weld_ids, selected, torso_ids))

        failures: list[str] = []
        if inverted_faces:
            failures.append(
                f"{pose_name}: {len(inverted_faces)} inverted triangle(s) in shoulder/armpit zone "
                f"(min nDot={min_ndot:.4f} < {min_normal_dot:.4f})"
            )
        if len(crater_verts):
            failures.append(
                f"{pose_name}: {len(crater_verts)} torso/axilla vertex(es) caved inward > "
                f"{max_crater_depth_m * 1000.0:.1f} mm (max depth={max_crater_observed * 1000.0:.2f} mm)"
            )
        if len(ribcage_crossings):
            failures.append(
                f"{pose_name}: {len(ribcage_crossings)} lateral ribcage vertex(es) crossed the torso midline"
            )
        if arm_torso_hits:
            failures.append(
                f"{pose_name}: {len(arm_torso_hits)} upper-arm/ribcage intersecting triangle pair(s)"
            )
        if zone_self_hits:
            failures.append(
                f"{pose_name}: {len(zone_self_hits)} shoulder/armpit self-intersecting fold-over pair(s)"
            )

        return {
            "ok": len(failures) == 0,
            "pose": pose_name,
            "zone_face_count": len(usable_zone),
            "inverted_triangle_count": len(inverted_faces),
            "min_normal_dot": min_ndot,
            "inverted_face_indices": inverted_faces[:32],
            "max_crater_depth_m": max_crater_observed,
            "max_allowed_crater_depth_m": float(max_crater_depth_m),
            "max_concavity_spike_m": max_concavity_spike,
            "crater_vertex_count": len(crater_verts),
            "ribcage_crossing_count": len(ribcage_crossings),
            "arm_torso_intersection_count": len(arm_torso_hits),
            "zone_self_intersection_count": len(zone_self_hits),
            "failures": failures,
        }

    return evaluate


def _ktx_rgba8(raw: bytes) -> np.ndarray:
    """Read all level-zero texels, avoiding a PNG encode/decode round trip."""
    require(len(raw) >= 80 and raw.startswith(_KTX2_MAGIC), "Invalid KTX2 header")
    width, height = struct.unpack_from("<II", raw, 20)
    data = subprocess.check_output(
        ["ktx", "extract", "--transcode", "rgba8", "--raw", "-", "-"], input=raw
    )
    require(width * height > 0 and len(data) == width * height * 4, "Invalid KTX2 normal data")
    return np.frombuffer(data, dtype=np.uint8).reshape(height, width, 4)


def audit_normal_map_detail(
    image_bytes_or_array: bytes | bytearray | memoryview | str | Path | np.ndarray,
    *,
    min_std_u8: float = 6.0,
) -> dict:
    """Verify a tangent-space RGB normal map has real sculpted detail (std >= min_std_u8 / 255).

    Catches flat/near-flat normal maps such as the Wave 1 0.95/255 head normal map
    and rejects inverted-Z normal maps (mean B < 128).
    """
    require(np.isfinite(min_std_u8) and min_std_u8 >= 0.0, "min_std_u8 must be finite and >= 0")

    if isinstance(image_bytes_or_array, (str, Path)):
        raw = Path(image_bytes_or_array).read_bytes()
        return audit_normal_map_detail(raw, min_std_u8=min_std_u8)

    if isinstance(image_bytes_or_array, (bytes, bytearray, memoryview)):
        from PIL import Image

        raw = bytes(image_bytes_or_array)
        if raw.startswith(_KTX2_MAGIC):
            rgb = _ktx_rgba8(raw)[:, :, :3]
        else:
            with Image.open(io.BytesIO(raw)) as img:
                rgb = np.asarray(img.convert("RGB"))
    else:
        arr = np.asarray(image_bytes_or_array)
        require(
            arr.ndim == 3 and arr.shape[2] in (3, 4) and arr.size > 0,
            "Normal map array must be nonempty HxWx3 or HxWx4",
        )
        rgb = arr[..., :3].astype(np.float64, copy=False)
        require(np.isfinite(rgb).all(), "Normal map contains nonfinite values")
        if arr.dtype.kind == "f":
            require(
                float(rgb.min()) >= -1e-5 and float(rgb.max()) <= 1.0 + 1e-5,
                "Float normal map must be in [0, 1]",
            )
            rgb = np.clip(rgb, 0.0, 1.0) * 255.0
        else:
            require(
                float(rgb.min()) >= 0.0 and float(rgb.max()) <= 255.0,
                "Integer normal map must be in [0, 255]",
            )

    if rgb.dtype == np.uint8:
        # Compute the exact same moments with a bounded working set.
        bins = np.arange(256, dtype=np.float64)
        distribution = np.stack(
            [np.bincount(rgb[:, :, i].ravel(), minlength=256) for i in range(3)]
        ) / (rgb.shape[0] * rgb.shape[1])
        means = distribution @ bins
        stds = np.sqrt((distribution * (bins - means[:, None]) ** 2).sum(1))
    else:
        stds = rgb.std(axis=(0, 1))
        means = rgb.mean(axis=(0, 1))
    std_r, std_g, std_b = float(stds[0]), float(stds[1]), float(stds[2])
    mean_r, mean_g, mean_b = float(means[0]), float(means[1]), float(means[2])
    rg_rms_std_u8 = float(np.sqrt(0.5 * (std_r * std_r + std_g * std_g)))
    rgb_rms_std_u8 = float(np.sqrt((std_r * std_r + std_g * std_g + std_b * std_b) / 3.0))

    failures: list[str] = []
    if rg_rms_std_u8 < min_std_u8:
        failures.append(
            f"Tangent-space normal map is too flat: RG spatial std={rg_rms_std_u8:.2f}/255 < {min_std_u8:.2f}/255"
        )
    if mean_b < 128.0:
        failures.append(
            f"Tangent-space normal map B channel mean={mean_b:.2f}/255 < 128.0 (inverted or non-normal image)"
        )

    return {
        "ok": len(failures) == 0,
        "min_std_u8": float(min_std_u8),
        "std_u8": rg_rms_std_u8,
        "rg_rms_std_u8": rg_rms_std_u8,
        "rgb_rms_std_u8": rgb_rms_std_u8,
        "channel_std_u8": [std_r, std_g, std_b],
        "channel_mean_u8": [mean_r, mean_g, mean_b],
        "shape": [int(rgb.shape[0]), int(rgb.shape[1])],
        "failures": failures,
    }


def _find_head_normal_image_index(doc, mesh_name: str = "Head") -> int | None:
    meshes = doc.data.get("meshes", [])
    materials = doc.data.get("materials", [])
    textures = doc.data.get("textures", [])
    images = doc.data.get("images", [])

    for mesh in meshes:
        if mesh.get("name") == mesh_name:
            for prim in mesh.get("primitives", []):
                mat_idx = prim.get("material")
                if mat_idx is not None and 0 <= mat_idx < len(materials):
                    nrm_info = materials[mat_idx].get("normalTexture")
                    if isinstance(nrm_info, dict) and "index" in nrm_info:
                        tex = textures[nrm_info["index"]]
                        src = tex.get("extensions", {}).get("KHR_texture_basisu", {}).get("source")
                        if src is None:
                            src = tex.get("source")
                        if src is not None:
                            return int(src)
    for idx, img in enumerate(images):
        label = str(img.get("name", "")).lower()
        if "head" in label and ("nrm" in label or "normal" in label):
            return idx
    return None


def audit_glb_head_normal(
    glb_path: str | Path,
    *,
    min_std_u8: float = 6.0,
    mesh_name: str = "Head",
) -> dict:
    """Audit the embedded head_nrm tangent-space normal map inside a GLB."""
    return _audit_document_normal(read_glb(glb_path), glb_path, mesh_name, min_std_u8)


def _audit_document_normal(doc, glb_path, mesh_name, min_std_u8):
    img_idx = _find_head_normal_image_index(doc, mesh_name=mesh_name)
    if img_idx is None:
        return {
            "ok": False,
            "min_std_u8": float(min_std_u8),
            "std_u8": 0.0,
            "failures": [f"No head normalTexture found for mesh {mesh_name!r} in {Path(glb_path).name}"],
        }
    report = audit_normal_map_detail(image_bytes(doc, img_idx), min_std_u8=min_std_u8)
    report["image_index"] = img_idx
    report["image_name"] = str(doc.data["images"][img_idx].get("name", f"image_{img_idx}"))
    return report


def _find_skinned_mesh_and_skin(doc, mesh_name: str) -> tuple[dict, int]:
    meshes = doc.data.get("meshes", [])
    nodes = doc.data.get("nodes", [])
    target_mesh_idx = next((i for i, m in enumerate(meshes) if m.get("name") == mesh_name), None)
    if target_mesh_idx is None:
        for node in nodes:
            if "mesh" in node and "skin" in node:
                return meshes[node["mesh"]], int(node["skin"])
        raise ValueError(f"No mesh named {mesh_name!r} and no skinned mesh found in GLB")
    skin_idx = next((int(n["skin"]) for n in nodes if n.get("mesh") == target_mesh_idx and "skin" in n), 0)
    return meshes[target_mesh_idx], skin_idx


def audit_glb_shoulder_armpit(
    glb_path: str | Path,
    *,
    clip_paths: Sequence[str | Path] | None = None,
    mesh_name: str = "Body",
    include_standard_poses: bool = True,
    max_frames_per_clip: int = 12,
    max_crater_depth_m: float = 0.012,
    min_normal_dot: float = 0.0,
    check_self_intersection: bool = True,
    check_head_normal: bool = False,
    min_head_normal_std_u8: float = 6.0,
) -> dict:
    """Run deterministic shoulder/armpit deformation QA on a GLB across standard poses & NPZ clips."""
    t0 = time.perf_counter()
    path = Path(glb_path)
    doc = read_glb(path)
    mesh, skin_idx = _find_skinned_mesh_and_skin(doc, mesh_name)
    require(bool(doc.data.get("skins")), f"GLB {path.name} has no skin")
    skeleton = Skeleton.from_gltf(doc, skin=skin_idx)
    joint_positions = {name: skeleton.rest[i, :3, 3].tolist() for i, name in enumerate(skeleton.names)}

    prim = mesh["primitives"][0]
    attrs = prim["attributes"]
    rest_verts = doc.array(attrs["POSITION"]).astype(np.float64)
    tris = doc.array(prim["indices"]).reshape(-1, 3)
    joints = doc.array(attrs["JOINTS_0"])
    weights_raw = doc.array(attrs["WEIGHTS_0"])
    skin_weights = unpack_weights(joints, weights_raw, len(skeleton.names))

    pose_transforms: list[tuple[str, np.ndarray]] = []
    if include_standard_poses:
        for label, mats in build_standard_pose_transforms(skeleton).items():
            pose_transforms.append((label, mats))
    if clip_paths:
        for clip_path in clip_paths:
            pose_transforms.extend(
                load_npz_clip_transforms(clip_path, skeleton, max_frames=max_frames_per_clip)
            )
    require(bool(pose_transforms), "No poses or clips selected for shoulder/armpit QA")

    pose_reports: list[dict] = []
    all_failures: list[str] = []
    evaluate = _prepare_audit(
        rest_verts,
        tris,
        joint_positions,
        skin_weights,
        skeleton.names,
        None,
        None,
        None,
        max_crater_depth_m,
        min_normal_dot,
        check_self_intersection,
    )
    for label, mats in pose_transforms:
        posed_verts = skin_vertices(rest_verts, skin_weights, mats)
        rep = evaluate(posed_verts, mats, label)
        pose_reports.append(rep)
        all_failures.extend(rep["failures"])

    head_normal_report = None
    if check_head_normal:
        head_normal_report = _audit_document_normal(doc, path, "Head", min_head_normal_std_u8)
        all_failures.extend(head_normal_report["failures"])

    elapsed_s = time.perf_counter() - t0
    return {
        "ok": len(all_failures) == 0,
        "glb": path.name,
        "mesh": mesh.get("name", mesh_name),
        "poses_tested": len(pose_reports),
        "elapsed_s": round(elapsed_s, 4),
        "max_inverted_triangles": max(r["inverted_triangle_count"] for r in pose_reports),
        "min_normal_dot": min(r["min_normal_dot"] for r in pose_reports),
        "max_crater_depth_m": max(r["max_crater_depth_m"] for r in pose_reports),
        "max_arm_torso_intersections": max(r["arm_torso_intersection_count"] for r in pose_reports),
        "max_zone_self_intersections": max(r["zone_self_intersection_count"] for r in pose_reports),
        "poses": pose_reports,
        "head_normal": head_normal_report,
        "failures": all_failures,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fail-closed shoulder/armpit concavity, inverted-triangle, and head normal QA gate."
    )
    parser.add_argument("--glb", required=True, help="Path to skinned avatar GLB")
    parser.add_argument("--clips", nargs="*", default=(), help="Optional VRM-Core NPZ animation clip paths")
    parser.add_argument("--mesh", default="Body", help="Skinned body mesh name (default: Body)")
    parser.add_argument(
        "--max-crater-mm",
        type=float,
        default=12.0,
        help="Maximum allowed inward ribcage/axilla crater depth in mm (default: 12.0)",
    )
    parser.add_argument(
        "--max-frames-per-clip",
        type=int,
        default=12,
        help="Max sampled frames per NPZ clip (default: 12)",
    )
    parser.add_argument(
        "--no-standard-poses",
        action="store_true",
        help="Skip built-in lowered-arm / 83 deg / 150 deg / forward stress poses",
    )
    parser.add_argument(
        "--no-self-intersection",
        action="store_true",
        help="Skip upper-arm/ribcage and zone fold-over intersection tests",
    )
    parser.add_argument(
        "--check-head-normal",
        action="store_true",
        help="Also verify embedded head_nrm standard deviation >= --min-head-normal-std",
    )
    parser.add_argument(
        "--min-head-normal-std",
        type=float,
        default=6.0,
        help="Minimum tangent-space RG spatial std out of 255 for head_nrm (default: 6.0)",
    )
    parser.add_argument("--json-out", default=None, help="Optional path to write full JSON QA report")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    report = audit_glb_shoulder_armpit(
        args.glb,
        clip_paths=args.clips,
        mesh_name=args.mesh,
        include_standard_poses=not args.no_standard_poses,
        max_frames_per_clip=args.max_frames_per_clip,
        max_crater_depth_m=args.max_crater_mm * 0.001,
        check_self_intersection=not args.no_self_intersection,
        check_head_normal=args.check_head_normal,
        min_head_normal_std_u8=args.min_head_normal_std,
    )
    if args.json_out:
        write_json(args.json_out, report)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
