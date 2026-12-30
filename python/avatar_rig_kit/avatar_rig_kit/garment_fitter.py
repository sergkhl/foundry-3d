"""Automated headless Blender Data Transfer + .cage.bin + .delete.json garment fitter.

Fits unisex modular garments onto protagonist-masculine and protagonist-feminine
bases using Blender's DATA_TRANSFER modifier (POLYINTERP_NEAREST VGROUP_WEIGHTS
and optional boundary CUSTOM_NORMAL transfer), strict <= 4-influence weight
normalization, BVH penetration resolution (min_clearance_m=0.0025), .cage.bin
baking, _REGION_ID-aware .delete.json emission, and wearable_bvh_qa validation.

Pure-NumPy helpers (clamp_and_normalize_skin_weights, resolve_penetrations_bvh,
transfer_skin_weights_nearest_face, compute_delete_regions_from_coverage,
build_delete_json, fit_garment_offline_numpy) run cleanly without Blender.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from ._tooling import read_glb, read_primitive, require, run_blender_script, unit, write_json
from ._wearable_geometry import bvh_type, dot, face_normals, mesh_pair, triangles, vertices
from .armpit_qa import load_npz_clip_transforms
from .cage_baker import _closest_weights, _nearest_faces, bake_cage, compute_delete_group, write_cage_bin
from .pis_weights import Skeleton, skin_vertices, unpack_weights
from .wearable_bvh_qa import check_bvh_intersections, check_wearable_fit

DEFAULT_MIN_CLEARANCE_M = 0.0025
DEFAULT_DELETE_MARGIN_M = 0.008
MAX_SKIN_INFLUENCES = 4
MAX_REGION_ID = 31


def clamp_and_normalize_skin_weights(
    joints: np.ndarray | None,
    weights: np.ndarray,
    *,
    max_influences: int = MAX_SKIN_INFLUENCES,
    eps: float = 1e-8,
    fallback_joint: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Clamp per-vertex skin weights to <= max_influences and normalize sum to 1.0.

    Accepts either:
      - Dense weight matrix (N, J) with joints=None, OR
      - Sparse joint/weight streams (N, K) with arbitrary K >= 1 (including duplicates).

    Returns (out_joints (N, max_influences) uint16, out_weights (N, max_influences) float32).
    """
    require(isinstance(max_influences, int) and max_influences >= 1, "max_influences must be an integer >= 1")
    w_arr = np.asarray(weights, dtype=np.float64)
    require(w_arr.ndim == 2 and len(w_arr) > 0 and w_arr.shape[1] >= 1, "weights must be a nonempty 2D array")
    require(np.isfinite(w_arr).all(), "weights contain nonfinite values")
    require(float(w_arr.min()) >= -1e-6, "weights contain negative values")
    w_arr = np.maximum(w_arr, 0.0)

    n_verts, width = w_arr.shape
    if joints is None:
        j_arr = np.broadcast_to(np.arange(width, dtype=np.int64), (n_verts, width))
    else:
        j_arr = np.asarray(joints)
        require(
            j_arr.shape == w_arr.shape and j_arr.dtype.kind in "iu",
            "joints must be an integer array matching weights shape",
        )
        require(int(j_arr.min()) >= 0, "joints contain negative indices")
        j_arr = j_arr.astype(np.int64, copy=False)

    out_joints = np.zeros((n_verts, max_influences), dtype=np.uint16)
    out_weights = np.zeros((n_verts, max_influences), dtype=np.float32)

    for v in range(n_verts):
        merged: dict[int, float] = {}
        for j_val, w_val in zip(j_arr[v].tolist(), w_arr[v].tolist(), strict=True):
            if w_val > eps:
                merged[j_val] = merged.get(j_val, 0.0) + w_val
        if not merged:
            if fallback_joint is None:
                raise ValueError(f"Vertex {v} has zero total skin weight")
            require(fallback_joint >= 0, "fallback_joint must be nonnegative")
            out_joints[v, 0] = int(fallback_joint)
            out_weights[v, 0] = 1.0
            continue

        # Sort by weight descending, then joint index ascending for deterministic tie breaking.
        ranked = sorted(merged.items(), key=lambda item: (-item[1], item[0]))[:max_influences]
        sel_j = [item[0] for item in ranked]
        sel_w = np.asarray([item[1] for item in ranked], dtype=np.float64)
        total = float(sel_w.sum())
        require(total > 0.0, f"Vertex {v} has zero selected skin weight")
        normed = (sel_w / total).astype(np.float32)
        # Absorb float32 rounding error onto the primary influence so sum == 1.0 tightly.
        residual = np.float32(1.0) - normed.sum(dtype=np.float32)
        normed[0] = np.float32(normed[0] + residual)
        k = len(sel_j)
        out_joints[v, :k] = np.asarray(sel_j, dtype=np.uint16)
        out_weights[v, :k] = normed

    return out_joints, out_weights


def _smooth_vertex_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    accum = np.zeros_like(verts, dtype=np.float64)
    for col in range(3):
        np.add.at(accum, tris[:, col], fn)
    return unit(accum)


def resolve_penetrations_bvh(
    garment_verts: np.ndarray,
    garment_tris: np.ndarray,
    body_verts: np.ndarray,
    body_tris: np.ndarray,
    *,
    min_clearance_m: float = DEFAULT_MIN_CLEARANCE_M,
    max_iterations: int = 4,
    backend: str = "auto",
) -> tuple[np.ndarray, dict]:
    """Resolve minor garment/body penetrations via outward BVH clearance push-out."""
    g, gf, b, bf = mesh_pair(garment_verts, garment_tris, body_verts, body_tris)
    require(np.isfinite(min_clearance_m) and min_clearance_m > 0.0, "min_clearance_m must be > 0")
    require(isinstance(max_iterations, int) and max_iterations >= 1, "max_iterations must be >= 1")

    body_vn = _smooth_vertex_normals(b, bf)
    tris_xyz = b[bf]
    _, valid = face_normals(tris_xyz)
    require(valid.any(), "Cannot resolve penetrations against an entirely degenerate body")
    valid_ids = np.flatnonzero(valid)
    tree_cls = bvh_type(backend)

    def nearest_anchors(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if tree_cls is not None:
            tree = tree_cls.FromPolygons(b.tolist(), bf[valid].tolist(), all_triangles=True, epsilon=0.0)
            hits, _, local_ids, _ = zip(*(tree.find_nearest(p) for p in pts.tolist()), strict=True)
            require(None not in local_ids, "BVH nearest lookup returned None")
            face_ids = valid_ids[np.asarray(local_ids, dtype=np.intp)]
            bary = _closest_weights(np.asarray(hits, dtype=np.float64), tris_xyz[face_ids])
        else:
            face_ids = valid_ids[_nearest_faces(pts, tris_xyz[valid])]
            bary = _closest_weights(pts, tris_xyz[face_ids])
        anchors = np.einsum("ij,ijk->ik", bary, tris_xyz[face_ids])
        normals = unit(np.einsum("ij,ijk->ik", bary, body_vn[bf[face_ids]]))
        return anchors, normals

    fitted = g.copy()
    anchors, normals = nearest_anchors(fitted)
    signed_before = dot(fitted - anchors, normals)
    min_before = float(signed_before.min())

    pushed_vertices: set[int] = set()
    iterations_used = 0
    for it in range(max_iterations):
        iterations_used = it + 1
        anchors, normals = nearest_anchors(fitted)
        signed = dot(fitted - anchors, normals)
        too_close = np.flatnonzero(signed < min_clearance_m)
        if len(too_close):
            fitted[too_close] = anchors[too_close] + normals[too_close] * min_clearance_m
            pushed_vertices.update(too_close.tolist())

        # Also check triangle centroids for chordal sag across convex body ridges.
        centroids = fitted[gf].mean(axis=1)
        c_anchors, c_normals = nearest_anchors(centroids)
        c_signed = dot(centroids - c_anchors, c_normals)
        sag_faces = np.flatnonzero(c_signed < 0.5 * min_clearance_m)
        if len(sag_faces):
            bump = np.zeros(len(fitted), dtype=np.float64)
            for f_idx in sag_faces.tolist():
                delta_c = (0.75 * min_clearance_m) - float(c_signed[f_idx])
                for v_idx in gf[f_idx].tolist():
                    bump[v_idx] = max(bump[v_idx], delta_c)
                    pushed_vertices.add(v_idx)
            anchors_v, normals_v = nearest_anchors(fitted)
            fitted = fitted + normals_v * bump[:, None]

        rem = int(check_bvh_intersections(fitted, gf, b, bf, check_corners=False, backend=backend))
        if rem == 0:
            break
        # Gently lift any remaining low-clearance vertices before next check.
        anchors_v, normals_v = nearest_anchors(fitted)
        signed_v = dot(fitted - anchors_v, normals_v)
        low = np.flatnonzero(signed_v < min_clearance_m * (1.0 + 0.5 * (it + 1)))
        if len(low):
            fitted[low] = fitted[low] + normals_v[low] * (0.5 * min_clearance_m)
            pushed_vertices.update(low.tolist())

    anchors_after, normals_after = nearest_anchors(fitted)
    signed_after = dot(fitted - anchors_after, normals_after)
    remaining_hits = int(check_bvh_intersections(fitted, gf, b, bf, check_corners=False, backend=backend))
    return fitted, {
        "vertices_pushed": len(pushed_vertices),
        "min_clearance_before_m": min_before,
        "min_clearance_after_m": float(signed_after.min()),
        "iterations": iterations_used,
        "remaining_intersections": remaining_hits,
    }


def transfer_skin_weights_nearest_face(
    garment_verts: np.ndarray,
    body_verts: np.ndarray,
    body_tris: np.ndarray,
    body_joints: np.ndarray,
    body_weights: np.ndarray,
    *,
    max_influences: int = MAX_SKIN_INFLUENCES,
    smooth_iterations: int = 1,
    garment_tris: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy POLYINTERP_NEAREST skin weight transfer + smoothing + <=4 clamp."""
    g = vertices(garment_verts, "garment_verts")
    b = vertices(body_verts, "body_verts")
    bf = triangles(body_tris, "body_tris", len(b))
    bj = np.asarray(body_joints, dtype=np.int64)
    bw = np.asarray(body_weights, dtype=np.float64)
    require(bj.ndim == 2 and bj.shape == bw.shape and len(bj) == len(b), "Invalid body skin weight arrays")
    require(smooth_iterations >= 0, "smooth_iterations must be >= 0")

    tris_xyz = b[bf]
    _, valid = face_normals(tris_xyz)
    require(valid.any(), "Cannot transfer weights from an entirely degenerate body")
    valid_ids = np.flatnonzero(valid)
    face_ids = valid_ids[_nearest_faces(g, tris_xyz[valid])]
    bary = _closest_weights(g, tris_xyz[face_ids])

    joint_count = int(bj.max()) + 1
    dense_body = np.zeros((len(b), joint_count), dtype=np.float64)
    np.add.at(dense_body, (np.arange(len(b))[:, None], bj), bw)

    # Barycentrically interpolate body weights across the 3 vertices of each nearest face.
    dense_garment = np.einsum("ij,ijk->ik", bary, dense_body[bf[face_ids]])

    if smooth_iterations > 0 and garment_tris is not None:
        gf = triangles(garment_tris, "garment_tris", len(g))
        adj: list[set[int]] = [set() for _ in range(len(g))]
        for a, c, d in gf.tolist():
            adj[a].update((c, d))
            adj[c].update((a, d))
            adj[d].update((a, c))
        for _ in range(smooth_iterations):
            smoothed = dense_garment.copy()
            for v_idx, nbrs in enumerate(adj):
                if nbrs:
                    smoothed[v_idx] = 0.75 * dense_garment[v_idx] + 0.25 * dense_garment[list(nbrs)].mean(axis=0)
            dense_garment = smoothed

    return clamp_and_normalize_skin_weights(None, dense_garment, max_influences=max_influences)


def compute_delete_regions_from_coverage(
    body_region_ids: Sequence[int] | np.ndarray | None,
    body_tris: np.ndarray,
    covered_tri_indices: Sequence[int] | np.ndarray,
    *,
    min_region_coverage: float = 0.85,
    explicit_regions: Sequence[int] | None = None,
) -> dict:
    """Derive 32-bit _REGION_ID hideRegionMask from occluded triangles and/or explicit IDs."""
    require(0.0 < min_region_coverage <= 1.0, "min_region_coverage must be in (0, 1]")
    hidden_set: set[int] = set()
    region_coverage: dict[str, float] = {}

    if explicit_regions is not None:
        for reg in explicit_regions:
            require(
                isinstance(reg, (int, np.integer)) and not isinstance(reg, bool) and 0 <= int(reg) <= MAX_REGION_ID,
                f"Region ID must be an int in [0, {MAX_REGION_ID}], got {reg!r}",
            )
            hidden_set.add(int(reg))

    if body_region_ids is not None:
        reg_arr = np.asarray(body_region_ids)
        require(reg_arr.ndim == 1 and reg_arr.dtype.kind in "iu", "body_region_ids must be a 1D integer array")
        require(int(reg_arr.min()) >= 0 and int(reg_arr.max()) <= MAX_REGION_ID, "Region IDs must be in [0, 31]")
        bf = triangles(body_tris, "body_tris", len(reg_arr))
        # Assign each triangle to its primary region ID (vertex 0, matching flat varying semantics).
        tri_regions = reg_arr[bf[:, 0]]
        covered_mask = np.zeros(len(bf), dtype=bool)
        if len(covered_tri_indices):
            cov = np.asarray(covered_tri_indices, dtype=np.intp)
            require(cov.min() >= 0 and cov.max() < len(bf), "covered_tri_indices out of bounds")
            covered_mask[cov] = True

        for reg_id in np.unique(tri_regions).tolist():
            in_reg = tri_regions == reg_id
            total = int(np.count_nonzero(in_reg))
            cov_count = int(np.count_nonzero(in_reg & covered_mask))
            ratio = cov_count / total if total else 0.0
            region_coverage[str(reg_id)] = round(float(ratio), 4)
            if total > 0 and ratio >= min_region_coverage:
                hidden_set.add(int(reg_id))

    mask = 0
    for reg_id in sorted(hidden_set):
        mask |= 1 << reg_id

    return {
        "hide_region_mask": int(mask),
        "hidden_regions": sorted(hidden_set),
        "region_coverage": region_coverage,
    }


def build_delete_json(
    delete_group: Mapping[str, object],
    *,
    asset: str = "protagonist-masculine",
    tier: str = "desktop",
    primitive: str = "Body",
    hide_region_mask: int = 0,
    hidden_regions: Sequence[int] = (),
    coverage: str = "auto_fitted",
    index_space: str = "packed",
) -> dict:
    """Assemble the canonical .delete.json payload for Swap-Live discard & Commit Bake pruning."""
    require(tier in ("desktop", "mobile"), f"tier must be 'desktop' or 'mobile', got {tier!r}")
    require(
        isinstance(hide_region_mask, int) and not isinstance(hide_region_mask, bool) and 0 <= hide_region_mask <= 0xFFFFFFFF,
        "hide_region_mask must be a uint32 integer",
    )
    tri_ids = [int(i) for i in delete_group["triangle_indices"]]  # type: ignore[index]
    vert_ids = [int(i) for i in delete_group["vertex_indices"]]  # type: ignore[index]
    src_verts = int(delete_group["source_vertices"])  # type: ignore[arg-type]
    src_tris = int(delete_group["source_triangles"])  # type: ignore[arg-type]
    return {
        "asset": str(asset),
        "tier": tier,
        "primitive": str(primitive),
        "index_space": str(index_space),
        "source_vertices": src_verts,
        "source_triangles": src_tris,
        "vertex_indices": vert_ids,
        "triangle_indices": tri_ids,
        "triangles_pruned": len(tri_ids),
        "vertices_pruned": len(vert_ids),
        "triangles_after_bake": src_tris - len(tri_ids),
        "vertices_after_bake": src_verts - len(vert_ids),
        "hideRegionMask": int(hide_region_mask),
        "hiddenRegions": sorted(int(r) for r in hidden_regions),
        "coverage": str(coverage),
    }


def _merge_explicit_region_deletions(
    delete_group: dict,
    body_region_ids: np.ndarray | None,
    body_tris: np.ndarray,
    explicit_regions: Sequence[int] | None,
) -> dict:
    """Merge triangles belonging to explicit hidden _REGION_IDs into delete_group."""
    if body_region_ids is None or not explicit_regions:
        return delete_group
    reg_arr = np.asarray(body_region_ids)
    bf = triangles(body_tris, "body_tris", len(reg_arr))
    hidden = np.zeros(len(bf), dtype=bool)
    if delete_group["triangle_indices"]:
        hidden[np.asarray(delete_group["triangle_indices"], dtype=np.intp)] = True
    exp_set = {int(r) for r in explicit_regions}
    tri_reg = reg_arr[bf[:, 0]]
    for reg_id in exp_set:
        hidden |= tri_reg == reg_id

    removed = np.zeros(len(reg_arr), dtype=bool)
    removed[bf[hidden]] = True
    removed[bf[~hidden]] = False
    tri_ids = np.flatnonzero(hidden).tolist()
    vert_ids = np.flatnonzero(removed).tolist()
    return {
        "source_triangles": len(bf),
        "source_vertices": len(reg_arr),
        "triangle_indices": tri_ids,
        "vertex_indices": vert_ids,
        "triangles_pruned": len(tri_ids),
        "vertices_pruned": len(vert_ids),
        "triangles_after_bake": len(bf) - len(tri_ids),
        "vertices_after_bake": len(reg_arr) - len(vert_ids),
    }


def fit_garment_offline_numpy(
    garment_verts: np.ndarray,
    garment_tris: np.ndarray,
    body_verts: np.ndarray,
    body_tris: np.ndarray,
    *,
    out_dir: str | Path | None = None,
    garment_name: str = "garment",
    asset_id: str = "protagonist-masculine",
    tier: str = "desktop",
    body_joints: np.ndarray | None = None,
    body_weights: np.ndarray | None = None,
    body_region_ids: Sequence[int] | np.ndarray | None = None,
    explicit_regions: Sequence[int] | None = None,
    min_clearance_m: float = DEFAULT_MIN_CLEARANCE_M,
    delete_margin_m: float = DEFAULT_DELETE_MARGIN_M,
    min_region_coverage: float = 0.85,
    smooth_weight_iterations: int = 1,
    check_corners: bool = True,
    poses: Mapping | None = None,
    backend: str = "auto",
) -> dict:
    """Run the full pure-NumPy garment fit, weight transfer, cage bake, delete.json, and BVH QA."""
    g, gf, b, bf = mesh_pair(garment_verts, garment_tris, body_verts, body_tris)
    fitted_verts, pen_stats = resolve_penetrations_bvh(
        g,
        gf,
        b,
        bf,
        min_clearance_m=min_clearance_m,
        backend=backend,
    )

    out_joints = None
    out_weights = None
    if body_joints is not None and body_weights is not None:
        out_joints, out_weights = transfer_skin_weights_nearest_face(
            fitted_verts,
            b,
            bf,
            body_joints,
            body_weights,
            max_influences=MAX_SKIN_INFLUENCES,
            smooth_iterations=smooth_weight_iterations,
            garment_tris=gf,
        )

    cage = bake_cage(fitted_verts, b, bf, backend=backend)
    delete_group = compute_delete_group(fitted_verts, gf, b, bf, margin_m=delete_margin_m)
    reg_arr = None if body_region_ids is None else np.asarray(body_region_ids)
    delete_group = _merge_explicit_region_deletions(delete_group, reg_arr, bf, explicit_regions)
    region_info = compute_delete_regions_from_coverage(
        reg_arr,
        bf,
        delete_group["triangle_indices"],
        min_region_coverage=min_region_coverage,
        explicit_regions=explicit_regions,
    )
    delete_payload = build_delete_json(
        delete_group,
        asset=asset_id,
        tier=tier,
        hide_region_mask=region_info["hide_region_mask"],
        hidden_regions=region_info["hidden_regions"],
    )

    bvh_qa = check_wearable_fit(
        fitted_verts,
        gf,
        b,
        bf,
        check_corners=check_corners,
        cage=cage,
        poses=poses,
        backend=backend,
    )

    output_paths: dict[str, str] = {}
    if out_dir is not None:
        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        cage_path = out_root / f"{garment_name}_{tier}.cage.bin"
        delete_path = out_root / f"{garment_name}_{tier}.delete.json"
        report_path = out_root / f"{garment_name}_{tier}.fit_report.json"
        write_cage_bin(cage_path, cage)
        write_json(delete_path, delete_payload)
        summary = {
            "ok": bool(bvh_qa["ok"]),
            "asset_id": asset_id,
            "garment_name": garment_name,
            "tier": tier,
            "penetration_stats": pen_stats,
            "region_info": region_info,
            "bvh_qa": bvh_qa,
        }
        write_json(report_path, summary)
        output_paths = {
            "cage_bin": str(cage_path),
            "delete_json": str(delete_path),
            "fit_report": str(report_path),
        }

    return {
        "ok": bool(bvh_qa["ok"]),
        "fitted_verts": fitted_verts.astype(np.float32),
        "cage": cage,
        "joints": out_joints,
        "weights": out_weights,
        "delete_json": delete_payload,
        "region_info": region_info,
        "penetration_stats": pen_stats,
        "bvh_qa": bvh_qa,
        "output_paths": output_paths,
    }


def _blender_to_gltf_xyz(pts: np.ndarray) -> np.ndarray:
    return np.column_stack((pts[:, 0], pts[:, 2], -pts[:, 1]))


def _gltf_to_blender_xyz(pts: np.ndarray) -> np.ndarray:
    return np.column_stack((pts[:, 0], -pts[:, 2], pts[:, 1]))


def _import_blender_asset(path: Path) -> list:
    import bpy

    before = set(bpy.data.objects)
    suffix = path.suffix.lower()
    if suffix in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif suffix == ".blend":
        with bpy.data.libraries.load(str(path), link=False) as (data_from, data_to):
            data_to.objects = list(data_from.objects)
        for obj in data_to.objects:
            if obj is not None and obj.name not in bpy.context.collection.objects:
                bpy.context.collection.objects.link(obj)
    else:
        raise ValueError(f"Unsupported asset extension {suffix!r} for {path.name}")
    return [obj for obj in bpy.data.objects if obj not in before]


def fit_garment_in_blender_session(
    base_path: str | Path,
    garment_path: str | Path,
    out_dir: str | Path,
    *,
    garment_name: str | None = None,
    asset_id: str = "protagonist-masculine",
    tier: str = "desktop",
    body_mesh_name: str = "Body",
    explicit_regions: Sequence[int] | None = None,
    check_poses: Sequence[str | Path] = (),
    min_clearance_m: float = DEFAULT_MIN_CLEARANCE_M,
    delete_margin_m: float = DEFAULT_DELETE_MARGIN_M,
    smooth_weight_iterations: int = 2,
    transfer_boundary_normals: bool = True,
    align_to_body: bool = True,
) -> dict:
    """Execute Blender DATA_TRANSFER + weight clamp + BVH push-out + cage/delete/QA inside Blender."""
    import bmesh
    import bpy
    from mathutils import Vector

    base_file = Path(base_path)
    garment_file = Path(garment_path)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    stem = garment_name or garment_file.stem

    bpy.ops.wm.read_factory_settings(use_empty=True)
    base_objs = _import_blender_asset(base_file)
    body_obj = next((o for o in base_objs if o.type == "MESH" and o.name == body_mesh_name), None)
    if body_obj is None:
        body_obj = next((o for o in base_objs if o.type == "MESH"), None)
    require(body_obj is not None, f"No Body mesh found in {base_file.name}")
    armature_obj = next((o for o in base_objs if o.type == "ARMATURE"), None)

    garment_objs = _import_blender_asset(garment_file)
    garment_obj = next((o for o in garment_objs if o.type == "MESH"), None)
    require(garment_obj is not None, f"No garment mesh found in {garment_file.name}")

    # 1. Align garment to target base body if their bounding boxes do not yet overlap cleanly.
    if align_to_body:
        b_world = np.array([tuple(body_obj.matrix_world @ v.co) for v in body_obj.data.vertices], dtype=np.float64)
        g_world = np.array([tuple(garment_obj.matrix_world @ v.co) for v in garment_obj.data.vertices], dtype=np.float64)
        b_cx, b_cy = 0.5 * (b_world[:, 0].min() + b_world[:, 0].max()), 0.5 * (b_world[:, 1].min() + b_world[:, 1].max())
        g_cx, g_cy = 0.5 * (g_world[:, 0].min() + g_world[:, 0].max()), 0.5 * (g_world[:, 1].min() + g_world[:, 1].max())
        shift_x = b_cx - g_cx
        shift_y = b_cy - g_cy
        if abs(shift_x) > 0.02 or abs(shift_y) > 0.02:
            garment_obj.location += Vector((shift_x, shift_y, 0.0))
        bpy.context.view_layer.update()

    # Apply transforms so garment and body share world space cleanly.
    bpy.ops.object.select_all(action="DESELECT")
    garment_obj.select_set(True)
    bpy.context.view_layer.objects.active = garment_obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # 2. Resolve minor initial penetrations via BVH push-out (min_clearance_m=0.0025).
    body_obj.data.calc_loop_triangles()
    garment_obj.data.calc_loop_triangles()
    body_bl = np.array([tuple(body_obj.matrix_world @ v.co) for v in body_obj.data.vertices], dtype=np.float64)
    body_tris = np.array([tuple(tri.vertices) for tri in body_obj.data.loop_triangles], dtype=np.int64)
    garm_bl = np.array([tuple(garment_obj.matrix_world @ v.co) for v in garment_obj.data.vertices], dtype=np.float64)
    garm_tris = np.array([tuple(tri.vertices) for tri in garment_obj.data.loop_triangles], dtype=np.int64)

    fitted_gltf, pen_stats = resolve_penetrations_bvh(
        _blender_to_gltf_xyz(garm_bl),
        garm_tris,
        _blender_to_gltf_xyz(body_bl),
        body_tris,
        min_clearance_m=min_clearance_m,
        backend="blender",
    )
    fitted_bl = _gltf_to_blender_xyz(fitted_gltf)
    inv_g = garment_obj.matrix_world.inverted()
    for v_idx, pt in enumerate(fitted_bl.tolist()):
        garment_obj.data.vertices[v_idx].co = inv_g @ Vector(pt)
    garment_obj.data.update()

    # 3. Blender DATA_TRANSFER modifier: POLYINTERP_NEAREST VGROUP_WEIGHTS from base Body.
    garment_obj.vertex_groups.clear()
    bpy.ops.object.select_all(action="DESELECT")
    garment_obj.select_set(True)
    bpy.context.view_layer.objects.active = garment_obj

    dt_weights = garment_obj.modifiers.new(name="TransferSkinWeights", type="DATA_TRANSFER")
    dt_weights.object = body_obj
    dt_weights.use_vert_data = True
    dt_weights.data_types_verts = {"VGROUP_WEIGHTS"}
    dt_weights.vert_mapping = "POLYINTERP_NEAREST"
    bpy.ops.object.datalayout_transfer(modifier=dt_weights.name)
    bpy.ops.object.modifier_apply(modifier=dt_weights.name)

    # Optional boundary custom-normal transfer along open hem/collar/cuff borders.
    if transfer_boundary_normals:
        bm = bmesh.new()
        bm.from_mesh(garment_obj.data)
        boundary_ids = sorted({v.index for e in bm.edges if len(e.link_faces) == 1 for v in e.verts})
        bm.free()
        if boundary_ids:
            b_vg = garment_obj.vertex_groups.new(name="_BoundaryLoops")
            b_vg.add(boundary_ids, 1.0, "REPLACE")
            dt_nrm = garment_obj.modifiers.new(name="TransferBoundaryNormals", type="DATA_TRANSFER")
            dt_nrm.object = body_obj
            dt_nrm.use_loop_data = True
            dt_nrm.data_types_loops = {"CUSTOM_NORMAL"}
            dt_nrm.loop_mapping = "POLYINTERP_NEAREST"
            dt_nrm.vertex_group = b_vg.name
            bpy.ops.object.modifier_apply(modifier=dt_nrm.name)
            garment_obj.vertex_groups.remove(b_vg)

    # 4. Smooth weights + strict <= 4 bone influence limit & normalization.
    if len(garment_obj.vertex_groups) > 0:
        if smooth_weight_iterations > 0:
            bpy.ops.object.vertex_group_smooth(
                group_select_mode="ALL",
                factor=0.25,
                repeat=int(smooth_weight_iterations),
            )
        bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=MAX_SKIN_INFLUENCES)
        bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)

    # Parent to base armature and export fitted GLB.
    if armature_obj is not None:
        garment_obj.parent = armature_obj
        arm_mod = next((m for m in garment_obj.modifiers if m.type == "ARMATURE"), None)
        if arm_mod is None:
            arm_mod = garment_obj.modifiers.new(name="Armature", type="ARMATURE")
        arm_mod.object = armature_obj

    out_glb = out_root / f"{stem}_{tier}.glb"
    bpy.ops.object.select_all(action="DESELECT")
    garment_obj.select_set(True)
    if armature_obj is not None:
        armature_obj.select_set(True)
    bpy.context.view_layer.objects.active = garment_obj
    bpy.ops.export_scene.gltf(
        filepath=str(out_glb),
        export_format="GLB",
        use_selection=True,
        export_apply=False,
    )

    # 5. Bake .cage.bin, .delete.json, and run wearable_bvh_qa against exported primitive streams.
    g_doc = read_glb(out_glb)
    g_attrs, g_tris_exp, _ = read_primitive(g_doc, garment_obj.name)
    g_verts_exp = g_attrs["POSITION"].astype(np.float64)

    body_region_ids = None
    poses_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if base_file.suffix.lower() in (".glb", ".gltf"):
        b_doc = read_glb(base_file)
        b_attrs, b_tris_exp, _ = read_primitive(b_doc, body_mesh_name)
        b_verts_exp = b_attrs["POSITION"].astype(np.float64)
        body_region_ids = b_attrs.get("_REGION_ID")
        if check_poses and b_doc.data.get("skins") and "JOINTS_0" in g_attrs and "JOINTS_0" in b_attrs:
            skel = Skeleton.from_gltf(b_doc, skin=0)
            b_w = unpack_weights(b_attrs["JOINTS_0"], b_attrs["WEIGHTS_0"], len(skel.names))
            g_w = unpack_weights(g_attrs["JOINTS_0"], g_attrs["WEIGHTS_0"], len(skel.names))
            for clip_path in check_poses:
                for label, mats in load_npz_clip_transforms(clip_path, skel, max_frames=8):
                    poses_map[label] = (
                        skin_vertices(g_verts_exp, g_w, mats),
                        skin_vertices(b_verts_exp, b_w, mats),
                    )
    else:
        b_verts_exp = _blender_to_gltf_xyz(body_bl)
        b_tris_exp = body_tris

    cage = bake_cage(g_verts_exp, b_verts_exp, b_tris_exp, backend="blender")
    cage_path = out_root / f"{stem}_{tier}.cage.bin"
    write_cage_bin(cage_path, cage)

    delete_group = compute_delete_group(g_verts_exp, g_tris_exp, b_verts_exp, b_tris_exp, margin_m=delete_margin_m)
    delete_group = _merge_explicit_region_deletions(delete_group, body_region_ids, b_tris_exp, explicit_regions)
    region_info = compute_delete_regions_from_coverage(
        body_region_ids,
        b_tris_exp,
        delete_group["triangle_indices"],
        explicit_regions=explicit_regions,
    )
    delete_payload = build_delete_json(
        delete_group,
        asset=asset_id,
        tier=tier,
        hide_region_mask=region_info["hide_region_mask"],
        hidden_regions=region_info["hidden_regions"],
    )
    delete_path = out_root / f"{stem}_{tier}.delete.json"
    write_json(delete_path, delete_payload)

    bvh_qa = check_wearable_fit(
        g_verts_exp,
        g_tris_exp,
        b_verts_exp,
        b_tris_exp,
        check_corners=True,
        cage=cage,
        poses=poses_map or None,
        backend="blender",
    )
    report = {
        "ok": bool(bvh_qa["ok"]),
        "asset_id": asset_id,
        "garment_name": stem,
        "tier": tier,
        "penetration_stats": pen_stats,
        "region_info": region_info,
        "bvh_qa": bvh_qa,
        "output_paths": {
            "glb": str(out_glb),
            "cage_bin": str(cage_path),
            "delete_json": str(delete_path),
        },
    }
    report_path = out_root / f"{stem}_{tier}.fit_report.json"
    write_json(report_path, report)
    report["output_paths"]["fit_report"] = str(report_path)
    return report


def fit_garment_to_base_blender(
    base_path: str | Path,
    garment_path: str | Path,
    out_dir: str | Path,
    *,
    garment_name: str | None = None,
    asset_id: str = "protagonist-masculine",
    tier: str = "desktop",
    body_mesh_name: str = "Body",
    explicit_regions: Sequence[int] | None = None,
    check_poses: Sequence[str | Path] = (),
    min_clearance_m: float = DEFAULT_MIN_CLEARANCE_M,
    delete_margin_m: float = DEFAULT_DELETE_MARGIN_M,
    blender: str | Path | None = None,
) -> dict:
    """Invoke headless Blender 5.3 to run fit_garment_in_blender_session and return its report."""
    try:
        import bpy  # noqa: F401
    except ImportError:
        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        stem = garment_name or Path(garment_path).stem
        args: list[str | Path] = [
            "--base",
            Path(base_path).resolve(),
            "--garment",
            Path(garment_path).resolve(),
            "--out-dir",
            out_root.resolve(),
            "--asset-id",
            asset_id,
            "--tier",
            tier,
            "--body-mesh",
            body_mesh_name,
            "--garment-name",
            stem,
            "--min-clearance-mm",
            str(min_clearance_m * 1000.0),
            "--delete-margin-mm",
            str(delete_margin_m * 1000.0),
        ]
        if explicit_regions:
            args.extend(["--regions", *(str(int(r)) for r in explicit_regions)])
        if check_poses:
            args.extend(["--check-poses", *(str(Path(p).resolve()) for p in check_poses)])
        run_blender_script(Path(__file__), args, blender=blender, capture_output=True)
        report_path = out_root / f"{stem}_{tier}.fit_report.json"
        return json.loads(report_path.read_text(encoding="utf-8"))

    return fit_garment_in_blender_session(
        base_path,
        garment_path,
        out_dir,
        garment_name=garment_name,
        asset_id=asset_id,
        tier=tier,
        body_mesh_name=body_mesh_name,
        explicit_regions=explicit_regions,
        check_poses=check_poses,
        min_clearance_m=min_clearance_m,
        delete_margin_m=delete_margin_m,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    if argv is None:
        raw_argv = sys.argv[1:]
        if "--" in raw_argv:
            raw_argv = raw_argv[raw_argv.index("--") + 1 :]
    else:
        raw_argv = list(argv)

    parser = argparse.ArgumentParser(
        description="Automated garment Data Transfer + .cage.bin + .delete.json + BVH QA fitter."
    )
    parser.add_argument("--base", required=True, help="Target base body GLB or BLEND")
    parser.add_argument("--garment", required=True, help="Input garment GLB or BLEND")
    parser.add_argument("--out-dir", required=True, help="Output directory for fitted artifacts")
    parser.add_argument("--garment-name", default=None, help="Output file prefix (default: garment stem)")
    parser.add_argument("--asset-id", default="protagonist-masculine", help="Target base asset ID")
    parser.add_argument("--tier", choices=("desktop", "mobile"), default="desktop")
    parser.add_argument("--body-mesh", default="Body", help="Base body mesh name (default: Body)")
    parser.add_argument("--regions", nargs="*", type=int, default=None, help="Explicit _REGION_IDs (0..31) to hide")
    parser.add_argument("--check-poses", nargs="*", default=(), help="Optional NPZ clip paths for pose BVH QA")
    parser.add_argument("--min-clearance-mm", type=float, default=2.5, help="BVH push-out clearance in mm")
    parser.add_argument("--delete-margin-mm", type=float, default=8.0, help="Delete-group cover ray margin in mm")
    parser.add_argument(
        "--offline-numpy",
        action="store_true",
        help="Run pure-NumPy GLB-to-GLB fitting without launching Blender",
    )
    return parser.parse_args(raw_argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.offline_numpy:
        b_doc = read_glb(args.base)
        g_doc = read_glb(args.garment)
        b_attrs, b_tris, _ = read_primitive(b_doc, args.body_mesh)
        g_mesh_name = g_doc.data["meshes"][0]["name"]
        g_attrs, g_tris, _ = read_primitive(g_doc, g_mesh_name)
        report = fit_garment_offline_numpy(
            g_attrs["POSITION"].astype(np.float64),
            g_tris,
            b_attrs["POSITION"].astype(np.float64),
            b_tris,
            out_dir=args.out_dir,
            garment_name=args.garment_name or Path(args.garment).stem,
            asset_id=args.asset_id,
            tier=args.tier,
            body_joints=b_attrs.get("JOINTS_0"),
            body_weights=b_attrs.get("WEIGHTS_0"),
            body_region_ids=b_attrs.get("_REGION_ID"),
            explicit_regions=args.regions,
            min_clearance_m=args.min_clearance_mm * 0.001,
            delete_margin_m=args.delete_margin_mm * 0.001,
            backend="numpy",
        )
        printable = {k: v for k, v in report.items() if k not in ("fitted_verts", "cage", "joints", "weights")}
        print(json.dumps(printable, indent=2))
        return 0 if report["ok"] else 1

    report = fit_garment_to_base_blender(
        args.base,
        args.garment,
        args.out_dir,
        garment_name=args.garment_name,
        asset_id=args.asset_id,
        tier=args.tier,
        body_mesh_name=args.body_mesh,
        explicit_regions=args.regions,
        check_poses=args.check_poses,
        min_clearance_m=args.min_clearance_mm * 0.001,
        delete_margin_m=args.delete_margin_mm * 0.001,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
