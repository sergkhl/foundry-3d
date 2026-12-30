"""Unit tests for armpit_qa, scalp_cap_baker, and garment_fitter (pure-NumPy core)."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
from avatar_rig_kit import (
    DEFAULT_MAX_GAP_M,
    DEFAULT_MIN_CLEARANCE_M,
    DEFAULT_RADIAL_OFFSET_M,
    MAX_RADIAL_OFFSET_M,
    MIN_RADIAL_OFFSET_M,
    audit_glb_shoulder_armpit,
    audit_normal_map_detail,
    audit_shoulder_armpit_deformation,
    build_delete_json,
    build_standard_pose_transforms,
    clamp_and_normalize_skin_weights,
    compute_delete_regions_from_coverage,
    count_overlapping_uv_triangles,
    extract_scalp_cap,
    fit_garment_offline_numpy,
    read_cage_bin,
    resolve_penetrations_bvh,
    transfer_skin_weights_nearest_face,
    verify_scalp_cap,
    write_scalp_cap_glb,
)
from avatar_rig_kit._gltf import ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER, Document
from avatar_rig_kit._tooling import read_glb
from avatar_rig_kit.armpit_qa import main as armpit_qa_main
from avatar_rig_kit.pis_weights import Skeleton, pack_weights, skin_vertices
from PIL import Image


def _cylinder_mesh(
    *,
    radius_x: float,
    radius_z: float,
    y_min: float,
    y_max: float,
    n_rings: int = 12,
    n_seg: int = 24,
    center_x: float = 0.0,
    center_z: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build an open vertical elliptical cylinder with outward-pointing CCW winding."""
    ys = np.linspace(y_min, y_max, n_rings)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    verts = []
    for y in ys:
        for th in thetas:
            verts.append([center_x + radius_x * np.cos(th), y, center_z + radius_z * np.sin(th)])
    v = np.asarray(verts, dtype=np.float64)
    tris = []
    for r in range(n_rings - 1):
        for s in range(n_seg):
            s_next = (s + 1) % n_seg
            a = r * n_seg + s
            b = r * n_seg + s_next
            c = (r + 1) * n_seg + s
            d = (r + 1) * n_seg + s_next
            # Outward normal: (v1 - v0) x (v2 - v0) points radially outward (+cos, 0, +sin).
            tris.append([a, c, b])
            tris.append([b, c, d])
    return v, np.asarray(tris, dtype=np.uint32)


def _horizontal_arm_mesh(
    *,
    x_start: float,
    x_end: float,
    y_center: float,
    radius: float,
    n_rings: int = 8,
    n_seg: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a horizontal cylindrical arm segment with outward-pointing CCW winding."""
    sign = 1.0 if x_end > x_start else -1.0
    xs = np.linspace(x_start, x_end, n_rings)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    verts = []
    for x in xs:
        for th in thetas:
            verts.append([x, y_center + radius * np.cos(th), radius * np.sin(th)])
    v = np.asarray(verts, dtype=np.float64)
    tris = []
    for r in range(n_rings - 1):
        for s in range(n_seg):
            s_next = (s + 1) % n_seg
            a = r * n_seg + s
            b = r * n_seg + s_next
            c = (r + 1) * n_seg + s
            d = (r + 1) * n_seg + s_next
            if sign > 0:
                tris.append([a, b, c])
                tris.append([b, d, c])
            else:
                tris.append([a, c, b])
                tris.append([b, c, d])
    return v, np.asarray(tris, dtype=np.uint32)


def _torso_and_arms_rig():
    """Construct a clean synthetic torso + bilateral upper arms + VRM-Core skeleton."""
    torso_v, torso_f = _cylinder_mesh(
        radius_x=0.115, radius_z=0.095, y_min=1.00, y_max=1.42, n_rings=10, n_seg=24
    )
    la_v, la_f = _horizontal_arm_mesh(x_start=0.23, x_end=0.52, y_center=1.40, radius=0.04)
    ra_v, ra_f = _horizontal_arm_mesh(x_start=-0.23, x_end=-0.52, y_center=1.40, radius=0.04)

    n_t = len(torso_v)
    n_la = len(la_v)
    verts = np.vstack([torso_v, la_v, ra_v])
    tris = np.vstack([torso_f, la_f + n_t, ra_f + n_t + n_la])

    names = (
        "hips",
        "spine",
        "chest",
        "upperChest",
        "leftShoulder",
        "leftUpperArm",
        "rightShoulder",
        "rightUpperArm",
    )
    parents = np.array([-1, 0, 1, 2, 3, 4, 3, 6], dtype=np.intp)
    positions = [
        (0.0, 0.96, 0.0),
        (0.0, 1.10, 0.0),
        (0.0, 1.24, 0.0),
        (0.0, 1.36, 0.0),
        (0.11, 1.40, 0.0),
        (0.21, 1.40, 0.0),
        (-0.11, 1.40, 0.0),
        (-0.21, 1.40, 0.0),
    ]
    rest = np.broadcast_to(np.eye(4), (len(names), 4, 4)).copy()
    for i, pos in enumerate(positions):
        rest[i, :3, 3] = pos
    skeleton = Skeleton(names, parents, rest)

    weights = np.zeros((len(verts), len(names)), dtype=np.float64)
    weights[:n_t, 3] = 1.0  # upperChest
    weights[n_t : n_t + n_la, 5] = 1.0  # leftUpperArm
    weights[n_t + n_la :, 7] = 1.0  # rightUpperArm
    joint_positions = {name: positions[i] for i, name in enumerate(names)}
    return verts, tris, skeleton, weights, joint_positions


def _uv_sphere_head(
    center: tuple[float, float, float] = (0.0, 1.64, 0.0),
    rx: float = 0.085,
    ry: float = 0.11,
    rz: float = 0.098,
    n_lat: int = 24,
    n_lon: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed outward-wound ellipsoidal Head mesh without polar degeneracy."""
    cx, cy, cz = center
    verts = [[cx, cy + ry, cz]]
    for i in range(1, n_lat):
        phi = np.pi * i / n_lat
        y = cy + ry * np.cos(phi)
        r_ring = np.sin(phi)
        for j in range(n_lon):
            th = 2.0 * np.pi * j / n_lon
            verts.append([cx + rx * r_ring * np.cos(th), y, cz + rz * r_ring * np.sin(th)])
    verts.append([cx, cy - ry, cz])
    v = np.asarray(verts, dtype=np.float64)

    tris = []
    # North cap (outward +Y)
    for j in range(n_lon):
        j_next = (j + 1) % n_lon
        tris.append([0, 1 + j_next, 1 + j])
    # Middle quads
    for i in range(n_lat - 2):
        row0 = 1 + i * n_lon
        row1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            j_next = (j + 1) % n_lon
            a, b = row0 + j, row0 + j_next
            c, d = row1 + j, row1 + j_next
            tris.append([a, b, c])
            tris.append([b, d, c])
    # South cap
    south = len(v) - 1
    last_row = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        j_next = (j + 1) % n_lon
        tris.append([south, last_row + j, last_row + j_next])
    return v, np.asarray(tris, dtype=np.uint32)


def _write_skinned_test_glb(path, verts, tris, skeleton: Skeleton, weights: np.ndarray) -> None:
    doc = Document()
    joints_u8, weights_f32 = pack_weights(weights)
    pos_acc = doc.add(verts.astype(np.float32), "VEC3", 5126, target=ARRAY_BUFFER, bounds=True)
    jnt_acc = doc.add(joints_u8, "VEC4", 5121, target=ARRAY_BUFFER)
    wgt_acc = doc.add(weights_f32, "VEC4", 5126, target=ARRAY_BUFFER)
    idx_acc = doc.add(tris.ravel().astype(np.uint16), "SCALAR", 5123, target=ELEMENT_ARRAY_BUFFER)
    ibm = np.linalg.inv(skeleton.rest).astype(np.float32)
    ibm_acc = doc.add(ibm, "MAT4", 5126)

    nodes = []
    for i, name in enumerate(skeleton.names):
        p = int(skeleton.parents[i])
        rel = skeleton.rest[i, :3, 3] if p < 0 else (skeleton.rest[i, :3, 3] - skeleton.rest[p, :3, 3])
        node = {"name": name, "translation": rel.tolist(), "children": []}
        nodes.append(node)
    for i, p in enumerate(skeleton.parents.tolist()):
        if p >= 0:
            nodes[p]["children"].append(i)
    for node in nodes:
        if not node["children"]:
            del node["children"]

    body_node_idx = len(nodes)
    nodes.append({"name": "Body", "mesh": 0, "skin": 0})
    doc.data["nodes"] = nodes
    doc.data["meshes"] = [
        {
            "name": "Body",
            "primitives": [
                {
                    "attributes": {"POSITION": pos_acc, "JOINTS_0": jnt_acc, "WEIGHTS_0": wgt_acc},
                    "indices": idx_acc,
                    "mode": 4,
                }
            ],
        }
    ]
    doc.data["skins"] = [{"joints": list(range(len(skeleton.names))), "inverseBindMatrices": ibm_acc}]
    doc.data["scenes"] = [{"nodes": [0, body_node_idx]}]
    doc.write(path)


# ---------------------------------------------------------------------------
# 1. armpit_qa tests
# ---------------------------------------------------------------------------


def test_armpit_qa_passes_clean_torso_and_arm_poses():
    verts, tris, skeleton, weights, joint_positions = _torso_and_arms_rig()
    poses = build_standard_pose_transforms(skeleton)
    for pose_name, mats in poses.items():
        posed = skin_vertices(verts, weights, mats)
        report = audit_shoulder_armpit_deformation(
            verts,
            posed,
            tris,
            joint_positions=joint_positions,
            skin_weights=weights,
            bone_transforms=mats,
            bone_names=skeleton.names,
            pose_name=pose_name,
        )
        assert report["ok"], f"{pose_name} failed unexpectedly: {report['failures']}"
        assert report["inverted_triangle_count"] == 0
        assert report["min_normal_dot"] > 0.9
        assert report["crater_vertex_count"] == 0
        assert report["arm_torso_intersection_count"] == 0
        assert report["zone_self_intersection_count"] == 0


def test_armpit_qa_catches_inverted_triangles_direct_and_lbs():
    # Planar patch with one flipped triangle (nDot = -1.0).
    rest = np.array(
        [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.05, 0.05, 0.0]],
        dtype=np.float64,
    )
    tris = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.uint32)
    posed = rest.copy()
    # Push vertex 0 past the diagonal (1-2) to invert triangle 0.
    posed[0] = [0.06, 0.06, 0.0]
    report = audit_shoulder_armpit_deformation(rest, posed, tris, pose_name="direct_flip")
    assert not report["ok"]
    assert report["inverted_triangle_count"] >= 1
    assert report["min_normal_dot"] < 0.0

    # 3D torso + LBS: invert a face by crossing vertices in posed array.
    verts, f, skeleton, weights, joint_positions = _torso_and_arms_rig()
    mats = build_standard_pose_transforms(skeleton, ("lowered_arm_idle",))["lowered_arm_idle"]
    posed_rig = skin_vertices(verts, weights, mats)
    # Swap two vertices of an upper-chest triangle (inside the chest/axilla band) to flip its normal.
    a, b, _ = f[300].tolist()
    posed_rig[a], posed_rig[b] = posed_rig[b].copy(), posed_rig[a].copy()
    rep_lbs = audit_shoulder_armpit_deformation(
        verts,
        posed_rig,
        f,
        joint_positions=joint_positions,
        skin_weights=weights,
        bone_transforms=mats,
        bone_names=skeleton.names,
        pose_name="lbs_flip",
    )
    assert not rep_lbs["ok"]
    assert rep_lbs["inverted_triangle_count"] >= 1
    assert rep_lbs["min_normal_dot"] < 0.0


def test_armpit_qa_catches_ribcage_concavity_crater_and_allows_mild_crease():
    torso_v, torso_f = _cylinder_mesh(
        radius_x=0.14, radius_z=0.10, y_min=1.00, y_max=1.48, n_rings=12, n_seg=24
    )
    # Natural mild 4 mm axillary crease passes cleanly.
    mild = torso_v.copy()
    axilla = (torso_v[:, 0] > 0.11) & (torso_v[:, 1] > 1.28) & (torso_v[:, 1] < 1.38)
    mild[axilla, 0] -= 0.004
    rep_ok = audit_shoulder_armpit_deformation(torso_v, mild, torso_f, pose_name="mild_crease")
    assert rep_ok["ok"], rep_ok["failures"]
    assert rep_ok["crater_vertex_count"] == 0

    # Deep 25 mm concave ribcage crater (simulating Wave 1 armpit collapse) fails.
    crater = torso_v.copy()
    crater[axilla, 0] -= 0.025
    rep_fail = audit_shoulder_armpit_deformation(torso_v, crater, torso_f, pose_name="wave1_crater")
    assert not rep_fail["ok"]
    assert rep_fail["crater_vertex_count"] >= 1
    assert rep_fail["max_crater_depth_m"] > 0.020
    assert rep_fail["max_concavity_spike_m"] > 0.0

    # Crossing torso midline also fails explicitly.
    crossed = torso_v.copy()
    crossed[axilla, 0] = -0.03
    rep_cross = audit_shoulder_armpit_deformation(torso_v, crossed, torso_f, pose_name="midline_cross")
    assert not rep_cross["ok"]
    assert rep_cross["ribcage_crossing_count"] >= 1


def test_armpit_qa_catches_upper_arm_vs_ribcage_self_intersection():
    verts, tris, skeleton, weights, joint_positions = _torso_and_arms_rig()
    mats = build_standard_pose_transforms(skeleton, ("lowered_arm_idle",))["lowered_arm_idle"]
    posed = skin_vertices(verts, weights, mats)
    # Push lowered left arm inward so it pierces through the lateral ribcage.
    la_verts = weights[:, 5] > 0.5
    posed[la_verts, 0] -= 0.14
    report = audit_shoulder_armpit_deformation(
        verts,
        posed,
        tris,
        joint_positions=joint_positions,
        skin_weights=weights,
        bone_transforms=mats,
        bone_names=skeleton.names,
        pose_name="arm_through_ribcage",
    )
    assert not report["ok"]
    assert report["arm_torso_intersection_count"] > 0


def test_audit_normal_map_detail_catches_flat_and_passes_sculpted():
    # Solid flat normal map (128, 128, 255) -> std = 0 -> FAIL.
    flat = np.full((64, 64, 3), [128, 128, 255], dtype=np.uint8)
    rep_flat = audit_normal_map_detail(flat, min_std_u8=6.0)
    assert not rep_flat["ok"]
    assert rep_flat["std_u8"] == pytest.approx(0.0)

    # Wave 1 style near-flat normal map (~0.95/255 std) -> FAIL.
    rng = np.random.default_rng(7)
    near_flat = np.full((64, 64, 3), [128, 128, 255], dtype=np.float64)
    near_flat[..., 0] += rng.normal(0.0, 0.95, size=(64, 64))
    near_flat[..., 1] += rng.normal(0.0, 0.95, size=(64, 64))
    rep_near = audit_normal_map_detail(np.clip(np.rint(near_flat), 0, 255).astype(np.uint8))
    assert not rep_near["ok"]
    assert rep_near["std_u8"] < 2.0

    # Inverted Z normal map (mean B < 128) -> FAIL even with high RG std.
    inv_z = np.full((64, 64, 3), [128, 128, 20], dtype=np.float64)
    inv_z[..., 0] += rng.normal(0.0, 18.0, size=(64, 64))
    inv_z[..., 1] += rng.normal(0.0, 18.0, size=(64, 64))
    assert not audit_normal_map_detail(np.clip(np.rint(inv_z), 0, 255).astype(np.uint8))["ok"]

    # Sculpted facial tangent-space normal map (PNG bytes & float array) -> PASS.
    yy, xx = np.mgrid[0:64, 0:64] / 64.0
    nx = 0.22 * np.sin(4.0 * np.pi * xx) * np.cos(2.0 * np.pi * yy)
    ny = 0.22 * np.cos(3.0 * np.pi * yy)
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
    sculpted_f = np.stack((0.5 * nx + 0.5, 0.5 * ny + 0.5, 0.5 * nz + 0.5), axis=-1)
    rep_float = audit_normal_map_detail(sculpted_f, min_std_u8=6.0)
    assert rep_float["ok"]
    assert rep_float["std_u8"] > 12.0

    buf = io.BytesIO()
    Image.fromarray(np.rint(sculpted_f * 255).astype(np.uint8)).save(buf, format="PNG")
    rep_png = audit_normal_map_detail(buf.getvalue(), min_std_u8=6.0)
    assert rep_png["ok"]
    assert rep_png["std_u8"] > 12.0


def test_armpit_qa_glb_npz_and_cli_exit_codes(tmp_path):
    verts, tris, skeleton, weights, _ = _torso_and_arms_rig()
    glb_path = tmp_path / "clean_avatar.glb"
    _write_skinned_test_glb(glb_path, verts, tris, skeleton, weights)

    # Create a 5-frame NPZ clip with natural lowered arms + subtle swing.
    t = 5
    rot = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (t, len(skeleton.names), 1))
    for frame in range(t):
        angle_rad = np.deg2rad(-72.0 + 4.0 * np.sin(frame))
        rot[frame, 5] = [0.0, 0.0, np.sin(angle_rad / 2), np.cos(angle_rad / 2)]
        rot[frame, 7] = [0.0, 0.0, np.sin(-angle_rad / 2), np.cos(-angle_rad / 2)]
    clip_path = tmp_path / "idle.npz"
    np.savez(
        clip_path,
        rot_xyzw=rot,
        bone_names=np.asarray(skeleton.names),
        clip_name="idle",
    )

    report = audit_glb_shoulder_armpit(glb_path, clip_paths=[clip_path])
    assert report["ok"], report["failures"]
    assert report["poses_tested"] == 4 + t
    assert report["elapsed_s"] < 2.0

    out_json = tmp_path / "report.json"
    rc = armpit_qa_main(["--glb", str(glb_path), "--clips", str(clip_path), "--json-out", str(out_json)])
    assert rc == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))["ok"] is True

    # Corrupt skin weights: over-weight lateral chest vertices to leftUpperArm (Wave 1 bug).
    bad_weights = weights.copy()
    lateral_chest = (verts[:, 0] > 0.09) & (verts[:, 1] > 1.24) & (verts[:, 1] < 1.38) & (weights[:, 3] > 0.5)
    bad_weights[lateral_chest] = 0.0
    bad_weights[lateral_chest, 5] = 0.85
    bad_weights[lateral_chest, 3] = 0.15
    bad_glb = tmp_path / "bad_armpit.glb"
    _write_skinned_test_glb(bad_glb, verts, tris, skeleton, bad_weights)
    rc_bad = armpit_qa_main(["--glb", str(bad_glb)])
    assert rc_bad == 1


# ---------------------------------------------------------------------------
# 2. scalp_cap_baker tests
# ---------------------------------------------------------------------------


def test_scalp_cap_baker_extracts_snug_cap_with_clean_uv_and_growth(tmp_path):
    head_v, head_f = _uv_sphere_head()
    baked = extract_scalp_cap(
        head_v,
        head_f,
        radial_offset_m=DEFAULT_RADIAL_OFFSET_M,
        hairline_offset_m=MIN_RADIAL_OFFSET_M,
        smooth_iterations=1,
        shrinkwrap=True,
    )
    assert len(baked.vertices) > 50 and len(baked.triangles) > 80
    assert baked.radial_offset_m.min() >= MIN_RADIAL_OFFSET_M - 1e-6
    assert baked.radial_offset_m.max() <= MAX_RADIAL_OFFSET_M + 1e-6
    assert baked.hair_growth.min() == pytest.approx(0.0, abs=1e-6)
    assert baked.hair_growth.max() == pytest.approx(1.0, abs=1e-6)
    assert baked.uv.min() >= 0.0 and baked.uv.max() <= 1.0

    overlaps, flipped = count_overlapping_uv_triangles(baked.uv, baked.triangles)
    assert (overlaps, flipped) == (0, 0)

    qa = verify_scalp_cap(
        baked.vertices,
        baked.triangles,
        head_v,
        head_f,
        max_gap_m=DEFAULT_MAX_GAP_M,
        uv=baked.uv,
        hair_growth=baked.hair_growth,
        radial_offset_m=baked.radial_offset_m,
    )
    assert qa["ok"], qa["failures"]
    assert qa["floating_vertex_count"] == 0
    assert qa["penetrating_vertex_count"] == 0
    assert qa["penetrating_centroid_count"] == 0
    assert qa["bvh_intersections"] == 0
    assert qa["max_gap_m"] <= DEFAULT_MAX_GAP_M
    assert qa["min_signed_gap_m"] > 0.0

    glb_path = tmp_path / "scalp_cap.glb"
    write_scalp_cap_glb(glb_path, baked)
    doc = read_glb(glb_path)
    attrs = doc.data["meshes"][0]["primitives"][0]["attributes"]
    assert {"POSITION", "NORMAL", "TEXCOORD_0", "_HAIR_GROWTH", "_RADIAL_OFFSET_M"} <= set(attrs)


def test_scalp_cap_baker_rejects_hovering_helmet_and_penetration():
    head_v, head_f = _uv_sphere_head()
    # Reject hovering 15 mm offset at bake time.
    with pytest.raises(ValueError, match="radial_offset_m"):
        extract_scalp_cap(head_v, head_f, radial_offset_m=0.015)

    baked = extract_scalp_cap(head_v, head_f)
    # Floating helmet (+12 mm outward) fails verify_scalp_cap.
    floating = baked.vertices + baked.normals * 0.012
    qa_float = verify_scalp_cap(floating, baked.triangles, head_v, head_f, max_gap_m=0.0025)
    assert not qa_float["ok"]
    assert qa_float["floating_vertex_count"] > 0

    # Skull penetration (-3 mm inward) fails verify_scalp_cap.
    penetrating = baked.vertices - baked.normals * 0.003
    qa_pen = verify_scalp_cap(penetrating, baked.triangles, head_v, head_f, max_gap_m=0.0025)
    assert not qa_pen["ok"]
    assert qa_pen["penetrating_vertex_count"] > 0

    # Flipped UV triangle fails verify_scalp_cap.
    bad_uv = baked.uv.copy()
    bad_uv[:, 0] = 1.0 - bad_uv[:, 0]
    qa_uv = verify_scalp_cap(baked.vertices, baked.triangles, head_v, head_f, uv=bad_uv)
    assert not qa_uv["ok"]
    assert qa_uv["uv_flipped_count"] > 0


# ---------------------------------------------------------------------------
# 3. garment_fitter tests
# ---------------------------------------------------------------------------


def test_clamp_and_normalize_skin_weights_merges_duplicates_and_caps_at_4():
    # 6 raw influences including duplicate joint 2 (0.15 + 0.25 = 0.40).
    joints = np.array([[2, 5, 2, 1, 7, 9], [3, 3, 0, 0, 0, 0]], dtype=np.int32)
    weights = np.array([[0.15, 0.30, 0.25, 0.12, 0.08, 0.02], [0.40, 0.60, 0.0, 0.0, 0.0, 0.0]])
    j_out, w_out = clamp_and_normalize_skin_weights(joints, weights, max_influences=4)
    assert j_out.shape == (2, 4) and w_out.shape == (2, 4)
    assert np.all(np.count_nonzero(w_out, axis=1) <= 4)
    np.testing.assert_allclose(w_out.sum(axis=1), [1.0, 1.0], atol=1e-6)
    # Vertex 0 keeps top 4 merged joints: 2 (0.40), 5 (0.30), 1 (0.12), 7 (0.08); drops 9 (0.02).
    assert j_out[0].tolist() == [2, 5, 1, 7]
    np.testing.assert_allclose(w_out[0], np.array([0.40, 0.30, 0.12, 0.08]) / 0.90, atol=1e-6)
    # Vertex 1 merges duplicate joint 3 to weight 1.0 and pads remaining slots with 0.
    assert j_out[1].tolist() == [3, 0, 0, 0]
    np.testing.assert_allclose(w_out[1], [1.0, 0.0, 0.0, 0.0], atol=1e-6)

    # Dense matrix mode (joints=None).
    dense = np.array([[0.05, 0.10, 0.20, 0.25, 0.30, 0.10]], dtype=np.float64)
    dj, dw = clamp_and_normalize_skin_weights(None, dense, max_influences=4)
    assert dj[0].tolist() == [4, 3, 2, 1]
    np.testing.assert_allclose(dw.sum(axis=1), [1.0], atol=1e-6)

    # Negative / zero-weight rejection.
    with pytest.raises(ValueError, match="negative"):
        clamp_and_normalize_skin_weights(None, np.array([[-0.5, 1.5]]))
    with pytest.raises(ValueError, match="zero total"):
        clamp_and_normalize_skin_weights(None, np.zeros((1, 4)))
    fj, fw = clamp_and_normalize_skin_weights(None, np.zeros((1, 4)), fallback_joint=3)
    assert fj[0].tolist() == [3, 0, 0, 0] and fw[0, 0] == pytest.approx(1.0)


def test_delete_regions_from_coverage_and_build_delete_json():
    body_v, body_f = _cylinder_mesh(radius_x=0.14, radius_z=0.10, y_min=1.0, y_max=1.4, n_rings=5, n_seg=12)
    # Assign lower half to region 4 (torso lower) and upper half to region 5 (torso upper).
    region_ids = np.where(body_v[:, 1] < 1.2, 4, 5).astype(np.uint16)
    tri_reg = region_ids[body_f[:, 0]]
    covered = np.flatnonzero(tri_reg == 5)
    info = compute_delete_regions_from_coverage(
        region_ids,
        body_f,
        covered,
        min_region_coverage=0.85,
        explicit_regions=[7],
    )
    assert info["hidden_regions"] == [5, 7]
    assert info["hide_region_mask"] == ((1 << 5) | (1 << 7))

    delete_group = {
        "source_vertices": len(body_v),
        "source_triangles": len(body_f),
        "triangle_indices": covered.tolist(),
        "vertex_indices": [0, 1],
    }
    payload = build_delete_json(
        delete_group,
        asset="protagonist-feminine",
        tier="desktop",
        hide_region_mask=info["hide_region_mask"],
        hidden_regions=info["hidden_regions"],
    )
    assert payload["asset"] == "protagonist-feminine"
    assert payload["hideRegionMask"] == ((1 << 5) | (1 << 7))
    assert payload["triangles_after_bake"] == len(body_f) - len(covered)

    with pytest.raises(ValueError, match="Region ID"):
        compute_delete_regions_from_coverage(region_ids, body_f, covered, explicit_regions=[32])


@pytest.mark.parametrize("asset_id", ["protagonist-masculine", "protagonist-feminine"])
def test_fit_garment_offline_numpy_resolves_penetration_and_passes_bvh_qa(tmp_path, asset_id):
    # Target anatomical torso cylinder with _REGION_ID and 3 torso bones.
    rx = 0.145 if asset_id == "protagonist-masculine" else 0.125
    body_v, body_f = _cylinder_mesh(
        radius_x=rx, radius_z=0.095, y_min=1.00, y_max=1.44, n_rings=10, n_seg=24
    )
    region_ids = np.where(body_v[:, 1] < 1.15, 2, np.where(body_v[:, 1] < 1.32, 3, 4)).astype(np.uint16)

    # Smooth torso weights across 3 bones (spine=1, chest=2, upperChest=3).
    t = np.clip((body_v[:, 1] - 1.00) / 0.44, 0.0, 1.0)
    dense_body_w = np.column_stack(
        (
            np.zeros(len(body_v)),
            np.clip(1.0 - 2.0 * t, 0.0, 1.0),
            1.0 - np.abs(2.0 * t - 1.0),
            np.clip(2.0 * t - 1.0, 0.0, 1.0),
        )
    )
    body_j, body_w = clamp_and_normalize_skin_weights(None, dense_body_w, max_influences=4)

    # Sleeveless torso tunic covering middle band (region 3) with deliberate -3 mm inward poke.
    garm_v, garm_f = _cylinder_mesh(
        radius_x=rx + 0.005, radius_z=0.100, y_min=1.10, y_max=1.36, n_rings=8, n_seg=24
    )
    poke = (garm_v[:, 2] > 0.07) & (garm_v[:, 1] > 1.18) & (garm_v[:, 1] < 1.28)
    garm_v[poke, 2] -= 0.008  # Penetrates ~3 mm inside the body surface!

    # Direct resolve_penetrations_bvh test.
    pushed, pen = resolve_penetrations_bvh(
        garm_v, garm_f, body_v, body_f, min_clearance_m=DEFAULT_MIN_CLEARANCE_M, backend="numpy"
    )
    assert pen["min_clearance_before_m"] < 0.0
    assert pen["min_clearance_after_m"] >= DEFAULT_MIN_CLEARANCE_M - 1e-4
    assert pen["remaining_intersections"] == 0

    # Transfer weights directly.
    gj, gw = transfer_skin_weights_nearest_face(
        pushed, body_v, body_f, body_j, body_w, max_influences=4, smooth_iterations=1, garment_tris=garm_f
    )
    assert gj.shape == (len(garm_v), 4)
    np.testing.assert_allclose(gw.sum(axis=1), 1.0, atol=1e-6)

    # Simple rigid torso twist pose callback verifying pose BVH QA passes with 0 poke-through.
    def twist_pose(pg, pb):
        theta = np.deg2rad(15.0)
        c, s = np.cos(theta), np.sin(theta)
        rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        return pg @ rot.T, pb @ rot.T

    out_dir = tmp_path / asset_id
    res = fit_garment_offline_numpy(
        garm_v,
        garm_f,
        body_v,
        body_f,
        out_dir=out_dir,
        garment_name="explorer_tshirt",
        asset_id=asset_id,
        tier="desktop",
        body_joints=body_j,
        body_weights=body_w,
        body_region_ids=region_ids,
        min_clearance_m=DEFAULT_MIN_CLEARANCE_M,
        delete_margin_m=0.012,
        check_corners=True,
        poses={"torso_twist": twist_pose},
        backend="numpy",
    )
    assert res["ok"], res["bvh_qa"]
    assert res["bvh_qa"]["max_intersections"] == 0
    assert res["bvh_qa"]["corners_tested"] == 8
    assert res["bvh_qa"]["samples"] == 18  # (bind + 8 corners) * (rest + torso_twist)
    assert res["joints"] is not None and res["weights"] is not None
    assert np.all(np.count_nonzero(res["weights"], axis=1) <= 4)
    np.testing.assert_allclose(res["weights"].sum(axis=1), 1.0, atol=1e-6)

    # Verify emitted .cage.bin and .delete.json files.
    cage_path = out_dir / "explorer_tshirt_desktop.cage.bin"
    delete_path = out_dir / "explorer_tshirt_desktop.delete.json"
    assert cage_path.is_file() and delete_path.is_file()
    restored_cage = read_cage_bin(cage_path)
    assert len(restored_cage) == len(garm_v)

    del_doc = json.loads(delete_path.read_text(encoding="utf-8"))
    assert del_doc["asset"] == asset_id
    assert del_doc["tier"] == "desktop"
    assert del_doc["triangles_pruned"] > 0
    # Region 3 (y in [1.15, 1.32]) is fully covered by the tunic (y in [1.10, 1.36]).
    assert 3 in del_doc["hiddenRegions"]
    assert (del_doc["hideRegionMask"] & (1 << 3)) != 0
