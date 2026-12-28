"""Wire, geometry, encoder and headless Blender checks for wearable production."""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pytest
from avatar_rig_kit import (
    CAGE_DTYPE,
    CAGE_RECORD_BYTES,
    SCULPT_CORNERS,
    CageData,
    CageProjector,
    bake_cage,
    check_bvh_intersections,
    check_wearable_fit,
    compute_delete_group,
    encode_linear_uastc_tint_mask,
    read_cage_bin,
    reproject_garment,
    resolve_asset_file,
    verify_linear_uastc_tint_mask,
    verify_vrm_core_glb,
    write_cage_bin,
)
from avatar_rig_kit._tooling import find_blender
from avatar_rig_kit.normalize_humanoid_rig import normalize_document
from PIL import Image
from test_normalize_and_p0d import source_rig

ROOT = Path(__file__).resolve().parents[3]
BODY = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], dtype=np.float32)
TRI = np.array([[0, 1, 2]], dtype=np.uint32)


def test_cage_packed_roundtrip_and_rotated_signed_offsets(tmp_path):
    # Skip a zero-area face but preserve its place in the unpruned index space.
    tris = np.array([[0, 0, 1], [0, 1, 2]], dtype=np.uint32)
    g = np.array([[0.5, 0.5, 0.008], [0.5, 1, -0.004], [0.5, 0.5, 0.008]], dtype=np.float32)
    cage = bake_cage(g, BODY, tris)
    path = tmp_path / "jacket.cage.bin"
    write_cage_bin(path, cage)
    assert CAGE_DTYPE.itemsize == CAGE_RECORD_BYTES == struct.calcsize("<Iffff") == 20
    forward = struct.pack("<Iffff", 1, 0.5, 0.25, 0.25, 0.008)
    behind = struct.pack("<Iffff", 1, 0.25, 0.25, 0.5, -0.004)
    assert path.read_bytes() == forward + behind + forward
    restored = read_cage_bin(path)
    assert len(restored) == len(g)
    assert restored.tri_idx.dtype == np.uint32
    assert restored.bary.dtype == restored.normal_offset.dtype == np.float32
    for name in CAGE_DTYPE.names:
        np.testing.assert_array_equal(getattr(cage, name), getattr(restored, name))
    moved = BODY[:, [2, 0, 1]] + [2, 3, 4]
    projected = reproject_garment(restored, moved, tris)
    assert projected.dtype == np.float32
    np.testing.assert_allclose(projected, g[:, [2, 0, 1]] + [2, 3, 4], atol=2e-7)


def test_closest_features_and_cached_bind_residual():
    g = np.array([[2, 1, 0.01], [-1, -1, 0.1], [1.9, -0.25, -0.003]])
    cage = bake_cage(g, BODY, TRI)
    np.testing.assert_allclose(cage.bary, [[0, 0.75, 0.25], [1, 0, 0], [0.05, 0.95, 0]])
    np.testing.assert_allclose(cage.normal_offset, g[:, 2])
    raw = reproject_garment(cage, BODY, TRI)
    np.testing.assert_allclose(raw[:, :2], [[1.5, 0.5], [0, 0], [1.9, 0]])
    fit = CageProjector(cage, BODY, TRI, g)
    np.testing.assert_allclose(fit.project(BODY), g, atol=1e-7)
    scale = np.array([1.1, 0.9, 1.1], np.float32)
    np.testing.assert_allclose(fit.project(BODY * scale, scale=scale), g * scale, atol=2e-7)
    np.testing.assert_array_equal(reproject_garment(cage, BODY * 0, TRI), np.zeros_like(g))


def test_bake_finds_surface_despite_distant_centroid():
    # All distractors have closer centroids. Their surfaces are farther away.
    cloud = np.repeat((BODY * 0.01 + [0, 0, 0.05])[None], 96, axis=0)
    body = np.concatenate((cloud.reshape(-1, 3), BODY * 50))
    tris = np.arange(len(body)).reshape(-1, 3)
    cage = bake_cage([[0.01, 0.01, 0.004]], body, tris)
    assert cage.tri_idx.tolist() == [96]
    np.testing.assert_allclose(cage.normal_offset, [0.004])


@pytest.mark.parametrize(
    "data",
    [
        b"",
        bytes(19),
        bytes(21),
        struct.pack("<Iffff", 0, 0.3, 0.3, 0.3, 0),
        struct.pack("<Iffff", 0, -0.1, 0.6, 0.5, 0),
        struct.pack("<Iffff", 0, 1, 0, 0, float("nan")),
    ],
)
def test_read_rejects_invalid_cages(tmp_path, data):
    path = tmp_path / "invalid.cage.bin"
    path.write_bytes(data)
    with pytest.raises(ValueError):
        read_cage_bin(path)


def test_bad_mesh_and_index_inputs():
    with pytest.raises(ValueError, match="backend"):
        bake_cage(BODY, BODY, TRI, backend="unknown")
    with pytest.raises(ValueError, match="degenerate"):
        bake_cage(BODY, BODY, [[0, 0, 2]])
    with pytest.raises(ValueError, match="out-of-range"):
        bake_cage(BODY, BODY, [[-1, 0, 1]])
    with pytest.raises(ValueError, match="nonfinite"):
        bake_cage([[np.inf, 0, 0]], BODY, TRI)
    with pytest.raises(ValueError, match="uint32"):
        CageData([-1], [[1, 0, 0]], [0])
    cage = CageData([1], [[1, 0, 0]], [0])
    with pytest.raises(ValueError, match="topology"):
        reproject_garment(cage, BODY, TRI)
    with pytest.raises(ValueError, match="garment vertex"):
        CageProjector(cage, BODY, TRI, BODY)


def test_numpy_6000_vertex_projection_below_2ms():
    # A nonuniform sculpt forces the projector to gather and renormalize
    # changing triangles. The timed call also allocates the output array.
    y, x = np.mgrid[0:101, 0:101]
    body = np.stack((x, y, 0 * x), axis=-1).reshape(-1, 3).astype(np.float32) / 100
    i = (y[:-1, :-1] * 101 + x[:-1, :-1]).ravel()
    faces = np.vstack((np.stack((i, i + 1, i + 101), axis=1), np.stack((i + 102, i + 101, i + 1), axis=1)))
    faces = faces.astype(np.uint32)
    chosen = np.random.default_rng(97).choice(len(faces), 6000, replace=False)
    g = body[faces[chosen]].mean(axis=1) + [0, 0, 0.008]
    cage = bake_cage(g, body, faces)
    np.testing.assert_array_equal(cage.tri_idx, chosen)
    moved = body.copy()
    moved[:, 2] = 0.04 * np.sin(4 * moved[:, 0]) * np.cos(6 * moved[:, 1])
    a, b, c = moved[faces[chosen]].astype(float).transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    expected = (a + b + c) / 3 + 0.008 * normal / np.linalg.norm(normal, axis=1, keepdims=True)
    for _ in range(64):
        reproject_garment(cage, moved, faces)
    timings = np.empty(501)
    for j in range(len(timings)):
        start = perf_counter_ns()
        actual = reproject_garment(cage, moved, faces)
        timings[j] = (perf_counter_ns() - start) / 1e6
    np.testing.assert_allclose(actual, expected, atol=2e-7)
    median, p95 = np.percentile(timings, [50, 95])
    print(f"6000 vertices, median {median:.3f} ms, p95 {p95:.3f} ms")
    assert median < 2 and p95 < 2


def test_delete_group_keeps_shared_vertices_and_rejects_backside():
    body = np.vstack((BODY, [2, 2, 0]))
    faces = [[0, 1, 2], [1, 3, 2]]
    garment = BODY + [0, 0, 0.006]
    group = compute_delete_group(garment, TRI[:, ::-1], body, faces)
    assert group["triangle_indices"] == [0]
    assert group["vertex_indices"] == [0]
    assert group["triangles_after_bake"] == 1 and group["vertices_after_bake"] == 3
    assert json.loads(json.dumps(group)) == group
    assert compute_delete_group(garment, TRI, body, faces, margin_m=0.005)["triangles_pruned"] == 0
    assert compute_delete_group(BODY - [0, 0, 0.001], TRI, body, faces)["triangles_pruned"] == 0
    with pytest.raises(ValueError, match="margin_m"):
        compute_delete_group(garment, TRI, body, faces, -0.01)


def test_delete_group_checks_whole_face_across_seams_and_holes():
    # Four panels leave a small hole away from corners, edge midpoints and centroid.
    def panel(left, bottom, right, top):
        return [[x, y, 0.003] for x, y in ((left, bottom), (right, bottom), (right, top), (left, top))]

    panels = [panel(0, 0, 0.2, 2), panel(0.3, 0, 2, 2), panel(0.2, 0, 0.3, 0.3), panel(0.2, 0.4, 0.3, 2)]
    for fill in (False, True):
        if fill:
            panels.append(panel(0.2, 0.3, 0.3, 0.4))
        faces = np.vstack([np.array([[0, 1, 2], [2, 3, 0]]) + 4 * i for i in range(len(panels))])
        result = compute_delete_group(np.vstack(panels), faces, BODY, TRI)
        assert result["triangle_indices"] == ([0] if fill else [])
        assert result["vertex_indices"] == ([0, 1, 2] if fill else [])


@pytest.mark.skipif(shutil.which("toktx") is None, reason="Local KTX-Software is required")
def test_real_linear_uastc_rgba_mask_and_dfd_rejection(tmp_path):
    # Four single-channel regions include RGB data under zero alpha.
    mask = np.eye(4, dtype=np.float32)[np.arange(32) // 8]
    mask = np.repeat(mask[None], 16, axis=0)
    path = tmp_path / "tint.ktx2"
    meta = encode_linear_uastc_tint_mask(mask, path)
    assert meta == verify_linear_uastc_tint_mask(path)
    assert meta["dimensions"] == [32, 16] and meta["levels"] == 6
    assert (meta["codec"], meta["transfer"], meta["channels"]) == ("UASTC", "linear", "RGBA")
    data = path.read_bytes()
    assert data[:12] == bytes.fromhex("ab4b5458203230bb0d0a1a0a")
    scheme, dfd, size = struct.unpack_from("<III", data, 44)
    assert scheme == 2 and size == 44
    assert tuple(data[dfd + 12 : dfd + 16]) == (166, 1, 1, 0)
    assert data[dfd + 31] == 3
    if shutil.which("ktx"):
        subprocess.run(["ktx", "validate", "--warnings-as-errors", path], check=True)
        png = tmp_path / "decoded.png"
        subprocess.run(["ktx", "extract", "--transcode", "rgba8", path, png], check=True)
        with Image.open(png) as image:
            rgba = np.asarray(image.convert("RGBA"))
            np.testing.assert_allclose(rgba[8, 4::8], np.eye(4) * 255, atol=3)
    # Reject ETC1S, other models, mismatched primaries, sRGB, premultiplication and RGB.
    for byte, value in [(12, 163), (12, 167), (12, 168), (13, 0), (14, 2), (15, 1), (31, 0), (31, 0x83)]:
        corrupt = bytearray(data)
        corrupt[dfd + byte] = value
        path.write_bytes(corrupt)
        with pytest.raises(ValueError):
            verify_linear_uastc_tint_mask(path)
    for bad in (data[:50], data[:-1], data[:48] + struct.pack("<I", 0xFFFFFFFF) + data[52:]):
        path.write_bytes(bad)
        with pytest.raises(ValueError):
            verify_linear_uastc_tint_mask(path)


@pytest.mark.skipif(not all(map(shutil.which, ("toktx", "ktx"))), reason="Requires local KTX-Software")
def test_opaque_fourth_weight_transcodes_at_every_mip(tmp_path):
    path = tmp_path / "solid.ktx2"
    mask = np.zeros((8, 16, 4), dtype=np.uint8)
    mask[..., 3] = 255
    info = encode_linear_uastc_tint_mask(mask, path)
    assert info["channel_id"] == 3
    subprocess.run(["ktx", "validate", "--warnings-as-errors", path], check=True)
    for level in range(info["levels"]):
        pixels = subprocess.run(
            ["ktx", "extract", "--transcode", "rgba8", "--raw", "--level", str(level), path, "-"],
            check=True,
            stdout=subprocess.PIPE,
        ).stdout
        count = max(1, 8 >> level) * max(1, 16 >> level)
        assert pixels == bytes([0, 0, 0, 255]) * count


def test_mask_rejects_invalid_data_without_replacing_existing_file(tmp_path):
    path = tmp_path / "mask.ktx2"
    path.write_bytes(b"previous")
    for pixels in (np.zeros((2, 2, 3)), np.full((2, 2, 4), np.nan), np.full((1, 2, 4), 256)):
        with pytest.raises(ValueError):
            encode_linear_uastc_tint_mask(pixels, path)
        assert path.read_bytes() == b"previous"


def _fit_meshes():
    body = np.array([[-2, -2, 1], [2, -2, 1], [0, 2, 1]], dtype=float)
    garment = np.array([[-0.3, -0.3, 1.2], [0.3, -0.3, 1.2], [0, 0.3, 1.2]])
    return garment, body


def test_numpy_corners_and_animation_poke_through():
    g, b = _fit_meshes()
    assert len(set(SCULPT_CORNERS)) == 8
    assert all(set(axis) == {0.9, 1.1} for axis in zip(*SCULPT_CORNERS, strict=True))
    fit = check_wearable_fit(g, TRI, b, TRI, poses={"lift": (g + 0.2, b + 0.2)}, backend="numpy")
    assert fit["ok"] and fit["max_intersections"] == 0 and fit["samples"] == 18
    assert fit["corners_tested"] == 8 and len(fit["intersections"]) == 9

    def elbow(garment, body):
        garment[0, 2] -= 0.4
        return garment, body

    bad = check_wearable_fit(g, TRI, b, TRI, poses={"elbow": elbow}, backend="numpy")
    assert not bad["ok"] and bad["max_intersections"] == 1
    assert all(counts == {"rest": 0, "elbow": 1} for counts in bad["intersections"].values())
    assert check_bvh_intersections(g, TRI, b, TRI, poses={"elbow": elbow}, check_corners=True) == 1
    assert g[0, 2] == 1.2  # Pose callbacks cannot mutate the source geometry.
    with pytest.raises(ValueError, match="topology"):
        check_wearable_fit(g, TRI, b, TRI, poses={"bad": (g[:2], b)}, backend="numpy")


def test_body_only_scale_can_fail_clean_bind_and_following_cage_passes():
    g, b = _fit_meshes()
    g[0, 2] = 1.05
    assert check_bvh_intersections(g, TRI, b, TRI, backend="numpy") == 0
    assert check_bvh_intersections(g, TRI, b, TRI, backend="numpy", check_corners=True) == 1
    fixed = check_wearable_fit(g, TRI, b, TRI, backend="numpy")
    for shape, result in fixed["intersections"].items():
        assert result["rest"] == int(shape.endswith("_110"))
    assert not fixed["ok"]
    fit = check_wearable_fit(g, TRI, b, TRI, cage=bake_cage(g, b, TRI), backend="numpy")
    assert fit["ok"] and fit["max_intersections"] == 0


def test_numpy_aabb_overlap_alone_is_not_a_hit():
    # All three ranges overlap the body box. The plane cut is outside x + y <= 2.
    skew = np.array([[1.2, 1.2, -0.1], [1.9, 1.9, 0.1], [1.8, 1.1, 0.1]])
    assert check_bvh_intersections(skew, TRI, BODY, TRI, backend="numpy") == 0
    assert check_bvh_intersections(BODY, TRI, BODY, TRI, backend="numpy") == 0
    skew[:, :2] -= 1
    assert check_bvh_intersections(skew, TRI, BODY, TRI, backend="numpy") == 1
    assert check_bvh_intersections(BODY, TRI, skew, TRI[:, ::-1], backend="numpy") == 1


def _run_blender(tmp_path, code):
    try:
        blender = find_blender()
    except FileNotFoundError:
        pytest.skip("Local Blender 5.3.1 is required")
    env = os.environ.copy()
    for key, folder in {
        "TMPDIR": "tmp",
        "TEMP": "tmp",
        "TMP": "tmp",
        "HOME": "home",
        "BLENDER_USER_RESOURCES": "blender",
        "BLENDER_USER_CONFIG": "blender/config",
        "BLENDER_USER_SCRIPTS": "blender/scripts",
        "BLENDER_USER_DATAFILES": "blender/datafiles",
        "BLENDER_USER_EXTENSIONS": "blender/extensions",
        "BLENDER_USER_CACHE": "cache/blender",
        "XDG_CACHE_HOME": "cache",
    }.items():
        path = tmp_path / folder
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # Run in the shipped Blender Python without a site installation of PIL or pytest.
    script = tmp_path / "check_blender.py"
    script.write_text(f"""
import sys
sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})
import bpy
assert bpy.app.version == (5, 3, 1)
{code}
print("WEARABLE_BVH_OK")
""")
    result = subprocess.run(
        [
            str(blender),
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "--python",
            str(script),
        ],
        env=env,
        check=False,
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0 and "WEARABLE_BVH_OK" in result.stdout, result.stdout


def test_blender_and_numpy_bvh_agree(tmp_path):
    g, b = _fit_meshes()
    poke = g.copy()
    poke[0, 2] -= 0.4
    code = f"""
from avatar_rig_kit import bake_cage, check_wearable_fit
g, b, poke, tri = {g.tolist()}, {b.tolist()}, {poke.tolist()}, {TRI.tolist()}
args = (g, tri, b, tri)
poses = {{"poke": (poke, b)}}
native = check_wearable_fit(*args, poses=poses)
numpy = check_wearable_fit(*args, poses=poses, backend="numpy")
assert native["backend"] == "blender" and native["samples"] == 18
assert native["intersections"] == numpy["intersections"]
assert all(counts == {{"rest": 0, "poke": 1}} for counts in native["intersections"].values())
assert bake_cage(g, b, [[0, 0, 1], *tri]).tri_idx.tolist() == [1, 1, 1]
"""
    _run_blender(tmp_path, code)


def test_native_bake_preserves_p0c_fit_bindings(tmp_path):
    # A different incident face can have the same nearest point but a
    # different normal. Existing sculpt deltas require the original bindings.
    legacy = ROOT / "scratch/verify/phase0/p0c_wearable_ab"

    def fixture(role, name):
        return str(resolve_asset_file("explorer-tech-jacket-v1", role, legacy_fallback=legacy / name))

    try:
        hero = fixture("protagonist_basis", "support/protagonist_basis.npz")
    except (FileNotFoundError, KeyError):
        pytest.skip("Sync the local jacket regression fixtures")
    hm08 = fixture("mpfb2_basis", "support/mpfb2_basis.npz")
    cases = []
    for key in ("w1", "w2"):
        cases.append(
            (
                hero,
                fixture(f"{key}_glb_basis", f"support/{key}_glb_basis.npz"),
                fixture(f"{key}_cage", f"{key}_jacket.cage.bin"),
            )
        )
        cases.append(
            (
                hm08,
                fixture(f"{key}_mpfb2_fit", f"support/{key}_mpfb2_fit.npz"),
                fixture(f"{key}_mpfb2_cage", f"support/{key}_mpfb2.cage.bin"),
            )
        )
    code = f"""
from pathlib import Path
import numpy as np
from avatar_rig_kit import bake_cage, write_cage_bin
for base, garment, path in {cases!r}:
    with np.load(base) as body, np.load(garment) as clothing:
        cage = bake_cage(clothing["p"], body["p"], body["f"], backend="blender")
    reference = Path(path)
    output = Path({str(tmp_path)!r}) / reference.name
    write_cage_bin(output, cage)
    assert output.read_bytes() == reference.read_bytes(), reference.name
"""
    _run_blender(tmp_path, code)


def test_body_hair_and_every_non_head_skinned_primitive_count(tmp_path):
    doc, _ = source_rig()
    normalize_document(doc)
    meshes, nodes = doc.data["meshes"], doc.data["nodes"]
    mesh = meshes[0]
    mesh["name"] = "Body_Hair"
    prim = mesh["primitives"][0]  # Four unindexed triangles.
    path = tmp_path / "avatar.glb"
    doc.write(path)
    report = verify_vrm_core_glb(path)
    assert report["ok"] and report["body_triangles"] == 4
    indexed = {**prim, "indices": doc.add([0, 1, 2, 1, 2, 3], "SCALAR", 5123)}
    for name in ("Body", "Body_Wearables", "Jacket", "Head"):
        doc.data["scenes"][0]["nodes"].append(len(nodes))
        nodes.append({"skin": 0, "mesh": len(meshes)})
        meshes.append({"name": name, "primitives": [indexed, prim]})
    doc.write(path)
    report = verify_vrm_core_glb(path)
    assert report["ok"] and report["body_triangles"] == 4 + 3 * (2 + 4)
    assert report["head_vertices"] == 24
    mesh["primitives"][0] = {**prim, "indices": doc.add([0, 1, 2] * 15000, "SCALAR", 5123)}
    doc.write(path)
    report = verify_vrm_core_glb(path)
    assert not report["ok"] and report["body_triangles"] == 15018
    assert any("mobile triangle" in message for message in report["errors"])
