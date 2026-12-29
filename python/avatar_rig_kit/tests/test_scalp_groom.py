"""Check the authored cap, NumPy preview and the packed Geometry Nodes output together."""

from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest
from avatar_rig_kit import _tooling as tools
from avatar_rig_kit import compute_sha256, verify_linear_uastc_tint_mask
from avatar_rig_kit._gltf import hierarchy
from avatar_rig_kit._portrait import bary, pixels, sample
from avatar_rig_kit._wearable_geometry import TriangleIndex
from avatar_rig_kit.hair_card_gen import scalp_groom as groom
from avatar_rig_kit.normalize_humanoid_rig import validate_spring_bone_limits
from avatar_rig_kit.trait_basis import FACE_TRAITS, read_trait_basis

LIBRARY = tools.FOUNDRY_ROOT / "assets-library"
WEARABLES = LIBRARY / "wearables"
HAIR = WEARABLES / "protagonist-hair"
GOGGLES = WEARABLES / "forehead-goggles"
HELMET = WEARABLES / "explorer-helmet"
TIERS = ("desktop", "mobile")
RIGID = {"POSITION", "NORMAL", "TANGENT", "TEXCOORD_0"}
MOUNT = {"mount": "rigid", "socket": "Socket_Head", "parentBone": "head"}


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def cap():
    if not (groom.BASE / "protagonist_scalp_cap.glb").is_file():
        pytest.skip("The binary scalp and delivery meshes are absent in a metadata-only checkout")
    return groom.load_scalp()


@pytest.fixture(scope="module", params=TIERS)
def tier(request):
    return request.param


def test_cap_interpolates_a_scrambled_grid_and_checks_landmarks(tmp_path, monkeypatch):
    # This fixture also runs in a metadata-only checkout.
    u, v = np.meshgrid(np.arange(57) / 56, np.arange(57) / 56)
    uv = np.stack((u, v), axis=-1).reshape(-1, 2)
    uv = np.random.default_rng(1).permutation(uv)
    head = [0, 1.5, 0]
    landmarks = {
        "joints": {"head": head},
        "sockets": {"Socket_Head": {"worldPos": head}},
        "scalpVertexCount": len(uv),
        "scalpCap": {"foreheadHairline": [0.05, 1.5, 0.0]},
        "face": {"browCenter": [0, 1.55, 0.09]},
    }
    path = tmp_path / "landmarks.json"
    path.write_text(json.dumps(landmarks))
    streams = {
        "POSITION": np.column_stack((uv * 0.1, np.zeros(len(uv)))) + head,
        "NORMAL": np.tile([0, 0, 1], (len(uv), 1)),
        "TEXCOORD_0": uv,
    }
    monkeypatch.setattr(tools, "read_glb", lambda _: None)
    monkeypatch.setattr(tools, "read_primitive", lambda *_: (streams, np.empty((6272, 3)), {}))
    grid = groom.load_scalp(tmp_path)
    points, n = grid.sample([0, 0.123, 1], [1, 0.762, 0], [0, 3, 2])
    np.testing.assert_allclose(points, [[0, 100, 0], [12.3, 76.2, 3], [100, 0, 2]])
    np.testing.assert_array_equal(n, np.tile([0, 0, 1], (3, 1)))
    with pytest.raises(ValueError, match="UV"):
        grid.sample(1.1, 0)
    uv[0] = uv[1]
    with pytest.raises(ValueError, match="grid"):
        groom.load_scalp(tmp_path)
    landmarks["joints"]["head"] = [0, 1.6, 0]
    path.write_text(json.dumps(landmarks))
    with pytest.raises(ValueError, match="pivot"):
        groom.load_scalp(tmp_path)


def test_miter_limit_is_an_angle_on_sharp_folds():
    path = np.array([[-1, 0, 0], [0, 0, 0], [0, 1, 0]], float)
    side = np.tile([-1, 1, 0], (3, 1)) / np.sqrt(2)
    vertices, _ = groom._sweep_numpy([(path, side, np.ones(3))])
    # At a right angle the free miter would have scale sqrt(2). GN caps
    # the turn at 1.5 radians without scaling the section's camber.
    span = vertices[5] - vertices[3]
    np.testing.assert_allclose(span, 2 * side[1] / np.cos(0.75))
    np.testing.assert_allclose(vertices[[3, 5], 2], 0.24)


@pytest.mark.parametrize("style", groom.STYLES)
def test_composable_guides_are_repeatable(cap, style):
    assert cap.points.shape == (57, 57, 3)
    a = groom.guide_chunks(cap, style)
    b = groom.guide_chunks(cap, style)
    assert tuple(a) == groom.CHUNKS
    assert bool(a["ponytail"]) == (style == "hair_bound_knot")
    for region, locks in a.items():
        for x, y in zip(locks, b[region], strict=True):
            np.testing.assert_array_equal(x.guide.anchors, y.guide.anchors)
            np.testing.assert_array_equal(x.tuck_uv, y.tuck_uv)
            assert x.guide.region == region and x.guide.width > 0
            assert (x.lane, x.roll, x.chain, x.tuck_route) == (y.lane, y.roll, y.chain, y.tuck_route)
            assert 1 <= x.lane < groom.LANES
    chunk = {"sides": a["sides"][:1], "bangs": a["bangs"][:2]}
    first = groom.build_groom(cap, style, chunks=chunk)
    second = groom.build_groom(cap, style, chunks=dict(reversed(chunk.items())))
    np.testing.assert_array_equal(first.mesh.positions, second.mesh.positions)
    np.testing.assert_array_equal(first.hat_tuck, second.hat_tuck)
    assert len(first.mesh.triangles) < 3000


def test_rejects_unknown_style_and_empty_chunks(cap):
    with pytest.raises(ValueError, match="hairstyle"):
        groom.guide_chunks(cap, "unregistered")
    for chunks in ({}, {"sides": []}, {"unknown": []}):
        with pytest.raises(ValueError):
            groom.build_groom(cap, groom.STYLES[0], chunks=chunks)


def test_catalog_and_manifests():
    assets = _json(LIBRARY / "catalog.json")["assets"]
    for directory, count in ((HAIR, 8), (GOGGLES, 2), (HELMET, 4)):
        entry = _json(directory / "manifest.json")
        assert assets[directory.name] == entry
        assert entry["category"] == "wearable" and len(entry["files"]) == count
        for file in entry["files"]:
            path = LIBRARY / file["path"]
            assert path.parent == directory
            if (groom.BASE / "protagonist_scalp_cap.glb").exists():
                assert path.stat().st_size == file["sizeBytes"]
                assert compute_sha256(path) == file["sha256"]
    assert set(assets[HAIR.name]["metadata"]["stylesClearance"]) == set(groom.STYLES)
    goggles = assets[GOGGLES.name]
    assert goggles["metadata"]["positioning"] == "socket_plus_hair_clearance"
    assert "hairFits" not in goggles["metadata"]
    assert {f["role"] for f in goggles["files"]} == {"goggles_glb"}
    assert {f["tier"] for f in goggles["files"]} == set(TIERS)
    assert not (GOGGLES / "fits").exists()


def _textures(doc, size):
    assert {"EXT_meshopt_compression", "KHR_texture_basisu"} <= set(doc.data["extensionsRequired"])
    for i, image in enumerate(doc.data["images"]):
        assert image["mimeType"] == "image/ktx2" and "uri" not in image
        payload = tools.image_bytes(doc, i)
        w, h, depth, layers, faces, levels, scheme, offset = struct.unpack_from("<8I", payload, 20)
        model, primaries, transfer, flags = payload[offset + 12 : offset + 16]
        assert max(w, h) <= size and levels == max(w, h).bit_length()
        assert (depth, layers, faces, flags) == (0, 0, 1, 0)
        color = image["name"].endswith(("albedo", "hud", "puck_light"))
        # ETC1S / sRGB or UASTC LDR / linear. Exclude every HDR descriptor.
        assert (model, primaries, transfer, scheme) == ((163, 1, 2, 1) if color else (166, 0, 1, 2))


def _oriented(faces):
    # Meshopt can rotate each index triplet without changing the winding.
    return np.take_along_axis(faces, (faces.argmin(1)[:, None] + np.arange(3)) % 3, axis=1)


def _assert_strand_frame(attrs, faces):
    # Test the direction reconstructed by the shader, independently of
    # the generator. A unit tangent alone can still reverse a highlight.
    p, q, r = attrs["POSITION"][faces].transpose(1, 0, 2)
    uv = attrs["TEXCOORD_0"][faces]
    derivative = np.linalg.solve(uv[:, 1:] - uv[:, :1], np.stack((q - p, r - p), axis=1))
    t = attrs["TANGENT"]
    b = np.cross(attrs["NORMAL"], t[:, :3]) * t[:, 3:]
    frame = np.stack((t[:, :3], b), axis=1)
    assert np.all((frame[faces].mean(1) * derivative).sum(2) > 0)
    assert np.all(np.ptp(t[faces, 3], axis=1) == 0)


@pytest.mark.parametrize("style", groom.STYLES)
def test_geometry_nodes_delivery_matches_numpy(cap, tier, style):
    mobile = tier == "mobile"
    g = groom.build_groom(cap, style, mobile=mobile)
    doc = tools.read_glb(HAIR / f"{style}_{tier}.glb")
    d = doc.data
    (mesh,) = d["meshes"]
    (primitive,) = mesh["primitives"]
    (material,) = d["materials"]
    assert mesh["name"] == "Body_Hair" and mesh["weights"] == [0]
    assert mesh["extras"]["targetNames"] == ["hatTuck"]
    assert [list(t) for t in primitive["targets"]] == [["POSITION"]]
    assert material["alphaMode"] == "MASK" and material["alphaCutoff"] == groom.CUTOFF
    assert material["doubleSided"] and material["extras"]["depthMapChannels"] == "rgb"
    assert material["extras"]["celAlphaMode"] == "opaque"
    _textures(doc, 512 if mobile else 1024)
    assert {im["name"] for im in d["images"]} == {"hair_albedo", "hair_flow", "hair_depth"}
    metadata = _json(HAIR / "manifest.json")["metadata"]
    clear = metadata["stylesClearance"][style]
    assert clear == mesh["extras"]["clearance"] == d["scenes"][0]["extras"]["foundryHair"] == g.clearance
    assert clear["helmetSafeTuck"] == 1 and clear["geometryStyle"] == "cards"
    assert len(clear["foreheadOffsetM"]) == 3 and clear["crownRadiusM"] > 0
    assert clear["browZ"] == cap.brow[2]
    attrs, faces, targets = tools.read_primitive(doc, "Body_Hair")
    assert set(attrs) == RIGID | {"_PROXY_NORMAL", "JOINTS_0", "WEIGHTS_0"}
    assert metadata["triangleCounts"][style][tier] == len(faces)
    assert (3800 <= len(faces) <= 6000) if mobile else (7500 <= len(faces) <= 12000)
    np.testing.assert_array_equal(_oriented(faces), _oriented(g.mesh.triangles))
    _assert_strand_frame(attrs, faces)
    for key, data in g.mesh.attributes.items():
        tol = {"NORMAL": 3e-5, "TANGENT": 3e-5, "_PROXY_NORMAL": 5e-7}.get(key, 1e-7)
        np.testing.assert_allclose(attrs[key], data, rtol=0, atol=tol)
    np.testing.assert_allclose(targets["hatTuck"], g.hat_tuck, rtol=0, atol=1e-7)
    assert np.all((attrs["_PROXY_NORMAL"] * attrs["NORMAL"]).sum(1) > 0)
    for state in (0, 1):
        p = attrs["POSITION"] + state * targets["hatTuck"]
        a, b, c = p[faces].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        assert np.linalg.norm(normal, axis=1).min() > 2e-9
        if style == "hair_feathered_layers":
            # Two-sided shading can hide reversed faces in either pose.
            assert np.all((normal * attrs["_PROXY_NORMAL"][faces].mean(1)).sum(1) > 0)
    np.testing.assert_array_equal(attrs["JOINTS_0"], g.joints)
    np.testing.assert_allclose(attrs["WEIGHTS_0"], g.weights, rtol=0, atol=5e-7)
    np.testing.assert_allclose(attrs["WEIGHTS_0"].sum(1), 1.0, atol=2e-7)
    assert g.weights.shape[1] == 4 and g.weights.min() >= 0
    (skin,) = d["skins"]
    assert 1 < len(skin["joints"]) <= 30
    assert g.joints.max() == len(skin["joints"]) - 1
    assert skin["skeleton"] == skin["joints"][0]
    assert d["nodes"][skin["skeleton"]]["name"] == "head"
    _, worlds = hierarchy(d["nodes"])
    rest = worlds[skin["joints"]]
    np.testing.assert_allclose(rest[0, :3, 3], cap.head, rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        rest @ doc.array(skin["inverseBindMatrices"]), np.broadcast_to(np.eye(4), rest.shape), atol=2e-7
    )
    assert {"VRMC_springBone", "VRMC_springBone_limit"} <= set(d["extensionsUsed"])
    assert not validate_spring_bone_limits(d)
    rig = d["extensions"]["VRMC_springBone"]
    assert len(rig["springs"]) == len(g.chains)
    assert len(rig["colliders"]) >= 2 and all("capsule" in c["shape"] for c in rig["colliders"])
    for spring in rig["springs"]:
        joints = spring["joints"]
        assert spring["colliderGroups"] == [0] and len(joints) >= 3
        assert joints[-1]["node"] not in skin["joints"]
        # A tip inside a rest collider displaces the hinge on the very first
        # step. Include the unweighted terminal joint in the collision check.
        pivots = worlds[[j["node"] for j in joints], :3, 3]
        radius = max(j["hitRadius"] for j in joints)
        for collider in rig["colliders"]:
            capsule = collider["shape"]["capsule"]
            start = worlds[collider["node"], :3, 3] + capsule["offset"]
            axis = np.subtract(capsule["tail"], capsule["offset"])
            along = ((pivots - start) @ axis / (axis @ axis)).clip(0, 1)
            gap = np.linalg.norm(pivots - start - along[:, None] * axis, axis=1)
            assert gap.min() > capsule["radius"] + radius
        assert {key for j in joints[:-1] for key in j["extensions"]["VRMC_springBone_limit"]["limit"]} == {
            "cone",
            "hinge",
            "spherical",
        }


@pytest.mark.skipif(not shutil.which("ktx"), reason="KTX-Software is required for transcoding")
def test_encoded_alpha_preserves_coverage(cap, tier, tmp_path):
    doc = tools.read_glb(HAIR / f"{groom.STYLES[0]}_{tier}.glb")
    for style in groom.STYLES[1:]:
        other = tools.read_glb(HAIR / f"{style}_{tier}.glb")
        for index in range(3):
            assert tools.image_bytes(doc, index) == tools.image_bytes(other, index)
    path = tmp_path / "hair.ktx2"
    path.write_bytes(tools.image_bytes(doc, 0))
    w, h = struct.unpack_from("<II", path.read_bytes(), 20)
    coverage = []
    for level in range(w.bit_length()):
        width, height = max(1, w >> level), max(1, h >> level)
        pixels = np.frombuffer(tools.ktx_extract_raw_level(path, level), np.uint8).reshape(height, width, 4)
        assert np.ptp(pixels[:, :, :3], axis=2).max() <= 1
        mask = pixels[:, :, 3] >= 255 * groom.CUTOFF
        assert mask[:, : max(1, width // groom.LANES)].all()
        coverage.append(mask.mean())
        # Below eight columns even one texel is a substantial step.
        assert abs(coverage[-1] - coverage[0]) <= max(0.01, 1 / mask.size)
    assert 0.65 < coverage[0] < 0.95


@pytest.mark.skipif(not shutil.which("ktx"), reason="KTX-Software is required for transcoding")
def test_feathered_layers_overlap_after_alpha_cutoff(cap, tier, tmp_path):
    """Check the visible card layer and its opaque backing independently."""
    doc = tools.read_glb(HAIR / f"hair_feathered_layers_{tier}.glb")
    attrs, faces, _ = tools.read_primitive(doc, "Body_Hair")
    xyz = (attrs["POSITION"] - cap.head)[faces] * 1000
    uv = attrs["TEXCOORD_0"][faces]
    path = tmp_path / "albedo.ktx2"
    path.write_bytes(tools.image_bytes(doc, 0))
    w, h = struct.unpack_from("<II", path.read_bytes(), 20)
    alpha = np.frombuffer(tools.ktx_extract_raw_level(path, 0), np.uint8).reshape(h, w, 4)[:, :, 3]

    def layers(yaw, left, bottom, width, height, *, require_cards=True):
        # Orthographic patches at 1 mm per pixel, centered on the head pivot.
        angle = np.deg2rad(yaw)
        s, c = np.sin(angle), np.cos(angle)
        view = xyz @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        plane = view[:, :, :2] - [left, bottom]
        depth = np.full((3, height, width), -np.inf)
        for y, x, tri, weights in pixels(plane, width, height):
            tex = bary(uv[tri], weights)
            keep = sample(alpha, tex * [w, h] - 0.5) >= 255 * groom.CUTOFF
            z = (view[tri, :, 2] * weights).sum(1)
            # Lane zero is the lining. The dark roots of short rear locks
            # can also read as a hole where they meet the side curtains.
            layer = np.where(tex[:, 0] < 1 / groom.LANES, 0, np.where(tex[:, 1] < 0.24, 1, 2))
            np.maximum.at(depth, (layer[keep], y[keep], x[keep]), z[keep])
        lining, roots, strands = depth
        assert np.all(lining > 0), (yaw, left, bottom)
        if require_cards:
            assert np.all(np.maximum(roots, strands) > lining), (yaw, left, bottom)
        return roots, strands

    layers(0, -25, 122, 51, 60)  # Brow to crown through the part
    layers(180, -65, 91, 131, 64)
    for side in (-1, 1):
        # At a grazing view the cheek lock ends before the far ear.
        # The lining must still occlude it when the tips are masked.
        layers(11 * side, -77 if side > 0 else 72, 41, 6, 37, require_cards=False)
        layers(48 * side, min(0, 75 * side), 105, 76, 48)
        _, ear = layers(90 * side, -20, 33, 41, 47)
        assert ear.min() > 86  # Outside the helix
        roots, strands = layers(90 * side, 10 if side > 0 else -56, 84, 47, 38)
        assert np.all(strands > roots)


@pytest.mark.skipif(not shutil.which("ktx"), reason="KTX-Software is required for transcoding")
def test_clear_visor_window_and_tint_channels(cap, tier, tmp_path):
    doc = tools.read_glb(HELMET / f"explorer_helmet_{tier}.glb")
    shell, visor = doc.data["materials"]
    assert visor["alphaMode"] == "BLEND"
    assert visor["pbrMetallicRoughness"]["baseColorFactor"][3] == visor["extras"]["defaultOpacity"]
    src = doc.data["textures"][visor["emissiveTexture"]["index"]]
    index = src["extensions"]["KHR_texture_basisu"]["source"]
    assert doc.data["images"][index]["name"] == "visor_hud"
    hud = tmp_path / "visor.ktx2"
    hud.write_bytes(tools.image_bytes(doc, index))
    dim = 512 if tier == "mobile" else 1024

    def rgba(path):
        return np.frombuffer(tools.ktx_extract_raw_level(path, 0), np.uint8).reshape(dim, dim, 4)

    encoded = rgba(hud)
    ink = np.minimum(encoded[:, :, 0], encoded[:, :, 3])
    assert ink[3 * dim // 10 : 2 * dim // 3, 35 * dim // 100 : 65 * dim // 100].max() == 0
    for side in (ink[:, : dim // 2], ink[:, dim // 2 :]):
        assert side[: dim // 2].max() > 128 and side[dim // 2 :].max() > 128
    tint = rgba(HELMET / shell["extras"]["tintMask"])
    assert np.all(np.count_nonzero(tint > 200, axis=(0, 1)) > dim)
    assert _json(HELMET / "manifest.json")["metadata"]["tintChannels"] == {
        "R": "suitPrimaryHex",
        "G": "suitSecondaryHex",
        "B": "suitAccentHex",
        "A": "metalTrimHex",
    }


def _spring_travel(doc, attrs, xyz):
    """Bound a skinned vertex's motion even if all its ancestors swing together."""
    nodes = doc.data["nodes"]
    _, rest = hierarchy(nodes)
    (skin,) = doc.data["skins"]
    ids = np.asarray(skin["joints"])[attrs["JOINTS_0"]]
    radius = np.zeros(len(xyz))
    for spring in doc.data["extensions"]["VRMC_springBone"]["springs"]:
        chain = spring["joints"][:-1]
        for i, joint in enumerate(chain):
            limit = joint["extensions"]["VRMC_springBone_limit"]["limit"]
            if "spherical" in limit:
                # Quaternion of the two orthogonal pitch and yaw rotations.
                angles = [max(map(abs, pair)) for pair in limit["spherical"].values()]
                angle = 2 * np.arccos(np.prod(np.cos(np.asarray(angles) / 2)))
            else:
                angle = next(iter(limit.values()))["angle"]
            attached = np.isin(ids, [child["node"] for child in chain[i:]])
            weight = (attrs["WEIGHTS_0"] * attached).sum(1)
            arm = np.linalg.norm(xyz - rest[joint["node"], :3, 3], axis=1)
            radius += weight * arm * angle
    return radius


def _assert_separated(a, b, gap, error=0, radius=0, *, subdivisions=0):
    """Separate facial vertex boxes from the swept hull of a moving triangle.

    Each pose lies inside the hull of the six endpoint spheres. Spring
    travel is convex along a linear morph. Only subdivide a time interval
    when its loose hull fails the separating-plane test.
    """

    def dot(x, y):
        return (x * y).sum(axis=-1)

    def narrow(p, d, q, r, depth):
        v = p.mean(1) - q.mean(1)
        for _ in range(96):
            axis = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-15)
            x = p - np.sign(axis[:, None]) * d
            y = q + axis[:, None] * r
            row = np.arange(len(axis))
            closest = x[row, dot(x, axis[:, None]).argmin(1)]
            farthest = y[row, dot(y, axis[:, None]).argmax(1)]
            corner = closest - farthest
            keep = dot(corner, axis) <= gap
            if not keep.any():
                return
            p, d, q, r, v, corner = (item[keep] for item in (p, d, q, r, v, corner))
            step = corner - v
            factor = -dot(v, step) / np.maximum(dot(step, step), 1e-24)
            v += step * factor.clip(0, 1)[:, None]
        if not depth:
            pytest.fail(f"Could not prove {gap * 1000:.2f} mm clearance near {q[0].mean(0)}")
        mid = (q[:, :3] + q[:, 3:]) * 0.5
        reach = (r[:, :3] + r[:, 3:]) * 0.5
        for part in (slice(0, 3), slice(3, 6)):
            narrow(
                p, d, np.concatenate((q[:, part], mid), 1), np.concatenate((r[:, part], reach), 1), depth - 1
            )

    delta = np.broadcast_to(error, a.shape)
    radii = np.broadcast_to(radius, b.shape[:2])[..., None]
    index = TriangleIndex(np.concatenate((b - radii, b + radii), 1))
    for i, j in index.pairs((a - delta).min(1) - gap, (a + delta).max(1) + gap):
        narrow(a[i], delta[i], b[j], radii[j], subdivisions)


def _assert_tuck_motion(center, uncertainty, full, tuck, r0, r1):
    def state(weight):
        return (1 - weight) * full + weight * tuck, (1 - weight) * r0 + weight * r1

    p, r = state(0)
    for weight in (0.25, 0.5, 0.75, 1):
        q, s = state(weight)
        _assert_separated(
            center, np.concatenate((p, q), 1), 0, uncertainty, np.concatenate((r, s), 1), subdivisions=5
        )
        p, r = q, s


def _rigid(path: Path, max_bytes, size, budget):
    assert path.stat().st_size <= max_bytes
    doc = tools.read_glb(path)
    d = doc.data
    _textures(doc, size)
    assert not d.get("skins")
    assert d["scenes"][0]["nodes"] == [0]
    root = d["nodes"][0]
    assert root["name"] == "Socket_Head"
    assert MOUNT.items() <= root["extras"].items()
    assert not set(root).intersection(("translation", "rotation", "scale", "matrix"))
    parts = {}
    for mesh in d["meshes"]:
        attrs, faces, targets = tools.read_primitive(doc, mesh["name"])
        assert not targets and set(attrs) == RIGID
        parts[mesh["name"]] = attrs["POSITION"].astype(float)[faces]
    assert sum(map(len, parts.values())) <= budget
    return d, parts


def _assert_visor_seated(parts):
    # The meshes share no indices. Match edges by decoded positions so a
    # missing bezel segment or a T-junction cannot pass a vertex-only test.
    shell, visor = parts["Helmet_Shell"], parts["Helmet_Visor"]
    points = np.concatenate((shell, visor)).reshape(-1, 3)
    _, inverse = np.unique(points, axis=0, return_inverse=True)
    indices = inverse.reshape(-1, 3)

    def edges(faces):
        other = np.roll(faces, 1, axis=1)
        return np.minimum(faces, other) * len(points) + np.maximum(faces, other)

    bezel = edges(indices[: len(shell)])
    side, count = np.unique(edges(indices[len(shell) :]), return_counts=True)
    rim = side[count == 1]
    assert len(rim) and np.isin(rim, bezel).all()


def test_rigid_mounts_and_extreme_clearance(cap, tier):
    mobile = tier == "mobile"
    band, g = _rigid(
        GOGGLES / f"forehead_goggles_{tier}.glb", 200000 if mobile else 400000, 512, 1600 if mobile else 3000
    )
    assert len(band["nodes"]) == len(g) == 1
    assert band["nodes"][0]["extras"]["positioning"] == "socket_plus_hair_clearance"
    (goggles,) = g.values()
    size = 512 if mobile else 1024
    helmet, parts = _rigid(
        HELMET / f"explorer_helmet_{tier}.glb", 650000 if mobile else 1200000, size, 3200 if mobile else 6500
    )
    assert set(parts) == {"Helmet_Shell", "Helmet_Visor"}
    _assert_visor_seated(parts)
    assert set(helmet["nodes"][0]["children"]) == {1, 2}
    mount = helmet["nodes"][0]["extras"]
    meta = _json(HELMET / "manifest.json")["metadata"]
    assert mount["hairModes"] == meta["hairModes"] == ["tuck", "hide"]
    assert mount["hairModeDefault"] == meta["hairModeDefault"] == "tuck"
    shell, visor = helmet["materials"]
    assert "emissiveTexture" in visor
    assert visor["extras"] == {
        "visorMaterial": True,
        "minOpacity": 0.15,
        "maxOpacity": 0.95,
        "defaultOpacity": 0.25,
    }
    for key, val in visor["extras"].items():
        assert meta["visor"][key] == val
    tint = HELMET / shell["extras"]["tintMask"]
    assert verify_linear_uastc_tint_mask(tint)["dimensions"] == [size, size]
    casing = np.vstack(list(parts.values()))

    hero = tools.read_glb(groom.BASE / f"protagonist_hero_{tier}.glb")
    head = next(i for i, n in enumerate(hero.data["nodes"]) if n.get("name") == "head")
    np.testing.assert_allclose(hierarchy(hero.data["nodes"])[1][head, :3, 3], cap.head, atol=1e-6, rtol=0)
    attrs, faces, morphs = tools.read_primitive(hero, "Head")
    basis = read_trait_basis(groom.BASE / f"protagonist_traits_{tier}.bin")
    assert len(morphs) == 52 and len(FACE_TRAITS) == 8
    traits = np.asarray([basis.traits[k].meshes["Head"] for k in FACE_TRAITS], float)
    expressions = np.asarray(list(morphs.values()), float)
    # Independent [-1, 1] traits and [0, 1] expression channels, including
    # simultaneous jawOpen and mouthSmileLeft / mouthSmileRight.
    center = (attrs["POSITION"] - cap.head + 0.5 * expressions.sum(0))[faces]
    uncertainty = (abs(traits).sum(0) + 0.5 * abs(expressions).sum(0))[faces]
    _assert_separated(center, casing, 0.010, uncertainty)
    for style in groom.STYLES:
        doc = tools.read_glb(HAIR / f"{style}_{tier}.glb")
        attrs, faces, morphs = tools.read_primitive(doc, "Body_Hair")
        full = (attrs["POSITION"] - cap.head)[faces]
        tuck = full + morphs["hatTuck"][faces]
        clear = doc.data["meshes"][0]["extras"]["clearance"]
        angle = clear["foreheadPitchRad"]
        c, s = np.cos(angle), np.sin(angle)
        mounted = goggles @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]]) + clear["foreheadOffsetM"]
        _assert_separated(center, mounted, 0, uncertainty)
        pos = attrs["POSITION"].astype(float)
        r0 = _spring_travel(doc, attrs, pos)[faces]
        r1 = _spring_travel(doc, attrs, pos + morphs["hatTuck"])[faces]
        _assert_tuck_motion(center, uncertainty, full, tuck, r0, r1)
        _assert_separated(mounted, full, 0, radius=r0)
        _assert_separated(casing, tuck, 0.010, radius=r1)
