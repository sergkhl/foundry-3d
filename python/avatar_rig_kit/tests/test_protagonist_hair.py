"""Verify the modular Hair Curves builds, shared atlas and socket gear together."""

from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest
from avatar_rig_kit import _tooling as tools
from avatar_rig_kit import compute_sha256, verify_linear_uastc_tint_mask
from avatar_rig_kit._gltf import hierarchy, read_glb_chunks, write_glb_chunks
from avatar_rig_kit._portrait import pixels
from avatar_rig_kit._wearable_geometry import TriangleIndex
from avatar_rig_kit._weights import Skeleton
from avatar_rig_kit.cage_baker import bake_cage
from avatar_rig_kit.hair_card_gen import Scalp, curves_groom
from avatar_rig_kit.hair_card_gen._geometry import build_card_strip, tuck_slivers, unit
from avatar_rig_kit.hair_card_gen.atlas_baker import GROOM_MAPS, HAIR_CUTOFF
from avatar_rig_kit.hair_card_gen.binding import bind_hair
from avatar_rig_kit.hair_card_gen.build import BUDGETS, TUCKS
from avatar_rig_kit.hair_card_gen.fit import BASES, CENTER, HEAD_FITS, RADII
from avatar_rig_kit.hair_card_gen.quality import (
    _aspect,
    _strips,
    _visible,
    check_standoff,
    front_attachments,
    hairline_coverage,
    perimeter_coverage,
    perimeter_reference,
    validate_rig,
)
from avatar_rig_kit.hair_card_gen.styles import STYLES, guide_locks
from avatar_rig_kit.sync_shared_assets import _validate_wave2_hair_glb
from avatar_rig_kit.trait_basis import MODULAR_FACE_TRAITS, read_trait_basis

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


SHRINKWRAP = LIBRARY / "bases/protagonist-masculine/protagonist_masculine_scalp_cap.glb"


@pytest.fixture(scope="module")
def delivery():
    if not SHRINKWRAP.is_file():
        pytest.skip("The binary scalp and delivery meshes are absent in a metadata-only checkout")


@pytest.fixture(scope="module", params=TIERS)
def tier(request):
    return request.param


@pytest.mark.parametrize("style", STYLES)
def test_repeatable_groom_hierarchy(style):
    scalp = Scalp(CENTER, RADII)
    a = guide_locks(scalp, style)
    b = guide_locks(scalp, style)
    assert len(a) > 100
    assert {entry.lane for entry in a} >= {0, 1, 2, 3, 4, 5}
    assert {entry.profile for entry in a} == (
        {"v", "cross", "tube"} if style == STYLES[5] else {"v", "tube"} if style == STYLES[4] else {"v"}
    )
    for left, right in zip(a, b, strict=True):
        np.testing.assert_array_equal(left.guide.anchors, right.guide.anchors)
        assert left.guide.width > 0
        assert (left.lane, left.bank, left.chain) == (right.lane, right.bank, right.chain)
    (parent,) = [e for e in a if e.guide.region == "brush" and e.chain == 2]
    children = curves_groom.hierarchical_clumps(a + [parent], scalp, 10725)
    assert len(children) > len(a)
    assert max(c.layer for c in children) >= 1
    assert sum(c.triangles_per_span * (len(c.points) - 1) for c in children) <= 10725
    for child in children:
        if child.layer:
            np.testing.assert_allclose(child.points[0], a[child.parent].guide.anchors[0], atol=1e-8)
    mobile = curves_groom.hierarchical_clumps(a + [parent], scalp, 4725, mobile=True)
    assert sum(c.triangles_per_span * (len(c.points) - 1) for c in mobile) <= 4725
    protected = [(c.parent, c.layer, c.lane) for c in children if c.protected]
    assert protected == [(c.parent, c.layer, c.lane) for c in mobile if c.protected]
    assert {c.region for c in mobile if c.protected} >= {"ear", "earline", "temple", "nape", "hairline"}
    assert {c.lane for c in mobile if c.region == "baby" and c.protected} == {4, 5}


def test_unknown_cut_or_infeasible_budget():
    scalp = Scalp(CENTER, RADII)
    with pytest.raises(ValueError, match="hairstyle"):
        guide_locks(scalp, "unknown")
    with pytest.raises(ValueError, match="budget"):
        curves_groom.hierarchical_clumps(guide_locks(scalp, STYLES[4]), scalp, 40)


def test_interpolated_sliver_between_good_endpoints():
    # The free point crosses the opposite edge at weight 2/7. Testing the
    # neutral, half and fully tucked poses alone cannot find this collapse.
    p = np.array([[0.0, 0, 0], [0.03, 0, 0], [0.01, 0.008, 0]])
    q = p.copy()
    q[2, 1] = -0.020
    f = np.array([[0, 1, 2]])
    for v in (p, (p + q) / 2, q):
        assert _aspect(v, f) > 0.01
    (witness,) = tuck_slivers(p, q, f)
    assert abs(witness - 2 / 7) < 0.02
    q[2, 2] = 0.008
    assert not tuck_slivers(p, q, f).any()


@pytest.mark.parametrize("field", ["hatTuck", "goggleTuck", "_PROXY_NORMAL", "COLOR_0", "TANGENT"])
def test_release_rejects_missing_hair_stream(delivery, tmp_path, field):
    data, binary = read_glb_chunks(HAIR / "hair_swept_part_mobile.glb")
    (mesh,) = data["meshes"]
    (prim,) = mesh["primitives"]
    if field in TUCKS:
        prim["targets"].pop(mesh["extras"]["targetNames"].index(field))
        mesh["extras"]["targetNames"].remove(field)
    else:
        del prim["attributes"][field]
    path = tmp_path / "broken.glb"
    write_glb_chunks(path, data, binary)
    with pytest.raises(ValueError, match=field):
        _validate_wave2_hair_glb(path)


@pytest.mark.parametrize(
    ("profile", "columns", "cost"), [("v", 3, 4), ("tube", 4, 6), ("cross", 4, 4), ("flat", 2, 2)]
)
def test_strip_profiles(profile, columns, cost):
    scalp = Scalp()
    path, n = scalp.trace(np.linspace(32, 66, 11), np.linspace(65, 12, 11))
    strip = build_card_strip(path + n * 0.01, scalp, width=0.018, columns=6, lane=4, profile=profile)
    assert strip.positions.shape == (len(path) * columns, 3)
    assert len(strip.triangles) == cost * (len(path) - 1)
    assert np.all((strip.uv[:, 0] * 6).astype(int) == 4)
    _strips(strip.triangles, len(strip.positions))
    if profile == "tube":
        np.testing.assert_allclose(strip.positions[::4], strip.positions[3::4])
        assert np.all(strip.uv[3::4, 0] > strip.uv[::4, 0])
    if profile == "cross":
        assert not np.ptp((strip.triangles % 4) // 2, axis=1).any()


def test_catalog_and_manifests():
    assets = _json(LIBRARY / "catalog.json")["assets"]
    for directory, count in ((HAIR, 15), (GOGGLES, 2), (HELMET, 4)):
        entry = _json(directory / "manifest.json")
        assert assets[directory.name] == entry
        assert entry["category"] == "wearable" and len(entry["files"]) == count
        for file in entry["files"]:
            path = LIBRARY / file["path"]
            assert path.parent == directory
            if SHRINKWRAP.exists():
                assert path.stat().st_size == file["sizeBytes"]
                assert compute_sha256(path) == file["sha256"]
    assert set(assets[HAIR.name]["metadata"]["stylesClearance"]) == set(STYLES)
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


@pytest.mark.parametrize("style", STYLES)
def test_native_card_delivery(delivery, tier, style):
    doc = tools.read_glb(HAIR / f"{style}_{tier}.glb")
    d = doc.data
    (mesh,) = d["meshes"]
    (material,) = d["materials"]
    (prim,) = mesh["primitives"]
    assert mesh["name"] == "Body_Hair" and mesh["weights"] == [0, 0]
    assert mesh["extras"]["targetNames"] == list(TUCKS)
    assert [list(t) for t in prim["targets"]] == [["POSITION"], ["POSITION"]]
    assert material["alphaMode"] == "MASK" and material["alphaCutoff"] == HAIR_CUTOFF
    assert material["doubleSided"] and material["extras"]["depthMapChannels"] == "rgb"
    assert material["extras"]["celAlphaMode"] == "opaque"
    assert material["extras"]["depthPacking"] == ["depth", "ambientOcclusion", "strandId"]
    assert {"EXT_meshopt_compression", "KHR_texture_basisu"} <= set(d["extensionsRequired"])
    assert [image["uri"] for image in d["images"]] == [name + ".ktx2" for name in GROOM_MAPS]
    assert all("bufferView" not in image for image in d["images"])
    metadata = _json(HAIR / "manifest.json")["metadata"]
    clear = metadata["stylesClearance"][style]
    assert clear == mesh["extras"]["clearance"] == d["scenes"][0]["extras"]["foundryHair"]
    assert clear["headFits"] == HEAD_FITS and set(clear["headFits"]) == set(BASES)
    assert clear["helmetSafeTuck"] == 1 and clear["geometryStyle"] == "cards"
    assert len(clear["foreheadOffsetM"]) == 3 and clear["crownRadiusM"] > 0
    attrs, faces, targets = tools.read_primitive(doc, "Body_Hair")
    assert set(attrs) == RIGID | {"_PROXY_NORMAL", "COLOR_0", "JOINTS_0", "WEIGHTS_0"}
    assert metadata["triangleCounts"][style][tier] == len(faces)
    assert 0.7 * BUDGETS[tier] <= len(faces) <= BUDGETS[tier]
    xyz = attrs["POSITION"].astype(float)
    uv = attrs["TEXCOORD_0"]
    head = validate_rig(doc, attrs, style)
    root = uv[:, 1] < 0.008
    tip = uv[:, 1] > 0.992
    np.testing.assert_allclose(head, clear["sourceHeadM"], atol=1e-7)
    np.testing.assert_allclose(attrs["_PROXY_NORMAL"][root], unit(xyz[root] - head - CENTER), atol=2e-5)
    np.testing.assert_allclose(attrs["_PROXY_NORMAL"][tip], attrs["NORMAL"][tip], atol=1e-6)
    assert attrs["COLOR_0"][root, 3].max() < HAIR_CUTOFF
    assert set((uv[:, 0] * 6).astype(int)) == set(range(6))
    _assert_strand_frame(attrs, faces)
    _strips(faces, len(xyz))
    _aspect(xyz, faces)
    a, b, c = xyz[faces].transpose(1, 0, 2)
    assert np.all((np.cross(b - a, c - a) * attrs["NORMAL"][faces].mean(1)).sum(1) > 0)
    for pose in (np.zeros_like(xyz), *targets.values()):
        _aspect(xyz + pose, faces)
        assert not tuck_slivers(xyz, xyz + pose, faces).any()
        assert np.max(abs(pose[root])) == 0
        radius = _spring_travel(doc, attrs, xyz + pose)
        assert radius.max() < 0.0075
        assert radius[root].max() == 0
    assert not np.array_equal(*targets.values())


@pytest.mark.skipif(not shutil.which("ktx"), reason="KTX-Software is required for transcoding")
def test_hairline_after_alpha_test(delivery, tier):
    w, h = GROOM_MAPS["hair_albedo"]
    texels = tools.ktx_extract_raw_level(HAIR / "hair_albedo.ktx2", 0)
    alpha = np.frombuffer(texels, np.uint8).reshape(h, w, 4)[:, :, 3]
    for style in STYLES:
        doc = tools.read_glb(HAIR / f"{style}_{tier}.glb")
        attrs, faces, _ = tools.read_primitive(doc, "Body_Hair")
        meta = doc.data["meshes"][0]["extras"]
        p = attrs["POSITION"] - meta["clearance"]["sourceHeadM"]
        cards = faces[meta["layout"]["capTriangleCount"] :]
        assert hairline_coverage(alpha, attrs, p, cards) == 1.0, style
        # Removing coverage must fail even though the underlying cap and
        # all of the original geometry are still present.
        attrs["COLOR_0"] = np.zeros_like(attrs["COLOR_0"])
        assert hairline_coverage(alpha, attrs, p, cards) == 0.0


def _visible_lanes(alpha, attrs, points, faces, origin, size, depth):
    """Rasterize individual atlas lanes without counting the underlying cap."""
    width, height = size
    hits = np.zeros((6, height, width), bool)
    for y, x, tri, weights in pixels(points[faces, :2] - origin, width, height):
        idx = faces[tri]
        keep = (points[idx, 2] * weights).sum(1) > depth
        keep[keep] = _visible(alpha, attrs, idx[keep], weights[keep])
        lane = (6 * attrs["TEXCOORD_0"][idx[keep, 0], 0]).astype(int)
        hits[lane, y[keep], x[keep]] = True
    return hits


@pytest.mark.skipif(not shutil.which("ktx"), reason="KTX-Software is required for transcoding")
@pytest.mark.parametrize("style", (STYLES[2], STYLES[5]))
def test_long_part_after_alpha_test(delivery, tier, style):
    w, h = GROOM_MAPS["hair_albedo"]
    texels = tools.ktx_extract_raw_level(HAIR / "hair_albedo.ktx2", 0)
    alpha = np.frombuffer(texels, np.uint8).reshape(h, w, 4)[:, :, 3]
    doc = tools.read_glb(HAIR / f"{style}_{tier}.glb")
    attrs, faces, _ = tools.read_primitive(doc, "Body_Hair")
    meta = doc.data["meshes"][0]["extras"]
    mm = 1000 * (attrs["POSITION"] - meta["clearance"]["sourceHeadM"])
    cards = faces[meta["layout"]["capTriangleCount"] :]

    # Trace the opaque brow margin at the part and 25 and 50 mm on either side.
    # A few loose fibres should not determine the height of the main locks.
    hits = _visible_lanes(alpha, attrs, mm, cards, [-55, 85], (111, 78), 50)
    dense = hits[:4].any(0)
    middle = dense.shape[1] // 2
    probes = middle + np.arange(-50, 51, 25)
    bands = np.stack([dense[:, x - 2 : x + 3].sum(1) >= 3 for x in probes])
    assert bands.any(1).all()
    edge = bands.argmax(1)
    assert np.all(edge[2] - edge[[1, 3]] >= 5)
    assert np.all(edge[[1, 3]] - edge[[0, 4]] >= 6)
    # Both fine lanes must break the dense edge on each side, even on mobile.
    sparse = hits[4:] & ~dense
    for side in (sparse[:, :, :middle], sparse[:, :, middle + 1 :]):
        assert (side.sum((1, 2)) >= 12).all()

    if style == STYLES[2]:
        # Check the near side of the upper crown every half millimeter. Far-side
        # strands can mask stair steps in the silhouette without filling them.
        profile = mm[:, [2, 1, 0]]
        crown = _visible_lanes(alpha, attrs, profile * 2, cards, [-180, 270], (361, 156), 0).any(0)
        assert crown.any(0).all()
        height = crown[::-1].argmax(0) * 0.5
        # A smooth arch stays close to the chord over each 5 mm interval.
        assert np.max(abs(height[5:-5] - (height[:-10] + height[10:]) / 2)) <= 1.25


@pytest.mark.skipif(not shutil.which("ktx"), reason="KTX-Software is required for transcoding")
def test_protected_hair_after_packing(delivery, tier):
    heads = []
    surfaces = {}
    for base in BASES:
        folder = LIBRARY / "bases" / base
        doc = tools.read_glb(folder / f"{base.replace('-', '_')}_{tier}.glb")
        attrs, faces, _ = tools.read_primitive(doc, "Head")
        skin = attrs["POSITION"] - _json(folder / "landmarks.json")["joints"]["head"]
        surfaces[base] = (skin, faces)
        fit = HEAD_FITS[base]
        heads.append(((skin - fit["offsetM"]) / fit["scale"])[faces])
    reference = perimeter_reference(heads)
    w, h = GROOM_MAPS["hair_albedo"]
    texels = tools.ktx_extract_raw_level(HAIR / "hair_albedo.ktx2", 0)
    alpha = np.frombuffer(texels, np.uint8).reshape(h, w, 4)[:, :, 3]
    for style in STYLES:
        doc = tools.read_glb(HAIR / f"{style}_{tier}.glb")
        attrs, faces, _ = tools.read_primitive(doc, "Body_Hair")
        extras = doc.data["meshes"][0]["extras"]
        p = attrs["POSITION"] - extras["clearance"]["sourceHeadM"]
        layout = extras["layout"]
        tags = layout["protectedStarts"]
        cards = faces[layout["capTriangleCount"] :]
        front = front_attachments(style, p, attrs, tags, alpha)
        report = perimeter_coverage(alpha, attrs, p, cards, tags, reference)
        assert report["ear"]["samples"] > 5000 and not any(r["misses"] for r in report.values())
        if style == STYLES[0]:
            # A surviving backing cap cannot substitute for the parting
            # after a bad mobile cut or a broken alpha stream.
            with pytest.raises(ValueError, match="Missing protected boundary"):
                front_attachments(style, p, attrs, {**tags, "seam": []}, alpha)
            x, y, z = p.T
            hole = (abs(x) < 0.036) & (y > 0.16) & (abs(z) < 0.04)
            hole[: layout["capVertexCount"]] = False
            clipped = {**attrs, "COLOR_0": attrs["COLOR_0"].copy()}
            clipped["COLOR_0"][hole, 3] = 0
            with pytest.raises(ValueError, match="Open crown"):
                perimeter_coverage(alpha, clipped, p, cards, tags, reference)
        if style == STYLES[3]:
            # Leave the cap, opposite side, and every triangle in place.
            # A clipped patch just over one ear must be a hard failure.
            x, y, z = p.T
            hole = (x > 0.06) & (abs(z) < 0.033) & (y > 0.080) & (y < 0.13)
            hole[: layout["capVertexCount"]] = False
            attrs["COLOR_0"] = attrs["COLOR_0"].copy()
            attrs["COLOR_0"][hole, 3] = 0
            with pytest.raises(ValueError, match="Open ear"):
                perimeter_coverage(alpha, attrs, p, cards, tags, reference)
        if style == STYLES[5]:
            # Independently project with NumPy. Lifting only the second
            # ring used to pass the check on transparent root vertices.
            start = tags["front_loc"][0]
            second = start + np.flatnonzero(attrs["TEXCOORD_0"][start:, 1] > 0.008)[0]
            assert second in front
            with pytest.raises(ValueError, match="Invisible front loc seating"):
                front_attachments(style, p, attrs, tags, np.zeros_like(alpha))
            for base, (skin, triangles) in surfaces.items():
                fit = HEAD_FITS[base]
                original = p[front] * fit["scale"] + fit["offsetM"]
                for lift in (0, 0.004):
                    points = original.copy()
                    points[front == second, 2] += lift
                    cage = bake_cage(points, skin, triangles, backend="numpy")
                    anchors = (skin[triangles[cage.tri_idx]] * cage.bary[:, :, None]).sum(1)
                    distances = 1000 * np.linalg.norm(points - anchors, axis=1)
                    if lift:
                        with pytest.raises(ValueError, match="front hairline standoff"):
                            check_standoff(distances, base)
                    else:
                        assert check_standoff(distances, base) <= 2.5


@pytest.mark.parametrize("base", BASES)
def test_shared_skin_follows_head_and_spring_pivots(delivery, tier, base):
    key = base.replace("-", "_")
    source = tools.read_glb(LIBRARY / "bases" / base / f"{key}_{tier}.glb")
    body = Skeleton.from_gltf(source)
    head = body.names.index("head")
    assert len(body.names) == 64
    pivot = body.rest[head, :3, 3]
    for style in STYLES:
        doc = tools.read_glb(HAIR / f"{style}_{tier}.glb")
        bind = bind_hair(doc, body, base)
        rig = bind.skeleton
        count = len(rig.names)
        assert count == 64 + len(doc.data["skins"][0]["joints"]) - 1 <= 94
        skin = bind.attributes
        np.testing.assert_allclose(np.linalg.norm(bind.bitangent, axis=1), 1, atol=1e-6)
        np.testing.assert_allclose((bind.bitangent * skin["NORMAL"]).sum(1), 0, atol=1e-6)
        fit = HEAD_FITS[base]
        strap = np.array([[0.058, 0.092, 0.034], [-0.071, 0.086, -0.035]])
        offset = doc.data["meshes"][0]["extras"]["clearance"]["foreheadOffsetM"]
        np.testing.assert_allclose(
            bind.socket(strap, offset), pivot + fit["offsetM"] + (strap + offset) * fit["scale"], atol=1e-10
        )
        joints, weights = skin["JOINTS_0"], skin["WEIGHTS_0"]
        assert set(np.unique(joints[weights > 0])) == {head, *range(64, count)}
        root = skin["TEXCOORD_0"][:, 1] < 0.008
        assert (joints[root, 0] == head).all() and np.all(weights[root, 0] == 1)
        p = skin["POSITION"]
        for v in (p, *(p + d for d in bind.morphs.values())):
            _aspect(v, bind.faces)
        # Every weighted bone must turn with the head, including the
        # spring offsets and delta vectors of the tucked poses.
        local = np.tile(np.eye(3), (count, 1, 1))
        local[head] = [[0.8, 0, 0.6], [0, 1, 0], [-0.6, 0, 0.8]]
        transform = rig.transforms(local)
        for v in (p, *(p + d for d in bind.morphs.values())):
            m = (transform[joints] * weights[..., None, None]).sum(1)
            moved = np.einsum("nij,nj->ni", m[:, :3, :3], v) + m[:, :3, 3]
            np.testing.assert_allclose(moved, pivot + (v - pivot) @ local[head].T, atol=2e-7, rtol=0)
        # The spring handles are never inserted in the shared palette.
        assert len(bind.spring_tips) * 3 == count - 64
        for start, end, radius in bind.capsules:
            axis = end - start
            points = np.vstack((rig.rest[64:, :3, 3], bind.spring_tips))
            t = ((points - start) @ axis / (axis @ axis)).clip(0, 1)
            clearance = np.linalg.norm(points - start - t[:, None] * axis, axis=1)
            assert clearance.min() > radius + 0.003 * bind.scale.min()


@pytest.mark.skipif(not shutil.which("ktx"), reason="KTX-Software is required for transcoding")
def test_graded_coverage_and_independent_strand_id(delivery):
    for name, (w, h) in GROOM_MAPS.items():
        path = HAIR / (name + ".ktx2")
        tools.ktx_validate(path)
        payload = path.read_bytes()
        assert struct.unpack_from("<II", payload, 20) == (w, h)
        (offset,) = struct.unpack_from("<I", payload, 48)
        assert payload[offset + 12] == 166
        assert payload[offset + 14] == (2 if name == "hair_albedo" else 1)
        pixels = np.frombuffer(tools.ktx_extract_raw_level(path, 0), np.uint8).reshape(h, w, 4)
        if name == "hair_albedo":
            mask = pixels[:, :, 3] >= HAIR_CUTOFF * 255
            lanes = mask.reshape(h, 6, -1).mean((0, 2))
            assert np.all(np.diff(lanes) < -0.03)
            assert 0.66 < lanes[0] < 0.92 and lanes[-1] < 0.13
            for level in range(1, 7):
                mip = np.frombuffer(tools.ktx_extract_raw_level(path, level), np.uint8)[3::4]
                assert abs((mip >= HAIR_CUTOFF * 255).mean() - mask.mean()) < 0.015
        elif name == "hair_depth":
            assert pixels[:, :, :3].std((0, 1)).min() > 20
            assert abs(np.corrcoef(pixels[:, :, :3].reshape(-1, 3).T)[2, :2]).max() < 0.75
        else:
            flow = pixels[:, :, :2].astype(float) / 127.5 - 1
            assert flow[:, :, 0].std() > 0.03 and flow[:, :, 1].mean() > 0.9


@pytest.mark.skipif(not shutil.which("ktx"), reason="KTX-Software is required for transcoding")
def test_clear_visor_window_and_tint_channels(delivery, tier, tmp_path):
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


def _check_spring_clearance(static, moving, radii):
    """Find a separating plane for every pair of overlapping motion boxes.

    Project the decoded travel spheres directly. A fixed face and a moving
    face must have disjoint intervals on at least one axis, including the
    full swing of every joint that can influence the moving triangle.
    """
    index = TriangleIndex(np.concatenate((moving - radii[..., None], moving + radii[..., None]), 1))
    for i, j in index.pairs(static.min(1), static.max(1)):
        a, b, r = static[i], moving[j], radii[j]
        ea, eb = np.roll(a, -1, axis=1) - a, np.roll(b, -1, axis=1) - b
        axes = [np.cross(ea[:, 0], ea[:, 1]), np.cross(eb[:, 0], eb[:, 1])]
        axes.extend(np.cross(ea[:, u], eb[:, v]) for u in range(3) for v in range(3))
        pending = np.arange(len(i))
        for axis in axes:
            direction = axis[pending]
            fixed = np.einsum("ijk,ik->ij", a[pending], direction)
            centers = np.einsum("ijk,ik->ij", b[pending], direction)
            spread = np.linalg.norm(direction, axis=1)[:, None] * r[pending]
            intersects = ((centers - spread).min(1) <= fixed.max(1)) & (
                (centers + spread).max(1) >= fixed.min(1)
            )
            pending = pending[intersects]
            if not len(pending):
                break
        assert not len(pending), f"Unconstrained spring travel at {b[pending[0]].mean(0)}"


def test_spring_clearance_rejects_motion_through_a_parallel_surface():
    face = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], float)
    overhead = face + [0, 0, 0.001]
    _check_spring_clearance(face, overhead, np.full((1, 3), 0.0009))
    with pytest.raises(AssertionError, match="Unconstrained spring"):
        _check_spring_clearance(face, overhead, np.array([[0, 0, 0.0011]]))


def test_equipped_springs_stay_clear_of_gear_head_and_shoulders(delivery, tier):
    def triangles(doc, mesh):
        a, faces, _ = tools.read_primitive(doc, mesh)
        return a["POSITION"].astype(float)[faces]

    helmet = tools.read_glb(HELMET / f"explorer_helmet_{tier}.glb")
    strap = tools.read_glb(GOGGLES / f"forehead_goggles_{tier}.glb")
    shell = np.vstack([triangles(helmet, name) for name in ("Helmet_Shell", "Helmet_Visor")])
    band = triangles(strap, "Forehead_Goggles")
    body = []
    for base in BASES:
        folder = LIBRARY / "bases" / base
        avatar = tools.read_glb(folder / f"{base.replace('-', '_')}_{tier}.glb")
        pivot = _json(folder / "landmarks.json")["joints"]["head"]
        fit = HEAD_FITS[base]
        for key in ("Head", "Body"):
            body.append((triangles(avatar, key) - pivot - fit["offsetM"]) / fit["scale"])
    # Re-express a sphere in the more anisotropic of the two head frames.
    stretch = max(max(f["scale"]) / min(f["scale"]) for f in HEAD_FITS.values())
    for style in STYLES:
        doc = tools.read_glb(HAIR / f"{style}_{tier}.glb")
        attrs, faces, deltas = tools.read_primitive(doc, "Body_Hair")
        clear = doc.data["meshes"][0]["extras"]["clearance"]
        for name, obstacles in (
            ("rest", body),
            ("hatTuck", [*body, shell]),
            ("goggleTuck", [*body, band + clear["foreheadOffsetM"]]),
        ):
            xyz = attrs["POSITION"].astype(float) + deltas.get(name, 0)
            travel = stretch * _spring_travel(doc, attrs, xyz)
            assert travel.max() > 0.001
            active = faces[(travel[faces] > 0).any(1)]
            position = xyz - clear["sourceHeadM"]
            _check_spring_clearance(np.vstack(obstacles), position[active], travel[active])


def _assert_separated(a, b, gap, error):
    """Separate facial trait and expression bounds from a fixed helmet or strap."""

    def dot(x, y):
        return (x * y).sum(axis=-1)

    def narrow(p, d, q):
        v = p.mean(1) - q.mean(1)
        for _ in range(96):
            axis = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-15)
            x = p - np.sign(axis[:, None]) * d
            row = np.arange(len(axis))
            closest = x[row, dot(x, axis[:, None]).argmin(1)]
            farthest = q[row, dot(q, axis[:, None]).argmax(1)]
            corner = closest - farthest
            keep = dot(corner, axis) <= gap
            if not keep.any():
                return
            p, d, q, v, corner = (item[keep] for item in (p, d, q, v, corner))
            step = corner - v
            factor = -dot(v, step) / np.maximum(dot(step, step), 1e-24)
            v += step * factor.clip(0, 1)[:, None]
        pytest.fail(f"Could not prove {gap * 1000:.2f} mm clearance near {q[0].mean(0)}")

    delta = np.broadcast_to(error, a.shape)
    index = TriangleIndex(b)
    for i, j in index.pairs((a - delta).min(1) - gap, (a + delta).max(1) + gap):
        narrow(a[i], delta[i], b[j])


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


def test_rigid_mounts_and_extreme_clearance(delivery, tier):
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

    # Rigid wearables must remain strictly clear across both modular bases under
    # one-hot modular facial traits and ARKit-52 expression bounds.
    clear = _json(HAIR / "manifest.json")["metadata"]["stylesClearance"][STYLES[0]]
    for base in BASES:
        base_dir = LIBRARY / "bases" / base
        stem = base.replace("-", "_")
        pivot = np.asarray(_json(base_dir / "landmarks.json")["joints"]["head"])
        fit = meta["headFits"][base]
        hero = tools.read_glb(base_dir / f"{stem}_{tier}.glb")
        head = next(i for i, n in enumerate(hero.data["nodes"]) if n.get("name") == "head")
        np.testing.assert_allclose(hierarchy(hero.data["nodes"])[1][head, :3, 3], pivot, atol=1e-6, rtol=0)
        attrs, faces, morphs = tools.read_primitive(hero, "Head")
        basis = read_trait_basis(base_dir / f"{stem}_traits_{tier}.bin")
        assert len(morphs) == 52 and len(MODULAR_FACE_TRAITS) == 17
        zeros = np.zeros_like(attrs["POSITION"], dtype=float)
        groups = {}
        for key in MODULAR_FACE_TRAITS:
            groups.setdefault(key.split("_", 1)[0], [zeros]).append(
                basis.traits[key].meshes["Head"].astype(float)
            )
        lo = sum(np.minimum.reduce(deltas) for deltas in groups.values())
        hi = sum(np.maximum.reduce(deltas) for deltas in groups.values())
        expressions = np.asarray(list(morphs.values()), float)
        center = (attrs["POSITION"] - pivot + 0.5 * (lo + hi) + 0.5 * expressions.sum(0))[faces]
        uncertainty = (0.5 * (hi - lo) + 0.5 * abs(expressions).sum(0))[faces]
        fitted_casing = casing * fit["scale"] + fit["offsetM"]
        fitted_goggles = (goggles + clear["foreheadOffsetM"]) * fit["scale"] + fit["offsetM"]
        _assert_separated(center, fitted_casing, 0.001, uncertainty)
        _assert_separated(center, fitted_goggles, 0, uncertainty)
