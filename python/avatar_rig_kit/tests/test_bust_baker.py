"""Release and regression gates for the two public stylized bust deliveries."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from avatar_rig_kit import asset_library
from avatar_rig_kit import bust_baker as baker
from avatar_rig_kit._gltf import hierarchy
from jsonschema import Draft202012Validator
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
CONTRACTS = ROOT / "contracts"
SCHEMA = json.loads((CONTRACTS / "tutor-bust.schema.json").read_text())
ARKIT = json.loads((CONTRACTS / "arkit52.json").read_text())["channels"]
CLIPS = [
    "idle",
    "talk",
    "talk_ask",
    "explain",
    "listen_think",
    "nod",
    "shake_no",
    "think",
    "shrug",
    "surprised",
    "wave",
]
PARENTS = {
    "hips": "root",
    "spine": "hips",
    "chest": "spine",
    "upperChest": "chest",
    "neck": "upperChest",
    "head": "neck",
    "leftEye": "head",
    "rightEye": "head",
    "leftShoulder": "upperChest",
    "rightShoulder": "upperChest",
    "leftUpperArm": "leftShoulder",
    "rightUpperArm": "rightShoulder",
}
RELEASES = {
    "neko-scholar-bust": ("neko_scholar_bust.glb", "neko-scholar", 3417, 4_500_000),
    "stylized-human-bust": ("stylized_human_bust.glb", "protagonist-masculine", 4829, 5_000_000),
}


@pytest.fixture(scope="module", params=RELEASES)
def release(request):
    key = request.param
    library = asset_library.resolve_foundry_assets_dir()
    folder = library / "tutors" / key
    filename, base, vertices, limit = RELEASES[key]
    manifest_path = folder / "manifest.json"
    if not manifest_path.is_file():
        pytest.skip(f"Missing tutor manifest {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    report_path = folder / "qa_report.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else None
    return key, folder / filename, base, vertices, limit, manifest, report


@pytest.fixture(scope="module")
def delivery(release):
    key, path, *_, manifest, report = release
    if not path.is_file():
        pytest.skip(f"Cached tutor GLB is not present: {path.name}")
    if report is None:
        pytest.skip(f"Local diagnostic qa_report.json is not present for {key}")
    doc = baker.read_glb(path)
    return baker.PORTRAITS[key], path, doc, manifest, report


def test_manifest_contract_and_report(release):
    key, path, base, vertices, limit, manifest, report = release
    Draft202012Validator.check_schema(SCHEMA)
    Draft202012Validator(SCHEMA).validate(manifest)
    assert manifest["id"] == key
    assert manifest["glbUrl"] == path.name
    assert manifest["style"] == "stylized"
    assert manifest["privacyZone"] == "public_asset"
    expected_crown = 1.6 if key == "neko-scholar-bust" else 1.7653
    assert manifest["framing"]["crownHeightM"] == pytest.approx(expected_crown, abs=1e-4)
    assert manifest["framing"]["crownHeightM"] > manifest["framing"]["eyeHeightM"]
    assert manifest["framing"]["supportsCatExtras"] is key.startswith("neko")
    geo = manifest["geometry"]
    assert geo["headVertices"] == vertices <= 7000
    assert geo["morphTargetCount"] == len(ARKIT) == 52
    assert geo["bodyBustMorphs"] == 0
    assert geo["morphVramMiB"] == vertices * 52 * 16 / 2**20 <= 5.8
    assert geo["glbSizeMB"] <= limit / 1e6
    assert geo["sceneVramBudgetMB"] <= 22
    assert geo["hasHairCards"] is key.startswith("stylized")
    assert manifest["clips"] == CLIPS
    assert set(PARENTS) | {"root"} <= set(manifest["rig"]["bones"])
    assert manifest["rig"]["hasGazeJoints"]
    assert manifest["materials"] == {
        "skinShader": "avatar",
        "eyeShader": "avatar",
        "hairShader": "avatar-hair" if geo["hasHairCards"] else "pbr",
        "defaultHairAlphaMode": "mask" if geo["hasHairCards"] else "opaque",
    }
    if report is not None:
        assert manifest["id"] == report["id"]
        assert manifest["sha256"] == report["sha256"]
        for field, value in report["framing"].items():
            assert manifest["framing"][field] == value
        assert report["sources"]["desktop"]["path"].startswith(f"bases/{base}/")
        assert geo["glbSizeMB"] == report["glbBytes"] / 1e6 <= limit / 1e6
        assert geo["sceneVramBudgetMB"] == report["sceneVram"]["totalBytes"] / 1e6 <= 22


def test_glb_bytes_sha_and_fresh_pack_verification(delivery):
    p, path, doc, manifest, report = delivery
    raw = path.read_bytes()
    assert struct.unpack_from("<4sII", raw) == (b"glTF", 2, len(raw))
    assert hashlib.sha256(raw).hexdigest() == manifest["sha256"]
    assert len(raw) == report["glbBytes"] <= RELEASES[p.id][3]
    verified = baker.verify_glb(path, p)
    assert verified == report["verifyGlbFile"]
    assert verified["ok"] and not verified["warnings"] and not verified["errors"]
    assert verified["hasMeshopt"] and verified["hasBasisu"]
    assert {"EXT_meshopt_compression", "KHR_texture_basisu"} <= set(doc.data["extensionsRequired"])
    assert {"VRMC_vrm", "VRMC_springBone", "VRMC_node_constraint"} <= set(doc.data["extensionsUsed"])
    assert verified["vrm"]["hasVrmCore"] and not verified["vrm"]["invalidNodeReferences"]
    assert verified["geometry"]["maxWeightsPerVertex"] <= 4
    assert all("uri" not in x for x in doc.data["images"] + doc.data["buffers"])


def test_split_geometry_and_non_degenerate_distinct_morphs(delivery):
    p, _, doc, manifest, report = delivery
    meshes = {m["name"]: m for m in doc.data["meshes"]}
    assert set(meshes) == (
        {"Head", "Body_Bust", "Ears_Tail"} if p.cat else {"Head", "Body_Bust", "Scalp", "Cards"}
    )
    extras = ["earTwitchLeft", "earTwitchRight", "earFlatten", "tailWagLeft", "tailWagRight"]
    assert report["extraMorphs"] == ({"Ears_Tail": extras} if p.cat else {})
    for name, mesh in meshes.items():
        (prim,) = mesh["primitives"]
        expected = {"Head": ARKIT, "Ears_Tail": extras}.get(name, [])
        assert mesh.get("extras", {}).get("targetNames", []) == expected
        assert len(mesh.get("weights", [])) == len(prim.get("targets", [])) == len(expected)
        attrs, faces, deltas = baker.primitive(doc, name)
        xyz = attrs["POSITION"]
        assert 0 <= faces.min() <= faces.max() < len(xyz)
        assert all(np.isfinite(a).all() for a in attrs.values())
        if name == "Head":
            assert len(xyz) == manifest["geometry"]["headVertices"]
        for target in prim.get("targets", []):
            assert set(target) == {"POSITION"}
            acc = doc.accessors[target["POSITION"]]
            assert acc["type"] == "VEC3" and acc["componentType"] == 5126
            assert 0 < acc["sparse"]["count"] < acc["count"] == len(xyz)
        assert len({d.tobytes() for d in deltas.values()}) == len(expected)
        for d in deltas.values():
            assert np.isfinite(d).all() and np.linalg.norm(d, axis=1).max() > 0.00025
        if name == "Head":
            # A gain change on the same deformation must not count as a new key.
            vectors = np.stack([v.ravel() for v in deltas.values()]).astype(float)
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            assert (vectors @ vectors.T - np.eye(len(ARKIT))).max() < 0.999
        if name == "Ears_Tail":
            for k, d in deltas.items():
                active = np.linalg.norm(d, axis=1) > 0.00001
                if k.startswith("ear"):
                    assert np.all(xyz[active, 1] > 1.46)
                else:
                    assert np.all(xyz[active, 1] < 1.46)
                if k.endswith("Left"):
                    assert np.mean(d[active, 0]) > 0
                if k.endswith("Right"):
                    assert np.mean(d[active, 0]) < 0


def test_desktop_head_identity_and_uv_block_fidelity(delivery):
    p, _, doc, _, report = delivery
    try:
        desktop = asset_library.resolve_asset_file(RELEASES[p.id][1], "runtime_glb", tier="desktop")
    except FileNotFoundError:
        pytest.skip(f"Cached base desktop GLB is not present for {RELEASES[p.id][1]}")
    if hashlib.sha256(desktop.read_bytes()).hexdigest() != report["sources"]["desktop"]["sha256"]:
        pytest.skip(f"{p.id} was baked from an earlier {RELEASES[p.id][1]} revision")
    source = baker.read_glb(desktop)
    orig, _, shapes = baker.primitive(source, "Head")
    actual, _, deltas = baker.primitive(doc, "Head")
    for attr in ("POSITION", "NORMAL"):
        np.testing.assert_array_equal(actual[attr], orig[attr])
    for k in ARKIT:
        np.testing.assert_array_equal(shapes[k], deltas[k])
    if not p.cat:
        return
    np.testing.assert_array_equal(actual["TEXCOORD_0"], orig["TEXCOORD_0"])
    assert baker._image_bytes(source, 1) == baker._image_bytes(doc, 1)
    mask = baker._atlas_mask(doc, (2048, 2048))
    for i in (0, 2):
        src, out = baker._image_bytes(source, i), baker._image_bytes(doc, i)
        for level in range(12):
            blocks = []
            for tex in (src, out):
                offset, length, unpacked = struct.unpack_from("<3Q", tex, 80 + 24 * level)
                data = baker._zstd(tex[offset : offset + length], False)
                assert len(data) == unpacked
                blocks.append(np.frombuffer(data, dtype="V16"))
            if level <= 5:
                side = 2048 >> level
                live = baker._gutter(mask, level).reshape(side // 4, 4, side // 4, 4).any((1, 3)).ravel()
                blocks = [block[live] for block in blocks]
            np.testing.assert_array_equal(*blocks)


def test_upper_body_bind_gaze_and_springs(delivery):
    p, _, doc, manifest, _ = delivery
    nodes = doc.data["nodes"]
    (skin,) = doc.data["skins"]
    names = [nodes[i]["name"] for i in skin["joints"]]
    assert names == manifest["rig"]["bones"] and len(set(names)) == len(names)
    assert not any(part in k.lower() for k in names for part in ("leg", "foot", "hand", "toe", "lowerarm"))
    assert nodes[skin["skeleton"]]["name"] == "root"
    parents, bind = hierarchy(nodes)
    inv = doc.array(skin["inverseBindMatrices"])
    np.testing.assert_allclose(bind[skin["joints"]] @ inv, np.tile(np.eye(4), (len(inv), 1, 1)), atol=1e-6)
    ext = doc.data["extensions"]
    vrm = ext["VRMC_vrm"]["humanoid"]["humanBones"]
    for name, parent in PARENTS.items():
        i = vrm[name]["node"]
        assert nodes[i]["name"] == name and nodes[parents[i]]["name"] == parent
    eyes = [bind[vrm[k]["node"]][:3, 3] for k in ("leftEye", "rightEye")]
    assert eyes[0][0] > 0 > eyes[1][0]
    assert manifest["framing"]["eyeHeightM"] == pytest.approx((eyes[0][1] + eyes[1][1]) / 2, abs=1e-8)
    weights = Counter()
    for mesh in doc.data["meshes"]:
        attrs, _, _ = baker.primitive(doc, mesh["name"])
        j, w = attrs["JOINTS_0"], attrs["WEIGHTS_0"]
        assert j.max() < len(names) and j.shape == w.shape == (len(attrs["POSITION"]), 4)
        assert not j[w == 0].any()
        assert w.min() >= 0 and w.max() <= 1
        np.testing.assert_allclose(w.sum(axis=1), 1, atol=1e-6)
        for i in range(4):
            for k in range(i):
                assert not np.any((j[:, k] == j[:, i]) & (w[:, i] > 0) & (w[:, k] > 0))
        weights.update({names[i]: v for i, v in enumerate(np.bincount(j.ravel(), weights=w.ravel()))})
    for side in ("left", "right"):
        assert weights[side + "Eye"] > 0
        twist = side + "UpperArmTwist"
        roll = nodes[skin["joints"][names.index(twist)]]["extensions"]["VRMC_node_constraint"]["constraint"][
            "roll"
        ]
        assert nodes[roll["source"]]["name"] == side + "UpperArm"
        assert 0 < roll["weight"] <= 1 and weights[twist] > 0
    springs = ext["VRMC_springBone"]["springs"]
    assert [s["name"] for s in springs] == manifest["rig"]["springBoneChains"]
    expected = {
        "leftEar",
        "rightEar",
        "leftHair",
        "rightHair",
        "leftCapelet",
        "rightCapelet",
        "Scarf",
        "tail",
    }
    assert set(manifest["rig"]["springBoneChains"]) == (
        expected if p.cat else {"Fringe", "Sweep", "Nape", "Temple"}
    )
    for spring in springs:
        joints = [j["node"] for j in spring["joints"]]
        assert len(joints) >= 2
        for a, b in pairwise(joints):
            assert a == parents[b] and weights[nodes[a]["name"]] > 0
        for index in spring.get("colliderGroups", ()):
            for c in ext["VRMC_springBone"]["colliderGroups"][index]["colliders"]:
                assert ext["VRMC_springBone"]["colliders"][c]["node"] in skin["joints"]


def test_upper_body_study_tracks_and_all_clip_framing(delivery):
    p, _, doc, manifest, report = delivery
    assert [a["name"] for a in doc.data["animations"]] == CLIPS
    assert report["retainedClips"] == (CLIPS if p.cat else [])
    assert report["controlRigClips"] == ([] if p.cat else CLIPS)
    permitted = set(PARENTS) - {"hips", "leftEye", "rightEye"}
    visited = set()
    for clip in doc.data["animations"]:
        curves = {}
        for channel in clip["channels"]:
            target = channel["target"]
            joint = doc.data["nodes"][target["node"]]["name"]
            assert target["path"] == "rotation" and joint in permitted and joint not in curves
            sampler = clip["samplers"][channel["sampler"]]
            assert sampler.get("interpolation", "LINEAR") == "LINEAR"
            ts, q = doc.array(sampler["input"]), doc.array(sampler["output"])
            assert ts[0] == 0 and 0 < ts[-1] <= 10 and (np.diff(ts) > 0).all()
            assert q.shape == (len(ts), 4)
            np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1, atol=1e-5)
            np.testing.assert_allclose(q[0], q[-1], atol=1e-6)
            curves[joint] = q
        assert {"head", "upperChest", "leftUpperArm", "rightUpperArm"} <= set(curves)
        if not p.cat:
            assert set(curves) == permitted
            for joint in ("neck", "chest", "upperChest"):
                assert np.ptp(curves[joint], axis=0).max() > 1e-5
        assert np.ptp(curves["head"], axis=0).max() > 0.001
        visited.add(curves["head"].tobytes())
    assert len(visited) == len(CLIPS)
    assert baker.framing(doc, p) == pytest.approx(manifest["framing"])
    for clip, measured in baker._motion_qa(doc, p).items():
        assert measured["minCrownClearanceM"] > 0.005 and measured["minCapClearanceM"] > 0.005
        assert measured == pytest.approx(report["clipClearance30Hz"][clip], abs=1e-7)


def test_crop_has_closed_rims_and_no_lower_body(delivery):
    p, _, doc, _, report = delivery
    attrs, triangles, morphs = baker.primitive(doc, "Body_Bust")
    xyz = attrs["POSITION"]
    assert not morphs
    assert xyz[:, 1].min() == pytest.approx(p.waist)
    assert np.abs(xyz[:, 0]).max() == pytest.approx(p.sleeve)
    for axis, plane, name in [
        (0, p.sleeve, "leftUpperArm"),
        (0, -p.sleeve, "rightUpperArm"),
        (1, p.waist, "torso"),
    ]:
        rim = np.abs(xyz[:, axis] - plane) < 1e-6
        # Every copy at a UV seam or normal break must remain coincident
        # under motion, including where a cap meets more than one panel.
        palette = {}
        for i in np.flatnonzero(rim):
            weights = np.bincount(
                attrs["JOINTS_0"][i], weights=attrs["WEIGHTS_0"][i], minlength=len(doc.data["nodes"])
            )
            np.testing.assert_array_equal(palette.setdefault(tuple(xyz[i]), weights), weights)
        counts = Counter()
        for f in triangles[rim[triangles].sum(1) == 2]:
            a, b = xyz[f[rim[f]]]
            counts[tuple(sorted((tuple(a), tuple(b))))] += 1
        assert len(counts) >= report["cuts"][name]["cutEdges"] > 20
        # Each cut edge is shared by side and cap. An open coat lapel has
        # one additional edge where the hem returns into the lining.
        assert sum(c == 2 for c in counts.values()) == report["cuts"][name]["cutEdges"]
        assert sum(c == 1 for c in counts.values()) < report["cuts"][name]["contours"]


def test_embedded_ktx_color_space_and_hair_maps(delivery):
    p, path, doc, _, report = delivery
    assert baker._validate_ktx(path) == []
    images = doc.data["images"]
    assert report["pack"]["ktxValidated"] == len(images)
    names = []
    for i, img in enumerate(images):
        assert img["mimeType"] == "image/ktx2"
        name = img["name"]
        names.append(name)
        raw = baker._image_bytes(doc, i)
        assert raw[:12] == b"\xabKTX 20\xbb\r\n\x1a\n"
        width, height = struct.unpack_from("<2I", raw, 20)
        levels, scheme, dfd = struct.unpack_from("<3I", raw, 40)
        assert levels == 1 + int(math.log2(max(width, height)))
        if name in {"Albedo", "Normal", "ORM"}:
            assert (width, height) == ((2048, 2048) if p.cat else (2048, 1536))
        elif name == "Cards_ColorAlpha":
            assert (width, height) == (1024, 1024)
        # colorModel, colorPrimaries, transferFunction. Neither encoding permits HDR.
        color = name in ("Albedo", "Scalp_Color", "Cards_ColorAlpha")
        assert (scheme, *raw[dfd + 12 : dfd + 15]) == ((1, 163, 1, 2) if color else (2, 166, 0, 1))
    assert set(names) >= {"Albedo", "Normal", "ORM"}

    def slot(ref):
        tex = doc.data["textures"][ref["index"]]
        return names[tex["extensions"]["KHR_texture_basisu"]["source"]]

    material = doc.data["materials"][0]
    pbr = material["pbrMetallicRoughness"]
    assert slot(material["normalTexture"]) == "Normal"
    assert slot(pbr["baseColorTexture"]) == "Albedo"
    assert slot(pbr["metallicRoughnessTexture"]) == "ORM"
    if p.cat:
        assert len(images) == 3
        return
    assert report["sources"]["hair"]["path"].startswith("wearables/")
    scalp, cards = doc.data["materials"][1:]
    assert cards["alphaMode"] == "MASK" and 0 < cards["alphaCutoff"] < 1 and cards["doubleSided"]
    assert slot(cards["pbrMetallicRoughness"]["baseColorTexture"]) == "Cards_ColorAlpha"
    assert slot(cards["normalTexture"]) == "Cards_Flow" and cards["normalTexture"]["scale"] == 0
    assert slot(cards["pbrMetallicRoughness"]["metallicRoughnessTexture"]) == "Cards_Depth"
    assert slot(cards["occlusionTexture"]) == "Cards_TintMask"
    assert slot(scalp["pbrMetallicRoughness"]["baseColorTexture"]) == "Scalp_Color"
    assert slot(scalp["occlusionTexture"]) == "Scalp_TintMask"
    attrs, _, _ = baker.primitive(doc, "Cards")
    assert np.linalg.norm(attrs["_PROXY_NORMAL"], axis=1).min() > 0.99
    assert attrs["POSITION"][:, 1].max() > report["framing"]["eyeHeightM"]


def test_memory_recomputed_from_packed_streams(delivery):
    _, _, doc, manifest, report = delivery
    sizes = report["sceneVram"]
    total_tex = 0
    for i in range(len(doc.data["images"])):
        raw = baker._image_bytes(doc, i)
        w, h = struct.unpack_from("<2I", raw, 20)
        (levels,) = struct.unpack_from("<I", raw, 40)
        for _ in range(levels):
            total_tex += ((w + 3) // 4) * ((h + 3) // 4) * 16
            w, h = max(1, w // 2), max(1, h // 2)
    assert sizes["textures8bppMipBytes"] == total_tex
    vertex_buffers = 0
    morphs = {}
    for mesh in doc.data["meshes"]:
        (prim,) = mesh["primitives"]
        attrs = prim["attributes"]
        for name, index in {**attrs, "indices": prim["indices"]}.items():
            acc = doc.accessors[index]
            view = doc.views[acc["bufferView"]]
            ext = view["extensions"]["EXT_meshopt_compression"]
            stride = 16 if name == "JOINTS_0" else ext["byteStride"]
            vertex_buffers += 4 * math.ceil(acc["count"] * stride / 4)
        vertices = doc.accessors[attrs["POSITION"]]["count"]
        morphs[mesh["name"]] = vertices * 16 * len(prim.get("targets", []))
    assert sizes["verticesAndIndicesBytes"] == vertex_buffers
    assert sizes["morphBytesByMesh"] == morphs
    assert sum(morphs.values()) == sizes["denseMorphBytes"]
    joints = len(doc.data["skins"][0]["joints"])
    texels = (4 * math.ceil(math.sqrt(4 * joints) / 4)) ** 2
    skin = 64 * joints + texels * 16 * len(morphs)
    assert skin == sizes["skinBytes"]
    total = total_tex + vertex_buffers + sum(morphs.values()) + skin + 256 * 1024
    assert total == sizes["totalBytes"] <= 22_000_000
    assert manifest["geometry"]["sceneVramBudgetMB"] == total / 1_000_000


def test_seal_rays_positive_controls_and_shape_qa(release):
    *_, report = release
    if report is None:
        pytest.skip("Local diagnostic qa_report.json is not present")
    assert report["ok"] and report["desktopHeadAndDeltasExact"]
    face = report["face3d_qa"]
    assert all(face["checks"].values())
    assert set(face["metrics"]["key_stats"]) == set(ARKIT)
    for entry in face["metrics"]["key_stats"].values():
        assert entry["moved_verts"] > 0 and 0.25 <= entry["max_mm"] <= 65
    assert face["metrics"]["neutral_mouth_open"]["center_mm"] == 0
    assert face["metrics"]["jawopen_mouth_open"]["center_mm"] >= 10
    scan = report["sealScan"]
    assert scan["ok"] and scan["rays"] > 6_000_000 and scan["rayPitchM"] <= 0.00005
    assert scan["missedRays"] == 0
    if scan["closedLidRimContacts"]:
        assert scan["lidBevelTriangles"] and scan["minClosedRimWeight"] > 0.95
    samples = scan["samples"]
    assert min(samples["open"].values()) > 500
    assert samples["both"] == {"leftEye": 0, "rightEye": 0, "mouth": 0}
    assert samples["neutral"]["mouth"] == 0
    for side, other in (("left", "right"), ("right", "left")):
        assert samples[side][side + "Eye"] == samples[side]["mouth"] == 0
        assert samples[side][other + "Eye"] > 500


def test_eight_view_studio_sheet(delivery):
    p, path, _, _, report = delivery
    render = report["render"]
    sheet = path.parent / "qa_sheet.png"
    if not sheet.is_file():
        archived = ROOT / "assets-sources/tutors" / p.id / "qa_sheet.png"
        if archived.is_file():
            sheet = archived
        else:
            pytest.skip("QA sheet PNG pruned from assets-library/")
    assert render["engine"] == "CYCLES"
    assert hashlib.sha256(sheet.read_bytes()).hexdigest() == render["sha256"]
    assert [v["label"] for v in render["views"]] == [
        "Front",
        "3/4 Left",
        "3/4 Right",
        "Profile",
        "Smile",
        "Blink",
        "Jaw Open / Talk",
        "Surprised",
    ]
    assert [v["yawDeg"] for v in render["views"][:4]] == [0, 35, -35, 90]
    assert [v["clip"] for v in render["views"][4:]] == ["wave", "idle", "talk_ask", "surprised"]
    if p.cat:
        assert render["views"][-1]["weights"]["earFlatten"] > 0
    with Image.open(sheet) as image:
        assert image.format == "PNG"
        assert image.size == (render["width"], render["height"])
        assert image.width > 2500 and image.height > 1500
        pix = np.asarray(image.convert("RGB"))
        seen = set()
        for y in (image.height // 3, 3 * image.height // 4):
            for x in range(image.width // 8, image.width, image.width // 4):
                tile = pix[y - 190 : y + 190, x - 190 : x + 190]
                assert tile.std() > 12
                seen.add(hashlib.sha256(tile.tobytes()).hexdigest())
        assert len(seen) == 8


def test_rotation_thinning_preserves_short_arc_and_subframe_timing():
    t = np.linspace(0, 2, 61, dtype=np.float32)
    phase = np.deg2rad(6 * np.sin(t * math.pi))
    q = np.column_stack([np.sin(phase), np.zeros((len(t), 2)), np.cos(phase)])
    times, values = baker._thin(t, q)
    assert times[0] == 0 and times[-1] == 2 and len(times) < len(t)
    recovered = baker._track(times, values, t)
    assert np.linalg.norm(q - recovered, axis=1).max() <= math.radians(0.02) / 2
    flipped = baker._track(np.array([0, 2]), np.array([q[0], -q[0]]), t)
    np.testing.assert_allclose(flipped, np.tile(q[0], (len(t), 1)))
    with pytest.raises(ValueError, match="sampler times"):
        baker._track(np.array([1, 1]), q[:2], t)


def test_canonical_face_and_production_allow_list():
    assert list(baker.ARKIT_NAMES) == ARKIT
    assert list(baker.STUDY_CLIPS) == CLIPS
    assert set(baker.PORTRAITS) == set(RELEASES)
    assert set(baker._BEATS) == set(CLIPS)
    hair_entry = asset_library.resolve_asset_entry(baker.DEFAULT_HAIR_ASSET, ROOT / "assets-library")
    assert any(
        f["role"] == baker.DEFAULT_HAIR_ROLE and f.get("tier") == "desktop" for f in hair_entry["files"]
    )
    for key, (filename, base, _, limit) in RELEASES.items():
        p = baker.PORTRAITS[key]
        assert (p.filename, p.base, p.limit) == (filename, base, limit)


def test_budget_and_encoding_regressions_are_blocked(delivery):
    p, path, doc, _, report = delivery
    verified = report["verifyGlbFile"]
    # A high-end device may use 8 bpp even for opaque ETC1S. Crossing the
    # limit at that rate must fail even if the 4 bpp estimate looks fine.
    inflated = {**verified, "vram": {**verified["vram"], "block8bppBytes": 22_000_000}}
    with pytest.raises(ValueError, match="scene memory"):
        baker._resident(doc, inflated)
    textures = list(verified["textures"])
    normal = next(i for i, t in enumerate(textures) if t["name"] == "Normal")
    textures[normal] = {**textures[normal], "ktx2": {**textures[normal]["ktx2"], "codec": "UASTC_HDR"}}
    with pytest.raises(ValueError, match="Invalid texture encoding"):
        baker._check_meshes(doc, p, {**verified, "textures": textures})
    head = {**verified["geometry"]["splitHead"], "morphVramMiB": 5.81}
    too_large = {**verified, "geometry": {**verified["geometry"], "splitHead": head}}
    with pytest.raises(ValueError, match="Split-Head budget"):
        baker._manifest(path, doc, p, too_large, report["sceneVram"])


def test_locomotion_and_missing_vrm_fail_even_with_an_ok_pack_flag(delivery, monkeypatch):
    p, path, _, _, report = delivery
    verified = report["verifyGlbFile"]
    invalid = {**verified, "animations": {"names": [*CLIPS, "walk"]}}
    monkeypatch.setattr(baker, "_pack_cli", lambda *_: invalid)
    with pytest.raises(ValueError, match="Study clip set"):
        baker.verify_glb(path, p)
    invalid = {**verified, "extensionsUsed": ["VRMC_vrm", "EXT_meshopt_compression"]}
    with pytest.raises(ValueError, match="Missing VRM"):
        baker.verify_glb(path, p)


def test_wave2_sources_and_body_hair_support(tmp_path):
    # Wave 2 catalog omits legacy rig_blend, split_blend, and vrm_core_glb.
    # Verify _sources resolves desktop runtime + Wave 2 hair cleanly and rejects -v1 IDs.
    import hashlib
    import json

    synth_root = tmp_path / "assets-library"
    hero_rel = "bases/protagonist-masculine/protagonist_masculine_desktop.glb"
    hair_rel = "wearables/protagonist-hair/hair_swept_part_desktop.glb"
    for rel, payload in ((hero_rel, b"glTF-synth-hero"), (hair_rel, b"glTF-synth-hair")):
        dst = synth_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(payload)

    def _entry(rel, payload, role):
        return {
            "role": role,
            "tier": "desktop",
            "path": rel,
            "sizeBytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }

    synth_catalog = {
        "schemaVersion": "1.0.0",
        "updatedAt": "2027-01-02T00:00:00Z",
        "assets": {
            baker.HUMAN.base: {
                "id": baker.HUMAN.base,
                "category": "base",
                "version": "1.0.0",
                "license": "CC-BY-4.0",
                "description": "Synthetic base fixture",
                "files": [_entry(hero_rel, b"glTF-synth-hero", "runtime_glb")],
            },
            baker.DEFAULT_HAIR_ASSET: {
                "id": baker.DEFAULT_HAIR_ASSET,
                "category": "wearable",
                "version": "1.0.0",
                "license": "CC-BY-4.0",
                "description": "Synthetic hair fixture",
                "files": [_entry(hair_rel, b"glTF-synth-hair", baker.DEFAULT_HAIR_ROLE)],
            },
        },
    }
    (synth_root / "catalog.json").write_text(json.dumps(synth_catalog), encoding="utf-8")
    synth_paths = baker._sources(baker.HUMAN, synth_root)
    assert synth_paths["desktop"] == (synth_root / hero_rel).resolve()
    assert synth_paths["hair"] == (synth_root / hair_rel).resolve()
    assert "labels" not in synth_paths and "raw" not in synth_paths

    lib = ROOT / "assets-library"
    hero_glb = lib / "bases/protagonist-masculine/protagonist_masculine_desktop.glb"
    hair_glb = lib / "wearables/protagonist-hair/hair_swept_part_desktop.glb"
    if hero_glb.is_file() and hair_glb.is_file():
        paths = baker._sources(baker.HUMAN, lib)
        assert paths["desktop"] == hero_glb.resolve()
        assert paths["hair"] == hair_glb.resolve()
        assert "labels" not in paths and "raw" not in paths
        for role in baker.HAIR_ROLES:
            selected = baker._sources(baker.HUMAN, lib, hair_role=role)
            assert selected["hair"].is_file()

    with pytest.raises(ValueError, match="-v1"):
        baker._sources(baker.HUMAN, lib, hair_asset="protagonist-hair-v1")

    legacy_portrait = baker.Portrait("demo-bust", "Demo", "protagonist-human-v1", 5_000_000, 1.1, 0.38)
    with pytest.raises(ValueError, match="-v1"):
        baker._sources(legacy_portrait, lib)

    # Verify _check_meshes accepts Wave 2 single-mesh Body_Hair with split Face/Body textures.
    from avatar_rig_kit._gltf import Document

    doc = Document()
    pos = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]], dtype=np.float32)
    nrm = np.tile([0.0, 0.0, 1.0], (3, 1)).astype(np.float32)
    idx = np.array([0, 1, 2], dtype=np.uint16)
    pos_acc = doc.add(pos, "VEC3", bounds=True)
    nrm_acc = doc.add(nrm, "VEC3")
    idx_acc = doc.add(idx, "SCALAR", 5123)
    head_targets = []
    for k in range(len(ARKIT)):
        delta = np.zeros_like(pos)
        delta[0, 1] = 0.001 + k * 0.0001
        head_targets.append({"POSITION": doc.add(delta, "VEC3", sparse=True, bounds=True)})
    doc.data["materials"] = [
        {"name": "Face"},
        {"name": "Body"},
        {"name": "Hair_Cards", "alphaMode": "MASK", "alphaCutoff": 0.35},
    ]
    doc.data["meshes"] = [
        {
            "name": "Head",
            "extras": {"targetNames": list(ARKIT)},
            "primitives": [
                {"attributes": {"POSITION": pos_acc}, "indices": idx_acc, "material": 0, "targets": head_targets}
            ],
        },
        {
            "name": "Body_Bust",
            "primitives": [{"attributes": {"POSITION": pos_acc}, "indices": idx_acc, "material": 1}],
        },
        {
            "name": "Body_Hair",
            "primitives": [
                {
                    "attributes": {"POSITION": pos_acc, "_PROXY_NORMAL": nrm_acc},
                    "indices": idx_acc,
                    "material": 2,
                }
            ],
        },
    ]
    verified = {
        "textures": [
            {
                "name": "desktop_head_color",
                "width": 1024,
                "height": 1024,
                "roles": ["color"],
                "ktx2": {"codec": "ETC1S", "transferName": "srgb", "levels": 11, "expectedLevels": 11},
            },
            {
                "name": "desktop_body_color",
                "width": 1024,
                "height": 1024,
                "roles": ["color"],
                "ktx2": {"codec": "ETC1S", "transferName": "srgb", "levels": 11, "expectedLevels": 11},
            },
            {
                "name": "hair_albedo",
                "width": 1024,
                "height": 1024,
                "roles": ["color"],
                "ktx2": {"codec": "ETC1S", "transferName": "srgb", "levels": 11, "expectedLevels": 11},
            },
        ]
    }
    baker._check_meshes(doc, baker.HUMAN, verified)

