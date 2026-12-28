"""Synthetic wire tests run without Blender. Integration tests read an optional local hm08 rig when present."""

from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest
from avatar_rig_kit import normalize_humanoid_rig as rig
from avatar_rig_kit._gltf import Document, hierarchy
from jsonschema import Draft202012Validator
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
SCHEMA = json.loads((ROOT / "contracts/humanoid-rig-v1.schema.json").read_text())
WIRE = SCHEMA["x-canonical-bones"]
ARKIT = json.loads((ROOT / "contracts/arkit52.json").read_text())["channels"]


def assert_contract(audit):
    assert audit["ok"], audit["errors"]
    contract = audit["rig"]
    Draft202012Validator(SCHEMA).validate(contract)
    assert set(WIRE["core54"]) <= set(contract["humanoidBones"])
    assert contract["twistBones"] == WIRE["defaultTwist4"]
    assert contract["sockets"] == WIRE["standardSockets"]
    assert audit["base_bones"] == 55
    assert audit["twist_bones"] == 4
    assert 59 <= audit["total_skin_joints"] <= 96
    assert audit["zero_roll"]
    assert audit["max_weights_per_vertex"] <= 4
    assert audit["max_weight_sum_error"] < 1e-5
    assert abs(audit["min_y"]) < 0.005 and abs(audit["center_x"]) < 0.01


def _pivot(name):
    spine = {
        "root": 0.0,
        "hips": 0.86,
        "spine": 0.95,
        "chest": 1.19,
        "upperChest": 1.32,
        "neck": 1.46,
        "head": 1.56,
        "jaw": 1.55,
    }
    if name in spine:
        return [0, spine[name], 0]
    if name.startswith("spring"):
        return [0, 1.61 - 0.01 * int(name[6:]), -0.1]
    sign = 1 if name.startswith("left") else -1
    part = name.removeprefix("left").removeprefix("right")
    if part in ("UpperLeg", "LowerLeg", "Foot", "Toes"):
        return [0.09 * sign, {"UpperLeg": 0.83, "LowerLeg": 0.45, "Foot": 0.08, "Toes": 0.03}[part], 0.02]
    if part == "Eye":
        return [0.032 * sign, 1.60, 0.085]
    x = {"Shoulder": 0.05, "UpperArm": 0.17, "LowerArm": 0.43, "Hand": 0.67}.get(part, 0.76)
    return [x * sign, 1.38, 0]


def source_rig(kind="vrm", *, extras=0, jaw=False, extra_weights=False, reversed_z=False):
    """Nontrivial source hierarchy with arbitrary world rolls and non-identity bind product."""
    reverse = {value: key for key, value in rig.RIG_MAPS[kind].items()}
    names = list(WIRE["core54"])
    if kind in ("game_engine", "mixamo"):
        names = [n for n in names if not n.endswith("Eye")]
    if kind in ("vrm", "game_engine"):
        names.insert(0, "root")
    if jaw:
        names.append("jaw")
    names.extend(f"spring{i}" for i in range(extras))
    doc = Document()
    nodes = doc.data["nodes"]
    src_shift = [0.32, -0.42, 0.05]
    world = []
    for i, name in enumerate(names):
        angle = (i + 1) * 0.124
        c, s = np.cos(angle), np.sin(angle)
        mat = np.eye(4)
        mat[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        mat[:3, 3] = np.array(_pivot(name)) * ([-1, 1, -1] if reversed_z else [1, 1, 1]) + src_shift
        parent = rig.PARENTS.get(name, "head" if name != "root" else None)
        if name.startswith("spring") and name != "spring0":
            parent = "spring" + str(int(name[6:]) - 1)
        if parent in names:
            index = names.index(parent)
            local = np.linalg.inv(world[index]) @ mat
            nodes[index].setdefault("children", []).append(i)
        else:
            local = mat
            doc.data["scenes"][0]["nodes"].append(i)
        nodes.append({"name": reverse.get(name, name), "matrix": local.T.ravel().tolist()})
        world.append(mat)
    bind_product = np.eye(4)
    bind_product[:3, 3] = src_shift
    if reversed_z:
        bind_product[0, 0] = bind_product[2, 2] = -1
    ibm = np.linalg.inv(world) @ bind_product
    doc.data["skins"].append({"joints": list(range(len(names))), "inverseBindMatrices": doc.add(ibm, "MAT4")})
    pos = [[0, 0, 0], [-0.10, 0.01, 0.1], [0.10, 0.01, 0.1], [0, 1.74, 0]]
    joint_names = ["leftFoot", "rightFoot", "leftFoot", "head"]
    for side, sign in (("left", 1), ("right", -1)):
        for x, n in ((0.22, "UpperArm"), (0.31, "UpperArm"), (0.48, "LowerArm"), (0.60, "LowerArm")):
            pos.append([sign * x, 1.38, 0.01])
            joint_names.append(side + n)
    joints = np.zeros((len(pos), 4), dtype=np.uint8)
    joints[:, 0] = [names.index(n) for n in joint_names]
    weights = np.zeros_like(joints)
    weights[:, 0] = 255
    attrs = {"POSITION": doc.add(pos, "VEC3", bounds=True)}
    if extra_weights:
        joints[5, 1:] = [names.index(n) for n in ("head", "spine", "neck")]
        weights[5] = [149, 39, 28, 22]
        extra_j = np.zeros_like(joints)
        extra_w = np.zeros_like(weights)
        extra_j[5, 0], extra_w[5, 0] = names.index("hips"), 17
        attrs["JOINTS_1"] = doc.add(extra_j, "VEC4", 5121)
        attrs["WEIGHTS_1"] = doc.add(extra_w, "VEC4", 5121)
        doc.accessors[attrs["WEIGHTS_1"]]["normalized"] = True
    attrs["JOINTS_0"] = doc.add(joints, "VEC4", 5121)
    attrs["WEIGHTS_0"] = doc.add(weights, "VEC4", 5121)
    doc.accessors[attrs["WEIGHTS_0"]]["normalized"] = True
    doc.data["meshes"].append({"name": "Test", "primitives": [{"attributes": attrs}]})
    doc.data["scenes"][0]["nodes"].append(len(nodes))
    nodes.append({"skin": 0, "mesh": 0})
    return doc, np.array(pos)


def _rest_points(doc):
    """Evaluate glTF linear blend skinning independently of the normalizer."""
    data = doc.data
    _, world = hierarchy(data["nodes"])
    skin = data["skins"][0]
    matrices = world[skin["joints"]] @ doc.array(skin["inverseBindMatrices"])
    a = data["meshes"][0]["primitives"][0]["attributes"]
    p, j, w = (doc.array(a[name]) for name in ("POSITION", "JOINTS_0", "WEIGHTS_0"))
    combined = np.einsum("vi,vijk->vjk", w, matrices[j])
    return (combined[:, :3, :3] @ p[..., None]).squeeze(-1) + combined[:, :3, 3]


def test_alias_tables_match_wire():
    assert list(rig.CORE_54) == WIRE["core54"]
    assert list(rig.TWIST_BONES) == WIRE["defaultTwist4"]
    assert rig.MIXAMO_TO_VRM_CORE["mixamorig:RightHandPinky3"] == "rightLittleDistal"
    assert rig.MIXAMO_TO_VRM_CORE["mixamorig:LeftHandThumb1"] == "leftThumbMetacarpal"
    assert rig.GAME_ENGINE_TO_VRM_CORE["thumb_01_l"] == "leftThumbMetacarpal"
    assert rig.DEFAULT_TO_VRM_CORE["root"] == "hips"
    assert rig.DEFAULT_TO_VRM_CORE["finger4-2.R"] == "rightRingIntermediate"


@pytest.mark.parametrize("kind", ["vrm", "game_engine", "default", "mixamo"])
@pytest.mark.parametrize("suffix", [".gltf", ".glb"])
def test_rotated_rig_lossless(tmp_path, kind, suffix):
    source = tmp_path / f"input{suffix}"
    output = tmp_path / "normalized.glb"
    doc, original = source_rig(kind, jaw=kind == "default", extra_weights=True)
    doc.write(source)
    stats = rig.normalize_glb(source, output)
    assert stats["source_rig"] == kind and stats["max_vertex_error"] < 1e-4
    assert_contract(stats)
    assert stats["total_skin_joints"] == (60 if kind == "default" else 59)
    assert stats["max_weights_per_vertex"] == 4
    assert len(stats["twist_weighted_vertices"]) == 4 and min(stats["twist_weighted_vertices"].values()) > 0
    baked = Document.read(output)
    original[:, 2] += 0.05
    np.testing.assert_allclose(_rest_points(baked), original, atol=1e-6)
    assert "JOINTS_1" not in baked.data["meshes"][0]["primitives"][0]["attributes"]
    assert_contract(rig.verify_vrm_core_glb(output))
    again = tmp_path / "again.glb"
    assert_contract(rig.normalize_glb(output, again))
    np.testing.assert_allclose(_rest_points(Document.read(again)), original, atol=1e-6)


def test_reverse_facing_and_multi_skin(tmp_path):
    doc, original = source_rig(reversed_z=True)
    doc.data["skins"].append(doc.data["skins"][0].copy())
    import copy

    doc.data["meshes"].append(copy.deepcopy(doc.data["meshes"][0]))
    doc.data["scenes"][0]["nodes"].append(len(doc.data["nodes"]))
    doc.data["nodes"].append({"skin": 1, "mesh": 1})
    details = rig.normalize_document(doc)
    assert details["yaw_180"] is True
    assert_contract(rig.audit_document(doc))
    original[:, 2] -= 0.05
    np.testing.assert_allclose(_rest_points(doc), original, atol=1e-6)
    assert doc.data["skins"][0]["joints"] == doc.data["skins"][1]["joints"]


def test_spring_colliders_and_joint_cap():
    doc, _ = source_rig(extras=37)
    colliders = [
        {"node": "head", "shape": {"sphere": {"offset": [0, 0, 0], "radius": 0.10}}},
        {"node": "chest", "shape": {"capsule": {"offset": [0, 0, 0], "tail": [0, 0.10, 0], "radius": 0.12}}},
    ]
    chain = {"name": "Braid", "joints": ["spring0", "spring1"], "stiffness": 1.0, "dragForce": 0.3}
    rig.normalize_document(doc, spring_chains=[chain], colliders=colliders)
    audit = rig.audit_document(doc)
    assert_contract(audit)
    assert audit["total_skin_joints"] == 96
    assert audit["rig"]["springBoneChains"] == [chain]
    doc.data["extensions"]["VRMC_springBone"]["colliders"][0]["shape"]["sphere"]["radius"] = -1
    assert not rig.audit_document(doc)["ok"]
    with pytest.raises(ValueError, match="96"):
        rig.normalize_document(source_rig(extras=38)[0])


def test_interleaved_and_sparse_accessors():
    doc = Document()
    view = doc.view(struct.pack("<8f", 1, 2, 3, 99, 4, 5, 6, 99))
    doc.views[view]["byteStride"] = 16
    doc.accessors.append({"bufferView": view, "componentType": 5126, "count": 2, "type": "VEC3"})
    np.testing.assert_array_equal(doc.array(0), [[1, 2, 3], [4, 5, 6]])
    values = np.array([[0, 0, 0], [0, 0.125, 0], [0.5, 0, -0.75]])
    idx = doc.add(values, "VEC3", sparse=True, bounds=True)
    np.testing.assert_array_equal(doc.array(idx), values)
    sp = doc.accessors[idx]["sparse"]
    offset = doc.views[sp["indices"]["bufferView"]]["byteOffset"]
    struct.pack_into("<HH", doc.binary, offset, 2, 1)
    with pytest.raises(ValueError, match="strictly increasing"):
        doc.array(idx)


@pytest.mark.parametrize(
    "damage",
    [
        "rotation",
        "roll",
        "missing_bone",
        "root",
        "vrm",
        "socket",
        "weights",
        "joint_index",
        "keyframe",
        "scale",
    ],
)
def test_corruption_is_rejected(tmp_path, damage):
    doc, _ = source_rig()
    rig.normalize_document(doc)
    data = doc.data
    by_name = {n.get("name"): i for i, n in enumerate(data["nodes"])}
    nodes = data["nodes"]
    attrs = data["meshes"][0]["primitives"][0]["attributes"]
    if damage == "rotation":
        nodes[by_name["head"]]["rotation"] = [0, 0.6, 0, 0.8]
    elif damage == "roll":
        ext = nodes[by_name["rightLowerArmTwist"]]["extensions"]["VRMC_node_constraint"]
        ext["constraint"]["roll"]["source"] = by_name["rightLowerArm"]
    elif damage == "missing_bone":
        nodes[by_name["leftEye"]]["name"] = "lost"
    elif damage == "root":
        nodes[by_name["root"]]["translation"] = [0, 1, 0]
    elif damage == "vrm":
        del data["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]["rightIndexIntermediate"]
    elif damage == "socket":
        nodes[by_name["Socket_Chest"]]["name"] = "Socket_Unexpected"
    elif damage == "weights":
        values = doc.array(attrs["WEIGHTS_0"])
        values[0] *= 0.25
        attrs["WEIGHTS_0"] = doc.add(values, "VEC4")
    elif damage == "joint_index":
        indices = doc.array(attrs["JOINTS_0"])
        indices[0, 0] = 253
        attrs["JOINTS_0"] = doc.add(indices, "VEC4", 5121)
    elif damage == "keyframe":
        data["animations"] = [
            {"channels": [{"target": {"node": by_name["leftUpperArmTwist"], "path": "rotation"}}]}
        ]
    else:
        pos = doc.array(attrs["POSITION"])
        attrs["POSITION"] = doc.add(pos * 2, "VEC3")
    broken = tmp_path / "broken.glb"
    doc.write(broken)
    result = rig.verify_vrm_core_glb(broken)
    assert not result["ok"] and result["errors"]
    assert result == rig.verify_vrm_core_glb(broken)


def test_truncated_file_is_rejected(tmp_path):
    path = tmp_path / "truncated.glb"
    path.write_bytes(b"glTF" + bytes(4))
    assert not rig.verify_vrm_core_glb(path)["ok"]


def _minimum_area_ratio(pos, tri, delta):
    base = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    posed = pos + delta
    after = np.cross(posed[tri[:, 1]] - posed[tri[:, 0]], posed[tri[:, 2]] - posed[tri[:, 0]])
    denom = (base * base).sum(axis=1)
    valid = denom > 1e-18
    return float(((base[valid] * after[valid]).sum(axis=1) / denom[valid]).min())


@pytest.fixture(scope="module")
def bake_paths():
    env_dir = (os.environ.get("FOUNDRY_HM08_DIR") or "").strip()
    if not env_dir:
        pytest.skip("Optional local rig bake fixture is not present (set FOUNDRY_HM08_DIR)")
    folder = Path(env_dir).expanduser()
    names = {
        "vrm_core_glb": "mpfb2_human_vrm_core.glb",
        "report_json": "p0d_report.json",
        "contact_sheet": "p0d_contact_sheet.png",
        "expression_sheet": "p0d_arkit52.png",
    }
    candidate = {role: folder / filename for role, filename in names.items()}
    if not all(path.is_file() for path in candidate.values()):
        pytest.skip(f"Optional local rig bake fixture is incomplete in {folder}")
    return candidate


@pytest.fixture(scope="module")
def artifact(bake_paths):
    return Document.read(bake_paths["vrm_core_glb"]), json.loads(bake_paths["report_json"].read_text())


def test_generated_report_and_skeleton(artifact, bake_paths):
    doc, report = artifact
    glb = bake_paths["vrm_core_glb"]
    audit = rig.verify_vrm_core_glb(glb)
    assert_contract(audit)
    assert audit == report["audit"]
    assert audit == rig.verify_vrm_core_glb(glb)
    assert report["glb_sha256"] == hashlib.sha256(glb.read_bytes()).hexdigest()
    assert report["normalization"]["max_vertex_error"] < 1e-4
    assert report["normalization"]["vertices_compared"] == audit["vertices"]
    assert report["avatar"] == "protagonist_p0d"
    assert report["blender_version"] == "5.3.1" and report["mpfb_version"] == "2.0.18"
    assert 0.45 <= report["cartoon01"] <= 0.65
    assert audit["height_m"] == pytest.approx(1.74, abs=0.001)
    assert audit["total_skin_joints"] == 59
    assert set(audit["twist_weighted_vertices"]) == set(rig.TWIST_NAMES)
    assert min(audit["twist_weighted_vertices"].values()) > 0
    data = doc.data
    vrm = data["extensions"]["VRMC_vrm"]
    assert vrm["specVersion"] == "1.0" and vrm["meta"]["name"] == report["avatar"]
    assert set(vrm["humanoid"]["humanBones"]) == set(WIRE["core54"])
    assert {"VRMC_node_constraint", "VRMC_vrm"} <= set(data["extensionsUsed"])
    assert len(data["skins"]) == 1
    skin = data["skins"][0]
    nodes = data["nodes"]
    by_name = {n["name"]: i for i, n in enumerate(nodes)}
    parents, world = hierarchy(nodes)
    np.testing.assert_allclose(world[by_name["root"]], np.eye(4))
    for index in skin["joints"]:
        assert nodes[index]["rotation"] == [0, 0, 0, 1]
    for twist in WIRE["defaultTwist4"]:
        i = by_name[twist["name"]]
        assert parents[i] == by_name[twist["parent"]]
        roll = nodes[i]["extensions"]["VRMC_node_constraint"]["constraint"]["roll"]
        assert roll == {"rollAxis": "X", "source": by_name[twist["source"]], "weight": 0.5}
    for name in WIRE["standardSockets"]:
        assert by_name[name] not in skin["joints"] and parents[by_name[name]] in skin["joints"]
    for mesh in data["meshes"]:
        attrs = mesh["primitives"][0]["attributes"]
        assert "JOINTS_1" not in attrs and "WEIGHTS_1" not in attrs
        weights, joints = (doc.array(attrs[k]) for k in ("WEIGHTS_0", "JOINTS_0"))
        assert weights.shape[1] == 4 and joints.max() < 59
        np.testing.assert_allclose(weights.sum(axis=1), 1, atol=2e-6)


def test_generated_split_and_fitting(artifact):
    doc, report = artifact
    by_name = {mesh["name"]: mesh for mesh in doc.data["meshes"]}
    assert set(by_name) == {"Head", "Body_Wearables"}
    assert sum(len(m["primitives"]) for m in by_name.values()) == report["draw_calls"] == 2
    body = by_name["Body_Wearables"]["primitives"][0]
    assert not body.get("targets") and not by_name["Body_Wearables"].get("weights")
    count = len(doc.array(body["indices"])) // 3
    assert 0 < count == report["audit"]["body_triangles"] <= 15000
    assert report["delete_group_vertices"] > 0
    assert (
        report["skin_triangles_original"] - report["skin_triangles_retained"]
        == report["hidden_body_triangles_pruned"]
        > 0
    )
    assert report["skin_triangles_retained"] == sum(
        report["geometry"][p]["triangles"] for p in ("head_skin", "body_skin")
    )
    assert report["anny_compat"]["compatible"]
    assert report["anny_compat"]["visible_vertices"] == 13380
    assert (report["anny_compat"]["first_vertex"], report["anny_compat"]["last_vertex"]) == (0, 13379)
    assert report["anny_compat"]["visible_triangles"] == report["skin_triangles_original"]
    for part in ("suit", "shoes", "eyes", "hair", "teeth", "tongue"):
        fit = report["fits"][part]
        assert fit["asset"].endswith(".mhclo")
        assert fit["vertices_fitted"] > 0 and fit["max_fit_error_m"] < 1e-5
        if part in ("suit", "shoes"):
            assert fit["visible_delete_vertices"] > 0


def test_generated_morphs(artifact):
    doc, report = artifact
    head = next(m for m in doc.data["meshes"] if m["name"] == "Head")
    prim = head["primitives"][0]
    names = head["extras"]["targetNames"]
    assert names == report["audit"]["head_morph_names"] == ARKIT
    assert len(names) == len(prim["targets"]) == 52
    pos = doc.array(prim["attributes"]["POSITION"])
    tri = doc.array(prim["indices"]).reshape(-1, 3)
    assert len(pos) == report["audit"]["head_vertices"] <= 7000
    vram = len(pos) * 52 * 4 * 4
    assert report["audit"]["head_morph_vram_bytes"] == vram
    assert report["audit"]["head_morph_vram_mib"] == vram / (1024**2) <= 7.5
    shapes = {}
    for name, target in zip(names, prim["targets"], strict=True):
        assert list(target) == ["POSITION"]
        accessor = doc.accessors[target["POSITION"]]
        assert accessor["componentType"] == 5126 and "bufferView" not in accessor
        assert 0 < accessor["sparse"]["count"] < len(pos)
        delta = doc.array(target["POSITION"])
        assert delta.shape == pos.shape and np.isfinite(delta).all()
        assert 0.0001 < np.linalg.norm(delta, axis=1).max() < 0.06
        assert _minimum_area_ratio(pos, tri, delta) > 0.10, name
        shapes[name] = delta
    assert len({v.tobytes() for v in shapes.values()}) == 52
    for side, sign in (("Left", 1), ("Right", -1)):
        blink = shapes["eyeBlink" + side]
        assert blink[:, 1].min() < -0.006
        assert np.mean(pos[blink[:, 1] < -0.004, 0]) * sign > 0
        assert shapes["mouthSmile" + side][:, 1].max() > 0.005
        assert np.max(shapes["jaw" + side][:, 0] * sign) > 0.002
    assert shapes["jawOpen"][:, 1].min() < -0.012
    assert shapes["tongueOut"][:, 2].max() > 0.015
    for prefix in ("eyeBlink", "mouthSmile"):
        assert _minimum_area_ratio(pos, tri, shapes[prefix + "Left"] + shapes[prefix + "Right"]) > 0.1
    smile = shapes["mouthSmileLeft"] + shapes["mouthSmileRight"]
    rendered = {
        "smile": smile + 0.2 * (shapes["cheekSquintLeft"] + shapes["cheekSquintRight"]),
        "speech": 0.45 * shapes["mouthFunnel"] + 0.25 * shapes["jawOpen"],
        "hero": 0.35 * shapes["mouthSmileLeft"]
        + 0.30 * shapes["mouthSmileRight"]
        + 0.22 * shapes["browInnerUp"],
        "together": 0.36 * smile,
        "tongue": shapes["tongueOut"] + 0.72 * shapes["jawOpen"],
    }
    for name, delta in rendered.items():
        assert _minimum_area_ratio(pos, tri, delta) > 0.1, name


def test_round_trip_and_contact_sheet(artifact, bake_paths):
    _, report = artifact
    view = report["render"]
    assert view["engine"] == "BLENDER_EEVEE" and view["glb_round_trip"]
    assert view["frames"] == ["front", "hero", "side", "back", "neutral", "smile", "blink", "jaw", "together"]
    for key, height in (("human", 1.74), ("neko_scholar", 1.60)):
        assert view[key]["height_m"] == pytest.approx(height, abs=0.001)
        assert abs(view[key]["min_z"]) < 0.001
    with Image.open(bake_paths["contact_sheet"]) as image:
        assert image.format == "PNG" and image.size == (2400, 1600)
        rgb = np.asarray(image.convert("RGB"))
    for x, width in ((32, 828), (870, 492), (1372, 493), (1875, 493)):
        assert rgb[110:890, x : x + width].std() > 20
    faces = [rgb[1014:1528, 32 + i * 388 : 413 + i * 388].astype(float) for i in range(4)]
    for other in faces[1:]:
        assert np.abs(faces[0] - other).mean() > 0.1
    assert rgb[1014:1528, 1598:2368].std() > 20


def test_expression_catalog(artifact, bake_paths):
    _, report = artifact
    qa = report["morph_qa"]
    minima = qa["minimum_signed_area_ratios"]
    assert qa["unique_arkit_shapes"] == report["render"]["expression_catalog"]["channels"] == 52
    assert set(minima) == set(ARKIT) | {"smilePair", "blinkPair", "tongueWithJaw"}
    assert qa["slider_interval"] == [0, 1]
    assert qa["worst_ratio"] == min(minima.values()) > 0.1
    with Image.open(bake_paths["expression_sheet"]) as image:
        assert image.format == "PNG" and image.size == (2080, 2180)
        rgb = np.asarray(image.convert("RGB"))

    # Exclude the labels. Even the smallest unilateral sneer must change the face.
    def tile(i):
        x, y = 28 + (i % 8) * 254, 92 + (i // 8) * 296
        return rgb[y : y + 246, x : x + 246]

    neutral = tile(0).astype(np.int16)
    shapes = set()
    for index, name in enumerate(ARKIT, 4):
        face = tile(index)
        changed = np.max(np.abs(face - neutral), axis=2) > 10
        assert np.count_nonzero(changed) > 25, name
        shapes.add(hashlib.sha256(face.tobytes()).digest())
    assert len(shapes) == 52


def test_external_resources_survive_repeated_bakes(tmp_path):
    doc, _ = source_rig(extra_weights=True)
    # An external glTF BIN with a URI-escaped filename, plus a second buffer.
    image = tmp_path / "texture.png"
    Image.new("RGBA", (3, 2), "#156555").save(image)
    (tmp_path / "body skin.bin").write_bytes(doc.binary)
    (tmp_path / "other.bin").write_bytes(struct.pack("<3f", 0, 1, 0))
    doc.data["buffers"] = [
        {"byteLength": len(doc.binary), "uri": "body%20skin.bin"},
        {"byteLength": 12, "uri": "other.bin"},
    ]
    doc.data["images"] = [{"uri": image.name}]
    doc.views.append({"buffer": 1, "byteLength": 12})
    doc.accessors.append(
        {"bufferView": len(doc.views) - 1, "type": "VEC3", "componentType": 5126, "count": 1}
    )
    # The second buffer and the stale source skin should disappear at compaction.
    src, dest, repeat = (tmp_path / name for name in ("model.gltf", "out.glb", "repeat.glb"))
    src.write_text(json.dumps(doc.data))
    imported = Document.read(src)
    np.testing.assert_array_equal(imported.array(len(imported.accessors) - 1), [[0, 1, 0]])
    assert_contract(rig.normalize_glb(src, dest))
    assert_contract(rig.normalize_glb(dest, repeat))
    first, second = Document.read(dest), Document.read(repeat)
    for baked in (first, second):
        assert len(baked.accessors) == 4  # position, joints, weights and inverse binds
        assert len(baked.views) == 5
        assert len(baked.data["buffers"]) == 1
        assert "uri" not in baked.data["images"][0]
        view = baked.views[baked.data["images"][0]["bufferView"]]
        start = view["byteOffset"]
        assert baked.binary[start : start + view["byteLength"]] == image.read_bytes()
    assert len(first.binary) == len(second.binary)


def test_neck_seam_survives_pose_and_expression(artifact):
    doc, _ = artifact
    meshes = {m["name"]: m["primitives"][0] for m in doc.data["meshes"]}
    common = ("POSITION", "NORMAL", "JOINTS_0", "WEIGHTS_0")

    def load(primitive):
        return {name: doc.array(primitive["attributes"][name]) for name in common}

    head, body = load(meshes["Head"]), load(meshes["Body_Wearables"])
    lookup = {tuple(p): i for i, p in enumerate(body["POSITION"])}
    seam = [(i, lookup[tuple(p)]) for i, p in enumerate(head["POSITION"]) if tuple(p) in lookup]
    assert seam
    top, bottom = np.asarray(seam).T
    for name in common:
        np.testing.assert_array_equal(head[name][top], body[name][bottom])
    for target in meshes["Head"]["targets"]:
        assert not doc.array(target["POSITION"])[top].any()


@pytest.mark.parametrize(
    ("name", "count", "shapes", "message"),
    [
        ("Head", 7002, 0, "Split head"),
        ("Head", 6999, 71, "morph memory"),
        ("Body_Wearables", 45003, 0, "mobile triangle"),
        ("Body_Wearables", 12, 1, "contains morphs"),
    ],
)
def test_split_budget_violations(tmp_path, name, count, shapes, message):
    doc, _ = source_rig()
    rig.normalize_document(doc)
    mesh = doc.data["meshes"][0]
    mesh["name"] = name
    primitive = mesh["primitives"][0]
    attrs = primitive["attributes"]
    for key in list(attrs):
        desc = doc.accessors[attrs[key]]
        values = doc.array(attrs[key])
        attrs[key] = doc.add(values[np.arange(count) % len(values)], desc["type"], desc["componentType"])
    if shapes:
        mesh["extras"] = {"targetNames": [f"test{i}" for i in range(shapes)]}
        primitive["targets"] = []
        for i in range(shapes):
            delta = np.zeros((count, 3))
            delta[i, 0] = 0.002
            primitive["targets"].append({"POSITION": doc.add(delta, "VEC3", sparse=True)})
    path = tmp_path / "over.glb"
    doc.write(path)
    result = rig.verify_vrm_core_glb(path)
    assert not result["ok"] and any(message in error for error in result["errors"])
    assert result["head_morph_vram_bytes"] == (16 * count * shapes if name == "Head" else 0)


def test_twist_weights_follow_each_arm():
    doc, _ = source_rig()
    rig.normalize_document(doc)
    prim = doc.data["meshes"][0]["primitives"][0]
    j, w = (doc.array(prim["attributes"][s]) for s in ("JOINTS_0", "WEIGHTS_0"))
    names = [doc.data["nodes"][i]["name"] for i in doc.data["skins"][0]["joints"]]
    for side, start in (("left", 4), ("right", 8)):
        for part, dx in (("UpperArm", 0), ("LowerArm", 2)):
            parent = side + part
            sel = slice(start + dx, start + dx + 2)
            parent_w = ((j[sel] == names.index(parent)) * w[sel]).sum(axis=1)
            twist_w = ((j[sel] == names.index(parent + "Twist")) * w[sel]).sum(axis=1)
            assert 0 < twist_w[0] < twist_w[1] < 1
            np.testing.assert_allclose(parent_w + twist_w, 1, atol=1e-7)


def test_preserves_distinct_joint_products_after_float32_round_trip(tmp_path):
    # A shared bind product can conceal a joint permutation or matrix order bug.
    doc, _ = source_rig()
    nodes = doc.data["nodes"]
    skin = doc.data["skins"][0]
    _, world = hierarchy(nodes)
    old = doc.array(skin["inverseBindMatrices"]).astype(float)
    for k in range(len(old)):
        c, s = np.cos(k * 0.003), np.sin(k * 0.003)
        old[k] = old[k] @ np.array(
            [[c, 0, -s, 0.0003 * k], [0, 1, 0, 0.0001 * k], [s, 0, c, 0.0], [0, 0, 0, 1]]
        )
    skin["inverseBindMatrices"] = doc.add(old, "MAT4")
    before = world[skin["joints"]] @ doc.array(skin["inverseBindMatrices"])
    original = {nodes[i]["name"]: m for i, m in zip(skin["joints"], before, strict=True)}
    source, result = tmp_path / "source.glb", tmp_path / "baked.glb"
    doc.write(source)
    stats = rig.normalize_glb(source, result)
    assert stats["max_vertex_error"] < 1e-4
    align = np.eye(4)
    align[:3, 3] = stats["alignment_translation"]
    baked = Document.read(result)
    new_skin, nodes = baked.data["skins"][0], baked.data["nodes"]
    _, new_world = hierarchy(nodes)
    after = new_world[new_skin["joints"]] @ baked.array(new_skin["inverseBindMatrices"])
    aliases = {item["name"]: item["parent"] for item in WIRE["defaultTwist4"]}
    for i, product in zip(new_skin["joints"], after, strict=True):
        name = nodes[i]["name"]
        expected = align @ original[aliases.get(name, name)]
        np.testing.assert_allclose(product, expected, atol=2e-7, rtol=0, err_msg=name)
