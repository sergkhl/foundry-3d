"""Synthetic wire tests for VRM-Core normalization and audit without Blender."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
from avatar_rig_kit import normalize_humanoid_rig as rig
from avatar_rig_kit import pis_weights
from avatar_rig_kit._gltf import Document, hierarchy
from jsonschema import Draft202012Validator
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
SCHEMA = json.loads((ROOT / "contracts/humanoid-rig-v1.schema.json").read_text())
WIRE = SCHEMA["x-canonical-bones"]


def assert_contract(audit):
    assert audit["ok"], audit["errors"]
    contract = audit["rig"]
    Draft202012Validator(SCHEMA).validate(contract)
    assert set(WIRE["core54"]) <= set(contract["humanoidBones"])
    assert contract["twistBones"] == WIRE["defaultTwist4"]
    assert contract["sockets"] == WIRE["standardSockets"]
    assert "Socket_Head" in contract["sockets"]
    assert audit["has_khr_character"] is True
    assert audit["khr_character_bones"] == len(contract["humanoidBones"])
    assert "KHR_character" in audit["extensions"]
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


def source_rig(kind="vrm", *, extras=0, jaw=False, extra_weights=False, reversed_z=False, omit_eyes=False):
    """Nontrivial canonical VRM-Core source hierarchy with arbitrary world rolls and non-identity bind product."""
    if kind != "vrm":
        raise ValueError(f"Only canonical 'vrm' source rigs are supported (got {kind!r})")
    names = ["root", *WIRE["core54"]]
    if omit_eyes:
        names = [n for n in names if not n.endswith("Eye")]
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
        nodes.append({"name": name, "matrix": local.T.ravel().tolist()})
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


def test_canonical_tables_match_wire_and_legacy_symbols_deleted():
    assert list(rig.CORE_54) == WIRE["core54"]
    assert list(rig.TWIST_BONES) == WIRE["defaultTwist4"]
    assert list(rig.SOCKET_PARENTS) == WIRE["standardSockets"]
    assert rig.SOCKET_PARENTS["Socket_Head"] == "head"
    assert list(rig.RIG_MAPS) == ["vrm"]
    assert rig.RIG_MAPS["vrm"] is rig.CANONICAL

    # Regression guard: deleted legacy Mixamo/MPFB2 maps and protagonist millimeter override must stay absent.
    for deleted in (
        "MIXAMO_TO_VRM_CORE",
        "DEFAULT_TO_VRM_CORE",
        "GAME_ENGINE_TO_VRM_CORE",
        "_default_helper",
    ):
        assert not hasattr(rig, deleted), f"Deleted legacy symbol {deleted} must not exist"
    for deleted in ("_canonical_body", "_pelvis", "_sparse"):
        assert not hasattr(pis_weights, deleted), f"Deleted legacy PIS symbol {deleted} must not exist"

    # Legacy rig types and legacy Mixamo joint names are rejected cleanly.
    for legacy_kind in ("mixamo", "game_engine", "default"):
        doc, _ = source_rig()
        with pytest.raises(ValueError, match="Unsupported rig_type"):
            rig.normalize_document(doc, rig_type=legacy_kind)

    mixamo_doc, _ = source_rig()
    for node in mixamo_doc.data["nodes"]:
        if node.get("name") == "hips":
            node["name"] = "mixamorig:Hips"
        elif node.get("name") == "spine":
            node["name"] = "mixamorig:Spine"
    with pytest.raises(ValueError, match="Missing core joints"):
        rig.normalize_document(mixamo_doc)


def test_shared_twist_distribution_helper_and_smoothstep_ramp():
    np.testing.assert_allclose(rig.smoothstep_ramp(0.0, 1.0, np.array([-0.5, 0.0, 0.5, 1.0, 1.5])), [0, 0, 0.5, 1, 1])
    np.testing.assert_allclose(rig.smoothstep_ramp(0.10, 0.76, np.array([0.10, 0.43, 0.76])), [0, 0.5, 1])

    names = ("leftUpperArm", "leftUpperArmTwist", "leftLowerArm")
    pivots = {
        "leftUpperArm": np.array([0.2, 1.4, 0.0]),
        "leftUpperArmTwist": np.array([0.3, 1.4, 0.0]),
        "leftLowerArm": np.array([0.4, 1.4, 0.0]),
    }
    pts = np.array([[0.2, 1.4, 0.0], [0.3, 1.4, 0.0], [0.4, 1.4, 0.0]])
    w = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

    linear_arm = rig.distribute_limb_twist_weights(pts, w, names, pivots, hinge_taper=False)
    np.testing.assert_allclose(linear_arm[:, 1], [0.0, 0.5, 1.0], atol=1e-12)
    np.testing.assert_allclose(linear_arm.sum(axis=1), 1.0, atol=1e-12)

    tapered_arm = rig.distribute_limb_twist_weights(pts, w, names, pivots, hinge_taper=True)
    np.testing.assert_allclose(tapered_arm[:, 1], [0.0, 0.16, 0.0], atol=1e-12)
    np.testing.assert_allclose(tapered_arm.sum(axis=1), 1.0, atol=1e-12)


@pytest.mark.parametrize(("jaw", "omit_eyes"), [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("suffix", [".gltf", ".glb"])
def test_rotated_rig_lossless(tmp_path, jaw, omit_eyes, suffix):
    source = tmp_path / f"input{suffix}"
    output = tmp_path / "normalized.glb"
    doc, original = source_rig("vrm", jaw=jaw, extra_weights=True, omit_eyes=omit_eyes)
    doc.write(source)
    stats = rig.normalize_glb(source, output)
    assert stats["source_rig"] == "vrm" and stats["max_vertex_error"] < 1e-4
    assert_contract(stats)
    assert stats["total_skin_joints"] == (60 if jaw else 59)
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
