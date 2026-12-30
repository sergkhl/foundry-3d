"""Synthetic wire tests for VRM-Core normalization and audit without Blender."""

from __future__ import annotations

import importlib
import json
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
TWISTS = WIRE["defaultTwist4"] + WIRE["optionalTwist4"]
LEG_DRIVERS = {
    "leftUpperLegTwist": "leftUpperLeg",
    "rightUpperLegTwist": "rightUpperLeg",
    "leftLowerLegTwist": "leftFoot",
    "rightLowerLegTwist": "rightFoot",
}


def assert_contract(audit, *, leg_twists=()):
    assert audit["ok"], audit["errors"]
    contract = audit["rig"]
    Draft202012Validator(SCHEMA).validate(contract)
    assert set(WIRE["core54"]) <= set(contract["humanoidBones"])
    expected = WIRE["defaultTwist4"] + [t for t in WIRE["optionalTwist4"] if t["name"] in leg_twists]
    assert contract["twistBones"] == expected
    assert contract["sockets"] == WIRE["standardSockets"]
    assert "Socket_Head" in contract["sockets"]
    assert audit["has_khr_character"] is True
    assert audit["khr_character_bones"] == len(contract["humanoidBones"])
    assert "KHR_character" in audit["extensions"]
    assert audit["base_bones"] == 55
    assert audit["twist_bones"] == len(expected)
    assert 59 <= audit["total_skin_joints"] <= 96
    assert audit["zero_roll"]
    assert audit["max_weights_per_vertex"] <= 4
    assert audit["max_weight_sum_error"] < 1e-5
    assert abs(audit["min_y"]) < 0.005 and abs(audit["center_x"]) < 0.01


def assert_twist_drivers(doc, leg_twists):
    nodes = doc.data["nodes"]
    ids = {node.get("name"): i for i, node in enumerate(nodes)}
    parents, _ = hierarchy(nodes)
    assert "VRMC_node_constraint" in doc.data["extensionsUsed"]
    for cfg in TWISTS:
        name = cfg["name"]
        assert parents[ids[name]] == ids[cfg["parent"]]
        extensions = nodes[ids[name]].get("extensions", {})
        if name in LEG_DRIVERS and name not in leg_twists:
            assert "VRMC_node_constraint" not in extensions
            continue
        assert extensions["VRMC_node_constraint"] == {
            "specVersion": "1.0",
            "constraint": {
                "roll": {
                    "source": ids[LEG_DRIVERS.get(name, cfg["source"])],
                    "rollAxis": "Y" if name in LEG_DRIVERS else "X",
                    "weight": 0.5,
                }
            },
        }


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
    if part.endswith("Twist"):
        tip = {"UpperLeg": "LowerLeg", "LowerLeg": "Foot", "UpperArm": "LowerArm", "LowerArm": "Hand"}
        start = _pivot(name.removesuffix("Twist"))
        end = _pivot(name.removesuffix(part) + tip[part.removesuffix("Twist")])
        return np.mean([start, end], axis=0)
    if part in ("UpperLeg", "LowerLeg", "Foot", "Toes"):
        return [0.09 * sign, {"UpperLeg": 0.83, "LowerLeg": 0.45, "Foot": 0.08, "Toes": 0.03}[part], 0.02]
    if part == "Eye":
        return [0.032 * sign, 1.60, 0.085]
    x = {"Shoulder": 0.05, "UpperArm": 0.17, "LowerArm": 0.43, "Hand": 0.67}.get(part, 0.76)
    return [x * sign, 1.38, 0]


def source_rig(
    kind="vrm",
    *,
    extras=0,
    jaw=False,
    extra_weights=False,
    reversed_z=False,
    omit_eyes=False,
    weighted_legs=None,
):
    """Nontrivial canonical VRM-Core source hierarchy with arbitrary world rolls and non-identity bind product."""
    if kind != "vrm":
        raise ValueError(f"Only canonical 'vrm' source rigs are supported (got {kind!r})")
    names = ["root", *WIRE["core54"]]
    if omit_eyes:
        names = [n for n in names if not n.endswith("Eye")]
    if jaw:
        names.append("jaw")
    if weighted_legs is not None:
        names.extend(reversed(LEG_DRIVERS))  # Source palette order differs from the contract.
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
        if name in LEG_DRIVERS:
            parent = name.removesuffix("Twist")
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
    if weighted_legs is not None:
        for side in ("left", "right"):
            for part in ("UpperLeg", "LowerLeg", "Foot"):
                joint_names.append(side + part)
                pos.append(_pivot(side + part + ("Twist" if part != "Foot" else "")))
    joints = np.zeros((len(pos), 4), dtype=np.uint8)
    joints[:, 0] = [names.index(n) for n in joint_names]
    weights = np.zeros_like(joints)
    weights[:, 0] = 255
    if weighted_legs is not None:
        for i, parent in enumerate(joint_names):
            twist = parent + "Twist"
            if twist in LEG_DRIVERS:
                joints[i, 1] = names.index(twist)
                if twist in weighted_legs:
                    weights[i, :2] = [170, 85]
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
    assert list(rig.OPTIONAL_TWIST_BONES) == WIRE["optionalTwist4"]
    assert rig.TWIST_NAMES == tuple(t["name"] for t in WIRE["defaultTwist4"])
    assert rig.OPTIONAL_TWIST_NAMES == tuple(LEG_DRIVERS)
    assert rig.ALL_TWIST_BONES == rig.TWIST_BONES + rig.OPTIONAL_TWIST_BONES
    assert rig.ALL_TWIST_NAMES == tuple(t["name"] for t in rig.ALL_TWIST_BONES)
    assert all(rig.CANONICAL[name] == name for name in rig.ALL_TWIST_NAMES)
    assert list(rig.SOCKET_PARENTS) == WIRE["standardSockets"]
    assert rig.SOCKET_PARENTS["Socket_Head"] == "head"
    assert list(rig.RIG_MAPS) == ["vrm"]
    assert rig.RIG_MAPS["vrm"] is rig.CANONICAL

    # Regression guard: deleted legacy Mixamo/MPFB2 maps must stay absent.
    for deleted in (
        "MIXAMO_TO_VRM_CORE",
        "DEFAULT_TO_VRM_CORE",
        "GAME_ENGINE_TO_VRM_CORE",
        "_default_helper",
    ):
        assert not hasattr(rig, deleted), f"Deleted legacy symbol {deleted} must not exist"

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


def test_top_four_is_stable_and_normalizes_selected_weights():
    joints, weights = rig.top_four(np.array([[1, 4, 4, 3, 2], [0, 0, 2, 0, 0]], dtype=float))
    assert joints.dtype == np.uint16 and weights.dtype == np.float32
    np.testing.assert_array_equal(joints, [[1, 2, 3, 4], [2, 0, 0, 0]])
    np.testing.assert_allclose(weights, [[4 / 13, 4 / 13, 3 / 13, 2 / 13], [1, 0, 0, 0]])
    np.testing.assert_allclose(weights.sum(axis=1), 1)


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


def test_weighted_leg_twists_round_trip(tmp_path):
    source, output, repeat = (tmp_path / name for name in ("input.glb", "baked.glb", "repeat.glb"))
    doc, original = source_rig(weighted_legs=LEG_DRIVERS)
    doc.write(source)
    original[:, 2] += 0.05
    first = rig.normalize_glb(source, output)
    second = rig.normalize_glb(output, repeat)
    for audit in (first, second, rig.verify_vrm_core_glb(repeat, require_khr_character=True)):
        assert_contract(audit, leg_twists=LEG_DRIVERS)
        assert audit["twist_bones"] == 8
        counts = audit["twist_weighted_vertices"]
        assert len(counts) == 8
        assert counts == {cfg["name"]: 1 if cfg["name"] in LEG_DRIVERS else 2 for cfg in TWISTS}
    assert max(first["max_vertex_error"], second["max_vertex_error"]) < 1e-4
    baked, repeated = Document.read(output), Document.read(repeat)
    for result in (baked, repeated):
        assert_twist_drivers(result, LEG_DRIVERS)
        np.testing.assert_allclose(_rest_points(result), original, atol=1e-6)
    a, b = (d.data["skins"][0] for d in (baked, repeated))
    assert a["joints"] == b["joints"]
    np.testing.assert_allclose(
        baked.array(a["inverseBindMatrices"]), repeated.array(b["inverseBindMatrices"]), atol=1e-7, rtol=0
    )
    attrs = [d.data["meshes"][0]["primitives"][0]["attributes"] for d in (baked, repeated)]
    for key in ("JOINTS_0", "WEIGHTS_0"):
        np.testing.assert_array_equal(baked.array(attrs[0][key]), repeated.array(attrs[1][key]))


def test_only_weighted_or_previously_constrained_leg_twists_are_driven():
    weighted = {"rightLowerLegTwist"}
    doc, _ = source_rig(weighted_legs=weighted)
    rig.normalize_document(doc)
    assert_twist_drivers(doc, weighted)
    assert_contract(rig.audit_document(doc), leg_twists=weighted)
    nodes = {n.get("name"): n for n in doc.data["nodes"]}
    # A pre-existing driver still needs validation and repair even without weights.
    nodes["leftUpperLegTwist"]["extensions"] = {"VRMC_node_constraint": {"specVersion": "0.9"}}
    assert "Invalid roll constraint for leftUpperLegTwist" in rig.audit_document(doc)["errors"]
    rig.normalize_document(doc)
    constrained = weighted | {"leftUpperLegTwist"}
    assert_twist_drivers(doc, constrained)
    audit = rig.audit_document(doc)
    assert_contract(audit, leg_twists=constrained)
    assert set(audit["twist_weighted_vertices"]) == set(rig.TWIST_NAMES) | weighted


def test_twist_only_weighted_in_second_skin_inherits_first_skin_parent_bind():
    doc, _ = source_rig()
    nodes = doc.data["nodes"]
    # A single-joint second palette uses slot zero for a nonzero node index.
    twist = len(nodes)
    nodes.append({"name": "leftLowerLegTwist", "translation": [0.41, -0.15, 0.07]})
    doc.data["skins"].append({"joints": [twist]})
    attrs = {
        "POSITION": doc.add([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]], "VEC3"),
        "JOINTS_0": doc.add(np.zeros((3, 4)), "VEC4", 5121),
        "WEIGHTS_0": doc.add([[1, 0, 0, 0]] * 3, "VEC4"),
    }
    doc.data["meshes"].append({"primitives": [{"attributes": attrs}]})
    doc.data["scenes"][0]["nodes"].extend([twist, len(nodes)])
    nodes.append({"skin": 1, "mesh": 1})
    assert rig.normalize_document(doc)["max_vertex_error"] < 1e-4
    audit = rig.audit_document(doc)
    assert_contract(audit, leg_twists={"leftLowerLegTwist"})
    assert audit["twist_weighted_vertices"]["leftLowerLegTwist"] == 3
    parents, world = hierarchy(nodes)
    skin = doc.data["skins"][0]
    products = world[skin["joints"]] @ doc.array(skin["inverseBindMatrices"])
    joint = skin["joints"].index(twist)
    parent = skin["joints"].index(parents[twist])
    np.testing.assert_allclose(products[joint], products[parent], rtol=0, atol=1e-7)


@pytest.mark.parametrize(
    ("name", "damage"),
    [(name, "missing") for name in LEG_DRIVERS]
    + [
        ("leftLowerLegTwist", field)
        for field in ("rollAxis", "source", "weight", "parent", "specVersion", "extensionsUsed")
    ],
)
def test_invalid_weighted_leg_driver_is_rejected(tmp_path, name, damage):
    doc, _ = source_rig(weighted_legs=LEG_DRIVERS)
    rig.normalize_document(doc)
    nodes = doc.data["nodes"]
    ids = {n.get("name"): i for i, n in enumerate(nodes)}
    twist = ids[name]
    extensions = nodes[twist]["extensions"]
    ext = extensions["VRMC_node_constraint"]
    if damage == "missing":
        del extensions["VRMC_node_constraint"]
    elif damage == "parent":
        nodes[ids["leftLowerLeg"]]["children"].remove(twist)
        nodes[ids["rightLowerLeg"]]["children"].append(twist)
    elif damage == "specVersion":
        ext["specVersion"] = "0.9"
    elif damage == "extensionsUsed":
        doc.data["extensionsUsed"].remove("VRMC_node_constraint")
    else:
        wrong = {"source": ids["leftLowerLeg"], "rollAxis": "X", "weight": 0.25}
        ext["constraint"]["roll"][damage] = wrong[damage]
    path = tmp_path / "invalid.glb"
    doc.write(path)
    for audit in (rig.audit_document(doc), rig.verify_vrm_core_glb(path)):
        assert not audit["ok"]
        assert len(audit["errors"]) == 1
        subject = "VRMC_node_constraint" if damage == "extensionsUsed" else name
        assert subject in audit["errors"][0]


@pytest.mark.parametrize("name", [cfg["name"] for cfg in TWISTS] + ["spring0", "spring1"])
def test_procedural_tracks_are_rejected(tmp_path, name):
    doc, _ = source_rig(extras=2, weighted_legs=())
    chain = {"name": "Braid", "joints": ["spring0", "spring1"]}
    rig.normalize_document(doc, spring_chains=[chain])
    assert_contract(rig.audit_document(doc))
    ids = {node.get("name"): i for i, node in enumerate(doc.data["nodes"])}
    legal = {"target": {"node": ids["leftFoot"], "path": "rotation"}}
    blocked = {"target": {"node": ids[name], "path": "translation"}}
    doc.data["animations"] = [{"channels": [legal]}, {"channels": [legal, blocked]}]
    path = tmp_path / "keyframed.glb"
    doc.write(path)
    subject = "Spring joints" if name.startswith("spring") else "Twists"
    for audit in (rig.audit_document(doc), rig.verify_vrm_core_glb(path)):
        assert not audit["ok"]
        assert audit["errors"] == [f"{subject} must not be keyframed: {name}"]


@pytest.fixture
def exporter(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/protagonist"))
    return importlib.import_module("export")


@pytest.fixture
def protagonist():
    names = [*rig.BASE_CORE, "jaw", *(cfg["name"] for cfg in TWISTS)]
    parents = {**rig.PARENTS, "jaw": "head", **{cfg["name"]: cfg["parent"] for cfg in TWISTS}}
    skeleton = {
        "names": names,
        "positions": np.array([_pivot(name) for name in names]),
        "parents": [parents.get(name, "") for name in names],
    }
    sockets = {name: {"parent": parent, "localPos": [0, 0, 0]} for name, parent in rig.SOCKET_PARENTS.items()}
    sockets["Socket_HeadTop"]["worldPos"] = [0, 1.74, 0]
    return skeleton, sockets


@pytest.mark.parametrize(
    "weighted", [None, set(LEG_DRIVERS), set(LEG_DRIVERS) - {"leftLowerLegTwist"}, set()]
)
def test_protagonist_bind_twist_drivers(exporter, protagonist, weighted):
    doc = Document()
    exporter.bind(doc, *protagonist, "test", weighted_bones=weighted)
    assert_twist_drivers(doc, LEG_DRIVERS if weighted is None else weighted)


def test_protagonist_source_uses_both_mesh_weight_tables(tmp_path, monkeypatch, exporter, protagonist):
    skeleton, sockets = protagonist
    # Exercise real vertex packing and GLB audit without any texture or clip files.
    monkeypatch.setattr(exporter, "materials", lambda *args: 0)
    monkeypatch.setattr(exporter, "embed", lambda *args: None)
    positions = np.array([[-0.1, 0, 0], [0.1, 0, 0], [0, 1.74, 0]])

    def triangle(bone):
        weights = np.zeros((3, len(skeleton["names"])))
        weights[:, skeleton["names"].index(bone)] = 1
        return {
            "v": positions,
            "n": np.tile([0.0, 0.0, 1.0], (3, 1)),
            "w": weights,
            "loops": np.arange(3),
            "sizes": np.array([3]),
            "triangles": np.array([[0, 1, 2]]),
            "uv": np.array([[0, 0], [1, 0], [0.5, 1]]),
            "_REGION_ID": [1],
            "_INK": np.zeros(3),
        }

    head, body = triangle("leftUpperLegTwist"), triangle("rightLowerLegTwist")
    head["g_NeckSeam"] = np.zeros(3)
    for key in exporter.ARKIT_NAMES:
        head["k_" + key] = positions + [0, 0, 0.01]
    path = tmp_path / "base.glb"
    audit = exporter.source_glb(path, "test", skeleton, body, head, sockets, tmp_path, "mobile")
    weighted = {"leftUpperLegTwist", "rightLowerLegTwist"}
    assert_contract(audit, leg_twists=weighted)
    assert_twist_drivers(Document.read(path), weighted)


@pytest.mark.parametrize("bone", [cfg["name"] for cfg in TWISTS] + ["spring0", "spring1"])
def test_protagonist_embed_rejects_procedural_tracks_before_writing(exporter, bone):
    doc, _ = source_rig(extras=2, weighted_legs=())
    chain = {"name": "Braid", "joints": ["spring0", "spring1"]}
    rig.normalize_document(doc, spring_chains=[chain])
    rotation = np.tile(rig.IDENTITY, (2, 1))
    tracks = {("leftFoot", "rotation"): rotation, (bone, "rotation"): rotation}
    before = len(doc.binary), len(doc.accessors)
    with pytest.raises(ValueError, match=f"must not be keyframed: {bone}"):
        exporter.embed_clip_tracks(doc, "walk", 30, 2, tracks, {})
    assert "animations" not in doc.data
    assert (len(doc.binary), len(doc.accessors)) == before


def test_protagonist_embed_allows_roll_sources_and_spring_colliders(exporter):
    doc, _ = source_rig(extras=1, weighted_legs=LEG_DRIVERS)
    chain = {"name": "Braid", "joints": ["spring0"]}
    collider = {"node": "head", "shape": {"sphere": {"offset": [0, 0, 0], "radius": 0.1}}}
    rig.normalize_document(doc, spring_chains=[chain], colliders=[collider])
    tracks = {
        ("leftFoot", "rotation"): np.tile(rig.IDENTITY, (2, 1)),
        ("head", "translation"): np.zeros((2, 3)),
    }
    exporter.embed_clip_tracks(doc, "walk", 30, 2, tracks, {"loop": True})
    (clip,) = doc.data["animations"]
    assert clip["name"] == "walk" and clip["extras"] == {"loop": True}
    assert [doc.data["nodes"][c["target"]["node"]]["name"] for c in clip["channels"]] == ["leftFoot", "head"]
    np.testing.assert_allclose(doc.array(clip["samplers"][0]["input"]), [0, 1 / 30])
    assert_contract(rig.audit_document(doc), leg_twists=LEG_DRIVERS)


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


def test_spring_chain_cannot_drive_an_unweighted_leg_twist():
    doc, _ = source_rig(weighted_legs=())
    rig.normalize_document(doc, spring_chains=[{"name": "Braid", "joints": ["leftUpperLegTwist"]}])
    assert rig.audit_document(doc)["errors"] == ["Spring chain must not drive a core joint or twist bone"]


def test_registers_node_constraints_without_canonical_twists():
    doc, _ = source_rig(extras=1)
    ids = {n["name"]: i for i, n in enumerate(doc.data["nodes"]) if "name" in n}
    roll = {"source": ids["head"], "rollAxis": "Z", "weight": 0.2}
    doc.data["nodes"][ids["spring0"]]["extensions"] = {
        "VRMC_node_constraint": {"specVersion": "1.0", "constraint": {"roll": roll}}
    }
    rig._extensions(doc.data, ids, None, (), ())
    assert doc.data["extensionsUsed"].count("VRMC_node_constraint") == 1


def test_bust_skin_rejects_optional_leg_twists():
    doc, _ = source_rig(weighted_legs=())
    rig.normalize_document(doc)
    data = doc.data
    ids = {n.get("name"): i for i, n in enumerate(data["nodes"])}
    parents, world = hierarchy(data["nodes"])
    human = data["extensions"]["VRMC_vrm"]["humanoid"]
    human["humanBones"] = {n: {"node": ids[n]} for n in (*rig.BUST_CORE[1:], *rig.VRM_LEG_NODES)}
    rig.inject_khr_character(data)
    skin = data["skins"][0]
    for extra in ((), ("leftLowerLegTwist",)):
        skin["joints"] = [ids[n] for n in (*rig.BUST_CORE, *extra)]
        skin["inverseBindMatrices"] = doc.add(np.linalg.inv(world[skin["joints"]]), "MAT4")
        errors = []
        rig._audit_rig(data, parents, world, errors, bust=True)
        if extra:
            assert "Unexpected full-body skin joints on bust" in errors
        else:
            assert not errors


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
    doc, _ = source_rig(weighted_legs=LEG_DRIVERS)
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
