"""Tests for dual KHR_character emission, Socket_Head, VRMC_springBone_limit, and 14-trait schema."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from avatar_rig_kit import normalize_humanoid_rig as rig
from avatar_rig_kit._gltf import Document
from jsonschema import Draft202012Validator, ValidationError
from test_normalize_and_p0d import source_rig

ROOT = Path(__file__).resolve().parents[3]
RIG_SCHEMA = json.loads((ROOT / "contracts/humanoid-rig-v1.schema.json").read_text(encoding="utf-8"))
RECIPE_SCHEMA = json.loads((ROOT / "contracts/avatar-recipe.schema.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("jaw", [False, True])
def test_normalize_glb_emits_dual_vrm_and_khr_character_with_socket_head(tmp_path, jaw):
    src = tmp_path / "source.glb"
    dst = tmp_path / "normalized.glb"
    doc, _ = source_rig("vrm", jaw=jaw)
    doc.write(src)

    stats = rig.normalize_glb(src, dst)
    assert stats["ok"], stats["errors"]
    assert stats["has_khr_character"] is True
    expected_bone_count = 55 if jaw else 54
    assert stats["khr_character_bones"] == expected_bone_count
    assert stats["spring_bone_limit_count"] == 0

    baked = Document.read(dst)
    data = baked.data
    assert "KHR_character" in data["extensionsUsed"]
    assert "KHR_character" not in data.get("extensionsRequired", [])

    vrm_bones = {k: v["node"] for k, v in data["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"].items()}
    khr = data["extensions"]["KHR_character"]
    assert khr["specVersion"] == "1.0"
    assert khr["skeleton"]["root"] == data["skins"][0]["skeleton"]
    assert data["nodes"][khr["skeleton"]["root"]]["name"] == "root"
    assert khr["skeleton"]["humanoid"] == vrm_bones
    assert len(khr["skeleton"]["humanoid"]) == expected_bone_count

    assert list(khr["sockets"]) == RIG_SCHEMA["x-canonical-bones"]["standardSockets"]
    assert "Socket_Head" in khr["sockets"]
    head_socket_idx = khr["sockets"]["Socket_Head"]
    head_socket_node = data["nodes"][head_socket_idx]
    assert head_socket_node["name"] == "Socket_Head"
    assert head_socket_node["translation"] == [0.0, 0.0, 0.0]
    assert head_socket_node["rotation"] == [0, 0, 0, 1]
    assert head_socket_idx in data["nodes"][vrm_bones["head"]]["children"]
    assert head_socket_idx not in data["skins"][0]["joints"]

    report = rig.verify_vrm_core_glb(dst, require_khr_character=True)
    assert report["ok"], report["errors"]
    assert report["has_khr_character"] is True
    assert report["khr_character_bones"] == expected_bone_count
    assert report["spring_bone_limit_count"] == 0
    Draft202012Validator(RIG_SCHEMA).validate(report["rig"])
    assert report["rig"]["khrCharacter"] == khr
    assert report["rig"]["dualExtensions"] == {"vrm": "VRMC_vrm", "khrCharacter": "KHR_character"}


def test_require_khr_character_toggle_and_standalone_helpers(tmp_path):
    doc, _ = source_rig()
    rig.normalize_document(doc)
    del doc.data["extensions"]["KHR_character"]
    doc.data["extensionsUsed"] = [ext for ext in doc.data["extensionsUsed"] if ext != "KHR_character"]
    stripped = tmp_path / "no_khr.glb"
    doc.write(stripped)

    relaxed = rig.verify_vrm_core_glb(stripped)
    assert relaxed["ok"], relaxed["errors"]
    assert relaxed["has_khr_character"] is False
    assert relaxed["khr_character_bones"] == 0

    strict = rig.verify_vrm_core_glb(stripped, require_khr_character=True)
    assert not strict["ok"]
    assert any("KHR_character" in err for err in strict["errors"])

    reloaded = Document.read(stripped)
    built = rig.build_khr_character_extension(reloaded.data)
    injected = rig.inject_khr_character(reloaded.data)
    assert injected == built
    assert "KHR_character" in reloaded.data["extensionsUsed"]
    assert "KHR_character" not in reloaded.data.get("extensionsRequired", [])

    restored = tmp_path / "restored.glb"
    reloaded.write(restored)
    verified = rig.verify_vrm_core_glb(restored, require_khr_character=True)
    assert verified["ok"], verified["errors"]
    assert verified["has_khr_character"] is True
    assert verified["khr_character_bones"] == 54


def test_apply_and_validate_spring_bone_limits_cone_hinge_spherical(tmp_path):
    doc, _ = source_rig(extras=4)
    chains = [
        {"name": "HairLeft", "joints": ["spring0", "spring1"], "stiffness": 1.0, "dragForce": 0.35},
        {"name": "HairRight", "joints": ["spring2", "spring3"], "stiffness": 0.9, "dragForce": 0.4},
    ]
    colliders = [{"node": "head", "shape": {"sphere": {"offset": [0, 0, 0], "radius": 0.11}}}]
    rig.normalize_document(doc, spring_chains=chains, colliders=colliders)

    unit_q = [0.0, math.sin(math.pi / 8), 0.0, math.cos(math.pi / 8)]
    updated = rig.apply_spring_bone_limits(
        doc.data,
        {
            "HairLeft": {"cone": {"angle": 0.45, "rotation": unit_q}},
            "spring2": {"hinge": {"angle": 0.8, "rotation": [0.0, 0.0, 0.0, 1.0]}},
            "spring3": {
                "specVersion": "1.0",
                "limit": {"spherical": {"pitch": [-0.35, 0.5], "yaw": [-0.6, 0.6]}},
            },
        },
    )
    assert updated == 4
    assert "VRMC_springBone_limit" in doc.data["extensionsUsed"]
    assert "VRMC_springBone_limit" not in doc.data.get("extensionsRequired", [])
    assert rig.validate_spring_bone_limits(doc.data) == []

    glb_path = tmp_path / "with_limits.glb"
    doc.write(glb_path)
    report = rig.verify_vrm_core_glb(glb_path, require_khr_character=True)
    assert report["ok"], report["errors"]
    assert report["spring_bone_limit_count"] == 4
    assert report["rig"]["dualExtensions"] == {
        "vrm": "VRMC_vrm",
        "khrCharacter": "KHR_character",
        "springBoneLimit": "VRMC_springBone_limit",
    }
    Draft202012Validator(RIG_SCHEMA).validate(report["rig"])
    left_limits = report["rig"]["springBoneChains"][0]["springBoneLimits"]
    right_limits = report["rig"]["springBoneChains"][1]["springBoneLimits"]
    assert left_limits["spring0"]["cone"]["angle"] == pytest.approx(0.45)
    assert left_limits["spring1"]["cone"]["angle"] == pytest.approx(0.45)
    assert right_limits["spring2"]["hinge"]["angle"] == pytest.approx(0.8)
    assert right_limits["spring3"]["spherical"]["pitch"] == [-0.35, 0.5]
    assert right_limits["spring3"]["spherical"]["yaw"] == [-0.6, 0.6]


def test_apply_spring_bone_limits_by_nested_chain_and_node_index():
    doc, _ = source_rig(extras=2)
    chain = {"name": "Tail", "joints": ["spring0", "spring1"], "stiffness": 1.1, "dragForce": 0.25}
    rig.normalize_document(doc, spring_chains=[chain])
    by_name = {n.get("name"): i for i, n in enumerate(doc.data["nodes"]) if n.get("name")}

    updated = rig.apply_spring_bone_limits(
        doc.data,
        {
            "Tail": {"spring0": {"cone": {"angle": 0.3}}},
            by_name["spring1"]: {"spherical": {"pitch": [-0.2, 0.4], "yaw": [-0.5, 0.5]}},
        },
    )
    assert updated == 2
    assert rig.validate_spring_bone_limits(doc.data) == []
    audit = rig.audit_document(doc, require_khr_character=True)
    assert audit["ok"], audit["errors"]
    assert audit["spring_bone_limit_count"] == 2


@pytest.mark.parametrize(
    "bad_limit",
    [
        {"cone": {"angle": -0.05}},
        {"cone": {"angle": math.pi + 0.05}},
        {"cone": {"angle": float("nan")}},
        {"cone": {"angle": float("inf")}},
        {"cone": {"angle": 0.4, "rotation": [0.0, 0.0, 0.0, 0.0]}},
        {"cone": {"angle": 0.4, "rotation": [1.0, 1.0, 1.0, 1.0]}},
        {"cone": {"angle": 0.4, "rotation": [0.0, 0.0, 1.0]}},
        {"hinge": {"angle": -1.0}},
        {"hinge": {"angle": 4.0}},
        {"spherical": {"pitch": [0.5, -0.5], "yaw": [-0.5, 0.5]}},
        {"spherical": {"pitch": [-0.5, 0.5], "yaw": [0.2, -0.2]}},
        {"spherical": {"pitch": [float("nan"), 0.5], "yaw": [-0.5, 0.5]}},
        {"spherical": {"pitch": [-4.0, 0.5], "yaw": [-0.5, 0.5]}},
        {"cone": {"angle": 0.3}, "hinge": {"angle": 0.3}},
        {},
        {"unknown": {"angle": 0.3}},
    ],
)
def test_invalid_spring_bone_limits_rejected(bad_limit):
    doc, _ = source_rig(extras=1)
    chain = {"name": "Ribbon", "joints": ["spring0"], "stiffness": 1.0, "dragForce": 0.3}
    rig.normalize_document(doc, spring_chains=[chain])

    with pytest.raises(ValueError):
        rig.apply_spring_bone_limits(doc.data, {"spring0": bad_limit})

    # Also verify validate_spring_bone_limits and audit_document catch raw corrupt payloads directly.
    doc.data["extensions"]["VRMC_springBone"]["springs"][0]["joints"][0]["extensions"] = {
        "VRMC_springBone_limit": {"specVersion": "1.0", "limit": bad_limit}
    }
    doc.data["extensionsUsed"].append("VRMC_springBone_limit")
    errors = rig.validate_spring_bone_limits(doc.data)
    assert errors
    audit = rig.audit_document(doc)
    assert not audit["ok"]


def test_missing_spring_limit_extension_used_and_unknown_keys_rejected():
    doc, _ = source_rig(extras=1)
    chain = {"name": "Ribbon", "joints": ["spring0"], "stiffness": 1.0, "dragForce": 0.3}
    rig.normalize_document(doc, spring_chains=[chain])

    with pytest.raises(ValueError, match="Unknown spring chain or joint"):
        rig.apply_spring_bone_limits(doc.data, {"does_not_exist": {"cone": {"angle": 0.3}}})

    rig.apply_spring_bone_limits(doc.data, {"spring0": {"cone": {"angle": 0.3}}})
    doc.data["extensionsUsed"] = [e for e in doc.data["extensionsUsed"] if e != "VRMC_springBone_limit"]
    errors = rig.validate_spring_bone_limits(doc.data)
    assert any("extensionsUsed" in err for err in errors)
    assert not rig.audit_document(doc)["ok"]


@pytest.mark.parametrize(
    "corruption",
    [
        "bad_spec_version",
        "mismatched_bone_index",
        "missing_bone",
        "out_of_bounds_root",
        "in_extensions_required",
        "missing_extensions_used",
        "bad_socket_node",
    ],
)
def test_corrupted_khr_character_rejected(tmp_path, corruption):
    doc, _ = source_rig()
    rig.normalize_document(doc)
    data = doc.data
    khr = data["extensions"]["KHR_character"]

    if corruption == "bad_spec_version":
        khr["specVersion"] = "2.0"
    elif corruption == "mismatched_bone_index":
        khr["skeleton"]["humanoid"]["head"] = khr["skeleton"]["humanoid"]["neck"]
    elif corruption == "missing_bone":
        del khr["skeleton"]["humanoid"]["leftEye"]
    elif corruption == "out_of_bounds_root":
        khr["skeleton"]["root"] = 9999
    elif corruption == "in_extensions_required":
        data.setdefault("extensionsRequired", []).append("KHR_character")
    elif corruption == "missing_extensions_used":
        data["extensionsUsed"] = [e for e in data["extensionsUsed"] if e != "KHR_character"]
    elif corruption == "bad_socket_node":
        khr["sockets"]["Socket_Head"] = khr["skeleton"]["humanoid"]["head"]

    bad_path = tmp_path / f"{corruption}.glb"
    doc.write(bad_path)
    report = rig.verify_vrm_core_glb(bad_path)
    assert not report["ok"]
    assert report["errors"]


def test_spring_bone_limits_roundtrip_through_normalize_glb(tmp_path):
    src = tmp_path / "src_with_limits.glb"
    out_implicit = tmp_path / "roundtrip_implicit.glb"
    out_rebuilt = tmp_path / "roundtrip_rebuilt.glb"

    doc, _ = source_rig(extras=3)
    chain = {
        "name": "PonyTail",
        "joints": ["spring0", "spring1", "spring2"],
        "stiffness": 1.0,
        "dragForce": 0.3,
        "springBoneLimits": {
            "spring0": {"cone": {"angle": 0.4, "rotation": [0.0, 0.0, 0.0, 1.0]}},
            "spring1": {"hinge": {"angle": 0.7}},
            "spring2": {"spherical": {"pitch": [-0.3, 0.5], "yaw": [-0.4, 0.4]}},
        },
    }
    colliders = [{"node": "head", "shape": {"sphere": {"offset": [0, 0, 0], "radius": 0.1}}}]
    rig.normalize_document(doc, spring_chains=[chain], colliders=colliders)
    doc.write(src)

    # Roundtrip 1: normalize_glb without passing spring_chains preserves existing limits.
    stats1 = rig.normalize_glb(src, out_implicit)
    assert stats1["ok"] and stats1["has_khr_character"] is True and stats1["spring_bone_limit_count"] == 3
    report1 = rig.verify_vrm_core_glb(out_implicit, require_khr_character=True)
    assert report1["ok"], report1["errors"]
    assert report1["spring_bone_limit_count"] == 3
    limits1 = report1["rig"]["springBoneChains"][0]["springBoneLimits"]
    assert limits1["spring0"] == {"cone": {"angle": 0.4, "rotation": [0.0, 0.0, 0.0, 1.0]}}
    assert limits1["spring1"] == {"hinge": {"angle": 0.7}}
    assert limits1["spring2"] == {"spherical": {"pitch": [-0.3, 0.5], "yaw": [-0.4, 0.4]}}

    # Roundtrip 2: normalize_glb rebuilding spring_chains without explicit limits still preserves source limits.
    plain_chain = {"name": "PonyTail", "joints": ["spring0", "spring1", "spring2"], "stiffness": 1.2, "dragForce": 0.25}
    stats2 = rig.normalize_glb(out_implicit, out_rebuilt, spring_chains=[plain_chain], colliders=colliders)
    assert stats2["ok"] and stats2["has_khr_character"] is True and stats2["spring_bone_limit_count"] == 3
    report2 = rig.verify_vrm_core_glb(out_rebuilt, require_khr_character=True)
    assert report2["ok"], report2["errors"]
    assert report2["rig"]["springBoneChains"][0]["springBoneLimits"] == limits1


def test_avatar_recipe_schema_supports_all_14_static_traits():
    Draft202012Validator.check_schema(RECIPE_SCHEMA)
    validator = Draft202012Validator(RECIPE_SCHEMA)
    static_traits = RECIPE_SCHEMA["x-static-traits"]
    assert static_traits["body"] == [
        "muscle",
        "weight",
        "shoulderVolume",
        "hipVolume",
        "chestBuild",
        "agePosture",
    ]
    assert static_traits["face"] == [
        "jawWidth",
        "chinLength",
        "cheekFullness",
        "noseBridge",
        "noseWidth",
        "browHeight",
        "eyeTilt",
        "lipFullness",
    ]

    recipe = {
        "schemaVersion": "1.0.0",
        "baseArchetype": "hero_tripo_p2",
        "shaderMode": "stylized-pbr",
        "proportions": {
            "cartoon01": 0.55,
            "heightM": 1.74,
            "gender": 0.5,
            "age": 0.32,
            "muscle": 0.6,
            "weight": 0.4,
            "shoulderVolume": 0.35,
            "hipVolume": -0.25,
            "chestBuild": 0.2,
            "agePosture": -0.1,
            "jawWidth": 0.15,
            "chinLength": -0.2,
            "cheekFullness": 0.1,
            "noseBridge": 0.05,
            "noseWidth": -0.15,
            "browHeight": 0.25,
            "eyeTilt": -0.3,
            "lipFullness": 0.4,
        },
        "palette": {
            "skinHex": "#e6be9e",
            "hairHex": "#2f2926",
            "irisHex": "#4e9eb9",
            "suitPrimaryHex": "#24313f",
            "suitAccentHex": "#e5c37a",
        },
        "wearables": {
            "hair": "hair_swept_part",
            "undersuit": "undersuit_dome",
            "boots": "boots_plaza",
        },
    }
    validator.validate(recipe)

    bad_recipe = json.loads(json.dumps(recipe))
    bad_recipe["proportions"]["lipFullness"] = 1.5
    with pytest.raises(ValidationError):
        validator.validate(bad_recipe)
