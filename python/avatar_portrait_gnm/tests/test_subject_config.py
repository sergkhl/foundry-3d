"""Unit tests for declarative subject.toml loading, validation, and GLB/manifest emission."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from avatar_portrait_gnm import (
    _gnm_export,
    _gnm_eyes,
    _gnm_fit,
    _gnm_hair,
    _gnm_io,
    _gnm_lips,
    portrait_face,
    portrait_skin,
    subject_config,
)
from avatar_rig_kit._gltf import Document
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[3]
SUBJECT_TOML = ROOT / "assets-library/tutors/realistic-female/subject.toml"
SCHEMA_PATH = ROOT / "contracts/tutor-bust.schema.json"


def test_realistic_female_subject_toml_loads_and_matches_module_constants():
    assert SUBJECT_TOML.is_file()
    raw_text = SUBJECT_TOML.read_text(encoding="ascii")
    assert "/Users/" not in raw_text
    assert "reference/" not in raw_text

    cfg = subject_config.load_subject_config(SUBJECT_TOML)
    assert cfg == subject_config.default_subject_config()
    assert cfg.schema_version == "1.0.0"
    assert cfg.id == "realistic-female"
    assert cfg.style == "realistic"
    assert cfg.glb_filename == "realistic_female.glb"
    assert cfg.reference.privacy_zone == "local_only"
    assert cfg.reference.front_side_filename == "reference_front_side.jpg"
    assert cfg.reference.hair_style_filename == "reference_hair_style.jpg"

    # Cross-check module wiring against declarative subject.toml
    np.testing.assert_allclose(_gnm_io.EYE_ANCHOR, cfg.eye_anchor)
    assert _gnm_io.OUTPUT.name == cfg.id
    assert _gnm_io.GLB.name == cfg.glb_filename

    assert _gnm_eyes.IRIS_UV_CENTER == list(cfg.eye_calibration.iris_uv_center)
    assert _gnm_eyes.IRIS_UV_RADIUS == cfg.eye_calibration.iris_uv_radius
    assert _gnm_eyes.GLOBE_MM == cfg.eye_calibration.globe_mm

    assert _gnm_lips.ORAL_LINING_RECT == cfg.oral_uv.lining_rect
    assert _gnm_lips.ORAL_CENTER == cfg.oral_uv.center
    assert _gnm_lips.WET_RADII == cfg.oral_uv.wet_radii
    assert _gnm_lips._GAPE_MM == cfg.lip_seal.gape_mm
    assert _gnm_lips._SEAL_SLOPE == cfg.lip_seal.seal_slope

    assert _gnm_fit._FRONT_BIND_XY == cfg.registration.front_bind_xy
    assert _gnm_fit._FRONT_BIND_SCALE == cfg.registration.front_bind_scale
    assert _gnm_fit._PROFILE_BIND_X == cfg.registration.profile_bind_x
    assert _gnm_fit._APERTURES == cfg.eye_calibration.apertures
    assert _gnm_fit._LID_ACTIONS == cfg.eye_calibration.lid_actions

    np.testing.assert_allclose(_gnm_hair.HAIRLINE, cfg.hair_groom.hairline_az_el)
    assert set(_gnm_hair.DRAPE_PATHS) == set(cfg.hair_groom.drape_paths_mm)
    assert portrait_face.FIBER_SRGB == cfg.face_geometry.fiber_srgb
    assert portrait_face.FIBER_ROUGHNESS == cfg.face_geometry.fiber_roughness
    assert portrait_face.CONJUNCTIVA_COLOR == cfg.face_geometry.conjunctiva_color
    assert portrait_face.CREPE_ROUGHNESS == cfg.face_geometry.crepe_roughness
    assert portrait_skin._SKIN_CFG == cfg.skin_projection
    assert _gnm_export.MATERIALS == cfg.materials.to_manifest_dict()


def test_subject_appearance_validates_against_tutor_bust_schema_and_emits_to_glb(monkeypatch):
    cfg = subject_config.load_subject_config(SUBJECT_TOML)
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)

    appearance_schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        **schema["properties"]["appearance"],
    }
    manifest_appearance = cfg.appearance.to_manifest_dict()
    Draft202012Validator(appearance_schema).validate(manifest_appearance)
    assert manifest_appearance["subjectConfigPath"] == "subject.toml"
    assert manifest_appearance["microStrandColors"]["upperLashHex"] == "#140e0c"
    assert manifest_appearance["microStrandColors"]["browHex"] == "#68594b"
    assert manifest_appearance["microStrandColors"]["transmittedTint"] == [1.25, 0.83, 0.53]
    assert manifest_appearance["eyePalette"]["irisTintHex"] == "#ffffff"
    assert manifest_appearance["eyePalette"]["scleraTintHex"] == "#ebe0d6"
    assert manifest_appearance["eyePalette"]["caruncleHex"] == "#ba746f"
    assert manifest_appearance["speechCalibration"]["profile"] == "realistic-female/lam-int8"
    assert manifest_appearance["speechCalibration"]["gains"]["jawOpen"] == pytest.approx(2.75)

    # Verify install_rig embeds portraitAppearance in both GLB root extras and scene[0] extras.
    from avatar_rig_kit import normalize_humanoid_rig as vrm

    parents = {
        "root": None,
        "hips": "root",
        "spine": "hips",
        "chest": "spine",
        "upperChest": "chest",
        "neck": "upperChest",
        "head": "neck",
        "leftEye": "head",
        "rightEye": "head",
        "leftShoulder": "upperChest",
        "leftUpperArm": "leftShoulder",
        "leftLowerArm": "leftUpperArm",
        "leftHand": "leftLowerArm",
        "rightShoulder": "upperChest",
        "rightUpperArm": "rightShoulder",
        "rightLowerArm": "rightUpperArm",
        "rightHand": "rightLowerArm",
    }
    for chain in _gnm_hair.SPRINGS:
        prev = "head"
        for joint in chain["joints"]:
            parents[joint] = prev
            prev = joint
    positions = {name: np.array([0.0, 1.0 + i * 0.01, 0.0]) for i, name in enumerate(parents)}
    for leg in vrm.VRM_LEG_NODES:
        positions[leg] = np.array([0.0, 0.5, 0.0])

    monkeypatch.setattr(_gnm_export, "skeleton", lambda: (parents, positions))
    monkeypatch.setattr(_gnm_export, "pivots_for_sockets", lambda pos: {})
    monkeypatch.setattr(_gnm_export, "_framing", lambda doc=None: dict(_gnm_export.FRAMING))

    doc = Document()
    _gnm_export.install_rig(doc, subject=cfg)
    expected = cfg.appearance.to_runtime_dict()
    assert doc.data["extras"]["portraitAppearance"] == expected
    assert doc.data["scenes"][0]["extras"]["portraitAppearance"] == expected
    assert doc.data["scenes"][0]["extras"]["foundryTutorBust"]["id"] == "realistic-female"

    # Verify manifest_for emits the appearance object and passes tutor-bust.schema.json.
    doc.data["meshes"] = [
        {
            "name": "Head",
            "primitives": [
                {"extras": {"name": name}}
                for name in (
                    "Head",
                    "Eye_Cornea_L",
                    "Eye_Cornea_R",
                    "Eye_TearLine",
                    "Eyelash_Upper_L",
                    "Eyelash_Upper_R",
                    "Eyelash_Lower_L",
                    "Eyelash_Lower_R",
                    "Eyebrow_L",
                    "Eyebrow_R",
                )
            ],
        },
        {
            "name": "Hair",
            "primitives": [{"extras": {"name": name}} for name, _ in _gnm_hair.HAIR_PARTS.values()],
        },
    ]
    doc.data["animations"] = [{"name": clip} for clip in _gnm_io.CLIPS]
    pack_report = {
        "bytes": 5_000_000,
        "geometry": {"splitHead": {"vertices": 4800, "morphTargetCount": 52}},
    }
    memory = {"denseMorphBytes": 4800 * 52 * 16, "totalBytes": 18_000_000}
    manifest = _gnm_export.manifest_for(doc.data, pack_report, memory, "a" * 64, subject=cfg)
    assert manifest["appearance"] == manifest_appearance
    Draft202012Validator(schema).validate(manifest)


def test_subject_config_rejects_unsafe_paths_and_invalid_values(tmp_path):
    bad_users = tmp_path / "bad_users.toml"
    bad_users.write_text(
        'schema_version = "1.0.0"\n[reference]\nfront_side_filename = "/Users/alice/ref.jpg"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Local user path|relative filename"):
        subject_config.load_subject_config(bad_users)

    with pytest.raises(ValueError, match="local_only"):
        subject_config.parse_subject_dict({"reference": {"privacy_zone": "public_asset"}})

    with pytest.raises(ValueError, match="relative filename"):
        subject_config.parse_subject_dict({"reference": {"front_side_filename": "../secret.jpg"}})

    with pytest.raises(ValueError, match="safe public relative POSIX path"):
        subject_config.parse_subject_dict({"appearance": {"subjectConfigPath": "reference/subject.toml"}})

    with pytest.raises(ValueError, match="subject.id"):
        subject_config.parse_subject_dict({"subject": {"id": "realistic-female-v1"}})

    with pytest.raises(ValueError, match="#rrggbb"):
        subject_config.parse_subject_dict(
            {"appearance": {"microStrandColors": {"upperLashHex": "not-a-color"}}}
        )

    with pytest.raises(ValueError, match="softKnee"):
        subject_config.parse_subject_dict(
            {"appearance": {"speechCalibration": {"aperture": {"softKnee": 0.9, "maxAperture": 0.5}}}}
        )

    with pytest.raises(FileNotFoundError):
        subject_config.load_subject_config(tmp_path / "missing.toml")

    # Copy valid subject.toml to tmp_path and load via GNM_SUBJECT_CONFIG env override.
    copied = tmp_path / "custom.toml"
    shutil.copyfile(SUBJECT_TOML, copied)
    loaded = subject_config.load_subject_config(copied)
    assert loaded.id == "realistic-female"
