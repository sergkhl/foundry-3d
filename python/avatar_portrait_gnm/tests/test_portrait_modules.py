"""Public portrait builders, their CLI boundary and the exported material contracts."""

import ast
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from avatar_portrait_gnm import _gnm_export, _gnm_hair, _gnm_io, portrait_face, portrait_skin
from avatar_portrait_gnm import gnm_head_bust_baker as baker
from avatar_rig_kit import _tooling as tooling
from avatar_rig_kit.hair_card_gen import atlas_baker, curves_groom
from avatar_rig_kit.normalize_humanoid_rig import _spring_extension


def test_portable_builders_and_legacy_baker_api():
    exports = {
        portrait_skin: {
            "project_skin",
            "skin_maps",
            "raycast_thickness_mm",
            "roughness_variance_mipmaps",
            "micro_pore_tile",
            "wrinkle_tile",
            "wrinkle_normal_roughness",
        },
        portrait_face: {
            "build_head",
            "eye_parts",
            "tear_line",
            "oral_material",
            "lip_margin",
            "nostril_pockets",
            "dental_arch",
            "floor_tongue",
            "solve_oral_clearance",
            "jaw_silhouette_constraints",
            "build_bust",
            "spring_colliders",
        },
        curves_groom: {
            "create_hair_curves",
            "read_hair_curves",
            "build_groom_cards",
            "MicroStrand",
            "EncodedStrands",
            "encode_micro_strands",
        },
        atlas_baker: {"bake_strand_atlas", "strand_maps", "coverage_preserving_mipmaps"},
        baker: {
            "main",
            "cameras",
            "Head",
            "Frame",
            "Sweep",
            "OrthographicCamera",
            "check_reference",
            "gaze_rotation",
            "outlines",
            "lid_combinations",
            "triangle_distance_squared",
            "boundaries",
        },
    }
    sources = set(baker.baker_sources())
    for module, names in exports.items():
        assert Path(module.__file__).resolve() in sources
        assert names <= set(module.__all__)
        assert all(callable(getattr(module, name)) for name in names)
        assert all(not name.startswith("_") and hasattr(module, name) for name in module.__all__)
        assert len(set(module.__all__)) == len(module.__all__)
    assert baker.gaze_rotation is portrait_face.gaze_rotation
    assert baker.triangle_distance_squared is portrait_face.triangle_distance_squared
    assert baker.surface_clearance is portrait_face.surface_clearance
    assert baker.Sweep is _gnm_hair.Sweep
    assert _gnm_io.CLIPS is tooling.STUDY_CLIPS


def test_cli_import_is_lazy_and_preserves_all_stage_names(tmp_path):
    # The native dependency graph, local checkpoints and private input photo
    # must never be required merely to inspect or import the public API.
    filename = Path(baker.__file__).resolve()
    repo_root = filename.parents[3]
    env = {
        **os.environ,
        "GNM_BAKE_WORK": str(tmp_path / "work"),
        "PYTHONPATH": os.pathsep.join(
            [str(repo_root / "python/avatar_portrait_gnm"), str(repo_root / "python/avatar_rig_kit")]
        ),
    }
    code = """
import sys
from avatar_portrait_gnm import gnm_head_bust_baker, portrait_face, portrait_skin
from avatar_rig_kit.hair_card_gen import atlas_baker, curves_groom
assert not {'bpy', 'jax', 'gnm', 'cv2', 'scipy', 'trimesh'}.intersection(sys.modules)
"""
    subprocess.run(
        [sys.executable, "-B", "-c", code], cwd=filename.parents[1], env=env, timeout=20, check=True
    )
    proc = subprocess.run(
        [sys.executable, "-B", str(filename), "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        check=True,
        timeout=20,
        text=True,
    )
    steps = [
        "all",
        "bake",
        "audit",
        "predict_landmarks",
        "regress",
        "fit",
        "project_identity",
        "geometry",
        "shoulders",
        "skin_projection",
        "skin_maps",
        "secondary_maps",
        "hair_palette",
        "strand_atlas",
        "skull_field",
        "hair_maps",
        "groom",
        "motion",
        "encode",
        "build_raw",
        "pack",
        "roundtrip_check",
        "khronos_check",
        "likeness",
        "face_checks",
        "mouth_probe",
        "contact_scan",
        "anatomy",
        "gaze_clearance",
        "eye_sightlines",
        "lining_check",
        "oral_clearance",
        "study_check",
        "portraits",
        "expressions",
        "visemes",
        "portrait_sheet",
        "expression_sheet",
        "viseme_sheet",
        "publish",
    ]
    assert proc.stdout.split("{", 1)[1].split("}", 1)[0].split(",") == steps
    assert not (tmp_path / "work").exists()


def test_dead_hair_sources_are_absent_and_attribution_is_present():
    package = Path(atlas_baker.__file__).parent
    assert not (package / "ref_mesh2hair").exists()
    assert "ref_mesh2hair" not in (package / "README.md").read_text(encoding="ascii")
    notice = (package / "NOTICE").read_text(encoding="ascii")
    assert "ref_mesh2hair" not in notice
    assert "MIT License" in notice
    assert "Copyright (c) 2026 VibeGameEngine" in notice
    for path in baker.baker_sources():
        text = path.read_text(encoding="ascii")
        assert not any(name in text.lower() for name in ("chignon", "bun_roll", "bun_normals", "bun_center"))
        assert "0.00098 * smooth(0.063, 0.086" not in text
        for node in ast.walk(ast.parse(text)):
            # The portable Scalp geometry class remains a public export.
            if isinstance(node, ast.Constant) and path.name.startswith("_gnm_"):
                assert node.value != "Scalp"
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Constant)
                and node.value.value == 1
            ):
                for target in node.targets:
                    assert ast.unparse(target) not in {"alpha[:, dense]", "alpha[:, cols < 4]"}


def test_jaw_constraints_are_symmetric_and_exclude_the_interior():
    p = np.array(
        [
            [0.006, 0.205, 0.12],
            [0.018, 0.20, 0.12],
            [0.025, 0.18, 0.08],
            [0.004, 0.20, 0.12],
            [0.05, 0.20, 0.12],
        ]
    )
    for vertices in (p, p * [-1, 1, 1]):
        lock, priority = portrait_face.jaw_silhouette_constraints(vertices, [True, True, True, False, True])
        np.testing.assert_array_equal(lock, [True, False, False, False, False])
        assert priority[0] == priority[1] > priority[2] > 0
        np.testing.assert_array_equal(priority[3:], 0)
    with pytest.raises(ValueError):
        portrait_face.jaw_silhouette_constraints(p, [True])


def test_nasal_returns_leave_landmarks_and_overlying_skin_intact():
    # Mirror two small pockets. The last triangle on each side is exterior
    # skin sitting directly above the first, with its own UVs.
    xyz = (
        np.array(
            [
                [7, 263, 131],
                [9, 263, 131],
                [8, 261, 130],
                [7, 258, 135],
                [9, 258, 135],
                [7, 263, 138],
                [9, 263, 138],
                [8, 261, 138],
            ]
        )
        / 1000
    )
    uv = np.array([[2, 2], [14, 2], [8, 12], [2, 16], [14, 16], [2, 19], [14, 19], [8, 30]])
    faces = np.array([[0, 1, 2], [0, 2, 3], [2, 1, 4], [3, 2, 4], [5, 6, 7]])
    h = SimpleNamespace(
        xyz=np.vstack((xyz, xyz * [-1, 1, 1])),
        g={"skin": np.ones(16, bool), "skin_exterior": np.arange(16) % 8 >= 3},
        landmarks=np.array([2, 10]),
        faces=np.vstack((faces, faces[:, ::-1] + 8)),
        skin=np.ones(10, bool),
    )
    h.uv = np.vstack((uv, uv + [16, 0]))[h.faces] / 32
    inside, rim = portrait_face.nostril_pockets(h)
    np.testing.assert_array_equal(np.flatnonzero(inside), [0, 1, 2, 8, 9, 10])
    np.testing.assert_array_equal(rim, [3, 4, 11, 12])
    shifted = portrait_face._recess_nostrils(h, h.xyz, SimpleNamespace(rotation=np.eye(3)))
    moved = np.flatnonzero((shifted != h.xyz).any(1))
    np.testing.assert_array_equal(moved, [0, 1, 8, 9])
    change = (shifted - h.xyz)[moved] * 1000
    np.testing.assert_allclose(change, np.tile([0, 0.60, -0.44], (4, 1)))

    rgb = np.full((32, 32, 3), [180.0, 140, 115])
    orm = np.full((32, 32, 4), [200.0, 155, 125, 25])
    portrait_skin._shade_nostrils(h, rgb, orm)
    for x in (8, 24):
        np.testing.assert_allclose(orm[5, x] / 255, [0.09, 0.92, 0, 0])
        assert rgb[5, x, 2] < rgb[5, x, 1] < rgb[5, x, 0] < 100
        np.testing.assert_array_equal(rgb[22, x], [180, 140, 115])
        np.testing.assert_array_equal(orm[22, x], [200, 155, 125, 25])


def test_oral_materials_and_gltf_use_the_same_charts_and_highlights():
    files = {"teeth_gums": 7, "tongue": 11}
    for name, role in (
        ("Teeth_Gums_Upper", "Oral_Enamel"),
        ("Teeth_Gums_Lower", "Oral_Enamel"),
        ("Tongue", "Oral_Tongue"),
    ):
        oral = portrait_face.oral_material(role, upper=name.endswith("Upper"))
        material = _gnm_export.gltf_material(SimpleNamespace(material=role, name=name), files)
        pbr = material["pbrMetallicRoughness"]
        assert pbr["baseColorTexture"]["index"] == files[oral.texture]
        assert pbr["roughnessFactor"] == oral.roughness
        assert pbr.get("baseColorFactor", [1.0])[0] == oral.brightness
        assert material["extensions"]["KHR_materials_specular"]["specularFactor"] == oral.specular
        assert material["extras"]["udim"] == oral.udim
    assert portrait_face.oral_material("Oral_Enamel", upper=True).brightness > (
        portrait_face.oral_material("Oral_Enamel").brightness
    )
    with pytest.raises(ValueError):
        portrait_face.oral_material("unknown")


def test_hair_roles_atlas_and_spring_colliders_agree_with_the_rig():
    hair = _gnm_export.studio_hints()["hair"]
    assert hair["vertexAlpha"] == {"HairScalp": "COLOR_0.a"}
    assert hair["depthRGB"] == ["relief", "ao", "strandId"]
    assert hair["flowB"] == "strand normal Z"
    files = {"hair_blonde_albedo": 0, "hair_blonde_flow": 1, "hair_blonde_depth": 2}
    for name, role in _gnm_hair.HAIR_PARTS.values():
        part = SimpleNamespace(material=role, name=name, color=1 if name == "Hair_Scalp" else None)
        mat = _gnm_export.gltf_material(part, files)
        assert mat["name"] == mat["extras"]["role"] == role and role in hair["materials"]
        assert mat["extras"]["vertexColors"] == (role == "HairScalp")
        assert mat["alphaMode"] == "MASK" and mat["alphaCutoff"] == atlas_baker.HAIR_CUTOFF
    shapes = portrait_face.spring_colliders()
    expected = {"head", "neck", "upperChest", "leftShoulder", "rightShoulder"}
    assert {collider["node"] for collider in shapes} == expected
    bones = [joint for spring in _gnm_hair.SPRINGS for joint in spring["joints"]]
    ids = {key: i for i, key in enumerate([*sorted(expected), *bones])}
    extension = _spring_extension(_gnm_hair.SPRINGS, shapes, ids)
    assert 6 <= len(extension["springs"]) <= 8
    assert all(s["colliderGroups"] == [0] for s in extension["springs"])
    assert extension["colliderGroups"][0]["colliders"] == list(range(len(expected)))
    for coll in extension["colliders"]:
        kind, fields = next(iter(coll["shape"].items()))
        assert kind == ("sphere" if coll["node"] == ids["head"] else "capsule")
        assert 0 < fields["radius"] < 0.1
        if kind == "capsule":
            assert np.linalg.norm(np.subtract(fields["tail"], fields["offset"])) > 0
