"""Wire interoperability and negative controls for geometric QA."""

import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest
from avatar_rig_kit._face3d import ARKIT_NAMES
from avatar_rig_kit.trait_basis import (
    ALL_SOCKETS,
    BODY_TRAITS,
    FACE_TRAITS,
    JOINTS,
    MODULAR_BODY_TRAITS,
    MODULAR_FACE_TRAITS,
    MODULAR_TRAIT_NAMES,
    SOCKETS,
    TRAIT_NAMES,
    Eye,
    Trait,
    TraitBasis,
    assert_welded_seam,
    blender_head_groups,
    canonical_face_selections,
    dental_clearance,
    encode_trait_basis,
    expression_extremes,
    read_trait_basis,
    sculpt_body,
    sculpt_face,
    self_intersections,
    sphere_clearance,
    validate_extremes,
    write_trait_basis,
)


def example(tier="desktop"):
    records = {}
    for name in reversed(TRAIT_NAMES):
        body = name in BODY_TRAITS
        x = np.zeros((9 if body else 12, 3))
        x[[1, 3, 6]] = [[0.001, 0.003, -0.002], [0, -0.004, 0], [0.004, 0.0002, 0]]
        records[name] = Trait({"Body" if body else "Head": x})
    records["eyeTilt"].joint_deltas["rightEye"] = [0, 0.0007, 0]
    records["noseBridge"].socket_deltas["Socket_EyeBridge"] = [0, 0, 0.002]
    return TraitBasis(tier, records)


@pytest.mark.parametrize("tier", ["desktop", "mobile"])
def test_wire(tier, tmp_path):
    src = example(tier)
    path = tmp_path / "traits.bin"
    write_trait_basis(path, src)
    raw = path.read_bytes()
    assert raw == encode_trait_basis(src)
    magic, version, n, reserved = struct.unpack_from("<4sIII", raw)
    assert (magic, version, reserved, n % 4, len(raw) % 4) == (b"F3DT", 1, 0, 0, 0)
    header = json.loads(raw[16 : 16 + n])
    assert header["tier"] == tier and header["quantization"] == "int16_scale"
    assert header["meshes"] == {"Body": {"vertexCount": 9}, "Head": {"vertexCount": 12}}
    assert tuple(t["name"] for t in header["traits"]) == BODY_TRAITS + FACE_TRAITS
    payload = raw[16 + n :]
    for i, record in enumerate(header["traits"]):
        assert set(record["jointDeltas"]) == set(JOINTS)
        assert set(record["socketDeltas"]) == set(SOCKETS)
        ref = record["meshes"]["Body" if i < 6 else "Head"]
        assert ref["count"] == 3
        assert ref["indicesByteOffset"] == i * 32 and ref["deltasByteOffset"] == i * 32 + 12
        assert struct.unpack_from("<3I", payload, i * 32) == (1, 3, 6)
        assert struct.unpack_from("<9h", payload, i * 32 + 12)[4] == -32767
        assert payload[i * 32 + 30 : i * 32 + 32] == b"\x00\x00"
    basis = read_trait_basis(path, expected_counts={"Body": 9, "Head": 12})
    assert basis.tier == tier
    assert basis.traits["eyeTilt"].joint_deltas["rightEye"] == [0, 0.0007, 0]
    assert basis.traits["noseBridge"].socket_deltas["Socket_EyeBridge"] == [0, 0, 0.002]
    for name, trait in src.traits.items():
        for mesh, delta in trait.meshes.items():
            expected = -delta
            actual = basis.apply(mesh, np.zeros_like(delta), {name: -1})
            np.testing.assert_allclose(actual, expected, rtol=0, atol=0.004 / 65534 + 1e-9)


def test_corrupt_prefix_or_payload():
    raw = encode_trait_basis(example())
    start = 16 + struct.unpack_from("<I", raw, 8)[0]
    for offset, value in ((0, 1), (4, 2), (8, 31), (12, 1), (start, 5000), (start + 4, 1)):
        bad = bytearray(raw)
        struct.pack_into("<I", bad, offset, value)
        with pytest.raises(ValueError):
            read_trait_basis(bad)
    for bad in (raw[:8], raw[:-2], raw + b"junk", raw[:start]):
        with pytest.raises(ValueError):
            read_trait_basis(bad)
    with pytest.raises(ValueError):
        read_trait_basis(raw, expected_counts={"Head": 9, "Body": 12})


@pytest.mark.parametrize(
    "field,value",
    [
        ("scale", -1),
        ("scale", float("nan")),
        ("count", 10),
        ("indicesByteOffset", 12),
        ("deltasByteOffset", 6),
        ("deltasByteOffset", 100000),
    ],
)
def test_corrupt_header(field, value):
    raw = encode_trait_basis(example())
    start = 16 + struct.unpack_from("<I", raw, 8)[0]
    h = json.loads(raw[16:start])
    h["traits"][0]["meshes"]["Body"][field] = value
    encoded = json.dumps(h).encode()
    encoded += b" " * (-len(encoded) % 4)
    with pytest.raises(ValueError):
        read_trait_basis(struct.pack("<4sIII", b"F3DT", 1, len(encoded), 0) + encoded + raw[start:])


def test_stationary_seam_and_missing_traits():
    basis = example()
    b, h = np.zeros((9, 3)), np.zeros((12, 3))
    seam = [(0, 0), (8, 11)]
    assert_welded_seam(basis, b, h, seam)
    basis.traits["jawWidth"].meshes["Head"][0, 1] = 0.001
    with pytest.raises(ValueError, match="jawWidth"):
        assert_welded_seam(basis, b, h, seam)
    del basis.traits["muscle"]
    with pytest.raises(ValueError):
        encode_trait_basis(basis)


def test_sdf_rejects_an_interior_cut_even_when_all_vertices_clear():
    t = np.array([[[-3, -2, 0.4], [3, -2, 0.4], [0, 2, 0.4]]])
    assert np.linalg.norm(t, axis=-1).min() > 1
    assert sphere_clearance(t, [0, 0, 0], 1)[0] == pytest.approx(-0.6)
    assert sphere_clearance(t + [0, 0, 1], [0, 0, 0], 1)[0] > 0
    assert dental_clearance(t, [[0, 0, 0.5]], 0, 0.2)[0] < 0
    assert dental_clearance(t, [[0, 0, 0.3]], 0, 0.2)[0] > 0


def test_triangle_cuts_and_coplanar_overlays():
    a = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    b = np.array([[0.1, 0.1, -1], [0.1, 0.1, 1], [1, 0.1, 0]])
    f = np.arange(6).reshape(2, 3)
    assert self_intersections(np.vstack([a, b]), f) == [(0, 1)]
    assert self_intersections(np.vstack([a, a + 0.0]), f) == [(0, 1)]
    assert not self_intersections(np.vstack([a, a + [0.6, 0.6, 0]]), f)
    assert not self_intersections(np.vstack([a, b]), [[0, 1, 2], [1, 3, 4]])


def test_body_fields_are_mirrored_and_leave_attachment_boundaries_fixed():
    # The hip and upper torso centre lines were measured separately.
    samples = [[0.09 - 0.00117, 0.875, 0.08], [0.10 - 0.00157, 1.45, 0.054]]
    other_side = [[-0.09 - 0.00117, 0.875, 0.08], [-0.10 - 0.00157, 1.45, 0.054]]
    pins = [[0.12, 0, 0], [0.023, 1.482, 0.05], [0.678, 1.42, -0.044]]
    fields = sculpt_body(samples + other_side + pins)
    assert tuple(fields) == BODY_TRAITS
    for trait in fields.values():
        d = trait.meshes["Body"]
        np.testing.assert_array_equal(d[4:], 0)
        np.testing.assert_allclose(d[:2] * [-1, 1, 1], d[2:4], atol=1e-12)
    assert fields["hipVolume"].meshes["Body"][0, 0] > 0.01


def test_landmark_offsets_move_hard_inserts_and_keep_the_neck_fixed():
    joint = {
        "head": [0, 1.55, -0.01],
        "leftEye": [0.033, 1.616, 0.057],
        "rightEye": [-0.033, 1.616, 0.057],
        "jaw": [0, 1.536, 0.075],
    }
    handles = {k: {"worldPos": joint["head"]} for k in SOCKETS}
    handles["Socket_EyeBridge"] = {"worldPos": [0, 1.613, 0.090]}
    landmarks = {"joints": joint, "sockets": handles, "face": {"mouthCenter": [0, 1.553, 0.09]}}
    shell = [[0.05, 1.542, 0.06], [-0.05, 1.542, 0.06], [0.01, 1.482, 0.02], joint["jaw"]]
    head = shell + [joint["leftEye"], joint["rightEye"], [0, 1.553, 0.065]]
    groups = {"SkinShell": np.arange(4), "GlobeLeft": [4], "GlobeRight": [5], "MouthCavity": [6]}
    fields = sculpt_face(head, landmarks, groups)
    assert tuple(fields) == FACE_TRAITS
    for trait in fields.values():
        d = trait.meshes["Head"]
        np.testing.assert_array_equal(d[2], 0)
        np.testing.assert_allclose(d[0] * [-1, 1, 1], d[1], atol=1e-12)
        for idx, key in enumerate(("leftEye", "rightEye"), 4):
            np.testing.assert_array_equal(d[idx], trait.joint_deltas[key])
    np.testing.assert_allclose(fields["eyeTilt"].joint_deltas["leftEye"], [0, 0.00072, 0])
    chin = fields["chinLength"]
    np.testing.assert_array_equal(chin.joint_deltas["jaw"], chin.meshes["Head"][3])
    assert chin.joint_deltas["jaw"][1] < -0.001
    assert fields["noseBridge"].socket_deltas["Socket_EyeBridge"][2] > 0.005


def face_fixture():
    # Two lids in front of analytic eyeballs and a lip in front of an incisor.
    panel = np.array([[-0.012, -0.01, 0], [0.012, -0.01, 0], [0, 0.012, 0]])
    points = np.vstack(
        [
            panel + [0.03, 0, 0.012],
            panel + [-0.03, 0, 0.012],
            panel + [0, -0.06, 0.05],
            [[0.03, 0, 0.01], [-0.03, 0, 0.01], [0, -0.06, 0.039]],
        ]
    )
    faces = np.arange(9).reshape(3, 3)
    morphs = {key: np.zeros_like(points) for key in ARKIT_NAMES}
    selections = {
        "eyes": {
            "leftEye": Eye((0.03, 0, 0), np.array([9]), np.array([0])),
            "rightEye": Eye((-0.03, 0, 0), np.array([10]), np.array([1])),
        },
        "lip_faces": [2],
        "teeth": [11],
        "backend": "numpy",
    }
    records = {key: Trait({}) for key in TRAIT_NAMES}
    displacement = np.zeros_like(points)
    displacement[:3, 2] = 0.001
    records["jawWidth"] = Trait({"Head": displacement})
    return TraitBasis("mobile", records), points, faces, morphs, selections


def test_blender_groups_follow_reordered_uv_splits_and_reject_a_different_rest_mesh():
    group = SimpleNamespace(name="Vermilion", index=0)
    tag = SimpleNamespace(group=0, weight=1.0)
    vertices = [
        SimpleNamespace(co=(0, -2, 1), groups=[tag]),
        SimpleNamespace(co=(1, -2, 1), groups=[]),
    ]
    head = SimpleNamespace(data=SimpleNamespace(vertices=vertices), vertex_groups=[group])
    split = np.array([[1, 1, 2], [0, 1, 2], [0, 1, 2]])
    np.testing.assert_array_equal(blender_head_groups(head, split)["Vermilion"], [1, 2])
    with pytest.raises(ValueError, match="Incomplete"):
        blender_head_groups(head, split[1:])
    with pytest.raises(ValueError, match="rest positions"):
        blender_head_groups(head, split + 1)
    vertices.append(vertices[0])
    with pytest.raises(ValueError, match="Ambiguous"):
        blender_head_groups(head, split)


def test_named_regions_recover_the_sdf_sweep_across_a_split():
    basis, v, f, morphs, expected = face_fixture()
    landmarks = {"joints": {k: eye.center for k, eye in expected["eyes"].items()}}
    landmarks["joints"]["head"] = [0, 0, 0]
    groups = {
        "SkinShell": np.arange(9),
        "UpperLidLeft": [12],
        "LowerLidLeft": [12],
        "UpperLidRight": [3],
        "LowerLidRight": [4],
        "GlobeLeft": [9],
        "GlobeRight": [10],
        "Vermilion": [6],
        "MaxillaryArch": [11],
        "MandibularArch": [11],
    }
    reference = validate_extremes(basis, v, f, morphs, **expected)
    split = np.r_[np.arange(len(v)), 0]
    v = v[split]
    morphs = {name: field[split] for name, field in morphs.items()}
    meshes = basis.traits["jawWidth"].meshes
    meshes["Head"] = meshes["Head"][split]
    selections = canonical_face_selections(v, f, landmarks, groups)
    assert selections["weld"][-1] == 0
    np.testing.assert_array_equal(selections["eyes"]["leftEye"].lid_faces, [0])
    np.testing.assert_array_equal(selections["lip_faces"], [2])
    assert validate_extremes(basis, v, f, morphs, backend="numpy", **selections) == reference
    del groups["SkinShell"]
    with pytest.raises(ValueError, match="SkinShell"):
        canonical_face_selections(v, f, landmarks, groups)


def test_corner_sweep_uses_summed_morphs_and_signed_clearances():
    basis, v, f, morphs, groups = face_fixture()
    report = validate_extremes(basis, v, f, morphs, **groups)
    assert report["ok"] and report["samples"] == 2 * 85 and report["clippingCount"] == 0
    assert report["minEyeClearance"] == pytest.approx(0.001)
    # An 11 mm axial gap with the gradient bound for a 12 mm half-arch.
    assert report["minDentalClearance"] == pytest.approx(0.011 / np.hypot(1, 2 * 28 * 0.012))
    # Both channels clear alone. At the negative trait corner, all eight
    # combinations containing both channels must fail regardless of the other three.
    morphs["eyeBlinkLeft"][:3, 2] = -0.0006
    morphs["mouthSmileLeft"][:3, 2] = -0.0006
    report = validate_extremes(basis, v, f, morphs, fail_fast=False, **groups)
    assert not report["ok"] and report["clippingCount"] == 8
    failed = {case["expression"] for case in report["failures"]}
    assert {"openSmileBlink", "jawOpen+mouthSmile+eyeBlink+mouthFunnel+browDown"} <= failed
    assert all(case["traits"] == {"jawWidth": -1} for case in report["failures"])
    with pytest.raises(ValueError, match=r"mouthSmile\+eyeBlink"):
        validate_extremes(basis, v, f, morphs, **groups)
    with pytest.raises(ValueError, match="ARKit-52"):
        expression_extremes({"jawOpen": np.zeros_like(v)})


def test_combined_oral_extremes_cover_opposing_corner_motion():
    basis, v, f, morphs, groups = face_fixture()
    # Translate a tooth by 6 mm on a smile and another 6 mm on a funnel.
    # Either is safe by itself in this 11 mm gap.
    morphs["mouthSmileLeft"][11, 2] = 0.003
    morphs["mouthSmileRight"][11, 2] = 0.003
    morphs["mouthFunnel"][11, 2] = 0.006
    report = validate_extremes(basis, v, f, morphs, fail_fast=False, **groups)
    assert report["expressions"] == 85
    assert report["clippingCount"] == 16
    failed = {case["expression"] for case in report["failures"]}
    assert len(failed) == 8 and "mouthSmile+mouthFunnel" in failed
    assert all("mouthSmile" in name and "mouthFunnel" in name for name in failed)


def test_teeth_clipping_and_malformed_selections_are_detected():
    basis, v, f, morphs, groups = face_fixture()
    morphs["jawOpen"][11, 2] = 0.012
    with pytest.raises(ValueError, match="jawOpen"):
        validate_extremes(basis, v, f, morphs, **groups)
    with pytest.raises(ValueError, match="selection"):
        validate_extremes(basis, v, f, morphs, **{**groups, "teeth": [-1]})
    weld = np.arange(len(v))
    weld[2] = 1
    with pytest.raises(ValueError, match="Diverging"):
        validate_extremes(basis, v, f, morphs, weld=weld, **groups)


def modular_example(asset_id="protagonist-masculine", tier="desktop"):
    records = {}
    for idx, name in enumerate(reversed(MODULAR_TRAIT_NAMES)):
        is_body = name in MODULAR_BODY_TRAITS
        body_d = np.zeros((10, 3))
        body_d[[1, 4, 7]] = [
            [0.002, 0.001, -0.001],
            [-0.003, 0.002, 0.001],
            [0.001, -0.002, 0.003],
        ]
        head_d = np.zeros((14, 3))
        head_d[[2, 5, 9]] = [
            [0.001, 0.002, 0.0015],
            [-0.001, -0.0015, 0.002],
            [0.0, 0.001, -0.0025],
        ]
        if name == "age":
            # Modular age sculpts BOTH Body and Head meshes simultaneously.
            meshes = {"Body": body_d * 0.8, "Head": head_d * 0.9}
        elif is_body:
            meshes = {"Body": body_d}
        else:
            meshes = {"Head": head_d * (1.0 + 0.02 * idx)}
        records[name] = Trait(meshes)
    records["build"].socket_deltas["Socket_Chest"] = [0.0, 0.004, 0.009]
    records["build"].socket_deltas["Socket_Back"] = [0.0, 0.003, -0.008]
    records["build"].socket_deltas["Socket_Waist"] = [0.0, -0.002, 0.005]
    records["age"].joint_deltas["jaw"] = [0.0, -0.0012, 0.0008]
    records["eyeBrow_arched"].joint_deltas["leftEye"] = [0.0, 0.0005, 0.0]
    records["nose_aquiline"].socket_deltas["Socket_EyeBridge"] = [0.0, 0.001, 0.003]
    return TraitBasis(tier, records, asset_id=asset_id)


@pytest.mark.parametrize("asset_id", ["protagonist-masculine", "protagonist-feminine"])
@pytest.mark.parametrize("tier", ["desktop", "mobile"])
def test_modular_19_trait_basis_roundtrip_and_7_sockets(asset_id, tier, tmp_path):
    assert len(MODULAR_BODY_TRAITS) == 2
    assert len(MODULAR_FACE_TRAITS) == 17
    assert len(MODULAR_TRAIT_NAMES) == 19
    assert len(ALL_SOCKETS) == 7

    src = modular_example(asset_id=asset_id, tier=tier)
    path = tmp_path / f"{asset_id}_{tier}.bin"
    write_trait_basis(path, src)
    raw = path.read_bytes()
    assert raw == encode_trait_basis(src)

    magic, version, header_len, reserved = struct.unpack_from("<4sIII", raw)
    assert (magic, version, reserved, header_len % 4, len(raw) % 4) == (b"F3DT", 1, 0, 0, 0)
    header = json.loads(raw[16 : 16 + header_len])
    assert header["assetId"] == asset_id
    assert header["tier"] == tier
    assert header["meshes"] == {"Body": {"vertexCount": 10}, "Head": {"vertexCount": 14}}
    assert tuple(t["name"] for t in header["traits"]) == MODULAR_TRAIT_NAMES
    assert set(header["traits"][1]["meshes"]) == {"Body", "Head"}  # age affects both meshes
    for record in header["traits"]:
        assert set(record["jointDeltas"]) == set(JOINTS)
        assert set(record["socketDeltas"]) == set(ALL_SOCKETS)

    restored = read_trait_basis(path, expected_counts={"Body": 10, "Head": 14})
    assert restored.asset_id == asset_id
    assert restored.tier == tier
    assert set(restored.traits) == set(MODULAR_TRAIT_NAMES)
    assert restored.traits["build"].socket_deltas["Socket_Chest"] == [0.0, 0.004, 0.009]
    assert restored.traits["build"].socket_deltas["Socket_Back"] == [0.0, 0.003, -0.008]
    assert restored.traits["build"].socket_deltas["Socket_Waist"] == [0.0, -0.002, 0.005]
    assert restored.traits["age"].joint_deltas["jaw"] == [0.0, -0.0012, 0.0008]
    assert restored.traits["nose_aquiline"].socket_deltas["Socket_EyeBridge"] == [0.0, 0.001, 0.003]

    # Verify apply works on both Body and Head, including age affecting both meshes together.
    neutral_body = np.zeros((10, 3), dtype=np.float32)
    neutral_head = np.zeros((14, 3), dtype=np.float32)
    body_out = restored.apply("Body", neutral_body, {"build": 0.5, "age": 1.0})
    expected_body = 0.5 * src.traits["build"].meshes["Body"] + src.traits["age"].meshes["Body"]
    np.testing.assert_allclose(body_out, expected_body, rtol=0, atol=1e-6)

    head_out = restored.apply("Head", neutral_head, {"age": 1.0, "faceArchetype_sculpted": 0.75})
    expected_head = (
        src.traits["age"].meshes["Head"] + 0.75 * src.traits["faceArchetype_sculpted"].meshes["Head"]
    )
    np.testing.assert_allclose(head_out, expected_head, rtol=0, atol=1e-6)


def test_legacy_basis_supports_optional_torso_sockets_and_rejects_bad_asset_ids():
    legacy = example("desktop")
    legacy.traits["chestBuild"].socket_deltas["Socket_Chest"] = [0.0, 0.002, 0.011]
    raw = encode_trait_basis(legacy)
    restored = read_trait_basis(raw)
    assert restored.asset_id == "protagonist-human"
    assert set(restored.traits["chestBuild"].socket_deltas) == set(ALL_SOCKETS)
    assert restored.traits["chestBuild"].socket_deltas["Socket_Chest"] == [0.0, 0.002, 0.011]

    # Reject invalid asset_id values fail-closed.
    for bad_id in ("", "Protagonist", "-leading", "bad_underscore", "bad/slash"):
        with pytest.raises(ValueError, match="asset_id"):
            TraitBasis("desktop", legacy.traits, asset_id=bad_id)

    # Reject unknown trait names in apply() on modular basis.
    mod = modular_example()
    with pytest.raises(ValueError, match="Unknown mesh or trait"):
        mod.apply("Body", np.zeros((10, 3)), {"muscle": 0.5})

