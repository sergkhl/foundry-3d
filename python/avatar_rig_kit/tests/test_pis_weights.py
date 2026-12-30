"""Geometry-level tests for the offline weight solve."""

import numpy as np
import pytest
from avatar_rig_kit import pis_weights
from avatar_rig_kit._gltf import Document
from avatar_rig_kit.pis_weights import (
    Skeleton,
    anatomical_poses,
    pack_weights,
    refine_gltf,
    refine_weights,
    retention_report,
    section_retention,
    skin_vertices,
    unpack_weights,
)


def cylinder(twist=True):
    # Wrist test with a deliberately broad two-bone blend.
    u, a = np.meshgrid(np.linspace(0, 1, 21), np.arange(24) * np.pi / 12, indexing="ij")
    v = np.stack([u, 0.1 * np.sin(a), 0.1 * np.cos(a)], axis=-1).reshape(-1, 3)
    rings = np.arange(len(v)).reshape(u.shape)
    i, j = rings[:-1].ravel(), np.roll(rings[:-1], -1, axis=1).ravel()
    f = np.stack([i, j, j + 24, i + 24], axis=1)
    names = ["leftLowerArm", "leftHand"] + (["leftLowerArmTwist"] if twist else [])
    rest = np.tile(np.eye(4), (len(names), 1, 1))
    rest[1, 0, 3] = 1.0
    if twist:
        rest[2, 0, 3] = 0.5
    skel = Skeleton(tuple(names), np.array([-1, 0, 0][: len(names)]), rest)
    w = np.zeros((len(v), len(names)))
    w[:, 0], w[:, 1] = 1 - v[:, 0], v[:, 0]
    return v, f, rings, skel, w


@pytest.mark.parametrize("twist", [True, False])
def test_roll_retains_radius_and_volume(twist):
    v, f, rings, skel, w = cylinder(twist)
    out = refine_weights(v, f, skel, w)
    assert np.array_equal(out, refine_weights(v, f, skel, w))
    assert np.isfinite(out).all() and out.min() >= 0
    assert np.count_nonzero(out, axis=1).max() <= 4
    np.testing.assert_allclose(out.sum(axis=1), 1, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(out[rings[[0, -1]]], w[rings[[0, -1]]])
    if twist:
        assert out[:, 2].max() > 0.3
    for suffix in ("+", "-"):
        mid, end = anatomical_poses(skel)["leftWristTwist" + suffix]
        np.testing.assert_allclose(mid[1] @ mid[1], end[1], atol=1e-12)
        before = section_retention(v, skin_vertices(v, w, end), rings)
        after = section_retention(v, skin_vertices(v, out, end), rings)
        assert after["volume"] > before["volume"] + 0.06
        assert after["radius"] > before["radius"] + 0.035


def test_pins_seams_and_support():
    v, f, rings, skel, w = cylinder()
    v[rings[3, 0]] = v[rings[8, 0]]
    pins = rings[5]
    out = refine_weights(v, f, skel, w, pins=pins)
    fixed = np.r_[pins, rings[[3, 8], 0]]
    np.testing.assert_array_equal(out[fixed], w[fixed])
    mask = np.isin(np.arange(len(v)), pins)
    np.testing.assert_array_equal(out, refine_weights(v, f, skel, w, pins=mask))
    j, x = pack_weights(out)
    assert j.dtype == np.uint8 and x.dtype == np.float32
    np.testing.assert_allclose(unpack_weights(j, x, 3), out, atol=1e-7)


def test_gltf_palette_and_primitive_roundtrip(tmp_path):
    v, f, _, _, w = cylinder()
    doc = Document()
    doc.data["nodes"] = [
        {"name": "leftLowerArm", "children": [1, 2]},
        {"name": "leftHand", "translation": [1, 0, 0]},
        {"name": "leftLowerArmTwist", "translation": [0.5, 0, 0]},
    ]
    doc.data["skins"] = [{"joints": [0, 1, 2]}]
    joints, weights = pack_weights(w)
    attrs = {
        "POSITION": doc.add(v, "VEC3"),
        "JOINTS_0": doc.add(joints, "VEC4", 5121),
        "WEIGHTS_0": doc.add(weights, "VEC4"),
    }
    triangles = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
    doc.data["meshes"] = [
        {"primitives": [{"attributes": attrs, "indices": doc.add(triangles, "SCALAR", 5123)}]}
    ]
    out = refine_gltf(doc, 0)
    doc.write(tmp_path / "arm.glb")
    loaded = Document.read(tmp_path / "arm.glb")
    actual = unpack_weights(loaded.array(attrs["JOINTS_0"]), loaded.array(attrs["WEIGHTS_0"]), 3)
    np.testing.assert_allclose(actual, out, atol=1e-7)
    assert np.any(actual[:, 2])
    np.testing.assert_array_equal(loaded.array(attrs["POSITION"]), v.astype(np.float32))


def test_bad_inputs_rejected():
    v, f, _, skel, w = cylinder()
    for value in (np.nan, -1, 1.5):
        bad = w.copy()
        bad[15, 1] = value
        with pytest.raises(ValueError):
            refine_weights(v, f, skel, bad)
    with pytest.raises(ValueError):
        refine_weights(v, f, skel, w, pins=[len(v)])
    with pytest.raises(ValueError):
        pack_weights(np.full((1, 5), 0.2))
    with pytest.raises(ValueError):
        Skeleton(tuple(map(str, range(97))), np.full(97, -1), np.tile(np.eye(4), (97, 1, 1)))
    with pytest.raises(ValueError):
        Skeleton(("a", "b"), np.array([1, 0]), np.tile(np.eye(4), (2, 1, 1)))


def test_section_measurement_and_bidirectional_report():
    v, f, rings, skel, w = cylinder()
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    for scale in (0.5, 1.0, 2.0):
        posed = scale * (v @ rotation) + [2, 5, -2]
        expected = {"area": scale**2, "radius": scale, "volume": scale**3}
        assert section_retention(v, posed, rings) == pytest.approx(expected)
        assert section_retention(v, posed, rings[::-1]) == pytest.approx(expected)
    assert "volume" not in section_retention(v, v, [rings[0]])
    with pytest.raises(ValueError):
        section_retention(v, v, [rings[1], rings[2, :-1]])
    sections = {f"leftWristTwist{direction}": rings for direction in ("+", "-")}
    dst = refine_weights(v, f, skel, w)
    report = retention_report(v, skel, w, dst, sections)
    assert set(report) == set(sections)
    for row in report.values():
        assert row["count"] == len(rings)
        assert row["after"]["volume"] > row["before"]["volume"]
    assert report["leftWristTwist+"]["after"] == pytest.approx(report["leftWristTwist-"]["after"])


def canonical_palette():
    """Mirrored limb and roll joint locations in the canonical T-pose."""
    names, positions = ["hips"], [[0, 0.966, 0]]
    for side, sign in (("left", 1), ("right", -1)):
        for part, start, end in (
            ("UpperArm", (0.16, 1.42, -0.045), (0.44, 1.42, -0.045)),
            ("LowerArm", (0.44, 1.42, -0.045), (0.66, 1.42, -0.045)),
            ("UpperLeg", (0.09, 0.96, 0), (0.12, 0.55, 0)),
            ("LowerLeg", (0.12, 0.55, 0), (0.13, 0.12, 0)),
        ):
            names.extend([side + part, side + part + "Twist"])
            positions.extend([start, np.mean([start, end], axis=0)])
            if part.startswith("Lower"):
                names.append(side + ("Hand" if part.endswith("Arm") else "Foot"))
                positions.append(end)
        positions[-10:] = np.array(positions[-10:]) * [sign, 1, 1]
    rest = np.tile(np.eye(4), (len(names), 1, 1))
    rest[:, :3, 3] = positions
    rest[:, 0, 3] -= 0.00117
    return Skeleton(tuple(names), np.full(len(names), -1), rest)


def test_legacy_canonical_body_override_removed():
    for deleted in ("_canonical_body", "_pelvis", "_sparse"):
        assert not hasattr(pis_weights, deleted)
    v, f, _, skel, w = cylinder()
    with pytest.raises(TypeError, match="canonical_body"):
        refine_weights(v, f, skel, w, canonical_body=True)


def test_anatomical_forearm_roll_is_scale_and_translation_invariant():
    v, f, rings, _, _ = cylinder()
    skel = canonical_palette()
    names = skel.names
    lower, twist, hand = (names.index("left" + name) for name in ("LowerArm", "LowerArmTwist", "Hand"))
    v_arm = v * [0.22, 0.35, 0.35] + skel.rest[lower, :3, 3]
    src = np.zeros((len(v_arm), len(names)))
    hand_weight = np.clip((v_arm[:, 0] - 0.59) / 0.07, 0, 1)
    src[:, lower], src[:, hand] = 1 - hand_weight, hand_weight
    result = refine_weights(v_arm, f, skel, src, pins=rings[2])
    np.testing.assert_array_equal(result[rings[2]], src[rings[2]])
    np.testing.assert_allclose(result.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    assert result.min() >= 0 and (result > 0).sum(axis=1).max() <= 4
    assert result[:, twist].max() > 0.3
    assert np.all(result[:, [i for i, name in enumerate(names) if name.startswith("right")]] == 0)

    # Shifting and uniformly scaling mesh + skeleton must produce identical weights
    # (proving zero hardcoded protagonist millimeter overrides remain).
    shift = np.array([0.42, -0.35, 0.18])
    scale = 1.35
    shifted_rest = skel.rest.copy()
    shifted_rest[:, :3, 3] = shifted_rest[:, :3, 3] * scale + shift
    shifted_skel = Skeleton(skel.names, skel.parents, shifted_rest)
    shifted_result = refine_weights(v_arm * scale + shift, f, shifted_skel, src, pins=rings[2])
    np.testing.assert_allclose(shifted_result, result, atol=1e-12)


def test_inner_crease_defers_thigh_roll_on_shared_midline_without_mm_override():
    skel = canonical_palette()
    # A strip across the inner thigh crease. Keep the boundary pinned.
    x, y = np.meshgrid([-0.09, -0.06, -0.01, 0, 0.01, 0.06, 0.09], [0.70, 0.77, 0.84, 0.89, 0.97])
    v = np.column_stack([x.ravel() - 0.00117, y.ravel(), np.full(x.size, 0.04)])
    ids = np.arange(x.size).reshape(x.shape)
    start = ids[:-1, :-1].ravel()
    f = start[:, None] + [0, 1, x.shape[1] + 1, x.shape[1]]
    left, right, twist_l, twist_r = map(
        skel.names.index, ("leftUpperLeg", "rightUpperLeg", "leftUpperLegTwist", "rightUpperLegTwist")
    )
    src = np.zeros((len(v), len(skel.names)))
    src[:, 0] = 0.3
    # Midline vertices share hips + leftUpperLeg + rightUpperLeg; outer interior columns are single-sided.
    for row in range(x.shape[0]):
        for col in range(x.shape[1]):
            idx = ids[row, col]
            if x[row, col] < -0.02:
                src[idx, right] = 0.7
            elif x[row, col] > 0.02:
                src[idx, left] = 0.7
            else:
                src[idx, left] = 0.35
                src[idx, right] = 0.35
    result = refine_weights(v, f, skel, src)
    np.testing.assert_allclose(result.sum(axis=1), 1, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(result[ids[[0, -1]]], src[ids[[0, -1]]])
    assert np.isfinite(result).all() and result.min() >= 0
    assert np.count_nonzero(result, axis=1).max() <= 4
    crease = result[ids[2, 2:5]]
    assert np.all(crease[:, [0, left, right]] > 0)
    assert np.all(crease[:, [twist_l, twist_r]] == 0)
    np.testing.assert_allclose(crease[:, left], crease[::-1, right], atol=1e-12)
    assert result[ids[1, 1], twist_r] > 0 and result[ids[1, -2], twist_l] > 0


def test_invalid_palettes_pose_data_and_loose_points():
    v, f, rings, skel, w = cylinder()
    with pytest.raises(ValueError, match="Invalid pose pair"):
        refine_weights(v, f, skel, w, poses={"bad": np.zeros((1, 3, 4, 4))})
    with pytest.raises(ValueError):
        skin_vertices(v, w, np.full_like(skel.rest, np.nan))
    with pytest.raises(ValueError):
        anatomical_poses(skel, wrist_degrees=180)
    loose = np.vstack([v, [0.45, 0.4, 0]])
    src = np.vstack([w, w[rings[10, 0]]])
    out = refine_weights(loose, f, skel, src)
    np.testing.assert_array_equal(out[-1], src[-1])
