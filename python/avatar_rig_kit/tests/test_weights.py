"""Unit tests for shared skeleton hierarchy, LBS skinning, and weight helpers."""

from __future__ import annotations

import importlib

import numpy as np
import pytest
from avatar_rig_kit._gltf import Document
from avatar_rig_kit._weights import (
    MAX_INFLUENCES,
    MAX_JOINTS,
    Skeleton,
    _rotation,
    pack_weights,
    skin_vertices,
    top_four,
    unpack_weights,
)


def _arm_skeleton():
    names = ("leftLowerArm", "leftHand", "leftLowerArmTwist")
    parents = np.array([-1, 0, 0])
    rest = np.tile(np.eye(4), (3, 1, 1))
    rest[1, 0, 3] = 1.0
    rest[2, 0, 3] = 0.5
    return Skeleton(names, parents, rest)


def test_pis_weights_module_retired():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("avatar_rig_kit.pis_weights")


def test_skeleton_hierarchy_transforms_and_from_gltf():
    skel = _arm_skeleton()
    local = np.broadcast_to(np.eye(3), (3, 3, 3)).copy()
    local[0] = _rotation("Z", 90.0)
    local[1] = _rotation("X", 90.0)
    mats = skel.transforms(local)
    assert mats.shape == (3, 4, 4)
    # Child joint inherits parent rotation about root origin (0, 0, 0).
    p_hand = np.array([[1.0, 0.0, 0.0]])
    w_hand = np.array([[0.0, 1.0, 0.0]])
    posed = skin_vertices(p_hand, w_hand, mats)
    np.testing.assert_allclose(posed, [[0.0, 1.0, 0.0]], atol=1e-12)
    # Offset point on hand rotates locally by +90 deg about X, then +90 deg about Z.
    p_tip = np.array([[1.0, 0.2, 0.0]])
    posed_tip = skin_vertices(p_tip, w_hand, mats)
    np.testing.assert_allclose(posed_tip, [[0.0, 1.0, 0.2]], atol=1e-12)

    # Resolve through an unskinned intermediate ancestor node in glTF.
    doc = Document()
    doc.data["nodes"] = [
        {"name": "leftLowerArm", "children": [1]},
        {"name": "unskinned_helper", "translation": [0.25, 0.0, 0.0], "children": [2, 3]},
        {"name": "leftHand", "translation": [0.75, 0.0, 0.0]},
        {"name": "leftLowerArmTwist", "translation": [0.25, 0.0, 0.0]},
    ]
    doc.data["skins"] = [{"joints": [0, 2, 3]}]
    from_doc = Skeleton.from_gltf(doc, skin=0)
    assert from_doc.names == skel.names
    np.testing.assert_array_equal(from_doc.parents, skel.parents)
    np.testing.assert_allclose(from_doc.rest, skel.rest, atol=1e-12)


def test_skeleton_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="1 to 96"):
        Skeleton(
            tuple(map(str, range(MAX_JOINTS + 1))),
            np.full(MAX_JOINTS + 1, -1),
            np.tile(np.eye(4), (MAX_JOINTS + 1, 1, 1)),
        )
    with pytest.raises(ValueError, match="Cyclic"):
        Skeleton(("a", "b"), np.array([1, 0]), np.tile(np.eye(4), (2, 1, 1)))
    singular = np.tile(np.eye(4), (1, 1, 1))
    singular[0, 0, 0] = 0.0
    with pytest.raises(ValueError, match="Singular"):
        Skeleton(("root",), np.array([-1]), singular)
    with pytest.raises(ValueError, match="Invalid parent"):
        Skeleton(("a",), np.array([1]), np.tile(np.eye(4), (1, 1, 1)))
    skel = _arm_skeleton()
    with pytest.raises(ValueError, match="3x3 rotation"):
        skel.transforms(np.zeros((2, 3, 3)))


def test_rotation_is_proper_orthogonal():
    for axis in ("X", "Y", "Z"):
        r = _rotation(axis, 37.5)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(r) == pytest.approx(1.0)
    np.testing.assert_allclose(_rotation("Z", 90.0) @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(_rotation("X", 90.0) @ [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(_rotation("Y", 90.0) @ [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], atol=1e-12)


def test_pack_unpack_weights_and_duplicate_slot_accumulation():
    dense = np.array(
        [
            [0.6, 0.0, 0.4, 0.0, 0.0],
            [0.1, 0.2, 0.3, 0.4, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    joints, values = pack_weights(dense)
    assert joints.dtype == np.uint8 and values.dtype == np.float32
    assert joints.shape == (3, MAX_INFLUENCES) and values.shape == (3, MAX_INFLUENCES)
    np.testing.assert_allclose(unpack_weights(joints, values, 5), dense, atol=1e-7)

    # Duplicate joint indices in glTF streams sum additively.
    dup_j = np.array([[2, 2, 0, 0]], dtype=np.uint8)
    dup_w = np.array([[0.3, 0.4, 0.3, 0.0]], dtype=np.float32)
    expanded = unpack_weights(dup_j, dup_w, 4)
    np.testing.assert_allclose(expanded, [[0.3, 0.0, 0.7, 0.0]], atol=1e-7)

    # Compact (< 4 joints) dense matrix pads cleanly to 4 slots.
    small = np.array([[0.25, 0.75]], dtype=np.float64)
    sj, sw = pack_weights(small)
    assert sj.tolist() == [[1, 0, 0, 0]]
    np.testing.assert_allclose(sw, [[0.75, 0.25, 0.0, 0.0]], atol=1e-7)

    with pytest.raises(ValueError, match="at most four"):
        pack_weights(np.full((1, 5), 0.2))
    with pytest.raises(ValueError, match="sum to one"):
        pack_weights(np.array([[0.5, 0.2, 0.0, 0.0]]))


def test_top_four_clamps_normalizes_and_breaks_ties_stably():
    raw = np.array(
        [
            [0.05, 0.25, 0.25, 0.20, 0.15, 0.10],  # 6 influences -> keep 1, 2 (stable tie), 3, 4
            [0.0, 0.4, 0.0, 0.0, 0.0, 0.0],  # 1 influence -> zero-pad remaining indices to 0
        ],
        dtype=np.float64,
    )
    j, w = top_four(raw)
    assert j.dtype == np.uint16 and w.dtype == np.float32
    assert j.shape == (2, 4) and w.shape == (2, 4)
    assert j[0].tolist() == [1, 2, 3, 4]
    np.testing.assert_allclose(w[0], np.array([0.25, 0.25, 0.20, 0.15]) / 0.85, atol=1e-6)
    assert j[1].tolist() == [1, 0, 0, 0]
    np.testing.assert_allclose(w[1], [1.0, 0.0, 0.0, 0.0], atol=1e-7)

    # Fewer than 4 joints still returns VEC4 streams.
    j2, w2 = top_four(np.array([[0.3, 0.7]]))
    assert j2.tolist() == [[1, 0, 0, 0]]
    np.testing.assert_allclose(w2, [[0.7, 0.3, 0.0, 0.0]], atol=1e-7)

    with pytest.raises(ValueError, match="Non-finite or negative"):
        top_four(np.array([[-0.1, 1.1]]))
    with pytest.raises(ValueError, match="without any skin influence"):
        top_four(np.zeros((1, 4)))


def test_skin_vertices_validates_shapes_and_finiteness():
    skel = _arm_skeleton()
    v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    w = np.array([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]])
    identity = skel.transforms(np.broadcast_to(np.eye(3), (3, 3, 3)))
    np.testing.assert_allclose(skin_vertices(v, w, identity), v, atol=1e-12)
    with pytest.raises(ValueError, match="Incompatible"):
        skin_vertices(v, w, np.full_like(skel.rest, np.nan))
    with pytest.raises(ValueError, match="Incompatible"):
        skin_vertices(v[:1], w, identity)
