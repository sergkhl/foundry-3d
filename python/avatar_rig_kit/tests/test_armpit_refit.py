"""Refitted broad phase and normal histograms retain the fail-closed tests."""

import numpy as np
import pytest
from avatar_rig_kit import armpit_qa as qa
from avatar_rig_kit._wearable_geometry import face_normals


def _hits(tree, vertices, faces):
    _, valid = face_normals(vertices[faces])
    return sorted(
        (int(min(i, j)), int(max(i, j)))
        for a, b in tree.pairs(vertices, valid)
        for i, j in zip(a, b, strict=True)
    )


@pytest.mark.parametrize("count", [3, 16, 17, 93, 8201])
def test_refit_matches_fresh_bvh_after_pose_and_return(count):
    # Include a partial leaf and a pair spanning distinct leaf batches.
    rng = np.random.default_rng(126)
    faces = np.arange(count * 3).reshape(count, 3)
    centers = np.zeros((count, 1, 3))
    centers[:, 0, 0] = np.arange(count) * 2.0
    rest = (centers + np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])).reshape(-1, 3)
    weld = np.arange(len(rest))
    tree = qa._ZoneIndex(rest, faces, weld)
    posed = rest.copy()
    posed[faces[-1]] = [[0.1, 0.1, -1], [0.1, 0.1, 1], [0.7, 0.1, 0]]
    posed[faces[1]] = [[0.2, 0.2, 0], [0.3, 0.2, 0], [0.2, 0.3, 0]]
    if count > 5:
        # Same weld across an attribute split, one degenerate face,
        # and deformed faces spanning arbitrarily refitted rest boxes.
        posed[faces[2]] = posed[faces[1]]
        posed[faces[3]] = 0
        weld[faces[2, 0]] = weld[faces[1, 0]]
        posed[faces[4 : min(count - 1, 36)]] = rng.normal(size=(min(count - 1, 36) - 4, 3, 3))
        tree = qa._ZoneIndex(rest, faces, weld)
    indices = np.arange(count)
    expected = sorted(qa._pair_intersections(posed, faces, weld, indices, indices, same_set=True))
    assert (0, count - 1) in expected
    assert _hits(tree, posed, faces) == expected
    assert _hits(tree, rest, faces) == []


def test_reusable_audit_retains_overlapping_regions_and_degenerate_failure():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.1, 0.1, -1], [0.1, 0.1, 1], [0.7, 0.1, 0]], float)
    f = np.array([[0, 1, 2], [3, 4, 5]])
    torso = np.array([True, False])
    arm = ~torso
    for zone in (np.ones(2, bool), torso):
        check = qa._prepare_audit(v, f, None, None, None, zone, torso, arm, 0.012, 0.0, True)
        crossed = check(v, None, "crossing")
        assert not crossed["ok"]
        assert crossed["arm_torso_intersection_count"] == 1
        assert crossed["zone_self_intersection_count"] == int(zone.all())
        collapsed = v.copy()
        collapsed[2] = collapsed[0]
        assert check(collapsed, None, "degenerate")["inverted_face_indices"] == [0]
        assert check(v, None, "crossing") == crossed


@pytest.mark.parametrize("channels", [3, 4])
def test_normal_histogram_matches_every_texel(channels):
    image = np.random.default_rng(22).integers(0, 256, (171, 132, channels), np.uint8)
    image[:, :, 2] = np.maximum(image[:, :, 2], 172)
    # A fully transparent pixel is still data in a packed normal.
    if channels == 4:
        image[:, :, 3] = 0
    image = image[:, ::2]
    check = qa.audit_normal_map_detail(image)
    ref = image[:, :, :3].astype(float)
    assert check["ok"]
    np.testing.assert_allclose(check["channel_std_u8"], ref.std((0, 1)), rtol=1e-12)
    np.testing.assert_allclose(check["channel_mean_u8"], ref.mean((0, 1)), rtol=1e-12)
