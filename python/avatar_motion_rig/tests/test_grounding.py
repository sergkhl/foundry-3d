"""Native-rate cyclic grounding across differing skinned soles."""

from dataclasses import replace

import numpy as np
import pytest
from avatar_motion_rig import AvatarClip, ground_stride, resample_clip
from avatar_motion_rig.anim_rig_qa import compute_sole_clearances


def _geometry(left=0.0, right=0.0, reach=0.0):
    rig = {
        "names": ["hips", "leftFoot", "rightFoot"],
        "parents": [-1, 0, 0],
        "positions": [[0, 1, 0], [0.1, 0.1, 0], [-0.1, 0.1, 0]],
    }
    vertices = np.array([[0.1, left, reach], [-0.1, right, reach]])
    return rig, vertices, np.eye(3)[1:]


def _stride(angles=(0, 0, 0), height=1.0):
    q = np.zeros((3, 2, 4), np.float32)
    half = np.radians(angles)[:, None] / 2
    q[..., 0] = np.sin(half)
    q[..., 3] = np.cos(half)
    return AvatarClip(
        "walk",
        30,
        True,
        1.0,
        ("leftFoot", "rightFoot"),
        q,
        np.tile(np.array([0.0, height, 0.0], np.float32), (3, 1)),
        root_pos=np.array([[0, 0, 0], [0.01, 0, 0.25], [0, 0, 0.5]], np.float32),
        foot_contacts=np.ones((3, 2), bool),
    )


def _verify(fitted, tiers):
    for steps in (1, 8, 32):
        dense = resample_clip(fitted, steps)
        for geometry in tiers:
            gaps = compute_sole_clearances(dense, *geometry)
            assert gaps.min() >= 0
            assert gaps[dense.foot_contacts].max() < 0.002
    for track in (fitted.rot_xyzw, fitted.hips_pos, fitted.foot_contacts):
        np.testing.assert_array_equal(track[0], track[-1])


def test_ground_stride_fixes_interpolated_sink_and_preserves_horizontal_travel():
    # The two keyed pitches lift both soles. Slerp passes through flat at
    # the midpoint and sinks the lower of the two tiers into the floor.
    clip = _stride((10, -10, 10), height=0.9998)
    tiers = [_geometry(0.00025, 0.00025), _geometry()]
    assert ground_stride(clip, tiers, substeps=1) is clip
    assert compute_sole_clearances(resample_clip(clip, 32), *tiers[1]).min() < 0
    before = clip.hips_pos.copy()
    fitted = ground_stride(clip, iter(tiers))
    assert fitted is not clip and fitted.fps == clip.fps
    np.testing.assert_array_equal(clip.hips_pos, before)
    np.testing.assert_array_equal(fitted.rot_xyzw, clip.rot_xyzw)
    np.testing.assert_array_equal(fitted.root_pos, clip.root_pos)
    np.testing.assert_array_equal(fitted.foot_contacts, clip.foot_contacts)
    _verify(fitted, tiers)
    assert ground_stride(fitted, tiers) is fitted


def test_opposing_plants_use_local_ankle_pitch_when_height_alone_is_infeasible():
    tiers = [_geometry(-0.0004, 0.0024, reach=0.1)]
    clip = _stride()
    before = clip.rot_xyzw.copy()
    fitted = ground_stride(clip, tiers)
    np.testing.assert_array_equal(clip.rot_xyzw, before)
    assert np.all(fitted.rot_xyzw[:, 0, 0] < 0) and np.all(fitted.rot_xyzw[:, 1, 0] > 0)
    assert np.abs(fitted.rot_xyzw[:, :, 0]).max() < np.sin(np.radians(0.5))
    _verify(fitted, tiers)


def test_unloaded_foot_has_no_plant_ceiling():
    clip = _stride((0, 25, 0))
    clip.foot_contacts[1] = False
    assert ground_stride(clip, [_geometry()]) is clip


def test_ground_stride_refuses_open_or_malformed_cycles():
    clip = _stride()
    with pytest.raises(ValueError, match="at least one"):
        ground_stride(clip, [])
    with pytest.raises(ValueError, match="positive integer"):
        ground_stride(clip, [_geometry()], substeps=0)
    for bad in (replace(clip, loop=False), replace(clip, foot_contacts=None)):
        with pytest.raises(ValueError, match="closed cycle"):
            ground_stride(bad, [_geometry()])
    clip.foot_contacts[-1, 0] = False
    with pytest.raises(ValueError, match="matching loop endpoints"):
        ground_stride(clip, [_geometry()])


def test_ground_stride_fails_closed_when_no_small_correction_can_work():
    with pytest.raises(ValueError, match="Excessive"):
        ground_stride(_stride(height=0.98), [_geometry()])
    with pytest.raises(ValueError, match="Cannot ground"):
        ground_stride(_stride(), [_geometry(), _geometry(0.003, 0.003)])
