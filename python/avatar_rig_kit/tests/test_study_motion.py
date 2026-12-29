"""Unit tests for the unified 11-clip study-motion authorer in avatar_rig_kit.study_motion."""

from __future__ import annotations

import math

import numpy as np
import pytest
from avatar_rig_kit import bust_baker, study_motion
from avatar_rig_kit._tooling import STUDY_CLIPS


class _MockControlRig:
    def __init__(self) -> None:
        self.spine_calls: list[dict] = []
        self.arm_calls: list[tuple[str, dict]] = []
        self.keyframe_calls: list[tuple[int, object, int]] = []

    def set_spine(self, **kwargs) -> None:
        self.spine_calls.append(kwargs)

    def set_arm_fk(self, side: str, **kwargs) -> None:
        self.arm_calls.append((side, kwargs))

    def keyframe_group(self, frame: int, controls, *, offset: int = 0, interpolation=None) -> None:
        self.keyframe_calls.append((frame, controls, offset))


@pytest.mark.parametrize("profile_name", ["stylized", "realistic"])
def test_profiles_cover_exact_11_canonical_study_clips(profile_name):
    profile = study_motion.get_profile(profile_name)
    assert tuple(profile.beats) == STUDY_CLIPS
    assert len(profile.beats) == 11
    study_motion.validate_study_beats(profile)
    assert {"spine", "chest", "upperChest", "neck", "head"} <= set(profile.bones)


def test_bust_baker_reuses_unified_study_motion_objects():
    assert bust_baker._BEATS is study_motion.STYLIZED_BEATS
    assert bust_baker.SWING is study_motion.STYLIZED_MOTION_BONES
    assert bust_baker._thin is study_motion.thin_rotation_track
    assert bust_baker._track is study_motion.sample_rotation_track


def test_key_study_beat_stylized_and_realistic_profiles():
    stylized = _MockControlRig()
    row = study_motion.STYLIZED_BEATS["wave"][1][0]
    study_motion.key_study_beat(stylized, row, profile="stylized", duration=68)
    assert len(stylized.spine_calls) == 1
    assert [side for side, _ in stylized.arm_calls] == ["L", "R"]
    assert [offset for _, _, offset in stylized.keyframe_calls] == [0, 1, 2, 3]

    # Boundary frame at 0 or duration uses zero stagger offset for clean loop closure.
    boundary = _MockControlRig()
    study_motion.key_study_beat(boundary, (0, 0, 0, 0, 0, 0, 0, 0), profile="stylized", duration=68)
    assert all(offset == 0 for _, _, offset in boundary.keyframe_calls)

    realistic = _MockControlRig()
    wave_row = study_motion.REALISTIC_BEATS["wave"][1][1]
    study_motion.key_study_beat(realistic, wave_row, profile="realistic", duration=74)
    assert len(realistic.spine_calls) == 1
    assert [side for side, _ in realistic.arm_calls] == ["L", "R"]
    right_arm = realistic.arm_calls[1][1]
    assert right_arm["hand_deg"][0] != 0.0 and right_arm["lower_deg"][1] != 0.0
    assert any(
        controls == ["CTRL_FK_ForeArm_R", "CTRL_FK_Hand_R"]
        for _, controls, _ in realistic.keyframe_calls
    )

    with pytest.raises(ValueError, match="Unknown study motion profile"):
        study_motion.get_profile("invalid")
    with pytest.raises(ValueError, match="Unknown study motion profile"):
        study_motion.key_study_beat(stylized, row, profile="invalid")


def test_rotation_track_sampling_and_thinning_error_bounds():
    times = np.linspace(0.0, 2.0, 61, dtype=np.float32)
    angles = np.deg2rad(8.0 * np.sin(times * math.pi))
    quats = np.column_stack([np.sin(angles), np.zeros((len(times), 2)), np.cos(angles)])

    thinned_t, thinned_q = study_motion.thin_rotation_track(times, quats, max_error_deg=0.02)
    assert thinned_t[0] == 0.0 and thinned_t[-1] == 2.0
    assert len(thinned_t) < len(times)

    sampled = study_motion.sample_rotation_track(thinned_t, thinned_q, times)
    assert np.linalg.norm(quats - sampled, axis=1).max() <= math.radians(0.02) / 2.0

    # Antipodal sign flip still takes the shortest arc.
    antipodal = study_motion.sample_rotation_track(
        np.array([0.0, 1.0]), np.array([quats[0], -quats[0]]), np.array([0.0, 0.5, 1.0])
    )
    np.testing.assert_allclose(antipodal, np.tile(quats[0], (3, 1)))

    with pytest.raises(ValueError, match="sampler times"):
        study_motion.sample_rotation_track(np.array([0.0, 0.0]), quats[:2], times)
    with pytest.raises(ValueError, match="Non-unit"):
        study_motion.sample_rotation_track(
            np.array([0.0, 1.0]), np.array([[0.0, 0.0, 0.0, 2.0], [0.0, 0.0, 0.0, 1.0]]), times
        )
