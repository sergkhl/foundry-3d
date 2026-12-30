"""Regression tests for the root-space shoulder solve, before Blender FK."""

import math

import pytest
from avatar_motion_rig.locomotion import _clavicle_lift
from avatar_motion_rig.protagonist_clips import _PERIODS, _fall, _idle, _jump, _land


def _angle(swing, spread, sign=1):
    a, b = map(math.radians, (swing, spread))
    return _clavicle_lift((sign * math.sin(b), -math.sin(a) * math.cos(b), -math.cos(a) * math.cos(b)))


def _mark(pose):
    swing, spread, *_, accent = pose.arm
    return _angle(swing, spread) + accent


def test_rest_and_reach_are_symmetric_and_monotone():
    for sign in (1, -1):
        angles = [_angle(a, 0, sign) for a in range(181)]
        assert angles[0] == -9 and angles[-1] == 19
        assert angles == sorted(angles)
        assert _angle(0, 78, sign) == pytest.approx(angles[78])
        assert -11 <= _angle(-63, 17, sign) <= -7
        assert -11 <= _angle(31, 17, sign) <= -7


def test_clavicle_drop_and_airborne_seams():
    for name in ("idle", "idle_happy"):
        n = _PERIODS[name]
        idle = [_mark(_idle(i, n, name == "idle_happy")) for i in range(n + 1)]
        assert min(idle) >= -11 and max(idle) <= -7
        assert idle[-1] == pytest.approx(idle[0])
    assert _mark(_jump(4)) > _mark(_fall(0)) > 0
    assert _mark(_jump(16)) == pytest.approx(_mark(_fall(0)))
    assert _mark(_fall(36)) == pytest.approx(_mark(_fall(0)))
    assert _mark(_jump(20)) == pytest.approx(_mark(_land(0)))
    assert _mark(_land(21)) == pytest.approx(idle[0])
