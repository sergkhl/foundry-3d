"""Tests for integrated stride progress and phase-gated handovers."""

from dataclasses import fields

import numpy as np
import pytest
from avatar_motion_rig.gait_timing import (
    GaitTransitionSchedule,
    is_in_stance_window,
    progress_integral,
    smoothstep,
)

CADENCES = [(26 / 30, 18 / 30), (18 / 30, 26 / 30), (0.8, 0.8)]


@pytest.mark.parametrize(
    "preset, walk_speed, run_speed",
    [("explorer", 1.76, 5.10), ("scholar", 1.81, 4.85), ("human", 1.80, 5.05)],
)
def test_paired_stride_ground_marks(preset, walk_speed, run_speed):
    from avatar_motion_rig.locomotion import (
        _run_lead,
        _stride_path,
        _walk_lead,
        get_locomotion_profile,
    )

    walk, run = (get_locomotion_profile(preset, gait) for gait in ("walk", "run"))
    assert (walk.speed_mps, run.speed_mps) == (walk_speed, run_speed)
    assert (walk.default_fps, run.default_fps) == (30.0, 60.0)
    assert walk.stance_window == run.stance_window == (0.11, 0.245)
    _, _, w_end, w_stride = _stride_path(walk, walk.default_fps)
    _, _, r_end, r_stride = _stride_path(run, run.default_fps)
    assert w_end == pytest.approx(15 / 26)
    assert 0.245 <= r_end <= 0.28

    # A phase-locked handover inherits the outgoing foot's world position.
    # Use the actual quantized stride in each gait, including both steps.
    midpoint = 0.1775
    walk_mark = _walk_lead(walk, w_end, w_stride) - midpoint * w_stride
    run_mark = _run_lead(run, r_end, r_stride) - midpoint * r_stride
    assert abs(run_mark - walk_mark) <= 0.09


def test_smoothstep_clamps_at_flat_endpoints():
    u = np.array([-1.0, 0.0, 0.25, 0.5, 0.75, 1.0, 2.0])
    np.testing.assert_array_equal(smoothstep(u), [0, 0, 5 / 32, 0.5, 27 / 32, 1, 1])
    assert smoothstep(0.5) == 0.5


def test_smoothstep_saturates_without_reversing():
    u = 1 - np.linspace(1e-7, 0, 10001)
    weights = smoothstep(u)
    assert np.all(np.diff(weights) >= 0)
    np.testing.assert_array_equal(weights, 1 - smoothstep(1 - u))


def test_steady_duration_is_exact_at_every_phase():
    schedule = GaitTransitionSchedule(0.8, 0.8)
    samples = schedule.evaluate(np.linspace(-1, 2, 1001))
    np.testing.assert_array_equal(samples.cycle_duration_s, 0.8)


def test_duration_matches_scalar_at_rounding_sensitive_phases():
    schedule = GaitTransitionSchedule(26 / 30, 16 / 30)
    times = np.arange(1, 201) / 2000
    expected = [schedule.sample(t).cycle_duration_s for t in times]
    np.testing.assert_array_equal(schedule.evaluate(times).cycle_duration_s, expected)


@pytest.mark.parametrize("start,end", CADENCES)
def test_monotone_progress_and_continuous_rate(start, end):
    schedule = GaitTransitionSchedule(start, end, t_start=0.4, t_end=1.9)
    grid = np.linspace(-0.5, 3.0, 20001)
    assert np.all(np.diff(schedule.cycles(grid)) > 0)
    assert schedule.cycles(0.0) == 0
    assert schedule.cycles(-0.2) == pytest.approx(-0.2 / start)
    assert schedule.cycles(2.9) - schedule.cycles(1.9) == pytest.approx(1 / end)

    # Independent one-sided rate estimates straddle both knots and the interior.
    t = np.array([0.2, 0.4, 0.7, 1.15, 1.6, 1.9, 2.1])
    u = np.clip((t - 0.4) / 1.5, 0, 1)
    duration = start + (end - start) * (3 * u**2 - 2 * u**3)
    np.testing.assert_allclose(schedule.evaluate(t).cycle_duration_s, duration, atol=1e-15, rtol=0)
    for h in (-1e-5, 1e-5):
        rate = (-3 * schedule.cycles(t) + 4 * schedule.cycles(t + h) - schedule.cycles(t + 2 * h)) / (2 * h)
        np.testing.assert_allclose(rate, 1 / duration, atol=3e-10, rtol=0)


@pytest.mark.parametrize("start,end", [*CADENCES, (0.02, 4.0), (4.0, 0.02)])
def test_integral_matches_independent_simpson_rule(start, end):
    u = np.linspace(0, 1, 16385)
    rate = 1 / (start * (1 - u) ** 2 * (1 + 2 * u) + end * u**2 * (3 - 2 * u))
    expected = (rate[0] + rate[-1] + 4 * rate[1::2].sum() + 2 * rate[2:-1:2].sum()) / (3 * (len(u) - 1))
    assert progress_integral(1.0, start, end) == pytest.approx(expected, rel=2e-14)


@pytest.mark.parametrize("knots", [(-2.0, -0.5), (-0.75, 0.75), (0.5, 2.0)])
def test_time_origin_can_lie_anywhere(knots):
    a, b = knots
    t = np.linspace(-3, 3, 61)
    shifted = progress_integral(t, 0.7, 0.4, a, b)
    reference = progress_integral(t - a, 0.7, 0.4, 0, b - a)
    np.testing.assert_allclose(shifted, reference - progress_integral(-a, 0.7, 0.4, 0, b - a), atol=2e-15)
    assert progress_integral(0.0, 0.7, 0.4, a, b) == 0.0


@pytest.mark.parametrize("start,end", CADENCES)
@pytest.mark.parametrize("window", [(0.10, 0.30), (0.62, 0.74)])
def test_lead_complements_and_one_single_support_handover(start, end, window):
    schedule = GaitTransitionSchedule(start, end, stance_window=window, lower_cycle=2)
    sample = schedule.evaluate(np.linspace(0, 4, 40001))
    for outgoing, incoming in (sample.upper_weights, sample.lower_weights):
        assert np.all((incoming >= 0) & (incoming <= 1))
        assert np.all(np.diff(incoming) >= 0)
        np.testing.assert_array_equal(outgoing + incoming, 1.0)
        assert (incoming[0], incoming[-1]) == (0, 1)
    midpoints = [np.interp(0.5, w, sample.cycles) for w in (sample.upper_weight, sample.lower_weight)]
    assert midpoints[1] - midpoints[0] == pytest.approx(0.7, abs=1e-8)
    active = (sample.lower_weight > 0) & (sample.lower_weight < 1)
    assert active.any()
    assert np.all(schedule.is_in_stance_window(sample.phase[active]))
    assert np.all(np.floor(sample.cycles[active]) == 2)
    # Double support ends at 0.08, and flight starts at 0.31 in this fixture.
    stance_phase = sample.phase[active] % 0.5
    assert np.all((0.08 < stance_phase) & (stance_phase < 0.31))


def test_open_window_boundaries_and_configurable_lead():
    schedule = GaitTransitionSchedule(
        1, 1, stance_window=(0.125, 0.375), lower_cycle=2, upper_lead_cycles=0.5, upper_span_cycles=0.8
    )
    assert schedule.sample(1.75).upper_weight == 0.5
    assert schedule.sample(2.25).lower_weight == 0.5
    assert schedule.sample(2.125).lower_weights == (1.0, 0.0)
    assert schedule.sample(2.375).lower_weights == (0.0, 1.0)
    assert not schedule.is_in_stance_window(0.125)
    assert not schedule.is_in_stance_window(0.375)
    assert schedule.is_in_stance_window(2.25)
    assert schedule.sample(3.25).lower_weight == 1.0


def test_automatic_window_waits_for_complete_upper_ramp():
    schedule = GaitTransitionSchedule(1, 1, t_start=1.7, t_end=3.5, upper_span_cycles=0.8)
    assert schedule.lower_cycle == 3
    assert schedule.sample(1.7).upper_weights == (1.0, 0.0)
    assert schedule.sample(2.5).upper_weight == pytest.approx(0.5)
    assert schedule.sample(3.2).lower_weight == pytest.approx(0.5)


def test_automatic_window_keeps_exact_hit_and_waits_after_missed_hit():
    exact = GaitTransitionSchedule(1, 1, t_start=0.4, t_end=2)
    missed = GaitTransitionSchedule(1, 1, t_start=0.40001, t_end=2)
    assert exact.lower_cycle == 1
    assert exact.sample(0.4).upper_weight == 0
    assert exact.sample(0.5).upper_weight == pytest.approx(0.5)
    assert exact.sample(1.2).lower_weight == pytest.approx(0.5)
    assert missed.lower_cycle == 2
    assert missed.sample(1.2).lower_weight == 0


@pytest.mark.parametrize(
    "curve",
    [
        (1.0, 0.25, np.uint32(0), np.uint32(3)),
        (0.4, 1.0, np.int8(-120), np.int8(120)),
        tuple(map(np.float32, (0.9, 0.6, 0.3, 2.1))),
    ],
)
def test_numpy_parameters_are_promoted_before_arithmetic(curve):
    t = np.linspace(-0.5, 4.0, 67, dtype=np.float32)
    reference = tuple(map(float, curve))
    with np.errstate(over="raise"):
        np.testing.assert_array_equal(progress_integral(t, *curve), progress_integral(t, *reference))
        expected = GaitTransitionSchedule(*reference).evaluate(t)
        samples = GaitTransitionSchedule(*curve).evaluate(t)
    for field in fields(samples):
        np.testing.assert_array_equal(getattr(samples, field.name), getattr(expected, field.name))


@pytest.mark.parametrize("start,end", CADENCES)
def test_scalar_vector_parity_including_unsorted_repeated_times(start, end):
    schedule = GaitTransitionSchedule(start, end)
    times = np.array([[1.0, -0.2, 0.0, 0.38], [2.4, 0.38, 0.59, 0.9]])
    samples = schedule.evaluate(times)
    for index, t in np.ndenumerate(times):
        scalar = schedule.sample(t)
        for field in fields(samples):
            array = getattr(samples, field.name)
            value = getattr(scalar, field.name)
            assert array.shape == times.shape and isinstance(value, float)
            assert array[index] == value
        assert sum(scalar.upper_weights) == sum(scalar.lower_weights) == 1.0
    assert schedule.evaluate(np.empty((2, 0))).cycles.shape == (2, 0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"start_duration": 0},
        {"end_duration": -1},
        {"end_duration": np.nan},
        {"start_duration": np.inf},
        {"start_duration": True},
        {"t_start": np.nan},
        {"t_end": np.inf},
        {"t_end": 0},
        {"t_start": 2},
        {"lower_cycle": 1.5},
        {"lower_cycle": 2**55},
        {"lower_cycle": 10**400},
        {"upper_span_cycles": 0},
        {"upper_span_cycles": 1e-20},
        {"upper_lead_cycles": -1},
        {"upper_lead_cycles": np.inf},
        {"stance_window": (-0.1, 0.2)},
        {"stance_window": (0.2, 0.2)},
        {"stance_window": (0.6, 0.2)},
        {"stance_window": (0.6, 1.1)},
        {"stance_window": (0, 1)},
        {"stance_window": (0, np.nan)},
        {"stance_window": (0,)},
    ],
)
def test_reject_invalid_schedules(kwargs):
    with pytest.raises(ValueError):
        GaitTransitionSchedule(**({"start_duration": 1, "end_duration": 0.5} | kwargs))


def test_invalid_times_and_durations():
    with pytest.raises(ValueError):
        progress_integral(0, -1, 0.5)
    schedule = GaitTransitionSchedule(1, 0.5)
    for invalid in (np.inf, np.nan, [0.0, -np.inf], 1j):
        with pytest.raises(ValueError):
            schedule.evaluate(invalid)
    with pytest.raises(ValueError):
        schedule.sample(np.array([0.5]))


@pytest.mark.parametrize("start,end", CADENCES)
def test_small_times_near_origin_preserve_progress(start, end):
    times = np.r_[-1e-16, 0.0, 1e-20, 1e-18, 1e-16, 1e-14, 1e-10]
    for t_start in (0.0, -0.5):
        schedule = GaitTransitionSchedule(start, end, t_start, 1.0)
        elapsed = schedule.cycles(times)
        assert np.all(np.diff(elapsed) > 0)
        np.testing.assert_allclose(elapsed, times / schedule.sample(0).cycle_duration_s, atol=0, rtol=1e-10)
        assert 0.99 < schedule.sample(-1e-20).phase < 1.0


def test_zero_lead_and_open_decimal_knots_across_strides():
    schedule = GaitTransitionSchedule(1, 1, lower_cycle=2, upper_lead_cycles=0)
    samples = schedule.evaluate(np.linspace(0, 4, 2001))
    np.testing.assert_array_equal(samples.upper_weight, samples.lower_weight)
    assert schedule.sample(2.1).lower_weights == (1.0, 0.0)
    assert schedule.sample(2.3).lower_weights == (0.0, 1.0)
    np.testing.assert_array_equal(
        is_in_stance_window(np.array([-0.9, -0.8, 1.1, 1.2, 2.3])),
        [False, True, False, True, False],
    )
