"""Continuous stride phase and single-support blend timing, in seconds and cycles."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

_Samples = float | np.ndarray
_DEFAULT_WINDOW = (0.10, 0.30)
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(16)
_NODES = (_NODES + 1.0) / 2.0
_WEIGHTS = _WEIGHTS / 2.0


def _finite(values):
    values = np.asarray(values)
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError("Expected finite real samples")
    return values.astype(float, copy=False)


def _result(values):
    return values.item() if values.ndim == 0 else values


def smoothstep(u: _Samples) -> _Samples:
    """Clamped cubic Hermite interpolation with zero slopes at both ends."""
    t = np.clip(_finite(u), 0.0, 1.0)
    # Reflect the second half to avoid a one-ulp reversal near saturation.
    x = np.minimum(t, 1.0 - t)
    w = x * x * (3.0 - 2.0 * x)
    return _result(np.where(t <= 0.5, w, 1.0 - w))


def _real(x):
    # Promote scalar configuration before arithmetic, including unsigned knots.
    if isinstance(x, Real) and not isinstance(x, bool):
        try:
            value = float(x)
        except OverflowError as exc:
            raise ValueError("Timing parameter is out of range") from exc
        if math.isfinite(value):
            return value
    raise ValueError("Expected a finite real timing parameter")


def _curve(start_duration, end_duration, t_start, t_end):
    start_duration, end_duration, t_start, t_end = map(_real, (start_duration, end_duration, t_start, t_end))
    if min(start_duration, end_duration) <= 0:
        raise ValueError("Cycle durations must be positive")
    if t_start >= t_end or not math.isfinite(t_end - t_start):
        raise ValueError("Expected a positive finite transition interval")
    return start_duration, end_duration, t_start, t_end


def _duration(u, start_duration, end_duration):
    if start_duration == end_duration:
        return np.full_like(u, start_duration)
    # Evaluate each Hermite basis directly to retain the shorter duration near a knot.
    # Multiply explicitly so scalar and array squares round identically.
    v = 1 - u
    return start_duration * (v * v) * (1 + 2 * u) + end_duration * (u * u) * (3 - 2 * u)


def progress_integral(
    t: _Samples, start_duration: float, end_duration: float, t_start: float = 0.0, t_end: float = 1.0
) -> _Samples:
    """Integrate reciprocal cycle duration from time zero to t, including pre-roll.

    The duration follows smoothstep between t_start and t_end and is constant
    outside. Integrate the constant tails exactly. Inside, use Gauss-Legendre
    panels starting at the faster endpoint, where the rate changes most rapidly.
    Each sample is independent of frame rate, input order and earlier samples.
    """
    start_duration, end_duration, t_start, t_end = _curve(start_duration, end_duration, t_start, t_end)
    t = _finite(t)
    if start_duration == end_duration:
        return _result(t / start_duration)

    before = np.minimum(t, t_start) - min(0.0, t_start)
    after = np.maximum(t, t_end) - max(0.0, t_end)
    cycles = before / start_duration + after / end_duration
    fast, slow = sorted((start_duration, end_duration))
    origin, stop = (t_start, t_end) if start_duration < end_duration else (t_end, t_start)
    span = stop - origin
    # The boundary layer of 1 / (fast + (slow - fast) * smoothstep)
    # has width proportional to sqrt(fast / slow). Double the distance
    # from the fast knot at each subsequent panel boundary.
    edge = origin
    fraction = math.sqrt(fast) / math.sqrt(slow)
    while edge != stop:
        next_edge = stop if fraction >= 1.0 else origin + fraction * span
        lo, hi = sorted((edge, next_edge))
        # Subtract times in seconds before normalizing. In particular, a
        # small elapsed time can disappear in the subtraction 1 - (1 - t).
        a = min(hi, max(lo, 0.0))
        width = np.clip(t, lo, hi) - a
        nodes = ((a - origin) + width[..., None] * _NODES) / span
        area = np.sum(_WEIGHTS / _duration(nodes, fast, slow), axis=-1)
        cycles = cycles + width * area
        edge = next_edge
        fraction *= 2.0
    return _result(cycles)


def _window(stance_window):
    window = _finite(stance_window)
    if window.shape != (2,) or not 0 <= window[0] < window[1] <= 1 or window[1] - window[0] > 0.5:
        raise ValueError("Expected a single-support window of at most half a cycle in [0, 1]")
    return float(window[0]), float(window[1])


def is_in_stance_window(
    phase: _Samples, stance_window: tuple[float, float] = _DEFAULT_WINDOW
) -> bool | np.ndarray:
    """Test an open single-support interval in wrapped or unwrapped phase."""
    lo, hi = _window(stance_window)
    phase = _finite(phase)
    cycle = np.floor(phase)
    return _result((cycle + lo < phase) & (phase < cycle + hi))


@dataclass(frozen=True)
class GaitTimingSample:
    """Incoming gait weights and the continuous clock driving both body layers."""

    cycles: _Samples
    phase: _Samples
    cycle_duration_s: _Samples
    upper_weight: _Samples
    lower_weight: _Samples

    @property
    def upper_weights(self) -> tuple[_Samples, _Samples]:
        """Outgoing and incoming upper-body weights."""
        return 1.0 - self.upper_weight, self.upper_weight

    @property
    def lower_weights(self) -> tuple[_Samples, _Samples]:
        """Outgoing and incoming lower-body weights."""
        return 1.0 - self.lower_weight, self.lower_weight


@dataclass(frozen=True)
class GaitTransitionSchedule:
    """One split-body handover on a continuous, unwrapped stride clock.

    Supply an open phase interval known to be single support in both gaits.
    The lower ramp occupies it once, in lower_cycle. By default choose the
    first such cycle that lets the upper ramp start at or after t_start.
    The lead is measured between ramp midpoints. By default the two ramps
    have equal width. A wider upper ramp can ease the torso into the change.
    """

    start_duration: float
    end_duration: float
    t_start: float = 0.0
    t_end: float = 1.0
    upper_lead_cycles: float = 0.7
    stance_window: tuple[float, float] = _DEFAULT_WINDOW
    lower_cycle: int | None = None
    upper_span_cycles: float | None = None

    def __post_init__(self):
        curve = _curve(self.start_duration, self.end_duration, self.t_start, self.t_end)
        for name, value in zip(("start_duration", "end_duration", "t_start", "t_end"), curve, strict=True):
            object.__setattr__(self, name, value)
        lo, hi = _window(self.stance_window)
        object.__setattr__(self, "stance_window", (lo, hi))
        lead = _real(self.upper_lead_cycles)
        width = hi - lo if self.upper_span_cycles is None else _real(self.upper_span_cycles)
        if lead < 0:
            raise ValueError("upper_lead_cycles must be nonnegative")
        if width <= 0:
            raise ValueError("upper_span_cycles must be positive")
        object.__setattr__(self, "upper_lead_cycles", lead)
        object.__setattr__(self, "upper_span_cycles", width)
        if self.lower_cycle is None:
            # Compare unwrapped phases directly. Subtracting a fractional
            # window before ceil can postpone an exact hit by a full stride.
            first = self.cycles(self.t_start) + lead + (width - (hi - lo)) / 2
            if not math.isfinite(first):
                raise ValueError("Transition cycle is out of range")
            cycle = math.floor(first)
            object.__setattr__(self, "lower_cycle", cycle if first <= cycle + lo else cycle + 1)
        elif not isinstance(self.lower_cycle, Integral) or isinstance(self.lower_cycle, bool):
            raise ValueError("lower_cycle must be an integer")
        for start, end in self._ramps():
            if not math.isfinite(start) or not math.isfinite(end) or math.nextafter(start, end) >= end:
                raise ValueError("Ramp must contain a representable interior phase")

    def _ramps(self):
        lo, hi = self.stance_window
        cycle = _real(self.lower_cycle)
        start, end = cycle + lo, cycle + hi
        padding = (self.upper_span_cycles - (hi - lo)) / 2.0
        upper_start = start - self.upper_lead_cycles - padding
        upper_end = end - self.upper_lead_cycles + padding
        return (upper_start, upper_end), (start, end)

    def cycles(self, t: _Samples) -> _Samples:
        """Number of elapsed cycles, with phase zero at time zero."""
        return progress_integral(t, self.start_duration, self.end_duration, self.t_start, self.t_end)

    def is_in_stance_window(self, phase: _Samples) -> bool | np.ndarray:
        """Test the repeating open support window, including for unwrapped phases."""
        return is_in_stance_window(phase, self.stance_window)

    def evaluate(self, times: _Samples) -> GaitTimingSample:
        """Evaluate scalar or array times. All returned fields preserve the input shape."""
        times = _finite(times)
        cycles = self.cycles(times)
        u = np.clip((times - self.t_start) / (self.t_end - self.t_start), 0.0, 1.0)
        duration = _duration(u, self.start_duration, self.end_duration)
        (upper_start, upper_end), (start, end) = self._ramps()
        upper = smoothstep((cycles - upper_start) / (upper_end - upper_start))
        lower = smoothstep((cycles - start) / (end - start))
        # Tiny negative pre-roll times can otherwise round to phase 1.
        phase = np.minimum(cycles % 1.0, math.nextafter(1.0, 0.0))
        return GaitTimingSample(cycles, _result(phase), _result(duration), upper, lower)

    def sample(self, t: float) -> GaitTimingSample:
        """Evaluate one time in seconds."""
        if np.ndim(t) != 0:
            raise ValueError("sample expects one time")
        return self.evaluate(t)
