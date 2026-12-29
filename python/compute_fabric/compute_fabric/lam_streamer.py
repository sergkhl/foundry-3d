"""Server-side optional lam-int8.onnx SIMD CPU streaming adapter and ARKit-52 binary framing.

Enforces CPUExecutionProvider strictly (CoreMLExecutionProvider raises ValueError).
Quantizes 30 Hz ARKit-52 frames into compact Uint8Array[52] payloads (1.56 KB/s raw,
1.68 KB/s with uint32 LE frame_index framing = 56 bytes/frame). Uses onnxruntime CPU
EP when an optional user-supplied lam-int8.onnx model is mounted on disk, and falls
back deterministically to the built-in pure-NumPy DeterministicAudioA2F synthesizer
for zero-model offline execution and unit testing.
"""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from compute_fabric.config import contracts_dir, validate_onnx_providers

ARKIT_COUNT = 52
FRAME_HEADER_STRUCT = struct.Struct("<I")
FRAME_HEADER_BYTES = FRAME_HEADER_STRUCT.size
FRAME_PACKET_BYTES = FRAME_HEADER_BYTES + ARKIT_COUNT  # 56 bytes/frame
DEFAULT_SAMPLE_RATE = 16_000
DEFAULT_FPS = 30
ONNX_MODEL_FPS = 30
# 1,600 samples at 16 kHz = 0.1 s = 3 exact 30 Hz frames = 5 exact 50 Hz Wav2Vec2 frames.
ONNX_ALIGN_SAMPLES = 1_600
ONNX_MIN_WINDOW_SAMPLES = 6_400  # 0.40 s (>= 0.32 s / 5,120 safe floor; 12 exact 30 Hz frames)
ONNX_LOOKBACK_SAMPLES = 19_200  # 1.20 s rolling lookback context (36 exact 30 Hz frames)
ONNX_BOUNDARY_SMOOTH_ALPHA = 0.36
ONNX_TEMPORAL_KERNEL = (0.15, 0.70, 0.15)
DSP_NOISE_FLOOR = 0.007
DSP_SPEAKING_THRESHOLD = 0.011
DSP_FULL_SPEECH_RMS = 0.19
DSP_LOG_RANGE = math.log(DSP_FULL_SPEECH_RMS / DSP_NOISE_FLOOR)
DSP_ATTACK_HZ = 20.0
DSP_RELEASE_HZ = 13.0
DSP_BAND_EDGES = (85.0, 280.0, 620.0, 1150.0, 2400.0, 4200.0, 9000.0)
DSP_APERTURE_SOFT_KNEE = 0.46
DSP_APERTURE_MAX = 0.55
DSP_MAX_FUNNEL = 0.38
FramingMode = Literal["framed", "raw"]
CalibrationMode = Literal["lam-int8", "full-scale"]


def _load_arkit52_contract() -> tuple[tuple[str, ...], tuple[str, ...]]:
    contract_path = contracts_dir() / "arkit52.json"
    data = json.loads(contract_path.read_text(encoding="utf-8"))
    channels = tuple(data["channels"])
    speech_mouth = tuple(data["speechMouthChannels"])
    if len(channels) != ARKIT_COUNT:
        raise RuntimeError(
            f"Expected {ARKIT_COUNT} ARKit channels in {contract_path}, got {len(channels)}"
        )
    return channels, speech_mouth


ARKIT52_CHANNELS, SPEECH_MOUTH_CHANNELS = _load_arkit52_contract()
ARKIT52_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(ARKIT52_CHANNELS)}
SPEECH_MOUTH_INDICES: tuple[int, ...] = tuple(
    ARKIT52_INDEX[name] for name in SPEECH_MOUTH_CHANNELS
)


def quantize_arkit52(weights: np.ndarray | Sequence[float]) -> bytes:
    """Quantize 52 ARKit weights in [0.0, 1.0] into 52-byte Uint8Array[52]."""
    arr = np.asarray(weights, dtype=np.float32).reshape(-1)
    if arr.size != ARKIT_COUNT:
        raise ValueError(f"Expected {ARKIT_COUNT} ARKit weights, got {arr.size}")
    clean = np.where(np.isfinite(arr), arr, 0.0)
    clamped = np.clip(clean, 0.0, 1.0)
    quantized = np.rint(clamped * 255.0).astype(np.uint8)
    return quantized.tobytes()


def dequantize_arkit52(payload: bytes | bytearray | memoryview) -> np.ndarray:
    """Dequantize a 52-byte Uint8Array[52] payload into float32[52] in [0.0, 1.0]."""
    if len(payload) != ARKIT_COUNT:
        raise ValueError(f"Expected {ARKIT_COUNT}-byte ARKit payload, got {len(payload)} bytes")
    return np.frombuffer(payload, dtype=np.uint8).astype(np.float32) / np.float32(255.0)


def pack_frame(frame_index: int, weights: np.ndarray | Sequence[float]) -> bytes:
    """Pack a single framed ARKit-52 message: frame_index (uint32 LE) + uint8[52] = 56 bytes."""
    if frame_index < 0 or frame_index > 0xFFFFFFFF:
        raise ValueError(f"frame_index out of uint32 range: {frame_index}")
    return FRAME_HEADER_STRUCT.pack(frame_index) + quantize_arkit52(weights)


def unpack_frame(packet: bytes | bytearray | memoryview) -> tuple[int, np.ndarray]:
    """Unpack a 56-byte framed ARKit-52 packet into (frame_index, float32[52])."""
    if len(packet) != FRAME_PACKET_BYTES:
        raise ValueError(
            f"Expected {FRAME_PACKET_BYTES}-byte framed ARKit packet, got {len(packet)} bytes"
        )
    (frame_index,) = FRAME_HEADER_STRUCT.unpack_from(packet, 0)
    weights = dequantize_arkit52(memoryview(packet)[FRAME_HEADER_BYTES:])
    return frame_index, weights


def pcm16_bytes_to_float32(pcm16: bytes | bytearray | memoryview) -> np.ndarray:
    """Convert little-endian signed 16-bit mono PCM bytes to float32 in [-1.0, 1.0]."""
    raw_len = len(pcm16)
    usable_len = raw_len - (raw_len % 2)
    if usable_len == 0:
        return np.empty(0, dtype=np.float32)
    samples = np.frombuffer(memoryview(pcm16)[:usable_len], dtype="<i2")
    return samples.astype(np.float32) / np.float32(32768.0)


def resample_mono(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample 1-D mono float32 audio with an anti-aliased Kaiser-windowed sinc FIR filter."""
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError(f"Sample rates must be positive, got {src_rate} -> {dst_rate}")
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if src_rate == dst_rate or arr.size == 0:
        return arr.astype(np.float32, copy=False)

    dst_len = max(1, round(arr.size * (dst_rate / src_rate)))
    if arr.size == 1:
        return np.full(dst_len, arr[0], dtype=np.float32)

    ratio = dst_rate / src_rate
    # Cutoff in cycles per source sample (1.0 == source Nyquist).
    # When downsampling, place low-pass cutoff near target Nyquist (~0.90 * target Nyquist)
    # for >60 dB stopband aliasing rejection with clean passband preservation.
    cutoff = (0.90 * ratio) if dst_rate < src_rate else 0.95
    zero_crossings = 10
    half_width = min(128, max(8, math.ceil(zero_crossings / cutoff)))
    beta = 6.0  # Kaiser window (~63 dB stopband attenuation)
    inv_i0_beta = 1.0 / float(np.i0(beta))

    step = src_rate / dst_rate
    padded = np.pad(arr, (half_width, half_width), mode="edge")
    offsets_f = np.arange(-half_width, half_width + 1, dtype=np.float64)
    offsets_i = offsets_f.astype(np.int64)

    out = np.empty(dst_len, dtype=np.float32)
    block = 2048
    max_pos = float(arr.size - 1)
    for start in range(0, dst_len, block):
        end = min(dst_len, start + block)
        positions = np.minimum(np.arange(start, end, dtype=np.float64) * step, max_pos)
        centers = np.floor(positions).astype(np.int64)
        frac = positions - centers
        delta = frac[:, None] - offsets_f[None, :]
        u = delta / float(half_width)
        in_win = np.abs(u) <= 1.0
        u_safe = np.where(in_win, u, 1.0)
        win = np.where(
            in_win,
            np.i0(beta * np.sqrt(np.maximum(0.0, 1.0 - u_safe * u_safe))) * inv_i0_beta,
            0.0,
        )
        kernel = cutoff * np.sinc(cutoff * delta) * win
        kernel_sum = np.sum(kernel, axis=1, keepdims=True)
        kernel /= np.where(kernel_sum != 0.0, kernel_sum, 1.0)

        idx = (centers + half_width)[:, None] + offsets_i[None, :]
        out[start:end] = np.sum(padded[idx] * kernel, axis=1).astype(np.float32)
    return out


def _clamp01(value: float) -> float:
    if not math.isfinite(value) or value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return value


def _smooth(u: float) -> float:
    t = _clamp01(u)
    return t * t * (3.0 - 2.0 * t)


def _lip_opening_limit(close: float) -> float:
    return 1.0 - _smooth((close - 0.18) / 0.62)


def _compress_and_constrain_mouth(w: np.ndarray) -> None:
    """Apply canonical speech aperture soft-compression and idempotent mouth constraints.

    Mirrors TS speechCalibration.ts (compressSpeechAperture + constrainMouth) 1:1.
    """
    idx = ARKIT52_INDEX
    jaw_i = idx["jawOpen"]
    lower_l_i = idx["mouthLowerDownLeft"]
    lower_r_i = idx["mouthLowerDownRight"]
    upper_l_i = idx["mouthUpperUpLeft"]
    upper_r_i = idx["mouthUpperUpRight"]
    funnel_i = idx["mouthFunnel"]
    pucker_i = idx["mouthPucker"]
    close_i = idx["mouthClose"]
    tongue_i = idx["tongueOut"]
    stretch_l_i = idx["mouthStretchLeft"]
    stretch_r_i = idx["mouthStretchRight"]
    smile_l_i = idx["mouthSmileLeft"]
    smile_r_i = idx["mouthSmileRight"]

    # Soft-compress effective vertical opening above softKnee (0.46) toward maxAperture (0.55).
    w[funnel_i] = min(float(w[funnel_i]), DSP_MAX_FUNNEL)
    eff = (
        float(w[jaw_i])
        + 0.37 * 0.5 * (float(w[lower_l_i]) + float(w[lower_r_i]))
        + 0.37 * 0.5 * (float(w[upper_l_i]) + float(w[upper_r_i]))
        + 0.45 * float(w[funnel_i])
    )
    if eff > DSP_APERTURE_SOFT_KNEE:
        span = max(1e-4, DSP_APERTURE_MAX - DSP_APERTURE_SOFT_KNEE)
        compressed = DSP_APERTURE_SOFT_KNEE + span * math.tanh(
            (eff - DSP_APERTURE_SOFT_KNEE) / span
        )
        scale = compressed / eff
        w[jaw_i] *= scale
        w[lower_l_i] *= scale
        w[lower_r_i] *= scale
        w[upper_l_i] *= scale
        w[upper_r_i] *= scale
        w[funnel_i] *= scale

    # Lip closure travel guard.
    open_lim = _lip_opening_limit(float(w[close_i]))
    if open_lim < 1.0:
        for ch in (jaw_i, lower_l_i, lower_r_i, upper_l_i, upper_r_i, tongue_i):
            w[ch] = min(float(w[ch]), open_lim)

    # Round vs spread mutual exclusion (matches TS constrainMouth).
    round_val = min(open_lim, max(float(w[pucker_i]), float(w[funnel_i])))
    spread_val = max(
        float(w[stretch_l_i]),
        float(w[stretch_r_i]),
        float(w[smile_l_i]),
        float(w[smile_r_i]),
    )
    strong = max(round_val, spread_val)
    weak = min(round_val, spread_val)
    threshold = max(0.16, 0.6 * strong)
    tie = _smooth((weak - threshold) / (strong - threshold)) if weak > threshold else 0.0
    high = strong - (strong - 0.16) * tie
    low = 0.16 * (1.0 - _smooth((high - 0.16) / 0.28))
    round_limit = min(open_lim, high if round_val >= spread_val else low)
    spread_limit = high if spread_val >= round_val else low
    w[pucker_i] = min(float(w[pucker_i]), round_limit)
    w[funnel_i] = min(float(w[funnel_i]), round_limit)
    w[stretch_l_i] = min(float(w[stretch_l_i]), spread_limit)
    w[stretch_r_i] = min(float(w[stretch_r_i]), spread_limit)
    w[smile_l_i] = min(float(w[smile_l_i]), spread_limit)
    w[smile_r_i] = min(float(w[smile_r_i]), spread_limit)

    # Hard idempotent vertical aperture ceiling.
    eff_post = (
        float(w[jaw_i])
        + 0.37 * 0.5 * (float(w[lower_l_i]) + float(w[lower_r_i]))
        + 0.37 * 0.5 * (float(w[upper_l_i]) + float(w[upper_r_i]))
        + 0.45 * float(w[funnel_i])
    )
    if eff_post > DSP_APERTURE_MAX:
        scale = DSP_APERTURE_MAX / eff_post
        w[jaw_i] *= scale
        w[lower_l_i] *= scale
        w[lower_r_i] *= scale
        w[upper_l_i] *= scale
        w[upper_r_i] *= scale
        w[funnel_i] *= scale


class DeterministicAudioA2F:
    """Canonical matched 6-band formant DSP Audio-to-ARKit-52 fallback synthesizer.

    Mirrors TypeScript AudioFaceDsp + DeterministicPcmA2F 1:1 so server fallback DSP
    and client fallback DSP produce identical natural 10-12 mm conversational apertures.
    Runs 100% offline with pure NumPy using 50%-overlapped Hann-windowed FFT spectral
    bands, unwindowed current-hop RMS, soft stop-dip / nasal /m/ closure, mutual
    exclusion between rounded and spread lip shapes, vertical aperture soft-compression,
    and fps-normalized 20/13 Hz attack/release smoothing.
    """

    def __init__(
        self,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        fps: int = DEFAULT_FPS,
        attack_hz: float = DSP_ATTACK_HZ,
        release_hz: float = DSP_RELEASE_HZ,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
        if fps <= 0:
            raise ValueError(f"fps must be > 0, got {fps}")
        if attack_hz <= 0.0 or release_hz <= 0.0:
            raise ValueError("attack_hz and release_hz must be > 0")
        self.sample_rate = int(sample_rate)
        self.fps = int(fps)
        self.attack_hz = float(attack_hz)
        self.release_hz = float(release_hz)
        self._prev = np.zeros(ARKIT_COUNT, dtype=np.float32)
        self._prev_rms = 0.0
        self._hold = 0.0
        self._contact = 0.0
        self._prev_samples: np.ndarray | None = None

    def reset(self) -> None:
        self._prev.fill(0.0)
        self._prev_rms = 0.0
        self._hold = 0.0
        self._contact = 0.0
        self._prev_samples = None

    def _apply_smoothing(self, target: np.ndarray, *, dt: float) -> np.ndarray:
        attack = 1.0 - math.exp(-self.attack_hz * dt)
        release = 1.0 - math.exp(-self.release_hz * dt)
        alpha = np.where(target > self._prev, attack, release).astype(np.float32)
        smoothed = self._prev + (target - self._prev) * alpha
        smoothed = np.where(smoothed < 1e-4, 0.0, np.clip(smoothed, 0.0, 1.0)).astype(np.float32)
        _compress_and_constrain_mouth(smoothed)
        self._prev = smoothed
        return self._prev.copy()

    def _measure_bands(self, x: np.ndarray, raw_rms: float) -> tuple[float, ...]:
        if self._prev_samples is not None and self._prev_samples.size > 0:
            windowed = np.concatenate((self._prev_samples, x))
        else:
            windowed = x
        self._prev_samples = x.copy()

        count = windowed.size
        hop_max = math.ceil(self.sample_rate / float(self.fps))
        n_fft = max(1024, 1 << (max(count, hop_max * 2) - 1).bit_length())
        mean = float(np.mean(windowed))
        # Periodic Hann window matching TS PcmSpectrum: 0.5 - 0.5 * cos(2*pi*i / count).
        idx = np.arange(count, dtype=np.float64)
        hann = 0.5 - 0.5 * np.cos((2.0 * math.pi * idx) / float(max(1, count)))
        spec = np.fft.rfft((windowed.astype(np.float64) - mean) * hann, n=n_fft)
        power = spec.real * spec.real + spec.imag * spec.imag
        bin_hz = float(self.sample_rate) / float(n_fft)

        band_sums = [0.0] * 6
        total = 0.0
        moment = 0.0
        f1_moment = 0.0
        b_bin = max(1, math.ceil(DSP_BAND_EDGES[0] / bin_hz))
        n_bins = power.size
        for b in range(6):
            end = min(n_bins, math.ceil(DSP_BAND_EDGES[b + 1] / bin_hz))
            if b_bin < end:
                seg = power[b_bin:end]
                seg_sum = float(np.sum(seg))
                seg_bins = np.arange(b_bin, end, dtype=np.float64)
                seg_moment = float(np.sum(seg_bins * seg))
            else:
                seg_sum = 0.0
                seg_moment = 0.0
            b_bin = max(b_bin, end)
            band_sums[b] = seg_sum
            if b in (1, 2):
                f1_moment += seg_moment
            moment += seg_moment
            total += seg_sum

        inv = (1.0 / total) if total > 1e-12 else 0.0
        f1_power = band_sums[1] + band_sums[2]
        f1_hz = (f1_moment * bin_hz / f1_power) if f1_power > total * 0.01 else 0.0
        bands = [math.sqrt(s * inv) for s in band_sums]
        centroid_hz = moment * bin_hz * inv
        rms = _clamp01(raw_rms) if raw_rms > DSP_NOISE_FLOOR else 0.0
        return (bands[0], bands[1], bands[2], bands[3], bands[4], bands[5], rms, centroid_hz, f1_hz)

    def infer_frame(self, window_16k: np.ndarray, *, dt: float | None = None) -> np.ndarray:
        """Compute one deterministic 52-channel ARKit weight vector from a 16 kHz audio window."""
        raw_dt = (
            (window_16k.size / self.sample_rate)
            if (dt is None and window_16k.size > 0)
            else ((1.0 / self.fps) if dt is None else dt)
        )
        step_dt = float(np.clip(raw_dt, 1.0 / 240.0, 0.1))
        frame = np.zeros(ARKIT_COUNT, dtype=np.float32)

        if window_16k.size == 0:
            self._prev_rms = 0.0
            self._hold = 0.0
            self._contact = 0.0
            self._prev_samples = None
            return self._apply_smoothing(frame, dt=step_dt)

        x = np.asarray(window_16k, dtype=np.float32).reshape(-1)
        raw_rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
        rms = _clamp01(raw_rms) if raw_rms > DSP_NOISE_FLOOR else 0.0

        # Linear stop-dip detector (matches TS AudioFaceDsp.sampleBands).
        flux = (rms - self._prev_rms) / (DSP_FULL_SPEECH_RMS * 30.0 * step_dt)
        dip = _smooth((-flux - 0.08) / 0.24) * _smooth(
            (0.58 - rms / (self._prev_rms + 1e-6)) / 0.40
        )
        self._prev_rms = rms
        self._hold = max(0.0, self._hold - step_dt)
        if flux > 0.025:
            self._hold = 0.0
        if dip > 0.0:
            self._contact = dip
            self._hold = 0.052
        contact = self._contact * _smooth(self._hold / 0.025)

        if rms == 0.0:
            self._prev_samples = x.copy()
            if contact <= 0.0:
                return self._apply_smoothing(frame, dt=step_dt)
            f0 = low = high = mid = bright = hiss = centroid_hz = f1_hz = 0.0
        else:
            f0, low, high, mid, bright, hiss, rms, centroid_hz, f1_hz = self._measure_bands(
                x, raw_rms
            )

        total = f0 + low + high + mid + bright + hiss + 1e-8
        centroid = (
            centroid_hz
            if centroid_hz > 0.0
            else (180.0 * f0 + 420.0 * low + 820.0 * high + 1750.0 * mid + 3100.0 * bright + 6400.0 * hiss)
            / total
        )
        noise = hiss / total
        hiss_dominance = hiss / (hiss + bright + mid + 1e-8)
        sibilant = (
            _smooth((noise - 0.16) / 0.29)
            * _smooth((centroid - 2100.0) / 2000.0)
            * _smooth((hiss_dominance - 0.50) / 0.16)
        )
        labiodental = (
            _smooth((noise - 0.06) / 0.15)
            * _smooth(((bright + mid) / total - 0.12) / 0.24)
            * (1.0 - _smooth((hiss_dominance - 0.54) / 0.14))
            * (1.0 - _smooth((centroid - 4800.0) / 1400.0))
            * (1.0 - sibilant)
        )
        nasal = _smooth((f0 / total - 0.72) / 0.14) * (1.0 - sibilant - labiodental)
        vowel = (1.0 - sibilant - labiodental) * _smooth((total - 1e-5) / 0.025)
        formants = low + high + mid + bright + 0.22 * f0 + 1e-8
        front = _smooth(((bright + 0.90 * mid) / formants - 0.18) / 0.32)
        open_ratio = high / (high + low + 0.24 * f0 + 1e-8)
        spread = vowel * _smooth((front - 0.45) / 0.45)
        back = vowel * (1.0 - _smooth(front / 0.55))
        vowel_a = back * _smooth((open_ratio - 0.42) / 0.37)
        rounded = back - vowel_a
        vowel_o = rounded * (
            _smooth((f1_hz - 375.0) / 190.0)
            if f1_hz > 0.0
            else max(_smooth((open_ratio - 0.08) / 0.35), _smooth((centroid - 420.0) / 330.0))
        )
        vowel_u = rounded - vowel_o
        vowel_e = (
            spread
            * (_smooth((f1_hz - 340.0) / 235.0) if f1_hz > 0.0 else _smooth((open_ratio - 0.13) / 0.58))
            * (1.0 - 0.75 * bright / formants)
        )
        vowel_i = spread - vowel_e

        loudness = _clamp01(math.log(rms / DSP_NOISE_FLOOR) / DSP_LOG_RANGE) if rms > 0.0 else 0.0
        seal = _clamp01(max(_clamp01(contact), nasal * 0.85)) * (1.0 - sibilant - labiodental)
        effort = loudness * (1.0 - seal)

        jaw = _clamp01(
            effort
            * (
                0.24
                + 0.20 * vowel_a
                - 0.04 * vowel_o
                - 0.16 * vowel_u
                - 0.16 * vowel_i
                - 0.03 * vowel_e
                - 0.20 * sibilant
                - 0.21 * labiodental
            )
        )
        funnel = min(0.40, _clamp01(effort * (0.36 * vowel_o + 0.24 * vowel_u + 0.05 * labiodental)))
        pucker = min(0.50, _clamp01(effort * (0.50 * vowel_u + 0.18 * vowel_o)))
        stretch = _clamp01(
            effort * (0.44 * vowel_i + 0.32 * vowel_e + 0.30 * sibilant + 0.08 * vowel_a)
        )
        smile = _clamp01(effort * (0.26 * vowel_i + 0.18 * vowel_e + 0.12 * sibilant))
        prosody = _clamp01(loudness * (0.55 + vowel_a * 0.2) + _clamp01(flux) * 0.45)

        lower_down = _clamp01(
            jaw * 0.20 + effort * (0.09 * sibilant + 0.05 * labiodental + 0.06 * vowel_i)
        )
        upper_up = _clamp01(
            jaw * 0.14 + effort * (0.10 * sibilant + 0.16 * labiodental + 0.07 * spread)
        )

        idx = ARKIT52_INDEX
        frame[idx["jawOpen"]] = jaw
        frame[idx["jawForward"]] = funnel * 0.16 + effort * sibilant * 0.08
        frame[idx["mouthFunnel"]] = funnel
        frame[idx["mouthPucker"]] = pucker
        frame[idx["mouthStretchLeft"]] = stretch
        frame[idx["mouthStretchRight"]] = stretch
        frame[idx["mouthSmileLeft"]] = smile
        frame[idx["mouthSmileRight"]] = smile
        frame[idx["mouthLowerDownLeft"]] = lower_down
        frame[idx["mouthLowerDownRight"]] = lower_down
        frame[idx["mouthUpperUpLeft"]] = upper_up
        frame[idx["mouthUpperUpRight"]] = upper_up
        frame[idx["mouthRollLower"]] = _clamp01(effort * labiodental * 0.72)
        frame[idx["mouthPressLeft"]] = seal * 0.36
        frame[idx["mouthPressRight"]] = seal * 0.36
        frame[idx["mouthClose"]] = seal * 0.88
        frame[idx["mouthShrugUpper"]] = pucker * 0.14
        frame[idx["mouthShrugLower"]] = pucker * 0.18
        frame[idx["cheekSquintLeft"]] = smile * 0.24
        frame[idx["cheekSquintRight"]] = smile * 0.24
        frame[idx["browInnerUp"]] = prosody * 0.20
        frame[idx["browOuterUpLeft"]] = prosody * 0.14
        frame[idx["browOuterUpRight"]] = prosody * 0.14

        return self._apply_smoothing(frame, dt=step_dt)

    def infer_frames(self, audio_16k: np.ndarray, *, fps: int = DEFAULT_FPS) -> np.ndarray:
        """Infer a batch of frames of shape (num_frames, 52) from 16 kHz float32 audio."""
        num_frames = (audio_16k.size * fps) // self.sample_rate
        if num_frames <= 0:
            return np.empty((0, ARKIT_COUNT), dtype=np.float32)
        dt = 1.0 / float(fps)
        out = np.empty((num_frames, ARKIT_COUNT), dtype=np.float32)
        for idx in range(num_frames):
            start = (idx * self.sample_rate) // fps
            end = ((idx + 1) * self.sample_rate) // fps
            out[idx] = self.infer_frame(audio_16k[start:end], dt=dt)
        return out


class OnnxLamBackend:
    """Real onnxruntime CPUExecutionProvider backend for lam-int8.onnx."""

    def __init__(
        self,
        model_path: Path,
        *,
        providers: Sequence[str] = ("CPUExecutionProvider",),
        threads: int = 2,
    ) -> None:
        self.providers = validate_onnx_providers(providers, cpu_only=True)
        self.model_path = Path(model_path)
        self.threads = int(threads)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"lam-int8 model weights not found at {self.model_path}")

        import onnxruntime as ort  # type: ignore[import-not-found]

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=list(self.providers),
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name

    def infer_frames(self, audio_16k: np.ndarray, *, fps: int = DEFAULT_FPS) -> np.ndarray:
        """Run CPUExecutionProvider inference on 16 kHz mono float32 audio."""
        if audio_16k.size == 0:
            return np.empty((0, ARKIT_COUNT), dtype=np.float32)
        waveform = audio_16k.astype(np.float32, copy=False).reshape(1, -1)
        outputs = self._session.run([self._output_name], {self._input_name: waveform})
        raw = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        num_frames = raw.size // ARKIT_COUNT
        if num_frames <= 0:
            return np.empty((0, ARKIT_COUNT), dtype=np.float32)
        frames = raw[: num_frames * ARKIT_COUNT].reshape(num_frames, ARKIT_COUNT)
        clean = np.clip(np.where(np.isfinite(frames), frames, 0.0), 0.0, 1.0).astype(np.float32)
        if clean.shape[0] >= 3:
            # 3-frame zero-phase temporal smoothing suppresses single-frame 30 Hz quantization spikes.
            k0, k1, k2 = ONNX_TEMPORAL_KERNEL
            smoothed = clean.copy()
            smoothed[1:-1] = k0 * clean[:-2] + k1 * clean[1:-1] + k2 * clean[2:]
            smoothed[0] = (k0 + k1) * clean[0] + k2 * clean[1]
            smoothed[-1] = k0 * clean[-2] + (k1 + k2) * clean[-1]
            clean = np.clip(smoothed, 0.0, 1.0).astype(np.float32)
        return clean


def _align_up_samples(sample_count: int, step: int = ONNX_ALIGN_SAMPLES) -> int:
    """Round sample_count up to a multiple of step (1,600 samples = 3x30Hz = 5x50Hz frames)."""
    if sample_count <= 0:
        return step
    return ((sample_count + step - 1) // step) * step


class LamStreamSession:
    """Stateful per-connection PCM16-to-ARKit-52 streaming session."""

    def __init__(
        self,
        streamer: LamAudioStreamer,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        fps: int = DEFAULT_FPS,
        framing: FramingMode = "framed",
        onnx_lookback_samples: int = ONNX_LOOKBACK_SAMPLES,
        onnx_min_window_samples: int = ONNX_MIN_WINDOW_SAMPLES,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
        if fps <= 0:
            raise ValueError(f"fps must be > 0, got {fps}")
        if framing not in ("framed", "raw"):
            raise ValueError(f"framing must be 'framed' or 'raw', got {framing!r}")
        if onnx_min_window_samples < 5_120:
            raise ValueError(
                f"onnx_min_window_samples must be >= 5120 (0.32 s), got {onnx_min_window_samples}"
            )
        if onnx_lookback_samples < 0:
            raise ValueError(f"onnx_lookback_samples must be >= 0, got {onnx_lookback_samples}")

        self._streamer = streamer
        self.sample_rate = int(sample_rate)
        self.fps = int(fps)
        self.framing: FramingMode = framing
        self._onnx_lookback_samples = int(onnx_lookback_samples)
        self._onnx_min_window_samples = int(onnx_min_window_samples)
        self._dsp = DeterministicAudioA2F(sample_rate=DEFAULT_SAMPLE_RATE, fps=self.fps)

        self._pending_byte = b""
        self._audio_buffer = np.empty(0, dtype=np.float32)
        self._buffer_start_sample = 0
        self._total_samples_16k = 0
        self._emitted_frames = 0
        self._bytes_emitted = 0
        self._last_onnx_frame: np.ndarray | None = None

    @property
    def backend_name(self) -> str:
        return self._streamer.backend_name

    @property
    def calibration(self) -> CalibrationMode:
        return self._streamer.calibration

    @property
    def target_sample_rate(self) -> int:
        return DEFAULT_SAMPLE_RATE

    @property
    def emitted_frames(self) -> int:
        return self._emitted_frames

    @property
    def bytes_emitted(self) -> int:
        return self._bytes_emitted

    def reset(self) -> None:
        """Reset all streaming buffers, rolling lookback history, and counters."""
        self._dsp.reset()
        self._pending_byte = b""
        self._audio_buffer = np.empty(0, dtype=np.float32)
        self._buffer_start_sample = 0
        self._total_samples_16k = 0
        self._emitted_frames = 0
        self._bytes_emitted = 0
        self._last_onnx_frame = None

    def _infer_onnx_batch(
        self,
        first_frame: int,
        frames_to_emit: int,
        last_real_end: int,
        *,
        right_pad_samples: int = 0,
    ) -> np.ndarray:
        """Run sliding-window ONNX inference with safe left-padding and exact timeline slicing."""
        backend = self._streamer.onnx_backend
        assert backend is not None

        first_start = (first_frame * DEFAULT_SAMPLE_RATE) // self.fps
        win_end_sample = last_real_end + right_pad_samples
        chunk_span_samples = max(1, win_end_sample - first_start)

        if first_frame == 0 and win_end_sample >= self._onnx_min_window_samples:
            # Large one-shot utterance start (>= min safe window): avoid unneeded left padding.
            raw_win_samples = win_end_sample
        elif first_frame == 0:
            # Early short streaming chunk: pad up to the full rolling context window so early
            # frames never hit the short-window NaN path and have consistent context length.
            raw_win_samples = max(self._onnx_min_window_samples, self._onnx_lookback_samples)
        else:
            raw_win_samples = max(
                self._onnx_min_window_samples,
                self._onnx_lookback_samples + chunk_span_samples,
            )

        # Align window to exact 1,600-sample (0.1 s = 3x30Hz = 5x50Hz) boundaries so
        # lam-int8.onnx's CeilToInt(30 * N / 16000) and Wav2Vec2 50->30Hz interpolation
        # stay phase-locked with zero fractional frame jitter.
        win_samples = _align_up_samples(raw_win_samples, ONNX_ALIGN_SAMPLES)
        win_start_sample = win_end_sample - win_samples

        pad_left = max(0, self._buffer_start_sample - win_start_sample)
        real_start_rel = max(0, win_start_sample - self._buffer_start_sample)
        real_end_rel = max(real_start_rel, last_real_end - self._buffer_start_sample)
        real_slice = self._audio_buffer[real_start_rel:real_end_rel]

        parts: list[np.ndarray] = []
        if pad_left > 0:
            parts.append(np.zeros(pad_left, dtype=np.float32))
        if real_slice.size > 0:
            parts.append(real_slice)
        if right_pad_samples > 0:
            parts.append(np.zeros(right_pad_samples, dtype=np.float32))
        win_audio = parts[0] if len(parts) == 1 else np.concatenate(parts)

        pred = backend.infer_frames(win_audio, fps=ONNX_MODEL_FPS)
        if pred.shape[0] == 0:
            weights_batch = np.zeros((frames_to_emit, ARKIT_COUNT), dtype=np.float32)
        else:
            win_model_frames = (win_samples * ONNX_MODEL_FPS) // DEFAULT_SAMPLE_RATE
            if self.fps == ONNX_MODEL_FPS and pred.shape[0] == win_model_frames:
                slice_start = win_model_frames - frames_to_emit
                weights_batch = pred[slice_start:win_model_frames].copy()
            else:
                # Map each emitted frame center in global sample space onto pred's [0..M) grid,
                # accounting for pad_left via win_start_sample.
                m_frames = pred.shape[0]
                frame_indices = np.arange(
                    first_frame, first_frame + frames_to_emit, dtype=np.float64
                )
                center_samples = (
                    (frame_indices + 0.5) * (DEFAULT_SAMPLE_RATE / float(self.fps))
                ) - float(win_start_sample)
                pos = np.clip(
                    (center_samples / float(win_samples)) * float(m_frames) - 0.5,
                    0.0,
                    float(m_frames - 1),
                )
                lo = np.floor(pos).astype(np.int64)
                hi = np.minimum(m_frames - 1, lo + 1)
                frac = (pos - lo).astype(np.float32)[:, None]
                weights_batch = (pred[lo] * (1.0 - frac) + pred[hi] * frac).astype(np.float32)

        # Strengthened 3-frame chunk-boundary continuity taper suppresses sliding-window seams.
        if self._last_onnx_frame is not None and weights_batch.shape[0] > 0:
            a0 = np.float32(ONNX_BOUNDARY_SMOOTH_ALPHA)
            weights_batch[0] = (1.0 - a0) * weights_batch[0] + a0 * self._last_onnx_frame
            if weights_batch.shape[0] > 1:
                a1 = np.float32(ONNX_BOUNDARY_SMOOTH_ALPHA * 0.50)
                weights_batch[1] = (1.0 - a1) * weights_batch[1] + a1 * weights_batch[0]
            if weights_batch.shape[0] > 2:
                a2 = np.float32(ONNX_BOUNDARY_SMOOTH_ALPHA * 0.20)
                weights_batch[2] = (1.0 - a2) * weights_batch[2] + a2 * weights_batch[1]

        if weights_batch.shape[0] > 0:
            self._last_onnx_frame = weights_batch[-1].copy()
        return weights_batch

    def _pack_batch(self, first_frame: int, weights_batch: np.ndarray) -> list[bytes]:
        packets: list[bytes] = []
        for offset in range(weights_batch.shape[0]):
            frame_idx = first_frame + offset
            if self.framing == "framed":
                packet = pack_frame(frame_idx, weights_batch[offset])
            else:
                packet = quantize_arkit52(weights_batch[offset])
            packets.append(packet)
            self._bytes_emitted += len(packet)
        self._emitted_frames += int(weights_batch.shape[0])
        return packets

    def _trim_audio_buffer(self, consumed_end_sample: int) -> None:
        if self._streamer.onnx_backend is not None:
            retain = self._onnx_lookback_samples + ONNX_ALIGN_SAMPLES
            keep_from = max(self._buffer_start_sample, consumed_end_sample - retain)
            drop_count = keep_from - self._buffer_start_sample
        else:
            drop_count = max(0, consumed_end_sample - self._buffer_start_sample)
        if drop_count > 0:
            self._audio_buffer = self._audio_buffer[drop_count:]
            self._buffer_start_sample += drop_count

    def feed_pcm16(self, chunk: bytes | bytearray | memoryview) -> list[bytes]:
        """Ingest a PCM16 LE mono audio chunk and emit quantized binary ARKit-52 frames."""
        raw = self._pending_byte + bytes(chunk)
        if len(raw) % 2 == 1:
            self._pending_byte = raw[-1:]
            raw = raw[:-1]
        else:
            self._pending_byte = b""

        if not raw:
            return []

        samples = pcm16_bytes_to_float32(raw)
        if self.sample_rate != DEFAULT_SAMPLE_RATE:
            samples = resample_mono(samples, self.sample_rate, DEFAULT_SAMPLE_RATE)

        if samples.size == 0:
            return []

        if self._audio_buffer.size == 0:
            self._audio_buffer = samples
        else:
            self._audio_buffer = np.concatenate((self._audio_buffer, samples))
        self._total_samples_16k += int(samples.size)

        target_frames = (self._total_samples_16k * self.fps) // DEFAULT_SAMPLE_RATE
        frames_to_emit = target_frames - self._emitted_frames
        if frames_to_emit <= 0:
            return []

        first_frame = self._emitted_frames
        last_end = ((first_frame + frames_to_emit) * DEFAULT_SAMPLE_RATE) // self.fps

        if self._streamer.onnx_backend is not None:
            weights_batch = self._infer_onnx_batch(first_frame, frames_to_emit, last_end)
        else:
            dt = 1.0 / float(self.fps)
            weights_batch = np.empty((frames_to_emit, ARKIT_COUNT), dtype=np.float32)
            for offset in range(frames_to_emit):
                idx = first_frame + offset
                seg_start = ((idx * DEFAULT_SAMPLE_RATE) // self.fps) - self._buffer_start_sample
                seg_end = (((idx + 1) * DEFAULT_SAMPLE_RATE) // self.fps) - self._buffer_start_sample
                weights_batch[offset] = self._dsp.infer_frame(
                    self._audio_buffer[seg_start:seg_end],
                    dt=dt,
                )

        packets = self._pack_batch(first_frame, weights_batch)
        self._trim_audio_buffer(last_end)
        return packets

    def flush(self) -> list[bytes]:
        """Emit a final partial tail frame if un-emitted audio remains, then align buffer."""
        self._pending_byte = b""
        emitted_end_sample = (self._emitted_frames * DEFAULT_SAMPLE_RATE) // self.fps
        remaining_samples = self._total_samples_16k - emitted_end_sample
        if remaining_samples <= 0:
            return []

        first_frame = self._emitted_frames
        next_frame_end = ((first_frame + 1) * DEFAULT_SAMPLE_RATE) // self.fps
        right_pad = max(0, next_frame_end - self._total_samples_16k)

        if self._streamer.onnx_backend is not None:
            weights_batch = self._infer_onnx_batch(
                first_frame,
                1,
                self._total_samples_16k,
                right_pad_samples=right_pad,
            )
        else:
            rel_start = max(0, emitted_end_sample - self._buffer_start_sample)
            tail = self._audio_buffer[rel_start:]
            if right_pad > 0:
                tail = np.concatenate((tail, np.zeros(right_pad, dtype=np.float32)))
            weights_batch = self._dsp.infer_frame(tail, dt=1.0 / float(self.fps)).reshape(
                1, ARKIT_COUNT
            )

        if right_pad > 0:
            pad_zeros = np.zeros(right_pad, dtype=np.float32)
            self._audio_buffer = (
                pad_zeros
                if self._audio_buffer.size == 0
                else np.concatenate((self._audio_buffer, pad_zeros))
            )
            self._total_samples_16k += right_pad

        packets = self._pack_batch(first_frame, weights_batch)
        self._trim_audio_buffer(self._total_samples_16k)
        return packets


class LamAudioStreamer:
    """Server-side adapter for optional user-supplied lam-int8.onnx with built-in pure-NumPy DeterministicAudioA2F fallback."""

    def __init__(
        self,
        *,
        model_path: Path | None = None,
        providers: Sequence[str] = ("CPUExecutionProvider",),
        threads: int = 2,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        fps: int = DEFAULT_FPS,
    ) -> None:
        # Always validate providers eagerly so CoreMLExecutionProvider fails immediately.
        self.providers = validate_onnx_providers(providers, cpu_only=True)
        self.threads = int(threads)
        self.model_path = Path(model_path) if model_path is not None else None
        self.sample_rate = int(sample_rate)
        self.fps = int(fps)
        self.onnx_backend: OnnxLamBackend | None = None
        self.backend_name: str = "deterministic_dsp"

        if self.model_path is not None and self.model_path.is_file():
            try:
                self.onnx_backend = OnnxLamBackend(
                    self.model_path,
                    providers=self.providers,
                    threads=self.threads,
                )
                self.backend_name = "onnxruntime_cpu"
            except ImportError:
                self.onnx_backend = None
                self.backend_name = "deterministic_dsp"

    @property
    def calibration(self) -> CalibrationMode:
        """Return calibration profile: 'lam-int8' for ONNX backend, 'full-scale' for DSP."""
        return "lam-int8" if self.onnx_backend is not None else "full-scale"

    def create_session(
        self,
        *,
        sample_rate: int | None = None,
        fps: int | None = None,
        framing: FramingMode = "framed",
    ) -> LamStreamSession:
        """Create a new stateful streaming session."""
        return LamStreamSession(
            self,
            sample_rate=self.sample_rate if sample_rate is None else sample_rate,
            fps=self.fps if fps is None else fps,
            framing=framing,
        )

    def infer_pcm16(
        self,
        pcm16: bytes | bytearray | memoryview,
        *,
        sample_rate: int | None = None,
        fps: int | None = None,
        framing: FramingMode = "framed",
    ) -> list[bytes]:
        """One-shot PCM16-to-ARKit-52 inference returning quantized binary frames."""
        session = self.create_session(sample_rate=sample_rate, fps=fps, framing=framing)
        return session.feed_pcm16(pcm16)

    def info(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name,
            "calibration": self.calibration,
            "providers": list(self.providers),
            "threads": self.threads,
            "sampleRate": self.sample_rate,
            "fps": self.fps,
            "arkitChannels": ARKIT_COUNT,
            "framedBytesPerFrame": FRAME_PACKET_BYTES,
            "rawBytesPerFrame": ARKIT_COUNT,
        }
