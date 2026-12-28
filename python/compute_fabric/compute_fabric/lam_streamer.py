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
FramingMode = Literal["framed", "raw"]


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
    """Resample 1-D mono float32 audio linearly from src_rate to dst_rate."""
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError(f"Sample rates must be positive, got {src_rate} -> {dst_rate}")
    if src_rate == dst_rate or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    dst_len = max(1, round(samples.size * (dst_rate / src_rate)))
    src_positions = np.linspace(0.0, max(0, samples.size - 1), num=dst_len, dtype=np.float32)
    src_indices = np.arange(samples.size, dtype=np.float32)
    return np.interp(src_positions, src_indices, samples).astype(np.float32)


class DeterministicAudioA2F:
    """Deterministic DSP-spectral Audio-to-ARKit-52 fallback synthesizer.

    Runs 100% offline with pure NumPy when lam-int8.onnx or onnxruntime is absent.
    Maps low/mid/high spectral band energies and RMS envelope into realistic ARKit-52
    speech mouth weights while keeping silence at zero.
    """

    def __init__(self, *, sample_rate: int = DEFAULT_SAMPLE_RATE, smoothing: float = 0.35) -> None:
        self.sample_rate = int(sample_rate)
        self.smoothing = float(np.clip(smoothing, 0.0, 0.95))
        self._prev = np.zeros(ARKIT_COUNT, dtype=np.float32)

    def reset(self) -> None:
        self._prev.fill(0.0)

    def infer_frame(self, window_16k: np.ndarray) -> np.ndarray:
        """Compute one deterministic 52-channel ARKit weight vector from a 16 kHz audio window."""
        frame = np.zeros(ARKIT_COUNT, dtype=np.float32)
        if window_16k.size == 0:
            self._prev *= self.smoothing
            return self._prev.copy()

        rms = float(np.sqrt(np.mean(np.square(window_16k, dtype=np.float32))))
        if rms < 1e-4:
            self._prev *= self.smoothing
            if float(np.max(self._prev)) < 1e-3:
                self._prev.fill(0.0)
            return self._prev.copy()

        # Log-compressed loudness envelope in [0, 1].
        energy = float(np.clip(math.log1p(rms * 18.0) / math.log1p(18.0), 0.0, 1.0))

        # Hann-windowed spectral bands.
        hann = np.hanning(window_16k.size).astype(np.float32)
        spectrum = np.abs(np.fft.rfft(window_16k * hann))
        freqs = np.fft.rfftfreq(window_16k.size, d=1.0 / self.sample_rate)
        total_spec = float(np.sum(spectrum)) + 1e-8

        low_mask = (freqs >= 80.0) & (freqs < 450.0)
        mid_mask = (freqs >= 450.0) & (freqs < 1800.0)
        high_mask = (freqs >= 1800.0) & (freqs <= 6500.0)

        low_ratio = float(np.sum(spectrum[low_mask])) / total_spec
        mid_ratio = float(np.sum(spectrum[mid_mask])) / total_spec
        high_ratio = float(np.sum(spectrum[high_mask])) / total_spec

        # Zero-crossing rate separates fricatives/sibilants from vowels.
        signs = np.signbit(window_16k)
        zcr = float(np.mean(signs[1:] != signs[:-1])) if window_16k.size > 1 else 0.0

        jaw_open = np.clip(energy * (0.55 + 0.75 * low_ratio + 0.35 * mid_ratio), 0.0, 1.0)
        funnel = np.clip(energy * (0.30 + 0.85 * mid_ratio), 0.0, 1.0)
        pucker = np.clip(energy * (0.20 + 0.65 * low_ratio * (1.0 - zcr)), 0.0, 1.0)
        smile = np.clip(energy * (0.18 + 0.60 * mid_ratio), 0.0, 1.0)
        sibilant = np.clip(energy * (0.25 + 1.10 * high_ratio + 0.50 * zcr), 0.0, 1.0)
        lip_open = np.clip(jaw_open * 0.78, 0.0, 1.0)

        frame[ARKIT52_INDEX["jawOpen"]] = jaw_open
        frame[ARKIT52_INDEX["mouthLowerDownLeft"]] = lip_open
        frame[ARKIT52_INDEX["mouthLowerDownRight"]] = lip_open
        frame[ARKIT52_INDEX["mouthUpperUpLeft"]] = lip_open * 0.65
        frame[ARKIT52_INDEX["mouthUpperUpRight"]] = lip_open * 0.65
        frame[ARKIT52_INDEX["mouthFunnel"]] = funnel * 0.72
        frame[ARKIT52_INDEX["mouthPucker"]] = pucker * 0.58
        frame[ARKIT52_INDEX["mouthSmileLeft"]] = smile * 0.52
        frame[ARKIT52_INDEX["mouthSmileRight"]] = smile * 0.52
        frame[ARKIT52_INDEX["mouthStretchLeft"]] = sibilant * 0.45
        frame[ARKIT52_INDEX["mouthStretchRight"]] = sibilant * 0.45
        frame[ARKIT52_INDEX["mouthPressLeft"]] = sibilant * 0.30
        frame[ARKIT52_INDEX["mouthPressRight"]] = sibilant * 0.30
        frame[ARKIT52_INDEX["mouthClose"]] = np.clip((1.0 - jaw_open) * sibilant * 0.40, 0.0, 1.0)
        frame[ARKIT52_INDEX["mouthDimpleLeft"]] = smile * 0.25
        frame[ARKIT52_INDEX["mouthDimpleRight"]] = smile * 0.25
        frame[ARKIT52_INDEX["mouthRollLower"]] = sibilant * 0.22
        frame[ARKIT52_INDEX["mouthShrugUpper"]] = energy * 0.16
        frame[ARKIT52_INDEX["cheekSquintLeft"]] = smile * 0.20
        frame[ARKIT52_INDEX["cheekSquintRight"]] = smile * 0.20
        frame[ARKIT52_INDEX["browInnerUp"]] = energy * 0.14

        smoothed = (1.0 - self.smoothing) * frame + self.smoothing * self._prev
        self._prev = np.clip(smoothed, 0.0, 1.0).astype(np.float32)
        return self._prev.copy()

    def infer_frames(self, audio_16k: np.ndarray, *, fps: int = DEFAULT_FPS) -> np.ndarray:
        """Infer a batch of frames of shape (num_frames, 52) from 16 kHz float32 audio."""
        num_frames = (audio_16k.size * fps) // self.sample_rate
        if num_frames <= 0:
            return np.empty((0, ARKIT_COUNT), dtype=np.float32)
        out = np.empty((num_frames, ARKIT_COUNT), dtype=np.float32)
        for idx in range(num_frames):
            start = (idx * self.sample_rate) // fps
            end = ((idx + 1) * self.sample_rate) // fps
            out[idx] = self.infer_frame(audio_16k[start:end])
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
        clean = np.where(np.isfinite(frames), frames, 0.0)
        return np.clip(clean, 0.0, 1.0).astype(np.float32)


class LamStreamSession:
    """Stateful per-connection PCM16-to-ARKit-52 streaming session."""

    def __init__(
        self,
        streamer: LamAudioStreamer,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        fps: int = DEFAULT_FPS,
        framing: FramingMode = "framed",
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
        if fps <= 0:
            raise ValueError(f"fps must be > 0, got {fps}")
        if framing not in ("framed", "raw"):
            raise ValueError(f"framing must be 'framed' or 'raw', got {framing!r}")

        self._streamer = streamer
        self.sample_rate = int(sample_rate)
        self.fps = int(fps)
        self.framing: FramingMode = framing
        self._dsp = DeterministicAudioA2F(sample_rate=DEFAULT_SAMPLE_RATE)

        self._pending_byte = b""
        self._audio_buffer = np.empty(0, dtype=np.float32)
        self._buffer_start_sample = 0
        self._total_samples_16k = 0
        self._emitted_frames = 0
        self._bytes_emitted = 0

    @property
    def emitted_frames(self) -> int:
        return self._emitted_frames

    @property
    def bytes_emitted(self) -> int:
        return self._bytes_emitted

    def reset(self) -> None:
        """Reset all streaming buffers and counters."""
        self._dsp.reset()
        self._pending_byte = b""
        self._audio_buffer = np.empty(0, dtype=np.float32)
        self._buffer_start_sample = 0
        self._total_samples_16k = 0
        self._emitted_frames = 0
        self._bytes_emitted = 0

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
        first_start = (first_frame * DEFAULT_SAMPLE_RATE) // self.fps
        last_end = ((first_frame + frames_to_emit) * DEFAULT_SAMPLE_RATE) // self.fps
        rel_start = first_start - self._buffer_start_sample
        rel_end = last_end - self._buffer_start_sample
        batch_audio = self._audio_buffer[rel_start:rel_end]

        if self._streamer.onnx_backend is not None:
            weights_batch = self._streamer.onnx_backend.infer_frames(batch_audio, fps=self.fps)
            # Pad or trim if model frame rounding differs by +/- 1 frame.
            if weights_batch.shape[0] < frames_to_emit:
                pad_count = frames_to_emit - weights_batch.shape[0]
                tail = (
                    weights_batch[-1:]
                    if weights_batch.shape[0] > 0
                    else np.zeros((1, ARKIT_COUNT), dtype=np.float32)
                )
                weights_batch = np.concatenate(
                    (weights_batch, np.repeat(tail, pad_count, axis=0)),
                    axis=0,
                )
            elif weights_batch.shape[0] > frames_to_emit:
                weights_batch = weights_batch[:frames_to_emit]
        else:
            weights_batch = np.empty((frames_to_emit, ARKIT_COUNT), dtype=np.float32)
            for offset in range(frames_to_emit):
                idx = first_frame + offset
                seg_start = ((idx * DEFAULT_SAMPLE_RATE) // self.fps) - self._buffer_start_sample
                seg_end = (((idx + 1) * DEFAULT_SAMPLE_RATE) // self.fps) - self._buffer_start_sample
                weights_batch[offset] = self._dsp.infer_frame(self._audio_buffer[seg_start:seg_end])

        packets: list[bytes] = []
        for offset in range(frames_to_emit):
            frame_idx = first_frame + offset
            if self.framing == "framed":
                packet = pack_frame(frame_idx, weights_batch[offset])
            else:
                packet = quantize_arkit52(weights_batch[offset])
            packets.append(packet)
            self._bytes_emitted += len(packet)

        self._emitted_frames += frames_to_emit
        drop_count = max(0, rel_end)
        if drop_count > 0:
            self._audio_buffer = self._audio_buffer[drop_count:]
            self._buffer_start_sample += drop_count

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
            "providers": list(self.providers),
            "threads": self.threads,
            "sampleRate": self.sample_rate,
            "fps": self.fps,
            "arkitChannels": ARKIT_COUNT,
            "framedBytesPerFrame": FRAME_PACKET_BYTES,
            "rawBytesPerFrame": ARKIT_COUNT,
        }
