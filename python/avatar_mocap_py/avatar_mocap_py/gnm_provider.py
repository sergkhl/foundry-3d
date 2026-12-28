"""google/gnm local Apple Metal GPU reference-video facial mocap extractor.

Enforces ADR 0002:
- Strictly offline local Apple Metal GPU (``accelerator="gpu"``, ``privacy_zone="local_only"``).
- Hard biometric privacy guard: raises ``BiometricPrivacyError`` if ``privacy_zone != "local_only"``
  or if any remote URL (``http://``, ``https://``, etc.) is supplied.
- Drives the GLR (``edge_xxs``) -> GMR (``vit_large``) -> OpenXR-63 Mapper (+ optional JAX
  FirstOrderFitter) pipeline into canonical ``UnifiedFaceFrame`` + ``ARKit-52`` tracks.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import math
import platform
import shutil
import subprocess
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from PIL import Image

from .unified_face_frame import (
    OPENXR63_INDEX,
    BinocularGaze,
    BiometricPrivacyError,
    HeadPose,
    UnifiedFaceFrame,
    UnifiedTongue,
    euler_pyr_to_quat_xyzw,
    export_face_track_npz,
    openxr63_batch_to_arkit52,
    validate_local_media_source,
    validate_local_privacy_zone,
)

__all__ = [
    "BiometricPrivacyError",
    "GnmBackend",
    "GnmEnvironmentProbe",
    "GnmExtractionResult",
    "GnmInferenceResult",
    "GnmMetalConfig",
    "GnmReferenceVideoExtractor",
    "GnmRuntimeUnavailableError",
    "GoogleGnmMetalBackend",
    "SyntheticGnmBackend",
    "probe_gnm_environment",
]

_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
_ARRAY_EXTENSIONS: frozenset[str] = frozenset({".npy", ".npz"})


class GnmRuntimeUnavailableError(RuntimeError):
    """Raised when the real google/gnm runtime or weights are not installed locally."""


@dataclass(frozen=True, slots=True)
class GnmMetalConfig:
    """Configuration for local Apple Metal GPU google/gnm reference-video extraction."""

    accelerator: Literal["gpu", "mps", "cpu"] = "gpu"
    glr_model: str = "edge_xxs"
    gmr_model: str = "vit_large"
    use_jax_fitter: bool = False
    idle_evict_sec: float = 300.0
    privacy_zone: str = "local_only"
    weights_dir: Path | None = None
    expected_end_to_end_fps: float = 10.53

    def __post_init__(self) -> None:
        validate_local_privacy_zone(self.privacy_zone, context="google/gnm reference-video extractor")
        if self.accelerator not in ("gpu", "mps", "cpu"):
            raise ValueError(f"Unsupported accelerator {self.accelerator!r}; expected 'gpu', 'mps', or 'cpu'")
        if self.idle_evict_sec <= 0.0:
            raise ValueError(f"idle_evict_sec must be > 0, got {self.idle_evict_sec!r}")
        if self.weights_dir is not None:
            validate_local_media_source(self.weights_dir, context="google/gnm weights_dir")


@dataclass(frozen=True, slots=True)
class GnmEnvironmentProbe:
    """Diagnostic probe of local Apple Silicon Metal GPU and google/gnm runtime availability."""

    platform_system: str
    machine: str
    is_apple_silicon: bool
    metal_gpu_detected: bool
    torch_installed: bool
    torch_mps_available: bool
    jax_installed: bool
    jax_metal_available: bool
    gnm_installed: bool
    gnm_version: str | None
    ffmpeg_available: bool
    recommended_accelerator: Literal["gpu", "cpu"]
    ready_for_inference: bool
    notes: tuple[str, ...] = ()


def probe_gnm_environment() -> GnmEnvironmentProbe:
    """Inspect local Apple Silicon Metal GPU, PyTorch MPS, JAX Metal, and google/gnm availability.

    Never crashes when optional ML packages or weights are not installed.
    """
    sys_name = platform.system()
    machine = platform.machine()
    is_apple_silicon = sys_name == "Darwin" and machine in ("arm64", "aarch64")
    notes: list[str] = []

    torch_installed = False
    torch_mps_available = False
    try:
        torch_mod = importlib.import_module("torch")
        torch_installed = True
        mps_backend = getattr(getattr(torch_mod, "backends", None), "mps", None)
        if mps_backend is not None and callable(getattr(mps_backend, "is_available", None)):
            torch_mps_available = bool(mps_backend.is_available())
    except (ImportError, OSError, RuntimeError, AttributeError):
        notes.append("torch is not installed in the active environment")

    jax_installed = False
    jax_metal_available = False
    try:
        jax_mod = importlib.import_module("jax")
        jax_installed = True
        try:
            metal_devices = jax_mod.devices("METAL")
            jax_metal_available = len(metal_devices) > 0
        except (RuntimeError, ValueError, KeyError, AttributeError):
            try:
                all_devices = jax_mod.devices()
                jax_metal_available = any(
                    "metal" in str(getattr(dev, "platform", "")).lower() for dev in all_devices
                )
            except (RuntimeError, ValueError, AttributeError):
                jax_metal_available = False
    except (ImportError, OSError, RuntimeError, AttributeError):
        notes.append("jax is not installed (optional for FirstOrderFitter hero takes)")

    gnm_installed = False
    gnm_version: str | None = None
    try:
        gnm_mod = importlib.import_module("gnm")
        gnm_installed = True
        gnm_version = getattr(gnm_mod, "__version__", None)
        if gnm_version is None:
            try:
                gnm_version = importlib.metadata.version("gnm")
            except importlib.metadata.PackageNotFoundError:
                gnm_version = "installed"
    except (ImportError, OSError, RuntimeError, AttributeError):
        notes.append(
            "google/gnm package is not installed yet; pass SyntheticGnmBackend for deterministic testing"
        )

    ffmpeg_available = shutil.which("ffmpeg") is not None
    if not ffmpeg_available:
        notes.append("ffmpeg not found on PATH; video decoding falls back to image dirs / .npy / cv2")

    metal_gpu_detected = is_apple_silicon or torch_mps_available or jax_metal_available
    recommended_accelerator: Literal["gpu", "cpu"] = "gpu" if metal_gpu_detected else "cpu"
    ready_for_inference = gnm_installed and (metal_gpu_detected or torch_installed or jax_installed)

    return GnmEnvironmentProbe(
        platform_system=sys_name,
        machine=machine,
        is_apple_silicon=is_apple_silicon,
        metal_gpu_detected=metal_gpu_detected,
        torch_installed=torch_installed,
        torch_mps_available=torch_mps_available,
        jax_installed=jax_installed,
        jax_metal_available=jax_metal_available,
        gnm_installed=gnm_installed,
        gnm_version=gnm_version,
        ffmpeg_available=ffmpeg_available,
        recommended_accelerator=recommended_accelerator,
        ready_for_inference=ready_for_inference,
        notes=tuple(notes),
    )


@dataclass(frozen=True, slots=True)
class GnmInferenceResult:
    """Single-frame output from a GNM backend before packaging into UnifiedFaceFrame."""

    openxr63: np.ndarray
    tongue: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)
    gaze: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    head_rot_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    head_pos_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    confidence: float = 1.0
    stage_timings_ms: dict[str, float] = field(default_factory=dict)


class GnmBackend(Protocol):
    """Injectable backend interface driving GLR -> GMR -> OpenXR-63 extraction."""

    name: str

    @property
    def is_loaded(self) -> bool:
        ...

    def load(self, config: GnmMetalConfig) -> None:
        ...

    def infer_frame(self, rgb_frame: np.ndarray, timestamp_sec: float) -> GnmInferenceResult:
        ...

    def evict(self) -> None:
        ...


class GoogleGnmMetalBackend:
    """Real google/gnm local Apple Metal GPU adapter (GLR edge_xxs -> GMR vit_large -> OpenXR-63).

    Imports ``gnm`` lazily inside ``load()`` so module import works cleanly even when weights or
    the ``gnm`` package have not been provisioned on the workstation yet.
    """

    name = "google_gnm_metal"

    def __init__(self) -> None:
        self._loaded = False
        self._config: GnmMetalConfig | None = None
        self._glr: Any = None
        self._gmr: Any = None
        self._openxr_mapper: Any = None
        self._jax_fitter: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, config: GnmMetalConfig) -> None:
        validate_local_privacy_zone(config.privacy_zone, context="GoogleGnmMetalBackend")
        if self._loaded and self._config == config:
            return
        try:
            gnm_mod = importlib.import_module("gnm")
        except ImportError as exc:
            raise GnmRuntimeUnavailableError(
                "google/gnm runtime is not installed locally. Install google/gnm with Apple Metal GPU "
                "support (accelerator='gpu') or inject SyntheticGnmBackend for deterministic testing."
            ) from exc

        glr_factory = getattr(gnm_mod, "load_glr", None)
        gmr_factory = getattr(gnm_mod, "load_gmr", None)
        mapper_factory = getattr(gnm_mod, "load_openxr_mapper", None)
        if glr_factory is None or gmr_factory is None or mapper_factory is None:
            raise GnmRuntimeUnavailableError(
                "Installed 'gnm' module does not expose load_glr/load_gmr/load_openxr_mapper entrypoints."
            )

        kwargs: dict[str, Any] = {"accelerator": config.accelerator}
        if config.weights_dir is not None:
            kwargs["weights_dir"] = str(config.weights_dir)

        self._glr = glr_factory(model=config.glr_model, **kwargs)
        self._gmr = gmr_factory(model=config.gmr_model, **kwargs)
        self._openxr_mapper = mapper_factory(**kwargs)
        if config.use_jax_fitter:
            fitter_factory = getattr(gnm_mod, "load_first_order_fitter", None)
            if fitter_factory is None:
                raise GnmRuntimeUnavailableError(
                    "use_jax_fitter=True requested, but gnm.load_first_order_fitter is unavailable."
                )
            self._jax_fitter = fitter_factory(**kwargs)
        else:
            self._jax_fitter = None

        self._config = config
        self._loaded = True

    def infer_frame(self, rgb_frame: np.ndarray, timestamp_sec: float) -> GnmInferenceResult:
        if not self._loaded:
            raise GnmRuntimeUnavailableError("GoogleGnmMetalBackend.load(config) must be called before infer_frame")
        t0 = time.perf_counter()
        landmarks = self._glr.predict(rgb_frame)
        t1 = time.perf_counter()
        mesh_state = self._gmr.predict(rgb_frame, landmarks)
        t2 = time.perf_counter()
        stage_timings = {
            "glr_ms": (t1 - t0) * 1000.0,
            "gmr_ms": (t2 - t1) * 1000.0,
        }
        if self._jax_fitter is not None:
            tf0 = time.perf_counter()
            mesh_state = self._jax_fitter.refine(rgb_frame, mesh_state)
            stage_timings["jax_fitter_ms"] = (time.perf_counter() - tf0) * 1000.0
        tm0 = time.perf_counter()
        mapped = self._openxr_mapper.map(mesh_state)
        stage_timings["mapper_ms"] = (time.perf_counter() - tm0) * 1000.0

        openxr63 = np.clip(np.asarray(mapped["openxr63"], dtype=np.float32), 0.0, 1.0)
        if openxr63.shape != (63,):
            raise ValueError(f"OpenXR mapper returned shape {openxr63.shape}, expected (63,)")
        tongue_raw = mapped.get("tongue", (0.0, 0.0, 0.0, 0.0, 0.0))
        gaze_raw = mapped.get("gaze", (0.0, 0.0, 0.0, 0.0))
        rot_raw = mapped.get("head_rot_xyzw", (0.0, 0.0, 0.0, 1.0))
        pos_raw = mapped.get("head_pos_m", (0.0, 0.0, 0.0))
        confidence = float(mapped.get("confidence", 1.0))

        return GnmInferenceResult(
            openxr63=openxr63,
            tongue=tuple(float(v) for v in tongue_raw[:5]),  # type: ignore[arg-type]
            gaze=tuple(float(v) for v in gaze_raw[:4]),  # type: ignore[arg-type]
            head_rot_xyzw=tuple(float(v) for v in rot_raw[:4]),  # type: ignore[arg-type]
            head_pos_m=tuple(float(v) for v in pos_raw[:3]),  # type: ignore[arg-type]
            confidence=confidence,
            stage_timings_ms=stage_timings,
        )

    def evict(self) -> None:
        self._glr = None
        self._gmr = None
        self._openxr_mapper = None
        self._jax_fitter = None
        self._loaded = False


class SyntheticGnmBackend:
    """Deterministic local backend exercising the full video -> OpenXR-63 -> UnifiedFaceFrame -> ARKit-52 pipeline."""

    name = "synthetic_gnm_metal"

    def __init__(self, *, seed: int = 0) -> None:
        self._seed = seed
        self._loaded = False
        self._config: GnmMetalConfig | None = None

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, config: GnmMetalConfig) -> None:
        validate_local_privacy_zone(config.privacy_zone, context="SyntheticGnmBackend")
        self._config = config
        self._loaded = True

    def infer_frame(self, rgb_frame: np.ndarray, timestamp_sec: float) -> GnmInferenceResult:
        if not self._loaded:
            raise RuntimeError("SyntheticGnmBackend.load(config) must be called before infer_frame")
        frame_arr = np.asarray(rgb_frame, dtype=np.float32)
        if frame_arr.ndim != 3 or frame_arr.shape[2] < 3:
            raise ValueError(f"Expected RGB frame shape (H, W, 3), got {frame_arr.shape}")

        # Normalize pixel intensities to [0, 1] and extract deterministic image modulation.
        scale = 255.0 if float(frame_arr.max(initial=0.0)) > 1.5 else 1.0
        rgb_mean = frame_arr[..., :3].mean(axis=(0, 1)) / scale
        r_sig, g_sig, b_sig = float(rgb_mean[0]), float(rgb_mean[1]), float(rgb_mean[2])

        phase = float(timestamp_sec) * 2.0 * math.pi + self._seed * 0.13
        ox = np.zeros(63, dtype=np.float32)

        # Deterministic expressive facial performance combining speech, smiles, brows, and blinks.
        jaw_drop = max(0.0, min(1.0, 0.15 + 0.35 * (0.5 + 0.5 * math.sin(phase * 1.5)) + 0.15 * r_sig))
        smile = max(0.0, min(1.0, 0.25 + 0.30 * (0.5 + 0.5 * math.sin(phase * 0.7 + 0.4)) + 0.10 * g_sig))
        brow_up = max(0.0, min(1.0, 0.10 + 0.25 * (0.5 + 0.5 * math.cos(phase * 0.5)) + 0.10 * b_sig))
        blink_wave = max(0.0, math.sin(phase * 0.35) ** 16)
        funnel = max(0.0, min(1.0, 0.20 * (0.5 + 0.5 * math.cos(phase * 1.1))))

        ox[OPENXR63_INDEX["JAW_DROP"]] = jaw_drop
        ox[OPENXR63_INDEX["LIP_CORNER_PULLER_L"]] = smile
        ox[OPENXR63_INDEX["LIP_CORNER_PULLER_R"]] = smile
        ox[OPENXR63_INDEX["INNER_BROW_RAISER_L"]] = brow_up
        ox[OPENXR63_INDEX["INNER_BROW_RAISER_R"]] = brow_up
        ox[OPENXR63_INDEX["OUTER_BROW_RAISER_L"]] = brow_up * 0.7
        ox[OPENXR63_INDEX["OUTER_BROW_RAISER_R"]] = brow_up * 0.7
        ox[OPENXR63_INDEX["EYES_CLOSED_L"]] = blink_wave
        ox[OPENXR63_INDEX["EYES_CLOSED_R"]] = blink_wave
        ox[OPENXR63_INDEX["LIP_FUNNELER_LB"]] = funnel
        ox[OPENXR63_INDEX["LIP_FUNNELER_LT"]] = funnel
        ox[OPENXR63_INDEX["LIP_FUNNELER_RB"]] = funnel
        ox[OPENXR63_INDEX["LIP_FUNNELER_RT"]] = funnel
        ox[OPENXR63_INDEX["CHEEK_RAISER_L"]] = smile * 0.4
        ox[OPENXR63_INDEX["CHEEK_RAISER_R"]] = smile * 0.4

        yaw = 0.15 * math.sin(phase * 0.4)
        pitch = 0.08 * math.sin(phase * 0.6)
        roll = 0.04 * math.cos(phase * 0.3)
        quat = tuple(euler_pyr_to_quat_xyzw(pitch, yaw, roll))

        gaze_yaw = max(-1.2, min(1.2, 0.22 * math.sin(phase * 0.5)))
        gaze_pitch = max(-1.2, min(1.2, 0.10 * math.cos(phase * 0.5)))
        tongue_out = max(0.0, min(1.0, 0.12 * max(0.0, math.sin(phase * 0.8))))

        stage_timings = {
            "glr_ms": 7.21,
            "gmr_ms": 86.99,
            "mapper_ms": 0.04,
        }
        if self._config is not None and self._config.use_jax_fitter:
            stage_timings["jax_fitter_ms"] = 41600.0

        return GnmInferenceResult(
            openxr63=ox,
            tongue=(tongue_out, 0.0, 0.0, 0.0, 0.0),
            gaze=(gaze_yaw, gaze_pitch, gaze_yaw, gaze_pitch),
            head_rot_xyzw=(quat[0], quat[1], quat[2], quat[3]),
            head_pos_m=(0.01 * math.sin(phase * 0.2), 0.005 * math.cos(phase * 0.3), 0.0),
            confidence=0.98,
            stage_timings_ms=stage_timings,
        )

    def evict(self) -> None:
        self._loaded = False


def _probe_video_dimensions_ffprobe(video_path: Path) -> tuple[int, int]:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise RuntimeError("ffprobe is required to decode container video files when OpenCV is absent")
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout)
    streams = info.get("streams", [])
    if not streams:
        raise ValueError(f"No video stream found in {video_path}")
    return int(streams[0]["width"]), int(streams[0]["height"])


def _iter_local_video_frames(
    video_path: Path,
    *,
    fps: float,
    max_frames: int | None = None,
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (timestamp_sec, rgb_uint8_hwc) frames from a local video file, image dir, or .npy/.npz stack."""
    if not video_path.exists():
        raise FileNotFoundError(f"Local reference video source not found: {video_path}")

    dt = 1.0 / fps

    if video_path.is_dir():
        image_paths = sorted(
            p for p in video_path.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
        )
        if not image_paths:
            raise ValueError(f"No image frames found in directory {video_path}")
        for idx, img_path in enumerate(image_paths):
            if max_frames is not None and idx >= max_frames:
                break
            with Image.open(img_path) as img:
                rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
            yield idx * dt, rgb
        return

    suffix = video_path.suffix.lower()
    if suffix in _ARRAY_EXTENSIONS:
        if suffix == ".npy":
            stack = np.load(video_path)
        else:
            with np.load(video_path) as npz:
                key = "frames" if "frames" in npz.files else npz.files[0]
                stack = npz[key]
        arr = np.asarray(stack)
        if arr.ndim == 3:
            arr = arr[np.newaxis, ...]
        if arr.ndim != 4 or arr.shape[3] < 3:
            raise ValueError(f"Expected frame stack shape (F, H, W, 3), got {arr.shape}")
        limit = arr.shape[0] if max_frames is None else min(arr.shape[0], max_frames)
        for idx in range(limit):
            yield idx * dt, arr[idx, :, :, :3]
        return

    if suffix in _IMAGE_EXTENSIONS:
        with Image.open(video_path) as img:
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        yield 0.0, rgb
        return

    # Container video file (.mp4, .mov, .mkv, etc.): try OpenCV first, then local ffmpeg pipe.
    try:
        cv2 = importlib.import_module("cv2")
    except ImportError:
        cv2 = None

    if cv2 is not None:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file via OpenCV: {video_path}")
        try:
            idx = 0
            while max_frames is None or idx < max_frames:
                ok, bgr = cap.read()
                if not ok:
                    break
                rgb = bgr[:, :, ::-1].copy()
                yield idx * dt, rgb
                idx += 1
        finally:
            cap.release()
        return

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            f"Cannot decode {video_path.name}: neither cv2 nor ffmpeg is available locally"
        )
    width, height = _probe_video_dimensions_ffprobe(video_path)
    frame_bytes = width * height * 3
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    try:
        idx = 0
        while max_frames is None or idx < max_frames:
            chunk = proc.stdout.read(frame_bytes)
            if len(chunk) < frame_bytes:
                break
            rgb = np.frombuffer(chunk, dtype=np.uint8).reshape((height, width, 3)).copy()
            yield idx * dt, rgb
            idx += 1
    finally:
        proc.stdout.close()
        proc.terminate()
        proc.wait(timeout=5)


@dataclass(frozen=True, slots=True)
class GnmExtractionResult:
    """Output bundle from GnmReferenceVideoExtractor.extract_video."""

    frames: list[UnifiedFaceFrame]
    arkit52: np.ndarray
    openxr63: np.ndarray
    timestamps: np.ndarray
    fps: float
    backend_name: str
    privacy_zone: Literal["local_only"]
    elapsed_sec: float
    npz_path: Path | None = None


class GnmReferenceVideoExtractor:
    """Local Apple Metal GPU google/gnm reference-video extractor with hard local_only privacy guard."""

    def __init__(
        self,
        config: GnmMetalConfig | None = None,
        *,
        backend: GnmBackend | None = None,
    ) -> None:
        resolved_config = config if config is not None else GnmMetalConfig()
        validate_local_privacy_zone(resolved_config.privacy_zone, context="GnmReferenceVideoExtractor")
        self._config = resolved_config
        self._backend: GnmBackend = backend if backend is not None else GoogleGnmMetalBackend()
        self._last_used_monotonic: float | None = None

    @property
    def config(self) -> GnmMetalConfig:
        return self._config

    @property
    def is_loaded(self) -> bool:
        return self._backend.is_loaded

    def evict(self) -> None:
        """Evict Metal GPU model weights to free Lane-2 VRAM."""
        self._backend.evict()
        self._last_used_monotonic = None

    def maybe_evict_if_idle(self, *, now_monotonic: float | None = None) -> bool:
        """Evict loaded weights if idle longer than config.idle_evict_sec (default 300s)."""
        if not self._backend.is_loaded or self._last_used_monotonic is None:
            return False
        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        if now - self._last_used_monotonic >= self._config.idle_evict_sec:
            self.evict()
            return True
        return False

    def extract_video(
        self,
        video_path: str | Path,
        *,
        fps: float = 30.0,
        max_frames: int | None = None,
        export_npz_path: str | Path | None = None,
    ) -> GnmExtractionResult:
        """Extract canonical UnifiedFaceFrame + ARKit-52 tracks from a strictly local reference video."""
        validate_local_privacy_zone(self._config.privacy_zone, context="GnmReferenceVideoExtractor")
        local_path = validate_local_media_source(video_path, context="google/gnm reference video")
        if fps <= 0.0 or not math.isfinite(fps):
            raise ValueError(f"fps must be a positive finite number, got {fps!r}")
        if max_frames is not None and max_frames < 0:
            raise ValueError(f"max_frames must be >= 0, got {max_frames!r}")

        t_start = time.perf_counter()
        if not self._backend.is_loaded:
            self._backend.load(self._config)

        source_tag: Literal["gnm_metal_video", "gnm_jax_fitter"] = (
            "gnm_jax_fitter" if self._config.use_jax_fitter else "gnm_metal_video"
        )
        frames: list[UnifiedFaceFrame] = []

        for timestamp_sec, rgb_frame in _iter_local_video_frames(local_path, fps=fps, max_frames=max_frames):
            inferred = self._backend.infer_frame(rgb_frame, timestamp_sec)
            ox_clipped = np.clip(np.asarray(inferred.openxr63, dtype=np.float64), 0.0, 1.0)
            frame = UnifiedFaceFrame(
                timestamp_sec=max(0.0, float(timestamp_sec)),
                source=source_tag,
                privacy_zone="local_only",
                confidence=max(0.0, min(1.0, float(inferred.confidence))),
                openxr63=[float(v) for v in ox_clipped],
                tongue=UnifiedTongue(
                    out=max(0.0, min(1.0, float(inferred.tongue[0]))),
                    left=max(0.0, min(1.0, float(inferred.tongue[1]))),
                    right=max(0.0, min(1.0, float(inferred.tongue[2]))),
                    up=max(0.0, min(1.0, float(inferred.tongue[3]))),
                    down=max(0.0, min(1.0, float(inferred.tongue[4]))),
                ),
                gaze=BinocularGaze(
                    left_yaw_rad=max(-1.2, min(1.2, float(inferred.gaze[0]))),
                    left_pitch_rad=max(-1.2, min(1.2, float(inferred.gaze[1]))),
                    right_yaw_rad=max(-1.2, min(1.2, float(inferred.gaze[2]))),
                    right_pitch_rad=max(-1.2, min(1.2, float(inferred.gaze[3]))),
                ),
                head=HeadPose(
                    rotation_quat=[float(v) for v in inferred.head_rot_xyzw],
                    translation_m=[float(v) for v in inferred.head_pos_m],
                ),
            )
            frames.append(frame)

        self._last_used_monotonic = time.monotonic()

        if frames:
            openxr63_arr = np.asarray([f.openxr63 for f in frames], dtype=np.float32)
            tongue_out_arr = np.asarray([f.tongue.out for f in frames], dtype=np.float32)
            arkit52_arr = openxr63_batch_to_arkit52(openxr63_arr, tongue_out=tongue_out_arr)
            timestamps_arr = np.asarray([f.timestamp_sec for f in frames], dtype=np.float64)
        else:
            openxr63_arr = np.zeros((0, 63), dtype=np.float32)
            arkit52_arr = np.zeros((0, 52), dtype=np.float32)
            timestamps_arr = np.zeros((0,), dtype=np.float64)

        npz_written: Path | None = None
        if export_npz_path is not None:
            npz_written = export_face_track_npz(frames, export_npz_path)

        return GnmExtractionResult(
            frames=frames,
            arkit52=arkit52_arr,
            openxr63=openxr63_arr,
            timestamps=timestamps_arr,
            fps=float(fps),
            backend_name=self._backend.name,
            privacy_zone="local_only",
            elapsed_sec=time.perf_counter() - t_start,
            npz_path=npz_written,
        )
