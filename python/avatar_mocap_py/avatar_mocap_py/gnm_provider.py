"""google/gnm local Apple Metal GPU reference-video facial mocap extractor.

Enforces ADR 0002:
- Strictly offline local Apple Metal GPU (``accelerator="gpu"``, ``privacy_zone="local_only"``).
- Hard biometric privacy guard: raises ``BiometricPrivacyError`` if ``privacy_zone != "local_only"``
  or if any remote URL (``http://``, ``https://``, etc.) is supplied.
- Drives the real ``google-gnm`` (3.0.0+) pipeline:
  GLR (``LandmarkModel``, ``edge_xxs`` / ``vit_large``) ->
  GMR (``GMRModel``, ``vit_large`` with ``PinholeIntrinsics``) ->
  ``OpenXRConversion`` (``ExpressionMapper`` + ``EyeLookConverter``) ->
  canonical ``UnifiedFaceFrame`` + ``ARKit-52`` tracks, with optional JAX
  ``FirstOrderFitter`` refinement.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import platform
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from PIL import Image

from .unified_face_frame import (
    GAZE_LIMIT_RAD,
    MAX_EYE_PITCH_RAD,
    MAX_EYE_YAW_RAD,
    OPENXR63_INDEX,
    OPENXR63_NAMES,
    BinocularGaze,
    BiometricPrivacyError,
    HeadPose,
    UnifiedFaceFrame,
    UnifiedTongue,
    euler_pyr_to_quat_xyzw,
    export_face_track_npz,
    openxr63_batch_to_arkit52,
    rotation_matrix_to_quat_xyzw,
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
_GNM_DIST_NAMES: tuple[str, ...] = ("google-gnm", "gnm")
_GNM_GMR_INTRINSICS_SIGNATURE = "inference_with_camera_to_image"
_CV_TO_GLTF_YUP: np.ndarray = np.diag([1.0, -1.0, -1.0]).astype(np.float64)

# Normalized (lowercase, underscore-stripped) lookup tables for OpenXR-63 + 5 directional tongue channels.
_NORMALIZED_OPENXR63_INDEX: dict[str, int] = {
    name.lower().replace("_", ""): idx for idx, name in enumerate(OPENXR63_NAMES)
}
_NORMALIZED_TONGUE_NAMES: tuple[str, ...] = (
    "tongueout",
    "tongueleft",
    "tongueright",
    "tongueup",
    "tonguedown",
)
_NORMALIZED_TONGUE_INDEX: dict[str, int] = {
    name: idx for idx, name in enumerate(_NORMALIZED_TONGUE_NAMES)
}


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
    litert_installed: bool = False
    gnm_prediction_available: bool = False
    gnm_openxr_available: bool = False
    gnm_fitter_available: bool = False


def _has_module(module_name: str) -> bool:
    """Check whether ``module_name`` is present in ``sys.modules`` or importable via spec."""
    if module_name in sys.modules:
        return sys.modules[module_name] is not None
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError, AttributeError):
        return False


def _resolve_gnm_distribution_version(gnm_mod: Any) -> str | None:
    """Resolve installed ``google-gnm`` (or legacy ``gnm``) distribution version."""
    for dist_name in _GNM_DIST_NAMES:
        try:
            version = importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            continue
        if version:
            return str(version)
    mod_version = getattr(gnm_mod, "__version__", None)
    return str(mod_version) if mod_version else None


def _resolve_gnm_accelerator(accelerator: Literal["gpu", "mps", "cpu"]) -> Literal["gpu", "cpu"]:
    """Map config accelerator ('gpu', 'mps', 'cpu') to google-gnm LiteRT Accelerator ('gpu' or 'cpu')."""
    if accelerator in ("gpu", "mps"):
        return "gpu"
    return "cpu"


def probe_gnm_environment() -> GnmEnvironmentProbe:
    """Inspect local Apple Silicon Metal GPU, LiteRT, JAX, PyTorch MPS, and google-gnm availability.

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
        notes.append("torch is not installed (optional; google-gnm 3.x runs GLR/GMR on LiteRT)")

    litert_installed = _has_module("ai_edge_litert")
    if not litert_installed:
        notes.append("ai-edge-litert is not installed (required for real google-gnm GLR/GMR inference)")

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
    gnm_prediction_available = False
    gnm_openxr_available = False
    gnm_fitter_available = False
    try:
        gnm_mod = importlib.import_module("gnm")
        resolved_version = _resolve_gnm_distribution_version(gnm_mod)
        gnm_prediction_available = (
            _has_module("gnm.prediction")
            and _has_module("gnm.prediction.predictors.landmarks")
            and _has_module("gnm.prediction.predictors.gmr")
        )
        gnm_openxr_available = (
            _has_module("gnm.shape.conversion.openxr")
            and _has_module("gnm.shape.conversion.openxr.openxr_conversion")
        )
        gnm_fitter_available = _has_module("gnm.prediction.fitter.first_order_fitter")

        # Guard against an empty PEP 420 namespace directory named "gnm" with no real package.
        if (
            resolved_version is not None
            or gnm_prediction_available
            or gnm_openxr_available
            or getattr(gnm_mod, "__file__", None) is not None
        ):
            gnm_installed = True
            gnm_version = resolved_version or "installed"
            if not gnm_prediction_available:
                notes.append("gnm.prediction predictors (landmarks/gmr) are not available")
            if not gnm_openxr_available:
                notes.append("gnm.shape.conversion.openxr is not available")
        else:
            notes.append(
                "google-gnm package is not installed yet; pass SyntheticGnmBackend for deterministic testing"
            )
    except (ImportError, OSError, RuntimeError, AttributeError):
        notes.append(
            "google-gnm package is not installed yet; pass SyntheticGnmBackend for deterministic testing"
        )

    ffmpeg_available = shutil.which("ffmpeg") is not None
    if not ffmpeg_available:
        notes.append("ffmpeg not found on PATH; video decoding falls back to image dirs / .npy / cv2")

    metal_gpu_detected = is_apple_silicon or torch_mps_available or jax_metal_available
    recommended_accelerator: Literal["gpu", "cpu"] = "gpu" if metal_gpu_detected else "cpu"
    ready_for_inference = (
        gnm_installed
        and gnm_prediction_available
        and gnm_openxr_available
        and (litert_installed or metal_gpu_detected or torch_installed or jax_installed)
    )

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
        litert_installed=litert_installed,
        gnm_prediction_available=gnm_prediction_available,
        gnm_openxr_available=gnm_openxr_available,
        gnm_fitter_available=gnm_fitter_available,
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


def _clamp_scalar(value: float, lo: float, hi: float) -> float:
    if not math.isfinite(value):
        return lo
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def _rotvec_to_matrix(rotvec: np.ndarray) -> np.ndarray:
    """Convert a 3D axis-angle rotation vector (radians) to a 3x3 rotation matrix."""
    vec = np.asarray(rotvec, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(vec)):
        return np.eye(3, dtype=np.float64)
    theta = float(np.linalg.norm(vec))
    eye = np.eye(3, dtype=np.float64)
    if theta < 1e-8:
        vx, vy, vz = float(vec[0]), float(vec[1]), float(vec[2])
        skew = np.array(
            [
                [0.0, -vz, vy],
                [vz, 0.0, -vx],
                [-vy, vx, 0.0],
            ],
            dtype=np.float64,
        )
        return eye + skew + 0.5 * (skew @ skew)
    ux, uy, uz = float(vec[0] / theta), float(vec[1] / theta), float(vec[2] / theta)
    skew = np.array(
        [
            [0.0, -uz, uy],
            [uz, 0.0, -ux],
            [-uy, ux, 0.0],
        ],
        dtype=np.float64,
    )
    return eye + math.sin(theta) * skew + (1.0 - math.cos(theta)) * (skew @ skew)


def _matrix_to_euler_xyz(rot: np.ndarray) -> tuple[float, float, float]:
    """Convert a 3x3 rotation matrix to extrinsic XYZ Euler angles (rx, ry, rz) in radians."""
    sin_y = max(-1.0, min(1.0, -float(rot[2, 0])))
    ry = math.asin(sin_y)
    if abs(math.cos(ry)) > 1e-6:
        rx = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
        rz = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
    else:
        rx = math.atan2(-float(rot[1, 2]), float(rot[1, 1]))
        rz = 0.0
    return (rx, ry, rz)


def _rotvec_to_euler_xyz(rotvec: np.ndarray) -> tuple[float, float, float]:
    """Convert axis-angle vector (radians) to extrinsic XYZ Euler angles matching EyeLookConverter."""
    return _matrix_to_euler_xyz(_rotvec_to_matrix(rotvec))


def _normalize_rgb_uint8(rgb_frame: np.ndarray) -> np.ndarray:
    """Normalize an incoming RGB frame to contiguous uint8 (H, W, 3)."""
    arr = np.asarray(rgb_frame)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected RGB frame shape (H, W, 3), got {arr.shape}")
    rgb = arr[:, :, :3]
    if rgb.dtype == np.uint8:
        return np.ascontiguousarray(rgb)
    rgb_f = rgb.astype(np.float32, copy=False)
    if float(rgb_f.max(initial=0.0)) <= 1.5:
        rgb_f = rgb_f * 255.0
    return np.ascontiguousarray(np.clip(np.round(rgb_f), 0.0, 255.0).astype(np.uint8))


def _is_tflite_checkpoint_dir(candidate: Path) -> bool:
    """Return True when ``candidate`` is a local directory holding metadata.json and one .tflite file."""
    if not candidate.is_dir():
        return False
    if not (candidate / "metadata.json").is_file():
        return False
    return len(list(candidate.glob("*.tflite"))) == 1


def _find_local_checkpoint_dir(weights_dir: Path | None, rel_candidates: Sequence[str]) -> Path | None:
    """Locate a pre-staged local TFLite checkpoint directory inside ``weights_dir``."""
    if weights_dir is None:
        return None
    root = Path(weights_dir)
    if not root.exists():
        return None
    for rel in rel_candidates:
        candidate = root / rel
        if _is_tflite_checkpoint_dir(candidate):
            return candidate
    return None


def _resolve_joint_indices(
    num_joints: int,
    joint_names: Sequence[str] | None = None,
) -> tuple[int | None, int | None, int | None, int | None]:
    """Resolve (root_idx, head_idx, left_eye_idx, right_eye_idx) for GNM HEAD rotations.

    Matches ``gnm.prediction.fitter.visualization.openxr_avatar`` where GNM HEAD joints
    0..3 correspond to ``[root/neck, head, left_eye, right_eye]`` unless named metadata overrides them.
    """
    if joint_names:
        lower = [str(name).lower() for name in joint_names]

        def _find_first(candidates: Sequence[str]) -> int | None:
            for cand in candidates:
                if cand in lower:
                    idx = lower.index(cand)
                    if idx < num_joints:
                        return idx
            return None

        root_idx = _find_first(("root", "neck", "neck_base", "cn_neckbase_jnt"))
        head_idx = _find_first(("head", "cn_head_jnt"))
        left_eye_idx = _find_first(("left_eye", "eye_l", "l_eye", "lf_eye_jnt"))
        right_eye_idx = _find_first(("right_eye", "eye_r", "r_eye", "rt_eye_jnt"))
        if root_idx is not None or head_idx is not None:
            return root_idx, head_idx, left_eye_idx, right_eye_idx

    root_idx = 0 if num_joints >= 1 else None
    head_idx = 1 if num_joints >= 2 else None
    left_eye_idx = 2 if num_joints >= 4 else None
    right_eye_idx = 3 if num_joints >= 4 else None
    return root_idx, head_idx, left_eye_idx, right_eye_idx


def _extract_openxr63_and_tongue(
    raw_openxr: np.ndarray,
    output_expression_names: Sequence[str] | None = None,
) -> tuple[np.ndarray, tuple[float, float, float, float, float]]:
    """Map GNM ``OpenXRConversion.pca_to_openxr`` output into canonical (openxr63, tongue_5).

    Supports:
    - Named channels from ``ExpressionMapper.metadata.output_expression_names`` in any casing or order
      (e.g. ``jaw_drop``, ``JawDrop``, ``JAW_DROP``, ``tongue_out``, ``TongueOut``).
    - Canonical 68-channel ``XR_ANDROID_face_tracking`` order (0..62 face + 63..67 tongue).
    - Canonical 63-channel ``XR_FB_face_tracking2`` order (0..62 face, neutral tongue).
    """
    arr = np.asarray(raw_openxr, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D OpenXR expression vector (or shape (1, D)), got {arr.shape}")

    if output_expression_names is not None and len(output_expression_names) == arr.shape[0]:
        ox63 = np.zeros(63, dtype=np.float32)
        tongue = [0.0, 0.0, 0.0, 0.0, 0.0]
        matched_face = 0
        for src_idx, raw_name in enumerate(output_expression_names):
            norm = str(raw_name).lower().replace("_", "")
            val = _clamp_scalar(float(arr[src_idx]), 0.0, 1.0)
            face_idx = _NORMALIZED_OPENXR63_INDEX.get(norm)
            if face_idx is not None:
                ox63[face_idx] = val
                matched_face += 1
                continue
            tongue_idx = _NORMALIZED_TONGUE_INDEX.get(norm)
            if tongue_idx is not None:
                tongue[tongue_idx] = val
        if matched_face > 0:
            return ox63, (tongue[0], tongue[1], tongue[2], tongue[3], tongue[4])

    if arr.shape[0] < 63:
        raise ValueError(
            f"OpenXR mapper returned {arr.shape[0]} channels, expected at least 63 OpenXR channels"
        )

    ox63 = np.clip(np.nan_to_num(arr[:63], nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)
    if arr.shape[0] >= 68:
        tongue_vals = tuple(
            _clamp_scalar(float(arr[63 + i]), 0.0, 1.0) for i in range(5)
        )
    else:
        tongue_vals = (0.0, 0.0, 0.0, 0.0, 0.0)
    return ox63, (
        tongue_vals[0],
        tongue_vals[1],
        tongue_vals[2],
        tongue_vals[3],
        tongue_vals[4],
    )


def _derive_gaze_from_openxr63(openxr63: np.ndarray) -> tuple[float, float, float, float]:
    """Fallback binocular gaze derivation in radians from OpenXR-63 eye look weights."""
    left_yaw = _clamp_scalar(
        (float(openxr63[OPENXR63_INDEX["EYES_LOOK_LEFT_L"]]) - float(openxr63[OPENXR63_INDEX["EYES_LOOK_RIGHT_L"]]))
        * MAX_EYE_YAW_RAD,
        -GAZE_LIMIT_RAD,
        GAZE_LIMIT_RAD,
    )
    left_pitch = _clamp_scalar(
        (float(openxr63[OPENXR63_INDEX["EYES_LOOK_UP_L"]]) - float(openxr63[OPENXR63_INDEX["EYES_LOOK_DOWN_L"]]))
        * MAX_EYE_PITCH_RAD,
        -GAZE_LIMIT_RAD,
        GAZE_LIMIT_RAD,
    )
    right_yaw = _clamp_scalar(
        (float(openxr63[OPENXR63_INDEX["EYES_LOOK_LEFT_R"]]) - float(openxr63[OPENXR63_INDEX["EYES_LOOK_RIGHT_R"]]))
        * MAX_EYE_YAW_RAD,
        -GAZE_LIMIT_RAD,
        GAZE_LIMIT_RAD,
    )
    right_pitch = _clamp_scalar(
        (float(openxr63[OPENXR63_INDEX["EYES_LOOK_UP_R"]]) - float(openxr63[OPENXR63_INDEX["EYES_LOOK_DOWN_R"]]))
        * MAX_EYE_PITCH_RAD,
        -GAZE_LIMIT_RAD,
        GAZE_LIMIT_RAD,
    )
    return (left_yaw, left_pitch, right_yaw, right_pitch)


class GoogleGnmMetalBackend:
    """Real google-gnm (3.0.0+) local Apple Metal GPU adapter.

    Drives the real ``google-gnm`` pipeline:
    1. ``gnm.prediction.predictors.landmarks.LandmarkModel`` (GLR: ``edge_xxs`` / ``vit_large``)
    2. ``gnm.prediction.predictors.gmr.GMRModel`` (GMR: ``vit_large`` + ``PinholeIntrinsics``)
    3. Optional ``gnm.prediction.fitter.first_order_fitter.FirstOrderFitter`` (JAX refinement)
    4. ``gnm.shape.conversion.openxr.openxr_conversion.OpenXRConversion``
       (``ExpressionMapper`` + ``EyeLookConverter`` -> OpenXR-63 + 5-channel tongue)

    Imports ``gnm`` submodules lazily inside ``load()`` so module import works cleanly even when
    ``google-gnm`` or model checkpoints have not been provisioned in the active environment.
    """

    name = "google_gnm_metal"

    def __init__(self) -> None:
        self._loaded = False
        self._config: GnmMetalConfig | None = None
        self._glr: Any = None
        self._gmr: Any = None
        self._openxr_converter: Any = None
        self._jax_fitter: Any = None
        self._gnm_np: Any = None
        self._gnm_jnp: Any = None
        self._gnm_joint_names: tuple[str, ...] | None = None
        self._pinhole_intrinsics_cls: Any = None
        self._last_glr_roi: Any = None
        self._last_frame_shape: tuple[int, int] | None = None

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, config: GnmMetalConfig) -> None:
        validate_local_privacy_zone(config.privacy_zone, context="GoogleGnmMetalBackend")
        if self._loaded and self._config == config:
            return
        self.evict()

        try:
            gnm_specs_mod = importlib.import_module("gnm.gnm_specs")
            gnm_shape_specs_mod = importlib.import_module("gnm.shape.gnm_shape_specs")
            catalog_mod = importlib.import_module("gnm.prediction.models.catalog")
            landmarks_mod = importlib.import_module("gnm.prediction.predictors.landmarks")
            gmr_mod = importlib.import_module("gnm.prediction.predictors.gmr")
            camera_mod = importlib.import_module("gnm.prediction.predictors.core.camera")
            openxr_mod = importlib.import_module("gnm.shape.conversion.openxr.openxr_conversion")
        except (ImportError, OSError) as exc:
            raise GnmRuntimeUnavailableError(
                "google-gnm (>=3.0.0) runtime is not installed locally. Install google-gnm with "
                "LiteRT Apple Metal GPU support (accelerator='gpu') or inject SyntheticGnmBackend "
                "for deterministic testing."
            ) from exc

        gnm_major_version_cls = getattr(gnm_specs_mod, "GNMMajorVersion", None)
        gnm_shape_variant_cls = getattr(gnm_shape_specs_mod, "GNMShapeVariant", None)
        landmark_preset_cls = getattr(catalog_mod, "LandmarkModelPreset", None)
        gmr_preset_cls = getattr(catalog_mod, "GMRModelPreset", None)
        landmark_model_cls = getattr(landmarks_mod, "LandmarkModel", None)
        gmr_model_cls = getattr(gmr_mod, "GMRModel", None)
        pinhole_intrinsics_cls = getattr(camera_mod, "PinholeIntrinsics", None)
        openxr_conversion_cls = getattr(openxr_mod, "OpenXRConversion", None)

        if any(
            obj is None
            for obj in (
                gnm_major_version_cls,
                gnm_shape_variant_cls,
                landmark_preset_cls,
                gmr_preset_cls,
                landmark_model_cls,
                gmr_model_cls,
                pinhole_intrinsics_cls,
                openxr_conversion_cls,
            )
        ):
            raise GnmRuntimeUnavailableError(
                "Installed google-gnm package is missing required 3.0.0+ APIs "
                "(LandmarkModel, GMRModel, PinholeIntrinsics, OpenXRConversion)."
            )

        version = gnm_major_version_cls.V4
        variant = gnm_shape_variant_cls.HEAD
        gnm_accelerator = _resolve_gnm_accelerator(config.accelerator)
        cache_dir = str(config.weights_dir) if config.weights_dir is not None else None

        try:
            glr_dir = _find_local_checkpoint_dir(
                config.weights_dir,
                (
                    "glr",
                    "landmarks",
                    f"v4_0/landmarks/head/{config.glr_model}",
                    f"prediction/v4_0/landmarks/head/{config.glr_model}",
                ),
            )
            if glr_dir is not None:
                self._glr = landmark_model_cls.from_custom_dir(
                    glr_dir,
                    accelerator=gnm_accelerator,
                )
            else:
                glr_preset = landmark_preset_cls(config.glr_model)
                self._glr = landmark_model_cls.from_remote(
                    version=version,
                    variant=variant,
                    preset=glr_preset,
                    cache_dir=cache_dir,
                    accelerator=gnm_accelerator,
                )

            gmr_dir = _find_local_checkpoint_dir(
                config.weights_dir,
                (
                    "gmr",
                    f"v4_0/gmr/head/{config.gmr_model}",
                    f"prediction/v4_0/gmr/head/{config.gmr_model}",
                ),
            )
            if gmr_dir is not None:
                try:
                    self._gmr = gmr_model_cls.from_custom_dir(
                        gmr_dir,
                        signature=_GNM_GMR_INTRINSICS_SIGNATURE,
                        accelerator=gnm_accelerator,
                    )
                except ValueError:
                    self._gmr = gmr_model_cls.from_custom_dir(
                        gmr_dir,
                        accelerator=gnm_accelerator,
                    )
            else:
                gmr_preset = gmr_preset_cls(config.gmr_model)
                self._gmr = gmr_model_cls.from_remote(
                    version=version,
                    variant=variant,
                    preset=gmr_preset,
                    signature=_GNM_GMR_INTRINSICS_SIGNATURE,
                    cache_dir=cache_dir,
                    accelerator=gnm_accelerator,
                )

            mapper_dir = _find_local_checkpoint_dir(
                config.weights_dir,
                (
                    "openxr_mapper",
                    "openxr",
                    "expression_mapper",
                    "v4_0/tflite/gnm_head_pca_to_openxr",
                ),
            )
            if mapper_dir is not None:
                self._openxr_converter = openxr_conversion_cls(
                    version,
                    model_path=mapper_dir,
                )
            else:
                self._openxr_converter = openxr_conversion_cls.from_remote(
                    version,
                    cache_dir=cache_dir,
                )

            if config.use_jax_fitter:
                self._load_jax_fitter(version=version, variant=variant, cache_dir=cache_dir)
            else:
                self._jax_fitter = None
                self._gnm_np = None
                self._gnm_jnp = None
                self._gnm_joint_names = None
        except GnmRuntimeUnavailableError:
            self.evict()
            raise
        except (ImportError, FileNotFoundError, OSError, RuntimeError) as exc:
            self.evict()
            raise GnmRuntimeUnavailableError(
                f"Failed to initialize google-gnm runtime/checkpoints ({type(exc).__name__}: {exc}). "
                "Verify local checkpoints or inject SyntheticGnmBackend for offline deterministic tests."
            ) from exc

        self._pinhole_intrinsics_cls = pinhole_intrinsics_cls
        self._config = config
        self._loaded = True

    def _load_jax_fitter(
        self,
        *,
        version: Any,
        variant: Any,
        cache_dir: str | None,
    ) -> None:
        """Bind optional JAX FirstOrderFitter for high-accuracy single-frame refinement."""
        try:
            fitter_mod = importlib.import_module("gnm.prediction.fitter.first_order_fitter")
            forward_mod = importlib.import_module("gnm.prediction.fitter.forward")
            face_losses_mod = importlib.import_module("gnm.prediction.fitter.losses.face_losses")
            presets_mod = importlib.import_module("gnm.prediction.fitter.scenarios.presets")
            gnm_numpy_mod = importlib.import_module("gnm.shape.gnm_numpy")
            gnm_jax_mod = importlib.import_module("gnm.shape.gnm_jax")
        except (ImportError, OSError) as exc:
            raise GnmRuntimeUnavailableError(
                "use_jax_fitter=True requested, but JAX/Optax or FirstOrderFitter "
                "(gnm.prediction.fitter.first_order_fitter) is unavailable in the active environment."
            ) from exc

        first_order_fitter_cls = getattr(fitter_mod, "FirstOrderFitter", None)
        if first_order_fitter_cls is None:
            raise GnmRuntimeUnavailableError(
                "use_jax_fitter=True requested, but FirstOrderFitter is unavailable."
            )

        gnm_np_cls = gnm_numpy_mod.GNM
        gnm_np = gnm_np_cls.from_remote(
            version=version,
            variant=variant,
            cache_dir=cache_dir,
        )
        gnm_jnp = gnm_jax_mod.GNM.from_gnm(gnm_np)
        self._gnm_np = gnm_np
        self._gnm_jnp = gnm_jnp
        raw_joint_names = getattr(gnm_np, "joint_names", None)
        self._gnm_joint_names = tuple(str(n) for n in raw_joint_names) if raw_joint_names else None
        self._jax_fitter = first_order_fitter_cls(
            stages=presets_mod.single_image_preset(),
            forward_fn=lambda parameters, collection: forward_mod.landmark_fitting_forward(
                gnm_jnp=gnm_jnp,
                parameters=parameters,
                collection=collection,
            ),
            losses=face_losses_mod.build_face_loss(gnm_np=gnm_np),
            verbose=False,
        )

    def infer_frame(self, rgb_frame: np.ndarray, timestamp_sec: float) -> GnmInferenceResult:
        if not self._loaded:
            raise GnmRuntimeUnavailableError("GoogleGnmMetalBackend.load(config) must be called before infer_frame")

        rgb_uint8 = _normalize_rgb_uint8(rgb_frame)
        height, width = int(rgb_uint8.shape[0]), int(rgb_uint8.shape[1])
        if self._last_frame_shape != (height, width):
            self._last_glr_roi = None
            self._last_frame_shape = (height, width)

        # Stage 1: GLR dense 2D landmark prediction (with temporal ROI carry-over).
        t0 = time.perf_counter()
        refinement_steps = 1 if self._last_glr_roi is not None else 2
        landmarks_pred = self._glr.predict_from_image(
            rgb_uint8,
            roi=self._last_glr_roi,
            refinement_steps=refinement_steps,
        )
        t1 = time.perf_counter()

        image_coords = np.asarray(landmarks_pred.image_coordinates[0], dtype=np.float32)
        confidence = 1.0
        norm_sigmas = getattr(landmarks_pred, "normalized_sigmas", None)
        if norm_sigmas is not None:
            sigmas_arr = np.asarray(norm_sigmas[0], dtype=np.float64)
            finite_sigmas = sigmas_arr[np.isfinite(sigmas_arr) & (sigmas_arr >= 0.0)]
            if finite_sigmas.size > 0:
                mean_sigma = float(np.mean(finite_sigmas))
                confidence = _clamp_scalar(1.0 / (1.0 + mean_sigma), 0.0, 1.0)
            else:
                confidence = 0.0

        glr_crop_to_image = bool(getattr(self._glr, "crop_to_image", True))
        try:
            self._last_glr_roi = self._glr.roi_from_points(
                image_coords,
                image_size=(width, height),
                clip_to_image=glr_crop_to_image,
            )
        except ValueError:
            self._last_glr_roi = None

        gmr_crop_to_image = bool(getattr(self._gmr, "crop_to_image", True))
        try:
            gmr_roi = self._gmr.roi_from_points(
                image_coords,
                image_size=(width, height),
                clip_to_image=gmr_crop_to_image,
            )
        except ValueError:
            gmr_roi = self._gmr.full_image_roi(rgb_uint8)

        # Stage 2: GMR 3D GNM Head parameter regression (identity, expression, rotations, translation).
        gmr_kwargs: dict[str, Any] = {}
        required_args = getattr(self._gmr, "required_arguments", ())
        if "camera_to_image" in required_args:
            intrinsics = self._pinhole_intrinsics_cls.from_image_sizes([(width, height)]).crop([gmr_roi])
            gmr_kwargs["camera_to_image"] = intrinsics

        gmr_pred = self._gmr.predict_from_rois([rgb_uint8], [gmr_roi], **gmr_kwargs)
        t2 = time.perf_counter()

        stage_timings: dict[str, float] = {
            "glr_ms": (t1 - t0) * 1000.0,
            "gmr_ms": (t2 - t1) * 1000.0,
        }

        # Stage 2b (optional): JAX FirstOrderFitter refinement.
        if self._jax_fitter is not None:
            tf0 = time.perf_counter()
            refine_fn = getattr(self._jax_fitter, "refine", None)
            if callable(refine_fn):
                gmr_pred = refine_fn(rgb_uint8, gmr_pred, landmarks_pred)
            stage_timings["jax_fitter_ms"] = (time.perf_counter() - tf0) * 1000.0

        expression = np.asarray(gmr_pred.expression, dtype=np.float32)
        expression_1d = expression[0] if expression.ndim == 2 else expression.reshape(-1)

        rotations_raw = np.asarray(gmr_pred.rotations, dtype=np.float32)
        rotations = rotations_raw[0] if rotations_raw.ndim == 3 else rotations_raw
        if rotations.ndim != 2 or rotations.shape[1] != 3:
            raise ValueError(f"Expected GMR rotations shape (B, J, 3) or (J, 3), got {rotations_raw.shape}")

        translation_raw = np.asarray(gmr_pred.translation, dtype=np.float32)
        translation = translation_raw[0] if translation_raw.ndim == 2 else translation_raw.reshape(3)

        root_idx, head_idx, left_eye_idx, right_eye_idx = _resolve_joint_indices(
            int(rotations.shape[0]),
            self._gnm_joint_names,
        )
        left_eye_rot = rotations[left_eye_idx] if left_eye_idx is not None else None
        right_eye_rot = rotations[right_eye_idx] if right_eye_idx is not None else None

        # Stage 3: PCA expression (+ eye joint rotations) -> OpenXR-63 + 5-channel directional tongue.
        tm0 = time.perf_counter()
        if left_eye_rot is not None and right_eye_rot is not None:
            try:
                raw_openxr = self._openxr_converter.pca_to_openxr(
                    expression_1d,
                    left_eye_rotation=left_eye_rot,
                    right_eye_rotation=right_eye_rot,
                )
            except ValueError:
                # Fallback when custom mapper has no companion metadata.json for EyeLookConverter.
                raw_openxr = self._openxr_converter.pca_to_openxr(expression_1d)
        else:
            raw_openxr = self._openxr_converter.pca_to_openxr(expression_1d)
        stage_timings["mapper_ms"] = (time.perf_counter() - tm0) * 1000.0

        output_names = getattr(self._openxr_converter, "output_expression_names", None)
        openxr63, tongue = _extract_openxr63_and_tongue(raw_openxr, output_names)

        # Head rotation in glTF Y-up coordinates (matches openxr_avatar.py basis_to_yup = diag(1, -1, -1)).
        head_rot_mat = np.eye(3, dtype=np.float64)
        if root_idx is not None:
            head_rot_mat = _rotvec_to_matrix(rotations[root_idx])
        if head_idx is not None:
            head_rot_mat = head_rot_mat @ _rotvec_to_matrix(rotations[head_idx])
        head_rot_yup = _CV_TO_GLTF_YUP @ head_rot_mat @ _CV_TO_GLTF_YUP.T
        quat = rotation_matrix_to_quat_xyzw(head_rot_yup)

        pos_yup = (
            float(translation[0]) if math.isfinite(float(translation[0])) else 0.0,
            -float(translation[1]) if math.isfinite(float(translation[1])) else 0.0,
            -float(translation[2]) if math.isfinite(float(translation[2])) else 0.0,
        )

        # Binocular gaze in radians: yaw (+left / -right), pitch (+up / -down).
        if left_eye_rot is not None and right_eye_rot is not None:
            rx_l, ry_l, _ = _rotvec_to_euler_xyz(left_eye_rot)
            rx_r, ry_r, _ = _rotvec_to_euler_xyz(right_eye_rot)
            gaze = (
                _clamp_scalar(ry_l, -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
                _clamp_scalar(-rx_l, -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
                _clamp_scalar(ry_r, -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
                _clamp_scalar(-rx_r, -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
            )
        else:
            gaze = _derive_gaze_from_openxr63(openxr63)

        return GnmInferenceResult(
            openxr63=openxr63,
            tongue=tongue,
            gaze=gaze,
            head_rot_xyzw=(quat[0], quat[1], quat[2], quat[3]),
            head_pos_m=pos_yup,
            confidence=confidence,
            stage_timings_ms=stage_timings,
        )

    def evict(self) -> None:
        for model in (self._glr, self._gmr):
            backend = getattr(model, "backend", None)
            close_fn = getattr(backend, "close", None)
            if callable(close_fn):
                with contextlib.suppress(RuntimeError, OSError):
                    close_fn()
        self._glr = None
        self._gmr = None
        self._openxr_converter = None
        self._jax_fitter = None
        self._gnm_np = None
        self._gnm_jnp = None
        self._gnm_joint_names = None
        self._pinhole_intrinsics_cls = None
        self._last_glr_roi = None
        self._last_frame_shape = None
        self._config = None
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
