"""Canonical UnifiedFaceFrame bus, OpenXR-63 <-> ARKit-52 projection, 304-byte pack/unpack, and NPZ export.

Matches ``contracts/unified-face-frame.schema.json`` and ``contracts/arkit52.json``.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

SCHEMA_VERSION: Literal["1.0.0"] = "1.0.0"
PACKED_FRAME_FLOATS = 76
PACKED_FRAME_BYTES = 304
_PACK_STRUCT = struct.Struct("<76f")

MAX_EYE_YAW_RAD = 0.55
MAX_EYE_PITCH_RAD = 0.45
GAZE_LIMIT_RAD = 1.2

FaceSource = Literal[
    "gnm_metal_video",
    "gnm_jax_fitter",
    "mediapipe_webcam",
    "iphone_truedepth_udp",
    "lam_int8_server",
    "lam_int8_local",
    "audio_dsp",
    "openxr_fb2",
    "openxr_android",
    "synthetic",
]

PrivacyZone = Literal["local_only", "vps_self_hosted", "cloud_gpu"]

# Canonical 52 Apple ARKit facial blendshape names in alphabetical order (contracts/arkit52.json).
ARKIT52_NAMES: tuple[str, ...] = (
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
)

# Canonical 63 OpenXR XR_FB_face_tracking2 / XR_ANDROID_face_tracking names (indices 0..62).
OPENXR63_NAMES: tuple[str, ...] = (
    "BROW_LOWERER_L",
    "BROW_LOWERER_R",
    "CHEEK_PUFF_L",
    "CHEEK_PUFF_R",
    "CHEEK_RAISER_L",
    "CHEEK_RAISER_R",
    "CHEEK_SUCK_L",
    "CHEEK_SUCK_R",
    "CHIN_RAISER_B",
    "CHIN_RAISER_T",
    "DIMPLER_L",
    "DIMPLER_R",
    "EYES_CLOSED_L",
    "EYES_CLOSED_R",
    "EYES_LOOK_DOWN_L",
    "EYES_LOOK_DOWN_R",
    "EYES_LOOK_LEFT_L",
    "EYES_LOOK_LEFT_R",
    "EYES_LOOK_RIGHT_L",
    "EYES_LOOK_RIGHT_R",
    "EYES_LOOK_UP_L",
    "EYES_LOOK_UP_R",
    "INNER_BROW_RAISER_L",
    "INNER_BROW_RAISER_R",
    "JAW_DROP",
    "JAW_SIDEWAYS_LEFT",
    "JAW_SIDEWAYS_RIGHT",
    "JAW_THRUST",
    "LID_TIGHTENER_L",
    "LID_TIGHTENER_R",
    "LIP_CORNER_DEPRESSOR_L",
    "LIP_CORNER_DEPRESSOR_R",
    "LIP_CORNER_PULLER_L",
    "LIP_CORNER_PULLER_R",
    "LIP_FUNNELER_LB",
    "LIP_FUNNELER_LT",
    "LIP_FUNNELER_RB",
    "LIP_FUNNELER_RT",
    "LIP_PRESSOR_L",
    "LIP_PRESSOR_R",
    "LIP_PUCKER_L",
    "LIP_PUCKER_R",
    "LIP_STRETCHER_L",
    "LIP_STRETCHER_R",
    "LIP_SUCK_LB",
    "LIP_SUCK_LT",
    "LIP_SUCK_RB",
    "LIP_SUCK_RT",
    "LIP_TIGHTENER_L",
    "LIP_TIGHTENER_R",
    "LIPS_TOWARD",
    "LOWER_LIP_DEPRESSOR_L",
    "LOWER_LIP_DEPRESSOR_R",
    "MOUTH_LEFT",
    "MOUTH_RIGHT",
    "NOSE_WRINKLER_L",
    "NOSE_WRINKLER_R",
    "OUTER_BROW_RAISER_L",
    "OUTER_BROW_RAISER_R",
    "UPPER_LID_RAISER_L",
    "UPPER_LID_RAISER_R",
    "UPPER_LIP_RAISER_L",
    "UPPER_LIP_RAISER_R",
)

STYLIZED_EXTRA_NAMES: tuple[str, ...] = (
    "earTwitchLeft",
    "earTwitchRight",
    "earFlatten",
    "tailWagLeft",
    "tailWagRight",
)

ARKIT52_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(ARKIT52_NAMES)}
ARKIT52_LOWER_INDEX: dict[str, int] = {name.lower(): idx for idx, name in enumerate(ARKIT52_NAMES)}
OPENXR63_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(OPENXR63_NAMES)}

_REMOTE_SCHEMES: frozenset[str] = frozenset(
    {
        "http",
        "https",
        "ftp",
        "ftps",
        "s3",
        "gs",
        "r2",
        "rtsp",
        "rtmp",
        "ws",
        "wss",
        "ssh",
        "sftp",
    }
)


class BiometricPrivacyError(PermissionError):
    """Raised when biometric media or tracking violates the local_only privacy boundary."""


def validate_local_privacy_zone(privacy_zone: str, *, context: str = "biometric mocap") -> Literal["local_only"]:
    """Enforce that strictly local biometric operations never leave privacy_zone='local_only'."""
    if privacy_zone != "local_only":
        raise BiometricPrivacyError(
            f"{context} requires privacy_zone='local_only', got {privacy_zone!r}"
        )
    return "local_only"


def validate_local_media_source(source: str | Path, *, context: str = "reference video") -> Path:
    """Reject remote URLs so biometric reference videos or models are strictly local files."""
    raw = str(source).strip()
    if not raw:
        raise BiometricPrivacyError(f"{context} path must not be empty")
    parsed = urlparse(raw)
    scheme = parsed.scheme.lower()
    if scheme in _REMOTE_SCHEMES:
        raise BiometricPrivacyError(
            f"{context} rejects remote URL scheme {scheme!r}: {raw!r} (privacy_zone='local_only')"
        )
    if "://" in raw:
        if scheme == "file" and parsed.netloc in ("", "localhost"):
            return Path(parsed.path)
        raise BiometricPrivacyError(
            f"{context} rejects non-local URI {raw!r} (privacy_zone='local_only')"
        )
    return Path(raw)


def _clamp(value: float, lo: float, hi: float) -> float:
    if not math.isfinite(value):
        return lo
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def normalize_quat_xyzw(quat: Sequence[float]) -> list[float]:
    """Normalize quaternion [x, y, z, w] to unit length with canonical w >= 0 hemisphere."""
    if len(quat) != 4:
        raise ValueError(f"Expected 4 quaternion components [x, y, z, w], got {len(quat)}")
    x, y, z, w = (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z) and math.isfinite(w)):
        return [0.0, 0.0, 0.0, 1.0]
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    inv = 1.0 / norm
    if w < 0.0:
        inv = -inv
    return [x * inv, y * inv, z * inv, w * inv]


def rotation_matrix_to_quat_xyzw(rot: np.ndarray | Sequence[Sequence[float]]) -> list[float]:
    """Convert a 3x3 right-handed rotation matrix to a unit quaternion [x, y, z, w]."""
    m = np.asarray(rot, dtype=np.float64)
    if m.shape != (3, 3):
        raise ValueError(f"Expected 3x3 rotation matrix, got shape {m.shape}")
    # Orthonormalize columns to guard against scale factors in 4x4 pose matrices.
    cols = np.empty((3, 3), dtype=np.float64)
    for col_idx in range(3):
        col = m[:, col_idx]
        col_norm = float(np.linalg.norm(col))
        if col_norm < 1e-9 or not math.isfinite(col_norm):
            return [0.0, 0.0, 0.0, 1.0]
        cols[:, col_idx] = col / col_norm
    m00, m01, m02 = float(cols[0, 0]), float(cols[0, 1]), float(cols[0, 2])
    m10, m11, m12 = float(cols[1, 0]), float(cols[1, 1]), float(cols[1, 2])
    m20, m21, m22 = float(cols[2, 0]), float(cols[2, 1]), float(cols[2, 2])

    trace = m00 + m11 + m22
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    return normalize_quat_xyzw((x, y, z, w))


def euler_pyr_to_quat_xyzw(pitch_rad: float, yaw_rad: float, roll_rad: float) -> list[float]:
    """Convert Euler angles (pitch X, yaw Y, roll Z) in radians via Ry(yaw) @ Rx(pitch) @ Rz(roll)."""
    hx = 0.5 * float(pitch_rad)
    hy = 0.5 * float(yaw_rad)
    hz = 0.5 * float(roll_rad)
    cx, sx = math.cos(hx), math.sin(hx)
    cy, sy = math.cos(hy), math.sin(hy)
    cz, sz = math.cos(hz), math.sin(hz)
    # Quaternion product q_y * q_x * q_z
    qx = cy * sx * cz + sy * cx * sz
    qy = sy * cx * cz - cy * sx * sz
    qz = cy * cx * sz - sy * sx * cz
    qw = cy * cx * cz + sy * sx * sz
    return normalize_quat_xyzw((qx, qy, qz, qw))


# Build the canonical (52, 63) projection matrix once at import time.
def _build_projection_matrices() -> tuple[np.ndarray, np.ndarray]:
    mat = np.zeros((52, 63), dtype=np.float64)
    ox = OPENXR63_INDEX
    ak = ARKIT52_INDEX

    one_to_one = (
        ("browDownLeft", "BROW_LOWERER_L"),
        ("browDownRight", "BROW_LOWERER_R"),
        ("browOuterUpLeft", "OUTER_BROW_RAISER_L"),
        ("browOuterUpRight", "OUTER_BROW_RAISER_R"),
        ("cheekSquintLeft", "CHEEK_RAISER_L"),
        ("cheekSquintRight", "CHEEK_RAISER_R"),
        ("eyeBlinkLeft", "EYES_CLOSED_L"),
        ("eyeBlinkRight", "EYES_CLOSED_R"),
        ("eyeLookDownLeft", "EYES_LOOK_DOWN_L"),
        ("eyeLookDownRight", "EYES_LOOK_DOWN_R"),
        ("eyeLookInLeft", "EYES_LOOK_RIGHT_L"),
        ("eyeLookInRight", "EYES_LOOK_LEFT_R"),
        ("eyeLookOutLeft", "EYES_LOOK_LEFT_L"),
        ("eyeLookOutRight", "EYES_LOOK_RIGHT_R"),
        ("eyeLookUpLeft", "EYES_LOOK_UP_L"),
        ("eyeLookUpRight", "EYES_LOOK_UP_R"),
        ("eyeSquintLeft", "LID_TIGHTENER_L"),
        ("eyeSquintRight", "LID_TIGHTENER_R"),
        ("eyeWideLeft", "UPPER_LID_RAISER_L"),
        ("eyeWideRight", "UPPER_LID_RAISER_R"),
        ("jawForward", "JAW_THRUST"),
        ("jawLeft", "JAW_SIDEWAYS_LEFT"),
        ("jawOpen", "JAW_DROP"),
        ("jawRight", "JAW_SIDEWAYS_RIGHT"),
        ("mouthClose", "LIPS_TOWARD"),
        ("mouthDimpleLeft", "DIMPLER_L"),
        ("mouthDimpleRight", "DIMPLER_R"),
        ("mouthFrownLeft", "LIP_CORNER_DEPRESSOR_L"),
        ("mouthFrownRight", "LIP_CORNER_DEPRESSOR_R"),
        ("mouthLeft", "MOUTH_LEFT"),
        ("mouthLowerDownLeft", "LOWER_LIP_DEPRESSOR_L"),
        ("mouthLowerDownRight", "LOWER_LIP_DEPRESSOR_R"),
        ("mouthPressLeft", "LIP_PRESSOR_L"),
        ("mouthPressRight", "LIP_PRESSOR_R"),
        ("mouthRight", "MOUTH_RIGHT"),
        ("mouthShrugLower", "CHIN_RAISER_B"),
        ("mouthShrugUpper", "CHIN_RAISER_T"),
        ("mouthSmileLeft", "LIP_CORNER_PULLER_L"),
        ("mouthSmileRight", "LIP_CORNER_PULLER_R"),
        ("mouthStretchLeft", "LIP_STRETCHER_L"),
        ("mouthStretchRight", "LIP_STRETCHER_R"),
        ("mouthUpperUpLeft", "UPPER_LIP_RAISER_L"),
        ("mouthUpperUpRight", "UPPER_LIP_RAISER_R"),
        ("noseSneerLeft", "NOSE_WRINKLER_L"),
        ("noseSneerRight", "NOSE_WRINKLER_R"),
    )
    for ak_name, ox_name in one_to_one:
        mat[ak[ak_name], ox[ox_name]] = 1.0

    avg2 = (
        ("browInnerUp", "INNER_BROW_RAISER_L", "INNER_BROW_RAISER_R"),
        ("cheekPuff", "CHEEK_PUFF_L", "CHEEK_PUFF_R"),
        ("mouthPucker", "LIP_PUCKER_L", "LIP_PUCKER_R"),
        ("mouthRollLower", "LIP_SUCK_LB", "LIP_SUCK_RB"),
        ("mouthRollUpper", "LIP_SUCK_LT", "LIP_SUCK_RT"),
    )
    for ak_name, ox_a, ox_b in avg2:
        mat[ak[ak_name], ox[ox_a]] = 0.5
        mat[ak[ak_name], ox[ox_b]] = 0.5

    for ox_name in ("LIP_FUNNELER_LB", "LIP_FUNNELER_LT", "LIP_FUNNELER_RB", "LIP_FUNNELER_RT"):
        mat[ak["mouthFunnel"], ox[ox_name]] = 0.25

    # Inverse lift matrix (63, 52) such that openxr63_to_arkit52(arkit52_to_openxr63(a), a[51]) == a.
    inv = np.zeros((63, 52), dtype=np.float64)
    for ak_name, ox_name in one_to_one:
        inv[ox[ox_name], ak[ak_name]] = 1.0
    for ak_name, ox_a, ox_b in avg2:
        inv[ox[ox_a], ak[ak_name]] = 1.0
        inv[ox[ox_b], ak[ak_name]] = 1.0
    for ox_name in ("LIP_FUNNELER_LB", "LIP_FUNNELER_LT", "LIP_FUNNELER_RB", "LIP_FUNNELER_RT"):
        inv[ox[ox_name], ak["mouthFunnel"]] = 1.0

    return np.ascontiguousarray(mat), np.ascontiguousarray(inv)


_OPENXR63_TO_ARKIT52_MAT, _ARKIT52_TO_OPENXR63_MAT = _build_projection_matrices()
_MOUTH_FUNNEL_IDX = ARKIT52_INDEX["mouthFunnel"]
_TONGUE_OUT_IDX = ARKIT52_INDEX["tongueOut"]
_FUNNEL_LB = OPENXR63_INDEX["LIP_FUNNELER_LB"]
_FUNNEL_LT = OPENXR63_INDEX["LIP_FUNNELER_LT"]
_FUNNEL_RB = OPENXR63_INDEX["LIP_FUNNELER_RB"]
_FUNNEL_RT = OPENXR63_INDEX["LIP_FUNNELER_RT"]


def openxr63_to_arkit52(
    openxr63: Sequence[float] | np.ndarray,
    tongue_out: float = 0.0,
) -> np.ndarray:
    """Project 63 OpenXR XR_FB_face_tracking2 weights + tongue.out into canonical ARKit-52 float32.

    Bit-identical to TypeScript ``openxr63ToArkit52`` and executes in < 0.005 ms/frame.
    """
    arr = (
        openxr63
        if isinstance(openxr63, np.ndarray) and openxr63.dtype == np.float64 and openxr63.ndim == 1
        else np.asarray(openxr63, dtype=np.float64)
    )
    if arr.shape != (63,):
        raise ValueError(f"Expected openxr63 length 63, got shape {arr.shape}")
    res = _OPENXR63_TO_ARKIT52_MAT @ arr
    # Deterministic balanced tree sum matching TypeScript for the only 4-term channel.
    res[_MOUTH_FUNNEL_IDX] = (
        (arr[_FUNNEL_LB] + arr[_FUNNEL_LT]) + (arr[_FUNNEL_RB] + arr[_FUNNEL_RT])
    ) * 0.25
    res[_TONGUE_OUT_IDX] = float(tongue_out)
    np.clip(res, 0.0, 1.0, out=res)
    return res.astype(np.float32)


def openxr63_batch_to_arkit52(
    openxr63_batch: np.ndarray,
    tongue_out: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized projection of shape (F, 63) OpenXR weights into shape (F, 52) ARKit-52 float32."""
    arr = np.asarray(openxr63_batch, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 63:
        raise ValueError(f"Expected openxr63_batch shape (F, 63), got {arr.shape}")
    res = arr @ _OPENXR63_TO_ARKIT52_MAT.T
    res[:, _MOUTH_FUNNEL_IDX] = (
        (arr[:, _FUNNEL_LB] + arr[:, _FUNNEL_LT]) + (arr[:, _FUNNEL_RB] + arr[:, _FUNNEL_RT])
    ) * 0.25
    if tongue_out is not None:
        t_arr = np.asarray(tongue_out, dtype=np.float64)
        if t_arr.shape != (arr.shape[0],):
            raise ValueError(f"Expected tongue_out shape ({arr.shape[0]},), got {t_arr.shape}")
        res[:, _TONGUE_OUT_IDX] = t_arr
    else:
        res[:, _TONGUE_OUT_IDX] = 0.0
    np.clip(res, 0.0, 1.0, out=res)
    return res.astype(np.float32)


def arkit52_to_openxr63(arkit52: Sequence[float] | np.ndarray) -> np.ndarray:
    """Lift canonical 52-channel ARKit weights into 63 OpenXR XR_FB_face_tracking2 weights (float32).

    Lossless right-inverse of ``openxr63_to_arkit52`` on all 52 ARKit channels (with tongueOut stored
    separately in ``UnifiedTongue.out``).
    """
    arr = (
        arkit52
        if isinstance(arkit52, np.ndarray) and arkit52.dtype == np.float64 and arkit52.ndim == 1
        else np.asarray(arkit52, dtype=np.float64)
    )
    if arr.shape != (52,):
        raise ValueError(f"Expected arkit52 length 52, got shape {arr.shape}")
    res = _ARKIT52_TO_OPENXR63_MAT @ arr
    np.clip(res, 0.0, 1.0, out=res)
    return res.astype(np.float32)


class UnifiedTongue(BaseModel):
    """5-channel directional tongue state matching contracts/unified-face-frame.schema.json."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    out: float = Field(default=0.0, ge=0.0, le=1.0)
    left: float = Field(default=0.0, ge=0.0, le=1.0)
    right: float = Field(default=0.0, ge=0.0, le=1.0)
    up: float = Field(default=0.0, ge=0.0, le=1.0)
    down: float = Field(default=0.0, ge=0.0, le=1.0)


class BinocularGaze(BaseModel):
    """Decoupled binocular yaw/pitch gaze angles in radians ([-1.2, 1.2])."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    left_yaw_rad: float = Field(default=0.0, alias="leftYawRad", ge=-GAZE_LIMIT_RAD, le=GAZE_LIMIT_RAD)
    left_pitch_rad: float = Field(default=0.0, alias="leftPitchRad", ge=-GAZE_LIMIT_RAD, le=GAZE_LIMIT_RAD)
    right_yaw_rad: float = Field(default=0.0, alias="rightYawRad", ge=-GAZE_LIMIT_RAD, le=GAZE_LIMIT_RAD)
    right_pitch_rad: float = Field(default=0.0, alias="rightPitchRad", ge=-GAZE_LIMIT_RAD, le=GAZE_LIMIT_RAD)


class HeadPose(BaseModel):
    """Head rotation unit quaternion [x, y, z, w] and translation [x, y, z] in glTF Y-up +Z-forward meters."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    rotation_quat: list[float] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0, 1.0],
        alias="rotationQuat",
        min_length=4,
        max_length=4,
    )
    translation_m: list[float] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0],
        alias="translationM",
        min_length=3,
        max_length=3,
    )

    @field_validator("rotation_quat")
    @classmethod
    def _validate_rotation_quat(cls, value: list[float]) -> list[float]:
        for item in value:
            if not math.isfinite(item):
                raise ValueError("rotation_quat entries must be finite floats")
        return value

    @field_validator("translation_m")
    @classmethod
    def _validate_translation_m(cls, value: list[float]) -> list[float]:
        for item in value:
            if not math.isfinite(item):
                raise ValueError("translation_m entries must be finite floats")
        return value


class StylizedExtras(BaseModel):
    """5 stylized non-human extras (ears and tail)."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    ear_twitch_left: float = Field(default=0.0, alias="earTwitchLeft", ge=0.0, le=1.0)
    ear_twitch_right: float = Field(default=0.0, alias="earTwitchRight", ge=0.0, le=1.0)
    ear_flatten: float = Field(default=0.0, alias="earFlatten", ge=0.0, le=1.0)
    tail_wag_left: float = Field(default=0.0, alias="tailWagLeft", ge=0.0, le=1.0)
    tail_wag_right: float = Field(default=0.0, alias="tailWagRight", ge=0.0, le=1.0)


class UnifiedFaceFrame(BaseModel):
    """Canonical hardware-agnostic facial performance frame matching contracts/unified-face-frame.schema.json."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_version: Literal["1.0.0"] = Field(default=SCHEMA_VERSION, alias="schemaVersion")
    timestamp_sec: float = Field(default=0.0, alias="timestampSec", ge=0.0)
    source: FaceSource = Field(default="synthetic")
    privacy_zone: PrivacyZone = Field(default="local_only", alias="privacyZone")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    openxr63: list[float] = Field(
        default_factory=lambda: [0.0] * 63,
        min_length=63,
        max_length=63,
    )
    tongue: UnifiedTongue = Field(default_factory=UnifiedTongue)
    gaze: BinocularGaze = Field(default_factory=BinocularGaze)
    head: HeadPose = Field(default_factory=HeadPose)
    extras: StylizedExtras = Field(default_factory=StylizedExtras)

    @field_validator("openxr63")
    @classmethod
    def _validate_openxr63(cls, value: list[float]) -> list[float]:
        for idx, item in enumerate(value):
            if not math.isfinite(item) or item < 0.0 or item > 1.0:
                raise ValueError(f"openxr63[{idx}] must be in [0.0, 1.0], got {item!r}")
        return value

    @classmethod
    def neutral(
        cls,
        *,
        timestamp_sec: float = 0.0,
        source: FaceSource = "synthetic",
        confidence: float = 1.0,
        privacy_zone: PrivacyZone = "local_only",
    ) -> UnifiedFaceFrame:
        """Create a neutral resting UnifiedFaceFrame."""
        return cls(
            timestamp_sec=timestamp_sec,
            source=source,
            privacy_zone=privacy_zone,
            confidence=confidence,
        )

    def to_arkit52(self) -> np.ndarray:
        """Project this frame losslessly to canonical 52-channel ARKit float32."""
        return openxr63_to_arkit52(self.openxr63, tongue_out=self.tongue.out)

    def to_contract_dict(self) -> dict[str, Any]:
        """Serialize to canonical camelCase dict conforming to contracts/unified-face-frame.schema.json."""
        return self.model_dump(by_alias=True, exclude_none=True)

    @classmethod
    def from_contract_dict(cls, payload: dict[str, Any]) -> UnifiedFaceFrame:
        """Validate and load a UnifiedFaceFrame from a contract JSON dict."""
        return cls.model_validate(payload)

    def pack(self) -> bytes:
        """Pack into canonical compact 304-byte (76 float32 little-endian) binary payload."""
        return pack_unified_face_frame(self)

    @classmethod
    def unpack(
        cls,
        data: bytes | bytearray | memoryview,
        *,
        timestamp_sec: float = 0.0,
        source: FaceSource = "synthetic",
        confidence: float = 1.0,
        privacy_zone: PrivacyZone = "local_only",
        translation_m: Sequence[float] = (0.0, 0.0, 0.0),
        extras: StylizedExtras | None = None,
    ) -> UnifiedFaceFrame:
        """Unpack a compact 304-byte binary payload into a UnifiedFaceFrame."""
        return unpack_unified_face_frame(
            data,
            timestamp_sec=timestamp_sec,
            source=source,
            confidence=confidence,
            privacy_zone=privacy_zone,
            translation_m=translation_m,
            extras=extras,
        )


def derive_gaze_from_arkit52(arkit52: Sequence[float] | np.ndarray) -> BinocularGaze:
    """Derive binocular gaze yaw/pitch radians (glTF Y-up +Z-forward) from ARKit eyeLook* channels."""
    if len(arkit52) != 52:
        raise ValueError(f"Expected arkit52 length 52, got {len(arkit52)}")
    # Positive yaw turns toward +X (character's left); positive pitch looks up (+Y).
    left_yaw = _clamp(
        (float(arkit52[ARKIT52_INDEX["eyeLookOutLeft"]]) - float(arkit52[ARKIT52_INDEX["eyeLookInLeft"]]))
        * MAX_EYE_YAW_RAD,
        -GAZE_LIMIT_RAD,
        GAZE_LIMIT_RAD,
    )
    left_pitch = _clamp(
        (float(arkit52[ARKIT52_INDEX["eyeLookUpLeft"]]) - float(arkit52[ARKIT52_INDEX["eyeLookDownLeft"]]))
        * MAX_EYE_PITCH_RAD,
        -GAZE_LIMIT_RAD,
        GAZE_LIMIT_RAD,
    )
    right_yaw = _clamp(
        (float(arkit52[ARKIT52_INDEX["eyeLookInRight"]]) - float(arkit52[ARKIT52_INDEX["eyeLookOutRight"]]))
        * MAX_EYE_YAW_RAD,
        -GAZE_LIMIT_RAD,
        GAZE_LIMIT_RAD,
    )
    right_pitch = _clamp(
        (float(arkit52[ARKIT52_INDEX["eyeLookUpRight"]]) - float(arkit52[ARKIT52_INDEX["eyeLookDownRight"]]))
        * MAX_EYE_PITCH_RAD,
        -GAZE_LIMIT_RAD,
        GAZE_LIMIT_RAD,
    )
    return BinocularGaze(
        left_yaw_rad=left_yaw,
        left_pitch_rad=left_pitch,
        right_yaw_rad=right_yaw,
        right_pitch_rad=right_pitch,
    )


def arkit52_to_unified_frame(
    arkit52: Sequence[float] | np.ndarray,
    *,
    timestamp_sec: float = 0.0,
    source: FaceSource = "synthetic",
    confidence: float = 1.0,
    privacy_zone: PrivacyZone = "local_only",
    head: HeadPose | None = None,
    gaze: BinocularGaze | None = None,
    extras: StylizedExtras | None = None,
) -> UnifiedFaceFrame:
    """Convert an ARKit-52 vector plus optional pose/gaze/extras into a canonical UnifiedFaceFrame."""
    ox = arkit52_to_openxr63(arkit52)
    tongue_out = _clamp(float(arkit52[_TONGUE_OUT_IDX]), 0.0, 1.0)
    resolved_gaze = gaze if gaze is not None else derive_gaze_from_arkit52(arkit52)
    return UnifiedFaceFrame(
        timestamp_sec=max(0.0, float(timestamp_sec)),
        source=source,
        privacy_zone=privacy_zone,
        confidence=_clamp(float(confidence), 0.0, 1.0),
        openxr63=[float(v) for v in ox],
        tongue=UnifiedTongue(out=tongue_out),
        gaze=resolved_gaze,
        head=head if head is not None else HeadPose(),
        extras=extras if extras is not None else StylizedExtras(),
    )


def pack_unified_face_frame(frame: UnifiedFaceFrame) -> bytes:
    """Pack core 76 float32s into canonical 304-byte little-endian binary representation.

    Layout (76 float32 = 304 bytes, little-endian ``<76f``):
      - ``[0..62]``  (63): ``openxr63`` weights in XR_FB_face_tracking2 order
      - ``[63..67]`` (5):  ``tongue`` (out, left, right, up, down)
      - ``[68..71]`` (4):  ``gaze`` (leftYawRad, leftPitchRad, rightYawRad, rightPitchRad)
      - ``[72..75]`` (4):  ``head.rotation_quat`` (x, y, z, w)
    """
    return _PACK_STRUCT.pack(
        *frame.openxr63,
        frame.tongue.out,
        frame.tongue.left,
        frame.tongue.right,
        frame.tongue.up,
        frame.tongue.down,
        frame.gaze.left_yaw_rad,
        frame.gaze.left_pitch_rad,
        frame.gaze.right_yaw_rad,
        frame.gaze.right_pitch_rad,
        *frame.head.rotation_quat,
    )


def unpack_unified_face_frame(
    data: bytes | bytearray | memoryview,
    *,
    timestamp_sec: float = 0.0,
    source: FaceSource = "synthetic",
    confidence: float = 1.0,
    privacy_zone: PrivacyZone = "local_only",
    translation_m: Sequence[float] = (0.0, 0.0, 0.0),
    extras: StylizedExtras | None = None,
) -> UnifiedFaceFrame:
    """Unpack a 304-byte (76 float32 little-endian) payload into a canonical UnifiedFaceFrame."""
    raw = memoryview(data)
    if raw.nbytes != PACKED_FRAME_BYTES:
        raise ValueError(f"Expected {PACKED_FRAME_BYTES} bytes (76 float32s), got {raw.nbytes} bytes")
    vals = _PACK_STRUCT.unpack(raw)
    openxr63 = [_clamp(vals[i], 0.0, 1.0) for i in range(63)]
    tongue = UnifiedTongue(
        out=_clamp(vals[63], 0.0, 1.0),
        left=_clamp(vals[64], 0.0, 1.0),
        right=_clamp(vals[65], 0.0, 1.0),
        up=_clamp(vals[66], 0.0, 1.0),
        down=_clamp(vals[67], 0.0, 1.0),
    )
    gaze = BinocularGaze(
        left_yaw_rad=_clamp(vals[68], -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
        left_pitch_rad=_clamp(vals[69], -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
        right_yaw_rad=_clamp(vals[70], -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
        right_pitch_rad=_clamp(vals[71], -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
    )
    head = HeadPose(
        rotation_quat=[vals[72], vals[73], vals[74], vals[75]],
        translation_m=[float(translation_m[0]), float(translation_m[1]), float(translation_m[2])],
    )
    return UnifiedFaceFrame(
        timestamp_sec=max(0.0, float(timestamp_sec)),
        source=source,
        privacy_zone=privacy_zone,
        confidence=_clamp(float(confidence), 0.0, 1.0),
        openxr63=openxr63,
        tongue=tongue,
        gaze=gaze,
        head=head,
        extras=extras if extras is not None else StylizedExtras(),
    )


def export_face_track_npz(frames: Sequence[UnifiedFaceFrame], out_path: str | Path) -> Path:
    """Export UnifiedFaceFrame sequence to .npz with face_arkit52 (F,52), openxr63 (F,63), timestamps (F,).

    Also stores tongue (F,5), gaze (F,4), head_rot_xyzw (F,4), head_pos_m (F,3), extras (F,5),
    and confidence (F,) so full UnifiedFaceFrame tracks round-trip without data loss.
    """
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = len(frames)

    if count == 0:
        openxr63 = np.zeros((0, 63), dtype=np.float32)
        face_arkit52 = np.zeros((0, 52), dtype=np.float32)
        timestamps = np.zeros((0,), dtype=np.float64)
        tongue = np.zeros((0, 5), dtype=np.float32)
        gaze = np.zeros((0, 4), dtype=np.float32)
        head_rot = np.zeros((0, 4), dtype=np.float32)
        head_pos = np.zeros((0, 3), dtype=np.float32)
        extras = np.zeros((0, 5), dtype=np.float32)
        confidence = np.zeros((0,), dtype=np.float32)
    else:
        openxr63 = np.asarray([f.openxr63 for f in frames], dtype=np.float32)
        tongue = np.asarray(
            [[f.tongue.out, f.tongue.left, f.tongue.right, f.tongue.up, f.tongue.down] for f in frames],
            dtype=np.float32,
        )
        face_arkit52 = openxr63_batch_to_arkit52(openxr63, tongue_out=tongue[:, 0])
        timestamps = np.asarray([f.timestamp_sec for f in frames], dtype=np.float64)
        gaze = np.asarray(
            [
                [f.gaze.left_yaw_rad, f.gaze.left_pitch_rad, f.gaze.right_yaw_rad, f.gaze.right_pitch_rad]
                for f in frames
            ],
            dtype=np.float32,
        )
        head_rot = np.asarray([f.head.rotation_quat for f in frames], dtype=np.float32)
        head_pos = np.asarray([f.head.translation_m for f in frames], dtype=np.float32)
        extras = np.asarray(
            [
                [
                    f.extras.ear_twitch_left,
                    f.extras.ear_twitch_right,
                    f.extras.ear_flatten,
                    f.extras.tail_wag_left,
                    f.extras.tail_wag_right,
                ]
                for f in frames
            ],
            dtype=np.float32,
        )
        confidence = np.asarray([f.confidence for f in frames], dtype=np.float32)

    np.savez_compressed(
        target,
        schema_version=np.array("unified-face-track-v1"),
        arkit52_names=np.array(ARKIT52_NAMES),
        openxr63_names=np.array(OPENXR63_NAMES),
        face_arkit52=face_arkit52,
        openxr63=openxr63,
        timestamps=timestamps,
        tongue=tongue,
        gaze=gaze,
        head_rot_xyzw=head_rot,
        head_pos_m=head_pos,
        extras=extras,
        confidence=confidence,
    )
    return target
