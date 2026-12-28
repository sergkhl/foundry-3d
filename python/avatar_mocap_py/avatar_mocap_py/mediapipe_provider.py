"""MediaPipe 1.2.3 FaceLandmarker wrapper and macOS sandbox-exec deny-network runner.

Converts MediaPipe FaceLandmarker blendshapes + facial transformation matrices into canonical
``UnifiedFaceFrame`` records and supports executing MediaPipe workloads inside macOS
``sandbox-exec -p '(version 1)(allow default)(deny network*)'`` to guarantee zero outbound network I/O.
"""

from __future__ import annotations

import argparse
import importlib
import math
import platform
import shutil
import socket
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .unified_face_frame import (
    ARKIT52_INDEX,
    ARKIT52_LOWER_INDEX,
    BiometricPrivacyError,
    HeadPose,
    PrivacyZone,
    StylizedExtras,
    UnifiedFaceFrame,
    arkit52_to_unified_frame,
    rotation_matrix_to_quat_xyzw,
    validate_local_media_source,
    validate_local_privacy_zone,
)

__all__ = [
    "MEDIAPIPE_DENY_NETWORK_PROFILE",
    "MEDIAPIPE_TARGET_VERSION",
    "BiometricPrivacyError",
    "MediaPipeFaceLandmarkerWrapper",
    "MediaPipeRuntimeUnavailableError",
    "SandboxedRunResult",
    "build_sandbox_exec_command",
    "mediapipe_blendshapes_to_unified_frame",
    "run_sandboxed_mediapipe",
]

MEDIAPIPE_TARGET_VERSION = "1.2.3"
MEDIAPIPE_DENY_NETWORK_PROFILE = "(version 1)(allow default)(deny network*)"


class MediaPipeRuntimeUnavailableError(RuntimeError):
    """Raised when the optional mediapipe runtime is not installed."""


@dataclass(frozen=True, slots=True)
class SandboxedRunResult:
    """Result returned by run_sandboxed_mediapipe."""

    returncode: int
    stdout: str
    stderr: str
    command: tuple[str, ...]
    sandbox_profile: str
    network_denied: bool = True


def build_sandbox_exec_command(
    argv: Sequence[str],
    *,
    profile: str = MEDIAPIPE_DENY_NETWORK_PROFILE,
    sandbox_exec_path: str = "/usr/bin/sandbox-exec",
) -> list[str]:
    """Construct the macOS sandbox-exec command line enforcing deny network*."""
    cmd_args = [str(part) for part in argv]
    if not cmd_args:
        raise ValueError("argv for sandbox-exec must be non-empty")
    if "(deny network" not in profile:
        raise BiometricPrivacyError("MediaPipe sandbox profile must explicitly deny network*")
    return [sandbox_exec_path, "-p", profile, *cmd_args]


def _parse_transformation_matrix(
    matrix: Sequence[float] | np.ndarray | None,
    *,
    matrix_order: Literal["row_major", "column_major"] = "row_major",
    translation_scale: float = 0.01,
) -> HeadPose:
    """Extract glTF HeadPose (unit quat [x, y, z, w] + translation meters) from MediaPipe 4x4 matrix."""
    if matrix is None:
        return HeadPose()
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.shape == (4, 4):
        mat = arr
    elif arr.size == 16:
        mat = arr.reshape((4, 4), order="F" if matrix_order == "column_major" else "C")
    else:
        raise ValueError(f"Expected 4x4 or length-16 transformation matrix, got shape {arr.shape}")

    quat = rotation_matrix_to_quat_xyzw(mat[:3, :3])
    tx = float(mat[0, 3]) * translation_scale
    ty = float(mat[1, 3]) * translation_scale
    tz = float(mat[2, 3]) * translation_scale
    if not (math.isfinite(tx) and math.isfinite(ty) and math.isfinite(tz)):
        tx, ty, tz = 0.0, 0.0, 0.0
    return HeadPose(rotation_quat=quat, translation_m=[tx, ty, tz])


def _extract_arkit52_from_blendshapes(blendshapes: Mapping[str, float] | Sequence[Any]) -> np.ndarray:
    """Parse MediaPipe FaceLandmarker blendshapes into canonical 52-channel ARKit float32."""
    arkit = np.zeros(52, dtype=np.float32)

    if isinstance(blendshapes, Mapping):
        items = blendshapes.items()
    else:
        parsed_items: list[tuple[str, Any]] = []
        for entry in blendshapes:
            if isinstance(entry, Mapping):
                name = entry.get("categoryName", entry.get("category_name", entry.get("k")))
                score = entry.get("score", entry.get("v"))
            else:
                name = getattr(entry, "category_name", getattr(entry, "categoryName", None))
                score = getattr(entry, "score", None)
            if isinstance(name, str):
                parsed_items.append((name, score))
        items = parsed_items

    for name, raw_score in items:
        if not isinstance(name, str) or name == "_neutral":
            continue
        idx = ARKIT52_INDEX.get(name)
        if idx is None:
            idx = ARKIT52_LOWER_INDEX.get(name.lower())
        if idx is None:
            continue
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            continue
        val = float(raw_score)
        if not math.isfinite(val):
            continue
        arkit[idx] = max(0.0, min(1.0, val))

    return arkit


def mediapipe_blendshapes_to_unified_frame(
    blendshapes: Mapping[str, float] | Sequence[Any],
    *,
    transformation_matrix: Sequence[float] | np.ndarray | None = None,
    matrix_order: Literal["row_major", "column_major"] = "row_major",
    translation_scale: float = 0.01,
    timestamp_sec: float = 0.0,
    confidence: float = 1.0,
    privacy_zone: PrivacyZone = "local_only",
    extras: StylizedExtras | None = None,
) -> UnifiedFaceFrame:
    """Pure-Python converter from MediaPipe FaceLandmarker blendshapes + 4x4 matrix to UnifiedFaceFrame."""
    arkit = _extract_arkit52_from_blendshapes(blendshapes)
    head = _parse_transformation_matrix(
        transformation_matrix,
        matrix_order=matrix_order,
        translation_scale=translation_scale,
    )
    return arkit52_to_unified_frame(
        arkit,
        timestamp_sec=timestamp_sec,
        source="mediapipe_webcam",
        confidence=confidence,
        privacy_zone=privacy_zone,
        head=head,
        extras=extras,
    )


class MediaPipeFaceLandmarkerWrapper:
    """Thin MediaPipe 1.2.3 FaceLandmarker wrapper emitting canonical UnifiedFaceFrame."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        privacy_zone: str = "local_only",
        num_faces: int = 1,
        translation_scale: float = 0.01,
    ) -> None:
        validate_local_privacy_zone(privacy_zone, context="MediaPipeFaceLandmarkerWrapper")
        self._model_path = (
            validate_local_media_source(model_path, context="MediaPipe model") if model_path is not None else None
        )
        self._num_faces = max(1, int(num_faces))
        self._translation_scale = float(translation_scale)
        self._landmarker: Any = None
        self._mp: Any = None

    def _ensure_landmarker(self) -> None:
        if self._landmarker is not None:
            return
        if self._model_path is None:
            raise ValueError("model_path is required to initialize MediaPipe FaceLandmarker")
        if not self._model_path.exists():
            raise FileNotFoundError(f"MediaPipe FaceLandmarker model not found: {self._model_path}")
        try:
            mp = importlib.import_module("mediapipe")
            mp_tasks = importlib.import_module("mediapipe.tasks")
            mp_vision = importlib.import_module("mediapipe.tasks.python.vision")
        except ImportError as exc:
            raise MediaPipeRuntimeUnavailableError(
                f"mediapipe (>={MEDIAPIPE_TARGET_VERSION}) is not installed in the active environment."
            ) from exc

        base_options = mp_tasks.BaseOptions(model_asset_path=str(self._model_path))
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=self._num_faces,
        )
        self._mp = mp
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    def process_result(
        self,
        result: Any,
        *,
        timestamp_sec: float = 0.0,
        face_index: int = 0,
    ) -> UnifiedFaceFrame | None:
        """Convert a MediaPipe FaceLandmarkerResult object into a canonical UnifiedFaceFrame."""
        all_blendshapes = getattr(result, "face_blendshapes", None)
        if not all_blendshapes or face_index >= len(all_blendshapes):
            return None
        all_matrices = getattr(result, "facial_transformation_matrixes", None)
        matrix = all_matrices[face_index] if all_matrices and face_index < len(all_matrices) else None
        return mediapipe_blendshapes_to_unified_frame(
            all_blendshapes[face_index],
            transformation_matrix=matrix,
            matrix_order="row_major",
            translation_scale=self._translation_scale,
            timestamp_sec=timestamp_sec,
            confidence=1.0,
            privacy_zone="local_only",
        )

    def detect_image(self, rgb_frame: np.ndarray, *, timestamp_sec: float = 0.0) -> UnifiedFaceFrame | None:
        """Run MediaPipe FaceLandmarker on a single RGB uint8 frame."""
        self._ensure_landmarker()
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_frame))
        result = self._landmarker.detect(image)
        return self.process_result(result, timestamp_sec=timestamp_sec)

    def close(self) -> None:
        if self._landmarker is not None and hasattr(self._landmarker, "close"):
            self._landmarker.close()
        self._landmarker = None


def run_sandboxed_mediapipe(
    command: Sequence[str] | None = None,
    *,
    video_path: str | Path | None = None,
    model_path: str | Path | None = None,
    privacy_zone: str = "local_only",
    profile: str = MEDIAPIPE_DENY_NETWORK_PROFILE,
    timeout_sec: float = 60.0,
    cwd: str | Path | None = None,
) -> SandboxedRunResult:
    """Launch a MediaPipe worker inside macOS sandbox-exec with (deny network*)."""
    validate_local_privacy_zone(privacy_zone, context="run_sandboxed_mediapipe")
    if video_path is not None:
        validate_local_media_source(video_path, context="MediaPipe video_path")
    if model_path is not None:
        validate_local_media_source(model_path, context="MediaPipe model_path")

    if platform.system() != "Darwin":
        raise RuntimeError("run_sandboxed_mediapipe requires macOS sandbox-exec (Darwin)")
    sandbox_exec = shutil.which("sandbox-exec") or "/usr/bin/sandbox-exec"
    if not Path(sandbox_exec).exists():
        raise FileNotFoundError(f"macOS sandbox-exec not found at {sandbox_exec}")

    if command is not None:
        inner_argv = [str(part) for part in command]
    else:
        inner_argv = [sys.executable, "-m", "avatar_mocap_py.mediapipe_provider"]
        if video_path is not None:
            inner_argv.extend(["--video", str(video_path)])
        if model_path is not None:
            inner_argv.extend(["--model", str(model_path)])
        if video_path is None and model_path is None:
            inner_argv.append("--self-test-network-deny")

    full_cmd = build_sandbox_exec_command(inner_argv, profile=profile, sandbox_exec_path=sandbox_exec)
    proc = subprocess.run(
        full_cmd,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        cwd=str(cwd) if cwd is not None else None,
        check=False,
    )
    return SandboxedRunResult(
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        command=tuple(full_cmd),
        sandbox_profile=profile,
        network_denied=True,
    )


def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sandboxed MediaPipe FaceLandmarker runner")
    parser.add_argument("--self-test-network-deny", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test_network_deny:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                sock.connect(("1.1.1.1", 53))
            finally:
                sock.close()
        except OSError:
            print("NETWORK_DENIED_OK")
            return 0
        print("NETWORK_UNEXPECTEDLY_ALLOWED", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
