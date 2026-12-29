"""Unit tests for the real google-gnm 3.0.0 API adapter in gnm_provider.py."""

from __future__ import annotations

import enum
import importlib.metadata
import json
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import jsonschema
import numpy as np
import pytest
from avatar_mocap_py import (
    ARKIT52_INDEX,
    OPENXR63_INDEX,
    OPENXR63_NAMES,
    BiometricPrivacyError,
    GnmMetalConfig,
    GnmReferenceVideoExtractor,
    GnmRuntimeUnavailableError,
    GoogleGnmMetalBackend,
    probe_gnm_environment,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
UNIFIED_SCHEMA_PATH = REPO_ROOT / "contracts" / "unified-face-frame.schema.json"


class _StubGNMMajorVersion(enum.StrEnum):
    V3 = "3"
    V4 = "4"


class _StubGNMShapeVariant(enum.StrEnum):
    BODY = "body"
    HEAD = "head"
    OPENXR_HEAD = "openxr_head"


class _StubLandmarkModelPreset(enum.StrEnum):
    VIT_LARGE = "vit_large"
    EDGE_XXS = "edge_xxs"


class _StubGMRModelPreset(enum.StrEnum):
    VIT_LARGE = "vit_large"


class _StubPinholeIntrinsics:
    def __init__(self, camera_to_image: np.ndarray) -> None:
        self.camera_to_image = camera_to_image
        self.cropped_rois: list[Any] | None = None

    @classmethod
    def from_image_sizes(cls, image_sizes: list[tuple[int, int]]) -> _StubPinholeIntrinsics:
        mats = np.broadcast_to(np.eye(3, dtype=np.float32), (len(image_sizes), 3, 3)).copy()
        return cls(mats)

    def crop(self, rois: list[Any]) -> _StubPinholeIntrinsics:
        out = _StubPinholeIntrinsics(self.camera_to_image.copy())
        out.cropped_rois = list(rois)
        return out


class _StubBackendHandle:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


def _install_stub_gnm_v3(
    monkeypatch: pytest.MonkeyPatch,
    *,
    openxr_output_names: tuple[str, ...] | None = None,
    openxr_dim: int = 68,
    fail_eye_look_without_metadata: bool = False,
    gmr_reject_intrinsics_sig_on_custom_dir: bool = False,
    include_fitter: bool = True,
    fail_from_remote_exc: Exception | None = None,
) -> dict[str, Any]:
    """Install structured sys.modules stubs mirroring real google-gnm 3.0.0 signatures."""
    calls: dict[str, Any] = {
        "glr_from_remote": [],
        "glr_from_custom_dir": [],
        "gmr_from_remote": [],
        "gmr_from_custom_dir": [],
        "openxr_from_remote": [],
        "openxr_init": [],
        "glr_predict_from_image": [],
        "gmr_predict_from_rois": [],
        "pca_to_openxr": [],
        "fitter_init": [],
        "fitter_refine": [],
        "backends": [],
    }

    class _StubLandmarkModel:
        crop_to_image = True

        def __init__(self, source_tag: str) -> None:
            self.source_tag = source_tag
            self.backend = _StubBackendHandle()
            calls["backends"].append(("glr", self.backend))

        @classmethod
        def from_remote(
            cls,
            version: Any,
            variant: Any,
            preset: Any = _StubLandmarkModelPreset.VIT_LARGE,
            *,
            cache_dir: Any = None,
            accelerator: Any = None,
            **kwargs: Any,
        ) -> _StubLandmarkModel:
            calls["glr_from_remote"].append(
                {
                    "version": version,
                    "variant": variant,
                    "preset": preset,
                    "cache_dir": cache_dir,
                    "accelerator": accelerator,
                }
            )
            if fail_from_remote_exc is not None:
                raise fail_from_remote_exc
            return cls("remote")

        @classmethod
        def from_custom_dir(
            cls,
            checkpoint_dir: Any,
            *,
            accelerator: Any = None,
            **kwargs: Any,
        ) -> _StubLandmarkModel:
            calls["glr_from_custom_dir"].append(
                {"checkpoint_dir": Path(checkpoint_dir), "accelerator": accelerator}
            )
            return cls("custom_dir")

        def predict_from_image(
            self,
            image: np.ndarray,
            *,
            roi: Any = None,
            refinement_steps: int | None = None,
        ) -> Any:
            assert image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3
            calls["glr_predict_from_image"].append(
                {"shape": image.shape, "roi": roi, "refinement_steps": refinement_steps}
            )
            coords = np.array(
                [[[10.0, 12.0], [22.0, 12.0], [16.0, 20.0], [16.0, 26.0]]],
                dtype=np.float32,
            )
            sigmas = np.full((1, 4, 1), 0.25, dtype=np.float32)  # confidence = 1 / 1.25 = 0.8
            return SimpleNamespace(image_coordinates=coords, normalized_sigmas=sigmas)

        def roi_from_points(
            self,
            points: np.ndarray,
            *,
            image_size: tuple[int, int] | None = None,
            clip_to_image: bool | None = None,
        ) -> dict[str, Any]:
            return {"kind": "glr_roi", "n": int(points.shape[0]), "image_size": image_size}

    class _StubGMRModel:
        crop_to_image = True

        def __init__(self, source_tag: str, required_arguments: tuple[str, ...]) -> None:
            self.source_tag = source_tag
            self.required_arguments = required_arguments
            self.backend = _StubBackendHandle()
            calls["backends"].append(("gmr", self.backend))

        @classmethod
        def from_remote(
            cls,
            version: Any,
            variant: Any,
            preset: Any = _StubGMRModelPreset.VIT_LARGE,
            *,
            signature: str | None = None,
            cache_dir: Any = None,
            accelerator: Any = None,
            **kwargs: Any,
        ) -> _StubGMRModel:
            calls["gmr_from_remote"].append(
                {
                    "version": version,
                    "variant": variant,
                    "preset": preset,
                    "signature": signature,
                    "cache_dir": cache_dir,
                    "accelerator": accelerator,
                }
            )
            if fail_from_remote_exc is not None:
                raise fail_from_remote_exc
            req = ("image", "camera_to_image") if signature == "inference_with_camera_to_image" else ("image",)
            return cls("remote", req)

        @classmethod
        def from_custom_dir(
            cls,
            checkpoint_dir: Any,
            *,
            signature: str | None = None,
            accelerator: Any = None,
            **kwargs: Any,
        ) -> _StubGMRModel:
            calls["gmr_from_custom_dir"].append(
                {
                    "checkpoint_dir": Path(checkpoint_dir),
                    "signature": signature,
                    "accelerator": accelerator,
                }
            )
            if gmr_reject_intrinsics_sig_on_custom_dir and signature == "inference_with_camera_to_image":
                raise ValueError("Signature 'inference_with_camera_to_image' not found in metadata")
            req = ("image", "camera_to_image") if signature == "inference_with_camera_to_image" else ("image",)
            return cls("custom_dir", req)

        def roi_from_points(
            self,
            points: np.ndarray,
            *,
            image_size: tuple[int, int] | None = None,
            clip_to_image: bool | None = None,
        ) -> dict[str, Any]:
            return {"kind": "gmr_roi", "n": int(points.shape[0]), "image_size": image_size}

        def full_image_roi(self, image: np.ndarray) -> dict[str, Any]:
            return {"kind": "gmr_full_roi", "shape": image.shape}

        def predict_from_rois(
            self,
            images: list[np.ndarray],
            rois: list[Any],
            **kwargs: Any,
        ) -> Any:
            calls["gmr_predict_from_rois"].append(
                {"count": len(images), "rois": list(rois), "kwargs": dict(kwargs)}
            )
            # 4 GNM v4 HEAD joints: [root/neck, head, left_eye, right_eye]
            rotations = np.array(
                [
                    [
                        [0.0, 0.1, 0.0],  # root yaw +0.1 rad
                        [0.0, 0.05, 0.0],  # head yaw +0.05 rad
                        [-0.12, 0.25, 0.0],  # left_eye: pitch up (+0.12), yaw left (+0.25)
                        [-0.10, 0.20, 0.0],  # right_eye: pitch up (+0.10), yaw left (+0.20)
                    ]
                ],
                dtype=np.float32,
            )
            return SimpleNamespace(
                identity=np.zeros((1, 128), dtype=np.float32),
                expression=np.linspace(0.0, 1.0, 64, dtype=np.float32)[np.newaxis, :],
                rotations=rotations,
                translation=np.array([[0.02, -0.03, 0.45]], dtype=np.float32),
                gnm_shape_version="4.0",
                gnm_shape_variant=_StubGNMShapeVariant.HEAD,
            )

    class _StubOpenXRConversion:
        def __init__(
            self,
            version: Any,
            *,
            model_path: Any = None,
            cache_dir: Any = None,
            **kwargs: Any,
        ) -> None:
            self.version = version
            self.model_path = Path(model_path) if model_path is not None else None
            self.cache_dir = cache_dir
            self.output_expression_names = openxr_output_names
            calls["openxr_init"].append(
                {"version": version, "model_path": self.model_path, "cache_dir": cache_dir}
            )

        @classmethod
        def from_remote(
            cls,
            version: Any,
            *,
            cache_dir: Any = None,
            **kwargs: Any,
        ) -> _StubOpenXRConversion:
            calls["openxr_from_remote"].append({"version": version, "cache_dir": cache_dir})
            if fail_from_remote_exc is not None:
                raise fail_from_remote_exc
            return cls(version, cache_dir=cache_dir)

        def pca_to_openxr(
            self,
            expression: np.ndarray,
            *,
            left_eye_rotation: np.ndarray | None = None,
            right_eye_rotation: np.ndarray | None = None,
        ) -> np.ndarray:
            calls["pca_to_openxr"].append(
                {
                    "shape": np.asarray(expression).shape,
                    "has_eyes": left_eye_rotation is not None and right_eye_rotation is not None,
                }
            )
            if fail_eye_look_without_metadata and (
                left_eye_rotation is not None or right_eye_rotation is not None
            ):
                raise ValueError("Eye rotations require metadata.json")

            if self.output_expression_names is not None:
                out = np.zeros(len(self.output_expression_names), dtype=np.float32)
                for i, name in enumerate(self.output_expression_names):
                    norm = name.lower().replace("_", "")
                    if norm == "jawdrop":
                        out[i] = 0.72
                    elif norm == "lipcornerpullerl":
                        out[i] = 0.61
                    elif norm == "lipcornerpullerr":
                        out[i] = 0.59
                    elif norm == "eyesclosedl":
                        out[i] = 0.15
                    elif norm == "tongueout":
                        out[i] = 0.44
                    elif norm == "tongueleft":
                        out[i] = 0.12
                    elif norm == "tongueright":
                        out[i] = 0.08
                    elif norm == "tongueup":
                        out[i] = 0.21
                    elif norm == "tonguedown":
                        out[i] = 0.05
                return out

            out = np.zeros(openxr_dim, dtype=np.float32)
            out[OPENXR63_INDEX["JAW_DROP"]] = 0.68
            out[OPENXR63_INDEX["LIP_CORNER_PULLER_L"]] = 0.52
            out[OPENXR63_INDEX["EYES_LOOK_LEFT_L"]] = 0.40
            if openxr_dim >= 68:
                out[63:68] = np.array([0.33, 0.11, 0.09, 0.07, 0.03], dtype=np.float32)
            return out

    # Build PEP 420-style namespace root `gnm` (no __file__, no __version__) + real submodule tree.
    modules: dict[str, ModuleType] = {}

    def _pkg(name: str, *, is_namespace: bool = False) -> ModuleType:
        mod = ModuleType(name)
        mod.__path__ = []  # type: ignore[attr-defined]
        if is_namespace:
            mod.__file__ = None
        modules[name] = mod
        return mod

    _pkg("gnm", is_namespace=True)
    gnm_specs_mod = ModuleType("gnm.gnm_specs")
    gnm_specs_mod.GNMMajorVersion = _StubGNMMajorVersion  # type: ignore[attr-defined]
    modules["gnm.gnm_specs"] = gnm_specs_mod

    _pkg("gnm.shape")
    gnm_shape_specs_mod = ModuleType("gnm.shape.gnm_shape_specs")
    gnm_shape_specs_mod.GNMShapeVariant = _StubGNMShapeVariant  # type: ignore[attr-defined]
    modules["gnm.shape.gnm_shape_specs"] = gnm_shape_specs_mod

    _pkg("gnm.shape.conversion")
    _pkg("gnm.shape.conversion.openxr")
    openxr_mod = ModuleType("gnm.shape.conversion.openxr.openxr_conversion")
    openxr_mod.OpenXRConversion = _StubOpenXRConversion  # type: ignore[attr-defined]
    modules["gnm.shape.conversion.openxr.openxr_conversion"] = openxr_mod

    _pkg("gnm.prediction")
    _pkg("gnm.prediction.models")
    catalog_mod = ModuleType("gnm.prediction.models.catalog")
    catalog_mod.LandmarkModelPreset = _StubLandmarkModelPreset  # type: ignore[attr-defined]
    catalog_mod.GMRModelPreset = _StubGMRModelPreset  # type: ignore[attr-defined]
    modules["gnm.prediction.models.catalog"] = catalog_mod

    _pkg("gnm.prediction.predictors")
    _pkg("gnm.prediction.predictors.core")
    camera_mod = ModuleType("gnm.prediction.predictors.core.camera")
    camera_mod.PinholeIntrinsics = _StubPinholeIntrinsics  # type: ignore[attr-defined]
    modules["gnm.prediction.predictors.core.camera"] = camera_mod

    landmarks_mod = ModuleType("gnm.prediction.predictors.landmarks")
    landmarks_mod.LandmarkModel = _StubLandmarkModel  # type: ignore[attr-defined]
    modules["gnm.prediction.predictors.landmarks"] = landmarks_mod

    gmr_mod = ModuleType("gnm.prediction.predictors.gmr")
    gmr_mod.GMRModel = _StubGMRModel  # type: ignore[attr-defined]
    modules["gnm.prediction.predictors.gmr"] = gmr_mod

    if include_fitter:
        _pkg("gnm.prediction.fitter")
        _pkg("gnm.prediction.fitter.losses")
        _pkg("gnm.prediction.fitter.scenarios")

        class _StubFirstOrderFitter:
            def __init__(self, *, stages: Any, forward_fn: Any, losses: Any, verbose: bool = False) -> None:
                self.stages = stages
                self.forward_fn = forward_fn
                self.losses = losses
                self.verbose = verbose
                calls["fitter_init"].append({"stages": stages, "verbose": verbose})

            def refine(self, rgb_uint8: np.ndarray, gmr_pred: Any, landmarks_pred: Any) -> Any:
                calls["fitter_refine"].append({"shape": rgb_uint8.shape})
                return gmr_pred

        fitter_mod = ModuleType("gnm.prediction.fitter.first_order_fitter")
        fitter_mod.FirstOrderFitter = _StubFirstOrderFitter  # type: ignore[attr-defined]
        modules["gnm.prediction.fitter.first_order_fitter"] = fitter_mod

        forward_mod = ModuleType("gnm.prediction.fitter.forward")
        forward_mod.landmark_fitting_forward = lambda **kw: kw  # type: ignore[attr-defined]
        modules["gnm.prediction.fitter.forward"] = forward_mod

        face_losses_mod = ModuleType("gnm.prediction.fitter.losses.face_losses")
        face_losses_mod.build_face_loss = lambda *, gnm_np: ("loss", gnm_np)  # type: ignore[attr-defined]
        modules["gnm.prediction.fitter.losses.face_losses"] = face_losses_mod

        presets_mod = ModuleType("gnm.prediction.fitter.scenarios.presets")
        presets_mod.single_image_preset = lambda: ("stage_single_image",)  # type: ignore[attr-defined]
        modules["gnm.prediction.fitter.scenarios.presets"] = presets_mod

        class _StubGnmNumpy:
            joint_names = ("neck", "head", "left_eye", "right_eye")

            @classmethod
            def from_remote(cls, *, version: Any, variant: Any, cache_dir: Any = None) -> _StubGnmNumpy:
                return cls()

        class _StubGnmJax:
            @classmethod
            def from_gnm(cls, gnm_np: Any) -> _StubGnmJax:
                return cls()

        gnm_numpy_mod = ModuleType("gnm.shape.gnm_numpy")
        gnm_numpy_mod.GNM = _StubGnmNumpy  # type: ignore[attr-defined]
        modules["gnm.shape.gnm_numpy"] = gnm_numpy_mod

        gnm_jax_mod = ModuleType("gnm.shape.gnm_jax")
        gnm_jax_mod.GNM = _StubGnmJax  # type: ignore[attr-defined]
        modules["gnm.shape.gnm_jax"] = gnm_jax_mod

    modules["ai_edge_litert"] = ModuleType("ai_edge_litert")

    for mod_name, mod in modules.items():
        monkeypatch.setitem(sys.modules, mod_name, mod)
    if not include_fitter:
        monkeypatch.setitem(sys.modules, "gnm.prediction.fitter.first_order_fitter", None)

    return calls


def test_probe_gnm_environment_detects_google_gnm_v3_metadata_and_submodules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_stub_gnm_v3(monkeypatch, include_fitter=True)

    orig_version = importlib.metadata.version

    def _fake_version(dist_name: str) -> str:
        if dist_name == "google-gnm":
            return "3.0.0"
        if dist_name == "gnm":
            raise importlib.metadata.PackageNotFoundError("gnm")
        return orig_version(dist_name)

    monkeypatch.setattr(importlib.metadata, "version", _fake_version)

    probe = probe_gnm_environment()
    assert probe.gnm_installed is True
    assert probe.gnm_version == "3.0.0"
    assert probe.litert_installed is True
    assert probe.gnm_prediction_available is True
    assert probe.gnm_openxr_available is True
    assert probe.gnm_fitter_available is True
    assert probe.ready_for_inference is True


def test_probe_gnm_environment_ignores_empty_namespace_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_ns = ModuleType("gnm")
    empty_ns.__file__ = None
    empty_ns.__path__ = []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gnm", empty_ns)
    monkeypatch.setitem(sys.modules, "gnm.prediction", None)
    monkeypatch.setitem(sys.modules, "gnm.shape.conversion.openxr", None)

    orig_version = importlib.metadata.version

    def _missing_version(dist_name: str) -> str:
        if dist_name in ("google-gnm", "gnm"):
            raise importlib.metadata.PackageNotFoundError(dist_name)
        return orig_version(dist_name)

    monkeypatch.setattr(importlib.metadata, "version", _missing_version)

    probe = probe_gnm_environment()
    assert probe.gnm_installed is False
    assert probe.gnm_version is None
    assert probe.gnm_prediction_available is False
    assert probe.gnm_openxr_available is False
    assert probe.ready_for_inference is False


def test_google_gnm_v3_backend_end_to_end_pipeline_and_named_openxr68_remapping(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Permuted snake_case names (matching real ExpressionMapper metadata.json format) + 5 tongue channels.
    permuted_names = tuple(
        [
            "tongue_down",
            "jaw_drop",
            "lip_corner_puller_r",
            "tongue_out",
            "eyes_closed_l",
            "tongue_left",
            "lip_corner_puller_l",
            "tongue_right",
            "tongue_up",
        ]
        + [
            name.lower()
            for name in OPENXR63_NAMES
            if name not in ("JAW_DROP", "LIP_CORNER_PULLER_L", "LIP_CORNER_PULLER_R", "EYES_CLOSED_L")
        ]
    )
    assert len(permuted_names) == 68
    calls = _install_stub_gnm_v3(monkeypatch, openxr_output_names=permuted_names)

    # Save a 2-frame local clip so we verify temporal ROI carry-over across frames.
    clip_path = tmp_path / "clip.npy"
    frames = np.full((2, 32, 48, 3), 120, dtype=np.uint8)
    np.save(clip_path, frames)

    cfg = GnmMetalConfig(
        accelerator="mps",  # must normalize to LiteRT 'gpu'
        glr_model="edge_xxs",
        gmr_model="vit_large",
        use_jax_fitter=False,
        privacy_zone="local_only",
    )
    backend = GoogleGnmMetalBackend()
    extractor = GnmReferenceVideoExtractor(cfg, backend=backend)

    result = extractor.extract_video(clip_path, fps=30.0)
    assert len(result.frames) == 2
    assert result.backend_name == "google_gnm_metal"
    assert result.privacy_zone == "local_only"
    assert result.openxr63.shape == (2, 63)
    assert result.arkit52.shape == (2, 52)

    # Verify exact real google-gnm 3.0.0 constructor arguments.
    assert len(calls["glr_from_remote"]) == 1
    assert calls["glr_from_remote"][0]["version"] == _StubGNMMajorVersion.V4
    assert calls["glr_from_remote"][0]["variant"] == _StubGNMShapeVariant.HEAD
    assert calls["glr_from_remote"][0]["preset"] == _StubLandmarkModelPreset.EDGE_XXS
    assert calls["glr_from_remote"][0]["accelerator"] == "gpu"

    assert len(calls["gmr_from_remote"]) == 1
    assert calls["gmr_from_remote"][0]["preset"] == _StubGMRModelPreset.VIT_LARGE
    assert calls["gmr_from_remote"][0]["signature"] == "inference_with_camera_to_image"
    assert calls["gmr_from_remote"][0]["accelerator"] == "gpu"

    assert len(calls["openxr_from_remote"]) == 1
    assert calls["openxr_from_remote"][0]["version"] == _StubGNMMajorVersion.V4

    # Verify temporal ROI propagation: frame 0 starts with roi=None, frame 1 reuses ROI.
    assert calls["glr_predict_from_image"][0]["roi"] is None
    assert calls["glr_predict_from_image"][0]["refinement_steps"] == 2
    assert calls["glr_predict_from_image"][1]["roi"] is not None
    assert calls["glr_predict_from_image"][1]["refinement_steps"] == 1

    # Verify cropped PinholeIntrinsics were passed into GMRModel.predict_from_rois.
    assert "camera_to_image" in calls["gmr_predict_from_rois"][0]["kwargs"]
    assert isinstance(calls["gmr_predict_from_rois"][0]["kwargs"]["camera_to_image"], _StubPinholeIntrinsics)
    assert calls["pca_to_openxr"][0]["has_eyes"] is True

    # Verify remapped OpenXR-63 + 5-channel tongue + ARKit-52 + gaze + head pose + JSON schema.
    schema = json.loads(UNIFIED_SCHEMA_PATH.read_text(encoding="utf-8"))
    frame0 = result.frames[0]
    jsonschema.validate(instance=frame0.to_contract_dict(), schema=schema)
    assert math.isclose(frame0.openxr63[OPENXR63_INDEX["JAW_DROP"]], 0.72, abs_tol=1e-6)
    assert math.isclose(frame0.openxr63[OPENXR63_INDEX["LIP_CORNER_PULLER_L"]], 0.61, abs_tol=1e-6)
    assert math.isclose(frame0.openxr63[OPENXR63_INDEX["LIP_CORNER_PULLER_R"]], 0.59, abs_tol=1e-6)
    assert math.isclose(frame0.openxr63[OPENXR63_INDEX["EYES_CLOSED_L"]], 0.15, abs_tol=1e-6)
    assert math.isclose(frame0.tongue.out, 0.44, abs_tol=1e-6)
    assert math.isclose(frame0.tongue.left, 0.12, abs_tol=1e-6)
    assert math.isclose(frame0.tongue.right, 0.08, abs_tol=1e-6)
    assert math.isclose(frame0.tongue.up, 0.21, abs_tol=1e-6)
    assert math.isclose(frame0.tongue.down, 0.05, abs_tol=1e-6)
    assert math.isclose(float(result.arkit52[0, ARKIT52_INDEX["jawOpen"]]), 0.72, abs_tol=1e-6)
    assert math.isclose(float(result.arkit52[0, ARKIT52_INDEX["tongueOut"]]), 0.44, abs_tol=1e-6)
    assert math.isclose(frame0.confidence, 0.8, abs_tol=1e-6)
    assert frame0.gaze.left_yaw_rad > 0.20
    assert frame0.gaze.left_pitch_rad > 0.10
    assert np.allclose(frame0.head.translation_m, [0.02, 0.03, -0.45], atol=1e-6)
    assert math.isclose(float(np.linalg.norm(frame0.head.rotation_quat)), 1.0, abs_tol=1e-6)

    # Evicting closes underlying LiteRT backend handles cleanly.
    extractor.evict()
    assert extractor.is_loaded is False
    assert all(handle.closed for _, handle in calls["backends"])


def test_google_gnm_v3_backend_local_weights_dir_uses_from_custom_dir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls = _install_stub_gnm_v3(
        monkeypatch,
        openxr_output_names=None,
        openxr_dim=63,
        fail_eye_look_without_metadata=True,
        gmr_reject_intrinsics_sig_on_custom_dir=True,
    )

    weights_dir = tmp_path / "gnm_weights"
    for sub in ("glr", "gmr", "openxr_mapper"):
        d = weights_dir / sub
        d.mkdir(parents=True)
        (d / "metadata.json").write_text("{}", encoding="utf-8")
        (d / "model.tflite").write_bytes(b"TFL3")

    backend = GoogleGnmMetalBackend()
    cfg = GnmMetalConfig(accelerator="cpu", weights_dir=weights_dir)
    backend.load(cfg)

    assert len(calls["glr_from_custom_dir"]) == 1
    assert calls["glr_from_custom_dir"][0]["checkpoint_dir"] == weights_dir / "glr"
    assert calls["glr_from_custom_dir"][0]["accelerator"] == "cpu"
    assert calls["glr_from_remote"] == []

    # First custom_dir call tried inference_with_camera_to_image, fell back to default signature.
    assert len(calls["gmr_from_custom_dir"]) == 2
    assert calls["gmr_from_custom_dir"][0]["signature"] == "inference_with_camera_to_image"
    assert calls["gmr_from_custom_dir"][1]["signature"] is None
    assert calls["gmr_from_remote"] == []

    # OpenXRConversion initialized directly with local model_path (no remote fetch).
    assert len(calls["openxr_init"]) == 1
    assert calls["openxr_init"][0]["model_path"] == weights_dir / "openxr_mapper"
    assert calls["openxr_from_remote"] == []

    # Infer a float [0..1] RGB frame and verify positional 63-channel + eye fallback.
    frame_float = np.full((24, 24, 3), 0.5, dtype=np.float32)
    res = backend.infer_frame(frame_float, 0.0)
    assert res.openxr63.shape == (63,)
    assert math.isclose(float(res.openxr63[OPENXR63_INDEX["JAW_DROP"]]), 0.68, abs_tol=1e-6)
    assert res.tongue == (0.0, 0.0, 0.0, 0.0, 0.0)
    # First pca_to_openxr call passed eyes and raised ValueError; second succeeded without eyes.
    assert len(calls["pca_to_openxr"]) == 2
    assert calls["pca_to_openxr"][0]["has_eyes"] is True
    assert calls["pca_to_openxr"][1]["has_eyes"] is False


def test_google_gnm_v3_backend_optional_jax_fitter_and_graceful_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_stub_gnm_v3(monkeypatch, include_fitter=True)
    backend = GoogleGnmMetalBackend()
    backend.load(GnmMetalConfig(use_jax_fitter=True))
    assert len(calls["fitter_init"]) == 1

    res = backend.infer_frame(np.zeros((16, 16, 3), dtype=np.uint8), 0.0)
    assert "jax_fitter_ms" in res.stage_timings_ms
    assert len(calls["fitter_refine"]) == 1
    backend.evict()

    # Missing FirstOrderFitter raises GnmRuntimeUnavailableError cleanly.
    _install_stub_gnm_v3(monkeypatch, include_fitter=False)
    backend2 = GoogleGnmMetalBackend()
    with pytest.raises(GnmRuntimeUnavailableError, match="FirstOrderFitter"):
        backend2.load(GnmMetalConfig(use_jax_fitter=True))
    assert backend2.is_loaded is False

    # Missing checkpoints raise GnmRuntimeUnavailableError cleanly.
    _install_stub_gnm_v3(monkeypatch, fail_from_remote_exc=FileNotFoundError("weights missing"))
    backend3 = GoogleGnmMetalBackend()
    with pytest.raises(GnmRuntimeUnavailableError, match="weights missing"):
        backend3.load(GnmMetalConfig())
    assert backend3.is_loaded is False

    # infer_frame before load raises GnmRuntimeUnavailableError.
    with pytest.raises(GnmRuntimeUnavailableError, match="load"):
        backend3.infer_frame(np.zeros((8, 8, 3), dtype=np.uint8), 0.0)

    # ADR 0002 privacy checks remain enforced on weights_dir and privacy_zone.
    with pytest.raises(BiometricPrivacyError):
        GnmMetalConfig(weights_dir=Path("https://example.com/weights"))
    with pytest.raises(BiometricPrivacyError):
        GnmMetalConfig(privacy_zone="cloud_gpu")
