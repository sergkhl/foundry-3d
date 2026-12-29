"""FastAPI + WebSocket ComputeFabric server with Hard Biometric Privacy Guard."""

from __future__ import annotations

import inspect
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import FastAPI, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from compute_fabric.avatar_bake import AvatarBakeService, AvatarBakeValidationError
from compute_fabric.config import (
    BIOMETRIC_PRIVACY_ERROR_CODE,
    SENSITIVITY_HEADER,
    ComputeFabricConfig,
    PrivacyZone,
    SensitivityLevel,
)
from compute_fabric.governor import ComputeGovernor
from compute_fabric.lam_streamer import (
    DEFAULT_FPS,
    DEFAULT_SAMPLE_RATE,
    FramingMode,
    LamAudioStreamer,
)

GnmMocapRunner = Callable[["GnmMocapRequest"], Awaitable[dict[str, Any]] | dict[str, Any]]


class GnmMocapRequest(BaseModel):
    """Request payload for local-only Apple Metal google/gnm facial mocap extraction."""

    model_config = ConfigDict(populate_by_name=True)

    video_path: str = Field(
        default="synthetic://local-reference.mp4",
        alias="videoPath",
        description="Local filesystem path to reference video (never uploaded off-machine).",
    )
    frame_count: int = Field(default=1, alias="frameCount", ge=1, le=3600)
    fps: float = Field(default=30.0, gt=0.0, le=120.0)
    use_jax_fitter: bool = Field(default=False, alias="useJaxFitter")
    sensitivity: SensitivityLevel = SensitivityLevel.BIOMETRIC_PRIVATE


def _default_gnm_runner(req: GnmMocapRequest) -> dict[str, Any]:
    """Deterministic offline local Metal GNM extractor stub conforming to UnifiedFaceFrame."""
    t0 = time.perf_counter()
    frames: list[dict[str, Any]] = []
    for idx in range(req.frame_count):
        frames.append(
            {
                "schemaVersion": "1.0.0",
                "timestampSec": round(idx / req.fps, 6),
                "source": "gnm_jax_fitter" if req.use_jax_fitter else "gnm_metal_video",
                "privacyZone": PrivacyZone.LOCAL_ONLY.value,
                "confidence": 0.96,
                "openxr63": [0.0] * 63,
                "tongue": {"out": 0.0, "left": 0.0, "right": 0.0, "up": 0.0, "down": 0.0},
                "gaze": {
                    "leftYawRad": 0.0,
                    "leftPitchRad": 0.0,
                    "rightYawRad": 0.0,
                    "rightPitchRad": 0.0,
                },
                "head": {
                    "rotationQuat": [0.0, 0.0, 0.0, 1.0],
                    "translationM": [0.0, 0.0, 0.0],
                },
            }
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "model": "google/gnm-gmr",
        "accelerator": "metal_gpu",
        "privacyZone": PrivacyZone.LOCAL_ONLY.value,
        "videoPath": req.video_path,
        "fps": req.fps,
        "frameCount": len(frames),
        "frames": frames,
        "elapsedMs": round(elapsed_ms, 3),
    }


def _privacy_forbidden_response(config: ComputeFabricConfig) -> JSONResponse:
    return JSONResponse(
        status_code=403,
        content={
            "error": BIOMETRIC_PRIVACY_ERROR_CODE,
            "privacyZone": config.privacy_zone.value,
            "endpoint": config.endpoint.value,
        },
    )


def _extract_sensitivity_from_bytes(body: bytes) -> str | None:
    if not body:
        return None
    try:
        parsed = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if isinstance(parsed, dict):
        raw = parsed.get("sensitivity")
        if isinstance(raw, str):
            return raw.strip().lower()
    return None


def create_app(
    config: ComputeFabricConfig | None = None,
    *,
    governor: ComputeGovernor | None = None,
    lam_streamer: LamAudioStreamer | None = None,
    bake_service: AvatarBakeService | None = None,
    gnm_runner: GnmMocapRunner | None = None,
) -> FastAPI:
    """Construct a configured ComputeFabric FastAPI application."""
    cfg = config if config is not None else ComputeFabricConfig.from_env()
    gov = governor if governor is not None else ComputeGovernor(cfg)
    streamer = (
        lam_streamer
        if lam_streamer is not None
        else LamAudioStreamer(
            model_path=cfg.lam_model_path,
            providers=cfg.allowed_onnx_providers,
            threads=cfg.lam_threads,
        )
    )
    baker = (
        bake_service
        if bake_service is not None
        else AvatarBakeService(
            cache_dir=cfg.cache_dir,
            r2_public_base_url=cfg.r2_public_base_url,
        )
    )
    active_gnm_runner: GnmMocapRunner = gnm_runner or _default_gnm_runner

    # Reserve always-warm Lane 1 residency for lam-int8.onnx (~146.5 MiB when ONNX active,
    # ~12 MiB for deterministic DSP fallback).
    lam_resident_mib = 146.5 if streamer.onnx_backend is not None else 12.0
    if lam_resident_mib <= gov.lane1.max_budget_mib:
        gov.lane1.register_resident("lam-int8.onnx", lam_resident_mib)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await gov.shutdown()

    app = FastAPI(
        title="Foundry 3D ComputeFabric",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.config = cfg
    app.state.governor = gov
    app.state.lam_streamer = streamer
    app.state.bake_service = baker

    @app.middleware("http")
    async def biometric_privacy_guard(request: Request, call_next: Any) -> Any:
        """Hard Biometric Privacy Guard (ADR 0003).

        Blocks ANY request carrying sensitivity == 'biometric_private' (via
        X-Foundry-Sensitivity header or JSON body) with HTTP 403 whenever
        config.privacy_zone != 'local_only'.
        """
        header_val = (request.headers.get(SENSITIVITY_HEADER) or "").strip().lower()
        body_val: str | None = None

        content_type = (request.headers.get("content-type") or "").lower()
        if request.method in {"POST", "PUT", "PATCH"} and "application/json" in content_type:
            raw_body = await request.body()
            body_val = _extract_sensitivity_from_bytes(raw_body)

        is_biometric = (
            header_val == SensitivityLevel.BIOMETRIC_PRIVATE.value
            or body_val == SensitivityLevel.BIOMETRIC_PRIVATE.value
        )
        if is_biometric and not cfg.biometric_private_allowed:
            return _privacy_forbidden_response(cfg)

        return await call_next(request)

    @app.get("/v1/health")
    async def get_health() -> dict[str, Any]:
        return {
            "status": "ok",
            "endpoint": cfg.endpoint.value,
            "privacyZone": cfg.privacy_zone.value,
            "biometricPrivateAllowed": cfg.biometric_private_allowed,
            "lamBackend": streamer.backend_name,
            "lamModelLoaded": streamer.onnx_backend is not None,
            "calibration": streamer.calibration,
        }

    @app.get("/v1/capabilities")
    async def get_capabilities() -> dict[str, Any]:
        return {
            "endpoint": cfg.endpoint.value,
            "privacyZone": cfg.privacy_zone.value,
            "lane1BudgetMiB": cfg.max_lane1_mib,
            "lane2Busy": gov.lane2.busy,
            "lane2LoadedModel": gov.lane2.loaded_model,
            "supportedProviders": list(cfg.allowed_onnx_providers),
            "biometricPrivateAllowed": cfg.biometric_private_allowed,
            "lamBackend": streamer.backend_name,
            "lamModelLoaded": streamer.onnx_backend is not None,
            "lamThreads": cfg.lam_threads,
        }

    @app.post("/v1/mocap/gnm")
    async def post_mocap_gnm(payload: GnmMocapRequest) -> Any:
        # GNM processes human facial video and is unconditionally biometric_private.
        if not cfg.biometric_private_allowed:
            return _privacy_forbidden_response(cfg)

        async with gov.lane2.acquire("google/gnm-gmr", estimated_mib=3600.0):
            result = active_gnm_runner(payload)
            if inspect.isawaitable(result):
                return await result
            return result

    @app.post("/v1/avatar/bake")
    async def post_avatar_bake(
        request: Request,
        tier: Annotated[str, Query()] = "desktop",
    ) -> Any:
        try:
            payload = await request.json()
        except (UnicodeDecodeError, json.JSONDecodeError):
            return JSONResponse(
                status_code=422,
                content={"error": "invalid_json", "details": [{"message": "Invalid JSON body"}]},
            )

        if not isinstance(payload, dict):
            return JSONResponse(
                status_code=422,
                content={
                    "error": "invalid_avatar_recipe",
                    "details": [{"path": "$", "message": "Expected JSON object"}],
                },
            )

        if "recipe" in payload:
            recipe_obj = payload["recipe"]
            bake_tier = str(payload.get("tier", tier))
        else:
            recipe_obj = payload
            bake_tier = str(tier)

        try:
            bake_result = await gov.lane1.run_cpu(
                baker.bake,
                recipe_obj,
                job_name="avatar-bake",
                estimated_mib=32.0,
                tier=bake_tier,
            )
        except AvatarBakeValidationError as exc:
            return JSONResponse(
                status_code=422,
                content={
                    "error": "invalid_avatar_recipe",
                    "message": str(exc),
                    "details": exc.errors,
                },
            )

        return bake_result.to_response_dict()

    @app.websocket("/v1/ws/a2f")
    async def ws_audio_to_face(
        websocket: WebSocket,
        sample_rate: Annotated[int, Query(alias="sampleRate", gt=0)] = DEFAULT_SAMPLE_RATE,
        fps: Annotated[int, Query(gt=0, le=120)] = DEFAULT_FPS,
        framing: Annotated[FramingMode, Query()] = "framed",
    ) -> None:
        header_sens = (websocket.headers.get(SENSITIVITY_HEADER) or "").strip().lower()
        query_sens = (websocket.query_params.get("sensitivity") or "").strip().lower()
        if (
            SensitivityLevel.BIOMETRIC_PRIVATE.value in {header_sens, query_sens}
            and not cfg.biometric_private_allowed
        ):
            await websocket.close(code=1008, reason=BIOMETRIC_PRIVACY_ERROR_CODE)
            return

        await websocket.accept()
        session = streamer.create_session(sample_rate=sample_rate, fps=fps, framing=framing)
        await websocket.send_json(
            {
                "type": "ready",
                "backend": session.backend_name,
                "calibration": session.calibration,
                "fps": session.fps,
                "sampleRate": session.target_sample_rate,
            }
        )

        async with gov.lane1.acquire("lam-int8-ws-session", estimated_mib=4.0):
            try:
                while True:
                    message = await websocket.receive()
                    msg_type = message.get("type")
                    if msg_type == "websocket.disconnect":
                        break

                    raw_bytes = message.get("bytes")
                    if raw_bytes is not None:
                        frames = await gov.lane1.run_cpu(
                            session.feed_pcm16,
                            raw_bytes,
                            job_name="lam-int8-infer",
                            estimated_mib=0.0,
                        )
                        for frame_bytes in frames:
                            await websocket.send_bytes(frame_bytes)
                        continue

                    text_msg = message.get("text")
                    if text_msg is not None:
                        try:
                            ctrl = json.loads(text_msg)
                        except json.JSONDecodeError:
                            await websocket.send_json({"type": "error", "error": "invalid_json"})
                            continue
                        if not isinstance(ctrl, dict):
                            continue
                        action = ctrl.get("type")
                        if action == "reset":
                            session.reset()
                            await websocket.send_json({"type": "reset_ok"})
                        elif action in {"flush", "end"}:
                            tail_frames = await gov.lane1.run_cpu(
                                session.flush,
                                job_name="lam-int8-flush",
                                estimated_mib=0.0,
                            )
                            for frame_bytes in tail_frames:
                                await websocket.send_bytes(frame_bytes)
                            await websocket.send_json(
                                {
                                    "type": "done",
                                    "backend": session.backend_name,
                                    "calibration": session.calibration,
                                    "framesEmitted": session.emitted_frames,
                                    "bytesEmitted": session.bytes_emitted,
                                }
                            )
                            if action == "end":
                                await websocket.close()
                                break
            except WebSocketDisconnect:
                pass

    return app
