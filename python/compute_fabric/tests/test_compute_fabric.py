"""Comprehensive pytest suite for foundry-3d ComputeFabric (Wave 1 Lane W1-F)."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pytest
from compute_fabric.app import GnmMocapRequest, create_app
from compute_fabric.avatar_bake import (
    AvatarBakeService,
    BakeTier,
    compute_recipe_hash,
)
from compute_fabric.config import (
    BIOMETRIC_PRIVACY_ERROR_CODE,
    SENSITIVITY_HEADER,
    ComputeEndpoint,
    ComputeFabricConfig,
    PrivacyZone,
    contracts_dir,
    validate_onnx_providers,
)
from compute_fabric.governor import (
    ComputeGovernor,
    Lane1CpuPool,
    Lane2ExclusiveMetal,
    LaneBudgetExceededError,
)
from compute_fabric.lam_streamer import (
    ARKIT52_INDEX,
    ARKIT_COUNT,
    FRAME_PACKET_BYTES,
    SPEECH_MOUTH_INDICES,
    DeterministicAudioA2F,
    LamAudioStreamer,
    dequantize_arkit52,
    pack_frame,
    quantize_arkit52,
    resample_mono,
    unpack_frame,
)
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect


def _sample_valid_recipe() -> dict[str, Any]:
    return {
        "schemaVersion": "1.0.0",
        "displayName": "Aoi Protagonist",
        "baseArchetype": "hero_tripo_p2",
        "shaderMode": "stylized-pbr",
        "celStrength": 0.25,
        "proportions": {
            "cartoon01": 0.55,
            "heightM": 1.72,
            "gender": 0.5,
            "age": 0.3,
            "muscle": 0.45,
            "weight": 0.42,
            "headScale": 1.04,
            "eyeScale": 1.12,
        },
        "palette": {
            "skinHex": "#E8BFA7",
            "hairHex": "#262D42",
            "irisHex": "#3B7AD9",
            "suitPrimaryHex": "#1F2937",
            "suitAccentHex": "#38BDF8",
        },
        "wearables": {
            "hair": "hair_swept_part",
            "undersuit": "suit_pilot",
            "outerwear": "explorer-tech-jacket",
            "gloves": None,
            "boots": "boots_trek",
            "headAccessory": None,
            "faceAccessory": None,
            "backAccessory": None,
        },
    }


def _generate_voiced_pcm16(duration_sec: float = 1.0, sample_rate: int = 16_000) -> bytes:
    """Generate 16 kHz mono PCM16 audio with speech-like harmonic formants and syllable envelope."""
    n = round(duration_sec * sample_rate)
    t = np.arange(n, dtype=np.float32) / np.float32(sample_rate)
    envelope = 0.55 + 0.45 * np.sin(2.0 * np.pi * 3.5 * t)
    signal = envelope * (
        0.50 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.30 * np.sin(2.0 * np.pi * 660.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 1650.0 * t)
    )
    pcm16 = np.clip(np.rint(signal * 24000.0), -32768, 32767).astype("<i2")
    return pcm16.tobytes()


# ---------------------------------------------------------------------------
# 1. Hard Biometric Privacy Guard (HTTP 403 on non-local privacy zones)
# ---------------------------------------------------------------------------


def _fake_gnm_runner(req: GnmMocapRequest) -> dict[str, Any]:
    """Test double simulating a real non-zero local google/gnm extractor."""
    frames = [
        {
            "schemaVersion": "1.0.0",
            "timestampSec": round(idx / req.fps, 6),
            "source": "gnm_jax_fitter" if req.use_jax_fitter else "gnm_metal_video",
            "privacyZone": PrivacyZone.LOCAL_ONLY.value,
            "confidence": 0.94,
            "openxr63": [0.25 if ch == 24 else 0.0 for ch in range(63)],
            "tongue": {"out": 0.0, "left": 0.0, "right": 0.0, "up": 0.0, "down": 0.0},
            "gaze": {"leftYawRad": 0.05, "leftPitchRad": 0.0, "rightYawRad": 0.05, "rightPitchRad": 0.0},
            "head": {"rotationQuat": [0.0, 0.0, 0.0, 1.0], "translationM": [0.0, 0.0, 0.0]},
        }
        for idx in range(req.frame_count)
    ]
    return {
        "model": "google/gnm-gmr",
        "accelerator": "metal_gpu",
        "privacyZone": PrivacyZone.LOCAL_ONLY.value,
        "videoPath": req.video_path,
        "fps": req.fps,
        "frameCount": len(frames),
        "frames": frames,
        "elapsedMs": 1.25,
    }


@pytest.mark.parametrize(
    ("endpoint", "expected_status"),
    [
        (ComputeEndpoint.LOCAL_ONLY, 501),
        (ComputeEndpoint.VPS_SELF_HOSTED, 403),
        (ComputeEndpoint.CLOUD_GPU, 403),
    ],
)
def test_biometric_private_guard_mocap_gnm_unconfigured_fails_fast(
    tmp_path: Path,
    endpoint: ComputeEndpoint,
    expected_status: int,
) -> None:
    cfg = ComputeFabricConfig(
        endpoint=endpoint,
        cache_dir=tmp_path,
        lane2_idle_evict_sec=0.05,
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        resp = client.post(
            "/v1/mocap/gnm",
            json={
                "videoPath": "/tmp/local-face-take.mp4",
                "frameCount": 2,
                "fps": 30.0,
                "sensitivity": "biometric_private",
            },
        )
        assert resp.status_code == expected_status
        body = resp.json()
        if expected_status == 403:
            assert body["error"] == BIOMETRIC_PRIVACY_ERROR_CODE
            assert body["privacyZone"] == endpoint.value
        else:
            assert body["error"] == "gnm_runner_unconfigured"
            assert body["privacyZone"] == "local_only"


@pytest.mark.parametrize(
    ("endpoint", "expected_status"),
    [
        (ComputeEndpoint.LOCAL_ONLY, 200),
        (ComputeEndpoint.VPS_SELF_HOSTED, 403),
        (ComputeEndpoint.CLOUD_GPU, 403),
    ],
)
def test_biometric_private_guard_mocap_gnm_with_runner(
    tmp_path: Path,
    endpoint: ComputeEndpoint,
    expected_status: int,
) -> None:
    calls = 0

    def tracked_runner(req: GnmMocapRequest) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return _fake_gnm_runner(req)

    cfg = ComputeFabricConfig(
        endpoint=endpoint,
        cache_dir=tmp_path,
        lane2_idle_evict_sec=0.05,
    )
    app = create_app(cfg, gnm_runner=tracked_runner)
    with TestClient(app) as client:
        resp = client.post(
            "/v1/mocap/gnm",
            json={
                "videoPath": "/tmp/local-face-take.mp4",
                "frameCount": 2,
                "fps": 30.0,
                "sensitivity": "biometric_private",
            },
        )
        assert resp.status_code == expected_status
        body = resp.json()
        if expected_status == 403:
            assert body["error"] == BIOMETRIC_PRIVACY_ERROR_CODE
            assert body["privacyZone"] == endpoint.value
            assert calls == 0
        else:
            assert calls == 1
            assert body["model"] == "google/gnm-gmr"
            assert body["privacyZone"] == "local_only"
            assert body["frameCount"] == 2
            assert len(body["frames"]) == 2
            assert len(body["frames"][0]["openxr63"]) == 63
            assert body["frames"][0]["openxr63"][24] == pytest.approx(0.25)


@pytest.mark.parametrize("endpoint", [ComputeEndpoint.VPS_SELF_HOSTED, ComputeEndpoint.CLOUD_GPU])
def test_biometric_private_guard_blocks_header_and_body_on_any_route(
    tmp_path: Path,
    endpoint: ComputeEndpoint,
) -> None:
    cfg = ComputeFabricConfig(endpoint=endpoint, cache_dir=tmp_path)
    app = create_app(cfg)
    with TestClient(app) as client:
        # Header-based biometric sensitivity blocked on any route.
        health_resp = client.get(
            "/v1/health",
            headers={SENSITIVITY_HEADER: "biometric_private"},
        )
        assert health_resp.status_code == 403
        assert health_resp.json()["error"] == BIOMETRIC_PRIVACY_ERROR_CODE

        # Body-based biometric sensitivity blocked on avatar bake route.
        bake_resp = client.post(
            "/v1/avatar/bake",
            json={"recipe": _sample_valid_recipe(), "sensitivity": "biometric_private"},
        )
        assert bake_resp.status_code == 403
        assert bake_resp.json()["error"] == BIOMETRIC_PRIVACY_ERROR_CODE

        # Attempting to downgrade sensitivity on /v1/mocap/gnm still returns 403.
        gnm_downgrade_resp = client.post(
            "/v1/mocap/gnm",
            json={"videoPath": "/tmp/face.mp4", "sensitivity": "public"},
        )
        assert gnm_downgrade_resp.status_code == 403
        assert gnm_downgrade_resp.json()["error"] == BIOMETRIC_PRIVACY_ERROR_CODE

        # Biometric WebSocket query is rejected on non-local privacy zones.
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect("/v1/ws/a2f?sensitivity=biometric_private"),
        ):
            pass


def test_biometric_private_header_allowed_on_local_only(tmp_path: Path) -> None:
    cfg = ComputeFabricConfig(endpoint=ComputeEndpoint.LOCAL_ONLY, cache_dir=tmp_path)
    app = create_app(cfg)
    with TestClient(app) as client:
        resp = client.get("/v1/health", headers={SENSITIVITY_HEADER: "biometric_private"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["biometricPrivateAllowed"] is True
        assert body["lamBackend"] == "deterministic_dsp"
        assert body["lamModelLoaded"] is False
        assert body["calibration"] == "full-scale"


# ---------------------------------------------------------------------------
# 2. GET /v1/capabilities across all 3 COMPUTE_ENDPOINT tiers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("endpoint_env", "expected_privacy", "expected_biometric_allowed"),
    [
        ("local_only", "local_only", True),
        ("vps_self_hosted", "vps_self_hosted", False),
        ("cloud_gpu", "cloud_gpu", False),
    ],
)
def test_capabilities_across_all_three_compute_endpoints(
    tmp_path: Path,
    endpoint_env: str,
    expected_privacy: str,
    expected_biometric_allowed: bool,
) -> None:
    cfg = ComputeFabricConfig.from_env(
        {
            "COMPUTE_ENDPOINT": endpoint_env,
            "COMPUTE_FABRIC_CACHE_DIR": str(tmp_path),
        }
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        resp = client.get("/v1/capabilities")
        assert resp.status_code == 200
        data = resp.json()
        assert data == {
            "endpoint": endpoint_env,
            "privacyZone": expected_privacy,
            "lane1BudgetMiB": 400,
            "lane2Busy": False,
            "lane2LoadedModel": None,
            "supportedProviders": ["CPUExecutionProvider"],
            "biometricPrivateAllowed": expected_biometric_allowed,
            "lamBackend": "deterministic_dsp",
            "lamModelLoaded": False,
            "lamThreads": 2,
        }


def test_config_from_env_honors_all_documented_variables(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_path = tmp_path / "models" / "lam-int8.onnx"
    cfg = ComputeFabricConfig.from_env(
        {
            "COMPUTE_ENDPOINT": "vps_self_hosted",
            "COMPUTE_PRIVACY_ZONE": "vps_self_hosted",
            "COMPUTE_FABRIC_HOST": "0.0.0.0",
            "COMPUTE_FABRIC_PORT": "8790",
            "LAM_MODEL_PATH": str(model_path),
            "LAM_THREADS": "4",
            "COMPUTE_ONNX_PROVIDERS": "CPUExecutionProvider",
            "COMPUTE_FABRIC_CACHE_DIR": str(tmp_path / "cache"),
        }
    )
    assert cfg.endpoint == ComputeEndpoint.VPS_SELF_HOSTED
    assert cfg.privacy_zone == PrivacyZone.VPS_SELF_HOSTED
    assert cfg.biometric_private_allowed is False
    assert cfg.host == "0.0.0.0"
    assert cfg.port == 8790
    assert cfg.lam_model_path == model_path
    assert cfg.lam_threads == 4
    assert cfg.allowed_onnx_providers == ("CPUExecutionProvider",)
    assert cfg.cache_dir == tmp_path / "cache"

    # Blank environment values fall back cleanly to safe local CPU defaults.
    default_cfg = ComputeFabricConfig.from_env(
        {
            "COMPUTE_ENDPOINT": "   ",
            "COMPUTE_PRIVACY_ZONE": "",
            "COMPUTE_FABRIC_HOST": "",
            "COMPUTE_FABRIC_PORT": "",
            "LAM_MODEL_PATH": "  ",
            "LAM_THREADS": "",
            "COMPUTE_ONNX_PROVIDERS": "  ",
        }
    )
    assert default_cfg.endpoint == ComputeEndpoint.LOCAL_ONLY
    assert default_cfg.privacy_zone == PrivacyZone.LOCAL_ONLY
    assert default_cfg.host == "127.0.0.1"
    assert default_cfg.port == 8790
    assert default_cfg.lam_model_path is None
    assert default_cfg.lam_threads == 2
    assert default_cfg.allowed_onnx_providers == ("CPUExecutionProvider",)

    # Contracts directory supports explicit env override (used inside Docker images).
    custom_contracts = tmp_path / "contracts"
    custom_contracts.mkdir()
    monkeypatch.setenv("COMPUTE_FABRIC_CONTRACTS_DIR", str(custom_contracts))
    assert contracts_dir() == custom_contracts


def test_onnxruntime_packaged_with_cpu_execution_provider() -> None:
    assert "CPUExecutionProvider" in ort.get_available_providers()


def test_non_local_endpoint_cannot_claim_local_only_privacy_zone() -> None:
    with pytest.raises(ValueError, match="local_only"):
        ComputeFabricConfig(
            endpoint=ComputeEndpoint.VPS_SELF_HOSTED,
            privacy_zone=PrivacyZone.LOCAL_ONLY,
        )


# ---------------------------------------------------------------------------
# 3. 2-Lane 16 GB M2 Pro RAM Governor (Lane 1 budget + Lane 2 Semaphore & eviction)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_lane1_enforces_400_mib_budget() -> None:
    pool = Lane1CpuPool(max_budget_mib=400.0, lam_threads=2)
    try:
        pool.register_resident("lam-int8.onnx", 146.5)
        pool.register_resident("iphone-udp-21412", 12.0)
        assert pool.used_mib == pytest.approx(158.5)

        async with pool.acquire("toktx-meshopt", estimated_mib=180.0):
            assert pool.used_mib == pytest.approx(338.5)
            with pytest.raises(LaneBudgetExceededError):
                async with pool.acquire("oversized-job", estimated_mib=100.0):
                    pass

        assert pool.used_mib == pytest.approx(158.5)
    finally:
        pool.shutdown()


@pytest.mark.asyncio
async def test_lane2_semaphore_serializes_jobs_and_evicts_after_idle() -> None:
    evicted_models: list[str] = []

    async def on_evict(model_name: str) -> None:
        evicted_models.append(model_name)

    lane2 = Lane2ExclusiveMetal(idle_evict_sec=0.05, on_evict=on_evict)
    in_flight = 0
    max_in_flight = 0
    windows: list[tuple[str, float, float]] = []

    async def heavy_metal_job(tag: str) -> None:
        nonlocal in_flight, max_in_flight
        async with lane2.acquire("google/gnm-gmr", estimated_mib=3600.0):
            assert lane2.busy is True
            assert lane2.loaded_model == "google/gnm-gmr"
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            start = time.monotonic()
            await asyncio.sleep(0.03)
            end = time.monotonic()
            windows.append((tag, start, end))
            in_flight -= 1

    await asyncio.gather(heavy_metal_job("job-a"), heavy_metal_job("job-b"))

    # Semaphore(1) strictly serialized overlapping heavy tasks.
    assert max_in_flight == 1
    assert len(windows) == 2
    windows.sort(key=lambda item: item[1])
    assert windows[0][2] <= windows[1][1] + 1e-4

    # Immediately after release, model remains warm until idle_evict_sec elapses.
    assert lane2.busy is False
    assert lane2.loaded_model == "google/gnm-gmr"
    assert evicted_models == []

    # Wait past idle_evict_sec (0.05 s) and confirm automatic idle eviction hook ran.
    await asyncio.sleep(0.12)
    assert lane2.loaded_model is None
    assert lane2.eviction_count == 1
    assert evicted_models == ["google/gnm-gmr"]

    await lane2.shutdown()


@pytest.mark.asyncio
async def test_lane2_reacquire_before_timeout_cancels_stale_eviction() -> None:
    evicted: list[str] = []
    lane2 = Lane2ExclusiveMetal(idle_evict_sec=0.06, on_evict=evicted.append)

    async with lane2.acquire("google/gnm-gmr", estimated_mib=3600.0):
        pass
    await asyncio.sleep(0.03)
    async with lane2.acquire("google/gnm-gmr", estimated_mib=3600.0):
        assert evicted == []
        await asyncio.sleep(0.05)
        assert evicted == []
        assert lane2.loaded_model == "google/gnm-gmr"

    await asyncio.sleep(0.10)
    assert evicted == ["google/gnm-gmr"]
    assert lane2.loaded_model is None
    await lane2.shutdown()


@pytest.mark.asyncio
async def test_lane2_evicts_previous_model_on_model_switch() -> None:
    evicted: list[str] = []
    lane2 = Lane2ExclusiveMetal(idle_evict_sec=10.0, on_evict=evicted.append)

    async with lane2.acquire("google/gnm-gmr", estimated_mib=3600.0):
        assert lane2.loaded_model == "google/gnm-gmr"

    async with lane2.acquire("blender-cycles-gi", estimated_mib=4200.0):
        assert evicted == ["google/gnm-gmr"]
        assert lane2.loaded_model == "blender-cycles-gi"

    await lane2.shutdown()
    assert evicted == ["google/gnm-gmr", "blender-cycles-gi"]


# ---------------------------------------------------------------------------
# 4. CoreML Execution Provider Explicitly Forbidden
# ---------------------------------------------------------------------------


def test_coreml_execution_provider_is_forbidden_everywhere() -> None:
    with pytest.raises(ValueError, match="CoreMLExecutionProvider"):
        validate_onnx_providers(["CoreMLExecutionProvider"])

    with pytest.raises(ValueError, match="CoreMLExecutionProvider"):
        ComputeFabricConfig(allowed_onnx_providers=("CoreMLExecutionProvider",))

    with pytest.raises(ValueError, match="CoreMLExecutionProvider"):
        ComputeFabricConfig(
            allowed_onnx_providers=("CPUExecutionProvider", "CoreMLExecutionProvider")
        )

    with pytest.raises(ValueError, match="CoreMLExecutionProvider"):
        ComputeFabricConfig.from_env({"COMPUTE_ONNX_PROVIDERS": "CoreMLExecutionProvider"})

    with pytest.raises(ValueError, match="CoreMLExecutionProvider"):
        Lane1CpuPool(allowed_onnx_providers=("CoreMLExecutionProvider",))

    with pytest.raises(ValueError, match="CoreMLExecutionProvider"):
        LamAudioStreamer(providers=("CoreMLExecutionProvider",))


# ---------------------------------------------------------------------------
# 5. WebSocket /v1/ws/a2f + Quantized Uint8Array[52] Framing
# ---------------------------------------------------------------------------


def test_arkit52_quantization_and_binary_framing_roundtrip() -> None:
    weights = np.linspace(0.0, 1.0, ARKIT_COUNT, dtype=np.float32)
    raw = quantize_arkit52(weights)
    assert len(raw) == ARKIT_COUNT
    restored = dequantize_arkit52(raw)
    assert restored.shape == (ARKIT_COUNT,)
    assert float(np.max(np.abs(restored - weights))) <= (1.0 / 255.0) + 1e-6

    packet = pack_frame(42, weights)
    assert len(packet) == FRAME_PACKET_BYTES == 56
    frame_idx, unpacked = unpack_frame(packet)
    assert frame_idx == 42
    assert np.allclose(unpacked, restored)

    # Out-of-range and NaN values clamp cleanly to [0, 1].
    dirty = np.full(ARKIT_COUNT, np.nan, dtype=np.float32)
    dirty[0] = -2.5
    dirty[1] = 3.7
    clean = dequantize_arkit52(quantize_arkit52(dirty))
    assert clean[0] == 0.0
    assert clean[1] == 1.0
    assert float(np.sum(clean[2:])) == 0.0


def test_ws_a2f_streams_30_quantized_frames_with_active_mouth_energy(tmp_path: Path) -> None:
    cfg = ComputeFabricConfig(endpoint=ComputeEndpoint.VPS_SELF_HOSTED, cache_dir=tmp_path)
    app = create_app(cfg)
    pcm16_1s = _generate_voiced_pcm16(duration_sec=1.0, sample_rate=16_000)
    assert len(pcm16_1s) == 32_000  # 16,000 samples * 2 bytes

    with TestClient(app) as client:
        with client.websocket_connect("/v1/ws/a2f") as ws:
            ready_msg = ws.receive_json()
            assert ready_msg == {
                "type": "ready",
                "backend": "deterministic_dsp",
                "calibration": "full-scale",
                "fps": 30,
                "sampleRate": 16_000,
            }

            received: list[bytes] = []
            # Send 1 second of 16 kHz PCM16 across 10 x 100 ms chunks (3 frames/chunk).
            chunk_size = len(pcm16_1s) // 10
            for idx in range(10):
                chunk = pcm16_1s[idx * chunk_size : (idx + 1) * chunk_size]
                ws.send_bytes(chunk)
                for _ in range(3):
                    received.append(ws.receive_bytes())

            ws.send_json({"type": "end"})
            done_msg = ws.receive_json()
            assert done_msg["type"] == "done"
            assert done_msg["backend"] == "deterministic_dsp"
            assert done_msg["calibration"] == "full-scale"
            assert done_msg["framesEmitted"] == 30

        assert len(received) == 30
        total_bytes = sum(len(pkt) for pkt in received)
        assert total_bytes == 30 * FRAME_PACKET_BYTES == 1_680
        assert total_bytes <= 1_700

        jaw_open_idx = ARKIT52_INDEX["jawOpen"]
        jaw_values: list[float] = []
        mouth_energy_sum: list[float] = []
        for expected_idx, pkt in enumerate(received):
            frame_idx, weights = unpack_frame(pkt)
            assert frame_idx == expected_idx
            assert weights.shape == (ARKIT_COUNT,)
            assert float(np.min(weights)) >= 0.0
            assert float(np.max(weights)) <= 1.0
            jaw_values.append(float(weights[jaw_open_idx]))
            mouth_energy_sum.append(float(np.sum(weights[list(SPEECH_MOUTH_INDICES)])))

        # Calm conversational aperture bounds (matching canonical TS AudioFaceDsp 1:1).
        assert float(np.mean(jaw_values)) > 0.25
        assert float(np.mean(jaw_values)) < 0.44
        assert float(np.max(jaw_values)) > 0.34
        assert float(np.max(jaw_values)) <= 0.48
        assert float(np.max(mouth_energy_sum)) > 0.80

        # Verify raw 52-byte framing mode yields exact 1,560 bytes/sec (1.56 KB/s) and
        # silence produces near-zero mouth energy.
        silence_1s = bytes(32_000)
        with client.websocket_connect("/v1/ws/a2f?framing=raw") as ws_raw:
            raw_ready = ws_raw.receive_json()
            assert raw_ready["type"] == "ready"
            assert raw_ready["calibration"] == "full-scale"
            ws_raw.send_bytes(silence_1s)
            raw_frames = [ws_raw.receive_bytes() for _ in range(30)]
        assert sum(len(pkt) for pkt in raw_frames) == 1_560
        silence_max = max(float(np.max(dequantize_arkit52(pkt))) for pkt in raw_frames)
        assert silence_max < 0.01


def test_ws_a2f_flush_emits_partial_tail_frame_before_done(tmp_path: Path) -> None:
    cfg = ComputeFabricConfig(endpoint=ComputeEndpoint.VPS_SELF_HOSTED, cache_dir=tmp_path)
    app = create_app(cfg)
    # 1,800 samples at 16 kHz = 3 complete 30 Hz frames (1,600 samples) + 200-sample tail.
    pcm16_partial = _generate_voiced_pcm16(duration_sec=1800 / 16_000, sample_rate=16_000)
    with TestClient(app) as client, client.websocket_connect("/v1/ws/a2f") as ws:
        ready_msg = ws.receive_json()
        assert ready_msg["type"] == "ready"
        assert ready_msg["calibration"] == "full-scale"

        ws.send_bytes(pcm16_partial)
        initial_frames = [ws.receive_bytes() for _ in range(3)]
        assert [unpack_frame(pkt)[0] for pkt in initial_frames] == [0, 1, 2]

        ws.send_json({"type": "flush"})
        tail_pkt = ws.receive_bytes()
        tail_idx, _ = unpack_frame(tail_pkt)
        assert tail_idx == 3

        done_msg = ws.receive_json()
        assert done_msg["type"] == "done"
        assert done_msg["backend"] == "deterministic_dsp"
        assert done_msg["calibration"] == "full-scale"
        assert done_msg["framesEmitted"] == 4

        # Second flush with no new audio emits no extra frames.
        ws.send_json({"type": "end"})
        end_msg = ws.receive_json()
        assert end_msg["type"] == "done"
        assert end_msg["framesEmitted"] == 4


def test_lam_stream_session_handles_odd_bytes_and_24khz_resampling() -> None:
    streamer = LamAudioStreamer()
    pcm24k_1s = _generate_voiced_pcm16(duration_sec=1.0, sample_rate=24_000)
    session = streamer.create_session(sample_rate=24_000, fps=30, framing="framed")

    # Feed with odd byte boundary split across two chunks.
    split_at = 11_111
    frames = session.feed_pcm16(pcm24k_1s[:split_at])
    frames.extend(session.feed_pcm16(pcm24k_1s[split_at:]))
    assert len(frames) == 30
    assert sum(len(pkt) for pkt in frames) == 30 * FRAME_PACKET_BYTES


def test_resample_mono_anti_aliasing_downsampling() -> None:
    src_rate = 24_000
    dst_rate = 16_000
    t = np.arange(src_rate, dtype=np.float32) / np.float32(src_rate)

    # Passband tones (1 kHz, 4 kHz) remain near unity gain.
    for freq in (1_000.0, 4_000.0):
        sig = np.sin(2.0 * np.pi * freq * t).astype(np.float32)
        out = resample_mono(sig, src_rate, dst_rate)
        assert out.size == dst_rate
        rms_in = float(np.sqrt(np.mean(sig[100:-100] ** 2)))
        rms_out = float(np.sqrt(np.mean(out[100:-100] ** 2)))
        assert abs(rms_out / rms_in - 1.0) < 0.03

    # Stopband tone above target Nyquist (10 kHz > 8 kHz) is strongly attenuated (>45 dB).
    alias_sig = np.sin(2.0 * np.pi * 10_000.0 * t).astype(np.float32)
    alias_out = resample_mono(alias_sig, src_rate, dst_rate)
    rms_in = float(np.sqrt(np.mean(alias_sig[100:-100] ** 2)))
    rms_out = float(np.sqrt(np.mean(alias_out[100:-100] ** 2)))
    assert rms_out / rms_in < 0.005


def test_deterministic_audio_a2f_phoneme_selectivity_and_mutual_exclusion() -> None:
    sr = 16_000
    n = 533 * 6
    t = np.arange(n, dtype=np.float32) / np.float32(sr)
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 1.0, n).astype(np.float32)

    def bandpass(sig: np.ndarray, lo: float, hi: float) -> np.ndarray:
        spec = np.fft.rfft(sig)
        freqs = np.fft.rfftfreq(sig.size, d=1.0 / sr)
        spec[(freqs < lo) | (freqs > hi)] = 0.0
        y = np.fft.irfft(spec, n=sig.size).astype(np.float32)
        return y / (float(np.sqrt(np.mean(y * y))) + 1e-8)

    def steady_frame(sig: np.ndarray) -> np.ndarray:
        dsp = DeterministicAudioA2F(sample_rate=sr, fps=30)
        w = np.zeros(ARKIT_COUNT, dtype=np.float32)
        for i in range(6):
            w = dsp.infer_frame(sig[i * 533 : (i + 1) * 533], dt=1.0 / 30.0)
        return w

    w_a = steady_frame(
        0.35 * np.sin(2 * np.pi * 180 * t)
        + 0.30 * np.sin(2 * np.pi * 780 * t)
        + 0.12 * np.sin(2 * np.pi * 1250 * t)
    )
    w_o = steady_frame(
        0.35 * np.sin(2 * np.pi * 180 * t)
        + 0.25 * np.sin(2 * np.pi * 480 * t)
        + 0.22 * np.sin(2 * np.pi * 820 * t)
    )
    w_u = steady_frame(
        0.35 * np.sin(2 * np.pi * 180 * t)
        + 0.30 * np.sin(2 * np.pi * 340 * t)
        + 0.06 * np.sin(2 * np.pi * 750 * t)
    )
    w_i = steady_frame(
        0.35 * np.sin(2 * np.pi * 180 * t)
        + 0.18 * np.sin(2 * np.pi * 320 * t)
        + 0.22 * np.sin(2 * np.pi * 2800 * t)
    )
    w_f = steady_frame(0.20 * bandpass(noise, 2400.0, 5800.0))
    w_m = steady_frame(0.35 * np.sin(2 * np.pi * 180 * t) + 0.05 * np.sin(2 * np.pi * 320 * t))
    w_sil = steady_frame(np.zeros(n, dtype=np.float32))

    # Open /a/ opens jaw cleanly in calm conversational range (~10-12 mm => 0.36-0.46)
    # without spurious pucker/funnel/roll DC biases, and total aperture stays <= 0.55 (~14.4 mm).
    assert 0.36 <= w_a[ARKIT52_INDEX["jawOpen"]] <= 0.46
    eff_a = (
        float(w_a[ARKIT52_INDEX["jawOpen"]])
        + 0.37 * float(w_a[ARKIT52_INDEX["mouthLowerDownLeft"]])
        + 0.37 * float(w_a[ARKIT52_INDEX["mouthUpperUpLeft"]])
        + 0.45 * float(w_a[ARKIT52_INDEX["mouthFunnel"]])
    )
    assert 0.38 <= eff_a <= 0.55
    assert w_a[ARKIT52_INDEX["mouthPucker"]] < 0.05
    assert w_a[ARKIT52_INDEX["mouthFunnel"]] < 0.05
    assert w_a[ARKIT52_INDEX["mouthRollLower"]] < 0.05

    # Rounded /o/ and /u/ exclude spread (mouthStretch / mouthSmile == 0) and cap funnel <= 0.40.
    assert 0.28 <= w_o[ARKIT52_INDEX["mouthFunnel"]] <= 0.40
    assert w_o[ARKIT52_INDEX["mouthStretchLeft"]] == 0.0
    assert w_o[ARKIT52_INDEX["mouthSmileLeft"]] == 0.0
    assert 0.38 <= w_u[ARKIT52_INDEX["mouthPucker"]] <= 0.50
    assert w_u[ARKIT52_INDEX["jawOpen"]] < 0.16
    assert w_u[ARKIT52_INDEX["mouthStretchLeft"]] == 0.0
    assert w_u[ARKIT52_INDEX["mouthSmileLeft"]] == 0.0

    # Spread /i/ excludes rounded (mouthFunnel / mouthPucker == 0).
    assert w_i[ARKIT52_INDEX["mouthStretchLeft"]] > 0.32
    assert w_i[ARKIT52_INDEX["mouthSmileLeft"]] > 0.20
    assert w_i[ARKIT52_INDEX["mouthFunnel"]] == 0.0
    assert w_i[ARKIT52_INDEX["mouthPucker"]] == 0.0

    # Labiodental /f/ tucks lower lip without opening jaw.
    assert w_f[ARKIT52_INDEX["mouthRollLower"]] > 0.30
    assert w_f[ARKIT52_INDEX["jawOpen"]] < 0.10

    # Bilabial nasal /m/ closes mouth and suppresses jawOpen.
    assert w_m[ARKIT52_INDEX["mouthClose"]] > 0.45
    assert w_m[ARKIT52_INDEX["jawOpen"]] < 0.10

    # Silence produces strictly zero weights.
    assert float(np.max(w_sil)) == 0.0

    # FPS-normalized 20/13 Hz attack/release smoothing matches across 30 vs 60 fps without snapping.
    t_step = np.arange(sr // 2, dtype=np.float32) / np.float32(sr)
    step_sig = np.where(
        t_step < 0.25,
        0.35 * np.sin(2 * np.pi * 180 * t_step) + 0.30 * np.sin(2 * np.pi * 780 * t_step),
        0.0,
    ).astype(np.float32)
    f30 = DeterministicAudioA2F(sample_rate=sr, fps=30).infer_frames(step_sig, fps=30)
    f60 = DeterministicAudioA2F(sample_rate=sr, fps=60).infer_frames(step_sig, fps=60)
    jaw30 = f30[:, ARKIT52_INDEX["jawOpen"]]
    jaw60 = f60[1::2, ARKIT52_INDEX["jawOpen"]]
    assert float(np.mean(np.abs(jaw30 - jaw60))) < 0.06
    # Verify smooth onset (no 1-frame snap to full jawOpen) and aperture ceiling across entire clip.
    assert float(jaw30[0]) < float(np.max(jaw30)) * 0.65
    eff_all = (
        f30[:, ARKIT52_INDEX["jawOpen"]]
        + 0.37 * f30[:, ARKIT52_INDEX["mouthLowerDownLeft"]]
        + 0.37 * f30[:, ARKIT52_INDEX["mouthUpperUpLeft"]]
        + 0.45 * f30[:, ARKIT52_INDEX["mouthFunnel"]]
    )
    assert float(np.max(eff_all)) <= 0.55 + 1e-5


def test_lam_stream_session_onnx_sliding_window_alignment_and_flush(tmp_path: Path) -> None:
    class _MockOnnxBackend:
        def __init__(self) -> None:
            self.call_lengths: list[int] = []

        def infer_frames(self, audio_16k: np.ndarray, *, fps: int = 30) -> np.ndarray:
            self.call_lengths.append(int(audio_16k.size))
            # Emulate lam-int8.onnx short-window NaN cliff (< 5,120 samples).
            assert audio_16k.size >= 5_120, f"Unsafe short ONNX window: {audio_16k.size}"
            num_frames = int(np.ceil(30.0 * (audio_16k.size / 16_000.0)))
            out = np.zeros((num_frames, ARKIT_COUNT), dtype=np.float32)
            # Encode per-frame RMS in jawOpen so timeline alignment can be verified directly.
            for idx in range(num_frames):
                s0 = (idx * 16_000) // 30
                s1 = min(audio_16k.size, ((idx + 1) * 16_000) // 30)
                seg = audio_16k[s0:s1]
                rms = float(np.sqrt(np.mean(seg * seg))) if seg.size > 0 else 0.0
                out[idx, ARKIT52_INDEX["jawOpen"]] = min(1.0, rms * 1.8)
            return out

    mock_backend = _MockOnnxBackend()
    streamer = LamAudioStreamer()
    streamer.onnx_backend = mock_backend  # type: ignore[assignment]
    streamer.backend_name = "onnxruntime_cpu"
    assert streamer.calibration == "lam-int8"

    # Build a 0.6 s clip where the first 0.2 s is silent and 0.2..0.6 s is a strong tone.
    sr = 16_000
    n = int(0.6 * sr) + 200  # 18 complete frames + 200-sample tail for flush()
    t = np.arange(n, dtype=np.float32) / np.float32(sr)
    sig = np.where(t >= 0.2, 0.5 * np.sin(2.0 * np.pi * 440.0 * t), 0.0).astype(np.float32)
    pcm16 = np.clip(np.rint(sig * 32767.0), -32768, 32767).astype("<i2").tobytes()

    # Stream in tiny 33 ms (533-sample) chunks!
    session = streamer.create_session(sample_rate=sr, fps=30, framing="framed")
    assert session.calibration == "lam-int8"
    assert session.backend_name == "onnxruntime_cpu"
    assert session.target_sample_rate == 16_000

    chunk_bytes = 533 * 2
    packets: list[bytes] = []
    for pos in range(0, len(pcm16), chunk_bytes):
        packets.extend(session.feed_pcm16(pcm16[pos : pos + chunk_bytes]))
    assert len(packets) == 18

    tail_packets = session.flush()
    assert len(tail_packets) == 1
    assert session.flush() == []
    packets.extend(tail_packets)

    indices = [unpack_frame(pkt)[0] for pkt in packets]
    assert indices == list(range(19))
    jaw_vals = [float(unpack_frame(pkt)[1][ARKIT52_INDEX["jawOpen"]]) for pkt in packets]

    # First 6 frames (0.0..0.2 s) must stay silent, frames 7..17 (0.23..0.6 s) must be active!
    assert max(jaw_vals[:6]) < 0.02
    assert min(jaw_vals[7:18]) > 0.50
    assert all(length >= 5_120 for length in mock_backend.call_lengths)

    # Reset clears rolling history cleanly.
    session.reset()
    assert session.emitted_frames == 0
    assert session.bytes_emitted == 0

    # Verify /v1/health reports lam-int8 calibration when ONNX backend is active.
    cfg = ComputeFabricConfig(endpoint=ComputeEndpoint.LOCAL_ONLY, cache_dir=tmp_path)
    app = create_app(cfg, lam_streamer=streamer)
    with TestClient(app) as client:
        health = client.get("/v1/health").json()
        assert health["lamBackend"] == "onnxruntime_cpu"
        assert health["lamModelLoaded"] is True
        assert health["calibration"] == "lam-int8"


_LOCAL_LAM_ONNX = Path.home() / ".cache" / "foundry-3d" / "models" / "lam-int8-v1" / "lam-int8.onnx"


@pytest.mark.skipif(not _LOCAL_LAM_ONNX.is_file(), reason="local lam-int8.onnx not installed")
def test_real_lam_int8_onnx_streaming_matches_whole_clip() -> None:
    streamer = LamAudioStreamer(model_path=_LOCAL_LAM_ONNX, threads=2)
    assert streamer.onnx_backend is not None
    assert streamer.calibration == "lam-int8"

    sr = 16_000
    t = np.arange(sr * 2, dtype=np.float32) / np.float32(sr)
    env = np.maximum(0.0, np.sin(2.0 * np.pi * 1.5 * t))
    sig = (
        env
        * (
            0.40 * np.sin(2.0 * np.pi * 180.0 * t)
            + 0.30 * np.sin(2.0 * np.pi * 750.0 * t)
            + 0.15 * np.sin(2.0 * np.pi * 1800.0 * t)
        )
    ).astype(np.float32)
    pcm16 = np.clip(np.rint(sig * 32767.0), -32768, 32767).astype("<i2").tobytes()

    whole = streamer.onnx_backend.infer_frames(sig, fps=30)
    jaw_idx = ARKIT52_INDEX["jawOpen"]
    whole_jaw_peak = float(np.max(whole[:, jaw_idx]))
    assert whole_jaw_peak > 0.05

    for chunk_ms, min_all_corr in ((33.333, 0.85), (100.0, 0.90), (200.0, 0.93)):
        chunk_bytes = round(sr * chunk_ms / 1000.0) * 2
        session = streamer.create_session(sample_rate=sr, fps=30, framing="framed")
        packets: list[bytes] = []
        for pos in range(0, len(pcm16), chunk_bytes):
            packets.extend(session.feed_pcm16(pcm16[pos : pos + chunk_bytes]))
        packets.extend(session.flush())

        unpacked = [unpack_frame(pkt) for pkt in packets]
        assert [idx for idx, _ in unpacked] == list(range(len(unpacked)))
        streamed = np.stack([w for _, w in unpacked], axis=0)
        assert int(np.sum(np.max(streamed, axis=1) == 0.0)) == 0

        n = min(streamed.shape[0], whole.shape[0])
        all_corr = float(np.corrcoef(whole[:n].ravel(), streamed[:n].ravel())[0, 1])
        peak_ratio = float(np.max(streamed[:n, jaw_idx])) / whole_jaw_peak
        assert all_corr >= min_all_corr
        assert peak_ratio >= 0.65


# ---------------------------------------------------------------------------
# 6. POST /v1/avatar/bake Deterministic Hash, Cache Hit & HTTP 422 Validation
# ---------------------------------------------------------------------------


class _TestBakeRunner:
    """Explicit test-double BakeRunner writing a tagged GLB payload."""

    def run(
        self,
        recipe: dict[str, Any],
        recipe_hash: str,
        tier: BakeTier,
        output_path: Path,
    ) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = f"{recipe['baseArchetype']}:{tier}:{recipe_hash}".encode()
        output_path.write_bytes(b"glTF" + payload)
        return output_path


def test_avatar_bake_unconfigured_returns_501(tmp_path: Path) -> None:
    cfg = ComputeFabricConfig(endpoint=ComputeEndpoint.VPS_SELF_HOSTED, cache_dir=tmp_path)
    app = create_app(cfg)
    recipe = _sample_valid_recipe()

    with TestClient(app) as client:
        resp = client.post("/v1/avatar/bake", json={"recipe": recipe, "tier": "desktop"})
        assert resp.status_code == 501
        assert resp.json()["error"] == "avatar_bake_unconfigured"

        # Invalid recipes still fail with 422 before hitting the unconfigured backend.
        legacy_version = {**recipe, "schemaVersion": "1.1.0"}
        assert client.post("/v1/avatar/bake", json=legacy_version).status_code == 422

        legacy_archetype = {**recipe, "baseArchetype": "mpfb2_anny_hm08"}
        assert client.post("/v1/avatar/bake", json=legacy_archetype).status_code == 422

        legacy_hair = {**recipe, "wearables": {**recipe["wearables"], "hair": "hair_short_bob_v1"}}
        assert client.post("/v1/avatar/bake", json=legacy_hair).status_code == 422


def test_avatar_bake_deterministic_hash_cache_hit_and_422_on_invalid(tmp_path: Path) -> None:
    bake_service = AvatarBakeService(
        cache_dir=tmp_path,
        runner=_TestBakeRunner(),
    )
    cfg = ComputeFabricConfig(endpoint=ComputeEndpoint.VPS_SELF_HOSTED, cache_dir=tmp_path)
    app = create_app(cfg, bake_service=bake_service)
    recipe = _sample_valid_recipe()
    expected_hash = compute_recipe_hash(recipe)
    assert len(expected_hash) == 64

    with TestClient(app) as client:
        # First bake: cache miss -> runs deterministic baker.
        resp1 = client.post("/v1/avatar/bake", json={"recipe": recipe, "tier": "desktop"})
        assert resp1.status_code == 200
        body1 = resp1.json()
        assert body1["recipeHash"] == expected_hash
        assert body1["cacheHit"] is False
        assert body1["tier"] == "desktop"
        assert body1["glbUrl"].endswith(f"/desktop/{expected_hash}.glb")
        assert body1["elapsedMs"] >= 0.0
        assert bake_service.bake_count == 1

        cached_glb = tmp_path / "bakes" / "desktop" / f"{expected_hash}.glb"
        assert cached_glb.is_file()
        assert cached_glb.read_bytes()[:4] == b"glTF"

        # Second bake with reordered keys -> exact same hash + cache hit!
        reordered_recipe = {k: recipe[k] for k in reversed(list(recipe.keys()))}
        resp2 = client.post("/v1/avatar/bake", json=reordered_recipe)
        assert resp2.status_code == 200
        body2 = resp2.json()
        assert body2["recipeHash"] == expected_hash
        assert body2["cacheHit"] is True
        assert body2["glbUrl"] == body1["glbUrl"]
        assert bake_service.bake_count == 1

        # Invalid recipes return HTTP 422.
        missing_required = dict(recipe)
        missing_required.pop("wearables")
        assert client.post("/v1/avatar/bake", json=missing_required).status_code == 422

        bad_range = _sample_valid_recipe()
        bad_range["proportions"]["cartoon01"] = 2.5
        assert client.post("/v1/avatar/bake", json=bad_range).status_code == 422

        bad_hex = _sample_valid_recipe()
        bad_hex["palette"]["skinHex"] = "not-a-hex-color"
        assert client.post("/v1/avatar/bake", json=bad_hex).status_code == 422

        extra_field = _sample_valid_recipe()
        extra_field["unexpectedKey"] = "nope"
        assert client.post("/v1/avatar/bake", json=extra_field).status_code == 422

        bad_tier = client.post("/v1/avatar/bake", json={"recipe": recipe, "tier": "ultra_8k"})
        assert bad_tier.status_code == 422


def test_compute_governor_factory_integration(tmp_path: Path) -> None:
    cfg = ComputeFabricConfig(endpoint=ComputeEndpoint.LOCAL_ONLY, cache_dir=tmp_path)
    gov = ComputeGovernor(cfg)
    status = gov.status()
    assert status["lane1"]["budgetMiB"] == 400.0
    assert status["lane1"]["allowedProviders"] == ["CPUExecutionProvider"]
    assert status["lane2"]["busy"] is False
    assert status["lane2"]["idleEvictSec"] == 300.0
    gov.lane1.shutdown()
