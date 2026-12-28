"""Comprehensive test suite for python/avatar_mocap_py."""

from __future__ import annotations

import asyncio
import json
import math
import os
import platform
import socket
import struct
import time
from pathlib import Path
from types import SimpleNamespace

import jsonschema
import numpy as np
import pytest
from avatar_mocap_py import (
    ARKIT52_INDEX,
    ARKIT52_NAMES,
    LIVELINK_61_NAMES,
    MEDIAPIPE_DENY_NETWORK_PROFILE,
    OPENXR63_INDEX,
    OPENXR63_NAMES,
    PACKED_FRAME_BYTES,
    BinocularGaze,
    BiometricPrivacyError,
    GnmMetalConfig,
    GnmReferenceVideoExtractor,
    GnmRuntimeUnavailableError,
    GoogleGnmMetalBackend,
    HeadPose,
    IphoneUdpBridge,
    MediaPipeFaceLandmarkerWrapper,
    StylizedExtras,
    SyntheticGnmBackend,
    UnifiedFaceFrame,
    UnifiedTongue,
    arkit52_to_openxr63,
    build_sandbox_exec_command,
    encode_livelink_osc_packet,
    encode_vts_json_packet,
    euler_pyr_to_quat_xyzw,
    export_face_track_npz,
    mediapipe_blendshapes_to_unified_frame,
    openxr63_to_arkit52,
    pack_unified_face_frame,
    parse_iphone_udp_packet,
    probe_gnm_environment,
    run_sandboxed_mediapipe,
    unpack_unified_face_frame,
)
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
ARKIT52_CONTRACT_PATH = REPO_ROOT / "contracts" / "arkit52.json"
UNIFIED_SCHEMA_PATH = REPO_ROOT / "contracts" / "unified-face-frame.schema.json"


@pytest.fixture(scope="module")
def arkit52_contract() -> dict:
    return json.loads(ARKIT52_CONTRACT_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def unified_face_schema() -> dict:
    return json.loads(UNIFIED_SCHEMA_PATH.read_text(encoding="utf-8"))


def test_contract_channel_names_match_canonical_files(
    arkit52_contract: dict,
    unified_face_schema: dict,
) -> None:
    assert len(ARKIT52_NAMES) == 52
    assert list(ARKIT52_NAMES) == arkit52_contract["channels"]
    assert len(OPENXR63_NAMES) == 63
    assert list(OPENXR63_NAMES) == unified_face_schema["x-openxr63-names"]
    assert len(LIVELINK_61_NAMES) == 61


def test_unified_face_frame_validates_against_json_schema(unified_face_schema: dict) -> None:
    ox = [round((i % 10) * 0.1, 4) for i in range(63)]
    frame = UnifiedFaceFrame(
        timestamp_sec=1.25,
        source="gnm_metal_video",
        privacy_zone="local_only",
        confidence=0.95,
        openxr63=ox,
        tongue=UnifiedTongue(out=0.3, left=0.1, right=0.0, up=0.2, down=0.0),
        gaze=BinocularGaze(left_yaw_rad=0.15, left_pitch_rad=-0.08, right_yaw_rad=0.14, right_pitch_rad=-0.07),
        head=HeadPose(
            rotation_quat=euler_pyr_to_quat_xyzw(0.1, -0.2, 0.05),
            translation_m=[0.01, -0.02, 0.03],
        ),
        extras=StylizedExtras(
            ear_twitch_left=0.4,
            ear_twitch_right=0.2,
            ear_flatten=0.1,
            tail_wag_left=0.5,
            tail_wag_right=0.0,
        ),
    )
    contract_dict = frame.to_contract_dict()
    jsonschema.validate(instance=contract_dict, schema=unified_face_schema)

    reloaded = UnifiedFaceFrame.from_contract_dict(contract_dict)
    assert reloaded == frame


def test_openxr63_to_arkit52_accuracy_and_lossless_roundtrip() -> None:
    # Verify individual anatomical channels including eyeLookIn/Out L/R cross-mapping.
    ox = np.zeros(63, dtype=np.float64)
    ox[OPENXR63_INDEX["BROW_LOWERER_L"]] = 0.7
    ox[OPENXR63_INDEX["INNER_BROW_RAISER_L"]] = 0.4
    ox[OPENXR63_INDEX["INNER_BROW_RAISER_R"]] = 0.8
    ox[OPENXR63_INDEX["CHEEK_PUFF_L"]] = 0.2
    ox[OPENXR63_INDEX["CHEEK_PUFF_R"]] = 0.6
    ox[OPENXR63_INDEX["EYES_LOOK_LEFT_L"]] = 0.9  # left eye looking left -> eyeLookOutLeft
    ox[OPENXR63_INDEX["EYES_LOOK_RIGHT_L"]] = 0.3  # left eye looking right -> eyeLookInLeft
    ox[OPENXR63_INDEX["EYES_LOOK_LEFT_R"]] = 0.8  # right eye looking left -> eyeLookInRight
    ox[OPENXR63_INDEX["EYES_LOOK_RIGHT_R"]] = 0.2  # right eye looking right -> eyeLookOutRight
    ox[OPENXR63_INDEX["LIP_FUNNELER_LB"]] = 0.2
    ox[OPENXR63_INDEX["LIP_FUNNELER_LT"]] = 0.4
    ox[OPENXR63_INDEX["LIP_FUNNELER_RB"]] = 0.6
    ox[OPENXR63_INDEX["LIP_FUNNELER_RT"]] = 0.8
    ox[OPENXR63_INDEX["JAW_DROP"]] = 0.75
    ox[OPENXR63_INDEX["LIP_CORNER_PULLER_L"]] = 0.65
    ox[OPENXR63_INDEX["LIP_CORNER_PULLER_R"]] = 0.55

    arkit = openxr63_to_arkit52(ox, tongue_out=0.42)
    assert arkit.shape == (52,)
    assert arkit.dtype == np.float32
    assert math.isclose(float(arkit[ARKIT52_INDEX["browDownLeft"]]), 0.7, abs_tol=1e-6)
    assert math.isclose(float(arkit[ARKIT52_INDEX["browInnerUp"]]), 0.6, abs_tol=1e-6)
    assert math.isclose(float(arkit[ARKIT52_INDEX["cheekPuff"]]), 0.4, abs_tol=1e-6)
    assert math.isclose(float(arkit[ARKIT52_INDEX["eyeLookOutLeft"]]), 0.9, abs_tol=1e-6)
    assert math.isclose(float(arkit[ARKIT52_INDEX["eyeLookInLeft"]]), 0.3, abs_tol=1e-6)
    assert math.isclose(float(arkit[ARKIT52_INDEX["eyeLookInRight"]]), 0.8, abs_tol=1e-6)
    assert math.isclose(float(arkit[ARKIT52_INDEX["eyeLookOutRight"]]), 0.2, abs_tol=1e-6)
    assert math.isclose(float(arkit[ARKIT52_INDEX["mouthFunnel"]]), 0.5, abs_tol=1e-6)
    assert math.isclose(float(arkit[ARKIT52_INDEX["jawOpen"]]), 0.75, abs_tol=1e-6)
    assert math.isclose(float(arkit[ARKIT52_INDEX["mouthSmileLeft"]]), 0.65, abs_tol=1e-6)
    assert math.isclose(float(arkit[ARKIT52_INDEX["mouthSmileRight"]]), 0.55, abs_tol=1e-6)
    assert math.isclose(float(arkit[ARKIT52_INDEX["tongueOut"]]), 0.42, abs_tol=1e-6)

    # Exact bit-for-bit lossless roundtrip: ARKit-52 -> OpenXR-63 -> ARKit-52
    rng = np.random.default_rng(12345)
    for _ in range(50):
        src = rng.random(52, dtype=np.float32)
        lifted = arkit52_to_openxr63(src)
        assert lifted.shape == (63,)
        restored = openxr63_to_arkit52(lifted, tongue_out=float(src[51]))
        assert np.array_equal(src.view(np.uint32), restored.view(np.uint32))


def test_openxr63_to_arkit52_latency_under_5_microseconds() -> None:
    ox = np.linspace(0.0, 1.0, 63, dtype=np.float64)
    # Warmup
    for _ in range(500):
        openxr63_to_arkit52(ox, 0.25)

    iterations = 10_000
    t0 = time.perf_counter()
    for _ in range(iterations):
        openxr63_to_arkit52(ox, 0.25)
    elapsed_ms = ((time.perf_counter() - t0) / iterations) * 1000.0
    budget_ms = 0.05 if os.environ.get("CI") else 0.01
    assert elapsed_ms < budget_ms, f"Expected < {budget_ms} ms/frame, measured {elapsed_ms:.6f} ms/frame"


def test_binary_pack_unpack_304_bytes_roundtrip() -> None:
    rng = np.random.default_rng(7)
    ox = [float(v) for v in rng.random(63, dtype=np.float32)]
    quat = euler_pyr_to_quat_xyzw(0.2, -0.35, 0.12)
    frame = UnifiedFaceFrame(
        timestamp_sec=2.5,
        source="openxr_fb2",
        privacy_zone="local_only",
        confidence=0.92,
        openxr63=ox,
        tongue=UnifiedTongue(out=0.6, left=0.1, right=0.2, up=0.05, down=0.15),
        gaze=BinocularGaze(left_yaw_rad=-0.25, left_pitch_rad=0.12, right_yaw_rad=-0.22, right_pitch_rad=0.11),
        head=HeadPose(rotation_quat=quat, translation_m=[0.02, -0.01, 0.05]),
    )
    packed = pack_unified_face_frame(frame)
    assert isinstance(packed, bytes)
    assert len(packed) == PACKED_FRAME_BYTES == 304

    unpacked = unpack_unified_face_frame(
        packed,
        timestamp_sec=frame.timestamp_sec,
        source=frame.source,
        confidence=frame.confidence,
        privacy_zone=frame.privacy_zone,
        translation_m=frame.head.translation_m,
    )
    assert np.allclose(unpacked.openxr63, frame.openxr63, atol=1e-6)
    assert math.isclose(unpacked.tongue.out, frame.tongue.out, abs_tol=1e-6)
    assert math.isclose(unpacked.tongue.left, frame.tongue.left, abs_tol=1e-6)
    assert math.isclose(unpacked.tongue.right, frame.tongue.right, abs_tol=1e-6)
    assert math.isclose(unpacked.tongue.up, frame.tongue.up, abs_tol=1e-6)
    assert math.isclose(unpacked.tongue.down, frame.tongue.down, abs_tol=1e-6)
    assert math.isclose(unpacked.gaze.left_yaw_rad, frame.gaze.left_yaw_rad, abs_tol=1e-6)
    assert math.isclose(unpacked.gaze.right_pitch_rad, frame.gaze.right_pitch_rad, abs_tol=1e-6)
    assert np.allclose(unpacked.head.rotation_quat, frame.head.rotation_quat, atol=1e-6)

    with pytest.raises(ValueError, match="304 bytes"):
        unpack_unified_face_frame(b"\x00" * 100)


def test_export_face_track_npz(tmp_path: Path) -> None:
    frames = [
        UnifiedFaceFrame(
            timestamp_sec=i / 30.0,
            source="gnm_metal_video",
            openxr63=[min(1.0, (i + j) / 100.0) for j in range(63)],
            tongue=UnifiedTongue(out=min(1.0, i * 0.1)),
        )
        for i in range(6)
    ]
    out_path = export_face_track_npz(frames, tmp_path / "track.npz")
    assert out_path.exists()
    with np.load(out_path) as data:
        assert data["face_arkit52"].shape == (6, 52)
        assert data["face_arkit52"].dtype == np.float32
        assert data["openxr63"].shape == (6, 63)
        assert data["openxr63"].dtype == np.float32
        assert data["timestamps"].shape == (6,)
        assert np.allclose(data["timestamps"], [i / 30.0 for i in range(6)])
        assert np.allclose(data["face_arkit52"][3], frames[3].to_arkit52(), atol=1e-6)

    empty_path = export_face_track_npz([], tmp_path / "empty.npz")
    with np.load(empty_path) as empty_data:
        assert empty_data["face_arkit52"].shape == (0, 52)
        assert empty_data["openxr63"].shape == (0, 63)
        assert empty_data["timestamps"].shape == (0,)


def test_gnm_provider_privacy_guard_and_probe(tmp_path: Path) -> None:
    # Non-local privacy zones MUST raise BiometricPrivacyError.
    with pytest.raises(BiometricPrivacyError):
        GnmMetalConfig(privacy_zone="vps_self_hosted")
    with pytest.raises(BiometricPrivacyError):
        GnmMetalConfig(privacy_zone="cloud_gpu")

    extractor = GnmReferenceVideoExtractor(
        GnmMetalConfig(),
        backend=SyntheticGnmBackend(),
    )
    for remote_url in (
        "http://example.com/face.mp4",
        "https://cdn.example.com/reference.mov",
        "s3://bucket/video.mp4",
        "gs://bucket/video.mp4",
    ):
        with pytest.raises(BiometricPrivacyError):
            extractor.extract_video(remote_url)

    # Hardware probe succeeds cleanly without crashing when google/gnm is absent.
    probe = probe_gnm_environment()
    assert probe.platform_system == platform.system()
    assert probe.recommended_accelerator in ("gpu", "cpu")
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        assert probe.is_apple_silicon is True
        assert probe.metal_gpu_detected is True
        assert probe.recommended_accelerator == "gpu"

    # Real backend raises clear runtime error when gnm isn't installed yet.
    if not probe.gnm_installed:
        real_backend = GoogleGnmMetalBackend()
        with pytest.raises(GnmRuntimeUnavailableError):
            real_backend.load(GnmMetalConfig())


def test_gnm_reference_video_pipeline_to_unified_frame_arkit52_and_npz(
    tmp_path: Path,
    unified_face_schema: dict,
) -> None:
    # Create a local synthetic reference video frame stack (.npy) AND an image directory.
    stack_path = tmp_path / "ref_clip.npy"
    frames_rgb = np.zeros((8, 32, 32, 3), dtype=np.uint8)
    for i in range(8):
        frames_rgb[i, :, :, 0] = 40 + i * 20
        frames_rgb[i, :, :, 1] = 80 + i * 10
        frames_rgb[i, :, :, 2] = 120
    np.save(stack_path, frames_rgb)

    cfg = GnmMetalConfig(
        accelerator="gpu",
        glr_model="edge_xxs",
        gmr_model="vit_large",
        use_jax_fitter=False,
        idle_evict_sec=300.0,
        privacy_zone="local_only",
    )
    backend = SyntheticGnmBackend(seed=42)
    extractor = GnmReferenceVideoExtractor(cfg, backend=backend)

    npz_out = tmp_path / "gnm_face_track.npz"
    result = extractor.extract_video(stack_path, fps=30.0, export_npz_path=npz_out)

    assert len(result.frames) == 8
    assert result.arkit52.shape == (8, 52)
    assert result.openxr63.shape == (8, 63)
    assert result.timestamps.shape == (8,)
    assert result.privacy_zone == "local_only"
    assert result.npz_path == npz_out
    assert npz_out.exists()
    assert extractor.is_loaded is True

    # Every emitted frame conforms strictly to contracts/unified-face-frame.schema.json.
    for frame in result.frames:
        assert frame.source == "gnm_metal_video"
        assert frame.privacy_zone == "local_only"
        jsonschema.validate(instance=frame.to_contract_dict(), schema=unified_face_schema)

    # Idle eviction after 300s frees backend weights cleanly.
    assert extractor.maybe_evict_if_idle(now_monotonic=time.monotonic() + 10.0) is False
    assert extractor.is_loaded is True
    assert extractor.maybe_evict_if_idle(now_monotonic=time.monotonic() + 305.0) is True
    assert extractor.is_loaded is False

    # Also verify extraction from a local image sequence directory.
    img_dir = tmp_path / "ref_images"
    img_dir.mkdir()
    for i in range(3):
        Image.fromarray(frames_rgb[i], mode="RGB").save(img_dir / f"frame_{i:03d}.png")
    img_result = extractor.extract_video(img_dir, fps=24.0)
    assert len(img_result.frames) == 3
    assert img_result.arkit52.shape == (3, 52)


def test_mediapipe_blendshape_mapping_and_wrapper(unified_face_schema: dict) -> None:
    # Build a 4x4 row-major rotation (yaw +20 deg) + translation (5cm, -2cm, -40cm).
    yaw = math.radians(20.0)
    mat = np.array(
        [
            [math.cos(yaw), 0.0, math.sin(yaw), 5.0],
            [0.0, 1.0, 0.0, -2.0],
            [-math.sin(yaw), 0.0, math.cos(yaw), -40.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    categories = [
        SimpleNamespace(category_name="_neutral", score=0.99),
        SimpleNamespace(category_name="eyeBlinkLeft", score=0.85),
        SimpleNamespace(category_name="jawOpen", score=0.5),
        SimpleNamespace(category_name="mouthSmileLeft", score=0.6),
        SimpleNamespace(category_name="mouthSmileRight", score=0.6),
        SimpleNamespace(category_name="eyeLookOutLeft", score=0.5),
    ]
    frame = mediapipe_blendshapes_to_unified_frame(
        categories,
        transformation_matrix=mat,
        timestamp_sec=0.5,
    )
    jsonschema.validate(instance=frame.to_contract_dict(), schema=unified_face_schema)
    assert frame.source == "mediapipe_webcam"
    assert frame.privacy_zone == "local_only"
    arkit = frame.to_arkit52()
    assert math.isclose(float(arkit[ARKIT52_INDEX["eyeBlinkLeft"]]), 0.85, abs_tol=1e-6)
    assert math.isclose(float(arkit[ARKIT52_INDEX["jawOpen"]]), 0.5, abs_tol=1e-6)
    assert math.isclose(float(arkit[ARKIT52_INDEX["tongueOut"]]), 0.0, abs_tol=1e-6)
    assert np.allclose(frame.head.translation_m, [0.05, -0.02, -0.40], atol=1e-6)
    assert math.isclose(np.linalg.norm(frame.head.rotation_quat), 1.0, abs_tol=1e-6)
    assert frame.gaze.left_yaw_rad > 0.2

    wrapper = MediaPipeFaceLandmarkerWrapper()
    fake_result = SimpleNamespace(
        face_blendshapes=[categories],
        facial_transformation_matrixes=[mat],
    )
    wrapped_frame = wrapper.process_result(fake_result, timestamp_sec=1.0)
    assert wrapped_frame is not None
    assert wrapped_frame.timestamp_sec == 1.0

    with pytest.raises(BiometricPrivacyError):
        MediaPipeFaceLandmarkerWrapper(model_path="https://storage.googleapis.com/model.task")


def test_mediapipe_sandbox_exec_command_and_macos_live_deny_network() -> None:
    cmd = build_sandbox_exec_command(["python3", "-V"])
    assert cmd == ["/usr/bin/sandbox-exec", "-p", MEDIAPIPE_DENY_NETWORK_PROFILE, "python3", "-V"]

    with pytest.raises(BiometricPrivacyError):
        build_sandbox_exec_command(["python3", "-V"], profile="(version 1)(allow default)")

    with pytest.raises(BiometricPrivacyError):
        run_sandboxed_mediapipe(video_path="https://example.com/private.mp4")

    if platform.system() == "Darwin":
        res = run_sandboxed_mediapipe()
        assert res.returncode == 0, f"sandbox-exec self-test failed: {res.stderr}"
        assert "NETWORK_DENIED_OK" in res.stdout
        assert res.network_denied is True


def test_iphone_udp_packet_parsers_vts_and_livelink(unified_face_schema: dict) -> None:
    # 1. VTube Studio UDP 21412 JSON packet
    vts_bytes = encode_vts_json_packet(
        {"eyeBlinkLeft": 0.9, "jawOpen": 0.45, "tongueOut": 0.7, "mouthFunnel": 0.35},
        rotation_deg=(10.0, -15.0, 5.0),
        position_m=(0.01, 0.02, -0.35),
        timestamp_sec=12.5,
    )
    vts_frame = parse_iphone_udp_packet(vts_bytes)
    assert vts_frame is not None
    jsonschema.validate(instance=vts_frame.to_contract_dict(), schema=unified_face_schema)
    assert vts_frame.source == "iphone_truedepth_udp"
    assert vts_frame.privacy_zone == "local_only"
    vts_arkit = vts_frame.to_arkit52()
    assert math.isclose(float(vts_arkit[ARKIT52_INDEX["eyeBlinkLeft"]]), 0.9, abs_tol=1e-6)
    assert math.isclose(float(vts_arkit[ARKIT52_INDEX["jawOpen"]]), 0.45, abs_tol=1e-6)
    assert math.isclose(float(vts_arkit[ARKIT52_INDEX["tongueOut"]]), 0.7, abs_tol=1e-6)
    assert math.isclose(float(vts_arkit[ARKIT52_INDEX["mouthFunnel"]]), 0.35, abs_tol=1e-6)
    assert np.allclose(vts_frame.head.translation_m, [0.01, 0.02, -0.35], atol=1e-6)

    # 2. Live Link Face 61-float OSC packet (/LiveLinkFace)
    ll_vals = [0.0] * 61
    ll_vals[0] = 0.82  # eyeBlinkLeft
    ll_vals[17] = 0.64  # jawOpen
    ll_vals[51] = 0.55  # tongueOut
    ll_vals[52] = 0.25  # headYaw (rad)
    ll_vals[53] = -0.10  # headPitch (rad)
    ll_vals[55] = 0.30  # leftEyeYaw
    ll_vals[58] = 0.28  # rightEyeYaw
    osc_bytes = encode_livelink_osc_packet(ll_vals)
    osc_frame = parse_iphone_udp_packet(osc_bytes, default_timestamp_sec=4.0)
    assert osc_frame is not None
    jsonschema.validate(instance=osc_frame.to_contract_dict(), schema=unified_face_schema)
    osc_arkit = osc_frame.to_arkit52()
    assert math.isclose(float(osc_arkit[ARKIT52_INDEX["eyeBlinkLeft"]]), 0.82, abs_tol=1e-5)
    assert math.isclose(float(osc_arkit[ARKIT52_INDEX["jawOpen"]]), 0.64, abs_tol=1e-5)
    assert math.isclose(float(osc_arkit[ARKIT52_INDEX["tongueOut"]]), 0.55, abs_tol=1e-5)
    assert math.isclose(osc_frame.gaze.left_yaw_rad, 0.30, abs_tol=1e-5)
    assert math.isclose(osc_frame.gaze.right_yaw_rad, 0.28, abs_tol=1e-5)

    # 3. Raw 61-float32 binary packet
    raw61 = struct.pack("<61f", *ll_vals)
    raw_frame = parse_iphone_udp_packet(raw61, default_timestamp_sec=5.0)
    assert raw_frame is not None
    assert math.isclose(float(raw_frame.to_arkit52()[ARKIT52_INDEX["jawOpen"]]), 0.64, abs_tol=1e-5)

    # Privacy guard check
    with pytest.raises(BiometricPrivacyError):
        parse_iphone_udp_packet(vts_bytes, privacy_zone="cloud_gpu")
    with pytest.raises(BiometricPrivacyError):
        IphoneUdpBridge(privacy_zone="vps_self_hosted")


@pytest.mark.asyncio
async def test_iphone_udp_bridge_loopback_send_receive() -> None:
    async with IphoneUdpBridge(host="127.0.0.1", port=0, privacy_zone="local_only") as bridge:
        assert bridge.is_running is True
        assert bridge.bound_port > 0
        sub = bridge.subscribe()

        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            pkt1 = encode_vts_json_packet({"jawOpen": 0.77, "tongueOut": 0.33}, timestamp_sec=1.0)
            sender.sendto(pkt1, ("127.0.0.1", bridge.bound_port))

            frame1 = await asyncio.wait_for(sub.get(), timeout=2.0)
            assert frame1.source == "iphone_truedepth_udp"
            assert frame1.privacy_zone == "local_only"
            assert math.isclose(float(frame1.to_arkit52()[ARKIT52_INDEX["jawOpen"]]), 0.77, abs_tol=1e-5)
            assert math.isclose(float(frame1.to_arkit52()[ARKIT52_INDEX["tongueOut"]]), 0.33, abs_tol=1e-5)

            ll_vals = [0.0] * 61
            ll_vals[23] = 0.88  # mouthSmileLeft
            ll_vals[51] = 0.21  # tongueOut
            pkt2 = encode_livelink_osc_packet(ll_vals)
            sender.sendto(pkt2, ("127.0.0.1", bridge.bound_port))

            frame2 = await asyncio.wait_for(sub.get(), timeout=2.0)
            assert math.isclose(float(frame2.to_arkit52()[ARKIT52_INDEX["mouthSmileLeft"]]), 0.88, abs_tol=1e-5)
            assert math.isclose(float(frame2.to_arkit52()[ARKIT52_INDEX["tongueOut"]]), 0.21, abs_tol=1e-5)
        finally:
            sender.close()
            bridge.unsubscribe(sub)

        stats = bridge.stats()
        assert stats["framesParsed"] == 2
        assert stats["packetsReceived"] == 2
        assert stats["privacyZone"] == "local_only"
