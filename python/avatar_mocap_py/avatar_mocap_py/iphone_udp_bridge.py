"""Live Link Face & iPhone TrueDepth UDP 21412 packet parser and async local UDP listener.

Converts incoming local TrueDepth ARKit-52 / Live Link Face 61-channel packets into canonical
``UnifiedFaceFrame`` streams on ``127.0.0.1:21412`` under strict ``privacy_zone="local_only"``.
"""

from __future__ import annotations

import asyncio
import json
import math
import struct
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from types import TracebackType
from typing import Any, Self

import numpy as np

from .unified_face_frame import (
    ARKIT52_INDEX,
    ARKIT52_LOWER_INDEX,
    GAZE_LIMIT_RAD,
    BinocularGaze,
    BiometricPrivacyError,
    HeadPose,
    UnifiedFaceFrame,
    arkit52_to_unified_frame,
    derive_gaze_from_arkit52,
    euler_pyr_to_quat_xyzw,
    validate_local_privacy_zone,
)

__all__ = [
    "DEFAULT_IPHONE_UDP_HOST",
    "DEFAULT_IPHONE_UDP_PORT",
    "LIVELINK_61_NAMES",
    "LIVELINK_ARKIT52_ORDER",
    "BiometricPrivacyError",
    "IphoneUdpBridge",
    "encode_livelink_osc_packet",
    "encode_vts_json_packet",
    "parse_iphone_udp_packet",
]

DEFAULT_IPHONE_UDP_HOST = "127.0.0.1"
DEFAULT_IPHONE_UDP_PORT = 21412
MAX_UDP_DATAGRAM_BYTES = 65536
SUBSCRIBER_QUEUE_SIZE = 8

# Unreal Live Link Face / Apple ARFaceAnchor 52-blendshape canonical order (indices 0..51).
LIVELINK_ARKIT52_ORDER: tuple[str, ...] = (
    "eyeBlinkLeft",
    "eyeLookDownLeft",
    "eyeLookInLeft",
    "eyeLookOutLeft",
    "eyeLookUpLeft",
    "eyeSquintLeft",
    "eyeWideLeft",
    "eyeBlinkRight",
    "eyeLookDownRight",
    "eyeLookInRight",
    "eyeLookOutRight",
    "eyeLookUpRight",
    "eyeSquintRight",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawRight",
    "jawOpen",
    "mouthClose",
    "mouthFunnel",
    "mouthPucker",
    "mouthLeft",
    "mouthRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
)

LIVELINK_EXTRA_9_NAMES: tuple[str, ...] = (
    "headYaw",
    "headPitch",
    "headRoll",
    "leftEyeYaw",
    "leftEyePitch",
    "leftEyeRoll",
    "rightEyeYaw",
    "rightEyePitch",
    "rightEyeRoll",
)

LIVELINK_61_NAMES: tuple[str, ...] = LIVELINK_ARKIT52_ORDER + LIVELINK_EXTRA_9_NAMES

_LIVELINK_TO_ARKIT52_IDX: tuple[int, ...] = tuple(ARKIT52_INDEX[name] for name in LIVELINK_ARKIT52_ORDER)


def _clamp(value: float, lo: float, hi: float) -> float:
    if not math.isfinite(value):
        return lo
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def _finite_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    f = float(value)
    return f if math.isfinite(f) else default


def _vec3_from_any(raw: Any) -> tuple[float, float, float]:
    if isinstance(raw, Mapping):
        return (
            _finite_float(raw.get("x", raw.get("X", 0.0))),
            _finite_float(raw.get("y", raw.get("Y", 0.0))),
            _finite_float(raw.get("z", raw.get("Z", 0.0))),
        )
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)) and len(raw) >= 3:
        return (_finite_float(raw[0]), _finite_float(raw[1]), _finite_float(raw[2]))
    return (0.0, 0.0, 0.0)


def _livelink_floats_to_frame(
    values: Sequence[float],
    *,
    timestamp_sec: float,
    order: str = "livelink",
    confidence: float = 1.0,
) -> UnifiedFaceFrame:
    """Convert 52 or 61 Live Link Face floats into a canonical UnifiedFaceFrame."""
    n = len(values)
    if n not in (52, 61):
        raise ValueError(f"Expected 52 or 61 Live Link Face values, got {n}")

    arkit = np.zeros(52, dtype=np.float32)
    if order == "arkit52":
        for idx in range(52):
            arkit[idx] = _clamp(float(values[idx]), 0.0, 1.0)
    else:
        for src_idx, dst_idx in enumerate(_LIVELINK_TO_ARKIT52_IDX):
            arkit[dst_idx] = _clamp(float(values[src_idx]), 0.0, 1.0)

    if n == 61:
        head_yaw = _finite_float(values[52])
        head_pitch = _finite_float(values[53])
        head_roll = _finite_float(values[54])
        head = HeadPose(rotation_quat=euler_pyr_to_quat_xyzw(head_pitch, head_yaw, head_roll))
        gaze = BinocularGaze(
            left_yaw_rad=_clamp(_finite_float(values[55]), -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
            left_pitch_rad=_clamp(_finite_float(values[56]), -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
            right_yaw_rad=_clamp(_finite_float(values[58]), -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
            right_pitch_rad=_clamp(_finite_float(values[59]), -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
        )
    else:
        head = HeadPose()
        gaze = derive_gaze_from_arkit52(arkit)

    return arkit52_to_unified_frame(
        arkit,
        timestamp_sec=timestamp_sec,
        source="iphone_truedepth_udp",
        confidence=confidence,
        privacy_zone="local_only",
        head=head,
        gaze=gaze,
    )


def _pad4(length: int) -> int:
    return (4 - (length % 4)) % 4


def _read_osc_string(buf: bytes, offset: int) -> tuple[str, int] | None:
    end = buf.find(b"\x00", offset)
    if end == -1:
        return None
    text = buf[offset:end].decode("utf-8", errors="strict")
    next_offset = end + 1 + _pad4(end - offset + 1)
    if next_offset > len(buf):
        return None
    return text, next_offset


def _parse_osc_livelink(datagram: bytes, *, timestamp_sec: float) -> UnifiedFaceFrame | None:
    """Parse an OSC UDP packet carrying 52 or 61 float32 Live Link Face blendshapes."""
    addr_res = _read_osc_string(datagram, 0)
    if addr_res is None:
        return None
    address, offset = addr_res
    if not address.startswith("/"):
        return None
    tags_res = _read_osc_string(datagram, offset)
    if tags_res is None:
        return None
    type_tags, offset = tags_res
    if not type_tags.startswith(","):
        return None

    floats: list[float] = []
    for tag in type_tags[1:]:
        if tag == "f":
            if offset + 4 > len(datagram):
                return None
            floats.append(struct.unpack_from(">f", datagram, offset)[0])
            offset += 4
        elif tag == "i":
            if offset + 4 > len(datagram):
                return None
            offset += 4
        elif tag == "s":
            str_res = _read_osc_string(datagram, offset)
            if str_res is None:
                return None
            _, offset = str_res
        elif tag == "d":
            if offset + 8 > len(datagram):
                return None
            floats.append(struct.unpack_from(">d", datagram, offset)[0])
            offset += 8
        else:
            return None

    if len(floats) in (52, 61):
        return _livelink_floats_to_frame(floats, timestamp_sec=timestamp_sec, order="livelink")
    return None


def _parse_json_packet(datagram: bytes, *, default_timestamp_sec: float) -> UnifiedFaceFrame | None:
    """Parse VTube Studio UDP 21412 JSON or Live Link Face JSON datagrams."""
    try:
        data = json.loads(datagram.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None

    # Canonical UnifiedFaceFrame JSON passthrough (enforces local_only).
    if data.get("schemaVersion") == "1.0.0" and isinstance(data.get("openxr63"), list):
        frame = UnifiedFaceFrame.from_contract_dict(data)
        validate_local_privacy_zone(frame.privacy_zone, context="iPhone UDP packet")
        return frame

    raw_ts = data.get("Timestamp", data.get("timestampSec", data.get("timestamp")))
    if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool) and math.isfinite(raw_ts) and raw_ts >= 0:
        ts_val = float(raw_ts)
        timestamp_sec = ts_val / 1000.0 if ts_val > 1e11 else ts_val
    else:
        timestamp_sec = default_timestamp_sec

    face_found_raw = data.get("FaceFound", data.get("faceFound", True))
    face_found = bool(face_found_raw)
    confidence = 1.0 if face_found else 0.0

    # Direct 52/61 float array JSON format.
    raw_bs = data.get("BlendShapes", data.get("blendShapes", data.get("blendshapes")))
    if isinstance(raw_bs, list) and len(raw_bs) in (52, 61) and all(isinstance(v, (int, float)) for v in raw_bs):
        order = str(data.get("order", "livelink" if len(raw_bs) == 61 else "arkit52"))
        return _livelink_floats_to_frame(raw_bs, timestamp_sec=timestamp_sec, order=order, confidence=confidence)

    if not any(
        key in data
        for key in ("FaceFound", "faceFound", "BlendShapes", "blendShapes", "blendshapes", "Rotation", "Position")
    ):
        return None

    arkit = np.zeros(52, dtype=np.float32)
    extra_angles: dict[str, float] = {}

    if isinstance(raw_bs, list):
        for entry in raw_bs:
            if not isinstance(entry, Mapping):
                continue
            key = entry.get("k", entry.get("name"))
            val = entry.get("v", entry.get("score"))
            if not isinstance(key, str):
                continue
            idx = ARKIT52_INDEX.get(key, ARKIT52_LOWER_INDEX.get(key.lower()))
            if idx is not None:
                arkit[idx] = _clamp(_finite_float(val), 0.0, 1.0)
            else:
                extra_angles[key.lower()] = _finite_float(val)
    elif isinstance(raw_bs, Mapping):
        for key, val in raw_bs.items():
            if not isinstance(key, str):
                continue
            idx = ARKIT52_INDEX.get(key, ARKIT52_LOWER_INDEX.get(key.lower()))
            if idx is not None:
                arkit[idx] = _clamp(_finite_float(val), 0.0, 1.0)
            else:
                extra_angles[key.lower()] = _finite_float(val)

    rot_raw = data.get("Rotation", data.get("rotation"))
    if rot_raw is not None:
        pitch_deg, yaw_deg, roll_deg = _vec3_from_any(rot_raw)
        quat = euler_pyr_to_quat_xyzw(
            math.radians(pitch_deg),
            math.radians(yaw_deg),
            math.radians(roll_deg),
        )
    elif "headyaw" in extra_angles or "headpitch" in extra_angles or "headroll" in extra_angles:
        quat = euler_pyr_to_quat_xyzw(
            extra_angles.get("headpitch", 0.0),
            extra_angles.get("headyaw", 0.0),
            extra_angles.get("headroll", 0.0),
        )
    else:
        quat = [0.0, 0.0, 0.0, 1.0]

    pos_x, pos_y, pos_z = _vec3_from_any(data.get("Position", data.get("position")))
    head = HeadPose(rotation_quat=quat, translation_m=[pos_x, pos_y, pos_z])

    if "lefteyeyaw" in extra_angles or "righteyeyaw" in extra_angles:
        gaze = BinocularGaze(
            left_yaw_rad=_clamp(extra_angles.get("lefteyeyaw", 0.0), -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
            left_pitch_rad=_clamp(extra_angles.get("lefteyepitch", 0.0), -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
            right_yaw_rad=_clamp(extra_angles.get("righteyeyaw", 0.0), -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
            right_pitch_rad=_clamp(extra_angles.get("righteyepitch", 0.0), -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
        )
    else:
        gaze = derive_gaze_from_arkit52(arkit)

    return arkit52_to_unified_frame(
        arkit,
        timestamp_sec=timestamp_sec,
        source="iphone_truedepth_udp",
        confidence=confidence,
        privacy_zone="local_only",
        head=head,
        gaze=gaze,
    )


def parse_iphone_udp_packet(
    datagram: bytes,
    *,
    privacy_zone: str = "local_only",
    default_timestamp_sec: float | None = None,
) -> UnifiedFaceFrame | None:
    """Parse a Live Link Face (52/61) or VTube Studio iOS UDP 21412 packet into a UnifiedFaceFrame."""
    validate_local_privacy_zone(privacy_zone, context="parse_iphone_udp_packet")
    if not datagram or len(datagram) > MAX_UDP_DATAGRAM_BYTES:
        return None
    ts = time.time() if default_timestamp_sec is None else max(0.0, float(default_timestamp_sec))

    # 1. JSON (VTube Studio UDP 21412 or Live Link JSON)
    if datagram[0:1] == b"{":
        return _parse_json_packet(datagram, default_timestamp_sec=ts)

    # 2. OSC packet (/LiveLinkFace, /W, etc.)
    if datagram[0:1] == b"/":
        return _parse_osc_livelink(datagram, timestamp_sec=ts)

    # 3. Raw packed little-endian 52 or 61 float32 Live Link Face payload
    if len(datagram) == 61 * 4:
        values = struct.unpack("<61f", datagram)
        return _livelink_floats_to_frame(values, timestamp_sec=ts, order="livelink")
    if len(datagram) == 52 * 4:
        values = struct.unpack("<52f", datagram)
        return _livelink_floats_to_frame(values, timestamp_sec=ts, order="livelink")

    return None


def _encode_osc_string(text: str) -> bytes:
    raw = text.encode("utf-8") + b"\x00"
    return raw + (b"\x00" * _pad4(len(raw)))


def encode_livelink_osc_packet(
    values: Sequence[float],
    *,
    address: str = "/LiveLinkFace",
) -> bytes:
    """Encode 52 or 61 Live Link Face floats into a standard OSC UDP packet."""
    if len(values) not in (52, 61):
        raise ValueError(f"Expected 52 or 61 Live Link Face values, got {len(values)}")
    type_tags = "," + ("f" * len(values))
    body = struct.pack(f">{len(values)}f", *(float(v) for v in values))
    return _encode_osc_string(address) + _encode_osc_string(type_tags) + body


def encode_vts_json_packet(
    blendshapes: Mapping[str, float],
    *,
    rotation_deg: Sequence[float] = (0.0, 0.0, 0.0),
    position_m: Sequence[float] = (0.0, 0.0, 0.0),
    timestamp_sec: float | None = None,
    face_found: bool = True,
) -> bytes:
    """Encode an ARKit blendshape dict + head pose into a VTube Studio UDP 21412 JSON datagram."""
    payload: dict[str, Any] = {
        "Timestamp": round(time.time() if timestamp_sec is None else float(timestamp_sec), 6),
        "FaceFound": bool(face_found),
        "Rotation": {"x": float(rotation_deg[0]), "y": float(rotation_deg[1]), "z": float(rotation_deg[2])},
        "Position": {"x": float(position_m[0]), "y": float(position_m[1]), "z": float(position_m[2])},
        "BlendShapes": [{"k": k, "v": float(v)} for k, v in blendshapes.items()],
    }
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


class _IphoneDatagramProtocol(asyncio.DatagramProtocol):
    def __init__(self, bridge: IphoneUdpBridge) -> None:
        self._bridge = bridge

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        self._bridge._handle_datagram(data, addr)

    def error_received(self, exc: Exception) -> None:
        self._bridge._handle_error(exc)


class IphoneUdpBridge:
    """Async local UDP listener (default 127.0.0.1:21412, privacy_zone='local_only')."""

    def __init__(
        self,
        *,
        host: str = DEFAULT_IPHONE_UDP_HOST,
        port: int = DEFAULT_IPHONE_UDP_PORT,
        privacy_zone: str = "local_only",
        on_frame: Callable[[UnifiedFaceFrame], None] | None = None,
    ) -> None:
        validate_local_privacy_zone(privacy_zone, context="IphoneUdpBridge")
        if not (0 <= port <= 65535):
            raise ValueError(f"UDP port must be in 0..65535, got {port!r}")
        self._host = host
        self._port = port
        self._privacy_zone = "local_only"
        self._on_frame = on_frame
        self._transport: asyncio.DatagramTransport | None = None
        self._subscribers: set[asyncio.Queue[UnifiedFaceFrame]] = set()
        self._latest_frame: UnifiedFaceFrame | None = None
        self._packets_received = 0
        self._packets_invalid = 0
        self._frames_parsed = 0
        self._last_error: str | None = None

    @property
    def host(self) -> str:
        return self._host

    @property
    def bound_port(self) -> int:
        if self._transport is None:
            return self._port
        sockname = self._transport.get_extra_info("sockname")
        return int(sockname[1]) if sockname else self._port

    @property
    def is_running(self) -> bool:
        return self._transport is not None and not self._transport.is_closing()

    @property
    def latest_frame(self) -> UnifiedFaceFrame | None:
        return self._latest_frame

    def stats(self) -> dict[str, Any]:
        return {
            "host": self._host,
            "port": self.bound_port,
            "running": self.is_running,
            "privacyZone": self._privacy_zone,
            "packetsReceived": self._packets_received,
            "packetsInvalid": self._packets_invalid,
            "framesParsed": self._frames_parsed,
            "lastError": self._last_error,
        }

    def subscribe(self, *, maxsize: int = SUBSCRIBER_QUEUE_SIZE) -> asyncio.Queue[UnifiedFaceFrame]:
        queue: asyncio.Queue[UnifiedFaceFrame] = asyncio.Queue(maxsize=maxsize)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[UnifiedFaceFrame]) -> None:
        self._subscribers.discard(queue)

    async def start(self) -> int:
        if self.is_running:
            return self.bound_port
        loop = asyncio.get_running_loop()
        transport, _ = await loop.create_datagram_endpoint(
            lambda: _IphoneDatagramProtocol(self),
            local_addr=(self._host, self._port),
        )
        self._transport = transport
        return self.bound_port

    async def stop(self) -> None:
        transport = self._transport
        self._transport = None
        if transport is not None:
            transport.close()

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.stop()

    def _handle_datagram(self, data: bytes, _addr: tuple[str, int]) -> None:
        self._packets_received += 1
        frame = parse_iphone_udp_packet(data, privacy_zone=self._privacy_zone)
        if frame is None:
            self._packets_invalid += 1
            return
        self._frames_parsed += 1
        self._latest_frame = frame
        if self._on_frame is not None:
            self._on_frame(frame)
        for queue in list(self._subscribers):
            if queue.full():
                with suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            with suppress(asyncio.QueueFull):
                queue.put_nowait(frame)

    def _handle_error(self, exc: Exception) -> None:
        self._last_error = str(exc)
