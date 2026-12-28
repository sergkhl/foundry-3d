import { execFileSync, spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  ARKIT52_INDEX,
  ARKIT52_NAMES,
  BiometricPrivacyError,
  IphoneUdpClient,
  MediaPipeWebAdapter,
  OPENXR63_INDEX,
  OPENXR63_NAMES,
  PACKED_UNIFIED_FACE_FRAME_BYTES,
  PACKED_UNIFIED_FACE_FRAME_FLOATS,
  type WebSocketLike,
  type WebSocketMessageEventLike,
  arkit52ToOpenxr63,
  createNeutralUnifiedFaceFrame,
  decodeIphoneStreamMessage,
  eulerPyrToQuatXyzw,
  mediaPipeResultToUnifiedFaceFrame,
  openxr63ToArkit52,
  packUnifiedFaceFrame,
  packUnifiedFaceFrameBytes,
  unpackUnifiedFaceFrame,
} from "../index.js";

const THIS_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(THIS_DIR, "../../../..");

function readJson(relPath: string): Record<string, unknown> {
  return JSON.parse(readFileSync(path.join(REPO_ROOT, relPath), "utf8")) as Record<string, unknown>;
}

describe("UnifiedFaceFrame & OpenXR-63 -> ARKit-52", () => {
  it("matches canonical contracts/arkit52.json and unified-face-frame.schema.json names", () => {
    const arkitContract = readJson("contracts/arkit52.json");
    const unifiedSchema = readJson("contracts/unified-face-frame.schema.json");
    expect(ARKIT52_NAMES).toHaveLength(52);
    expect([...ARKIT52_NAMES]).toEqual(arkitContract.channels);
    expect(OPENXR63_NAMES).toHaveLength(63);
    expect([...OPENXR63_NAMES]).toEqual(unifiedSchema["x-openxr63-names"]);
  });

  it("projects OpenXR-63 + tongueOut accurately and round-trips ARKit-52 losslessly", () => {
    const ox = new Float64Array(63);
    ox[OPENXR63_INDEX.BROW_LOWERER_L] = 0.7;
    ox[OPENXR63_INDEX.INNER_BROW_RAISER_L] = 0.4;
    ox[OPENXR63_INDEX.INNER_BROW_RAISER_R] = 0.8;
    ox[OPENXR63_INDEX.CHEEK_PUFF_L] = 0.2;
    ox[OPENXR63_INDEX.CHEEK_PUFF_R] = 0.6;
    ox[OPENXR63_INDEX.EYES_LOOK_LEFT_L] = 0.9;
    ox[OPENXR63_INDEX.EYES_LOOK_RIGHT_L] = 0.3;
    ox[OPENXR63_INDEX.EYES_LOOK_LEFT_R] = 0.8;
    ox[OPENXR63_INDEX.EYES_LOOK_RIGHT_R] = 0.2;
    ox[OPENXR63_INDEX.LIP_FUNNELER_LB] = 0.2;
    ox[OPENXR63_INDEX.LIP_FUNNELER_LT] = 0.4;
    ox[OPENXR63_INDEX.LIP_FUNNELER_RB] = 0.6;
    ox[OPENXR63_INDEX.LIP_FUNNELER_RT] = 0.8;
    ox[OPENXR63_INDEX.JAW_DROP] = 0.75;

    const arkit = openxr63ToArkit52(ox, 0.42);
    expect(arkit).toBeInstanceOf(Float32Array);
    expect(arkit).toHaveLength(52);
    expect(arkit[ARKIT52_INDEX.browDownLeft]).toBeCloseTo(0.7, 6);
    expect(arkit[ARKIT52_INDEX.browInnerUp]).toBeCloseTo(0.6, 6);
    expect(arkit[ARKIT52_INDEX.cheekPuff]).toBeCloseTo(0.4, 6);
    expect(arkit[ARKIT52_INDEX.eyeLookOutLeft]).toBeCloseTo(0.9, 6);
    expect(arkit[ARKIT52_INDEX.eyeLookInLeft]).toBeCloseTo(0.3, 6);
    expect(arkit[ARKIT52_INDEX.eyeLookInRight]).toBeCloseTo(0.8, 6);
    expect(arkit[ARKIT52_INDEX.eyeLookOutRight]).toBeCloseTo(0.2, 6);
    expect(arkit[ARKIT52_INDEX.mouthFunnel]).toBeCloseTo(0.5, 6);
    expect(arkit[ARKIT52_INDEX.jawOpen]).toBeCloseTo(0.75, 6);
    expect(arkit[ARKIT52_INDEX.tongueOut]).toBeCloseTo(0.42, 6);

    // Exact bit-for-bit round-trip: ARKit-52 -> OpenXR-63 -> ARKit-52
    const src = new Float32Array(52);
    for (let i = 0; i < 52; i++) {
      src[i] = ((i * 37 + 11) % 100) / 100;
    }
    const lifted = arkit52ToOpenxr63(src);
    const restored = openxr63ToArkit52(lifted, src[51] ?? 0);
    expect(Array.from(new Uint32Array(restored.buffer))).toEqual(
      Array.from(new Uint32Array(src.buffer)),
    );
  });

  const HAS_UV = spawnSync("uv", ["--version"], { stdio: "ignore" }).status === 0;
  it.skipIf(!HAS_UV)("is bit-identical to Python avatar_mocap_py.openxr63_to_arkit52 and 304-byte pack layout", () => {
    // Deterministic tricky float vector exercising all 63 channels + 4-way mouthFunnel + tongueOut.
    const ox = Array.from({ length: 63 }, (_, i) => ((i * 7919 + 104729) % 100000) / 100000);
    const tongueOut = 0.6180339;
    const tsArkit = openxr63ToArkit52(ox, tongueOut);
    const tsArkitBits = Array.from(new Uint32Array(tsArkit.buffer));

    const frame = createNeutralUnifiedFaceFrame({
      timestampSec: 1.5,
      source: "gnm_metal_video",
      privacyZone: "local_only",
      openxr63: ox,
      tongue: { out: tongueOut, left: 0.11, right: 0.22, up: 0.33, down: 0.44 },
      gaze: { leftYawRad: 0.15, leftPitchRad: -0.05, rightYawRad: 0.14, rightPitchRad: -0.04 },
      head: { rotationQuat: eulerPyrToQuatXyzw(0.12, -0.25, 0.08), translationM: [0, 0, 0] },
    });
    const tsBytesHex = Buffer.from(packUnifiedFaceFrameBytes(frame)).toString("hex");

    const pyScript = [
      "import json, sys",
      "import numpy as np",
      "from avatar_mocap_py import UnifiedFaceFrame, UnifiedTongue, BinocularGaze, HeadPose, openxr63_to_arkit52, pack_unified_face_frame",
      "payload = json.loads(sys.stdin.read())",
      "arkit = openxr63_to_arkit52(payload['ox'], payload['tongue_out'])",
      "frame = UnifiedFaceFrame(openxr63=payload['ox'], tongue=UnifiedTongue(**payload['tongue']), gaze=BinocularGaze(**payload['gaze']), head=HeadPose(rotation_quat=payload['quat']))",
      "packed = pack_unified_face_frame(frame)",
      "print(json.dumps({'bits': arkit.view(np.uint32).tolist(), 'hex': packed.hex()}))",
    ].join("\n");

    const stdout = execFileSync("uv", ["run", "--package", "foundry-avatar-mocap-py", "python", "-c", pyScript], {
      cwd: REPO_ROOT,
      input: JSON.stringify({
        ox,
        tongue_out: tongueOut,
        tongue: frame.tongue,
        gaze: {
          left_yaw_rad: frame.gaze.leftYawRad,
          left_pitch_rad: frame.gaze.leftPitchRad,
          right_yaw_rad: frame.gaze.rightYawRad,
          right_pitch_rad: frame.gaze.rightPitchRad,
        },
        quat: frame.head.rotationQuat,
      }),
      encoding: "utf8",
    });

    const pyResult = JSON.parse(stdout) as { bits: number[]; hex: string };
    expect(tsArkitBits).toEqual(pyResult.bits);
    expect(tsBytesHex).toEqual(pyResult.hex);
  });

  it("packs and unpacks 304 bytes (Float32Array(76)) cleanly", () => {
    const ox = Array.from({ length: 63 }, (_, i) => ((i * 13) % 100) / 100);
    const frame = createNeutralUnifiedFaceFrame({
      timestampSec: 3.25,
      source: "openxr_android",
      confidence: 0.91,
      openxr63: ox,
      tongue: { out: 0.5, left: 0.1, right: 0.2, up: 0.3, down: 0.4 },
      gaze: { leftYawRad: -0.2, leftPitchRad: 0.1, rightYawRad: -0.18, rightPitchRad: 0.09 },
      head: { rotationQuat: eulerPyrToQuatXyzw(0.2, 0.3, -0.1), translationM: [0.02, 0.01, -0.03] },
    });

    const packedFloats = packUnifiedFaceFrame(frame);
    expect(packedFloats).toBeInstanceOf(Float32Array);
    expect(packedFloats.length).toBe(PACKED_UNIFIED_FACE_FRAME_FLOATS);
    expect(packedFloats.byteLength).toBe(PACKED_UNIFIED_FACE_FRAME_BYTES);

    const packedBytes = packUnifiedFaceFrameBytes(frame);
    expect(packedBytes.byteLength).toBe(304);

    const unpackedFromFloats = unpackUnifiedFaceFrame(packedFloats, {
      timestampSec: frame.timestampSec,
      source: frame.source,
      confidence: frame.confidence,
      translationM: frame.head.translationM,
    });
    const unpackedFromBytes = unpackUnifiedFaceFrame(packedBytes, {
      timestampSec: frame.timestampSec,
      source: frame.source,
      confidence: frame.confidence,
      translationM: frame.head.translationM,
    });

    for (const unpacked of [unpackedFromFloats, unpackedFromBytes]) {
      for (let i = 0; i < 63; i++) {
        expect(unpacked.openxr63[i]).toBeCloseTo(ox[i] ?? 0, 5);
      }
      expect(unpacked.tongue.out).toBeCloseTo(0.5, 6);
      expect(unpacked.tongue.down).toBeCloseTo(0.4, 6);
      expect(unpacked.gaze.leftYawRad).toBeCloseTo(-0.2, 6);
      expect(unpacked.head.rotationQuat[3]).toBeCloseTo(frame.head.rotationQuat[3], 6);
    }

    expect(() => unpackUnifiedFaceFrame(new Uint8Array(128))).toThrow(RangeError);
  });

  it("projects OpenXR-63 -> ARKit-52 in strictly < 0.005 ms/frame", () => {
    const ox = new Float32Array(63);
    for (let i = 0; i < 63; i++) ox[i] = i / 62;
    const out = new Float32Array(52);

    // Warmup JIT
    for (let i = 0; i < 5_000; i++) {
      openxr63ToArkit52(ox, 0.25, out);
    }

    const iterations = 100_000;
    const t0 = performance.now();
    for (let i = 0; i < iterations; i++) {
      openxr63ToArkit52(ox, 0.25, out);
    }
    const avgMs = (performance.now() - t0) / iterations;
    expect(avgMs).toBeLessThan(0.005);
  });
});

describe("MediaPipeWebAdapter", () => {
  it("converts FaceLandmarkerResult blendshapes + column-major 4x4 matrix into UnifiedFaceFrame", () => {
    const yaw = (20 * Math.PI) / 180;
    const cy = Math.cos(yaw);
    const sy = Math.sin(yaw);
    // Column-major 4x4 matrix matching MediaPipe JS MatrixData (translation: 5cm, -2cm, -40cm)
    const colMajor = new Float32Array([
      cy, 0, -sy, 0,
      0, 1, 0, 0,
      sy, 0, cy, 0,
      5, -2, -40, 1,
    ]);

    const result = {
      faceBlendshapes: [
        {
          categories: [
            { categoryName: "_neutral", score: 0.99 },
            { categoryName: "eyeBlinkLeft", score: 0.85 },
            { categoryName: "jawOpen", score: 0.5 },
            { categoryName: "mouthSmileLeft", score: 0.6 },
            { categoryName: "eyeLookOutLeft", score: 0.5 },
          ],
        },
      ],
      facialTransformationMatrixes: [{ rows: 4, columns: 4, data: colMajor }],
    };

    const frame = mediaPipeResultToUnifiedFaceFrame(result, { timestampSec: 1.25 });
    expect(frame).not.toBeNull();
    if (!frame) return;

    expect(frame.source).toBe("mediapipe_webcam");
    expect(frame.privacyZone).toBe("local_only");
    expect(frame.timestampSec).toBe(1.25);

    const arkit = openxr63ToArkit52(frame.openxr63, frame.tongue.out);
    expect(arkit[ARKIT52_INDEX.eyeBlinkLeft]).toBeCloseTo(0.85, 6);
    expect(arkit[ARKIT52_INDEX.jawOpen]).toBeCloseTo(0.5, 6);
    expect(arkit[ARKIT52_INDEX.mouthSmileLeft]).toBeCloseTo(0.6, 6);
    expect(arkit[ARKIT52_INDEX.tongueOut]).toBe(0);

    expect(frame.head.translationM[0]).toBeCloseTo(0.05, 6);
    expect(frame.head.translationM[1]).toBeCloseTo(-0.02, 6);
    expect(frame.head.translationM[2]).toBeCloseTo(-0.4, 6);
    const [qx, qy, qz, qw] = frame.head.rotationQuat;
    expect(Math.hypot(qx, qy, qz, qw)).toBeCloseTo(1, 6);
    expect(frame.gaze.leftYawRad).toBeGreaterThan(0.2);

    const adapter = new MediaPipeWebAdapter({ returnNeutralOnMissing: true });
    const missing = adapter.convert({ faceBlendshapes: [] }, 2.0);
    expect(missing?.confidence).toBe(0);
    expect(adapter.processedFrames).toBe(1);
  });
});

describe("IphoneUdpClient & stream decoder", () => {
  it("decodes 304-byte binary, canonical JSON, VTS JSON, and Live Link 61-float streams", () => {
    // 1. 304-byte compact binary frame
    const sourceFrame = createNeutralUnifiedFaceFrame({
      source: "iphone_truedepth_udp",
      openxr63: Array.from({ length: 63 }, (_, i) => (i === OPENXR63_INDEX.JAW_DROP ? 0.72 : 0)),
      tongue: { out: 0.44, left: 0, right: 0, up: 0, down: 0 },
    });
    const decodedBin = decodeIphoneStreamMessage(packUnifiedFaceFrameBytes(sourceFrame), {
      timestampSec: 0.5,
    });
    expect(decodedBin).not.toBeNull();
    expect(decodedBin?.source).toBe("iphone_truedepth_udp");
    expect(
      openxr63ToArkit52(decodedBin!.openxr63, decodedBin!.tongue.out)[ARKIT52_INDEX.jawOpen],
    ).toBeCloseTo(0.72, 5);
    expect(decodedBin?.tongue.out).toBeCloseTo(0.44, 5);

    // 2. VTube Studio UDP 21412 JSON payload
    const vtsJson = JSON.stringify({
      Timestamp: 42.5,
      FaceFound: true,
      Rotation: { x: 5, y: -10, z: 2 },
      Position: { x: 0.01, y: -0.02, z: -0.3 },
      BlendShapes: [
        { k: "eyeBlinkRight", v: 0.88 },
        { k: "tongueOut", v: 0.65 },
      ],
    });
    const decodedVts = decodeIphoneStreamMessage(vtsJson);
    expect(decodedVts).not.toBeNull();
    const vtsArkit = openxr63ToArkit52(decodedVts!.openxr63, decodedVts!.tongue.out);
    expect(vtsArkit[ARKIT52_INDEX.eyeBlinkRight]).toBeCloseTo(0.88, 5);
    expect(vtsArkit[ARKIT52_INDEX.tongueOut]).toBeCloseTo(0.65, 5);

    // 3. Live Link Face 61-float JSON payload
    const ll61 = new Array<number>(61).fill(0);
    ll61[17] = 0.66; // jawOpen
    ll61[51] = 0.31; // tongueOut
    ll61[55] = 0.25; // leftEyeYaw
    const decodedLl = decodeIphoneStreamMessage(JSON.stringify({ blendshapes: ll61, timestampSec: 7.0 }));
    expect(decodedLl).not.toBeNull();
    expect(
      openxr63ToArkit52(decodedLl!.openxr63, decodedLl!.tongue.out)[ARKIT52_INDEX.jawOpen],
    ).toBeCloseTo(0.66, 5);
    expect(decodedLl?.gaze.leftYawRad).toBeCloseTo(0.25, 5);
  });

  it("enforces local_only privacy guard and streams frames via WebSocket", () => {
    expect(
      () => new IphoneUdpClient({ url: "wss://remote.example.com/mocap", privacyZone: "local_only" }),
    ).toThrow(BiometricPrivacyError);
    expect(
      () => new IphoneUdpClient({ url: "ws://127.0.0.1:8790/v1/mocap/iphone", privacyZone: "cloud_gpu" }),
    ).toThrow(BiometricPrivacyError);

    let mockSocket: WebSocketLike | null = null;
    const states: string[] = [];
    const received: number[] = [];

    const client = new IphoneUdpClient({
      url: "ws://127.0.0.1:8790/v1/mocap/iphone",
      webSocketFactory: () => {
        mockSocket = {
          onopen: null,
          onclose: null,
          onerror: null,
          onmessage: null,
          close: () => {
            mockSocket?.onclose?.({});
          },
        };
        return mockSocket;
      },
      onStateChange: (s) => states.push(s),
    });

    const unsub = client.subscribe((f) => {
      received.push(openxr63ToArkit52(f.openxr63, f.tongue.out)[ARKIT52_INDEX.jawOpen] ?? 0);
    });

    client.connect();
    mockSocket!.onopen?.({});

    const frame = createNeutralUnifiedFaceFrame({
      source: "iphone_truedepth_udp",
      openxr63: Array.from({ length: 63 }, (_, i) => (i === OPENXR63_INDEX.JAW_DROP ? 0.81 : 0)),
    });
    const binEvent: WebSocketMessageEventLike = { data: packUnifiedFaceFrameBytes(frame) };
    mockSocket!.onmessage?.(binEvent);
    mockSocket!.onmessage?.({ data: JSON.stringify(frame) });

    expect(states).toEqual(["connecting", "connected"]);
    expect(received).toHaveLength(2);
    expect(received[0]).toBeCloseTo(0.81, 5);
    expect(received[1]).toBeCloseTo(0.81, 5);
    expect(client.getStats().framesDecoded).toBe(2);

    unsub();
    client.disconnect();
    expect(client.getStats().state).toBe("disconnected");
  });
});
