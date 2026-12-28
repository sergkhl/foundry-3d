/**
 * WebSocket / JSON / binary client consuming local iPhone TrueDepth / Live Link Face frames
 * from iphone_udp_bridge.py or ComputeFabric into canonical UnifiedFaceFrame streams.
 */

import {
  ARKIT52_INDEX,
  ARKIT52_LOWER_INDEX,
  type BinocularGaze,
  BiometricPrivacyError,
  GAZE_LIMIT_RAD,
  type HeadPose,
  PACKED_UNIFIED_FACE_FRAME_BYTES,
  PACKED_UNIFIED_FACE_FRAME_FLOATS,
  type PrivacyZone,
  type UnifiedFaceFrame,
  UNIFIED_FACE_FRAME_SCHEMA_VERSION,
  type UnpackFrameMeta,
  arkit52ToOpenxr63,
  clamp,
  deriveGazeFromArkit52,
  eulerPyrToQuatXyzw,
  unpackUnifiedFaceFrame,
} from "./unifiedFaceFrame.js";

export const DEFAULT_IPHONE_WS_URL = "ws://127.0.0.1:8790/v1/mocap/iphone";

// Unreal Live Link Face / ARFaceAnchor 52-channel order matching iphone_udp_bridge.py.
export const LIVELINK_ARKIT52_ORDER = [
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
] as const;

const LIVELINK_TO_ARKIT52_IDX: readonly number[] = LIVELINK_ARKIT52_ORDER.map(
  (name) => ARKIT52_INDEX[name],
);

const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "::1", "[::1]"]);

export type IphoneClientState = "disconnected" | "connecting" | "connected" | "error";

export interface WebSocketMessageEventLike {
  readonly data: string | ArrayBuffer | ArrayBufferView;
}

export interface WebSocketLike {
  binaryType?: string;
  readonly readyState?: number;
  onopen: ((event: unknown) => void) | null;
  onclose: ((event: unknown) => void) | null;
  onerror: ((event: unknown) => void) | null;
  onmessage: ((event: WebSocketMessageEventLike) => void) | null;
  close(code?: number, reason?: string): void;
}

export interface IphoneUdpClientOptions {
  url?: string;
  privacyZone?: PrivacyZone;
  webSocketFactory?: (url: string) => WebSocketLike;
  onFrame?: (frame: UnifiedFaceFrame) => void;
  onStateChange?: (state: IphoneClientState) => void;
  onError?: (error: Error) => void;
}

export interface IphoneClientStats {
  state: IphoneClientState;
  url: string;
  privacyZone: PrivacyZone;
  messagesReceived: number;
  framesDecoded: number;
  messagesDropped: number;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function finiteNumber(value: unknown, fallback = 0): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function parseVec3(raw: unknown): [number, number, number] {
  if (Array.isArray(raw) && raw.length >= 3) {
    return [finiteNumber(raw[0]), finiteNumber(raw[1]), finiteNumber(raw[2])];
  }
  if (isRecord(raw)) {
    return [
      finiteNumber(raw.x ?? raw.X),
      finiteNumber(raw.y ?? raw.Y),
      finiteNumber(raw.z ?? raw.Z),
    ];
  }
  return [0, 0, 0];
}

export function assertLocalOnlyUrl(url: string, privacyZone: PrivacyZone): void {
  if (privacyZone !== "local_only") {
    throw new BiometricPrivacyError(
      `IphoneUdpClient requires privacyZone='local_only', got '${privacyZone}'`,
    );
  }
  let parsed: URL;
  try {
    parsed = new URL(url);
  } catch {
    throw new BiometricPrivacyError(`Invalid local endpoint URL: '${url}'`);
  }
  if (!LOOPBACK_HOSTS.has(parsed.hostname.toLowerCase())) {
    throw new BiometricPrivacyError(
      `IphoneUdpClient blocks non-loopback endpoint '${url}' under privacyZone='local_only'`,
    );
  }
}

function liveLinkArrayToFrame(
  values: readonly number[],
  order: "livelink" | "arkit52",
  timestampSec: number,
  confidence: number,
): UnifiedFaceFrame | null {
  if (values.length !== 52 && values.length !== 61) return null;
  const arkit = new Float32Array(52);
  if (order === "arkit52") {
    for (let i = 0; i < 52; i++) arkit[i] = clamp(values[i] ?? 0, 0, 1);
  } else {
    for (let src = 0; src < 52; src++) {
      const dst = LIVELINK_TO_ARKIT52_IDX[src];
      if (dst !== undefined) arkit[dst] = clamp(values[src] ?? 0, 0, 1);
    }
  }

  let head: HeadPose = { rotationQuat: [0, 0, 0, 1], translationM: [0, 0, 0] };
  let gaze: BinocularGaze;
  if (values.length === 61) {
    const headYaw = finiteNumber(values[52]);
    const headPitch = finiteNumber(values[53]);
    const headRoll = finiteNumber(values[54]);
    head = {
      rotationQuat: eulerPyrToQuatXyzw(headPitch, headYaw, headRoll),
      translationM: [0, 0, 0],
    };
    gaze = {
      leftYawRad: clamp(finiteNumber(values[55]), -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
      leftPitchRad: clamp(finiteNumber(values[56]), -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
      rightYawRad: clamp(finiteNumber(values[58]), -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
      rightPitchRad: clamp(finiteNumber(values[59]), -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
    };
  } else {
    gaze = deriveGazeFromArkit52(arkit);
  }

  const ox = arkit52ToOpenxr63(arkit);
  return {
    schemaVersion: UNIFIED_FACE_FRAME_SCHEMA_VERSION,
    timestampSec: Math.max(0, timestampSec),
    source: "iphone_truedepth_udp",
    privacyZone: "local_only",
    confidence: clamp(confidence, 0, 1),
    openxr63: Array.from(ox),
    tongue: { out: clamp(arkit[51] ?? 0, 0, 1), left: 0, right: 0, up: 0, down: 0 },
    gaze,
    head,
    extras: { earTwitchLeft: 0, earTwitchRight: 0, earFlatten: 0, tailWagLeft: 0, tailWagRight: 0 },
  };
}

function decodeJsonObject(obj: Record<string, unknown>, meta: UnpackFrameMeta): UnifiedFaceFrame | null {
  // 1. Canonical UnifiedFaceFrame JSON
  if (
    obj.schemaVersion === UNIFIED_FACE_FRAME_SCHEMA_VERSION &&
    Array.isArray(obj.openxr63) &&
    obj.openxr63.length === 63 &&
    isRecord(obj.tongue) &&
    isRecord(obj.gaze) &&
    isRecord(obj.head)
  ) {
    const privacyZone = (typeof obj.privacyZone === "string" ? obj.privacyZone : "local_only") as PrivacyZone;
    if (privacyZone !== "local_only") {
      throw new BiometricPrivacyError(
        `Refusing non-local frame with privacyZone='${privacyZone}' on local iPhone stream`,
      );
    }
    const rotRaw = Array.isArray(obj.head.rotationQuat) ? obj.head.rotationQuat : [0, 0, 0, 1];
    const transRaw = Array.isArray(obj.head.translationM) ? obj.head.translationM : [0, 0, 0];
    const extrasRaw = isRecord(obj.extras) ? obj.extras : {};
    return {
      schemaVersion: UNIFIED_FACE_FRAME_SCHEMA_VERSION,
      timestampSec: Math.max(0, finiteNumber(obj.timestampSec, meta.timestampSec ?? 0)),
      source:
        typeof obj.source === "string"
          ? (obj.source as UnifiedFaceFrame["source"])
          : (meta.source ?? "iphone_truedepth_udp"),
      privacyZone: "local_only",
      confidence: clamp(finiteNumber(obj.confidence, meta.confidence ?? 1), 0, 1),
      openxr63: obj.openxr63.map((v) => clamp(finiteNumber(v), 0, 1)),
      tongue: {
        out: clamp(finiteNumber(obj.tongue.out), 0, 1),
        left: clamp(finiteNumber(obj.tongue.left), 0, 1),
        right: clamp(finiteNumber(obj.tongue.right), 0, 1),
        up: clamp(finiteNumber(obj.tongue.up), 0, 1),
        down: clamp(finiteNumber(obj.tongue.down), 0, 1),
      },
      gaze: {
        leftYawRad: clamp(finiteNumber(obj.gaze.leftYawRad), -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
        leftPitchRad: clamp(finiteNumber(obj.gaze.leftPitchRad), -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
        rightYawRad: clamp(finiteNumber(obj.gaze.rightYawRad), -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
        rightPitchRad: clamp(finiteNumber(obj.gaze.rightPitchRad), -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
      },
      head: {
        rotationQuat: [
          finiteNumber(rotRaw[0], 0),
          finiteNumber(rotRaw[1], 0),
          finiteNumber(rotRaw[2], 0),
          finiteNumber(rotRaw[3], 1),
        ],
        translationM: [
          finiteNumber(transRaw[0], 0),
          finiteNumber(transRaw[1], 0),
          finiteNumber(transRaw[2], 0),
        ],
      },
      extras: {
        earTwitchLeft: clamp(finiteNumber(extrasRaw.earTwitchLeft), 0, 1),
        earTwitchRight: clamp(finiteNumber(extrasRaw.earTwitchRight), 0, 1),
        earFlatten: clamp(finiteNumber(extrasRaw.earFlatten), 0, 1),
        tailWagLeft: clamp(finiteNumber(extrasRaw.tailWagLeft), 0, 1),
        tailWagRight: clamp(finiteNumber(extrasRaw.tailWagRight), 0, 1),
      },
    };
  }

  const rawTs = obj.Timestamp ?? obj.timestampSec ?? obj.t ?? meta.timestampSec ?? 0;
  const tsNum = finiteNumber(rawTs, 0);
  const timestampSec = tsNum > 1e11 ? tsNum / 1000 : Math.max(0, tsNum);
  const faceFound = obj.FaceFound !== undefined ? Boolean(obj.FaceFound) : obj.faceFound !== undefined ? Boolean(obj.faceFound) : true;
  const confidence = faceFound ? 1 : 0;

  // 2. Bridge JSON ({ arkit: number[52], rotation: [p,y,r], position: [x,y,z] })
  if (Array.isArray(obj.arkit) && obj.arkit.length === 52) {
    const arkit = new Float32Array(52);
    for (let i = 0; i < 52; i++) arkit[i] = clamp(finiteNumber(obj.arkit[i]), 0, 1);
    const [pitchDeg, yawDeg, rollDeg] = parseVec3(obj.rotation ?? obj.Rotation);
    const pos = parseVec3(obj.position ?? obj.Position);
    const degToRad = Math.PI / 180;
    const ox = arkit52ToOpenxr63(arkit);
    return {
      schemaVersion: UNIFIED_FACE_FRAME_SCHEMA_VERSION,
      timestampSec,
      source: "iphone_truedepth_udp",
      privacyZone: "local_only",
      confidence,
      openxr63: Array.from(ox),
      tongue: { out: clamp(arkit[51] ?? 0, 0, 1), left: 0, right: 0, up: 0, down: 0 },
      gaze: deriveGazeFromArkit52(arkit),
      head: {
        rotationQuat: eulerPyrToQuatXyzw(pitchDeg * degToRad, yawDeg * degToRad, rollDeg * degToRad),
        translationM: pos,
      },
      extras: { earTwitchLeft: 0, earTwitchRight: 0, earFlatten: 0, tailWagLeft: 0, tailWagRight: 0 },
    };
  }

  // 3. Live Link Face numeric array JSON ({ blendshapes: number[52 | 61] })
  const rawBs = obj.BlendShapes ?? obj.blendShapes ?? obj.blendshapes;
  if (
    Array.isArray(rawBs) &&
    (rawBs.length === 52 || rawBs.length === 61) &&
    rawBs.every((v) => typeof v === "number")
  ) {
    const order = obj.order === "arkit52" ? "arkit52" : rawBs.length === 61 ? "livelink" : "arkit52";
    return liveLinkArrayToFrame(rawBs as number[], order, timestampSec, confidence);
  }

  // 4. VTube Studio UDP 21412 JSON ({ BlendShapes: [{k, v}] | {name: v}, Rotation, Position })
  if (rawBs !== undefined || obj.Rotation !== undefined || obj.Position !== undefined) {
    const arkit = new Float32Array(52);
    if (Array.isArray(rawBs)) {
      for (const item of rawBs) {
        if (!isRecord(item)) continue;
        const key = typeof item.k === "string" ? item.k : typeof item.name === "string" ? item.name : null;
        if (!key) continue;
        const exactIdx = (ARKIT52_INDEX as Record<string, number | undefined>)[key];
        const idx = exactIdx ?? ARKIT52_LOWER_INDEX[key.toLowerCase()];
        if (idx !== undefined) arkit[idx] = clamp(finiteNumber(item.v ?? item.score), 0, 1);
      }
    } else if (isRecord(rawBs)) {
      for (const [key, val] of Object.entries(rawBs)) {
        const exactIdx = (ARKIT52_INDEX as Record<string, number | undefined>)[key];
        const idx = exactIdx ?? ARKIT52_LOWER_INDEX[key.toLowerCase()];
        if (idx !== undefined) arkit[idx] = clamp(finiteNumber(val), 0, 1);
      }
    }
    const [pitchDeg, yawDeg, rollDeg] = parseVec3(obj.Rotation ?? obj.rotation);
    const pos = parseVec3(obj.Position ?? obj.position);
    const degToRad = Math.PI / 180;
    const ox = arkit52ToOpenxr63(arkit);
    return {
      schemaVersion: UNIFIED_FACE_FRAME_SCHEMA_VERSION,
      timestampSec,
      source: "iphone_truedepth_udp",
      privacyZone: "local_only",
      confidence,
      openxr63: Array.from(ox),
      tongue: { out: clamp(arkit[51] ?? 0, 0, 1), left: 0, right: 0, up: 0, down: 0 },
      gaze: deriveGazeFromArkit52(arkit),
      head: {
        rotationQuat: eulerPyrToQuatXyzw(pitchDeg * degToRad, yawDeg * degToRad, rollDeg * degToRad),
        translationM: pos,
      },
      extras: { earTwitchLeft: 0, earTwitchRight: 0, earFlatten: 0, tailWagLeft: 0, tailWagRight: 0 },
    };
  }

  return null;
}

/**
 * Decode a binary (304-byte compact frame) or JSON (UnifiedFaceFrame / VTS / Live Link / bridge)
 * payload from iphone_udp_bridge.py or ComputeFabric into a canonical UnifiedFaceFrame.
 */
export function decodeIphoneStreamMessage(
  payload: string | ArrayBuffer | ArrayBufferView | Record<string, unknown>,
  meta: UnpackFrameMeta = {},
): UnifiedFaceFrame | null {
  if (payload instanceof Float32Array) {
    if (payload.length !== PACKED_UNIFIED_FACE_FRAME_FLOATS) return null;
    return unpackUnifiedFaceFrame(payload, {
      source: "iphone_truedepth_udp",
      privacyZone: "local_only",
      ...meta,
    });
  }
  if (payload instanceof ArrayBuffer || ArrayBuffer.isView(payload)) {
    const byteLength = payload.byteLength;
    if (byteLength === PACKED_UNIFIED_FACE_FRAME_BYTES) {
      return unpackUnifiedFaceFrame(payload, {
        source: "iphone_truedepth_udp",
        privacyZone: "local_only",
        ...meta,
      });
    }
    return null;
  }

  if (typeof payload === "string") {
    let parsed: unknown;
    try {
      parsed = JSON.parse(payload);
    } catch {
      return null;
    }
    if (Array.isArray(parsed) && (parsed.length === 52 || parsed.length === 61)) {
      return liveLinkArrayToFrame(
        parsed.map((v) => finiteNumber(v)),
        parsed.length === 61 ? "livelink" : "arkit52",
        meta.timestampSec ?? 0,
        meta.confidence ?? 1,
      );
    }
    if (isRecord(parsed)) {
      return decodeJsonObject(parsed, meta);
    }
    return null;
  }

  if (isRecord(payload)) {
    return decodeJsonObject(payload, meta);
  }
  return null;
}

/** Local-only WebSocket / message stream client for iPhone TrueDepth / ComputeFabric mocap. */
export class IphoneUdpClient {
  private readonly url: string;
  private readonly privacyZone: PrivacyZone;
  private readonly webSocketFactory?: (url: string) => WebSocketLike;
  private readonly listeners = new Set<(frame: UnifiedFaceFrame) => void>();
  private readonly onStateChange?: (state: IphoneClientState) => void;
  private readonly onError?: (error: Error) => void;

  private socket: WebSocketLike | null = null;
  private state: IphoneClientState = "disconnected";
  private latestFrame: UnifiedFaceFrame | null = null;
  private messagesReceived = 0;
  private framesDecoded = 0;
  private messagesDropped = 0;

  constructor(options: IphoneUdpClientOptions = {}) {
    this.url = options.url ?? DEFAULT_IPHONE_WS_URL;
    this.privacyZone = options.privacyZone ?? "local_only";
    assertLocalOnlyUrl(this.url, this.privacyZone);
    this.webSocketFactory = options.webSocketFactory;
    this.onStateChange = options.onStateChange;
    this.onError = options.onError;
    if (options.onFrame) {
      this.listeners.add(options.onFrame);
    }
  }

  private setState(next: IphoneClientState): void {
    if (this.state === next) return;
    this.state = next;
    this.onStateChange?.(next);
  }

  connect(): void {
    if (this.socket) return;
    assertLocalOnlyUrl(this.url, this.privacyZone);
    this.setState("connecting");

    const factory =
      this.webSocketFactory ??
      ((targetUrl: string): WebSocketLike => {
        if (typeof globalThis.WebSocket !== "function") {
          throw new Error("Global WebSocket is unavailable; pass webSocketFactory");
        }
        return new globalThis.WebSocket(targetUrl) as unknown as WebSocketLike;
      });

    const ws = factory(this.url);
    ws.binaryType = "arraybuffer";
    ws.onopen = () => {
      this.setState("connected");
    };
    ws.onclose = () => {
      this.socket = null;
      this.setState("disconnected");
    };
    ws.onerror = (event) => {
      const err = event instanceof Error ? event : new Error("iPhone UDP bridge WebSocket error");
      this.setState("error");
      this.onError?.(err);
    };
    ws.onmessage = (event) => {
      this.ingestMessage(event.data);
    };
    this.socket = ws;
  }

  disconnect(): void {
    const ws = this.socket;
    this.socket = null;
    if (ws) {
      ws.onopen = null;
      ws.onclose = null;
      ws.onerror = null;
      ws.onmessage = null;
      ws.close();
    }
    this.setState("disconnected");
  }

  subscribe(listener: (frame: UnifiedFaceFrame) => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  ingestMessage(
    payload: string | ArrayBuffer | ArrayBufferView | Record<string, unknown>,
    meta: UnpackFrameMeta = {},
  ): UnifiedFaceFrame | null {
    this.messagesReceived += 1;
    let frame: UnifiedFaceFrame | null;
    try {
      frame = decodeIphoneStreamMessage(payload, meta);
    } catch (err) {
      this.messagesDropped += 1;
      const error = err instanceof Error ? err : new Error(String(err));
      this.onError?.(error);
      throw error;
    }
    if (!frame) {
      this.messagesDropped += 1;
      return null;
    }
    this.framesDecoded += 1;
    this.latestFrame = frame;
    for (const listener of this.listeners) {
      listener(frame);
    }
    return frame;
  }

  getLatestFrame(): UnifiedFaceFrame | null {
    return this.latestFrame;
  }

  getStats(): IphoneClientStats {
    return {
      state: this.state,
      url: this.url,
      privacyZone: this.privacyZone,
      messagesReceived: this.messagesReceived,
      framesDecoded: this.framesDecoded,
      messagesDropped: this.messagesDropped,
    };
  }
}
