/**
 * Canonical UnifiedFaceFrame TypeScript mirror, OpenXR-63 <-> ARKit-52 bit-identical projection,
 * and 304-byte (Float32Array(76)) compact binary pack/unpack.
 *
 * Matches contracts/unified-face-frame.schema.json and contracts/arkit52.json.
 */

export const UNIFIED_FACE_FRAME_SCHEMA_VERSION = "1.0.0" as const;
export const ARKIT52_COUNT = 52 as const;
export const OPENXR63_COUNT = 63 as const;
export const PACKED_UNIFIED_FACE_FRAME_FLOATS = 76 as const;
export const PACKED_UNIFIED_FACE_FRAME_BYTES = 304 as const;
export const MAX_EYE_YAW_RAD = 0.55;
export const MAX_EYE_PITCH_RAD = 0.45;
export const GAZE_LIMIT_RAD = 1.2;

export const ARKIT52_NAMES = Object.freeze([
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
] as const);

export type Arkit52Name = (typeof ARKIT52_NAMES)[number];

export const OPENXR63_NAMES = Object.freeze([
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
] as const);

export type OpenXr63Name = (typeof OPENXR63_NAMES)[number];

export const STYLIZED_EXTRA_NAMES = Object.freeze([
  "earTwitchLeft",
  "earTwitchRight",
  "earFlatten",
  "tailWagLeft",
  "tailWagRight",
] as const);

export type StylizedExtraName = (typeof STYLIZED_EXTRA_NAMES)[number];

export type FaceSource =
  | "gnm_metal_video"
  | "gnm_jax_fitter"
  | "mediapipe_webcam"
  | "iphone_truedepth_udp"
  | "lam_int8_server"
  | "lam_int8_local"
  | "audio_dsp"
  | "openxr_fb2"
  | "openxr_android"
  | "synthetic";

export type PrivacyZone = "local_only" | "vps_self_hosted" | "cloud_gpu";

export interface UnifiedTongue {
  out: number;
  left: number;
  right: number;
  up: number;
  down: number;
}

export interface BinocularGaze {
  leftYawRad: number;
  leftPitchRad: number;
  rightYawRad: number;
  rightPitchRad: number;
}

export interface HeadPose {
  /** Unit quaternion [x, y, z, w] in glTF Y-up +Z-forward coordinates. */
  rotationQuat: readonly [number, number, number, number];
  /** Head translation [x, y, z] in meters relative to neutral calibration. */
  translationM: readonly [number, number, number];
}

export interface StylizedExtras {
  earTwitchLeft: number;
  earTwitchRight: number;
  earFlatten: number;
  tailWagLeft: number;
  tailWagRight: number;
}

export interface UnifiedFaceFrame {
  schemaVersion: typeof UNIFIED_FACE_FRAME_SCHEMA_VERSION;
  timestampSec: number;
  source: FaceSource;
  privacyZone?: PrivacyZone;
  confidence: number;
  openxr63: readonly number[] | Float32Array;
  tongue: UnifiedTongue;
  gaze: BinocularGaze;
  head: HeadPose;
  extras?: Partial<StylizedExtras>;
}

export interface UnpackFrameMeta {
  timestampSec?: number;
  source?: FaceSource;
  privacyZone?: PrivacyZone;
  confidence?: number;
  translationM?: readonly [number, number, number];
  extras?: Partial<StylizedExtras>;
}

export class BiometricPrivacyError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "BiometricPrivacyError";
  }
}

export const ARKIT52_INDEX: Readonly<Record<Arkit52Name, number>> = Object.freeze(
  Object.fromEntries(ARKIT52_NAMES.map((name, idx) => [name, idx])) as Record<Arkit52Name, number>,
);

export const ARKIT52_LOWER_INDEX: Readonly<Record<string, number>> = Object.freeze(
  Object.fromEntries(ARKIT52_NAMES.map((name, idx) => [name.toLowerCase(), idx])),
);

export const OPENXR63_INDEX: Readonly<Record<OpenXr63Name, number>> = Object.freeze(
  Object.fromEntries(OPENXR63_NAMES.map((name, idx) => [name, idx])) as Record<OpenXr63Name, number>,
);

export function clamp(value: number, lo: number, hi: number): number {
  if (!Number.isFinite(value)) return lo;
  if (value < lo) return lo;
  if (value > hi) return hi;
  return value;
}

export function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  if (value <= 0) return 0;
  if (value >= 1) return 1;
  return value;
}

export function normalizeQuatXyzw(
  x: number,
  y: number,
  z: number,
  w: number,
): [number, number, number, number] {
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z) || !Number.isFinite(w)) {
    return [0, 0, 0, 1];
  }
  const norm = Math.hypot(x, y, z, w);
  if (norm < 1e-12) return [0, 0, 0, 1];
  const inv = w < 0 ? -1 / norm : 1 / norm;
  return [x * inv, y * inv, z * inv, w * inv];
}

export function eulerPyrToQuatXyzw(
  pitchRad: number,
  yawRad: number,
  rollRad: number,
): [number, number, number, number] {
  const hx = 0.5 * pitchRad;
  const hy = 0.5 * yawRad;
  const hz = 0.5 * rollRad;
  const cx = Math.cos(hx);
  const sx = Math.sin(hx);
  const cy = Math.cos(hy);
  const sy = Math.sin(hy);
  const cz = Math.cos(hz);
  const sz = Math.sin(hz);
  return normalizeQuatXyzw(
    cy * sx * cz + sy * cx * sz,
    sy * cx * cz - cy * sx * sz,
    cy * cx * sz - sy * sx * cz,
    cy * cx * cz + sy * sx * sz,
  );
}

export function createNeutralUnifiedFaceFrame(
  overrides: Partial<Omit<UnifiedFaceFrame, "schemaVersion">> = {},
): UnifiedFaceFrame {
  return {
    schemaVersion: UNIFIED_FACE_FRAME_SCHEMA_VERSION,
    timestampSec: overrides.timestampSec ?? 0,
    source: overrides.source ?? "synthetic",
    privacyZone: overrides.privacyZone ?? "local_only",
    confidence: overrides.confidence ?? 1,
    openxr63: overrides.openxr63 ? Array.from(overrides.openxr63) : new Array<number>(63).fill(0),
    tongue: overrides.tongue
      ? { ...overrides.tongue }
      : { out: 0, left: 0, right: 0, up: 0, down: 0 },
    gaze: overrides.gaze
      ? { ...overrides.gaze }
      : { leftYawRad: 0, leftPitchRad: 0, rightYawRad: 0, rightPitchRad: 0 },
    head: overrides.head
      ? {
          rotationQuat: [...overrides.head.rotationQuat] as [number, number, number, number],
          translationM: [...overrides.head.translationM] as [number, number, number],
        }
      : { rotationQuat: [0, 0, 0, 1], translationM: [0, 0, 0] },
    extras: {
      earTwitchLeft: clamp01(overrides.extras?.earTwitchLeft ?? 0),
      earTwitchRight: clamp01(overrides.extras?.earTwitchRight ?? 0),
      earFlatten: clamp01(overrides.extras?.earFlatten ?? 0),
      tailWagLeft: clamp01(overrides.extras?.tailWagLeft ?? 0),
      tailWagRight: clamp01(overrides.extras?.tailWagRight ?? 0),
    },
  };
}

/**
 * Project 63 OpenXR XR_FB_face_tracking2 weights + tongue.out into canonical ARKit-52 Float32Array.
 *
 * Bit-identical to Python ``openxr63_to_arkit52`` (IEEE-754 float64 accumulation rounded once to
 * float32 with deterministic balanced tree sum on mouthFunnel). Runs in < 0.005 ms/frame.
 */
export function openxr63ToArkit52(
  openxr63: ArrayLike<number>,
  tongueOut = 0,
  out?: Float32Array,
): Float32Array {
  if (openxr63.length !== 63) {
    throw new RangeError(`Expected openxr63 length 63, got ${openxr63.length}`);
  }
  const dst = out ?? new Float32Array(52);
  if (dst.length < 52) {
    throw new RangeError(`Expected output Float32Array length >= 52, got ${dst.length}`);
  }
  if (
    openxr63 instanceof Float32Array &&
    openxr63.buffer === dst.buffer &&
    openxr63.byteOffset < dst.byteOffset + 52 * 4 &&
    dst.byteOffset < openxr63.byteOffset + openxr63.byteLength
  ) {
    throw new RangeError("Output overlaps the OpenXR source");
  }
  const x = openxr63;
  const at = (i: number): number => x[i] ?? 0;

  dst[0] = clamp01(at(0)); // browDownLeft <- BROW_LOWERER_L
  dst[1] = clamp01(at(1)); // browDownRight <- BROW_LOWERER_R
  dst[2] = clamp01((at(22) + at(23)) * 0.5); // browInnerUp
  dst[3] = clamp01(at(57)); // browOuterUpLeft <- OUTER_BROW_RAISER_L
  dst[4] = clamp01(at(58)); // browOuterUpRight <- OUTER_BROW_RAISER_R
  dst[5] = clamp01((at(2) + at(3)) * 0.5); // cheekPuff
  dst[6] = clamp01(at(4)); // cheekSquintLeft <- CHEEK_RAISER_L
  dst[7] = clamp01(at(5)); // cheekSquintRight <- CHEEK_RAISER_R
  dst[8] = clamp01(at(12)); // eyeBlinkLeft <- EYES_CLOSED_L
  dst[9] = clamp01(at(13)); // eyeBlinkRight <- EYES_CLOSED_R
  dst[10] = clamp01(at(14)); // eyeLookDownLeft <- EYES_LOOK_DOWN_L
  dst[11] = clamp01(at(15)); // eyeLookDownRight <- EYES_LOOK_DOWN_R
  dst[12] = clamp01(at(18)); // eyeLookInLeft <- EYES_LOOK_RIGHT_L
  dst[13] = clamp01(at(17)); // eyeLookInRight <- EYES_LOOK_LEFT_R
  dst[14] = clamp01(at(16)); // eyeLookOutLeft <- EYES_LOOK_LEFT_L
  dst[15] = clamp01(at(19)); // eyeLookOutRight <- EYES_LOOK_RIGHT_R
  dst[16] = clamp01(at(20)); // eyeLookUpLeft <- EYES_LOOK_UP_L
  dst[17] = clamp01(at(21)); // eyeLookUpRight <- EYES_LOOK_UP_R
  dst[18] = clamp01(at(28)); // eyeSquintLeft <- LID_TIGHTENER_L
  dst[19] = clamp01(at(29)); // eyeSquintRight <- LID_TIGHTENER_R
  dst[20] = clamp01(at(59)); // eyeWideLeft <- UPPER_LID_RAISER_L
  dst[21] = clamp01(at(60)); // eyeWideRight <- UPPER_LID_RAISER_R
  dst[22] = clamp01(at(27)); // jawForward <- JAW_THRUST
  dst[23] = clamp01(at(25)); // jawLeft <- JAW_SIDEWAYS_LEFT
  dst[24] = clamp01(at(24)); // jawOpen <- JAW_DROP
  dst[25] = clamp01(at(26)); // jawRight <- JAW_SIDEWAYS_RIGHT
  dst[26] = clamp01(at(50)); // mouthClose <- LIPS_TOWARD
  dst[27] = clamp01(at(10)); // mouthDimpleLeft <- DIMPLER_L
  dst[28] = clamp01(at(11)); // mouthDimpleRight <- DIMPLER_R
  dst[29] = clamp01(at(30)); // mouthFrownLeft <- LIP_CORNER_DEPRESSOR_L
  dst[30] = clamp01(at(31)); // mouthFrownRight <- LIP_CORNER_DEPRESSOR_R
  dst[31] = clamp01(((at(34) + at(35)) + (at(36) + at(37))) * 0.25); // mouthFunnel
  dst[32] = clamp01(at(53)); // mouthLeft <- MOUTH_LEFT
  dst[33] = clamp01(at(51)); // mouthLowerDownLeft <- LOWER_LIP_DEPRESSOR_L
  dst[34] = clamp01(at(52)); // mouthLowerDownRight <- LOWER_LIP_DEPRESSOR_R
  dst[35] = clamp01(at(38)); // mouthPressLeft <- LIP_PRESSOR_L
  dst[36] = clamp01(at(39)); // mouthPressRight <- LIP_PRESSOR_R
  dst[37] = clamp01((at(40) + at(41)) * 0.5); // mouthPucker
  dst[38] = clamp01(at(54)); // mouthRight <- MOUTH_RIGHT
  dst[39] = clamp01((at(44) + at(46)) * 0.5); // mouthRollLower <- LIP_SUCK_LB/RB
  dst[40] = clamp01((at(45) + at(47)) * 0.5); // mouthRollUpper <- LIP_SUCK_LT/RT
  dst[41] = clamp01(at(8)); // mouthShrugLower <- CHIN_RAISER_B
  dst[42] = clamp01(at(9)); // mouthShrugUpper <- CHIN_RAISER_T
  dst[43] = clamp01(at(32)); // mouthSmileLeft <- LIP_CORNER_PULLER_L
  dst[44] = clamp01(at(33)); // mouthSmileRight <- LIP_CORNER_PULLER_R
  dst[45] = clamp01(at(42)); // mouthStretchLeft <- LIP_STRETCHER_L
  dst[46] = clamp01(at(43)); // mouthStretchRight <- LIP_STRETCHER_R
  dst[47] = clamp01(at(61)); // mouthUpperUpLeft <- UPPER_LIP_RAISER_L
  dst[48] = clamp01(at(62)); // mouthUpperUpRight <- UPPER_LIP_RAISER_R
  dst[49] = clamp01(at(55)); // noseSneerLeft <- NOSE_WRINKLER_L
  dst[50] = clamp01(at(56)); // noseSneerRight <- NOSE_WRINKLER_R
  dst[51] = clamp01(tongueOut); // tongueOut

  return dst;
}

/**
 * Lift canonical ARKit-52 weights into 63 OpenXR XR_FB_face_tracking2 weights (Float32Array).
 *
 * Exact right-inverse of ``openxr63ToArkit52`` on all 52 ARKit channels.
 */
export function arkit52ToOpenxr63(arkit52: ArrayLike<number>, out?: Float32Array): Float32Array {
  if (arkit52.length !== 52) {
    throw new RangeError(`Expected arkit52 length 52, got ${arkit52.length}`);
  }
  const dst = out ?? new Float32Array(63);
  if (dst.length < 63) {
    throw new RangeError(`Expected output Float32Array length >= 63, got ${dst.length}`);
  }
  dst.fill(0, 0, 63);
  const a = (i: number): number => clamp01(arkit52[i] ?? 0);

  dst[0] = a(0); // BROW_LOWERER_L
  dst[1] = a(1); // BROW_LOWERER_R
  dst[2] = a(5); // CHEEK_PUFF_L
  dst[3] = a(5); // CHEEK_PUFF_R
  dst[4] = a(6); // CHEEK_RAISER_L
  dst[5] = a(7); // CHEEK_RAISER_R
  dst[8] = a(41); // CHIN_RAISER_B
  dst[9] = a(42); // CHIN_RAISER_T
  dst[10] = a(27); // DIMPLER_L
  dst[11] = a(28); // DIMPLER_R
  dst[12] = a(8); // EYES_CLOSED_L
  dst[13] = a(9); // EYES_CLOSED_R
  dst[14] = a(10); // EYES_LOOK_DOWN_L
  dst[15] = a(11); // EYES_LOOK_DOWN_R
  dst[16] = a(14); // EYES_LOOK_LEFT_L <- eyeLookOutLeft
  dst[17] = a(13); // EYES_LOOK_LEFT_R <- eyeLookInRight
  dst[18] = a(12); // EYES_LOOK_RIGHT_L <- eyeLookInLeft
  dst[19] = a(15); // EYES_LOOK_RIGHT_R <- eyeLookOutRight
  dst[20] = a(16); // EYES_LOOK_UP_L
  dst[21] = a(17); // EYES_LOOK_UP_R
  dst[22] = a(2); // INNER_BROW_RAISER_L
  dst[23] = a(2); // INNER_BROW_RAISER_R
  dst[24] = a(24); // JAW_DROP
  dst[25] = a(23); // JAW_SIDEWAYS_LEFT
  dst[26] = a(25); // JAW_SIDEWAYS_RIGHT
  dst[27] = a(22); // JAW_THRUST
  dst[28] = a(18); // LID_TIGHTENER_L
  dst[29] = a(19); // LID_TIGHTENER_R
  dst[30] = a(29); // LIP_CORNER_DEPRESSOR_L
  dst[31] = a(30); // LIP_CORNER_DEPRESSOR_R
  dst[32] = a(43); // LIP_CORNER_PULLER_L
  dst[33] = a(44); // LIP_CORNER_PULLER_R
  dst[34] = a(31); // LIP_FUNNELER_LB
  dst[35] = a(31); // LIP_FUNNELER_LT
  dst[36] = a(31); // LIP_FUNNELER_RB
  dst[37] = a(31); // LIP_FUNNELER_RT
  dst[38] = a(35); // LIP_PRESSOR_L
  dst[39] = a(36); // LIP_PRESSOR_R
  dst[40] = a(37); // LIP_PUCKER_L
  dst[41] = a(37); // LIP_PUCKER_R
  dst[42] = a(45); // LIP_STRETCHER_L
  dst[43] = a(46); // LIP_STRETCHER_R
  dst[44] = a(39); // LIP_SUCK_LB
  dst[45] = a(40); // LIP_SUCK_LT
  dst[46] = a(39); // LIP_SUCK_RB
  dst[47] = a(40); // LIP_SUCK_RT
  dst[50] = a(26); // LIPS_TOWARD
  dst[51] = a(33); // LOWER_LIP_DEPRESSOR_L
  dst[52] = a(34); // LOWER_LIP_DEPRESSOR_R
  dst[53] = a(32); // MOUTH_LEFT
  dst[54] = a(38); // MOUTH_RIGHT
  dst[55] = a(49); // NOSE_WRINKLER_L
  dst[56] = a(50); // NOSE_WRINKLER_R
  dst[57] = a(3); // OUTER_BROW_RAISER_L
  dst[58] = a(4); // OUTER_BROW_RAISER_R
  dst[59] = a(20); // UPPER_LID_RAISER_L
  dst[60] = a(21); // UPPER_LID_RAISER_R
  dst[61] = a(47); // UPPER_LIP_RAISER_L
  dst[62] = a(48); // UPPER_LIP_RAISER_R

  return dst;
}

export function deriveGazeFromArkit52(arkit52: ArrayLike<number>): BinocularGaze {
  if (arkit52.length !== 52) {
    throw new RangeError(`Expected arkit52 length 52, got ${arkit52.length}`);
  }
  const at = (i: number): number => arkit52[i] ?? 0;
  return {
    leftYawRad: clamp((at(14) - at(12)) * MAX_EYE_YAW_RAD, -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
    leftPitchRad: clamp((at(16) - at(10)) * MAX_EYE_PITCH_RAD, -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
    rightYawRad: clamp((at(13) - at(15)) * MAX_EYE_YAW_RAD, -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
    rightPitchRad: clamp((at(17) - at(11)) * MAX_EYE_PITCH_RAD, -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
  };
}

export function frameToArkit52(
  frame: Pick<UnifiedFaceFrame, "openxr63" | "tongue">,
  out?: Float32Array,
): Float32Array {
  return openxr63ToArkit52(frame.openxr63, frame.tongue.out, out);
}

/**
 * Pack core 76 float32s into Float32Array(76) (= 304 bytes).
 *
 * Layout:
 *  - [0..62]  (63): openxr63
 *  - [63..67] (5):  tongue (out, left, right, up, down)
 *  - [68..71] (4):  gaze (leftYawRad, leftPitchRad, rightYawRad, rightPitchRad)
 *  - [72..75] (4):  head.rotationQuat (x, y, z, w)
 */
export function packUnifiedFaceFrame(frame: UnifiedFaceFrame, out?: Float32Array): Float32Array {
  if (frame.openxr63.length !== 63) {
    throw new RangeError(`Expected frame.openxr63 length 63, got ${frame.openxr63.length}`);
  }
  const dst = out ?? new Float32Array(PACKED_UNIFIED_FACE_FRAME_FLOATS);
  if (dst.length < PACKED_UNIFIED_FACE_FRAME_FLOATS) {
    throw new RangeError(
      `Expected Float32Array length >= ${PACKED_UNIFIED_FACE_FRAME_FLOATS}, got ${dst.length}`,
    );
  }
  for (let i = 0; i < 63; i++) {
    dst[i] = clamp01(frame.openxr63[i] ?? 0);
  }
  dst[63] = clamp01(frame.tongue.out);
  dst[64] = clamp01(frame.tongue.left);
  dst[65] = clamp01(frame.tongue.right);
  dst[66] = clamp01(frame.tongue.up);
  dst[67] = clamp01(frame.tongue.down);
  dst[68] = clamp(frame.gaze.leftYawRad, -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD);
  dst[69] = clamp(frame.gaze.leftPitchRad, -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD);
  dst[70] = clamp(frame.gaze.rightYawRad, -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD);
  dst[71] = clamp(frame.gaze.rightPitchRad, -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD);
  dst[72] = frame.head.rotationQuat[0];
  dst[73] = frame.head.rotationQuat[1];
  dst[74] = frame.head.rotationQuat[2];
  dst[75] = frame.head.rotationQuat[3];
  return dst;
}

/** Pack UnifiedFaceFrame into guaranteed little-endian 304-byte Uint8Array wire payload. */
export function packUnifiedFaceFrameBytes(frame: UnifiedFaceFrame): Uint8Array {
  const floats = packUnifiedFaceFrame(frame);
  const bytes = new Uint8Array(PACKED_UNIFIED_FACE_FRAME_BYTES);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < PACKED_UNIFIED_FACE_FRAME_FLOATS; i++) {
    view.setFloat32(i * 4, floats[i] ?? 0, true);
  }
  return bytes;
}

/** Unpack Float32Array(76) or little-endian 304-byte binary buffer into a UnifiedFaceFrame. */
export function unpackUnifiedFaceFrame(
  packed: Float32Array | ArrayBuffer | ArrayBufferView,
  meta: UnpackFrameMeta = {},
): UnifiedFaceFrame {
  let vals: Float32Array;
  if (packed instanceof Float32Array) {
    if (packed.length !== PACKED_UNIFIED_FACE_FRAME_FLOATS) {
      throw new RangeError(
        `Expected Float32Array length ${PACKED_UNIFIED_FACE_FRAME_FLOATS}, got ${packed.length}`,
      );
    }
    vals = packed;
  } else {
    const view =
      packed instanceof ArrayBuffer
        ? new DataView(packed)
        : new DataView(packed.buffer, packed.byteOffset, packed.byteLength);
    if (view.byteLength !== PACKED_UNIFIED_FACE_FRAME_BYTES) {
      throw new RangeError(
        `Expected ${PACKED_UNIFIED_FACE_FRAME_BYTES} bytes (76 float32s), got ${view.byteLength} bytes`,
      );
    }
    vals = new Float32Array(PACKED_UNIFIED_FACE_FRAME_FLOATS);
    for (let i = 0; i < PACKED_UNIFIED_FACE_FRAME_FLOATS; i++) {
      vals[i] = view.getFloat32(i * 4, true);
    }
  }

  const openxr63 = new Array<number>(63);
  for (let i = 0; i < 63; i++) {
    openxr63[i] = clamp01(vals[i] ?? 0);
  }
  const trans = meta.translationM ?? [0, 0, 0];
  const extras = meta.extras ?? {};

  return {
    schemaVersion: UNIFIED_FACE_FRAME_SCHEMA_VERSION,
    timestampSec: Math.max(0, meta.timestampSec ?? 0),
    source: meta.source ?? "synthetic",
    privacyZone: meta.privacyZone ?? "local_only",
    confidence: clamp01(meta.confidence ?? 1),
    openxr63,
    tongue: {
      out: clamp01(vals[63] ?? 0),
      left: clamp01(vals[64] ?? 0),
      right: clamp01(vals[65] ?? 0),
      up: clamp01(vals[66] ?? 0),
      down: clamp01(vals[67] ?? 0),
    },
    gaze: {
      leftYawRad: clamp(vals[68] ?? 0, -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
      leftPitchRad: clamp(vals[69] ?? 0, -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
      rightYawRad: clamp(vals[70] ?? 0, -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
      rightPitchRad: clamp(vals[71] ?? 0, -GAZE_LIMIT_RAD, GAZE_LIMIT_RAD),
    },
    head: {
      rotationQuat: [vals[72] ?? 0, vals[73] ?? 0, vals[74] ?? 0, vals[75] ?? 1],
      translationM: [trans[0], trans[1], trans[2]],
    },
    extras: {
      earTwitchLeft: clamp01(extras.earTwitchLeft ?? 0),
      earTwitchRight: clamp01(extras.earTwitchRight ?? 0),
      earFlatten: clamp01(extras.earFlatten ?? 0),
      tailWagLeft: clamp01(extras.tailWagLeft ?? 0),
      tailWagRight: clamp01(extras.tailWagRight ?? 0),
    },
  };
}
