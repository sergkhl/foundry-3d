/**
 * Canonical UnifiedFaceFrame TypeScript mirror, OpenXR-63 <-> ARKit-52 bit-identical projection,
 * and 304-byte (Float32Array(76)) compact binary pack/unpack.
 *
 * Matches contracts/unified-face-frame.schema.json and contracts/arkit52.json.
 */
export declare const UNIFIED_FACE_FRAME_SCHEMA_VERSION: "1.0.0";
export declare const ARKIT52_COUNT: 52;
export declare const OPENXR63_COUNT: 63;
export declare const PACKED_UNIFIED_FACE_FRAME_FLOATS: 76;
export declare const PACKED_UNIFIED_FACE_FRAME_BYTES: 304;
export declare const MAX_EYE_YAW_RAD = 0.55;
export declare const MAX_EYE_PITCH_RAD = 0.45;
export declare const GAZE_LIMIT_RAD = 1.2;
export declare const ARKIT52_NAMES: readonly ["browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen", "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight", "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight", "tongueOut"];
export type Arkit52Name = (typeof ARKIT52_NAMES)[number];
export declare const OPENXR63_NAMES: readonly ["BROW_LOWERER_L", "BROW_LOWERER_R", "CHEEK_PUFF_L", "CHEEK_PUFF_R", "CHEEK_RAISER_L", "CHEEK_RAISER_R", "CHEEK_SUCK_L", "CHEEK_SUCK_R", "CHIN_RAISER_B", "CHIN_RAISER_T", "DIMPLER_L", "DIMPLER_R", "EYES_CLOSED_L", "EYES_CLOSED_R", "EYES_LOOK_DOWN_L", "EYES_LOOK_DOWN_R", "EYES_LOOK_LEFT_L", "EYES_LOOK_LEFT_R", "EYES_LOOK_RIGHT_L", "EYES_LOOK_RIGHT_R", "EYES_LOOK_UP_L", "EYES_LOOK_UP_R", "INNER_BROW_RAISER_L", "INNER_BROW_RAISER_R", "JAW_DROP", "JAW_SIDEWAYS_LEFT", "JAW_SIDEWAYS_RIGHT", "JAW_THRUST", "LID_TIGHTENER_L", "LID_TIGHTENER_R", "LIP_CORNER_DEPRESSOR_L", "LIP_CORNER_DEPRESSOR_R", "LIP_CORNER_PULLER_L", "LIP_CORNER_PULLER_R", "LIP_FUNNELER_LB", "LIP_FUNNELER_LT", "LIP_FUNNELER_RB", "LIP_FUNNELER_RT", "LIP_PRESSOR_L", "LIP_PRESSOR_R", "LIP_PUCKER_L", "LIP_PUCKER_R", "LIP_STRETCHER_L", "LIP_STRETCHER_R", "LIP_SUCK_LB", "LIP_SUCK_LT", "LIP_SUCK_RB", "LIP_SUCK_RT", "LIP_TIGHTENER_L", "LIP_TIGHTENER_R", "LIPS_TOWARD", "LOWER_LIP_DEPRESSOR_L", "LOWER_LIP_DEPRESSOR_R", "MOUTH_LEFT", "MOUTH_RIGHT", "NOSE_WRINKLER_L", "NOSE_WRINKLER_R", "OUTER_BROW_RAISER_L", "OUTER_BROW_RAISER_R", "UPPER_LID_RAISER_L", "UPPER_LID_RAISER_R", "UPPER_LIP_RAISER_L", "UPPER_LIP_RAISER_R"];
export type OpenXr63Name = (typeof OPENXR63_NAMES)[number];
export declare const STYLIZED_EXTRA_NAMES: readonly ["earTwitchLeft", "earTwitchRight", "earFlatten", "tailWagLeft", "tailWagRight"];
export type StylizedExtraName = (typeof STYLIZED_EXTRA_NAMES)[number];
export type FaceSource = "gnm_metal_video" | "gnm_jax_fitter" | "mediapipe_webcam" | "iphone_truedepth_udp" | "lam_int8_server" | "lam_int8_local" | "audio_dsp" | "openxr_fb2" | "openxr_android" | "synthetic";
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
export declare class BiometricPrivacyError extends Error {
    constructor(message: string);
}
export declare const ARKIT52_INDEX: Readonly<Record<Arkit52Name, number>>;
export declare const ARKIT52_LOWER_INDEX: Readonly<Record<string, number>>;
export declare const OPENXR63_INDEX: Readonly<Record<OpenXr63Name, number>>;
export declare function clamp(value: number, lo: number, hi: number): number;
export declare function clamp01(value: number): number;
export declare function normalizeQuatXyzw(x: number, y: number, z: number, w: number): [number, number, number, number];
export declare function eulerPyrToQuatXyzw(pitchRad: number, yawRad: number, rollRad: number): [number, number, number, number];
export declare function createNeutralUnifiedFaceFrame(overrides?: Partial<Omit<UnifiedFaceFrame, "schemaVersion">>): UnifiedFaceFrame;
/**
 * Project 63 OpenXR XR_FB_face_tracking2 weights + tongue.out into canonical ARKit-52 Float32Array.
 *
 * Bit-identical to Python ``openxr63_to_arkit52`` (IEEE-754 float64 accumulation rounded once to
 * float32 with deterministic balanced tree sum on mouthFunnel). Runs in < 0.005 ms/frame.
 */
export declare function openxr63ToArkit52(openxr63: ArrayLike<number>, tongueOut?: number, out?: Float32Array): Float32Array;
/**
 * Lift canonical ARKit-52 weights into 63 OpenXR XR_FB_face_tracking2 weights (Float32Array).
 *
 * Exact right-inverse of ``openxr63ToArkit52`` on all 52 ARKit channels.
 */
export declare function arkit52ToOpenxr63(arkit52: ArrayLike<number>, out?: Float32Array): Float32Array;
export declare function deriveGazeFromArkit52(arkit52: ArrayLike<number>): BinocularGaze;
export declare function frameToArkit52(frame: Pick<UnifiedFaceFrame, "openxr63" | "tongue">, out?: Float32Array): Float32Array;
/**
 * Pack core 76 float32s into Float32Array(76) (= 304 bytes).
 *
 * Layout:
 *  - [0..62]  (63): openxr63
 *  - [63..67] (5):  tongue (out, left, right, up, down)
 *  - [68..71] (4):  gaze (leftYawRad, leftPitchRad, rightYawRad, rightPitchRad)
 *  - [72..75] (4):  head.rotationQuat (x, y, z, w)
 */
export declare function packUnifiedFaceFrame(frame: UnifiedFaceFrame, out?: Float32Array): Float32Array;
/** Pack UnifiedFaceFrame into guaranteed little-endian 304-byte Uint8Array wire payload. */
export declare function packUnifiedFaceFrameBytes(frame: UnifiedFaceFrame): Uint8Array;
/** Unpack Float32Array(76) or little-endian 304-byte binary buffer into a UnifiedFaceFrame. */
export declare function unpackUnifiedFaceFrame(packed: Float32Array | ArrayBuffer | ArrayBufferView, meta?: UnpackFrameMeta): UnifiedFaceFrame;
