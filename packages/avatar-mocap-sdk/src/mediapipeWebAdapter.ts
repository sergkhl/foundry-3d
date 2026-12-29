/**
 * Zero-dependency TypeScript adapter converting @mediapipe/tasks-vision 1.2.3 FaceLandmarkerResult
 * (faceBlendshapes + facialTransformationMatrixes) into canonical UnifiedFaceFrame records.
 */

import {
  ARKIT52_INDEX,
  ARKIT52_LOWER_INDEX,
  type HeadPose,
  type PrivacyZone,
  type StylizedExtras,
  type UnifiedFaceFrame,
  UNIFIED_FACE_FRAME_SCHEMA_VERSION,
  arkit52ToOpenxr63,
  clamp,
  createNeutralUnifiedFaceFrame,
  deriveGazeFromArkit52,
  normalizeQuatXyzw,
} from "./unifiedFaceFrame.ts";

export interface MediaPipeCategory {
  readonly categoryName: string;
  readonly score: number;
  readonly index?: number;
  readonly displayName?: string;
}

export interface MediaPipeClassifications {
  readonly categories: readonly MediaPipeCategory[];
  readonly headIndex?: number;
  readonly headName?: string;
}

export interface MediaPipeMatrix {
  readonly rows: number;
  readonly columns: number;
  readonly data: ArrayLike<number>;
}

export interface MediaPipeNormalizedLandmark {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly visibility?: number;
  readonly presence?: number;
}

/** Structural match for @mediapipe/tasks-vision 1.2.3 FaceLandmarkerResult. */
export interface MediaPipeFaceLandmarkerResult {
  readonly faceLandmarks?: readonly (readonly MediaPipeNormalizedLandmark[])[];
  readonly faceBlendshapes?: readonly MediaPipeClassifications[];
  readonly facialTransformationMatrixes?: readonly MediaPipeMatrix[];
}

export interface MediaPipeAdapterOptions {
  timestampSec?: number;
  faceIndex?: number;
  privacyZone?: PrivacyZone;
  /** MediaPipe JS MatrixData uses column-major layout by default. */
  matrixOrder?: "column_major" | "row_major";
  /** MediaPipe facialTransformationMatrixes translation is in centimeters (0.01 -> meters). */
  translationScale?: number;
  returnNeutralOnMissing?: boolean;
  extras?: Partial<StylizedExtras>;
}

function matrixElement(
  data: ArrayLike<number>,
  row: number,
  col: number,
  order: "column_major" | "row_major",
): number {
  const idx = order === "column_major" ? col * 4 + row : row * 4 + col;
  return data[idx] ?? 0;
}

/** Extract glTF HeadPose (unit quaternion [x, y, z, w] + translation meters) from a 4x4 matrix. */
export function rotationMatrix4x4ToHeadPose(
  matrix: MediaPipeMatrix | ArrayLike<number>,
  order: "column_major" | "row_major" = "column_major",
  translationScale = 0.01,
): HeadPose {
  const data = "data" in matrix ? matrix.data : matrix;
  if (data.length < 16) {
    return { rotationQuat: [0, 0, 0, 1], translationM: [0, 0, 0] };
  }

  // Orthonormalize upper-left 3x3 columns so uniform scaling never distorts rotation.
  const cols: [number, number, number][] = [];
  for (let c = 0; c < 3; c++) {
    const x = matrixElement(data, 0, c, order);
    const y = matrixElement(data, 1, c, order);
    const z = matrixElement(data, 2, c, order);
    const norm = Math.hypot(x, y, z);
    if (!Number.isFinite(norm) || norm < 1e-9) {
      return { rotationQuat: [0, 0, 0, 1], translationM: [0, 0, 0] };
    }
    cols.push([x / norm, y / norm, z / norm]);
  }

  const c0 = cols[0] ?? [1, 0, 0];
  const c1 = cols[1] ?? [0, 1, 0];
  const c2 = cols[2] ?? [0, 0, 1];
  const m00 = c0[0], m01 = c1[0], m02 = c2[0];
  const m10 = c0[1], m11 = c1[1], m12 = c2[1];
  const m20 = c0[2], m21 = c1[2], m22 = c2[2];

  const trace = m00 + m11 + m22;
  let x: number;
  let y: number;
  let z: number;
  let w: number;
  if (trace > 0) {
    const s = Math.sqrt(trace + 1) * 2;
    w = 0.25 * s;
    x = (m21 - m12) / s;
    y = (m02 - m20) / s;
    z = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1 + m00 - m11 - m22) * 2;
    w = (m21 - m12) / s;
    x = 0.25 * s;
    y = (m01 + m10) / s;
    z = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = Math.sqrt(1 + m11 - m00 - m22) * 2;
    w = (m02 - m20) / s;
    x = (m01 + m10) / s;
    y = 0.25 * s;
    z = (m12 + m21) / s;
  } else {
    const s = Math.sqrt(1 + m22 - m00 - m11) * 2;
    w = (m10 - m01) / s;
    x = (m02 + m20) / s;
    y = (m12 + m21) / s;
    z = 0.25 * s;
  }

  const txRaw = matrixElement(data, 0, 3, order) * translationScale;
  const tyRaw = matrixElement(data, 1, 3, order) * translationScale;
  const tzRaw = matrixElement(data, 2, 3, order) * translationScale;
  const translationM: [number, number, number] =
    Number.isFinite(txRaw) && Number.isFinite(tyRaw) && Number.isFinite(tzRaw)
      ? [txRaw, tyRaw, tzRaw]
      : [0, 0, 0];

  return {
    rotationQuat: normalizeQuatXyzw(x, y, z, w),
    translationM,
  };
}

/** Convert a @mediapipe/tasks-vision FaceLandmarkerResult into a canonical UnifiedFaceFrame. */
export function mediaPipeResultToUnifiedFaceFrame(
  result: MediaPipeFaceLandmarkerResult,
  options: MediaPipeAdapterOptions = {},
): UnifiedFaceFrame | null {
  const faceIndex = options.faceIndex ?? 0;
  const timestampSec = Math.max(0, options.timestampSec ?? 0);
  const privacyZone = options.privacyZone ?? "local_only";
  const matrixOrder = options.matrixOrder ?? "column_major";
  const translationScale = options.translationScale ?? 0.01;
  const shapes = result.faceBlendshapes?.[faceIndex];

  if (!shapes) {
    if (options.returnNeutralOnMissing) {
      return createNeutralUnifiedFaceFrame({
        timestampSec,
        source: "mediapipe_webcam",
        privacyZone,
        confidence: 0,
      });
    }
    return null;
  }

  const arkit = new Float32Array(52);
  for (const cat of shapes.categories) {
    if (!cat.categoryName || cat.categoryName === "_neutral") continue;
    const exactIdx = (ARKIT52_INDEX as Record<string, number | undefined>)[cat.categoryName];
    const idx = exactIdx ?? ARKIT52_LOWER_INDEX[cat.categoryName.toLowerCase()];
    if (idx === undefined) continue;
    arkit[idx] = clamp(cat.score, 0, 1);
  }

  const ox = arkit52ToOpenxr63(arkit);
  const openxr63 = Array.from(ox);
  const tongueOut = clamp(arkit[51] ?? 0, 0, 1);
  const gaze = deriveGazeFromArkit52(arkit);
  const mat = result.facialTransformationMatrixes?.[faceIndex];
  const head = mat
    ? rotationMatrix4x4ToHeadPose(mat, matrixOrder, translationScale)
    : { rotationQuat: [0, 0, 0, 1] as [number, number, number, number], translationM: [0, 0, 0] as [number, number, number] };
  const extras = options.extras ?? {};

  return {
    schemaVersion: UNIFIED_FACE_FRAME_SCHEMA_VERSION,
    timestampSec,
    source: "mediapipe_webcam",
    privacyZone,
    confidence: 1,
    openxr63,
    tongue: { out: tongueOut, left: 0, right: 0, up: 0, down: 0 },
    gaze,
    head,
    extras: {
      earTwitchLeft: clamp(extras.earTwitchLeft ?? 0, 0, 1),
      earTwitchRight: clamp(extras.earTwitchRight ?? 0, 0, 1),
      earFlatten: clamp(extras.earFlatten ?? 0, 0, 1),
      tailWagLeft: clamp(extras.tailWagLeft ?? 0, 0, 1),
      tailWagRight: clamp(extras.tailWagRight ?? 0, 0, 1),
    },
  };
}

/** Stateful adapter for live webcam FaceLandmarkerResult loops. */
export class MediaPipeWebAdapter {
  private readonly defaultOptions: Omit<MediaPipeAdapterOptions, "timestampSec">;
  private frameCount = 0;
  private lastFrame: UnifiedFaceFrame | null = null;

  constructor(options: Omit<MediaPipeAdapterOptions, "timestampSec"> = {}) {
    this.defaultOptions = { ...options };
  }

  convert(result: MediaPipeFaceLandmarkerResult, timestampSec = 0): UnifiedFaceFrame | null {
    const frame = mediaPipeResultToUnifiedFaceFrame(result, {
      ...this.defaultOptions,
      timestampSec,
    });
    if (frame) {
      this.frameCount += 1;
      this.lastFrame = frame;
    }
    return frame;
  }

  get processedFrames(): number {
    return this.frameCount;
  }

  get latestFrame(): UnifiedFaceFrame | null {
    return this.lastFrame;
  }
}
