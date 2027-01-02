/**
 * Zero-dependency TypeScript adapter converting @mediapipe/tasks-vision 1.2.3 FaceLandmarkerResult
 * (faceBlendshapes + facialTransformationMatrixes) into canonical UnifiedFaceFrame records.
 */
import { type HeadPose, type PrivacyZone, type StylizedExtras, type UnifiedFaceFrame } from "./unifiedFaceFrame.ts";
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
/** Extract glTF HeadPose (unit quaternion [x, y, z, w] + translation meters) from a 4x4 matrix. */
export declare function rotationMatrix4x4ToHeadPose(matrix: MediaPipeMatrix | ArrayLike<number>, order?: "column_major" | "row_major", translationScale?: number): HeadPose;
/** Convert a @mediapipe/tasks-vision FaceLandmarkerResult into a canonical UnifiedFaceFrame. */
export declare function mediaPipeResultToUnifiedFaceFrame(result: MediaPipeFaceLandmarkerResult, options?: MediaPipeAdapterOptions): UnifiedFaceFrame | null;
/** Stateful adapter for live webcam FaceLandmarkerResult loops. */
export declare class MediaPipeWebAdapter {
    private readonly defaultOptions;
    private frameCount;
    private lastFrame;
    constructor(options?: Omit<MediaPipeAdapterOptions, "timestampSec">);
    convert(result: MediaPipeFaceLandmarkerResult, timestampSec?: number): UnifiedFaceFrame | null;
    get processedFrames(): number;
    get latestFrame(): UnifiedFaceFrame | null;
}
