import { type UnifiedFaceFrame } from '@foundry-3d/avatar-mocap-sdk';
import { type AvatarMorphWeights, type PartialMorphWeights } from './arkitNames.js';
import { type AudioFaceFrame } from './audioFaceFrame.js';
export type { UnifiedFaceFrame };
export declare const OPENXR_COUNT: 63;
/**
 * Lossless for all 52 ARKit channels lifted into the OpenXR regions (no
 * quantization or confidence/gaze adjustments). Keep the original frame for
 * independent left/right regions, cheek suck, lip tighteners, pose and tongue
 * directions that ARKit cannot encode. Pass a reusable destination to avoid GC.
 */
export declare function projectUnifiedFrameToArkit52(frame: Pick<UnifiedFaceFrame, 'openxr63' | 'tongue'>, out?: Float32Array): Float32Array;
export interface AvatarFaceInput {
    frame?: UnifiedFaceFrame | null;
    /** Unquantized ARKit track takes precedence over the projected frame. */
    trackedArkit?: ArrayLike<number> | null;
    /** Optional scratch for allocation-free frame projection when reusing the output object. */
    projectionScratch?: Float32Array;
    expression?: Readonly<PartialMorphWeights>;
    speech?: Readonly<AudioFaceFrame> | null;
    /** Normalized gaze override. Positive X looks character-left, positive Y up. */
    gazeX?: number;
    gazeY?: number;
    overrides?: Readonly<PartialMorphWeights>;
    /** Internal flag for callers (e.g. TutorFaceDriver) that apply a single final constrainMouth after dynamics. */
    skipMouthConstraint?: boolean;
}
/** Compose named morphs. Angular gaze and head transforms remain available for bone rigs. */
export declare function composeAvatarFaceFrame(input: AvatarFaceInput, out?: AvatarMorphWeights): AvatarMorphWeights;
