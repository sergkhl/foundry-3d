import {
  MAX_EYE_PITCH_RAD, MAX_EYE_YAW_RAD, OPENXR63_COUNT, openxr63ToArkit52, type UnifiedFaceFrame,
} from '@foundry-3d/avatar-mocap-sdk';
import {
  ALL_AVATAR_MORPHS, ARKIT_COUNT, ARKIT_INDEX as I, ARKIT_NAMES, clamp01,
  SPEECH_MOUTH_CHANNELS, STYLIZED_EXTRA_MORPHS,
  type AvatarMorphWeights, type PartialMorphWeights,
} from './arkitNames.ts';
import { isArticulating, type AudioFaceFrame } from './audioFaceFrame.ts';
import { smooth } from './motionMath.ts';
import { constrainMouth, lipOpeningLimit } from './speechCalibration.ts';

export type { UnifiedFaceFrame };

export const OPENXR_COUNT = OPENXR63_COUNT;

/**
 * Lossless for all 52 ARKit channels lifted into the OpenXR regions (no
 * quantization or confidence/gaze adjustments). Keep the original frame for
 * independent left/right regions, cheek suck, lip tighteners, pose and tongue
 * directions that ARKit cannot encode. Pass a reusable destination to avoid GC.
 */
export function projectUnifiedFrameToArkit52(
  frame: Pick<UnifiedFaceFrame, 'openxr63' | 'tongue'>,
  out: Float32Array = new Float32Array(ARKIT_COUNT),
): Float32Array {
  return openxr63ToArkit52(frame.openxr63, frame.tongue.out, out);
}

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

function applySpeech(w: AvatarMorphWeights, speech: Readonly<AudioFaceFrame>, calibrated: boolean): void {
  const s = speech.weights;
  const jaw = clamp01(s[I.jawOpen]!);
  const seal = Math.max(w.mouthClose, clamp01(s[I.mouthClose]!));
  // Preserve a smile's asymmetry, but let a calibrated rounded vowel
  // release the corners even during a large positive reaction.
  const round = Math.max(s[I.mouthPucker]!, s[I.mouthFunnel]!);
  const corners = calibrated ? (1 - smooth((round - 0.10) / 0.16)) * lipOpeningLimit(seal) : 1;
  if (jaw > 0.14) w.cheekPuff *= clamp01(1 - jaw * 1.4);
  for (const name of SPEECH_MOUTH_CHANNELS) {
    let spoken = clamp01(s[I[name]]!);
    if (name === 'mouthClose') {
      spoken = seal;
    } else if (name === 'mouthSmileLeft' || name === 'mouthSmileRight') {
      spoken = Math.max(spoken, w[name] * (1 - jaw * 0.35) * corners);
    } else if (name === 'mouthFrownLeft' || name === 'mouthFrownRight') {
      spoken = Math.max(spoken, w[name] * (1 - jaw * 0.45));
    } else if (name === 'tongueOut') {
      spoken = Math.max(spoken, w[name] * 0.35);
    }
    w[name] = spoken;
  }
  const emphasis = clamp01(speech.prosody);
  w.browInnerUp = Math.max(w.browInnerUp, clamp01(s[I.browInnerUp]!) * 0.85, emphasis * 0.18);
  w.browOuterUpLeft = Math.max(w.browOuterUpLeft, clamp01(s[I.browOuterUpLeft]!) * 0.85, emphasis * 0.14);
  w.browOuterUpRight = Math.max(w.browOuterUpRight, clamp01(s[I.browOuterUpRight]!) * 0.85, emphasis * 0.14);
  w.cheekSquintLeft = Math.max(w.cheekSquintLeft, clamp01(s[I.cheekSquintLeft]!) * 0.7);
  w.cheekSquintRight = Math.max(w.cheekSquintRight, clamp01(s[I.cheekSquintRight]!) * 0.7);
}

// Invert the SDK's gaze calibration only for axes with no explicit morph
// signal. An ARKit lift can carry both representations of the same gaze.
function fillAngularGaze(w: AvatarMorphWeights, gaze: UnifiedFaceFrame['gaze']): void {
  const yaw = MAX_EYE_YAW_RAD, pitch = MAX_EYE_PITCH_RAD;
  if (!w.eyeLookInLeft && !w.eyeLookOutLeft) {
    w.eyeLookOutLeft = clamp01(gaze.leftYawRad / yaw);
    w.eyeLookInLeft = clamp01(-gaze.leftYawRad / yaw);
  }
  if (!w.eyeLookInRight && !w.eyeLookOutRight) {
    w.eyeLookInRight = clamp01(gaze.rightYawRad / yaw);
    w.eyeLookOutRight = clamp01(-gaze.rightYawRad / yaw);
  }
  if (!w.eyeLookUpLeft && !w.eyeLookDownLeft) {
    w.eyeLookUpLeft = clamp01(gaze.leftPitchRad / pitch);
    w.eyeLookDownLeft = clamp01(-gaze.leftPitchRad / pitch);
  }
  if (!w.eyeLookUpRight && !w.eyeLookDownRight) {
    w.eyeLookUpRight = clamp01(gaze.rightPitchRad / pitch);
    w.eyeLookDownRight = clamp01(-gaze.rightPitchRad / pitch);
  }
}

/** Compose named morphs. Angular gaze and head transforms remain available for bone rigs. */
export function composeAvatarFaceFrame(
  input: AvatarFaceInput,
  out: AvatarMorphWeights = {} as AvatarMorphWeights,
): AvatarMorphWeights {
  const { frame, expression, speech, gazeX, gazeY, overrides } = input;
  const track = input.trackedArkit ?? (frame && projectUnifiedFrameToArkit52(frame, input.projectionScratch));
  for (let i = 0; i < ARKIT_COUNT; i++) {
    const name = ARKIT_NAMES[i]!;
    out[name] = Math.max(clamp01(track?.[i] ?? 0), clamp01(expression?.[name] ?? 0));
  }
  for (const name of STYLIZED_EXTRA_MORPHS) {
    out[name] = Math.max(clamp01(frame?.extras?.[name] ?? 0), clamp01(expression?.[name] ?? 0));
  }
  if (frame?.gaze && !input.trackedArkit) fillAngularGaze(out, frame.gaze);
  if (gazeX !== undefined) {
    out.eyeLookOutLeft = out.eyeLookInRight = clamp01(gazeX);
    out.eyeLookInLeft = out.eyeLookOutRight = clamp01(-gazeX);
  }
  if (gazeY !== undefined) {
    out.eyeLookUpLeft = out.eyeLookUpRight = clamp01(gazeY);
    out.eyeLookDownLeft = out.eyeLookDownRight = clamp01(-gazeY);
  }
  let calibrated = false;
  if (isArticulating(speech)) {
    calibrated = speech.calibration === 'full-scale' || speech.source !== 'neural';
    applySpeech(out, speech, calibrated);
  }
  if (overrides) {
    for (const name of ALL_AVATAR_MORPHS) {
      const value = overrides[name];
      if (value !== undefined) out[name] = clamp01(value);
    }
  }
  if (!input.skipMouthConstraint) constrainMouth(out, calibrated);
  // Apply once, after every additive layer and override, so a closed lid seals.
  out.eyeLookUpLeft *= 1 - out.eyeBlinkLeft;
  out.eyeLookDownLeft *= 1 - out.eyeBlinkLeft;
  out.eyeLookUpRight *= 1 - out.eyeBlinkRight;
  out.eyeLookDownRight *= 1 - out.eyeBlinkRight;
  return out;
}
