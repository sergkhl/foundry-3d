import { ARKIT_INDEX as I, ARKIT_NAMES, clamp01, type ArkitName, type AvatarMorphWeights } from './arkitNames.js';
import { copyAudioFaceFrame, type AudioFaceFrame } from './audioFaceFrame.js';
import { smooth } from './motionMath.js';

export interface SpeechApertureConfig {
  /** Contribution of average lower-lip depressors relative to jawOpen (9.6 / 26.2 mm ≈ 0.37). */
  readonly lowerRatio: number;
  /** Contribution of average upper-lip raisers relative to jawOpen (9.9 / 26.2 mm ≈ 0.37). */
  readonly upperRatio: number;
  /** Contribution of mouthFunnel relative to jawOpen (14.4 / 26.2 mm * overlap ≈ 0.45; higher on Explorer). */
  readonly funnelRatio: number;
  /** Soft-compression knee in jawOpen-equivalent units (~12.0 mm). */
  readonly softKnee: number;
  /** Asymptotic peak emphasis ceiling in jawOpen-equivalent units (~14.4 mm). */
  readonly maxAperture: number;
  /** Per-channel speech ceilings. */
  readonly maxJaw: number;
  readonly maxFunnel: number;
  readonly maxPucker: number;
}

const REALISTIC_APERTURE: SpeechApertureConfig = Object.freeze({
  lowerRatio: 0.37,
  upperRatio: 0.37,
  funnelRatio: 0.45,
  softKnee: 0.46,
  maxAperture: 0.55,
  maxJaw: 0.45,
  maxFunnel: 0.38,
  maxPucker: 0.50,
});

// Stylized Explorer bust has 27.3 mm mouthFunnel travel, so funnel is capped at 0.32
// and weighted strongly in the effective vertical aperture budget.
const STYLIZED_EXPLORER_APERTURE: SpeechApertureConfig = Object.freeze({
  lowerRatio: 0.37,
  upperRatio: 0.37,
  funnelRatio: 0.85,
  softKnee: 0.46,
  maxAperture: 0.55,
  maxJaw: 0.48,
  maxFunnel: 0.32,
  maxPucker: 0.52,
});

const STYLIZED_NEKO_APERTURE: SpeechApertureConfig = Object.freeze({
  lowerRatio: 0.37,
  upperRatio: 0.37,
  funnelRatio: 0.50,
  softKnee: 0.46,
  maxAperture: 0.56,
  maxJaw: 0.50,
  maxFunnel: 0.42,
  maxPucker: 0.55,
});

const STYLIZED_FULL_APERTURE: SpeechApertureConfig = Object.freeze({
  lowerRatio: 0.37,
  upperRatio: 0.37,
  funnelRatio: 0.45,
  softKnee: 0.46,
  maxAperture: 0.56,
  maxJaw: 0.50,
  maxFunnel: 0.42,
  maxPucker: 0.55,
});

// On realistic_female_v1.glb, unit jawOpen is 26.2 mm; calm conversational open vowels
// target 10-12 mm (~0.38-0.46 effective opening) with a 14.4 mm (~0.55) peak soft-cap.
export const REALISTIC_FEMALE_LAM_GAINS = Object.freeze({
  jawOpen: 2.75, lower: 0.34, upper: 0.68, mouthPucker: 4.10,
  mouthFunnel: 3.60, mouthClose: 1.20, mouthShrugUpper: 0.50,
});

const fullScale = { archetype: 'realistic', gains: null, aperture: REALISTIC_APERTURE } as const;
export const SPEECH_CALIBRATION_PROFILES = Object.freeze({
  'realistic-female-v1/lam-int8': {
    archetype: 'realistic', gains: REALISTIC_FEMALE_LAM_GAINS, aperture: REALISTIC_APERTURE,
  },
  'realistic-female-v1/full-scale': fullScale,
  'realistic-female-v1/dsp': fullScale,
  'stylized-neko/lam-int8': {
    archetype: 'stylized',
    gains: {
      jawOpen: 1.75, lower: 0.30, upper: 0.58, mouthPucker: 1.25,
      mouthFunnel: 1.70, mouthClose: 1.65, mouthShrugUpper: 0.55,
    },
    aperture: STYLIZED_NEKO_APERTURE,
  },
  'stylized-explorer/lam-int8': {
    archetype: 'stylized',
    gains: {
      jawOpen: 1.85, lower: 0.36, upper: 0.64, mouthPucker: 1.45,
      mouthFunnel: 1.75, mouthClose: 1.55, mouthShrugUpper: 0.65,
    },
    aperture: STYLIZED_EXPLORER_APERTURE,
  },
  'stylized/full-scale': { archetype: 'stylized', gains: null, aperture: STYLIZED_FULL_APERTURE },
} as const);

export type SpeechCalibrationProfile = keyof typeof SPEECH_CALIBRATION_PROFILES;

export function isRawLam(frame: Readonly<AudioFaceFrame>): boolean {
  // Accept both client 'raw-lam-int8', wire 'lam-int8', and legacy untagged neural packets.
  // Explicit 'dsp', 'viseme', or 'full-scale' packets are never raw LAM.
  return frame.source === 'neural'
    && frame.calibration !== 'full-scale'
    && (frame.neuralBlend ?? 1) === 1;
}

const named = Object.fromEntries(ARKIT_NAMES.map(key => [key, key])) as { [K in ArkitName]: K };

/** A seal limits the available travel, even on tracked inputs. Caps avoid
 * repeatedly multiplying a frame as it passes through several compositors. */
export function lipOpeningLimit(close: number): number {
  return 1 - smooth((close - 0.18) / 0.62);
}

function apertureOf<K extends string | number>(
  w: Record<K, number>, i: Record<ArkitName, K>, aperture: SpeechApertureConfig,
): number {
  const lowerAvg = (w[i.mouthLowerDownLeft] + w[i.mouthLowerDownRight]) * 0.5;
  const upperAvg = (w[i.mouthUpperUpLeft] + w[i.mouthUpperUpRight]) * 0.5;
  return w[i.jawOpen]
    + aperture.lowerRatio * lowerAvg
    + aperture.upperRatio * upperAvg
    + aperture.funnelRatio * w[i.mouthFunnel];
}

/** Effective vertical mouth opening in jawOpen-equivalent units for a given rig profile. */
export function effectiveMouthAperture(
  w: Readonly<AvatarMorphWeights> | Float32Array,
  profile: SpeechCalibrationProfile = 'realistic-female-v1/lam-int8',
): number {
  const { aperture } = SPEECH_CALIBRATION_PROFILES[profile];
  if (w instanceof Float32Array) return apertureOf<number>(w, I, aperture);
  return apertureOf<ArkitName>(w as AvatarMorphWeights, named, aperture);
}

function scaleOpening<K extends string | number>(w: Record<K, number>, i: Record<ArkitName, K>, scale: number): void {
  w[i.jawOpen] *= scale;
  w[i.mouthLowerDownLeft] *= scale;
  w[i.mouthLowerDownRight] *= scale;
  w[i.mouthUpperUpLeft] *= scale;
  w[i.mouthUpperUpRight] *= scale;
  w[i.mouthFunnel] *= scale;
}

function compressAperture<K extends string | number>(
  w: Record<K, number>, i: Record<ArkitName, K>, aperture: SpeechApertureConfig,
): void {
  w[i.mouthFunnel] = Math.min(w[i.mouthFunnel], aperture.maxFunnel);
  const eff = apertureOf(w, i, aperture);
  if (eff <= aperture.softKnee) return;
  const span = Math.max(1e-4, aperture.maxAperture - aperture.softKnee);
  const compressed = aperture.softKnee + span * Math.tanh((eff - aperture.softKnee) / span);
  scaleOpening(w, i, compressed / eff);
}

/** Smoothly soft-compress vertical aperture above conversational knee toward the peak ceiling.
 * Call once at the speech producer / normalizer boundary (not inside repeated loops). */
export function compressSpeechAperture(
  w: AvatarMorphWeights | Float32Array,
  profile: SpeechCalibrationProfile = 'realistic-female-v1/lam-int8',
): void {
  const { aperture } = SPEECH_CALIBRATION_PROFILES[profile];
  if (w instanceof Float32Array) compressAperture<number>(w, I, aperture);
  else compressAperture<ArkitName>(w, named, aperture);
}

function applyClosure<K extends string | number>(
  w: Record<K, number>, i: Record<ArkitName, K>, contact: number,
): void {
  const c = clamp01(contact);
  if (!c) return;
  const open = 1 - c;
  w[i.jawOpen] *= open;
  w[i.tongueOut] *= open;
  w[i.mouthLowerDownLeft] *= open;
  w[i.mouthLowerDownRight] *= open;
  w[i.mouthUpperUpLeft] *= open;
  w[i.mouthUpperUpRight] *= open;
  w[i.mouthFunnel] *= open;
  w[i.mouthPucker] *= open;
  w[i.mouthStretchLeft] *= open;
  w[i.mouthStretchRight] *= open;
  w[i.mouthClose] = Math.max(w[i.mouthClose], 0.88 * c);
  w[i.mouthPressLeft] = Math.max(w[i.mouthPressLeft], 0.36 * c);
  w[i.mouthPressRight] = Math.max(w[i.mouthPressRight], 0.36 * c);
}

/** Blend a continuous bilabial closure [0, 1] onto pre-dynamics speech weights. */
export function applyBilabialClosure(w: AvatarMorphWeights | Float32Array, contact: number): void {
  if (w instanceof Float32Array) applyClosure<number>(w, I, contact);
  else applyClosure<ArkitName>(w, named, contact);
}

function constrain<K extends string | number>(
  w: Record<K, number>, i: Record<ArkitName, K>, speech: boolean, aperture: SpeechApertureConfig,
): void {
  const open = lipOpeningLimit(w[i.mouthClose]);
  if (open < 1) {
    w[i.jawOpen] = Math.min(w[i.jawOpen], open);
    w[i.mouthLowerDownLeft] = Math.min(w[i.mouthLowerDownLeft], open);
    w[i.mouthLowerDownRight] = Math.min(w[i.mouthLowerDownRight], open);
    w[i.mouthUpperUpLeft] = Math.min(w[i.mouthUpperUpLeft], open);
    w[i.mouthUpperUpRight] = Math.min(w[i.mouthUpperUpRight], open);
    w[i.tongueOut] = Math.min(w[i.tongueOut], open);
  }
  if (!speech) return;
  // Per-profile funnel cap (e.g. stylized-explorer <= 0.32) before round/spread arbitration.
  w[i.mouthFunnel] = Math.min(w[i.mouthFunnel], aperture.maxFunnel);
  // A weak hint of rounding must leave the corners of /i/ and /e/ alone.
  const round = Math.min(open, Math.max(w[i.mouthPucker], w[i.mouthFunnel]));
  const spread = Math.max(w[i.mouthStretchLeft], w[i.mouthStretchRight], w[i.mouthSmileLeft], w[i.mouthSmileRight]);
  // Near a tie ease both toward neutral. Otherwise only the weaker group
  // is capped. It ends below the tie threshold, making this projection stable
  // when the client, composer and driver see the same pose.
  const strong = Math.max(round, spread), weak = Math.min(round, spread);
  const threshold = Math.max(0.16, 0.6 * strong);
  const tie = weak > threshold ? smooth((weak - threshold) / (strong - threshold)) : 0;
  const high = strong - (strong - 0.16) * tie;
  const low = 0.16 * (1 - smooth((high - 0.16) / 0.28));
  const roundLimit = Math.min(open, round >= spread ? high : low);
  const spreadLimit = spread >= round ? high : low;
  w[i.mouthPucker] = Math.min(w[i.mouthPucker], roundLimit);
  w[i.mouthFunnel] = Math.min(w[i.mouthFunnel], roundLimit);
  w[i.mouthStretchLeft] = Math.min(w[i.mouthStretchLeft], spreadLimit);
  w[i.mouthStretchRight] = Math.min(w[i.mouthStretchRight], spreadLimit);
  w[i.mouthSmileLeft] = Math.min(w[i.mouthSmileLeft], spreadLimit);
  w[i.mouthSmileRight] = Math.min(w[i.mouthSmileRight], spreadLimit);
  // Idempotent safety ceiling on combined vertical mouth aperture.
  const eff = apertureOf(w, i, aperture);
  if (eff > aperture.maxAperture) {
    scaleOpening(w, i, aperture.maxAperture / eff);
  }
}

export function constrainMouth(
  w: AvatarMorphWeights | Float32Array,
  speech = true,
  profile: SpeechCalibrationProfile = 'realistic-female-v1/lam-int8',
): void {
  const { aperture } = SPEECH_CALIBRATION_PROFILES[profile];
  if (w instanceof Float32Array) constrain<number>(w, I, speech, aperture);
  else constrain<ArkitName>(w, named, speech, aperture);
}

const lower = [I.mouthLowerDownLeft, I.mouthLowerDownRight];
const upper = [I.mouthUpperUpLeft, I.mouthUpperUpRight];

/** Convert one unblended packet to rig scale. Safe to call on an already
 * calibrated frame. The destination may alias the input if the caller owns it. */
export function calibrateSpeechFrame(
  out: AudioFaceFrame, frame: Readonly<AudioFaceFrame>,
  profile: SpeechCalibrationProfile = 'realistic-female-v1/lam-int8',
): AudioFaceFrame {
  const { archetype, gains, aperture } = SPEECH_CALIBRATION_PROFILES[profile];
  const w = copyAudioFaceFrame(out, frame).weights;
  if (gains && isRawLam(frame)) {
    const real = archetype === 'realistic';
    // Drive dynamically from measured speech energy with a responsive 0.52 conversational floor.
    const drive = 0.52 + 0.48 * smooth(clamp01(frame.energy) / 0.55);
    const round = Math.min(
      aperture.maxPucker,
      clamp01((w[I.mouthPucker]! - (real ? 0.011 : 0.008)) * gains.mouthPucker),
    );
    const back = real ? round : 0;
    const jaw = clamp01((w[I.jawOpen]! - (real ? 0.016 : 0.018)) * gains.jawOpen);
    w[I.jawOpen] = Math.min(aperture.maxJaw, (jaw * (1 - 0.36 * back) + 0.06 * back) * drive);
    w[I.mouthPucker] = round;
    w[I.mouthFunnel] = Math.min(
      aperture.maxFunnel,
      clamp01((w[I.mouthFunnel]! * gains.mouthFunnel + 0.34 * back) * (real ? (0.55 + 0.45 * drive) : drive)),
    );
    w[I.mouthClose] = clamp01((w[I.mouthClose]! - 0.008) * gains.mouthClose);
    w[I.mouthShrugUpper] = clamp01((w[I.mouthShrugUpper]! - 0.055) * gains.mouthShrugUpper);
    for (const index of lower) w[index] = clamp01((w[index]! - 0.032) * gains.lower) * drive * (1 - 0.41 * back);
    for (const index of upper) w[index] = clamp01((w[index]! - 0.027) * gains.upper) * drive * (1 - 0.50 * back);
    compressAperture<number>(w, I, aperture);
  }
  out.calibration = 'full-scale';
  constrain<number>(w, I, true, aperture);
  return out;
}

/** Backwards-compatible portrait entry point. */
export function calibrateStylizedSpeech(
  out: AudioFaceFrame, frame: Readonly<AudioFaceFrame>, supportsCatExtras: boolean,
): AudioFaceFrame {
  return calibrateSpeechFrame(out, frame, supportsCatExtras ? 'stylized-neko/lam-int8' : 'stylized-explorer/lam-int8');
}
