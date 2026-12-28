import { Euler, Quaternion, type Object3D } from 'three/webgpu';
import {
  ALL_AVATAR_MORPHS, ARKIT_COUNT, ARKIT_INDEX, SPEECH_MOUTH_CHANNELS, STYLIZED_EXTRA_MORPHS, clamp01,
  type AvatarMorphName, type AvatarMorphWeights, type PartialMorphWeights,
} from './arkitNames.js';
import { copyAudioFaceFrame, createEmptyAudioFaceFrame, type AudioFaceFrame } from './audioFaceDsp.js';
import { composeAvatarFaceFrame, type UnifiedFaceFrame } from './unifiedFaceFrame.js';

export {
  ARKIT_COUNT, ARKIT_INDEX, ARKIT_NAMES, STYLIZED_EXTRA_MORPHS, clamp01,
  type ArkitName, type AvatarMorphName, type AvatarMorphWeights, type PartialMorphWeights,
} from './arkitNames.js';
export {
  AudioFaceDsp, copyAudioFaceFrame, createEmptyAudioFaceFrame, type AudioFaceFrame,
} from './audioFaceDsp.js';

export interface TutorFaceDriverOptions {
  /** Opt in only when passing unscaled lam-int8 packets to the fitted GNM portrait. */
  speechProfile?: 'realistic-female-v1/lam-int8';
  /** Enable the five optional ear/tail channels and the paw pose hint. */
  supportsCatExtras?: boolean;
  /** Dedicated portrait mode keeps study cues and omits world escalation. */
  suppressWorldBeats?: boolean;
  /** Stable per-tutor seed for blinks, ear flicks and small changes of fixation. */
  seed?: number;
}

export interface TutorFaceInput {
  /** Elapsed seconds. Use zero to sample a pose without easing. */
  dt: number;
  /** Optional absolute animation clock. Defaults to integrated dt. */
  timeSec?: number;
  activity?: string;
  stress?: number;
  catastrophe?: boolean;
  /** Pass null for silence. Omit for standalone animation or tracked lip motion. */
  speech?: Readonly<AudioFaceFrame> | null;
  /** Optional phoneme alignment. 1 seals /m/, /p/ or /b/. The stronger of this and neural contact wins. */
  bilabialContact?: number;
  muted?: boolean;
  trackedFrame?: Readonly<UnifiedFaceFrame> | null;
  /** Normalized target in [-1, 1]. Positive X is character-left, positive Y is up. */
  gazeX?: number;
  gazeY?: number;
  reducedMotion?: boolean;
  paused?: boolean;
}

export interface TutorFacePoseOutput {
  readonly weights: Readonly<AvatarMorphWeights>;
  /** Local YXZ bone offsets for a Y-up, +Z-forward rig. Negative pitch lifts the chin. */
  readonly headYawRad: number;
  readonly headPitchRad: number;
  readonly headRollRad: number;
  readonly neckYawRad: number;
  readonly neckPitchRad: number;
  /** UnifiedFaceFrame conventions. Positive eye pitch looks up, positive yaw looks left. */
  readonly leftEyeYawRad: number;
  readonly leftEyePitchRad: number;
  readonly rightEyeYawRad: number;
  readonly rightEyePitchRad: number;
  readonly eyeBlinkLeft: number;
  readonly eyeBlinkRight: number;
  readonly pawCurl: number;
  readonly activeReaction: TutorReactionId | null;
  readonly speechSource: AudioFaceFrame['source'];
  readonly neuralBlend: number;
  readonly stress: number;
  readonly catastrophe: boolean;
}

export interface TutorFaceInspection {
  readonly activeReaction: TutorReactionId | null;
  readonly speechSource: AudioFaceFrame['source'];
  readonly neuralBlend: number;
  readonly headYawRad: number;
  readonly headPitchRad: number;
  readonly headRollRad: number;
  readonly pawCurl: number;
  readonly activeWeights: Record<string, number>;
  readonly availableReactions: TutorReactionId[];
}

type Joint = Pick<Object3D, 'quaternion'>;
type EyeShadow = { uBlinkAmount: { value: number } };
type MorphMesh = {
  morphTargetDictionary?: Readonly<Record<string, number>>;
  morphTargetInfluences?: number[] | Float32Array;
};

export interface TutorFaceRigTargets {
  meshes?: readonly MorphMesh[];
  neck?: Joint | null;
  head?: Joint | null;
  leftEye?: Joint | null;
  rightEye?: Joint | null;
  leftEyeMaterial?: EyeShadow | null;
  rightEyeMaterial?: EyeShadow | null;
}

interface ReactionPose {
  readonly weights: Readonly<PartialMorphWeights>;
  readonly headRollRad?: number;
  readonly headPitchRad?: number;
  readonly pawCurl?: number;
  readonly gazeOffset?: readonly [number, number];
}

interface ReactionSpec extends ReactionPose {
  readonly durationSec: number;
  readonly attackSec: number;
  readonly releaseSec: number;
  /** A complete replacement pose so exaggerated channels cannot leak into human faces. */
  readonly human?: ReactionPose;
}

const studyReactions = {
  cat_smile: {
    durationSec: 2.2, attackSec: 0.16, releaseSec: 0.55, headRollRad: 0.08, pawCurl: 0.35,
    weights: {
      mouthSmileLeft: 0.72, mouthSmileRight: 0.72, mouthDimpleLeft: 0.56, mouthDimpleRight: 0.56,
      mouthUpperUpLeft: 0.22, mouthUpperUpRight: 0.22, jawOpen: 0.12,
      cheekSquintLeft: 0.42, cheekSquintRight: 0.42, eyeSquintLeft: 0.35, eyeSquintRight: 0.35,
      earTwitchLeft: 0.48, tailWagLeft: 0.55,
    },
    human: {
      headRollRad: 0.04,
      weights: { mouthSmileLeft: 0.49, mouthSmileRight: 0.46, mouthDimpleLeft: 0.13,
        mouthDimpleRight: 0.11, cheekSquintLeft: 0.22, cheekSquintRight: 0.21 },
    },
  },
  purr_happy: {
    durationSec: 2.6, attackSec: 0.18, releaseSec: 0.65, headRollRad: 0.14, headPitchRad: -0.05, pawCurl: 0.65,
    weights: {
      eyeBlinkLeft: 1, eyeBlinkRight: 1, eyeSquintLeft: 0.25, eyeSquintRight: 0.25,
      cheekSquintLeft: 0.72, cheekSquintRight: 0.72, mouthSmileLeft: 0.9, mouthSmileRight: 0.9,
      mouthDimpleLeft: 0.58, mouthDimpleRight: 0.58, jawOpen: 0.2,
      earTwitchLeft: 0.35, earTwitchRight: 0.35, tailWagLeft: 0.85,
    },
    human: {
      headRollRad: 0.055, headPitchRad: -0.025,
      weights: { mouthSmileLeft: 0.68, mouthSmileRight: 0.65, mouthDimpleLeft: 0.18, mouthDimpleRight: 0.17,
        cheekSquintLeft: 0.44, cheekSquintRight: 0.42, eyeSquintLeft: 0.17, eyeSquintRight: 0.16 },
    },
  },
  wink_blep: {
    durationSec: 2, attackSec: 0.12, releaseSec: 0.45, headRollRad: -0.17, pawCurl: 0.72,
    weights: {
      eyeBlinkRight: 1, eyeSquintRight: 0.25, cheekSquintRight: 0.58, eyeWideLeft: 0.3, browOuterUpLeft: 0.55,
      mouthSmileLeft: 0.76, mouthSmileRight: 0.52, mouthDimpleLeft: 0.45, jawOpen: 0.48, tongueOut: 0.82,
      earTwitchRight: 0.85, tailWagRight: 0.75,
    },
    human: {
      headRollRad: -0.065,
      weights: { eyeBlinkRight: 1, cheekSquintRight: 0.32, cheekSquintLeft: 0.17, browOuterUpLeft: 0.23,
        mouthSmileLeft: 0.54, mouthSmileRight: 0.38, mouthDimpleLeft: 0.21 },
    },
  },
  curious_tilt: {
    durationSec: 2.4, attackSec: 0.2, releaseSec: 0.55, headRollRad: 0.2, headPitchRad: -0.04, pawCurl: 0.28,
    weights: { eyeWideLeft: 0.38, eyeWideRight: 0.38, browInnerUp: 0.32, browOuterUpLeft: 0.48,
      browOuterUpRight: 0.22, mouthSmileLeft: 0.34, mouthSmileRight: 0.34, mouthDimpleLeft: 0.3,
      mouthDimpleRight: 0.3, earTwitchLeft: 0.82, tailWagLeft: 0.35 },
    human: {
      headRollRad: 0.115, headPitchRad: -0.025,
      weights: { eyeWideLeft: 0.11, eyeWideRight: 0.1, browInnerUp: 0.17, browOuterUpLeft: 0.29,
        browOuterUpRight: 0.14, mouthSmileLeft: 0.23, mouthSmileRight: 0.2 },
    },
  },
  ear_perk: {
    durationSec: 1.5, attackSec: 0.1, releaseSec: 0.42, headRollRad: -0.09,
    weights: { eyeWideLeft: 0.28, eyeWideRight: 0.28, browOuterUpLeft: 0.36,
      browOuterUpRight: 0.36, earTwitchRight: 0.92, tailWagRight: 0.4 },
    human: { headRollRad: -0.042, weights: { browOuterUpLeft: 0.16, browOuterUpRight: 0.2,
      eyeWideLeft: 0.1, eyeWideRight: 0.1 } },
  },
  thinking: {
    durationSec: 3, attackSec: 0.24, releaseSec: 0.65, headRollRad: -0.12, headPitchRad: -0.08,
    gazeOffset: [0.42, 0.48],
    weights: { browInnerUp: 0.34, browDownRight: 0.3, browOuterUpLeft: 0.42, eyeSquintRight: 0.28,
      mouthPucker: 0.36, mouthLeft: 0.28, mouthShrugLower: 0.26, earTwitchLeft: 0.55 },
    human: {
      headRollRad: -0.055, headPitchRad: -0.03, gazeOffset: [0.25, 0.18],
      weights: { browInnerUp: 0.16, browDownRight: 0.22, browOuterUpLeft: 0.18,
        eyeSquintRight: 0.12, mouthPucker: 0.13, mouthLeft: 0.1 },
    },
  },
  pout_puff: {
    durationSec: 2.4, attackSec: 0.14, releaseSec: 0.6, headRollRad: -0.11, headPitchRad: 0.05,
    weights: { cheekPuff: 0.72, noseSneerLeft: 0.42, noseSneerRight: 0.42, browDownLeft: 0.58,
      browDownRight: 0.58, eyeSquintLeft: 0.32, eyeSquintRight: 0.32, mouthPucker: 0.56,
      mouthShrugLower: 0.52, mouthFrownLeft: 0.45, mouthFrownRight: 0.45, earFlatten: 0.58, tailWagRight: 0.65 },
    human: { headRollRad: -0.04, headPitchRad: 0.028, weights: {
      browDownLeft: 0.2, browDownRight: 0.26, browInnerUp: 0.12, mouthPucker: 0.21,
      mouthPressLeft: 0.12, mouthPressRight: 0.12, mouthShrugLower: 0.08,
    } },
  },
  startled_flinch: {
    durationSec: 1.8, attackSec: 0.08, releaseSec: 0.55, headRollRad: 0.07,
    headPitchRad: -0.09, gazeOffset: [0, 0.55],
    weights: { eyeWideLeft: 0.95, eyeWideRight: 0.95, browInnerUp: 0.85, browOuterUpLeft: 0.72,
      browOuterUpRight: 0.72, jawOpen: 0.52, mouthFunnel: 0.38, mouthFrownLeft: 0.32,
      mouthFrownRight: 0.32, earFlatten: 0.95 },
    human: { headPitchRad: -0.045, weights: { eyeWideLeft: 0.33, eyeWideRight: 0.33,
      browInnerUp: 0.42, browOuterUpLeft: 0.28, browOuterUpRight: 0.28 } },
  },
  alarmed_sky: {
    durationSec: 2.6, attackSec: 0.1, releaseSec: 0.65, headRollRad: -0.08, headPitchRad: -0.2,
    gazeOffset: [-0.15, 0.82],
    weights: { eyeWideLeft: 0.9, eyeWideRight: 0.9, browInnerUp: 0.95, browDownLeft: 0.28, browDownRight: 0.28,
      jawOpen: 0.46, mouthStretchLeft: 0.34, mouthStretchRight: 0.34,
      mouthFrownLeft: 0.55, mouthFrownRight: 0.55, earFlatten: 1 },
    human: { headPitchRad: -0.115, gazeOffset: [-0.1, 0.65], weights: {
      eyeWideLeft: 0.4, eyeWideRight: 0.4, browInnerUp: 0.5, mouthFrownLeft: 0.22, mouthFrownRight: 0.22,
    } },
  },
  attentive_concern: {
    durationSec: 2.2, attackSec: 0.21, releaseSec: 0.7, headPitchRad: 0.025,
    weights: { browInnerUp: 0.27, browDownLeft: 0.09, browDownRight: 0.11,
      mouthFrownLeft: 0.1, mouthFrownRight: 0.1 },
  },
  relieved_sigh: {
    durationSec: 2.2, attackSec: 0.2, releaseSec: 0.75, headRollRad: 0.06, headPitchRad: 0.04,
    weights: { eyeBlinkLeft: 0.62, eyeBlinkRight: 0.62, browInnerUp: 0.22, mouthSmileLeft: 0.55,
      mouthSmileRight: 0.55, mouthDimpleLeft: 0.35, mouthDimpleRight: 0.35, jawOpen: 0.16,
      mouthFunnel: 0.18, earTwitchLeft: 0.38, earTwitchRight: 0.28, tailWagLeft: 0.45 },
    human: { headPitchRad: 0.04, weights: { eyeSquintLeft: 0.12, eyeSquintRight: 0.12,
      browInnerUp: 0.12, mouthSmileLeft: 0.31, mouthSmileRight: 0.32, cheekSquintLeft: 0.17, cheekSquintRight: 0.17 } },
  },
  encourage: {
    durationSec: 2, attackSec: 0.18, releaseSec: 0.55, headRollRad: 0.11,
    weights: { browInnerUp: 0.36, eyeSquintLeft: 0.32, eyeSquintRight: 0.32, cheekSquintLeft: 0.35,
      cheekSquintRight: 0.35, mouthSmileLeft: 0.64, mouthSmileRight: 0.64, mouthDimpleLeft: 0.4,
      mouthDimpleRight: 0.4, earTwitchRight: 0.48, tailWagLeft: 0.42 },
    human: { headRollRad: 0.055, weights: { browInnerUp: 0.19, eyeSquintLeft: 0.09, eyeSquintRight: 0.09,
      cheekSquintLeft: 0.25, cheekSquintRight: 0.24, mouthSmileLeft: 0.43, mouthSmileRight: 0.44 } },
  },
} satisfies Record<string, ReactionSpec>;

const reactions = {
  ...studyReactions,
  warm_smile: studyReactions.cat_smile,
  celebrate: studyReactions.purr_happy,
  gentle_nudge: studyReactions.encourage,
};
export type TutorReactionId = keyof typeof reactions;
export const TUTOR_REACTIONS: Readonly<Record<TutorReactionId, ReactionSpec>> = Object.freeze(reactions);
export const TUTOR_REACTION_IDS = Object.freeze(Object.keys(reactions) as TutorReactionId[]);

function zeroWeights(): AvatarMorphWeights {
  return Object.fromEntries(ALL_AVATAR_MORPHS.map(name => [name, 0])) as AvatarMorphWeights;
}

function bounded(v: number, limit = 1): number {
  return Number.isFinite(v) ? Math.max(-limit, Math.min(limit, v)) : 0;
}

function smooth(u: number): number {
  const t = clamp01(u);
  return t * t * (3 - 2 * t);
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

// The pause at full closure makes the seal visible even at 30 Hz.
function blink(age: number): number {
  return smooth(age / 0.055) * (1 - smooth((age - 0.095) / 0.095));
}

function noise(seed: number, index: number): number {
  let x = Math.imul(seed ^ index, 0x45d9f3b);
  x = Math.imul(x ^ (x >>> 16), 0x45d9f3b);
  return ((x ^ (x >>> 16)) >>> 0) / 0x100000000;
}

const MOUTH = new Set<AvatarMorphName>(SPEECH_MOUTH_CHANNELS);
const DEFER_LIDS = { eyeBlinkLeft: 0, eyeBlinkRight: 0 };

function closeLips(w: AvatarMorphWeights): void {
  w.jawOpen = w.tongueOut = w.mouthFunnel = 0;
  w.mouthLowerDownLeft = w.mouthLowerDownRight = w.mouthUpperUpLeft = w.mouthUpperUpRight = 0;
}

// Gains are calibrated against the GNM wet edges in millimeters. A unit
// jaw opens 24 mm, whereas raw lam-int8 voiced jaw peaks are near 0.19.
export const REALISTIC_FEMALE_LAM_GAINS = Object.freeze({
  jawOpen: 3.42, lower: 0.38, upper: 0.89, mouthPucker: 5.35,
  mouthFunnel: 5.3, mouthClose: 1.2, mouthShrugUpper: 0.55,
});

function calibratePortrait(frame: AudioFaceFrame): void {
  const s = frame.weights, i = ARKIT_INDEX, gain = REALISTIC_FEMALE_LAM_GAINS;
  const round = Math.min(0.63, clamp01((s[i.mouthPucker]! - 0.011) * gain.mouthPucker));
  const funnel = Math.min(0.55, clamp01(s[i.mouthFunnel]! * gain.mouthFunnel + 0.49 * round));
  // Avoid adding a stretched smile, a large jaw excursion and a funnel on
  // the same vowel. Quiet releases get less travel than a sustained vowel.
  const drive = 0.72 + 0.28 * smooth(frame.energy / 0.33);
  const jaw = clamp01((s[i.jawOpen]! - 0.016) * gain.jawOpen);
  s[i.jawOpen] = Math.min(0.64, jaw * (1 - 0.36 * round) + 0.09 * round) * drive;
  s[i.mouthPucker] = round;
  s[i.mouthFunnel] = funnel;
  s[i.mouthClose] = clamp01((s[i.mouthClose]! - 0.008) * gain.mouthClose);
  s[i.mouthShrugUpper] = clamp01((s[i.mouthShrugUpper]! - 0.055) * gain.mouthShrugUpper);
  for (const index of [i.mouthLowerDownLeft, i.mouthLowerDownRight]) {
    s[index] = clamp01((s[index]! - 0.032) * gain.lower) * drive * (1 - 0.41 * round);
  }
  for (const index of [i.mouthUpperUpLeft, i.mouthUpperUpRight]) {
    s[index] = clamp01((s[index]! - 0.027) * gain.upper) * drive * (1 - 0.50 * round);
  }
}

/** One short seal per LAM mouthClose crest. Keep scalars because suppliers reuse the packet. */
class NeuralBilabialDetector {
  private lastClose = 0;
  private lastEnergy = 0;
  private lastPucker = 0;
  private peak = 0;
  private trough = 0;
  private ageSec = 0;

  sample(speech: Readonly<AudioFaceFrame> | null, dt: number): number {
    if (speech?.source !== 'neural') {
      this.lastClose = this.lastEnergy = this.lastPucker = 0;
      this.peak = this.trough = this.ageSec = 0;
      return 0;
    }

    // Zero-easing pose sweeps still sample successive 30 Hz LAM packets.
    const step = dt || 1 / 30;
    const w = speech.weights, i = ARKIT_INDEX;
    const jaw = w[i.jawOpen]!, close = clamp01(w[i.mouthClose]!), energy = clamp01(speech.energy);
    const pucker = w[i.mouthPucker]!;
    const delta = close - this.lastClose;
    const burst = energy - this.lastEnergy > 0.2;
    const puckering = pucker > this.lastPucker;
    this.lastClose = close;
    this.lastEnergy = energy;
    this.lastPucker = pucker;

    // A small jaw alone also occurs at rest. Require absolute closure effort
    // and dominance over the jaw, including on pre-scaled stylized packets.
    const narrow = jaw < 0.12 && close >= 0.055 && close >= 1.5 * jaw;
    if (this.peak) {
      this.ageSec += step;
      this.peak = Math.max(this.peak, close);
      // The ratio can stay high well into a vowel. Release on the first
      // burst past the crest, a clear fall, or 100 ms of sustained contact.
      const release = delta <= 0 && (burst || (energy > 0.3 && close < this.peak));
      if (narrow && !release && close >= 0.85 * this.peak && this.ageSec < 0.1 - 1e-6) return 1;
      this.peak = 0;
      this.trough = close;
      return 0;
    }

    // A second stop can occur before the jaw opens again. Require a new
    // upswing from the intervening minimum so a flat tail cannot re-trigger.
    this.trough = Math.min(this.trough, close);
    if (!narrow || close < 1.25 * this.trough) return 0;
    const pressed = Math.min(w[i.mouthPressLeft]!, w[i.mouthPressRight]!) >= 0.015;
    // A slow render tick can skip the crest. Allow one 8-bit step plus
    // Float32 rounding only if a bilateral press confirms it before the burst.
    const falling = delta < -1 / 255 - 1e-7;
    if (delta <= 0 && (!pressed || falling || burst)) return 0;

    // A quiet stop almost shuts the jaw. Voiced /m/ and /b/ can instead
    // show a strong close and very little upper lift relative to lowerDown.
    const lower = (w[i.mouthLowerDownLeft]! + w[i.mouthLowerDownRight]!) * 0.5;
    const upper = (w[i.mouthUpperUpLeft]! + w[i.mouthUpperUpRight]!) * 0.5;
    const smallJaw = jaw < 0.035;
    const strong = close >= 0.08 && close - jaw >= 0.05;
    const tucked = close >= 1.8 * jaw && lower >= 0.3;
    const closing = (strong || tucked) && (smallJaw || upper <= 0.15 * lower);
    if (!pressed && !closing && !(smallJaw && energy < 0.25)) return 0;

    // Rounded vowels also narrow the jaw. LAM's funnel is weaker than
    // pucker. Compare their combined strength with the closing effort.
    // Allow more rounding on a fast stop than on a slow, protruding vowel.
    const round = pucker + 1.5 * w[i.mouthFunnel]!;
    const lifting = puckering && upper > 2 * jaw && energy > 0.05;
    const protruding = delta < 0.2 * step || (puckering && energy > 0.4);
    if (round > 3.3 * close || (protruding && round > 2.6 * close) || (lifting && round > 1.6 * close)) {
      return 0;
    }

    this.peak = close;
    this.ageSec = 0;
    return 1;
  }
}

/** Audio suppliers reuse their Float32Array, including across source changes. */
class SpeechMixer {
  private readonly dsp = createEmptyAudioFaceFrame();
  private readonly neural = createEmptyAudioFaceFrame();
  private readonly mixed = createEmptyAudioFaceFrame();
  blend = 0;

  sample(speech: Readonly<AudioFaceFrame> | null, dt: number, portrait = false): AudioFaceFrame | null {
    const out = this.mixed;
    if (!speech) {
      out.source = 'none';
      this.blend = 0;
      return null;
    }
    const neural = speech.source === 'neural';
    const current = copyAudioFaceFrame(neural ? this.neural : this.dsp, speech);
    if (neural && portrait) calibratePortrait(current);
    // A fresh utterance has no valid other tier. Never mix in the previous turn.
    if (out.source === 'none') this.blend = Number(neural);
    else this.blend = clamp01(this.blend + (neural ? dt : -dt) / 0.25);
    if (this.blend < 1e-8) this.blend = 0;
    if (this.blend > 1 - 1e-8) this.blend = 1;
    if (this.blend === Number(neural)) return copyAudioFaceFrame(out, current);
    out.source = speech.source;
    out.speaking = speech.speaking;
    out.energy = lerp(this.dsp.energy, this.neural.energy, this.blend);
    out.prosody = lerp(this.dsp.prosody, this.neural.prosody, this.blend);
    for (let i = 0; i < ARKIT_COUNT; i++) {
      out.weights[i] = lerp(this.dsp.weights[i]!, this.neural.weights[i]!, this.blend);
    }
    return out;
  }
}

/**
 * Stateful study reactions, procedural life and audio articulation for one tutor.
 * The pose and weights are reused. Copy them if retaining a frame for playback.
 */
export class TutorFaceDriver {
  readonly supportsCatExtras: boolean;
  readonly suppressWorldBeats: boolean;
  private readonly seed: number;
  private readonly portrait: boolean;
  private readonly bilabials = new NeuralBilabialDetector();
  private readonly mixer = new SpeechMixer();
  private readonly projection = new Float32Array(ARKIT_COUNT);
  private readonly expression = zeroWeights();
  private readonly target = zeroWeights();
  private readonly smoothed = zeroWeights();
  private readonly weights = zeroWeights();
  private readonly rotation = new Quaternion();
  private readonly angles = new Euler(0, 0, 0, 'YXZ');
  private readonly rest = new WeakMap<Joint, Quaternion>();
  private time = 0;
  private activity = '';
  private smileCycle = 0;
  private reaction: { id: TutorReactionId; age: number; intensity: number } | null = null;
  private debug: Readonly<PartialMorphWeights> | null = null;
  private readonly pose = {
    weights: this.weights,
    headYawRad: 0, headPitchRad: 0, headRollRad: 0, neckYawRad: 0, neckPitchRad: 0,
    leftEyeYawRad: 0, leftEyePitchRad: 0, rightEyeYawRad: 0, rightEyePitchRad: 0,
    eyeBlinkLeft: 0, eyeBlinkRight: 0, pawCurl: 0,
    activeReaction: null as TutorReactionId | null,
    speechSource: 'none' as AudioFaceFrame['source'],
    neuralBlend: 0, stress: 0, catastrophe: false,
  };

  constructor(options: TutorFaceDriverOptions = {}) {
    this.supportsCatExtras = options.supportsCatExtras ?? false;
    this.portrait = !this.supportsCatExtras && options.speechProfile === 'realistic-female-v1/lam-int8';
    this.suppressWorldBeats = options.suppressWorldBeats ?? false;
    this.seed = (options.seed ?? 17) | 0;
  }

  triggerReaction(id: TutorReactionId, intensity = 1): void {
    if (!Object.hasOwn(TUTOR_REACTIONS, id)) return;
    if (this.suppressWorldBeats && id === 'alarmed_sky') id = 'attentive_concern';
    this.reaction = { id, age: 0, intensity: Math.max(0, bounded(intensity, 1.2)) };
  }

  clearReaction(): void {
    this.reaction = null;
  }

  setDebugOverride(weights: Readonly<PartialMorphWeights> | null): void {
    this.debug = weights && { ...weights };
  }

  getDebugOverride(): Readonly<PartialMorphWeights> | null {
    return this.debug;
  }

  onGesture(gesture: string): void {
    switch (gesture) {
      case 'wave': this.triggerReaction('purr_happy'); break;
      case 'nod': this.triggerReaction(++this.smileCycle % 3 ? 'cat_smile' : 'wink_blep'); break;
      case 'shake_no': this.triggerReaction('pout_puff', 0.85); break;
      case 'surprised': this.triggerReaction('startled_flinch'); break;
      case 'think': this.triggerReaction('thinking'); break;
      case 'shrug': this.triggerReaction('curious_tilt', 0.9); break;
      case 'look_around': this.triggerReaction('ear_perk'); break;
      case 'point': this.triggerReaction('encourage', 0.9); break;
    }
  }

  onCelebrate(tier: 'minor' | 'major'): void {
    this.triggerReaction(tier === 'major' ? 'purr_happy' : 'wink_blep');
  }

  onBluff(): void {
    this.triggerReaction('pout_puff');
  }

  private transitions(input: TutorFaceInput): void {
    const p = this.pose;
    const stress = Math.max(0, bounded(input.stress ?? 0, this.suppressWorldBeats ? 0.55 : 1.2));
    const catastrophe = !this.suppressWorldBeats && !!input.catastrophe;
    const activity = input.activity ?? '';
    if (!this.suppressWorldBeats && catastrophe !== p.catastrophe) {
      this.triggerReaction(catastrophe ? 'alarmed_sky' : 'relieved_sigh');
    } else if (!this.suppressWorldBeats && stress >= 0.7 && p.stress < 0.7) {
      this.triggerReaction('alarmed_sky', 0.9);
    } else if (!this.suppressWorldBeats && stress - p.stress >= 0.28) {
      this.triggerReaction('startled_flinch', 0.95);
    } else if (activity !== this.activity) {
      if (activity === 'listen') this.triggerReaction('curious_tilt', 0.78);
      if (activity === 'verdictPass') this.triggerReaction('purr_happy', 0.9);
      if (activity === 'verdictRetry') this.triggerReaction('pout_puff', 0.75);
    }
    p.stress = stress;
    p.catastrophe = catastrophe;
    this.activity = activity;
  }

  private ambientBlink(reduced: boolean): number {
    const slot = Math.floor(this.time / 3.9);
    const age = this.time - 3.9 * slot - 0.65 - 2.1 * noise(this.seed, slot * 2 + 1);
    const double = !reduced && this.pose.stress < 0.45 && noise(this.seed, slot * 2 + 2) < 0.18;
    return double ? Math.max(blink(age), blink(age - 0.26)) : blink(age);
  }

  private saccade(axis: number): number {
    const slot = Math.floor(this.time / 1.9);
    const index = slot * 2 + axis;
    return lerp(noise(this.seed, index), noise(this.seed, index + 2), smooth((this.time - slot * 1.9) / 0.085)) - 0.5;
  }

  private catMotion(): void {
    const e = this.expression;
    const stress = this.pose.stress;
    const sway = Math.sin(this.time * (1.15 + stress * 1.65)) * (0.34 + stress * 0.28);
    e.tailWagLeft = Math.max(0, sway);
    e.tailWagRight = Math.max(0, -sway);
    const slot = Math.floor(this.time / 5.4);
    const u = (this.time - slot * 5.4 - 1 - noise(this.seed, slot + 41) * 3) / 0.22;
    if (u > 0 && u < 1 && stress < 0.7) {
      const ear = noise(this.seed, slot + 7) > 0.5 ? 'earTwitchLeft' : 'earTwitchRight';
      e[ear] = Math.sin(u * Math.PI) * (0.45 + 0.35 * noise(this.seed, slot + 99));
    }
  }

  private mood(worry: number, alarm: number): void {
    const e = this.expression;
    const stress = this.pose.stress;
    const calmRaw = clamp01(1 - stress / 0.35);
    const calm = calmRaw * (this.supportsCatExtras ? 1 : 0.55);
    const attentive = clamp01(1 - Math.abs(stress - 0.35) / 0.3);
    // Keep the realistic studio portrait resting mouth close to the reference width
    // instead of widening the corners, while preserving stylized Neko/Explorer warmth.
    e.mouthSmileLeft = e.mouthSmileRight = this.portrait ? calmRaw * 0.045 : calm * 0.26;
    e.mouthDimpleLeft = e.mouthDimpleRight = this.portrait ? calmRaw * 0.04 : calm * 0.2;
    e.cheekSquintLeft = e.cheekSquintRight = calm * 0.12;
    e.browOuterUpLeft = e.browOuterUpRight = attentive * 0.16;
    e.browInnerUp = Math.max(worry * 0.62, alarm * 0.85);
    e.mouthFrownLeft = e.mouthFrownRight = Math.max(worry * 0.34, alarm * 0.48);
    e.browDownLeft = e.browDownRight = alarm * 0.24;
    e.eyeWideLeft = e.eyeWideRight = Math.max(this.activity === 'listen' ? 0.14 : 0, alarm * 0.72);
    if (this.supportsCatExtras) e.earFlatten = Math.max(worry * 0.42, alarm * 0.88);
  }

  private composeMorphs(input: TutorFaceInput, speech: AudioFaceFrame | null, gazeX: number, gazeY: number): void {
    const frame = input.trackedFrame;
    const reduced = !!input.reducedMotion;
    // Micro-saccades are eye-only. Leave unmodified tracking axes to the
    // shared composer, which also handles per-eye angular gaze fallback.
    if (!reduced && !frame) {
      gazeX += this.saccade(101) * 0.115;
      gazeY += this.saccade(102) * 0.075;
    }
    // The composer runs projectUnifiedFrameToArkit52 into projectionScratch.
    // Defer its usual vertical lid coupling to gate all four axes once, after
    // smoothing and debug overrides. Never read a previous frame's scratch.
    const w = composeAvatarFaceFrame({
      frame, projectionScratch: this.projection, expression: this.expression, speech, overrides: DEFER_LIDS,
      gazeX: frame && input.gazeX === undefined ? undefined : gazeX,
      gazeY: frame && input.gazeY === undefined ? undefined : gazeY,
    }, this.target);
    const life = this.ambientBlink(reduced);
    w.eyeBlinkLeft = Math.max(this.expression.eyeBlinkLeft, frame ? this.projection[ARKIT_INDEX.eyeBlinkLeft]! : 0, life);
    w.eyeBlinkRight = Math.max(this.expression.eyeBlinkRight, frame ? this.projection[ARKIT_INDEX.eyeBlinkRight]! : 0, life);
  }

  update(input: TutorFaceInput): TutorFacePoseOutput {
    const p = this.pose, e = this.expression;
    const audio = input.speech;
    const voiced = !input.muted && audio && audio.source !== 'none' && (audio.speaking || audio.energy > 0.01);
    const silent = !!input.muted || (audio !== undefined && !voiced);
    if (input.paused) {
      // A mute during a frozen vowel releases speech without advancing the pose.
      if (silent) {
        this.bilabials.sample(null, 0);
        this.mixer.sample(null, 0);
        p.speechSource = 'none';
        p.neuralBlend = 0;
        for (const name of SPEECH_MOUTH_CHANNELS) this.smoothed[name] = e[name];
        closeLips(this.smoothed);
      }
      return this.publish();
    }
    const dt = Number.isFinite(input.dt) ? Math.max(0, input.dt) : 0;
    this.time = Number.isFinite(input.timeSec) ? input.timeSec! : this.time + dt;
    this.transitions(input);

    const reduced = !!input.reducedMotion;
    const worry = clamp01((p.stress - 0.38) / 0.36);
    const alarm = p.catastrophe ? 1 : clamp01((p.stress - 0.68) / 0.32);
    for (const name of ALL_AVATAR_MORPHS) e[name] = 0;
    this.mood(worry, alarm);
    if (this.supportsCatExtras && !reduced) this.catMotion();

    let roll = this.activity === 'listen' ? 0.06 : 0;
    let pitch = -0.12 * alarm;
    let paw = 0;
    let gazeX = bounded(input.gazeX ?? 0);
    let gazeY = bounded(input.gazeY ?? 0);
    if (!this.suppressWorldBeats) gazeY += worry * 0.18 + alarm * 0.45;
    const reaction = this.reaction;
    if (reaction) {
      const spec = TUTOR_REACTIONS[reaction.id];
      reaction.age += dt;
      if (reaction.age >= spec.durationSec) {
        this.clearReaction();
      } else {
        const gentle = !this.supportsCatExtras || (this.suppressWorldBeats && reaction.id === 'startled_flinch');
        const pose = gentle && spec.human ? spec.human : spec;
        const amount = reaction.intensity * smooth(reaction.age / spec.attackSec)
          * smooth((spec.durationSec - reaction.age) / spec.releaseSec);
        for (const name of ALL_AVATAR_MORPHS) {
          const value = pose.weights[name];
          if (value !== undefined) e[name] = Math.max(e[name], clamp01(value * amount));
        }
        // A human wink closes briefly and releases while the amused smile lingers.
        if (!this.supportsCatExtras && reaction.id === 'wink_blep') {
          e.eyeBlinkRight *= 1 - smooth((reaction.age - 0.24) / 0.2);
        }
        roll += (pose.headRollRad ?? 0) * amount;
        pitch += (pose.headPitchRad ?? 0) * amount;
        if (this.supportsCatExtras) paw = clamp01((pose.pawCurl ?? 0) * amount);
        if (pose.gazeOffset) {
          gazeX += pose.gazeOffset[0] * amount;
          gazeY += pose.gazeOffset[1] * amount;
        }
      }
    }
    p.activeReaction = this.reaction?.id ?? null;

    // Inspect the incoming frame before portrait gains or a DSP crossfade.
    const packet = voiced ? audio : null;
    const inferredNeuralContact = this.bilabials.sample(packet, dt);
    const speech = this.mixer.sample(packet, dt, this.portrait);
    const endOfSpeech = p.speechSource !== 'none' && !speech;
    p.speechSource = speech?.source ?? 'none';
    p.neuralBlend = this.mixer.blend;
    if (speech && !reduced) pitch += Math.sin(this.time * 5.2) * clamp01(speech.prosody) * 0.024;

    gazeX = bounded(gazeX);
    gazeY = bounded(gazeY);
    this.composeMorphs(input, speech, gazeX, gazeY);
    const w = this.target;
    if (this.portrait && speech) {
      const spread = 1 - 0.92 * clamp01(w.mouthPucker + w.mouthFunnel);
      w.mouthSmileLeft *= spread;
      w.mouthSmileRight *= spread;
      w.mouthStretchLeft *= spread;
      w.mouthStretchRight *= spread;
      if (!reduced) {
        // Use pitch accents for the brows and voiced effort for the malar
        // lift. Keep stronger tracked or authored expressions intact.
        const lift = smooth(speech.prosody);
        const cheek = 0.13 * clamp01(speech.energy) + 0.11 * lift;
        w.browInnerUp = Math.max(w.browInnerUp, 0.39 * lift);
        w.browOuterUpLeft = Math.max(w.browOuterUpLeft, 0.28 * lift);
        w.browOuterUpRight = Math.max(w.browOuterUpRight, 0.31 * lift);
        w.cheekSquintLeft = Math.max(w.cheekSquintLeft, cheek);
        w.cheekSquintRight = Math.max(w.cheekSquintRight, cheek);
      }
    }
    if (silent) closeLips(w);

    // Split the tracked orientation across the head and neck. Keep roll in
    // the head. A procedural glance adds 0.30 rad yaw and 0.20 rad pitch.
    let yaw = gazeX * 0.3;
    pitch -= gazeY * 0.2;
    const frame = input.trackedFrame;
    if (frame) {
      this.rotation.fromArray(frame.head.rotationQuat);
      const lengthSq = this.rotation.lengthSq();
      if (Number.isFinite(lengthSq) && lengthSq > 1e-12) {
        this.angles.setFromQuaternion(this.rotation.normalize(), 'YXZ');
        yaw += this.angles.y;
        pitch += this.angles.x;
        roll += this.angles.z;
      }
    }
    const poseK = dt ? 1 - Math.exp(-9 * dt) : 1;
    yaw = bounded(yaw, 1.2);
    pitch = bounded(pitch, 0.8);
    p.headYawRad = lerp(p.headYawRad, yaw * 0.75, poseK);
    p.neckYawRad = lerp(p.neckYawRad, yaw * 0.25, poseK);
    p.headPitchRad = lerp(p.headPitchRad, pitch * 0.7, poseK);
    p.neckPitchRad = lerp(p.neckPitchRad, pitch * 0.3, poseK);
    p.headRollRad = lerp(p.headRollRad, bounded(roll, 0.65), poseK);
    p.pawCurl = lerp(p.pawCurl, paw, poseK);

    const fast = dt ? 1 - Math.exp(-32 * dt) : 1;
    const soft = dt ? 1 - Math.exp(-15 * dt) : 1;
    const eyelid = dt ? 1 - Math.exp(-60 * dt) : 1;
    for (const name of ALL_AVATAR_MORPHS) {
      const k = MOUTH.has(name) ? (silent || endOfSpeech ? 1 : fast)
        : name.startsWith('eyeBlink') ? (w[name] === 1 ? 1 : eyelid)
        : name.startsWith('eyeLook') ? fast : soft;
      const next = lerp(this.smoothed[name], w[name], k);
      this.smoothed[name] = next < 1e-5 ? 0 : next;
    }
    const contact = Math.max(clamp01(input.bilabialContact ?? 0), inferredNeuralContact);
    if (speech && contact) this.pressLips(contact);
    return this.publish();
  }

  private pressLips(contact: number): void {
    // Apply contact after easing. A one-frame stop must not retain the
    // tail of a smoothed vowel. Continue easing from the closed pose.
    const w = this.smoothed, open = 1 - contact;
    w.jawOpen *= open;
    w.tongueOut *= open;
    w.mouthLowerDownLeft *= open;
    w.mouthLowerDownRight *= open;
    w.mouthUpperUpLeft *= open;
    w.mouthUpperUpRight *= open;
    w.mouthFunnel *= open;
    w.mouthPucker *= open;
    w.mouthClose = Math.max(w.mouthClose, 0.90 * contact);
    w.mouthPressLeft = Math.max(w.mouthPressLeft, 0.34 * contact);
    w.mouthPressRight = Math.max(w.mouthPressRight, 0.34 * contact);

    // Both stylized rigs lift the upper lip on a shrug. Only Neko also
    // parts the lips with a smile or the nose sneer in pout_puff.
    if (this.pose.speechSource !== 'neural' || this.portrait) return;
    w.mouthShrugUpper *= open;
    if (this.supportsCatExtras) {
      w.mouthSmileLeft *= open;
      w.mouthSmileRight *= open;
      w.noseSneerLeft = Math.min(w.noseSneerLeft, 1 - w.mouthClose);
      w.noseSneerRight = Math.min(w.noseSneerRight, 1 - w.mouthClose);
    }
  }

  private publish(): TutorFacePoseOutput {
    const w = this.weights, p = this.pose;
    for (const name of ALL_AVATAR_MORPHS) w[name] = clamp01(this.debug?.[name] ?? this.smoothed[name]);
    if (!this.supportsCatExtras) for (const name of STYLIZED_EXTRA_MORPHS) w[name] = 0;
    // Apply once to a copy. Repeated paused frames must not compound the guard.
    const openL = 1 - w.eyeBlinkLeft, openR = 1 - w.eyeBlinkRight;
    w.eyeLookUpLeft *= openL;
    w.eyeLookDownLeft *= openL;
    w.eyeLookOutLeft *= openL;
    w.eyeLookInLeft *= openL;
    w.eyeWideLeft *= openL;
    w.eyeSquintLeft *= smooth(openL / 0.45);
    w.eyeLookUpRight *= openR;
    w.eyeLookDownRight *= openR;
    w.eyeLookOutRight *= openR;
    w.eyeLookInRight *= openR;
    w.eyeWideRight *= openR;
    w.eyeSquintRight *= smooth(openR / 0.45);
    p.eyeBlinkLeft = w.eyeBlinkLeft;
    p.eyeBlinkRight = w.eyeBlinkRight;
    p.leftEyeYawRad = (w.eyeLookOutLeft - w.eyeLookInLeft) * 0.55;
    p.rightEyeYawRad = (w.eyeLookInRight - w.eyeLookOutRight) * 0.55;
    p.leftEyePitchRad = (w.eyeLookUpLeft - w.eyeLookDownLeft) * 0.45;
    p.rightEyePitchRad = (w.eyeLookUpRight - w.eyeLookDownRight) * 0.45;
    return p;
  }

  applyToMeshes(meshes: readonly MorphMesh[]): void {
    for (const mesh of meshes) {
      const dict = mesh.morphTargetDictionary, values = mesh.morphTargetInfluences;
      if (!dict || !values) continue;
      for (const name of ALL_AVATAR_MORPHS) {
        const i = dict[name];
        if (i !== undefined && Number.isInteger(i) && i >= 0 && i < values.length) values[i] = this.weights[name];
      }
    }
  }

  /** Optional explicit capture at bind time. Otherwise each joint is captured on first apply. */
  captureRestPose(targets: TutorFaceRigTargets): void {
    for (const joint of [targets.neck, targets.head, targets.leftEye, targets.rightEye]) {
      if (joint) this.rest.set(joint, joint.quaternion.clone());
    }
  }

  private rotate(joint: Joint | null | undefined, pitch: number, yaw: number, roll = 0): void {
    if (!joint) return;
    let rest = this.rest.get(joint);
    if (!rest) {
      rest = joint.quaternion.clone();
      this.rest.set(joint, rest);
    }
    this.angles.set(pitch, yaw, roll, 'YXZ');
    joint.quaternion.multiplyQuaternions(rest, this.rotation.setFromEuler(this.angles));
  }

  applyToRig(targets: TutorFaceRigTargets): void {
    const p = this.pose;
    if (targets.meshes) this.applyToMeshes(targets.meshes);
    this.rotate(targets.neck, p.neckPitchRad, p.neckYawRad);
    this.rotate(targets.head, p.headPitchRad, p.headYawRad, p.headRollRad);
    this.rotate(targets.leftEye, -p.leftEyePitchRad, p.leftEyeYawRad);
    this.rotate(targets.rightEye, -p.rightEyePitchRad, p.rightEyeYawRad);
    if (targets.leftEyeMaterial) targets.leftEyeMaterial.uBlinkAmount.value = p.eyeBlinkLeft;
    if (targets.rightEyeMaterial) targets.rightEyeMaterial.uBlinkAmount.value = p.eyeBlinkRight;
  }

  inspect(): TutorFaceInspection {
    const activeWeights: Record<string, number> = {};
    for (const name of ALL_AVATAR_MORPHS) {
      const v = this.weights[name];
      if (v > 0.01) activeWeights[name] = Math.round(v * 1000) / 1000;
    }
    const p = this.pose;
    return {
      activeReaction: p.activeReaction,
      speechSource: p.speechSource,
      neuralBlend: Math.round(p.neuralBlend * 1000) / 1000,
      headYawRad: Math.round(p.headYawRad * 1000) / 1000,
      headPitchRad: Math.round(p.headPitchRad * 1000) / 1000,
      headRollRad: Math.round(p.headRollRad * 1000) / 1000,
      pawCurl: Math.round(p.pawCurl * 1000) / 1000,
      activeWeights,
      availableReactions: [...TUTOR_REACTION_IDS],
    };
  }
}
