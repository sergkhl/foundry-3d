import { ARKIT_INDEX as I, ARKIT_NAMES, clamp01, type ArkitName, type AvatarMorphWeights } from './arkitNames.ts';
import { copyAudioFaceFrame, type AudioFaceFrame } from './audioFaceFrame.ts';
import { smooth } from './motionMath.ts';

export interface SpeechApertureConfig {
  /** Contribution of average lower-lip depressors relative to jawOpen (9.6 / 26.2 mm ~ 0.37). */
  readonly lowerRatio: number;
  /** Contribution of average upper-lip raisers relative to jawOpen (9.9 / 26.2 mm ~ 0.37). */
  readonly upperRatio: number;
  /** Contribution of mouthFunnel relative to jawOpen (14.4 / 26.2 mm * overlap ~ 0.45; higher on Explorer). */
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

export interface SpeechLamGainsConfig {
  readonly jawOpen: number;
  readonly lower: number;
  readonly upper: number;
  readonly mouthPucker: number;
  readonly mouthFunnel: number;
  readonly mouthClose: number;
  readonly mouthShrugUpper: number;
}

export interface SpeechThresholdsConfig {
  /** Minimum conversational energy floor [0, 1] (default 0.52). */
  readonly energyFloor: number;
  /** Energy saturation level for full conversational drive (default 0.55). */
  readonly energySaturation: number;
  /** Raw LAM deadzone subtracted from jawOpen. */
  readonly jawNoiseFloor: number;
  /** Raw LAM deadzone subtracted from mouthPucker. */
  readonly puckerNoiseFloor: number;
  /** Raw LAM deadzone subtracted from mouthClose. */
  readonly closeNoiseFloor: number;
  /** Raw LAM deadzone subtracted from mouthShrugUpper. */
  readonly shrugNoiseFloor: number;
  /** Raw LAM deadzone subtracted from lower-lip depressors. */
  readonly lowerNoiseFloor: number;
  /** Raw LAM deadzone subtracted from upper-lip raisers. */
  readonly upperNoiseFloor: number;
  /** Rounded-vowel jaw reduction weight. */
  readonly backVowelJawReduction: number;
  /** Rounded-vowel baseline jaw floor contribution. */
  readonly backVowelJawFloor: number;
  /** Rounded-vowel mouthFunnel coupling weight. */
  readonly backVowelFunnelCoupling: number;
  /** Floor for energy modulation of mouthFunnel [0, 1] (0.55 realistic, 0 stylized). */
  readonly funnelDriveFloor: number;
  /** Rounded-vowel lower-lip suppression weight. */
  readonly backVowelLowerReduction: number;
  /** Rounded-vowel upper-lip suppression weight. */
  readonly backVowelUpperReduction: number;
}

export const DEFAULT_REALISTIC_SPEECH_THRESHOLDS: Readonly<SpeechThresholdsConfig> = Object.freeze({
  energyFloor: 0.52,
  energySaturation: 0.55,
  jawNoiseFloor: 0.016,
  puckerNoiseFloor: 0.011,
  closeNoiseFloor: 0.008,
  shrugNoiseFloor: 0.055,
  lowerNoiseFloor: 0.032,
  upperNoiseFloor: 0.027,
  backVowelJawReduction: 0.36,
  backVowelJawFloor: 0.06,
  backVowelFunnelCoupling: 0.34,
  funnelDriveFloor: 0.55,
  backVowelLowerReduction: 0.41,
  backVowelUpperReduction: 0.50,
});

export const DEFAULT_STYLIZED_SPEECH_THRESHOLDS: Readonly<SpeechThresholdsConfig> = Object.freeze({
  energyFloor: 0.52,
  energySaturation: 0.55,
  jawNoiseFloor: 0.018,
  puckerNoiseFloor: 0.008,
  closeNoiseFloor: 0.008,
  shrugNoiseFloor: 0.055,
  lowerNoiseFloor: 0.032,
  upperNoiseFloor: 0.027,
  backVowelJawReduction: 0,
  backVowelJawFloor: 0,
  backVowelFunnelCoupling: 0,
  funnelDriveFloor: 0,
  backVowelLowerReduction: 0,
  backVowelUpperReduction: 0,
});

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

// On realistic-female, unit jawOpen is 26.2 mm; calm conversational open vowels
// target 10-12 mm (~0.38-0.46 effective opening) with a 14.4 mm (~0.55) peak soft-cap.
export const REALISTIC_FEMALE_LAM_GAINS = Object.freeze({
  jawOpen: 2.75, lower: 0.34, upper: 0.68, mouthPucker: 4.10,
  mouthFunnel: 3.60, mouthClose: 1.20, mouthShrugUpper: 0.50,
});

const fullScale = { archetype: 'realistic', gains: null, aperture: REALISTIC_APERTURE } as const;
export const SPEECH_CALIBRATION_PROFILES = Object.freeze({
  'realistic-female/lam-int8': {
    archetype: 'realistic', gains: REALISTIC_FEMALE_LAM_GAINS, aperture: REALISTIC_APERTURE,
  },
  'realistic-female/full-scale': fullScale,
  'realistic-female/dsp': fullScale,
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

/** Declarative per-subject speech calibration overrides read from manifest or GLB extras. */
export interface PortraitSpeechCalibrationConfig {
  /** Built-in profile preset to inherit from. */
  readonly profile?: SpeechCalibrationProfile;
  /** Archetype defaults when `profile` is omitted. */
  readonly archetype?: 'realistic' | 'stylized';
  /** Optional raw-LAM gain overrides, or null to disable raw-LAM scaling. */
  readonly gains?: Partial<SpeechLamGainsConfig> | null;
  /** Optional vertical mouth aperture budget overrides. */
  readonly aperture?: Partial<SpeechApertureConfig>;
  /** Optional deadzone, energy-drive and back-vowel coupling overrides. */
  readonly thresholds?: Partial<SpeechThresholdsConfig>;
}

/** Fully resolved speech calibration ready for runtime execution. */
export interface ResolvedSpeechCalibration {
  readonly archetype: 'realistic' | 'stylized';
  readonly gains: SpeechLamGainsConfig | null;
  readonly aperture: SpeechApertureConfig;
  readonly thresholds: SpeechThresholdsConfig;
}

export type SpeechCalibrationInput =
  | SpeechCalibrationProfile
  | PortraitSpeechCalibrationConfig
  | ResolvedSpeechCalibration;

function isSpeechCalibrationProfile(value: unknown): value is SpeechCalibrationProfile {
  return typeof value === 'string' && Object.hasOwn(SPEECH_CALIBRATION_PROFILES, value);
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function finiteNumber(value: unknown, min = -Infinity, max = Infinity): number | undefined {
  if (typeof value !== 'number' || !Number.isFinite(value)) return undefined;
  return Math.max(min, Math.min(max, value));
}

function isResolvedCalibration(value: SpeechCalibrationInput): value is ResolvedSpeechCalibration {
  if (typeof value === 'string') return false;
  const candidate = value as Partial<ResolvedSpeechCalibration>;
  return (candidate.archetype === 'realistic' || candidate.archetype === 'stylized')
    && candidate.gains !== undefined
    && isPlainObject(candidate.aperture)
    && typeof candidate.aperture.maxAperture === 'number'
    && typeof candidate.aperture.softKnee === 'number'
    && typeof candidate.aperture.maxJaw === 'number'
    && typeof candidate.aperture.maxFunnel === 'number'
    && typeof candidate.aperture.maxPucker === 'number'
    && typeof candidate.aperture.lowerRatio === 'number'
    && typeof candidate.aperture.upperRatio === 'number'
    && typeof candidate.aperture.funnelRatio === 'number'
    && isPlainObject(candidate.thresholds)
    && typeof candidate.thresholds.energyFloor === 'number'
    && typeof candidate.thresholds.energySaturation === 'number'
    && typeof candidate.thresholds.jawNoiseFloor === 'number'
    && typeof candidate.thresholds.puckerNoiseFloor === 'number'
    && typeof candidate.thresholds.closeNoiseFloor === 'number'
    && typeof candidate.thresholds.shrugNoiseFloor === 'number'
    && typeof candidate.thresholds.lowerNoiseFloor === 'number'
    && typeof candidate.thresholds.upperNoiseFloor === 'number'
    && typeof candidate.thresholds.backVowelJawReduction === 'number'
    && typeof candidate.thresholds.backVowelJawFloor === 'number'
    && typeof candidate.thresholds.backVowelFunnelCoupling === 'number'
    && typeof candidate.thresholds.funnelDriveFloor === 'number'
    && typeof candidate.thresholds.backVowelLowerReduction === 'number'
    && typeof candidate.thresholds.backVowelUpperReduction === 'number';
}

const RESOLVED_BUILTIN_PROFILES = Object.fromEntries(
  (Object.keys(SPEECH_CALIBRATION_PROFILES) as SpeechCalibrationProfile[]).map((key) => {
    const entry = SPEECH_CALIBRATION_PROFILES[key];
    return [key, Object.freeze({
      archetype: entry.archetype,
      gains: entry.gains,
      aperture: entry.aperture,
      thresholds: entry.archetype === 'realistic'
        ? DEFAULT_REALISTIC_SPEECH_THRESHOLDS
        : DEFAULT_STYLIZED_SPEECH_THRESHOLDS,
    })];
  }),
) as Readonly<Record<SpeechCalibrationProfile, ResolvedSpeechCalibration>>;

/** Resolve a built-in profile name or declarative manifest/extras config into complete runtime parameters. */
export function resolveSpeechCalibration(
  input: SpeechCalibrationInput = 'realistic-female/lam-int8',
  fallbackProfile: SpeechCalibrationProfile = 'realistic-female/lam-int8',
): ResolvedSpeechCalibration {
  if (typeof input === 'string') {
    return RESOLVED_BUILTIN_PROFILES[input] ?? RESOLVED_BUILTIN_PROFILES[fallbackProfile];
  }
  if (isResolvedCalibration(input)) return input;
  const baseKey: SpeechCalibrationProfile = isSpeechCalibrationProfile(input.profile)
    ? input.profile
    : input.archetype === 'realistic'
      ? 'realistic-female/lam-int8'
      : input.archetype === 'stylized'
        ? 'stylized-explorer/lam-int8'
        : fallbackProfile;
  const base = RESOLVED_BUILTIN_PROFILES[baseKey];
  const archetype = input.archetype ?? base.archetype;
  const defaultThresholds = archetype === 'realistic'
    ? DEFAULT_REALISTIC_SPEECH_THRESHOLDS
    : DEFAULT_STYLIZED_SPEECH_THRESHOLDS;
  const defaultGains = base.gains ?? (archetype === 'realistic'
    ? REALISTIC_FEMALE_LAM_GAINS
    : SPEECH_CALIBRATION_PROFILES['stylized-explorer/lam-int8'].gains);
  const gains: SpeechLamGainsConfig | null = input.gains === null
    ? null
    : input.gains === undefined
      ? base.gains
      : {
        jawOpen: finiteNumber(input.gains.jawOpen, 0) ?? defaultGains.jawOpen,
        lower: finiteNumber(input.gains.lower, 0) ?? defaultGains.lower,
        upper: finiteNumber(input.gains.upper, 0) ?? defaultGains.upper,
        mouthPucker: finiteNumber(input.gains.mouthPucker, 0) ?? defaultGains.mouthPucker,
        mouthFunnel: finiteNumber(input.gains.mouthFunnel, 0) ?? defaultGains.mouthFunnel,
        mouthClose: finiteNumber(input.gains.mouthClose, 0) ?? defaultGains.mouthClose,
        mouthShrugUpper: finiteNumber(input.gains.mouthShrugUpper, 0) ?? defaultGains.mouthShrugUpper,
      };
  const ap = input.aperture;
  let aperture: SpeechApertureConfig = base.aperture;
  if (ap) {
    const maxAperture = finiteNumber(ap.maxAperture, 0.05, 1.5) ?? base.aperture.maxAperture;
    const explicitKnee = finiteNumber(ap.softKnee, 0, 1);
    const defaultKnee = maxAperture < base.aperture.softKnee
      ? maxAperture * (base.aperture.softKnee / Math.max(1e-4, base.aperture.maxAperture))
      : base.aperture.softKnee;
    const softKnee = Math.min(explicitKnee ?? defaultKnee, maxAperture);
    aperture = {
      lowerRatio: finiteNumber(ap.lowerRatio, 0) ?? base.aperture.lowerRatio,
      upperRatio: finiteNumber(ap.upperRatio, 0) ?? base.aperture.upperRatio,
      funnelRatio: finiteNumber(ap.funnelRatio, 0) ?? base.aperture.funnelRatio,
      softKnee,
      maxAperture,
      maxJaw: finiteNumber(ap.maxJaw, 0, 1) ?? base.aperture.maxJaw,
      maxFunnel: finiteNumber(ap.maxFunnel, 0, 1) ?? base.aperture.maxFunnel,
      maxPucker: finiteNumber(ap.maxPucker, 0, 1) ?? base.aperture.maxPucker,
    };
  }
  const th = input.thresholds;
  const thresholds: SpeechThresholdsConfig = th
    ? {
      energyFloor: finiteNumber(th.energyFloor, 0, 1) ?? defaultThresholds.energyFloor,
      energySaturation: finiteNumber(th.energySaturation, 1e-4, 2) ?? defaultThresholds.energySaturation,
      jawNoiseFloor: finiteNumber(th.jawNoiseFloor, 0, 1) ?? defaultThresholds.jawNoiseFloor,
      puckerNoiseFloor: finiteNumber(th.puckerNoiseFloor, 0, 1) ?? defaultThresholds.puckerNoiseFloor,
      closeNoiseFloor: finiteNumber(th.closeNoiseFloor, 0, 1) ?? defaultThresholds.closeNoiseFloor,
      shrugNoiseFloor: finiteNumber(th.shrugNoiseFloor, 0, 1) ?? defaultThresholds.shrugNoiseFloor,
      lowerNoiseFloor: finiteNumber(th.lowerNoiseFloor, 0, 1) ?? defaultThresholds.lowerNoiseFloor,
      upperNoiseFloor: finiteNumber(th.upperNoiseFloor, 0, 1) ?? defaultThresholds.upperNoiseFloor,
      backVowelJawReduction: finiteNumber(th.backVowelJawReduction, 0, 1) ?? defaultThresholds.backVowelJawReduction,
      backVowelJawFloor: finiteNumber(th.backVowelJawFloor, 0, 1) ?? defaultThresholds.backVowelJawFloor,
      backVowelFunnelCoupling: finiteNumber(th.backVowelFunnelCoupling, 0, 2) ?? defaultThresholds.backVowelFunnelCoupling,
      funnelDriveFloor: finiteNumber(th.funnelDriveFloor, 0, 1) ?? defaultThresholds.funnelDriveFloor,
      backVowelLowerReduction: finiteNumber(th.backVowelLowerReduction, 0, 1) ?? defaultThresholds.backVowelLowerReduction,
      backVowelUpperReduction: finiteNumber(th.backVowelUpperReduction, 0, 1) ?? defaultThresholds.backVowelUpperReduction,
    }
    : defaultThresholds;
  return { archetype, gains, aperture, thresholds };
}

/** Parse an untrusted manifest or GLB extras `speechCalibration` block safely. */
export function parsePortraitSpeechCalibration(raw: unknown): PortraitSpeechCalibrationConfig | undefined {
  if (isSpeechCalibrationProfile(raw)) return { profile: raw };
  if (!isPlainObject(raw)) return undefined;
  const out: {
    profile?: SpeechCalibrationProfile;
    archetype?: 'realistic' | 'stylized';
    gains?: Partial<SpeechLamGainsConfig> | null;
    aperture?: Partial<SpeechApertureConfig>;
    thresholds?: Partial<SpeechThresholdsConfig>;
  } = {};
  if (isSpeechCalibrationProfile(raw.profile)) out.profile = raw.profile;
  if (raw.archetype === 'realistic' || raw.archetype === 'stylized') out.archetype = raw.archetype;
  if (raw.gains === null) {
    out.gains = null;
  } else if (isPlainObject(raw.gains)) {
    const gains: Record<string, number> = {};
    for (const key of ['jawOpen', 'lower', 'upper', 'mouthPucker', 'mouthFunnel', 'mouthClose', 'mouthShrugUpper'] as const) {
      const value = finiteNumber(raw.gains[key], 0);
      if (value !== undefined) gains[key] = value;
    }
    if (Object.keys(gains).length) out.gains = gains;
  }
  if (isPlainObject(raw.aperture)) {
    const aperture: Record<string, number> = {};
    const specs: ReadonlyArray<readonly [keyof SpeechApertureConfig, number, number]> = [
      ['lowerRatio', 0, Infinity],
      ['upperRatio', 0, Infinity],
      ['funnelRatio', 0, Infinity],
      ['softKnee', 0, 1],
      ['maxAperture', 0.05, 1.5],
      ['maxJaw', 0, 1],
      ['maxFunnel', 0, 1],
      ['maxPucker', 0, 1],
    ];
    for (const [key, min, max] of specs) {
      const value = finiteNumber(raw.aperture[key], min, max);
      if (value !== undefined) aperture[key] = value;
    }
    if (Object.keys(aperture).length) out.aperture = aperture;
  }
  if (isPlainObject(raw.thresholds)) {
    const thresholds: Record<string, number> = {};
    const specs: ReadonlyArray<readonly [keyof SpeechThresholdsConfig, number, number]> = [
      ['energyFloor', 0, 1],
      ['energySaturation', 1e-4, 2],
      ['jawNoiseFloor', 0, 1],
      ['puckerNoiseFloor', 0, 1],
      ['closeNoiseFloor', 0, 1],
      ['shrugNoiseFloor', 0, 1],
      ['lowerNoiseFloor', 0, 1],
      ['upperNoiseFloor', 0, 1],
      ['backVowelJawReduction', 0, 1],
      ['backVowelJawFloor', 0, 1],
      ['backVowelFunnelCoupling', 0, 2],
      ['funnelDriveFloor', 0, 1],
      ['backVowelLowerReduction', 0, 1],
      ['backVowelUpperReduction', 0, 1],
    ];
    for (const [key, min, max] of specs) {
      const value = finiteNumber(raw.thresholds[key], min, max);
      if (value !== undefined) thresholds[key] = value;
    }
    if (Object.keys(thresholds).length) out.thresholds = thresholds;
  }
  return Object.keys(out).length ? out : undefined;
}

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

/** Effective vertical mouth opening in jawOpen-equivalent units for a given rig profile or config. */
export function effectiveMouthAperture(
  w: Readonly<AvatarMorphWeights> | Float32Array,
  profile: SpeechCalibrationInput = 'realistic-female/lam-int8',
): number {
  const { aperture } = resolveSpeechCalibration(profile);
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
  profile: SpeechCalibrationInput = 'realistic-female/lam-int8',
): void {
  const { aperture } = resolveSpeechCalibration(profile);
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
  profile: SpeechCalibrationInput = 'realistic-female/lam-int8',
): void {
  const { aperture } = resolveSpeechCalibration(profile);
  if (w instanceof Float32Array) constrain<number>(w, I, speech, aperture);
  else constrain<ArkitName>(w, named, speech, aperture);
}

const lower = [I.mouthLowerDownLeft, I.mouthLowerDownRight];
const upper = [I.mouthUpperUpLeft, I.mouthUpperUpRight];

/** Convert one unblended packet to rig scale. Safe to call on an already
 * calibrated frame. The destination may alias the input if the caller owns it. */
export function calibrateSpeechFrame(
  out: AudioFaceFrame, frame: Readonly<AudioFaceFrame>,
  profile: SpeechCalibrationInput = 'realistic-female/lam-int8',
): AudioFaceFrame {
  const { gains, aperture, thresholds: t } = resolveSpeechCalibration(profile);
  const w = copyAudioFaceFrame(out, frame).weights;
  if (gains && isRawLam(frame)) {
    // Drive dynamically from measured speech energy with a configurable conversational floor.
    const drive = t.energyFloor + (1 - t.energyFloor) * smooth(clamp01(frame.energy) / t.energySaturation);
    const round = Math.min(
      aperture.maxPucker,
      clamp01((w[I.mouthPucker]! - t.puckerNoiseFloor) * gains.mouthPucker),
    );
    const jaw = clamp01((w[I.jawOpen]! - t.jawNoiseFloor) * gains.jawOpen);
    w[I.jawOpen] = Math.min(
      aperture.maxJaw,
      (jaw * (1 - t.backVowelJawReduction * round) + t.backVowelJawFloor * round) * drive,
    );
    w[I.mouthPucker] = round;
    const funnelDrive = t.funnelDriveFloor + (1 - t.funnelDriveFloor) * drive;
    w[I.mouthFunnel] = Math.min(
      aperture.maxFunnel,
      clamp01((w[I.mouthFunnel]! * gains.mouthFunnel + t.backVowelFunnelCoupling * round) * funnelDrive),
    );
    w[I.mouthClose] = clamp01((w[I.mouthClose]! - t.closeNoiseFloor) * gains.mouthClose);
    w[I.mouthShrugUpper] = clamp01((w[I.mouthShrugUpper]! - t.shrugNoiseFloor) * gains.mouthShrugUpper);
    for (const index of lower) {
      w[index] = clamp01((w[index]! - t.lowerNoiseFloor) * gains.lower) * drive * (1 - t.backVowelLowerReduction * round);
    }
    for (const index of upper) {
      w[index] = clamp01((w[index]! - t.upperNoiseFloor) * gains.upper) * drive * (1 - t.backVowelUpperReduction * round);
    }
    compressAperture<number>(w, I, aperture);
  }
  out.calibration = 'full-scale';
  constrain<number>(w, I, true, aperture);
  return out;
}
