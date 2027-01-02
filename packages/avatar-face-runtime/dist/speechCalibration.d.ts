import { type AvatarMorphWeights } from './arkitNames.ts';
import { type AudioFaceFrame } from './audioFaceFrame.ts';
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
export declare const DEFAULT_REALISTIC_SPEECH_THRESHOLDS: Readonly<SpeechThresholdsConfig>;
export declare const DEFAULT_STYLIZED_SPEECH_THRESHOLDS: Readonly<SpeechThresholdsConfig>;
export declare const REALISTIC_FEMALE_LAM_GAINS: Readonly<{
    jawOpen: 2.75;
    lower: 0.34;
    upper: 0.68;
    mouthPucker: 4.1;
    mouthFunnel: 3.6;
    mouthClose: 1.2;
    mouthShrugUpper: 0.5;
}>;
export declare const SPEECH_CALIBRATION_PROFILES: Readonly<{
    readonly 'realistic-female/lam-int8': {
        readonly archetype: 'realistic';
        readonly gains: Readonly<{
            jawOpen: 2.75;
            lower: 0.34;
            upper: 0.68;
            mouthPucker: 4.1;
            mouthFunnel: 3.6;
            mouthClose: 1.2;
            mouthShrugUpper: 0.5;
        }>;
        readonly aperture: SpeechApertureConfig;
    };
    readonly 'realistic-female/full-scale': {
        readonly archetype: 'realistic';
        readonly gains: null;
        readonly aperture: SpeechApertureConfig;
    };
    readonly 'realistic-female/dsp': {
        readonly archetype: 'realistic';
        readonly gains: null;
        readonly aperture: SpeechApertureConfig;
    };
    readonly 'stylized-neko/lam-int8': {
        readonly archetype: 'stylized';
        readonly gains: {
            readonly jawOpen: 1.75;
            readonly lower: 0.3;
            readonly upper: 0.58;
            readonly mouthPucker: 1.25;
            readonly mouthFunnel: 1.7;
            readonly mouthClose: 1.65;
            readonly mouthShrugUpper: 0.55;
        };
        readonly aperture: SpeechApertureConfig;
    };
    readonly 'stylized-explorer/lam-int8': {
        readonly archetype: 'stylized';
        readonly gains: {
            readonly jawOpen: 1.85;
            readonly lower: 0.36;
            readonly upper: 0.64;
            readonly mouthPucker: 1.45;
            readonly mouthFunnel: 1.75;
            readonly mouthClose: 1.55;
            readonly mouthShrugUpper: 0.65;
        };
        readonly aperture: SpeechApertureConfig;
    };
    readonly 'stylized/full-scale': {
        readonly archetype: 'stylized';
        readonly gains: null;
        readonly aperture: SpeechApertureConfig;
    };
}>;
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
export type SpeechCalibrationInput = SpeechCalibrationProfile | PortraitSpeechCalibrationConfig | ResolvedSpeechCalibration;
/** Resolve a built-in profile name or declarative manifest/extras config into complete runtime parameters. */
export declare function resolveSpeechCalibration(input?: SpeechCalibrationInput, fallbackProfile?: SpeechCalibrationProfile): ResolvedSpeechCalibration;
/** Parse an untrusted manifest or GLB extras `speechCalibration` block safely. */
export declare function parsePortraitSpeechCalibration(raw: unknown): PortraitSpeechCalibrationConfig | undefined;
export declare function isRawLam(frame: Readonly<AudioFaceFrame>): boolean;
/** A seal limits the available travel, even on tracked inputs. Caps avoid
 * repeatedly multiplying a frame as it passes through several compositors. */
export declare function lipOpeningLimit(close: number): number;
/** Effective vertical mouth opening in jawOpen-equivalent units for a given rig profile or config. */
export declare function effectiveMouthAperture(w: Readonly<AvatarMorphWeights> | Float32Array, profile?: SpeechCalibrationInput): number;
/** Smoothly soft-compress vertical aperture above conversational knee toward the peak ceiling.
 * Call once at the speech producer / normalizer boundary (not inside repeated loops). */
export declare function compressSpeechAperture(w: AvatarMorphWeights | Float32Array, profile?: SpeechCalibrationInput): void;
/** Blend a continuous bilabial closure [0, 1] onto pre-dynamics speech weights. */
export declare function applyBilabialClosure(w: AvatarMorphWeights | Float32Array, contact: number): void;
export declare function constrainMouth(w: AvatarMorphWeights | Float32Array, speech?: boolean, profile?: SpeechCalibrationInput): void;
/** Convert one unblended packet to rig scale. Safe to call on an already
 * calibrated frame. The destination may alias the input if the caller owns it. */
export declare function calibrateSpeechFrame(out: AudioFaceFrame, frame: Readonly<AudioFaceFrame>, profile?: SpeechCalibrationInput): AudioFaceFrame;
