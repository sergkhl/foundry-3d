import { type AvatarMorphWeights } from './arkitNames.js';
import { type AudioFaceFrame } from './audioFaceFrame.js';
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
    readonly 'realistic-female-v1/lam-int8': {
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
    readonly 'realistic-female-v1/full-scale': {
        readonly archetype: 'realistic';
        readonly gains: null;
        readonly aperture: SpeechApertureConfig;
    };
    readonly 'realistic-female-v1/dsp': {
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
export declare function isRawLam(frame: Readonly<AudioFaceFrame>): boolean;
/** A seal limits the available travel, even on tracked inputs. Caps avoid
 * repeatedly multiplying a frame as it passes through several compositors. */
export declare function lipOpeningLimit(close: number): number;
/** Effective vertical mouth opening in jawOpen-equivalent units for a given rig profile. */
export declare function effectiveMouthAperture(w: Readonly<AvatarMorphWeights> | Float32Array, profile?: SpeechCalibrationProfile): number;
/** Smoothly soft-compress vertical aperture above conversational knee toward the peak ceiling.
 * Call once at the speech producer / normalizer boundary (not inside repeated loops). */
export declare function compressSpeechAperture(w: AvatarMorphWeights | Float32Array, profile?: SpeechCalibrationProfile): void;
/** Blend a continuous bilabial closure [0, 1] onto pre-dynamics speech weights. */
export declare function applyBilabialClosure(w: AvatarMorphWeights | Float32Array, contact: number): void;
export declare function constrainMouth(w: AvatarMorphWeights | Float32Array, speech?: boolean, profile?: SpeechCalibrationProfile): void;
/** Convert one unblended packet to rig scale. Safe to call on an already
 * calibrated frame. The destination may alias the input if the caller owns it. */
export declare function calibrateSpeechFrame(out: AudioFaceFrame, frame: Readonly<AudioFaceFrame>, profile?: SpeechCalibrationProfile): AudioFaceFrame;
/** Backwards-compatible portrait entry point. */
export declare function calibrateStylizedSpeech(out: AudioFaceFrame, frame: Readonly<AudioFaceFrame>, supportsCatExtras: boolean): AudioFaceFrame;
