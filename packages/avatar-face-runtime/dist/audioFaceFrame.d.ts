export type AudioFaceCalibration = 'raw-lam-int8' | 'lam-int8' | 'full-scale';
export interface AudioFaceFrame {
    /** Which engine produced these weights (`'none'` when silent/muted). */
    source: 'none' | 'dsp' | 'neural' | 'viseme';
    /** Only unblended neural output may carry raw LAM weights (`'raw-lam-int8'` or server `'lam-int8'`). */
    calibration?: AudioFaceCalibration;
    /** Authored or detected /p,b,m/ seal in [0, 1]. */
    bilabialContact?: number;
    /** Fraction of the active (non-silent) cue blend from PP, FF, TH, SS or CH. */
    consonantWeight?: number;
    /** Diagnostic contribution of the neural tier after the client handoff. */
    neuralBlend?: number;
    /** Already sampled on an eased playback trajectory. Static targets omit this. */
    timed?: boolean;
    /** True while voiced speech is actively driving the mouth. */
    speaking: boolean;
    /** Broadband speech loudness in [0, 1]. */
    energy: number;
    /** Pitch/prosody emphasis in [0, 1] used for subtle brow lifts and head micro-nods. */
    prosody: number;
    /** Canonical 52-channel ARKit weights in `ARKIT_NAMES` order (`Float32Array(52)`). */
    weights: Float32Array;
}
export declare function createEmptyAudioFaceFrame(): AudioFaceFrame;
export declare function copyAudioFaceFrame(dst: AudioFaceFrame, src: Readonly<AudioFaceFrame>): AudioFaceFrame;
/** A closed unvoiced stop still owns the lips. */
export declare function isArticulating(frame?: Readonly<AudioFaceFrame> | null): frame is Readonly<AudioFaceFrame>;
export declare function interpolateWeights(out: Float32Array, prev: Float32Array, a: Float32Array, b: Float32Array, next: Float32Array, t: number): void;
