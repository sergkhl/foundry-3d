import { type AudioFaceCalibration, type AudioFaceFrame } from './audioFaceFrame.js';
import { type SpeechCalibrationProfile } from './speechCalibration.js';
import { type TimedWord } from './visemeSolver.js';
export declare const NEURAL_CROSSFADE_MS = 150;
export declare const VISEME_CROSSFADE_MS = 140;
export type NeuralFaceStatus = 'idle' | 'ready';
export interface NeuralFrameOptions {
    fps?: number;
    source?: 'neural' | 'dsp';
    calibration?: AudioFaceCalibration;
}
export interface NeuralFaceConfig {
    /** Rig calibration to use before mixing. Defaults to realistic-female-v1/lam-int8. */
    speechProfile?: SpeechCalibrationProfile;
    lookaheadMs?: number;
    /** Read the current Tier 1 DSP frame on each sample, including during neural playback. */
    sampleDsp?: (playedSamples24k: number) => Readonly<AudioFaceFrame>;
}
/** Linear interpolation of little-endian mono PCM16, including sliced WebSocket buffers. */
export declare function resamplePcm16To16kFloat(pcm16: Uint8Array, sourceRate?: number): Float32Array;
/** Ramp towards a live prediction over NEURAL_CROSSFADE_MS. */
export declare function blendAudioFaceFrames(dsp: Readonly<AudioFaceFrame>, neural: Readonly<AudioFaceFrame> | null, elapsedSec: number, out?: AudioFaceFrame, profile?: SpeechCalibrationProfile): Readonly<AudioFaceFrame>;
/**
 * Single speech normalizer for server-streamed ARKit-52 frames, AudioFaceDsp / PCM
 * fallback, raw-LAM soft bilabial closure, bidirectional crossfades, and viseme fusion.
 * Calls to sampleAt reuse result buffers and never wait for a producer.
 */
export declare class NeuralFaceClient {
    private readonly config;
    private readonly lookaheadMs;
    private readonly listeners;
    private turnId;
    private closed;
    private streaming;
    private fps;
    private readonly timeline;
    private readonly visemes;
    private readonly bilabials;
    private readonly calibrated;
    private readonly boundary;
    private readonly fused;
    private maxFrameIndex;
    private readonly prediction;
    private readonly blend;
    private readonly lastNeural;
    private readonly visemeBlend;
    private readonly lastViseme;
    private hasLastNeural;
    private neuralPhase;
    private visemePhase;
    private hadWords;
    private hasLastViseme;
    private lastCursor;
    private fallback?;
    constructor(config?: NeuralFaceConfig);
    get state(): NeuralFaceStatus;
    get progress(): number;
    get isReady(): boolean;
    get recommendedPrebufferSamples(): number;
    subscribe: (listener: () => void) => () => void;
    private emit;
    beginTurn(turnId: string): void;
    injectWords(turnId: string, words: readonly TimedWord[]): void;
    /** 52 unsigned bytes per frame, exactly 1560 payload bytes/s at 30 Hz. */
    injectFrames(turnId: string, startFrame: number, quantizedUint8Frames: Uint8Array, fps?: number | NeuralFrameOptions): void;
    /** Default ComputeFabric framing is a little-endian uint32 index followed by one raw frame. */
    injectFramedPacket(turnId: string, packet: Uint8Array, fps?: number | NeuralFrameOptions): void;
    injectFloatFrames(turnId: string, startFrame: number, floatFrames: Float32Array, fps?: number | NeuralFrameOptions): void;
    private inject;
    private storeFrames;
    /** PCM16 LE mono. Powers a playback-aligned offline DSP fallback when no analyser was supplied. */
    pushPcm24k(turnId: string, pcm16: Uint8Array): void;
    finishTurn(turnId: string): void;
    /**
     * Tier 1 input in priority order: explicit DSP, sampleDsp, then playback-aligned PCM.
     * Without any audio input a missing prediction returns null for external mixers.
     */
    sampleAt(playedSamples24k: number, dsp: Readonly<AudioFaceFrame>): Readonly<AudioFaceFrame>;
    sampleAt(playedSamples24k: number): Readonly<AudioFaceFrame> | null;
    sampleAt(turnId: string, playedSamples24k: number, energyHint: number): Readonly<AudioFaceFrame> | null;
    private endpoint;
    private predict;
    private resetTimeline;
    clearTurn(): void;
    inspect(): {
        status: NeuralFaceStatus;
        progress: number;
        cachedFrames: number;
        maxFrameIndex: number;
        lookaheadMs: number;
        fps: number;
        turnId: string | null;
        streaming: boolean;
    };
    dispose(): void;
}
