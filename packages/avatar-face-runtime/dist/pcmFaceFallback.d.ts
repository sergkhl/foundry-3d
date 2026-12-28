import { type AudioFaceFrame } from './audioFaceDsp.js';
/**
 * Keep two minutes of 10 ms RMS values in playback order. A server can send
 * audio far ahead of the speaker, so never drive the jaw from packet arrival.
 */
export declare class PcmFaceFallback {
    private readonly rms;
    private readonly dsp;
    private pendingByte;
    private samples;
    private sum;
    private lastCursor;
    push(bytes: Uint8Array): void;
    private append;
    sample(cursor: number): Readonly<AudioFaceFrame> | undefined;
}
