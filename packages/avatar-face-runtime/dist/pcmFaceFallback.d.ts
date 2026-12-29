import { type AudioFaceFrame } from './audioFaceDsp.js';
type Pcm16 = Uint8Array | Int16Array;
type FrameSink = (frame: Readonly<AudioFaceFrame>, index: number) => void;
/** Pure TS mono PCM16 LE to full-scale ARKit-52 at 30 Hz. One instance per
 * stream. The byte APIs return frame-major payloads for injectFrames({source:'dsp'}). */
export declare class DeterministicPcmA2F {
    readonly sampleRate: number;
    readonly fps = 30;
    private readonly spectrum;
    private readonly dsp;
    private readonly pending;
    private size;
    private emitted;
    constructor(options?: number | {
        sampleRate?: number;
    });
    reset(): void;
    /** Analyze an individual block. Supply out to retain an independent frame. */
    inferFrame(pcm16: Pcm16, out?: AudioFaceFrame): AudioFaceFrame;
    /** Server-compatible single-frame writer, including unaligned PCM byte slices. */
    inferQuantizedFrame(pcm16: Pcm16, out?: Uint8Array, outOffset?: number): Uint8Array;
    private readonly scratch;
    /** Arbitrary packet boundaries, including splits between the two bytes of a
     * sample. A sink can consume the reused float frame before quantization. */
    push(pcm16: Pcm16, sink?: FrameSink): Uint8Array;
    /** Read the tail without advancing envelope or spectral overlap state while waiting for more PCM. */
    previewPending(out: AudioFaceFrame): AudioFaceFrame | undefined;
    /** Emit one last short block, ignoring a dangling half-sample. */
    flush(sink?: FrameSink): Uint8Array;
    /** Batch convenience. A trailing partial block can be omitted for fixed-length caches. */
    analyze(pcm16: Pcm16, includePartial?: boolean): Uint8Array;
}
/** Two minutes of playback-aligned spectral frames. Network arrivals can run
 * far ahead of the speaker. Rewinding reads the original analysis exactly. */
export declare class PcmFaceFallback {
    private readonly analyzer;
    private readonly frames;
    private readonly silence;
    private readonly preview;
    private readonly interpolated;
    private bytes;
    private complete;
    constructor(options?: number | {
        sampleRate?: number;
    });
    private readonly retain;
    push(bytes: Pcm16): void;
    finish(): void;
    sample(cursor: number): Readonly<AudioFaceFrame> | undefined;
}
export {};
