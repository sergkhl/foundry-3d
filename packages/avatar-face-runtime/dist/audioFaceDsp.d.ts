export interface AudioFaceFrame {
    /** Which engine produced these weights (`'none'` when silent/muted). */
    source: 'none' | 'dsp' | 'neural';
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
/** Band energies extracted from an FFT magnitude spectrum (normalized linear 0..1 per band). */
export interface SpectralBands {
    /** 85-280 Hz: fundamental / vocal cord hum (voiced vs unvoiced). */
    f0: number;
    /** 280-620 Hz: low F1 (closed vowels U/I/O). */
    lowF1: number;
    /** 620-1150 Hz: open F1 (open vowels A/E/O). */
    highF1: number;
    /** 1150-2400 Hz: mid/front F2 (E/I vs back U/O). */
    midF2: number;
    /** 2400-4200 Hz: bright F2/F3 (I, dental/alveolar resonance). */
    highF2: number;
    /** 4200-9000 Hz: sibilants & fricatives (S, Z, SH, F, V, T). */
    sibilant: number;
    /** Broadband RMS energy [0, 1]. */
    rms: number;
}
/**
 * Pure stateless mapping from spectral band energies + onset transient flux to raw target ARKit-52 weights.
 * Exported for deterministic unit testing.
 */
export declare function mapSpectralBandsToArkit(bands: SpectralBands, onsetFlux: number, out: Float32Array, state?: Pick<AudioFaceFrame, 'speaking' | 'energy' | 'prosody'>): Pick<AudioFaceFrame, 'speaking' | 'energy' | 'prosody'>;
/**
 * Tier 1 WebAudio articulation. Sampling returns one reused frame. Use
 * copyAudioFaceFrame when retaining it across render ticks.
 */
export declare class AudioFaceDsp {
    readonly fftSize: number;
    private readonly spectrum;
    private readonly time;
    private readonly bands;
    private readonly target;
    private readonly frame;
    private previousRms;
    constructor(fftSize?: number);
    configureAnalyser(analyser: AnalyserNode): void;
    reset(): void;
    private band;
    sampleAnalyser(analyser: AnalyserNode | null | undefined, sampleRate: number, dt: number, muted?: boolean): Readonly<AudioFaceFrame>;
    /** Replay or headless fallback when the mixer exposes only an RMS envelope. */
    sampleRmsFallback(rms: number, timeSec: number, dt: number): Readonly<AudioFaceFrame>;
    /** Can also consume bands from an AudioWorklet without a DOM AnalyserNode. */
    sampleBands(bands: SpectralBands, dt: number): Readonly<AudioFaceFrame>;
}
