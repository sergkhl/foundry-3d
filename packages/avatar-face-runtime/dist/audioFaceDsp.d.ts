import { type AudioFaceFrame } from './audioFaceFrame.js';
export { createEmptyAudioFaceFrame, copyAudioFaceFrame, type AudioFaceFrame } from './audioFaceFrame.js';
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
    /** Linear RMS of the unwindowed audio, relative to full scale [0, 1]. */
    rms: number;
    /** Power-weighted center of the speech spectrum, if available. */
    centroidHz?: number;
    /** Power-weighted center of the 280 to 1150 Hz formant region. */
    f1Hz?: number;
}
export declare const DSP_NOISE_FLOOR = 0.007;
export declare const DSP_SPEAKING_THRESHOLD = 0.011;
export declare const DSP_FULL_SPEECH_RMS = 0.19;
export declare const DSP_ATTACK_HZ = 20;
export declare const DSP_RELEASE_HZ = 13;
/** Shared half-open band integration for AnalyserNode and PCM FFT power.
 * Normalize by total power, preserving the relative level of narrow peaks. */
export declare function measureSpeechBands(power: ArrayLike<number>, binHz: number, rms: number, out?: SpectralBands): SpectralBands;
/** Canonical 6-band formant mapping (mirrored 1:1 in Python DeterministicAudioA2F).
 * Flux is the signed change in speech-level RMS per 1/30 second. A negative dip anticipates
 * a stop. Positive flux marks its release and contributes only to prosody. */
export declare function mapSpectralBandsToArkit(bands: SpectralBands, onsetFlux: number, out: Float32Array, state?: Pick<AudioFaceFrame, 'speaking' | 'energy' | 'prosody'>, contact?: number): Pick<AudioFaceFrame, 'speaking' | 'energy' | 'prosody'>;
/** Reuses the returned frame. Copy it when retaining across render ticks. */
export declare class AudioFaceDsp {
    readonly fftSize: number;
    private readonly spectrum;
    private readonly time;
    private readonly power;
    private readonly dbPower;
    private minDb;
    private maxDb;
    private readonly bands;
    private readonly target;
    private readonly frame;
    private previousRms;
    private hold;
    private contact;
    constructor(fftSize?: number);
    configureAnalyser(analyser: AnalyserNode): void;
    reset(): void;
    sampleAnalyser(analyser: AnalyserNode | null | undefined, sampleRate: number, dt: number, muted?: boolean): Readonly<AudioFaceFrame>;
    /** With no spectral evidence, drive only jaw effort and prosody. */
    sampleRmsFallback(rms: number, _timeSec: number, dt: number): Readonly<AudioFaceFrame>;
    /** Also accepts an AudioWorklet's bands, without a DOM AnalyserNode. */
    sampleBands(bands: SpectralBands, dt: number): Readonly<AudioFaceFrame>;
}
