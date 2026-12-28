import { ARKIT_COUNT, ARKIT_INDEX, clamp01 } from './arkitNames.js';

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

export function createEmptyAudioFaceFrame(): AudioFaceFrame {
  return {
    source: 'none',
    speaking: false,
    energy: 0,
    prosody: 0,
    weights: new Float32Array(ARKIT_COUNT),
  };
}

export function copyAudioFaceFrame(dst: AudioFaceFrame, src: Readonly<AudioFaceFrame>): AudioFaceFrame {
  dst.source = src.source;
  dst.speaking = src.speaking;
  dst.energy = src.energy;
  dst.prosody = src.prosody;
  dst.weights.set(src.weights);
  return dst;
}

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

const NOISE_FLOOR = 0.015;
const SPEAKING_THRESHOLD = 0.025;

/**
 * Pure stateless mapping from spectral band energies + onset transient flux to raw target ARKit-52 weights.
 * Exported for deterministic unit testing.
 */
export function mapSpectralBandsToArkit(
  bands: SpectralBands,
  onsetFlux: number,
  out: Float32Array,
  state: Pick<AudioFaceFrame, 'speaking' | 'energy' | 'prosody'> = { speaking: false, energy: 0, prosody: 0 },
): Pick<AudioFaceFrame, 'speaking' | 'energy' | 'prosody'> {
  if (out.length !== ARKIT_COUNT) throw new RangeError('Expected 52 ARKit weights');
  out.fill(0);
  const rms = clamp01(bands.rms);
  if (rms < NOISE_FLOOR) {
    state.speaking = false;
    state.energy = state.prosody = 0;
    return state;
  }

  // Perceptual loudness compression (speech dynamic range spans ~25 dB).
  const loudness = clamp01(Math.pow((rms - NOISE_FLOOR) / (1 - NOISE_FLOOR), 0.62) * 1.45);
  const speaking = rms >= SPEAKING_THRESHOLD || loudness > 0.08;

  const f0 = clamp01(bands.f0);
  const lowF1 = clamp01(bands.lowF1);
  const highF1 = clamp01(bands.highF1);
  const midF2 = clamp01(bands.midF2);
  const highF2 = clamp01(bands.highF2);
  const sibilant = clamp01(bands.sibilant);
  onsetFlux = Number.isFinite(onsetFlux) ? Math.max(0, onsetFlux) : 0;
  const totalSpec = f0 + lowF1 + highF1 + midF2 + highF2 + sibilant + 1e-5;
  const rLowF1 = lowF1 / totalSpec;
  const rHighF1 = highF1 / totalSpec;
  const rMidF2 = midF2 / totalSpec;
  const rHighF2 = highF2 / totalSpec;
  const rSib = sibilant / totalSpec;
  const voiced = clamp01((f0 + lowF1 + highF1) / (sibilant + 0.08));

  // Detect vowel openness ("A"), front spread ("I"/"E"), lip rounding ("O"/"U"), sibilant ("S"/"F"), and plosives ("P"/"B"/"M").
  const vowelA = clamp01((rHighF1 * 2.8 - rSib * 0.9) * voiced);
  const vowelO = clamp01((rLowF1 * 2.0 + rHighF1 * 1.1 - rHighF2 * 1.6) * voiced);
  const vowelU = clamp01((rLowF1 * 2.6 - rHighF1 * 1.1 - rMidF2 * 0.9) * voiced);
  const vowelI = clamp01((rHighF2 * 2.6 + rMidF2 * 1.1 - rLowF1 * 0.7) * voiced);
  const vowelE = clamp01((rMidF2 * 2.1 + rHighF1 * 1.2 - rLowF1 * 0.8) * voiced);
  const fricative = clamp01(rSib * 2.9 - rLowF1 * 0.8);
  const plosive = clamp01(onsetFlux * 2.4 * (1 - rSib));

  // Primary jaw opening driven by loudness + open-vowel openness, tucked during plosives and sibilants.
  const jawRaw = loudness * (0.32 + vowelA * 0.56 + vowelE * 0.34 + vowelO * 0.36 - vowelU * 0.16 - fricative * 0.22);
  const jawOpen = clamp01(jawRaw * (1 - plosive * 0.58));

  // Lip rounding (U/O) vs horizontal stretch/smile (I/E).
  const funnel = clamp01(loudness * (vowelO * 0.78 + vowelU * 0.36));
  const pucker = clamp01(loudness * (vowelU * 0.82 + vowelO * 0.22) * (1 - vowelI * 0.7));
  const stretch = clamp01(loudness * (vowelI * 0.58 + vowelE * 0.36 + fricative * 0.28) * (1 - pucker * 0.7));
  const smileSpeech = clamp01(loudness * (vowelI * 0.42 + vowelE * 0.26));

  // Fricative / labiodental lip tuck (F/V/S/T) and bilabial plosive press (P/B/M).
  const lipRollLower = clamp01(loudness * fricative * 0.55);
  const mouthPress = clamp01(plosive * 0.65 * Math.min(1, loudness * 1.4));
  const mouthClose = clamp01(plosive * 0.48 + (fricative > 0.45 ? 0.18 * fricative : 0));
  const lowerDown = clamp01(jawOpen * 0.42 + fricative * 0.20 * loudness);
  const upperUp = clamp01(jawOpen * 0.22 + fricative * 0.28 * loudness);

  // Subtle prosody (syllable peak / pitch-energy emphasis) -> natural brow & cheek engagement.
  const prosody = clamp01(loudness * 0.55 + onsetFlux * 0.75 + vowelA * 0.2);

  out[ARKIT_INDEX.jawOpen] = jawOpen;
  out[ARKIT_INDEX.jawForward] = clamp01(funnel * 0.18 + fricative * 0.12);
  out[ARKIT_INDEX.mouthFunnel] = funnel;
  out[ARKIT_INDEX.mouthPucker] = pucker;
  out[ARKIT_INDEX.mouthStretchLeft] = stretch;
  out[ARKIT_INDEX.mouthStretchRight] = stretch;
  out[ARKIT_INDEX.mouthSmileLeft] = smileSpeech;
  out[ARKIT_INDEX.mouthSmileRight] = smileSpeech;
  out[ARKIT_INDEX.mouthLowerDownLeft] = lowerDown;
  out[ARKIT_INDEX.mouthLowerDownRight] = lowerDown;
  out[ARKIT_INDEX.mouthUpperUpLeft] = upperUp;
  out[ARKIT_INDEX.mouthUpperUpRight] = upperUp;
  out[ARKIT_INDEX.mouthRollLower] = lipRollLower;
  out[ARKIT_INDEX.mouthRollUpper] = clamp01(mouthPress * 0.28);
  out[ARKIT_INDEX.mouthPressLeft] = mouthPress;
  out[ARKIT_INDEX.mouthPressRight] = mouthPress;
  out[ARKIT_INDEX.mouthClose] = mouthClose;
  out[ARKIT_INDEX.mouthShrugUpper] = clamp01(pucker * 0.24 + fricative * 0.14);
  out[ARKIT_INDEX.mouthShrugLower] = clamp01(pucker * 0.20 + mouthPress * 0.22);
  out[ARKIT_INDEX.cheekSquintLeft] = clamp01(smileSpeech * 0.28);
  out[ARKIT_INDEX.cheekSquintRight] = clamp01(smileSpeech * 0.28);
  out[ARKIT_INDEX.browInnerUp] = clamp01(prosody * 0.22);
  out[ARKIT_INDEX.browOuterUpLeft] = clamp01(prosody * 0.16);
  out[ARKIT_INDEX.browOuterUpRight] = clamp01(prosody * 0.16);

  state.speaking = speaking;
  state.energy = loudness;
  state.prosody = prosody;
  return state;
}

const SILENCE: SpectralBands = { f0: 0, lowF1: 0, highF1: 0, midF2: 0, highF2: 0, sibilant: 0, rms: 0 };

function damp(current: number, target: number, attack: number, release: number): number {
  const next = current + (target - current) * (target > current ? attack : release);
  return next < 1e-4 ? 0 : next;
}

/**
 * Tier 1 WebAudio articulation. Sampling returns one reused frame. Use
 * copyAudioFaceFrame when retaining it across render ticks.
 */
export class AudioFaceDsp {
  readonly fftSize: number;
  private readonly spectrum: Uint8Array<ArrayBuffer>;
  private readonly time: Float32Array<ArrayBuffer>;
  private readonly bands = { ...SILENCE };
  private readonly target = createEmptyAudioFaceFrame();
  private readonly frame = createEmptyAudioFaceFrame();
  private previousRms = 0;

  constructor(fftSize = 1024) {
    if (!Number.isInteger(fftSize) || fftSize < 32 || fftSize > 32768 || (fftSize & (fftSize - 1))) {
      throw new RangeError('fftSize must be a power of two from 32 to 32768');
    }
    this.fftSize = fftSize;
    this.spectrum = new Uint8Array(fftSize / 2);
    this.time = new Float32Array(fftSize);
  }

  configureAnalyser(analyser: AnalyserNode): void {
    analyser.fftSize = this.fftSize;
    analyser.smoothingTimeConstant = 0.42;
    analyser.minDecibels = -78;
    analyser.maxDecibels = -14;
  }

  reset(): void {
    this.previousRms = 0;
    this.frame.weights.fill(0);
    this.frame.source = 'none';
    this.frame.speaking = false;
    this.frame.energy = this.frame.prosody = 0;
  }

  private band(lo: number, hi: number, binHz: number): number {
    // Half-open intervals avoid counting formant boundary bins twice.
    const first = Math.max(1, Math.ceil(lo / binHz));
    const end = Math.min(this.spectrum.length, Math.ceil(hi / binHz));
    if (first >= end) return 0;
    let sum = 0;
    for (let i = first; i < end; i++) sum += this.spectrum[i]! ** 2;
    return Math.sqrt(sum / (end - first)) / 255;
  }

  sampleAnalyser(
    analyser: AnalyserNode | null | undefined, sampleRate: number, dt: number, muted = false,
  ): Readonly<AudioFaceFrame> {
    if (!analyser || muted || !Number.isFinite(sampleRate) || sampleRate <= 0) {
      return this.sampleBands(SILENCE, dt);
    }
    analyser.getByteFrequencyData(this.spectrum);
    analyser.getFloatTimeDomainData(this.time);
    let sum = 0;
    for (let i = 0; i < this.time.length; i++) sum += this.time[i]! ** 2;
    const hz = sampleRate / this.fftSize;
    const b = this.bands;
    b.f0 = this.band(85, 280, hz);
    b.lowF1 = this.band(280, 620, hz);
    b.highF1 = this.band(620, 1150, hz);
    b.midF2 = this.band(1150, 2400, hz);
    b.highF2 = this.band(2400, 4200, hz);
    b.sibilant = this.band(4200, 9000, hz);
    b.rms = clamp01(Math.sqrt(sum / this.time.length) * 2.8);
    return this.sampleBands(b, dt);
  }

  /** Replay or headless fallback when the mixer exposes only an RMS envelope. */
  sampleRmsFallback(rms: number, timeSec: number, dt: number): Readonly<AudioFaceFrame> {
    const level = clamp01(rms * 2.4);
    if (level < NOISE_FLOOR) return this.sampleBands(SILENCE, dt);
    const p1 = 0.5 + 0.5 * Math.sin(timeSec * 11.3);
    const p2 = 0.5 + 0.5 * Math.cos(timeSec * 7.9 + 0.8);
    const b = this.bands;
    b.f0 = level * 0.5;
    b.lowF1 = level * (0.25 + 0.35 * p2);
    b.highF1 = level * (0.35 + 0.45 * p1);
    b.midF2 = level * (0.20 + 0.30 * (1 - p2));
    b.highF2 = level * (0.12 + 0.22 * (1 - p1));
    b.sibilant = level * (0.06 + 0.14 * Math.max(0, Math.sin(timeSec * 19.1)));
    b.rms = level;
    return this.sampleBands(b, dt);
  }

  /** Can also consume bands from an AudioWorklet without a DOM AnalyserNode. */
  sampleBands(bands: SpectralBands, dt: number): Readonly<AudioFaceFrame> {
    const seconds = Math.max(0, Math.min(0.1, Number.isFinite(dt) ? dt : 1 / 60));
    if (!seconds) return this.frame;
    const rms = clamp01(bands.rms);
    const flux = Math.max(0, rms - this.previousRms) * 2.2;
    this.previousRms = rms;
    const t = this.target;
    mapSpectralBandsToArkit(bands, flux, t.weights, t);
    const attack = 1 - Math.exp(-26 * seconds);
    const release = 1 - Math.exp(-15 * seconds);
    const f = this.frame;
    for (let i = 0; i < ARKIT_COUNT; i++) {
      f.weights[i] = damp(f.weights[i]!, t.weights[i]!, attack, release);
    }
    f.energy = damp(f.energy, t.energy, attack, release);
    f.prosody = damp(f.prosody, t.prosody, attack, release);
    f.speaking = t.speaking;
    f.source = f.speaking || f.energy > 0.01 ? 'dsp' : 'none';
    return f;
  }
}
