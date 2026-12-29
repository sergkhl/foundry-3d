import { ARKIT_COUNT, ARKIT_INDEX as I, clamp01 } from './arkitNames.js';
import { createEmptyAudioFaceFrame, type AudioFaceFrame } from './audioFaceFrame.js';
import { smooth } from './motionMath.js';
import { compressSpeechAperture, constrainMouth } from './speechCalibration.js';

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

// Canonical matched 6-band formant DSP constants (shared 1:1 with Python DeterministicAudioA2F).
export const DSP_NOISE_FLOOR = 0.007;
export const DSP_SPEAKING_THRESHOLD = 0.011;
export const DSP_FULL_SPEECH_RMS = 0.19;
export const DSP_ATTACK_HZ = 20;
export const DSP_RELEASE_HZ = 13;

const LOG_RANGE = Math.log(DSP_FULL_SPEECH_RMS / DSP_NOISE_FLOOR);
const SILENCE: SpectralBands = {
  f0: 0, lowF1: 0, highF1: 0, midF2: 0, highF2: 0, sibilant: 0, rms: 0, centroidHz: 0, f1Hz: 0,
};
const EDGES = [85, 280, 620, 1150, 2400, 4200, 9000];
const BANDS = ['f0', 'lowF1', 'highF1', 'midF2', 'highF2', 'sibilant'] as const;

function speechRms(raw: number): number {
  return raw > DSP_NOISE_FLOOR ? clamp01(raw) : 0;
}

/** Shared half-open band integration for AnalyserNode and PCM FFT power.
 * Normalize by total power, preserving the relative level of narrow peaks. */
export function measureSpeechBands(
  power: ArrayLike<number>, binHz: number, rms: number, out: SpectralBands = { ...SILENCE },
): SpectralBands {
  let total = 0, moment = 0, f1Moment = 0;
  let bin = Math.max(1, Math.ceil(EDGES[0]! / binHz));
  for (let b = 0; b < BANDS.length; b++) {
    let sum = 0, bandMoment = 0;
    const end = Math.min(power.length, Math.ceil(EDGES[b + 1]! / binHz));
    for (; bin < end; bin++) {
      const p = power[bin]!;
      sum += p;
      bandMoment += bin * p;
    }
    out[BANDS[b]!] = sum;
    if (b === 1 || b === 2) f1Moment += bandMoment;
    moment += bandMoment;
    total += sum;
  }
  const inv = total > 1e-12 ? 1 / total : 0;
  const f1Power = out.lowF1 + out.highF1;
  out.f1Hz = f1Power > total * 0.01 ? f1Moment * binHz / f1Power : 0;
  for (const key of BANDS) out[key] = Math.sqrt(out[key] * inv);
  out.centroidHz = moment * binHz * inv;
  out.rms = speechRms(rms);
  return out;
}

/** Canonical 6-band formant mapping (mirrored 1:1 in Python DeterministicAudioA2F).
 * Flux is the signed change in speech-level RMS per 1/30 second. A negative dip anticipates
 * a stop. Positive flux marks its release and contributes only to prosody. */
export function mapSpectralBandsToArkit(
  bands: SpectralBands,
  onsetFlux: number,
  out: Float32Array,
  state: Pick<AudioFaceFrame, 'speaking' | 'energy' | 'prosody'> = { speaking: false, energy: 0, prosody: 0 },
  contact = smooth((-onsetFlux - 0.08) / 0.24),
): Pick<AudioFaceFrame, 'speaking' | 'energy' | 'prosody'> {
  if (out.length !== ARKIT_COUNT) throw new RangeError('Expected 52 ARKit weights');
  out.fill(0);
  const rms = speechRms(bands.rms);
  state.speaking = rms >= DSP_SPEAKING_THRESHOLD;
  state.energy = state.prosody = 0;
  if (!rms && !contact) return state;

  const f0 = clamp01(bands.f0), low = clamp01(bands.lowF1), high = clamp01(bands.highF1);
  const mid = clamp01(bands.midF2), bright = clamp01(bands.highF2), hiss = clamp01(bands.sibilant);
  const total = f0 + low + high + mid + bright + hiss + 1e-8;
  const centroid = bands.centroidHz ??
    (180 * f0 + 420 * low + 820 * high + 1750 * mid + 3100 * bright + 6400 * hiss) / total;
  const noise = hiss / total;
  const hissDominance = hiss / (hiss + bright + mid + 1e-8);
  const sibilant = smooth((noise - 0.16) / 0.29)
    * smooth((centroid - 2100) / 2000)
    * smooth((hissDominance - 0.50) / 0.16);
  // /f,v/ have diffuse broadband friction with appreciable mid/high-F2 energy.
  // /s/ concentrates power above 4.2 kHz and exposes teeth without tucking the lower lip.
  const labiodental = smooth((noise - 0.06) / 0.15)
    * smooth(((bright + mid) / total - 0.12) / 0.24)
    * (1 - smooth((hissDominance - 0.54) / 0.14))
    * (1 - smooth((centroid - 4800) / 1400))
    * (1 - sibilant);
  const nasal = smooth((f0 / total - 0.72) / 0.14) * (1 - sibilant - labiodental);
  const vowel = (1 - sibilant - labiodental) * smooth((total - 1e-5) / 0.025);
  const formants = low + high + mid + bright + 0.22 * f0 + 1e-8;
  const front = smooth(((bright + 0.90 * mid) / formants - 0.18) / 0.32);
  const open = high / (high + low + 0.24 * f0 + 1e-8);
  const spread = vowel * smooth((front - 0.45) / 0.45);
  const back = vowel * (1 - smooth(front / 0.55));
  const vowelA = back * smooth((open - 0.42) / 0.37);
  const rounded = back - vowelA;
  // A high second harmonic in a closed /u/ can fall in the high F1 band.
  // Use the local power centroid when bins exist, with a six-band fallback.
  const f1 = bands.f1Hz;
  const vowelO = rounded * (f1 ? smooth((f1 - 375) / 190)
    : Math.max(smooth((open - 0.08) / 0.35), smooth((centroid - 420) / 330)));
  const vowelU = rounded - vowelO;
  const vowelE = spread * (f1 ? smooth((f1 - 340) / 235) : smooth((open - 0.13) / 0.58))
    * (1 - 0.75 * bright / formants);
  const vowelI = spread - vowelE;

  // Logarithmic speech loudness relative to [0.010, 0.26] RMS.
  const loudness = rms ? clamp01(Math.log(rms / DSP_NOISE_FLOOR) / LOG_RANGE) : 0;
  const seal = clamp01(Math.max(clamp01(contact), nasal * 0.85)) * (1 - sibilant - labiodental);
  const effort = loudness * (1 - seal);

  // Calm conversational jaw/lip scaling (10-12 mm typical open vowels, <= 14.5 mm peak).
  const jaw = clamp01(effort * (0.24 + 0.20 * vowelA - 0.04 * vowelO - 0.16 * vowelU
    - 0.16 * vowelI - 0.03 * vowelE - 0.20 * sibilant - 0.21 * labiodental));
  const funnel = Math.min(0.40, clamp01(effort * (0.36 * vowelO + 0.24 * vowelU + 0.05 * labiodental)));
  const pucker = Math.min(0.50, clamp01(effort * (0.50 * vowelU + 0.18 * vowelO)));
  const stretch = clamp01(effort * (0.44 * vowelI + 0.32 * vowelE + 0.30 * sibilant + 0.08 * vowelA));
  const smile = clamp01(effort * (0.26 * vowelI + 0.18 * vowelE + 0.12 * sibilant));
  const prosody = clamp01(loudness * (0.55 + vowelA * 0.2) + clamp01(onsetFlux) * 0.45);

  out[I.jawOpen] = jaw;
  out[I.jawForward] = funnel * 0.16 + effort * sibilant * 0.08;
  out[I.mouthFunnel] = funnel;
  out[I.mouthPucker] = pucker;
  out[I.mouthStretchLeft] = out[I.mouthStretchRight] = stretch;
  out[I.mouthSmileLeft] = out[I.mouthSmileRight] = smile;
  out[I.mouthLowerDownLeft] = out[I.mouthLowerDownRight] =
    clamp01(jaw * 0.20 + effort * (0.09 * sibilant + 0.05 * labiodental + 0.06 * vowelI));
  out[I.mouthUpperUpLeft] = out[I.mouthUpperUpRight] =
    clamp01(jaw * 0.14 + effort * (0.10 * sibilant + 0.16 * labiodental + 0.07 * spread));
  out[I.mouthRollLower] = clamp01(effort * labiodental * 0.72);
  out[I.mouthPressLeft] = out[I.mouthPressRight] = seal * 0.36;
  out[I.mouthClose] = seal * 0.88;
  out[I.mouthShrugUpper] = pucker * 0.14;
  out[I.mouthShrugLower] = pucker * 0.18;
  out[I.cheekSquintLeft] = out[I.cheekSquintRight] = smile * 0.24;
  out[I.browInnerUp] = prosody * 0.20;
  out[I.browOuterUpLeft] = out[I.browOuterUpRight] = prosody * 0.14;
  state.energy = loudness;
  state.prosody = prosody;
  return state;
}

function damp(current: number, target: number, attack: number, release: number): number {
  const next = current + (target - current) * (target > current ? attack : release);
  return next < 1e-4 ? 0 : next;
}

/** Reuses the returned frame. Copy it when retaining across render ticks. */
export class AudioFaceDsp {
  readonly fftSize: number;
  private readonly spectrum: Uint8Array<ArrayBuffer>;
  private readonly time: Float32Array<ArrayBuffer>;
  private readonly power: Float32Array;
  private readonly dbPower = new Float32Array(256);
  private minDb = NaN;
  private maxDb = NaN;
  private readonly bands = { ...SILENCE };
  private readonly target = createEmptyAudioFaceFrame();
  private readonly frame = createEmptyAudioFaceFrame();
  private previousRms = 0;
  private hold = 0;
  private contact = 0;

  constructor(fftSize = 1024) {
    if (!Number.isInteger(fftSize) || fftSize < 32 || fftSize > 32768 || (fftSize & (fftSize - 1))) {
      throw new RangeError('fftSize must be a power of two from 32 to 32768');
    }
    this.fftSize = fftSize;
    this.spectrum = new Uint8Array(fftSize / 2);
    this.power = new Float32Array(fftSize / 2);
    this.time = new Float32Array(fftSize);
  }

  configureAnalyser(analyser: AnalyserNode): void {
    analyser.fftSize = this.fftSize;
    analyser.smoothingTimeConstant = 0.42;
    analyser.minDecibels = -78;
    analyser.maxDecibels = -14;
  }

  reset(): void {
    this.previousRms = this.hold = this.contact = 0;
    this.frame.weights.fill(0);
    this.frame.source = 'none';
    this.frame.calibration = this.frame.bilabialContact = undefined;
    this.frame.timed = undefined;
    this.frame.speaking = false;
    this.frame.energy = this.frame.prosody = 0;
  }

  sampleAnalyser(
    analyser: AnalyserNode | null | undefined, sampleRate: number, dt: number, muted = false,
  ): Readonly<AudioFaceFrame> {
    if (!analyser || muted || !Number.isFinite(sampleRate) || sampleRate <= 0) {
      this.previousRms = this.hold = this.contact = 0;
      return this.sampleBands(SILENCE, dt);
    }
    analyser.getByteFrequencyData(this.spectrum);
    analyser.getFloatTimeDomainData(this.time);
    const min = analyser.minDecibels ?? -78, max = analyser.maxDecibels ?? -14;
    if (min !== this.minDb || max !== this.maxDb) {
      this.minDb = min;
      this.maxDb = max;
      // Square the linear amplitude 10^(dB/20). Byte zero is the clipped floor.
      for (let i = 1; i < 256; i++) this.dbPower[i] = 10 ** ((min + (i / 255) * (max - min)) / 10);
    }
    for (let i = 0; i < this.spectrum.length; i++) this.power[i] = this.dbPower[this.spectrum[i]!]!;
    let sum = 0;
    for (let i = 0; i < this.time.length; i++) sum += this.time[i]! ** 2;
    return this.sampleBands(measureSpeechBands(
      this.power, sampleRate / this.fftSize, Math.sqrt(sum / this.time.length), this.bands,
    ), dt);
  }

  /** With no spectral evidence, drive only jaw effort and prosody. */
  sampleRmsFallback(rms: number, _timeSec: number, dt: number): Readonly<AudioFaceFrame> {
    if (dt <= 0) return this.frame;
    Object.assign(this.bands, SILENCE);
    this.hold = this.contact = 0;
    this.previousRms = this.bands.rms = speechRms(rms);
    return this.sampleBands(this.bands, dt);
  }

  /** Also accepts an AudioWorklet's bands, without a DOM AnalyserNode. */
  sampleBands(bands: SpectralBands, dt: number): Readonly<AudioFaceFrame> {
    const seconds = Math.max(0, Math.min(0.1, Number.isFinite(dt) ? dt : 1 / 60));
    if (!seconds) return this.frame;
    // Keep the stop detector linear. Log compression would turn tiny changes
    // near the noise floor into large apparent attacks and closures.
    const rms = speechRms(bands.rms);
    const flux = (rms - this.previousRms) / (DSP_FULL_SPEECH_RMS * 30 * seconds);
    const dip = smooth((-flux - 0.08) / 0.24) * smooth((0.58 - rms / (this.previousRms + 1e-6)) / 0.40);
    this.previousRms = rms;
    this.hold = Math.max(0, this.hold - seconds);
    if (flux > 0.025) this.hold = 0;
    if (dip > 0) {
      this.contact = dip;
      this.hold = 0.052;
    }
    const t = this.target, f = this.frame;
    mapSpectralBandsToArkit(rms ? bands : SILENCE, flux, t.weights, t, this.contact * smooth(this.hold / 0.025));
    const attack = 1 - Math.exp(-DSP_ATTACK_HZ * seconds);
    const release = 1 - Math.exp(-DSP_RELEASE_HZ * seconds);
    for (let i = 0; i < ARKIT_COUNT; i++) f.weights[i] = damp(f.weights[i]!, t.weights[i]!, attack, release);
    compressSpeechAperture(f.weights);
    constrainMouth(f.weights);
    f.energy = damp(f.energy, t.energy, attack, release);
    f.prosody = damp(f.prosody, t.prosody, attack, release);
    f.speaking = t.speaking;
    f.source = f.speaking || f.energy > 0.01 ? 'dsp' : 'none';
    f.calibration = f.source === 'dsp' ? 'full-scale' : undefined;
    f.timed = f.source === 'dsp' ? true : undefined;
    f.bilabialContact = f.weights[I.mouthClose] ? clamp01(f.weights[I.mouthClose]! / 0.88) : undefined;
    return f;
  }
}
