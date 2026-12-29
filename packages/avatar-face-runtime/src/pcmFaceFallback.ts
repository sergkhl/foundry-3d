import { ARKIT_COUNT, clamp01 } from './arkitNames.js';
import {
  AudioFaceDsp, copyAudioFaceFrame, createEmptyAudioFaceFrame, mapSpectralBandsToArkit, measureSpeechBands,
  type AudioFaceFrame, type SpectralBands,
} from './audioFaceDsp.js';
import { interpolateWeights } from './audioFaceFrame.js';
import { monotoneCubic } from './motionMath.js';
import { compressSpeechAperture, constrainMouth } from './speechCalibration.js';

const FPS = 30;
const DEFAULT_RATE = 24_000;
type Pcm16 = Uint8Array | Int16Array;
type FrameSink = (frame: Readonly<AudioFaceFrame>, index: number) => void;

function bytesOf(pcm: Pcm16): Uint8Array {
  return pcm instanceof Uint8Array ? pcm : new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength);
}

/** 50%-overlapped Hann-windowed radix-2 DFT. Retains the previous hop to form a
 * 2-hop (66.7 ms) spectral window while measuring time-domain RMS strictly on the
 * current hop, eliminating pitch-synchronous chatter without delaying onsets/stops. */
class PcmSpectrum {
  private readonly hopMax: number;
  private readonly prev: Float64Array;
  private prevCount = 0;
  private readonly real: Float64Array;
  private readonly imag: Float64Array;
  private readonly power: Float32Array;
  private readonly bands: SpectralBands = {
    f0: 0, lowF1: 0, highF1: 0, midF2: 0, highF2: 0, sibilant: 0, rms: 0, centroidHz: 0, f1Hz: 0,
  };

  constructor(private readonly rate: number) {
    this.hopMax = Math.ceil(rate / FPS);
    this.prev = new Float64Array(this.hopMax);
    const size = Math.max(1024, 2 ** Math.ceil(Math.log2(this.hopMax * 2)));
    this.real = new Float64Array(size);
    this.imag = new Float64Array(size);
    this.power = new Float32Array(size / 2);
  }

  reset(): void {
    this.prevCount = 0;
  }

  measure(pcm: Uint8Array, commit = true): SpectralBands {
    const { real, imag, power, prev } = this;
    const n = real.length;
    const count = Math.min(this.hopMax, Math.floor(pcm.length / 2));
    // Measure unwindowed RMS on the current hop so onset/offset/stop dips stay crisp.
    let hopSquares = 0;
    const prevCount = this.prevCount;
    const totalCount = Math.min(n, prevCount + count);
    const prevKeep = totalCount - count;
    let sum = 0;
    for (let i = 0; i < prevKeep; i++) {
      const v = prev[prevCount - prevKeep + i]!;
      real[i] = v;
      sum += v;
    }
    for (let i = 0; i < count; i++) {
      const v = ((pcm[i * 2]! | (pcm[i * 2 + 1]! << 8)) << 16 >> 16) / 32768;
      real[prevKeep + i] = v;
      sum += v;
      hopSquares += v * v;
    }
    if (commit) {
      for (let i = 0; i < count; i++) prev[i] = real[prevKeep + i]!;
      this.prevCount = count;
    }
    const rawRms = Math.sqrt(hopSquares / (count || 1));
    const mean = sum / (totalCount || 1);
    for (let i = 0; i < totalCount; i++) {
      real[i] = (real[i]! - mean) * (0.5 - 0.5 * Math.cos(2 * Math.PI * i / (totalCount || 1)));
    }
    real.fill(0, totalCount);
    imag.fill(0);
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        const value = real[j]!;
        real[j] = real[i]!;
        real[i] = value;
      }
    }
    for (let width = 2; width <= n; width *= 2) {
      const half = width / 2, angle = -2 * Math.PI / width;
      const cos = Math.cos(angle), sin = Math.sin(angle);
      for (let base = 0; base < n; base += width) {
        let x = 1, y = 0;
        for (let a = base; a < base + half; a++) {
          const b = a + half;
          const re = x * real[b]! - y * imag[b]!, im = x * imag[b]! + y * real[b]!;
          real[b] = real[a]! - re;
          imag[b] = imag[a]! - im;
          real[a]! += re;
          imag[a]! += im;
          const nextX = x * cos - y * sin;
          y = x * sin + y * cos;
          x = nextX;
        }
      }
    }
    for (let i = 0; i < power.length; i++) power[i] = real[i]! ** 2 + imag[i]! ** 2;
    return measureSpeechBands(power, this.rate / n, rawRms, this.bands);
  }
}

function quantize(frame: Readonly<AudioFaceFrame>, out: Uint8Array, offset: number): void {
  for (let i = 0; i < ARKIT_COUNT; i++) out[offset + i] = Math.round(255 * clamp01(frame.weights[i]!));
}

/** Pure TS mono PCM16 LE to full-scale ARKit-52 at 30 Hz. One instance per
 * stream. The byte APIs return frame-major payloads for injectFrames({source:'dsp'}). */
export class DeterministicPcmA2F {
  readonly sampleRate: number;
  readonly fps = FPS;
  private readonly spectrum: PcmSpectrum;
  private readonly dsp = new AudioFaceDsp();
  private readonly pending: Uint8Array;
  private size = 0;
  private emitted = 0;

  constructor(options: number | { sampleRate?: number } = DEFAULT_RATE) {
    const rate = typeof options === 'number' ? options : options.sampleRate ?? DEFAULT_RATE;
    if (!Number.isSafeInteger(rate) || rate < FPS) throw new RangeError('Invalid PCM sample rate');
    this.sampleRate = rate;
    this.spectrum = new PcmSpectrum(rate);
    this.pending = new Uint8Array(2 * Math.ceil(rate / FPS));
  }

  reset(): void {
    this.size = this.emitted = 0;
    this.spectrum.reset();
    this.dsp.reset();
  }

  /** Analyze an individual block. Supply out to retain an independent frame. */
  inferFrame(pcm16: Pcm16, out: AudioFaceFrame = createEmptyAudioFaceFrame()): AudioFaceFrame {
    const bytes = bytesOf(pcm16);
    if (bytes.length > this.pending.length) throw new RangeError('Expected one PCM frame');
    const frame = this.dsp.sampleBands(this.spectrum.measure(bytes, true), 1 / FPS);
    copyAudioFaceFrame(out, frame);
    out.calibration = 'full-scale';
    return out;
  }

  /** Server-compatible single-frame writer, including unaligned PCM byte slices. */
  inferQuantizedFrame(pcm16: Pcm16, out: Uint8Array = new Uint8Array(ARKIT_COUNT), outOffset = 0): Uint8Array {
    if (!Number.isSafeInteger(outOffset) || outOffset < 0 || outOffset + ARKIT_COUNT > out.length) {
      throw new RangeError('Expected room for 52 weights');
    }
    quantize(this.inferFrame(pcm16, this.scratch), out, outOffset);
    return out;
  }

  private readonly scratch = createEmptyAudioFaceFrame();

  /** Arbitrary packet boundaries, including splits between the two bytes of a
   * sample. A sink can consume the reused float frame before quantization. */
  push(pcm16: Pcm16, sink?: FrameSink): Uint8Array {
    const bytes = bytesOf(pcm16), rate = this.sampleRate;
    const end = Math.ceil(this.emitted * rate / FPS) + Math.floor((this.size + bytes.length) / 2);
    const count = Math.floor(end * FPS / rate) - this.emitted;
    const result = new Uint8Array(count * ARKIT_COUNT);
    for (let i = 0, offset = 0; i < bytes.length;) {
      // Absolute boundaries avoid cumulative drift at rates not divisible by 30.
      const length = 2 * (Math.ceil((this.emitted + 1) * rate / FPS) - Math.ceil(this.emitted * rate / FPS));
      const take = Math.min(length - this.size, bytes.length - i);
      this.pending.set(bytes.subarray(i, i + take), this.size);
      i += take;
      this.size += take;
      if (this.size < length) break;
      const frame = this.inferFrame(this.pending.subarray(0, length), this.scratch);
      sink?.(frame, this.emitted);
      quantize(frame, result, offset);
      this.size = 0;
      this.emitted++;
      offset += ARKIT_COUNT;
    }
    return result;
  }

  /** Read the tail without advancing envelope or spectral overlap state while waiting for more PCM. */
  previewPending(out: AudioFaceFrame): AudioFaceFrame | undefined {
    if (this.size < 2) return;
    const bands = this.spectrum.measure(this.pending.subarray(0, this.size), false);
    mapSpectralBandsToArkit(bands, 0, out.weights, out);
    compressSpeechAperture(out.weights);
    constrainMouth(out.weights);
    out.source = out.speaking ? 'dsp' : 'none';
    out.calibration = 'full-scale';
    out.bilabialContact = out.consonantWeight = out.neuralBlend = undefined;
    out.timed = true;
    return out;
  }

  /** Emit one last short block, ignoring a dangling half-sample. */
  flush(sink?: FrameSink): Uint8Array {
    const size = this.size;
    this.size = 0;
    if (size < 2) return new Uint8Array();
    const frame = this.inferFrame(this.pending.subarray(0, size), this.scratch);
    sink?.(frame, this.emitted);
    this.emitted++;
    const out = new Uint8Array(ARKIT_COUNT);
    quantize(frame, out, 0);
    return out;
  }

  /** Batch convenience. A trailing partial block can be omitted for fixed-length caches. */
  analyze(pcm16: Pcm16, includePartial = true): Uint8Array {
    this.reset();
    const result = this.push(pcm16);
    const tail = includePartial ? this.flush() : undefined;
    if (!tail?.length) return result;
    const joined = new Uint8Array(result.length + tail.length);
    joined.set(result);
    joined.set(tail, result.length);
    return joined;
  }
}

/** Two minutes of playback-aligned spectral frames. Network arrivals can run
 * far ahead of the speaker. Rewinding reads the original analysis exactly. */
export class PcmFaceFallback {
  private readonly analyzer: DeterministicPcmA2F;
  private readonly frames = new Array<AudioFaceFrame>(120 * FPS);
  private readonly silence = createEmptyAudioFaceFrame();
  private readonly preview = createEmptyAudioFaceFrame();
  private readonly interpolated = createEmptyAudioFaceFrame();
  private bytes = 0;
  private complete = 0;

  constructor(options: number | { sampleRate?: number } = DEFAULT_RATE) {
    this.analyzer = new DeterministicPcmA2F(options);
  }

  private readonly retain: FrameSink = (frame, index) => {
    copyAudioFaceFrame(this.frames[index % this.frames.length] ??= createEmptyAudioFaceFrame(), frame);
    this.complete = index + 1;
  };

  push(bytes: Pcm16): void {
    this.bytes += bytes.byteLength;
    this.analyzer.push(bytes, this.retain);
  }

  finish(): void {
    this.analyzer.flush(this.retain);
  }

  sample(cursor: number): Readonly<AudioFaceFrame> | undefined {
    if (this.bytes < 2 || !Number.isFinite(cursor) || cursor < 0) return;
    const position = cursor * FPS / this.analyzer.sampleRate;
    const index = Math.floor(position), t = position - index;
    const size = this.frames.length;
    if (cursor >= Math.floor(this.bytes / 2) || index < this.complete - size) return this.silence;
    if (index === this.complete) return this.analyzer.previewPending(this.preview);
    const a = this.frames[index % size]!;
    if (!t || a.source === 'none' || index + 1 >= this.complete) return a;
    const b = this.frames[(index + 1) % size]!;
    const prev = index > Math.max(0, this.complete - size) ? this.frames[(index - 1) % size]! : a;
    const next = index + 2 < this.complete ? this.frames[(index + 2) % size]! : b;
    const out = this.interpolated;
    interpolateWeights(out.weights, prev.weights, a.weights, b.weights, next.weights, t);
    out.energy = monotoneCubic(prev.energy, a.energy, b.energy, next.energy, t);
    out.prosody = monotoneCubic(prev.prosody, a.prosody, b.prosody, next.prosody, t);
    out.bilabialContact = monotoneCubic(prev.bilabialContact ?? 0, a.bilabialContact ?? 0,
      b.bilabialContact ?? 0, next.bilabialContact ?? 0, t);
    out.speaking = a.speaking;
    out.source = 'dsp';
    out.calibration = 'full-scale';
    out.timed = true;
    return out;
  }
}
