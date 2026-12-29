import { ARKIT_COUNT, ARKIT_INDEX as I, clamp01, SPEECH_MOUTH_CHANNELS } from './arkitNames.js';
import {
  copyAudioFaceFrame, createEmptyAudioFaceFrame, interpolateWeights,
  type AudioFaceCalibration, type AudioFaceFrame,
} from './audioFaceFrame.js';
import { lerp, smooth } from './motionMath.js';
import { NeuralBilabialDetector } from './neuralBilabialDetector.js';
import {
  applyBilabialClosure, calibrateSpeechFrame, constrainMouth, isRawLam, type SpeechCalibrationProfile,
} from './speechCalibration.js';
import { VisemeTimeline, fuseVisemeWithSpeech, type TimedWord } from './visemeSolver.js';
import { PcmFaceFallback } from './pcmFaceFallback.js';

const PCM_RATE = 24_000;
const TARGET_RATE = 16_000;
const MOUTH_INDICES = SPEECH_MOUTH_CHANNELS.map(name => I[name]);
export const NEURAL_CROSSFADE_MS = 150;
export const VISEME_CROSSFADE_MS = 140;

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
export function resamplePcm16To16kFloat(pcm16: Uint8Array, sourceRate = PCM_RATE): Float32Array {
  if (!Number.isFinite(sourceRate) || sourceRate <= 0) throw new RangeError('Invalid sample rate');
  const n = Math.floor(pcm16.byteLength / 2);
  if (!n) return new Float32Array();
  const view = new DataView(pcm16.buffer, pcm16.byteOffset, n * 2);
  const ratio = sourceRate / TARGET_RATE;
  const out = new Float32Array(Math.max(1, Math.floor(n / ratio)));
  for (let i = 0; i < out.length; i++) {
    const pos = i * ratio;
    const lo = Math.floor(pos);
    const a = view.getInt16(lo * 2, true);
    const b = view.getInt16(Math.min(n - 1, lo + 1) * 2, true);
    out[i] = (a + (b - a) * (pos - lo)) / 32768;
  }
  return out;
}

function normalizeCalibration(
  source: 'neural' | 'dsp',
  calibration?: AudioFaceCalibration,
): 'raw-lam-int8' | 'full-scale' {
  if (source === 'dsp' || calibration === 'full-scale') return 'full-scale';
  // Accept both server wire 'lam-int8' and client 'raw-lam-int8'.
  return 'raw-lam-int8';
}

function crossfadeFrames(
  from: Readonly<AudioFaceFrame>,
  to: Readonly<AudioFaceFrame>,
  alpha: number,
  out: AudioFaceFrame,
  profile?: SpeechCalibrationProfile,
): AudioFaceFrame {
  const a = smooth(alpha);
  const fromSpeaking = from.speaking, toSpeaking = to.speaking;
  const fromSource = from.source, toSource = to.source;
  const fromBlend = from.neuralBlend ?? Number(fromSource === 'neural');
  const toBlend = to.neuralBlend ?? Number(toSource === 'neural');
  const fromContact = from.bilabialContact ?? 0, toContact = to.bilabialContact ?? 0;
  const fromEnergy = from.energy, toEnergy = to.energy;
  const fromProsody = from.prosody, toProsody = to.prosody;
  for (let i = 0; i < ARKIT_COUNT; i++) {
    out.weights[i] = lerp(from.weights[i]!, to.weights[i]!, a);
  }
  out.speaking = fromSpeaking || toSpeaking;
  out.source = a > 0 ? toSource : fromSource;
  out.calibration = 'full-scale';
  out.timed = true;
  out.consonantWeight = undefined;
  out.neuralBlend = lerp(fromBlend, toBlend, a);
  out.bilabialContact = lerp(fromContact, toContact, a);
  out.energy = lerp(fromEnergy, toEnergy, a);
  out.prosody = lerp(fromProsody, toProsody, a);
  constrainMouth(out.weights, true, profile);
  return out;
}

/** Ramp towards a live prediction over NEURAL_CROSSFADE_MS. */
export function blendAudioFaceFrames(
  dsp: Readonly<AudioFaceFrame>,
  neural: Readonly<AudioFaceFrame> | null,
  elapsedSec: number,
  out = createEmptyAudioFaceFrame(),
  profile?: SpeechCalibrationProfile,
): Readonly<AudioFaceFrame> {
  if (!neural || elapsedSec <= 0) return dsp;
  const prediction = isRawLam(neural)
    ? calibrateSpeechFrame(out === dsp ? createEmptyAudioFaceFrame() : out, neural, profile) : neural;
  if (elapsedSec >= NEURAL_CROSSFADE_MS / 1000) return prediction;
  return crossfadeFrames(dsp, prediction, elapsedSec * 1000 / NEURAL_CROSSFADE_MS, out, profile);
}

function describePrediction(out: AudioFaceFrame, energyHint?: number): void {
  const w = out.weights;
  let mouth = 0;
  for (const i of MOUTH_INDICES) mouth = Math.max(mouth, w[i]!);
  // Estimate fallback energy from primary speech articulators rather than
  // max(MOUTH_INDICES) so raw LAM lowerDown/shrug baselines never peg energy=1.
  const primary = Math.max(
    w[I.jawOpen]!, w[I.mouthFunnel]!, w[I.mouthPucker]!,
    w[I.mouthStretchLeft]!, w[I.mouthStretchRight]!,
  );
  // Suppress inferred energy when raw LAM shows a closed-jaw bilabial stop so
  // pucker leakage doesn't masquerade as loud speech when no RMS hint is supplied.
  const closedStop = isRawLam(out) && w[I.mouthClose]! > 1.5 * w[I.jawOpen]! && w[I.jawOpen]! < 0.04;
  const inferred = closedStop ? clamp01(w[I.jawOpen]! * 2) : isRawLam(out) ? clamp01(primary * 2.4) : clamp01(primary);
  const energy = energyHint !== undefined ? clamp01(energyHint) : inferred;
  out.speaking = mouth > 0.04 || energy > 0.03;
  out.energy = energy;
  out.prosody = clamp01((w[I.browInnerUp]! + w[I.jawOpen]!) * 0.65);
}

function sameScale(a: AudioFaceFrame, b?: AudioFaceFrame): boolean {
  return !!b && a.source === b.source && a.calibration === b.calibration;
}

function validFps(fps: number): boolean {
  return Number.isFinite(fps) && fps > 0 && fps <= PCM_RATE;
}

/**
 * Single speech normalizer for server-streamed ARKit-52 frames, AudioFaceDsp / PCM
 * fallback, raw-LAM soft bilabial closure, bidirectional crossfades, and viseme fusion.
 * Calls to sampleAt reuse result buffers and never wait for a producer.
 */
export class NeuralFaceClient {
  private readonly config: NeuralFaceConfig;
  private readonly lookaheadMs: number;
  private readonly listeners = new Set<() => void>();

  private turnId: string | null = null;
  private closed = false;
  private streaming = false;
  private fps = 30;
  private readonly timeline = new Map<number, AudioFaceFrame>();
  private readonly visemes = new VisemeTimeline();
  private readonly bilabials = new NeuralBilabialDetector();
  private readonly calibrated = createEmptyAudioFaceFrame();
  private readonly boundary = createEmptyAudioFaceFrame();
  private readonly fused = createEmptyAudioFaceFrame();
  private maxFrameIndex = -1;
  private readonly prediction = createEmptyAudioFaceFrame();
  private readonly blend = createEmptyAudioFaceFrame();
  private readonly lastNeural = createEmptyAudioFaceFrame();
  private readonly visemeBlend = createEmptyAudioFaceFrame();
  private readonly lastViseme = createEmptyAudioFaceFrame();
  private hasLastNeural = false;
  private neuralPhase = 0;
  private visemePhase = 0;
  private hadWords = false;
  private hasLastViseme = false;
  private lastCursor = -1;
  private fallback?: PcmFaceFallback;

  constructor(config: NeuralFaceConfig = {}) {
    this.config = config;
    this.lookaheadMs = Math.max(0, config.lookaheadMs ?? 280);
  }

  get state(): NeuralFaceStatus { return this.streaming ? 'ready' : 'idle'; }
  get progress(): number { return this.streaming ? 1 : 0; }
  get isReady(): boolean { return this.streaming; }
  get recommendedPrebufferSamples(): number {
    return this.isReady ? Math.round(this.lookaheadMs * PCM_RATE / 1000) : 0;
  }

  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => { this.listeners.delete(listener); };
  };

  private emit(): void {
    for (const listener of this.listeners) listener();
  }

  beginTurn(turnId: string): void {
    if (!turnId) throw new TypeError('A turn ID is required');
    this.clearTurn();
    this.closed = false;
    this.turnId = turnId;
    this.visemes.beginTurn(turnId);
  }

  injectWords(turnId: string, words: readonly TimedWord[]): void {
    if (this.closed || !words.length) return;
    if (this.turnId === null) this.beginTurn(turnId);
    const wasEmpty = this.visemes.cues.length === 0;
    this.visemes.pushWords(turnId, words);
    // If words arrive mid-playback after audio already started without words,
    // crossfade smoothly from audio -> viseme over VISEME_CROSSFADE_MS.
    if (wasEmpty && this.visemes.cues.length > 0 && this.lastCursor >= 0 && !this.hadWords) {
      this.visemePhase = 0;
    }
  }

  /** 52 unsigned bytes per frame, exactly 1560 payload bytes/s at 30 Hz. */
  injectFrames(turnId: string, startFrame: number, quantizedUint8Frames: Uint8Array, fps?: number | NeuralFrameOptions): void {
    if (!(quantizedUint8Frames instanceof Uint8Array)) throw new TypeError('Expected Uint8Array');
    this.inject(turnId, startFrame, quantizedUint8Frames, fps);
  }

  /** Default ComputeFabric framing is a little-endian uint32 index followed by one raw frame. */
  injectFramedPacket(turnId: string, packet: Uint8Array, fps?: number | NeuralFrameOptions): void {
    if (!(packet instanceof Uint8Array) || packet.length !== 4 + ARKIT_COUNT) {
      throw new RangeError('Expected a 56-byte indexed ARKit packet');
    }
    const startFrame = new DataView(packet.buffer, packet.byteOffset, 4).getUint32(0, true);
    this.injectFrames(turnId, startFrame, packet.subarray(4), fps);
  }

  injectFloatFrames(turnId: string, startFrame: number, floatFrames: Float32Array, fps?: number | NeuralFrameOptions): void {
    if (!(floatFrames instanceof Float32Array)) throw new TypeError('Expected Float32Array');
    this.inject(turnId, startFrame, floatFrames, fps);
  }

  private inject(turnId: string, start: number, data: Uint8Array | Float32Array, fps?: number | NeuralFrameOptions): void {
    // First packet can open a fresh client. An active or closed turn can only
    // be replaced by an explicit beginTurn so delayed WS messages stay stale.
    if (this.closed || (this.turnId !== null && turnId !== this.turnId)) return;
    const options = typeof fps === 'number' ? { fps } : fps;
    const rate = options?.fps ?? this.fps;
    const source = options?.source ?? 'neural';
    const calibration = normalizeCalibration(source, options?.calibration);
    if (!validFps(rate) || (this.streaming && rate !== this.fps)) throw new RangeError('Inconsistent frame rate');
    if (!Number.isSafeInteger(start) || start < 0 || !Number.isSafeInteger(start + data.length / ARKIT_COUNT) ||
      data.length % ARKIT_COUNT) throw new RangeError('Expected complete 52-channel frames at a valid index');
    if (!data.length) return;
    if (this.turnId === null) this.beginTurn(turnId);
    const first = !this.streaming;
    if (first) {
      this.resetTimeline();
      this.streaming = true;
    }
    this.storeFrames(start, data, { fps: rate, source, calibration });
    if (first) this.emit();
  }

  private storeFrames(
    start: number, data: Uint8Array | Float32Array,
    { fps, source, calibration }: { fps: number; source: 'neural' | 'dsp'; calibration: 'raw-lam-int8' | 'full-scale' },
  ): void {
    this.fps = fps;
    const quantized = data instanceof Uint8Array;
    const count = data.length / ARKIT_COUNT;
    const previous = this.maxFrameIndex;
    this.maxFrameIndex = Math.max(previous, start + count - 1);
    // Bound even a multi-hour stream, while retaining the latest two minutes for replay.
    const capacity = Math.min(14_400, Math.ceil(fps * 120));
    const oldest = this.maxFrameIndex - capacity + 1;
    if (oldest > previous) this.timeline.clear();
    else for (let i = Math.max(0, previous - capacity + 1); i < oldest; i++) this.timeline.delete(i);
    for (let f = Math.max(0, oldest - start); f < count; f++) {
      const slot = this.timeline.get(start + f) ?? createEmptyAudioFaceFrame();
      slot.source = source;
      slot.calibration = calibration;
      for (let i = 0; i < ARKIT_COUNT; i++) {
        const value = data[f * ARKIT_COUNT + i]!;
        slot.weights[i] = quantized ? value / 255 : clamp01(value);
      }
      describePrediction(slot);
      this.timeline.set(start + f, slot);
    }
  }

  /** PCM16 LE mono. Powers a playback-aligned offline DSP fallback when no analyser was supplied. */
  pushPcm24k(turnId: string, pcm16: Uint8Array): void {
    if (this.turnId !== turnId || !pcm16.length) return;
    if (!this.config.sampleDsp) (this.fallback ??= new PcmFaceFallback()).push(pcm16);
  }

  finishTurn(turnId: string): void {
    if (turnId === this.turnId) this.fallback?.finish();
  }

  /**
   * Tier 1 input in priority order: explicit DSP, sampleDsp, then playback-aligned PCM.
   * Without any audio input a missing prediction returns null for external mixers.
   */
  sampleAt(playedSamples24k: number, dsp: Readonly<AudioFaceFrame>): Readonly<AudioFaceFrame>;
  sampleAt(playedSamples24k: number): Readonly<AudioFaceFrame> | null;
  sampleAt(turnId: string, playedSamples24k: number, energyHint: number): Readonly<AudioFaceFrame> | null;
  sampleAt(
    turnOrCursor: string | number, fallbackOrCursor?: Readonly<AudioFaceFrame> | number, energyHint?: number,
  ): Readonly<AudioFaceFrame> | null {
    const byId = typeof turnOrCursor === 'string';
    if (byId && turnOrCursor !== this.turnId) return null;
    const cursor = byId ? Number(fallbackOrCursor) : turnOrCursor;
    const dsp = byId ? undefined : typeof fallbackOrCursor === 'object' ? fallbackOrCursor :
      this.config.sampleDsp?.(cursor) ?? this.fallback?.sample(cursor);
    const hint = dsp ? dsp.energy : energyHint;
    const prediction = this.predict(cursor, hint);
    const hasWords = this.visemes.cues.length > 0;
    const viseme = hasWords ? this.visemes.sampleAt(cursor / PCM_RATE) : null;
    // Keep measuring the gaps of an aligned turn. A stale predicted vowel
    // must not reopen the jaw in a measured pause between two words.
    const alignment = viseme?.speaking || (prediction && (byId || dsp)) ? viseme : null;
    if (byId) {
      // External mixers can query any offset without seeking the live
      // playback clock or advancing its contact detector.
      if (alignment) {
        return fuseVisemeWithSpeech(alignment, prediction, this.fused, this.config.speechProfile, energyHint ?? 0);
      }
      return prediction && this.config.speechProfile
        ? calibrateSpeechFrame(this.boundary, prediction, this.config.speechProfile) : prediction;
    }

    const rewind = cursor < this.lastCursor;
    const firstTick = this.lastCursor < 0;
    const dt = firstTick || rewind ? 0 : (cursor - this.lastCursor) / PCM_RATE;
    const raw = !!prediction && isRawLam(prediction);
    const passthrough = !dsp && !viseme && !this.config.speechProfile;
    if (rewind || !raw || passthrough) this.bilabials.sample(null, 0);
    if (rewind) {
      this.neuralPhase = 0;
      this.hasLastNeural = false;
      this.visemePhase = hasWords ? 1 : 0;
      this.hadWords = hasWords;
      this.hasLastViseme = false;
    }

    // Keep the legacy raw track available to consumers that do their own
    // calibration. A crossfade or fusion always operates at rig scale.
    if (passthrough) {
      this.lastCursor = -1;
      return prediction;
    }

    let calibratedPrediction: Readonly<AudioFaceFrame> | null = prediction;
    if (prediction && raw) {
      let contact: number;
      if (firstTick || rewind || dt > 0) {
        contact = this.bilabials.sample(prediction, dt > 0 ? dt : 1 / this.fps);
      } else {
        contact = this.calibrated.bilabialContact ?? 0;
      }
      const cal = calibrateSpeechFrame(this.calibrated, prediction, this.config.speechProfile);
      if (contact > 0) {
        applyBilabialClosure(cal.weights, contact);
        constrainMouth(cal.weights, true, this.config.speechProfile);
      }
      cal.bilabialContact = contact;
      calibratedPrediction = cal;
    }

    // Bidirectional Neural <-> DSP crossfade over NEURAL_CROSSFADE_MS.
    const neuralFadeSec = NEURAL_CROSSFADE_MS / 1000;
    let audio: Readonly<AudioFaceFrame> | null = calibratedPrediction ?? dsp ?? null;
    if (dsp) {
      if (calibratedPrediction) {
        if (calibratedPrediction.source === 'dsp') {
          this.neuralPhase = 1;
        } else if (firstTick || rewind) {
          this.neuralPhase = 0;
        } else if (dt > 0) {
          this.neuralPhase = Math.min(1, this.neuralPhase + dt / neuralFadeSec);
        }
        copyAudioFaceFrame(this.lastNeural, calibratedPrediction);
        this.hasLastNeural = true;
        if (this.neuralPhase <= 0) {
          audio = dsp;
        } else if (this.neuralPhase >= 1) {
          audio = calibratedPrediction;
        } else {
          audio = crossfadeFrames(dsp, calibratedPrediction, this.neuralPhase, this.blend, this.config.speechProfile);
        }
      } else {
        // Underrun: smoothly fade back from last valid neural prediction to live DSP!
        if (firstTick || rewind || !this.hasLastNeural) {
          this.neuralPhase = 0;
          this.hasLastNeural = false;
          audio = dsp;
        } else {
          if (dt > 0) this.neuralPhase = Math.max(0, this.neuralPhase - dt / neuralFadeSec);
          if (this.neuralPhase <= 0) {
            this.hasLastNeural = false;
            audio = dsp;
          } else {
            audio = crossfadeFrames(dsp, this.lastNeural, this.neuralPhase, this.blend, this.config.speechProfile);
          }
        }
      }
    } else if (calibratedPrediction) {
      copyAudioFaceFrame(this.lastNeural, calibratedPrediction);
      this.hasLastNeural = true;
      this.neuralPhase = 1;
    }

    // Bidirectional Audio <-> Viseme crossfade over VISEME_CROSSFADE_MS.
    const visemeFadeSec = VISEME_CROSSFADE_MS / 1000;
    if (firstTick) {
      this.hadWords = hasWords;
      this.visemePhase = hasWords ? 1 : 0;
    } else if (hasWords) {
      if (!this.hadWords) {
        // Words arrived late during active playback: ramp smoothly 0 -> 1.
        this.hadWords = true;
        this.visemePhase = 0;
      }
      if (dt > 0 && this.visemePhase < 1) {
        this.visemePhase = Math.min(1, this.visemePhase + dt / visemeFadeSec);
      }
    } else if (this.visemePhase > 0 && dt > 0) {
      this.visemePhase = Math.max(0, this.visemePhase - dt / visemeFadeSec);
      if (this.visemePhase <= 0) this.hasLastViseme = false;
    }

    this.lastCursor = cursor;

    if (!alignment) {
      if (audio && this.hasLastViseme && this.visemePhase > 0 && this.visemePhase < 1) {
        return crossfadeFrames(audio, this.lastViseme, this.visemePhase, this.visemeBlend, this.config.speechProfile);
      }
      return audio;
    }

    // A measured pause wins even if a neural track still has a vowel.
    const measured = dsp?.source === 'none' ? 0 : dsp?.energy;
    const fused = fuseVisemeWithSpeech(alignment, audio, this.fused, this.config.speechProfile, measured);
    copyAudioFaceFrame(this.lastViseme, fused);
    this.hasLastViseme = true;
    if (audio && this.visemePhase < 1) {
      if (this.visemePhase <= 0) return audio;
      return crossfadeFrames(audio, fused, this.visemePhase, this.visemeBlend, this.config.speechProfile);
    }
    return fused;
  }

  private endpoint(out: AudioFaceFrame, packet: AudioFaceFrame, energyHint?: number): AudioFaceFrame {
    copyAudioFaceFrame(out, packet);
    if (energyHint !== undefined) out.energy = clamp01(energyHint);
    return calibrateSpeechFrame(out, out, this.config.speechProfile);
  }

  private predict(cursor: number, energyHint?: number): AudioFaceFrame | null {
    if (!this.isReady || !Number.isFinite(cursor) || cursor < 0) return null;
    const position = cursor * this.fps / PCM_RATE;
    const index = Math.floor(position);
    const a = this.timeline.get(index);
    if (!a) return null;
    const b = this.timeline.get(index + 1) ?? a;
    const t = position - index;
    const out = this.prediction;
    out.source = a.source;
    out.calibration = a.calibration;
    out.timed = true;
    out.neuralBlend = Number(a.source === 'neural');
    out.bilabialContact = undefined;
    if (t > 0 && !sameScale(a, b)) {
      // A cached prefix and a live provider can have different scales.
      // Convert the two endpoints separately and use flat boundary tangents.
      const from = this.endpoint(this.blend, a, energyHint);
      const to = this.endpoint(this.boundary, b, energyHint);
      const u = smooth(t);
      out.calibration = 'full-scale';
      out.neuralBlend = lerp(Number(a.source === 'neural'), Number(b.source === 'neural'), u);
      for (let i = 0; i < ARKIT_COUNT; i++) out.weights[i] = lerp(from.weights[i]!, to.weights[i]!, u);
      constrainMouth(out.weights, true, this.config.speechProfile);
    } else {
      const prev = this.timeline.get(index - 1), next = this.timeline.get(index + 2);
      const left = prev && sameScale(a, prev) ? prev.weights : a.weights;
      const right = next && sameScale(b, next) ? next.weights : b.weights;
      interpolateWeights(out.weights, left, a.weights, b.weights, right, t);
    }
    describePrediction(out, energyHint);
    return out;
  }

  private resetTimeline(): void {
    this.timeline.clear();
    this.bilabials.sample(null, 0);
    this.maxFrameIndex = this.lastCursor = -1;
    this.neuralPhase = 0;
    this.hasLastNeural = false;
    this.fps = 30;
  }

  clearTurn(): void {
    this.turnId = null;
    this.fallback = undefined;
    this.visemes.clearTurn();
    this.visemePhase = 0;
    this.hadWords = false;
    this.hasLastViseme = false;
    this.resetTimeline();
    this.closed = true;
    if (this.streaming) {
      this.streaming = false;
      this.emit();
    }
  }

  inspect() {
    return {
      status: this.state, progress: this.progress, cachedFrames: this.timeline.size,
      maxFrameIndex: this.maxFrameIndex, lookaheadMs: this.lookaheadMs,
      fps: this.fps, turnId: this.turnId, streaming: this.streaming,
    };
  }

  dispose(): void {
    this.clearTurn();
    this.listeners.clear();
  }
}
