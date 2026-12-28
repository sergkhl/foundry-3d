import { ARKIT_COUNT, ARKIT_INDEX as I, clamp01, SPEECH_MOUTH_CHANNELS } from './arkitNames.js';
import { createEmptyAudioFaceFrame, type AudioFaceFrame } from './audioFaceDsp.js';
import { PcmFaceFallback } from './pcmFaceFallback.js';

const PCM_RATE = 24_000;
const TARGET_RATE = 16_000;
const MOUTH_INDICES = SPEECH_MOUTH_CHANNELS.map(name => I[name]);
export const NEURAL_CROSSFADE_MS = 250;

export type NeuralFaceStatus = 'idle' | 'ready';

export interface NeuralFaceConfig {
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

/** Ramp towards a live prediction. An underrun always returns the current DSP frame immediately. */
export function blendAudioFaceFrames(
  dsp: Readonly<AudioFaceFrame>,
  neural: Readonly<AudioFaceFrame> | null,
  elapsedSec: number,
  out = createEmptyAudioFaceFrame(),
): Readonly<AudioFaceFrame> {
  if (!neural || elapsedSec <= 0) return dsp;
  const a = clamp01(elapsedSec * 1000 / NEURAL_CROSSFADE_MS);
  if (a === 1) return neural;
  for (let i = 0; i < ARKIT_COUNT; i++) {
    out.weights[i] = dsp.weights[i]! * (1 - a) + neural.weights[i]! * a;
  }
  out.speaking = dsp.speaking || neural.speaking;
  out.source = 'neural';
  out.energy = dsp.energy * (1 - a) + neural.energy * a;
  out.prosody = dsp.prosody * (1 - a) + neural.prosody * a;
  return out;
}

function validFps(fps: number): boolean {
  return Number.isFinite(fps) && fps > 0 && fps <= PCM_RATE;
}

/**
 * Lightweight server-streamed ARKit-52 frame timeline with AudioFaceDsp / PCM fallback.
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
  private readonly timeline = new Map<number, Float32Array>();
  private maxFrameIndex = -1;
  private readonly prediction = createEmptyAudioFaceFrame();
  private readonly blend = createEmptyAudioFaceFrame();
  private blendStart = -1;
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
  }

  /** 52 unsigned bytes per frame, exactly 1560 payload bytes/s at 30 Hz. */
  injectFrames(turnId: string, startFrame: number, quantizedUint8Frames: Uint8Array, fps?: number): void {
    if (!(quantizedUint8Frames instanceof Uint8Array)) throw new TypeError('Expected Uint8Array');
    this.inject(turnId, startFrame, quantizedUint8Frames, fps);
  }

  /** Default ComputeFabric framing is a little-endian uint32 index followed by one raw frame. */
  injectFramedPacket(turnId: string, packet: Uint8Array, fps?: number): void {
    if (!(packet instanceof Uint8Array) || packet.length !== 4 + ARKIT_COUNT) {
      throw new RangeError('Expected a 56-byte indexed ARKit packet');
    }
    const startFrame = new DataView(packet.buffer, packet.byteOffset, 4).getUint32(0, true);
    this.injectFrames(turnId, startFrame, packet.subarray(4), fps);
  }

  injectFloatFrames(turnId: string, startFrame: number, floatFrames: Float32Array, fps?: number): void {
    if (!(floatFrames instanceof Float32Array)) throw new TypeError('Expected Float32Array');
    this.inject(turnId, startFrame, floatFrames, fps);
  }

  private inject(turnId: string, start: number, data: Uint8Array | Float32Array, fps?: number): void {
    // First packet can open a fresh client. An active or closed turn can only
    // be replaced by an explicit beginTurn so delayed WS messages stay stale.
    if (this.closed || (this.turnId !== null && turnId !== this.turnId)) return;
    const rate = fps ?? (this.streaming ? this.fps : 30);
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
    this.storeFrames(start, data, rate);
    if (first) this.emit();
  }

  private storeFrames(start: number, data: Uint8Array | Float32Array, fps: number): void {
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
      const slot = this.timeline.get(start + f) ?? new Float32Array(ARKIT_COUNT);
      for (let i = 0; i < ARKIT_COUNT; i++) {
        const value = data[f * ARKIT_COUNT + i]!;
        slot[i] = quantized ? value / 255 : clamp01(value);
      }
      this.timeline.set(start + f, slot);
    }
  }

  /** PCM16 LE mono. Powers a playback-aligned offline DSP fallback when no analyser was supplied. */
  pushPcm24k(turnId: string, pcm16: Uint8Array): void {
    if (this.turnId !== turnId || !pcm16.length) return;
    if (!this.config.sampleDsp) (this.fallback ??= new PcmFaceFallback()).push(pcm16);
  }

  finishTurn(_turnId: string): void {
    // Server-streamed turns finish naturally as streamed frames complete playback.
  }

  /**
   * Tier 1 input in priority order: explicit DSP, sampleDsp, then the PCM envelope.
   * Without any audio input a missing prediction returns null for external mixers.
   */
  sampleAt(playedSamples24k: number, dsp: Readonly<AudioFaceFrame>): Readonly<AudioFaceFrame>;
  sampleAt(playedSamples24k: number): Readonly<AudioFaceFrame> | null;
  sampleAt(turnId: string, playedSamples24k: number, energyHint: number): Readonly<AudioFaceFrame> | null;
  sampleAt(
    turnOrCursor: string | number, fallbackOrCursor?: Readonly<AudioFaceFrame> | number, energyHint = 0,
  ): Readonly<AudioFaceFrame> | null {
    if (typeof turnOrCursor === 'string') {
      return turnOrCursor === this.turnId ? this.predict(Number(fallbackOrCursor), energyHint) : null;
    }
    const cursor = turnOrCursor;
    const dsp = typeof fallbackOrCursor === 'object' ? fallbackOrCursor :
      this.config.sampleDsp?.(cursor) ?? this.fallback?.sample(cursor);
    const neural = this.predict(cursor, dsp?.energy ?? 0);
    if (!dsp) return neural;
    if (!neural || cursor < this.lastCursor) this.blendStart = -1;
    if (neural && this.blendStart < 0) this.blendStart = cursor;
    this.lastCursor = cursor;
    return blendAudioFaceFrames(dsp, neural, (cursor - this.blendStart) / PCM_RATE, this.blend);
  }

  private predict(cursor: number, energyHint: number): Readonly<AudioFaceFrame> | null {
    if (!this.isReady || !Number.isFinite(cursor) || cursor < 0) return null;
    const position = cursor * this.fps / PCM_RATE;
    const index = Math.floor(position);
    const a = this.timeline.get(index);
    if (!a) return null;
    const b = this.timeline.get(index + 1) ?? a;
    const t = position - index;
    const out = this.prediction;
    for (let i = 0; i < ARKIT_COUNT; i++) out.weights[i] = a[i]! + (b[i]! - a[i]!) * t;
    let mouth = 0;
    for (const i of MOUTH_INDICES) mouth = Math.max(mouth, out.weights[i]!);
    const energy = clamp01(energyHint);
    out.source = 'neural';
    out.speaking = mouth > 0.04 || energy > 0.03;
    out.energy = Math.max(mouth, energy);
    out.prosody = clamp01((out.weights[I.browInnerUp]! + out.weights[I.jawOpen]!) * 0.65);
    return out;
  }

  private resetTimeline(): void {
    this.timeline.clear();
    this.maxFrameIndex = this.lastCursor = this.blendStart = -1;
    this.fps = 30;
  }

  clearTurn(): void {
    this.turnId = null;
    this.fallback = undefined;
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
