import { describe, expect, it, vi } from 'vitest';
import {
  ARKIT_COUNT, ARKIT_INDEX as I, AudioFaceDsp, NeuralFaceClient, blendAudioFaceFrames, copyAudioFaceFrame,
  createEmptyAudioFaceFrame, mapSpectralBandsToArkit, resamplePcm16To16kFloat, type SpectralBands,
} from '../index.ts';

const open: SpectralBands = { f0: 0.4, lowF1: 0.15, highF1: 0.85, midF2: 0.25, highF2: 0.08, sibilant: 0.04, rms: 0.55 };

describe('AudioFaceDsp', () => {
  it('suppresses noise and handles non-finite microphone levels', () => {
    const out = new Float32Array(52).fill(1);
    const silence = mapSpectralBandsToArkit({ ...open, rms: 0.005 }, 0.4, out);
    expect(silence).toEqual({ speaking: false, energy: 0, prosody: 0 });
    expect(out.every(w => w === 0)).toBe(true);
    mapSpectralBandsToArkit({ ...open, sibilant: NaN, lowF1: -1 }, Infinity, out);
    expect(out.every(w => w >= 0 && w <= 1)).toBe(true);
    expect(() => mapSpectralBandsToArkit(open, 1, out.subarray(0, 51))).toThrow(RangeError);
  });

  it('separates open, rounded and spread vowels, friction and pre-burst bilabial holds', () => {
    function sample(bands: Partial<SpectralBands>, onset = 0) {
      const out = new Float32Array(52);
      mapSpectralBandsToArkit({ ...open, ...bands }, onset, out);
      return out;
    }
    const a = sample({});
    const u = sample({ lowF1: 0.85, highF1: 0.08, midF2: 0.1 });
    const i = sample({ highF1: 0.08, midF2: 0.35, highF2: 0.85 });
    const s = sample({ lowF1: 0.05, highF1: 0.08, sibilant: 0.9 });
    const p = sample({}, -0.6);
    const burst = sample({}, 0.6);
    const f = sample({ f0: 0.12, lowF1: 0.16, highF1: 0.10, midF2: 0.3, highF2: 0.3, sibilant: 0.33 });
    expect(a[I.jawOpen]).toBeGreaterThan(u[I.jawOpen]!);
    expect(u[I.mouthPucker]).toBeGreaterThan(i[I.mouthPucker]!);
    expect(i[I.mouthStretchLeft]).toBeGreaterThan(u[I.mouthStretchLeft]!);
    expect(s[I.mouthRollLower]).toBe(0);
    expect(s[I.mouthStretchLeft]).toBeGreaterThan(0.25);
    expect(f[I.mouthRollLower]).toBeGreaterThan(0.35);
    expect(burst[I.mouthPressLeft]).toBe(0);
    expect(p[I.mouthPressLeft]).toBeGreaterThan(a[I.mouthPressLeft]!);
    expect(p[I.jawOpen]).toBeLessThan(a[I.jawOpen]!);
    expect(burst[I.browInnerUp]).toBeGreaterThan(a[I.browInnerUp]!);
  });

  it('configures WebAudio and releases on mute without reading the mic', () => {
    const analyser = {
      getByteFrequencyData: vi.fn((data: Uint8Array) => data.fill(255, 27, 49)),
      getFloatTimeDomainData: vi.fn((data: Float32Array) => data.fill(0.15)),
    } as unknown as AnalyserNode;
    const dsp = new AudioFaceDsp();
    dsp.configureAnalyser(analyser);
    expect(analyser.fftSize).toBe(1024);
    expect(analyser.smoothingTimeConstant).toBe(0.42);
    let result = dsp.sampleAnalyser(analyser, 24000, 1 / 60);
    const first = copyAudioFaceFrame(createEmptyAudioFaceFrame(), result);
    expect(first.speaking).toBe(true);
    for (let i = 0; i < 10; i++) result = dsp.sampleAnalyser(analyser, 24000, 1 / 60);
    expect(result.weights[I.jawOpen]).toBeGreaterThan(first.weights[I.jawOpen]!);
    const beforeMute = result.energy;
    for (let i = 0; i < 40; i++) result = dsp.sampleAnalyser(analyser, 24000, 1 / 30, true);
    expect(analyser.getByteFrequencyData).toHaveBeenCalledTimes(11);
    expect(result).toEqual(createEmptyAudioFaceFrame());
    expect(first.energy).toBeLessThan(beforeMute);
    expect(first.energy).toBeGreaterThan(0);
    expect(() => new AudioFaceDsp(1000)).toThrow(RangeError);
  });

  it('supports offline RMS, time pause, invalid sample rates and immediate reset', () => {
    const dsp = new AudioFaceDsp();
    const f = dsp.sampleRmsFallback(0.4, 2, 1 / 30);
    expect(f.source).toBe('dsp');
    const old = f.energy;
    expect(dsp.sampleRmsFallback(0, 2, 0).energy).toBe(old);
    expect(dsp.sampleAnalyser(null, NaN, 1 / 60).energy).toBeLessThan(old);
    dsp.reset();
    expect(f).toEqual(createEmptyAudioFaceFrame());
  });
});

function openJaws(count: number) {
  const weights = new Uint8Array(ARKIT_COUNT * count);
  for (let i = 0; i < count; i++) weights[i * ARKIT_COUNT + I.jawOpen] = 255;
  return weights;
}

describe('NeuralFaceClient stream', () => {
  it('accepts a 1560-byte second and interpolates the unsigned data without retaining the transport view', () => {
    const client = new NeuralFaceClient();
    const observer = vi.fn();
    const unsub = client.subscribe(observer);
    expect(client.state).toBe('idle');
    expect(client.sampleAt(0)).toBeNull();
    const bytes = new Uint8Array(1562).subarray(1, 1561);
    for (let i = 0; i < 52; i++) bytes[i] = i * 5;
    bytes[ARKIT_COUNT + I.jawOpen] = 255;
    client.injectFrames('t1', 0, bytes);
    bytes.fill(0);
    expect(client.isReady).toBe(true);
    expect(client.recommendedPrebufferSamples).toBe(6720);
    expect(observer).toHaveBeenCalledTimes(1);
    expect(client.inspect().cachedFrames).toBe(30);
    expect(client.sampleAt(0)!.weights).toEqual(Float32Array.from({ length: 52 }, (_, i) => i * 5 / 255));
    expect(client.sampleAt(400)!.weights[I.jawOpen]).toBeCloseTo((I.jawOpen * 5 / 255 + 1) / 2, 6);
    expect(client.sampleAt(800)!.weights[I.jawOpen]).toBe(1);
    expect(client.sampleAt(24000)).toBeNull();
    expect(client.sampleAt('other', 0, 0)).toBeNull();
    client.clearTurn();
    expect(observer).toHaveBeenCalledTimes(2);
    unsub();
    client.injectFrames('t1', 0, bytes);
    expect(client.sampleAt(0)).toBeNull();
  });

  it('decodes the default indexed ComputeFabric message, including unaligned subarrays', () => {
    const client = new NeuralFaceClient();
    const packet = new Uint8Array(58).subarray(1, 57);
    new DataView(packet.buffer, packet.byteOffset).setUint32(0, 0x01020304, true);
    packet[4 + I.jawOpen] = 128;
    client.injectFramedPacket('ws', packet);
    packet.fill(0);
    expect(client.inspect().maxFrameIndex).toBe(0x01020304);
    expect(client.sampleAt(0x01020304 * 800)!.weights[I.jawOpen]).toBeCloseTo(128 / 255);
    expect(() => client.injectFramedPacket('ws', packet.slice(1))).toThrow(/56-byte/);
  });

  it('uses the PCM playback cursor during offline playback, handoff, underrun and rewind', () => {
    const client = new NeuralFaceClient();
    client.beginTurn('pcm');
    const audio = new Int16Array(24000);
    for (let i = 2400; i < audio.length; i++) {
      audio[i] = Math.round(14000 * Math.sin(2 * Math.PI * 820 * i / 24000));
    }
    const bytes = new Uint8Array(audio.buffer);
    for (let i = 0; i < bytes.length; i += 173) client.pushPcm24k('pcm', bytes.subarray(i, i + 173));
    expect(client.sampleAt(0)!.source).toBe('none');
    const offline = client.sampleAt(2400)!;
    expect(offline.source).toBe('dsp');
    expect(offline.weights[I.jawOpen]).toBeGreaterThan(0.15);
    client.injectFrames('pcm', 3, openJaws(10), { calibration: 'full-scale' });
    expect(client.sampleAt(2400)).toBe(offline);
    expect(client.sampleAt(6000)!.weights[I.jawOpen]).toBe(1);
    // Underrun smoothly fades back toward DSP over 150 ms instead of snapping, and settles on DSP past 150 ms.
    const underrunStart = client.sampleAt(10400)!;
    expect(underrunStart.source).toBe('dsp');
    expect(client.sampleAt(0)!.source).toBe('none');
    client.beginTurn('next');
    expect(client.sampleAt(0)).toBeNull();
  });

  it('expires sparse old entries even below capacity and discards stale backfill', () => {
    const client = new NeuralFaceClient();
    client.injectFrames('gap', 0, new Uint8Array(52));
    client.injectFrames('gap', 3600, new Uint8Array(52));
    client.injectFrames('gap', 0, new Uint8Array(52));
    expect(client.inspect().cachedFrames).toBe(1);
    expect(client.sampleAt(0)).toBeNull();
    expect(client.sampleAt(3600 * 800)?.source).toBe('neural');
  });

  it('fills sparse out-of-order gaps and supports 60 Hz float corrections, clipping and turn isolation', () => {
    const client = new NeuralFaceClient();
    client.beginTurn('now');
    const data = new Float32Array(52);
    data[I.noseSneerLeft] = 20;
    data[I.jawOpen] = NaN;
    data[I.mouthStretchLeft] = -1;
    client.injectFloatFrames('now', 2, data, 60);
    data.fill(0);
    expect(client.sampleAt(400)).toBeNull();
    const f = client.sampleAt(800)!;
    expect(f.speaking).toBe(false);
    expect(f.weights[I.noseSneerLeft]).toBe(1);
    expect(f.weights[I.jawOpen]).toBe(0);
    expect(f.weights[I.mouthStretchLeft]).toBe(0);
    client.injectFrames('now', 1, new Uint8Array(52).fill(255));
    client.injectFloatFrames('stale', 1, data);
    expect(client.sampleAt(600)!.weights[I.jawOpen]).toBeCloseTo(0.5);
    client.injectFloatFrames('now', 1, data);
    expect(client.sampleAt(600)!.weights[I.jawOpen]).toBe(0);
    client.beginTurn('next');
    expect(client.sampleAt(400)).toBeNull();
    expect(client.inspect().cachedFrames).toBe(0);
  });

  it('rejects truncated or inconsistent packets atomically', () => {
    const c = new NeuralFaceClient();
    expect(() => c.injectFrames('x', 0, new Uint8Array(51))).toThrow(RangeError);
    expect(() => c.injectFloatFrames('x', 1.5, new Float32Array(52))).toThrow(RangeError);
    expect(() => c.injectFrames('x', -1, new Uint8Array(52))).toThrow(RangeError);
    expect(() => c.injectFrames('x', 0, new Uint8Array(52), NaN)).toThrow(RangeError);
    expect(c.state).toBe('idle');
    c.injectFrames('x', 0, new Uint8Array(52));
    expect(() => c.injectFrames('x', 1, new Uint8Array(52), 60)).toThrow(RangeError);
    expect(c.inspect().cachedFrames).toBe(1);
  });

  it('crossfades bidirectionally over 150 ms (3600 samples) on neural arrival and underrun, and resets on rewind', () => {
    const dsp = new AudioFaceDsp();
    const fallback = dsp.sampleRmsFallback(0.24, 0.2, 1 / 30);
    const client = new NeuralFaceClient({ sampleDsp: () => fallback });
    const start = fallback.weights[I.jawOpen]!;
    expect(client.sampleAt(0)).toBe(fallback);
    const neuralJaw = 0.42;
    const frames = new Float32Array(ARKIT_COUNT * 10);
    for (let i = 0; i < 10; i++) frames[i * ARKIT_COUNT + I.jawOpen] = neuralJaw;
    client.injectFloatFrames('t', 0, frames, { calibration: 'full-scale' });
    // Arrival fade-in over 150 ms (3600 samples): 0 -> 0.5 -> 1.0.
    expect(client.sampleAt(800)).toBe(fallback);
    expect(client.sampleAt(2600)!.weights[I.jawOpen]).toBeCloseTo((start + neuralJaw) / 2, 4);
    expect(client.sampleAt(2600)!.weights[I.jawOpen]).toBeCloseTo((start + neuralJaw) / 2, 4);
    expect(client.sampleAt(4400)!.weights[I.jawOpen]).toBeCloseTo(neuralJaw, 5);
    // Advance to end of neural buffer (frame 9 = cursor 7200), then step into underrun at 8000 (+33 ms).
    expect(client.sampleAt(7200)!.weights[I.jawOpen]).toBeCloseTo(neuralJaw, 5);
    dsp.sampleRmsFallback(0.35, 1.1, 1 / 30);
    const midUnderrun = client.sampleAt(9000)!; // 75 ms into underrun (halfway back to DSP)
    expect(midUnderrun.weights[I.jawOpen]).toBeGreaterThan(fallback.weights[I.jawOpen]!);
    expect(midUnderrun.weights[I.jawOpen]).toBeLessThan(neuralJaw);
    // Past full 150 ms underrun fade-out -> back on live DSP.
    expect(client.sampleAt(11000)).toBe(fallback);
    // Rewind resets crossfade cleanly without ghosting.
    expect(client.sampleAt(4000, fallback)).toBe(fallback);
    expect(blendAudioFaceFrames(fallback, null, 100)).toBe(fallback);
  });

  it('bounds long sessions and never freezes the last frame at a missing sample', () => {
    const client = new NeuralFaceClient();
    client.injectFrames('long', 0, new Uint8Array(52 * 4000));
    expect(client.inspect().cachedFrames).toBe(3600);
    expect(client.sampleAt(0)).toBeNull();
    expect(client.sampleAt(3999 * 800 + 799)?.source).toBe('neural');
    expect(client.sampleAt(4000 * 800)).toBeNull();
  });
  it('resamples sliced signed little-endian PCM16 samples and linearly interpolates', () => {
    const bytes = new Uint8Array(14).subarray(1, 13);
    const view = new DataView(bytes.buffer, bytes.byteOffset);
    [-32768, 0, 16384, 8192, 4096, 12288].forEach((v, i) => view.setInt16(i * 2, v, true));
    expect([...resamplePcm16To16kFloat(bytes)]).toEqual([-1, 0.25, 0.25, 0.25]);
    expect(resamplePcm16To16kFloat(new Uint8Array())).toHaveLength(0);
    expect(() => resamplePcm16To16kFloat(bytes, 0)).toThrow(RangeError);
  });
});
