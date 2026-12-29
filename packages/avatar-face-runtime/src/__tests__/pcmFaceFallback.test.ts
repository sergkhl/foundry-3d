import { describe, expect, it } from 'vitest';
import {
  ARKIT_COUNT, ARKIT_INDEX as I, AudioFaceDsp, DeterministicPcmA2F, NeuralFaceClient, PcmFaceFallback, TutorFaceDriver,
  copyAudioFaceFrame, createEmptyAudioFaceFrame, effectiveMouthAperture, type SpectralBands,
} from '../index.js';

function tone(hz: number, rate = 24000, samples = rate, amplitude = 0.3) {
  return Int16Array.from({ length: samples }, (_, i) => 32767 * amplitude * Math.sin(2 * Math.PI * hz * i / rate));
}

function speechBlock(rms: number, ...partials: [number, number][]) {
  const wave = Float64Array.from({ length: 800 }, (_, n) => partials.reduce((sum, [hz, amplitude]) =>
    sum + amplitude * Math.sin(2 * Math.PI * n * hz / 24000), 0));
  const gain = rms / Math.sqrt(wave.reduce((sum, x) => sum + x * x, 0) / wave.length);
  return Int16Array.from(wave, x => Math.round(32768 * gain * x));
}

function join(parts: Uint8Array[]) {
  const out = new Uint8Array(parts.reduce((n, chunk) => n + chunk.length, 0));
  let i = 0;
  for (const chunk of parts) {
    out.set(chunk, i);
    i += chunk.length;
  }
  return out;
}

describe('linear spectral analysis', () => {
  it('articulates distinct natural conversational vowels and smooth stop closure on speech PCM16', () => {
    // -16 dBFS conversational speech (~0.158 RMS -> loudness ~0.85, natural 10-12 mm open vowel).
    const rms = 10 ** (-16 / 20);
    const analyzer = new DeterministicPcmA2F(24000);
    const sustain = (pcm: Int16Array) => {
      const frame = createEmptyAudioFaceFrame();
      for (let i = 0; i < 12; i++) analyzer.inferFrame(pcm, frame);
      expect(frame.energy).toBeCloseTo(Math.log(rms / 0.007) / Math.log(0.19 / 0.007), 2);
      return frame.weights;
    };
    const open = speechBlock(rms, [170, 0.3], [800, 1], [1250, 0.42]);
    const aa = sustain(open);
    // Effective aperture of open vowel /a/ sits naturally in ~0.38-0.48 (10-12.5 mm).
    const effA = effectiveMouthAperture(aa, 'realistic-female-v1/lam-int8');
    expect(effA).toBeGreaterThan(0.36);
    expect(effA).toBeLessThan(0.50);

    // Energy dip triggers smooth closure (no 0 ms binary snap), then reopens smoothly on burst.
    const stop1 = analyzer.inferFrame(new Int16Array(800));
    expect(stop1.weights[I.mouthClose]).toBeGreaterThan(0.35);
    expect(stop1.weights[I.mouthClose]).toBeLessThan(0.75); // smooth 20 Hz attack, not 0 ms 0.88 snap
    expect(stop1.weights[I.jawOpen]).toBeLessThan(aa[I.jawOpen]! * 0.7);
    const reopen = analyzer.inferFrame(open);
    expect(reopen.weights[I.jawOpen]).toBeGreaterThan(stop1.weights[I.jawOpen]!);

    const iy = sustain(speechBlock(rms, [144, 0.3], [325, 0.76], [2700, 1]));
    const uw = sustain(speechBlock(rms, [135, 0.3], [310, 1], [850, 0.38]));
    const ow = sustain(speechBlock(rms, [140, 0.3], [500, 1], [900, 0.6]));
    expect(aa[I.jawOpen]).toBeGreaterThan(0.30);
    expect(aa[I.jawOpen]).toBeLessThanOrEqual(0.46);
    expect(aa[I.jawOpen]).toBeGreaterThan(ow[I.jawOpen]! + 0.12);
    expect(iy[I.mouthStretchLeft]).toBeGreaterThan(0.28);
    expect(iy[I.mouthPucker]! + iy[I.mouthFunnel]!).toBeLessThan(0.01);
    expect(uw[I.mouthPucker]).toBeGreaterThan(0.34);
    expect(uw[I.mouthPucker]).toBeGreaterThan(uw[I.mouthFunnel]!);
    expect(ow[I.jawOpen]).toBeGreaterThan(uw[I.jawOpen]! + 0.08);
    expect(ow[I.mouthFunnel]).toBeGreaterThan(0.24);
    expect(ow[I.mouthFunnel]).toBeLessThanOrEqual(0.40);
    expect(ow[I.mouthFunnel]).toBeGreaterThan(ow[I.mouthPucker]!);
    for (const w of [uw, ow]) {
      expect(Math.max(w[I.mouthFunnel]!, w[I.mouthPucker]!)).toBeLessThanOrEqual(0.50);
      expect(w[I.mouthStretchLeft]).toBeLessThan(0.01);
    }
  });

  it.each([
    [0.0069, 0],
    [0.02, Math.log(0.02 / 0.007) / Math.log(0.19 / 0.007)],
    [0.05, Math.log(0.05 / 0.007) / Math.log(0.19 / 0.007)],
    [0.12, Math.log(0.12 / 0.007) / Math.log(0.19 / 0.007)],
    [0.19, 1],
  ])(
    'uses the same canonical noise floor (0.007) and effort at %f RMS for live, PCM, partial and RMS-only inputs', (rms, effort) => {
      const dsp = new AudioFaceDsp(), fallback = new AudioFaceDsp();
      const analyzer = new DeterministicPcmA2F();
      const pcm = speechBlock(rms, [900, 1]);
      const analyser = {
        getByteFrequencyData(data: Uint8Array) { data.fill(0); data[38] = 216; },
        getFloatTimeDomainData(data: Float32Array) {
          for (let i = 0; i < data.length; i++) data[i] = Math.SQRT2 * rms * Math.sin(2 * Math.PI * i * 38 / data.length);
        },
      } as unknown as AnalyserNode;
      const offline = createEmptyAudioFaceFrame();
      for (let i = 0; i < 16; i++) {
        analyzer.inferFrame(pcm, offline);
        dsp.sampleAnalyser(analyser, 24000, 1 / 30);
        fallback.sampleRmsFallback(rms, i / 30, 1 / 30);
      }
      const live = dsp.sampleAnalyser(analyser, 24000, 1 / 30);
      analyzer.push(pcm.subarray(0, 400));
      const partial = analyzer.previewPending(createEmptyAudioFaceFrame())!;
      for (const f of [offline, live, partial, fallback.sampleRmsFallback(rms, 1, 1 / 30)]) {
        expect(f.energy).toBeCloseTo(effort, 2);
        expect(f.speaking).toBe(rms >= 0.011);
        if (!effort) {
          expect(f.source).toBe('none');
          expect(f.weights.every(x => x === 0)).toBe(true);
        }
      }
      expect(live.weights[I.jawOpen]).toBeCloseTo(offline.weights[I.jawOpen]!, 2);
      expect(partial.weights[I.jawOpen]).toBeCloseTo(offline.weights[I.jawOpen]!, 2);
    },
  );

  it('separates five vowels, nasal /m/, and two fricatives using multitone spectra with competing formants', () => {
    const sample = (...partials: [number, number][]) => {
      const analyzer = new DeterministicPcmA2F();
      const pcm = Int16Array.from({ length: 800 }, (_, n) => partials.reduce((sum, [hz, amplitude]) =>
        sum + 9500 * amplitude * Math.sin(2 * Math.PI * n * hz / 24000), 0));
      const frame = createEmptyAudioFaceFrame();
      for (let i = 0; i < 14; i++) analyzer.inferFrame(pcm, frame);
      return frame.weights;
    };
    const a = sample([170, 0.3], [800, 1], [1250, 0.42]);
    const o = sample([140, 0.3], [500, 1], [900, 0.6]);
    const u = sample([135, 0.3], [310, 1], [850, 0.38]);
    const i = sample([144, 0.3], [325, 0.76], [2700, 1]);
    const e = sample([173, 0.28], [650, 0.88], [2000, 1]);
    const s = sample([2200, 0.12], [6000, 1]);
    const f = sample([130, 0.16], [560, 0.3], [780, 0.25], [1600, 0.45], [3800, 0.7], [5200, 0.6]);
    const m = sample([180, 1.0], [320, 0.14]);
    expect(a[I.jawOpen]).toBeGreaterThan(o[I.jawOpen]! + 0.12);
    expect(o[I.mouthFunnel]).toBeGreaterThan(o[I.mouthPucker]!);
    expect(u[I.mouthPucker]).toBeGreaterThan(u[I.mouthFunnel]!);
    expect(u[I.jawOpen]).toBeLessThan(0.15);
    expect(e[I.jawOpen]).toBeGreaterThan(i[I.jawOpen]! + 0.08);
    expect(e[I.mouthStretchLeft]).toBeGreaterThan(0.22);
    expect(i[I.mouthStretchLeft]).toBeGreaterThan(e[I.mouthStretchLeft]!);
    expect(s[I.mouthRollLower]).toBe(0);
    expect(f[I.mouthRollLower]).toBeGreaterThan(0.5);
    expect(m[I.mouthClose]).toBeGreaterThan(0.5);
    expect(m[I.jawOpen]).toBeLessThan(0.08);
  });

  it('distinguishes dB peaks from the same quiet noise floor, including non-default analyser ranges', () => {
    const dsp = new AudioFaceDsp();
    const sample = (hz: number, minDecibels: number, maxDecibels: number) => {
      const db = (value: number) => Math.round(255 * (value - minDecibels) / (maxDecibels - minDecibels));
      const analyser = {
        minDecibels, maxDecibels,
        getByteFrequencyData(data: Uint8Array) {
          data.fill(db(-72));
          data[Math.round(hz * 1024 / 24000)] = db(-18);
        },
        getFloatTimeDomainData(data: Float32Array) { data.fill(0.24); },
      } as unknown as AnalyserNode;
      dsp.reset();
      for (let k = 0; k < 6; k++) dsp.sampleAnalyser(analyser, 24000, 1 / 15);
      return dsp.sampleAnalyser(analyser, 24000, 1 / 15).weights.slice();
    };
    const open = sample(875, -78, -14);
    const rounded = sample(340, -90, -8);
    const bright = sample(2890, -90, -8);
    const s = sample(6550, -78, -14);
    expect(open[I.jawOpen]).toBeGreaterThan(0.38);
    expect(open[I.jawOpen]).toBeLessThanOrEqual(0.46);
    expect(rounded[I.mouthPucker]).toBeGreaterThan(0.40);
    expect(rounded[I.mouthStretchLeft]).toBeLessThan(0.01);
    expect(bright[I.mouthStretchLeft]).toBeGreaterThan(0.35);
    expect(bright[I.mouthPucker]).toBeLessThan(0.01);
    expect(s[I.jawOpen]).toBeLessThan(0.08);
    expect(s[I.mouthRollLower]).toBe(0);
  });

  it('tracks a brief energy notch smoothly without a 0 ms binary snap, releases on burst, and never presses on rising edges', () => {
    const vowel: SpectralBands = { f0: 0.4, lowF1: 0.16, highF1: 0.7, midF2: 0.15, highF2: 0, sibilant: 0, rms: 0.55 };
    for (const hz of [30, 60, 120]) {
      const dsp = new AudioFaceDsp();
      const sample = (rms: number) => dsp.sampleBands({ ...vowel, rms }, 1 / hz);
      expect(sample(0.55).weights[I.mouthPressLeft]).toBe(0);
      for (let j = 0; j < hz / 4; j++) sample(0.55);
      const dip = sample(0.02);
      const firstContact = dip.bilabialContact!;
      let peakClose = dip.weights[I.mouthClose]!;
      // Smooth 20 Hz envelope: rises smoothly on the notch rather than snapping instantly to 1.0.
      expect(firstContact).toBeGreaterThan(0.10);
      expect(firstContact).toBeLessThan(0.80);
      expect(dip.weights[I.mouthPressLeft]).toBeGreaterThan(0);
      if (hz > 30) {
        const dip2 = sample(0.02);
        expect(dip2.bilabialContact!).toBeGreaterThan(firstContact);
        peakClose = dip2.weights[I.mouthClose]!;
      }
      const burst = sample(0.6);
      expect(burst.weights[I.mouthClose]!).toBeLessThan(peakClose);
      expect(burst.prosody).toBeGreaterThan(0.35);
      for (let j = 0; j < hz; j++) sample(0);
      expect(sample(0).source).toBe('none');
    }
  });

  it('keeps an RMS-only signal time-invariant without inventing vowels', () => {
    const dsp = new AudioFaceDsp();
    const first = dsp.sampleRmsFallback(0.2, 0, 1 / 30).weights.slice();
    dsp.reset();
    const next = dsp.sampleRmsFallback(0.2, 71.056, 1 / 30);
    expect(next.weights).toEqual(first);
    expect(next.calibration).toBe('full-scale');
    expect(next.weights[I.jawOpen]).toBeGreaterThan(0);
    for (const i of [I.mouthFunnel, I.mouthPucker, I.mouthStretchLeft, I.mouthRollLower]) expect(first[i]).toBe(0);
    const decay = dsp.sampleRmsFallback(0, 71.09, 1 / 30);
    expect(decay.bilabialContact).toBeUndefined();
    expect(decay.weights[I.mouthPressLeft]).toBe(0);
  });
});

describe('DeterministicPcmA2F and PcmFaceFallback', () => {
  it('smoothly closes across a brief stop notch in 52-byte transport and reopens smoothly at 30, 60 and 120 Hz', () => {
    const pcm = tone(820, 24000, 800 * 14);
    // 2-frame (~67 ms) bilabial stop silence notch after steady vowel onset (frames 6..8).
    pcm.fill(0, 6 * 800, 8 * 800);
    const bytes = new DeterministicPcmA2F().analyze(pcm);
    // Smooth 20/13 Hz DSP without 0 ms snap: jaw drops sharply while mouthClose rises cleanly.
    expect(bytes[6 * 52 + I.jawOpen]).toBeLessThan(bytes[5 * 52 + I.jawOpen]! * 0.72);
    expect(bytes[6 * 52 + I.mouthClose]).toBeGreaterThan(95);
    expect(bytes[6 * 52 + I.mouthClose]).toBeLessThan(200);
    for (const hz of [30, 60, 120]) {
      const client = new NeuralFaceClient();
      const driver = new TutorFaceDriver({ speechProfile: 'realistic-female-v1/lam-int8' });
      client.injectFrames('t', 0, bytes, { source: 'dsp' });
      let preJaw = 0, dipJaw = 1, dipClose = 0, postJaw = 0;
      for (let cursor = 0; cursor <= 9600; cursor += 24000 / hz) {
        const w = driver.update({ dt: 1 / hz, speech: client.sampleAt(cursor), reducedMotion: true }).weights;
        if (cursor === 4800) preJaw = w.jawOpen;
        if (cursor >= 5200 && cursor <= 7600) {
          dipJaw = Math.min(dipJaw, w.jawOpen);
          dipClose = Math.max(dipClose, w.mouthClose);
        }
        if (cursor === 9600) postJaw = w.jawOpen;
      }
      expect(dipClose).toBeGreaterThan(0.28);
      expect(dipJaw).toBeLessThan(preJaw);
      expect(postJaw).toBeGreaterThan(dipJaw);
    }
  });

  it('uses 50%-overlapped spectral frames to prevent pitch-synchronous chatter on low-F0 voiced speech', () => {
    const rate = 24000;
    // Steady 105 Hz male vowel /a/ with F1=760 Hz, F2=1200 Hz across 1 second (30 frames).
    const pcm = Int16Array.from({ length: rate }, (_, n) => {
      const t = n / rate;
      const sig = 0.20 * Math.sin(2 * Math.PI * 105 * t)
        + 0.18 * Math.sin(2 * Math.PI * 760 * t)
        + 0.08 * Math.sin(2 * Math.PI * 1200 * t);
      return Math.round(32767 * sig);
    });
    const analyzer = new DeterministicPcmA2F(rate);
    const bytes = analyzer.analyze(pcm, false);
    // Steady-state jawOpen across frames 10..29 should have near-zero frame-to-frame chatter.
    const steady = Array.from({ length: 20 }, (_, i) => bytes[(i + 10) * ARKIT_COUNT + I.jawOpen]! / 255);
    const jitter = Math.max(...steady) - Math.min(...steady);
    expect(jitter).toBeLessThan(0.015);
  });

  it('interpolates between voiced PCM blocks and keeps the preceding silence still', () => {
    const fallback = new PcmFaceFallback();
    fallback.push(new Int16Array(800));
    fallback.push(tone(330, 24000, 1600));
    fallback.push(tone(890, 24000, 1600));
    expect(fallback.sample(799)?.source).toBe('none');
    const read = (cursor: number) => fallback.sample(cursor)!.weights[I.jawOpen]!;
    const a = read(1600), b = read(2400);
    const samples = Array.from({ length: 9 }, (_, i) => read(1600 + i * 100));
    expect(samples).toEqual([...samples].sort((x, y) => x - y));
    expect(samples[4]).toBeGreaterThan(a);
    expect(samples[4]).toBeLessThan(b);
    expect(read(2000)).toBe(samples[4]);
  });

  it.each([8000, 16000, 22051, 24000, 44100, 48000])('is byte-exact across arbitrary packet splits at %i Hz', rate => {
    const pcm = tone(870, rate, rate + 109);
    const bytes = new Uint8Array(pcm.buffer);
    const server = new DeterministicPcmA2F({ sampleRate: rate });
    const batch = server.analyze(pcm);
    expect(batch).toHaveLength(31 * ARKIT_COUNT);
    expect(server.analyze(bytes, false)).toHaveLength(30 * ARKIT_COUNT);
    server.reset();
    const chunks = [], indices: number[] = [];
    for (let i = 0; i < bytes.length; i += 173) {
      chunks.push(server.push(bytes.subarray(i, i + 173), (f, index) => {
        expect(f.calibration).toBe('full-scale');
        expect(f.source).toBe('dsp');
        indices.push(index);
      }));
    }
    chunks.push(server.flush());
    expect(indices).toEqual(Array.from({ length: 30 }, (_, i) => i));
    expect(join(chunks)).toEqual(batch);
    expect(server.flush()).toHaveLength(0);
    // Natural conversational open vowel jaw (~0.38-0.44 => ~95-115 in uint8).
    expect(batch[29 * ARKIT_COUNT + I.jawOpen]).toBeGreaterThan(95);
    expect(batch[29 * ARKIT_COUNT + I.jawOpen]).toBeLessThan(120);
  });

  it('supports the server writer signature, offset views, independent snapshots, reset and silent tails', () => {
    const analyzer = new DeterministicPcmA2F();
    const slab = new Uint8Array(1603);
    slab.set(new Uint8Array(tone(320, 24000, 800).buffer), 1);
    const pcm = slab.subarray(1, 1601);
    const out = new Uint8Array(59).fill(123);
    const f = analyzer.inferFrame(pcm);
    const first = structuredClone(f);
    analyzer.inferFrame(pcm);
    expect(f).toEqual(first);
    analyzer.reset();
    expect(analyzer.inferQuantizedFrame(pcm, out, 4)).toBe(out);
    expect(out.subarray(4, 56)).toEqual(Uint8Array.from(first.weights, w => Math.round(w * 255)));
    expect(out[3]).toBe(123);
    expect(out[56]).toBe(123);
    expect(() => analyzer.inferQuantizedFrame(pcm, out, 8)).toThrow(RangeError);
    expect(() => new DeterministicPcmA2F(NaN)).toThrow(RangeError);
    expect(() => new DeterministicPcmA2F(0)).toThrow(RangeError);
    const silent = new Uint8Array(1600);
    for (let j = 0; j < 20; j++) analyzer.inferQuantizedFrame(silent, out);
    expect(out.subarray(0, 52).every(x => x === 0)).toBe(true);
    expect(analyzer.analyze(new Uint8Array([1]))).toHaveLength(0);
  });

  it('discriminates equal-RMS sounds at playback time and rewinds to the identical frame', () => {
    const rate = 16000;
    const timeline = new PcmFaceFallback(rate);
    expect(timeline.sample(0)).toBeUndefined();
    for (const freq of [350, 840, 3000, 6150]) timeline.push(tone(freq, rate, rate / 2));
    const read = (t: number) => copyAudioFaceFrame(createEmptyAudioFaceFrame(), timeline.sample(t * rate)!);
    const u = read(0.45), a = read(0.95), i = read(1.45), s = read(1.95);
    expect(u.calibration).toBe('full-scale');
    expect(u.energy).toBeCloseTo(i.energy, 2);
    expect(u.weights[I.mouthPucker]).toBeGreaterThan(0.40);
    expect(a.weights[I.jawOpen]).toBeGreaterThan(2 * u.weights[I.jawOpen]!);
    expect(i.weights[I.mouthStretchRight]).toBeGreaterThan(0.35);
    expect(i.weights[I.mouthPucker]).toBeLessThan(0.001);
    expect(s.weights[I.mouthStretchLeft]).toBeGreaterThan(0.24);
    expect(s.weights[I.mouthRollLower]).toBeLessThan(0.005);
    expect(s.weights[I.jawOpen]).toBeLessThan(0.08);
    expect(read(0.45)).toEqual(u);
    expect(read(2).source).toBe('none');
    expect(timeline.sample(-1)).toBeUndefined();
  });

  it('keeps the last partial PCM block playable without requiring a second packet', () => {
    const fallback = new PcmFaceFallback(), bytes = new Uint8Array(tone(2900, 24000, 320).buffer);
    fallback.push(bytes.subarray(0, 1));
    expect(fallback.sample(0)).toBeUndefined();
    fallback.push(bytes.subarray(1));
    expect(fallback.sample(100)?.weights[I.mouthStretchLeft]).toBeGreaterThan(0.32);
    fallback.finish();
    expect(fallback.sample(319)?.source).toBe('dsp');
    expect(fallback.sample(320)?.source).toBe('none');
    const client = new NeuralFaceClient();
    client.beginTurn('t');
    client.pushPcm24k('t', bytes);
    client.finishTurn('t');
    expect(client.sampleAt(10)).toEqual(fallback.sample(10));
  });

  it('matches Python DeterministicAudioA2F 1:1 on canonical 16 kHz PCM16 vowels, sibilant and nasal /m/', () => {
    const sr = 16000;
    const synth = (partials: [number, number][]) => {
      const n = Math.ceil(12 * sr / 30);
      const pcm = Int16Array.from({ length: n }, (_, i) => {
        const t = i / sr;
        const sig = partials.reduce((s, [f, a]) => s + a * Math.sin(2 * Math.PI * f * t), 0);
        return Math.max(-32768, Math.min(32767, Math.round(sig * 32767)));
      });
      const analyzer = new DeterministicPcmA2F(sr);
      let last = createEmptyAudioFaceFrame();
      analyzer.push(pcm, f => { last = copyAudioFaceFrame(last, f); });
      return last.weights;
    };
    const cases: [string, [number, number][], Record<string, number>][] = [
      ['a', [[170, 0.08], [800, 0.24], [1250, 0.10]], { jawOpen: 0.4124, mouthLowerDownLeft: 0.0825, mouthUpperUpLeft: 0.0577, mouthFunnel: 0 }],
      ['o', [[140, 0.08], [500, 0.22], [900, 0.13]], { jawOpen: 0.1998, mouthFunnel: 0.3596, mouthPucker: 0.1798, mouthStretchLeft: 0 }],
      ['u', [[135, 0.08], [310, 0.24], [850, 0.09]], { jawOpen: 0.0799, mouthFunnel: 0.2398, mouthPucker: 0.4994, mouthStretchLeft: 0 }],
      ['i', [[144, 0.08], [325, 0.17], [2700, 0.22]], { jawOpen: 0.0800, mouthStretchLeft: 0.4399, mouthFunnel: 0, mouthPucker: 0 }],
      ['s', [[2200, 0.03], [6000, 0.24]], { jawOpen: 0.0387, mouthStretchLeft: 0.2904, mouthRollLower: 0 }],
      ['m', [[180, 0.24], [320, 0.03]], { jawOpen: 0.0116, mouthClose: 0.7477 }],
    ];
    for (const [, partials, expected] of cases) {
      const w = synth(partials);
      for (const [key, val] of Object.entries(expected)) {
        expect(w[I[key as keyof typeof I]]).toBeCloseTo(val, 2);
      }
    }
  });
});
