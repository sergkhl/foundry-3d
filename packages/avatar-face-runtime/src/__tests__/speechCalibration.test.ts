import { describe, expect, it } from 'vitest';
import {
  ARKIT_COUNT, ARKIT_INDEX as I, NEURAL_CROSSFADE_MS, NeuralFaceClient, REALISTIC_FEMALE_LAM_GAINS,
  SPEECH_CALIBRATION_PROFILES, TutorFaceDriver, VISEME_CROSSFADE_MS,
  blendAudioFaceFrames, calibrateSpeechFrame, calibrateStylizedSpeech, composeAvatarFaceFrame,
  compressSpeechAperture, constrainMouth, copyAudioFaceFrame, createEmptyAudioFaceFrame,
  createVisemeFrame, effectiveMouthAperture,
  type AudioFaceFrame, type SpeechCalibrationProfile,
} from '../index.js';

function frame(source: AudioFaceFrame['source'], calibration?: AudioFaceFrame['calibration']) {
  const f = createEmptyAudioFaceFrame();
  Object.assign(f, { source, calibration, speaking: true, energy: 0.68, prosody: 0.2 });
  f.weights[I.jawOpen] = 0.14;
  f.weights[I.mouthPucker] = 0.11;
  f.weights[I.mouthFunnel] = 0.075;
  return f;
}

function track(count: number, jaw = 0.14): Float32Array {
  const data = new Float32Array(ARKIT_COUNT * count);
  for (let j = 0; j < count; j++) data[j * ARKIT_COUNT + I.jawOpen] = jaw;
  return data;
}

describe('source and calibration ownership', () => {
  it('copies and clears scale, contact and contribution even when suppliers reuse one buffer', () => {
    const raw = frame('neural', 'raw-lam-int8');
    raw.bilabialContact = 0.8;
    raw.neuralBlend = 1;
    raw.timed = true;
    const out = copyAudioFaceFrame(createEmptyAudioFaceFrame(), raw);
    expect(out).toEqual(raw);
    expect(out.weights).not.toBe(raw.weights);
    copyAudioFaceFrame(out, createEmptyAudioFaceFrame());
    expect(out.calibration).toBeUndefined();
    expect(out.bilabialContact).toBeUndefined();
    expect(out.neuralBlend).toBeUndefined();
    expect(out.timed).toBeUndefined();
  });

  it.each([
    ['neural', 'full-scale'], ['dsp', undefined], ['dsp', 'raw-lam-int8'], ['dsp', 'lam-int8'], ['viseme', 'full-scale'],
  ] as const)('never applies LAM gains to %s (%s) on any rig', (source, calibration) => {
    const input = frame(source, calibration);
    const before = structuredClone(input);
    for (const profile of Object.keys(SPEECH_CALIBRATION_PROFILES) as SpeechCalibrationProfile[]) {
      const driver = new TutorFaceDriver({ speechProfile: profile });
      const w = driver.update({ dt: 0, speech: input, reducedMotion: true }).weights;
      for (const key of ['jawOpen', 'mouthPucker', 'mouthFunnel'] as const) {
        expect(w[key]).toBeCloseTo(input.weights[I[key]]!, 6);
      }
    }
    for (const cat of [true, false]) {
      expect(calibrateStylizedSpeech(createEmptyAudioFaceFrame(), input, cat).weights).toEqual(input.weights);
    }
    expect(input).toEqual(before);
  });

  it('converts raw-lam-int8, wire lam-int8, and legacy untagged neural packets just once with dynamic energy drive', () => {
    const raw = frame('neural');
    raw.weights[I.mouthPucker] = raw.weights[I.mouthFunnel] = 0;
    const scaled = calibrateSpeechFrame(createEmptyAudioFaceFrame(), raw);
    expect(scaled.calibration).toBe('full-scale');
    // At energy = 0.68 >= 0.65, drive = 1.0 -> (0.14 - 0.016) * REALISTIC_FEMALE_LAM_GAINS.jawOpen.
    expect(scaled.weights[I.jawOpen]).toBeCloseTo((0.14 - 0.016) * REALISTIC_FEMALE_LAM_GAINS.jawOpen, 6);
    const driver = new TutorFaceDriver({ speechProfile: 'realistic-female-v1/lam-int8' });
    for (const speech of [
      scaled,
      raw,
      { ...raw, calibration: 'raw-lam-int8' as const },
      { ...raw, calibration: 'lam-int8' as const },
    ]) {
      expect(driver.update({ dt: 0, speech }).weights.jawOpen).toBeCloseTo(scaled.weights[I.jawOpen]!, 6);
    }
    // Low energy scales smoothly down toward the ~0.52 floor rather than staying pegged near 0.72-1.0.
    const quiet = structuredClone(raw);
    quiet.energy = 0.05;
    const quietScaled = calibrateSpeechFrame(createEmptyAudioFaceFrame(), quiet);
    expect(quietScaled.weights[I.jawOpen]).toBeLessThan(scaled.weights[I.jawOpen]! * 0.62);
    expect(quietScaled.weights[I.jawOpen]).toBeGreaterThan(scaled.weights[I.jawOpen]! * 0.50);

    expect(calibrateSpeechFrame(createEmptyAudioFaceFrame(), raw, 'realistic-female-v1/full-scale').weights)
      .toEqual(raw.weights);
    expect(calibrateSpeechFrame(createEmptyAudioFaceFrame(), scaled)).toEqual(scaled);
  });

  it('enforces rig-aware vertical aperture budgets, soft-compressing above 12 mm toward 14.4 mm and capping Explorer funnel <= 0.32', () => {
    // Realistic female: extreme raw LAM packet stays strictly within caps & ~14.4 mm ceiling.
    const loud = frame('neural', 'raw-lam-int8');
    loud.energy = 1.0;
    loud.weights[I.jawOpen] = 0.30;
    loud.weights[I.mouthLowerDownLeft] = loud.weights[I.mouthLowerDownRight] = 0.85;
    loud.weights[I.mouthUpperUpLeft] = loud.weights[I.mouthUpperUpRight] = 0.75;
    loud.weights[I.mouthFunnel] = 0.25;
    loud.weights[I.mouthPucker] = 0.20;
    const calReal = calibrateSpeechFrame(createEmptyAudioFaceFrame(), loud, 'realistic-female-v1/lam-int8');
    expect(calReal.weights[I.jawOpen]).toBeLessThanOrEqual(0.45);
    expect(calReal.weights[I.mouthFunnel]).toBeLessThanOrEqual(0.38);
    expect(calReal.weights[I.mouthPucker]).toBeLessThanOrEqual(0.50);
    expect(effectiveMouthAperture(calReal.weights, 'realistic-female-v1/lam-int8')).toBeLessThanOrEqual(0.55 + 1e-6);

    // Stylized Explorer (27.3 mm mouthFunnel): strictly caps mouthFunnel <= 0.32.
    const calExp = calibrateSpeechFrame(createEmptyAudioFaceFrame(), loud, 'stylized-explorer/lam-int8');
    expect(calExp.weights[I.mouthFunnel]).toBeLessThanOrEqual(0.32 + 1e-6);
    expect(effectiveMouthAperture(calExp.weights, 'stylized-explorer/lam-int8')).toBeLessThanOrEqual(0.55 + 1e-6);

    // Smooth monotonic soft-compression above softKnee (0.46) asymptotically approaching 0.55.
    const apertures = [0.40, 0.46, 0.55, 0.70, 0.95].map(jaw => {
      const w = new Float32Array(ARKIT_COUNT);
      w[I.jawOpen] = jaw;
      compressSpeechAperture(w, 'realistic-female-v1/lam-int8');
      return effectiveMouthAperture(w, 'realistic-female-v1/lam-int8');
    });
    expect(apertures[0]).toBeCloseTo(0.40, 5);
    expect(apertures[1]).toBeCloseTo(0.46, 5);
    expect(apertures[2]).toBeGreaterThan(0.51);
    expect(apertures[2]).toBeLessThan(0.54);
    expect(apertures[4]).toBeLessThanOrEqual(0.55);
    expect(apertures).toEqual([...apertures].sort((a, b) => a - b));

    // constrainMouth is idempotent even when clamping an external over-open full-scale frame.
    const over = new Float32Array(ARKIT_COUNT);
    over[I.jawOpen] = 0.80;
    over[I.mouthFunnel] = 0.50;
    constrainMouth(over, true, 'stylized-explorer/lam-int8');
    const once = over.slice();
    constrainMouth(over, true, 'stylized-explorer/lam-int8');
    expect(over).toEqual(once);
    expect(over[I.mouthFunnel]).toBeLessThanOrEqual(0.32 + 1e-6);
    expect(effectiveMouthAperture(over, 'stylized-explorer/lam-int8')).toBeLessThanOrEqual(0.55 + 1e-6);
  });

  it('treats a fractional DSP handoff as full-scale even if its scale tag was lost or stale', () => {
    const driver = new TutorFaceDriver({ speechProfile: 'realistic-female-v1/lam-int8' });
    for (const calibration of [undefined, 'raw-lam-int8', 'lam-int8'] as const) {
      const speech = frame('neural', calibration);
      speech.neuralBlend = 0.48;
      const p = driver.update({ dt: 0, speech, reducedMotion: true });
      expect(p.neuralBlend).toBe(0.48);
      expect(p.weights.jawOpen).toBeCloseTo(0.14, 6);
      expect(p.weights.mouthPucker).toBeCloseTo(0.11, 6);
      expect(p.weights.mouthFunnel).toBeCloseTo(0.075, 6);
    }
  });

  it('tags numeric and object injections independently, normalizing server lam-int8 and protecting dsp/full-scale', () => {
    const client = new NeuralFaceClient();
    client.injectFloatFrames('t', 0, track(2), 60);
    expect(client.sampleAt(0)).toMatchObject({ source: 'neural', calibration: 'raw-lam-int8' });
    const bytes = new Uint8Array(52);
    bytes[I.jawOpen] = 48;
    client.injectFrames('t', 1, bytes, { source: 'dsp', calibration: 'lam-int8' });
    expect(client.sampleAt(400)).toMatchObject({ source: 'dsp', calibration: 'full-scale' });
    const packet = new Uint8Array(56);
    packet[0] = 2;
    packet.set(bytes, 4);
    client.injectFramedPacket('t', packet, { fps: 60, calibration: 'full-scale' });
    expect(client.sampleAt('t', 800, 1)).toMatchObject({ source: 'neural', calibration: 'full-scale' });
    // Server wire string 'lam-int8' normalizes cleanly to raw-lam-int8.
    client.injectFloatFrames('t', 0, track(1), { calibration: 'lam-int8' });
    expect(client.sampleAt(0)?.calibration).toBe('raw-lam-int8');
    client.injectFloatFrames('t', 0, track(1), { calibration: 'full-scale' });
    expect(client.sampleAt(0)?.calibration).toBe('full-scale');
    client.beginTurn('b');
    client.injectFramedPacket('b', packet, 30);
    expect(client.sampleAt(1600)).toMatchObject({ source: 'neural', calibration: 'raw-lam-int8' });
    expect(() => client.injectFrames('b', 2, bytes, { fps: 60 })).toThrow(/frame rate/);
  });

  it('normalizes a mixed-format seam before interpolation, without scaling its DSP endpoint', () => {
    const client = new NeuralFaceClient();
    client.injectFloatFrames('t', 0, track(1, 0.14));
    client.injectFloatFrames('t', 1, track(1, 0.25), { source: 'dsp' });
    const raw = frame('neural');
    raw.energy = Math.min(1, 0.14 * 2.4);
    raw.weights[I.mouthFunnel] = raw.weights[I.mouthPucker] = 0;
    const jaw = calibrateSpeechFrame(createEmptyAudioFaceFrame(), raw).weights[I.jawOpen]!;
    const seam = client.sampleAt(400)!;
    expect(seam.calibration).toBe('full-scale');
    expect(seam.weights[I.jawOpen]).toBeCloseTo((jaw + 0.25) / 2, 5);
    expect(client.sampleAt(800)?.weights[I.jawOpen]).toBeCloseTo(0.25, 6);
  });

  it('uses live energy on both sides of a cached DSP to LAM seam without fading a second time', () => {
    const client = new NeuralFaceClient();
    const dsp = frame('dsp', 'full-scale');
    client.injectFloatFrames('t', 0, track(2, 0.26), { source: 'dsp' });
    client.injectFloatFrames('t', 2, track(3, 0.14));
    const jaw = (cursor: number) => client.sampleAt(cursor, dsp).weights[I.jawOpen]!;
    const calibrated = (0.14 - 0.016) * REALISTIC_FEMALE_LAM_GAINS.jawOpen;
    expect(jaw(0)).toBeCloseTo(0.26, 6);
    expect(jaw(1200)).toBeCloseTo((0.26 + calibrated) / 2, 6);
    expect(jaw(1599)).toBeCloseTo(calibrated, 5);
    expect(jaw(1600)).toBeCloseTo(calibrated, 6);
    expect(jaw(1601)).toBeCloseTo(calibrated, 6);
    expect(client.sampleAt(4800)).toBeNull();
    // Stepping past underrun far enough (>> 150 ms) settles back on live DSP.
    expect(client.sampleAt(12000, dsp)).toBe(dsp);
  });

  it('performs a smooth bidirectional 150 ms playback-clock fade for Neural <-> DSP and 140 ms Audio -> Viseme on late words', () => {
    const dsp = frame('dsp', 'full-scale');
    dsp.weights.fill(0);
    dsp.weights[I.jawOpen] = 0.22;
    const rawJaw = 0.16;
    const calJaw = (rawJaw - 0.016) * REALISTIC_FEMALE_LAM_GAINS.jawOpen;
    const client = new NeuralFaceClient();
    const driver = new TutorFaceDriver({ speechProfile: 'realistic-female-v1/lam-int8' });
    client.injectFloatFrames('a', 0, track(10, rawJaw));
    const fadeSamples = Math.round(NEURAL_CROSSFADE_MS * 24);
    for (const [cursor, alpha] of [
      [0, 0],
      [fadeSamples / 4, 0.15625],
      [fadeSamples / 2, 0.5],
      [fadeSamples, 1],
    ] as const) {
      const speech = client.sampleAt(cursor, dsp);
      expect(speech.calibration).toBe('full-scale');
      const expected = 0.22 * (1 - alpha) + calJaw * alpha;
      expect(speech.weights[I.jawOpen]).toBeCloseTo(expected, 5);
      const p = driver.update({ dt: 0, speech, reducedMotion: true });
      expect(p.neuralBlend).toBeCloseTo(alpha, 5);
      expect(p.weights.jawOpen).toBeCloseTo(expected, 5);
    }
    // Advance to frame 9 (7200), then step 75 ms into underrun (9000): halfway fade back to DSP!
    client.sampleAt(7200, dsp);
    const underrunHalf = client.sampleAt(7200 + fadeSamples / 2, dsp);
    expect(underrunHalf.neuralBlend).toBeCloseTo(0.5, 4);
    expect(underrunHalf.weights[I.jawOpen]).toBeCloseTo((0.22 + calJaw) / 2, 4);
    // Past full fade-out (7200 + fadeSamples + 100): back on DSP.
    expect(client.sampleAt(7200 + fadeSamples + 100, dsp)).toBe(dsp);

    // Late face.words arriving during active playback crossfade smoothly over VISEME_CROSSFADE_MS (140 ms).
    const lateClient = new NeuralFaceClient();
    const ohDsp = createVisemeFrame('oh');
    ohDsp.source = 'dsp';
    lateClient.beginTurn('late');
    lateClient.sampleAt(0, ohDsp);
    lateClient.sampleAt(2400, ohDsp);
    lateClient.injectWords('late', [{ text: 'ah', startSec: 0, endSec: 0.6 }]);
    const visFadeSamples = Math.round(VISEME_CROSSFADE_MS * 24);
    const atArrival = lateClient.sampleAt(2400, ohDsp);
    expect(atArrival.weights[I.mouthFunnel]).toBeCloseTo(ohDsp.weights[I.mouthFunnel]!, 4);
    const midVis = lateClient.sampleAt(2400 + visFadeSamples / 2, ohDsp);
    expect(midVis.weights[I.mouthFunnel]).toBeGreaterThan(0.05);
    expect(midVis.weights[I.mouthFunnel]).toBeLessThan(ohDsp.weights[I.mouthFunnel]!);
    const fullVis = lateClient.sampleAt(2400 + visFadeSamples, ohDsp);
    expect(fullVis.weights[I.mouthFunnel]).toBe(0);

    expect(dsp.weights[I.jawOpen]).toBeCloseTo(0.22, 6);
    const raw = frame('neural', 'raw-lam-int8');
    const half = blendAudioFaceFrames(dsp, raw, NEURAL_CROSSFADE_MS / 2000);
    const calibrated = calibrateSpeechFrame(createEmptyAudioFaceFrame(), raw);
    expect(half.weights[I.mouthFunnel]).toBeCloseTo(calibrated.weights[I.mouthFunnel]! / 2, 6);
    expect(half.calibration).toBe('full-scale');
    const destination = structuredClone(dsp);
    expect(blendAudioFaceFrames(destination, raw, NEURAL_CROSSFADE_MS / 2000, destination)).toEqual(half);
  });

  it('isolates turn-specific inspection from the live playback clock, even across a seek', () => {
    const dsp = frame('dsp', 'full-scale');
    const client = new NeuralFaceClient();
    client.injectFloatFrames('t', 0, track(14));
    const fadeSamples = Math.round(NEURAL_CROSSFADE_MS * 24);
    client.sampleAt(1200, dsp);
    expect(client.sampleAt(1200 + fadeSamples / 4, dsp).neuralBlend).toBeCloseTo(0.15625, 4);
    expect(client.sampleAt('t', 0, 0.4)?.calibration).toBe('raw-lam-int8');
    expect(client.sampleAt('t', 32000, 0)).toBeNull();
    expect(client.sampleAt(1200 + fadeSamples / 2, dsp).neuralBlend).toBeCloseTo(0.5, 4);
    expect(client.sampleAt(1200 + fadeSamples, dsp).neuralBlend).toBe(1);
  });

  it('can crossfade directly to a stylized profile and never infers a raw LAM crest on full-scale packets', () => {
    const client = new NeuralFaceClient({ speechProfile: 'stylized-neko/lam-int8' });
    const dsp = frame('dsp');
    client.injectFloatFrames('a', 0, track(10));
    client.sampleAt(0, dsp);
    const speech = client.sampleAt(6000, dsp);
    expect(speech.weights[I.jawOpen]).toBeCloseTo((0.14 - 0.018) * SPEECH_CALIBRATION_PROFILES['stylized-neko/lam-int8'].gains.jawOpen, 6);
    const driver = new TutorFaceDriver({ speechProfile: 'realistic-female-v1/lam-int8' });
    const crest = frame('neural', 'full-scale');
    crest.weights.fill(0);
    crest.weights[I.jawOpen] = 0.02;
    crest.weights[I.mouthClose] = 0.12;
    crest.weights[I.mouthPressLeft] = crest.weights[I.mouthPressRight] = 0.04;
    expect(driver.update({ dt: 0, speech: crest }).weights.mouthClose).toBeCloseTo(0.12);
  });

  it('projects competing mouth shapes once across a grid of spread and rounding strengths', () => {
    const input = frame('neural', 'full-scale'), first = createEmptyAudioFaceFrame(), second = createEmptyAudioFaceFrame();
    let drift = 0, conflict = 0;
    for (let r = 0; r <= 100; r++) for (let s = 0; s <= 100; s++) {
      input.weights[I.mouthPucker] = r / 100;
      input.weights[I.mouthStretchLeft] = s / 100;
      calibrateSpeechFrame(first, input);
      calibrateSpeechFrame(second, first);
      for (const key of [I.mouthPucker, I.mouthStretchLeft]) {
        drift = Math.max(drift, Math.abs(first.weights[key]! - second.weights[key]!));
      }
      conflict = Math.max(conflict, Math.min(first.weights[I.mouthPucker]!, first.weights[I.mouthStretchLeft]!));
    }
    expect(drift).toBeLessThan(1e-6);
    expect(conflict).toBeLessThanOrEqual(0.16);
  });

  it('keeps wide vowels wide under minor rounding and suppresses the opposite shape on rounded vowels', () => {
    const raw = frame('neural', 'raw-lam-int8');
    raw.weights[I.mouthPucker] = 0.035;
    raw.weights[I.mouthFunnel] = 0.02;
    raw.weights[I.mouthStretchLeft] = raw.weights[I.mouthStretchRight] = 0.52;
    raw.weights[I.mouthSmileLeft] = 0.3;
    const driver = new TutorFaceDriver({ speechProfile: 'realistic-female-v1/lam-int8' });
    const spread = driver.update({ dt: 0, speech: raw }).weights;
    expect(spread.mouthStretchRight).toBeCloseTo(0.52, 5);
    expect(spread.mouthSmileLeft).toBeCloseTo(0.3, 5);
    expect(spread.mouthPucker + spread.mouthFunnel).toBeLessThan(0.05);
    raw.weights[I.mouthPucker] = 0.15;
    raw.weights[I.mouthStretchLeft] = raw.weights[I.mouthStretchRight] = 0.12;
    const round = driver.update({ dt: 0, speech: raw }).weights;
    expect(round.mouthPucker).toBeGreaterThanOrEqual(0.45);
    expect(round.mouthPucker).toBeLessThanOrEqual(0.50);
    expect(round.mouthStretchLeft + round.mouthSmileLeft).toBeLessThan(0.05);
  });
});

describe('source-independent lip closure', () => {
  it('respects tracked contact during speech, including unvoiced incoming stops', () => {
    const trackFrame = createVisemeFrame('PP');
    const speech = createVisemeFrame('aa');
    expect(composeAvatarFaceFrame({ speech, trackedArkit: trackFrame.weights }).jawOpen).toBe(0);
    trackFrame.energy = 0;
    trackFrame.speaking = false;
    const driver = new TutorFaceDriver();
    expect(driver.update({ dt: 0, speech: trackFrame }).weights.mouthClose).toBeCloseTo(0.88);
    expect(composeAvatarFaceFrame({ speech: trackFrame, trackedArkit: speech.weights }).jawOpen).toBe(0);
  });

  it('lets a rounded vowel soften the corners of an active smile while preserving cheek expression', () => {
    for (const supportsCatExtras of [true, false]) {
      const driver = new TutorFaceDriver({ supportsCatExtras });
      driver.triggerReaction('purr_happy');
      driver.update({ dt: 0.2, reducedMotion: true });
      for (const id of ['oh', 'ou', 'CH'] as const) {
        const speech = createVisemeFrame(id);
        const w = driver.update({ dt: 0, speech, reducedMotion: true }).weights;
        expect(w.mouthSmileRight).toBe(0);
        expect(w.mouthPucker).toBeCloseTo(speech.weights[I.mouthPucker]!, 6);
        expect(w.mouthFunnel).toBeCloseTo(speech.weights[I.mouthFunnel]!, 6);
        expect(w.cheekSquintLeft).toBeGreaterThan(0.4);
      }
    }
  });

  it('smoothly limits a conflicting jaw and lip reveal after tracking, speech and overrides', () => {
    const input = frame('dsp');
    const w = input.weights;
    w[I.jawOpen] = w[I.mouthLowerDownLeft] = w[I.mouthUpperUpRight] = 0.8;
    let prev = 1;
    for (let k = 0; k <= 100; k++) {
      w[I.mouthClose] = k / 100;
      const pose = composeAvatarFaceFrame({ trackedArkit: w });
      expect(pose.jawOpen).toBeLessThanOrEqual(prev);
      if (k > 0) expect(prev - pose.jawOpen).toBeLessThan(0.026);
      prev = pose.jawOpen;
    }
    expect(prev).toBe(0);
    for (const source of ['neural', 'viseme', 'dsp'] as const) {
      const pose = composeAvatarFaceFrame({ speech: { ...input, source } });
      expect([pose.jawOpen, pose.mouthLowerDownLeft, pose.mouthUpperUpRight]).toEqual([0, 0, 0]);
    }
    expect(composeAvatarFaceFrame({ overrides: { mouthClose: 0.88, jawOpen: 0.7 } }).jawOpen).toBe(0);
  });
});
