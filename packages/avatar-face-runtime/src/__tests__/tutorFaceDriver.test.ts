import { describe, expect, it } from 'vitest';
import { Bone, Euler, Quaternion, Vector3 } from 'three/webgpu';
import { ALL_AVATAR_MORPHS, ARKIT_INDEX, STYLIZED_EXTRA_MORPHS } from '../arkitNames.js';
import { createEmptyAudioFaceFrame } from '../audioFaceDsp.js';
import { OPENXR_COUNT, type UnifiedFaceFrame } from '../unifiedFaceFrame.js';
import { TUTOR_REACTIONS, TUTOR_REACTION_IDS, TutorFaceDriver, type TutorReactionId } from '../tutorFaceDriver.js';

function tracked() {
  return {
    schemaVersion: '1.0.0', timestampSec: 1, source: 'synthetic', confidence: 1,
    openxr63: new Float32Array(OPENXR_COUNT),
    tongue: { out: 0, left: 0, right: 0, up: 0, down: 0 },
    gaze: { leftYawRad: 0, rightYawRad: 0, leftPitchRad: 0, rightPitchRad: 0 },
    head: { rotationQuat: [0, 0, 0, 1], translationM: [0, 0, 0] },
    extras: { earTwitchLeft: 1, earTwitchRight: 1, earFlatten: 1, tailWagLeft: 1, tailWagRight: 1 },
  } satisfies UnifiedFaceFrame;
}

function audio(source: 'dsp' | 'neural', jaw: number) {
  const frame = createEmptyAudioFaceFrame();
  frame.source = source;
  frame.speaking = true;
  frame.energy = 0.7;
  frame.prosody = 0.6;
  frame.weights[ARKIT_INDEX.jawOpen] = jaw;
  return frame;
}

function reaction(id: TutorReactionId, supportsCatExtras = false) {
  const driver = new TutorFaceDriver({ supportsCatExtras });
  driver.triggerReaction(id);
  return driver.update({ dt: 0.22, reducedMotion: true });
}

describe('TutorFaceDriver study reactions', () => {
  it('supports the full study vocabulary and shared human-friendly aliases', () => {
    expect(TUTOR_REACTION_IDS).toEqual(expect.arrayContaining([
      'cat_smile', 'purr_happy', 'wink_blep', 'curious_tilt', 'ear_perk', 'thinking', 'pout_puff',
      'startled_flinch', 'alarmed_sky', 'relieved_sigh', 'encourage', 'warm_smile', 'celebrate', 'gentle_nudge',
    ]));
    expect(TUTOR_REACTIONS.warm_smile).toBe(TUTOR_REACTIONS.cat_smile);
    expect(TUTOR_REACTIONS.celebrate).toBe(TUTOR_REACTIONS.purr_happy);
    expect(TUTOR_REACTIONS.gentle_nudge).toBe(TUTOR_REACTIONS.encourage);
    for (const id of TUTOR_REACTION_IDS) {
      const pose = reaction(id);
      expect(pose.activeReaction).toBe(id);
      expect(pose.pawCurl).toBe(0);
      expect(Object.keys(pose.weights)).toEqual(ALL_AVATAR_MORPHS);
      for (const name of STYLIZED_EXTRA_MORPHS) expect(pose.weights[name]).toBe(0);
    }
  });

  it('allows a playful Neko blep, but gives humans a short wink with an asymmetric smile', () => {
    const cat = reaction('wink_blep', true);
    expect(cat.pawCurl).toBeGreaterThan(0.5);
    expect(cat.weights.earTwitchRight).toBeGreaterThan(0.7);
    expect(cat.weights.tailWagRight).toBeGreaterThan(0.6);
    expect(cat.weights.tongueOut).toBeGreaterThan(0.7);
    const human = new TutorFaceDriver({ supportsCatExtras: false });
    human.triggerReaction('wink_blep');
    const wink = human.update({ dt: 0.22 });
    expect(wink.eyeBlinkRight).toBe(1);
    expect(wink.eyeBlinkLeft).toBe(0);
    expect(wink.weights.tongueOut).toBe(0);
    expect(wink.weights.jawOpen).toBe(0);
    expect(wink.weights.mouthSmileLeft).toBeGreaterThan(wink.weights.mouthSmileRight);
    const smile = human.update({ dt: 0.32 });
    expect(smile.eyeBlinkRight).toBeLessThan(0.05);
    expect(smile.weights.mouthSmileRight).toBeGreaterThan(0.3);
  });

  it('uses the brows and lips for human disappointment and the cheeks for a Duchenne smile', () => {
    const cat = reaction('pout_puff', true);
    const human = reaction('pout_puff');
    expect(cat.weights.cheekPuff).toBeGreaterThan(0.6);
    expect(human.weights.cheekPuff).toBe(0);
    expect(human.weights.browDownRight).toBeGreaterThan(0.15);
    expect(human.weights.mouthPucker).toBeGreaterThan(0.1);
    expect(human.weights.mouthPucker).toBeLessThan(0.3);
    const purr = reaction('purr_happy', true);
    const happy = reaction('celebrate');
    expect(purr.eyeBlinkLeft).toBe(1);
    expect(purr.weights.eyeSquintLeft).toBe(0);
    expect(purr.weights.cheekSquintLeft).toBeGreaterThan(0.6);
    expect(happy.eyeBlinkLeft).toBeLessThan(0.2);
    expect(happy.weights.cheekSquintLeft).toBeGreaterThan(0.35);
    expect(happy.weights.mouthSmileLeft).toBeGreaterThan(0.55);
  });

  it('enforces human limits even on tracking, spontaneous movement and debug channels', () => {
    const frame = tracked();
    for (const supportsCatExtras of [false, true]) {
      const driver = new TutorFaceDriver({ supportsCatExtras });
      driver.triggerReaction('cat_smile');
      driver.setDebugOverride({ earFlatten: 0.8, tailWagRight: 0.7 });
      const pose = driver.update({ dt: 0.4, trackedFrame: frame });
      for (const name of STYLIZED_EXTRA_MORPHS) {
        if (supportsCatExtras) expect(pose.weights[name]).toBeGreaterThan(0.6);
        else expect(pose.weights[name]).toBe(0);
      }
      expect(pose.pawCurl > 0).toBe(supportsCatExtras);
    }
  });

  it('caps head-mode escalation, remaps explicit alarm and preserves verdict reactions', () => {
    const driver = new TutorFaceDriver({ supportsCatExtras: true, suppressWorldBeats: true });
    const sky = { dt: 0.4, stress: 1.15, catastrophe: true, reducedMotion: true };
    const calm = driver.update(sky);
    expect(calm.stress).toBe(0.55);
    expect(calm.catastrophe).toBe(false);
    expect(calm.activeReaction).toBeNull();
    expect(calm.weights.browInnerUp).toBeGreaterThan(0.2);
    expect(calm.weights.eyeWideLeft).toBe(0);
    expect(calm.leftEyePitchRad).toBe(0);
    expect(calm.headPitchRad).toBe(0);
    driver.triggerReaction('alarmed_sky');
    const concerned = driver.update(sky);
    expect(concerned.activeReaction).toBe('attentive_concern');
    expect(concerned.rightEyePitchRad).toBe(0);
    expect(concerned.weights.eyeLookUpRight).toBe(0);
    expect(concerned.headPitchRad).toBeGreaterThanOrEqual(0);
    expect(driver.update({ ...sky, catastrophe: false, activity: 'verdictPass' }).activeReaction).toBe('purr_happy');
    expect(driver.update({ ...sky, activity: 'verdictRetry' }).activeReaction).toBe('pout_puff');
    const world = new TutorFaceDriver({ supportsCatExtras: true, suppressWorldBeats: false });
    const alarm = world.update(sky);
    expect(alarm.catastrophe).toBe(true);
    expect(alarm.activeReaction).toBe('alarmed_sky');
    expect(alarm.headPitchRad).toBeLessThan(-0.1);
    expect(alarm.leftEyePitchRad).toBeGreaterThan(0.3);
    expect(alarm.weights.earFlatten).toBeGreaterThan(0.8);
    expect(world.update({ dt: 0.2, catastrophe: false }).activeReaction).toBe('relieved_sigh');
  });

  it('freezes one-shots while paused, supports manual overrides and releases without retriggering', () => {
    const driver = new TutorFaceDriver();
    const listening = driver.update({ dt: 0.25, activity: 'listen' });
    expect(listening.activeReaction).toBe('curious_tilt');
    const before = structuredClone(listening);
    driver.setDebugOverride({ cheekPuff: 3 });
    expect(driver.update({ dt: 5, timeSec: 123, paused: true }).weights.cheekPuff).toBe(1);
    driver.setDebugOverride(null);
    expect(driver.update({ dt: 5, paused: true })).toEqual(before);
    expect(driver.update({ dt: 3, activity: 'listen' }).activeReaction).toBeNull();
    driver.onGesture('think');
    expect(driver.update({ dt: 0.3 }).activeReaction).toBe('thinking');
    driver.onBluff();
    expect(driver.update({ dt: 0.2 }).activeReaction).toBe('pout_puff');
    driver.onCelebrate('major');
    expect(driver.update({ dt: 0.2 }).activeReaction).toBe('purr_happy');
    driver.clearReaction();
    expect(driver.update({ dt: 0.2 }).activeReaction).toBeNull();
  });
});

describe('audio articulation', () => {
  it('crossfades reused DSP and lam-int8 buffers in both directions over exactly 250 ms', () => {
    const driver = new TutorFaceDriver();
    const frame = audio('dsp', 0.8);
    frame.weights[ARKIT_INDEX.mouthFunnel] = 0.6;
    const start = driver.update({ dt: 0.25, speech: frame });
    expect(start.speechSource).toBe('dsp');
    expect(start.neuralBlend).toBe(0);
    expect(start.weights.jawOpen).toBeCloseTo(0.8, 2);
    frame.source = 'neural';
    frame.weights.fill(0);
    frame.weights[ARKIT_INDEX.jawOpen] = 0.2;
    frame.weights[ARKIT_INDEX.mouthPucker] = 0.7;
    frame.weights[ARKIT_INDEX.eyeBlinkRight] = 1;
    const mid = driver.update({ dt: 0.125, speech: frame });
    expect(mid.neuralBlend).toBe(0.5);
    expect(mid.speechSource).toBe('neural');
    expect(mid.weights.jawOpen).toBeCloseTo(0.5, 1);
    expect(mid.weights.mouthFunnel).toBeCloseTo(0.3, 1);
    expect(mid.weights.mouthPucker).toBeCloseTo(0.35, 1);
    expect(mid.eyeBlinkRight).toBe(0);
    const neural = driver.update({ dt: 0.125, speech: frame });
    expect(neural.neuralBlend).toBe(1);
    expect(neural.weights.jawOpen).toBeCloseTo(0.2, 1);
    expect(neural.weights.mouthPucker).toBeCloseTo(0.7, 1);
    frame.source = 'dsp';
    frame.weights.fill(0);
    frame.weights[ARKIT_INDEX.jawOpen] = 0.8;
    for (let i = 1; i <= 15; i++) {
      const returning = driver.update({ dt: 1 / 60, speech: frame });
      expect(returning.neuralBlend).toBeCloseTo(1 - i / 15, 6);
    }
    expect(driver.update({ dt: 1 / 60, speech: frame }).weights.jawOpen).toBeGreaterThan(0.75);
  });

  it('drops stale speech and resets snapshots on mute, silent frames and missing packets', () => {
    const driver = new TutorFaceDriver();
    const neural = audio('neural', 0.7);
    neural.weights[ARKIT_INDEX.tongueOut] = 0.42;
    const dsp = audio('dsp', 0.2);
    driver.update({ dt: 0.3, speech: dsp });
    driver.update({ dt: 0.12, speech: neural });
    for (const input of [
      { muted: true, speech: neural },
      { speech: { ...neural, speaking: false, energy: 0 } },
      { speech: { ...neural, source: 'none' as const } },
      { speech: null },
    ]) {
      const closed = driver.update({ dt: 1 / 60, ...input });
      expect(closed.speechSource).toBe('none');
      expect(closed.neuralBlend).toBe(0);
      expect(closed.weights.jawOpen).toBe(0);
      expect(closed.weights.tongueOut).toBe(0);
      const next = driver.update({ dt: 0.075, speech: neural });
      expect(next.neuralBlend).toBe(1);
      expect(next.weights.jawOpen).toBeGreaterThan(0.6);
    }
    const cat = new TutorFaceDriver({ supportsCatExtras: true });
    cat.triggerReaction('wink_blep');
    const muted = cat.update({ dt: 0.25, muted: true, speech: dsp });
    expect(muted.weights.jawOpen).toBe(0);
    expect(muted.weights.tongueOut).toBe(0);
    expect(muted.weights.mouthSmileLeft).toBeGreaterThan(0.4);
  });

  it('retains underlying asymmetry, releases puffed cheeks and uses speech emphasis without stealing blinks', () => {
    const cat = new TutorFaceDriver({ supportsCatExtras: true });
    cat.triggerReaction('pout_puff');
    const pose = cat.update({ dt: 0.3, speech: audio('dsp', 0.8) });
    expect(pose.weights.cheekPuff).toBe(0);
    expect(pose.weights.mouthFrownLeft).toBeGreaterThan(0.2);
    expect(pose.weights.browInnerUp).toBeGreaterThan(0.08);
    const human = new TutorFaceDriver();
    human.triggerReaction('wink_blep');
    const wink = human.update({ dt: 0.22, speech: audio('neural', 0.55) });
    expect(wink.weights.mouthSmileLeft).toBeGreaterThan(wink.weights.mouthSmileRight);
    expect(wink.eyeBlinkRight).toBe(1);
  });

  it('closes a frozen vowel on mute while preserving the pose and resets before the next utterance', () => {
    const driver = new TutorFaceDriver({ supportsCatExtras: true });
    driver.triggerReaction('wink_blep');
    const speech = audio('neural', 0.85);
    speech.weights[ARKIT_INDEX.mouthFunnel] = 0.5;
    speech.weights[ARKIT_INDEX.mouthLowerDownLeft] = 0.42;
    const pose = structuredClone(driver.update({ dt: 0.25, speech }));
    expect(pose.weights.jawOpen).toBeGreaterThan(0.8);
    const muted = driver.update({ dt: 0.5, paused: true, speech, muted: true });
    expect(muted.headRollRad).toBe(pose.headRollRad);
    expect(muted.eyeBlinkRight).toBe(pose.eyeBlinkRight);
    expect(muted.speechSource).toBe('none');
    expect(muted.neuralBlend).toBe(0);
    expect(muted.weights.jawOpen).toBe(0);
    expect(muted.weights.mouthFunnel).toBe(0);
    expect(muted.weights.mouthLowerDownLeft).toBe(0);
    expect(muted.weights.tongueOut).toBe(0);
    expect(driver.update({ dt: 1 / 60, speech: null }).weights.jawOpen).toBe(0);
    expect(driver.update({ dt: 1 / 60, speech: audio('dsp', 0.25) }).neuralBlend).toBe(0);
  });
});

describe('neural bilabial contact', () => {
  const portrait = { speechProfile: 'realistic-female-v1/lam-int8' } as const;
  const dt = 1 / 30;

  // LAM can pull the lower lip down and round the mouth even during a stop.
  function lam(jaw: number, close: number, energy: number, lower = 0.43, press = 0.008) {
    const frame = audio('neural', jaw);
    frame.energy = energy;
    const w = frame.weights, i = ARKIT_INDEX;
    w[i.mouthClose] = close;
    w[i.mouthLowerDownLeft] = w[i.mouthLowerDownRight] = lower;
    w[i.mouthUpperUpLeft] = w[i.mouthUpperUpRight] = 0.05;
    w[i.mouthPressLeft] = w[i.mouthPressRight] = press;
    w[i.mouthPucker] = 0.11;
    w[i.mouthFunnel] = 0.02;
    w[i.mouthShrugUpper] = 0.24;
    return frame;
  }

  it.each([
    { name: 'portrait', options: portrait, vowelJaw: 0.56 },
    { name: 'Explorer', options: {}, vowelJaw: 0.18 },
    { name: 'Neko', options: { supportsCatExtras: true }, vowelJaw: 0.18 },
  ])('seals voiced and quiet stops between open vowels on $name', ({ options, vowelJaw }) => {
    const driver = new TutorFaceDriver(options);
    const vowel = audio('neural', 0.18);
    vowel.weights[ARKIT_INDEX.mouthClose] = 0.016;
    const before = driver.update({ dt: 0, speech: vowel }).weights;
    expect(before.jawOpen).toBeCloseTo(vowelJaw, 2);
    expect(before.mouthClose).toBeLessThan(0.02);
    for (const speech of [
      lam(0.020, 0.075, 0.03), // quiet stop
      lam(0.063, 0.114, 0.61, 0.62), // voiced crest with very little press
      lam(9 / 255, 15 / 255, 0.60, 0.16, 4 / 255), // weak close with bilateral press
    ]) {
      const original = speech.weights.slice();
      const w = driver.update({ dt, speech }).weights;
      expect(speech.weights).toEqual(original);
      expect(w.mouthClose).toBeGreaterThanOrEqual(0.75);
      expect(w.mouthPressLeft).toBeGreaterThanOrEqual(0.34);
      expect(w.mouthPressRight).toBeGreaterThanOrEqual(0.34);
      for (const name of ['jawOpen', 'mouthLowerDownLeft', 'mouthLowerDownRight', 'mouthUpperUpLeft',
        'mouthUpperUpRight', 'mouthFunnel', 'mouthPucker', 'tongueOut'] as const) expect(w[name]).toBe(0);
      if (driver.supportsCatExtras) {
        expect(w.mouthSmileLeft).toBe(0);
        expect(w.mouthSmileRight).toBe(0);
        expect(w.mouthShrugUpper).toBe(0);
      } else expect(w.mouthSmileLeft).toBeGreaterThan(0);

      for (let i = 0; i < 4; i++) {
        const next = driver.update({ dt, speech: vowel }).weights;
        expect(next.jawOpen).toBeGreaterThan(vowelJaw * (i ? 0.85 : 0.6));
        expect(next.mouthClose).toBeLessThan(i ? 0.15 : 0.4);
        expect(next.mouthSmileLeft).toBeGreaterThan(0);
      }
      const sustained = driver.update({ dt, speech: vowel }).weights;
      expect(sustained.jawOpen).toBeCloseTo(vowelJaw, 2);
      expect(sustained.mouthClose).toBeLessThan(0.025);
    }
  });

  it.each([
    { name: 'Neko', cat: true, jaw: 0.0931, close: 0.1744, lower: 0.188, upper: 0.008, pucker: 0.145 },
    { name: 'Explorer', cat: false, jaw: 0.1074, close: 0.1639, lower: 0.264, upper: 0.010, pucker: 0.191 },
  ])('seals a pre-scaled voiced packet during a $name reaction', ({ cat, jaw, close, lower, upper, pucker }) => {
    const driver = new TutorFaceDriver({ supportsCatExtras: cat });
    driver.triggerReaction('pout_puff');
    driver.update({ dt: 0.22, speech: audio('neural', 0.34) });
    const speech = lam(jaw, close, 0.61, lower, 1 / 255);
    speech.weights[ARKIT_INDEX.mouthPucker] = pucker;
    speech.weights[ARKIT_INDEX.mouthUpperUpLeft] = speech.weights[ARKIT_INDEX.mouthUpperUpRight] = upper;
    const w = driver.update({ dt, speech }).weights;
    expect(w.jawOpen).toBe(0);
    expect(w.mouthClose).toBeCloseTo(0.9);
    expect(w.mouthShrugUpper).toBe(0);
    expect(w.browDownLeft).toBeGreaterThan(0.15);
    if (cat) {
      expect(w.noseSneerLeft).toBeLessThanOrEqual(0.1);
      expect(w.noseSneerRight).toBeLessThanOrEqual(0.1);
      expect(w.cheekPuff).toBeGreaterThan(0.4);
    }
  });

  it.each([
    { packet: 'interpolated', start: 0.058, close: 0.0576 },
    { packet: 'quantized', start: 16 / 255, close: 15 / 255 },
  ])('catches a bilateral press on a $packet packet just past the crest at 24 Hz', ({ start, close }) => {
    const driver = new TutorFaceDriver(portrait);
    const sample = (speech: ReturnType<typeof lam>) => driver.update({ dt: 1 / 24, speech }).weights;
    expect(sample(lam(0.038, start, 0.57, 0.16, 0.0149)).jawOpen).toBeGreaterThan(0);
    expect(sample(lam(0.024, close, 0.56, 0.205, 0.024)).jawOpen).toBe(0);
    expect(sample(lam(0.024, 0.057, 0.90, 0.205, 0.024)).jawOpen).toBeGreaterThan(0);
  });

  it('keeps rounded vowels open even with a small jaw and a rising close', () => {
    // Other LAM speech, in 8-bit units. The lips protrude on "two", "you" and "quarter".
    for (const samples of [
      [[5, 19, 30, 4, 12, 0.09], [5, 20, 33, 5, 12, 0.26], [4, 21, 36, 6, 12, 0.39]],
      [[10, 15, 36, 3, 10, 0.56], [8, 16, 38, 5, 7, 0.48], [7, 17, 44, 7, 8, 0.68]],
      [[7, 17, 61, 6, 14, 0.30], [7, 19, 61, 6, 12, 0.21], [8, 20, 58, 5, 14, 0.25]],
    ] as const) {
      const driver = new TutorFaceDriver(portrait);
      for (const [jaw, close, pucker, funnel, upper, energy] of samples) {
        const frame = lam(jaw / 255, close / 255, energy);
        const w = frame.weights, i = ARKIT_INDEX;
        w[i.mouthPucker] = pucker / 255;
        w[i.mouthFunnel] = funnel / 255;
        w[i.mouthUpperUpLeft] = w[i.mouthUpperUpRight] = upper / 255;
        const pose = driver.update({ dt, speech: frame });
        expect(pose.weights.mouthPucker).toBeGreaterThan(0.3);
        expect(pose.weights.mouthClose).toBeLessThan(0.12);
      }
    }
  });

  it('releases on a burst even at a high close/jaw ratio and re-arms on a new crest', () => {
    const driver = new TutorFaceDriver(portrait);
    const speech = lam(0.02, 0, 0);
    // Reuse one supplier buffer through two adjacent closures and their vowel releases.
    const samples = [
      [0.03, 0.075], [0.07, 0.086], [0.67, 0.082], [0.70, 0.075], [0.68, 0.063],
      [0.40, 0.075], [0.22, 0.090], [0.03, 0.078], [0.08, 0.055], [0.40, 0.047],
    ] as const;
    const seals = samples.map(([energy, close]) => {
      speech.energy = energy;
      speech.weights[ARKIT_INDEX.mouthClose] = close;
      return driver.update({ dt, speech }).weights.mouthClose >= 0.75;
    });
    expect(seals).toEqual([true, true, false, false, false, false, true, true, false, false]);
  });

  it.each([30, 60, 120])('limits one sustained crest to 100 ms at %i Hz', hz => {
    const driver = new TutorFaceDriver();
    const speech = lam(0.03, 0.1, 0.5);
    for (let i = 0; i < hz / 2; i++) {
      const w = driver.update({ dt: 1 / hz, speech }).weights;
      expect(w.jawOpen === 0).toBe(i < hz / 10);
    }
  });

  it('counts successive uneased packets but freezes a seal while paused', () => {
    const driver = new TutorFaceDriver();
    const speech = lam(0.03, 0.1, 0.5);
    expect(driver.update({ dt: 0, speech }).weights.jawOpen).toBe(0);
    expect(driver.update({ dt: 1, speech, paused: true }).weights.jawOpen).toBe(0);
    expect(driver.update({ dt: 0, speech }).weights.jawOpen).toBe(0);
    expect(driver.update({ dt: 0, speech }).weights.jawOpen).toBe(0);
    expect(driver.update({ dt: 0, speech }).weights.jawOpen).toBeGreaterThan(0);
  });

  it('rejects a wide jaw, a weak close at rest and DSP even when the energy dips', () => {
    const driver = new TutorFaceDriver(portrait);
    const stop = lam(0.02, 0.085, 0.05);
    const oneSided = lam(0.036, 0.059, 0.6, 0.24, 0.04);
    oneSided.weights[ARKIT_INDEX.mouthPressRight] = 0;
    for (const speech of [
      lam(0.098, 0.129, 0.1), lam(0.004, 0.012, 0), oneSided,
      lam(0.039, 0.075, 0.2, 0.32), // upper lip is still lifted approaching a stop
      { ...stop, source: 'dsp' as const },
    ]) {
      const w = driver.update({ dt: 0.25, speech }).weights;
      expect(w.mouthClose).toBeLessThan(0.2);
      expect(w.mouthLowerDownLeft).toBeGreaterThan(0.05);
    }
    const dsp = driver.update({ dt: 0, speech: { ...stop, source: 'dsp' } });
    expect(dsp.weights.jawOpen).toBeCloseTo(0.02);
    expect(dsp.weights.mouthClose).toBeCloseTo(0.085);
    const cat = new TutorFaceDriver({ supportsCatExtras: true });
    const aligned = cat.update({ dt: 0, speech: { ...stop, source: 'dsp' }, bilabialContact: 1 }).weights;
    expect(aligned.jawOpen).toBe(0);
    expect(aligned.mouthSmileLeft).toBeGreaterThan(0.2);
    expect(aligned.mouthShrugUpper).toBeCloseTo(0.24);
  });

  it('takes the stronger of explicit and inferred contact and resets on silence, mute or DSP', () => {
    const driver = new TutorFaceDriver();
    const stop = lam(0.02, 0.085, 0.05);
    const vowel = audio('neural', 0.18);
    expect(driver.update({ dt: 0, speech: vowel, bilabialContact: 0.5 }).weights.jawOpen).toBeCloseTo(0.09);
    expect(driver.update({ dt, speech: vowel, bilabialContact: 2 }).weights.jawOpen).toBe(0);
    for (const reset of [
      { speech: null }, { speech: { ...stop, speaking: false, energy: 0 } },
      { speech: stop, muted: true, paused: true }, { speech: audio('dsp', 0.2) },
    ]) {
      expect(driver.update({ dt, speech: stop, bilabialContact: 0.2 }).weights.mouthClose).toBeCloseTo(0.9);
      expect(driver.update({ dt: 0.2, speech: stop }).weights.jawOpen).toBeGreaterThan(0);
      expect(driver.update({ dt: 0.25, ...reset }).weights.mouthClose).toBeLessThan(0.2);
    }
    expect(driver.update({ dt, speech: stop }).weights.mouthClose).toBeCloseTo(0.9);
  });
});

describe('binocular gaze, tracking and rig application', () => {
  it('projects OpenXR, respects each eye and splits the head quaternion without inventing a second gaze', () => {
    const frame = tracked();
    frame.openxr63[24] = 0.63;
    frame.openxr63[16] = 0.4; // left eye looks out, superseding the yaw fallback on this axis only
    frame.openxr63[12] = 0.25;
    frame.tongue.out = 0.23;
    frame.gaze = { leftYawRad: -0.15, leftPitchRad: 0.24, rightYawRad: -0.12, rightPitchRad: -0.18 };
    new Quaternion().setFromEuler(new Euler(0.17, -0.35, 0.12, 'YXZ')).toArray(frame.head.rotationQuat);
    const before = structuredClone(frame);
    const driver = new TutorFaceDriver();
    const pose = driver.update({ dt: 0, trackedFrame: frame });
    expect(frame).toEqual(before);
    expect(pose.weights.jawOpen).toBeCloseTo(0.63);
    expect(pose.weights.tongueOut).toBeCloseTo(0.23);
    expect(pose.weights.eyeLookOutLeft).toBeCloseTo(0.4 * 0.75);
    expect(pose.weights.eyeLookInLeft).toBe(0);
    expect(pose.leftEyeYawRad).toBeCloseTo(0.4 * 0.75 * 0.55);
    expect(pose.leftEyePitchRad).toBeCloseTo(0.24 * 0.75);
    expect(pose.rightEyeYawRad).toBeCloseTo(-0.12);
    expect(pose.rightEyePitchRad).toBeCloseTo(-0.18);
    expect(pose.headYawRad + pose.neckYawRad).toBeCloseTo(-0.35);
    expect(pose.headPitchRad + pose.neckPitchRad).toBeCloseTo(0.17);
    expect(pose.headRollRad).toBeCloseTo(0.12);
    const override = driver.update({ dt: 0, trackedFrame: frame, gazeY: 0 });
    expect(override.leftEyePitchRad).toBe(0);
    expect(override.rightEyePitchRad).toBe(0);
    expect(override.rightEyeYawRad).toBeCloseTo(-0.12);
  });

  it('seals each lid after smoothing and raw overrides, without losing a cheek smile or moving the neck', () => {
    const driver = new TutorFaceDriver();
    const fixate = { dt: 0, gazeX: 0.8, gazeY: -0.5, reducedMotion: true };
    const initial = structuredClone(driver.update(fixate));
    expect(initial.weights.eyeLookOutLeft).toBe(0.8);
    driver.setDebugOverride({
      eyeBlinkLeft: 1, eyeSquintLeft: 0.9, eyeWideLeft: 1, cheekSquintLeft: 0.6,
      eyeLookInLeft: 0.2, eyeLookUpLeft: 0.1, eyeBlinkRight: 0.5,
    });
    const closed = driver.update({ ...fixate, dt: 1 / 60 });
    for (const name of ['eyeLookUpLeft', 'eyeLookDownLeft', 'eyeLookInLeft', 'eyeLookOutLeft',
      'eyeSquintLeft', 'eyeWideLeft'] as const) expect(closed.weights[name]).toBe(0);
    expect(closed.weights.cheekSquintLeft).toBe(0.6);
    expect(closed.eyeBlinkLeft).toBe(1);
    expect(closed.leftEyeYawRad).toBe(0);
    expect(closed.leftEyePitchRad).toBe(0);
    expect(closed.rightEyeYawRad).toBeCloseTo(initial.rightEyeYawRad * 0.5);
    expect(closed.rightEyePitchRad).toBeCloseTo(initial.rightEyePitchRad * 0.5);
    expect(closed.neckYawRad).toBe(initial.neckYawRad);
    expect(driver.update({ dt: 0, paused: true }).weights.eyeLookDownRight).toBe(0.25);
    driver.setDebugOverride(null);
    const frame = tracked();
    frame.openxr63[12] = 1;
    const trackedBlink = driver.update({ ...fixate, dt: 1 / 60, trackedFrame: frame });
    expect(trackedBlink.weights.eyeLookOutLeft).toBe(0);
    expect(trackedBlink.weights.eyeLookDownLeft).toBe(0);
    expect(trackedBlink.weights.eyeLookInRight).toBe(0.8);
  });

  it('has seeded complete blinks, occasional doubles and eye-only saccades that respect reduced motion', () => {
    function sample(seed: number, reducedMotion = false) {
      const driver = new TutorFaceDriver({ seed });
      const closures: number[] = [];
      let last = 0, saccade = 0, headMotion = 0;
      for (let i = 0; i < 90 * 30; i++) {
        const p = driver.update({ dt: 1 / 30, timeSec: i / 30, reducedMotion });
        if (p.eyeBlinkLeft === 1 && last < 1) closures.push(i);
        last = p.eyeBlinkLeft;
        saccade = Math.max(saccade, Math.abs(p.leftEyeYawRad));
        headMotion = Math.max(headMotion, Math.abs(p.headYawRad), Math.abs(p.neckYawRad));
      }
      return { closures, saccade, headMotion };
    }
    const a = sample(7);
    expect(sample(7)).toEqual(a);
    expect(sample(9).closures).not.toEqual(a.closures);
    expect(a.closures.length).toBeGreaterThan(22);
    expect(a.closures.some((i, j) => j > 0 && i - a.closures[j - 1]! < 12)).toBe(true);
    expect(a.saccade).toBeGreaterThan(0.01);
    expect(a.saccade).toBeLessThan(0.04);
    expect(a.headMotion).toBe(0);
    const reduced = sample(7, true);
    expect(reduced.saccade).toBe(0);
    expect(reduced.closures.length).toBeLessThan(a.closures.length);
  });

  it('writes partial and complete meshes and applies additive local rotations around nonidentity rest poses', () => {
    const driver = new TutorFaceDriver({ supportsCatExtras: true });
    const neck = new Bone(), head = new Bone(), leftEye = new Bone(), rightEye = new Bone();
    neck.add(head);
    head.add(leftEye, rightEye);
    head.quaternion.setFromAxisAngle(new Vector3(0, 0, 1), 0.28);
    neck.quaternion.setFromAxisAngle(new Vector3(1, 0, 0), -0.14);
    const restHead = head.quaternion.clone(), restNeck = neck.quaternion.clone();
    const partial = new Float32Array([0, 0, 0.77]);
    const all = new Array<number>(ALL_AVATAR_MORPHS.length).fill(0);
    const rig = {
      neck, head, leftEye, rightEye,
      leftEyeMaterial: { uBlinkAmount: { value: 0 } }, rightEyeMaterial: { uBlinkAmount: { value: 0 } },
      meshes: [
        {}, { morphTargetInfluences: [] },
        { morphTargetDictionary: { eyeBlinkLeft: 0, jawOpen: 1, tailWagLeft: 9, earFlatten: -1 },
          morphTargetInfluences: partial },
        { morphTargetDictionary: Object.fromEntries(ALL_AVATAR_MORPHS.map((n, i) => [n, i])),
          morphTargetInfluences: all },
      ],
    };
    driver.captureRestPose({ head });
    head.quaternion.identity();
    driver.setDebugOverride({ eyeBlinkLeft: 0.25, eyeBlinkRight: 0.5, jawOpen: 0.3, earFlatten: 0.8 });
    driver.triggerReaction('curious_tilt');
    const p = driver.update({ dt: 0.3, gazeX: 0.6, gazeY: 0.5, reducedMotion: true });
    expect(p.headYawRad).toBeGreaterThan(p.neckYawRad);
    expect(p.neckYawRad).toBeGreaterThan(0);
    expect(p.neckPitchRad).toBeLessThan(0);
    expect(p.headPitchRad).toBeLessThan(p.neckPitchRad);
    expect(p.leftEyeYawRad).toBeGreaterThan(p.rightEyeYawRad);
    expect(p.rightEyePitchRad).toBeGreaterThan(0);
    for (let i = 0; i < 100; i++) driver.applyToRig(rig);
    expect(all).toEqual(ALL_AVATAR_MORPHS.map(n => p.weights[n]));
    expect(partial).toEqual(new Float32Array([0.25, 0.3, 0.77]));
    expect(rig.leftEyeMaterial.uBlinkAmount.value).toBe(0.25);
    expect(rig.rightEyeMaterial.uBlinkAmount.value).toBe(0.5);
    const delta = (x: number, y: number, z = 0) => new Quaternion().setFromEuler(new Euler(x, y, z, 'YXZ'));
    expect(head.quaternion.angleTo(restHead.clone().multiply(delta(p.headPitchRad, p.headYawRad, p.headRollRad))))
      .toBeLessThan(1e-6);
    expect(neck.quaternion.angleTo(restNeck.clone().multiply(delta(p.neckPitchRad, p.neckYawRad)))).toBeLessThan(1e-6);
    expect(leftEye.quaternion.angleTo(delta(-p.leftEyePitchRad, p.leftEyeYawRad))).toBeLessThan(1e-6);
    expect(rightEye.quaternion.angleTo(delta(-p.rightEyePitchRad, p.rightEyeYawRad))).toBeLessThan(1e-6);
    driver.clearReaction();
    driver.setDebugOverride(null);
    driver.update({ dt: 0, reducedMotion: true });
    driver.applyToRig({ head, neck });
    expect(head.quaternion.angleTo(restHead)).toBeLessThan(1e-6);
    expect(neck.quaternion.angleTo(restNeck)).toBeLessThan(1e-6);
  });
});

describe('calm resting smile and companion inspection parity', () => {
  it('softens calm resting smile on realistic-female-v1/lam-int8 without changing stylized Neko or Explorer warmth', () => {
    const realistic = new TutorFaceDriver({
      supportsCatExtras: false,
      speechProfile: 'realistic-female-v1/lam-int8',
    });
    const explorer = new TutorFaceDriver({ supportsCatExtras: false });
    const neko = new TutorFaceDriver({ supportsCatExtras: true });

    const rIdle = realistic.update({ dt: 0, stress: 0, reducedMotion: true });
    const eIdle = explorer.update({ dt: 0, stress: 0, reducedMotion: true });
    const nIdle = neko.update({ dt: 0, stress: 0, reducedMotion: true });

    expect(rIdle.weights.mouthSmileLeft).toBeCloseTo(0.045, 6);
    expect(rIdle.weights.mouthSmileRight).toBeCloseTo(0.045, 6);
    expect(rIdle.weights.mouthDimpleLeft).toBeCloseTo(0.04, 6);
    expect(rIdle.weights.mouthDimpleRight).toBeCloseTo(0.04, 6);

    expect(eIdle.weights.mouthSmileLeft).toBeCloseTo(0.143, 6);
    expect(eIdle.weights.mouthSmileRight).toBeCloseTo(0.143, 6);
    expect(eIdle.weights.mouthDimpleLeft).toBeCloseTo(0.11, 6);
    expect(eIdle.weights.mouthDimpleRight).toBeCloseTo(0.11, 6);

    expect(nIdle.weights.mouthSmileLeft).toBeCloseTo(0.26, 6);
    expect(nIdle.weights.mouthSmileRight).toBeCloseTo(0.26, 6);
    expect(nIdle.weights.mouthDimpleLeft).toBeCloseTo(0.20, 6);
    expect(nIdle.weights.mouthDimpleRight).toBeCloseTo(0.20, 6);

    const rStressed = realistic.update({ dt: 0, stress: 0.35, reducedMotion: true });
    expect(rStressed.weights.mouthSmileLeft).toBe(0);
    expect(rStressed.weights.mouthDimpleLeft).toBe(0);
  });

  it('exposes inspect() matching CompanionFaceRig inspection fields for 3D Plaza retirement', () => {
    const driver = new TutorFaceDriver({ supportsCatExtras: true, suppressWorldBeats: false });
    driver.triggerReaction('wink_blep');
    driver.update({ dt: 0.22, timeSec: 1.0, stress: 0, catastrophe: false, activity: 'idle', reducedMotion: true });
    const state = driver.inspect();
    expect(state.activeReaction).toBe('wink_blep');
    expect(state.speechSource).toBe('none');
    expect(state.neuralBlend).toBe(0);
    expect(state.headRollRad).toBeLessThan(-0.1);
    expect(state.pawCurl).toBeGreaterThan(0.5);
    expect(state.activeWeights.eyeBlinkRight).toBe(1);
    expect(state.activeWeights.tongueOut).toBeGreaterThan(0.7);
    expect(state.activeWeights.earTwitchRight).toBeGreaterThan(0.7);
    expect(Object.values(state.activeWeights).every(v => v > 0.01)).toBe(true);
    expect(state.availableReactions).toEqual(expect.arrayContaining([
      'cat_smile', 'purr_happy', 'wink_blep', 'curious_tilt', 'ear_perk',
      'thinking', 'pout_puff', 'startled_flinch', 'alarmed_sky', 'relieved_sigh', 'encourage',
    ]));
  });
});
