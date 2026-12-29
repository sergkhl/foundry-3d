import { describe, expect, it } from 'vitest';
import { Bone, Euler, Quaternion, Vector3 } from 'three/webgpu';
import { ALL_AVATAR_MORPHS, ARKIT_COUNT, ARKIT_INDEX, STYLIZED_EXTRA_MORPHS } from '../arkitNames.js';
import { createEmptyAudioFaceFrame } from '../audioFaceDsp.js';
import { NeuralBilabialDetector } from '../neuralBilabialDetector.js';
import { NeuralFaceClient } from '../neuralFaceClient.js';
import { OPENXR_COUNT, type UnifiedFaceFrame } from '../unifiedFaceFrame.js';
import {
  TUTOR_REACTIONS, TUTOR_REACTION_IDS, TutorFaceDriver, effectiveMouthAperture,
  type TutorReactionId,
} from '../tutorFaceDriver.js';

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
    const listening = driver.update({ dt: 0.25, activity: 'listen', reducedMotion: true });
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
  it('honors the client handoff on reused buffers while enforcing the rig-aware aperture ceiling', () => {
    const driver = new TutorFaceDriver({ speechProfile: 'realistic-female-v1/lam-int8' });
    const frame = audio('dsp', 0.8);
    frame.weights[ARKIT_INDEX.mouthFunnel] = 0.6;
    const sample = () => driver.update({ dt: 0, speech: frame, reducedMotion: true });
    // Over-open external DSP packet is cleanly clamped to <= 0.55 effective aperture and <= 0.38 funnel.
    const first = sample();
    expect(effectiveMouthAperture(first.weights, 'realistic-female-v1/lam-int8')).toBeLessThanOrEqual(0.55 + 1e-6);
    expect(first.weights.mouthFunnel).toBeLessThanOrEqual(0.38 + 1e-6);
    expect(first.neuralBlend).toBe(0);

    frame.source = 'neural';
    frame.calibration = 'full-scale';
    frame.neuralBlend = 0.5;
    frame.weights[ARKIT_INDEX.jawOpen] = 0.3;
    frame.weights[ARKIT_INDEX.mouthPucker] = 0.2;
    frame.weights[ARKIT_INDEX.mouthFunnel] = 0.15;
    frame.weights[ARKIT_INDEX.eyeBlinkRight] = 1;
    const mid = sample();
    expect(mid.neuralBlend).toBe(0.5);
    expect(mid.speechSource).toBe('neural');
    expect(mid.weights.jawOpen).toBeCloseTo(0.3);
    expect(mid.weights.mouthFunnel).toBeCloseTo(0.15);
    expect(mid.weights.mouthPucker).toBeCloseTo(0.2);
    expect(mid.eyeBlinkRight).toBe(0);
    frame.source = 'dsp';
    frame.neuralBlend = undefined;
    frame.weights[ARKIT_INDEX.jawOpen] = 0.18;
    expect(sample().neuralBlend).toBe(0);
    expect(sample().weights.jawOpen).toBeCloseTo(0.18);
  });

  it('drops stale speech smoothly over 130 ms and resets snapshots on mute, silent frames and missing packets', () => {
    const driver = new TutorFaceDriver();
    const neural = audio('neural', 0.42);
    neural.calibration = 'full-scale';
    neural.weights[ARKIT_INDEX.tongueOut] = 0.42;
    const dsp = audio('dsp', 0.2);
    driver.update({ dt: 0.3, speech: dsp });
    driver.update({ dt: 0.25, speech: neural });
    for (const input of [
      { muted: true, speech: neural },
      { speech: { ...neural, speaking: false, energy: 0 } },
      { speech: { ...neural, source: 'none' as const } },
      { speech: null },
    ]) {
      const releasing = driver.update({ dt: 1 / 60, reducedMotion: true, ...input });
      const releaseJaw = releasing.weights.jawOpen;
      expect(releasing.speechSource).toBe('none');
      expect(releasing.neuralBlend).toBe(0);
      expect(releaseJaw).toBeGreaterThan(0);
      expect(releaseJaw).toBeLessThan(0.42);
      const midRelease = driver.update({ dt: 0.055, reducedMotion: true, ...input });
      expect(midRelease.weights.jawOpen).toBeGreaterThan(0);
      expect(midRelease.weights.jawOpen).toBeLessThan(releaseJaw);
      const closed = driver.update({ dt: 0.070, reducedMotion: true, ...input });
      expect(closed.weights.jawOpen).toBe(0);
      expect(closed.weights.tongueOut).toBe(0);
      const next = driver.update({ dt: 0.30, speech: neural });
      expect(next.neuralBlend).toBe(1);
      expect(next.weights.jawOpen).toBeGreaterThan(0.35);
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
    const pose = cat.update({ dt: 0.3, speech: audio('dsp', 0.44) });
    expect(pose.weights.cheekPuff).toBeLessThan(0.35);
    expect(pose.weights.mouthFrownLeft).toBeGreaterThan(0.2);
    expect(pose.weights.browInnerUp).toBeGreaterThan(0.08);
    const human = new TutorFaceDriver();
    human.triggerReaction('wink_blep');
    const wink = human.update({ dt: 0.22, speech: audio('neural', 0.42) });
    expect(wink.weights.mouthSmileLeft).toBeGreaterThan(wink.weights.mouthSmileRight);
    expect(wink.eyeBlinkRight).toBe(1);
  });

  it('closes a frozen vowel on mute while preserving the pose and resets before the next utterance', () => {
    const driver = new TutorFaceDriver({ supportsCatExtras: true });
    driver.triggerReaction('wink_blep');
    const speech = audio('neural', 0.42);
    speech.calibration = 'full-scale';
    speech.weights[ARKIT_INDEX.mouthFunnel] = 0.20;
    speech.weights[ARKIT_INDEX.mouthLowerDownLeft] = 0.20;
    const pose = structuredClone(driver.update({ dt: 0.35, speech, reducedMotion: true }));
    expect(pose.weights.jawOpen).toBeGreaterThan(0.35);
    const muted = driver.update({ dt: 0.5, paused: true, speech, muted: true });
    expect(muted.headRollRad).toBe(pose.headRollRad);
    expect(muted.eyeBlinkRight).toBe(pose.eyeBlinkRight);
    expect(muted.speechSource).toBe('none');
    expect(muted.neuralBlend).toBe(0);
    expect(muted.weights.jawOpen).toBe(0);
    expect(muted.weights.mouthFunnel).toBe(0);
    expect(muted.weights.mouthLowerDownLeft).toBe(0);
    expect(muted.weights.tongueOut).toBe(0);
    expect(driver.update({ dt: 1 / 60, speech: null, reducedMotion: true }).weights.jawOpen).toBe(0);
    expect(driver.update({ dt: 1 / 60, speech: audio('dsp', 0.25) }).neuralBlend).toBe(0);
  });
});

describe('soft continuous neural bilabial detector and pre-dynamics closure', () => {
  const dt60 = 1 / 60;
  const dt30 = 1 / 30;

  function lam(jaw: number, close: number, energy: number, lower = 0.43, press = 0.008) {
    const frame = audio('neural', jaw);
    frame.calibration = 'raw-lam-int8';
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

  it('emits a soft continuous closure ramp (~32 ms attack, ~46 ms release) instead of binary 0/1 snaps', () => {
    const detector = new NeuralBilabialDetector();
    const vowel = audio('neural', 0.18);
    vowel.calibration = 'raw-lam-int8';
    vowel.weights[ARKIT_INDEX.mouthClose] = 0.016;
    expect(detector.sample(vowel, dt60)).toBe(0);

    const stop = lam(0.020, 0.085, 0.03);
    // Attack at 60 Hz: first tick rises smoothly into intermediate range (not binary 1.0 snap).
    const a1 = detector.sample(stop, dt60);
    const a2 = detector.sample(stop, dt60);
    expect(a1).toBeGreaterThan(0.25);
    expect(a1).toBeLessThan(0.85);
    expect(a2).toBeGreaterThan(a1);
    expect(a2).toBeCloseTo(1, 2);

    // Release on vowel burst: decays smoothly over ~46 ms (not binary 0 snap).
    const r1 = detector.sample(vowel, dt60);
    const r2 = detector.sample(vowel, dt60);
    const r3 = detector.sample(vowel, dt60);
    expect(r1).toBeGreaterThan(0.45);
    expect(r1).toBeLessThan(0.95);
    expect(r2).toBeGreaterThan(0.05);
    expect(r2).toBeLessThan(r1);
    expect(r3).toBe(0);
  });

  it('keeps rounded vowels open, releases on burst, limits crests to 100 ms, and ignores DSP / full-scale', () => {
    // Rounded vowels must NOT trigger bilabial closure.
    for (const samples of [
      [[5, 19, 30, 4, 12, 0.09], [5, 20, 33, 5, 12, 0.26], [4, 21, 36, 6, 12, 0.39]],
      [[10, 15, 36, 3, 10, 0.56], [8, 16, 38, 5, 7, 0.48], [7, 17, 44, 7, 8, 0.68]],
      [[7, 17, 61, 6, 14, 0.30], [7, 19, 61, 6, 12, 0.21], [8, 20, 58, 5, 14, 0.25]],
    ] as const) {
      const detector = new NeuralBilabialDetector();
      for (const [jaw, close, pucker, funnel, upper, energy] of samples) {
        const frame = lam(jaw / 255, close / 255, energy);
        const w = frame.weights, i = ARKIT_INDEX;
        w[i.mouthPucker] = pucker / 255;
        w[i.mouthFunnel] = funnel / 255;
        w[i.mouthUpperUpLeft] = w[i.mouthUpperUpRight] = upper / 255;
        expect(detector.sample(frame, dt30)).toBe(0);
      }
    }

    // Release on burst and re-arm on a new crest.
    const detector = new NeuralBilabialDetector();
    const stop = lam(0.02, 0.075, 0.03);
    expect(detector.sample(stop, dt30)).toBeGreaterThan(0.9);
    const burst = lam(0.02, 0.070, 0.67);
    const release1 = detector.sample(burst, dt30);
    const release2 = detector.sample(burst, dt30);
    expect(release1).toBeLessThan(0.5);
    expect(release2).toBe(0);

    // Sustained crest expires after ~100 ms and ramps cleanly down to 0.
    const sustained = new NeuralBilabialDetector();
    const held = lam(0.03, 0.1, 0.5);
    let peaked = false;
    for (let i = 0; i < 20; i++) {
      const c = sustained.sample(held, dt60);
      if (c > 0.9) peaked = true;
      if (i >= 12) expect(c).toBe(0);
    }
    expect(peaked).toBe(true);

    // Non-raw packets (DSP or full-scale) always return 0.
    expect(detector.sample({ ...stop, source: 'dsp' }, dt30)).toBe(0);
    expect(detector.sample({ ...stop, calibration: 'full-scale' }, dt30)).toBe(0);
  });

  it('isolates LAM bilabial closure in NeuralFaceClient and feeds explicit bilabialContact pre-dynamics in TutorFaceDriver', () => {
    // Raw LAM sequence streamed through NeuralFaceClient -> TutorFaceDriver seals smoothly without snapping.
    const client = new NeuralFaceClient({ speechProfile: 'realistic-female-v1/lam-int8' });
    const driver = new TutorFaceDriver({ speechProfile: 'realistic-female-v1/lam-int8' });
    const frames = new Float32Array(ARKIT_COUNT * 7);
    const set = (idx: number, f: ReturnType<typeof lam>) => frames.set(f.weights, idx * ARKIT_COUNT);
    const vowel = audio('neural', 0.18);
    vowel.weights[ARKIT_INDEX.mouthClose] = 0.016;
    const stop = lam(0.020, 0.085, 0.04);
    set(0, vowel);
    set(1, vowel);
    set(2, stop);
    set(3, stop);
    set(4, stop);
    set(5, vowel);
    set(6, vowel);
    client.injectFloatFrames('t', 0, frames, { fps: 30, calibration: 'lam-int8' });

    let maxClose = 0, minStopJaw = 1;
    for (let i = 0; i < 14; i++) {
      const speech = client.sampleAt(i * 400);
      const w = driver.update({ dt: dt60, speech, reducedMotion: true }).weights;
      if (i >= 4 && i <= 10) {
        maxClose = Math.max(maxClose, w.mouthClose);
        minStopJaw = Math.min(minStopJaw, w.jawOpen);
      }
    }
    expect(maxClose).toBeGreaterThan(0.50);
    expect(minStopJaw).toBeLessThan(0.08);

    // Explicit input.bilabialContact feeds BEFORE ArticulatorDynamics (exact on dt=0, smooth spring on dt>0).
    const explicitDriver = new TutorFaceDriver();
    const v = audio('dsp', 0.30);
    expect(explicitDriver.update({ dt: 0, speech: v, bilabialContact: 0.5 }).weights.jawOpen).toBeCloseTo(0.15, 5);
    const closing = explicitDriver.update({ dt: dt60, speech: v, bilabialContact: 1 }).weights;
    // Smooth spring approach (no 0 ms post-spring snap to 0!).
    expect(closing.jawOpen).toBeGreaterThan(0.08);
    expect(closing.jawOpen).toBeLessThan(0.15);
    for (let i = 0; i < 12; i++) explicitDriver.update({ dt: dt60, speech: v, bilabialContact: 1 });
    expect(explicitDriver.update({ dt: dt60, speech: v, bilabialContact: 1 }).weights.jawOpen).toBeLessThan(0.02);
  });
});

describe('binocular gaze, vergence, blink eye stability, tracking and rig application', () => {
  it('projects OpenXR, keeps eyeball rotations steady during partial blink, and skips vergence on tracked gaze', () => {
    const frame = tracked();
    frame.openxr63[24] = 0.63;
    frame.openxr63[16] = 0.4; // left eye looks out, superseding the yaw fallback on this axis only
    frame.openxr63[12] = 0.25; // left eye partial blink
    frame.tongue.out = 0.23;
    frame.gaze = { leftYawRad: -0.15, leftPitchRad: 0.24, rightYawRad: -0.12, rightPitchRad: -0.18 };
    new Quaternion().setFromEuler(new Euler(0.17, -0.35, 0.12, 'YXZ')).toArray(frame.head.rotationQuat);
    const before = structuredClone(frame);
    const driver = new TutorFaceDriver();
    const pose = driver.update({ dt: 0, trackedFrame: frame });
    expect(frame).toEqual(before);
    expect(pose.weights.jawOpen).toBeCloseTo(0.63);
    expect(pose.weights.tongueOut).toBeCloseTo(0.23);
    // Eyelid look-follow morph still attenuates by (1 - eyeBlinkLeft) for tight lid seal:
    expect(pose.weights.eyeLookOutLeft).toBeCloseTo(0.4 * 0.75);
    expect(pose.weights.eyeLookInLeft).toBe(0);
    // Eyeball bone rotations stay STEADY on target (NOT multiplied by 1 - eyeBlinkLeft)!
    expect(pose.leftEyeYawRad).toBeCloseTo(0.4 * 0.55);
    expect(pose.leftEyePitchRad).toBeCloseTo(0.24);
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

  it('seals eyelids tightly during blinks while keeping eyeball rotations steady on target and applying near-camera vergence', () => {
    const driver = new TutorFaceDriver();
    // Forward camera gaze applies ~0.024 rad inward vergence per eye (left negative, right positive).
    const center = driver.update({ dt: 0, gazeX: 0, gazeY: 0, reducedMotion: true });
    expect(center.leftEyeYawRad).toBeCloseTo(-0.024, 5);
    expect(center.rightEyeYawRad).toBeCloseTo(0.024, 5);

    const fixate = { dt: 0, gazeX: 0.8, gazeY: -0.5, reducedMotion: true };
    const initial = structuredClone(driver.update(fixate));
    expect(initial.weights.eyeLookOutLeft).toBe(0.8);
    // Vergence scales down smoothly for off-axis gaze.
    const offAxisVergence = (initial.rightEyeYawRad - initial.leftEyeYawRad) * 0.5;
    expect(offAxisVergence).toBeGreaterThan(0.005);
    expect(offAxisVergence).toBeLessThan(0.020);

    driver.setDebugOverride({
      eyeBlinkLeft: 1, eyeSquintLeft: 0.9, eyeWideLeft: 1, cheekSquintLeft: 0.6,
      eyeBlinkRight: 0.5,
    });
    const closed = driver.update({ ...fixate, dt: 1 / 60 });
    // Eyelid morphs seal cleanly to zero on the fully blinked eye:
    for (const name of ['eyeLookUpLeft', 'eyeLookDownLeft', 'eyeLookInLeft', 'eyeLookOutLeft',
      'eyeSquintLeft', 'eyeWideLeft'] as const) expect(closed.weights[name]).toBe(0);
    expect(closed.weights.cheekSquintLeft).toBe(0.6);
    expect(closed.eyeBlinkLeft).toBe(1);
    // Eyeball rotations stay STEADY on target through both full (1.0) and partial (0.5) blinks!
    expect(closed.leftEyeYawRad).toBeCloseTo(initial.leftEyeYawRad, 5);
    expect(closed.leftEyePitchRad).toBeCloseTo(initial.leftEyePitchRad, 5);
    expect(closed.rightEyeYawRad).toBeCloseTo(initial.rightEyeYawRad, 5);
    expect(closed.rightEyePitchRad).toBeCloseTo(initial.rightEyePitchRad, 5);
    expect(closed.neckYawRad).toBe(initial.neckYawRad);
    expect(driver.update({ dt: 0, paused: true }).weights.eyeLookDownRight).toBe(0.25);

    driver.setDebugOverride(null);
    const frame = tracked();
    frame.openxr63[12] = 1;
    const closing = driver.update({ ...fixate, dt: 1 / 60, trackedFrame: frame });
    expect(closing.eyeBlinkLeft).toBeGreaterThan(0);
    expect(closing.eyeBlinkLeft).toBeLessThan(1);
    expect(closing.weights.eyeLookOutLeft).toBeCloseTo(0.8 * (1 - closing.eyeBlinkLeft));
    // Eyeball yaw stays constant during the tracked blink ramp!
    expect(closing.leftEyeYawRad).toBeCloseTo(0.8 * 0.55, 5);
    const trackedBlink = driver.update({ ...fixate, dt: 0.22, trackedFrame: frame });
    expect(trackedBlink.weights.eyeLookOutLeft).toBe(0);
    expect(trackedBlink.weights.eyeLookDownLeft).toBe(0);
    expect(trackedBlink.weights.eyeLookInRight).toBe(0.8);
    expect(trackedBlink.leftEyeYawRad).toBeCloseTo(0.8 * 0.55, 5);
  });

  it('has seeded blinks, occasional doubles and calm bounded idle motion that respects reduced motion', () => {
    function sample(seed: number, reducedMotion = false) {
      const driver = new TutorFaceDriver({ seed });
      const closures: number[] = [];
      let last = 0, minYaw = Infinity, maxYaw = -Infinity, headMotion = 0;
      for (let i = 0; i < 90 * 30; i++) {
        const p = driver.update({ dt: 1 / 30, timeSec: i / 30, reducedMotion });
        if (p.eyeBlinkLeft >= 0.9 && last < 0.9) closures.push(i);
        last = p.eyeBlinkLeft;
        minYaw = Math.min(minYaw, p.leftEyeYawRad);
        maxYaw = Math.max(maxYaw, p.leftEyeYawRad);
        headMotion = Math.max(headMotion, Math.abs(p.headYawRad), Math.abs(p.neckYawRad));
      }
      return { closures, saccadeRange: maxYaw - minYaw, headMotion };
    }
    const a = sample(7);
    expect(sample(7)).toEqual(a);
    expect(sample(9).closures).not.toEqual(a.closures);
    expect(a.closures.length).toBeGreaterThan(15);
    expect(a.closures.length).toBeLessThan(40);
    expect(a.closures.some((i, j) => j > 0 && i - a.closures[j - 1]! < 12)).toBe(true);
    expect(a.saccadeRange).toBeGreaterThan(0.02);
    expect(a.saccadeRange).toBeLessThan(0.12);
    expect(a.headMotion).toBeGreaterThan(0.003);
    expect(a.headMotion).toBeLessThan(0.022);
    const reduced = sample(7, true);
    expect(reduced.saccadeRange).toBe(0);
    expect(reduced.closures).toHaveLength(0);
    expect(reduced.headMotion).toBe(0);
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
    // Near-camera convergence toes left eye negative and right eye positive relative to common gaze.
    expect(p.rightEyeYawRad).toBeGreaterThan(p.leftEyeYawRad);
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
