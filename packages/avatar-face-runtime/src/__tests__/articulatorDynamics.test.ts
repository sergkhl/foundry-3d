import { describe, expect, it } from 'vitest';
import {
  ALL_AVATAR_MORPHS, ARKIT_COUNT, ARKIT_INDEX as I, ARTICULATOR_MAX_SLEW, ARTICULATOR_OMEGA,
  ArticulatorDynamics, NeuralFaceClient, TutorFaceDriver,
  createVisemeFrame, sampleVisemeCues, type ArticulatorChannel,
} from '../index.js';

describe('monotone cubic speech interpolation', () => {
  it('shares the slope across 30 Hz boundaries and stays inside each adjacent pair', () => {
    const client = new NeuralFaceClient();
    const values = [0.05, 0.2, 0.42, 0.45, 0.18, 0.18, 0.44];
    const data = new Float32Array(ARKIT_COUNT * values.length);
    values.forEach((v, i) => data[i * ARKIT_COUNT + I.jawOpen] = v);
    client.injectFloatFrames('test', 0, data, { calibration: 'full-scale' });
    const sample = (position: number) => client.sampleAt(position * 800)!.weights[I.jawOpen]!;
    for (let j = 0; j < values.length - 1; j++) {
      const min = Math.min(values[j]!, values[j + 1]!);
      const max = Math.max(values[j]!, values[j + 1]!);
      for (let i = 0; i < 40; i++) {
        const value = sample(j + i / 40);
        expect(value).toBeGreaterThanOrEqual(min - 1e-6);
        expect(value).toBeLessThanOrEqual(max + 1e-6);
      }
      if (j === 0) continue;
      const h = 0.0005;
      const left = (sample(j) - sample(j - h)) / h;
      const right = (sample(j + h) - sample(j)) / h;
      expect(Math.abs(left - right)).toBeLessThan(0.002);
      if (j === 1) expect(left).toBeCloseTo(2 * 0.15 * 0.22 / 0.37, 3);
      if (j === 3) expect(Math.abs(right)).toBeLessThan(0.001);
    }
    expect(sample(0.25)).not.toBeCloseTo(0.05 + 0.15 / 4, 3);
    expect(client.sampleAt(800 * values.length)).toBeNull();
  });
});

describe('articulator response', () => {
  it('eases both standalone and timed trajectories smoothly with zero 1-frame teleport', () => {
    const step = createVisemeFrame('aa');
    const timed = sampleVisemeCues([{ viseme: 'aa', startSec: 0, endSec: 0.2 }], 0.1);
    const driver = new TutorFaceDriver();
    const tick = () => driver.update({ dt: 1 / 60, speech: step, reducedMotion: true }).weights.jawOpen;
    const first = tick(), second = tick();
    expect(second - first).toBeGreaterThan(first);
    const target = step.weights[I.jawOpen]!;
    expect(first).toBeCloseTo(target * (1 - (1 + ARTICULATOR_OMEGA.jaw / 60) * Math.exp(-ARTICULATOR_OMEGA.jaw / 60)), 6);

    // Timed frames MUST go through the same physically grounded spring — no 88% 1-frame teleport!
    const sampled = new TutorFaceDriver().update({ dt: 1 / 60, speech: timed, reducedMotion: true });
    expect(sampled.weights.jawOpen).toBeCloseTo(first, 5);
    expect(sampled.weights.jawOpen).toBeLessThan(0.15 * target);
  });

  it('matches the analytic critical step for each group, with fast eyelid closure and slower release', () => {
    const bank = new ArticulatorDynamics();
    const expected = (omega: number) => 1 - (1 + 0.04 * omega) * Math.exp(-0.04 * omega);
    for (const [key, omega] of [
      ['jawOpen', ARTICULATOR_OMEGA.jaw],
      ['jawForward', ARTICULATOR_OMEGA.jaw],
      ['mouthClose', ARTICULATOR_OMEGA.lipsFast],
      ['mouthPressLeft', ARTICULATOR_OMEGA.lipsFast],
      ['mouthLowerDownLeft', ARTICULATOR_OMEGA.lipsFast],
      ['mouthPucker', ARTICULATOR_OMEGA.lipsSlow],
      ['mouthFunnel', ARTICULATOR_OMEGA.lipsSlow],
      ['mouthSmileRight', ARTICULATOR_OMEGA.lipsSlow],
      ['tongueOut', ARTICULATOR_OMEGA.tongue],
      ['eyeBlinkLeft', ARTICULATOR_OMEGA.eyelidClose],
      ['browDownRight', ARTICULATOR_OMEGA.upperFace],
      ['cheekPuff', ARTICULATOR_OMEGA.upperFace],
      ['noseSneerRight', ARTICULATOR_OMEGA.upperFace],
      ['headRollRad', ARTICULATOR_OMEGA.headNeck],
    ] as const) {
      expect(bank.step(key, 1, 0.04)).toBeCloseTo(expected(omega), 6);
    }
    bank.step('eyeBlinkLeft', 1, 0);
    expect(bank.step('eyeBlinkLeft', 0, 0.04)).toBeCloseTo(1 - expected(ARTICULATOR_OMEGA.eyelidOpen), 6);
    expect(bank.step('neckPitchRad', -0.2, 0.04)).toBeCloseTo(-0.2 * expected(ARTICULATOR_OMEGA.headNeck), 6);
  });

  it('enforces per-group max slew-rate limits so no single tick can snap the mouth', () => {
    for (const [channel, maxSlew] of [
      ['jawOpen', ARTICULATOR_MAX_SLEW.jaw],
      ['mouthClose', ARTICULATOR_MAX_SLEW.lipsFast],
      ['mouthPucker', ARTICULATOR_MAX_SLEW.lipsSlow],
      ['tongueOut', ARTICULATOR_MAX_SLEW.tongue],
    ] as const) {
      const bank = new ArticulatorDynamics();
      let prev = 0;
      const dt = 1 / 60;
      for (let i = 0; i < 60; i++) {
        // Alternate extreme 0 <-> 1 square waves every 2 frames.
        const target = Math.floor(i / 2) % 2;
        const next = bank.step(channel, target, dt, true);
        expect(Math.abs(next - prev) / dt).toBeLessThanOrEqual(maxSlew + 1e-6);
        prev = next;
      }
    }
  });

  it('accelerates then decelerates, converges independently of frame rate and supports immediate pose sampling', () => {
    const run = (hz: number) => {
      const bank = new ArticulatorDynamics();
      const positions = Array.from({ length: hz / 2 }, () => bank.step('jawOpen', 0.45, 1 / hz));
      const velocities = positions.map((v, i) => (v - (positions[i - 1] ?? 0)) * hz);
      const peak = velocities.indexOf(Math.max(...velocities));
      expect(velocities[peak]).toBeGreaterThan(velocities[0]!);
      expect(velocities[peak]).toBeGreaterThan(velocities[peak + 1]!);
      expect(Math.abs((peak + 0.5) / hz - 1 / ARTICULATOR_OMEGA.jaw)).toBeLessThan(1 / hz);
      expect(velocities.every(v => v >= 0)).toBe(true);
      expect(Math.max(...positions)).toBeLessThanOrEqual(0.45 + 1e-9);
      expect(bank.step('jawOpen', 0.2, 0)).toBe(0.2);
      expect(bank.step('jawOpen', 0.2, 0.1)).toBe(0.2);
      bank.reset();
      expect(bank.value('jawOpen')).toBe(0);
      return positions.at(-1)!;
    };
    expect(run(60)).toBeCloseTo(run(240), 7);
  });

  it('stays bounded without ringing or hard-zeroing momentum on reversals and stalls across all channels', () => {
    const bank = new ArticulatorDynamics();
    const channels: ArticulatorChannel[] = [...ALL_AVATAR_MORPHS, 'pawCurl', 'leftEyePitchRad', 'rightEyeYawRad', 'headPitchRad', 'neckYawRad'];
    for (const name of channels) {
      for (const [target, dt] of [[1, 0.012], [0.75, 0.016], [0.6, 0.005], [0, 0.01], [0.1, 0.5], [1, 2], [0, 10]] as const) {
        const x = bank.step(name, target, dt);
        expect(Number.isFinite(x)).toBe(true);
        if (!name.endsWith('Rad')) {
          expect(x).toBeGreaterThanOrEqual(0);
          expect(x).toBeLessThanOrEqual(1);
        }
      }
      expect(bank.value(name)).toBe(0);
    }
    // Verify smooth reversal inertia (no hard-zero velocity kink on a sudden target flip).
    const jaw = new ArticulatorDynamics();
    for (let i = 0; i < 4; i++) jaw.step('jawOpen', 0.45, 1 / 60);
    const beforeFlip = jaw.value('jawOpen');
    const afterFlip = jaw.step('jawOpen', 0, 1 / 60);
    expect(Math.abs(afterFlip - beforeFlip) * 60).toBeLessThanOrEqual(ARTICULATOR_MAX_SLEW.jaw + 1e-6);
    for (let i = 0; i < 30; i++) jaw.step('jawOpen', 0, 1 / 60);
    expect(jaw.value('jawOpen')).toBeLessThan(0.01);
  });

  it('executes a main-sequence ballistic eye step with a smooth settle for small corrections', () => {
    const bank = new ArticulatorDynamics();
    // 0.6 normalized ~ 18.9 deg -> main-sequence duration ~ 25 + 2.4 * 18.9 ≈ 70.4 ms (~14 steps of 5 ms).
    const poses = Array.from({ length: 15 }, () => bank.step('eyeLookOutLeft', 0.6, 0.005));
    expect(poses[0]).toBeLessThan(0.02);
    expect(poses[6]).toBeCloseTo(0.3, 1);
    expect(poses[13]).toBeLessThan(0.6);
    expect(poses[14]).toBeCloseTo(0.6, 6);
    const settle = bank.step('eyeLookOutLeft', 0.61, 0.005);
    expect(settle).toBeGreaterThan(0.6);
    expect(settle).toBeLessThan(0.61);
    expect(bank.step('leftEyePitchRad', -0.15, 0.06)).toBe(-0.15);
  });

  it.each([30, 60, 120])('tracks a 2 Hz conversational trajectory smoothly with bounded spring phase lag at %i Hz', hz => {
    const bank = new ArticulatorDynamics();
    for (const name of ['jawOpen', 'mouthFunnel', 'tongueOut'] as const) {
      let cosine = 0, sine = 0, maxVel = 0, prev = 0.4;
      bank.step(name, 0.4, 0);
      for (let i = 0; i < 3 * hz; i++) {
        const phase = 4 * Math.PI * i / hz;
        const value = bank.step(name, 0.3 + 0.12 * Math.sin(phase), 1 / hz, true);
        if (i >= hz) {
          maxVel = Math.max(maxVel, Math.abs(value - prev) * hz);
          sine += (value - 0.3) * Math.sin(phase);
          cosine += (value - 0.3) * Math.cos(phase);
        }
        prev = value;
      }
      const lagSec = -Math.atan2(cosine, sine) / (4 * Math.PI);
      // Physically grounded spring lag (~60-110 ms for 16-24 rad/s) independent of render Hz.
      expect(lagSec).toBeGreaterThan(0.05);
      expect(lagSec).toBeLessThan(0.13);
      expect(maxVel).toBeLessThanOrEqual(ARTICULATOR_MAX_SLEW.jaw);
    }
  });

  it('eases to silence over 130 ms without a one-tick snap or reappearing speech', () => {
    const driver = new TutorFaceDriver({ speechProfile: 'realistic-female-v1/lam-int8' });
    const speech = createVisemeFrame('aa');
    const jaw = driver.update({ dt: 0, speech, reducedMotion: true }).weights.jawOpen;
    const values = Array.from({ length: 16 }, () => driver.update({
      dt: 0.01, speech: null, reducedMotion: true,
    }).weights.jawOpen);
    expect(values[0]).toBeGreaterThan(0.8 * jaw);
    expect(values[0]).toBeLessThan(jaw);
    expect(values[5]).toBeGreaterThan(0.2 * jaw);
    expect(values[11]).toBeGreaterThan(0);
    expect(values.slice(12)).toEqual([0, 0, 0, 0]);
    expect(values).toEqual([...values].sort((a, b) => b - a));
    expect(driver.update({ dt: 0, speech }).weights.jawOpen).toBeCloseTo(jaw, 5);
    expect(driver.update({ dt: 0, speech: null, reducedMotion: true }).weights.jawOpen).toBe(0);
  });
});
