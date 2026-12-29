import { describe, expect, it } from 'vitest';
import { MAX_EYE_PITCH_RAD, MAX_EYE_YAW_RAD } from '@foundry-3d/avatar-mocap-sdk';
import { IdleLifeEngine, TutorFaceDriver, createVisemeFrame, fbm1d } from '../index.js';

const realistic = { seed: 7, archetype: 'realistic' } as const;
const ranges = (values: number[]) => Math.max(...values) - Math.min(...values);
const RAD_TO_DEG = 180 / Math.PI;

describe('seeded idle animation', () => {
  it('is stable across sample rates, backwards scrubs, repeated samples and archetypes', () => {
    const fine = new IdleLifeEngine(realistic), sparse = new IdleLifeEngine(realistic);
    for (let i = 0; i < 1200; i++) {
      const p = fine.sampleAt(i / 60);
      if (i % 71 === 0) expect(sparse.sampleAt(i / 60)).toEqual(p);
    }
    const now = structuredClone(fine.sampleAt(2.47));
    expect(fine.sampleAt(2.47)).toEqual(now);
    expect(new IdleLifeEngine(realistic).sampleAt(2.47)).toEqual(now);
    expect(new IdleLifeEngine({ seed: 8 }).sampleAt(2.47)).not.toEqual(now);
    expect(new IdleLifeEngine({ ...realistic, archetype: 'stylized' }).sampleAt(2.47).headYawRad).not.toBe(now.headYawRad);
    expect(Math.abs(fbm1d(1 - 1e-6, 7) - fbm1d(1 + 1e-6, 7))).toBeLessThan(0.00001);
    expect(fbm1d(0.62, 1)).not.toBe(fbm1d(0.62, 2));
  });

  it('has irregular full, partial and double blinks with occasional gaze-linked closures', () => {
    const life = new IdleLifeEngine(realistic), stressed = new IdleLifeEngine(realistic);
    const blinks: { start: number; peak: number }[] = [], darts: number[] = [];
    let last = 0, x = life.sampleAt(0).fixationX, y = life.sampleAt(0).fixationY;
    let prevStressed = 0, stressedCount = 0, cheek = 0, brow = 0;
    for (let i = 1; i < 240 * 60; i++) {
      const time = i / 60;
      const { weights: w, fixationX, fixationY } = life.sampleAt(time);
      // Detect ballistic saccades above slow micro-drift speed (> 0.14 normalized units/s).
      const speed = Math.hypot(fixationX - x, fixationY - y) * 60;
      if (speed > 0.14 && time - (darts.at(-1) ?? -1) > 0.15) darts.push(time);
      x = fixationX;
      y = fixationY;
      if (w.eyeBlinkLeft > 0.05 && last <= 0.05) blinks.push({ start: time, peak: 0 });
      if (w.eyeBlinkLeft > 0.05) {
        const event = blinks.at(-1)!;
        event.peak = Math.max(event.peak, w.eyeBlinkLeft);
        cheek = Math.max(cheek, w.cheekSquintLeft);
        brow = Math.max(brow, w.browDownLeft);
      }
      last = w.eyeBlinkLeft;
      const other = stressed.sampleAt(time, { stress: 1 }).weights.eyeBlinkLeft;
      if (other > 0.05 && prevStressed <= 0.05) stressedCount++;
      prevStressed = other;
    }
    expect(blinks.length).toBeGreaterThan(50);
    expect(stressedCount).toBeGreaterThan(blinks.length);
    const intervals = blinks.slice(1).map((b, i) => b.start - blinks[i]!.start);
    const doubles = intervals.filter(d => d < 0.45);
    expect(doubles.length / blinks.length).toBeGreaterThan(0.10);
    expect(doubles.length / blinks.length).toBeLessThan(0.26);
    expect(blinks.some(b => b.peak >= 0.42 && b.peak <= 0.65)).toBe(true);
    expect(blinks.some(b => b.peak > 0.99)).toBe(true);
    expect(ranges(intervals.filter(d => d > 1))).toBeGreaterThan(3);
    expect(cheek).toBeGreaterThan(0.055);
    expect(brow).toBeGreaterThan(0.04);
    expect(blinks.filter(b => darts.some(t => Math.abs(b.start - t) < 0.06)).length).toBeGreaterThan(2);
    const fixations = darts.slice(1).map((t, i) => t - darts[i]!);
    expect(Math.min(...fixations)).toBeGreaterThanOrEqual(0.65);
    expect(ranges(fixations)).toBeGreaterThan(2.0);
  });

  it('varies blink hold and release while preserving the 55 ms close and realistic 1 to 4 ms fellow-eye delay', () => {
    const holds: number[] = [], releases: number[] = [];
    for (let seed = 0; seed < 16; seed++) {
      const life = new IdleLifeEngine({ seed });
      const l: number[] = [], r: number[] = [];
      for (let ms = 1000; ms < 3000; ms++) {
        const w = life.sampleAt(ms / 1000).weights;
        l.push(w.eyeBlinkLeft);
        r.push(w.eyeBlinkRight);
      }
      const left = l.findIndex(v => v > 0), right = r.findIndex(v => v > 0);
      expect(Math.abs(left - right)).toBeGreaterThanOrEqual(1);
      expect(Math.abs(left - right)).toBeLessThanOrEqual(4);
      const peak = Math.max(...l.slice(left, left + 230));
      const up = l.indexOf(peak), down = l.findIndex((x, i) => i > up && x < peak);
      const open = l.findIndex((x, i) => i > down && x === 0);
      expect(up - left).toBe(55);
      holds.push(down - up);
      releases.push(open - down);
    }
    expect(Math.min(...holds)).toBeGreaterThanOrEqual(20);
    expect(Math.max(...holds)).toBeLessThanOrEqual(55);
    expect(ranges(holds)).toBeGreaterThan(25);
    expect(Math.min(...releases)).toBeGreaterThanOrEqual(95);
    expect(Math.max(...releases)).toBeLessThanOrEqual(165);
    expect(ranges(releases)).toBeGreaterThan(50);
  });

  it('darts on the human main sequence, adds organic ocular micro-drift between fixations and preserves VOR', () => {
    const life = new IdleLifeEngine(realistic);
    // Measure inter-saccade micro-drift across a quiet fixation window (before the first dart).
    const preX: number[] = [], preY: number[] = [];
    for (let ms = 0; ms < 700; ms += 10) {
      const pose = life.sampleAt(ms / 1000);
      preX.push(pose.fixationX * MAX_EYE_YAW_RAD * RAD_TO_DEG);
      preY.push(pose.fixationY * MAX_EYE_PITCH_RAD * RAD_TO_DEG);
    }
    const driftDeg = Math.hypot(ranges(preX), ranges(preY));
    expect(driftDeg).toBeGreaterThan(0.05);
    expect(driftDeg).toBeLessThan(0.50);
    // Across a full 2 s inter-saccade drift span, micro-drift sweeps ~0.15-0.45 deg (never frozen).
    const longLife = new IdleLifeEngine({ seed: 11, archetype: 'realistic' });
    const longX: number[] = [], longY: number[] = [];
    for (let ms = 0; ms < 1400; ms += 10) {
      const pose = longLife.sampleAt(ms / 1000);
      longX.push(pose.fixationX * MAX_EYE_YAW_RAD * RAD_TO_DEG);
      longY.push(pose.fixationY * MAX_EYE_PITCH_RAD * RAD_TO_DEG);
    }
    expect(Math.hypot(ranges(longX), ranges(longY))).toBeGreaterThan(0.12);

    // Detect the first ballistic saccade (speed > 20 deg/s) and verify main-sequence duration (25..50 ms).
    let start = -1, end = -1, prevX = life.sampleAt(0).fixationX, prevY = life.sampleAt(0).fixationY, peak = 0;
    const speeds: number[] = [];
    for (let ms = 1; ms < 2500; ms++) {
      const pose = life.sampleAt(ms / 1000);
      const vDegPerSec = Math.hypot(
        (pose.fixationX - prevX) * MAX_EYE_YAW_RAD,
        (pose.fixationY - prevY) * MAX_EYE_PITCH_RAD,
      ) * RAD_TO_DEG * 1000;
      prevX = pose.fixationX;
      prevY = pose.fixationY;
      if (vDegPerSec > 12 && start === -1) start = ms;
      if (start >= 0 && vDegPerSec < 8 && ms - start > 10) { end = ms; break; }
      if (start >= 0) {
        speeds.push(vDegPerSec);
        peak = Math.max(peak, vDegPerSec);
      }
      if (ms % 37 === 0) {
        expect((pose.gazeX - pose.fixationX) * MAX_EYE_YAW_RAD).toBeCloseTo(-0.78 * pose.headYawRad, 7);
        expect((pose.gazeY - pose.fixationY) * MAX_EYE_PITCH_RAD).toBeCloseTo(0.70 * pose.headPitchRad, 7);
      }
    }
    expect(end - start).toBeGreaterThanOrEqual(20);
    expect(end - start).toBeLessThanOrEqual(52);
    expect(peak).toBeGreaterThan(2 * speeds[0]!);
    expect(peak).toBeGreaterThan(2 * speeds.at(-1)!);

    // Driver adds binocular convergence on top of VOR + micro-drift; eyes remain smoothly VOR-coupled.
    const face = new TutorFaceDriver({ seed: 7, speechProfile: 'realistic-female-v1/lam-int8' });
    const pose = face.update({ dt: 0, timeSec: 0.55 });
    const lifePose = new IdleLifeEngine(realistic).sampleAt(0.55);
    const meanYaw = (pose.leftEyeYawRad + pose.rightEyeYawRad) * 0.5;
    expect(meanYaw).toBeCloseTo(lifePose.gazeX * MAX_EYE_YAW_RAD, 5);
    expect(pose.rightEyeYawRad - pose.leftEyeYawRad).toBeCloseTo(0.048, 3);
    expect(pose.rightEyePitchRad).toBeCloseTo(lifePose.gazeY * MAX_EYE_PITCH_RAD, 5);
  });

  it('leaves irregular quiet stretches between sparse brow and lip twitches', () => {
    const life = new IdleLifeEngine(realistic);
    const frames = Array.from({ length: 220 * 30 }, (_, i) => ({ ...life.sampleAt(i / 30).weights }));
    // Thresholds sit just above the continuous drift and resting warmth.
    for (const [key, threshold] of [
      ['browOuterUpLeft', 0.022], ['browOuterUpRight', 0.022],
      ['mouthDimpleLeft', 0.018], ['mouthDimpleRight', 0.018],
    ] as const) {
      const starts = frames.flatMap((w, i) =>
        w[key] > threshold && (frames[i - 1]?.[key] ?? 0) <= threshold ? [i / 30] : []);
      const intervals = starts.slice(1).map((t, i) => t - starts[i]!);
      expect(starts.length).toBeGreaterThan(10);
      expect(starts.length).toBeLessThan(32);
      expect(Math.max(...intervals)).toBeGreaterThan(12);
      expect(Math.min(...intervals)).toBeLessThan(5);
      expect(Math.max(...frames.map(w => w[key]))).toBeLessThan(0.055);
    }
  });

  it('breathes softly, varies pupil diameter, and animates brow and lip muscles independently', () => {
    const life = new IdleLifeEngine(realistic);
    const sample = Array.from({ length: 1800 }, (_, i) => structuredClone(life.sampleAt(i / 30)));
    const breaths = sample.flatMap((p, i) => (p.weights.jawOpen > 0.006 && (sample[i - 1]?.weights.jawOpen ?? 0) <= 0.006) ? [i / 30] : []);
    expect(breaths.length).toBeGreaterThan(12);
    expect(breaths.length).toBeLessThan(17);
    const jaws = sample.map(p => p.weights.jawOpen);
    const noses = sample.map(p => p.weights.noseSneerRight);
    expect(Math.max(...jaws)).toBeLessThanOrEqual(0.011);
    expect(Math.max(...noses)).toBeLessThanOrEqual(0.022);
    const peaks = jaws.flatMap((v, i) => v > jaws[i - 1]! && v >= jaws[i + 1]! ? [i] : []);
    expect(ranges(peaks.map(i => jaws[i]!))).toBeGreaterThan(0.001);
    expect(ranges(peaks.map(i => noses[i]!))).toBeGreaterThan(0.005);
    // During inspiration the nose opens ahead of the jaw. On expiration it closes first.
    expect(jaws.some((jaw, i) => noses[i]! / 0.022 - jaw / 0.011 > 0.15)).toBe(true);
    expect(jaws.some((jaw, i) => jaw / 0.011 - noses[i]! / 0.022 > 0.15)).toBe(true);
    for (const name of ['headPitchRad', 'headRollRad', 'headYawRad'] as const) {
      const peak = Math.max(...sample.map(p => Math.abs(p[name])));
      expect(peak).toBeGreaterThan(0.006);
      expect(peak).toBeLessThan(0.022);
    }
    for (const key of ['browInnerUp', 'browOuterUpRight', 'browDownLeft', 'mouthDimpleLeft', 'mouthSmileRight',
      'mouthPressLeft', 'cheekSquintRight'] as const) {
      const values = sample.map(p => p.weights[key]);
      expect(ranges(values)).toBeGreaterThan(0.01);
      expect(Math.max(...values)).toBeLessThan(0.085);
    }
    expect(sample.some(p => p.weights.mouthSmileLeft - p.weights.mouthSmileRight > 0.01)).toBe(true);
    expect(sample.every(p => p.pupilScale >= 0.92 && p.pupilScale <= 1.08)).toBe(true);
    expect(ranges(sample.map(p => p.pupilScale))).toBeGreaterThan(0.035);
    const calm = life.sampleAt(60).pupilScale;
    expect(life.sampleAt(60, { stress: 0.8, reaction: 0.6 }).pupilScale).toBeGreaterThan(calm);
    expect(life.sampleAt(60, { speaking: true }).weights.jawOpen).toBe(0);
  });

  it.each(['paused', 'reducedMotion'] as const)('removes all idle offsets immediately under %s while keeping steady vergence', flag => {
    const life = new IdleLifeEngine(realistic);
    life.sampleAt(8.1);
    const off = life.sampleAt(8.2, { [flag]: true, stress: 0.8, reaction: 1 });
    expect(Object.values(off.weights).every(v => v === 0)).toBe(true);
    expect(off.pupilScale).toBe(1);
    expect(off.gazeX).toBe(0);
    expect(off.gazeY).toBe(0);
    const driver = new TutorFaceDriver({ seed: 7, speechProfile: 'realistic-female-v1/lam-int8' });
    driver.update({ dt: 0, timeSec: 8.1, speech: null });
    const p = driver.update({ dt: 1 / 60, timeSec: 8.2, [flag]: true });
    for (const key of ['headYawRad', 'headPitchRad', 'headRollRad', 'neckPitchRad', 'neckYawRad',
      'rightEyePitchRad', 'eyeBlinkRight'] as const) expect(p[key]).toBe(0);
    // Static near-camera binocular convergence remains steady with zero idle motion.
    expect(p.leftEyeYawRad).toBeCloseTo(-0.024, 5);
    expect(p.rightEyeYawRad).toBeCloseTo(0.024, 5);
    expect(p.pupilScale).toBe(1);
    expect(p.weights.jawOpen).toBe(0);
    expect(p.weights.noseSneerLeft).toBe(0);
    expect(p.weights.mouthSmileLeft).toBeCloseTo(0.045);
    expect(driver.update({ dt: 0, reducedMotion: true, speech: createVisemeFrame('aa') }).weights.jawOpen).toBeCloseTo(0.41);
  });
});
