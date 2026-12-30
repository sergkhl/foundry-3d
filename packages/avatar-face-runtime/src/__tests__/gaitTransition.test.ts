import { describe, expect, it } from 'vitest';
import {
  DEFAULT_GAIT_TRANSITION_CONFIG,
  GAIT_ACCEL_LOWER_LEAD_CYCLES,
  GAIT_DECEL_LOWER_LEAD_CYCLES,
  GAIT_DECEL_LOWER_LEAD_MAX_SEC,
  GAIT_DECEL_UPPER_HOLD_FLOOR,
  GAIT_STANCE_END,
  GAIT_STANCE_START,
  beginGaitTransition,
  copyGaitTransitionState,
  createGaitTransitionState,
  createGaitTransitionStepResult,
  evaluateCycleDuration,
  hermiteSmoothstep,
  integrateGaitPhase,
  isInSingleSupportStance,
  progressIntegral,
  resetGaitTransitionState,
  stepGaitTransition,
} from '../gaitTransition.ts';

describe('Pure-TS gait transition kernel (gaitTransition.ts)', () => {
  it('computes progressIntegral matching avatar_motion_rig/gait_timing.py to IEEE-754 precision', () => {
    // Reference values verified directly against python/avatar_motion_rig/avatar_motion_rig/gait_timing.py.
    expect(progressIntegral(0.5, 0.867, 0.6, 0.0, 1.0)).toBeCloseTo(0.6136388269277917, 13);
    expect(progressIntegral(0.35, 0.6, 0.867, 0.1, 0.8)).toBeCloseTo(0.5653289259910609, 13);
    expect(progressIntegral(-0.2, 0.867, 0.6, 0.0, 1.0)).toBeCloseTo(-0.23068050749711652, 13);
    expect(progressIntegral(1.5, 0.867, 0.6, 0.2, 0.9)).toBeCloseTo(2.200751212763368, 13);
    expect(progressIntegral(0.25, 0.1, 2.0, 0.0, 1.0)).toBeCloseTo(1.481731276518155, 13);

    // Equal durations collapse to exact linear division.
    expect(progressIntegral(0.75, 0.6, 0.6, 0.1, 0.9)).toBeCloseTo(0.75 / 0.6, 14);
    expect(progressIntegral(0, 0.867, 0.6, 0.0, 1.0)).toBe(0);

    // Strict monotonicity and smooth derivative 1/T(t) across transition window.
    let prev = progressIntegral(-0.3, 0.867, 0.6, 0.0, 1.0);
    const eps = 1e-6;
    for (let i = -29; i <= 130; i++) {
      const t = i * 0.01;
      const cur = progressIntegral(t, 0.867, 0.6, 0.0, 1.0);
      expect(cur).toBeGreaterThan(prev);
      prev = cur;
      if (i >= 1 && i <= 99) {
        const slope = (progressIntegral(t + eps, 0.867, 0.6, 0, 1) - progressIntegral(t - eps, 0.867, 0.6, 0, 1)) / (2 * eps);
        const expectedRate = 1 / evaluateCycleDuration(t, 0.867, 0.6);
        expect(Math.abs(slope - expectedRate)).toBeLessThan(1e-7);
      }
    }

    // Fail-closed validation on invalid inputs.
    expect(() => progressIntegral(Number.NaN, 0.8, 0.6)).toThrow(RangeError);
    expect(() => progressIntegral(0.5, 0, 0.6)).toThrow(RangeError);
    expect(() => progressIntegral(0.5, 0.8, -0.6)).toThrow(RangeError);
    expect(() => progressIntegral(0.5, 0.8, 0.6, 1.0, 1.0)).toThrow(RangeError);
    expect(() => progressIntegral(0.5, 0.8, 0.6, 1.2, 0.8)).toThrow(RangeError);
  });

  it('integrates variable-speed cadence phase with 4th-order RK4 convergence and smoothstep symmetry', () => {
    expect(hermiteSmoothstep(-0.1)).toBe(0);
    expect(hermiteSmoothstep(0)).toBe(0);
    expect(hermiteSmoothstep(0.5)).toBe(0.5);
    expect(hermiteSmoothstep(1)).toBe(1);
    expect(hermiteSmoothstep(1.1)).toBe(1);
    for (let i = 1; i < 100; i++) {
      const u = i / 100;
      expect(hermiteSmoothstep(u) + hermiteSmoothstep(1 - u)).toBeCloseTo(1, 14);
      expect(hermiteSmoothstep(u)).toBeGreaterThanOrEqual(hermiteSmoothstep((i - 1) / 100));
    }

    const dt = 1 / 60;
    const speed = 3.5;
    const walkM = 1.525;
    const runM = 3.06;
    const startH = GAIT_STANCE_START;
    const endH = GAIT_STANCE_END;
    const rk4 = integrateGaitPhase(dt, speed, walkM, runM, 0.13, true, 0, 1, startH, endH, 0.05);
    let ref = 0;
    const sub = 2000;
    const h = dt / sub;
    for (let i = 0; i < sub; i++) {
      const u1 = (0.13 + ref - startH) / (endH - startH);
      const k1 = speed / (walkM + (runM - walkM) * hermiteSmoothstep(u1));
      const uMid = (0.13 + ref + 0.5 * h * k1 - startH) / (endH - startH);
      ref += h * (speed / (walkM + (runM - walkM) * hermiteSmoothstep(uMid)));
    }
    const err1 = Math.abs(rk4 - ref);
    expect(err1).toBeLessThan(1e-5);
    const half1 = integrateGaitPhase(dt * 0.5, speed, walkM, runM, 0.13, true, 0, 1, startH, endH, 0.05);
    const half2 = integrateGaitPhase(dt * 0.5, speed, walkM, runM, 0.13 + half1, true, 0, 1, startH, endH, 0.05);
    const err2 = Math.abs(half1 + half2 - ref);
    expect(err2).toBeLessThan(5e-7);
    expect(err1 / err2).toBeGreaterThan(12);
    expect(integrateGaitPhase(dt, 0, walkM, runM, 0.13, true, 0, 1, startH, endH, 0.5)).toBe(0);
  });

  it('enforces either-foot [0.11, 0.245] / [0.61, 0.745] stance gating, sum(weights) === 1, and Wave 2 asymmetric deceleration hold', () => {
    expect(GAIT_STANCE_START).toBe(0.11);
    expect(GAIT_STANCE_END).toBe(0.245);
    expect(GAIT_DECEL_LOWER_LEAD_CYCLES).toBeLessThan(GAIT_ACCEL_LOWER_LEAD_CYCLES);
    expect(GAIT_DECEL_LOWER_LEAD_MAX_SEC).toBeLessThanOrEqual(0.30);
    expect(GAIT_DECEL_UPPER_HOLD_FLOOR).toBe(0.35);

    expect(isInSingleSupportStance(0.11)).toBe(true);
    expect(isInSingleSupportStance(0.245)).toBe(true);
    expect(isInSingleSupportStance(0.61)).toBe(true);
    expect(isInSingleSupportStance(0.745)).toBe(true);
    expect(isInSingleSupportStance(0.05)).toBe(false);
    expect(isInSingleSupportStance(0.40)).toBe(false);
    expect(isInSingleSupportStance(0.55)).toBe(false);
    expect(isInSingleSupportStance(0.90)).toBe(false);

    const walkStrideM = 1.525;
    const runStrideM = 3.06;
    const out = createGaitTransitionStepResult();
    let sawLeftDecelSwitch = false;
    let sawRightDecelSwitch = false;

    for (let pIdx = 0; pIdx < 20; pIdx++) {
      const startPhase = pIdx * 0.05;
      const state = createGaitTransitionState();

      // 1. Walk -> Run acceleration at 3.4 m/s.
      let phase = startPhase;
      beginGaitTransition(state, { target: 'run', phase, initRunWeight: 0 });
      let sawUpperAhead = false;
      let sawLowerSwitch = false;
      for (let f = 0; f < 160 && state.active; f++) {
        const res = stepGaitTransition(state, {
          dt: 1 / 60,
          speed: 3.4,
          phase,
          walkStrideM,
          runStrideM,
        }, undefined, out);
        expect(res).toBe(out);
        expect(Math.abs(res.walkWeight + res.runWeight - 1)).toBeLessThan(1e-14);
        expect(res.walkWeight).toBeGreaterThanOrEqual(0);
        expect(res.runWeight).toBeGreaterThanOrEqual(0);
        if (res.upperRun > 0.7 && res.lowerRun === 0) sawUpperAhead = true;
        if (res.lowerRun > 1e-4 && res.lowerRun < 1 - 1e-4) {
          sawLowerSwitch = true;
          expect(isInSingleSupportStance(res.nextPhase, GAIT_STANCE_START, GAIT_STANCE_END)).toBe(true);
        }
        phase = res.nextPhase;
      }
      expect(sawUpperAhead).toBe(true);
      expect(sawLowerSwitch).toBe(true);
      expect(state.active).toBe(false);
      expect(state.upperRun).toBe(1);
      expect(state.lowerRun).toBe(1);

      // 2. Slow Run -> Walk deceleration at 2.17 m/s (~0.71 Hz run cadence):
      // Verify partial upper hold (U >= 0.35 while L === 1), zero stance violations, and either-foot engagement.
      phase = startPhase;
      beginGaitTransition(state, { target: 'walk', phase, initRunWeight: 1 });
      let decelFrames = 0;
      let sawDecelLowerSwitch = false;
      for (let f = 0; f < 180 && state.active; f++) {
        decelFrames++;
        const res = stepGaitTransition(state, {
          dt: 1 / 60,
          speed: 2.17,
          phase,
          walkStrideM,
          runStrideM,
        }, undefined, out);
        expect(Math.abs(res.walkWeight + res.runWeight - 1)).toBeLessThan(1e-14);
        if (res.lowerRun >= 1 - 1e-4) {
          // Never drop to hanging walk arms (U < 0.35) while legs are still bounding in pure run (L === 1).
          expect(res.upperRun).toBeGreaterThanOrEqual(GAIT_DECEL_UPPER_HOLD_FLOOR - 1e-6);
        }
        if (res.lowerRun > 1e-4 && res.lowerRun < 1 - 1e-4) {
          sawDecelLowerSwitch = true;
          expect(isInSingleSupportStance(res.nextPhase, GAIT_STANCE_START, GAIT_STANCE_END)).toBe(true);
          if (res.nextPhase < 0.5) sawLeftDecelSwitch = true;
          else sawRightDecelSwitch = true;
        }
        phase = res.nextPhase;
      }
      expect(sawDecelLowerSwitch).toBe(true);
      expect(state.active).toBe(false);
      expect(state.upperRun).toBe(0);
      expect(state.lowerRun).toBe(0);
      // Even at slow 0.71 Hz run cadence, full deceleration completes well under 1.0 s.
      expect(decelFrames / 60).toBeLessThan(0.95);
    }

    // Either-foot stance gating engages both left [0.11, 0.245] and right [0.61, 0.745] windows.
    expect(sawLeftDecelSwitch).toBe(true);
    expect(sawRightDecelSwitch).toBe(true);
  });

  it('handles rapid reversals, underlay weights, copy/reset cleanly with strict partition of unity', () => {
    const state = createGaitTransitionState();
    const out = createGaitTransitionStepResult();
    let phase = 0.08;
    const schedule: Array<['walk' | 'run', number, number]> = [
      ['run', 3.4, 5],
      ['walk', 2.4, 4],
      ['run', 3.6, 12],
      ['walk', 2.2, 6],
      ['run', 4.0, 16],
      ['walk', 2.3, 8],
      ['run', 4.8, 120],
    ];
    for (const [target, speed, frames] of schedule) {
      beginGaitTransition(state, { target, phase, initRunWeight: state.lowerRun });
      for (let i = 0; i < frames && state.active; i++) {
        const otherWeightSum = target === 'run' && i < 3 ? 0.15 * (3 - i) / 3 : 0;
        const res = stepGaitTransition(state, {
          dt: 1 / 60,
          speed,
          phase,
          walkStrideM: 1.525,
          runStrideM: 3.06,
          otherWeightSum,
        }, DEFAULT_GAIT_TRANSITION_CONFIG, out);
        expect(Math.abs(res.walkWeight + res.runWeight + otherWeightSum - 1)).toBeLessThan(1e-14);
        if (res.lowerRun > 1e-4 && res.lowerRun < 1 - 1e-4) {
          expect(isInSingleSupportStance(res.nextPhase)).toBe(true);
        }
        phase = res.nextPhase;
      }
    }
    expect(state.active).toBe(false);
    expect(state.lowerRun).toBe(1);

    // State copy & reset round-trip cleanly.
    beginGaitTransition(state, { target: 'walk', phase: 0.2, initRunWeight: 1 });
    stepGaitTransition(state, { dt: 1 / 60, speed: 2.3, phase: 0.2, walkStrideM: 1.525, runStrideM: 3.06 }, undefined, out);
    const cloned = createGaitTransitionState();
    copyGaitTransitionState(cloned, state);
    expect(cloned).toEqual(state);
    resetGaitTransitionState(cloned);
    expect(cloned.active).toBe(false);
    expect(cloned.lowerStage).toBe('idle');
  });

  it('meets < 0.05 ms/frame CPU microbenchmark budget over 20,000 transition ticks', () => {
    const state = createGaitTransitionState();
    const out = createGaitTransitionStepResult();
    let phase = 0.05;

    // Warm up JIT.
    for (let i = 0; i < 2000; i++) {
      if (i % 40 === 0) beginGaitTransition(state, { target: i % 80 === 0 ? 'run' : 'walk', phase });
      stepGaitTransition(state, {
        dt: 1 / 60,
        speed: i % 80 < 40 ? 3.6 : 2.3,
        phase,
        walkStrideM: 1.525,
        runStrideM: 3.06,
      }, undefined, out);
      phase = out.nextPhase;
    }

    const iterations = 20000;
    const t0 = performance.now();
    let acc = 0;
    for (let i = 0; i < iterations; i++) {
      if (i % 40 === 0) beginGaitTransition(state, { target: i % 80 === 0 ? 'run' : 'walk', phase });
      stepGaitTransition(state, {
        dt: 1 / 60,
        speed: i % 80 < 40 ? 3.6 : 2.3,
        phase,
        walkStrideM: 1.525,
        runStrideM: 3.06,
      }, undefined, out);
      phase = out.nextPhase;
      acc += out.upperRun + out.lowerRun + progressIntegral((i & 63) / 64, 0.867, 0.6);
    }
    const msPerFrame = (performance.now() - t0) / iterations;
    expect(Number.isFinite(acc)).toBe(true);
    expect(msPerFrame).toBeLessThan(0.05);
  });
});
