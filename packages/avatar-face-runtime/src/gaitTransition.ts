/**
 * Pure TypeScript split-body gait transition kernel with continuous C1 Hermite
 * cadence integration and single-support stance-window gating.
 *
 * Zero Three.js, DOM, or renderer dependencies; allocation-free per frame when
 * callers pass a reusable output object.
 */

export type GaitKind = 'walk' | 'run';
export type GaitLowerStage = 'idle' | 'waiting' | 'switching';

/** Locked Wave 2 single-support stance window per half-cycle: [0.11, 0.245] left and [0.61, 0.745] right. */
export const GAIT_STANCE_START = 0.11;
export const GAIT_STANCE_END = 0.245;

/** Acceleration (Walk -> Run) timing defaults: natural anticipatory upper-body lead before stance-gated leg switch. */
export const GAIT_ACCEL_UPPER_RAMP_CYCLES = 0.45;
export const GAIT_ACCEL_UPPER_RAMP_MAX_SEC = 0.26;
export const GAIT_ACCEL_LOWER_LEAD_CYCLES = 0.55;
export const GAIT_ACCEL_LOWER_LEAD_MAX_SEC = 0.34;

/**
 * Deceleration (Run -> Walk) asymmetric timing defaults:
 * shorter lead + <= 0.30-0.35 s wall-clock cap + partial upper-body hold (U >= 0.35)
 * until either-foot stance gating engages, eliminating slow-cadence split-body dissociation.
 */
export const GAIT_DECEL_UPPER_RAMP_CYCLES = 0.30;
export const GAIT_DECEL_UPPER_RAMP_MAX_SEC = 0.22;
export const GAIT_DECEL_LOWER_LEAD_CYCLES = 0.28;
export const GAIT_DECEL_LOWER_LEAD_MAX_SEC = 0.22;
export const GAIT_DECEL_UPPER_HOLD_FLOOR = 0.35;

/** Swift return lead when a late reversal finishes the current stance handover before flight. */
export const GAIT_REVERSAL_LOWER_LEAD_CYCLES = 0.12;
export const GAIT_REVERSAL_LOWER_LEAD_MAX_SEC = 0.10;

export interface GaitTransitionConfig {
  readonly stanceStart: number;
  readonly stanceEnd: number;
  readonly accelUpperRampCycles: number;
  readonly accelUpperRampMaxSec: number;
  readonly accelLowerLeadCycles: number;
  readonly accelLowerLeadMaxSec: number;
  readonly decelUpperRampCycles: number;
  readonly decelUpperRampMaxSec: number;
  readonly decelLowerLeadCycles: number;
  readonly decelLowerLeadMaxSec: number;
  readonly decelUpperHoldFloor: number;
  readonly reversalLowerLeadCycles: number;
  readonly reversalLowerLeadMaxSec: number;
}

export const DEFAULT_GAIT_TRANSITION_CONFIG: Readonly<GaitTransitionConfig> = Object.freeze({
  stanceStart: GAIT_STANCE_START,
  stanceEnd: GAIT_STANCE_END,
  accelUpperRampCycles: GAIT_ACCEL_UPPER_RAMP_CYCLES,
  accelUpperRampMaxSec: GAIT_ACCEL_UPPER_RAMP_MAX_SEC,
  accelLowerLeadCycles: GAIT_ACCEL_LOWER_LEAD_CYCLES,
  accelLowerLeadMaxSec: GAIT_ACCEL_LOWER_LEAD_MAX_SEC,
  decelUpperRampCycles: GAIT_DECEL_UPPER_RAMP_CYCLES,
  decelUpperRampMaxSec: GAIT_DECEL_UPPER_RAMP_MAX_SEC,
  decelLowerLeadCycles: GAIT_DECEL_LOWER_LEAD_CYCLES,
  decelLowerLeadMaxSec: GAIT_DECEL_LOWER_LEAD_MAX_SEC,
  decelUpperHoldFloor: GAIT_DECEL_UPPER_HOLD_FLOOR,
  reversalLowerLeadCycles: GAIT_REVERSAL_LOWER_LEAD_CYCLES,
  reversalLowerLeadMaxSec: GAIT_REVERSAL_LOWER_LEAD_MAX_SEC,
});

export interface GaitTransitionState {
  active: boolean;
  /** 0 = walk, 1 = run. */
  target: 0 | 1;
  upperRun: number;
  lowerRun: number;
  upperStartRun: number;
  upperHoldFloor: number;
  upperReleaseActive: boolean;
  upperReleaseStart: number;
  upperElapsedCycles: number;
  upperElapsedSec: number;
  upperRampCycles: number;
  upperRampMaxSec: number;
  gaitElapsedCycles: number;
  gaitElapsedSec: number;
  lowerLeadCycles: number;
  lowerLeadMaxSec: number;
  lowerStage: GaitLowerStage;
  lowerWindowHalf: 0 | 1;
  lowerStartRun: number;
  lowerCommitTarget: 0 | 1;
  lowerStartH: number;
  effectiveCycleSec: number;
  effectiveStrideM: number;
}

export interface BeginGaitTransitionParams {
  readonly target: GaitKind;
  readonly phase: number;
  readonly initRunWeight?: number;
  readonly stanceStart?: number;
  readonly stanceEnd?: number;
  readonly config?: Partial<GaitTransitionConfig>;
}

export interface GaitTransitionStepInput {
  readonly dt: number;
  readonly speed: number;
  readonly phase: number;
  readonly walkStrideM: number;
  readonly runStrideM: number;
  readonly stanceStart?: number;
  readonly stanceEnd?: number;
  /** Sum of any non-stride underlay clip weights currently fading out (clamped to [0, 1]). */
  readonly otherWeightSum?: number;
}

export interface GaitTransitionStepResult {
  dPhase: number;
  nextPhase: number;
  cycleRate: number;
  effectiveCycleSec: number;
  effectiveStrideM: number;
  upperRun: number;
  lowerRun: number;
  walkWeight: number;
  runWeight: number;
  lowerStage: GaitLowerStage;
  inStanceWindow: boolean;
  lowerTransitionTriggered: GaitKind | null;
  completed: boolean;
}

// Exact 16-point Gauss-Legendre quadrature nodes and weights mapped to [0, 1],
// matching avatar_motion_rig/gait_timing.py to IEEE-754 double precision.
const GL16_NODES = new Float64Array([
  0.005299532504175031, 0.0277124884633837, 0.06718439880608418, 0.12229779582249845,
  0.19106187779867811, 0.2709916111713863, 0.35919822461037054, 0.4524937450811813,
  0.5475062549188188, 0.6408017753896295, 0.7290083888286136, 0.8089381222013219,
  0.8777022041775016, 0.9328156011939158, 0.9722875115366163, 0.994700467495825,
]);

const GL16_WEIGHTS = new Float64Array([
  0.013576229705877027, 0.031126761969323805, 0.0475792558412465, 0.06231448562776697,
  0.07479799440828833, 0.08457825969750131, 0.0913017075224618, 0.09472530522753429,
  0.09472530522753429, 0.0913017075224618, 0.08457825969750131, 0.07479799440828833,
  0.06231448562776697, 0.0475792558412465, 0.031126761969323805, 0.013576229705877027,
]);

function clamp01Local(v: number): number {
  if (!Number.isFinite(v) || v <= 0) return 0;
  if (v >= 1) return 1;
  return v;
}

function wrapPhase01(phase: number): number {
  if (!Number.isFinite(phase)) return 0;
  const wrapped = ((phase % 1) + 1) % 1;
  return wrapped >= 1 ? 0 : wrapped;
}

/**
 * Clamped C1 cubic Hermite smoothstep (3u^2 - 2u^3), reflected at 0.5 so
 * near-saturation values stay strictly monotonic without 1-ulp reversal.
 */
export function hermiteSmoothstep(u: number): number {
  if (!Number.isFinite(u) || u <= 0) return 0;
  if (u >= 1) return 1;
  const x = u <= 0.5 ? u : 1 - u;
  const w = x * x * (3 - 2 * x);
  return u <= 0.5 ? w : 1 - w;
}

/** Evaluate C1 Hermite cycle duration T(u) between startDuration and endDuration for u in [0, 1]. */
export function evaluateCycleDuration(u: number, startDuration: number, endDuration: number): number {
  if (startDuration === endDuration) return startDuration;
  const t = clamp01Local(u);
  const v = 1 - t;
  return startDuration * (v * v) * (1 + 2 * t) + endDuration * (t * t) * (3 - 2 * t);
}

/**
 * Integrate reciprocal C1 Hermite cycle duration from time 0 to t (including pre-roll):
 *   Phi(t) = integral_0^t (1 / T(tau)) d tau
 * where T(tau) follows cubic Hermite smoothstep between tStart and tEnd and is constant outside.
 *
 * Uses geometric Gauss-Legendre-16 panels anchored at the faster endpoint for machine-precision
 * frame-rate-independent phase integration with zero heap allocations.
 */
export function progressIntegral(
  t: number,
  startDuration: number,
  endDuration: number,
  tStart = 0,
  tEnd = 1,
): number {
  if (
    !Number.isFinite(t)
    || !Number.isFinite(startDuration)
    || !Number.isFinite(endDuration)
    || !Number.isFinite(tStart)
    || !Number.isFinite(tEnd)
  ) {
    throw new RangeError('Expected finite real timing parameters for progressIntegral');
  }
  if (startDuration <= 0 || endDuration <= 0) {
    throw new RangeError('Cycle durations must be positive');
  }
  const interval = tEnd - tStart;
  if (interval <= 0 || !Number.isFinite(interval)) {
    throw new RangeError('Expected a positive finite transition interval [tStart, tEnd]');
  }
  if (startDuration === endDuration) {
    return t / startDuration;
  }

  const before = Math.min(t, tStart) - Math.min(0, tStart);
  const after = Math.max(t, tEnd) - Math.max(0, tEnd);
  let cycles = before / startDuration + after / endDuration;

  const fastFirst = startDuration < endDuration;
  const fast = fastFirst ? startDuration : endDuration;
  const slow = fastFirst ? endDuration : startDuration;
  const origin = fastFirst ? tStart : tEnd;
  const stop = fastFirst ? tEnd : tStart;
  const span = stop - origin;

  let edge = origin;
  let fraction = Math.sqrt(fast) / Math.sqrt(slow);
  while (edge !== stop) {
    const nextEdge = fraction >= 1 ? stop : origin + fraction * span;
    const lo = edge < nextEdge ? edge : nextEdge;
    const hi = edge < nextEdge ? nextEdge : edge;
    const a = hi < (lo > 0 ? lo : 0) ? hi : (lo > 0 ? lo : 0);
    const clampedT = t < lo ? lo : (t > hi ? hi : t);
    const width = clampedT - a;
    if (width !== 0) {
      let area = 0;
      const base = a - origin;
      for (let i = 0; i < 16; i++) {
        const u = (base + width * GL16_NODES[i]!) / span;
        const v = 1 - u;
        const dur = fast * (v * v) * (1 + 2 * u) + slow * (u * u) * (3 - 2 * u);
        area += GL16_WEIGHTS[i]! / dur;
      }
      cycles += width * area;
    }
    edge = nextEdge;
    fraction *= 2;
  }

  return cycles;
}

/**
 * Returns true when normalized gait phase lies inside either left ([stanceStart, stanceEnd])
 * or right ([stanceStart + 0.5, stanceEnd + 0.5]) single-support stance window.
 */
export function isInSingleSupportStance(
  phase: number,
  stanceStart = GAIT_STANCE_START,
  stanceEnd = GAIT_STANCE_END,
): boolean {
  if (!Number.isFinite(phase)) return false;
  const h = ((phase % 0.5) + 0.5) % 0.5;
  return h >= stanceStart - 1e-6 && h <= stanceEnd + 1e-6;
}

/**
 * Integrate variable-speed gait phase delta over dt using 4th-order Runge-Kutta (RK4)
 * against the C1 Hermite effective stride-length curve L_eff(u) = walkStrideM + (runStrideM - walkStrideM) * w(u).
 * Strictly monotonic and allocation-free.
 */
export function integrateGaitPhase(
  dt: number,
  speed: number,
  walkStrideM: number,
  runStrideM: number,
  hPrev: number,
  switching: boolean,
  lowerStartRun: number,
  lowerCommitTarget: number,
  lowerStartH: number,
  stanceEnd: number,
  currentLowerRun: number,
): number {
  if (!(dt > 0) || !(speed > 0)) return 0;
  const safeWalk = Math.max(1e-4, walkStrideM);
  const safeRun = Math.max(1e-4, runStrideM);
  const deltaLen = safeRun - safeWalk;
  if (!switching) {
    const strideLen = Math.max(1e-4, safeWalk + deltaLen * currentLowerRun);
    return (speed / strideLen) * dt;
  }
  const span = Math.max(1e-4, stanceEnd - lowerStartH);
  const deltaRun = lowerCommitTarget - lowerStartRun;

  // Inline 4-stage RK4 without closure allocation.
  const u1 = (hPrev - lowerStartH) / span;
  const k1 = speed / Math.max(1e-4, safeWalk + deltaLen * (lowerStartRun + deltaRun * hermiteSmoothstep(u1)));

  const u2 = (hPrev + 0.5 * dt * k1 - lowerStartH) / span;
  const k2 = speed / Math.max(1e-4, safeWalk + deltaLen * (lowerStartRun + deltaRun * hermiteSmoothstep(u2)));

  const u3 = (hPrev + 0.5 * dt * k2 - lowerStartH) / span;
  const k3 = speed / Math.max(1e-4, safeWalk + deltaLen * (lowerStartRun + deltaRun * hermiteSmoothstep(u3)));

  const u4 = (hPrev + dt * k3 - lowerStartH) / span;
  const k4 = speed / Math.max(1e-4, safeWalk + deltaLen * (lowerStartRun + deltaRun * hermiteSmoothstep(u4)));

  return (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4);
}

/** Allocate a fresh reusable GaitTransitionState (idle at walk). */
export function createGaitTransitionState(): GaitTransitionState {
  return {
    active: false,
    target: 0,
    upperRun: 0,
    lowerRun: 0,
    upperStartRun: 0,
    upperHoldFloor: 0,
    upperReleaseActive: false,
    upperReleaseStart: 0,
    upperElapsedCycles: 0,
    upperElapsedSec: 0,
    upperRampCycles: GAIT_ACCEL_UPPER_RAMP_CYCLES,
    upperRampMaxSec: GAIT_ACCEL_UPPER_RAMP_MAX_SEC,
    gaitElapsedCycles: 0,
    gaitElapsedSec: 0,
    lowerLeadCycles: GAIT_ACCEL_LOWER_LEAD_CYCLES,
    lowerLeadMaxSec: GAIT_ACCEL_LOWER_LEAD_MAX_SEC,
    lowerStage: 'idle',
    lowerWindowHalf: 0,
    lowerStartRun: 0,
    lowerCommitTarget: 0,
    lowerStartH: GAIT_STANCE_START,
    effectiveCycleSec: 0,
    effectiveStrideM: 0,
  };
}

/** Allocate a reusable step output object to avoid per-frame allocations. */
export function createGaitTransitionStepResult(): GaitTransitionStepResult {
  return {
    dPhase: 0,
    nextPhase: 0,
    cycleRate: 0,
    effectiveCycleSec: 0,
    effectiveStrideM: 0,
    upperRun: 0,
    lowerRun: 0,
    walkWeight: 1,
    runWeight: 0,
    lowerStage: 'idle',
    inStanceWindow: false,
    lowerTransitionTriggered: null,
    completed: false,
  };
}

/** Reset a GaitTransitionState to inactive defaults in place. */
export function resetGaitTransitionState(state: GaitTransitionState): void {
  state.active = false;
  state.target = 0;
  state.upperRun = 0;
  state.lowerRun = 0;
  state.upperStartRun = 0;
  state.upperHoldFloor = 0;
  state.upperReleaseActive = false;
  state.upperReleaseStart = 0;
  state.upperElapsedCycles = 0;
  state.upperElapsedSec = 0;
  state.upperRampCycles = GAIT_ACCEL_UPPER_RAMP_CYCLES;
  state.upperRampMaxSec = GAIT_ACCEL_UPPER_RAMP_MAX_SEC;
  state.gaitElapsedCycles = 0;
  state.gaitElapsedSec = 0;
  state.lowerLeadCycles = GAIT_ACCEL_LOWER_LEAD_CYCLES;
  state.lowerLeadMaxSec = GAIT_ACCEL_LOWER_LEAD_MAX_SEC;
  state.lowerStage = 'idle';
  state.lowerWindowHalf = 0;
  state.lowerStartRun = 0;
  state.lowerCommitTarget = 0;
  state.lowerStartH = GAIT_STANCE_START;
  state.effectiveCycleSec = 0;
  state.effectiveStrideM = 0;
}

/** Copy all scalar fields of a GaitTransitionState (e.g. across rig swaps). */
export function copyGaitTransitionState(
  dst: GaitTransitionState,
  src: Readonly<GaitTransitionState>,
): void {
  dst.active = src.active;
  dst.target = src.target;
  dst.upperRun = src.upperRun;
  dst.lowerRun = src.lowerRun;
  dst.upperStartRun = src.upperStartRun;
  dst.upperHoldFloor = src.upperHoldFloor;
  dst.upperReleaseActive = src.upperReleaseActive;
  dst.upperReleaseStart = src.upperReleaseStart;
  dst.upperElapsedCycles = src.upperElapsedCycles;
  dst.upperElapsedSec = src.upperElapsedSec;
  dst.upperRampCycles = src.upperRampCycles;
  dst.upperRampMaxSec = src.upperRampMaxSec;
  dst.gaitElapsedCycles = src.gaitElapsedCycles;
  dst.gaitElapsedSec = src.gaitElapsedSec;
  dst.lowerLeadCycles = src.lowerLeadCycles;
  dst.lowerLeadMaxSec = src.lowerLeadMaxSec;
  dst.lowerStage = src.lowerStage;
  dst.lowerWindowHalf = src.lowerWindowHalf;
  dst.lowerStartRun = src.lowerStartRun;
  dst.lowerCommitTarget = src.lowerCommitTarget;
  dst.lowerStartH = src.lowerStartH;
  dst.effectiveCycleSec = src.effectiveCycleSec;
  dst.effectiveStrideM = src.effectiveStrideM;
}

/**
 * Start or seamlessly reverse a staggered split-body walk <-> run transition.
 *
 * Returns `'walk' | 'run'` when an early mid-stance reversal immediately redirects
 * the lower-body handover (so foot-locking IK can refresh its contact snapshot), or `null`.
 */
export function beginGaitTransition(
  state: GaitTransitionState,
  params: BeginGaitTransitionParams,
): GaitKind | null {
  const cfg = params.config;
  const stanceStart = params.stanceStart ?? cfg?.stanceStart ?? DEFAULT_GAIT_TRANSITION_CONFIG.stanceStart;
  const stanceEnd = params.stanceEnd ?? cfg?.stanceEnd ?? DEFAULT_GAIT_TRANSITION_CONFIG.stanceEnd;
  const newTarget: 0 | 1 = params.target === 'run' ? 1 : 0;
  const wasActive = state.active;

  if (!wasActive) {
    const initRun = clamp01Local(params.initRunWeight ?? (newTarget === 1 ? 0 : 1));
    state.upperRun = initRun;
    state.lowerRun = initRun;
    state.lowerStage = 'idle';
    state.lowerCommitTarget = initRun >= 0.5 ? 1 : 0;
    state.lowerStartH = stanceStart;
  }

  const curPhase = wrapPhase01(params.phase);
  const isDecel = newTarget === 0;
  const upperDist = Math.abs(newTarget - state.upperRun);
  const scale = Math.max(0.25, upperDist);
  const leadScale = Math.max(0.35, upperDist);

  const baseUpperCycles = isDecel
    ? (cfg?.decelUpperRampCycles ?? DEFAULT_GAIT_TRANSITION_CONFIG.decelUpperRampCycles)
    : (cfg?.accelUpperRampCycles ?? DEFAULT_GAIT_TRANSITION_CONFIG.accelUpperRampCycles);
  const baseUpperMaxSec = isDecel
    ? (cfg?.decelUpperRampMaxSec ?? DEFAULT_GAIT_TRANSITION_CONFIG.decelUpperRampMaxSec)
    : (cfg?.accelUpperRampMaxSec ?? DEFAULT_GAIT_TRANSITION_CONFIG.accelUpperRampMaxSec);
  const baseLeadCycles = isDecel
    ? (cfg?.decelLowerLeadCycles ?? DEFAULT_GAIT_TRANSITION_CONFIG.decelLowerLeadCycles)
    : (cfg?.accelLowerLeadCycles ?? DEFAULT_GAIT_TRANSITION_CONFIG.accelLowerLeadCycles);
  const baseLeadMaxSec = isDecel
    ? (cfg?.decelLowerLeadMaxSec ?? DEFAULT_GAIT_TRANSITION_CONFIG.decelLowerLeadMaxSec)
    : (cfg?.accelLowerLeadMaxSec ?? DEFAULT_GAIT_TRANSITION_CONFIG.accelLowerLeadMaxSec);
  const decelHold = clamp01Local(
    cfg?.decelUpperHoldFloor ?? DEFAULT_GAIT_TRANSITION_CONFIG.decelUpperHoldFloor,
  );

  state.active = true;
  state.target = newTarget;
  state.upperStartRun = state.upperRun;
  state.upperReleaseActive = false;
  state.upperReleaseStart = state.upperRun;
  state.upperElapsedCycles = 0;
  state.upperElapsedSec = 0;
  state.upperRampCycles = Math.max(0.10, baseUpperCycles * scale);
  state.upperRampMaxSec = Math.max(0.08, baseUpperMaxSec * scale);
  state.gaitElapsedCycles = 0;
  state.gaitElapsedSec = 0;
  state.lowerLeadCycles = baseLeadCycles * leadScale;
  state.lowerLeadMaxSec = baseLeadMaxSec * leadScale;

  let immediateLowerRedirect: GaitKind | null = null;
  if (Math.abs(state.lowerRun - newTarget) <= 1e-6) {
    // Reversed before lower body committed: legs remain cleanly in target gait.
    state.lowerRun = newTarget;
    state.lowerStage = 'idle';
    state.lowerCommitTarget = newTarget;
    state.upperHoldFloor = 0;
  } else if (state.lowerStage === 'switching') {
    state.upperHoldFloor = 0;
    const winBase = state.lowerWindowHalf * 0.5;
    const hCur = ((curPhase - winBase) % 1 + 1) % 1;
    const remaining = stanceEnd - hCur;
    if (remaining >= 0.06 && Math.abs(newTarget - state.lowerRun) <= 0.55) {
      // Early inside stance window: reverse lower handover smoothly within remaining single support.
      state.lowerStartRun = state.lowerRun;
      state.lowerCommitTarget = newTarget;
      state.lowerStartH = hCur;
      immediateLowerRedirect = newTarget === 1 ? 'run' : 'walk';
    }
    // Otherwise let the active stance handover finish before flight, then return at the next stance window.
  } else {
    state.lowerStage = 'waiting';
    // On Run -> Walk deceleration, keep a mild upper-body jog carry (>= 0.35) while legs are still in run
    // so arms never hang straight at U=0 while legs bound at L=1.
    state.upperHoldFloor = isDecel ? Math.min(state.upperRun, decelHold) : 0;
  }

  return immediateLowerRedirect;
}

/**
 * Advance an active staggered split-body gait transition by one frame.
 *
 * Guarantees:
 * - Strict partition of unity: `walkWeight + runWeight + clampedOtherWeightSum === 1.0`.
 * - Lower-body blending (`0 < lowerRun < 1`) occurs strictly inside either-foot single-support stance.
 * - Continuous C1 Hermite RK4 cadence phase integration (zero cadence pop).
 * - Zero per-frame heap allocations when passing a reusable `out` result.
 */
export function stepGaitTransition(
  state: GaitTransitionState,
  input: GaitTransitionStepInput,
  config?: Partial<GaitTransitionConfig>,
  out?: GaitTransitionStepResult,
): GaitTransitionStepResult {
  const result = out ?? createGaitTransitionStepResult();
  const dt = Number.isFinite(input.dt) && input.dt > 0 ? input.dt : 0;
  const speed = Number.isFinite(input.speed) && input.speed > 0 ? input.speed : 0;
  const prevPhase = wrapPhase01(input.phase);
  const stanceStart = input.stanceStart ?? config?.stanceStart ?? DEFAULT_GAIT_TRANSITION_CONFIG.stanceStart;
  const stanceEnd = input.stanceEnd ?? config?.stanceEnd ?? DEFAULT_GAIT_TRANSITION_CONFIG.stanceEnd;
  const reversalLeadCycles = config?.reversalLowerLeadCycles ?? DEFAULT_GAIT_TRANSITION_CONFIG.reversalLowerLeadCycles;
  const reversalLeadMaxSec = config?.reversalLowerLeadMaxSec ?? DEFAULT_GAIT_TRANSITION_CONFIG.reversalLowerLeadMaxSec;
  const decelHold = clamp01Local(config?.decelUpperHoldFloor ?? DEFAULT_GAIT_TRANSITION_CONFIG.decelUpperHoldFloor);

  const walkStrideM = Math.max(1e-4, input.walkStrideM);
  const runStrideM = Math.max(1e-4, input.runStrideM);
  const otherWeightSum = clamp01Local(input.otherWeightSum ?? 0);

  const winBase = state.lowerWindowHalf * 0.5;
  const hPrevForWindow = ((prevPhase - winBase) % 1 + 1) % 1;

  // 1. Continuous C1 Hermite RK4 cadence phase integration.
  const dPhase = integrateGaitPhase(
    dt,
    speed,
    walkStrideM,
    runStrideM,
    hPrevForWindow,
    state.lowerStage === 'switching',
    state.lowerStartRun,
    state.lowerCommitTarget,
    state.lowerStartH,
    stanceEnd,
    state.lowerRun,
  );
  const currentStrideM = walkStrideM + (runStrideM - walkStrideM) * state.lowerRun;
  const cycleRate = dt > 0 ? dPhase / dt : (speed > 0 ? speed / currentStrideM : 0);
  const effectiveCycleSec = cycleRate > 1e-6 ? 1 / cycleRate : 0;
  state.effectiveStrideM = currentStrideM;
  state.effectiveCycleSec = effectiveCycleSec;

  const unwrappedNext = prevPhase + dPhase;
  const nextPhase = wrapPhase01(unwrappedNext);

  // 2. Advance cycle & wall-clock timers and compute upper-body lead (with decel hold floor).
  state.gaitElapsedCycles += dPhase;
  state.upperElapsedCycles += dPhase;
  if (speed > 1e-4 && dt > 0) {
    state.gaitElapsedSec += dt;
    state.upperElapsedSec += dt;
  }
  const uUpperCycle = state.upperRampCycles > 0 ? state.upperElapsedCycles / state.upperRampCycles : 1;
  const uUpperSec = state.upperRampMaxSec > 0 ? state.upperElapsedSec / state.upperRampMaxSec : 1;
  const uUpper = Math.min(1, Math.max(uUpperCycle, uUpperSec));

  if (state.lowerStage === 'waiting' && state.target === 0 && state.upperHoldFloor > 0) {
    const heldTarget = state.upperHoldFloor;
    state.upperRun = state.upperStartRun + (heldTarget - state.upperStartRun) * hermiteSmoothstep(uUpper);
  } else if (!state.upperReleaseActive) {
    state.upperRun = state.upperStartRun + (state.target - state.upperStartRun) * hermiteSmoothstep(uUpper);
  }

  // 3. Either-foot single-support stance-gated lower-body handover.
  let lowerTransitionTriggered: GaitKind | null = null;
  const isDecel = state.target === 0;
  const lowerLeadSatisfied =
    state.gaitElapsedCycles >= state.lowerLeadCycles || state.gaitElapsedSec >= state.lowerLeadMaxSec;
  const minUpperProgress = isDecel ? 0.35 : 0.5;

  if (state.lowerStage === 'waiting' && lowerLeadSatisfied && uUpper >= minUpperProgress) {
    const hNext = ((nextPhase % 0.5) + 0.5) % 0.5;
    const halfNext: 0 | 1 = nextPhase < 0.5 ? 0 : 1;
    const prevHalfStart = Math.floor(prevPhase * 2) * 0.5 + stanceStart;
    const crossedStart =
      (prevHalfStart > prevPhase - 1e-9 && prevHalfStart <= unwrappedNext + 1e-9)
      || (prevHalfStart + 0.5 > prevPhase - 1e-9 && prevHalfStart + 0.5 <= unwrappedNext + 1e-9);
    const stanceWidth = Math.max(1e-4, stanceEnd - stanceStart);
    const maxEntryFrac = isDecel ? 0.55 : 0.45;
    const earlyInWindow = hNext >= stanceStart - 1e-6 && hNext <= stanceStart + stanceWidth * maxEntryFrac;

    if (crossedStart && hNext >= stanceEnd) {
      // Single large dt stepped across the entire stance window: finish cleanly without stalling.
      state.lowerRun = state.target;
      state.lowerStage = 'idle';
      state.lowerCommitTarget = state.target;
      state.upperHoldFloor = 0;
      state.upperReleaseActive = false;
      state.upperRun = state.target;
      lowerTransitionTriggered = state.target === 1 ? 'run' : 'walk';
    } else if ((crossedStart && hNext < stanceEnd) || earlyInWindow) {
      state.lowerStage = 'switching';
      state.lowerWindowHalf = halfNext;
      state.lowerStartRun = state.lowerRun;
      state.lowerCommitTarget = state.target;
      state.lowerStartH = crossedStart ? stanceStart : Math.min(hNext, stanceEnd - 0.04);
      lowerTransitionTriggered = state.lowerCommitTarget === 1 ? 'run' : 'walk';

      if (state.target === 0 && state.upperHoldFloor > 0) {
        // Release partial deceleration upper-body hold synchronously across the stance switch.
        state.upperReleaseActive = true;
        state.upperReleaseStart = state.upperRun;
        state.upperHoldFloor = 0;
      }

      if (crossedStart) {
        const uInit = (hNext - state.lowerStartH) / Math.max(1e-4, stanceEnd - state.lowerStartH);
        const sInit = hermiteSmoothstep(uInit);
        state.lowerRun = state.lowerStartRun + (state.lowerCommitTarget - state.lowerStartRun) * sInit;
        if (state.upperReleaseActive) {
          state.upperRun = state.upperReleaseStart + (state.target - state.upperReleaseStart) * sInit;
        }
      }
    }
  } else if (state.lowerStage === 'switching') {
    const hNextUnwrapped = hPrevForWindow + dPhase;
    const uLower = (hNextUnwrapped - state.lowerStartH) / Math.max(1e-4, stanceEnd - state.lowerStartH);
    if (uLower >= 1) {
      state.lowerRun = state.lowerCommitTarget;
      if (state.upperReleaseActive) {
        state.upperRun = state.target;
        state.upperReleaseActive = false;
      }
      if (state.lowerRun !== state.target) {
        // Late reversal committed cleanly into pure gait before flight; schedule swift return at next stance.
        state.lowerStage = 'waiting';
        state.gaitElapsedCycles = 0;
        state.gaitElapsedSec = 0;
        state.lowerLeadCycles = reversalLeadCycles;
        state.lowerLeadMaxSec = reversalLeadMaxSec;
        state.upperHoldFloor = state.target === 0 ? Math.min(state.upperRun, decelHold) : 0;
      } else {
        state.lowerStage = 'idle';
      }
    } else {
      const sLower = hermiteSmoothstep(uLower);
      state.lowerRun = state.lowerStartRun + (state.lowerCommitTarget - state.lowerStartRun) * sLower;
      if (state.upperReleaseActive) {
        state.upperRun = state.upperReleaseStart + (state.target - state.upperReleaseStart) * sLower;
      }
    }
  }

  // 4. Exact partition of unity weights: walkWeight + runWeight + otherWeightSum === 1.
  const strideSum = Math.max(0, 1 - otherWeightSum);
  let runWeight = strideSum * clamp01Local(state.lowerRun);
  let walkWeight = strideSum - runWeight;

  // 5. Completion check once upper, lower, and any underlay clips have converged.
  const completed =
    state.lowerStage === 'idle'
    && otherWeightSum <= 1e-6
    && Math.abs(state.upperRun - state.target) <= 1e-6
    && Math.abs(state.lowerRun - state.target) <= 1e-6;

  if (completed) {
    state.upperRun = state.target;
    state.lowerRun = state.target;
    state.upperHoldFloor = 0;
    state.upperReleaseActive = false;
    state.active = false;
    runWeight = state.target === 1 ? 1 : 0;
    walkWeight = state.target === 1 ? 0 : 1;
  }

  result.dPhase = dPhase;
  result.nextPhase = nextPhase;
  result.cycleRate = cycleRate;
  result.effectiveCycleSec = effectiveCycleSec;
  result.effectiveStrideM = currentStrideM;
  result.upperRun = state.upperRun;
  result.lowerRun = state.lowerRun;
  result.walkWeight = walkWeight;
  result.runWeight = runWeight;
  result.lowerStage = state.lowerStage;
  result.inStanceWindow = isInSingleSupportStance(nextPhase, stanceStart, stanceEnd);
  result.lowerTransitionTriggered = lowerTransitionTriggered;
  result.completed = completed;
  return result;
}
