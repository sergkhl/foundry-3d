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
export declare const GAIT_STANCE_START = 0.11;
export declare const GAIT_STANCE_END = 0.245;
/** Acceleration (Walk -> Run) timing defaults: natural anticipatory upper-body lead before stance-gated leg switch. */
export declare const GAIT_ACCEL_UPPER_RAMP_CYCLES = 0.45;
export declare const GAIT_ACCEL_UPPER_RAMP_MAX_SEC = 0.26;
export declare const GAIT_ACCEL_LOWER_LEAD_CYCLES = 0.55;
export declare const GAIT_ACCEL_LOWER_LEAD_MAX_SEC = 0.34;
/**
 * Deceleration (Run -> Walk) asymmetric timing defaults:
 * shorter lead + <= 0.30-0.35 s wall-clock cap + partial upper-body hold (U >= 0.35)
 * until either-foot stance gating engages, eliminating slow-cadence split-body dissociation.
 */
export declare const GAIT_DECEL_UPPER_RAMP_CYCLES = 0.3;
export declare const GAIT_DECEL_UPPER_RAMP_MAX_SEC = 0.22;
export declare const GAIT_DECEL_LOWER_LEAD_CYCLES = 0.28;
export declare const GAIT_DECEL_LOWER_LEAD_MAX_SEC = 0.22;
export declare const GAIT_DECEL_UPPER_HOLD_FLOOR = 0.35;
/** Swift return lead when a late reversal finishes the current stance handover before flight. */
export declare const GAIT_REVERSAL_LOWER_LEAD_CYCLES = 0.12;
export declare const GAIT_REVERSAL_LOWER_LEAD_MAX_SEC = 0.1;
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
export declare const DEFAULT_GAIT_TRANSITION_CONFIG: Readonly<GaitTransitionConfig>;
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
/**
 * Clamped C1 cubic Hermite smoothstep (3u^2 - 2u^3), reflected at 0.5 so
 * near-saturation values stay strictly monotonic without 1-ulp reversal.
 */
export declare function hermiteSmoothstep(u: number): number;
/** Evaluate C1 Hermite cycle duration T(u) between startDuration and endDuration for u in [0, 1]. */
export declare function evaluateCycleDuration(u: number, startDuration: number, endDuration: number): number;
/**
 * Integrate reciprocal C1 Hermite cycle duration from time 0 to t (including pre-roll):
 *   Phi(t) = integral_0^t (1 / T(tau)) d tau
 * where T(tau) follows cubic Hermite smoothstep between tStart and tEnd and is constant outside.
 *
 * Uses geometric Gauss-Legendre-16 panels anchored at the faster endpoint for machine-precision
 * frame-rate-independent phase integration with zero heap allocations.
 */
export declare function progressIntegral(t: number, startDuration: number, endDuration: number, tStart?: number, tEnd?: number): number;
/**
 * Returns true when normalized gait phase lies inside either left ([stanceStart, stanceEnd])
 * or right ([stanceStart + 0.5, stanceEnd + 0.5]) single-support stance window.
 */
export declare function isInSingleSupportStance(phase: number, stanceStart?: number, stanceEnd?: number): boolean;
/**
 * Integrate variable-speed gait phase delta over dt using 4th-order Runge-Kutta (RK4)
 * against the C1 Hermite effective stride-length curve L_eff(u) = walkStrideM + (runStrideM - walkStrideM) * w(u).
 * Strictly monotonic and allocation-free.
 */
export declare function integrateGaitPhase(dt: number, speed: number, walkStrideM: number, runStrideM: number, hPrev: number, switching: boolean, lowerStartRun: number, lowerCommitTarget: number, lowerStartH: number, stanceEnd: number, currentLowerRun: number): number;
/** Allocate a fresh reusable GaitTransitionState (idle at walk). */
export declare function createGaitTransitionState(): GaitTransitionState;
/** Allocate a reusable step output object to avoid per-frame allocations. */
export declare function createGaitTransitionStepResult(): GaitTransitionStepResult;
/** Reset a GaitTransitionState to inactive defaults in place. */
export declare function resetGaitTransitionState(state: GaitTransitionState): void;
/** Copy all scalar fields of a GaitTransitionState (e.g. across rig swaps). */
export declare function copyGaitTransitionState(dst: GaitTransitionState, src: Readonly<GaitTransitionState>): void;
/**
 * Start or seamlessly reverse a staggered split-body walk <-> run transition.
 *
 * Returns `'walk' | 'run'` when an early mid-stance reversal immediately redirects
 * the lower-body handover (so foot-locking IK can refresh its contact snapshot), or `null`.
 */
export declare function beginGaitTransition(state: GaitTransitionState, params: BeginGaitTransitionParams): GaitKind | null;
/**
 * Advance an active staggered split-body gait transition by one frame.
 *
 * Guarantees:
 * - Strict partition of unity: `walkWeight + runWeight + clampedOtherWeightSum === 1.0`.
 * - Lower-body blending (`0 < lowerRun < 1`) occurs strictly inside either-foot single-support stance.
 * - Continuous C1 Hermite RK4 cadence phase integration (zero cadence pop).
 * - Zero per-frame heap allocations when passing a reusable `out` result.
 */
export declare function stepGaitTransition(state: GaitTransitionState, input: GaitTransitionStepInput, config?: Partial<GaitTransitionConfig>, out?: GaitTransitionStepResult): GaitTransitionStepResult;
