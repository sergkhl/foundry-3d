import { MAX_EYE_YAW_RAD } from '@foundry-3d/avatar-mocap-sdk';
import { clamp01 } from './arkitNames.js';
import { lerp, smooth } from './motionMath.js';
export const ARTICULATOR_OMEGA = Object.freeze({
    jaw: 18,
    lipsFast: 26,
    lipsSlow: 18,
    tongue: 24,
    eyelidClose: 56,
    eyelidOpen: 24,
    eyes: 110,
    upperFace: 15,
    headNeck: 10,
});
/** Per-group maximum slew rate (units/s for morphs, rad/s for joints).
 * Prevents any single render tick or 30 Hz quantization step from snapping the mouth. */
export const ARTICULATOR_MAX_SLEW = Object.freeze({
    jaw: 7.2,
    lipsFast: 11.0,
    lipsSlow: 8.6,
    tongue: 11.5,
    eyelidClose: Infinity,
    eyelidOpen: Infinity,
    eyes: Infinity,
    upperFace: 8.0,
    headNeck: 4.5,
});
const FAST_LIP_CHANNELS = new Set([
    'mouthClose',
    'mouthPressLeft', 'mouthPressRight',
    'mouthRollLower', 'mouthRollUpper',
    'mouthLowerDownLeft', 'mouthLowerDownRight',
    'mouthUpperUpLeft', 'mouthUpperUpRight',
]);
function group(key) {
    if (key.startsWith('jaw'))
        return 'jaw';
    if (FAST_LIP_CHANNELS.has(key))
        return 'lipsFast';
    if (key.startsWith('mouth'))
        return 'lipsSlow';
    if (key === 'tongueOut')
        return 'tongue';
    if (key.startsWith('eyeBlink'))
        return 'eyelidClose';
    if (key.startsWith('eyeLook') || key.includes('Eye'))
        return 'eyes';
    if (key.startsWith('head') || key.startsWith('neck'))
        return 'headNeck';
    return 'upperFace';
}
const RAD_TO_DEG = 180 / Math.PI;
const NORM_EYE_DEG = MAX_EYE_YAW_RAD * RAD_TO_DEG;
class Channel {
    value = 0;
    velocity = 0;
    target = 0;
    start = 0;
    elapsed = 0;
    duration = 0;
    kind;
    signed;
    constructor(key) {
        this.kind = group(key);
        this.signed = key.endsWith('Rad');
    }
    snap(value) {
        this.velocity = this.duration = 0;
        return this.value = this.target = value;
    }
    step(goal, dt, _timed) {
        const target = this.signed ? (Number.isFinite(goal) ? goal : 0) : clamp01(goal);
        if (!(dt > 0) || !Number.isFinite(dt) || dt > 3)
            return this.snap(target);
        const prev = this.value;
        const delta = target - prev;
        if (Math.abs(delta) < 1e-7 && Math.abs(this.velocity) < 1e-6)
            return this.snap(target);
        const change = target - this.target;
        this.target = target;
        if (this.kind === 'eyes') {
            // Large changes are ballistic with human main-sequence duration (25 + 2.4 * ampDeg ms).
            // Smooth-pursuit micro-corrections settle on a fast spring without restarting a dart.
            if (Math.abs(change) > (this.signed ? 0.012 : 0.025)) {
                this.start = prev;
                this.elapsed = this.velocity = 0;
                const ampDeg = Math.abs(delta) * (this.signed ? RAD_TO_DEG : NORM_EYE_DEG);
                this.duration = 0.025 + 0.0024 * ampDeg;
            }
            if (this.duration) {
                this.elapsed += dt;
                if (this.elapsed + 1e-9 >= this.duration)
                    return this.snap(target);
                const dart = lerp(this.start, target, smooth(this.elapsed / this.duration));
                // A small correction during the dart can move its endpoint behind
                // the eye. Never retreat past the current position on that tick.
                return this.value = delta > 0 ? Math.min(target, Math.max(prev, dart))
                    : Math.max(target, Math.min(prev, dart));
            }
        }
        const eyelid = this.kind === 'eyelidClose';
        const mode = eyelid && delta < 0 ? 'eyelidOpen' : this.kind;
        const omega = ARTICULATOR_OMEGA[mode];
        const maxSlew = ARTICULATOR_MAX_SLEW[mode];
        // Exact critically-damped spring: x(t) - goal = (e + (v + omega*e)t) exp(-omega*t).
        // Cap incoming velocity toward target at critical braking speed to prevent overshoot,
        // while preserving damped momentum (bounded by maxSlew) on reversals so velocity stays C1
        // continuous instead of hard-zeroing into a jerk.
        const error = prev - target;
        const v = this.velocity * error < 0
            ? Math.sign(this.velocity) * Math.min(Math.abs(this.velocity), omega * Math.abs(error), maxSlew)
            : Math.sign(this.velocity) * Math.min(Math.abs(this.velocity), maxSlew);
        const c = v + omega * error;
        const decay = Math.exp(-omega * dt);
        let nextValue = target + (error + c * dt) * decay;
        let nextVelocity = (v - c * omega * dt) * decay;
        if (Number.isFinite(maxSlew)) {
            const maxStep = maxSlew * dt;
            const stepDelta = nextValue - prev;
            if (Math.abs(stepDelta) > maxStep) {
                nextValue = prev + Math.sign(stepDelta) * maxStep;
                nextVelocity = Math.sign(stepDelta) * maxSlew;
            }
            else if (Math.abs(nextVelocity) > maxSlew) {
                nextVelocity = Math.sign(nextVelocity) * maxSlew;
            }
        }
        if (!this.signed) {
            if (nextValue <= 0) {
                nextValue = 0;
                if (nextVelocity < 0)
                    nextVelocity = 0;
            }
            else if (nextValue >= 1) {
                nextValue = 1;
                if (nextVelocity > 0)
                    nextVelocity = 0;
            }
        }
        this.value = nextValue;
        this.velocity = nextVelocity;
        const snapErr = eyelid ? 1e-4 : 1e-6;
        if (Math.abs(this.value - target) < snapErr && Math.abs(this.velocity) <= omega * (eyelid ? 2e-3 : 1e-4)) {
            return this.snap(target);
        }
        return this.value;
    }
}
/** Stateful scalar bank for a single face. Call once per driven channel per
 * tick. Zero dt samples and resets that channel's pose and velocity exactly. */
export class ArticulatorDynamics {
    channels = {};
    step(key, target, dt, timed = false) {
        return (this.channels[key] ??= new Channel(key)).step(target, dt, timed);
    }
    value(key) {
        return this.channels[key]?.value ?? 0;
    }
    reset() {
        this.channels = {};
    }
}
