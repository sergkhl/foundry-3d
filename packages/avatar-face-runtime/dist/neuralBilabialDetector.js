import { ARKIT_INDEX, clamp01 } from './arkitNames.js';
import { smooth } from './motionMath.js';
import { isRawLam } from './speechCalibration.js';
const ATTACK_SEC = 0.032; // 32 ms smooth closure ramp (25-35 ms target)
const RELEASE_SEC = 0.046; // 46 ms smooth opening ramp (40-50 ms target)
/** Soft continuous bilabial closure envelope for raw LAM streams.
 * Emits a smooth [0, 1] ramp (32 ms attack, 46 ms release) instead of binary 0/1 snaps. */
export class NeuralBilabialDetector {
    lastClose = 0;
    lastEnergy = 0;
    lastPucker = 0;
    peak = 0;
    trough = 0;
    ageSec = 0;
    level = 0;
    sample(speech, dt) {
        if (!speech || !isRawLam(speech)) {
            this.lastClose = this.lastEnergy = this.lastPucker = 0;
            this.peak = this.trough = this.ageSec = this.level = 0;
            return 0;
        }
        // Zero-easing pose sweeps still sample successive 30 Hz LAM packets.
        const step = dt > 0 && Number.isFinite(dt) ? dt : 1 / 30;
        const w = speech.weights, i = ARKIT_INDEX;
        const jaw = w[i.jawOpen], close = clamp01(w[i.mouthClose]), energy = clamp01(speech.energy);
        const pucker = w[i.mouthPucker];
        const delta = close - this.lastClose;
        const burst = energy - this.lastEnergy > 0.2;
        const puckering = pucker > this.lastPucker;
        this.lastClose = close;
        this.lastEnergy = energy;
        this.lastPucker = pucker;
        const active = this.detectCrest(w, jaw, close, energy, pucker, delta, burst, puckering, step);
        if (active) {
            this.level = Math.min(1, this.level + step / ATTACK_SEC);
        }
        else {
            this.level = Math.max(0, this.level - step / RELEASE_SEC);
        }
        return smooth(this.level);
    }
    detectCrest(w, jaw, close, energy, pucker, delta, burst, puckering, step) {
        const i = ARKIT_INDEX;
        // A small jaw alone also occurs at rest. Require absolute closure effort
        // and dominance over the jaw in the raw packet.
        const narrow = jaw < 0.12 && close >= 0.055 && close >= 1.5 * jaw;
        if (this.peak) {
            this.ageSec += step;
            this.peak = Math.max(this.peak, close);
            // The ratio can stay high well into a vowel. Release on the first
            // burst past the crest, a clear fall, or 100 ms of sustained contact.
            const release = delta <= 0 && (burst || (energy > 0.3 && close < this.peak));
            if (narrow && !release && close >= 0.85 * this.peak && this.ageSec < 0.1 - 1e-6)
                return true;
            this.peak = 0;
            this.trough = close;
            return false;
        }
        // A second stop can occur before the jaw opens again. Require a new
        // upswing from the intervening minimum so a flat tail cannot re-trigger.
        this.trough = Math.min(this.trough, close);
        if (!narrow || close < 1.25 * this.trough)
            return false;
        const pressed = Math.min(w[i.mouthPressLeft], w[i.mouthPressRight]) >= 0.015;
        // A slow render tick can skip the crest. Allow one 8-bit step plus
        // Float32 rounding only if a bilateral press confirms it before the burst.
        const falling = delta < -1 / 255 - 1e-7;
        if (delta <= 0 && (!pressed || falling || burst))
            return false;
        // A quiet stop almost shuts the jaw. Voiced /m/ and /b/ can instead
        // show a strong close and very little upper lift relative to lowerDown.
        const lower = (w[i.mouthLowerDownLeft] + w[i.mouthLowerDownRight]) * 0.5;
        const upper = (w[i.mouthUpperUpLeft] + w[i.mouthUpperUpRight]) * 0.5;
        const smallJaw = jaw < 0.035;
        const strong = close >= 0.08 && close - jaw >= 0.05;
        const tucked = close >= 1.8 * jaw && lower >= 0.3;
        const closing = (strong || tucked) && (smallJaw || upper <= 0.15 * lower);
        if (!pressed && !closing && !(smallJaw && energy < 0.25))
            return false;
        // Rounded vowels also narrow the jaw. LAM's funnel is weaker than
        // pucker. Compare their combined strength with the closing effort.
        // Allow more rounding on a fast stop than on a slow, protruding vowel.
        const round = pucker + 1.5 * w[i.mouthFunnel];
        const lifting = puckering && upper > 2 * jaw && energy > 0.05;
        const protruding = delta < 0.2 * step || (puckering && energy > 0.4);
        if (round > 3.3 * close || (protruding && round > 2.6 * close) || (lifting && round > 1.6 * close)) {
            return false;
        }
        this.peak = close;
        this.ageSec = 0;
        return true;
    }
}
