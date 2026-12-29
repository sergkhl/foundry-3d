import { MAX_EYE_PITCH_RAD, MAX_EYE_YAW_RAD } from '@foundry-3d/avatar-mocap-sdk';
import { clamp01 } from './arkitNames.js';
import { bounded, lerp, smooth } from './motionMath.js';

const RAD_TO_DEG = 180 / Math.PI;

/** Stateless integer hash. Sampling one feature never advances another's sequence. */
export function noise(seed: number, index: number): number {
  let x = Math.imul(index, 0x9e3779b1) ^ seed;
  x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
  x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
  return ((x ^ (x >>> 16)) >>> 0) / 0x100000000;
}

/** Three octaves of smooth signed value noise in [-1, 1]. */
export function fbm1d(time: number, seed = 0): number {
  let sum = 0;
  for (let i = 0; i < 3; i++) {
    const k = Math.floor(time), lane = seed + i * 3719;
    sum += (lerp(noise(lane, k), noise(lane, k + 1), smooth(time - k)) * 2 - 1) / (1 << i);
    time *= 2.03;
  }
  return sum / 1.75;
}

export interface IdleLifeOptions {
  seed?: number;
  archetype?: 'realistic' | 'stylized';
}

export interface IdleLifeInput {
  activity?: string;
  stress?: number;
  speaking?: boolean;
  reaction?: number;
  reducedMotion?: boolean;
  paused?: boolean;
}

const neutralWeights = {
  eyeBlinkLeft: 0, eyeBlinkRight: 0, jawOpen: 0, noseSneerLeft: 0, noseSneerRight: 0,
  browInnerUp: 0, browOuterUpLeft: 0, browOuterUpRight: 0, browDownLeft: 0, browDownRight: 0,
  mouthDimpleLeft: 0, mouthDimpleRight: 0, mouthSmileLeft: 0, mouthSmileRight: 0,
  mouthPressLeft: 0, mouthPressRight: 0, cheekSquintLeft: 0, cheekSquintRight: 0,
};

export interface IdleLifePose {
  readonly weights: Readonly<typeof neutralWeights>;
  /** Total drift before distributing it between the head and neck. */
  readonly headYawRad: number;
  readonly headPitchRad: number;
  readonly headRollRad: number;
  /** Normalized fixation (including slow ocular micro-drift) and VOR-corrected eye offsets. */
  readonly fixationX: number;
  readonly fixationY: number;
  readonly gazeX: number;
  readonly gazeY: number;
  readonly pupilScale: number;
}

const rest = {
  headYawRad: 0, headPitchRad: 0, headRollRad: 0, fixationX: 0, fixationY: 0, gazeX: 0, gazeY: 0, pupilScale: 1,
};

function lid(age: number, hold: number, release: number): number {
  return smooth(age / 0.055) * (1 - smooth((age - 0.055 - hold) / release));
}

function pulse(time: number, seed: number): number {
  const span = 4.4, slot = Math.floor(time / span);
  if (noise(seed + 7, slot) >= 0.45) return 0;
  // Leave a quiet margin at both ends so adjacent events cannot run together.
  const duration = 0.45 + 0.60 * noise(seed + 1, slot);
  const start = 0.2 + noise(seed, slot) * (span - duration - 0.4);
  const phase = (time - slot * span - start) / duration;
  const amplitude = 0.75 + 0.25 * noise(seed + 3, slot);
  return amplitude * smooth(phase / 0.36) * (1 - smooth((phase - 0.36) / 0.64));
}

/** Schedules events in seconds, independently of render cadence. Procedural
 * offsets are additive, so disabling this layer never alters a tracked pose. */
export class IdleLifeEngine {
  private readonly seed: number;
  private readonly scale: number;
  private readonly pose = { ...rest, weights: { ...neutralWeights } };
  private lastTime = -1;
  private speaking = false;
  private nextDart = 0;
  private dartTime = -1;
  private dartDuration = 0.032;
  private dartCount = 0;
  private fromX = 0;
  private fromY = 0;
  private toX = 0;
  private toY = 0;
  private nextBlink = 0;
  private blinkTime = -1;
  private blinkCount = 0;
  private lag = 0;
  private hold = 0;
  private release = 0;
  private peak = 0;
  private doubleDelay = Infinity;

  constructor(options: IdleLifeOptions = {}) {
    this.seed = (options.seed ?? 17) | 0;
    this.scale = options.archetype === 'stylized' ? 1.14 : 1;
  }

  private reset(time: number): void {
    // Limit catch-up after seeking an absolute host clock far from zero.
    const epoch = time > 3600 ? Math.floor(time / 60) * 60 - 8 : 0;
    this.fromX = this.fromY = this.toX = this.toY = 0;
    this.dartCount = this.blinkCount = epoch;
    this.dartTime = this.blinkTime = epoch - 3;
    this.nextBlink = epoch + 1.1 + 1.6 * noise(this.seed, 37);
    this.nextDart = epoch + 0.7 + noise(this.seed, 53);
    this.speaking = false;
  }

  private blink(t: number, stress: number, attentive: boolean): void {
    const k = ++this.blinkCount * 10, seed = this.seed + 271;
    this.blinkTime = t;
    const interval = 2.2 + 4 * noise(seed, k);
    this.nextBlink = t + Math.max(2.2, Math.min(6.2, interval * (1 + (attentive ? 0.07 : 0) - 0.24 * stress)));
    // Realistic human fellow-eye blink asynchrony: 1-4 ms.
    this.lag = (0.001 + 0.003 * noise(seed, k + 1)) * (noise(seed, k + 2) < 0.5 ? -1 : 1);
    this.hold = 0.020 + 0.035 * noise(seed, k + 3);
    this.release = 0.095 + 0.070 * noise(seed, k + 4);
    this.peak = noise(seed, k + 5) < 0.12 ? 0.42 + 0.23 * noise(seed, k + 6) : 0.98 + 0.02 * noise(seed, k + 6);
    this.doubleDelay = noise(seed, k + 7) < 0.18 ? 0.25 + 0.095 * noise(seed, k + 8) : Infinity;
  }

  private dart(t: number, stress: number, attentive: boolean, avert: boolean): void {
    const k = ++this.dartCount * 10, seed = this.seed + 619;
    // Box-Muller log-normal fixation duration, clamped to conversational bounds.
    const z = Math.sqrt(-2 * Math.log(1 - noise(seed, k))) * Math.cos(2 * Math.PI * noise(seed, k + 1));
    const duration = Math.max(0.7, Math.min(3.4, Math.exp(0.48 + 0.40 * z)));
    this.dartTime = t;
    this.fromX = this.toX;
    this.fromY = this.toY;
    const side = noise(seed, k + 3) < 0.5 ? -1 : 1;
    const lower = noise(seed, k + 4) < 0.27;
    const away = avert || (attentive && noise(seed, k + 5) < 0.24);
    const x = away ? 0.15 : lower ? 0.025 : 0.07;
    this.toX = side * x * (0.45 + 0.55 * noise(seed, k + 6)) * this.scale;
    this.toY = ((lower || away ? -0.042 : 0.016) + 0.022 * (noise(seed, k + 7) - 0.5)) * this.scale;
    // Main-sequence human saccade duration: 25 + 2.4 * amplitudeDeg ms.
    const ampDeg = Math.hypot(
      (this.toX - this.fromX) * MAX_EYE_YAW_RAD,
      (this.toY - this.fromY) * MAX_EYE_PITCH_RAD,
    ) * RAD_TO_DEG;
    this.dartDuration = 0.025 + 0.0024 * ampDeg;
    this.nextDart = t + (away ? 0.7 + 0.25 * noise(seed, k + 8) : duration);
    const shift = Math.hypot(this.toX - this.fromX, this.toY - this.fromY);
    if (t - this.blinkTime > 2.2 && shift > 0.105 && (away || noise(seed, k + 9) < 0.4)) {
      this.blink(t, stress, attentive);
    }
  }

  sampleAt(timeSec: number, input: IdleLifeInput = {}): IdleLifePose {
    const p = this.pose, w = p.weights;
    if (input.reducedMotion || input.paused || !Number.isFinite(timeSec)) {
      Object.assign(w, neutralWeights);
      return Object.assign(p, rest);
    }
    const t = Math.max(0, timeSec), stress = clamp01(input.stress ?? 0);
    const attentive = /listen|think/.test(input.activity ?? '');
    if (this.lastTime < 0 || t < this.lastTime || t - this.lastTime > 3600) this.reset(t);
    this.lastTime = t;
    while (Math.min(this.nextBlink, this.nextDart) <= t) {
      if (this.nextBlink <= this.nextDart) this.blink(this.nextBlink, stress, attentive);
      else this.dart(this.nextDart, stress, attentive, false);
    }
    if (input.speaking && !this.speaking && t - this.dartTime > 0.7 && noise(this.seed + 97, this.dartCount) < 0.23) {
      this.dart(t, stress, attentive, true);
    }
    this.speaking = !!input.speaking;
    const s = this.seed, scale = this.scale;
    const u = smooth((t - this.dartTime) / this.dartDuration);
    // Slow organic inter-saccade ocular micro-drift (~0.15-0.35 deg) so fixations stay alive.
    const driftX = (0.0062 * fbm1d(t * 0.48, s + 173) + 0.0024 * fbm1d(t * 1.25, s + 179)) / MAX_EYE_YAW_RAD;
    const driftY = (0.0046 * fbm1d(t * 0.42, s + 181) + 0.0018 * fbm1d(t * 1.15, s + 187)) / MAX_EYE_PITCH_RAD;
    p.fixationX = lerp(this.fromX, this.toX, u) + driftX;
    p.fixationY = lerp(this.fromY, this.toY, u) + driftY;
    const age = t - this.blinkTime;
    const left = age - Math.max(0, this.lag), right = age + Math.min(0, this.lag);
    w.eyeBlinkLeft = this.peak * Math.max(lid(left, this.hold, this.release), 0.97 * lid(left - this.doubleDelay, this.hold, this.release));
    w.eyeBlinkRight = this.peak * 0.994 * Math.max(lid(right, this.hold, this.release), lid(right - this.doubleDelay, this.hold, this.release));

    const phase = 2 * Math.PI * t / 4.28 + 0.55 * fbm1d(t * 0.13, s + 46);
    const breath = Math.sin(phase);
    const depth = 0.45 + 0.55 * smooth(0.5 + 0.5 * fbm1d(t * 0.17, s + 73));
    const inhale = smooth(0.5 + 0.5 * breath) * depth;
    p.headYawRad = 0.014 * fbm1d(t * 0.22, s + 51) * scale;
    p.headPitchRad = (0.009 * breath + 0.008 * fbm1d(t * 0.19, s + 53)) * scale;
    p.headRollRad = (0.005 * breath + 0.012 * fbm1d(t * 0.16, s + 55)) * scale;
    // Positive head pitch points down. Positive eye pitch points up.
    p.gazeX = p.fixationX - 0.78 * p.headYawRad / MAX_EYE_YAW_RAD;
    p.gazeY = p.fixationY + 0.70 * p.headPitchRad / MAX_EYE_PITCH_RAD;
    const reaction = clamp01(input.reaction ?? 0);
    p.pupilScale = 1 + bounded(0.040 * fbm1d(t * 0.68, s + 67) + 0.015 * fbm1d(t * 1.34, s + 69)
      + 0.026 * stress + 0.018 * reaction, 0.08);
    w.noseSneerLeft = inhale * 0.024;
    w.noseSneerRight = inhale * 0.022;
    const relaxed = this.speaking ? 0 : (1 - stress) * (1 - reaction);
    // The jaw follows the nasal flare by about a quarter second, with a
    // softer response to changes in breath depth.
    w.jawOpen = (0.5 + 0.5 * Math.sin(phase - 0.4)) * (0.5 + 0.5 * depth) * 0.011 * relaxed;
    const warmth = (0.014 + 0.012 * fbm1d(t * 0.36, s + 81)) * scale;
    w.browInnerUp = 0.012 + 0.010 * fbm1d(t * 0.45, s + 91) + 0.022 * pulse(t, s + 93);
    for (const side of ['Left', 'Right'] as const) {
      const lane = s + (side === 'Left' ? 101 : 151);
      const blink = side === 'Left' ? w.eyeBlinkLeft : w.eyeBlinkRight;
      const brow = pulse(t, lane), lip = pulse(t, lane + 5);
      const bias = 0.009 * fbm1d(t * 0.51, lane + 2);
      w[`browOuterUp${side}`] = 0.012 + bias + 0.034 * brow;
      w[`browDown${side}`] = 0.010 - bias + 0.042 * blink + 0.016 * pulse(t, lane + 8);
      w[`cheekSquint${side}`] = warmth * 0.65 + 0.055 * blink + 0.010 * lip;
      w[`mouthSmile${side}`] = relaxed * (warmth + 0.019 * lip);
      w[`mouthDimple${side}`] = relaxed * (warmth * 0.65 + 0.027 * lip);
      w[`mouthPress${side}`] = relaxed * (0.010 - bias + 0.022 * pulse(t, lane + 12));
    }
    return p;
  }
}
