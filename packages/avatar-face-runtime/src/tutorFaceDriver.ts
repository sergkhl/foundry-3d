import { MAX_EYE_PITCH_RAD, MAX_EYE_YAW_RAD } from '@foundry-3d/avatar-mocap-sdk';
import { Euler, Quaternion, type Object3D } from 'three/webgpu';
import {
  ALL_AVATAR_MORPHS, ARKIT_COUNT, ARKIT_INDEX, SPEECH_MOUTH_CHANNELS, STYLIZED_EXTRA_MORPHS, clamp01,
  type AvatarMorphName, type AvatarMorphWeights, type PartialMorphWeights,
} from './arkitNames.ts';
import { copyAudioFaceFrame, createEmptyAudioFaceFrame, isArticulating, type AudioFaceFrame } from './audioFaceFrame.ts';
import { ArticulatorDynamics } from './articulatorDynamics.ts';
import { IdleLifeEngine, noise, type IdleLifePose } from './idleLifeEngine.ts';
import { bounded, smooth, lerp } from './motionMath.ts';
import {
  applyBilabialClosure, calibrateSpeechFrame, constrainMouth, isRawLam,
  SPEECH_CALIBRATION_PROFILES, type SpeechCalibrationProfile,
} from './speechCalibration.ts';
import { TUTOR_REACTIONS, TUTOR_REACTION_IDS, type TutorReactionId } from './tutorReactions.ts';
import { composeAvatarFaceFrame, type UnifiedFaceFrame } from './unifiedFaceFrame.ts';

export {
  ARKIT_COUNT, ARKIT_INDEX, ARKIT_NAMES, STYLIZED_EXTRA_MORPHS, clamp01,
  type ArkitName, type AvatarMorphName, type AvatarMorphWeights, type PartialMorphWeights,
} from './arkitNames.ts';
export {
  AudioFaceDsp, copyAudioFaceFrame, createEmptyAudioFaceFrame, type AudioFaceFrame,
} from './audioFaceDsp.ts';
export { NeuralBilabialDetector } from './neuralBilabialDetector.ts';

export * from './tutorReactions.ts';
export {
  SPEECH_CALIBRATION_PROFILES, REALISTIC_FEMALE_LAM_GAINS,
  applyBilabialClosure, calibrateSpeechFrame, compressSpeechAperture, constrainMouth, effectiveMouthAperture,
  type SpeechApertureConfig, type SpeechCalibrationProfile,
} from './speechCalibration.ts';
export * from './visemeSolver.ts';
export * from './articulatorDynamics.ts';
export { IdleLifeEngine, fbm1d, type IdleLifeInput, type IdleLifeOptions, type IdleLifePose } from './idleLifeEngine.ts';
export { DeterministicPcmA2F, PcmFaceFallback } from './pcmFaceFallback.ts';

export interface TutorFaceDriverOptions {
  /** Select the rig response for raw packets. Full-scale frames always bypass gains. */
  speechProfile?: SpeechCalibrationProfile;
  /** Enable the five optional ear/tail channels and the paw pose hint. */
  supportsCatExtras?: boolean;
  /** Dedicated portrait mode keeps study cues and omits world escalation. */
  suppressWorldBeats?: boolean;
  /** Stable per-tutor seed for blinks, ear flicks and small changes of fixation. */
  seed?: number;
}

export interface TutorFaceInput {
  /** Elapsed seconds. Use zero to sample a pose without easing. */
  dt: number;
  /** Optional absolute animation clock. Defaults to integrated dt. */
  timeSec?: number;
  activity?: string;
  stress?: number;
  catastrophe?: boolean;
  /** Pass null for silence. Omit for standalone animation or tracked lip motion. */
  speech?: Readonly<AudioFaceFrame> | null;
  /** Optional explicit phoneme alignment override. 1 seals /m/, /p/ or /b/ pre-dynamics. */
  bilabialContact?: number;
  muted?: boolean;
  trackedFrame?: Readonly<UnifiedFaceFrame> | null;
  /** Normalized target in [-1, 1]. Positive X is character-left, positive Y is up. */
  gazeX?: number;
  gazeY?: number;
  reducedMotion?: boolean;
  paused?: boolean;
}

export interface TutorFacePoseOutput {
  readonly weights: Readonly<AvatarMorphWeights>;
  /** Local YXZ bone offsets for a Y-up, +Z-forward rig. Negative pitch lifts the chin. */
  readonly headYawRad: number;
  readonly headPitchRad: number;
  readonly headRollRad: number;
  readonly neckYawRad: number;
  readonly neckPitchRad: number;
  /** UnifiedFaceFrame conventions. Positive eye pitch looks up, positive yaw looks left. */
  readonly leftEyeYawRad: number;
  readonly leftEyePitchRad: number;
  readonly rightEyeYawRad: number;
  readonly rightEyePitchRad: number;
  readonly eyeBlinkLeft: number;
  readonly eyeBlinkRight: number;
  readonly pupilScale: number;
  readonly pawCurl: number;
  readonly activeReaction: TutorReactionId | null;
  readonly speechSource: AudioFaceFrame['source'];
  readonly neuralBlend: number;
  readonly stress: number;
  readonly catastrophe: boolean;
}

export interface TutorFaceInspection {
  readonly activeReaction: TutorReactionId | null;
  readonly speechSource: AudioFaceFrame['source'];
  readonly neuralBlend: number;
  readonly headYawRad: number;
  readonly headPitchRad: number;
  readonly headRollRad: number;
  readonly pawCurl: number;
  readonly activeWeights: Record<string, number>;
  readonly availableReactions: TutorReactionId[];
}

type Joint = Pick<Object3D, 'quaternion'>;
type EyeShadow = { uBlinkAmount: { value: number } };
type MorphMesh = {
  morphTargetDictionary?: Readonly<Record<string, number>>;
  morphTargetInfluences?: number[] | Float32Array;
};

export interface TutorFaceRigTargets {
  meshes?: readonly MorphMesh[];
  neck?: Joint | null;
  head?: Joint | null;
  leftEye?: Joint | null;
  rightEye?: Joint | null;
  leftEyeMaterial?: EyeShadow | null;
  rightEyeMaterial?: EyeShadow | null;
}

function zeroWeights(): AvatarMorphWeights {
  return Object.fromEntries(ALL_AVATAR_MORPHS.map(name => [name, 0])) as AvatarMorphWeights;
}

const MOUTH = new Set<AvatarMorphName>(SPEECH_MOUTH_CHANNELS);
const DEFER_LIDS = { eyeBlinkLeft: 0, eyeBlinkRight: 0 };
const SPEECH_RELEASE_SEC = 0.130; // Smooth 130 ms end-of-speech / pause release taper
const NEAR_CAMERA_VERGENCE_RAD = 0.024; // ~1.4 deg inward per eye (64 mm IPD at 1.21 m)

function closeLips(w: AvatarMorphWeights): void {
  w.jawOpen = w.tongueOut = w.mouthFunnel = 0;
  w.mouthLowerDownLeft = w.mouthLowerDownRight = w.mouthUpperUpLeft = w.mouthUpperUpRight = 0;
}

/**
 * Stateful study reactions, procedural life and slew-capped audio articulation for one tutor.
 * The pose and weights are reused. Copy them if retaining a frame for playback.
 */
export class TutorFaceDriver {
  readonly supportsCatExtras: boolean;
  readonly suppressWorldBeats: boolean;
  private readonly seed: number;
  private readonly portrait: boolean;
  readonly calibrated = createEmptyAudioFaceFrame();
  private readonly profile: SpeechCalibrationProfile;
  private readonly dynamics = new ArticulatorDynamics();
  private readonly idle: IdleLifeEngine;
  private release = 1;
  private hasTrackedGaze = false;
  private readonly projection = new Float32Array(ARKIT_COUNT);
  private readonly expression = zeroWeights();
  private readonly target = zeroWeights();
  private readonly smoothed = zeroWeights();
  private readonly weights = zeroWeights();
  private readonly rotation = new Quaternion();
  private readonly angles = new Euler(0, 0, 0, 'YXZ');
  private readonly rest = new WeakMap<Joint, Quaternion>();
  private time = 0;
  private activity = '';
  private smileCycle = 0;
  private reaction: { id: TutorReactionId; age: number; intensity: number } | null = null;
  private debug: Readonly<PartialMorphWeights> | null = null;
  private readonly pose = {
    weights: this.weights,
    headYawRad: 0, headPitchRad: 0, headRollRad: 0, neckYawRad: 0, neckPitchRad: 0,
    leftEyeYawRad: 0, leftEyePitchRad: 0, rightEyeYawRad: 0, rightEyePitchRad: 0,
    eyeBlinkLeft: 0, eyeBlinkRight: 0, pupilScale: 1, pawCurl: 0,
    activeReaction: null as TutorReactionId | null,
    speechSource: 'none' as AudioFaceFrame['source'],
    neuralBlend: 0, stress: 0, catastrophe: false,
  };

  constructor(options: TutorFaceDriverOptions = {}) {
    this.supportsCatExtras = options.supportsCatExtras ?? false;
    this.profile = options.speechProfile ?? 'stylized/full-scale';
    this.portrait = !this.supportsCatExtras && SPEECH_CALIBRATION_PROFILES[this.profile].archetype === 'realistic';
    this.suppressWorldBeats = options.suppressWorldBeats ?? false;
    this.seed = (options.seed ?? 17) | 0;
    this.idle = new IdleLifeEngine({ seed: this.seed, archetype: this.portrait ? 'realistic' : 'stylized' });
  }

  /** Eased return to the baked resting seal for stylized mesh bindings. */
  get speechRelease(): number { return smooth(this.release); }

  triggerReaction(id: TutorReactionId, intensity = 1): void {
    if (!Object.hasOwn(TUTOR_REACTIONS, id)) return;
    if (this.suppressWorldBeats && id === 'alarmed_sky') id = 'attentive_concern';
    this.reaction = { id, age: 0, intensity: Math.max(0, bounded(intensity, 1.2)) };
  }

  clearReaction(): void {
    this.reaction = null;
  }

  setDebugOverride(weights: Readonly<PartialMorphWeights> | null): void {
    this.debug = weights && { ...weights };
  }

  getDebugOverride(): Readonly<PartialMorphWeights> | null {
    return this.debug;
  }

  onGesture(gesture: string): void {
    switch (gesture) {
      case 'wave': this.triggerReaction('purr_happy'); break;
      case 'nod': this.triggerReaction(++this.smileCycle % 3 ? 'cat_smile' : 'wink_blep'); break;
      case 'shake_no': this.triggerReaction('pout_puff', 0.85); break;
      case 'surprised': this.triggerReaction('startled_flinch'); break;
      case 'think': this.triggerReaction('thinking'); break;
      case 'shrug': this.triggerReaction('curious_tilt', 0.9); break;
      case 'look_around': this.triggerReaction('ear_perk'); break;
      case 'point': this.triggerReaction('encourage', 0.9); break;
    }
  }

  onCelebrate(tier: 'minor' | 'major'): void {
    this.triggerReaction(tier === 'major' ? 'purr_happy' : 'wink_blep');
  }

  onBluff(): void {
    this.triggerReaction('pout_puff');
  }

  private transitions(input: TutorFaceInput): void {
    const p = this.pose;
    const stress = Math.max(0, bounded(input.stress ?? 0, this.suppressWorldBeats ? 0.55 : 1.2));
    const catastrophe = !this.suppressWorldBeats && !!input.catastrophe;
    const activity = input.activity ?? '';
    if (!this.suppressWorldBeats && catastrophe !== p.catastrophe) {
      this.triggerReaction(catastrophe ? 'alarmed_sky' : 'relieved_sigh');
    } else if (!this.suppressWorldBeats && stress >= 0.7 && p.stress < 0.7) {
      this.triggerReaction('alarmed_sky', 0.9);
    } else if (!this.suppressWorldBeats && stress - p.stress >= 0.28) {
      this.triggerReaction('startled_flinch', 0.95);
    } else if (activity !== this.activity) {
      if (activity === 'listen') this.triggerReaction('curious_tilt', 0.78);
      if (activity === 'verdictPass') this.triggerReaction('purr_happy', 0.9);
      if (activity === 'verdictRetry') this.triggerReaction('pout_puff', 0.75);
    }
    p.stress = stress;
    p.catastrophe = catastrophe;
    this.activity = activity;
  }

  private catMotion(e: AvatarMorphWeights): void {
    const stress = this.pose.stress;
    const sway = Math.sin(this.time * (1.15 + stress * 1.65)) * (0.34 + stress * 0.28);
    e.tailWagLeft = Math.max(e.tailWagLeft, sway);
    e.tailWagRight = Math.max(e.tailWagRight, -sway);
    const slot = Math.floor(this.time / 5.4);
    const u = (this.time - slot * 5.4 - 1 - noise(this.seed, slot + 41) * 3) / 0.22;
    if (u > 0 && u < 1 && stress < 0.7) {
      const ear = noise(this.seed, slot + 7) > 0.5 ? 'earTwitchLeft' : 'earTwitchRight';
      e[ear] = Math.max(e[ear], Math.sin(u * Math.PI) * (0.45 + 0.35 * noise(this.seed, slot + 99)));
    }
  }

  private mood(worry: number, alarm: number): void {
    const e = this.expression;
    const stress = this.pose.stress;
    const calmRaw = clamp01(1 - stress / 0.35);
    const calm = calmRaw * (this.supportsCatExtras ? 1 : 0.55);
    const attentive = clamp01(1 - Math.abs(stress - 0.35) / 0.3);
    // Keep the realistic studio portrait resting mouth close to the reference width
    // instead of widening the corners, while preserving stylized Neko/Explorer warmth.
    e.mouthSmileLeft = e.mouthSmileRight = this.portrait ? calmRaw * 0.045 : calm * 0.26;
    e.mouthDimpleLeft = e.mouthDimpleRight = this.portrait ? calmRaw * 0.04 : calm * 0.2;
    e.cheekSquintLeft = e.cheekSquintRight = calm * 0.12;
    e.browOuterUpLeft = e.browOuterUpRight = attentive * 0.16;
    e.browInnerUp = Math.max(worry * 0.62, alarm * 0.85);
    e.mouthFrownLeft = e.mouthFrownRight = Math.max(worry * 0.34, alarm * 0.48);
    e.browDownLeft = e.browDownRight = alarm * 0.24;
    e.eyeWideLeft = e.eyeWideRight = Math.max(this.activity === 'listen' ? 0.14 : 0, alarm * 0.72);
    if (this.supportsCatExtras) e.earFlatten = Math.max(worry * 0.42, alarm * 0.88);
  }

  private composeMorphs(input: TutorFaceInput, speech: AudioFaceFrame | null, gazeX: number, gazeY: number): void {
    const frame = input.trackedFrame;
    // The composer runs projectUnifiedFrameToArkit52 into projectionScratch.
    // Defer its lid coupling and mouth constraint so TutorFaceDriver applies a single
    // final constrainMouth and eyelid attenuation in publish() after dynamics.
    const w = composeAvatarFaceFrame({
      frame, projectionScratch: this.projection, expression: this.expression, speech, overrides: DEFER_LIDS,
      gazeX: frame && input.gazeX === undefined ? undefined : gazeX,
      gazeY: frame && input.gazeY === undefined ? undefined : gazeY,
      skipMouthConstraint: true,
    }, this.target);
    w.eyeBlinkLeft = Math.max(this.expression.eyeBlinkLeft, frame ? this.projection[ARKIT_INDEX.eyeBlinkLeft]! : 0);
    w.eyeBlinkRight = Math.max(this.expression.eyeBlinkRight, frame ? this.projection[ARKIT_INDEX.eyeBlinkRight]! : 0);
  }

  update(input: TutorFaceInput): TutorFacePoseOutput {
    const p = this.pose, e = this.expression;
    const audio = input.speech;
    const voiced = !input.muted && isArticulating(audio);
    const silent = !!input.muted || (audio !== undefined && !voiced);
    if (input.paused) {
      // A mute during a frozen vowel releases speech without advancing the pose.
      if (silent) {
        this.release = 1;
        p.speechSource = 'none';
        p.neuralBlend = 0;
        for (const name of SPEECH_MOUTH_CHANNELS) this.smoothed[name] = e[name];
        closeLips(this.smoothed);
        for (const name of SPEECH_MOUTH_CHANNELS) this.dynamics.step(name, this.smoothed[name], 0);
      }
      return this.publish(null);
    }
    const dt = Number.isFinite(input.dt) ? Math.max(0, input.dt) : 0;
    this.time = Number.isFinite(input.timeSec) ? input.timeSec! : this.time + dt;
    this.transitions(input);

    const reduced = !!input.reducedMotion;
    const worry = clamp01((p.stress - 0.38) / 0.36);
    const alarm = p.catastrophe ? 1 : clamp01((p.stress - 0.68) / 0.32);
    for (const name of ALL_AVATAR_MORPHS) e[name] = 0;
    this.mood(worry, alarm);

    let roll = this.activity === 'listen' ? 0.06 : 0;
    let pitch = -0.12 * alarm;
    let paw = 0, reactionAmount = 0;
    let gazeX = bounded(input.gazeX ?? 0);
    let gazeY = bounded(input.gazeY ?? 0);
    if (!this.suppressWorldBeats) gazeY += worry * 0.18 + alarm * 0.45;
    const reaction = this.reaction;
    if (reaction) {
      const spec = TUTOR_REACTIONS[reaction.id];
      reaction.age += dt;
      if (reaction.age >= spec.durationSec) {
        this.clearReaction();
      } else {
        const gentle = !this.supportsCatExtras || (this.suppressWorldBeats && reaction.id === 'startled_flinch');
        const pose = gentle && spec.human ? spec.human : spec;
        const amount = reactionAmount = reaction.intensity * smooth(reaction.age / spec.attackSec)
          * smooth((spec.durationSec - reaction.age) / spec.releaseSec);
        for (const name of ALL_AVATAR_MORPHS) {
          const value = pose.weights[name];
          if (value !== undefined) e[name] = Math.max(e[name], clamp01(value * amount));
        }
        // A human wink closes briefly and releases while the amused smile lingers.
        if (!this.supportsCatExtras && reaction.id === 'wink_blep') {
          e.eyeBlinkRight *= 1 - smooth((reaction.age - 0.24) / 0.2);
        }
        roll += (pose.headRollRad ?? 0) * amount;
        pitch += (pose.headPitchRad ?? 0) * amount;
        if (this.supportsCatExtras) paw = clamp01((pose.pawCurl ?? 0) * amount);
        if (pose.gazeOffset) {
          gazeX += pose.gazeOffset[0] * amount;
          gazeY += pose.gazeOffset[1] * amount;
        }
      }
    }
    p.activeReaction = this.reaction?.id ?? null;

    const packet = voiced ? audio : null;
    const speech = packet
      ? (isRawLam(packet)
        ? calibrateSpeechFrame(this.calibrated, packet, this.profile)
        : copyAudioFaceFrame(this.calibrated, packet))
      : null;
    p.speechSource = speech?.source ?? 'none';
    p.neuralBlend = speech?.neuralBlend ?? Number(speech?.source === 'neural');
    if (speech && !reduced) pitch += Math.sin(this.time * 5.2) * clamp01(speech.prosody) * 0.024;

    gazeX = bounded(gazeX);
    gazeY = bounded(gazeY);
    this.hasTrackedGaze = !!input.trackedFrame;
    this.composeMorphs(input, speech, gazeX, gazeY);
    const w = this.target;
    if (this.portrait && speech && !reduced) {
      const lift = smooth(speech.prosody);
      const cheek = 0.13 * clamp01(speech.energy) + 0.11 * lift;
      w.browInnerUp = Math.max(w.browInnerUp, 0.39 * lift);
      w.browOuterUpLeft = Math.max(w.browOuterUpLeft, 0.28 * lift);
      w.browOuterUpRight = Math.max(w.browOuterUpRight, 0.31 * lift);
      w.cheekSquintLeft = Math.max(w.cheekSquintLeft, cheek);
      w.cheekSquintRight = Math.max(w.cheekSquintRight, cheek);
    }
    // Feed optional explicit bilabialContact override smoothly BEFORE ArticulatorDynamics
    // (viseme and raw-LAM NeuralFaceClient frames already bake closure into weights; never double-attenuate).
    const explicitContact = speech ? clamp01(input.bilabialContact ?? 0) : 0;
    if (explicitContact > 0) {
      applyBilabialClosure(w, explicitContact);
      if (speech!.source !== 'dsp' && !this.portrait) {
        const open = 1 - explicitContact;
        w.mouthShrugUpper *= open;
        if (this.supportsCatExtras) {
          w.mouthSmileLeft *= open;
          w.mouthSmileRight *= open;
          w.noseSneerLeft = Math.min(w.noseSneerLeft, 1 - w.mouthClose);
          w.noseSneerRight = Math.min(w.noseSneerRight, 1 - w.mouthClose);
        }
      }
    } else if (speech && speech.source === 'neural' && !this.portrait && (speech.bilabialContact ?? 0) > 0) {
      const c = clamp01(speech.bilabialContact!);
      const open = 1 - c;
      w.mouthShrugUpper *= open;
      if (this.supportsCatExtras) {
        w.mouthSmileLeft *= open;
        w.mouthSmileRight *= open;
        w.noseSneerLeft = Math.min(w.noseSneerLeft, 1 - w.mouthClose);
        w.noseSneerRight = Math.min(w.noseSneerRight, 1 - w.mouthClose);
      }
    }
    if (silent) closeLips(w);

    // Split the tracked orientation across the head and neck. Keep roll in
    // the head. A procedural glance adds 0.30 rad yaw and 0.20 rad pitch.
    let yaw = gazeX * 0.3;
    pitch -= gazeY * 0.2;
    const frame = input.trackedFrame;
    if (frame) {
      this.rotation.fromArray(frame.head.rotationQuat);
      const lengthSq = this.rotation.lengthSq();
      if (Number.isFinite(lengthSq) && lengthSq > 1e-12) {
        this.angles.setFromQuaternion(this.rotation.normalize(), 'YXZ');
        yaw += this.angles.y;
        pitch += this.angles.x;
        roll += this.angles.z;
      }
    }
    const bank = this.dynamics;
    yaw = bounded(yaw, 1.2);
    pitch = bounded(pitch, 0.8);
    bank.step('headYawRad', yaw * 0.75, dt);
    bank.step('neckYawRad', yaw * 0.25, dt);
    bank.step('headPitchRad', pitch * 0.7, dt);
    bank.step('neckPitchRad', pitch * 0.3, dt);
    bank.step('headRollRad', bounded(roll, 0.65), dt);
    p.pawCurl = bank.step('pawCurl', paw, dt);

    const releasing = !speech && this.release < 1;
    this.release = speech ? 0 : dt ? Math.min(1, this.release + dt / SPEECH_RELEASE_SEC) : 1;
    for (const name of ALL_AVATAR_MORPHS) {
      const mouth = MOUTH.has(name);
      let value = bank.step(name, w[name], dt);
      if (releasing && mouth) {
        // Taper the spring tail smoothly to rest over SPEECH_RELEASE_SEC (130 ms).
        // Commit the settled endpoint so the next utterance cannot revive a previous vowel.
        value = lerp(value, w[name], smooth(this.release));
        if (this.release === 1) value = bank.step(name, w[name], 0);
      }
      this.smoothed[name] = value;
    }
    const life = reduced || frame ? null : this.idle.sampleAt(this.time, {
      activity: this.activity, stress: p.stress, reaction: reactionAmount, speaking: !!speech || !!input.muted,
    });
    return this.publish(life);
  }

  private publish(life: IdleLifePose | null): TutorFacePoseOutput {
    const w = this.weights, p = this.pose, bank = this.dynamics;
    const yaw = life?.headYawRad ?? 0, pitch = life?.headPitchRad ?? 0;
    p.headYawRad = bank.value('headYawRad') + 0.75 * yaw;
    p.neckYawRad = bank.value('neckYawRad') + 0.25 * yaw;
    p.headPitchRad = bank.value('headPitchRad') + 0.70 * pitch;
    p.neckPitchRad = bank.value('neckPitchRad') + 0.30 * pitch;
    p.headRollRad = bank.value('headRollRad') + (life?.headRollRad ?? 0);
    p.pupilScale = life?.pupilScale ?? 1;
    for (const name of ALL_AVATAR_MORPHS) w[name] = this.smoothed[name];
    if (life) {
      const offsets: Readonly<PartialMorphWeights> = life.weights;
      for (const name of ALL_AVATAR_MORPHS) {
        const offset = offsets[name];
        if (offset) w[name] = clamp01(w[name] + offset * (MOUTH.has(name) ? smooth(this.release) : 1));
      }
      const x = bounded(w.eyeLookOutLeft - w.eyeLookInLeft + life.gazeX);
      const y = bounded(w.eyeLookUpLeft - w.eyeLookDownLeft + life.gazeY);
      w.eyeLookOutLeft = w.eyeLookInRight = clamp01(x);
      w.eyeLookInLeft = w.eyeLookOutRight = clamp01(-x);
      w.eyeLookUpLeft = w.eyeLookUpRight = clamp01(y);
      w.eyeLookDownLeft = w.eyeLookDownRight = clamp01(-y);
      if (this.supportsCatExtras) this.catMotion(w);
    }
    constrainMouth(w, p.speechSource !== 'none', this.profile);
    if (this.debug) {
      for (const name of ALL_AVATAR_MORPHS) if (this.debug[name] !== undefined) w[name] = clamp01(this.debug[name]!);
    }
    if (!this.supportsCatExtras) for (const name of STYLIZED_EXTRA_MORPHS) w[name] = 0;

    // Derive eyeball rotations BEFORE eyelid blink attenuation so eyeballs remain
    // steady on target through partial and full blinks.
    const rawLeftYaw = (w.eyeLookOutLeft - w.eyeLookInLeft) * MAX_EYE_YAW_RAD;
    const rawRightYaw = (w.eyeLookInRight - w.eyeLookOutRight) * MAX_EYE_YAW_RAD;
    const rawLeftPitch = (w.eyeLookUpLeft - w.eyeLookDownLeft) * MAX_EYE_PITCH_RAD;
    const rawRightPitch = (w.eyeLookUpRight - w.eyeLookDownRight) * MAX_EYE_PITCH_RAD;

    // Subtle near-camera binocular convergence (vergence), scaled smoothly with forward gaze.
    let vergence = 0;
    if (!this.hasTrackedGaze) {
      const meanYaw = (rawLeftYaw + rawRightYaw) * 0.5;
      const meanPitch = (rawLeftPitch + rawRightPitch) * 0.5;
      const gazeOffset = Math.hypot(
        meanYaw + p.headYawRad + p.neckYawRad,
        meanPitch - (p.headPitchRad + p.neckPitchRad),
      );
      vergence = NEAR_CAMERA_VERGENCE_RAD * (1 - 0.65 * smooth((gazeOffset - 0.08) / 0.38));
    }

    // Attenuate eyelid look-follow morphs once on the published copy so closed lids seal tightly.
    const openL = 1 - w.eyeBlinkLeft, openR = 1 - w.eyeBlinkRight;
    w.eyeLookUpLeft *= openL;
    w.eyeLookDownLeft *= openL;
    w.eyeLookOutLeft *= openL;
    w.eyeLookInLeft *= openL;
    w.eyeWideLeft *= openL;
    w.eyeSquintLeft *= smooth(openL / 0.45);
    w.eyeLookUpRight *= openR;
    w.eyeLookDownRight *= openR;
    w.eyeLookOutRight *= openR;
    w.eyeLookInRight *= openR;
    w.eyeWideRight *= openR;
    w.eyeSquintRight *= smooth(openR / 0.45);
    p.eyeBlinkLeft = w.eyeBlinkLeft;
    p.eyeBlinkRight = w.eyeBlinkRight;
    p.leftEyeYawRad = bounded(rawLeftYaw - vergence, MAX_EYE_YAW_RAD);
    p.rightEyeYawRad = bounded(rawRightYaw + vergence, MAX_EYE_YAW_RAD);
    p.leftEyePitchRad = bounded(rawLeftPitch, MAX_EYE_PITCH_RAD);
    p.rightEyePitchRad = bounded(rawRightPitch, MAX_EYE_PITCH_RAD);
    // Eye joints keep their full excursion. Ease the upper lid's travel
    // at large upward angles and leave clearance over the descending cornea.
    if (this.portrait) {
      for (const side of ['Left', 'Right'] as const) {
        w[`eyeLookUp${side}`] *= 1 - 0.26 * smooth(w[`eyeLookUp${side}`]);
        w[`eyeLookDown${side}`] *= 1 - 0.10 * smooth(w[`eyeLookDown${side}`]);
      }
    }
    return p;
  }

  applyToMeshes(meshes: readonly MorphMesh[]): void {
    for (const mesh of meshes) {
      const dict = mesh.morphTargetDictionary, values = mesh.morphTargetInfluences;
      if (!dict || !values) continue;
      for (const name of ALL_AVATAR_MORPHS) {
        const i = dict[name];
        if (i !== undefined && Number.isInteger(i) && i >= 0 && i < values.length) values[i] = this.weights[name];
      }
    }
  }

  /** Optional explicit capture at bind time. Otherwise each joint is captured on first apply. */
  captureRestPose(targets: TutorFaceRigTargets): void {
    for (const joint of [targets.neck, targets.head, targets.leftEye, targets.rightEye]) {
      if (joint) this.rest.set(joint, joint.quaternion.clone());
    }
  }

  private rotate(joint: Joint | null | undefined, pitch: number, yaw: number, roll = 0): void {
    if (!joint) return;
    let rest = this.rest.get(joint);
    if (!rest) {
      rest = joint.quaternion.clone();
      this.rest.set(joint, rest);
    }
    this.angles.set(pitch, yaw, roll, 'YXZ');
    joint.quaternion.multiplyQuaternions(rest, this.rotation.setFromEuler(this.angles));
  }

  applyToRig(targets: TutorFaceRigTargets): void {
    const p = this.pose;
    if (targets.meshes) this.applyToMeshes(targets.meshes);
    this.rotate(targets.neck, p.neckPitchRad, p.neckYawRad);
    this.rotate(targets.head, p.headPitchRad, p.headYawRad, p.headRollRad);
    this.rotate(targets.leftEye, -p.leftEyePitchRad, p.leftEyeYawRad);
    this.rotate(targets.rightEye, -p.rightEyePitchRad, p.rightEyeYawRad);
    if (targets.leftEyeMaterial) targets.leftEyeMaterial.uBlinkAmount.value = p.eyeBlinkLeft;
    if (targets.rightEyeMaterial) targets.rightEyeMaterial.uBlinkAmount.value = p.eyeBlinkRight;
  }

  inspect(): TutorFaceInspection {
    const activeWeights: Record<string, number> = {};
    for (const name of ALL_AVATAR_MORPHS) {
      const v = this.weights[name];
      if (v > 0.01) activeWeights[name] = Math.round(v * 1000) / 1000;
    }
    const p = this.pose;
    return {
      activeReaction: p.activeReaction,
      speechSource: p.speechSource,
      neuralBlend: Math.round(p.neuralBlend * 1000) / 1000,
      headYawRad: Math.round(p.headYawRad * 1000) / 1000,
      headPitchRad: Math.round(p.headPitchRad * 1000) / 1000,
      headRollRad: Math.round(p.headRollRad * 1000) / 1000,
      pawCurl: Math.round(p.pawCurl * 1000) / 1000,
      activeWeights,
      availableReactions: [...TUTOR_REACTION_IDS],
    };
  }
}
