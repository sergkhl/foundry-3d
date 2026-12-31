import {
  AnimationClip,
  AnimationMixer,
  Color,
  Euler,
  LoopOnce,
  LoopRepeat,
  MathUtils,
  Matrix4,
  Quaternion,
  Vector2,
  Vector3,
  WebGPUCoordinateSystem,
  type AnimationAction,
  type Object3D,
  type WebGPURenderer,
} from 'three/webgpu';
import { createRimDepthTransmissionPass, type RimDepthTransmissionPass } from '@foundry-3d/webgpu-kit';
import { ARKIT_INDEX, ARKIT_NAMES, SPEECH_MOUTH_CHANNELS } from '../arkitNames.ts';
import { copyAudioFaceFrame, createEmptyAudioFaceFrame, type AudioFaceFrame } from '../audioFaceDsp.ts';
import {
  SPEECH_CALIBRATION_PROFILES, calibrateSpeechFrame, constrainMouth, isRawLam,
  parsePortraitSpeechCalibration, resolveSpeechCalibration,
  type PortraitSpeechCalibrationConfig, type ResolvedSpeechCalibration, type SpeechCalibrationProfile,
} from '../speechCalibration.ts';
import { TutorFaceDriver, type TutorFacePoseOutput } from '../tutorFaceDriver.ts';
import type { MicroStrandColorPalette } from './microStrandRibbons.ts';
import {
  extractPortraitAppearance,
  type PortraitAppearanceConfig, type PortraitBustBinding, type PortraitGltfSource, type PortraitSkinnedMesh,
} from './portraitBustBinder.ts';
import type { PortraitQualitySettings } from './portraitPostPass.ts';
import type { PortraitFraming, PortraitStudioRig, PortraitStyle } from './portraitStudioRig.ts';
import { bindRimPositions } from './studioDepth.ts';

export const DEFAULT_PORTRAIT_ACTIVITY_CLIPS: Readonly<Record<string, string>> = Object.freeze({
  listen: 'listen_think',
  ask: 'talk_ask',
  pointAt: 'explain',
  arcInToFace: 'explain',
  explain: 'explain',
  talk: 'talk',
  talk_ask: 'talk_ask',
  listen_think: 'listen_think',
});

export const DEFAULT_PORTRAIT_GESTURE_CLIPS: Readonly<Record<string, string>> = Object.freeze({
  point: 'explain',
  look_around: 'listen_think',
});

export interface PortraitStudyMotionOptions {
  realistic?: boolean;
  activityClips?: Readonly<Record<string, string>>;
  gestureClips?: Readonly<Record<string, string>>;
}

export interface GestureVorTargets {
  leftEye?: Pick<Object3D, 'quaternion'> | null;
  rightEye?: Pick<Object3D, 'quaternion'> | null;
  /** Optional output receiving the applied ocular counter-rotation in gaze convention (positive pitch up, positive yaw left). */
  out?: { pitchRad: number; yawRad: number };
}

const GESTURE_VOR_GAIN = 0.65;
const GESTURE_VOR_MAX_PITCH_RAD = 0.22;
const GESTURE_VOR_MAX_YAW_RAD = 0.28;
const RIM_DEPTH_SIZE = 256;
const RIM_RADIUS = 0.17;

/**
 * Mix authored upper-body study loops under `TutorFaceDriver`.
 * One-shot gesture clips retain their head and neck tracks so nods and shakes
 * layer cleanly over procedural gaze, with optional VOR eye counter-rotation.
 */
export class PortraitStudyMotion {
  private readonly head: Object3D;
  private readonly neck: Object3D;
  private readonly mixer: AnimationMixer;
  private readonly actions = new Map<string, AnimationAction>();
  private readonly idle?: AnimationAction;
  private readonly headRestInv: Quaternion;
  private readonly neckRestInv: Quaternion;
  private readonly headMotion: Quaternion;
  private readonly neckMotion: Quaternion;
  private readonly scratchQuatA = new Quaternion();
  private readonly scratchQuatB = new Quaternion();
  private readonly scratchEuler = new Euler(0, 0, 0, 'YXZ');
  private readonly real: boolean;
  private readonly activityClips: Readonly<Record<string, string>>;
  private readonly gestureClips: Readonly<Record<string, string>>;
  private gesture?: AnimationAction;
  private base = 'idle';
  private speechHold = 0;

  constructor(
    gltf: Pick<PortraitGltfSource, 'scene' | 'animations'>,
    head: Object3D,
    neck: Object3D,
    options: boolean | PortraitStudyMotionOptions = false,
  ) {
    this.head = head;
    this.neck = neck;
    const resolved = typeof options === 'boolean' ? { realistic: options } : options;
    this.real = Boolean(resolved.realistic);
    this.activityClips = resolved.activityClips ?? DEFAULT_PORTRAIT_ACTIVITY_CLIPS;
    this.gestureClips = resolved.gestureClips ?? DEFAULT_PORTRAIT_GESTURE_CLIPS;
    this.mixer = new AnimationMixer(gltf.scene);
    this.headRestInv = head.quaternion.clone().invert();
    this.neckRestInv = neck.quaternion.clone().invert();
    this.headMotion = head.quaternion.clone();
    this.neckMotion = neck.quaternion.clone();
    const loops = new Set(['idle', ...Object.values(this.activityClips)]);
    for (const clip of gltf.animations ?? []) {
      const tracks = clip.tracks.filter(
        track => !/^(leftEye|rightEye)\./.test(track.name)
          && !(loops.has(clip.name) && /^(head|neck)\./.test(track.name)),
      );
      const filtered = new AnimationClip(clip.name, clip.duration, tracks);
      this.actions.set(clip.name, this.mixer.clipAction(filtered).setEffectiveWeight(0));
    }
    this.idle = this.actions.get('idle')?.setEffectiveWeight(1).play();
  }

  get current(): string {
    return this.gesture?.getClip().name ?? this.base;
  }

  play(id: string): void {
    const action = this.actions.get(this.gestureClips[id] ?? id);
    if (!action || action === this.idle) return;
    this.gesture = action;
    action.reset().setLoop(LoopOnce, 1);
    action.clampWhenFinished = true;
  }

  step(dt: number, activity: string, speaking: boolean, reduced: boolean): void {
    // Restore the mixer's own output before play() captures a binding's rest pose.
    // A gesture started mid-glance must never bake that glance into the next one.
    this.head.quaternion.copy(this.headMotion);
    this.neck.quaternion.copy(this.neckMotion);
    this.speechHold = speaking ? 0.35 : Math.max(0, this.speechHold - dt);
    this.base = this.activityClips[activity] ?? (this.speechHold > 0 ? 'talk' : 'idle');
    if (this.gesture && this.gesture.time >= this.gesture.getClip().duration - 0.18) {
      this.gesture = undefined;
    }
    const target = this.gesture ?? this.actions.get(this.base);
    // Crossfade from the actual in-flight weights, including interrupted gestures.
    const blend = 1 - Math.exp(-12 * dt);
    let total = 0;
    for (const action of this.actions.values()) {
      if (action === this.idle) continue;
      const desired = action === target ? (this.gesture ? 1 : this.real ? 0.36 : 0.62) : 0;
      if (!desired && !action.isScheduled()) continue;
      if (desired && action !== this.gesture && action.loop !== LoopRepeat) {
        action.reset().setLoop(LoopRepeat, Infinity);
        action.clampWhenFinished = false;
      }
      const weight = MathUtils.lerp(action.weight, desired, blend);
      if (!desired && weight < 0.001) {
        action.stop().setEffectiveWeight(0);
        continue;
      }
      action.setEffectiveWeight(weight).play();
      total += weight;
    }
    if (this.idle) {
      this.idle.setEffectiveWeight(Math.max(0, 1 - total));
      this.idle.paused = reduced;
    }
    this.mixer.update(dt);
    this.headMotion.copy(this.head.quaternion);
    this.neckMotion.copy(this.neck.quaternion);
  }

  layerGesture(vor?: GestureVorTargets): void {
    this.head.quaternion.premultiply(this.headMotion);
    this.neck.quaternion.premultiply(this.neckMotion);
    if (!vor) return;
    const { leftEye, rightEye, out } = vor;
    if (out) {
      out.pitchRad = 0;
      out.yawRad = 0;
    }
    if (!leftEye && !rightEye) return;
    // Combine neck and head gesture offsets relative to bind rest so nods and shakes
    // gently counter-rotate the eyeballs (VOR), keeping gaze softly anchored on the learner.
    this.scratchQuatA.multiplyQuaternions(this.neckRestInv, this.neckMotion);
    this.scratchQuatB.multiplyQuaternions(this.headRestInv, this.headMotion);
    this.scratchQuatA.multiply(this.scratchQuatB);
    this.scratchEuler.setFromQuaternion(this.scratchQuatA, 'YXZ');
    const pitch = this.scratchEuler.x;
    const yaw = this.scratchEuler.y;
    if (Math.abs(pitch) + Math.abs(yaw) <= 1e-6) return;
    const counterX = MathUtils.clamp(-pitch * GESTURE_VOR_GAIN, -GESTURE_VOR_MAX_PITCH_RAD, GESTURE_VOR_MAX_PITCH_RAD);
    const counterY = MathUtils.clamp(-yaw * GESTURE_VOR_GAIN, -GESTURE_VOR_MAX_YAW_RAD, GESTURE_VOR_MAX_YAW_RAD);
    this.scratchEuler.set(counterX, counterY, 0, 'YXZ');
    this.scratchQuatB.setFromEuler(this.scratchEuler);
    leftEye?.quaternion.premultiply(this.scratchQuatB);
    rightEye?.quaternion.premultiply(this.scratchQuatB);
    if (out) {
      // Eye gaze pitch is positive-up (opposite to positive-down X bone rotation).
      out.pitchRad = -counterX;
      out.yawRad = counterY;
    }
  }

  dispose(): void {
    this.mixer.stopAllAction();
    this.mixer.uncacheRoot(this.mixer.getRoot());
  }
}

export interface PortraitBustManifestLike {
  readonly id?: string;
  readonly style: PortraitStyle;
  readonly framing: PortraitFraming;
  readonly geometry?: { readonly hasHairCards?: boolean };
  readonly appearance?: PortraitAppearanceConfig;
  readonly portraitAppearance?: PortraitAppearanceConfig;
  readonly speechCalibration?: PortraitSpeechCalibrationConfig;
}

export interface PortraitBustControllerOptions {
  seed?: number;
  suppressWorldBeats?: boolean;
  speechProfile?: SpeechCalibrationProfile;
  speechCalibration?: PortraitSpeechCalibrationConfig;
  appearance?: Partial<PortraitAppearanceConfig>;
  activityClips?: Readonly<Record<string, string>>;
  gestureClips?: Readonly<Record<string, string>>;
}

export interface PortraitBustUpdateInput {
  dt: number;
  time: number;
  rig: PortraitStudioRig;
  activity?: string;
  reducedMotion?: boolean;
  paused?: boolean;
  stress?: number;
  speech?: Readonly<AudioFaceFrame> | null;
  bilabialContact?: number;
}

/**
 * Reusable portrait bust runtime combining `PortraitBustBinding`, `TutorFaceDriver`,
 * `PortraitStudyMotion`, resting stylized lip seal, optional `RimDepthTransmissionPass`,
 * and per-frame dynamic face stepping with zero DOM or app-bridge coupling.
 */
export class PortraitBustController<TManifest extends PortraitBustManifestLike = PortraitBustManifestLike> {
  readonly manifest: TManifest;
  readonly binding: PortraitBustBinding;
  readonly driver: TutorFaceDriver;
  readonly motion: PortraitStudyMotion;
  readonly root: Object3D;
  readonly real: boolean;
  readonly speechProfile?: SpeechCalibrationProfile;
  readonly face: PortraitSkinnedMesh;
  readonly rest: readonly number[];
  readonly calibrated: AudioFaceFrame;
  pose?: TutorFacePoseOutput;
  private _rimPass?: RimDepthTransmissionPass;
  private rimActive = false;
  private rimForceRedraw = false;
  private readonly vorOffset = { pitchRad: 0, yawRad: 0 };
  private readonly eyePoseScratch = {
    leftEyePitchRad: 0,
    rightEyePitchRad: 0,
    leftEyeYawRad: 0,
    rightEyeYawRad: 0,
    pupilScale: 1,
  };
  private readonly defaultDriverSpeechProfile: SpeechCalibrationProfile;
  private readonly baselineSpeechCalibration?: PortraitSpeechCalibrationConfig;
  private activeSpeechCalibrationOverride?: PortraitSpeechCalibrationConfig;
  private _resolvedSpeechCalibration: ResolvedSpeechCalibration;
  private _hasCustomSpeechCalibration = false;
  private readonly customSpeechScratch = createEmptyAudioFaceFrame();
  private rimReady = false;
  private releaseRimPositions?: () => void;
  private depthRig?: PortraitStudioRig;
  private readonly rimProjection = new Matrix4();
  private readonly rimPlanes = new Vector2();
  private readonly rimView = {
    center: new Vector3(),
    rimLightPos: new Vector3(),
    rimLightColor: new Color(),
  };

  constructor(
    gltf: Pick<PortraitGltfSource, 'scene' | 'animations'> & Partial<Pick<PortraitGltfSource, 'parser'>>,
    manifest: TManifest,
    binding: PortraitBustBinding,
    options: PortraitBustControllerOptions = {},
  ) {
    this.manifest = manifest;
    this.binding = binding;
    this.root = binding.root;
    this.real = manifest.style === 'realistic';
    binding.mergeBaselineAppearance(manifest as Partial<PortraitAppearanceConfig>);
    if (manifest.appearance) binding.mergeBaselineAppearance(manifest.appearance);
    if (manifest.portraitAppearance) binding.mergeBaselineAppearance(manifest.portraitAppearance);
    if (manifest.speechCalibration) binding.mergeBaselineAppearance({ speechCalibration: manifest.speechCalibration });
    if (options.speechCalibration) binding.mergeBaselineAppearance({ speechCalibration: options.speechCalibration });
    const extractedAll = extractPortraitAppearance({
      manifest,
      gltfJson: gltf.parser?.json,
      root: binding.root,
    });
    const baselineSpeech = options.speechCalibration ?? extractedAll.speechCalibration;
    this.baselineSpeechCalibration = baselineSpeech;
    if (!options.appearance && binding.appearance.speechCalibration && binding.appearance.speechCalibration !== baselineSpeech) {
      this.activeSpeechCalibrationOverride = binding.appearance.speechCalibration;
    }

    const { head, neck } = binding.solver.humanoidBones;
    if (!head || !neck) throw new Error('Missing tutor head/neck humanoid bones.');
    const cat = Boolean(manifest.framing.supportsCatExtras);
    const initialSpeech = parsePortraitSpeechCalibration(options.appearance?.speechCalibration)
      ?? this.activeSpeechCalibrationOverride
      ?? baselineSpeech;
    this.speechProfile = options.speechProfile
      ?? initialSpeech?.profile
      ?? (this.real ? 'realistic-female/lam-int8' : undefined);
    this.defaultDriverSpeechProfile = this.speechProfile
      ?? (initialSpeech?.archetype === 'realistic'
        ? 'realistic-female/lam-int8'
        : cat ? 'stylized-neko/lam-int8' : 'stylized-explorer/lam-int8');
    this._resolvedSpeechCalibration = resolveSpeechCalibration(
      initialSpeech ?? this.defaultDriverSpeechProfile,
      this.defaultDriverSpeechProfile,
    );
    this.refreshSpeechCalibration();
    this.driver = new TutorFaceDriver({
      supportsCatExtras: cat,
      suppressWorldBeats: options.suppressWorldBeats ?? true,
      seed: options.seed ?? (cat ? 217 : 31),
      speechProfile: this.defaultDriverSpeechProfile,
    });
    this.calibrated = this.driver.calibrated;
    this.driver.captureRestPose(binding.targets);
    this.face = binding.primaryFaceMesh;
    this.rest = Array.from(this.face.morphTargetInfluences ?? []);
    this.motion = new PortraitStudyMotion(gltf, head, neck, {
      realistic: this.real,
      activityClips: options.activityClips,
      gestureClips: options.gestureClips,
    });
    if (options.appearance) {
      this.applyAppearanceOverrides(options.appearance);
    }
  }

  /** Active Desktop Ultra rim depth pass (`undefined` while parked in Standard or on stylized busts). */
  get rimPass(): RimDepthTransmissionPass | undefined {
    return this.rimActive ? this._rimPass : undefined;
  }

  /** Effective resolved portrait appearance (including active speech calibration). */
  get appearance(): Readonly<PortraitAppearanceConfig> {
    const activeSpeech = this.mergedSpeechCalibration();
    return {
      ...this.binding.appearance,
      ...(activeSpeech !== undefined ? { speechCalibration: activeSpeech } : {}),
    };
  }

  /** Fully resolved runtime speech calibration currently driving this bust. */
  get resolvedSpeechCalibration(): Readonly<ResolvedSpeechCalibration> {
    return this._resolvedSpeechCalibration;
  }

  /** Update GPU micro-strand fiber colors (and lash/brow backing cards) live, or pass null to reset. */
  setMicroStrandColors(palette: Partial<MicroStrandColorPalette> | null): void {
    this.binding.setMicroStrandColors(palette);
  }

  /**
   * Apply declarative runtime appearance overrides (micro-strand colors, hair tint/calibration,
   * eye palette, speech calibration, lip wetness) cleanly, or pass `null` to reset to bust baseline.
   */
  applyAppearanceOverrides(overrides: Partial<PortraitAppearanceConfig> | null): void {
    this.binding.applyAppearanceOverrides(overrides);
    this.activeSpeechCalibrationOverride = overrides === null
      ? undefined
      : parsePortraitSpeechCalibration(overrides.speechCalibration);
    this.refreshSpeechCalibration();
  }

  private mergedSpeechCalibration(): PortraitSpeechCalibrationConfig | undefined {
    const base = this.baselineSpeechCalibration;
    const next = this.activeSpeechCalibrationOverride;
    if (!base) return next;
    if (!next) return base;
    return {
      ...(base.profile !== undefined ? { profile: base.profile } : {}),
      ...(next.profile !== undefined ? { profile: next.profile } : {}),
      ...(base.archetype !== undefined ? { archetype: base.archetype } : {}),
      ...(next.archetype !== undefined ? { archetype: next.archetype } : {}),
      ...(next.gains === null
        ? { gains: null }
        : next.gains !== undefined
          ? { gains: { ...(base.gains ?? {}), ...next.gains } }
          : base.gains !== undefined
            ? { gains: base.gains }
            : {}),
      ...(base.aperture || next.aperture ? { aperture: { ...base.aperture, ...next.aperture } } : {}),
      ...(base.thresholds || next.thresholds ? { thresholds: { ...base.thresholds, ...next.thresholds } } : {}),
    };
  }

  private refreshSpeechCalibration(): void {
    const active = this.mergedSpeechCalibration();
    this._resolvedSpeechCalibration = resolveSpeechCalibration(
      active ?? this.defaultDriverSpeechProfile,
      this.defaultDriverSpeechProfile,
    );
    const defaultArch = SPEECH_CALIBRATION_PROFILES[this.defaultDriverSpeechProfile].archetype;
    this._hasCustomSpeechCalibration = Boolean(
      active && (
        active.gains !== undefined
        || active.aperture !== undefined
        || active.thresholds !== undefined
        || (active.profile !== undefined && active.profile !== this.defaultDriverSpeechProfile)
        || (active.archetype !== undefined && active.archetype !== defaultArch)
      ),
    );
  }

  update(input: PortraitBustUpdateInput): TutorFacePoseOutput {
    const {
      dt,
      time,
      rig,
      activity = 'idle',
      reducedMotion = false,
      stress = 0,
      speech = null,
      paused = false,
      bilabialContact,
    } = input;
    const cat = this.driver.supportsCatExtras;
    const compact = rig.camera.aspect > 1;
    const glance = !reducedMotion && activity === 'listen' ? 1 : 0;
    let effectiveSpeech = speech;
    if (effectiveSpeech && this._hasCustomSpeechCalibration) {
      if (isRawLam(effectiveSpeech)) {
        effectiveSpeech = calibrateSpeechFrame(this.customSpeechScratch, effectiveSpeech, this._resolvedSpeechCalibration);
      } else {
        copyAudioFaceFrame(this.customSpeechScratch, effectiveSpeech);
        constrainMouth(this.customSpeechScratch.weights, true, this._resolvedSpeechCalibration);
        effectiveSpeech = this.customSpeechScratch;
      }
    }
    const pose = this.pose = this.driver.update({
      dt,
      timeSec: time,
      speech: effectiveSpeech,
      activity,
      stress,
      reducedMotion,
      paused,
      bilabialContact,
      gazeX: rig.orbit.yaw * 0.8 + (compact ? 0 : 0.12 * glance),
      gazeY: rig.orbit.pitch * 0.9 - (compact ? 0.13 * glance : 0),
    });
    const speaking = pose.speechSource !== 'none';
    if (!paused) this.motion.step(dt, activity, speaking, reducedMotion);
    this.driver.applyToRig(this.binding.targets);
    if (!this.real && this.face.morphTargetInfluences) {
      const w = this.face.morphTargetInfluences;
      const debug = this.driver.getDebugOverride();
      // Preserve the baked 0.20 Neko seal (0.32 on Explorer) only in silence.
      if (!speaking && debug?.mouthClose === undefined && !debug?.jawOpen) {
        const restClose = this.rest[ARKIT_INDEX.mouthClose];
        if (restClose !== undefined) {
          const close = w[ARKIT_INDEX.mouthClose] ?? 0;
          w[ARKIT_INDEX.mouthClose] = MathUtils.lerp(close, restClose, this.driver.speechRelease);
        }
      }
      if (!cat) {
        for (let i = 0; i < this.rest.length; i++) {
          const name = ARKIT_NAMES[i];
          const restWeight = this.rest[i];
          if (!name || !restWeight || name === 'mouthClose' || debug?.[name] !== undefined) continue;
          const restFactor = SPEECH_MOUTH_CHANNELS.includes(name) ? this.driver.speechRelease : 1;
          const amount = restWeight * (name.startsWith('mouthSmile') ? 0.65 : 0.85) * restFactor;
          w[i] = amount + (1 - amount) * (w[i] ?? 0);
        }
      }
    }
    this.motion.layerGesture({
      leftEye: this.binding.targets.leftEye,
      rightEye: this.binding.targets.rightEye,
      out: this.vorOffset,
    });
    // Keep wet-eye catchlights synced with the studio environment rotation on orbit.
    this.binding.setEyeEnvMapRotationY(rig.scene.environmentRotation.y);
    // Finish the spring pose before either depth or beauty can visit the
    // skeleton. r188 snapshots the last draw's boneMatrices on first use.
    this.binding.solver.step(paused ? 0 : dt);
    const hasVor = this.vorOffset.pitchRad !== 0 || this.vorOffset.yawRad !== 0;
    if (hasVor) {
      const s = this.eyePoseScratch;
      s.leftEyePitchRad = pose.leftEyePitchRad + this.vorOffset.pitchRad;
      s.rightEyePitchRad = pose.rightEyePitchRad + this.vorOffset.pitchRad;
      s.leftEyeYawRad = pose.leftEyeYawRad + this.vorOffset.yawRad;
      s.rightEyeYawRad = pose.rightEyeYawRad + this.vorOffset.yawRad;
      s.pupilScale = pose.pupilScale;
      this.binding.updateDynamicFace({ pose: s });
    } else {
      this.binding.updateDynamicFace({ pose });
    }
    return pose;
  }

  private updateRimView({ rimLight }: PortraitStudioRig) {
    const view = this.rimView;
    rimLight.target.getWorldPosition(view.center);
    rimLight.getWorldPosition(view.rimLightPos);
    view.rimLightColor.copy(rimLight.color).multiplyScalar(rimLight.intensity);
    return view;
  }

  applyQuality(settings: PortraitQualitySettings, rig: PortraitStudioRig): void {
    this.binding.setHairAlphaMode(settings.alphaMode, settings.alphaToCoverage);
    this.binding.setMicroStrandTier(settings.microStrandTier);
    this.binding.setMicroPoreEnabled(settings.realisticUltra);
    rig.setQualityMode(settings.realisticUltra ? 'desktop-ultra' : 'standard');
    const ribbons = this.real ? this.binding.microStrandRibbons?.mesh : undefined;
    this.depthRig?.keyShadow.detach(ribbons);
    rig.keyShadow.attach(ribbons);
    this.depthRig = ribbons ? rig : undefined;
    this.setRimEnabled(settings.realisticUltra, rig);
  }

  setRimEnabled(enabled: boolean, rig: PortraitStudioRig): void {
    if (!enabled || !this.real) {
      this.parkRim();
      return;
    }
    if (!this._rimPass) {
      // Only the bound head (including ears) and neck skin can contribute
      // tissue thickness. Do not let unrelated meshes invalidate cached depth.
      const skinMeshes = new Set<Object3D>(this.binding.skinMeshes);
      this._rimPass = createRimDepthTransmissionPass({
        ...this.updateRimView(rig),
        tier: 'ultra',
        radius: RIM_RADIUS,
        filter: mesh => skinMeshes.has(mesh) && !Array.isArray(mesh.material)
          && mesh.material.depthWrite && !mesh.material.transparent,
      });
      // One 1.33 mm sample across the 0.34 m frustum, before the first
      // allocation. The skin shader queries the actual depth dimensions.
      this._rimPass.renderTarget.setSize(RIM_DEPTH_SIZE, RIM_DEPTH_SIZE);
      if (this.face.geometry.hasAttribute('portraitCurrent')) {
        this.releaseRimPositions = bindRimPositions(this.face, this._rimPass.camera);
      }
    } else if (
      this._rimPass.renderTarget.width !== RIM_DEPTH_SIZE
      || this._rimPass.renderTarget.height !== RIM_DEPTH_SIZE
    ) {
      // Restore the parked depth target without recreating RimSkinEntry materials/pipelines.
      this._rimPass.renderTarget.setSize(RIM_DEPTH_SIZE, RIM_DEPTH_SIZE);
      this.rimForceRedraw = true;
    }
    this.rimActive = true;
    this.binding.setRimDepthTransmission(this._rimPass.getShaderUniforms());
  }

  /** Request this frame's depth before the Ultra beauty draw. Standalone
   * calls render immediately. A paired pipeline can queue a moving-light
   * redraw. Unchanged views still let the pass report an exact cache hit. */
  renderRim(renderer: WebGPURenderer, rig: PortraitStudioRig): boolean {
    const pass = this.rimPass;
    if (!pass) return false;
    const view = this.updateRimView(rig), uniforms = pass.getShaderUniforms();
    const force = this.rimForceRedraw;
    const moved = !force && this.rimReady && !view.rimLightPos.equals(uniforms.rimLightPos);
    return rig.keyShadow.renderRim(renderer, this.binding.microStrandRibbons?.mesh, () => {
      const rendered = pass.render(renderer, rig.scene, force ? { ...view, force: true } : view);
      this.binding.setRimDepthTransmission(uniforms);
      this.rimForceRedraw = false;
      this.rimReady = true;
      return rendered;
    }, moved && (() => {
      // The light moves even in the idle orbit. Record the current projection
      // before the receivers bind it, without modifying the pass's dirty keys.
      const { camera } = pass, { center, rimLightPos, rimLightColor } = view;
      const r = RIM_RADIUS, d = center.distanceTo(rimLightPos);
      camera.position.copy(rimLightPos);
      camera.up.set(0, 1, 0);
      if (Math.abs(rimLightPos.y - center.y) > d * 0.999) camera.up.set(0, 0, 1);
      camera.lookAt(center);
      camera.updateMatrixWorld();
      const range = this.rimPlanes.set(Math.max(0, d - r), d + r);
      this.binding.setRimDepthTransmission({
        ...uniforms, rimLightPos, rimLightColor, rimDepthNearFar: range,
        rimLightViewProj: this.rimProjection.makeOrthographic(-r, r, r, -r,
          range.x, range.y, WebGPUCoordinateSystem).multiply(camera.matrixWorldInverse),
      });
    }));
  }

  private parkRim(): void {
    if (!this._rimPass) {
      this.rimActive = false;
      return;
    }
    this.rimActive = false;
    this.rimReady = false;
    this.rimForceRedraw = false;
    this.depthRig?.keyShadow.cancelRim(this.binding.microStrandRibbons?.mesh);
    this.binding.setRimDepthTransmission(null);
    // Shrink the depth target to 1x1 (releasing GPU storage via RenderTarget.dispose)
    // while keeping RimSkinEntry materials and WebGPU pipelines warm across Ultra toggles.
    this._rimPass.renderTarget.setSize(1, 1);
  }

  private disposeRim(): void {
    if (!this._rimPass) return;
    this.rimActive = false;
    this.rimForceRedraw = false;
    this.depthRig?.keyShadow.cancelRim(this.binding.microStrandRibbons?.mesh);
    this.releaseRimPositions?.();
    this.releaseRimPositions = undefined;
    this.binding.setRimDepthTransmission(null);
    this._rimPass.dispose();
    this._rimPass = undefined;
    this.rimReady = false;
  }

  dispose(): void {
    this.disposeRim();
    this.depthRig?.keyShadow.detach(this.binding.microStrandRibbons?.mesh);
    this.depthRig = undefined;
    this.root.removeFromParent();
    this.motion.dispose();
    this.binding.dispose();
  }
}
