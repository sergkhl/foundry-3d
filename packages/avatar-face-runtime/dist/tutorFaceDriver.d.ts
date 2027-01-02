import { type Object3D } from 'three/webgpu';
import { type AvatarMorphWeights, type PartialMorphWeights } from './arkitNames.ts';
import { type AudioFaceFrame } from './audioFaceFrame.ts';
import { type SpeechCalibrationProfile } from './speechCalibration.ts';
import { type TutorReactionId } from './tutorReactions.ts';
import { type UnifiedFaceFrame } from './unifiedFaceFrame.ts';
export { ARKIT_COUNT, ARKIT_INDEX, ARKIT_NAMES, STYLIZED_EXTRA_MORPHS, clamp01, type ArkitName, type AvatarMorphName, type AvatarMorphWeights, type PartialMorphWeights, } from './arkitNames.ts';
export { AudioFaceDsp, copyAudioFaceFrame, createEmptyAudioFaceFrame, type AudioFaceFrame, } from './audioFaceDsp.ts';
export { NeuralBilabialDetector } from './neuralBilabialDetector.ts';
export * from './tutorReactions.ts';
export { SPEECH_CALIBRATION_PROFILES, REALISTIC_FEMALE_LAM_GAINS, applyBilabialClosure, calibrateSpeechFrame, compressSpeechAperture, constrainMouth, effectiveMouthAperture, type SpeechApertureConfig, type SpeechCalibrationProfile, } from './speechCalibration.ts';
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
type EyeShadow = {
    uBlinkAmount: {
        value: number;
    };
};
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
/**
 * Stateful study reactions, procedural life and slew-capped audio articulation for one tutor.
 * The pose and weights are reused. Copy them if retaining a frame for playback.
 */
export declare class TutorFaceDriver {
    readonly supportsCatExtras: boolean;
    readonly suppressWorldBeats: boolean;
    private readonly seed;
    private readonly portrait;
    readonly calibrated: AudioFaceFrame;
    private readonly profile;
    private readonly dynamics;
    private readonly idle;
    private release;
    private hasTrackedGaze;
    private readonly projection;
    private readonly expression;
    private readonly target;
    private readonly smoothed;
    private readonly weights;
    private readonly rotation;
    private readonly angles;
    private readonly rest;
    private time;
    private activity;
    private smileCycle;
    private reaction;
    private debug;
    private readonly pose;
    constructor(options?: TutorFaceDriverOptions);
    /** Eased return to the baked resting seal for stylized mesh bindings. */
    get speechRelease(): number;
    triggerReaction(id: TutorReactionId, intensity?: number): void;
    clearReaction(): void;
    setDebugOverride(weights: Readonly<PartialMorphWeights> | null): void;
    getDebugOverride(): Readonly<PartialMorphWeights> | null;
    onGesture(gesture: string): void;
    onCelebrate(tier: 'minor' | 'major'): void;
    onBluff(): void;
    private transitions;
    private catMotion;
    private mood;
    private composeMorphs;
    update(input: TutorFaceInput): TutorFacePoseOutput;
    private publish;
    applyToMeshes(meshes: readonly MorphMesh[]): void;
    /** Optional explicit capture at bind time. Otherwise each joint is captured on first apply. */
    captureRestPose(targets: TutorFaceRigTargets): void;
    private rotate;
    applyToRig(targets: TutorFaceRigTargets): void;
    inspect(): TutorFaceInspection;
}
