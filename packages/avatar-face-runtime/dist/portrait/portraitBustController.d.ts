import { type Object3D, type WebGPURenderer } from 'three/webgpu';
import { type RimDepthTransmissionPass } from '@foundry-3d/webgpu-kit';
import { type AudioFaceFrame } from '../audioFaceDsp.js';
import { TutorFaceDriver, type TutorFacePoseOutput } from '../tutorFaceDriver.js';
import type { PortraitBustBinding, PortraitGltfSource, PortraitSkinnedMesh } from './portraitBustBinder.js';
import type { PortraitQualitySettings } from './portraitPostPass.js';
import type { PortraitFraming, PortraitStudioRig, PortraitStyle } from './portraitStudioRig.js';
export declare const DEFAULT_PORTRAIT_ACTIVITY_CLIPS: Readonly<Record<string, string>>;
export declare const DEFAULT_PORTRAIT_GESTURE_CLIPS: Readonly<Record<string, string>>;
export interface PortraitStudyMotionOptions {
    realistic?: boolean;
    activityClips?: Readonly<Record<string, string>>;
    gestureClips?: Readonly<Record<string, string>>;
}
/**
 * Mix authored upper-body study loops under `TutorFaceDriver`.
 * One-shot gesture clips retain their head and neck tracks so nods and shakes
 * layer cleanly over procedural gaze.
 */
export declare class PortraitStudyMotion {
    private readonly head;
    private readonly neck;
    private readonly mixer;
    private readonly actions;
    private readonly idle?;
    private readonly headMotion;
    private readonly neckMotion;
    private readonly real;
    private readonly activityClips;
    private readonly gestureClips;
    private gesture?;
    private base;
    private speechHold;
    constructor(gltf: Pick<PortraitGltfSource, 'scene' | 'animations'>, head: Object3D, neck: Object3D, options?: boolean | PortraitStudyMotionOptions);
    get current(): string;
    play(id: string): void;
    step(dt: number, activity: string, speaking: boolean, reduced: boolean): void;
    layerGesture(): void;
    dispose(): void;
}
/**
 * Shared lam-int8 calibration for stylized busts (Neko Scholar and Stylized Explorer).
 * Realistic portraits perform their own calibration via TutorFaceDriver's speechProfile.
 */
export declare function calibrateStylizedSpeech(out: AudioFaceFrame, frame: Readonly<AudioFaceFrame>, supportsCatExtras: boolean): AudioFaceFrame;
export interface PortraitBustManifestLike {
    readonly id?: string;
    readonly style: PortraitStyle;
    readonly framing: PortraitFraming;
    readonly geometry?: {
        readonly hasHairCards?: boolean;
    };
}
export interface PortraitBustControllerOptions {
    seed?: number;
    suppressWorldBeats?: boolean;
    speechProfile?: 'realistic-female-v1/lam-int8';
    activityClips?: Readonly<Record<string, string>>;
    gestureClips?: Readonly<Record<string, string>>;
}
export interface PortraitBustUpdateInput {
    dt: number;
    time: number;
    rig: PortraitStudioRig;
    activity?: string;
    reducedMotion?: boolean;
    stress?: number;
    speech?: Readonly<AudioFaceFrame> | null;
    bilabialContact?: number;
}
/**
 * Reusable portrait bust runtime combining `PortraitBustBinding`, `TutorFaceDriver`,
 * `PortraitStudyMotion`, resting stylized lip seal, optional `RimDepthTransmissionPass`,
 * and per-frame dynamic face stepping with zero DOM or app-bridge coupling.
 */
export declare class PortraitBustController<TManifest extends PortraitBustManifestLike = PortraitBustManifestLike> {
    readonly manifest: TManifest;
    readonly binding: PortraitBustBinding;
    readonly driver: TutorFaceDriver;
    readonly motion: PortraitStudyMotion;
    readonly root: Object3D;
    readonly real: boolean;
    readonly speechProfile?: 'realistic-female-v1/lam-int8';
    readonly face: PortraitSkinnedMesh;
    readonly rest: readonly number[];
    readonly calibrated: AudioFaceFrame;
    pose?: TutorFacePoseOutput;
    rimPass?: RimDepthTransmissionPass;
    private readonly rimView;
    constructor(gltf: Pick<PortraitGltfSource, 'scene' | 'animations'>, manifest: TManifest, binding: PortraitBustBinding, options?: PortraitBustControllerOptions);
    update(input: PortraitBustUpdateInput): TutorFacePoseOutput;
    private updateRimView;
    applyQuality(settings: PortraitQualitySettings, rig: PortraitStudioRig): void;
    setRimEnabled(enabled: boolean, rig: PortraitStudioRig): void;
    renderRim(renderer: WebGPURenderer, rig: PortraitStudioRig): boolean;
    private disposeRim;
    dispose(): void;
}
