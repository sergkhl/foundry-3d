import { type Object3D, type WebGPURenderer } from 'three/webgpu';
import { type RimDepthTransmissionPass } from '@foundry-3d/webgpu-kit';
import { type AudioFaceFrame } from '../audioFaceDsp.ts';
import { type PortraitSpeechCalibrationConfig, type ResolvedSpeechCalibration, type SpeechCalibrationProfile } from '../speechCalibration.ts';
import { TutorFaceDriver, type TutorFacePoseOutput } from '../tutorFaceDriver.ts';
import type { MicroStrandColorPalette } from './microStrandRibbons.ts';
import { type PortraitAppearanceConfig, type PortraitBustBinding, type PortraitGltfSource, type PortraitSkinnedMesh } from './portraitBustBinder.ts';
import type { PortraitQualitySettings } from './portraitPostPass.ts';
import type { PortraitFraming, PortraitStudioRig, PortraitStyle } from './portraitStudioRig.ts';
export declare const DEFAULT_PORTRAIT_ACTIVITY_CLIPS: Readonly<Record<string, string>>;
export declare const DEFAULT_PORTRAIT_GESTURE_CLIPS: Readonly<Record<string, string>>;
export interface PortraitStudyMotionOptions {
    realistic?: boolean;
    activityClips?: Readonly<Record<string, string>>;
    gestureClips?: Readonly<Record<string, string>>;
}
export interface GestureVorTargets {
    leftEye?: Pick<Object3D, 'quaternion'> | null;
    rightEye?: Pick<Object3D, 'quaternion'> | null;
    /** Optional output receiving the applied ocular counter-rotation in gaze convention (positive pitch up, positive yaw left). */
    out?: {
        pitchRad: number;
        yawRad: number;
    };
}
/**
 * Mix authored upper-body study loops under `TutorFaceDriver`.
 * One-shot gesture clips retain their head and neck tracks so nods and shakes
 * layer cleanly over procedural gaze, with optional VOR eye counter-rotation.
 */
export declare class PortraitStudyMotion {
    private readonly head;
    private readonly neck;
    private readonly mixer;
    private readonly actions;
    private readonly idle?;
    private readonly headRestInv;
    private readonly neckRestInv;
    private readonly headMotion;
    private readonly neckMotion;
    private readonly scratchQuatA;
    private readonly scratchQuatB;
    private readonly scratchEuler;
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
    layerGesture(vor?: GestureVorTargets): void;
    dispose(): void;
}
export interface PortraitBustManifestLike {
    readonly id?: string;
    readonly style: PortraitStyle;
    readonly framing: PortraitFraming;
    readonly geometry?: {
        readonly hasHairCards?: boolean;
    };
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
export declare class PortraitBustController<TManifest extends PortraitBustManifestLike = PortraitBustManifestLike> {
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
    private _rimPass?;
    private rimActive;
    private rimForceRedraw;
    private readonly vorOffset;
    private readonly eyePoseScratch;
    private readonly defaultDriverSpeechProfile;
    private readonly baselineSpeechCalibration?;
    private activeSpeechCalibrationOverride?;
    private _resolvedSpeechCalibration;
    private _hasCustomSpeechCalibration;
    private readonly customSpeechScratch;
    private rimReady;
    private releaseRimPositions?;
    private depthRig?;
    private readonly rimProjection;
    private readonly rimPlanes;
    private readonly rimView;
    constructor(gltf: Pick<PortraitGltfSource, 'scene' | 'animations'> & Partial<Pick<PortraitGltfSource, 'parser'>>, manifest: TManifest, binding: PortraitBustBinding, options?: PortraitBustControllerOptions);
    /** Active Desktop Ultra rim depth pass (`undefined` while parked in Standard or on stylized busts). */
    get rimPass(): RimDepthTransmissionPass | undefined;
    /** Effective resolved portrait appearance (including active speech calibration). */
    get appearance(): Readonly<PortraitAppearanceConfig>;
    /** Fully resolved runtime speech calibration currently driving this bust. */
    get resolvedSpeechCalibration(): Readonly<ResolvedSpeechCalibration>;
    /** Update GPU micro-strand fiber colors (and lash/brow backing cards) live, or pass null to reset. */
    setMicroStrandColors(palette: Partial<MicroStrandColorPalette> | null): void;
    /**
     * Apply declarative runtime appearance overrides (micro-strand colors, hair tint/calibration,
     * eye palette, speech calibration, lip wetness) cleanly, or pass `null` to reset to bust baseline.
     */
    applyAppearanceOverrides(overrides: Partial<PortraitAppearanceConfig> | null): void;
    private mergedSpeechCalibration;
    private refreshSpeechCalibration;
    update(input: PortraitBustUpdateInput): TutorFacePoseOutput;
    private updateRimView;
    applyQuality(settings: PortraitQualitySettings, rig: PortraitStudioRig): void;
    setRimEnabled(enabled: boolean, rig: PortraitStudioRig): void;
    /** Request this frame's depth before the Ultra beauty draw. Standalone
     * calls render immediately. A paired pipeline can queue a moving-light
     * redraw. Unchanged views still let the pass report an exact cache hit. */
    renderRim(renderer: WebGPURenderer, rig: PortraitStudioRig): boolean;
    private parkRim;
    private disposeRim;
    dispose(): void;
}
