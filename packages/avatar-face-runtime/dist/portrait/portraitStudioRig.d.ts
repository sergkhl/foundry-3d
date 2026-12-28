import { DirectionalLight, Group, HemisphereLight, PerspectiveCamera, Scene, type CubeRenderTarget, type Node, type WebGPURenderer } from 'three/webgpu';
export declare const DEFAULT_MAX_ORBIT_YAW_RAD: number;
export declare const DEFAULT_MAX_ORBIT_PITCH_RAD: number;
export declare const DEFAULT_PORTRAIT_HEADROOM_RATIO = 0.038;
export type PortraitStyle = 'stylized' | 'realistic';
export interface PortraitFraming {
    eyeHeightM: number;
    bustCenterY: number;
    /** Optional actual top-of-crown (or cat-ear tip) height in meters for tight headroom framing. */
    crownHeightM?: number;
    defaultCameraDistM: number;
    cameraFovDeg: number;
    supportsCatExtras?: boolean;
}
export interface PortraitRigConfig {
    style: PortraitStyle;
    framing: PortraitFraming;
}
export interface PortraitFrameResult {
    aspect: number;
    heightM: number;
    focusY: number;
    distance: number;
    fov: number;
}
export type StudioCameraZone = 'full' | 'torso' | 'face';
export interface StudioCameraFrameOptions {
    zone: StudioCameraZone;
    referenceHeightM: number;
    headWorldY: number;
    chestWorldY: number;
    /** Optional actual top-of-crown/hair world Y relative to feet (meters) so extreme combined proportions stay unclipped. */
    subjectTopY?: number;
    stageWidth: number;
    stageHeight: number;
    canvasWidth: number;
    canvasHeight: number;
}
export interface StudioCameraFrameResult {
    targetY: number;
    distance: number;
    fov: number;
}
export interface PortraitStudioRigOptions {
    /** Custom scene background node. Defaults to smoked-glass studio radiance; pass null to disable. */
    backgroundNode?: Node | null;
    /** Square key shadow map resolution in texels (default 2048). */
    shadowMapSize?: number;
    /** Maximum drag-to-peek yaw offset in radians (default 28 deg). */
    maxYawRad?: number;
    /** Maximum drag-to-peek pitch offset in radians (default 14 deg). */
    maxPitchRad?: number;
}
/**
 * Fit the authored portrait tightly to the visible panel with configurable headroom
 * above the actual crown/cat-ears and an optional explicit top inset in CSS pixels.
 * Keeps the cut torso edge anchored below the bottom of the frame across desktop
 * portrait cards, compact mobile strips, and tall narrow panes.
 */
export declare function portraitFrame(f: PortraitFraming, width: number, height: number, topInsetPx?: number, headroomRatio?: number): PortraitFrameResult;
/**
 * Generalize responsive framing for Avatar Studio across full-body, torso, and face
 * close-up zones, accounting for both stage aspect ratio and partial-canvas stage height.
 */
export declare function computeStudioCameraFrame(opts: StudioCameraFrameOptions): StudioCameraFrameResult;
/** Closed-form critical damping from the release pose, with zero initial velocity. */
export declare class PortraitOrbit {
    yaw: number;
    pitch: number;
    readonly maxYawRad: number;
    readonly maxPitchRad: number;
    private returnAge;
    private startYaw;
    private startPitch;
    private returning;
    constructor(maxYawRad?: number, maxPitchRad?: number);
    get isReturning(): boolean;
    set(yaw: number, pitch: number): void;
    release(): void;
    step(dt: number, reducedMotion?: boolean): void;
}
/**
 * Screen-space radiance keeps the backdrop still while the subject turns.
 * A broad cool pool, warm reflection and oblique highlight fade into obsidian edges.
 */
export declare function createSmokedGlassBackdrop(): Node;
/**
 * Linear softbox PMREM environment for studio portraits.
 * Only wet eye surfaces (cornea/tearline) use `wet = true` with high-luminance
 * catchlights so skin and hair highlights stay within exposure.
 */
export declare function createStudioReflection(renderer: WebGPURenderer, wet: boolean, style?: PortraitStyle): CubeRenderTarget;
/**
 * Shared 3-point portrait studio rig with calibrated PMREM, eye-catchlight
 * factory, responsive framing, and critically damped drag-to-peek orbit.
 */
export declare class PortraitStudioRig {
    readonly scene: Scene<import("three").Object3DEventMap>;
    readonly camera: PerspectiveCamera;
    readonly orbit: PortraitOrbit;
    readonly lightGroup: Group<import("three").Object3DEventMap>;
    readonly hemiLight: HemisphereLight;
    readonly keyLight: DirectionalLight;
    readonly fillLight: DirectionalLight;
    readonly rimLight: DirectionalLight;
    private readonly renderer;
    private readonly ownedBackground?;
    private environment?;
    private environmentStyle?;
    private framing?;
    private frame?;
    private focusZ;
    private topInsetPx;
    private headroomRatio;
    constructor(renderer: WebGPURenderer, options?: PortraitStudioRigOptions);
    get currentFrame(): Readonly<PortraitFrameResult> | undefined;
    /** Owned by the realistic bust binding and released with its eye materials. */
    createEyeReflection(): CubeRenderTarget;
    configure(config: PortraitRigConfig, width: number, height: number): void;
    resize(width: number, height: number, topInsetPx?: number, headroomRatio?: number): void;
    update(dt: number, time: number, reduced?: boolean): void;
    dispose(): void;
}
