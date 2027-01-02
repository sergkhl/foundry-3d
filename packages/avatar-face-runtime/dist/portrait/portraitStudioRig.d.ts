import { CubeRenderTarget, DataTexture, DirectionalLight, Group, HemisphereLight, PerspectiveCamera, Scene, type Node, type ToneMapping, type WebGPURenderer } from 'three/webgpu';
import { StudioKeyShadow } from './studioDepth.ts';
export declare const DEFAULT_MAX_ORBIT_YAW_RAD: number;
export declare const DEFAULT_MAX_ORBIT_PITCH_RAD: number;
export declare const DEFAULT_PORTRAIT_HEADROOM_RATIO = 0.038;
/** True portrait studio vertical FOV (~114 mm eq desktop portrait / ~76 mm eq mobile strip). */
export declare const DEFAULT_PORTRAIT_STUDIO_FOV_DEG = 18;
/** PCF radius in texels at 1024. Standard has no TRAA to filter a wide penumbra. */
export declare const DEFAULT_PORTRAIT_SHADOW_RADIUS_STANDARD = 4.75;
export declare const DEFAULT_PORTRAIT_SHADOW_RADIUS_ULTRA = 6.5;
/** Blender 5.x OCIO AgX Medium-High Contrast log-space contrast slope around middle gray (0.18 -> 10/16.5). */
export declare const AGX_MEDIUM_HIGH_CONTRAST = 1.16;
export declare const AGX_MIDDLE_GRAY_LOG_PIVOT: number;
/**
 * Three.js AgX view transform with Blender's `AgX - Medium High Contrast` log-space
 * grading primary (`contrast = 1.20` about middle gray `0.18`). Registered on the
 * portrait renderer's `NodeLibrary` so Standard and Desktop Ultra share identical
 * filmic midtone punch and deep shadow roll-off with zero extra render passes.
 */
export declare const agxMediumHighContrastToneMapping: (color: Node, exposure: Node) => Node;
export type PortraitStyle = 'stylized' | 'realistic';
export type PortraitAgxLook = 'medium-high-contrast' | 'base';
export type StudioSoftboxShape = 'rect' | 'disc' | 'octabox';
export interface StudioLightSpec {
    readonly color: number;
    readonly intensity: number;
    readonly position: readonly [number, number, number];
}
export interface StudioSoftboxSpec {
    readonly position: readonly [number, number, number];
    readonly width: number;
    readonly height: number;
    readonly power: number;
    readonly rgb: readonly [number, number, number];
    readonly shape?: StudioSoftboxShape;
    /** Optional dome baffle / egg-crate grid falloff in [0, 1]. */
    readonly gridFalloff?: number;
}
export interface StudioNegativeFillSpec {
    readonly direction: readonly [number, number, number];
    /** Absorption fraction in [0, 1] on the shadow-side hemisphere. */
    readonly strength: number;
    /** Cosine spread in (0, 2] controlling the angular width of the negative-fill V-flat. */
    readonly spread?: number;
}
export interface StudioStyleLightingSpec {
    readonly key: StudioLightSpec;
    readonly fill: StudioLightSpec;
    readonly rim: StudioLightSpec;
    /** Optional elevated non-shadow hair/shoulder separation kicker light. */
    readonly hairRim?: StudioLightSpec;
    /** Optional per-style hemisphere ground tint (darker studio floor prevents under-chin washout). */
    readonly hemiGround?: number;
    readonly hemiIntensity: number;
    readonly environmentIntensity: number;
    readonly ambientScale: number;
    /** Optional directional negative-fill absorption flag baked into the studio PMREM. */
    readonly negativeFill?: StudioNegativeFillSpec;
    readonly softboxes: readonly StudioSoftboxSpec[];
}
export interface PortraitStudioLightingPreset {
    readonly name: string;
    readonly backdrop: {
        readonly edge: readonly [number, number, number];
        readonly center: readonly [number, number, number];
        readonly keyLift: readonly [number, number, number];
        readonly sheen: readonly [number, number, number];
    };
    readonly hemiSky: number;
    readonly hemiGround: number;
    readonly pmremAmbientBase: readonly [number, number, number];
    readonly pmremAmbientGradient: readonly [number, number, number];
    readonly realistic: StudioStyleLightingSpec;
    readonly stylized: StudioStyleLightingSpec;
    readonly eyeSoftboxes: readonly StudioSoftboxSpec[];
}
/**
 * Default warm editorial tungsten-daylight portrait lighting calibrated for AgX tone mapping:
 * charcoal-espresso sweep, warm ~4000K key on +X, neutral-warm wrap fill on -X,
 * golden-amber rim on -X/-Z, and physically scaled studio softboxes for skin and wet eyes.
 */
export declare const WARM_STUDIO_LIGHTING_PRESET: PortraitStudioLightingPreset;
export interface PortraitRendererOptions {
    toneMapping?: ToneMapping;
    toneMappingExposure?: number;
    /** AgX contrast look registered on the portrait renderer's NodeLibrary (default 'medium-high-contrast'). */
    look?: PortraitAgxLook;
}
interface ToneMappingLibraryLike {
    addToneMapping?(toneMappingNode: (color: Node, exposure: Node) => Node, toneMapping: ToneMapping): void;
    getToneMappingFunction?(toneMapping: ToneMapping): ((color: Node, exposure: Node) => Node) | null;
}
/** Configure canonical AgX tone mapping (Medium High Contrast look) and calibrated exposure for portrait studio rendering. */
export declare function configurePortraitRenderer<T extends {
    toneMapping: ToneMapping;
    toneMappingExposure: number;
    library?: ToneMappingLibraryLike;
}>(renderer: T, options?: PortraitRendererOptions): T;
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
    /** Lighting preset (defaults to `WARM_STUDIO_LIGHTING_PRESET`). */
    preset?: PortraitStudioLightingPreset;
    /** Custom scene background node. Defaults to warm editorial studio sweep; pass null to disable. */
    backgroundNode?: Node | null;
    /** Square key shadow map resolution in texels (default 1024). */
    shadowMapSize?: number;
    /** Maximum drag-to-peek yaw offset in radians (default 28 deg). */
    maxYawRad?: number;
    /** Maximum drag-to-peek pitch offset in radians (default 14 deg). */
    maxPitchRad?: number;
    /** Runtime portrait vertical FOV override preserving manifest span (defaults to 18 deg; pass null to use manifest FOV). */
    fovOverrideDeg?: number | null;
}
/**
 * Fit the authored portrait tightly to the visible panel with configurable headroom
 * above the actual crown/cat-ears and an optional explicit top inset in CSS pixels.
 * Keeps the cut torso edge anchored below the bottom of the frame across desktop
 * portrait cards, compact mobile strips, and tall narrow panes.
 */
export declare function portraitFrame(f: PortraitFraming, width: number, height: number, topInsetPx?: number, headroomRatio?: number, fovOverrideDeg?: number): PortraitFrameResult;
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
 * Screen-space warm editorial studio sweep: charcoal-espresso edges fading into
 * a soft amber-taupe center vignette, subtle feathered diagonal studio gobo falloff,
 * and zero-mean procedural linen/canvas micro-grain to break up dark 8-bit banding.
 */
export declare function createPortraitStudioBackdrop(preset?: PortraitStudioLightingPreset): Node;
/**
 * Linear warm studio PMREM environment for studio portraits.
 * Supports disc/octabox modifiers, egg-crate grid collimation, and directional negative fill
 * at zero per-frame GPU cost. Wet eye surfaces (`wet = true`) use physically scaled warm
 * studio octaboxes matched to the active key/fill orientation for corneal reflections.
 */
export declare function createStudioReflection(renderer: WebGPURenderer, wet: boolean, style?: PortraitStyle, preset?: PortraitStudioLightingPreset): CubeRenderTarget;
/**
 * Shared portrait studio rig with warm editorial octabox/negative-fill PMREM,
 * dual-rim separation (ear transmission + elevated hair/shoulder kicker), eye-catchlight
 * factory, true portrait focal length framing, and critically damped drag-to-peek orbit.
 */
export declare class PortraitStudioRig {
    readonly preset: PortraitStudioLightingPreset;
    readonly scene: Scene<import("three").Object3DEventMap>;
    readonly camera: PerspectiveCamera;
    readonly orbit: PortraitOrbit;
    readonly lightGroup: Group<import("three").Object3DEventMap>;
    readonly hemiLight: HemisphereLight;
    readonly keyLight: DirectionalLight;
    readonly fillLight: DirectionalLight;
    readonly rimLight: DirectionalLight;
    readonly hairRimLight: DirectionalLight;
    private readonly renderer;
    /** @internal WebGPU depth scheduling for this rig's render list. */
    readonly keyShadow: StudioKeyShadow;
    private readonly ownedBackground?;
    private readonly fovOverrideDeg?;
    private environment?;
    private environmentStyle?;
    private eyeTexture?;
    private eyeUsers;
    private framing?;
    private frame?;
    private focusZ;
    private topInsetPx;
    private headroomRatio;
    private qualityMode;
    constructor(renderer: WebGPURenderer, options?: PortraitStudioRigOptions);
    get currentFrame(): Readonly<PortraitFrameResult> | undefined;
    /** Overlapping bust bindings can share the same pixels. Rotation is per material. */
    createEyeReflection(): {
        readonly texture: DataTexture;
        dispose(): void;
    };
    /** Adjust realistic PCF penumbra radius for Standard (no TRAA) vs Desktop Ultra (TRAA). */
    setQualityMode(mode: 'standard' | 'desktop-ultra'): void;
    private updateShadowRadius;
    configure(config: PortraitRigConfig, width: number, height: number): void;
    resize(width: number, height: number, topInsetPx?: number, headroomRatio?: number): void;
    update(dt: number, time: number, reduced?: boolean): void;
    dispose(): void;
}
export {};
