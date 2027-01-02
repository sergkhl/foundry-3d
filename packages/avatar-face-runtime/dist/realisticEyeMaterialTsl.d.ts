import { Color, Node, Vector2, Vector3, type ColorRepresentation, type LightingModelDirectInput, type Material, type MeshPhysicalNodeMaterial, type MeshStandardNodeMaterial, type NodeBuilder, type Texture, type UniformNode } from 'three/webgpu';
import { StudioLightingModel, StudioStandardNodeMaterial } from './avatarMaterialNodes.ts';
/** Declarative ocular appearance palette for realistic portrait eyes (iris, sclera, cornea, tear line, caruncle, conjunctiva). */
export interface PortraitEyePalette {
    /** Multiplicative iris albedo tint hex (default '#ffffff' preserves authored iris map). */
    irisTintHex?: string;
    /** Sclera tint hex (default '#ebe0d6'). */
    scleraTintHex?: string;
    /** Outer limbal ring darkening [0, 1] (default 0.38). */
    limbalDarken?: number;
    /** Opposite-side refracted iris caustic / translucent SSS strength [0, 1] (default 0.48). */
    irisSssStrength?: number;
    /** Linear RGB iris caustic tint multiplier (default [1.16, 1.01, 0.84]). */
    irisCausticTint?: readonly [number, number, number];
    /** Baseline pupil dilation scale [0.65, 1.45] (default 1.08). */
    pupilScale?: number;
    /** Moist sclera roughness (default 0.16, or authored GLB eye roughness when bound). */
    scleraRoughness?: number;
    /** Matte iris stroma roughness (default 0.44). */
    irisRoughness?: number;
    /** Upper orbital eyelid shadow strength [0, 1] (default 0.78). */
    upperLidShadow?: number;
    /** Lower orbital eyelid shadow strength [0, 1] (default 0.24). */
    lowerLidShadow?: number;
    /** Cornea dome roughness (default 0.018). */
    corneaRoughness?: number;
    /** Cornea specular intensity multiplier (default 1.0). */
    corneaSpecularIntensity?: number;
    /** Cornea refractive index (default 1.376). */
    corneaIor?: number;
    /** Tear-line meniscus roughness (default 0.025). */
    tearLineRoughness?: number;
    /** Tear-line meniscus specular intensity (default 1.15). */
    tearLineSpecularIntensity?: number;
    /** Tear-line meniscus concave normal strength [0, 1] (default 0.65). */
    tearLineMeniscusStrength?: number;
    /** Medial canthus caruncle tint hex (default '#ba746f' or authored GLB color). */
    caruncleHex?: string;
    /** Conjunctiva sclera-edge ivory hex (default derived from GLB color * scleraTint or '#c3a89c'). */
    conjunctivaIvoryHex?: string;
    /** Conjunctiva orbital recess pink hex (default '#b8857d'). */
    conjunctivaRecessHex?: string;
}
/** Default studio realistic eye palette matching the shipping portrait calibration. */
export declare const DEFAULT_PORTRAIT_EYE_PALETTE: Readonly<{
    irisTintHex: string;
    scleraTintHex: string;
    limbalDarken: number;
    irisSssStrength: number;
    irisCausticTint: readonly [number, number, number];
    pupilScale: number;
    scleraRoughness: number;
    irisRoughness: number;
    upperLidShadow: number;
    lowerLidShadow: number;
    corneaRoughness: number;
    corneaSpecularIntensity: number;
    corneaIor: number;
    tearLineRoughness: number;
    tearLineSpecularIntensity: number;
    tearLineMeniscusStrength: number;
    caruncleHex: string;
    conjunctivaIvoryHex: string;
    conjunctivaRecessHex: string;
}>;
export interface RealisticEyeMaterialOptions {
    /** One projected sRGB iris/sclera tile, using glTF UVs with V = 0 at the top. */
    map?: Texture | null;
    irisParallaxDepth?: number;
    irisUvCenter?: Vector2;
    irisUvRadius?: number;
    /** True for linearized polar UVs (default). Pass false for legacy nonuniform GNM eye UVs. */
    irisUvLinear?: boolean;
    pupilScale?: number;
    limbalDarken?: number;
    /** Multiplicative tint applied strictly to the iris region (default '#ffffff'). */
    irisTint?: ColorRepresentation;
    scleraTint?: ColorRepresentation;
    /** Opposite-side concave refracted iris caustic / translucent SSS strength. */
    irisSssStrength?: number;
    /** Linear RGB iris caustic tint multiplier (default [1.16, 1.01, 0.84]). */
    irisCausticTint?: readonly [number, number, number] | Vector3;
    upperLidShadow?: number;
    lowerLidShadow?: number;
    upperLidClearance?: number;
    lowerLidClearance?: number;
    gazePitch?: number;
    gazeYaw?: number;
    blinkAmount?: number;
    /** Moist sclera roughness. Iris stroma stays matte behind the cornea. */
    eyeRoughness?: number;
    /** Matte iris stroma roughness behind the cornea (default 0.44). */
    irisRoughness?: number;
}
export interface RealisticLidState {
    blink?: number;
    wide?: number;
    squint?: number;
    /** Radians, positive up, like TutorFaceDriver.leftEyePitchRad. */
    gazePitch?: number;
    /** Radians, positive character-left, like TutorFaceDriver.leftEyeYawRad. */
    gazeYaw?: number;
}
interface EyeLightingContext {
    readonly point: Node<'vec2'>;
    readonly irisMask: Node<'float'>;
    readonly stromaRing: Node<'float'>;
    readonly lidShadow: Node<'float'>;
    readonly socketShade: Node<'float'>;
}
/**
 * Dedicated ocular lighting model for `Eye_Interior`:
 * - Concave refracted iris caustic / opposite-side translucent SSS glow across stroma
 * - Matte iris stroma (`F0 ~ 0.008`, `roughness ~ 0.44`) separated from moist sclera
 * - Proper orbital-space eyelid cast shadow on direct & indirect lighting
 */
export declare class RealisticEyeLightingModel extends StudioLightingModel {
    private readonly ctx;
    private readonly radial;
    private readonly concaveNormal;
    private readonly stromaColor;
    private readonly specScale;
    constructor(eye: RealisticEyeMaterial, ctx: EyeLightingContext);
    direct(input: LightingModelDirectInput, builder: NodeBuilder): void;
    indirect(builder: NodeBuilder): void;
}
/** One instance per eye, so a wink or gaze can shadow either lash line independently. */
export declare class RealisticEyeMaterial extends StudioStandardNodeMaterial {
    readonly uIrisParallaxDepth: UniformNode<"float", number>;
    readonly uIrisUvCenter: UniformNode<"vec2", Vector2>;
    readonly uIrisUvRadius: UniformNode<"float", number>;
    readonly uPupilScale: UniformNode<"float", number>;
    readonly uLimbalDarken: UniformNode<"float", number>;
    readonly uIrisTint: UniformNode<"color", Color>;
    readonly uScleraTint: UniformNode<"color", Color>;
    readonly uIrisSssStrength: UniformNode<"float", number>;
    readonly uIrisCausticTint: UniformNode<"vec3", Vector3>;
    readonly uUpperLidShadow: UniformNode<"float", number>;
    readonly uLowerLidShadow: UniformNode<"float", number>;
    readonly uUpperLidClearance: UniformNode<"float", number>;
    readonly uLowerLidClearance: UniformNode<"float", number>;
    readonly uGazePitch: UniformNode<"float", number>;
    readonly uGazeYaw: UniformNode<"float", number>;
    readonly uBlinkAmount: UniformNode<"float", number>;
    readonly uEyeRoughness: UniformNode<"float", number>;
    irisUvLinear: boolean;
    irisRoughness: number;
    private lightingCtx;
    constructor(options?: RealisticEyeMaterialOptions);
    /** Update iris, sclera, limbal, caustic and lid-shadow uniforms live on the GPU without shader recompile. */
    applyEyePalette(palette: Partial<PortraitEyePalette>): void;
    setPupilScale(scale: number): void;
    /** Clearances describe the pre-blink aperture. Supports both pitch and yaw for orbital-space lid occlusion. */
    setLidState({ blink, wide, squint, gazePitch, gazeYaw }: RealisticLidState): void;
    copy(source: Material): this;
    private setupEyeNodes;
    setupLightingModel(): RealisticEyeLightingModel;
}
export declare function createRealisticEyeInteriorMaterial(options?: RealisticEyeMaterialOptions): RealisticEyeMaterial;
export interface RealisticWetEyeMaterialOptions {
    color?: ColorRepresentation;
    /** Face-on alpha attenuation (defaults to 0 for premultiplied-alpha additive specular). */
    opacity?: number;
    roughness?: number;
    ior?: number;
    specularIntensity?: number;
}
export interface RealisticCorneaMaterialOptions extends RealisticWetEyeMaterialOptions {
    irisUvCenter?: Vector2;
    irisUvRadius?: number;
    upperLidShadow?: number;
    upperLidClearance?: number;
    gazePitch?: number;
    gazeYaw?: number;
    blinkAmount?: number;
}
export type RealisticCorneaMaterial = MeshPhysicalNodeMaterial & {
    readonly uIrisUvCenter: UniformNode<'vec2', Vector2>;
    readonly uIrisUvRadius: UniformNode<'float', number>;
    readonly uUpperLidShadow: UniformNode<'float', number>;
    readonly uUpperLidClearance: UniformNode<'float', number>;
    readonly uGazePitch: UniformNode<'float', number>;
    readonly uGazeYaw: UniformNode<'float', number>;
    readonly uBlinkAmount: UniformNode<'float', number>;
    readonly uSpecularIntensity: UniformNode<'float', number>;
    setLidState(state: RealisticLidState): void;
};
/**
 * Additive single-lobe corneal specular dome (`color = 0`, pure Fresnel reflection).
 * Avoids RenderOutputNode's premultipliedAlpha zero-alpha wipeout so studio lights and
 * PMREM softboxes produce crisp, wet catchlights without darkening the underlying iris,
 * while upper-lid overhang naturally masks reflections at the very top of the eye.
 */
export declare function createRealisticCorneaMaterial(options?: RealisticCorneaMaterialOptions): RealisticCorneaMaterial;
export interface RealisticTearLineMaterialOptions extends RealisticWetEyeMaterialOptions {
    meniscusStrength?: number;
}
export type RealisticTearLineMaterial = MeshPhysicalNodeMaterial & {
    readonly uMeniscusStrength: UniformNode<'float', number>;
};
/**
 * Premultiplied-alpha single-lobe lower-lid capillary meniscus.
 * Concave perturbation `-(2v - 1)` tilts lower-lid side (`v < 0.5`) up `+Y` and
 * globe side (`v > 0.5`) down `-Y` to reinforce the baked meniscus cleanly.
 */
export declare function createRealisticTearLineMaterial(options?: RealisticTearLineMaterialOptions): RealisticTearLineMaterial;
export interface RealisticCaruncleMaterialOptions {
    color?: ColorRepresentation;
    roughness?: number;
    clearcoat?: number;
    clearcoatRoughness?: number;
    ior?: number;
    blinkAmount?: number;
}
export type RealisticCaruncleMaterial = MeshPhysicalNodeMaterial & {
    readonly uBlinkAmount: UniformNode<'float', number>;
    readonly uBlinkAmountRight: UniformNode<'float', number>;
    readonly uCaruncleColor: UniformNode<'color', Color>;
    setLidState(left: RealisticLidState, right?: RealisticLidState): void;
};
/** Moist pinkish fleshy medial canthus caruncle with subtle wet specular and blink darkening. */
export declare function createRealisticCaruncleMaterial(options?: RealisticCaruncleMaterialOptions): RealisticCaruncleMaterial;
export interface RealisticConjunctivaMaterialOptions {
    /** Warm ivory sclera-adjacent base color. */
    ivoryColor?: ColorRepresentation;
    /** Soft pinkish orbital recess tint. */
    recessColor?: ColorRepresentation;
    roughness?: number;
    upperLidShadow?: number;
    lowerLidShadow?: number;
    upperLidClearance?: number;
    lowerLidClearance?: number;
    blinkAmount?: number;
}
export type RealisticConjunctivaMaterial = MeshStandardNodeMaterial & {
    readonly uBlinkAmount: UniformNode<'float', number>;
    readonly uUpperLidClearance: UniformNode<'float', number>;
    readonly uLowerLidClearance: UniformNode<'float', number>;
    readonly uBlinkAmountRight: UniformNode<'float', number>;
    readonly uUpperLidClearanceRight: UniformNode<'float', number>;
    readonly uLowerLidClearanceRight: UniformNode<'float', number>;
    readonly uUpperLidShadow: UniformNode<'float', number>;
    readonly uLowerLidShadow: UniformNode<'float', number>;
    readonly uIvoryColor: UniformNode<'color', Color>;
    readonly uRecessColor: UniformNode<'color', Color>;
    readonly uConjunctivaRoughness: UniformNode<'float', number>;
    setLidState(left: RealisticLidState, right?: RealisticLidState): void;
};
/**
 * Warm-ivory-to-soft-pink orbital socket lining (`Eye_Conjunctiva`) with continuous
 * peripheral sclera brightness at the eyeball edge, subtle warm-pink canthal depth,
 * and single-applied live orbital lid occlusion (no double-darkening or cast-shadow cliff).
 */
export declare function createRealisticConjunctivaMaterial(options?: RealisticConjunctivaMaterialOptions): RealisticConjunctivaMaterial;
export {};
