import { Vector3, type BufferGeometry, type Node, type NodeBuilder, type PhysicalLightingModel, type Texture, type UniformNode } from 'three/webgpu';
import { type HairAlphaResolution } from '@foundry-3d/webgpu-kit';
import { AvatarMaterial, type AvatarMaterialOptions } from './avatarMaterialTsl.ts';
export type AvatarHairAlphaMode = 'opaque' | 'mask' | 'alphaHash' | 'blend';
export interface AvatarHairAlphaModeOptions {
    /** Alpha cutoff threshold for 'mask' mode (clamped to [0, 1], default: preserved cutoff or 0.38). */
    alphaCutoff?: number;
    /** Enable MSAA alpha-to-coverage on depth-writing card modes. */
    alphaToCoverage?: boolean;
    /** Render double-sided cards (default: true for non-opaque modes, false for opaque). */
    doubleSide?: boolean;
    /** Start of the 0.04-wide edge ramp for hash or MSAA coverage. */
    hashAlphaFloor?: number;
}
export interface AvatarHairAlphaResolution extends Omit<HairAlphaResolution, 'alphaMode'> {
    readonly alphaMode: AvatarHairAlphaMode;
    readonly alphaToCoverage?: boolean;
}
export interface AvatarHairMaterialOptions extends Omit<AvatarMaterialOptions, 'faceCenter' | 'faceRadii' | 'faceNormalBlend' | 'liveRegions' | 'slots'> {
    /** Bind-space ellipsoid in meters. A vec3 proxyNormal attribute takes priority. */
    hairCenter?: Vector3;
    hairRadii?: Vector3;
    normalTransfer?: number;
    /** Signed UV flow encoded as linear RG in [0, 1]. +V runs from root to tip. */
    flowMap?: Texture | null;
    /** Linear R relief, optionally G ambient visibility and B strand ID. */
    depthMap?: Texture | null;
    /** RGB/RGBA depth maps default to rgb (R=relief, G=ambient visibility, B=strandId). Single-channel and legacy 16:1 maps default to r. */
    depthMapChannels?: 'r' | 'rgb';
    strandIdVariation?: number;
    /** Ignore atlas tangents when their direction has no relation to the groom. */
    tangentMode?: 'auto' | 'cranial';
    /** Use bind-space height when the hair has arbitrary atlas UVs. */
    rootMode?: 'uv' | 'height';
    anisotropy?: number;
    primaryShift?: number;
    specSharpness?: number;
    secondaryShift?: number;
    secondaryStrength?: number;
    rimTransmission?: number;
    rootAO?: number;
    fiberDetail?: number;
    alphaMode?: AvatarHairAlphaMode;
    alphaCutoff?: number;
    /** Start of the 0.04-wide edge ramp for hash or MSAA coverage. Zero preserves the authored alpha. */
    hashAlphaFloor?: number;
    /** Deterministic rejection in the shadow pass of hashed or blended cards. */
    shadowAlphaCutoff?: number;
    alphaToCoverage?: boolean;
    /** Fixed dielectric studio cards with no cel bands. General grooms
     * with editable metalness, cel strength or a mixed mask use the full model. */
    studioCards?: boolean;
    /** Optional vertex weight for a mesh that also contains non-hair surfaces. */
    hairMask?: Node<'float'>;
}
export declare class AvatarHairMaterial extends AvatarMaterial {
    readonly uHairCenter: UniformNode<"vec3", Vector3>;
    readonly uHairRadii: UniformNode<"vec3", Vector3>;
    readonly uNormalTransfer: UniformNode<"float", number>;
    readonly uAnisotropy: UniformNode<"float", number>;
    readonly uPrimaryShift: UniformNode<"float", number>;
    readonly uSpecSharpness: UniformNode<"float", number>;
    readonly uSecondaryShift: UniformNode<"float", number>;
    readonly uSecondaryStrength: UniformNode<"float", number>;
    readonly uRimTransmission: UniformNode<"float", number>;
    readonly uRootAO: UniformNode<"float", number>;
    readonly uFiberDetail: UniformNode<"float", number>;
    readonly uStrandIdVariation: UniformNode<"float", number>;
    readonly uShadowAlphaCutoff: UniformNode<"float", number>;
    alphaMode: AvatarHairAlphaMode;
    readonly flowMap: Texture | null;
    readonly depthMap: Texture | null;
    readonly depthMapChannels: 'r' | 'rgb';
    readonly tangentMode: 'auto' | 'cranial';
    readonly rootMode: 'uv' | 'height';
    readonly studioCards: boolean;
    readonly hairMask: Node<'float'> | null;
    private readonly surface;
    private readonly baseAlphaNode;
    private readonly baseAlbedoNode;
    private hashAlphaFloorValue;
    private maskCutoffValue;
    private blendCoverageMultiplier;
    private alphaInitialized;
    private appliedHashFloor;
    private appliedMaskCutoff;
    private readonly initOptions;
    constructor(options?: AvatarHairMaterialOptions);
    get hashAlphaFloor(): number;
    get maskCutoff(): number;
    /**
     * Optional coverage multiplier applied to `opacityNode` while `alphaMode === 'blend'`
     * (for example root ramp easing on soft portrait scalp layers), preserved across
     * in-place alpha mode transitions.
     */
    setBlendCoverageMultiplier(multiplier: Node<'float'> | null): void;
    private configureAlphaState;
    private setupCoverage;
    protected setupBindNormal(builder: NodeBuilder): void;
    tintAlbedo(base: Node<'vec4'>, rgba: Node<'vec4'>): Node<'vec4'>;
    setupLightingModel(): PhysicalLightingModel;
    /**
     * Switch between `'opaque'`, `'mask'`, `'alphaHash'`, and `'blend'` in place on the
     * same `AvatarHairMaterial` instance (keeping borrowed textures and velocity hooks intact).
     * Returns true when any material state changed and sets `needsUpdate = true`.
     */
    setAlphaMode(mode: AvatarHairAlphaMode, options?: AvatarHairAlphaModeOptions): boolean;
    /**
     * Apply a `@foundry-3d/webgpu-kit` `HairAlphaResolution` (or extended `AvatarHairAlphaResolution`)
     * in place on this material without destroying or reconstructing the material instance.
     * Sculpted solid hair meshes stay opaque; hybrid V-cambered hair cards switch cleanly
     * between `'mask'`, `'alphaHash'`, `'blend'`, and `'opaque'` (plus `alphaToCoverage`).
     * Returns true when any material state changed (and sets `needsUpdate = true`).
     */
    applyHairAlphaResolution(resolution: AvatarHairAlphaResolution): boolean;
    /**
     * Copy live scalar/color uniforms from another `AvatarHairMaterial` without
     * mutating shader graph structure or cloning textures.
     */
    syncParametersFrom(source: AvatarHairMaterial): void;
    /**
     * Create a lean sibling `AvatarHairMaterial` compiled strictly for `resolution`
     * while borrowing the exact same Texture instances (zero `texture.clone()`).
     * Swapping cached siblings on a mesh avoids warm shader/pipeline recompiles
     * across Standard (`mask`) <-> Ultra (`alphaHash`) toggles with zero fragment overhead.
     */
    cloneForAlphaResolution(resolution: AvatarHairAlphaResolution): AvatarHairMaterial;
    /** Static convenience helper delegating to `material.applyHairAlphaResolution(resolution)`. */
    static applyHairAlphaResolution(material: AvatarHairMaterial, resolution: AvatarHairAlphaResolution): boolean;
    /** Retain this groom's optical controls and independent palette on a baked body. */
    forSlot(layer: number, options: AvatarMaterialOptions, source: BufferGeometry): AvatarMaterial;
}
export declare function createAvatarHairMaterial(options?: AvatarHairMaterialOptions): AvatarHairMaterial;
