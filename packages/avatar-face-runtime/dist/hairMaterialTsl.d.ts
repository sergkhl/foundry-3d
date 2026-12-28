import { Vector3, type BufferGeometry, type Node, type NodeBuilder, type PhysicalLightingModel, type Texture, type UniformNode } from 'three/webgpu';
import { type HairAlphaResolution } from '@foundry-3d/webgpu-kit';
import { AvatarMaterial, type AvatarMaterialOptions } from './avatarMaterialTsl.js';
export type AvatarHairAlphaMode = 'opaque' | 'mask' | 'alphaHash' | 'blend';
export interface AvatarHairMaterialOptions extends Omit<AvatarMaterialOptions, 'faceCenter' | 'faceRadii' | 'faceNormalBlend' | 'liveRegions' | 'slots'> {
    /** Bind-space ellipsoid in meters. A vec3 proxyNormal attribute takes priority. */
    hairCenter?: Vector3;
    hairRadii?: Vector3;
    normalTransfer?: number;
    /** Signed UV flow encoded as linear RG in [0, 1]. +V runs from root to tip. */
    flowMap?: Texture | null;
    /** Linear R relief, optionally G ambient visibility and B strand ID. */
    depthMap?: Texture | null;
    /** The 4:1 hair_blonde_depth atlas uses rgb. Other maps default to legacy r. */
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
    /** Start of the 0.04-wide coverage ramp on hashed cards. Zero preserves the authored alpha. */
    hashAlphaFloor?: number;
    /** Deterministic rejection in the shadow pass of hashed or blended cards. */
    shadowAlphaCutoff?: number;
    alphaToCoverage?: boolean;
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
    readonly hairMask: Node<'float'> | null;
    private readonly surface;
    constructor(options?: AvatarHairMaterialOptions);
    private setupCoverage;
    protected setupBindNormal(builder: NodeBuilder): void;
    tintAlbedo(base: Node<'vec4'>, rgba: Node<'vec4'>): Node<'vec4'>;
    setupLightingModel(): PhysicalLightingModel;
    /**
     * Apply a `@foundry-3d/webgpu-kit` `HairAlphaResolution` to this material.
     * Sculpted solid hair meshes stay opaque; hybrid V-cambered hair cards toggle cleanly
     * between Standard/Mobile B1 `mask` (`alphaHash: false`, `alphaTest: cutoff`) and
     * opt-in Desktop Ultra B2 / 16spp film `alphaHash` (`alphaHash: true`, `alphaTest: 0`).
     * Returns true when any material state changed (and sets `needsUpdate = true`).
     */
    applyHairAlphaResolution(resolution: HairAlphaResolution): boolean;
    /** Static convenience helper delegating to `material.applyHairAlphaResolution(resolution)`. */
    static applyHairAlphaResolution(material: AvatarHairMaterial, resolution: HairAlphaResolution): boolean;
    /** Retain this groom's optical controls and independent palette on a baked body. */
    forSlot(layer: number, options: AvatarMaterialOptions, source: BufferGeometry): AvatarMaterial;
}
export declare function createAvatarHairMaterial(options?: AvatarHairMaterialOptions): AvatarHairMaterial;
