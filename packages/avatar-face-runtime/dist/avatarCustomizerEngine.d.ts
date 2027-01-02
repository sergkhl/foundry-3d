import { Bone, BufferGeometry, Group, Matrix4, Object3D, SkinnedMesh, type CompressedArrayTexture, type CompressedTexture, type Skeleton } from 'three/webgpu';
import { AvatarMaterial, type AvatarMaterialOptions, type AvatarTintMode } from './avatarMaterialTsl.ts';
import { AvatarHairMaterial, type AvatarHairMaterialOptions } from './hairMaterialTsl.ts';
import { type AvatarFaceFeatures, type AvatarHairMode, type AvatarProportions, type AvatarRecipe, type AvatarSkinDetails, type ModularTraitRecipeInput } from './avatarRecipe.ts';
import { type CageProjector, type TriangleIndices } from './cage.ts';
import { type RestPoseTransforms } from './garmentRestPose.ts';
import { PoseCorrectNormalsUpdater } from './portrait/poseCorrectNormals.ts';
import type { ArkitWeightsInput } from './skinShadingNodes.ts';
import { type DeleteGroup } from './skinGeometry.ts';
import { type AvatarTraitBasis, type TraitCommitBakeResult, type TraitDisplacementClampOptions, type TraitRelocationOwner, type TraitWeightsInput } from './traitBasis.ts';
import type { VrmCoreSolver, VrmCoreSource } from './vrmCoreSolver.ts';
export * from './cage.ts';
export * from './compressedLayers.ts';
export type { RestPoseTransforms } from './garmentRestPose.ts';
export type { DeleteGroup } from './skinGeometry.ts';
declare const roles: readonly ['map', 'normalMap', 'ormMap', 'tintMaskMap'];
export type AvatarTextureLayers<T = CompressedTexture> = Partial<Record<typeof roles[number], T>>;
/** Canonical modular wardrobe slots matching AvatarRecipe.wearables (including legacy undersuit). */
export declare const MODULAR_WEARABLE_SLOTS: readonly ["undersuit", "tops", "bottoms", "suit", "outerwear", "boots", "gloves", "backAccessory", "headAccessory", "faceAccessory", "hair"];
export type ModularWearableSlot = (typeof MODULAR_WEARABLE_SLOTS)[number];
export interface AvatarPartOptions {
    /** Original bind-body triangle IDs, before deduplication, LOD or splitting. */
    deleteGroup?: DeleteGroup;
    /** Fast preview only. At commit a supplied delete group takes precedence. */
    hideRegionMask?: number;
    cage?: CageProjector;
    /** Optional per-joint conversion for garments authored in another rest pose. */
    sourceToRest?: RestPoseTransforms;
    /** Override KTX2Loader maps inferred from a single PBR source material. */
    textures?: AvatarTextureLayers;
    /** Keep this wearable separable during Commit Bake (never merged into Body_Wearables; <= 1 active cloth draw). */
    clothPanel?: boolean;
}
export interface AvatarPart extends AvatarPartOptions {
    mesh: SkinnedMesh;
}
export type AvatarHeadMountOptions = Pick<AvatarMaterialOptions, 'tintMode' | 'skinReferenceColor' | 'skinSssStrength' | 'skinLutMap' | 'microPoreMap' | 'microPoreMaskMap' | 'microPoreTiling' | 'microPoreStrength' | 'wrinkleMap' | 'wrinkleWeights' | 'wrinkleStrength' | 'wrinkleChannelOrder' | 'cosmeticDecalMap' | 'cosmeticMarkUvOffset' | 'skinUndertone' | 'skinDetails' | 'age01' | 'faceCenter' | 'faceRadii' | 'faceNormalBlend' | 'tints' | 'tintStrength'>;
export interface AvatarMountOptions extends AvatarPartOptions {
    /** Opt into a hair graph on the mounted slot, using its PBR maps by default. */
    hair?: AvatarHairMaterialOptions;
    /** Override tintMode when adapting a mounted non-hair slot's AvatarMaterial. */
    tintMode?: AvatarTintMode;
    /** Optional lean realistic-face maps and shading controls when mounting the head slot. */
    head?: AvatarHeadMountOptions;
    /** Target base asset ID used to resolve shared hair headFits (e.g. 'protagonist-feminine'). */
    baseAssetId?: string;
    /** Optional hair clearance / headFits metadata (defaults to mesh.userData.clearance). */
    hairClearance?: HairClearanceMetadata | null;
    /** Optional explicit headFit override (scale + offsetM) for shared hairstyles. */
    headFit?: HairHeadFit | null;
    /** Append active weighted hair spring chains onto sharedSkeleton under the head bone (default true). */
    appendSpringChains?: boolean;
    /** Optional VrmCoreSolver override used to register VRMC_springBone hair chains on this mount. */
    vrmSolver?: VrmCoreSolver | null;
    /** Optional glTF/scene source carrying VRMC_springBone metadata for hair spring registration. */
    hairSpringSource?: VrmCoreSource | Object3D | null;
}
export interface AvatarBakeOptions {
    /** Original bind-body triangle ID for each triangle of a split or reordered body. */
    sourceTriangleIds?: TriangleIndices;
    /** Enforce the named shipping tier. Omit to use the input layers' common size. */
    tier?: 'desktop' | 'mobile';
    /** Suit palette and surface overrides apply to the merged body. Explicit cel
     * and ellipsoid settings also style plain PBR heads. Custom head graphs are retained. */
    material?: Omit<AvatarMaterialOptions, 'slots' | 'liveRegions' | keyof AvatarTextureLayers>;
    /** Optional F3DT binary trait basis (legacy-14 or modular-19) baked permanently into neutral Body/Head vertices on Commit. */
    traitBasis?: AvatarTraitBasis;
    /** Explicit trait weights (takes precedence over `recipe`, `proportions`, and `faceFeatures`). */
    traitWeights?: TraitWeightsInput;
    /** Optional full or partial AvatarRecipe automatically mapped to legacy-14 or modular-19 weights for `traitBasis`. */
    recipe?: ModularTraitRecipeInput;
    /** Optional AvatarProportions converted to trait weights when `traitBasis` is supplied without `traitWeights` or `recipe`. */
    proportions?: Partial<AvatarProportions>;
    /** Optional curated AvatarFaceFeatures paired with `proportions` for modular-19 trait bases. */
    faceFeatures?: Partial<AvatarFaceFeatures>;
    /** Relocate neutral bone/socket positions and clone/update skeleton.boneInverses when baking traits (default: true). */
    relocateTraitBones?: boolean;
    /** Optional single-owner relocation controller (e.g. AvatarProportionSolver) synchronized on Commit Bake. */
    relocationOwner?: TraitRelocationOwner;
    /** Optional coupled displacement / weight norm clamp overrides for F3DT trait baking. */
    traitClamp?: TraitDisplacementClampOptions;
    /** Optional scene/rig root used to locate Socket_* nodes outside skeleton.bones during trait relocation. */
    root?: Object3D;
}
export interface AvatarBakeInput extends AvatarBakeOptions {
    body: AvatarPart | SkinnedMesh;
    head: SkinnedMesh;
    wearables?: readonly (AvatarPart | SkinnedMesh)[];
    skeleton?: Skeleton;
    /** Always prune these regions, independently of per-wearable delete groups. */
    hideRegionMask?: number;
}
export interface BakedAvatar {
    group: Group;
    bodyWearables: SkinnedMesh<BufferGeometry, AvatarMaterial>;
    head: SkinnedMesh;
    /** Dedicated draw 3 for alpha-tested / alpha-hash hair cards (preserving hatTuck and goggleTuck morph targets). */
    readonly hairCards?: SkinnedMesh<BufferGeometry, AvatarHairMaterial>;
    /** Dedicated separable draw for <= 1 active cloth panel (e.g. Cloak_Panel), driven by openClothSim (Ultra) or VRMC_springBone (Standard/Mobile). */
    readonly clothPanel?: SkinnedMesh;
    /** Exact committed avatar draw calls: 2 (opaque) / 3 (hair cards or cloth panel) / 4 (hair cards + <= 1 cloth panel). */
    readonly drawCalls: 2 | 3 | 4;
    textures: AvatarTextureLayers<CompressedArrayTexture>;
    prunedTriangles: number;
    /** Summary of deterministic CPU Commit Bake when `traitBasis` was supplied (always 0 trait morphs). */
    traitBake?: TraitCommitBakeResult;
    /** Releases only resources owned by the bake. Shared skeleton and input maps stay live. */
    dispose(): void;
}
/**
 * Detect meshes marked as separable cloth panels (`userData.foundryClothPanel === true`,
 * `userData.clothPanel === true`, or glTF `extras.clothPanel === true`) so Commit Bake
 * keeps them separable (<= 1 active cloth draw) for Desktop-Ultra XPBD or VRMC_springBone.
 */
export declare function isSeparableClothPanelMesh(mesh: Object3D | null | undefined): boolean;
/** Extract a uint32 _REGION_ID bitmask from a `.delete.json` DeleteGroup payload when present. */
export declare function resolveDeleteGroupRegionMask(deleteGroup?: DeleteGroup): number;
export interface HairHeadFit {
    readonly scale: readonly [number, number, number];
    readonly offsetM: readonly [number, number, number];
}
export interface HairClearanceMetadata {
    readonly foreheadOffsetM?: readonly [number, number, number];
    readonly foreheadPitchRad?: number;
    readonly sourceHeadM?: readonly [number, number, number];
    readonly headFits?: Readonly<Record<string, HairHeadFit>>;
    readonly crownRadiusM?: number;
    readonly browZ?: number;
    readonly helmetSafeTuck?: number;
    readonly geometryStyle?: string;
}
export interface ResolvedHairHeadFit {
    readonly scale: readonly [number, number, number];
    readonly offsetM: readonly [number, number, number];
    readonly sourceHeadM?: readonly [number, number, number];
    readonly matchedBaseAssetId?: string;
}
export interface BindSharedHairOptions {
    /** Target base asset ID (e.g. 'protagonist-masculine', 'protagonist-feminine', 'protagonist-human'). */
    readonly baseAssetId?: string;
    /** Explicit clearance metadata (falls back to mesh.userData.clearance). */
    readonly clearance?: HairClearanceMetadata | null;
    /** Explicit headFit override taking precedence over clearance.headFits[baseAssetId]. */
    readonly headFit?: HairHeadFit | null;
    /** Append active weighted hair spring chains onto sharedSkeleton under the head bone (default true). */
    readonly appendSpringChains?: boolean;
}
export interface BoundSharedHairResult {
    readonly geometry: BufferGeometry;
    readonly appliedFit: ResolvedHairHeadFit;
    readonly appendedBones: readonly Bone[];
    readonly activeSpringJointNames: readonly string[];
    /** Remove appended spring bones from the shared skeleton and dispose owned cloned geometry. */
    detach(): void;
}
export interface HairHeadgearTuckInput {
    /** Active head accessory ID ('helmet_explorer' | 'explorer-helmet' | 'goggles_forehead' | 'forehead-goggles' | null). */
    readonly headAccessory?: string | null;
    /** Hair mode when wearing a helmet ('tuck' | 'hide'; default 'tuck'). */
    readonly hairMode?: AvatarHairMode;
    /** Optional target weight override for hatTuck [0, 1] when helmet is active (default 1). */
    readonly hatTuckWeight?: number;
    /** Optional target weight override for goggleTuck [0, 1] when goggles are active (default 1). */
    readonly goggleTuckWeight?: number;
}
export interface HairHeadgearTuckState {
    readonly hatTuck: number;
    readonly goggleTuck: number;
    readonly hideHair: boolean;
}
/**
 * Alias glTF custom hair proxy-normal attributes (`_proxy_normal` lowercased by GLTFLoader
 * or raw `_PROXY_NORMAL`) onto `proxyNormal` sharing the exact BufferAttribute with zero copying.
 * Returns true when a valid vec3 `proxyNormal` attribute is active on the geometry.
 */
export declare function ensureHairProxyNormalAttribute(geometry: BufferGeometry | null | undefined): boolean;
/**
 * Set the `"hatTuck"` (or `"hat_tuck"`) morph target weight across a hair mesh or avatar subtree.
 * Clamps weight to [0, 1] and returns true if at least one morph channel was updated.
 */
export declare function setHairHatTuck(target: Object3D | SkinnedMesh | null | undefined, weight: number): boolean;
/**
 * Set the `"goggleTuck"` (or `"goggle_tuck"`) morph target weight across a hair mesh or avatar subtree.
 * Clamps weight to [0, 1] and returns true if at least one morph channel was updated.
 */
export declare function setHairGoggleTuck(target: Object3D | SkinnedMesh | null | undefined, weight: number): boolean;
/** Resolve target hatTuck, goggleTuck, and hair visibility state from active headgear selection. */
export declare function resolveHairHeadgearTuck(input?: HairHeadgearTuckInput | null): HairHeadgearTuckState;
/** Apply both hatTuck and goggleTuck morph weights cleanly (returning both to 0 when unequipped). */
export declare function applyHairHeadgearTuck(target: Object3D | SkinnedMesh | null | undefined, input?: HairHeadgearTuckInput | null): HairHeadgearTuckState & {
    readonly updatedHatTuck: boolean;
    readonly updatedGoggleTuck: boolean;
};
/**
 * Resolve shared hairstyle headFit (`scale`, `offsetM`, `sourceHeadM`) for a target base
 * asset ID (`protagonist-masculine`, `protagonist-feminine`, `protagonist-human`), defaulting
 * cleanly to identity scale/offset when a base is not explicitly listed.
 */
export declare function resolveHairHeadFit(clearance?: HairClearanceMetadata | null, baseAssetId?: string, explicitFit?: HairHeadFit | null): ResolvedHairHeadFit;
/**
 * Bind a shared hairstyle SkinnedMesh onto a target base's shared skeleton:
 * - Applies `headFits[baseAssetId]` (scale + offsetM) to positions, inverse-transpose normals/proxyNormals,
 *   tangents, and morph targets (`hatTuck`, `goggleTuck`) without mutating source GLB buffers.
 * - Appends only active weighted spring joints under the target `head` bone (<= 96 joints total)
 *   and returns a `detach()` cleanup handle.
 */
export declare function bindSharedHairToSkeleton(mesh: SkinnedMesh, sharedSkeleton: Skeleton, options?: BindSharedHairOptions): BoundSharedHairResult;
/**
 * Compute the rigid socket local offset matrix for 1-GLB forehead accessories
 * directly from active hairstyle clearance metadata (for use with `RigidSocketBatch`).
 * When `baseAssetId` is supplied and `clearance.headFits[baseAssetId]` exists, scales and
 * shifts the offset to match the shared head fit.
 */
export declare function resolveHairClearanceOffset(clearance?: HairClearanceMetadata | null, baseAssetId?: string): Matrix4;
/**
 * Non-destructive canonical commit bake supporting 2-draw opaque cel and 3-draw card hair
 * contracts. Render the returned group under the same rig root without the editor parts.
 * Socket props and optional outline passes are separate.
 */
export declare function bakeAvatar(input: AvatarBakeInput): BakedAvatar;
/**
 * Slot names "body" and "head" identify the two base meshes. Other slots are
 * modular wearables in insertion order. No skeleton, texture or bone is cloned.
 */
export declare class AvatarLiveRig {
    readonly sharedSkeleton: Skeleton;
    readonly root: Object3D;
    private readonly mounted;
    private wearableMask;
    private manualMask;
    private combinedMask;
    private committed?;
    private committedTraitRelocation;
    private headPoseNormals?;
    private headPoseNormalsMesh?;
    private headAge01;
    private targetHairTuck;
    private currentHatTuck;
    private currentGoggleTuck;
    private _baseAssetId?;
    private _vrmSolver?;
    constructor(sharedSkeleton: Skeleton, root?: Object3D, options?: {
        baseAssetId?: string;
        vrmSolver?: VrmCoreSolver | null;
    });
    get baseAssetId(): string | undefined;
    setBaseAssetId(assetId: string | undefined): void;
    get vrmSolver(): VrmCoreSolver | null;
    /** Attach or swap the VrmCoreSolver used for mounted hair spring chains (cleanly re-registering active hair). */
    setVrmSolver(solver: VrmCoreSolver | null | undefined): void;
    private registerMountedHairSprings;
    get parts(): ReadonlyMap<string, AvatarPart>;
    get hideRegionMask(): number;
    get activeClothPanel(): SkinnedMesh | undefined;
    get hairTuckState(): HairHeadgearTuckState;
    private activeHeadMesh;
    private disposeHeadPoseNormals;
    private ensureHeadPoseNormals;
    /** Lazily attach and return the PoseCorrectNormalsUpdater for the active Explorer Head mesh. */
    getHeadPoseNormalsUpdater(): PoseCorrectNormalsUpdater | undefined;
    /**
     * Update Explorer Head expression normals (<= 0.5 ms when weights change, 0 ms no-op idle)
     * and sync AvatarMaterial uWrinkleWeights when expression channels change.
     */
    updateHeadExpressionNormals(epsilon?: number): boolean;
    /**
     * Write ARKit-52 expression weights onto the active Explorer Head mesh, sync AvatarMaterial
     * uWrinkleWeights (combining ARKit channels with age01), and refresh pose-correct normals.
     */
    setArkitWeights(weights: ArkitWeightsInput, options?: {
        age01?: number;
        epsilon?: number;
        merge?: boolean;
        updateNormals?: boolean;
    }): boolean;
    /** Apply skinDetails (undertone, freckles, lip/eye/blush, facialMark) and age01 onto Explorer Head. */
    applySkinDetails(details?: Partial<AvatarSkinDetails>, age01?: number): boolean;
    private applyHairTuckWeightsToMeshes;
    /**
     * Drive both hatTuck (helmet_explorer + hairMode 'tuck') and goggleTuck (goggles_forehead),
     * cleanly returning to 0 when headgear is unequipped (0 permanent dent).
     */
    setHairTuck(input?: HairHeadgearTuckInput | null, options?: {
        smooth?: boolean;
    }): HairHeadgearTuckState;
    /** Smoothly ease current hatTuck/goggleTuck weights toward their target headgear state. */
    stepHairTuck(dt: number, responseHz?: number): boolean;
    /**
     * Apply live AvatarRecipe appearance settings (shaderMode/celStrength, palette, skinDetails,
     * age01 wrinkles, and headgear hatTuck/goggleTuck) onto mounted and committed meshes in place.
     */
    applyRecipe(recipe: Partial<Pick<AvatarRecipe, 'shaderMode' | 'celStrength' | 'palette' | 'skinDetails' | 'proportions' | 'wearables'>>): void;
    mount(slot: string, mesh: SkinnedMesh, options?: AvatarMountOptions): void;
    unmount(slot: string): SkinnedMesh | undefined;
    /** Release editor-owned streams and materials. The caller retains ownership of rig and source assets. */
    dispose(): void;
    /** Rigid prop transforms are socket-local. Never add the attachment to the skin palette. */
    mountSocket(socketName: string, prop: Object3D): void;
    setHideRegionMask(mask: number): void;
    setRegionHidden(region: number, hidden: boolean): void;
    private refreshWearableMask;
    private applyMask;
    /** Update already-bound positions before skinning. Body topology stays unpruned during editing. */
    reproject(bodyPositions: Float32Array): void;
    /** Swap only after a complete bake, preserving the editor if any validation fails. */
    commit(options?: AvatarBakeOptions): BakedAvatar;
    resumeEditing(): void;
}
