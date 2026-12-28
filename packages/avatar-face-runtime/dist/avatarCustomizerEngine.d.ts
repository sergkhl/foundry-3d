import { Group, Object3D, SkinnedMesh, type BufferGeometry, type CompressedArrayTexture, type CompressedTexture, type Skeleton } from 'three/webgpu';
import { AvatarMaterial, type AvatarMaterialOptions, type AvatarTintMode } from './avatarMaterialTsl.js';
import { type AvatarHairMaterialOptions } from './hairMaterialTsl.js';
import { type CageProjector, type TriangleIndices } from './cage.js';
import { type RestPoseTransforms } from './garmentRestPose.js';
import { type DeleteGroup } from './skinGeometry.js';
export * from './cage.js';
export * from './compressedLayers.js';
export type { RestPoseTransforms } from './garmentRestPose.js';
export type { DeleteGroup } from './skinGeometry.js';
declare const roles: readonly ['map', 'normalMap', 'ormMap', 'tintMaskMap'];
export type AvatarTextureLayers<T = CompressedTexture> = Partial<Record<typeof roles[number], T>>;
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
}
export interface AvatarPart extends AvatarPartOptions {
    mesh: SkinnedMesh;
}
export interface AvatarMountOptions extends AvatarPartOptions {
    /** Opt into a hair graph on the mounted slot, using its PBR maps by default. */
    hair?: AvatarHairMaterialOptions;
    /** Override tintMode when adapting a mounted non-hair slot's AvatarMaterial. */
    tintMode?: AvatarTintMode;
}
export interface AvatarBakeOptions {
    /** Original bind-body triangle ID for each triangle of a split or reordered body. */
    sourceTriangleIds?: TriangleIndices;
    /** Enforce the named shipping tier. Omit to use the input layers' common size. */
    tier?: 'desktop' | 'mobile';
    /** Suit palette and surface overrides apply to the merged body. Explicit cel
     * and ellipsoid settings also style plain PBR heads. Custom head graphs are retained. */
    material?: Omit<AvatarMaterialOptions, 'slots' | 'liveRegions' | keyof AvatarTextureLayers>;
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
    textures: AvatarTextureLayers<CompressedArrayTexture>;
    prunedTriangles: number;
    /** Releases only resources owned by the bake. Shared skeleton and input maps stay live. */
    dispose(): void;
}
/**
 * Non-destructive bake. Render the returned group under the same rig root,
 * without the editor parts. Socket props and optional outline passes are separate.
 */
export declare function bakeAvatarToTwoDrawCalls(input: AvatarBakeInput): BakedAvatar;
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
    constructor(sharedSkeleton: Skeleton, root?: Object3D);
    get parts(): ReadonlyMap<string, AvatarPart>;
    get hideRegionMask(): number;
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
