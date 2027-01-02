import { BufferGeometry, Matrix4, SkinnedMesh, Vector3, type Object3D, type Skeleton } from 'three/webgpu';
import { type AnyAvatarTraitId, type ModularTraitRecipeInput } from './avatarRecipe.ts';
import type { AvatarMaterial } from './avatarMaterialTsl.ts';
/** ASCII 'F','3','D','T' as little-endian uint32. */
export declare const TRAIT_BASIS_MAGIC = 1413755718;
export declare const TRAIT_BASIS_VERSION = 1;
export declare const CANONICAL_F3DT_ASSET_ID_RE: RegExp;
export declare const CANONICAL_F3DT_SOCKETS: readonly ["Socket_Head", "Socket_HeadTop", "Socket_Forehead", "Socket_EyeBridge", "Socket_Chest", "Socket_Back", "Socket_Waist"];
export type CanonicalF3dtSocketName = (typeof CANONICAL_F3DT_SOCKETS)[number];
/** Safe default Euclidean displacement norm caps preventing stacked multi-trait "monster" distortions. */
export declare const DEFAULT_MAX_BODY_DISPLACEMENT_M = 0.085;
export declare const DEFAULT_MAX_FACE_DISPLACEMENT_M = 0.032;
export declare const DEFAULT_MAX_JOINT_DELTA_M = 0.025;
export type TraitBasisKind = 'legacy-14' | 'modular-19';
export type TraitBasisTier = 'desktop' | 'mobile';
export type TraitBasisQuantization = 'int16_scale' | 'float32';
export type TraitScope = 'body' | 'face';
export interface TraitBasisMeshHeaderEntry {
    scale: number;
    count: number;
    indicesByteOffset: number;
    deltasByteOffset: number;
}
export interface TraitBasisTraitHeader {
    name: AnyAvatarTraitId;
    scope: TraitScope;
    meshes: Record<string, TraitBasisMeshHeaderEntry>;
    jointDeltas?: Record<string, [number, number, number]>;
    socketDeltas?: Record<string, [number, number, number]>;
}
export interface TraitBasisHeader {
    version: 1;
    assetId: string;
    basisKind?: TraitBasisKind;
    tier: TraitBasisTier;
    quantization: TraitBasisQuantization;
    meshes: Record<string, {
        vertexCount: number;
    }>;
    traits: TraitBasisTraitHeader[];
}
export interface TraitMeshDelta {
    readonly count: number;
    readonly scale: number;
    readonly indices: Uint32Array;
    readonly deltas: Float32Array;
}
export interface AvatarTraitEntry {
    readonly name: AnyAvatarTraitId;
    readonly scope: TraitScope;
    readonly meshes: Readonly<Record<string, TraitMeshDelta>>;
    readonly jointDeltas: Readonly<Record<string, readonly [number, number, number]>>;
    readonly socketDeltas: Readonly<Record<string, readonly [number, number, number]>>;
}
export interface AvatarTraitBasis {
    readonly version: 1;
    readonly assetId: string;
    readonly basisKind: TraitBasisKind;
    readonly tier: TraitBasisTier;
    readonly quantization: TraitBasisQuantization;
    readonly meshes: Readonly<Record<string, {
        readonly vertexCount: number;
    }>>;
    readonly traits: readonly AvatarTraitEntry[];
    readonly byName: ReadonlyMap<AnyAvatarTraitId, AvatarTraitEntry>;
}
export type TraitWeightsInput = Readonly<Partial<Record<AnyAvatarTraitId, number>>>;
export type TraitWeightsOrRecipeInput = TraitWeightsInput | ModularTraitRecipeInput;
export type TraitTarget = SkinnedMesh | BufferGeometry;
export type TraitMeshTargets = Readonly<Record<string, TraitTarget>> | readonly SkinnedMesh[];
export interface TraitDisplacementClampOptions {
    /** Max L2 Euclidean vertex displacement in meters for body meshes (default: 0.085). Set Infinity to disable. */
    maxBodyDisplacementM?: number;
    /** Max L2 Euclidean vertex displacement in meters for face/Head meshes (default: 0.032). Set Infinity to disable. */
    maxFaceDisplacementM?: number;
    /** Max L2 Euclidean translation delta in meters for relocated joints/sockets (default: 0.025). Set Infinity to disable. */
    maxJointDeltaM?: number;
    /** Optional soft L2 norm cap on the 6 body trait weights (scales body weights proportionally when exceeded). */
    maxBodyWeightNorm?: number;
    /** Optional soft L2 norm cap on the 8 face trait weights (scales face weights proportionally when exceeded). */
    maxFaceWeightNorm?: number;
}
export interface FaceEllipsoidDelta {
    readonly centerDelta: readonly [number, number, number];
    readonly radiiDelta: readonly [number, number, number];
}
export declare const ZERO_FACE_ELLIPSOID_DELTA: FaceEllipsoidDelta;
export interface TraitApplyResult {
    readonly jointDeltas: Map<string, [number, number, number]>;
    readonly socketDeltas: Map<string, [number, number, number]>;
    /** Merged bone + socket translation deltas ready for AvatarProportionSolver.apply(). */
    readonly jointPositionDeltas: Map<string, [number, number, number]>;
    /** Bind-space Cel ellipsoid shift/radii delta keeping preview and post-Commit shading identical. */
    readonly faceEllipsoidDelta: FaceEllipsoidDelta;
    readonly affectedVertices: number;
    /** Number of vertices clamped by the coupled displacement norm guardrail. */
    readonly clampedVertices: number;
    /** True when this basis defines mesh deltas for muscle or weight body volume traits. */
    readonly handlesBodyVolume: boolean;
}
export interface TraitRelocationCommitPayload {
    readonly jointDeltas: ReadonlyMap<string, readonly [number, number, number]>;
    readonly socketDeltas: ReadonlyMap<string, readonly [number, number, number]>;
    readonly jointPositionDeltas: ReadonlyMap<string, readonly [number, number, number]>;
    readonly faceEllipsoidDelta: FaceEllipsoidDelta;
    readonly handlesBodyVolume: boolean;
}
export interface TraitRelocationOwner {
    commitTraitRelocation(payload: TraitRelocationCommitPayload, skeleton?: Skeleton): Matrix4[] | undefined;
    clearCommittedTraitRelocation(): void;
}
export type SkeletonRelocationPhase = 'neutral' | 'preview' | 'committed';
export interface SkeletonRelocationSnapshot {
    readonly phase: SkeletonRelocationPhase;
    readonly hasOwner: boolean;
    readonly handlesBodyVolume: boolean;
    readonly activeJointDeltas: ReadonlyMap<string, readonly [number, number, number]>;
    readonly activeSocketDeltas: ReadonlyMap<string, readonly [number, number, number]>;
    readonly activeFaceEllipsoidDelta: FaceEllipsoidDelta;
}
export interface RecomputeBoneInversesOptions {
    /** Source rest bind inverses (never mutated in place). */
    baseInverses: readonly Matrix4[];
    /** Optional reusable output buffer of length baseInverses.length. */
    targetInverses?: Matrix4[];
    /** Local translation deltas by bone name in the world-aligned wire T-pose frame. */
    jointDeltas?: ReadonlyMap<string, readonly [number, number, number]>;
    /** Optional per-bone skin-fit matrix premultiplied onto the inverse bind. */
    getSkinFit?: (bone: Object3D, index: number) => Matrix4 | undefined;
    /** Optional resolver returning the canonical bone name for an ancestor node (default: skeleton bones only). */
    getNodeName?: (node: Object3D) => string | undefined;
    /** Ancestor stop node or bone name (default: 'hips'). */
    stopAt?: Object3D | string;
}
export interface AvatarTraitApplierOptions {
    /** Optional coupled displacement / weight norm clamp overrides. */
    clamp?: TraitDisplacementClampOptions;
}
export interface CommitBakeTraitsOptions {
    /** Clone position/normal streams onto owned geometry before baking (default: true). */
    cloneGeometries?: boolean;
    /** Relocate neutral bone/socket positions and replace skeleton.boneInverses without mutating shared arrays (default: true). */
    relocateBones?: boolean;
    /** Optional scene/rig root used to locate Socket_* nodes outside skeleton.bones. */
    root?: Object3D;
    /** Optional single-owner relocation controller (e.g. AvatarProportionSolver). Auto-detected if registered on the rig. */
    relocationOwner?: TraitRelocationOwner;
    /** Optional coupled displacement / weight norm clamp overrides. */
    clamp?: TraitDisplacementClampOptions;
}
export interface TraitCommitBakeResult extends TraitApplyResult {
    readonly postCommitTraitMorphCount: 0;
    readonly bakedGeometries: Map<string, BufferGeometry>;
    readonly boneInverses?: Matrix4[];
}
/**
 * Parse a compact binary F3DT trait basis buffer (legacy 14-trait or modular 19-trait)
 * with strict magic, version, assetId, header, bounds, index-range, and finite-value validation.
 */
export declare function parseTraitBasis(buffer: ArrayBuffer | Uint8Array): AvatarTraitBasis;
/**
 * Serialize an AvatarTraitBasis (legacy-14 or modular-19) into the compact binary F3DT format
 * (roundtrip-compatible with parseTraitBasis and Python offline basis writers).
 */
export declare function serializeTraitBasis(basis: Omit<AvatarTraitBasis, 'byName' | 'basisKind'> & {
    readonly basisKind?: TraitBasisKind;
}): Uint8Array;
/** Return true when the trait basis supplies non-empty mesh deltas for the given trait ID. */
export declare function basisHandlesTrait(basis: AvatarTraitBasis, traitId: AnyAvatarTraitId): boolean;
/** Return true when the trait basis owns vertex-space body volume (legacy muscle/weight or modular build). */
export declare function basisHandlesBodyVolume(basis: AvatarTraitBasis): boolean;
/** Capture an AvatarMaterial's neutral bind-space Cel ellipsoid once without overwriting existing snapshots. */
export declare function captureAvatarFaceEllipsoidRest(material: AvatarMaterial, baseCenter?: Vector3, baseRadii?: Vector3): {
    center: Vector3;
    radii: Vector3;
};
/**
 * Synchronize Head Cel ellipsoid uniforms (uFaceCenter / uFaceRadii) deterministically from
 * neutral rest + active bind-space trait delta ONCE (never compounding across preview/commit/reset).
 */
export declare function syncAvatarFaceEllipsoid(material: AvatarMaterial, delta?: FaceEllipsoidDelta, baseCenter?: Vector3, baseRadii?: Vector3): void;
/**
 * Single-source-of-truth inverse-bind recomputation shared by traitBasis and AvatarProportionSolver.
 * Never mutates `baseInverses` in place.
 */
export declare function computeRelocatedBoneInverses(skeleton: Skeleton, options: RecomputeBoneInversesOptions): Matrix4[];
/**
 * Register a single-owner relocation controller (e.g. AvatarProportionSolver) on a rig anchor (`hips`).
 * Returns the captured neutral rest state and any already-committed trait deltas so construction
 * order between AvatarProportionSolver and commitBakeTraits never causes double-relocation.
 */
export declare function registerTraitRelocationOwner(anchor: Object3D, owner: TraitRelocationOwner, skeleton?: Skeleton, trackedNodes?: Iterable<Object3D>): {
    readonly restPositions: ReadonlyMap<Object3D, Vector3>;
    readonly restBoneInverses?: readonly Matrix4[];
    readonly committedJointPositionDeltas?: ReadonlyMap<string, readonly [number, number, number]>;
    readonly committedFaceEllipsoidDelta: FaceEllipsoidDelta;
    readonly committedHandlesBodyVolume: boolean;
    readonly phase: SkeletonRelocationPhase;
};
/** Unregister a relocation owner when a solver is explicitly torn down. */
export declare function unregisterTraitRelocationOwner(anchor: Object3D, owner: TraitRelocationOwner): void;
/** Synchronize the shared rig relocation state when the owner updates preview or clears committed state. */
export declare function updateRigRelocationState(anchor: Object3D, phase: SkeletonRelocationPhase, deltas?: ReadonlyMap<string, readonly [number, number, number]>, faceEllipsoidDelta?: FaceEllipsoidDelta, handlesBodyVolume?: boolean): void;
/** Inspect the current single-owner relocation state for a skeleton or rig anchor (`hips`). */
export declare function getSkeletonRelocationSnapshot(target: Skeleton | Object3D): SkeletonRelocationSnapshot | undefined;
/**
 * Clear committed trait relocations on a skeleton and restore its original neutral bind positions
 * and inverse-bind array reference (used when leaving committed mode to resume live editing).
 */
export declare function clearSkeletonTraitRelocation(skeleton: Skeleton, root?: Object3D): void;
/**
 * Stateful live-preview trait scrubber for Body and Head meshes.
 * Lazily snapshots neutral position/normal streams without mutating shared source
 * buffers, writes weighted 14-trait deltas in-place into reusable preview buffers,
 * recomputes seam-continuous smooth normals, and returns accumulated joint/socket
 * translation deltas for AvatarProportionSolver synchronization.
 */
export declare class AvatarTraitApplier {
    readonly basis: AvatarTraitBasis;
    private readonly targets;
    private readonly defaultClamp;
    private readonly handlesBodyVolume;
    private disposed;
    constructor(basis: AvatarTraitBasis, targets: TraitMeshTargets, options?: AvatarTraitApplierOptions);
    private ensurePreviewBuffers;
    /**
     * Apply trait weights or an AvatarRecipe (automatically resolved for legacy-14 or
     * modular-19 bases) into the live preview buffers and return relocated joint/socket
     * and face ellipsoid deltas.
     */
    applyPreview(weightsInput: TraitWeightsOrRecipeInput, clampOverride?: TraitDisplacementClampOptions): TraitApplyResult;
    /** Return all preview geometries to their exact neutral bind positions and normals. */
    reset(): void;
    /** Restore original source geometry/attributes and dispose preview-owned clones. */
    dispose(): void;
}
/** One-shot helper applying live preview trait deltas (from weights or an AvatarRecipe) without mutating source buffers. */
export declare function applyTraitsPreview(targets: TraitMeshTargets, basis: AvatarTraitBasis, weights: TraitWeightsOrRecipeInput, options?: AvatarTraitApplierOptions): TraitApplyResult & {
    applier: AvatarTraitApplier;
};
/**
 * Deterministic CPU Commit Bake for legacy-14 or modular-19 static traits:
 * 1. Permanently bakes weighted sparse trait deltas into neutral Body and Head positions
 *    on cloned/owned geometries (leaving 0 trait morph targets; split-Head ARKit-52 stays intact).
 *    Uses the exact same delta accumulation, coupled displacement clamping, and seam-continuous
 *    normal recomputation path as AvatarTraitApplier.applyPreview().
 * 2. Relocates neutral transforms for leftEye, rightEye, jaw, and all affected bones/sockets
 *    (including Socket_Head*, Socket_Chest, Socket_Back, Socket_Waist) from captured rest bind
 *    poses ONCE (delegating to the registered single-owner AvatarProportionSolver when present
 *    so preview -> commit -> apply/reset never double-shifts).
 */
export declare function commitBakeTraits(meshes: TraitMeshTargets, skeleton: Skeleton | null | undefined, basis: AvatarTraitBasis, weightsInput: TraitWeightsOrRecipeInput, options?: CommitBakeTraitsOptions): TraitCommitBakeResult;
