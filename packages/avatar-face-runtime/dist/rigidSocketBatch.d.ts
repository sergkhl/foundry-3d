import { BatchedMesh, BufferAttribute, BufferGeometry, Matrix4, type Material, type Object3D } from 'three/webgpu';
export interface RigidSocketBatchOptions {
    /** Shared material used for the single BatchedMesh draw call. */
    material?: Material;
    /** Maximum simultaneous rigid-socket instances (default: 32). */
    maxInstances?: number;
    /** Maximum combined vertex capacity across unique geometries in the batch (default: 32768). */
    maxVertices?: number;
    /** Maximum combined index capacity across unique geometries in the batch (default: 98304). */
    maxIndices?: number;
    /** Preserve and normalize 4-component vertex tangents across batched geometries (default: true). */
    includeTangents?: boolean;
    /** Optional name assigned to the BatchedMesh (default: 'RigidSocketBatch'). */
    name?: string;
    /** Per-object frustum culling on BatchedMesh (default: false for dynamic socket transforms). */
    perObjectFrustumCulled?: boolean;
}
/**
 * Single-draw-call rigid-socket accessory and crowd prop batcher backed by Three.js r188
 * BatchedMesh (preserving vertex tangents via PR #35653).
 */
export declare class RigidSocketBatch {
    readonly mesh: BatchedMesh;
    readonly includeTangents: boolean;
    private readonly ownsMaterial;
    private readonly entries;
    private readonly geometries;
    private readonly invBatchWorld;
    private readonly tempMatrix;
    private nextId;
    private _visibleCount;
    private disposed;
    constructor(options?: RigidSocketBatchOptions);
    /** Number of GPU draw calls emitted by this batch (1 whenever at least one attachment is visible, else 0). */
    get drawCallCount(): number;
    get attachmentCount(): number;
    get visibleCount(): number;
    get hasTangents(): boolean;
    get isDisposed(): boolean;
    /**
     * Add a rigid socket attachment to the batch and return its stable attachment ID.
     * Identical BufferGeometry references are automatically deduplicated inside BatchedMesh.
     */
    addAttachment(socketNode: Object3D, geometry: BufferGeometry, localOffsetMatrix?: Matrix4): number;
    removeAttachment(id: number): boolean;
    setVisible(id: number, visible: boolean): void;
    getVisible(id: number): boolean;
    setLocalOffset(id: number, localOffsetMatrix?: Matrix4): void;
    getInstanceMatrix(id: number, target?: Matrix4): Matrix4;
    /**
     * Sync every active attachment's instance matrix from its live Socket_* world matrix
     * multiplied by its optional local offset/clearance transform in BatchedMesh local space.
     * Zero per-frame heap allocations.
     */
    updateMatrices(updateWorldMatrices?: boolean): void;
    private syncSingleMatrix;
    dispose(): void;
}
export declare function createRigidSocketBatch(options?: RigidSocketBatchOptions): RigidSocketBatch;
/** Expose underlying BatchedMesh geometry attribute for diagnostics/tests. */
export declare function getRigidSocketBatchTangentAttribute(batch: RigidSocketBatch): BufferAttribute | undefined;
