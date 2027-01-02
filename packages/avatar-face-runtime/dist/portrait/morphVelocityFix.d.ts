import { type Material, type NodeBuilder, type SkinnedMesh } from 'three/webgpu';
import { positionLocal } from 'three/tsl';
import { SparsePositions } from './sparsePositions.ts';
/**
 * Pairs with Three.js r188 native morph + skinning velocity to guarantee exact
 * zero local motion on held poses (preventing Metal FP rounding jitter across
 * morph + skin blends while preserving unused-joint filtering and VelocityNode's
 * model/view history for TRAA).
 */
export declare class MorphVelocityTracker {
    /** Snapshot of the last rendered weights. Never aliases the driver's array. */
    readonly mesh: SkinnedMesh;
    readonly previousInfluences: Float32Array;
    private readonly row;
    private hook?;
    private positions?;
    private hasHistory;
    private preparedFrame;
    private capturedFrame;
    private disposed;
    constructor(mesh: SkinnedMesh, material?: Material);
    /** Carry the same history through a material change such as an alpha-mode switch. */
    setMaterial(material: Material): void;
    /** @internal Studio depth overrides can use the same current positions. */
    static setupDepthPosition(builder: NodeBuilder): typeof positionLocal | undefined;
    /** @internal Only for bound, unshared, relative POSITION-only primitives. */
    useFacePositions(source?: SparsePositions): void;
    /** @internal Preserve Three's current and previous bone matrices and bind transforms. */
    setupFacePositions(velocity: boolean): typeof positionLocal | undefined;
    private detach;
    private capture;
    /** Commit after rendering. The velocity pass calls this once per frame. */
    updatePreviousMorphState(): void;
    /**
     * Publish only the completed pose to the next draw. Never replace history
     * with a new expression before it was rendered. The first draw seeds both
     * sides identically, even if the driver changed weights since binding.
     */
    prepareFrame(frameId?: number): void;
    /** @internal Compare against the row used by this draw, including repeated draws in one frame. */
    weightsHeld(): boolean;
    /** @internal Register per-frame morph history hooks inside the velocity graph. */
    setupMorphHooks(): void;
    dispose(): void;
}
/** Install before first render. One material can serve several independent meshes. */
export declare function applyMorphAwareVelocityFix(mesh: SkinnedMesh, material: Material): MorphVelocityTracker;
