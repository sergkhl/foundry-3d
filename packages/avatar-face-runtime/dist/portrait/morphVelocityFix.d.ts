import { type Material, type Node, type SkinnedMesh } from 'three/webgpu';
/**
 * r187 Morph.js changes positionLocal only. Skinning.js then applies the
 * previous bones to positionPrevious, which still contains the rest vertex.
 * Seed that input with the previous morph before native skinning, leaving
 * VelocityNode's model/view history and TRAA's unjittered projection intact.
 */
export declare class MorphVelocityTracker {
    /** Snapshot of the last rendered weights. Never aliases the driver's array. */
    readonly mesh: SkinnedMesh;
    readonly previousInfluences: Float32Array;
    private readonly row;
    private hook?;
    private texture?;
    private previousBase;
    private baseCorrection?;
    private hasHistory;
    private preparedFrame;
    private capturedFrame;
    private disposed;
    constructor(mesh: SkinnedMesh, material?: Material);
    /** Carry the same history through a material change such as an alpha-mode switch. */
    setMaterial(material: Material): void;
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
    /** @internal Called inside the material's vertex stack only for a velocity MRT. */
    setupPreviousPosition(held: Node<'bool'>): void;
    dispose(): void;
}
/** Install before first render. One material can serve several independent meshes. */
export declare function applyMorphAwareVelocityFix(mesh: SkinnedMesh, material: Material): MorphVelocityTracker;
