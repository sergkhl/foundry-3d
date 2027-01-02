import { DataTexture, type SkinnedMesh } from 'three/webgpu';
import { SparsePositions } from './sparsePositions.ts';
/**
 * CPU-only bind-space surface frames for POSITION-only morphs. The position
 * attribute stays at rest for Three's GPU morph and skinning stages. Call
 * after writing influences, before rendering. No per-frame scratch objects.
 */
export declare class PoseCorrectNormalsUpdater {
    readonly vertexCount: number;
    /** Distinct vertices with a nonzero delta in at least one currently active target. */
    activeMorphVertices: number;
    lastUpdateMs: number;
    updateCount: number;
    private readonly normal;
    private readonly tangent?;
    /** @internal Reuse the immutable sparse targets when rendering the same mesh. */
    readonly positions: SparsePositions;
    private readonly restNormals;
    private readonly restTangents?;
    readonly mesh: SkinnedMesh;
    private readonly frames;
    private readonly membership;
    private readonly weights;
    private readonly posed;
    private readonly active;
    private readonly masks;
    private readonly dirty;
    private dirtyCount;
    private disposed;
    constructor(mesh: SkinnedMesh);
    updateIfChanged(epsilon?: number): boolean;
    update(weights?: ArrayLike<number> | undefined, epsilon?: number): boolean;
    private rebuildFrames;
    private flagUpload;
    private restore;
    private rotate;
    /** Restore authored data if the geometry outlives this updater. */
    dispose(): void;
}
export declare function createPoseCorrectNormalsUpdater(mesh: SkinnedMesh): PoseCorrectNormalsUpdater;
export interface ArkitWrinkleWeights {
    nasolabial: number;
    glabella: number;
    forehead: number;
    crowsFeet: number;
    jawOpen: number;
}
type Dictionary = Readonly<Record<string, number>> | undefined;
/** Use caller-owned buffers for allocation-free sampling. The optional
 * asymmetry is the signed half-difference in RGBA mask order. */
export declare function computeArkitWrinkleWeights(influences: ArrayLike<number> | undefined, dictionary: Dictionary, out?: ArkitWrinkleWeights, asymmetry?: Float32Array): ArkitWrinkleWeights;
/** Independent linear crease masks on the portrait head UV chart, with glTF's top-left origin. */
export declare function createDefaultArkitWrinkleTexture(): DataTexture;
export {};
