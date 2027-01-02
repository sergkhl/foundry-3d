import type { Document } from '@gltf-transform/core';
export interface AnimPruneOptions {
    /** Maximum angular delta (radians) across keyframes and vs rest rotation to prune. Default: 1e-4. */
    angleToleranceRad?: number;
    /** Maximum component deviation from rest scale ([1,1,1]) to prune. Default: 1e-4. */
    scaleTolerance?: number;
    /** Maximum Euclidean deviation from rest translation to prune. Default: 1e-4. */
    translationTolerance?: number;
    /** Prune constant rotation tracks matching rest/identity. Default: true. */
    pruneRotations?: boolean;
    /** Prune constant scale tracks matching rest ([1,1,1]). Default: true. */
    pruneScales?: boolean;
    /** Prune constant translation tracks matching node rest translation (non-pinned bones). Default: true. */
    pruneTranslations?: boolean;
    /** Additional bone names that must never be pruned (root and hips are always pinned). */
    pinnedBoneNames?: string[];
}
export interface PerAnimationPruneStats {
    name: string;
    pruned: number;
    retained: number;
}
export interface AnimPruneReport {
    totalChannelsBefore: number;
    prunedChannels: number;
    retainedChannels: number;
    prunedByPath: {
        rotation: number;
        scale: number;
        translation: number;
    };
    disposedSamplers: number;
    disposedAccessors: number;
    /** Sum of uncompressed accessor byte lengths disposed by pruning. */
    rawBytesSaved: number;
    perAnimation: PerAnimationPruneStats[];
}
/**
 * Prunes constant/static animation channels from a @gltf-transform Document in place,
 * disposing orphaned samplers and unreferenced accessors while ALWAYS keeping
 * `root`, `hips`, and any caller-pinned bones intact.
 */
export declare function pruneStaticAnimationChannels(doc: Document, options?: AnimPruneOptions): AnimPruneReport;
