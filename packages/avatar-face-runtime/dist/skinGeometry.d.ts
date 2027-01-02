import { BufferGeometry, SkinnedMesh, type Skeleton } from 'three/webgpu';
import type { TriangleIndices } from './cage.ts';
/** Triangle IDs refer to the unpruned body. JSON form is emitted by avatar_rig_kit. */
export type DeleteGroup = Iterable<number> | {
    triangle_indices: Iterable<number>;
    source_triangles?: number;
    hideRegionMask?: number;
    hide_region_mask?: number;
    hiddenRegions?: Iterable<number>;
    hidden_regions?: Iterable<number>;
};
export declare function validateSkeleton(skeleton: Skeleton): void;
export declare function bindShared(part: SkinnedMesh, skeleton: Skeleton): void;
export declare function splitHead(source: SkinnedMesh, skeleton: Skeleton): SkinnedMesh;
export declare function mergeBody(parts: readonly SkinnedMesh[], skeleton: Skeleton, groups: readonly DeleteGroup[], originalIds?: TriangleIndices): {
    geometry: BufferGeometry<import("three").NormalBufferAttributes, import("three").BufferGeometryEventMap>;
    prunedTriangles: number;
};
