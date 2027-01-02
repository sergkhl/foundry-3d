import { Matrix4, Sphere, Vector3, type Bone, type SkinnedMesh } from 'three/webgpu';
export interface BoneHullOptions {
    /** Minimum dominant skin weight. Defaults to 0.35. */
    weightThreshold?: number;
    /** Exact skeleton names. Omit to include every bone with a volume. */
    boneNames?: Iterable<string>;
    /** Surface clearance in world meters, independent of the bone scale. Defaults to 0.006. */
    skinMarginM?: number;
}
export interface BoneHullPlane {
    /** The interior satisfies normal.dot(boneLocalPoint) <= distance, before clearance. */
    readonly normal: Vector3;
    readonly distance: number;
}
export interface BoneConvexHull {
    readonly bone: Bone;
    readonly boneIndex: number;
    readonly planes: readonly BoneHullPlane[];
    /** Encloses the entire uninflated polyhedron in bone space. */
    readonly boundingSphere: Sphere;
    readonly matrixWorld: Matrix4;
    readonly matrixWorldInverse: Matrix4;
}
export interface BoneConvexHullSet {
    readonly hulls: readonly BoneConvexHull[];
    readonly skinMarginM: number;
    /** Refresh once after animation, before querying particles. */
    updateWorldTransforms(): void;
    /** Correct worldPos in place. An optional tether restricts the reachable faces. */
    resolvePointCollision(worldPos: Vector3, radiusM: number, outPush?: Vector3, tether?: Sphere): boolean;
}
/** Fit supports in inverse-bind bone space, even when called on an animated rig. */
export declare function buildBoneConvexHulls(mesh: SkinnedMesh, options?: BoneHullOptions): BoneConvexHullSet;
