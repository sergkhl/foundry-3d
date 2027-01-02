import { Vector3, type Mesh, type SkinnedMesh } from 'three/webgpu';
import { type BoneConvexHullSet, type BoneHullOptions } from './convexHullCollider.ts';
export { shouldEnableOpenClothSim } from './declarativeClothConfig.ts';
export interface OpenClothSimOptions {
    enabled?: boolean;
    /** Pass an animated body to fit once, or reuse an existing hull set across garments. */
    body?: SkinnedMesh;
    hullOptions?: BoneHullOptions;
    hulls?: BoneConvexHullSet;
    /** Freedom in [0, 1]. Zero follows the skin exactly. The bind position is borrowed. */
    pinWeightFn?: (index: number, bindPos: Vector3) => number;
    /** Read freedom from this component of the color attribute. */
    pinColorChannel?: 0 | 1 | 2 | 3;
    /** Pin vertices at or above this UV V value. */
    pinUvVThreshold?: number;
    pinnedIndices?: Iterable<number>;
    /** One flag per vertex. A truthy flag pins the vertex. */
    pinMask?: ArrayLike<number | boolean>;
    /** Maximum displacement in meters at full freedom. Scales linearly with freedom. */
    maxDistanceM?: number;
    particleRadiusM?: number;
    /** World accelerations in meters per second squared. */
    gravity?: readonly [number, number, number];
    wind?: readonly [number, number, number];
    /** Air drag at 180 Hz, default 0.025. */
    damping?: number;
    /** Drag relative to the moving skin at 180 Hz, default 0.05. */
    poseDamping?: number;
    friction?: number;
    maxSpeedMps?: number;
    substeps?: number;
    iterations?: number;
    stretchCompliance?: number;
    bendCompliance?: number;
}
export interface OpenClothSimStats {
    enabled: boolean;
    particleCount: number;
    distanceConstraints: number;
    bendingConstraints: number;
    hullCount: number;
    lastStepMs: number;
    /** Unique particles corrected in the last frame. */
    activeCollisions: number;
    /** Maximum final excess over the allowed tether length, in meters. */
    maxTetherResidualM: number;
}
/**
 * Explicit Desktop-Ultra panel simulation. Dynamically import the cloth subpath
 * only on opt-in. Step after animation and before rendering. Call resetToPose
 * after a teleport. The caller retains ownership of the mesh and shared hulls.
 */
export declare class OpenClothSim {
    private state?;
    private enabled;
    constructor(mesh: Mesh, options?: OpenClothSimOptions);
    setEnabled(enabled: boolean): void;
    resetToPose(): void;
    setWind(x: number, y: number, z: number): void;
    step(dt: number): void;
    inspect(): OpenClothSimStats;
    dispose(): void;
}
