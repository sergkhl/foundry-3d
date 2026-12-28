import { Object3D, Quaternion } from 'three/webgpu';
/** @deprecated Remove in Wave 3 once zero mixamorig callers remain */
export declare const MIXAMO_TO_VRM_CORE: Readonly<Record<string, string>>;
/**
 * Resolve any canonical VRM-Core, PascalCase legacy, or `mixamorig:` / `mixamorig_`
 * humanoid bone name to its canonical VRM-Core bone name, derived from `MIXAMO_TO_VRM_CORE`.
 */
export declare function resolveHumanoidBone(name: string): string | undefined;
/** Look up a bone in a map or record using canonical VRM-Core or legacy Mixamo/PascalCase aliases. */
export declare function findHumanoidBone<T extends Object3D>(bones: ReadonlyMap<string, T> | Readonly<Record<string, T>>, name: string): T | undefined;
export interface ConedLookAtOptions {
    /** Maximum clamped head yaw in radians (default: 42 deg). */
    maxYawRad?: number;
    /** Maximum clamped head pitch in radians (default: 22 deg). */
    maxPitchRad?: number;
    /** Half-angle of the full-weight forward cone in radians (default: 60 deg). */
    coneFullRad?: number;
    /** Half-angle where look-at smoothly reaches zero in radians (default: 80 deg). */
    coneFadeRad?: number;
}
export interface ConedLookAtResult {
    yaw: number;
    pitch: number;
    weight: number;
}
export declare const DEFAULT_CONED_LOOK_AT_OPTIONS: Readonly<Required<ConedLookAtOptions>>;
/**
 * Compute clamped head look-at yaw/pitch from a character-local target direction (+Z forward,
 * +X left, +Y up) with a smooth Hermite ramp-out across `[coneFullRad, coneFadeRad]` and
 * exact zero weight behind `coneFadeRad`, eliminating `+-180 deg` rear-crossing snaps.
 */
export declare function computeConedLookAt(localDir: {
    readonly x: number;
    readonly y: number;
    readonly z: number;
}, opts?: ConedLookAtOptions): ConedLookAtResult;
type Axis = 'X' | 'Y' | 'Z';
type Roll = {
    source: number;
    rollAxis: Axis;
    weight?: number;
};
type Joint = {
    node: number;
    hitRadius?: number;
    stiffness?: number;
    gravityDir?: readonly number[];
    gravityPower?: number;
    dragForce?: number;
};
type Sphere = {
    offset?: readonly number[];
    radius?: number;
};
type VrmExtension = {
    specVersion?: string;
    [key: string]: unknown;
};
interface SpringExtension extends VrmExtension {
    colliders?: readonly {
        node: number;
        shape: {
            sphere?: Sphere;
            capsule?: Sphere & {
                tail: readonly number[];
            };
        };
    }[];
    colliderGroups?: readonly {
        name?: string;
        colliders: readonly number[];
    }[];
    springs?: readonly {
        name?: string;
        joints: readonly Joint[];
        center?: number;
        colliderGroups?: readonly number[];
    }[];
}
interface Extensions {
    [name: string]: unknown;
    VRMC_vrm?: VrmExtension & {
        humanoid?: {
            humanBones?: Record<string, {
                node: number;
            }>;
        };
    };
    VRMC_node_constraint?: VrmExtension & {
        constraint?: {
            roll?: Roll;
        };
    };
    VRMC_springBone?: SpringExtension;
}
/** GLTFLoader result or a scene with gltfExtensions in userData and indexed nodes. */
export interface VrmCoreSource {
    scene: Object3D;
    parser?: {
        json?: {
            nodes?: readonly {
                name?: string;
                extensions?: Extensions;
                [key: string]: unknown;
            }[];
            extensions?: Extensions;
            [key: string]: unknown;
        };
        associations?: {
            get(node: Object3D): {
                nodes?: number;
            } | undefined;
        };
    };
    nodes?: readonly Object3D[];
    userData?: Record<string, unknown>;
}
/** Remove swing by projecting the imaginary part onto the local roll axis. */
export declare function extractRollTwist(delta: Quaternion, axis: Axis, out?: Quaternion): Quaternion;
/** Construct at rest, before playing animation. Only procedural destinations are written in live mode. */
export declare class VrmCoreSolver {
    readonly humanoidBones: Readonly<Record<string, Object3D>>;
    readonly fixedDt: number;
    private readonly rolls;
    private readonly segments;
    private readonly poses;
    private readonly scene;
    private accumulator;
    private readonly origin;
    private readonly direction;
    private readonly predicted;
    private readonly delta;
    private readonly closest;
    private readonly line;
    private readonly rotation;
    private readonly inverse;
    constructor(input: VrmCoreSource | Object3D, options?: {
        fixedHz?: number;
    });
    private applyRolls;
    private bindSprings;
    /** Attach removable VRMC_springBone chains without resetting other chains' inertia. */
    registerSpringChains(input: VrmCoreSource | Object3D): () => void;
    /**
     * Register removable VRMC_springBone hair chains mounted on a head/anchor bone so
     * `refreshRestPose()` also updates them after body proportion edits. Returns an
     * unregister callback, or undefined when the groom defines no spring chains.
     */
    registerHairSprings(source: VrmCoreSource | Object3D, anchor?: Object3D): (() => void) | undefined;
    /** Call in the edited primary rest pose. Discard the last simulated rotations
     * before measuring tips, so repeated edits cannot bake inertia into the rig. */
    refreshRestPose(): void;
    private resetInertia;
    /** Reset spring inertia around the current primary pose. */
    reset(): void;
    /** Live clock. A long tab suspension contributes at most 100 ms. */
    step(dt: number): void;
    /** Replay from a known rest pose, sampling absolute pose keys including the fractional endpoint. */
    evaluateAtTime(tSec: number, samplePoseAt: (seconds: number) => void): void;
    private integrate;
    /** Intersect the fixed-length bone sphere with the contact sphere at the closest capsule point. */
    private pushOut;
}
export {};
