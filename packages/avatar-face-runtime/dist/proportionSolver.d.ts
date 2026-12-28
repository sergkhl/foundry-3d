import { Object3D, Skeleton, SkinnedMesh, Vector3 } from 'three/webgpu';
import { type AvatarProportions } from './avatarRecipe.js';
import type { AvatarHairMaterial } from './hairMaterialTsl.js';
import { VrmCoreSolver } from './vrmCoreSolver.js';
export interface ProportionSolveResult {
    /** Multiply the clip's absolute hips translation by this ratio. */
    hipsHeightRatio: number;
    /** Multiply the source clip's stride speed by this measured length ratio. */
    strideLengthScale: number;
    soleDriftM: number;
    hipsRestY: number;
    /** Ground to crown, including the edited torso, legs and head. */
    effectiveHeightM: number;
}
export interface ProportionApplyOptions {
    jointPositionDeltas?: ReadonlyMap<string, readonly [number, number, number]>;
    vrmSolver?: VrmCoreSolver;
    hairMaterials?: readonly AvatarHairMaterial[];
    baseHairCenter?: Vector3;
    baseHairRadii?: Vector3;
}
export interface ProportionSolverOptions extends Omit<ProportionApplyOptions, 'jointPositionDeltas'> {
    /** Canonical ground-to-crown height, in meters. */
    baseHeightM?: number;
    /** Distance down from the lowest toe/foot pivot to the sole, in meters. */
    soleOffsetY?: number;
    /** Optional unpruned Body if mounted outside the avatar's scene. */
    bodyMesh?: SkinnedMesh;
    hairCenter?: Vector3;
    hairRadii?: Vector3;
}
export type ProportionRig = Skeleton | Object3D | VrmCoreSolver | ReadonlyMap<string, Object3D> | Readonly<Record<string, Object3D>> | readonly Object3D[];
/** Construct once on the unanimated, world-aligned humanoid-rig-v1 bind pose. */
export declare class AvatarProportionSolver {
    private readonly bones;
    private readonly byNode;
    private readonly hips;
    private readonly head;
    private readonly feet;
    private readonly legs;
    private readonly baseHeightM;
    private readonly soleY;
    private readonly restParentY;
    private readonly restSoleY;
    private readonly restHipsY;
    private readonly restLegLength;
    private readonly crownOffset;
    private readonly skin?;
    private readonly baseHairCenter?;
    private readonly baseHairRadii?;
    private readonly hairRest;
    private hairMaterials?;
    private vrmSolver?;
    constructor(source: ProportionRig, options?: ProportionSolverOptions);
    private lowestFoot;
    private legLength;
    private captureHair;
    private syncHair;
    /** Recenter each inverse bind on the sculpted pivot, then fit the skin
     * between the edited pivots. Moving only the child leaves parent-weighted
     * vertices at the old length, folding cuffs over wrists and ankles. Keep
     * this correction out of the animated hierarchy and shared source binds. */
    private bindSkin;
    apply(proportions: Partial<AvatarProportions>, options?: ProportionApplyOptions): ProportionSolveResult;
    /** A copy of the most recently solved local rest, unaffected by mixer writes. */
    getBoneRestPosition(name: string, out?: Vector3): Vector3 | undefined;
    /** Return to the exact original bind pose, including the original matrix composers. */
    reset(): void;
}
