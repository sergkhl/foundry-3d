import { Matrix4, Object3D, Skeleton, SkinnedMesh, Vector3 } from 'three/webgpu';
import type { AvatarMaterial } from './avatarMaterialTsl.ts';
import { type AvatarProportions, type AvatarRecipe } from './avatarRecipe.ts';
import type { AvatarHairMaterial } from './hairMaterialTsl.ts';
import { type AvatarTraitBasis, type FaceEllipsoidDelta, type TraitApplyResult, type TraitRelocationCommitPayload, type TraitRelocationOwner } from './traitBasis.ts';
import { VrmCoreSolver } from './vrmCoreSolver.ts';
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
    /** Live trait apply result from AvatarTraitApplier.applyPreview(); supplies deltas, face ellipsoid delta, and body-volume ownership. */
    traitResult?: TraitApplyResult;
    jointPositionDeltas?: ReadonlyMap<string, readonly [number, number, number]>;
    /** Bind-space Head Cel ellipsoid delta matching active F3DT facial sculpts. */
    faceEllipsoidDelta?: FaceEllipsoidDelta;
    /** Active F3DT trait basis handling vertex-space body volume (prevents muscle/weight bone double-dipping). */
    traitBasis?: AvatarTraitBasis;
    /** Explicitly toggle whether F3DT vertex deltas own muscle/weight volume (inferred when traitBasis or traitResult is supplied). */
    traitBasisActive?: boolean;
    vrmSolver?: VrmCoreSolver;
    hairMaterials?: readonly AvatarHairMaterial[];
    baseHairCenter?: Vector3;
    baseHairRadii?: Vector3;
    /** Head AvatarMaterial(s) whose Cel ellipsoid (uFaceCenter / uFaceRadii) stays synchronized with trait deltas. */
    headMaterials?: readonly AvatarMaterial[];
    baseFaceCenter?: Vector3;
    baseFaceRadii?: Vector3;
}
export interface ProportionSolverOptions extends Omit<ProportionApplyOptions, 'jointPositionDeltas' | 'traitResult' | 'faceEllipsoidDelta'> {
    /** Canonical ground-to-crown height, in meters. */
    baseHeightM?: number;
    /** Distance down from the lowest toe/foot pivot to the sole, in meters. */
    soleOffsetY?: number;
    /** Optional unpruned Body if mounted outside the avatar's scene. */
    bodyMesh?: SkinnedMesh;
    /** Optional explicit Skeleton when constructed from a VrmCoreSolver or bone map. */
    skeleton?: Skeleton;
    hairCenter?: Vector3;
    hairRadii?: Vector3;
    faceCenter?: Vector3;
    faceRadii?: Vector3;
}
export interface ProportionResetOptions {
    /** When true, also clears committed F3DT trait relocations and restores the pre-commit neutral bind pose. */
    clearCommittedTraits?: boolean;
}
export type ProportionRig = Skeleton | Object3D | VrmCoreSolver | ReadonlyMap<string, Object3D> | Readonly<Record<string, Object3D>> | readonly Object3D[];
/**
 * Construct once on the unanimated, world-aligned humanoid-rig-v1 bind pose.
 *
 * Acts as the single-owner relocation state machine for bones, sockets, inverse-bind
 * matrices, and Head Cel ellipsoid uniforms across preview, CPU Commit Bake, subsequent
 * proportion edits, and reset(). Enforces clean separation between skeletal proportion
 * multipliers (`heightM`, `bodyBones`, `headScale`) and vertex-space `F3DT` body volume
 * deltas (`muscle`, `weight`) so body volume is never double-dipped.
 */
export declare class AvatarProportionSolver implements TraitRelocationOwner {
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
    private skin?;
    private readonly baseHairCenter?;
    private readonly baseHairRadii?;
    private readonly baseFaceCenter?;
    private readonly baseFaceRadii?;
    private readonly hairRest;
    private hairMaterials?;
    private headMaterials?;
    private vrmSolver?;
    private traitBasis?;
    private explicitTraitBasisActive?;
    private committedTraitDeltas;
    private committedFaceEllipsoidDelta;
    private committedHandlesBodyVolume;
    private hasCommittedTraits;
    private lastProportions?;
    private lastApplyOptions?;
    constructor(source: ProportionRig, options?: ProportionSolverOptions);
    /** True when F3DT vertex deltas own body volume (legacy muscle/weight or modular build), suppressing skeletal double-dipping. */
    get isTraitBasisActive(): boolean;
    /** True after commitBakeTraits / commitTraitRelocation has locked trait relocations onto this rig. */
    get hasCommittedTraitRelocation(): boolean;
    /** Explicitly configure whether an F3DT trait basis handles muscle/weight body volume. */
    setTraitBasisActive(active: boolean, basis?: AvatarTraitBasis): void;
    private lowestFoot;
    private legLength;
    private captureHair;
    private syncHair;
    private syncHead;
    /** Recenter each inverse bind on the sculpted pivot, then fit the skin
     * between the edited pivots. Moving only the child leaves parent-weighted
     * vertices at the old length, folding cuffs over wrists and ankles. Keep
     * this correction out of the animated hierarchy and shared source binds. */
    private bindSkin;
    /** Apply committed trait relocations onto the neutral rest pose without adding proportion scales. */
    private applyCommittedRestRelocation;
    /**
     * Single-owner commit entrypoint invoked by commitBakeTraits() / bakeAvatar().
     * Persists the committed trait deltas + ellipsoid delta and recomputes every bone,
     * socket, inverse bind, and Cel ellipsoid ONCE from rest (never double-shifting).
     */
    commitTraitRelocation(payload: TraitRelocationCommitPayload, skeleton?: Skeleton): Matrix4[] | undefined;
    /** Clear committed trait relocation ownership and return to the original pre-commit rest bind pose. */
    clearCommittedTraitRelocation(): void;
    apply(proportionsOrRecipe: Partial<AvatarProportions> | Pick<AvatarRecipe, 'proportions'>, options?: ProportionApplyOptions): ProportionSolveResult;
    /** A copy of the most recently solved local rest, unaffected by mixer writes. */
    getBoneRestPosition(name: string, out?: Vector3): Vector3 | undefined;
    /**
     * Return skeletal proportions and matrix composers to neutral rest.
     * When committed F3DT trait relocations are active, preserves committed eye, jaw, socket,
     * inverse-bind, and Cel ellipsoid relocations unless `{ clearCommittedTraits: true }` is passed.
     */
    reset(options?: ProportionResetOptions): void;
}
