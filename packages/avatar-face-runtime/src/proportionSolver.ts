import { Bone, Matrix4, Object3D, Quaternion, Skeleton, SkinnedMesh, Vector3 } from 'three/webgpu';
import type { AvatarMaterial } from './avatarMaterialTsl.ts';
import {
  DEFAULT_PROPORTIONS, sanitizeProportions,
  type AvatarBodyBones, type AvatarProportions, type AvatarRecipe,
} from './avatarRecipe.ts';
import type { AvatarHairMaterial } from './hairMaterialTsl.ts';
import {
  ZERO_FACE_ELLIPSOID_DELTA, basisHandlesBodyVolume, basisHandlesTrait, captureAvatarFaceEllipsoidRest,
  computeRelocatedBoneInverses, registerTraitRelocationOwner, syncAvatarFaceEllipsoid,
  updateRigRelocationState,
  type AvatarTraitBasis, type FaceEllipsoidDelta, type TraitApplyResult,
  type TraitRelocationCommitPayload, type TraitRelocationOwner,
} from './traitBasis.ts';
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

export type ProportionRig = Skeleton | Object3D | VrmCoreSolver | ReadonlyMap<string, Object3D>
  | Readonly<Record<string, Object3D>> | readonly Object3D[];

const relocatableAnchor = /^(?:leftEye|rightEye|jaw|oralCavity|upperTeeth|lowerTeeth|tongue|Socket_.*)$/i;

function rigNodes(source: ProportionRig): Map<string, Object3D> {
  const nodes = new Map<string, Object3D>();
  const add = (node: Object3D) => {
    if (node.name && !nodes.has(node.name)) nodes.set(node.name, node);
  };
  if (source instanceof VrmCoreSolver) source = source.humanoidBones;
  if (source instanceof Skeleton) source.bones.forEach(add);
  else if (Array.isArray(source)) source.forEach(add);
  else if (source instanceof Object3D) source.traverse(add);
  else if (source instanceof Map) source.forEach((node, name) => nodes.set(name, node));
  else for (const [name, node] of Object.entries(source)) nodes.set(name, node);
  // VRMC_vrm.humanoid omits twists, oral anchors, and sockets. Their local offsets
  // also follow the segment they are attached to. Leave prop and mesh TRS alone.
  const hips = nodes.get('hips');
  hips?.traverse(node => {
    if (node instanceof Bone || node.name.endsWith('Twist') || relocatableAnchor.test(node.name)) add(node);
  });
  return nodes;
}

/** A reciprocal child scale alone only works in the unrotated T-pose.
 * Compose P^-1 * TRS * P, where P is the parent's thickness and S already
 * contains its reciprocal. The parent cancels before translation/rotation,
 * even with the elbow bent, leaving the intended scale in the child's axes.
 * Keep the original hierarchy, skin palette and mixer bindings intact. */
class RestBone {
  readonly name: string;
  readonly node: Object3D;
  readonly position: Vector3;
  readonly scale: Vector3;
  readonly rotation: Quaternion;
  readonly solved: Vector3;
  readonly live = new Quaternion();
  readonly factor = new Vector3(1, 1, 1);
  readonly skinFit = new Matrix4();
  private readonly inverse = new Matrix4();
  private readonly update: Object3D['updateMatrix'];
  private readonly hadOwnUpdate: boolean;
  private parentFactor?: Vector3;

  constructor(name: string, node: Object3D, restPosition?: Vector3) {
    this.name = name;
    this.node = node;
    this.position = (restPosition ?? node.position).clone();
    this.scale = node.scale.clone();
    this.rotation = node.quaternion.clone();
    this.solved = node.position.clone();
    this.update = node.updateMatrix;
    this.hadOwnUpdate = Object.hasOwn(node, 'updateMatrix');
  }

  private readonly compose = () => {
    this.update.call(this.node);
    this.node.matrix.premultiply(this.inverse).scale(this.parentFactor!);
  };

  compensate(parent: Vector3): void {
    if (parent.x === 1 && parent.y === 1 && parent.z === 1) return;
    this.parentFactor = parent;
    this.inverse.makeScale(1 / parent.x, 1 / parent.y, 1 / parent.z);
    this.node.updateMatrix = this.compose;
  }

  restore(): void {
    if (this.node.updateMatrix === this.compose) {
      if (this.hadOwnUpdate) this.node.updateMatrix = this.update;
      else Reflect.deleteProperty(this.node, 'updateMatrix');
    }
    this.node.position.copy(this.position);
    this.node.quaternion.copy(this.rotation);
    this.node.scale.copy(this.scale);
    this.factor.setScalar(1);
    this.skinFit.identity();
    this.solved.copy(this.position);
  }
}

const segment = /^(?:left|right)(UpperLeg|LowerLeg|Foot|Toes|Shoulder|UpperArm|LowerArm|Hand|(?:Upper|Lower)(?:Arm|Leg)Twist)$/;
const finger = /^(?:left|right)(?:Thumb|Index|Middle|Ring|Little)(?:Metacarpal|Proximal|Intermediate|Distal)$/;
const spine = /^(?:hips|spine|chest|upperChest|neck|head)$/;
const worldY = (node: Object3D) => node.matrixWorld.elements[13];
const unit = new Vector3(1, 1, 1);
const identity = new Matrix4();

// Limit a step in log space, so narrowing and widening have reciprocal
// bounds. A hard clip would leave a dead zone at the ends of the dials.
function limitStep(delta: number, ratio: number): number {
  const limit = Math.log(ratio);
  return limit * Math.tanh(delta / limit);
}

/** The pelvis and clavicles carry both the trunk and the limb sockets.
 * Separate the spacing of those sockets from the thickness of the trunk.
 * Allow clean +-16..22% shoulder/waist/hip variation while keeping adjacent
 * cross-section transitions smooth and anatomically coherent at extremes. */
function torsoProfile(
  shape: AvatarBodyBones,
  build: number,
  limb: number,
  muscle: number,
  weight: number,
  cartoon: number,
) {
  const hip = Math.log(shape.hipWidth), waist = Math.log(shape.waistWidth);
  const shoulder = Math.log(shape.shoulderWidth);
  const targetWaist = 0.84 * waist + 0.06 * hip - 0.05 * muscle + 0.14 * weight - 0.16 * cartoon;
  const targetUpper = 0.86 * shoulder + 0.16 * muscle + 0.04 * weight - 0.08 * cartoon;
  const targetHip = 0.95 * hip + 0.05 * waist + 0.04 * muscle + 0.12 * weight - 0.08 * cartoon;
  const chest = (targetWaist + targetUpper) / 2;
  const step = limitStep((targetUpper - targetWaist) / 2, 1.18);
  const spine = chest - step, upperChest = chest + step;
  const hips = spine + limitStep(targetHip - spine, 1.26);
  // Width changes carry a moderate front-to-back depth response so side views
  // stay volumetric while keeping the lower back continuous across pelvis/spine.
  const section = (width: number, depth = width) =>
    [build * Math.exp(width), 1, build * Math.exp(0.55 * depth)] as const;
  // Ease from the rib cage to the sleeve over the clavicle, deltoid and
  // twist. Reach the full requested limb thickness before the elbow.
  const sleeve = Math.log(limb / build);
  const shoulderStep = (sleeve - upperChest) / 4;
  return {
    hips: section(hips, (hips + spine) / 2),
    spine: section(spine), chest: section(chest), upperChest: section(upperChest),
    neck: build * Math.exp(0.35 * upperChest),
    clavicle: build * Math.exp(upperChest + shoulderStep),
    deltoid: build * Math.exp(upperChest + 2 * shoulderStep),
    twist: build * Math.exp(upperChest + 3 * shoulderStep),
    shoulderSpan: Math.exp(0.92 * shoulder + 0.08 * muscle - 0.04 * cartoon),
    hipSpan: Math.exp(0.92 * hip + 0.06 * weight - 0.04 * cartoon),
  };
}

/** Both thighs influence the same seam below the pelvis. Scaling about
 * separate sockets sends the two sides past one another when legs thicken.
 * Keep the seam centered one half-pelvis width below the sockets, fading
 * the lateral correction to zero at the knee. This affects skin only. */
function fitThigh(fit: Matrix4, hipX: number, kneeY: number, hipWidth: number, hipDepth: number,
  thickness: number, length: number): void {
  // Blend the depth of the shared hip fabric into the upper leg.
  fit.makeScale(1, length, (hipDepth + thickness) / (2 * thickness));
  if (kneeY >= -1e-6) return;
  const seamY = Math.max(-Math.abs(hipX), kneeY * 0.5);
  const shift = hipX * (1 - hipWidth / thickness);
  const slope = shift / (seamY - kneeY);
  // x' = x + slope * (y - kneeY) in the thigh's local bind space.
  fit.elements[4] = slope;
  fit.elements[12] = -slope * kneeY;
}

function findBody(scene: Object3D | null, hips: Object3D): SkinnedMesh | undefined {
  let body: SkinnedMesh | undefined;
  scene?.traverse(node => {
    if (node instanceof SkinnedMesh && (node.name === 'Body' || node.name === 'Body_Wearables')
      && node.skeleton?.bones.some((b: Bone) => b === hips) && (!body || node.name === 'Body')) body = node;
  });
  return body;
}

// A vertex can blend ankle and toe influences. At extreme leg lengths the
// lowest vertex can differ from the lowest pivot by several millimeters.
// Cache indices, never positions, so a Tier 2 sculpt is visible on every solve.
function soleSampler(mesh: SkinnedMesh | undefined, feet: readonly Object3D[]) {
  if (!mesh?.skeleton) return;
  const { skinIndex, skinWeight } = mesh.geometry.attributes;
  if (!skinIndex || !skinWeight) return;
  const distal = mesh.skeleton.bones.map(b => feet.some(f => f === b || f.parent === b));
  const indices: number[] = [];
  for (let i = 0; i < skinIndex.count; i++) {
    for (let j = 0; j < 4; j++) {
      if (distal[skinIndex.getComponent(i, j)] && skinWeight.getComponent(i, j) > 0) {
        indices.push(i);
        break;
      }
    }
  }
  if (!indices.length) return;
  const world = new Matrix4(), transforms = mesh.skeleton.bones.map(() => new Matrix4());
  return () => {
    const positions = mesh.geometry.getAttribute('position');
    const { bones, boneInverses } = mesh.skeleton;
    mesh.updateMatrixWorld(true);
    // Same linear blend as SkinnedMesh.applyBoneTransform, using only world Y
    // and composing each skin matrix once instead of once per vertex weight.
    world.multiplyMatrices(mesh.matrixWorld, mesh.bindMatrixInverse);
    for (let i = 0; i < bones.length; i++) {
      transforms[i]!.multiplyMatrices(world, bones[i]!.matrixWorld).multiply(boneInverses[i]!).multiply(mesh.bindMatrix);
    }
    let minY = Infinity;
    for (const i of indices) {
      const x = positions.getX(i), y = positions.getY(i), z = positions.getZ(i);
      let height = 0;
      for (let j = 0; j < 4; j++) {
        const weight = skinWeight.getComponent(i, j);
        if (!weight) continue;
        const m = transforms[skinIndex.getComponent(i, j)]!.elements;
        height += weight * (m[1] * x + m[5] * y + m[9] * z + m[13]);
      }
      minY = Math.min(minY, height);
    }
    return minY;
  };
}

/**
 * Construct once on the unanimated, world-aligned humanoid-rig-v1 bind pose.
 *
 * Acts as the single-owner relocation state machine for bones, sockets, inverse-bind
 * matrices, and Head Cel ellipsoid uniforms across preview, CPU Commit Bake, subsequent
 * proportion edits, and reset(). Enforces clean separation between skeletal proportion
 * multipliers (`heightM`, `bodyBones`, `headScale`) and vertex-space `F3DT` body volume
 * deltas (`muscle`, `weight`) so body volume is never double-dipped.
 */
export class AvatarProportionSolver implements TraitRelocationOwner {
  private readonly bones = new Map<string, RestBone>();
  private readonly byNode = new Map<Object3D, RestBone>();
  private readonly hips: Object3D;
  private readonly head: Object3D;
  private readonly feet: Object3D[] = [];
  private readonly legs: [Object3D, Object3D, Object3D][] = [];
  private readonly baseHeightM: number;
  private readonly soleY: (height: number) => number;
  private readonly restParentY: number;
  private readonly restSoleY: number;
  private readonly restHipsY: number;
  private readonly restLegLength: number;
  private readonly crownOffset: number;
  private skin?: { skeleton: Skeleton; bind: readonly Matrix4[]; sculpted?: Matrix4[] };
  private readonly baseHairCenter?: Vector3;
  private readonly baseHairRadii?: Vector3;
  private readonly baseFaceCenter?: Vector3;
  private readonly baseFaceRadii?: Vector3;
  private readonly hairRest = new WeakMap<AvatarHairMaterial, { center: Vector3; radii: Vector3 }>();
  private hairMaterials?: readonly AvatarHairMaterial[];
  private headMaterials?: readonly AvatarMaterial[];
  private vrmSolver?: VrmCoreSolver;
  private traitBasis?: AvatarTraitBasis;
  private explicitTraitBasisActive?: boolean;
  private committedTraitDeltas = new Map<string, [number, number, number]>();
  private committedFaceEllipsoidDelta: FaceEllipsoidDelta = ZERO_FACE_ELLIPSOID_DELTA;
  private committedHandlesBodyVolume = false;
  private hasCommittedTraits = false;
  private lastProportions?: Partial<AvatarProportions>;
  private lastApplyOptions?: ProportionApplyOptions;

  constructor(source: ProportionRig, options: ProportionSolverOptions = {}) {
    const nodes = rigNodes(source);
    const hips = nodes.get('hips'), head = nodes.get('head');
    if (!hips || !head) throw new Error('Expected VRM hips and head');
    this.hips = hips;
    this.head = head;
    this.vrmSolver = options.vrmSolver ?? (source instanceof VrmCoreSolver ? source : undefined);
    this.baseHeightM = options.baseHeightM ?? DEFAULT_PROPORTIONS.heightM;
    this.baseHairCenter = (options.baseHairCenter ?? options.hairCenter)?.clone();
    this.baseHairRadii = (options.baseHairRadii ?? options.hairRadii)?.clone();
    this.baseFaceCenter = (options.baseFaceCenter ?? options.faceCenter)?.clone();
    this.baseFaceRadii = (options.baseFaceRadii ?? options.faceRadii)?.clone();
    this.hairMaterials = options.hairMaterials;
    this.headMaterials = options.headMaterials;
    this.traitBasis = options.traitBasis;
    this.explicitTraitBasisActive = options.traitBasisActive;
    for (const material of this.hairMaterials ?? []) this.captureHair(material);
    for (const material of this.headMaterials ?? []) {
      captureAvatarFaceEllipsoidRest(material, this.baseFaceCenter, this.baseFaceRadii);
    }
    const scene = source instanceof Object3D && source !== hips ? source : hips.parent?.parent ?? hips.parent;
    const body = options.bodyMesh ?? findBody(scene, hips);
    const skeleton = options.skeleton ?? (source instanceof Skeleton ? source : body?.skeleton);

    const trackedNodes: Object3D[] = [];
    for (const [name, node] of nodes) {
      if (name === 'root' || !hips.getObjectById(node.id)) continue;
      if (!(node instanceof Bone) && !spine.test(name) && !segment.test(name) && !finger.test(name)
        && !relocatableAnchor.test(name)) continue;
      trackedNodes.push(node);
    }
    const reg = registerTraitRelocationOwner(hips, this, skeleton, trackedNodes);
    if (skeleton) {
      this.skin = { skeleton, bind: reg.restBoneInverses ?? skeleton.boneInverses };
    }
    if (reg.phase === 'committed') {
      this.hasCommittedTraits = true;
      this.committedTraitDeltas = new Map(
        Array.from(reg.committedJointPositionDeltas ?? [], ([k, v]) => [k, [v[0], v[1], v[2]]] as const),
      );
      this.committedFaceEllipsoidDelta = reg.committedFaceEllipsoidDelta;
      this.committedHandlesBodyVolume = reg.committedHandlesBodyVolume;
    }

    hips.updateWorldMatrix(true, true);
    for (const [name, node] of nodes) {
      if (this.byNode.has(node) || name === 'root' || !hips.getObjectById(node.id)) continue;
      if (!(node instanceof Bone) && !spine.test(name) && !segment.test(name) && !finger.test(name)
        && !relocatableAnchor.test(name)) continue;
      const bone = new RestBone(name, node, reg.restPositions.get(node));
      this.bones.set(name, bone);
      this.byNode.set(node, bone);
    }
    for (const side of ['left', 'right']) {
      const upper = nodes.get(side + 'UpperLeg'), lower = nodes.get(side + 'LowerLeg');
      const foot = nodes.get(side + 'Foot'), toes = nodes.get(side + 'Toes');
      if (foot) this.feet.push(foot);
      if (toes) this.feet.push(toes);
      if (upper && lower && foot) this.legs.push([upper, lower, foot]);
    }
    this.restLegLength = this.legLength();
    if (!(this.restLegLength > 0)) throw new Error('Expected a nonzero VRM upperLeg -> lowerLeg -> foot chain');
    this.restHipsY = worldY(hips);
    this.restParentY = hips.parent ? worldY(hips.parent) : 0;
    const lowest = this.lowestFoot();
    const offset = options.soleOffsetY ?? Math.max(0, lowest - this.restParentY);
    if (!Number.isFinite(offset) || !Number.isFinite(this.baseHeightM) || this.baseHeightM <= 0) {
      throw new RangeError('Invalid avatar baseHeightM or soleOffsetY');
    }
    const sample = options.soleOffsetY === undefined ? soleSampler(body, this.feet) : undefined;
    this.soleY = sample ?? (height => this.lowestFoot() - offset * height);
    this.restSoleY = this.soleY(1);
    this.crownOffset = this.baseHeightM - (worldY(head) - this.restSoleY);
  }

  /** True when F3DT vertex deltas own body volume (legacy muscle/weight or modular build), suppressing skeletal double-dipping. */
  get isTraitBasisActive(): boolean {
    if (this.explicitTraitBasisActive !== undefined) return this.explicitTraitBasisActive;
    if (this.committedHandlesBodyVolume) return true;
    return Boolean(this.traitBasis && basisHandlesBodyVolume(this.traitBasis));
  }

  /** True after commitBakeTraits / commitTraitRelocation has locked trait relocations onto this rig. */
  get hasCommittedTraitRelocation(): boolean {
    return this.hasCommittedTraits;
  }

  /** Explicitly configure whether an F3DT trait basis handles muscle/weight body volume. */
  setTraitBasisActive(active: boolean, basis?: AvatarTraitBasis): void {
    this.explicitTraitBasisActive = active;
    if (basis !== undefined) this.traitBasis = basis;
  }

  private lowestFoot(): number {
    let y = Infinity;
    for (const foot of this.feet) y = Math.min(y, worldY(foot));
    return y;
  }

  private legLength(): number {
    const a = new Vector3(), b = new Vector3();
    let sum = 0;
    for (const [upper, lower, foot] of this.legs) {
      b.setFromMatrixPosition(lower.matrixWorld);
      sum += a.setFromMatrixPosition(upper.matrixWorld).distanceTo(b) + a.setFromMatrixPosition(foot.matrixWorld).distanceTo(b);
    }
    return sum / this.legs.length;
  }

  private captureHair(material: AvatarHairMaterial) {
    let rest = this.hairRest.get(material);
    if (!rest) {
      rest = { center: (this.baseHairCenter ?? material.uHairCenter.value).clone(),
        radii: (this.baseHairRadii ?? material.uHairRadii.value).clone() };
      this.hairRest.set(material, rest);
    }
    return rest;
  }

  private syncHair(options: ProportionApplyOptions): void {
    for (const material of this.hairMaterials ?? []) {
      const rest = this.captureHair(material);
      // positionGeometry is before skinning. Keep the groom's calibration when
      // moving skull pivots. A refitted groom may supply new bind-space values.
      material.uHairCenter.value.copy(options.baseHairCenter ?? rest.center);
      material.uHairRadii.value.copy(options.baseHairRadii ?? rest.radii);
    }
  }

  private syncHead(options: ProportionApplyOptions, faceDelta?: FaceEllipsoidDelta): void {
    for (const material of this.headMaterials ?? []) {
      syncAvatarFaceEllipsoid(
        material,
        faceDelta,
        options.baseFaceCenter ?? this.baseFaceCenter,
        options.baseFaceRadii ?? this.baseFaceRadii,
      );
    }
  }

  /** Recenter each inverse bind on the sculpted pivot, then fit the skin
   * between the edited pivots. Moving only the child leaves parent-weighted
   * vertices at the old length, folding cuffs over wrists and ankles. Keep
   * this correction out of the animated hierarchy and shared source binds. */
  private bindSkin(deltas?: ReadonlyMap<string, readonly [number, number, number]>): void {
    if (!this.skin) return;
    const { skeleton, bind } = this.skin;
    if (!deltas?.size && skeleton.bones.every(b => (this.byNode.get(b)?.skinFit ?? identity).equals(identity))) {
      skeleton.boneInverses = bind as Matrix4[];
      return;
    }
    // Skeleton.clone can share inverses with a cached asset or another actor.
    const sculpted = this.skin.sculpted ??= bind.map(m => m.clone());
    skeleton.boneInverses = computeRelocatedBoneInverses(skeleton, {
      baseInverses: bind,
      targetInverses: sculpted,
      jointDeltas: deltas,
      getSkinFit: bone => this.byNode.get(bone)?.skinFit,
      getNodeName: node => this.byNode.get(node)?.name,
      stopAt: this.hips,
    });
  }

  /** Apply committed trait relocations onto the neutral rest pose without adding proportion scales. */
  private applyCommittedRestRelocation(): void {
    let posed = false;
    for (const bone of this.bones.values()) {
      bone.live.copy(bone.node.quaternion);
      posed ||= !bone.live.equals(bone.rotation);
      bone.restore();
      const delta = this.committedTraitDeltas.get(bone.name);
      if (delta) {
        bone.node.position.x += delta[0];
        bone.node.position.y += delta[1];
        bone.node.position.z += delta[2];
      }
      bone.solved.copy(bone.node.position);
    }
    this.bindSkin(this.committedTraitDeltas.size > 0 ? this.committedTraitDeltas : undefined);
    this.hips.updateWorldMatrix(true, true);
    this.syncHair({});
    this.syncHead({}, this.committedFaceEllipsoidDelta);
    this.vrmSolver?.refreshRestPose();
    if (posed) {
      for (const bone of this.bones.values()) bone.node.quaternion.copy(bone.live);
      this.hips.updateWorldMatrix(true, true);
      this.vrmSolver?.reset();
    }
  }

  /**
   * Single-owner commit entrypoint invoked by commitBakeTraits() / bakeAvatar().
   * Persists the committed trait deltas + ellipsoid delta and recomputes every bone,
   * socket, inverse bind, and Cel ellipsoid ONCE from rest (never double-shifting).
   */
  commitTraitRelocation(payload: TraitRelocationCommitPayload, skeleton?: Skeleton): Matrix4[] | undefined {
    if (skeleton && !this.skin) {
      const reg = registerTraitRelocationOwner(this.hips, this, skeleton);
      this.skin = { skeleton, bind: reg.restBoneInverses ?? skeleton.boneInverses };
    }
    this.committedTraitDeltas = new Map(
      Array.from(payload.jointPositionDeltas, ([k, v]) => [k, [v[0], v[1], v[2]]] as const),
    );
    this.committedFaceEllipsoidDelta = payload.faceEllipsoidDelta;
    this.committedHandlesBodyVolume = payload.handlesBodyVolume;
    this.hasCommittedTraits = true;

    if (this.lastProportions !== undefined) {
      const prevOptions = this.lastApplyOptions ?? {};
      this.apply(this.lastProportions, {
        ...prevOptions,
        traitResult: undefined,
        jointPositionDeltas: this.committedTraitDeltas,
        faceEllipsoidDelta: this.committedFaceEllipsoidDelta,
        traitBasisActive: prevOptions.traitBasisActive ?? (this.committedHandlesBodyVolume || this.explicitTraitBasisActive),
      });
    } else {
      this.applyCommittedRestRelocation();
    }
    updateRigRelocationState(
      this.hips,
      'committed',
      this.committedTraitDeltas,
      this.committedFaceEllipsoidDelta,
      this.committedHandlesBodyVolume,
    );
    return this.skin?.skeleton.boneInverses;
  }

  /** Clear committed trait relocation ownership and return to the original pre-commit rest bind pose. */
  clearCommittedTraitRelocation(): void {
    this.reset({ clearCommittedTraits: true });
  }

  apply(
    proportionsOrRecipe: Partial<AvatarProportions> | Pick<AvatarRecipe, 'proportions'>,
    options: ProportionApplyOptions = {},
  ): ProportionSolveResult {
    const proportions: Partial<AvatarProportions> = (
      typeof proportionsOrRecipe === 'object' &&
      proportionsOrRecipe !== null &&
      'proportions' in proportionsOrRecipe &&
      typeof proportionsOrRecipe.proportions === 'object' &&
      proportionsOrRecipe.proportions !== null
    )
      ? proportionsOrRecipe.proportions
      : proportionsOrRecipe as Partial<AvatarProportions>;
    const explicitDeltas = options.jointPositionDeltas ?? options.traitResult?.jointPositionDeltas;
    const activeDeltas = explicitDeltas !== undefined
      ? explicitDeltas
      : (this.hasCommittedTraits ? this.committedTraitDeltas : undefined);
    if (activeDeltas) for (const [name, d] of activeDeltas) {
      if (!Number.isFinite(d[0]) || !Number.isFinite(d[1]) || !Number.isFinite(d[2])) {
        throw new RangeError('Invalid local joint delta for ' + name);
      }
    }
    const activeFaceDelta = options.faceEllipsoidDelta
      ?? options.traitResult?.faceEllipsoidDelta
      ?? (this.hasCommittedTraits ? this.committedFaceEllipsoidDelta : ZERO_FACE_ELLIPSOID_DELTA);

    if (options.traitBasis) this.traitBasis = options.traitBasis;
    const activeBasis = options.traitBasis ?? this.traitBasis;
    const bodyVolumeFromResult = options.traitResult?.handlesBodyVolume;
    const explicitActive = options.traitBasisActive ?? this.explicitTraitBasisActive;
    const buildOwnedByF3dt = Boolean(activeBasis && basisHandlesTrait(activeBasis, 'build'));
    const muscleOwnedByF3dt = explicitActive !== undefined
      ? explicitActive
      : Boolean(
        bodyVolumeFromResult || this.committedHandlesBodyVolume
        || buildOwnedByF3dt
        || (activeBasis && basisHandlesTrait(activeBasis, 'muscle')),
      );
    const weightOwnedByF3dt = explicitActive !== undefined
      ? explicitActive
      : Boolean(
        bodyVolumeFromResult || this.committedHandlesBodyVolume
        || buildOwnedByF3dt
        || (activeBasis && basisHandlesTrait(activeBasis, 'weight')),
      );

    const p = sanitizeProportions(proportions), shape = p.bodyBones;
    const heightRatio = p.heightM / this.baseHeightM;
    const leg = heightRatio * shape.legLength, torso = heightRatio * shape.torsoLength, arm = heightRatio * shape.armLength;
    // Separate skeletal proportion scaling from F3DT vertex volume: when F3DT handles
    // muscle/weight deltas, do NOT double-apply skeletal muscle/weight thickness scaling.
    const muscle = muscleOwnedByF3dt ? 0 : p.muscle - DEFAULT_PROPORTIONS.muscle;
    const weight = weightOwnedByF3dt ? 0 : p.weight - DEFAULT_PROPORTIONS.weight;
    const cartoon = p.cartoon01 - DEFAULT_PROPORTIONS.cartoon01;
    const build = heightRatio * (1 + 0.14 * muscle + 0.24 * weight);
    const limb = heightRatio * shape.limbThickness * (1 + 0.24 * muscle + 0.18 * weight) * Math.exp(-0.1 * cartoon);
    const profile = torsoProfile(shape, build, limb, muscle, weight, cartoon);
    const headScale = heightRatio * p.headScale * (1 + 0.45 * cartoon);
    let posed = false;
    for (const bone of this.bones.values()) {
      const { name, node, factor, skinFit } = bone;
      bone.live.copy(node.quaternion);
      posed ||= !bone.live.equals(bone.rotation);
      bone.restore();
      const delta = activeDeltas?.get(name);
      if (delta) {
        node.position.x += delta[0];
        node.position.y += delta[1];
        node.position.z += delta[2];
      }
      const pos = node.position;
      if (spine.test(name) && name !== 'head') skinFit.makeScale(1, torso, 1);
      const part = segment.exec(name)?.[1] ?? name;
      switch (part) {
        case 'hips': factor.set(...profile.hips); break;
        case 'spine': case 'chest': case 'upperChest': {
          pos.multiplyScalar(torso);
          factor.set(...profile[part]);
          break;
        }
        case 'neck': pos.multiplyScalar(torso); factor.set(profile.neck, 1, profile.neck); break;
        case 'head': pos.multiplyScalar(torso); factor.setScalar(headScale); break;
        case 'Shoulder':
          pos.set(pos.x * profile.upperChest[0], pos.y * torso, pos.z * profile.upperChest[2]);
          factor.set(profile.clavicle, 1, profile.clavicle);
          break;
        case 'UpperArm': case 'LowerArm':
        case 'UpperArmTwist': case 'LowerArmTwist': {
          const socket = name.endsWith('UpperArm');
          const thickness = socket ? profile.deltoid : name.endsWith('UpperArmTwist') ? profile.twist : limb;
          // The clavicle ends at the shoulder pivot. Arm length starts here.
          if (socket) pos.set(pos.x * heightRatio * profile.shoulderSpan, pos.y * torso, pos.z * build);
          else pos.multiplyScalar(arm);
          factor.set(thickness, 1, thickness);
          // T-pose arms run along X. Move thickness from X to Y in the
          // skin palette so the wrist follows arm length, even on twists.
          skinFit.makeScale(arm / thickness, thickness, 1);
          break;
        }
        case 'UpperLeg': {
          const knee = this.bones.get(name.replace('UpperLeg', 'LowerLeg'));
          const kneeY = knee ? knee.position.y + (activeDeltas?.get(knee.name)?.[1] ?? 0) : 0;
          fitThigh(skinFit, pos.x, kneeY, heightRatio * profile.hipSpan, profile.hips[2], limb, leg);
          pos.multiplyScalar(heightRatio);
          pos.x *= profile.hipSpan;
          factor.set(limb, 1, limb);
          break;
        }
        case 'LowerLeg': case 'UpperLegTwist': case 'LowerLegTwist':
          pos.multiplyScalar(leg);
          factor.set(limb, 1, limb);
          skinFit.makeScale(1, leg, 1);
          break;
        case 'Hand': pos.multiplyScalar(arm); factor.setScalar(heightRatio); break;
        case 'Foot': pos.multiplyScalar(leg); factor.setScalar(heightRatio); break;
        case 'Toes': pos.multiplyScalar(heightRatio); factor.setScalar(heightRatio); break;
        case 'Socket_Chest': case 'Socket_Back': case 'Socket_Waist': pos.y *= torso; break;
        default:
          if (finger.test(name)) {
            pos.multiplyScalar(1 + (heightRatio - 1) * 0.5);
            factor.setScalar(heightRatio);
          }
      }
    }
    this.bindSkin(activeDeltas);
    // Solve in a second pass because the skin palette can be in any order.
    for (const bone of this.bones.values()) {
      const { name, node, factor } = bone;
      if (!spine.test(name) && !segment.test(name) && !finger.test(name)) continue;
      const parent = node.parent && this.byNode.get(node.parent);
      const inherited = parent ? parent.factor : unit;
      node.scale.multiply(factor).divide(inherited);
      bone.compensate(inherited);
    }
    this.hips.updateWorldMatrix(true, true);
    const localY = this.hips.parent?.matrixWorld.elements[5] ?? 1;
    if (Math.abs(localY) < 1e-9) throw new Error('Expected a Y-up VRM root');
    // Compare in the same rest frame if the actor has since moved to a stage
    // or a different floor. Never fold the actor's travel into clip scaling.
    const travelY = (this.hips.parent ? worldY(this.hips.parent) : 0) - this.restParentY;
    const ground = this.restSoleY + travelY;
    this.hips.position.y += (ground - this.soleY(heightRatio)) / localY;
    this.hips.updateWorldMatrix(true, true);
    const result = {
      hipsHeightRatio: this.restHipsY ? (worldY(this.hips) - travelY) / this.restHipsY : 1,
      strideLengthScale: this.legLength() / this.restLegLength,
      soleDriftM: Math.abs(this.soleY(heightRatio) - ground),
      hipsRestY: this.hips.position.y,
      effectiveHeightM: worldY(this.head) - ground + this.crownOffset * headScale,
    };
    for (const bone of this.bones.values()) bone.solved.copy(bone.node.position);
    this.hairMaterials = options.hairMaterials ?? this.hairMaterials;
    this.headMaterials = options.headMaterials ?? this.headMaterials;
    this.vrmSolver = options.vrmSolver ?? this.vrmSolver;
    this.syncHair(options);
    this.syncHead(options, activeFaceDelta);
    this.vrmSolver?.refreshRestPose();
    if (posed) {
      for (const bone of this.bones.values()) bone.node.quaternion.copy(bone.live);
      this.hips.updateWorldMatrix(true, true);
      this.vrmSolver?.reset();
    }
    this.lastProportions = { ...proportions, ...(proportions.bodyBones ? { bodyBones: { ...proportions.bodyBones } } : {}) };
    this.lastApplyOptions = {
      vrmSolver: this.vrmSolver,
      hairMaterials: this.hairMaterials,
      baseHairCenter: options.baseHairCenter,
      baseHairRadii: options.baseHairRadii,
      headMaterials: this.headMaterials,
      baseFaceCenter: options.baseFaceCenter,
      baseFaceRadii: options.baseFaceRadii,
      traitBasis: activeBasis,
      traitBasisActive: options.traitBasisActive,
    };
    updateRigRelocationState(
      this.hips,
      this.hasCommittedTraits ? 'committed' : (activeDeltas?.size ? 'preview' : 'neutral'),
      activeDeltas,
      activeFaceDelta,
      muscleOwnedByF3dt || weightOwnedByF3dt,
    );
    return result;
  }

  /** A copy of the most recently solved local rest, unaffected by mixer writes. */
  getBoneRestPosition(name: string, out = new Vector3()): Vector3 | undefined {
    const bone = this.bones.get(name);
    return bone && out.copy(bone.solved);
  }

  /**
   * Return skeletal proportions and matrix composers to neutral rest.
   * When committed F3DT trait relocations are active, preserves committed eye, jaw, socket,
   * inverse-bind, and Cel ellipsoid relocations unless `{ clearCommittedTraits: true }` is passed.
   */
  reset(options: ProportionResetOptions = {}): void {
    this.lastProportions = undefined;
    this.lastApplyOptions = undefined;
    if (options.clearCommittedTraits) {
      this.committedTraitDeltas.clear();
      this.committedFaceEllipsoidDelta = ZERO_FACE_ELLIPSOID_DELTA;
      this.committedHandlesBodyVolume = false;
      this.hasCommittedTraits = false;
      updateRigRelocationState(this.hips, 'neutral');
    }
    if (this.hasCommittedTraits) {
      this.applyCommittedRestRelocation();
      return;
    }
    for (const bone of this.bones.values()) bone.restore();
    this.bindSkin();
    this.hips.updateWorldMatrix(true, true);
    this.syncHair({});
    this.syncHead({}, ZERO_FACE_ELLIPSOID_DELTA);
    this.vrmSolver?.refreshRestPose();
    updateRigRelocationState(this.hips, 'neutral');
  }
}
