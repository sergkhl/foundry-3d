import { Matrix4, Object3D, Quaternion, Vector3 } from 'three/webgpu';
import { clamp01 } from './arkitNames.ts';

/** Canonical Foundry 3D VRM-Core humanoid bone names (aligned with contracts/humanoid-rig-v1.schema.json). */
export const VRM_CORE_BONES = Object.freeze([
  'root',
  'hips',
  'spine',
  'chest',
  'upperChest',
  'neck',
  'head',
  'jaw',
  'leftEye',
  'rightEye',
  'leftShoulder',
  'leftUpperArm',
  'leftLowerArm',
  'leftHand',
  'leftThumbMetacarpal',
  'leftThumbProximal',
  'leftThumbDistal',
  'leftIndexProximal',
  'leftIndexIntermediate',
  'leftIndexDistal',
  'leftMiddleProximal',
  'leftMiddleIntermediate',
  'leftMiddleDistal',
  'leftRingProximal',
  'leftRingIntermediate',
  'leftRingDistal',
  'leftLittleProximal',
  'leftLittleIntermediate',
  'leftLittleDistal',
  'rightShoulder',
  'rightUpperArm',
  'rightLowerArm',
  'rightHand',
  'rightThumbMetacarpal',
  'rightThumbProximal',
  'rightThumbDistal',
  'rightIndexProximal',
  'rightIndexIntermediate',
  'rightIndexDistal',
  'rightMiddleProximal',
  'rightMiddleIntermediate',
  'rightMiddleDistal',
  'rightRingProximal',
  'rightRingIntermediate',
  'rightRingDistal',
  'rightLittleProximal',
  'rightLittleIntermediate',
  'rightLittleDistal',
  'leftUpperLeg',
  'leftLowerLeg',
  'leftFoot',
  'leftToes',
  'rightUpperLeg',
  'rightLowerLeg',
  'rightFoot',
  'rightToes',
] as const);

export type VrmCoreBoneName = (typeof VRM_CORE_BONES)[number];

const CANONICAL_HUMANOID_NAMES: ReadonlySet<string> = new Set<string>(VRM_CORE_BONES);

/**
 * Validate and return a canonical VRM-Core humanoid bone name, or `undefined` if non-canonical.
 */
export function resolveHumanoidBone(name: string): VrmCoreBoneName | undefined {
  if (!name) return undefined;
  return CANONICAL_HUMANOID_NAMES.has(name) ? (name as VrmCoreBoneName) : undefined;
}

/** Look up a bone in a map or record by canonical VRM-Core humanoid bone name. */
export function findHumanoidBone<T extends Object3D>(
  bones: ReadonlyMap<string, T> | Readonly<Record<string, T>>,
  name: string,
): T | undefined {
  const canonical = resolveHumanoidBone(name);
  if (!canonical) return undefined;
  return bones instanceof Map ? bones.get(canonical) : (bones as Readonly<Record<string, T>>)[canonical];
}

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

const DEG_TO_RAD = Math.PI / 180;
export const DEFAULT_CONED_LOOK_AT_OPTIONS: Readonly<Required<ConedLookAtOptions>> = Object.freeze({
  maxYawRad: 42 * DEG_TO_RAD,
  maxPitchRad: 22 * DEG_TO_RAD,
  coneFullRad: 60 * DEG_TO_RAD,
  coneFadeRad: 80 * DEG_TO_RAD,
});

/**
 * Compute clamped head look-at yaw/pitch from a character-local target direction (+Z forward,
 * +X left, +Y up) with a smooth Hermite ramp-out across `[coneFullRad, coneFadeRad]` and
 * exact zero weight behind `coneFadeRad`, eliminating `+-180 deg` rear-crossing snaps.
 */
export function computeConedLookAt(
  localDir: { readonly x: number; readonly y: number; readonly z: number },
  opts?: ConedLookAtOptions,
): ConedLookAtResult {
  const { x, y, z } = localDir;
  const len = Math.hypot(x, y, z);
  if (!Number.isFinite(len) || len < 1e-8) return { yaw: 0, pitch: 0, weight: 0 };
  const maxYaw = Math.max(0, Number.isFinite(opts?.maxYawRad) ? opts!.maxYawRad! : DEFAULT_CONED_LOOK_AT_OPTIONS.maxYawRad);
  const maxPitch = Math.max(0, Number.isFinite(opts?.maxPitchRad) ? opts!.maxPitchRad! : DEFAULT_CONED_LOOK_AT_OPTIONS.maxPitchRad);
  const coneFull = Math.max(0, Number.isFinite(opts?.coneFullRad) ? opts!.coneFullRad! : DEFAULT_CONED_LOOK_AT_OPTIONS.coneFullRad);
  const coneFade = Math.max(coneFull, Number.isFinite(opts?.coneFadeRad) ? opts!.coneFadeRad! : DEFAULT_CONED_LOOK_AT_OPTIONS.coneFadeRad);

  const cosAngle = Math.max(-1, Math.min(1, z / len));
  const angle = Math.acos(cosAngle);
  if (angle >= coneFade) return { yaw: 0, pitch: 0, weight: 0 };

  let weight = 1;
  if (angle > coneFull && coneFade > coneFull) {
    const t = (angle - coneFull) / (coneFade - coneFull);
    weight = 1 - t * t * (3 - 2 * t);
  }
  const rawYaw = Math.atan2(x, z);
  const rawPitch = -Math.atan2(y, Math.hypot(x, z));
  const clampedYaw = Math.max(-maxYaw, Math.min(maxYaw, rawYaw));
  const clampedPitch = Math.max(-maxPitch, Math.min(maxPitch, rawPitch));
  return { yaw: clampedYaw * weight, pitch: clampedPitch * weight, weight };
}

export interface VrmSpringBoneConeLimit {
  rotation?: readonly [number, number, number, number];
  angle: number;
}

export interface VrmSpringBoneHingeLimit {
  rotation?: readonly [number, number, number, number];
  angle: number;
}

export interface VrmSpringBoneSphericalLimit {
  rotation?: readonly [number, number, number, number];
  pitch: readonly [number, number];
  yaw: readonly [number, number];
}

export interface VrmSpringBoneLimit {
  cone?: VrmSpringBoneConeLimit;
  hinge?: VrmSpringBoneHingeLimit;
  spherical?: VrmSpringBoneSphericalLimit;
}

export interface VrmSpringBoneLimitExtension {
  specVersion?: string;
  limit?: VrmSpringBoneLimit;
}

type Axis = 'X' | 'Y' | 'Z';
type Roll = { source: number; rollAxis: Axis; weight?: number };
type Joint = {
  node: number; hitRadius?: number; stiffness?: number; gravityDir?: readonly number[];
  gravityPower?: number; dragForce?: number;
  extensions?: { VRMC_springBone_limit?: VrmSpringBoneLimitExtension; [key: string]: unknown };
};
type Sphere = { offset?: readonly number[]; radius?: number };
type VrmExtension = { specVersion?: string; [key: string]: unknown };
interface SpringExtension extends VrmExtension {
  colliders?: readonly { node: number; shape: { sphere?: Sphere; capsule?: Sphere & { tail: readonly number[] } } }[];
  colliderGroups?: readonly { name?: string; colliders: readonly number[] }[];
  springs?: readonly { name?: string; joints: readonly Joint[]; center?: number; colliderGroups?: readonly number[] }[];
}
interface Extensions {
  [name: string]: unknown;
  VRMC_vrm?: VrmExtension & { humanoid?: { humanBones?: Record<string, { node: number }> } };
  VRMC_node_constraint?: VrmExtension & { constraint?: { roll?: Roll } };
  VRMC_springBone?: SpringExtension;
}

/** GLTFLoader result or a scene with gltfExtensions in userData and indexed nodes. */
export interface VrmCoreSource {
  scene: Object3D;
  parser?: {
    json?: {
      nodes?: readonly { name?: string; extensions?: Extensions; [key: string]: unknown }[];
      extensions?: Extensions;
      [key: string]: unknown;
    };
    associations?: { get(node: Object3D): { nodes?: number } | undefined };
  };
  nodes?: readonly Object3D[];
  userData?: Record<string, unknown>;
}

function extensions(data?: Record<string, unknown>): Extensions {
  return (data?.gltfExtensions ?? data?.extensions ?? data ?? {}) as Extensions;
}

// A mounted groom has its own glTF index space even after reparenting its bones.
function indexSource(input: VrmCoreSource | Object3D) {
  const source: VrmCoreSource = 'scene' in input ? input : { scene: input };
  const { scene, parser } = source;
  const json = parser?.json;
  const root = { ...extensions(scene.userData), ...extensions(source.userData), ...json?.extensions };
  const nodes = new Map<number, Object3D>();
  source.nodes?.forEach((node, i) => {
    if (node) nodes.set(i, node);
  });
  scene.traverse(node => {
    const i = parser?.associations?.get(node)?.nodes ?? node.userData.gltfNodeIndex ?? node.userData.nodeIndex;
    if (Number.isInteger(i) && !nodes.has(i)) nodes.set(i, node);
  });
  json?.nodes?.forEach(({ name }, i) => {
    const node = !nodes.has(i) && name && scene.getObjectByName(name);
    if (node) nodes.set(i, node);
  });
  const resolve = (index: number) => {
    const node = nodes.get(index);
    if (!node) throw new RangeError('Unresolved VRM node ' + index);
    return node;
  };
  return { scene, json, root, nodes, resolve };
}

const axes = { X: new Vector3(1, 0, 0), Y: new Vector3(0, 1, 0), Z: new Vector3(0, 0, 1) };
const epsilon = 1e-12;

/** Remove swing by projecting the imaginary part onto the local roll axis. */
export function extractRollTwist(delta: Quaternion, axis: Axis, out = new Quaternion()): Quaternion {
  const v = axes[axis];
  if (!v) throw new RangeError('Invalid VRM roll axis');
  const dot = v.x * delta.x + v.y * delta.y + v.z * delta.z;
  if (dot * dot + delta.w * delta.w < epsilon) return out.identity();
  return out.set(v.x * dot, v.y * dot, v.z * dot, delta.w).normalize();
}

interface Collider {
  node: Object3D;
  offset: Vector3;
  tail?: Vector3;
  radius: number;
  shape: Sphere & { tail?: readonly number[] };
  child?: Object3D;
  bindAxis?: Vector3;
}

// Keep capsule endpoints at the same fraction of a length-edited segment.
// Radial scale and head scale are already applied by matrixWorld in pushOut.
function refreshCollider(c: Collider): void {
  const { shape, child, bindAxis } = c;
  c.radius = Math.max(0, shape.radius ?? 0);
  c.offset.fromArray(shape.offset ?? [0, 0, 0]);
  if (shape.tail) c.tail!.fromArray(shape.tail);
  if (!Number.isFinite(c.radius + c.offset.lengthSq() + (c.tail?.lengthSq() ?? 0))) {
    throw new RangeError('Invalid VRM spring collider');
  }
  if (child && bindAxis && bindAxis.lengthSq() > epsilon) {
    const change = c.node.worldToLocal(child.getWorldPosition(new Vector3())).sub(bindAxis);
    c.offset.addScaledVector(change, c.offset.dot(bindAxis) / bindAxis.lengthSq());
    if (c.tail) c.tail.addScaledVector(change, c.tail.dot(bindAxis) / bindAxis.lengthSq());
  }
}

interface RollConstraint {
  src: Object3D; dst: Object3D; axis: Axis; weight: number;
  rest: Quaternion; inv: Quaternion; fromSrc: Quaternion; last: Quaternion;
}

type ParsedSpringLimit =
  | {
    kind: 'cone';
    rotation: Quaternion;
    basis: Quaternion;
    invBasis: Quaternion;
    angle: number;
    cosAngle: number;
    sinAngle: number;
  }
  | {
    kind: 'hinge';
    rotation: Quaternion;
    basis: Quaternion;
    invBasis: Quaternion;
    angle: number;
  }
  | {
    kind: 'spherical';
    rotation: Quaternion;
    basis: Quaternion;
    invBasis: Quaternion;
    pitchMin: number;
    pitchMax: number;
    yawMin: number;
    yawMax: number;
  };

function parseLimitRotation(raw?: readonly number[]): Quaternion {
  if (raw === undefined) return new Quaternion();
  if (
    raw.length !== 4 ||
    !Number.isFinite(raw[0]) || !Number.isFinite(raw[1]) ||
    !Number.isFinite(raw[2]) || !Number.isFinite(raw[3])
  ) {
    throw new RangeError('Invalid VRMC_springBone_limit rotation quaternion');
  }
  const lenSq = raw[0]! * raw[0]! + raw[1]! * raw[1]! + raw[2]! * raw[2]! + raw[3]! * raw[3]!;
  if (lenSq < epsilon) throw new RangeError('Zero-length VRMC_springBone_limit rotation quaternion');
  return new Quaternion(raw[0]!, raw[1]!, raw[2]!, raw[3]!).normalize();
}

function updateLimitBasis(limit: ParsedSpringLimit, restLocalDir: Vector3): void {
  // Align limit +Y with the bone's rest local axis so identity rotation centers on restLocalDir.
  const dot = axes.Y.dot(restLocalDir);
  if (dot < -1 + 1e-6) {
    limit.basis.setFromAxisAngle(axes.X, Math.PI);
  } else {
    limit.basis.setFromUnitVectors(axes.Y, restLocalDir);
  }
  limit.basis.multiply(limit.rotation).normalize();
  limit.invBasis.copy(limit.basis).invert();
}

function parseSpringLimit(
  ext: VrmSpringBoneLimitExtension | undefined,
  restLocalDir: Vector3,
): ParsedSpringLimit | undefined {
  const limit = ext?.limit;
  if (!limit) return undefined;
  let parsed: ParsedSpringLimit;
  if (limit.cone) {
    const angle = limit.cone.angle;
    if (typeof angle !== 'number' || !Number.isFinite(angle) || angle < 0 || angle > Math.PI) {
      throw new RangeError('Invalid VRMC_springBone_limit cone angle');
    }
    parsed = {
      kind: 'cone',
      rotation: parseLimitRotation(limit.cone.rotation),
      basis: new Quaternion(),
      invBasis: new Quaternion(),
      angle,
      cosAngle: Math.cos(angle),
      sinAngle: Math.sin(angle),
    };
  } else if (limit.hinge) {
    const angle = limit.hinge.angle;
    if (typeof angle !== 'number' || !Number.isFinite(angle) || angle < 0 || angle > Math.PI) {
      throw new RangeError('Invalid VRMC_springBone_limit hinge angle');
    }
    parsed = {
      kind: 'hinge',
      rotation: parseLimitRotation(limit.hinge.rotation),
      basis: new Quaternion(),
      invBasis: new Quaternion(),
      angle,
    };
  } else if (limit.spherical) {
    const { pitch, yaw } = limit.spherical;
    if (
      !Array.isArray(pitch) || pitch.length !== 2 || !Array.isArray(yaw) || yaw.length !== 2 ||
      !Number.isFinite(pitch[0]) || !Number.isFinite(pitch[1]) ||
      !Number.isFinite(yaw[0]) || !Number.isFinite(yaw[1]) ||
      pitch[0]! < -Math.PI || pitch[1]! > Math.PI || pitch[0]! > pitch[1]! ||
      yaw[0]! < -Math.PI || yaw[1]! > Math.PI || yaw[0]! > yaw[1]!
    ) {
      throw new RangeError('Invalid VRMC_springBone_limit spherical pitch/yaw bounds');
    }
    parsed = {
      kind: 'spherical',
      rotation: parseLimitRotation(limit.spherical.rotation),
      basis: new Quaternion(),
      invBasis: new Quaternion(),
      pitchMin: pitch[0]!,
      pitchMax: pitch[1]!,
      yawMin: yaw[0]!,
      yawMax: yaw[1]!,
    };
  } else {
    throw new RangeError('VRMC_springBone_limit requires cone, hinge, or spherical limit');
  }
  updateLimitBasis(parsed, restLocalDir);
  return parsed;
}

function wrapAnglePi(rad: number): number {
  let a = rad;
  while (a > Math.PI) a -= 2 * Math.PI;
  while (a < -Math.PI) a += 2 * Math.PI;
  return a;
}

interface Segment {
  node: Object3D;
  tip: Object3D;
  center?: Object3D;
  colliders: Collider[];
  rest: Quaternion;
  last: Quaternion;
  localTip: Vector3;
  restLocalDir: Vector3;
  limit?: ParsedSpringLimit;
  current: Vector3;
  previous: Vector3;
  gravity: Vector3;
  stiffness: number;
  inertia: number;
  hitRadius: number;
}

function snapshot(node: Object3D) {
  return { position: node.position.clone(), quaternion: node.quaternion.clone(), scale: node.scale.clone() };
}

/** Construct at rest, before playing animation. Only procedural destinations are written in live mode. */
export class VrmCoreSolver {
  readonly humanoidBones: Readonly<Record<string, Object3D>>;
  readonly fixedDt: number;
  private readonly rolls: RollConstraint[] = [];
  private readonly segments: Segment[] = [];
  private readonly poses = new Map<Object3D, ReturnType<typeof snapshot>>();
  private readonly scene: Object3D;
  private accumulator = 0;
  private readonly origin = new Vector3();
  private readonly direction = new Vector3();
  private readonly predicted = new Vector3();
  private readonly delta = new Vector3();
  private readonly closest = new Vector3();
  private readonly line = new Vector3();
  private readonly localDir = new Vector3();
  private readonly worldDir = new Vector3();
  private readonly rotation = new Quaternion();
  private readonly inverse = new Matrix4();

  constructor(input: VrmCoreSource | Object3D, options: { fixedHz?: number } = {}) {
    const { scene, json, root, nodes, resolve } = indexSource(input);
    this.scene = scene;
    const hz = options.fixedHz ?? 60;
    this.fixedDt = 1 / (Number.isFinite(hz) ? Math.max(60, Math.min(90, hz)) : 60);
    scene.traverse(node => this.poses.set(node, snapshot(node)));
    const bones = root.VRMC_vrm?.humanoid?.humanBones ?? {};
    this.humanoidBones = Object.fromEntries(Object.entries(bones).map(([k, v]) => [k, resolve(v.node)]));

    // A source may itself be constrained. Resolve it before its dependants.
    const visiting = new Set<number>(), done = new Set<number>();
    const addRoll = (i: number) => {
      if (done.has(i)) return;
      if (visiting.has(i)) throw new Error('Cyclic VRM roll dependency');
      const dst = resolve(i);
      const ext = json?.nodes?.[i]?.extensions?.VRMC_node_constraint ?? extensions(dst.userData).VRMC_node_constraint;
      const roll = ext?.constraint?.roll;
      if (!roll) return;
      visiting.add(i);
      addRoll(roll.source);
      const src = resolve(roll.source);
      const rest = dst.quaternion.clone(), inv = rest.clone().invert();
      const fromSrc = src.quaternion.clone().invert().multiply(rest);
      const weight = clamp01(roll.weight ?? 1);
      this.rolls.push({ src, dst, axis: roll.rollAxis, weight, rest, inv, fromSrc, last: rest.clone() });
      visiting.delete(i);
      done.add(i);
    };
    for (const i of nodes.keys()) addRoll(i);
    this.segments.push(...this.bindSprings(root.VRMC_springBone, resolve));
    this.reset();
  }

  private applyRolls(): void {
    for (const r of this.rolls) {
      const q = this.rotation.copy(r.inv).multiply(r.src.quaternion).multiply(r.fromSrc);
      extractRollTwist(q, r.axis, q).premultiply(r.rest);
      r.dst.quaternion.copy(r.rest).slerp(q, r.weight);
      r.last.copy(r.dst.quaternion);
      r.dst.updateMatrix();
    }
  }

  private bindSprings(spring: SpringExtension | undefined, resolve: (i: number) => Object3D): Segment[] {
    const segments: Segment[] = [];
    const continuations = new Map<Object3D, Object3D>();
    for (const [name, child] of Object.entries(this.humanoidBones)) {
      if (child.parent && /^(spine|chest|upperChest|neck|head|(left|right)(UpperArm|LowerArm|Hand|LowerLeg|Foot|Toes))$/.test(name)) {
        continuations.set(child.parent, child);
      }
    }
    const colliders = (spring?.colliders ?? []).map(({ node, shape }): Collider => {
      const c = shape.capsule ?? shape.sphere;
      if (!c) throw new Error('Expected VRM sphere or capsule');
      const anchor = resolve(node), child = continuations.get(anchor);
      const collider: Collider = {
        node: anchor, shape: c, radius: 0, offset: new Vector3(), tail: shape.capsule && new Vector3(),
        child, bindAxis: child && anchor.worldToLocal(child.getWorldPosition(new Vector3())),
      };
      refreshCollider(collider);
      return collider;
    });
    for (const chain of spring?.springs ?? []) {
      const center = chain.center === undefined ? undefined : resolve(chain.center);
      const contacts = (chain.colliderGroups ?? []).flatMap(i => {
        const group = spring?.colliderGroups?.[i];
        if (!group) throw new RangeError('Missing VRM collider group ' + i);
        return group.colliders.map(j => {
          if (!colliders[j]) throw new RangeError('Missing VRM collider ' + j);
          return colliders[j];
        });
      });
      for (let i = 0; i < chain.joints.length - 1; i++) {
        const j = chain.joints[i]!, node = resolve(j.node), tip = resolve(chain.joints[i + 1]!.node);
        if (node === tip || !node.getObjectById(tip.id)) throw new Error('Spring tip must descend from joint');
        const localTip = node.worldToLocal(tip.getWorldPosition(new Vector3()));
        if (localTip.lengthSq() < epsilon) continue;
        const restLocalDir = localTip.clone().normalize();
        const limit = parseSpringLimit(j.extensions?.VRMC_springBone_limit, restLocalDir);
        segments.push({
          node, tip, center, colliders: contacts, rest: node.quaternion.clone(), last: node.quaternion.clone(),
          localTip, restLocalDir, limit,
          current: new Vector3(), previous: new Vector3(), stiffness: j.stiffness ?? 1,
          gravity: new Vector3().fromArray(j.gravityDir ?? [0, -1, 0]).normalize().multiplyScalar(j.gravityPower ?? 0),
          inertia: 1 - clamp01(j.dragForce ?? 0.5), hitRadius: j.hitRadius ?? 0,
        });
      }
    }
    return segments;
  }

  /** Attach removable VRMC_springBone chains without resetting other chains' inertia. */
  registerSpringChains(input: VrmCoreSource | Object3D): () => void {
    const { root, resolve } = indexSource(input);
    const added = this.bindSprings(root.VRMC_springBone, resolve);
    if (added.some(s => this.segments.some(existing => existing.node === s.node))) {
      throw new Error('Spring joint is already registered');
    }
    const owned = new Set<Object3D>();
    for (const s of added) {
      for (const node of [s.node, s.tip]) if (!this.poses.has(node)) {
        this.poses.set(node, snapshot(node));
        owned.add(node);
      }
      this.resetInertia(s);
    }
    this.segments.push(...added);
    return () => {
      for (const s of added) {
        const i = this.segments.indexOf(s);
        if (i < 0) continue;
        this.segments.splice(i, 1);
        s.node.quaternion.copy(s.rest);
        s.node.updateMatrix();
      }
      for (const node of owned) this.poses.delete(node);
      owned.clear();
    };
  }

  /**
   * Register removable VRMC_springBone hair chains mounted on a head/anchor bone so
   * `refreshRestPose()` also updates them after body proportion edits. Returns an
   * unregister callback, or undefined when the groom defines no spring chains.
   */
  registerHairSprings(source: VrmCoreSource | Object3D, anchor?: Object3D): (() => void) | undefined {
    const src: VrmCoreSource = 'scene' in source ? source : { scene: source };
    const sceneRoot = anchor ?? this.humanoidBones.head ?? src.scene;
    const rootExt: Extensions = {
      ...extensions(src.scene.userData),
      ...extensions(src.userData),
      ...src.parser?.json?.extensions,
    };
    if (!rootExt.VRMC_springBone?.springs?.length) return undefined;
    const mergedNodes: Object3D[] = src.nodes ? [...src.nodes] : [];
    const seen = new Set<number>();
    mergedNodes.forEach((node, i) => {
      if (node) seen.add(i);
    });
    const collect = (rootObj: Object3D) => {
      rootObj.traverse(node => {
        const i = src.parser?.associations?.get(node)?.nodes
          ?? node.userData.gltfNodeIndex
          ?? node.userData.nodeIndex;
        if (Number.isInteger(i) && !seen.has(i)) {
          mergedNodes[i] = node;
          seen.add(i);
        }
      });
    };
    collect(sceneRoot);
    if (src.scene !== sceneRoot) collect(src.scene);
    return this.registerSpringChains({
      scene: sceneRoot,
      parser: src.parser,
      nodes: mergedNodes.length ? mergedNodes : undefined,
      userData: { gltfExtensions: rootExt },
    });
  }

  /** Call in the edited primary rest pose. Discard the last simulated rotations
   * before measuring tips, so repeated edits cannot bake inertia into the rig. */
  refreshRestPose(): void {
    for (const r of this.rolls) {
      if (r.dst.quaternion.equals(r.last)) r.dst.quaternion.copy(r.rest);
      r.rest.copy(r.dst.quaternion);
      r.inv.copy(r.rest).invert();
      r.fromSrc.copy(r.src.quaternion).invert().multiply(r.rest);
    }
    for (const s of this.segments) {
      if (s.node.quaternion.equals(s.last)) s.node.quaternion.copy(s.rest);
      s.rest.copy(s.node.quaternion);
    }
    for (const [node, pose] of this.poses) {
      pose.position.copy(node.position);
      pose.scale.copy(node.scale);
      pose.quaternion.copy(node.quaternion);
      node.updateMatrix();
    }
    this.scene.updateWorldMatrix(true, true);
    const contacts = new Set<Collider>();
    for (const s of this.segments) {
      s.node.worldToLocal(s.tip.getWorldPosition(s.localTip));
      if (s.localTip.lengthSq() >= epsilon) {
        s.restLocalDir.copy(s.localTip).normalize();
        if (s.limit) updateLimitBasis(s.limit, s.restLocalDir);
      }
      for (const c of s.colliders) contacts.add(c);
    }
    for (const c of contacts) refreshCollider(c);
    this.reset();
  }

  private resetInertia(s: Segment): void {
    s.tip.getWorldPosition(s.current);
    s.center?.worldToLocal(s.current);
    s.previous.copy(s.current);
  }

  /** Reset spring inertia around the current primary pose. */
  reset(): void {
    this.accumulator = 0;
    this.applyRolls();
    for (const s of this.segments) {
      s.node.quaternion.copy(s.rest);
      s.last.copy(s.rest);
      s.node.updateMatrix();
    }
    for (const s of this.segments) this.resetInertia(s);
    this.scene.updateWorldMatrix(true, true);
  }

  /** Live clock. A long tab suspension contributes at most 100 ms. */
  step(dt: number): void {
    this.applyRolls();
    if (Number.isFinite(dt)) this.accumulator += Math.min(0.1, Math.max(0, dt));
    while (this.accumulator + epsilon >= this.fixedDt) {
      this.integrate(this.fixedDt);
      this.accumulator -= this.fixedDt;
    }
    this.scene.updateWorldMatrix(true, true);
  }

  /** Replay from a known rest pose, sampling absolute pose keys including the fractional endpoint. */
  evaluateAtTime(tSec: number, samplePoseAt: (seconds: number) => void): void {
    if (!Number.isFinite(tSec) || tSec < 0) throw new RangeError('Invalid scrub time');
    for (const [node, pose] of this.poses) {
      node.position.copy(pose.position);
      node.quaternion.copy(pose.quaternion);
      node.scale.copy(pose.scale);
      node.updateMatrix();
    }
    samplePoseAt(0);
    this.reset();
    const ticks = Math.floor(tSec / this.fixedDt + epsilon);
    for (let tick = 1; tick <= ticks; tick++) {
      samplePoseAt(tick * this.fixedDt);
      this.applyRolls();
      this.integrate(this.fixedDt);
    }
    const remainder = tSec - ticks * this.fixedDt;
    if (remainder > epsilon) {
      samplePoseAt(tSec);
      this.applyRolls();
      this.integrate(remainder);
    }
    this.scene.updateWorldMatrix(true, true);
  }

  private integrate(dt: number): void {
    const { origin, direction, predicted, delta } = this;
    for (const s of this.segments) {
      const { node, center, localTip, current, previous } = s;
      node.quaternion.copy(s.rest);
      node.updateMatrix();
      node.getWorldPosition(origin);
      direction.copy(localTip).applyMatrix4(node.matrixWorld).sub(origin);
      const length = direction.length();
      if (length < epsilon) continue;
      direction.divideScalar(length);

      // Inertia in center space, stiffness and gravity in world space.
      predicted.copy(current).addScaledVector(delta.subVectors(current, previous), s.inertia * dt / this.fixedDt);
      center?.localToWorld(predicted);
      predicted.addScaledVector(direction, s.stiffness * dt).addScaledVector(s.gravity, dt).sub(origin);
      if (predicted.lengthSq() < epsilon) predicted.copy(direction);
      predicted.setLength(length).add(origin);
      const hitRadius = s.hitRadius * node.matrixWorld.getMaxScaleOnAxis();
      for (let pass = 0; pass < 6 && s.colliders.length; pass++) {
        let touched = false;
        for (const c of s.colliders) if (this.pushOut(c, hitRadius, length)) touched = true;
        if (!touched) break;
      }
      this.inverse.copy(node.matrixWorld).invert();
      if (s.limit) {
        this.localDir.copy(predicted).applyMatrix4(this.inverse);
        if (this.localDir.lengthSq() < epsilon) this.localDir.copy(s.restLocalDir);
        else this.localDir.normalize();
        this.clampLimit(s.limit, this.localDir);
        this.worldDir.copy(this.localDir).transformDirection(node.matrixWorld);
        predicted.copy(origin).addScaledVector(this.worldDir, length);
      }
      previous.copy(current);
      current.copy(predicted);
      center?.worldToLocal(current);
      predicted.applyMatrix4(this.inverse).normalize();
      this.rotation.setFromUnitVectors(direction.copy(s.restLocalDir), predicted);
      node.quaternion.multiply(this.rotation);
      s.last.copy(node.quaternion);
      node.updateMatrix();
    }
  }

  /** Clamp a unit direction in the joint's rest local frame against VRMC_springBone_limit (zero allocations). */
  private clampLimit(limit: ParsedSpringLimit, localDir: Vector3): void {
    localDir.applyQuaternion(limit.invBasis);
    const ux = localDir.x, uy = localDir.y, uz = localDir.z;
    if (limit.kind === 'cone') {
      if (uy < limit.cosAngle) {
        if (limit.angle <= 1e-8) {
          localDir.set(0, 1, 0);
        } else {
          const r = Math.hypot(ux, uz);
          if (r < 1e-12) {
            localDir.set(limit.sinAngle, limit.cosAngle, 0);
          } else {
            const scale = limit.sinAngle / r;
            localDir.set(ux * scale, limit.cosAngle, uz * scale);
          }
        }
      }
    } else if (limit.kind === 'hinge') {
      // Swing in the XY plane around the Z hinge axis, clamped to [-angle, +angle] from +Y.
      const r = Math.hypot(ux, uy);
      if (r < 1e-12) {
        localDir.set(0, 1, 0);
      } else {
        const theta = Math.atan2(ux, uy);
        const clamped = Math.max(-limit.angle, Math.min(limit.angle, theta));
        localDir.set(Math.sin(clamped), Math.cos(clamped), 0);
      }
    } else {
      // Spherical pitch (YZ around X) and yaw (lateral angle away from YZ) around +Y neutral.
      const pitch = Math.atan2(uz, uy);
      const yaw = Math.atan2(ux, Math.hypot(uy, uz));
      const p1 = Math.max(limit.pitchMin, Math.min(limit.pitchMax, pitch));
      const y1 = Math.max(limit.yawMin, Math.min(limit.yawMax, yaw));
      const cy1 = Math.cos(y1);
      let bx = Math.sin(y1), by = cy1 * Math.cos(p1), bz = cy1 * Math.sin(p1);
      if (limit.yawMin < -Math.PI * 0.5 || limit.yawMax > Math.PI * 0.5) {
        const p2 = Math.max(limit.pitchMin, Math.min(limit.pitchMax, wrapAnglePi(pitch + Math.PI)));
        const altYaw = yaw >= 0 ? Math.PI - yaw : -Math.PI - yaw;
        const y2 = Math.max(limit.yawMin, Math.min(limit.yawMax, altYaw));
        const cy2 = Math.cos(y2);
        const ax = Math.sin(y2), ay = cy2 * Math.cos(p2), az = cy2 * Math.sin(p2);
        if (ax * ux + ay * uy + az * uz > bx * ux + by * uy + bz * uz) {
          bx = ax;
          by = ay;
          bz = az;
        }
      }
      localDir.set(bx, by, bz);
    }
    localDir.applyQuaternion(limit.basis).normalize();
  }

  /** Intersect the fixed-length bone sphere with the contact sphere at the closest capsule point. */
  private pushOut(c: Collider, hitRadius: number, length: number): boolean {
    const { closest, line, predicted, origin, delta } = this;
    c.node.localToWorld(closest.copy(c.offset));
    const radius = hitRadius + c.radius * c.node.matrixWorld.getMaxScaleOnAxis();
    line.set(0, 0, 0);
    if (c.tail) {
      line.copy(c.tail).applyMatrix4(c.node.matrixWorld).sub(closest);
      const t = delta.subVectors(predicted, closest).dot(line) / line.lengthSq();
      closest.addScaledVector(line, clamp01(t));
    }
    if (predicted.distanceToSquared(closest) >= radius * radius - epsilon) return false;
    closest.sub(origin);
    const distance = closest.length();
    if (distance < epsilon) return false;
    closest.divideScalar(distance);
    const axial = Math.max(-length, Math.min(length,
      (length * length + distance * distance - radius * radius) / (2 * distance)));
    delta.subVectors(predicted, origin);
    delta.addScaledVector(closest, -delta.dot(closest));
    // A tip on the collider axis has no preferred escape direction.
    if (delta.lengthSq() < epsilon) delta.crossVectors(closest, line);
    if (delta.lengthSq() < epsilon) delta.crossVectors(closest, Math.abs(closest.x) < 0.9 ? axes.X : axes.Y);
    predicted.copy(origin).addScaledVector(closest, axial)
      .addScaledVector(delta.normalize(), Math.sqrt(Math.max(0, length * length - axial * axial)));
    return true;
  }
}
