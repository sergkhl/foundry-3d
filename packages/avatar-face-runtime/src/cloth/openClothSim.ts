import {
  AttachedBindMode, Box3, BufferAttribute, DynamicDrawUsage, Matrix4, Sphere, Vector3,
  type BufferGeometry, type Mesh, type SkinnedMesh,
} from 'three/webgpu';
import { buildBoneConvexHulls, type BoneConvexHullSet, type BoneHullOptions } from './convexHullCollider.ts';

export function shouldEnableOpenClothSim(
  tier: 'mobile' | 'standard' | 'desktop-ultra' | 'ultra', optIn: boolean,
): boolean {
  return optIn === true && (tier === 'desktop-ultra' || tier === 'ultra');
}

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

function nonnegative(value: number): number {
  if (!Number.isFinite(value) || value < 0) throw new RangeError('Expected a finite nonnegative cloth parameter');
  return value;
}

function unit(value: number): number {
  if (!(value >= 0 && value <= 1)) throw new RangeError('Expected a cloth weight in [0, 1]');
  return value;
}

function passes(value: number): number {
  if (!Number.isSafeInteger(value) || value < 1) throw new RangeError('Expected a positive integer pass count');
  return value;
}

function usableTransform(matrix: Matrix4): boolean {
  const e = matrix.elements, det = matrix.determinantAffine();
  return Math.abs(det) > 1e-18 && Number.isFinite(det + e[12] + e[13] + e[14]);
}

function pinWeights(geometry: BufferGeometry, bind: Float32Array, options: OpenClothSimOptions): Float32Array {
  const n = bind.length / 3, result = new Float32Array(n).fill(1);
  const color = geometry.getAttribute('color'), uv = geometry.getAttribute('uv');
  const { pinColorChannel: channel, pinUvVThreshold: v, pinMask, pinWeightFn } = options;
  if (channel !== undefined && (!color || color.itemSize <= channel || color.count !== n)) {
    throw new Error('Missing pin color channel');
  }
  if (v !== undefined && (!uv || uv.itemSize < 2 || uv.count !== n || !Number.isFinite(v))) {
    throw new Error('Expected UVs and a finite V threshold');
  }
  if (pinMask && pinMask.length !== n) throw new RangeError('Expected one pin mask flag per particle');
  const p = new Vector3();
  for (let i = 0; i < n; i++) {
    if (pinMask?.[i] || (v !== undefined && uv.getY(i) >= v)) {
      result[i] = 0;
      continue;
    }
    const weight = channel === undefined ? 1 : unit(color.getComponent(i, channel));
    result[i] = pinWeightFn ? Math.min(weight, unit(pinWeightFn(i, p.fromArray(bind, 3 * i)))) : weight;
  }
  if (options.pinnedIndices) {
    for (const i of options.pinnedIndices) {
      if (!Number.isInteger(i) || i < 0 || i >= n) throw new RangeError('Invalid pinned vertex index');
      result[i] = 0;
    }
  }
  return result;
}

function offset(p: Float32Array, i: number, v: Vector3, scale: number): void {
  p[i]! += v.x * scale;
  p[i + 1]! += v.y * scale;
  p[i + 2]! += v.z * scale;
}

/** One edge per undirected pair and one four-particle hinge per interior edge. */
class Constraints {
  readonly triangles: Uint32Array;
  readonly edges: Uint32Array;
  readonly hinges: Uint32Array;
  readonly restLengths: Float32Array;
  readonly restAngles: Float32Array;
  readonly stretchLambda: Float32Array;
  readonly bendLambda: Float32Array;
  stretchAlpha = 0;
  bendAlpha = 0;
  private readonly origin = new Vector3();
  private readonly edge = new Vector3();
  private readonly r = new Vector3();
  private readonly s = new Vector3();
  private readonly ga = new Vector3();
  private readonly gb = new Vector3();
  private readonly gc = new Vector3();
  private readonly gd = new Vector3();
  private angle = 0;

  constructor(geometry: BufferGeometry, rest: Float32Array) {
    const n = rest.length / 3, index = geometry.index;
    const count = index?.count ?? n;
    if (!count || count % 3) throw new RangeError('Cloth requires complete triangles');
    this.triangles = new Uint32Array(count);
    const opposite = new Map<number, number>(), edges: number[] = [], hinges: number[] = [];
    for (let i = 0; i < count; i++) {
      const id = index ? index.getX(i) : i;
      if (!Number.isInteger(id) || id < 0 || id >= n) throw new RangeError('Invalid cloth triangle index');
      this.triangles[i] = id;
    }
    for (let i = 0; i < count; i += 3) {
      for (let j = 0; j < 3; j++) {
        const x = this.triangles[i + j]!, y = this.triangles[i + (j + 1) % 3]!;
        const a = Math.min(x, y), b = Math.max(x, y), c = this.triangles[i + (j + 2) % 3]!;
        if (a === b || a === c || b === c) continue;
        const key = a * n + b, other = opposite.get(key);
        if (other === undefined) {
          edges.push(a, b);
          opposite.set(key, c);
        } else if (other !== c) {
          hinges.push(a, b, other, c);
        }
      }
    }
    this.edges = new Uint32Array(edges);
    this.hinges = new Uint32Array(hinges);
    this.restLengths = new Float32Array(edges.length / 2);
    this.stretchLambda = new Float32Array(this.restLengths.length);
    this.restAngles = new Float32Array(hinges.length / 4);
    this.bendLambda = new Float32Array(this.restAngles.length);
    for (let i = 0; i < edges.length; i += 2) {
      this.restLengths[i / 2] = this.origin.fromArray(rest, 3 * edges[i]!)
        .distanceTo(this.edge.fromArray(rest, 3 * edges[i + 1]!));
    }
    for (let i = 0; i < hinges.length; i += 4) {
      this.dihedral(rest, hinges[i]!, hinges[i + 1]!, hinges[i + 2]!, hinges[i + 3]!);
      this.restAngles[i / 4] = Number.isFinite(this.angle) ? this.angle : 0;
    }
  }

  stretch(p: Float32Array, w: Float32Array): void {
    const edges = this.edges, rest = this.restLengths, lambda = this.stretchLambda;
    const alpha = this.stretchAlpha, count = lambda.length;
    for (let i = 0; i < count; i++) {
      const e = i << 1;
      const a = edges[e]!, b = edges[e + 1]!, wa = w[a]!, wb = w[b]!;
      const wSum = wa + wb;
      if (wSum === 0) continue;
      const j = 3 * a, k = 3 * b;
      const x = p[j]! - p[k]!, y = p[j + 1]! - p[k + 1]!, z = p[j + 2]! - p[k + 2]!;
      const len = Math.sqrt(x * x + y * y + z * z);
      if (!(len > 1e-9)) continue;
      const delta = (rest[i]! - len - alpha * lambda[i]!) / (wSum + alpha);
      lambda[i]! += delta;
      const inv = delta / len;
      const u = wa * inv, v = wb * inv;
      p[j]! += u * x;
      p[j + 1]! += u * y;
      p[j + 2]! += u * z;
      p[k]! -= v * x;
      p[k + 1]! -= v * y;
      p[k + 2]! -= v * z;
    }
  }

  // Signed angle between the two oriented triangle normals about a -> b.
  // atan2 retains a gradient through flat folds where acos loses precision.
  private dihedral(p: Float32Array, a: number, b: number, c: number, d: number): void {
    const o = this.origin.fromArray(p, 3 * a);
    const e = this.edge.fromArray(p, 3 * b).sub(o);
    const r = this.r.fromArray(p, 3 * c).sub(o), s = this.s.fromArray(p, 3 * d).sub(o);
    const gc = this.gc.crossVectors(e, r), gd = this.gd.crossVectors(s, e);
    const e2 = e.lengthSq(), c2 = gc.lengthSq(), d2 = gd.lengthSq();
    if (e2 < 1e-16 || c2 < 1e-20 || d2 < 1e-20) {
      this.angle = NaN;
      return;
    }
    const length = Math.sqrt(e2);
    this.angle = Math.atan2(-length * gc.dot(s), gc.dot(gd));
    gc.multiplyScalar(-length / c2);
    gd.multiplyScalar(-length / d2);
    const gb = this.gb.copy(gc).multiplyScalar(-r.dot(e) / e2).addScaledVector(gd, -s.dot(e) / e2);
    this.ga.addVectors(gc, gd).add(gb).negate();
  }

  bend(p: Float32Array, w: Float32Array): void {
    const hinges = this.hinges, lambda = this.bendLambda, restAngles = this.restAngles;
    const alpha = this.bendAlpha, count = lambda.length;
    for (let i = 0; i < count; i++) {
      const j = i << 2;
      const a = hinges[j]!, b = hinges[j + 1]!, c = hinges[j + 2]!, d = hinges[j + 3]!;
      const wa = w[a]!, wb = w[b]!, wc = w[c]!, wd = w[d]!;
      if (wa + wb + wc + wd === 0) continue;
      const ia = 3 * a, ib = 3 * b, ic = 3 * c, id = 3 * d;
      const ox = p[ia]!, oy = p[ia + 1]!, oz = p[ia + 2]!;
      const ex = p[ib]! - ox, ey = p[ib + 1]! - oy, ez = p[ib + 2]! - oz;
      const rx = p[ic]! - ox, ry = p[ic + 1]! - oy, rz = p[ic + 2]! - oz;
      const sx = p[id]! - ox, sy = p[id + 1]! - oy, sz = p[id + 2]! - oz;
      let gcx = ey * rz - ez * ry, gcy = ez * rx - ex * rz, gcz = ex * ry - ey * rx;
      let gdx = sy * ez - sz * ey, gdy = sz * ex - sx * ez, gdz = sx * ey - sy * ex;
      const e2 = ex * ex + ey * ey + ez * ez;
      const c2 = gcx * gcx + gcy * gcy + gcz * gcz;
      const d2 = gdx * gdx + gdy * gdy + gdz * gdz;
      if (e2 < 1e-16 || c2 < 1e-20 || d2 < 1e-20) continue;
      const length = Math.sqrt(e2);
      const angle = Math.atan2(-length * (gcx * sx + gcy * sy + gcz * sz), gcx * gdx + gcy * gdy + gcz * gdz);
      let error = angle - restAngles[i]!;
      if (!Number.isFinite(error)) continue;
      if (error > Math.PI) error -= 2 * Math.PI;
      if (error < -Math.PI) error += 2 * Math.PI;
      const invC = -length / c2, invD = -length / d2, invE2 = -1 / e2;
      gcx *= invC;
      gcy *= invC;
      gcz *= invC;
      gdx *= invD;
      gdy *= invD;
      gdz *= invD;
      const re = (rx * ex + ry * ey + rz * ez) * invE2;
      const se = (sx * ex + sy * ey + sz * ez) * invE2;
      const gbx = gcx * re + gdx * se, gby = gcy * re + gdy * se, gbz = gcz * re + gdz * se;
      const gax = -(gcx + gdx + gbx), gay = -(gcy + gdy + gby), gaz = -(gcz + gdz + gbz);
      const mass = wa * (gax * gax + gay * gay + gaz * gaz)
        + wb * (gbx * gbx + gby * gby + gbz * gbz)
        + wc * (gcx * gcx + gcy * gcy + gcz * gcz)
        + wd * (gdx * gdx + gdy * gdy + gdz * gdz);
      if (!(mass > 0)) continue;
      const delta = (-error - alpha * lambda[i]!) / (mass + alpha);
      lambda[i]! += delta;
      const ua = wa * delta, ub = wb * delta, uc = wc * delta, ud = wd * delta;
      p[ia]! += gax * ua;
      p[ia + 1]! += gay * ua;
      p[ia + 2]! += gaz * ua;
      p[ib]! += gbx * ub;
      p[ib + 1]! += gby * ub;
      p[ib + 2]! += gbz * ub;
      p[ic]! += gcx * uc;
      p[ic + 1]! += gcy * uc;
      p[ic + 2]! += gcz * uc;
      p[id]! += gdx * ud;
      p[id + 1]! += gdy * ud;
      p[id + 2]! += gdz * ud;
    }
  }
}

/** Cache only bones used by the panel. Keep the renderer's original skin and
 * undo its blended transform when storing each solved vertex. */
class Skin {
  private readonly palette: Matrix4[];
  private readonly joints: Uint32Array;
  private readonly weights: Float32Array;
  private readonly activeBones: number[];
  readonly inverse: Matrix4[];

  constructor(readonly mesh: SkinnedMesh, count: number) {
    const joints = mesh.geometry.getAttribute('skinIndex'), weights = mesh.geometry.getAttribute('skinWeight');
    if (!mesh.skeleton || joints?.itemSize !== 4 || weights?.itemSize !== 4 ||
        joints.count !== count || weights.count !== count) {
      throw new Error('Skinned cloth requires a bound skeleton and four influences per vertex');
    }
    this.palette = mesh.skeleton.bones.map(() => new Matrix4());
    this.inverse = Array.from({ length: count }, () => new Matrix4());
    this.joints = new Uint32Array(4 * count);
    this.weights = new Float32Array(4 * count);
    const used = new Set<number>();
    for (let i = 0; i < count; i++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) {
        const w = unit(weights.getComponent(i, k)), id = joints.getComponent(i, k);
        if (!w) continue;
        if (!this.palette[id]) throw new RangeError('Invalid cloth skin joint');
        this.joints[4 * i + k] = id;
        this.weights[4 * i + k] = w;
        sum += w;
        used.add(id);
      }
      if (Math.abs(sum - 1) > 1e-4) throw new RangeError('Cloth skin weights must sum to one');
    }
    this.activeBones = Array.from(used);
  }

  update(): void {
    const mesh = this.mesh, skeleton = mesh.skeleton;
    mesh.bindMatrixInverse.copy(mesh.bindMode === AttachedBindMode ? mesh.matrixWorld : mesh.bindMatrix).invert();
    for (let i = 0; i < this.activeBones.length; i++) {
      const j = this.activeBones[i]!, bone = skeleton.bones[j]!;
      bone.updateWorldMatrix(true, false);
      this.palette[j]!.multiplyMatrices(mesh.bindMatrixInverse, bone.matrixWorld)
        .multiply(skeleton.boneInverses[j]!).multiply(mesh.bindMatrix);
    }
  }

  /** Apply the forward transform to the clean anchor, then cache its inverse for upload. */
  transform(i: number, point: Vector3): boolean {
    const matrix = this.inverse[i]!, e = matrix.elements;
    // Keep Matrix4's numeric backing store. Array.fill(0) can replace it
    // with an integer array that must migrate back to doubles on every blend.
    for (let j = 0; j < 16; j++) e[j] = 0;
    for (let k = 4 * i; k < 4 * i + 4; k++) {
      const weight = this.weights[k]!;
      if (!weight) continue;
      const bone = this.palette[this.joints[k]!]!.elements;
      for (let j = 0; j < 16; j++) e[j]! += weight * bone[j]!;
    }
    e[15] = 1;
    point.applyMatrix4(matrix);
    // Exactly opposing blended rotations can collapse an axis. There is no
    // inverse in that pose, so hold this vertex at its authored position.
    const det = matrix.determinantAffine();
    if (!Number.isFinite(det) || Math.abs(det) <= 1e-8) {
      matrix.identity();
      return false;
    }
    matrix.invert();
    return true;
  }
}

/** Own a private geometry only while active. Other instances may share the original. */
class Panel {
  readonly original: BufferGeometry;
  readonly geometry: BufferGeometry;
  readonly bind: Float32Array;
  readonly freedom: Float32Array;
  readonly skin?: Skin;
  readonly position: BufferAttribute;
  readonly normal: BufferAttribute;
  private readonly worldToLocal = new Matrix4();
  private readonly bounds = new Box3();
  private readonly sphere = new Sphere();
  private readonly originalBox: Box3 | null;
  private readonly originalSphere: Sphere | null;
  private readonly a = new Vector3();
  private readonly b = new Vector3();
  private readonly c = new Vector3();

  constructor(readonly mesh: Mesh, options: OpenClothSimOptions) {
    const source = this.original = mesh.geometry;
    const position = source.getAttribute('position');
    if (!position?.count || position.itemSize !== 3) throw new Error('Cloth requires vec3 positions');
    const count = position.count;
    this.bind = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const v = this.a.fromBufferAttribute(position, i);
      if (!Number.isFinite(v.x + v.y + v.z)) throw new RangeError('Invalid cloth bind position');
      v.toArray(this.bind, 3 * i);
    }
    this.freedom = pinWeights(source, this.bind, options);
    if ((mesh as SkinnedMesh).isSkinnedMesh) this.skin = new Skin(mesh as SkinnedMesh, count);
    this.originalBox = this.skin?.mesh.boundingBox ?? null;
    this.originalSphere = this.skin?.mesh.boundingSphere ?? null;
    this.geometry = source.clone();
    this.position = new BufferAttribute(this.bind.slice(), 3).setUsage(DynamicDrawUsage);
    this.normal = new BufferAttribute(new Float32Array(this.bind.length), 3).setUsage(DynamicDrawUsage);
    this.geometry.setAttribute('position', this.position);
    this.geometry.setAttribute('normal', this.normal);
    if (!this.skin) {
      this.geometry.boundingBox = this.bounds;
      this.geometry.boundingSphere = this.sphere;
    }
  }

  attach(): void {
    this.mesh.geometry = this.geometry;
    if (this.skin) {
      this.skin.mesh.boundingBox = this.bounds;
      this.skin.mesh.boundingSphere = this.sphere;
    }
  }

  detach(): void {
    if (this.mesh.geometry !== this.geometry) return;
    this.mesh.geometry = this.original;
    if (this.skin) {
      this.skin.mesh.boundingBox = this.originalBox;
      this.skin.mesh.boundingSphere = this.originalSphere;
    }
  }

  sample(targets: Float32Array, invMasses: Float32Array): boolean {
    this.mesh.updateWorldMatrix(true, false);
    // Sockets are sometimes scaled to zero to hide a garment. There is no
    // usable inverse then. Keep finite bind geometry until the socket returns.
    if (!usableTransform(this.mesh.matrixWorld)) {
      this.worldToLocal.identity();
      targets.set(this.bind);
      invMasses.fill(0);
      return false;
    }
    this.worldToLocal.copy(this.mesh.matrixWorld).invert();
    this.skin?.update();
    for (let i = 0; i < invMasses.length; i++) {
      const p = this.a.fromArray(this.bind, i * 3);
      const valid = !this.skin || this.skin.transform(i, p);
      p.applyMatrix4(this.mesh.matrixWorld);
      invMasses[i] = valid ? this.freedom[i]! : 0;
      if (Number.isFinite(p.x + p.y + p.z)) p.toArray(targets, i * 3);
      else invMasses[i] = 0;
    }
    return true;
  }

  write(p: Float32Array, invMasses: Float32Array, triangles: Uint32Array, reset = false): void {
    const positions = this.position.array, normals = this.normal.array as Float32Array;
    const a = this.a, b = this.b, c = this.c;
    this.bounds.makeEmpty();
    for (let j = 0; j < p.length; j += 3) {
      a.fromArray(p, j).applyMatrix4(this.worldToLocal).toArray(positions, j);
      this.bounds.expandByPoint(a);
    }
    this.bounds.getBoundingSphere(this.sphere);

    // Accumulate area-weighted normals in the actual deformed mesh frame.
    normals.fill(0);
    for (let i = 0; i < triangles.length; i += 3) {
      const ia = 3 * triangles[i]!, ib = 3 * triangles[i + 1]!, ic = 3 * triangles[i + 2]!;
      a.fromArray(positions, ia);
      b.fromArray(positions, ib).sub(a);
      c.fromArray(positions, ic).sub(a);
      b.cross(c);
      offset(normals, ia, b, 1);
      offset(normals, ib, b, 1);
      offset(normals, ic, b, 1);
    }
    const authored = this.original.getAttribute('normal');
    for (let i = 0; i < invMasses.length; i++) {
      const j = 3 * i, inverse = this.skin?.inverse[i];
      if (reset || invMasses[i] === 0) a.fromArray(this.bind, j).toArray(positions, j);
      else if (inverse) a.fromArray(positions, j).applyMatrix4(inverse).toArray(positions, j);
      b.fromArray(normals, j);
      if (reset && authored) b.fromBufferAttribute(authored, i);
      else if (b.lengthSq() === 0) b.set(0, 0, 1);
      else if (inverse) b.transformDirection(inverse);
      else b.normalize();
      b.toArray(normals, j);
    }
    this.position.needsUpdate = true;
    this.normal.needsUpdate = true;
  }
}

class Simulation {
  private readonly timer = performance;
  readonly panel: Panel;
  readonly constraints: Constraints;
  readonly hulls?: BoneConvexHullSet;
  readonly positions: Float32Array;
  readonly prevPositions: Float32Array;
  readonly velocities: Float32Array;
  readonly invMasses: Float32Array;
  readonly skinTargets: Float32Array;
  readonly previousTargets: Float32Array;
  readonly targets: Float32Array;
  readonly contacts: Uint8Array;
  private readonly edgePushes: Float32Array;
  readonly gravity = new Vector3(0, -9.81, 0);
  readonly wind = new Vector3();
  private readonly particle = new Vector3();
  private readonly push = new Vector3();
  private readonly velocity = new Vector3();
  private readonly acceleration = new Vector3();
  private readonly reach = new Sphere();
  private readonly maxDistance: number;
  private readonly radius: number;
  private readonly damping: number;
  private readonly poseDamping: number;
  private readonly friction: number;
  private readonly maxSpeed: number;
  private readonly substeps: number;
  private readonly iterations: number;
  private readonly stretchCompliance: number;
  private readonly bendCompliance: number;
  private h = 0;
  private retention = 0;
  private follow = 0;
  private restart = false;
  lastStepMs = 0;
  activeCollisions = 0;
  maxTetherResidualM = 0;

  constructor(mesh: Mesh, options: OpenClothSimOptions) {
    this.maxDistance = nonnegative(options.maxDistanceM ?? 0.35);
    this.radius = nonnegative(options.particleRadiusM ?? 0.003);
    this.damping = unit(options.damping ?? 0.025);
    this.poseDamping = unit(options.poseDamping ?? 0.05);
    this.friction = unit(options.friction ?? 0.25);
    this.maxSpeed = nonnegative(options.maxSpeedMps ?? 8);
    this.substeps = passes(options.substeps ?? 3);
    this.iterations = passes(options.iterations ?? 3);
    this.stretchCompliance = nonnegative(options.stretchCompliance ?? 1e-7);
    this.bendCompliance = nonnegative(options.bendCompliance ?? 0.2);
    if (options.gravity) this.gravity.fromArray(options.gravity);
    if (options.wind) this.wind.fromArray(options.wind);
    this.hulls = options.hulls ?? (options.body && buildBoneConvexHulls(options.body, options.hullOptions));
    this.panel = new Panel(mesh, options);
    const size = this.panel.bind.length;
    this.positions = new Float32Array(size);
    this.prevPositions = new Float32Array(size);
    this.velocities = new Float32Array(size);
    this.invMasses = new Float32Array(size / 3);
    this.skinTargets = new Float32Array(size);
    this.previousTargets = new Float32Array(size);
    this.targets = new Float32Array(size);
    this.contacts = new Uint8Array(size / 3);
    this.edgePushes = new Float32Array(size);
    // Rest lengths are in meters, independent of the current animated pose.
    mesh.updateWorldMatrix(true, false);
    if (usableTransform(mesh.matrixWorld)) {
      for (let j = 0; j < size; j += 3) {
        this.particle.fromArray(this.panel.bind, j).applyMatrix4(mesh.matrixWorld).toArray(this.positions, j);
      }
    } else this.positions.set(this.panel.bind);
    this.constraints = new Constraints(this.panel.geometry, this.positions);
  }

  reset(): void {
    this.restart = !this.panel.sample(this.skinTargets, this.invMasses);
    this.restoreSample();
  }

  private restoreSample(): void {
    this.positions.set(this.skinTargets);
    this.prevPositions.set(this.positions);
    this.velocities.fill(0);
    this.panel.write(this.positions, this.invMasses, this.constraints.triangles, true);
    this.lastStepMs = this.activeCollisions = this.maxTetherResidualM = 0;
  }

  private predict(substep: number): void {
    const h = this.h, damping = this.retention, follow = this.follow, fraction = substep / this.substeps;
    const p = this.positions, v = this.velocities, a = this.acceleration;
    this.prevPositions.set(p);
    for (let i = 0; i < this.invMasses.length; i++) {
      const j = i * 3;
      for (let k = j; k < j + 3; k++) {
        const start = this.previousTargets[k]!;
        this.targets[k] = start + (this.skinTargets[k]! - start) * fraction;
      }
      if (!this.invMasses[i]) {
        p[j] = this.targets[j]!;
        p[j + 1] = this.targets[j + 1]!;
        p[j + 2] = this.targets[j + 2]!;
        continue;
      }
      p[j]! += h * (v[j]! * damping + h * a.x) + follow * (this.skinTargets[j]! - this.previousTargets[j]!);
      p[j + 1]! += h * (v[j + 1]! * damping + h * a.y) + follow * (this.skinTargets[j + 1]! - this.previousTargets[j + 1]!);
      p[j + 2]! += h * (v[j + 2]! * damping + h * a.z) + follow * (this.skinTargets[j + 2]! - this.previousTargets[j + 2]!);
    }
  }

  private tether(): void {
    const p = this.positions, t = this.targets;
    for (let i = 0; i < this.invMasses.length; i++) {
      const j = 3 * i, limit = this.invMasses[i]! * this.maxDistance;
      const x = p[j]! - t[j]!, y = p[j + 1]! - t[j + 1]!, z = p[j + 2]! - t[j + 2]!;
      const lengthSq = x * x + y * y + z * z;
      if (lengthSq <= limit * limit) continue;
      if (!Number.isFinite(lengthSq)) {
        this.particle.fromArray(t, j).toArray(p, j);
        this.particle.toArray(this.prevPositions, j);
        this.velocities.fill(0, j, j + 3);
        continue;
      }
      const scale = limit / Math.sqrt(lengthSq);
      p[j] = t[j]! + x * scale;
      p[j + 1] = t[j + 1]! + y * scale;
      p[j + 2] = t[j + 2]! + z * scale;
    }
  }

  private markContact(i: number): void {
    if (!this.contacts[i]) this.activeCollisions++;
    this.contacts[i] = 1;
  }

  private pushEndpoint(i: number, amount: number): void {
    offset(this.positions, i * 3, this.push, amount);
    offset(this.edgePushes, i * 3, this.push, amount);
    this.markContact(i);
  }

  // An edge can cut a convex corner even when both particles clear it. Treat
  // its midpoint as a virtual contact and distribute the correction by mass.
  // The final tether and particle projections still run on the real vertices.
  private collideEdges(): void {
    if (!this.hulls) return;
    this.edgePushes.fill(0);
    const p = this.positions, w = this.invMasses, edges = this.constraints.edges;
    for (let i = 0; i < edges.length; i += 2) {
      const a = edges[i]!, b = edges[i + 1]!, wa = w[a]!, wb = w[b]!;
      if (!wa && !wb) continue;
      const j = 3 * a, k = 3 * b;
      this.particle.set(
        (p[j]! + p[k]!) * 0.5, (p[j + 1]! + p[k + 1]!) * 0.5, (p[j + 2]! + p[k + 2]!) * 0.5,
      );
      if (!this.hulls.resolvePointCollision(this.particle, this.radius, this.push)) continue;
      if (wa) this.pushEndpoint(a, 2 * wa / (wa + wb));
      if (wb) this.pushEndpoint(b, 2 * wb / (wa + wb));
    }
  }

  private finishSubstep(): void {
    const p = this.positions, particle = this.particle, v = this.velocity;
    this.maxTetherResidualM = 0;
    for (let i = 0; i < this.invMasses.length; i++) {
      if (!this.invMasses[i]) continue;
      const j = 3 * i;
      particle.fromArray(p, j);
      this.reach.center.fromArray(this.targets, j);
      this.reach.radius = this.invMasses[i]! * this.maxDistance;
      const hit = this.hulls?.resolvePointCollision(particle, this.radius, this.push, this.reach);
      v.fromArray(this.prevPositions, j).subVectors(particle, v).multiplyScalar(1 / this.h);
      if (hit) {
        this.markContact(i);
        particle.toArray(p, j);
        // A collision takes priority if the animated anchor itself is buried.
        const x = particle.x - this.reach.center.x, y = particle.y - this.reach.center.y;
        const z = particle.z - this.reach.center.z;
        const excess = Math.sqrt(x * x + y * y + z * z) - this.reach.radius;
        if (excess > this.maxTetherResidualM) this.maxTetherResidualM = excess;
      } else this.push.set(0, 0, 0);
      // Edge projections can fully clear the particle. Apply friction once
      // along the combined contact normal, preserving outward motion.
      const n = this.push;
      n.x += this.edgePushes[j]!;
      n.y += this.edgePushes[j + 1]!;
      n.z += this.edgePushes[j + 2]!;
      const n2 = n.lengthSq();
      if (n2 > 1e-24) {
        const slide = 1 - this.friction, along = v.dot(n) / n2;
        const correction = Math.max(0, along) - slide * along;
        v.x = slide * v.x + correction * n.x;
        v.y = slide * v.y + correction * n.y;
        v.z = slide * v.z + correction * n.z;
      }
      const speedSq = v.lengthSq();
      if (!Number.isFinite(speedSq)) {
        this.particle.fromArray(this.targets, j).toArray(p, j);
        v.set(0, 0, 0);
      } else if (speedSq > this.maxSpeed * this.maxSpeed) {
        v.multiplyScalar(this.maxSpeed / Math.sqrt(speedSq));
      }
      v.toArray(this.velocities, j);
    }
  }

  step(dt: number): void {
    const start = this.timer.now(), c = this.constraints;
    this.previousTargets.set(this.skinTargets);
    if (!this.panel.sample(this.skinTargets, this.invMasses)) {
      this.restart = true;
      this.restoreSample();
      return;
    }
    if (this.restart) {
      this.positions.set(this.skinTargets);
      this.previousTargets.set(this.skinTargets);
      this.restart = false;
    }
    this.hulls?.updateWorldTransforms();
    this.contacts.fill(0);
    this.activeCollisions = 0;
    const h = Math.min(dt, 1 / 30) / this.substeps;
    if (h !== this.h) {
      this.h = h;
      c.stretchAlpha = this.stretchCompliance / (h * h);
      c.bendAlpha = this.bendCompliance / (h * h);
      const poseRetention = Math.pow(1 - this.poseDamping, 180 * h);
      this.retention = Math.pow(1 - this.damping, 180 * h) * poseRetention;
      this.follow = (1 - poseRetention) / this.substeps;
    }
    this.acceleration.addVectors(this.gravity, this.wind);
    for (let s = 1; s <= this.substeps; s++) {
      this.predict(s);
      c.stretchLambda.fill(0);
      c.bendLambda.fill(0);
      for (let i = 0; i < this.iterations; i++) {
        c.stretch(this.positions, this.invMasses);
        c.bend(this.positions, this.invMasses);
        // Relax any length error introduced by the hinge projection.
        c.stretch(this.positions, this.invMasses);
        if (i === this.iterations - 1) this.collideEdges();
        this.tether();
      }
      this.finishSubstep();
    }
    this.panel.write(this.positions, this.invMasses, c.triangles);
    this.lastStepMs = this.timer.now() - start;
  }
}

/**
 * Explicit Desktop-Ultra panel simulation. Dynamically import the cloth subpath
 * only on opt-in. Step after animation and before rendering. Call resetToPose
 * after a teleport. The caller retains ownership of the mesh and shared hulls.
 */
export class OpenClothSim {
  private state?: Simulation;
  private enabled = false;

  constructor(mesh: Mesh, options: OpenClothSimOptions = {}) {
    this.state = new Simulation(mesh, options);
    this.setEnabled(options.enabled ?? true);
  }

  setEnabled(enabled: boolean): void {
    const state = this.state;
    if (!state || this.enabled === enabled) return;
    if (enabled) {
      state.reset();
      state.panel.attach();
    } else {
      state.panel.detach();
      state.lastStepMs = state.activeCollisions = state.maxTetherResidualM = 0;
    }
    this.enabled = enabled;
  }

  resetToPose(): void {
    if (this.enabled) this.state!.reset();
  }

  setWind(x: number, y: number, z: number): void {
    this.state?.wind.set(x, y, z);
  }

  step(dt: number): void {
    if (!this.enabled || !Number.isFinite(dt) || dt <= 0) return;
    this.state!.step(dt);
  }

  inspect(): OpenClothSimStats {
    const s = this.state;
    return {
      enabled: this.enabled,
      particleCount: s?.invMasses.length ?? 0,
      distanceConstraints: s?.constraints.restLengths.length ?? 0,
      bendingConstraints: s?.constraints.restAngles.length ?? 0,
      hullCount: s?.hulls?.hulls.length ?? 0,
      lastStepMs: s?.lastStepMs ?? 0,
      activeCollisions: s?.activeCollisions ?? 0,
      maxTetherResidualM: s?.maxTetherResidualM ?? 0,
    };
  }

  dispose(): void {
    this.setEnabled(false);
    this.state?.panel.geometry.dispose();
    this.state = undefined;
  }
}
