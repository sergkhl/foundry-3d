import { AttachedBindMode, Box3, Matrix4, Sphere, Vector3, type Bone, type SkinnedMesh } from 'three/webgpu';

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

// A small separation keeps a projected Float32 particle outside on its next query.
const SEPARATION_M = 1e-6;

class Face implements BoneHullPlane {
  readonly worldNormal = new Vector3();
  metersPerUnit = 1;
  distance = -Infinity;

  constructor(readonly normal: Vector3) {}
}

class Hull implements BoneConvexHull {
  readonly planes: Face[] = [];
  readonly boundingSphere = new Sphere();
  readonly matrixWorld = new Matrix4();
  readonly matrixWorldInverse = new Matrix4();
  private readonly planeNormals = new Float64Array(26 * 3);
  private readonly planeDistances = new Float64Array(26);
  private readonly planeMetersPerUnit = new Float64Array(26);
  private readonly center = new Vector3();
  private readonly local = new Vector3();
  cx = 0;
  cy = 0;
  cz = 0;
  radius = 0;
  marginScale = 1;
  private penetration = 0;
  private nearest!: Face;

  constructor(readonly bone: Bone, readonly boneIndex: number, points: Vector3[]) {
    // 26-DOP. Place the six axial slabs first for fast local-OBB rejection before
    // testing the twenty beveled edge and corner support planes.
    const directions: [number, number, number][] = [
      [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
    ];
    for (let x = -1; x <= 1; x++) {
      for (let y = -1; y <= 1; y++) {
        for (let z = -1; z <= 1; z++) {
          const sum = Math.abs(x) + Math.abs(y) + Math.abs(z);
          if (sum < 2) continue;
          directions.push([x, y, z]);
        }
      }
    }
    for (let idx = 0; idx < directions.length; idx++) {
      const [x, y, z] = directions[idx]!;
      const face = new Face(new Vector3(x, y, z).normalize());
      for (const p of points) face.distance = Math.max(face.distance, face.normal.dot(p));
      this.planes.push(face);
      const k = 3 * idx;
      this.planeNormals[k] = face.normal.x;
      this.planeNormals[k + 1] = face.normal.y;
      this.planeNormals[k + 2] = face.normal.z;
      this.planeDistances[idx] = face.distance;
      this.planeMetersPerUnit[idx] = 1;
    }
    new Box3().setFromPoints(points).getBoundingSphere(this.boundingSphere);
  }

  // Upper bound on the largest singular value, exact for orthogonal columns.
  // Unlike just taking the largest column, this remains conservative under shear.
  private updateBounds(): void {
    const e = this.matrixWorld.elements;
    const xy = Math.abs(e[0] * e[4] + e[1] * e[5] + e[2] * e[6]);
    const xz = Math.abs(e[0] * e[8] + e[1] * e[9] + e[2] * e[10]);
    const yz = Math.abs(e[4] * e[8] + e[5] * e[9] + e[6] * e[10]);
    const scale = Math.sqrt(Math.max(
      e[0] ** 2 + e[1] ** 2 + e[2] ** 2 + xy + xz,
      e[4] ** 2 + e[5] ** 2 + e[6] ** 2 + xy + yz,
      e[8] ** 2 + e[9] ** 2 + e[10] ** 2 + xz + yz,
    ));
    this.radius = this.boundingSphere.radius * scale;
    // The expansion of each local axis slab equals the world clearance
    // times its inverse matrix row length. Bound even their corners.
    const m = this.matrixWorldInverse.elements;
    this.marginScale = scale * Math.sqrt(
      m[0] ** 2 + m[1] ** 2 + m[2] ** 2 + m[4] ** 2 + m[5] ** 2 + m[6] ** 2 +
      m[8] ** 2 + m[9] ** 2 + m[10] ** 2,
    );
  }

  update(root: Matrix4): void {
    this.bone.updateWorldMatrix(true, false);
    this.matrixWorld.multiplyMatrices(root, this.bone.matrixWorld);
    const inverse = this.matrixWorldInverse.copy(this.matrixWorld).invert();
    const e = inverse.elements;
    if (!e[15] || !Number.isFinite(e[15])) {
      this.radius = this.marginScale = 0;
      return;
    }
    this.center.copy(this.boundingSphere.center).applyMatrix4(this.matrixWorld);
    this.cx = this.center.x;
    this.cy = this.center.y;
    this.cz = this.center.z;
    this.updateBounds();
    for (let i = 0; i < this.planes.length; i++) {
      const face = this.planes[i]!, n = face.normal;
      const world = face.worldNormal.set(
        e[0] * n.x + e[1] * n.y + e[2] * n.z,
        e[4] * n.x + e[5] * n.y + e[6] * n.z,
        e[8] * n.x + e[9] * n.y + e[10] * n.z,
      );
      face.metersPerUnit = 1 / world.length();
      this.planeMetersPerUnit[i] = face.metersPerUnit;
      world.multiplyScalar(face.metersPerUnit);
    }
  }

  /** A hit also caches the nearest face, depth and local point. */
  intersects(particle: Sphere): boolean {
    const point = particle.center, margin = particle.radius;
    const bound = this.radius + margin * this.marginScale;
    const dx = this.cx - point.x, dy = this.cy - point.y, dz = this.cz - point.z;
    if (dx * dx + dy * dy + dz * dz >= bound * bound) return false;
    const m = this.matrixWorldInverse.elements;
    const px = m[0]! * point.x + m[4]! * point.y + m[8]! * point.z + m[12]!;
    const py = m[1]! * point.x + m[5]! * point.y + m[9]! * point.z + m[13]!;
    const pz = m[2]! * point.x + m[6]! * point.y + m[10]! * point.z + m[14]!;
    const dists = this.planeDistances, scales = this.planeMetersPerUnit;
    // Fast local-OBB test on the six axial slabs (+X, -X, +Y, -Y, +Z, -Z).
    const d0 = margin + (dists[0]! - px) * scales[0]!;
    if (d0 <= 0) return false;
    const d1 = margin + (dists[1]! + px) * scales[1]!;
    if (d1 <= 0) return false;
    const d2 = margin + (dists[2]! - py) * scales[2]!;
    if (d2 <= 0) return false;
    const d3 = margin + (dists[3]! + py) * scales[3]!;
    if (d3 <= 0) return false;
    const d4 = margin + (dists[4]! - pz) * scales[4]!;
    if (d4 <= 0) return false;
    const d5 = margin + (dists[5]! + pz) * scales[5]!;
    if (d5 <= 0) return false;

    let depth = d0, nearestIdx = 0;
    if (d1 < depth) { depth = d1; nearestIdx = 1; }
    if (d2 < depth) { depth = d2; nearestIdx = 2; }
    if (d3 < depth) { depth = d3; nearestIdx = 3; }
    if (d4 < depth) { depth = d4; nearestIdx = 4; }
    if (d5 < depth) { depth = d5; nearestIdx = 5; }

    const normals = this.planeNormals;
    for (let i = 6; i < 26; i++) {
      const k = 3 * i;
      const d = margin + (dists[i]! - (normals[k]! * px + normals[k + 1]! * py + normals[k + 2]! * pz)) * scales[i]!;
      if (d <= 0) return false;
      if (d < depth) {
        depth = d;
        nearestIdx = i;
      }
    }
    if (!Number.isFinite(depth)) return false;
    this.local.set(px, py, pz);
    this.nearest = this.planes[nearestIdx]!;
    this.penetration = depth;
    return true;
  }

  project(particle: Sphere): boolean {
    if (!this.intersects(particle)) return false;
    const n = this.nearest.worldNormal, correction = this.penetration + SEPARATION_M;
    particle.center.x += n.x * correction;
    particle.center.y += n.y * correction;
    particle.center.z += n.z * correction;
    return true;
  }

  /** Ray exit from the center of a particle that just hit this hull. */
  exitAlong(direction: Vector3, margin: number): number {
    let exit = Infinity;
    for (let i = 0; i < this.planes.length; i++) {
      const face = this.planes[i]!, slope = face.worldNormal.dot(direction);
      if (slope <= 0) continue;
      const d = margin + (face.distance - face.normal.dot(this.local)) * face.metersPerUnit;
      exit = Math.min(exit, (d + SEPARATION_M) / slope);
    }
    return exit;
  }
}

class HullSet implements BoneConvexHullSet {
  private readonly root = new Matrix4();
  private readonly particle = new Sphere();
  private readonly candidate = new Sphere();
  private readonly local = new Vector3();
  private readonly delta = new Vector3();
  private minX = Infinity;
  private minY = Infinity;
  private minZ = Infinity;
  private maxX = -Infinity;
  private maxY = -Infinity;
  private maxZ = -Infinity;
  private maxMarginScale = 1;

  constructor(private readonly mesh: SkinnedMesh, readonly hulls: Hull[], readonly skinMarginM: number) {
    this.updateWorldTransforms();
  }

  updateWorldTransforms(): void {
    const mesh = this.mesh;
    mesh.updateWorldMatrix(true, false);
    // Attached meshes cancel matrixWorld against bindMatrixInverse. A detached
    // skin can be instanced away from the skeleton that drives it.
    if (mesh.bindMode === AttachedBindMode) this.root.identity();
    else this.root.copy(mesh.bindMatrix).invert().premultiply(mesh.matrixWorld);
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    let maxScale = 0;
    for (let i = 0; i < this.hulls.length; i++) {
      const hull = this.hulls[i]!;
      hull.update(this.root);
      const r = hull.radius;
      if (hull.cx - r < minX) minX = hull.cx - r;
      if (hull.cy - r < minY) minY = hull.cy - r;
      if (hull.cz - r < minZ) minZ = hull.cz - r;
      if (hull.cx + r > maxX) maxX = hull.cx + r;
      if (hull.cy + r > maxY) maxY = hull.cy + r;
      if (hull.cz + r > maxZ) maxZ = hull.cz + r;
      if (hull.marginScale > maxScale) maxScale = hull.marginScale;
    }
    this.minX = minX;
    this.minY = minY;
    this.minZ = minZ;
    this.maxX = maxX;
    this.maxY = maxY;
    this.maxZ = maxZ;
    this.maxMarginScale = maxScale;
  }

  resolvePointCollision(worldPos: Vector3, radiusM: number, outPush?: Vector3, tether?: Sphere): boolean {
    const margin = this.skinMarginM + Math.max(0, radiusM);
    const pad = margin * this.maxMarginScale;
    if (
      this.hulls.length === 0
      || worldPos.x <= this.minX - pad || worldPos.x >= this.maxX + pad
      || worldPos.y <= this.minY - pad || worldPos.y >= this.maxY + pad
      || worldPos.z <= this.minZ - pad || worldPos.z >= this.maxZ + pad
    ) {
      if (outPush) outPush.set(0, 0, 0);
      return false;
    }
    const particle = this.particle.set(worldPos, margin);
    let first: Hull | undefined;
    // Recheck earlier hulls if a later contact displaced the point into one.
    for (let pass = 0; pass < 3; pass++) {
      let last = -1;
      for (let i = 0; i < this.hulls.length; i++) {
        const hull = this.hulls[i]!;
        if (hull.project(particle)) {
          first ??= hull;
          last = i;
        }
      }
      if (last <= 0) break;
      if (pass === 2) this.escapeOverlap(worldPos, first!);
    }
    if (first && tether && !tether.containsPoint(particle.center)) {
      this.reachableExit(worldPos, first, tether);
    }
    if (outPush) outPush.subVectors(particle.center, worldPos);
    if (first) worldPos.copy(particle.center);
    return first !== undefined;
  }

  private clear(candidate: Sphere): boolean {
    for (let i = 0; i < this.hulls.length; i++) {
      if (this.hulls[i]!.intersects(candidate)) return false;
    }
    return true;
  }

  // A radial clamp after collision can push the particle back into the skin.
  // Instead project onto the disk cut by each face through the tether sphere
  // and select the shortest correction that also clears adjacent bones.
  private reachableExit(origin: Vector3, first: Hull, tether: Sphere): void {
    const margin = this.candidate.radius = this.particle.radius;
    const local = this.local.copy(origin).applyMatrix4(first.matrixWorldInverse);
    const delta = this.delta.subVectors(origin, tether.center);
    const r2 = tether.radius ** 2, d2 = delta.lengthSq();
    let best = Infinity;
    for (let i = 0; i < first.planes.length; i++) {
      const face = first.planes[i]!, n = face.worldNormal;
      const step = margin + SEPARATION_M + (face.distance - face.normal.dot(local)) * face.metersPerUnit;
      if (step * step >= best) continue;
      const along = delta.dot(n), height = along + step;
      if (Math.abs(height) > tether.radius) continue;
      const tangent2 = d2 - along * along, disk2 = r2 - height * height;
      const scale = tangent2 <= disk2 ? 1 : Math.sqrt(disk2 / tangent2);
      const p = this.candidate.center.copy(tether.center).addScaledVector(delta, scale)
        .addScaledVector(n, height - along * scale);
      const cost = p.distanceToSquared(origin);
      if (cost < best && this.clear(this.candidate)) {
        best = cost;
        this.particle.center.copy(p);
      }
    }
    if (best === Infinity && this.clear(this.candidate.set(tether.center, margin))) {
      this.particle.center.copy(tether.center);
    }
  }

  // Opposing nearest faces can trap a particle in an overlapping joint. In
  // that rare case find the shortest clear exit along the first hull's normals.
  // Each forward ray can exit each convex body at most once.
  private escapeOverlap(origin: Vector3, first: Hull): void {
    const margin = this.candidate.radius = this.particle.radius;
    let best = Infinity;
    for (let j = 0; j < first.planes.length; j++) {
      const dir = first.planes[j]!.worldNormal;
      const p = this.candidate.center.copy(origin);
      let distance = 0;
      for (let pass = 0; pass <= this.hulls.length && distance < best; pass++) {
        let advance = 0;
        for (let k = 0; k < this.hulls.length; k++) {
          const h = this.hulls[k]!;
          if (h.intersects(this.candidate)) advance = Math.max(advance, h.exitAlong(dir, margin));
        }
        if (!advance) {
          this.particle.center.copy(p);
          best = distance;
          break;
        }
        distance += advance;
        p.addScaledVector(dir, advance);
      }
    }
  }
}

function hasVolume(points: Vector3[]): boolean {
  if (points.length < 4) return false;
  const origin = points[0]!, a = new Vector3(), b = new Vector3(), normal = new Vector3();
  for (const p of points) {
    b.subVectors(p, origin);
    if (b.lengthSq() > a.lengthSq()) a.copy(b);
  }
  for (const p of points) {
    b.subVectors(p, origin).cross(a);
    if (b.lengthSq() > normal.lengthSq()) normal.copy(b);
  }
  normal.normalize();
  return points.some(p => Math.abs(normal.dot(b.subVectors(p, origin))) > 1e-8);
}

/** Fit supports in inverse-bind bone space, even when called on an animated rig. */
export function buildBoneConvexHulls(mesh: SkinnedMesh, options: BoneHullOptions = {}): BoneConvexHullSet {
  const threshold = options.weightThreshold ?? 0.35, margin = options.skinMarginM ?? 0.006;
  if (!(threshold >= 0 && threshold <= 1) || !Number.isFinite(margin) || margin < 0) {
    throw new RangeError('Expected a skin weight in [0, 1] and a nonnegative skin margin');
  }
  const geometry = mesh.geometry, skeleton = mesh.skeleton;
  const positions = geometry.getAttribute('position');
  const joints = geometry.getAttribute('skinIndex'), weights = geometry.getAttribute('skinWeight');
  if (!skeleton || positions?.itemSize !== 3 || joints?.itemSize !== 4 || weights?.itemSize !== 4 ||
      joints.count !== positions.count || weights.count !== positions.count) {
    throw new Error('Body hulls require a bound skin with four influences per vertex');
  }
  const allowed = options.boneNames && new Set(options.boneNames);
  const groups = skeleton.bones.map((): Vector3[] => []);
  for (let i = 0; i < positions.count; i++) {
    let index = -1, weight = 0;
    for (let j = 0; j < 4; j++) {
      const w = weights.getComponent(i, j);
      if (w > weight) {
        weight = w;
        index = joints.getComponent(i, j);
      }
    }
    if (!weight || weight < threshold) continue;
    const bone = skeleton.bones[index];
    if (!bone) throw new RangeError('Unknown dominant bone index');
    if (allowed && !allowed.has(bone.name)) continue;
    const p = new Vector3().fromBufferAttribute(positions, i)
      .applyMatrix4(mesh.bindMatrix).applyMatrix4(skeleton.boneInverses[index]!);
    if (!Number.isFinite(p.x + p.y + p.z)) throw new RangeError('Invalid body position');
    groups[index]!.push(p);
  }
  const hulls: Hull[] = [];
  for (let i = 0; i < groups.length; i++) {
    if (hasVolume(groups[i]!)) hulls.push(new Hull(skeleton.bones[i]!, i, groups[i]!));
  }
  return new HullSet(mesh, hulls, margin);
}
