import {
  DataTexture, LinearFilter, NoColorSpace, RGBAFormat, UnsignedByteType, Vector3,
  type BufferAttribute, type BufferGeometry, type InterleavedBufferAttribute, type SkinnedMesh,
} from 'three/webgpu';
import { clamp01 } from '../arkitNames.js';

type Attribute = BufferAttribute | InterleavedBufferAttribute;

function finiteWeight(weights: ArrayLike<number>, i: number): number {
  const value = weights[i] ?? 0;
  return Number.isFinite(value) ? value : 0;
}

function snapshot(attribute: Attribute, size: 3 | 4): Float32Array {
  const data = new Float32Array(attribute.count * size);
  for (let i = 0, j = 0; i < attribute.count; i++, j += size) {
    data[j] = attribute.getX(i);
    data[j + 1] = attribute.getY(i);
    data[j + 2] = attribute.getZ(i);
    if (size === 4) data[j + 3] = attribute.getW(i);
  }
  return data;
}

/** Expand set bits to a dense work list in vertex order without scanning every vertex. */
function unpackVertices(bits: Uint32Array, start: number, words: number, out: Uint32Array): number {
  let count = 0;
  for (let i = 0; i < words; i++) {
    let word = bits[start + i]!;
    while (word) {
      out[count++] = i * 32 + 31 - Math.clz32(word & -word);
      word &= word - 1;
    }
  }
  return count;
}

function sparseMorph(
  target: Attribute, rest: Float32Array, relative: boolean, frames: ReturnType<typeof incidentEdges>,
) {
  const vertices: number[] = [], deltas: number[] = [];
  if (target.count * 3 !== rest.length) throw new RangeError('Mismatched morph vertex count.');
  // Two small bitsets per morph: moved vertices and all incident frames.
  // A stationary vertex also needs a new frame when its neighbor moves.
  const words = Math.ceil(target.count / 32);
  const membership = new Uint32Array(words * 2);
  for (let i = 0, j = 0; i < target.count; i++, j += 3) {
    const x = target.getX(i) - (relative ? 0 : rest[j]!);
    const y = target.getY(i) - (relative ? 0 : rest[j + 1]!);
    const z = target.getZ(i) - (relative ? 0 : rest[j + 2]!);
    if (x === 0 && y === 0 && z === 0) continue;
    vertices.push(i);
    deltas.push(x, y, z);
    membership[i >>> 5]! |= 1 << (i & 31);
    membership[words + (i >>> 5)]! |= 1 << (i & 31);
    for (let k = frames.offsets[i]!; k < frames.offsets[i + 1]!; k++) {
      const other = frames.ends[k]!;
      membership[words + (other >>> 5)]! |= 1 << (other & 31);
    }
  }
  const Index = target.count <= 65536 ? Uint16Array : Uint32Array;
  return { membership, vertices: new Index(vertices), deltas: new Float32Array(deltas) };
}

/**
 * The two other vertices of each incident triangle, in winding order. Each
 * vertex owns a contiguous range of pairs in [offsets[i], offsets[i + 1]).
 */
function incidentEdges(geometry: BufferGeometry, count: number) {
  const index = geometry.index;
  const length = index?.count ?? count;
  const offsets = new Uint32Array(count + 1);
  const Index = count <= 65536 ? Uint16Array : Uint32Array;
  const ends = new Index(length * 2);
  for (let i = 0; i + 2 < length; i += 3) {
    for (let k = i; k < i + 3; k++) offsets[(index?.getX(k) ?? k) + 1]! += 2;
  }
  for (let i = 0; i < count; i++) offsets[i + 1]! += offsets[i]!;
  const cursor = offsets.slice();
  function add(i: number, a: number, b: number) {
    const j = cursor[i]!;
    ends[j] = a;
    ends[j + 1] = b;
    cursor[i] = j + 2;
  }
  for (let i = 0; i + 2 < length; i += 3) {
    const a = index?.getX(i) ?? i, b = index?.getX(i + 1) ?? i + 1, c = index?.getX(i + 2) ?? i + 2;
    add(a, b, c);
    add(b, c, a);
    add(c, a, b);
  }
  return { offsets, ends };
}

/**
 * Store F_rest^T times each authored vector. At runtime we only have to
 * multiply by F_pose to get the rotation F_pose * F_rest^T. A vertex split
 * at a UV seam keeps its own normal and tangent, including any artist edits.
 */
function restFrames(geometry: BufferGeometry, rest: Float32Array, normals: Float32Array, tangents?: Float32Array) {
  const count = rest.length / 3;
  const { offsets, ends } = incidentEdges(geometry, count);
  const coefficients = new Float32Array(ends.length);
  const localNormal = new Float32Array(normals.length);
  const localTangent = tangents && new Float32Array(normals.length);
  const center = new Vector3(), a = new Vector3(), b = new Vector3(), cross = new Vector3();
  const authored = new Vector3(), direction = new Vector3();
  const n = new Vector3(), t = new Vector3(), bitangent = new Vector3();

  for (let i = 0; i < count; i++) {
    center.fromArray(rest, 3 * i);
    n.setScalar(0);
    t.setScalar(0);
    direction.setScalar(0);
    if (tangents) direction.fromArray(tangents, 4 * i);
    for (let j = offsets[i]!; j < offsets[i + 1]!; j += 2) {
      a.fromArray(rest, 3 * ends[j]!).sub(center);
      b.fromArray(rest, 3 * ends[j + 1]!).sub(center);
      cross.crossVectors(a, b);
      const area = cross.length();
      if (area === 0) continue;
      n.add(cross);
      if (direction.lengthSq() === 0) direction.copy(a).normalize();
      // Project the rest tangent onto each triangle using the inverse edge
      // Gram matrix, weighted by double area. No UV derivatives at runtime.
      const da = direction.dot(a), db = direction.dot(b), ab = a.dot(b);
      coefficients[j] = (da * b.lengthSq() - db * ab) / area;
      coefficients[j + 1] = (db * a.lengthSq() - da * ab) / area;
      t.addScaledVector(a, coefficients[j]!).addScaledVector(b, coefficients[j + 1]!);
    }
    n.normalize();
    bitangent.crossVectors(n, t).normalize();
    if (bitangent.lengthSq() === 0) continue;
    t.crossVectors(bitangent, n);
    authored.fromArray(normals, 3 * i).normalize();
    localNormal[3 * i] = authored.dot(t);
    localNormal[3 * i + 1] = authored.dot(bitangent);
    localNormal[3 * i + 2] = authored.dot(n);
    if (localTangent) {
      direction.normalize();
      localTangent[3 * i] = direction.dot(t);
      localTangent[3 * i + 1] = direction.dot(bitangent);
      localTangent[3 * i + 2] = direction.dot(n);
    }
  }
  return { offsets, ends, coefficients, localNormal, localTangent };
}

/**
 * CPU-only bind-space surface frames for POSITION-only morphs. The position
 * attribute stays at rest for Three's GPU morph and skinning stages. Call
 * after writing influences, before rendering. No per-frame scratch objects.
 */
export class PoseCorrectNormalsUpdater {
  readonly vertexCount: number;
  /** Distinct vertices with a nonzero delta in at least one currently active target. */
  activeMorphVertices = 0;
  lastUpdateMs = 0;
  updateCount = 0;
  private readonly normal: Attribute;
  private readonly tangent?: Attribute;
  private readonly rest: Float32Array;
  private readonly restNormals: Float32Array;
  private readonly restTangents?: Float32Array;
  readonly mesh: SkinnedMesh;
  private readonly frames: ReturnType<typeof restFrames>;
  private readonly morphs: ReturnType<typeof sparseMorph>[];
  private readonly weights: Float64Array;
  private readonly posed: Float64Array;
  private readonly active: Uint32Array;
  private readonly masks: Uint32Array;
  private readonly dirty: Uint32Array;
  private dirtyCount = 0;
  private disposed = false;

  constructor(mesh: SkinnedMesh) {
    this.mesh = mesh;
    const geometry = mesh.geometry;
    const position = geometry.getAttribute('position');
    const normal = geometry.getAttribute('normal'), tangent = geometry.getAttribute('tangent');
    if (!position || !normal || normal.count !== position.count || (tangent && tangent.count !== position.count)) {
      throw new Error('Pose correction requires matching position and normal attributes.');
    }
    if (geometry.morphAttributes.normal?.length || 'tangent' in geometry.morphAttributes) {
      throw new Error('Pose correction requires POSITION-only morphs.');
    }
    this.normal = normal;
    this.tangent = tangent;
    this.vertexCount = position.count;
    this.rest = snapshot(position, 3);
    this.restNormals = snapshot(normal, 3);
    this.restTangents = tangent && snapshot(tangent, 4);
    this.frames = restFrames(geometry, this.rest, this.restNormals, this.restTangents);
    this.morphs = (geometry.morphAttributes.position ?? []).map(
      target => sparseMorph(target, this.rest, geometry.morphTargetsRelative, this.frames),
    );
    this.weights = new Float64Array(this.morphs.length);
    this.posed = new Float64Array(this.rest);
    this.active = new Uint32Array(position.count);
    this.masks = new Uint32Array(Math.ceil(position.count / 32) * 2);
    this.dirty = new Uint32Array(position.count);
  }

  updateIfChanged(epsilon = 1e-4): boolean {
    return this.update(this.mesh.morphTargetInfluences, epsilon);
  }

  update(weights: ArrayLike<number> | undefined = this.mesh.morphTargetInfluences, epsilon = 1e-4): boolean {
    this.lastUpdateMs = 0;
    if (this.disposed || !weights) return false;
    const last = this.weights;
    let changed = false, rebuild = false;
    for (let i = 0; i < last.length; i++) {
      const next = finiteWeight(weights, i), prior = last[i]!;
      // A primitive can expose all 52 channels with only a few live shapes.
      if (next === prior || !this.morphs[i]!.vertices.length) continue;
      if (Math.abs(next - prior) > epsilon) changed = true;
      if ((next === 0) !== (prior === 0)) rebuild = true;
    }
    if (!changed) return false;
    const start = performance.now();
    const { rest, posed, active, morphs } = this;
    // Rebuild from rest to avoid drift over long speech sessions. Touch only
    // the previous/current union, including targets which just switched off.
    for (let k = 0; k < this.activeMorphVertices; k++) {
      const v = active[k]!, p = 3 * v;
      posed[p] = rest[p]!;
      posed[p + 1] = rest[p + 1]!;
      posed[p + 2] = rest[p + 2]!;
    }
    for (let m = 0; m < morphs.length; m++) {
      const weight = last[m] = finiteWeight(weights, m);
      if (weight === 0) continue;
      const { vertices, deltas } = morphs[m]!;
      for (let j = 0, d = 0; j < vertices.length; j++, d += 3) {
        const p = 3 * vertices[j]!;
        posed[p]! += weight * deltas[d]!;
        posed[p + 1]! += weight * deltas[d + 1]!;
        posed[p + 2]! += weight * deltas[d + 2]!;
      }
    }
    // Strength changes alone never change the affected one-rings.
    const priorCount = this.dirtyCount;
    if (rebuild) this.rebuildFrames();
    for (let k = 0; k < this.dirtyCount; k++) this.rotate(this.dirty[k]!);
    if (priorCount || this.dirtyCount) this.flagUpload();
    this.updateCount++;
    this.lastUpdateMs = performance.now() - start;
    return true;
  }

  private rebuildFrames(): void {
    const { masks, dirty, morphs } = this;
    masks.fill(0);
    for (let m = 0; m < morphs.length; m++) {
      if (this.weights[m] === 0) continue;
      const membership = morphs[m]!.membership;
      for (let j = 0; j < masks.length; j++) masks[j]! |= membership[j]!;
    }
    const words = masks.length >>> 1;
    // Restore retired regions exactly before replacing the old work list.
    for (let i = 0; i < this.dirtyCount; i++) {
      const v = dirty[i]!;
      if (!(masks[words + (v >>> 5)]! & (1 << (v & 31)))) this.restore(v);
    }
    this.activeMorphVertices = unpackVertices(masks, 0, words, this.active);
    this.dirtyCount = unpackVertices(masks, words, words, dirty);
  }

  private flagUpload(): void {
    this.normal.needsUpdate = true;
    if (this.tangent) this.tangent.needsUpdate = true;
  }

  private restore(v: number): void {
    const n = this.restNormals, t = this.restTangents, p = 3 * v, q = 4 * v;
    this.normal.setXYZ(v, n[p]!, n[p + 1]!, n[p + 2]!);
    if (t) this.tangent!.setXYZW(v, t[q]!, t[q + 1]!, t[q + 2]!, t[q + 3]!);
  }

  private rotate(v: number): void {
    const { offsets, ends, coefficients, localNormal, localTangent } = this.frames;
    const posed = this.posed, p = 3 * v;
    const x = posed[p]!, y = posed[p + 1]!, z = posed[p + 2]!;
    let nx = 0, ny = 0, nz = 0, tx = 0, ty = 0, tz = 0;
    for (let j = offsets[v]!; j < offsets[v + 1]!; j += 2) {
      const a = 3 * ends[j]!, b = 3 * ends[j + 1]!;
      const ax = posed[a]! - x, ay = posed[a + 1]! - y, az = posed[a + 2]! - z;
      const bx = posed[b]! - x, by = posed[b + 1]! - y, bz = posed[b + 2]! - z;
      nx += ay * bz - az * by;
      ny += az * bx - ax * bz;
      nz += ax * by - ay * bx;
      const u = coefficients[j]!, w = coefficients[j + 1]!;
      tx += u * ax + w * bx;
      ty += u * ay + w * by;
      tz += u * az + w * bz;
    }
    let bx = ny * tz - nz * ty, by = nz * tx - nx * tz, bz = nx * ty - ny * tx;
    const n2 = nx * nx + ny * ny + nz * nz, b2 = bx * bx + by * by + bz * bz;
    const nu = localNormal[p]!, nv = localNormal[p + 1]!, nw = localNormal[p + 2]!;
    if (!(n2 > 0 && b2 > 0) || (nu === 0 && nv === 0 && nw === 0)) {
      this.restore(v);
      return;
    }
    const sn = 1 / Math.sqrt(n2), sb = 1 / Math.sqrt(b2);
    nx *= sn; ny *= sn; nz *= sn;
    bx *= sb; by *= sb; bz *= sb;
    tx = by * nz - bz * ny;
    ty = bz * nx - bx * nz;
    tz = bx * ny - by * nx;
    this.normal.setXYZ(v, nu * tx + nv * bx + nw * nx, nu * ty + nv * by + nw * ny, nu * tz + nv * bz + nw * nz);
    if (localTangent) {
      const u = localTangent[p]!, w = localTangent[p + 1]!, h = localTangent[p + 2]!;
      this.tangent!.setXYZW(v, u * tx + w * bx + h * nx, u * ty + w * by + h * ny, u * tz + w * bz + h * nz,
        this.restTangents![4 * v + 3]!);
    }
  }

  /** Restore authored data if the geometry outlives this updater. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.activeMorphVertices = 0;
    for (let k = 0; k < this.dirtyCount; k++) this.restore(this.dirty[k]!);
    if (this.dirtyCount) this.flagUpload();
    this.dirtyCount = 0;
  }
}

export function createPoseCorrectNormalsUpdater(mesh: SkinnedMesh): PoseCorrectNormalsUpdater {
  return new PoseCorrectNormalsUpdater(mesh);
}

export interface ArkitWrinkleWeights {
  nasolabial: number;
  glabella: number;
  forehead: number;
  crowsFeet: number;
  jawOpen: number;
}

type Dictionary = Readonly<Record<string, number>> | undefined;

function channel(values: ArrayLike<number> | undefined, index: number | undefined): number {
  return clamp01(index === undefined ? 0 : values?.[index] ?? 0);
}

/** Use a caller-owned result for allocation-free sampling in the frame loop. */
export function computeArkitWrinkleWeights(
  influences: ArrayLike<number> | undefined,
  dictionary: Dictionary,
  out: ArkitWrinkleWeights = { nasolabial: 0, glabella: 0, forehead: 0, crowsFeet: 0, jawOpen: 0 },
): ArkitWrinkleWeights {
  const d = dictionary, w = influences;
  const smile = Math.max(channel(w, d?.mouthSmileLeft), channel(w, d?.mouthSmileRight));
  const cheek = Math.max(channel(w, d?.cheekSquintLeft), channel(w, d?.cheekSquintRight));
  out.nasolabial = Math.max(smile, cheek, channel(w, d?.noseSneerLeft), channel(w, d?.noseSneerRight));
  out.glabella = Math.max(channel(w, d?.browDownLeft), channel(w, d?.browDownRight));
  out.forehead = Math.max(channel(w, d?.browInnerUp), channel(w, d?.browOuterUpLeft), channel(w, d?.browOuterUpRight));
  out.crowsFeet = Math.max(cheek, channel(w, d?.eyeSquintLeft), channel(w, d?.eyeSquintRight), smile * 0.5);
  out.jawOpen = channel(w, d?.jawOpen);
  return out;
}

function crease(distance: number, width: number, along: number, extent: number): number {
  return Math.exp(-0.5 * ((distance / width) ** 2 + (along / extent) ** 2));
}

/** Independent linear crease masks on the portrait head UV chart, with glTF's top-left origin. */
export function createDefaultArkitWrinkleTexture(): DataTexture {
  const size = 128, pixels = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    const v = (y + 0.5) / size;
    for (let x = 0; x < size; x++) {
      const u = Math.abs((x + 0.5) / size - 0.5);
      const i = (y * size + x) * 4;
      const fold = (v - 0.495) / 0.115;
      const temple = u - 0.098;
      const brow = v + 0.65 * u * u + 0.0015 * Math.sin(108 * u);
      pixels[i] = Math.round(255 * crease(u - (0.046 + 0.041 * fold - 0.018 * fold * fold), 0.005, v - 0.55, 0.046));
      pixels[i + 1] = Math.round(255 * crease(u - 0.01 - 2.2 * (v - 0.315) ** 2, 0.004, v - 0.302, 0.026));
      pixels[i + 2] = Math.round(255 * Math.max(
        crease(brow - 0.18, 0.004, u, 0.066) * 0.66,
        crease(brow - 0.21, 0.004, u, 0.075),
        crease(brow - 0.239, 0.004, u, 0.062) * 0.8,
      ));
      pixels[i + 3] = Math.round(255 * Math.max(
        crease(v - 0.364 + 0.58 * temple, 0.004, temple - 0.027, 0.016),
        crease(v - 0.37 - 0.06 * temple, 0.004, temple - 0.03, 0.018),
        crease(v - 0.376 - 0.64 * temple, 0.004, temple - 0.027, 0.016),
      ));
    }
  }
  const texture = new DataTexture(pixels, size, size, RGBAFormat, UnsignedByteType);
  texture.name = 'ARKit wrinkle masks';
  texture.colorSpace = NoColorSpace;
  texture.minFilter = texture.magFilter = LinearFilter;
  texture.generateMipmaps = false;
  texture.needsUpdate = true;
  return texture;
}
