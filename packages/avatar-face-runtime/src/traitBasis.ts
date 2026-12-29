import {
  BufferAttribute, BufferGeometry, Float32BufferAttribute, Matrix4, SkinnedMesh,
  type InterleavedBufferAttribute, type Object3D, type Skeleton,
} from 'three/webgpu';
import {
  CANONICAL_TRAIT_IDS, isCanonicalTraitId, type AvatarTraitId,
} from './avatarRecipe.ts';

/** ASCII 'F','3','D','T' as little-endian uint32. */
export const TRAIT_BASIS_MAGIC = 0x54443346;
export const TRAIT_BASIS_VERSION = 1;
const HEADER_PREFIX_BYTES = 16;
const SEAM_WELD_EPS = 1e-5;
const SEAM_CELL_SCALE = 1 / SEAM_WELD_EPS;
const HARD_EDGE_DOT = 0.999;

export type TraitBasisTier = 'desktop' | 'mobile';
export type TraitBasisQuantization = 'int16_scale' | 'float32';
export type TraitScope = 'body' | 'face';

export interface TraitBasisMeshHeaderEntry {
  scale: number;
  count: number;
  indicesByteOffset: number;
  deltasByteOffset: number;
}

export interface TraitBasisTraitHeader {
  name: AvatarTraitId;
  scope: TraitScope;
  meshes: Record<string, TraitBasisMeshHeaderEntry>;
  jointDeltas?: Record<string, [number, number, number]>;
  socketDeltas?: Record<string, [number, number, number]>;
}

export interface TraitBasisHeader {
  version: 1;
  assetId: string;
  tier: TraitBasisTier;
  quantization: TraitBasisQuantization;
  meshes: Record<string, { vertexCount: number }>;
  traits: TraitBasisTraitHeader[];
}

export interface TraitMeshDelta {
  readonly count: number;
  readonly scale: number;
  readonly indices: Uint32Array;
  readonly deltas: Float32Array;
}

export interface AvatarTraitEntry {
  readonly name: AvatarTraitId;
  readonly scope: TraitScope;
  readonly meshes: Readonly<Record<string, TraitMeshDelta>>;
  readonly jointDeltas: Readonly<Record<string, readonly [number, number, number]>>;
  readonly socketDeltas: Readonly<Record<string, readonly [number, number, number]>>;
}

export interface AvatarTraitBasis {
  readonly version: 1;
  readonly assetId: string;
  readonly tier: TraitBasisTier;
  readonly quantization: TraitBasisQuantization;
  readonly meshes: Readonly<Record<string, { readonly vertexCount: number }>>;
  readonly traits: readonly AvatarTraitEntry[];
  readonly byName: ReadonlyMap<AvatarTraitId, AvatarTraitEntry>;
}

export type TraitWeightsInput = Readonly<Partial<Record<AvatarTraitId, number>>>;
export type TraitTarget = SkinnedMesh | BufferGeometry;
export type TraitMeshTargets = Readonly<Record<string, TraitTarget>> | readonly SkinnedMesh[];

export interface TraitApplyResult {
  readonly jointDeltas: Map<string, [number, number, number]>;
  readonly socketDeltas: Map<string, [number, number, number]>;
  /** Merged bone + socket translation deltas ready for AvatarProportionSolver.apply(). */
  readonly jointPositionDeltas: Map<string, [number, number, number]>;
  readonly affectedVertices: number;
}

export interface CommitBakeTraitsOptions {
  /** Clone position/normal streams onto owned geometry before baking (default: true). */
  cloneGeometries?: boolean;
  /** Relocate neutral bone/socket positions and replace skeleton.boneInverses without mutating shared arrays (default: true). */
  relocateBones?: boolean;
  /** Optional scene/rig root used to locate Socket_* nodes outside skeleton.bones. */
  root?: Object3D;
}

export interface TraitCommitBakeResult extends TraitApplyResult {
  readonly postCommitTraitMorphCount: 0;
  readonly bakedGeometries: Map<string, BufferGeometry>;
  readonly boneInverses?: Matrix4[];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function asBytes(input: ArrayBuffer | Uint8Array): Uint8Array {
  return input instanceof Uint8Array ? input : new Uint8Array(input);
}

function parseDeltaMap(
  raw: unknown,
  label: string,
): Record<string, readonly [number, number, number]> {
  const out: Record<string, readonly [number, number, number]> = {};
  if (raw === undefined) return out;
  if (!isRecord(raw)) throw new TypeError(`Invalid ${label} map in F3DT header`);
  for (const [key, val] of Object.entries(raw)) {
    if (!key) throw new TypeError(`Empty key in ${label}`);
    if (
      !Array.isArray(val) || val.length !== 3 ||
      typeof val[0] !== 'number' || typeof val[1] !== 'number' || typeof val[2] !== 'number' ||
      !Number.isFinite(val[0]) || !Number.isFinite(val[1]) || !Number.isFinite(val[2])
    ) {
      throw new RangeError(`Invalid 3D delta for ${label}.${key}`);
    }
    out[key] = [val[0], val[1], val[2]] as const;
  }
  return out;
}

/**
 * Parse a compact binary F3DT 14-trait basis buffer with strict magic, version,
 * header, bounds, index-range, and finite-value validation.
 */
export function parseTraitBasis(buffer: ArrayBuffer | Uint8Array): AvatarTraitBasis {
  const bytes = asBytes(buffer);
  if (bytes.byteLength < HEADER_PREFIX_BYTES) {
    throw new RangeError('F3DT buffer truncated before 16-byte header');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = view.getUint32(0, true);
  if (magic !== TRAIT_BASIS_MAGIC) {
    throw new Error(`Invalid F3DT magic: 0x${magic.toString(16).padStart(8, '0')}`);
  }
  const version = view.getUint32(4, true);
  if (version !== TRAIT_BASIS_VERSION) {
    throw new Error(`Unsupported F3DT version: ${version}`);
  }
  const headerJsonByteLength = view.getUint32(8, true);
  const reserved = view.getUint32(12, true);
  if (reserved !== 0) {
    throw new Error(`Non-zero F3DT reserved header field: ${reserved}`);
  }
  if (headerJsonByteLength === 0 || (headerJsonByteLength & 3) !== 0) {
    throw new RangeError(`F3DT headerJsonByteLength must be a positive 4-byte multiple (got ${headerJsonByteLength})`);
  }
  const payloadStart = HEADER_PREFIX_BYTES + headerJsonByteLength;
  if (payloadStart > bytes.byteLength) {
    throw new RangeError('F3DT headerJsonByteLength exceeds buffer size');
  }
  const payloadBytes = bytes.byteLength - payloadStart;
  const headerText = new TextDecoder('utf-8', { fatal: true }).decode(
    bytes.subarray(HEADER_PREFIX_BYTES, payloadStart),
  );
  let header: unknown;
  try {
    header = JSON.parse(headerText);
  } catch (err) {
    throw new SyntaxError(`Invalid F3DT JSON header: ${err instanceof Error ? err.message : String(err)}`);
  }
  if (!isRecord(header)) throw new TypeError('Expected F3DT JSON header object');
  if (header.version !== 1) throw new Error(`F3DT JSON version mismatch: ${String(header.version)}`);
  if (typeof header.assetId !== 'string' || header.assetId.length === 0) {
    throw new TypeError('F3DT header requires non-empty assetId');
  }
  if (header.tier !== 'desktop' && header.tier !== 'mobile') {
    throw new TypeError(`Invalid F3DT tier: ${String(header.tier)}`);
  }
  if (header.quantization !== 'int16_scale' && header.quantization !== 'float32') {
    throw new TypeError(`Invalid F3DT quantization: ${String(header.quantization)}`);
  }
  if (!isRecord(header.meshes)) throw new TypeError('F3DT header requires meshes map');
  const meshes: Record<string, { readonly vertexCount: number }> = {};
  for (const [meshName, info] of Object.entries(header.meshes)) {
    if (!meshName || !isRecord(info) || typeof info.vertexCount !== 'number' ||
      !Number.isInteger(info.vertexCount) || info.vertexCount <= 0) {
      throw new RangeError(`Invalid F3DT mesh entry "${meshName}"`);
    }
    meshes[meshName] = Object.freeze({ vertexCount: info.vertexCount });
  }
  if (!Array.isArray(header.traits)) throw new TypeError('F3DT header requires traits array');

  const quantization: TraitBasisQuantization = header.quantization;
  const deltaElementBytes = quantization === 'int16_scale' ? 2 : 4;
  const traits: AvatarTraitEntry[] = [];
  const byName = new Map<AvatarTraitId, AvatarTraitEntry>();

  for (let t = 0; t < header.traits.length; t++) {
    const rawTrait = header.traits[t];
    if (!isRecord(rawTrait)) throw new TypeError(`Invalid F3DT trait entry at index ${t}`);
    if (!isCanonicalTraitId(rawTrait.name)) {
      throw new Error(`Unknown F3DT trait name "${String(rawTrait.name)}"`);
    }
    if (byName.has(rawTrait.name)) {
      throw new Error(`Duplicate F3DT trait "${rawTrait.name}"`);
    }
    if (rawTrait.scope !== 'body' && rawTrait.scope !== 'face') {
      throw new TypeError(`Invalid scope for trait "${rawTrait.name}": ${String(rawTrait.scope)}`);
    }
    if (!isRecord(rawTrait.meshes)) {
      throw new TypeError(`Trait "${rawTrait.name}" requires meshes map`);
    }

    const meshDeltas: Record<string, TraitMeshDelta> = {};
    for (const [meshName, rawEntry] of Object.entries(rawTrait.meshes)) {
      const meshMeta = meshes[meshName];
      if (!meshMeta) {
        throw new Error(`Trait "${rawTrait.name}" references undeclared mesh "${meshName}"`);
      }
      if (!isRecord(rawEntry)) {
        throw new TypeError(`Invalid mesh delta entry "${rawTrait.name}.${meshName}"`);
      }
      const { scale, count, indicesByteOffset, deltasByteOffset } = rawEntry;
      if (typeof scale !== 'number' || !Number.isFinite(scale) || scale < 0) {
        throw new RangeError(`Invalid scale for "${rawTrait.name}.${meshName}"`);
      }
      if (typeof count !== 'number' || !Number.isInteger(count) || count < 0 || count > meshMeta.vertexCount) {
        throw new RangeError(`Invalid vertex count for "${rawTrait.name}.${meshName}"`);
      }
      if (
        typeof indicesByteOffset !== 'number' || !Number.isInteger(indicesByteOffset) || indicesByteOffset < 0 ||
        typeof deltasByteOffset !== 'number' || !Number.isInteger(deltasByteOffset) || deltasByteOffset < 0
      ) {
        throw new RangeError(`Invalid payload byte offset for "${rawTrait.name}.${meshName}"`);
      }
      if (count === 0) {
        meshDeltas[meshName] = {
          count: 0,
          scale,
          indices: new Uint32Array(0),
          deltas: new Float32Array(0),
        };
        continue;
      }

      if ((indicesByteOffset & 3) !== 0) {
        throw new RangeError(`Unaligned indicesByteOffset for "${rawTrait.name}.${meshName}"`);
      }
      if ((deltasByteOffset % deltaElementBytes) !== 0) {
        throw new RangeError(`Unaligned deltasByteOffset for "${rawTrait.name}.${meshName}"`);
      }
      const indicesBytes = count * 4;
      const deltasBytes = count * 3 * deltaElementBytes;
      if (indicesByteOffset + indicesBytes > payloadBytes || deltasByteOffset + deltasBytes > payloadBytes) {
        throw new RangeError(`Payload slice out of bounds for "${rawTrait.name}.${meshName}"`);
      }

      const indices = new Uint32Array(count);
      const deltas = new Float32Array(count * 3);
      const idxBase = payloadStart + indicesByteOffset;
      const delBase = payloadStart + deltasByteOffset;
      const vertexLimit = meshMeta.vertexCount;

      for (let i = 0; i < count; i++) {
        const vIdx = view.getUint32(idxBase + i * 4, true);
        if (vIdx >= vertexLimit) {
          throw new RangeError(
            `Vertex index ${vIdx} out of bounds [0..${vertexLimit - 1}] in "${rawTrait.name}.${meshName}"`,
          );
        }
        indices[i] = vIdx;
      }

      if (quantization === 'int16_scale') {
        const factor = scale / 32767;
        for (let i = 0; i < count * 3; i++) {
          const q = view.getInt16(delBase + i * 2, true);
          const v = q * factor;
          if (!Number.isFinite(v)) {
            throw new RangeError(`Non-finite decoded delta in "${rawTrait.name}.${meshName}"`);
          }
          deltas[i] = v;
        }
      } else {
        for (let i = 0; i < count * 3; i++) {
          const v = view.getFloat32(delBase + i * 4, true);
          if (!Number.isFinite(v)) {
            throw new RangeError(`Non-finite float32 delta in "${rawTrait.name}.${meshName}"`);
          }
          deltas[i] = v;
        }
      }

      meshDeltas[meshName] = { count, scale, indices, deltas };
    }

    const entry: AvatarTraitEntry = {
      name: rawTrait.name,
      scope: rawTrait.scope,
      meshes: meshDeltas,
      jointDeltas: parseDeltaMap(rawTrait.jointDeltas, `${rawTrait.name}.jointDeltas`),
      socketDeltas: parseDeltaMap(rawTrait.socketDeltas, `${rawTrait.name}.socketDeltas`),
    };
    traits.push(entry);
    byName.set(entry.name, entry);
  }

  return {
    version: 1,
    assetId: header.assetId,
    tier: header.tier,
    quantization,
    meshes,
    traits,
    byName,
  };
}

function align4(n: number): number {
  return (n + 3) & ~3;
}

/**
 * Serialize an AvatarTraitBasis into the compact binary F3DT format (roundtrip-compatible
 * with parseTraitBasis and Python offline basis writers).
 */
export function serializeTraitBasis(basis: Omit<AvatarTraitBasis, 'byName'>): Uint8Array {
  if (basis.version !== 1) throw new Error(`Unsupported F3DT version: ${String(basis.version)}`);
  if (!basis.assetId) throw new TypeError('F3DT assetId must be non-empty');
  const quantization = basis.quantization;
  const payloadParts: Uint8Array[] = [];
  let payloadCursor = 0;

  const headerTraits: TraitBasisTraitHeader[] = [];
  for (const trait of basis.traits) {
    if (!isCanonicalTraitId(trait.name)) {
      throw new Error(`Unknown F3DT trait name "${String(trait.name)}"`);
    }
    const headerMeshes: Record<string, TraitBasisMeshHeaderEntry> = {};
    for (const [meshName, entry] of Object.entries(trait.meshes)) {
      const meshMeta = basis.meshes[meshName];
      if (!meshMeta) throw new Error(`Trait "${trait.name}" references undeclared mesh "${meshName}"`);
      const count = entry.count;
      if (entry.indices.length !== count || entry.deltas.length !== count * 3) {
        throw new RangeError(`Mismatched sparse buffer lengths for "${trait.name}.${meshName}"`);
      }
      if (count === 0) {
        headerMeshes[meshName] = { scale: 0, count: 0, indicesByteOffset: 0, deltasByteOffset: 0 };
        continue;
      }

      // Write 4-byte aligned uint32 indices.
      const indicesByteOffset = payloadCursor;
      const idxBuf = new Uint8Array(count * 4);
      const idxView = new DataView(idxBuf.buffer);
      for (let i = 0; i < count; i++) {
        const vIdx = entry.indices[i]!;
        if (vIdx >= meshMeta.vertexCount) {
          throw new RangeError(`Vertex index ${vIdx} exceeds vertexCount ${meshMeta.vertexCount}`);
        }
        idxView.setUint32(i * 4, vIdx, true);
      }
      payloadParts.push(idxBuf);
      payloadCursor += idxBuf.byteLength;

      // Write 4-byte aligned deltas (padded to 4-byte boundary after int16 stream).
      const deltasByteOffset = payloadCursor;
      let scale = 0;
      if (quantization === 'int16_scale') {
        for (let i = 0; i < count * 3; i++) {
          const v = entry.deltas[i]!;
          if (!Number.isFinite(v)) throw new RangeError(`Non-finite delta in "${trait.name}.${meshName}"`);
          const a = Math.abs(v);
          if (a > scale) scale = a;
        }
        const rawDeltaBytes = count * 6;
        const paddedDeltaBytes = align4(rawDeltaBytes);
        const delBuf = new Uint8Array(paddedDeltaBytes);
        const delView = new DataView(delBuf.buffer);
        const invScale = scale > 0 ? 32767 / scale : 0;
        for (let i = 0; i < count * 3; i++) {
          const q = Math.max(-32767, Math.min(32767, Math.round(entry.deltas[i]! * invScale)));
          delView.setInt16(i * 2, q, true);
        }
        payloadParts.push(delBuf);
        payloadCursor += paddedDeltaBytes;
      } else {
        const delBuf = new Uint8Array(count * 12);
        const delView = new DataView(delBuf.buffer);
        for (let i = 0; i < count * 3; i++) {
          const v = entry.deltas[i]!;
          if (!Number.isFinite(v)) throw new RangeError(`Non-finite delta in "${trait.name}.${meshName}"`);
          const a = Math.abs(v);
          if (a > scale) scale = a;
          delView.setFloat32(i * 4, v, true);
        }
        payloadParts.push(delBuf);
        payloadCursor += delBuf.byteLength;
      }

      headerMeshes[meshName] = { scale, count, indicesByteOffset, deltasByteOffset };
    }

    const headerTrait: TraitBasisTraitHeader = {
      name: trait.name,
      scope: trait.scope,
      meshes: headerMeshes,
    };
    if (Object.keys(trait.jointDeltas).length > 0) {
      headerTrait.jointDeltas = Object.fromEntries(
        Object.entries(trait.jointDeltas).map(([k, v]) => [k, [v[0], v[1], v[2]] as [number, number, number]]),
      );
    }
    if (Object.keys(trait.socketDeltas).length > 0) {
      headerTrait.socketDeltas = Object.fromEntries(
        Object.entries(trait.socketDeltas).map(([k, v]) => [k, [v[0], v[1], v[2]] as [number, number, number]]),
      );
    }
    headerTraits.push(headerTrait);
  }

  const headerObj: TraitBasisHeader = {
    version: 1,
    assetId: basis.assetId,
    tier: basis.tier,
    quantization,
    meshes: Object.fromEntries(
      Object.entries(basis.meshes).map(([k, v]) => [k, { vertexCount: v.vertexCount }]),
    ),
    traits: headerTraits,
  };
  const rawJson = new TextEncoder().encode(JSON.stringify(headerObj));
  const paddedJsonLen = align4(rawJson.byteLength);
  const totalBytes = HEADER_PREFIX_BYTES + paddedJsonLen + payloadCursor;
  const out = new Uint8Array(totalBytes);
  const outView = new DataView(out.buffer);
  outView.setUint32(0, TRAIT_BASIS_MAGIC, true);
  outView.setUint32(4, TRAIT_BASIS_VERSION, true);
  outView.setUint32(8, paddedJsonLen, true);
  outView.setUint32(12, 0, true);
  out.set(rawJson, HEADER_PREFIX_BYTES);
  out.fill(0x20, HEADER_PREFIX_BYTES + rawJson.byteLength, HEADER_PREFIX_BYTES + paddedJsonLen);

  let writeOffset = HEADER_PREFIX_BYTES + paddedJsonLen;
  for (const part of payloadParts) {
    out.set(part, writeOffset);
    writeOffset += part.byteLength;
  }
  return out;
}

type GeometryAttribute = BufferAttribute | InterleavedBufferAttribute;

function snapshotFloat32(attr: GeometryAttribute, itemSize: number): Float32Array {
  const out = new Float32Array(attr.count * itemSize);
  for (let i = 0; i < attr.count; i++) {
    const base = i * itemSize;
    for (let c = 0; c < itemSize; c++) {
      out[base + c] = attr.getComponent(i, c);
    }
  }
  return out;
}

function seamCellHash(cx: number, cy: number, cz: number): number {
  return (Math.imul(cx, 73856093) ^ Math.imul(cy, 19349663) ^ Math.imul(cz, 83492791)) | 0;
}

/**
 * Weld coincident rest-position vertices whose rest normals also agree so smooth
 * normal recomputation stays seamless across UV splits without blurring hard creases.
 */
function buildSeamWeldGroups(restPos: Float32Array, restNorm?: Float32Array): Uint32Array {
  const count = restPos.length / 3;
  const weldGroup = new Uint32Array(count);
  const buckets = new Map<number, number[]>();
  const epsSq = SEAM_WELD_EPS * SEAM_WELD_EPS;

  for (let i = 0; i < count; i++) {
    weldGroup[i] = i;
    const px = restPos[3 * i]!, py = restPos[3 * i + 1]!, pz = restPos[3 * i + 2]!;
    const cx = Math.floor(px * SEAM_CELL_SCALE);
    const cy = Math.floor(py * SEAM_CELL_SCALE);
    const cz = Math.floor(pz * SEAM_CELL_SCALE);
    let matched = -1;

    search:
    for (let dx = -1; dx <= 1; dx++) {
      const hx = Math.imul(cx + dx, 73856093);
      for (let dy = -1; dy <= 1; dy++) {
        const hxy = hx ^ Math.imul(cy + dy, 19349663);
        for (let dz = -1; dz <= 1; dz++) {
          const list = buckets.get((hxy ^ Math.imul(cz + dz, 83492791)) | 0);
          if (!list) continue;
          for (let k = 0; k < list.length; k++) {
            const rep = list[k]!;
            const rx = restPos[3 * rep]! - px;
            const ry = restPos[3 * rep + 1]! - py;
            const rz = restPos[3 * rep + 2]! - pz;
            if (rx * rx + ry * ry + rz * rz > epsSq) continue;
            if (restNorm) {
              const dot = restNorm[3 * rep]! * restNorm[3 * i]! +
                restNorm[3 * rep + 1]! * restNorm[3 * i + 1]! +
                restNorm[3 * rep + 2]! * restNorm[3 * i + 2]!;
              if (dot < HARD_EDGE_DOT) continue;
            }
            matched = rep;
            break search;
          }
        }
      }
    }

    if (matched >= 0) {
      weldGroup[i] = matched;
    } else {
      const key = seamCellHash(cx, cy, cz);
      let list = buckets.get(key);
      if (!list) {
        list = [];
        buckets.set(key, list);
      }
      list.push(i);
    }
  }
  return weldGroup;
}

/**
 * Recompute area-weighted smooth bind-space vertex normals while preserving UV-seam
 * continuity (via weldGroup) and falling back to rest normals on degenerate vertices.
 */
function recomputeSmoothNormals(
  positions: Float32Array,
  indices: ArrayLike<number> | null,
  weldGroup: Uint32Array,
  restNorm: Float32Array | null,
  accum: Float32Array,
  outNormals: Float32Array,
): void {
  const vertexCount = positions.length / 3;
  accum.fill(0);
  const triVertCount = indices ? indices.length : vertexCount;

  for (let i = 0; i + 2 < triVertCount; i += 3) {
    const ia = indices ? indices[i]! : i;
    const ib = indices ? indices[i + 1]! : i + 1;
    const ic = indices ? indices[i + 2]! : i + 2;
    const a = ia * 3, b = ib * 3, c = ic * 3;
    const abx = positions[b]! - positions[a]!;
    const aby = positions[b + 1]! - positions[a + 1]!;
    const abz = positions[b + 2]! - positions[a + 2]!;
    const acx = positions[c]! - positions[a]!;
    const acy = positions[c + 1]! - positions[a + 1]!;
    const acz = positions[c + 2]! - positions[a + 2]!;
    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;

    const ga = weldGroup[ia]! * 3;
    const gb = weldGroup[ib]! * 3;
    const gc = weldGroup[ic]! * 3;
    accum[ga] = accum[ga]! + nx;
    accum[ga + 1] = accum[ga + 1]! + ny;
    accum[ga + 2] = accum[ga + 2]! + nz;
    accum[gb] = accum[gb]! + nx;
    accum[gb + 1] = accum[gb + 1]! + ny;
    accum[gb + 2] = accum[gb + 2]! + nz;
    accum[gc] = accum[gc]! + nx;
    accum[gc + 1] = accum[gc + 1]! + ny;
    accum[gc + 2] = accum[gc + 2]! + nz;
  }

  for (let i = 0; i < vertexCount; i++) {
    const g = weldGroup[i]! * 3;
    const nx = accum[g]!, ny = accum[g + 1]!, nz = accum[g + 2]!;
    const lenSq = nx * nx + ny * ny + nz * nz;
    const p = i * 3;
    if (lenSq > 1e-24) {
      const invLen = 1 / Math.sqrt(lenSq);
      outNormals[p] = nx * invLen;
      outNormals[p + 1] = ny * invLen;
      outNormals[p + 2] = nz * invLen;
    } else if (restNorm) {
      outNormals[p] = restNorm[p]!;
      outNormals[p + 1] = restNorm[p + 1]!;
      outNormals[p + 2] = restNorm[p + 2]!;
    } else {
      outNormals[p] = 0;
      outNormals[p + 1] = 1;
      outNormals[p + 2] = 0;
    }
  }
}

function resolveWeights(input: TraitWeightsInput): Float64Array {
  const weights = new Float64Array(CANONICAL_TRAIT_IDS.length);
  for (let i = 0; i < CANONICAL_TRAIT_IDS.length; i++) {
    const name = CANONICAL_TRAIT_IDS[i]!;
    const raw = input[name];
    if (raw === undefined) continue;
    if (typeof raw !== 'number' || !Number.isFinite(raw)) {
      throw new RangeError(`Invalid trait weight for "${name}"`);
    }
    weights[i] = Math.max(-1, Math.min(1, raw));
  }
  return weights;
}

function accumulateJointAndSocketDeltas(
  basis: AvatarTraitBasis,
  weights: Float64Array,
): {
  jointDeltas: Map<string, [number, number, number]>;
  socketDeltas: Map<string, [number, number, number]>;
  jointPositionDeltas: Map<string, [number, number, number]>;
} {
  const jointDeltas = new Map<string, [number, number, number]>();
  const socketDeltas = new Map<string, [number, number, number]>();
  const jointPositionDeltas = new Map<string, [number, number, number]>();

  const add = (map: Map<string, [number, number, number]>, key: string, d: readonly [number, number, number], w: number) => {
    const existing = map.get(key);
    if (existing) {
      existing[0] += d[0] * w;
      existing[1] += d[1] * w;
      existing[2] += d[2] * w;
    } else {
      map.set(key, [d[0] * w, d[1] * w, d[2] * w]);
    }
  };

  for (let i = 0; i < CANONICAL_TRAIT_IDS.length; i++) {
    const w = weights[i]!;
    if (w === 0) continue;
    const trait = basis.byName.get(CANONICAL_TRAIT_IDS[i]!);
    if (!trait) continue;
    for (const [joint, d] of Object.entries(trait.jointDeltas)) {
      add(jointDeltas, joint, d, w);
      add(jointPositionDeltas, joint, d, w);
    }
    for (const [socket, d] of Object.entries(trait.socketDeltas)) {
      add(socketDeltas, socket, d, w);
      add(jointPositionDeltas, socket, d, w);
    }
  }

  for (const map of [jointDeltas, socketDeltas, jointPositionDeltas]) {
    for (const [k, v] of map) {
      if (v[0] === 0 && v[1] === 0 && v[2] === 0) map.delete(k);
    }
  }

  return { jointDeltas, socketDeltas, jointPositionDeltas };
}

interface MatchedTarget {
  readonly meshKey: string;
  readonly target: TraitTarget;
  readonly geometry: BufferGeometry;
  readonly vertexCount: number;
}

function matchTargets(basis: AvatarTraitBasis, targets: TraitMeshTargets): MatchedTarget[] {
  const entries: Array<[string, TraitTarget]> = Array.isArray(targets)
    ? targets.map(mesh => [mesh.name, mesh] as [string, TraitTarget])
    : Object.entries(targets);

  const basisKeys = Object.keys(basis.meshes);
  const lowerMap = new Map<string, string>(basisKeys.map(k => [k.toLowerCase(), k]));
  const matched: MatchedTarget[] = [];
  const seenKeys = new Set<string>();

  for (const [name, target] of entries) {
    if (!target) continue;
    const basisKey = basis.meshes[name] ? name : lowerMap.get(name.toLowerCase());
    if (!basisKey) continue;
    if (seenKeys.has(basisKey)) {
      throw new Error(`Duplicate trait target for mesh "${basisKey}"`);
    }
    const geometry = target instanceof SkinnedMesh ? target.geometry : target;
    const pos = geometry.getAttribute('position');
    const expected = basis.meshes[basisKey]!.vertexCount;
    if (!pos || pos.itemSize !== 3 || pos.count !== expected) {
      throw new RangeError(
        `Trait basis vertex count mismatch for "${basisKey}": expected ${expected}, got ${pos?.count ?? 0}`,
      );
    }
    seenKeys.add(basisKey);
    matched.push({ meshKey: basisKey, target, geometry, vertexCount: expected });
  }
  return matched;
}

/**
 * Shallow-clone a BufferGeometry for trait baking: allocates fresh owned position
 * and normal Float32BufferAttributes while sharing immutable UV, skin, tangent,
 * index, and split-Head ARKit-52 morphAttributes buffers without duplication.
 */
function cloneGeometryForTraits(source: BufferGeometry): BufferGeometry {
  const cloned = new BufferGeometry();
  cloned.name = source.name;
  if (source.index) cloned.setIndex(source.index);
  for (const [name, attr] of Object.entries(source.attributes)) {
    if (name === 'position' || name === 'normal') {
      cloned.setAttribute(name, new Float32BufferAttribute(snapshotFloat32(attr, attr.itemSize), attr.itemSize));
    } else {
      cloned.setAttribute(name, attr);
    }
  }
  cloned.morphTargetsRelative = source.morphTargetsRelative;
  const dstMorphs = cloned.morphAttributes as Record<string, GeometryAttribute[]>;
  for (const [name, list] of Object.entries(source.morphAttributes)) {
    dstMorphs[name] = list.slice();
  }
  for (const g of source.groups) cloned.addGroup(g.start, g.count, g.materialIndex);
  cloned.userData = { ...source.userData };
  return cloned;
}

interface PreviewTargetState {
  readonly meshKey: string;
  readonly target: TraitTarget;
  readonly sourceGeometry: BufferGeometry;
  readonly sourcePosition: GeometryAttribute;
  readonly sourceNormal: GeometryAttribute | undefined;
  readonly vertexCount: number;
  // Lazily initialized on first non-zero preview scrub so untouched assets never allocate.
  initialized: boolean;
  previewGeometry?: BufferGeometry;
  previewPosition?: Float32BufferAttribute;
  previewNormal?: Float32BufferAttribute;
  neutralPositions?: Float32Array;
  neutralNormals?: Float32Array | null;
  weldGroup?: Uint32Array;
  normalAccum?: Float32Array;
  touchedFlags?: Uint8Array;
}

/**
 * Stateful live-preview trait scrubber for Body and Head meshes.
 * Lazily snapshots neutral position/normal streams without mutating shared source
 * buffers, writes weighted 14-trait deltas in-place into reusable preview buffers,
 * recomputes seam-continuous smooth normals, and returns accumulated joint/socket
 * translation deltas for AvatarProportionSolver synchronization.
 */
export class AvatarTraitApplier {
  readonly basis: AvatarTraitBasis;
  private readonly targets: PreviewTargetState[];
  private disposed = false;

  constructor(basis: AvatarTraitBasis, targets: TraitMeshTargets) {
    this.basis = basis;
    const matched = matchTargets(basis, targets);
    this.targets = matched.map(({ meshKey, target, geometry, vertexCount }) => ({
      meshKey,
      target,
      sourceGeometry: geometry,
      sourcePosition: geometry.getAttribute('position'),
      sourceNormal: geometry.getAttribute('normal'),
      vertexCount,
      initialized: false,
    }));
  }

  private ensurePreviewBuffers(state: PreviewTargetState): void {
    if (state.initialized) return;
    const neutralPositions = snapshotFloat32(state.sourcePosition, 3);
    const neutralNormals = state.sourceNormal ? snapshotFloat32(state.sourceNormal, 3) : null;
    const weldGroup = buildSeamWeldGroups(neutralPositions, neutralNormals ?? undefined);
    const previewPos = new Float32BufferAttribute(new Float32Array(neutralPositions), 3);
    const previewNorm = new Float32BufferAttribute(
      neutralNormals ? new Float32Array(neutralNormals) : new Float32Array(state.vertexCount * 3),
      3,
    );

    if (state.target instanceof SkinnedMesh) {
      const cloned = cloneGeometryForTraits(state.sourceGeometry);
      cloned.setAttribute('position', previewPos);
      cloned.setAttribute('normal', previewNorm);
      state.target.geometry = cloned;
      state.previewGeometry = cloned;
    } else {
      state.sourceGeometry.setAttribute('position', previewPos);
      state.sourceGeometry.setAttribute('normal', previewNorm);
    }

    state.neutralPositions = neutralPositions;
    state.neutralNormals = neutralNormals;
    state.weldGroup = weldGroup;
    state.normalAccum = new Float32Array(state.vertexCount * 3);
    state.touchedFlags = new Uint8Array(state.vertexCount);
    state.previewPosition = previewPos;
    state.previewNormal = previewNorm;
    state.initialized = true;
  }

  /**
   * Apply signed [-1, 1] weights for any subset of the 14 canonical traits into
   * the live preview buffers and return relocated joint/socket deltas.
   */
  applyPreview(weightsInput: TraitWeightsInput): TraitApplyResult {
    if (this.disposed) throw new Error('AvatarTraitApplier has been disposed');
    const weights = resolveWeights(weightsInput);
    const { jointDeltas, socketDeltas, jointPositionDeltas } = accumulateJointAndSocketDeltas(this.basis, weights);

    let hasAnyWeight = false;
    for (let i = 0; i < weights.length; i++) {
      if (weights[i] !== 0) {
        hasAnyWeight = true;
        break;
      }
    }

    if (!hasAnyWeight) {
      // Restore exact neutral buffers if preview buffers were already initialized.
      for (const state of this.targets) {
        if (!state.initialized) continue;
        const posArr = state.previewPosition!.array as Float32Array;
        const normArr = state.previewNormal!.array as Float32Array;
        posArr.set(state.neutralPositions!);
        state.previewPosition!.needsUpdate = true;
        if (state.neutralNormals) {
          normArr.set(state.neutralNormals);
          state.previewNormal!.needsUpdate = true;
        }
        const geo = state.previewGeometry ?? state.sourceGeometry;
        geo.boundingBox = geo.boundingSphere = null;
      }
      return { jointDeltas, socketDeltas, jointPositionDeltas, affectedVertices: 0 };
    }

    let affectedVertices = 0;
    for (const state of this.targets) {
      this.ensurePreviewBuffers(state);
      const posArr = state.previewPosition!.array as Float32Array;
      const normArr = state.previewNormal!.array as Float32Array;
      const touched = state.touchedFlags!;
      posArr.set(state.neutralPositions!);
      touched.fill(0);

      let meshTouched = 0;
      for (let t = 0; t < CANONICAL_TRAIT_IDS.length; t++) {
        const w = weights[t]!;
        if (w === 0) continue;
        const trait = this.basis.byName.get(CANONICAL_TRAIT_IDS[t]!);
        const meshDelta = trait?.meshes[state.meshKey];
        if (!meshDelta || meshDelta.count === 0) continue;
        const { count, indices, deltas } = meshDelta;
        for (let k = 0, d = 0; k < count; k++, d += 3) {
          const v = indices[k]!;
          const p = v * 3;
          posArr[p] = posArr[p]! + w * deltas[d]!;
          posArr[p + 1] = posArr[p + 1]! + w * deltas[d + 1]!;
          posArr[p + 2] = posArr[p + 2]! + w * deltas[d + 2]!;
          if (touched[v] === 0) {
            touched[v] = 1;
            meshTouched++;
          }
        }
      }

      affectedVertices += meshTouched;
      state.previewPosition!.needsUpdate = true;
      const geo = state.previewGeometry ?? state.sourceGeometry;
      if (meshTouched > 0) {
        const indexArr = geo.index ? (geo.index.array as ArrayLike<number>) : null;
        recomputeSmoothNormals(
          posArr, indexArr, state.weldGroup!, state.neutralNormals!, state.normalAccum!, normArr,
        );
        state.previewNormal!.needsUpdate = true;
      } else if (state.neutralNormals) {
        normArr.set(state.neutralNormals);
        state.previewNormal!.needsUpdate = true;
      }
      geo.boundingBox = geo.boundingSphere = null;
      if (state.target instanceof SkinnedMesh) {
        state.target.boundingBox = state.target.boundingSphere = null;
      }
    }

    return { jointDeltas, socketDeltas, jointPositionDeltas, affectedVertices };
  }

  /** Return all preview geometries to their exact neutral bind positions and normals. */
  reset(): void {
    if (this.disposed) return;
    this.applyPreview({});
  }

  /** Restore original source geometry/attributes and dispose preview-owned clones. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const state of this.targets) {
      if (!state.initialized) continue;
      if (state.target instanceof SkinnedMesh) {
        state.target.geometry = state.sourceGeometry;
        state.previewGeometry?.dispose();
      } else {
        state.sourceGeometry.setAttribute('position', state.sourcePosition);
        if (state.sourceNormal) state.sourceGeometry.setAttribute('normal', state.sourceNormal);
        else state.sourceGeometry.deleteAttribute('normal');
      }
      state.previewGeometry = undefined;
      state.initialized = false;
    }
  }
}

/** One-shot helper applying live preview trait deltas without mutating source buffers. */
export function applyTraitsPreview(
  targets: TraitMeshTargets,
  basis: AvatarTraitBasis,
  weights: TraitWeightsInput,
): TraitApplyResult & { applier: AvatarTraitApplier } {
  const applier = new AvatarTraitApplier(basis, targets);
  const result = applier.applyPreview(weights);
  return { ...result, applier };
}

function findRigRoot(skeleton: Skeleton, explicitRoot?: Object3D): Object3D | null {
  if (explicitRoot) return explicitRoot;
  let root: Object3D | null = skeleton.bones[0] ?? null;
  while (root?.parent) root = root.parent;
  return root;
}

/**
 * Deterministic CPU Commit Bake for all 14 static traits:
 * 1. Permanently bakes weighted sparse trait deltas into neutral Body and Head positions
 *    on cloned/owned geometries (leaving 0 trait morph targets; split-Head ARKit-52 stays intact).
 * 2. Recomputes seam-continuous bind-space vertex normals.
 * 3. Relocates neutral transforms for leftEye, rightEye, jaw, and any affected bones/sockets,
 *    and clones + updates skeleton.boneInverses without mutating shared source inverses.
 */
export function commitBakeTraits(
  meshes: TraitMeshTargets,
  skeleton: Skeleton | null | undefined,
  basis: AvatarTraitBasis,
  weightsInput: TraitWeightsInput,
  options: CommitBakeTraitsOptions = {},
): TraitCommitBakeResult {
  const weights = resolveWeights(weightsInput);
  const matched = matchTargets(basis, meshes);
  const { jointDeltas, socketDeltas, jointPositionDeltas } = accumulateJointAndSocketDeltas(basis, weights);
  const cloneGeometries = options.cloneGeometries ?? true;
  const relocateBones = options.relocateBones ?? true;

  const bakedGeometries = new Map<string, BufferGeometry>();
  let affectedVertices = 0;

  for (const { meshKey, target, geometry, vertexCount } of matched) {
    const outGeo = cloneGeometries ? cloneGeometryForTraits(geometry) : geometry;
    let posAttr = outGeo.getAttribute('position');
    if (!(posAttr instanceof BufferAttribute) || !(posAttr.array instanceof Float32Array)) {
      posAttr = new Float32BufferAttribute(snapshotFloat32(posAttr, 3), 3);
      outGeo.setAttribute('position', posAttr);
    }
    const posArr = posAttr.array as Float32Array;
    const restPos = posArr.slice();

    let normAttr = outGeo.getAttribute('normal');
    let restNorm: Float32Array | null = null;
    if (normAttr) {
      restNorm = snapshotFloat32(normAttr, 3);
      if (!(normAttr instanceof BufferAttribute) || !(normAttr.array instanceof Float32Array)) {
        normAttr = new Float32BufferAttribute(new Float32Array(restNorm), 3);
        outGeo.setAttribute('normal', normAttr);
      }
    } else {
      normAttr = new Float32BufferAttribute(new Float32Array(vertexCount * 3), 3);
      outGeo.setAttribute('normal', normAttr);
    }

    const touched = new Uint8Array(vertexCount);
    let meshTouched = 0;
    for (let t = 0; t < CANONICAL_TRAIT_IDS.length; t++) {
      const w = weights[t]!;
      if (w === 0) continue;
      const trait = basis.byName.get(CANONICAL_TRAIT_IDS[t]!);
      const meshDelta = trait?.meshes[meshKey];
      if (!meshDelta || meshDelta.count === 0) continue;
      const { count, indices, deltas } = meshDelta;
      for (let k = 0, d = 0; k < count; k++, d += 3) {
        const v = indices[k]!;
        const p = v * 3;
        posArr[p] = posArr[p]! + w * deltas[d]!;
        posArr[p + 1] = posArr[p + 1]! + w * deltas[d + 1]!;
        posArr[p + 2] = posArr[p + 2]! + w * deltas[d + 2]!;
        if (touched[v] === 0) {
          touched[v] = 1;
          meshTouched++;
        }
      }
    }

    affectedVertices += meshTouched;
    posAttr.needsUpdate = true;

    if (meshTouched > 0 || !restNorm) {
      const weldGroup = buildSeamWeldGroups(restPos, restNorm ?? undefined);
      const accum = new Float32Array(vertexCount * 3);
      const indexArr = outGeo.index ? (outGeo.index.array as ArrayLike<number>) : null;
      recomputeSmoothNormals(posArr, indexArr, weldGroup, restNorm, accum, normAttr.array as Float32Array);
      normAttr.needsUpdate = true;
    }

    outGeo.boundingBox = outGeo.boundingSphere = null;
    if (target instanceof SkinnedMesh) {
      target.geometry = outGeo;
      target.boundingBox = target.boundingSphere = null;
    }
    bakedGeometries.set(meshKey, outGeo);
  }

  let boneInverses: Matrix4[] | undefined;
  if (skeleton && relocateBones && (jointDeltas.size > 0 || socketDeltas.size > 0)) {
    const boneByName = new Map<string, Object3D>();
    for (const bone of skeleton.bones) {
      if (bone.name) boneByName.set(bone.name, bone);
    }

    for (const [jointName, delta] of jointDeltas) {
      const bone = boneByName.get(jointName);
      if (!bone) continue;
      bone.position.x += delta[0];
      bone.position.y += delta[1];
      bone.position.z += delta[2];
      bone.updateMatrix();
    }

    const root = findRigRoot(skeleton, options.root);
    if (root && socketDeltas.size > 0) {
      root.traverse(node => {
        const delta = node.name ? socketDeltas.get(node.name) : undefined;
        if (!delta) return;
        node.position.x += delta[0];
        node.position.y += delta[1];
        node.position.z += delta[2];
        node.updateMatrix();
      });
    }

    if (jointDeltas.size > 0) {
      const nextInverses = skeleton.boneInverses.map(m => m.clone());
      const translation = new Matrix4();
      const boneSet = new Set<Object3D>(skeleton.bones);
      for (let i = 0; i < skeleton.bones.length; i++) {
        const bone = skeleton.bones[i]!;
        let dx = 0, dy = 0, dz = 0;
        for (let node: Object3D | null = bone; node; node = node.parent) {
          if (boneSet.has(node) && node.name) {
            const d = jointDeltas.get(node.name);
            if (d) {
              dx += d[0];
              dy += d[1];
              dz += d[2];
            }
          }
          if (node.name === 'hips') break;
        }
        if (dx !== 0 || dy !== 0 || dz !== 0) {
          nextInverses[i]!.multiply(translation.makeTranslation(-dx, -dy, -dz));
        }
      }
      skeleton.boneInverses = nextInverses;
      boneInverses = nextInverses;
    }

    root?.updateWorldMatrix(true, true);
  }

  return {
    jointDeltas,
    socketDeltas,
    jointPositionDeltas,
    affectedVertices,
    postCommitTraitMorphCount: 0,
    bakedGeometries,
    ...(boneInverses ? { boneInverses } : {}),
  };
}
