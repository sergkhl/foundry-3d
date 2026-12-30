import {
  BufferAttribute, BufferGeometry, Float32BufferAttribute, Matrix4, SkinnedMesh, Vector3,
  type InterleavedBufferAttribute, type Object3D, type Skeleton,
} from 'three/webgpu';
import {
  BODY_TRAIT_IDS, CANONICAL_TRAIT_IDS, MODULAR_BODY_TRAIT_IDS, MODULAR_TRAIT_IDS,
  isCanonicalTraitId, isModularTraitId, modularTraitWeightsFromRecipe, traitWeightsFromProportions,
  type AnyAvatarTraitId, type ModularTraitRecipeInput,
} from './avatarRecipe.ts';
import type { AvatarMaterial } from './avatarMaterialTsl.ts';

/** ASCII 'F','3','D','T' as little-endian uint32. */
export const TRAIT_BASIS_MAGIC = 0x54443346;
export const TRAIT_BASIS_VERSION = 1;
export const CANONICAL_F3DT_ASSET_ID_RE = /^[a-z0-9][a-z0-9-]*$/;
export const CANONICAL_F3DT_SOCKETS = Object.freeze([
  'Socket_Head',
  'Socket_HeadTop',
  'Socket_Forehead',
  'Socket_EyeBridge',
  'Socket_Chest',
  'Socket_Back',
  'Socket_Waist',
] as const);
export type CanonicalF3dtSocketName = (typeof CANONICAL_F3DT_SOCKETS)[number];
/** Safe default Euclidean displacement norm caps preventing stacked multi-trait "monster" distortions. */
export const DEFAULT_MAX_BODY_DISPLACEMENT_M = 0.085;
export const DEFAULT_MAX_FACE_DISPLACEMENT_M = 0.032;
export const DEFAULT_MAX_JOINT_DELTA_M = 0.025;
const HEADER_PREFIX_BYTES = 16;
const SEAM_WELD_EPS = 1e-5;
const SEAM_CELL_SCALE = 1 / SEAM_WELD_EPS;
const HARD_EDGE_DOT = 0.999;
const ZERO_DELTA_VEC3: readonly [number, number, number] = Object.freeze([0, 0, 0] as const);
const SQRT3 = Math.sqrt(3);
const IDENTITY_MATRIX = new Matrix4();
const RELOCATABLE_NODE_RE = /^(?:Socket_.*|leftEye|rightEye|jaw|oralCavity|upperTeeth|lowerTeeth|tongue)$/i;

const MODULAR_EXCLUSIVE_GROUPS: readonly (readonly number[])[] = Object.freeze(
  (['faceArchetype_', 'eyeBrow_', 'nose_', 'jawChin_', 'lip_'] as const).map(prefix => {
    const indices: number[] = [];
    for (let i = 0; i < MODULAR_TRAIT_IDS.length; i++) {
      if (MODULAR_TRAIT_IDS[i]!.startsWith(prefix)) indices.push(i);
    }
    return Object.freeze(indices);
  }),
);

export type TraitBasisKind = 'legacy-14' | 'modular-19';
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
  name: AnyAvatarTraitId;
  scope: TraitScope;
  meshes: Record<string, TraitBasisMeshHeaderEntry>;
  jointDeltas?: Record<string, [number, number, number]>;
  socketDeltas?: Record<string, [number, number, number]>;
}

export interface TraitBasisHeader {
  version: 1;
  assetId: string;
  basisKind?: TraitBasisKind;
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
  readonly name: AnyAvatarTraitId;
  readonly scope: TraitScope;
  readonly meshes: Readonly<Record<string, TraitMeshDelta>>;
  readonly jointDeltas: Readonly<Record<string, readonly [number, number, number]>>;
  readonly socketDeltas: Readonly<Record<string, readonly [number, number, number]>>;
}

export interface AvatarTraitBasis {
  readonly version: 1;
  readonly assetId: string;
  readonly basisKind: TraitBasisKind;
  readonly tier: TraitBasisTier;
  readonly quantization: TraitBasisQuantization;
  readonly meshes: Readonly<Record<string, { readonly vertexCount: number }>>;
  readonly traits: readonly AvatarTraitEntry[];
  readonly byName: ReadonlyMap<AnyAvatarTraitId, AvatarTraitEntry>;
}

export type TraitWeightsInput = Readonly<Partial<Record<AnyAvatarTraitId, number>>>;
export type TraitWeightsOrRecipeInput = TraitWeightsInput | ModularTraitRecipeInput;
export type TraitTarget = SkinnedMesh | BufferGeometry;
export type TraitMeshTargets = Readonly<Record<string, TraitTarget>> | readonly SkinnedMesh[];

export interface TraitDisplacementClampOptions {
  /** Max L2 Euclidean vertex displacement in meters for body meshes (default: 0.085). Set Infinity to disable. */
  maxBodyDisplacementM?: number;
  /** Max L2 Euclidean vertex displacement in meters for face/Head meshes (default: 0.032). Set Infinity to disable. */
  maxFaceDisplacementM?: number;
  /** Max L2 Euclidean translation delta in meters for relocated joints/sockets (default: 0.025). Set Infinity to disable. */
  maxJointDeltaM?: number;
  /** Optional soft L2 norm cap on the 6 body trait weights (scales body weights proportionally when exceeded). */
  maxBodyWeightNorm?: number;
  /** Optional soft L2 norm cap on the 8 face trait weights (scales face weights proportionally when exceeded). */
  maxFaceWeightNorm?: number;
}

export interface FaceEllipsoidDelta {
  readonly centerDelta: readonly [number, number, number];
  readonly radiiDelta: readonly [number, number, number];
}

export const ZERO_FACE_ELLIPSOID_DELTA: FaceEllipsoidDelta = Object.freeze({
  centerDelta: Object.freeze([0, 0, 0] as const),
  radiiDelta: Object.freeze([0, 0, 0] as const),
});

export interface TraitApplyResult {
  readonly jointDeltas: Map<string, [number, number, number]>;
  readonly socketDeltas: Map<string, [number, number, number]>;
  /** Merged bone + socket translation deltas ready for AvatarProportionSolver.apply(). */
  readonly jointPositionDeltas: Map<string, [number, number, number]>;
  /** Bind-space Cel ellipsoid shift/radii delta keeping preview and post-Commit shading identical. */
  readonly faceEllipsoidDelta: FaceEllipsoidDelta;
  readonly affectedVertices: number;
  /** Number of vertices clamped by the coupled displacement norm guardrail. */
  readonly clampedVertices: number;
  /** True when this basis defines mesh deltas for muscle or weight body volume traits. */
  readonly handlesBodyVolume: boolean;
}

export interface TraitRelocationCommitPayload {
  readonly jointDeltas: ReadonlyMap<string, readonly [number, number, number]>;
  readonly socketDeltas: ReadonlyMap<string, readonly [number, number, number]>;
  readonly jointPositionDeltas: ReadonlyMap<string, readonly [number, number, number]>;
  readonly faceEllipsoidDelta: FaceEllipsoidDelta;
  readonly handlesBodyVolume: boolean;
}

export interface TraitRelocationOwner {
  commitTraitRelocation(payload: TraitRelocationCommitPayload, skeleton?: Skeleton): Matrix4[] | undefined;
  clearCommittedTraitRelocation(): void;
}

export type SkeletonRelocationPhase = 'neutral' | 'preview' | 'committed';

export interface SkeletonRelocationSnapshot {
  readonly phase: SkeletonRelocationPhase;
  readonly hasOwner: boolean;
  readonly handlesBodyVolume: boolean;
  readonly activeJointDeltas: ReadonlyMap<string, readonly [number, number, number]>;
  readonly activeSocketDeltas: ReadonlyMap<string, readonly [number, number, number]>;
  readonly activeFaceEllipsoidDelta: FaceEllipsoidDelta;
}

export interface RecomputeBoneInversesOptions {
  /** Source rest bind inverses (never mutated in place). */
  baseInverses: readonly Matrix4[];
  /** Optional reusable output buffer of length baseInverses.length. */
  targetInverses?: Matrix4[];
  /** Local translation deltas by bone name in the world-aligned wire T-pose frame. */
  jointDeltas?: ReadonlyMap<string, readonly [number, number, number]>;
  /** Optional per-bone skin-fit matrix premultiplied onto the inverse bind. */
  getSkinFit?: (bone: Object3D, index: number) => Matrix4 | undefined;
  /** Optional resolver returning the canonical bone name for an ancestor node (default: skeleton bones only). */
  getNodeName?: (node: Object3D) => string | undefined;
  /** Ancestor stop node or bone name (default: 'hips'). */
  stopAt?: Object3D | string;
}

export interface AvatarTraitApplierOptions {
  /** Optional coupled displacement / weight norm clamp overrides. */
  clamp?: TraitDisplacementClampOptions;
}

export interface CommitBakeTraitsOptions {
  /** Clone position/normal streams onto owned geometry before baking (default: true). */
  cloneGeometries?: boolean;
  /** Relocate neutral bone/socket positions and replace skeleton.boneInverses without mutating shared arrays (default: true). */
  relocateBones?: boolean;
  /** Optional scene/rig root used to locate Socket_* nodes outside skeleton.bones. */
  root?: Object3D;
  /** Optional single-owner relocation controller (e.g. AvatarProportionSolver). Auto-detected if registered on the rig. */
  relocationOwner?: TraitRelocationOwner;
  /** Optional coupled displacement / weight norm clamp overrides. */
  clamp?: TraitDisplacementClampOptions;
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

function parseSocketDeltaMap(
  raw: unknown,
  label: string,
): Record<string, readonly [number, number, number]> {
  const out = parseDeltaMap(raw, label);
  // Normalize all 7 canonical sockets (backward-compatible with 4-socket legacy files).
  for (const socketName of CANONICAL_F3DT_SOCKETS) {
    if (!(socketName in out)) {
      out[socketName] = ZERO_DELTA_VEC3;
    }
  }
  return out;
}

/**
 * Parse a compact binary F3DT trait basis buffer (legacy 14-trait or modular 19-trait)
 * with strict magic, version, assetId, header, bounds, index-range, and finite-value validation.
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
  if (typeof header.assetId !== 'string' || !CANONICAL_F3DT_ASSET_ID_RE.test(header.assetId)) {
    throw new TypeError(`Invalid F3DT assetId "${String(header.assetId)}"`);
  }
  if (header.basisKind !== undefined && header.basisKind !== 'legacy-14' && header.basisKind !== 'modular-19') {
    throw new TypeError(`Invalid F3DT basisKind: ${String(header.basisKind)}`);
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
  const byName = new Map<AnyAvatarTraitId, AvatarTraitEntry>();
  let hasLegacyTrait = false;
  let hasModularTrait = false;

  for (let t = 0; t < header.traits.length; t++) {
    const rawTrait = header.traits[t];
    if (!isRecord(rawTrait)) throw new TypeError(`Invalid F3DT trait entry at index ${t}`);
    const isLegacy = isCanonicalTraitId(rawTrait.name);
    const isModular = isModularTraitId(rawTrait.name);
    if (!isLegacy && !isModular) {
      throw new Error(`Unknown F3DT trait name "${String(rawTrait.name)}"`);
    }
    if (isLegacy) hasLegacyTrait = true;
    if (isModular) hasModularTrait = true;
    if (hasLegacyTrait && hasModularTrait) {
      throw new Error('F3DT header cannot mix legacy-14 and modular-19 traits');
    }
    const traitName = rawTrait.name as AnyAvatarTraitId;
    if (byName.has(traitName)) {
      throw new Error(`Duplicate F3DT trait "${traitName}"`);
    }
    if (rawTrait.scope !== 'body' && rawTrait.scope !== 'face') {
      throw new TypeError(`Invalid scope for trait "${traitName}": ${String(rawTrait.scope)}`);
    }
    if (!isRecord(rawTrait.meshes)) {
      throw new TypeError(`Trait "${traitName}" requires meshes map`);
    }

    const meshDeltas: Record<string, TraitMeshDelta> = {};
    for (const [meshName, rawEntry] of Object.entries(rawTrait.meshes)) {
      const meshMeta = meshes[meshName];
      if (!meshMeta) {
        throw new Error(`Trait "${traitName}" references undeclared mesh "${meshName}"`);
      }
      if (!isRecord(rawEntry)) {
        throw new TypeError(`Invalid mesh delta entry "${traitName}.${meshName}"`);
      }
      const { scale, count, indicesByteOffset, deltasByteOffset } = rawEntry;
      if (typeof scale !== 'number' || !Number.isFinite(scale) || scale < 0) {
        throw new RangeError(`Invalid scale for "${traitName}.${meshName}"`);
      }
      if (typeof count !== 'number' || !Number.isInteger(count) || count < 0 || count > meshMeta.vertexCount) {
        throw new RangeError(`Invalid vertex count for "${traitName}.${meshName}"`);
      }
      if (
        typeof indicesByteOffset !== 'number' || !Number.isInteger(indicesByteOffset) || indicesByteOffset < 0 ||
        typeof deltasByteOffset !== 'number' || !Number.isInteger(deltasByteOffset) || deltasByteOffset < 0
      ) {
        throw new RangeError(`Invalid payload byte offset for "${traitName}.${meshName}"`);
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
        throw new RangeError(`Unaligned indicesByteOffset for "${traitName}.${meshName}"`);
      }
      if ((deltasByteOffset % deltaElementBytes) !== 0) {
        throw new RangeError(`Unaligned deltasByteOffset for "${traitName}.${meshName}"`);
      }
      const indicesBytes = count * 4;
      const deltasBytes = count * 3 * deltaElementBytes;
      if (indicesByteOffset + indicesBytes > payloadBytes || deltasByteOffset + deltasBytes > payloadBytes) {
        throw new RangeError(`Payload slice out of bounds for "${traitName}.${meshName}"`);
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
            `Vertex index ${vIdx} out of bounds [0..${vertexLimit - 1}] in "${traitName}.${meshName}"`,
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
            throw new RangeError(`Non-finite decoded delta in "${traitName}.${meshName}"`);
          }
          deltas[i] = v;
        }
      } else {
        for (let i = 0; i < count * 3; i++) {
          const v = view.getFloat32(delBase + i * 4, true);
          if (!Number.isFinite(v)) {
            throw new RangeError(`Non-finite float32 delta in "${traitName}.${meshName}"`);
          }
          deltas[i] = v;
        }
      }

      meshDeltas[meshName] = { count, scale, indices, deltas };
    }

    const entry: AvatarTraitEntry = {
      name: traitName,
      scope: rawTrait.scope,
      meshes: meshDeltas,
      jointDeltas: parseDeltaMap(rawTrait.jointDeltas, `${traitName}.jointDeltas`),
      socketDeltas: parseSocketDeltaMap(rawTrait.socketDeltas, `${traitName}.socketDeltas`),
    };
    traits.push(entry);
    byName.set(entry.name, entry);
  }

  const inferredKind: TraitBasisKind = hasModularTrait ? 'modular-19' : 'legacy-14';
  const basisKind: TraitBasisKind = header.basisKind ?? inferredKind;
  if (header.basisKind && traits.length > 0 && header.basisKind !== inferredKind) {
    throw new Error(`F3DT header basisKind "${header.basisKind}" conflicts with traits (${inferredKind})`);
  }

  return {
    version: 1,
    assetId: header.assetId,
    basisKind,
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
 * Serialize an AvatarTraitBasis (legacy-14 or modular-19) into the compact binary F3DT format
 * (roundtrip-compatible with parseTraitBasis and Python offline basis writers).
 */
export function serializeTraitBasis(
  basis: Omit<AvatarTraitBasis, 'byName' | 'basisKind'> & { readonly basisKind?: TraitBasisKind },
): Uint8Array {
  if (basis.version !== 1) throw new Error(`Unsupported F3DT version: ${String(basis.version)}`);
  if (typeof basis.assetId !== 'string' || !CANONICAL_F3DT_ASSET_ID_RE.test(basis.assetId)) {
    throw new TypeError(`Invalid F3DT assetId "${String(basis.assetId)}"`);
  }
  const quantization = basis.quantization;
  const payloadParts: Uint8Array[] = [];
  let payloadCursor = 0;
  let hasLegacyTrait = false;
  let hasModularTrait = false;

  const headerTraits: TraitBasisTraitHeader[] = [];
  for (const trait of basis.traits) {
    const isLegacy = isCanonicalTraitId(trait.name);
    const isModular = isModularTraitId(trait.name);
    if (!isLegacy && !isModular) {
      throw new Error(`Unknown F3DT trait name "${String(trait.name)}"`);
    }
    if (isLegacy) hasLegacyTrait = true;
    if (isModular) hasModularTrait = true;
    if (hasLegacyTrait && hasModularTrait) {
      throw new Error('F3DT basis cannot mix legacy-14 and modular-19 traits');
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

  const inferredKind: TraitBasisKind = hasModularTrait ? 'modular-19' : 'legacy-14';
  if (basis.basisKind && headerTraits.length > 0 && basis.basisKind !== inferredKind) {
    throw new Error(`F3DT basisKind "${basis.basisKind}" conflicts with traits (${inferredKind})`);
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

interface ResolvedClampConfig {
  readonly maxBodyDisplacementM: number;
  readonly maxFaceDisplacementM: number;
  readonly maxJointDeltaM: number;
  readonly maxBodyWeightNorm?: number;
  readonly maxFaceWeightNorm?: number;
}

function validateClampBound(value: number | undefined, fallback: number, label: string, allowZero = true): number {
  if (value === undefined) return fallback;
  if (typeof value !== 'number' || Number.isNaN(value) || value < 0 || (!allowZero && value === 0)) {
    throw new RangeError(`Invalid trait clamp bound ${label}: ${String(value)}`);
  }
  return value;
}

function resolveClampConfig(options?: TraitDisplacementClampOptions): ResolvedClampConfig {
  const maxBodyDisplacementM = validateClampBound(
    options?.maxBodyDisplacementM, DEFAULT_MAX_BODY_DISPLACEMENT_M, 'maxBodyDisplacementM',
  );
  const maxFaceDisplacementM = validateClampBound(
    options?.maxFaceDisplacementM, DEFAULT_MAX_FACE_DISPLACEMENT_M, 'maxFaceDisplacementM',
  );
  const maxJointDeltaM = validateClampBound(
    options?.maxJointDeltaM, DEFAULT_MAX_JOINT_DELTA_M, 'maxJointDeltaM',
  );
  const maxBodyWeightNorm = options?.maxBodyWeightNorm === undefined
    ? undefined
    : validateClampBound(options.maxBodyWeightNorm, Infinity, 'maxBodyWeightNorm', false);
  const maxFaceWeightNorm = options?.maxFaceWeightNorm === undefined
    ? undefined
    : validateClampBound(options.maxFaceWeightNorm, Infinity, 'maxFaceWeightNorm', false);
  return { maxBodyDisplacementM, maxFaceDisplacementM, maxJointDeltaM, maxBodyWeightNorm, maxFaceWeightNorm };
}

function clampWeightSubvector(weights: Float64Array, start: number, end: number, budget: number | undefined): void {
  if (budget === undefined || !Number.isFinite(budget)) return;
  let normSq = 0;
  for (let i = start; i < end; i++) {
    const w = weights[i]!;
    normSq += w * w;
  }
  if (normSq > budget * budget) {
    const scale = budget / Math.sqrt(normSq);
    for (let i = start; i < end; i++) {
      weights[i] = weights[i]! * scale;
    }
  }
}

function traitIdsForBasisKind(kind: TraitBasisKind): readonly AnyAvatarTraitId[] {
  return kind === 'modular-19' ? MODULAR_TRAIT_IDS : CANONICAL_TRAIT_IDS;
}

function bodyTraitCountForBasisKind(kind: TraitBasisKind): number {
  return kind === 'modular-19' ? MODULAR_BODY_TRAIT_IDS.length : BODY_TRAIT_IDS.length;
}

function isTraitRecipeInput(input: TraitWeightsOrRecipeInput): input is ModularTraitRecipeInput {
  if (!isRecord(input)) return false;
  const rec = input as Record<string, unknown>;
  return (
    (rec.proportions !== undefined && isRecord(rec.proportions)) ||
    (rec.faceFeatures !== undefined && isRecord(rec.faceFeatures))
  );
}

function resolveWeightsInput(basis: AvatarTraitBasis, input: TraitWeightsOrRecipeInput): TraitWeightsInput {
  if (isTraitRecipeInput(input)) {
    return basis.basisKind === 'modular-19'
      ? modularTraitWeightsFromRecipe(input)
      : traitWeightsFromProportions(input.proportions);
  }
  return input;
}

function resolveWeights(
  basis: AvatarTraitBasis,
  rawInput: TraitWeightsOrRecipeInput,
  clamp?: ResolvedClampConfig,
): Float64Array {
  const input = resolveWeightsInput(basis, rawInput);
  const traitIds = traitIdsForBasisKind(basis.basisKind);
  const isModular = basis.basisKind === 'modular-19';
  const weights = new Float64Array(traitIds.length);
  for (let i = 0; i < traitIds.length; i++) {
    const name = traitIds[i]!;
    const raw = input[name];
    if (raw === undefined) continue;
    if (typeof raw !== 'number' || !Number.isFinite(raw)) {
      throw new RangeError(`Invalid trait weight for "${name}"`);
    }
    // Modular bases allow signed [-1, 1] only for `build`; `age` and curated face sculpt picks
    // are bounded to [0, 1] so negative inversion cannot generate monster geometry.
    const minVal = isModular && name !== 'build' ? 0 : -1;
    weights[i] = Math.max(minVal, Math.min(1, raw));
  }
  if (isModular) {
    // Normalize mutually exclusive modular face feature groups when raw multi-pick weights exceed 1.
    for (const group of MODULAR_EXCLUSIVE_GROUPS) {
      let sum = 0;
      for (let k = 0; k < group.length; k++) sum += weights[group[k]!]!;
      if (sum > 1) {
        const inv = 1 / sum;
        for (let k = 0; k < group.length; k++) {
          const idx = group[k]!;
          weights[idx] = weights[idx]! * inv;
        }
      }
    }
  }
  if (clamp) {
    const bodyCount = bodyTraitCountForBasisKind(basis.basisKind);
    clampWeightSubvector(weights, 0, bodyCount, clamp.maxBodyWeightNorm);
    clampWeightSubvector(weights, bodyCount, traitIds.length, clamp.maxFaceWeightNorm);
  }
  return weights;
}

/** Return true when the trait basis supplies non-empty mesh deltas for the given trait ID. */
export function basisHandlesTrait(basis: AvatarTraitBasis, traitId: AnyAvatarTraitId): boolean {
  const entry = basis.byName.get(traitId);
  if (!entry) return false;
  for (const meshDelta of Object.values(entry.meshes)) {
    if (meshDelta.count > 0) return true;
  }
  return false;
}

/** Return true when the trait basis owns vertex-space body volume (legacy muscle/weight or modular build). */
export function basisHandlesBodyVolume(basis: AvatarTraitBasis): boolean {
  return basisHandlesTrait(basis, 'muscle')
    || basisHandlesTrait(basis, 'weight')
    || basisHandlesTrait(basis, 'build');
}

function clampDeltaMapNorm(map: Map<string, [number, number, number]>, maxNormM: number): void {
  if (!Number.isFinite(maxNormM)) return;
  const maxSq = maxNormM * maxNormM;
  for (const v of map.values()) {
    const lenSq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if (lenSq > maxSq && lenSq > 0) {
      const scale = maxNormM / Math.sqrt(lenSq);
      v[0] *= scale;
      v[1] *= scale;
      v[2] *= scale;
    }
  }
}

function accumulateJointAndSocketDeltas(
  basis: AvatarTraitBasis,
  weights: Float64Array,
  maxJointDeltaM: number,
): {
  jointDeltas: Map<string, [number, number, number]>;
  socketDeltas: Map<string, [number, number, number]>;
  jointPositionDeltas: Map<string, [number, number, number]>;
} {
  const jointDeltas = new Map<string, [number, number, number]>();
  const socketDeltas = new Map<string, [number, number, number]>();
  const jointPositionDeltas = new Map<string, [number, number, number]>();

  const add = (map: Map<string, [number, number, number]>, key: string, d: readonly [number, number, number], w: number) => {
    if (d[0] === 0 && d[1] === 0 && d[2] === 0) return;
    const existing = map.get(key);
    if (existing) {
      existing[0] += d[0] * w;
      existing[1] += d[1] * w;
      existing[2] += d[2] * w;
    } else {
      map.set(key, [d[0] * w, d[1] * w, d[2] * w]);
    }
  };

  const traitIds = traitIdsForBasisKind(basis.basisKind);
  for (let i = 0; i < traitIds.length; i++) {
    const w = weights[i]!;
    if (w === 0) continue;
    const trait = basis.byName.get(traitIds[i]!);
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
    clampDeltaMapNorm(map, maxJointDeltaM);
    for (const [k, v] of map) {
      if (v[0] === 0 && v[1] === 0 && v[2] === 0) map.delete(k);
    }
  }

  return { jointDeltas, socketDeltas, jointPositionDeltas };
}

function isFaceMeshKey(meshKey: string): boolean {
  return meshKey.toLowerCase().includes('head');
}

function computeFaceEllipsoidDeltaFromPositions(
  restPos: Float32Array,
  deformedPos: Float32Array,
): FaceEllipsoidDelta {
  const count = restPos.length / 3;
  if (count === 0) return ZERO_FACE_ELLIPSOID_DELTA;
  let rmx = 0, rmy = 0, rmz = 0;
  let dmx = 0, dmy = 0, dmz = 0;
  for (let i = 0; i < restPos.length; i += 3) {
    rmx += restPos[i]!; rmy += restPos[i + 1]!; rmz += restPos[i + 2]!;
    dmx += deformedPos[i]!; dmy += deformedPos[i + 1]!; dmz += deformedPos[i + 2]!;
  }
  const invN = 1 / count;
  rmx *= invN; rmy *= invN; rmz *= invN;
  dmx *= invN; dmy *= invN; dmz *= invN;

  let rvx = 0, rvy = 0, rvz = 0;
  let dvx = 0, dvy = 0, dvz = 0;
  for (let i = 0; i < restPos.length; i += 3) {
    const rx = restPos[i]! - rmx, ry = restPos[i + 1]! - rmy, rz = restPos[i + 2]! - rmz;
    const dx = deformedPos[i]! - dmx, dy = deformedPos[i + 1]! - dmy, dz = deformedPos[i + 2]! - dmz;
    rvx += rx * rx; rvy += ry * ry; rvz += rz * rz;
    dvx += dx * dx; dvy += dy * dy; dvz += dz * dz;
  }
  const cxDelta = dmx - rmx;
  const cyDelta = dmy - rmy;
  const czDelta = dmz - rmz;
  const rxDelta = SQRT3 * (Math.sqrt(dvx * invN) - Math.sqrt(rvx * invN));
  const ryDelta = SQRT3 * (Math.sqrt(dvy * invN) - Math.sqrt(rvy * invN));
  const rzDelta = SQRT3 * (Math.sqrt(dvz * invN) - Math.sqrt(rvz * invN));
  if (
    cxDelta === 0 && cyDelta === 0 && czDelta === 0 &&
    rxDelta === 0 && ryDelta === 0 && rzDelta === 0
  ) {
    return ZERO_FACE_ELLIPSOID_DELTA;
  }
  return {
    centerDelta: [cxDelta, cyDelta, czDelta] as const,
    radiiDelta: [rxDelta, ryDelta, rzDelta] as const,
  };
}

function fallbackFaceEllipsoidDelta(jointDeltas: ReadonlyMap<string, readonly [number, number, number]>): FaceEllipsoidDelta {
  const headDelta = jointDeltas.get('head');
  if (!headDelta || (headDelta[0] === 0 && headDelta[1] === 0 && headDelta[2] === 0)) {
    return ZERO_FACE_ELLIPSOID_DELTA;
  }
  return {
    centerDelta: [headDelta[0], headDelta[1], headDelta[2]] as const,
    radiiDelta: [0, 0, 0] as const,
  };
}

function hasFaceEllipsoidDelta(delta: FaceEllipsoidDelta): boolean {
  const { centerDelta: c, radiiDelta: r } = delta;
  return c[0] !== 0 || c[1] !== 0 || c[2] !== 0 || r[0] !== 0 || r[1] !== 0 || r[2] !== 0;
}

const faceEllipsoidRestMap = new WeakMap<AvatarMaterial, { center: Vector3; radii: Vector3 }>();

/** Capture an AvatarMaterial's neutral bind-space Cel ellipsoid once without overwriting existing snapshots. */
export function captureAvatarFaceEllipsoidRest(
  material: AvatarMaterial,
  baseCenter?: Vector3,
  baseRadii?: Vector3,
): { center: Vector3; radii: Vector3 } {
  let rest = faceEllipsoidRestMap.get(material);
  if (!rest) {
    rest = {
      center: (baseCenter ?? material.uFaceCenter.value).clone(),
      radii: (baseRadii ?? material.uFaceRadii.value).clone(),
    };
    faceEllipsoidRestMap.set(material, rest);
  }
  return rest;
}

/**
 * Synchronize Head Cel ellipsoid uniforms (uFaceCenter / uFaceRadii) deterministically from
 * neutral rest + active bind-space trait delta ONCE (never compounding across preview/commit/reset).
 */
export function syncAvatarFaceEllipsoid(
  material: AvatarMaterial,
  delta?: FaceEllipsoidDelta,
  baseCenter?: Vector3,
  baseRadii?: Vector3,
): void {
  const rest = captureAvatarFaceEllipsoidRest(material, baseCenter, baseRadii);
  const srcCenter = baseCenter ?? rest.center;
  const srcRadii = baseRadii ?? rest.radii;
  const cd = delta?.centerDelta;
  const rd = delta?.radiiDelta;
  material.uFaceCenter.value.set(
    srcCenter.x + (cd?.[0] ?? 0),
    srcCenter.y + (cd?.[1] ?? 0),
    srcCenter.z + (cd?.[2] ?? 0),
  );
  material.uFaceRadii.value.set(
    Math.max(1e-4, srcRadii.x + (rd?.[0] ?? 0)),
    Math.max(1e-4, srcRadii.y + (rd?.[1] ?? 0)),
    Math.max(1e-4, srcRadii.z + (rd?.[2] ?? 0)),
  );
}

/**
 * Single-source-of-truth inverse-bind recomputation shared by traitBasis and AvatarProportionSolver.
 * Never mutates `baseInverses` in place.
 */
export function computeRelocatedBoneInverses(
  skeleton: Skeleton,
  options: RecomputeBoneInversesOptions,
): Matrix4[] {
  const { baseInverses, jointDeltas, getSkinFit, getNodeName, stopAt = 'hips' } = options;
  const out = options.targetInverses ?? baseInverses.map(m => m.clone());
  const boneSet = getNodeName ? null : new Set<Object3D>(skeleton.bones);
  const translation = new Matrix4();
  const hasDeltas = Boolean(jointDeltas && jointDeltas.size > 0);

  for (let i = 0; i < skeleton.bones.length; i++) {
    const bone = skeleton.bones[i]!;
    const inverse = out[i]!.copy(baseInverses[i]!);
    if (hasDeltas) {
      // The wire T-pose is world-aligned, so ancestor local translation deltas sum directly.
      let dx = 0, dy = 0, dz = 0;
      for (let node: Object3D | null = bone; node; node = node.parent) {
        const name = getNodeName ? getNodeName(node) : (boneSet!.has(node) ? node.name || undefined : undefined);
        if (name) {
          const d = jointDeltas!.get(name);
          if (d) {
            dx += d[0];
            dy += d[1];
            dz += d[2];
          }
        }
        if (typeof stopAt === 'string' ? node.name === stopAt : node === stopAt) break;
      }
      if (dx !== 0 || dy !== 0 || dz !== 0) {
        inverse.multiply(translation.makeTranslation(-dx, -dy, -dz));
      }
    }
    const fit = getSkinFit?.(bone, i);
    if (fit && !fit.equals(IDENTITY_MATRIX)) {
      inverse.premultiply(fit);
    }
  }
  return out;
}

interface GeometryRestSnapshot {
  readonly restPositions: Float32Array;
  readonly restNormals: Float32Array | null;
  readonly weldGroup: Uint32Array;
}

const traitGeometryRestMap = new WeakMap<BufferGeometry, GeometryRestSnapshot>();

interface MeshTraitApplyContext {
  readonly basis: AvatarTraitBasis;
  readonly meshKey: string;
  readonly weights: Float64Array;
  readonly restPositions: Float32Array;
  readonly restNormals: Float32Array | null;
  readonly posArr: Float32Array;
  readonly normArr: Float32Array;
  readonly indexArr: ArrayLike<number> | null;
  readonly weldGroup: Uint32Array;
  readonly normalAccum: Float32Array;
  readonly touched: Uint8Array;
  readonly maxDisplacementM: number;
  readonly forceNormals?: boolean;
}

/**
 * Single shared vertex-delta accumulation, coupled displacement norm clamping,
 * and UV-seam-continuous normal recomputation path used by both live preview and CPU commit bake.
 */
function applyMeshTraitDeltasAndNormals(ctx: MeshTraitApplyContext): {
  affectedVertices: number;
  clampedVertices: number;
  normalsUpdated: boolean;
} {
  const {
    basis, meshKey, weights, restPositions, restNormals, posArr, normArr,
    indexArr, weldGroup, normalAccum, touched, maxDisplacementM, forceNormals,
  } = ctx;
  const vertexCount = restPositions.length / 3;
  posArr.set(restPositions);
  touched.fill(0);

  const traitIds = traitIdsForBasisKind(basis.basisKind);
  let affectedVertices = 0;
  for (let t = 0; t < traitIds.length; t++) {
    const w = weights[t]!;
    if (w === 0) continue;
    const trait = basis.byName.get(traitIds[t]!);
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
        affectedVertices++;
      }
    }
  }

  let clampedVertices = 0;
  if (affectedVertices > 0 && Number.isFinite(maxDisplacementM)) {
    const maxSq = maxDisplacementM * maxDisplacementM;
    for (let v = 0; v < vertexCount; v++) {
      if (touched[v] === 0) continue;
      const p = v * 3;
      const dx = posArr[p]! - restPositions[p]!;
      const dy = posArr[p + 1]! - restPositions[p + 1]!;
      const dz = posArr[p + 2]! - restPositions[p + 2]!;
      const lenSq = dx * dx + dy * dy + dz * dz;
      if (lenSq > maxSq && lenSq > 0) {
        const scale = maxDisplacementM / Math.sqrt(lenSq);
        posArr[p] = restPositions[p]! + dx * scale;
        posArr[p + 1] = restPositions[p + 1]! + dy * scale;
        posArr[p + 2] = restPositions[p + 2]! + dz * scale;
        clampedVertices++;
      }
    }
  }

  let normalsUpdated = false;
  if (affectedVertices > 0 || forceNormals) {
    recomputeSmoothNormals(posArr, indexArr, weldGroup, restNormals, normalAccum, normArr);
    normalsUpdated = true;
  } else if (restNormals) {
    normArr.set(restNormals);
    normalsUpdated = true;
  }
  return { affectedVertices, clampedVertices, normalsUpdated };
}

interface RigRelocationState {
  readonly anchor: Object3D;
  skeleton?: Skeleton;
  restBoneInverses?: readonly Matrix4[];
  readonly restPositions: Map<Object3D, Vector3>;
  activeJointDeltas: Map<string, [number, number, number]>;
  activeSocketDeltas: Map<string, [number, number, number]>;
  activeFaceEllipsoidDelta: FaceEllipsoidDelta;
  handlesBodyVolume: boolean;
  phase: SkeletonRelocationPhase;
  owner?: TraitRelocationOwner;
}

const rigRelocationByAnchor = new WeakMap<Object3D, RigRelocationState>();

function cloneDeltaMap(
  source?: ReadonlyMap<string, readonly [number, number, number]>,
): Map<string, [number, number, number]> {
  const out = new Map<string, [number, number, number]>();
  if (!source) return out;
  for (const [k, v] of source) out.set(k, [v[0], v[1], v[2]]);
  return out;
}

function resolveRelocationAnchor(skeleton: Skeleton): Object3D | undefined {
  return skeleton.bones.find(b => b.name === 'hips') ?? skeleton.bones[0];
}

function captureNodeRest(state: RigRelocationState, node: Object3D): void {
  if (!state.restPositions.has(node)) {
    state.restPositions.set(node, node.position.clone());
  }
}

function ensureSkeletonRestCaptured(state: RigRelocationState, skeleton?: Skeleton, root?: Object3D | null): void {
  if (skeleton) {
    if (!state.skeleton) state.skeleton = skeleton;
    if (!state.restBoneInverses) state.restBoneInverses = skeleton.boneInverses;
    for (const bone of skeleton.bones) captureNodeRest(state, bone);
  }
  if (root) {
    root.traverse(node => {
      if (node.name && RELOCATABLE_NODE_RE.test(node.name)) {
        captureNodeRest(state, node);
      }
    });
  }
}

function getOrCreateRigRelocationState(anchor: Object3D, skeleton?: Skeleton, root?: Object3D | null): RigRelocationState {
  let state = rigRelocationByAnchor.get(anchor);
  if (!state) {
    state = {
      anchor,
      restPositions: new Map(),
      activeJointDeltas: new Map(),
      activeSocketDeltas: new Map(),
      activeFaceEllipsoidDelta: ZERO_FACE_ELLIPSOID_DELTA,
      handlesBodyVolume: false,
      phase: 'neutral',
    };
    rigRelocationByAnchor.set(anchor, state);
  }
  ensureSkeletonRestCaptured(state, skeleton, root);
  return state;
}

/**
 * Register a single-owner relocation controller (e.g. AvatarProportionSolver) on a rig anchor (`hips`).
 * Returns the captured neutral rest state and any already-committed trait deltas so construction
 * order between AvatarProportionSolver and commitBakeTraits never causes double-relocation.
 */
export function registerTraitRelocationOwner(
  anchor: Object3D,
  owner: TraitRelocationOwner,
  skeleton?: Skeleton,
  trackedNodes?: Iterable<Object3D>,
): {
  readonly restPositions: ReadonlyMap<Object3D, Vector3>;
  readonly restBoneInverses?: readonly Matrix4[];
  readonly committedJointPositionDeltas?: ReadonlyMap<string, readonly [number, number, number]>;
  readonly committedFaceEllipsoidDelta: FaceEllipsoidDelta;
  readonly committedHandlesBodyVolume: boolean;
  readonly phase: SkeletonRelocationPhase;
} {
  const state = getOrCreateRigRelocationState(anchor, skeleton, anchor);
  if (trackedNodes) {
    for (const node of trackedNodes) captureNodeRest(state, node);
  }
  state.owner = owner;
  let committedJointPositionDeltas: Map<string, [number, number, number]> | undefined;
  if (state.phase === 'committed') {
    committedJointPositionDeltas = cloneDeltaMap(state.activeJointDeltas);
    for (const [k, v] of state.activeSocketDeltas) {
      committedJointPositionDeltas.set(k, [v[0], v[1], v[2]]);
    }
  }
  return {
    restPositions: state.restPositions,
    restBoneInverses: state.restBoneInverses,
    committedJointPositionDeltas,
    committedFaceEllipsoidDelta: state.activeFaceEllipsoidDelta,
    committedHandlesBodyVolume: state.handlesBodyVolume,
    phase: state.phase,
  };
}

/** Unregister a relocation owner when a solver is explicitly torn down. */
export function unregisterTraitRelocationOwner(anchor: Object3D, owner: TraitRelocationOwner): void {
  const state = rigRelocationByAnchor.get(anchor);
  if (state && state.owner === owner) state.owner = undefined;
}

/** Synchronize the shared rig relocation state when the owner updates preview or clears committed state. */
export function updateRigRelocationState(
  anchor: Object3D,
  phase: SkeletonRelocationPhase,
  deltas?: ReadonlyMap<string, readonly [number, number, number]>,
  faceEllipsoidDelta: FaceEllipsoidDelta = ZERO_FACE_ELLIPSOID_DELTA,
  handlesBodyVolume = false,
): void {
  const state = rigRelocationByAnchor.get(anchor);
  if (!state) return;
  const jointDeltas = new Map<string, [number, number, number]>();
  const socketDeltas = new Map<string, [number, number, number]>();
  if (deltas) {
    for (const [name, d] of deltas) {
      if (name.startsWith('Socket_')) socketDeltas.set(name, [d[0], d[1], d[2]]);
      else jointDeltas.set(name, [d[0], d[1], d[2]]);
    }
  }
  state.phase = phase;
  state.activeJointDeltas = jointDeltas;
  state.activeSocketDeltas = socketDeltas;
  state.activeFaceEllipsoidDelta = faceEllipsoidDelta;
  state.handlesBodyVolume = handlesBodyVolume;
}

/** Inspect the current single-owner relocation state for a skeleton or rig anchor (`hips`). */
export function getSkeletonRelocationSnapshot(target: Skeleton | Object3D): SkeletonRelocationSnapshot | undefined {
  const anchor = 'bones' in target ? resolveRelocationAnchor(target) : target;
  if (!anchor) return undefined;
  const state = rigRelocationByAnchor.get(anchor);
  if (!state) return undefined;
  return {
    phase: state.phase,
    hasOwner: Boolean(state.owner),
    handlesBodyVolume: state.handlesBodyVolume,
    activeJointDeltas: cloneDeltaMap(state.activeJointDeltas),
    activeSocketDeltas: cloneDeltaMap(state.activeSocketDeltas),
    activeFaceEllipsoidDelta: state.activeFaceEllipsoidDelta,
  };
}

/**
 * Clear committed trait relocations on a skeleton and restore its original neutral bind positions
 * and inverse-bind array reference (used when leaving committed mode to resume live editing).
 */
export function clearSkeletonTraitRelocation(skeleton: Skeleton, root?: Object3D): void {
  const anchor = resolveRelocationAnchor(skeleton);
  if (!anchor) return;
  const state = rigRelocationByAnchor.get(anchor);
  if (!state) return;
  if (state.owner) {
    state.owner.clearCommittedTraitRelocation();
    return;
  }
  for (const [node, restPos] of state.restPositions) {
    node.position.copy(restPos);
    node.updateMatrix();
  }
  if (state.restBoneInverses) {
    skeleton.boneInverses = state.restBoneInverses as Matrix4[];
  }
  state.activeJointDeltas.clear();
  state.activeSocketDeltas.clear();
  state.activeFaceEllipsoidDelta = ZERO_FACE_ELLIPSOID_DELTA;
  state.handlesBodyVolume = false;
  state.phase = 'neutral';
  const resolvedRoot = findRigRoot(skeleton, root);
  resolvedRoot?.updateWorldMatrix(true, true);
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
  private readonly defaultClamp: ResolvedClampConfig;
  private readonly handlesBodyVolume: boolean;
  private disposed = false;

  constructor(basis: AvatarTraitBasis, targets: TraitMeshTargets, options: AvatarTraitApplierOptions = {}) {
    this.basis = basis;
    this.defaultClamp = resolveClampConfig(options.clamp);
    this.handlesBodyVolume = basisHandlesBodyVolume(basis);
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
    const existingRest = traitGeometryRestMap.get(state.sourceGeometry);
    const neutralPositions = existingRest
      ? existingRest.restPositions.slice()
      : snapshotFloat32(state.sourcePosition, 3);
    const neutralNormals = existingRest
      ? (existingRest.restNormals ? existingRest.restNormals.slice() : null)
      : (state.sourceNormal ? snapshotFloat32(state.sourceNormal, 3) : null);
    const weldGroup = existingRest
      ? existingRest.weldGroup
      : buildSeamWeldGroups(neutralPositions, neutralNormals ?? undefined);
    const previewPos = new Float32BufferAttribute(new Float32Array(neutralPositions), 3);
    const previewNorm = new Float32BufferAttribute(
      neutralNormals ? new Float32Array(neutralNormals) : new Float32Array(state.vertexCount * 3),
      3,
    );

    if (state.target instanceof SkinnedMesh) {
      const cloned = cloneGeometryForTraits(state.sourceGeometry);
      cloned.setAttribute('position', previewPos);
      cloned.setAttribute('normal', previewNorm);
      traitGeometryRestMap.set(cloned, { restPositions: neutralPositions, restNormals: neutralNormals, weldGroup });
      state.target.geometry = cloned;
      state.previewGeometry = cloned;
    } else {
      state.sourceGeometry.setAttribute('position', previewPos);
      state.sourceGeometry.setAttribute('normal', previewNorm);
      traitGeometryRestMap.set(state.sourceGeometry, {
        restPositions: neutralPositions,
        restNormals: neutralNormals,
        weldGroup,
      });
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
   * Apply trait weights or an AvatarRecipe (automatically resolved for legacy-14 or
   * modular-19 bases) into the live preview buffers and return relocated joint/socket
   * and face ellipsoid deltas.
   */
  applyPreview(
    weightsInput: TraitWeightsOrRecipeInput,
    clampOverride?: TraitDisplacementClampOptions,
  ): TraitApplyResult {
    if (this.disposed) throw new Error('AvatarTraitApplier has been disposed');
    const clamp = clampOverride ? resolveClampConfig(clampOverride) : this.defaultClamp;
    const weights = resolveWeights(this.basis, weightsInput, clamp);
    const { jointDeltas, socketDeltas, jointPositionDeltas } = accumulateJointAndSocketDeltas(
      this.basis, weights, clamp.maxJointDeltaM,
    );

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
      return {
        jointDeltas,
        socketDeltas,
        jointPositionDeltas,
        faceEllipsoidDelta: ZERO_FACE_ELLIPSOID_DELTA,
        affectedVertices: 0,
        clampedVertices: 0,
        handlesBodyVolume: this.handlesBodyVolume,
      };
    }

    let affectedVertices = 0;
    let clampedVertices = 0;
    let faceEllipsoidDelta: FaceEllipsoidDelta | undefined;
    for (const state of this.targets) {
      this.ensurePreviewBuffers(state);
      const posArr = state.previewPosition!.array as Float32Array;
      const normArr = state.previewNormal!.array as Float32Array;
      const geo = state.previewGeometry ?? state.sourceGeometry;
      const indexArr = geo.index ? (geo.index.array as ArrayLike<number>) : null;
      const maxDisplacementM = isFaceMeshKey(state.meshKey)
        ? clamp.maxFaceDisplacementM
        : clamp.maxBodyDisplacementM;

      const applied = applyMeshTraitDeltasAndNormals({
        basis: this.basis,
        meshKey: state.meshKey,
        weights,
        restPositions: state.neutralPositions!,
        restNormals: state.neutralNormals ?? null,
        posArr,
        normArr,
        indexArr,
        weldGroup: state.weldGroup!,
        normalAccum: state.normalAccum!,
        touched: state.touchedFlags!,
        maxDisplacementM,
      });

      affectedVertices += applied.affectedVertices;
      clampedVertices += applied.clampedVertices;
      state.previewPosition!.needsUpdate = true;
      if (applied.normalsUpdated) {
        state.previewNormal!.needsUpdate = true;
      }
      if (isFaceMeshKey(state.meshKey)) {
        faceEllipsoidDelta = applied.affectedVertices > 0
          ? computeFaceEllipsoidDeltaFromPositions(state.neutralPositions!, posArr)
          : ZERO_FACE_ELLIPSOID_DELTA;
      }
      geo.boundingBox = geo.boundingSphere = null;
      if (state.target instanceof SkinnedMesh) {
        state.target.boundingBox = state.target.boundingSphere = null;
      }
    }

    return {
      jointDeltas,
      socketDeltas,
      jointPositionDeltas,
      faceEllipsoidDelta: faceEllipsoidDelta ?? fallbackFaceEllipsoidDelta(jointDeltas),
      affectedVertices,
      clampedVertices,
      handlesBodyVolume: this.handlesBodyVolume,
    };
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

/** One-shot helper applying live preview trait deltas (from weights or an AvatarRecipe) without mutating source buffers. */
export function applyTraitsPreview(
  targets: TraitMeshTargets,
  basis: AvatarTraitBasis,
  weights: TraitWeightsOrRecipeInput,
  options?: AvatarTraitApplierOptions,
): TraitApplyResult & { applier: AvatarTraitApplier } {
  const applier = new AvatarTraitApplier(basis, targets, options);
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
 * Deterministic CPU Commit Bake for legacy-14 or modular-19 static traits:
 * 1. Permanently bakes weighted sparse trait deltas into neutral Body and Head positions
 *    on cloned/owned geometries (leaving 0 trait morph targets; split-Head ARKit-52 stays intact).
 *    Uses the exact same delta accumulation, coupled displacement clamping, and seam-continuous
 *    normal recomputation path as AvatarTraitApplier.applyPreview().
 * 2. Relocates neutral transforms for leftEye, rightEye, jaw, and all affected bones/sockets
 *    (including Socket_Head*, Socket_Chest, Socket_Back, Socket_Waist) from captured rest bind
 *    poses ONCE (delegating to the registered single-owner AvatarProportionSolver when present
 *    so preview -> commit -> apply/reset never double-shifts).
 */
export function commitBakeTraits(
  meshes: TraitMeshTargets,
  skeleton: Skeleton | null | undefined,
  basis: AvatarTraitBasis,
  weightsInput: TraitWeightsOrRecipeInput,
  options: CommitBakeTraitsOptions = {},
): TraitCommitBakeResult {
  const clamp = resolveClampConfig(options.clamp);
  const weights = resolveWeights(basis, weightsInput, clamp);
  const matched = matchTargets(basis, meshes);
  const { jointDeltas, socketDeltas, jointPositionDeltas } = accumulateJointAndSocketDeltas(
    basis, weights, clamp.maxJointDeltaM,
  );
  const handlesBodyVolume = basisHandlesBodyVolume(basis);
  const cloneGeometries = options.cloneGeometries ?? true;
  const relocateBones = options.relocateBones ?? true;

  const bakedGeometries = new Map<string, BufferGeometry>();
  let affectedVertices = 0;
  let clampedVertices = 0;
  let faceEllipsoidDelta: FaceEllipsoidDelta | undefined;

  for (const { meshKey, target, geometry, vertexCount } of matched) {
    const existingRest = traitGeometryRestMap.get(geometry);
    const outGeo = cloneGeometries ? cloneGeometryForTraits(geometry) : geometry;
    let posAttr = outGeo.getAttribute('position');
    if (!(posAttr instanceof BufferAttribute) || !(posAttr.array instanceof Float32Array)) {
      posAttr = new Float32BufferAttribute(snapshotFloat32(posAttr, 3), 3);
      outGeo.setAttribute('position', posAttr);
    }
    const posArr = posAttr.array as Float32Array;
    const restPos = existingRest ? existingRest.restPositions : posArr.slice();

    let normAttr = outGeo.getAttribute('normal');
    let restNorm: Float32Array | null = existingRest ? existingRest.restNormals : null;
    if (normAttr) {
      if (!existingRest) {
        restNorm = snapshotFloat32(normAttr, 3);
      }
      if (!(normAttr instanceof BufferAttribute) || !(normAttr.array instanceof Float32Array)) {
        normAttr = new Float32BufferAttribute(
          new Float32Array(restNorm ?? snapshotFloat32(normAttr, 3)),
          3,
        );
        outGeo.setAttribute('normal', normAttr);
      }
    } else {
      normAttr = new Float32BufferAttribute(new Float32Array(vertexCount * 3), 3);
      outGeo.setAttribute('normal', normAttr);
    }

    const weldGroup = existingRest
      ? existingRest.weldGroup
      : buildSeamWeldGroups(restPos, restNorm ?? undefined);
    const normalAccum = new Float32Array(vertexCount * 3);
    const touched = new Uint8Array(vertexCount);
    const indexArr = outGeo.index ? (outGeo.index.array as ArrayLike<number>) : null;
    const maxDisplacementM = isFaceMeshKey(meshKey)
      ? clamp.maxFaceDisplacementM
      : clamp.maxBodyDisplacementM;

    const applied = applyMeshTraitDeltasAndNormals({
      basis,
      meshKey,
      weights,
      restPositions: restPos,
      restNormals: restNorm,
      posArr,
      normArr: normAttr.array as Float32Array,
      indexArr,
      weldGroup,
      normalAccum,
      touched,
      maxDisplacementM,
      forceNormals: !restNorm,
    });

    affectedVertices += applied.affectedVertices;
    clampedVertices += applied.clampedVertices;
    posAttr.needsUpdate = true;
    if (applied.normalsUpdated) {
      normAttr.needsUpdate = true;
    }
    if (isFaceMeshKey(meshKey)) {
      faceEllipsoidDelta = applied.affectedVertices > 0
        ? computeFaceEllipsoidDeltaFromPositions(restPos, posArr)
        : ZERO_FACE_ELLIPSOID_DELTA;
    }

    traitGeometryRestMap.set(outGeo, { restPositions: restPos, restNormals: restNorm, weldGroup });
    outGeo.boundingBox = outGeo.boundingSphere = null;
    if (target instanceof SkinnedMesh) {
      target.geometry = outGeo;
      target.boundingBox = target.boundingSphere = null;
    }
    bakedGeometries.set(meshKey, outGeo);
  }

  const resolvedFaceDelta = faceEllipsoidDelta ?? fallbackFaceEllipsoidDelta(jointDeltas);
  let boneInverses: Matrix4[] | undefined;

  if (skeleton && relocateBones) {
    const root = findRigRoot(skeleton, options.root);
    const anchor = resolveRelocationAnchor(skeleton);
    const state = anchor ? getOrCreateRigRelocationState(anchor, skeleton, root) : undefined;
    const owner = options.relocationOwner ?? state?.owner;
    const payload: TraitRelocationCommitPayload = {
      jointDeltas,
      socketDeltas,
      jointPositionDeltas,
      faceEllipsoidDelta: resolvedFaceDelta,
      handlesBodyVolume,
    };

    if (owner) {
      // Single-owner path: delegate to AvatarProportionSolver so rest bind pose +
      // active proportions + committed deltas are applied ONCE with zero drift.
      boneInverses = owner.commitTraitRelocation(payload, skeleton);
      if (state) {
        state.activeJointDeltas = cloneDeltaMap(jointDeltas);
        state.activeSocketDeltas = cloneDeltaMap(socketDeltas);
        state.activeFaceEllipsoidDelta = resolvedFaceDelta;
        state.handlesBodyVolume = handlesBodyVolume;
        state.phase = (
          jointDeltas.size > 0 || socketDeltas.size > 0 || hasFaceEllipsoidDelta(resolvedFaceDelta) || handlesBodyVolume
        )
          ? 'committed'
          : 'neutral';
      }
    } else if (state) {
      const hadActive = state.activeJointDeltas.size > 0 || state.activeSocketDeltas.size > 0;
      const hasNext = jointDeltas.size > 0 || socketDeltas.size > 0;
      if (hadActive || hasNext) {
        ensureSkeletonRestCaptured(state, skeleton, root);
        for (const [node, restPos] of state.restPositions) {
          const delta = node.name
            ? (jointDeltas.get(node.name) ?? socketDeltas.get(node.name))
            : undefined;
          if (delta) {
            node.position.set(restPos.x + delta[0], restPos.y + delta[1], restPos.z + delta[2]);
          } else {
            node.position.copy(restPos);
          }
          node.updateMatrix();
        }
        if (jointDeltas.size > 0 && state.restBoneInverses) {
          const nextInverses = computeRelocatedBoneInverses(skeleton, {
            baseInverses: state.restBoneInverses,
            jointDeltas,
          });
          skeleton.boneInverses = nextInverses;
          boneInverses = nextInverses;
        } else if (state.restBoneInverses) {
          skeleton.boneInverses = state.restBoneInverses as Matrix4[];
        }
        root?.updateWorldMatrix(true, true);
      }
      state.activeJointDeltas = cloneDeltaMap(jointDeltas);
      state.activeSocketDeltas = cloneDeltaMap(socketDeltas);
      state.activeFaceEllipsoidDelta = resolvedFaceDelta;
      state.handlesBodyVolume = handlesBodyVolume;
      state.phase = (
        hasNext || hasFaceEllipsoidDelta(resolvedFaceDelta) || handlesBodyVolume
      )
        ? 'committed'
        : 'neutral';
    }
  }

  return {
    jointDeltas,
    socketDeltas,
    jointPositionDeltas,
    faceEllipsoidDelta: resolvedFaceDelta,
    affectedVertices,
    clampedVertices,
    handlesBodyVolume,
    postCommitTraitMorphCount: 0,
    bakedGeometries,
    ...(boneInverses ? { boneInverses } : {}),
  };
}
