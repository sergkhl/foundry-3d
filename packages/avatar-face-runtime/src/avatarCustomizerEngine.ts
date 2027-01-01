import {
  AttachedBindMode, Bone, BufferAttribute, BufferGeometry, Color, DataTexture, Float32BufferAttribute, FloatType,
  Group, Matrix4, MeshStandardMaterial, Object3D, RGBAFormat, SkinnedMesh, Texture, Vector2, Vector3,
  type CompressedArrayTexture, type CompressedTexture, type InterleavedBufferAttribute, type Skeleton,
} from 'three/webgpu';
import { ARKIT_INDEX, clamp01 } from './arkitNames.ts';
import {
  AvatarMaterial, createAvatarMaterial, type AvatarMaterialOptions, type AvatarSlotFactors, type AvatarTintMode,
} from './avatarMaterialTsl.ts';
import { AvatarHairMaterial, createAvatarHairMaterial, type AvatarHairMaterialOptions } from './hairMaterialTsl.ts';
import {
  DEFAULT_HAIR_MODE, DEFAULT_PROPORTIONS, DEFAULT_SKIN_DETAILS, sanitizeSkinDetails, traitWeightsForBasis,
  type AvatarFaceFeatures, type AvatarHairMode, type AvatarProportions, type AvatarRecipe, type AvatarSkinDetails,
  type ModularTraitRecipeInput,
} from './avatarRecipe.ts';
import { type CageProjector, type TriangleIndices } from './cage.ts';
import { fitGarmentRestPose, type RestPoseTransforms } from './garmentRestPose.ts';
import { packCompressedArrayTexture } from './compressedLayers.ts';
import { PoseCorrectNormalsUpdater } from './portrait/poseCorrectNormals.ts';
import type { ArkitWeightsInput } from './skinShadingNodes.ts';
import { bindShared, mergeBody, splitHead, validateSkeleton, type DeleteGroup } from './skinGeometry.ts';
import {
  clearSkeletonTraitRelocation, commitBakeTraits, syncAvatarFaceEllipsoid,
  type AvatarTraitBasis, type TraitCommitBakeResult, type TraitDisplacementClampOptions,
  type TraitRelocationOwner, type TraitWeightsInput,
} from './traitBasis.ts';
import type { VrmCoreSolver, VrmCoreSource } from './vrmCoreSolver.ts';

export * from './cage.ts';
export * from './compressedLayers.ts';
export type { RestPoseTransforms } from './garmentRestPose.ts';
export type { DeleteGroup } from './skinGeometry.ts';

const roles = ['map', 'normalMap', 'ormMap', 'tintMaskMap'] as const;
export type AvatarTextureLayers<T = CompressedTexture> = Partial<Record<typeof roles[number], T>>;

/** Canonical modular wardrobe slots matching AvatarRecipe.wearables (including legacy undersuit). */
export const MODULAR_WEARABLE_SLOTS = Object.freeze([
  'undersuit',
  'tops',
  'bottoms',
  'suit',
  'outerwear',
  'boots',
  'gloves',
  'backAccessory',
  'headAccessory',
  'faceAccessory',
  'hair',
] as const);
export type ModularWearableSlot = (typeof MODULAR_WEARABLE_SLOTS)[number];

export interface AvatarPartOptions {
  /** Original bind-body triangle IDs, before deduplication, LOD or splitting. */
  deleteGroup?: DeleteGroup;
  /** Fast preview only. At commit a supplied delete group takes precedence. */
  hideRegionMask?: number;
  cage?: CageProjector;
  /** Optional per-joint conversion for garments authored in another rest pose. */
  sourceToRest?: RestPoseTransforms;
  /** Override KTX2Loader maps inferred from a single PBR source material. */
  textures?: AvatarTextureLayers;
  /** Keep this wearable separable during Commit Bake (never merged into Body_Wearables; <= 1 active cloth draw). */
  clothPanel?: boolean;
}
export interface AvatarPart extends AvatarPartOptions { mesh: SkinnedMesh }

export type AvatarHeadMountOptions = Pick<
  AvatarMaterialOptions,
  | 'tintMode'
  | 'skinReferenceColor'
  | 'skinSssStrength'
  | 'skinLutMap'
  | 'microPoreMap'
  | 'microPoreMaskMap'
  | 'microPoreTiling'
  | 'microPoreStrength'
  | 'wrinkleMap'
  | 'wrinkleWeights'
  | 'wrinkleStrength'
  | 'wrinkleChannelOrder'
  | 'cosmeticDecalMap'
  | 'cosmeticMarkUvOffset'
  | 'skinUndertone'
  | 'skinDetails'
  | 'age01'
  | 'faceCenter'
  | 'faceRadii'
  | 'faceNormalBlend'
  | 'tints'
  | 'tintStrength'
>;

export interface AvatarMountOptions extends AvatarPartOptions {
  /** Opt into a hair graph on the mounted slot, using its PBR maps by default. */
  hair?: AvatarHairMaterialOptions;
  /** Override tintMode when adapting a mounted non-hair slot's AvatarMaterial. */
  tintMode?: AvatarTintMode;
  /** Optional lean realistic-face maps and shading controls when mounting the head slot. */
  head?: AvatarHeadMountOptions;
  /** Target base asset ID used to resolve shared hair headFits (e.g. 'protagonist-feminine'). */
  baseAssetId?: string;
  /** Optional hair clearance / headFits metadata (defaults to mesh.userData.clearance). */
  hairClearance?: HairClearanceMetadata | null;
  /** Optional explicit headFit override (scale + offsetM) for shared hairstyles. */
  headFit?: HairHeadFit | null;
  /** Append active weighted hair spring chains onto sharedSkeleton under the head bone (default true). */
  appendSpringChains?: boolean;
  /** Optional VrmCoreSolver override used to register VRMC_springBone hair chains on this mount. */
  vrmSolver?: VrmCoreSolver | null;
  /** Optional glTF/scene source carrying VRMC_springBone metadata for hair spring registration. */
  hairSpringSource?: VrmCoreSource | Object3D | null;
}

export interface AvatarBakeOptions {
  /** Original bind-body triangle ID for each triangle of a split or reordered body. */
  sourceTriangleIds?: TriangleIndices;
  /** Enforce the named shipping tier. Omit to use the input layers' common size. */
  tier?: 'desktop' | 'mobile';
  /** Suit palette and surface overrides apply to the merged body. Explicit cel
   * and ellipsoid settings also style plain PBR heads. Custom head graphs are retained. */
  material?: Omit<AvatarMaterialOptions, 'slots' | 'liveRegions' | keyof AvatarTextureLayers>;
  /** Optional F3DT binary trait basis (legacy-14 or modular-19) baked permanently into neutral Body/Head vertices on Commit. */
  traitBasis?: AvatarTraitBasis;
  /** Explicit trait weights (takes precedence over `recipe`, `proportions`, and `faceFeatures`). */
  traitWeights?: TraitWeightsInput;
  /** Optional full or partial AvatarRecipe automatically mapped to legacy-14 or modular-19 weights for `traitBasis`. */
  recipe?: ModularTraitRecipeInput;
  /** Optional AvatarProportions converted to trait weights when `traitBasis` is supplied without `traitWeights` or `recipe`. */
  proportions?: Partial<AvatarProportions>;
  /** Optional curated AvatarFaceFeatures paired with `proportions` for modular-19 trait bases. */
  faceFeatures?: Partial<AvatarFaceFeatures>;
  /** Relocate neutral bone/socket positions and clone/update skeleton.boneInverses when baking traits (default: true). */
  relocateTraitBones?: boolean;
  /** Optional single-owner relocation controller (e.g. AvatarProportionSolver) synchronized on Commit Bake. */
  relocationOwner?: TraitRelocationOwner;
  /** Optional coupled displacement / weight norm clamp overrides for F3DT trait baking. */
  traitClamp?: TraitDisplacementClampOptions;
  /** Optional scene/rig root used to locate Socket_* nodes outside skeleton.bones during trait relocation. */
  root?: Object3D;
}

export interface AvatarBakeInput extends AvatarBakeOptions {
  body: AvatarPart | SkinnedMesh;
  head: SkinnedMesh;
  wearables?: readonly (AvatarPart | SkinnedMesh)[];
  skeleton?: Skeleton;
  /** Always prune these regions, independently of per-wearable delete groups. */
  hideRegionMask?: number;
}

export interface BakedAvatar {
  group: Group;
  bodyWearables: SkinnedMesh<BufferGeometry, AvatarMaterial>;
  head: SkinnedMesh;
  /** Dedicated draw 3 for alpha-tested / alpha-hash hair cards (preserving hatTuck and goggleTuck morph targets). */
  readonly hairCards?: SkinnedMesh<BufferGeometry, AvatarHairMaterial>;
  /** Dedicated separable draw for <= 1 active cloth panel (e.g. Cloak_Panel), driven by openClothSim (Ultra) or VRMC_springBone (Standard/Mobile). */
  readonly clothPanel?: SkinnedMesh;
  /** Exact committed avatar draw calls: 2 (opaque) / 3 (hair cards or cloth panel) / 4 (hair cards + <= 1 cloth panel). */
  readonly drawCalls: 2 | 3 | 4;
  textures: AvatarTextureLayers<CompressedArrayTexture>;
  prunedTriangles: number;
  /** Summary of deterministic CPU Commit Bake when `traitBasis` was supplied (always 0 trait morphs). */
  traitBake?: TraitCommitBakeResult;
  /** Releases only resources owned by the bake. Shared skeleton and input maps stay live. */
  dispose(): void;
}

/**
 * Detect meshes marked as separable cloth panels (`userData.foundryClothPanel === true`,
 * `userData.clothPanel === true`, or glTF `extras.clothPanel === true`) so Commit Bake
 * keeps them separable (<= 1 active cloth draw) for Desktop-Ultra XPBD or VRMC_springBone.
 */
export function isSeparableClothPanelMesh(mesh: Object3D | null | undefined): boolean {
  if (!mesh) return false;
  const checkMeta = (meta: unknown): boolean => {
    if (!meta || typeof meta !== 'object') return false;
    const rec = meta as Record<string, unknown>;
    if (rec.foundryClothPanel === true || rec.clothPanel === true) return true;
    if (rec.extras && typeof rec.extras === 'object') {
      const extras = rec.extras as Record<string, unknown>;
      if (extras.foundryClothPanel === true || extras.clothPanel === true) return true;
    }
    return false;
  };
  if (checkMeta(mesh.userData)) return true;
  if (checkMeta((mesh as { extras?: unknown }).extras)) return true;
  const geo = (mesh as { geometry?: BufferGeometry }).geometry;
  if (geo && checkMeta(geo.userData)) return true;
  return false;
}

/** Extract a uint32 _REGION_ID bitmask from a `.delete.json` DeleteGroup payload when present. */
export function resolveDeleteGroupRegionMask(deleteGroup?: DeleteGroup): number {
  if (!deleteGroup || typeof deleteGroup !== 'object' || !('triangle_indices' in deleteGroup)) {
    return 0;
  }
  const rawMask = deleteGroup.hideRegionMask ?? deleteGroup.hide_region_mask;
  if (typeof rawMask === 'number' && Number.isFinite(rawMask) && rawMask >= 0 && rawMask <= 0xFFFFFFFF) {
    return rawMask >>> 0;
  }
  const regions = deleteGroup.hiddenRegions ?? deleteGroup.hidden_regions;
  if (regions) {
    let mask = 0;
    for (const id of regions) {
      validateRegion(id);
      mask = (mask | (1 << id)) >>> 0;
    }
    return mask;
  }
  return 0;
}

export interface HairHeadFit {
  readonly scale: readonly [number, number, number];
  readonly offsetM: readonly [number, number, number];
}

export interface HairClearanceMetadata {
  readonly foreheadOffsetM?: readonly [number, number, number];
  readonly foreheadPitchRad?: number;
  readonly sourceHeadM?: readonly [number, number, number];
  readonly headFits?: Readonly<Record<string, HairHeadFit>>;
  readonly crownRadiusM?: number;
  readonly browZ?: number;
  readonly helmetSafeTuck?: number;
  readonly geometryStyle?: string;
}

export interface ResolvedHairHeadFit {
  readonly scale: readonly [number, number, number];
  readonly offsetM: readonly [number, number, number];
  readonly sourceHeadM?: readonly [number, number, number];
  readonly matchedBaseAssetId?: string;
}

export interface BindSharedHairOptions {
  /** Target base asset ID (e.g. 'protagonist-masculine', 'protagonist-feminine', 'protagonist-human'). */
  readonly baseAssetId?: string;
  /** Explicit clearance metadata (falls back to mesh.userData.clearance). */
  readonly clearance?: HairClearanceMetadata | null;
  /** Explicit headFit override taking precedence over clearance.headFits[baseAssetId]. */
  readonly headFit?: HairHeadFit | null;
  /** Append active weighted hair spring chains onto sharedSkeleton under the head bone (default true). */
  readonly appendSpringChains?: boolean;
}

export interface BoundSharedHairResult {
  readonly geometry: BufferGeometry;
  readonly appliedFit: ResolvedHairHeadFit;
  readonly appendedBones: readonly Bone[];
  readonly activeSpringJointNames: readonly string[];
  /** Remove appended spring bones from the shared skeleton and dispose owned cloned geometry. */
  detach(): void;
}

export interface HairHeadgearTuckInput {
  /** Active head accessory ID ('helmet_explorer' | 'explorer-helmet' | 'goggles_forehead' | 'forehead-goggles' | null). */
  readonly headAccessory?: string | null;
  /** Hair mode when wearing a helmet ('tuck' | 'hide'; default 'tuck'). */
  readonly hairMode?: AvatarHairMode;
  /** Optional target weight override for hatTuck [0, 1] when helmet is active (default 1). */
  readonly hatTuckWeight?: number;
  /** Optional target weight override for goggleTuck [0, 1] when goggles are active (default 1). */
  readonly goggleTuckWeight?: number;
}

export interface HairHeadgearTuckState {
  readonly hatTuck: number;
  readonly goggleTuck: number;
  readonly hideHair: boolean;
}

/**
 * Alias glTF custom hair proxy-normal attributes (`_proxy_normal` lowercased by GLTFLoader
 * or raw `_PROXY_NORMAL`) onto `proxyNormal` sharing the exact BufferAttribute with zero copying.
 * Returns true when a valid vec3 `proxyNormal` attribute is active on the geometry.
 */
export function ensureHairProxyNormalAttribute(geometry: BufferGeometry | null | undefined): boolean {
  if (!geometry) return false;
  const existing = geometry.getAttribute('proxyNormal');
  if (existing && existing.itemSize === 3) return true;
  const raw = geometry.getAttribute('_proxy_normal') ?? geometry.getAttribute('_PROXY_NORMAL');
  if (raw && raw.itemSize === 3) {
    geometry.setAttribute('proxyNormal', raw);
    return true;
  }
  return false;
}

function setHairMorphWeight(
  target: Object3D | SkinnedMesh | null | undefined,
  names: readonly [string, string],
  weight: number,
): boolean {
  if (!target) return false;
  const clamped = clamp01(weight);
  let updated = false;
  target.traverse(node => {
    const mesh = node as Partial<SkinnedMesh>;
    const dict = mesh.morphTargetDictionary;
    const influences = mesh.morphTargetInfluences;
    if (!dict || !influences) return;
    const idx = dict[names[0]] ?? dict[names[1]];
    if (idx !== undefined && idx >= 0 && idx < influences.length) {
      influences[idx] = clamped;
      updated = true;
    }
  });
  return updated;
}

/**
 * Set the `"hatTuck"` (or `"hat_tuck"`) morph target weight across a hair mesh or avatar subtree.
 * Clamps weight to [0, 1] and returns true if at least one morph channel was updated.
 */
export function setHairHatTuck(target: Object3D | SkinnedMesh | null | undefined, weight: number): boolean {
  return setHairMorphWeight(target, ['hatTuck', 'hat_tuck'], weight);
}

/**
 * Set the `"goggleTuck"` (or `"goggle_tuck"`) morph target weight across a hair mesh or avatar subtree.
 * Clamps weight to [0, 1] and returns true if at least one morph channel was updated.
 */
export function setHairGoggleTuck(target: Object3D | SkinnedMesh | null | undefined, weight: number): boolean {
  return setHairMorphWeight(target, ['goggleTuck', 'goggle_tuck'], weight);
}

/** Resolve target hatTuck, goggleTuck, and hair visibility state from active headgear selection. */
export function resolveHairHeadgearTuck(input?: HairHeadgearTuckInput | null): HairHeadgearTuckState {
  const id = typeof input?.headAccessory === 'string' ? input.headAccessory.trim() : '';
  if (id === 'helmet_explorer' || id === 'explorer-helmet') {
    const mode = input?.hairMode ?? DEFAULT_HAIR_MODE;
    if (mode === 'hide') {
      return { hatTuck: 0, goggleTuck: 0, hideHair: true };
    }
    return { hatTuck: clamp01(input?.hatTuckWeight ?? 1), goggleTuck: 0, hideHair: false };
  }
  if (id === 'goggles_forehead' || id === 'forehead-goggles') {
    return { hatTuck: 0, goggleTuck: clamp01(input?.goggleTuckWeight ?? 1), hideHair: false };
  }
  return { hatTuck: 0, goggleTuck: 0, hideHair: false };
}

/** Apply both hatTuck and goggleTuck morph weights cleanly (returning both to 0 when unequipped). */
export function applyHairHeadgearTuck(
  target: Object3D | SkinnedMesh | null | undefined,
  input?: HairHeadgearTuckInput | null,
): HairHeadgearTuckState & { readonly updatedHatTuck: boolean; readonly updatedGoggleTuck: boolean } {
  const state = resolveHairHeadgearTuck(input);
  const updatedHatTuck = setHairHatTuck(target, state.hatTuck);
  const updatedGoggleTuck = setHairGoggleTuck(target, state.goggleTuck);
  return { ...state, updatedHatTuck, updatedGoggleTuck };
}

function isValidVec3Tuple(value: unknown): value is readonly [number, number, number] {
  return Array.isArray(value)
    && value.length === 3
    && typeof value[0] === 'number' && Number.isFinite(value[0])
    && typeof value[1] === 'number' && Number.isFinite(value[1])
    && typeof value[2] === 'number' && Number.isFinite(value[2]);
}

function readMeshClearance(mesh: Object3D | null | undefined): HairClearanceMetadata | undefined {
  const raw = mesh?.userData?.clearance;
  return raw && typeof raw === 'object' ? (raw as HairClearanceMetadata) : undefined;
}

/**
 * Resolve shared hairstyle headFit (`scale`, `offsetM`, `sourceHeadM`) for a target base
 * asset ID (`protagonist-masculine`, `protagonist-feminine`, `protagonist-human`), defaulting
 * cleanly to identity scale/offset when a base is not explicitly listed.
 */
export function resolveHairHeadFit(
  clearance?: HairClearanceMetadata | null,
  baseAssetId?: string,
  explicitFit?: HairHeadFit | null,
): ResolvedHairHeadFit {
  const sourceHeadM = isValidVec3Tuple(clearance?.sourceHeadM) ? clearance.sourceHeadM : undefined;
  const matched = explicitFit
    ?? (baseAssetId && clearance?.headFits ? clearance.headFits[baseAssetId] : undefined);
  const scale: readonly [number, number, number] = isValidVec3Tuple(matched?.scale)
    ? matched.scale
    : [1, 1, 1];
  const offsetM: readonly [number, number, number] = isValidVec3Tuple(matched?.offsetM)
    ? matched.offsetM
    : [0, 0, 0];
  if (!(scale[0] > 0 && scale[1] > 0 && scale[2] > 0)) {
    throw new RangeError('Hair headFit scale must contain strictly positive finite numbers');
  }
  return {
    scale,
    offsetM,
    ...(sourceHeadM ? { sourceHeadM } : {}),
    ...(matched && baseAssetId ? { matchedBaseAssetId: baseAssetId } : {}),
  };
}

function boneBindWorldMatrix(skeleton: Skeleton, index: number, out = new Matrix4()): Matrix4 {
  const inv = skeleton.boneInverses[index];
  if (inv && Math.abs(inv.determinant()) > 1e-12) {
    out.copy(inv).invert();
    const pos = new Vector3().setFromMatrixPosition(out);
    if (pos.lengthSq() > 1e-12) return out;
  }
  const bone = skeleton.bones[index]!;
  bone.updateWorldMatrix(true, false);
  return out.copy(bone.matrixWorld);
}

type VelocityAwareSkeleton = Skeleton & {
  previousBoneMatrices?: Float32Array | null;
  previousBoneTexture?: DataTexture | null;
};

/**
 * Resize skeleton boneMatrices, boneTexture, and r188 velocity-pass previousBoneMatrices /
 * previousBoneTexture in lockstep whenever hair spring bones are appended or removed, so
 * Three.js SkinningNode (`previousBoneMatrices.set(boneMatrices)`) never throws RangeError
 * and MorphVelocityTracker.bonesHeld() preserves exact held-pose velocity tracking.
 */
function syncSkeletonBufferSize(skeleton: Skeleton): void {
  const velSkeleton = skeleton as VelocityAwareSkeleton;
  const required = skeleton.bones.length * 16;
  const prevCurrent = skeleton.boneMatrices;
  const prevHistory = velSkeleton.previousBoneMatrices ?? null;
  const hadBoneTexture = skeleton.boneTexture !== null;
  const hadPrevTexture = velSkeleton.previousBoneTexture != null;

  if (prevCurrent && prevCurrent.length !== required) {
    const nextCurrent = new Float32Array(required);
    const keepLen = Math.min(prevCurrent.length, required);
    nextCurrent.set(prevCurrent.subarray(0, keepLen));
    for (let i = keepLen; i < required; i += 16) {
      nextCurrent[i] = 1;
      nextCurrent[i + 5] = 1;
      nextCurrent[i + 10] = 1;
      nextCurrent[i + 15] = 1;
    }
    skeleton.boneMatrices = nextCurrent;
  }

  if (skeleton.boneTexture) {
    skeleton.boneTexture.dispose();
    skeleton.boneTexture = null;
  }
  if (velSkeleton.previousBoneTexture) {
    velSkeleton.previousBoneTexture.dispose();
    velSkeleton.previousBoneTexture = null;
  }

  if (hadBoneTexture || hadPrevTexture) {
    skeleton.computeBoneTexture();
  }

  if (prevHistory) {
    // Match the exact (possibly texture-padded) length of skeleton.boneMatrices so
    // Three.js SkinningNode's `previousBoneMatrices.set(boneMatrices)` never overflows
    // and MorphVelocityTracker.bonesHeld() sees `current.length === previous.length`.
    const targetLen = skeleton.boneMatrices ? skeleton.boneMatrices.length : required;
    const nextPrev = new Float32Array(targetLen);
    const keepLen = Math.min(prevHistory.length, targetLen);
    nextPrev.set(prevHistory.subarray(0, keepLen));
    if (targetLen > keepLen && skeleton.boneMatrices) {
      nextPrev.set(skeleton.boneMatrices.subarray(keepLen, targetLen), keepLen);
    }
    velSkeleton.previousBoneMatrices = nextPrev;
    const boneTex = (skeleton as { boneTexture: DataTexture | null }).boneTexture;
    if (hadPrevTexture && boneTex) {
      const { width, height } = boneTex.image as { width: number; height: number };
      const prevTex = new DataTexture(nextPrev, width, height, RGBAFormat, FloatType);
      prevTex.needsUpdate = true;
      velSkeleton.previousBoneTexture = prevTex;
    }
  }
}

function transformVectorAttribute(
  attr: BufferAttribute | InterleavedBufferAttribute,
  mode: 'position' | 'normal' | 'tangent' | 'delta',
  origin: Vector3,
  sourceHead: Vector3,
  scale: readonly [number, number, number],
): Float32BufferAttribute {
  const [sx, sy, sz] = scale;
  const itemSize = attr.itemSize;
  const out = new Float32BufferAttribute(attr.count * itemSize, itemSize);
  out.name = attr.name;
  for (let i = 0; i < attr.count; i++) {
    const x = attr.getX(i);
    const y = attr.getY(i);
    const z = attr.getZ(i);
    if (mode === 'position') {
      out.setXYZ(
        i,
        origin.x + (x - sourceHead.x) * sx,
        origin.y + (y - sourceHead.y) * sy,
        origin.z + (z - sourceHead.z) * sz,
      );
    } else if (mode === 'delta') {
      out.setXYZ(i, x * sx, y * sy, z * sz);
    } else if (mode === 'normal') {
      const nx = x / sx;
      const ny = y / sy;
      const nz = z / sz;
      const len = Math.hypot(nx, ny, nz);
      if (len > 1e-12) out.setXYZ(i, nx / len, ny / len, nz / len);
      else out.setXYZ(i, x, y, z);
    } else {
      const tx = x * sx;
      const ty = y * sy;
      const tz = z * sz;
      const len = Math.hypot(tx, ty, tz);
      const w = itemSize >= 4 ? attr.getW(i) : 1;
      if (len > 1e-12) out.setXYZW(i, tx / len, ty / len, tz / len, w);
      else out.setXYZW(i, x, y, z, w);
    }
  }
  return out;
}

interface PreparedSpringChainAppend {
  readonly appendedBones: Bone[];
  readonly appendedParents: Bone[];
  readonly appendedInverses: Matrix4[];
  readonly appendedTipBones: Bone[];
  readonly appendedTipParents: Bone[];
  readonly activeSpringJointNames: string[];
  readonly remappedSkeleton: Skeleton;
}

interface PreparedSharedHairBind extends PreparedSpringChainAppend {
  readonly geometry: BufferGeometry;
  readonly appliedFit: ResolvedHairHeadFit;
  readonly ownsGeometry: boolean;
}

function collectActiveSkinBoneIndices(geometry: BufferGeometry): Set<number> {
  const activeIndices = new Set<number>();
  const skinIdxAttr = geometry.getAttribute('skinIndex');
  const skinWgtAttr = geometry.getAttribute('skinWeight');
  if (skinIdxAttr && skinWgtAttr) {
    for (let i = 0; i < skinIdxAttr.count; i++) {
      for (let k = 0; k < 4; k++) {
        if (skinWgtAttr.getComponent(i, k) > 0) {
          activeIndices.add(skinIdxAttr.getComponent(i, k));
        }
      }
    }
  }
  return activeIndices;
}

function copySpringBoneNodeMetadata(src: Object3D, dst: Object3D): void {
  if (Number.isInteger(src.userData.gltfNodeIndex)) {
    dst.userData.gltfNodeIndex = src.userData.gltfNodeIndex;
  }
  if (Number.isInteger(src.userData.nodeIndex)) {
    dst.userData.nodeIndex = src.userData.nodeIndex;
  }
}

function buildAppendedSpringChainPlan(
  sourceSkeleton: Skeleton,
  retainedBones: readonly Bone[],
  retainedInverses: readonly Matrix4[],
  orderedIndices: readonly number[],
  options: {
    readonly errorLabel: 'hair' | 'wearable';
    readonly fallbackRoot?: { readonly bone: Bone; readonly bindWorld: Matrix4 };
    readonly transformBindWorld: (
      srcBindWorld: Matrix4,
      parentSrcIdx: number | undefined,
      parentBindWorld: Matrix4,
    ) => Matrix4;
    readonly tipScale?: readonly [number, number, number];
  },
): PreparedSpringChainAppend | null {
  if (retainedBones.length + orderedIndices.length > 96) {
    throw new RangeError(
      `Shared skeleton with appended ${options.errorLabel} springs exceeds 96 joints (${retainedBones.length + orderedIndices.length})`,
    );
  }
  const appendedBones: Bone[] = [];
  const appendedParents: Bone[] = [];
  const appendedInverses: Matrix4[] = [];
  const appendedTipBones: Bone[] = [];
  const appendedTipParents: Bone[] = [];
  const activeSpringJointNames: string[] = [];

  if (orderedIndices.length > 0) {
    const srcBones = sourceSkeleton.bones;
    const tempSkeleton = {
      bones: retainedBones as Bone[],
      boneInverses: retainedInverses as Matrix4[],
    } as Skeleton;
    const bindWorldByBone = new Map<Bone, Matrix4>();
    if (options.fallbackRoot) {
      bindWorldByBone.set(options.fallbackRoot.bone, options.fallbackRoot.bindWorld);
    }
    const clonedBySrcIdx = new Map<number, Bone>();
    const retainedByName = new Map<string, { bone: Bone; idx: number }>();
    retainedBones.forEach((b, idx) => retainedByName.set(b.name, { bone: b, idx }));
    const srcBoneToIdx = new Map<Object3D, number>();
    srcBones.forEach((b, idx) => srcBoneToIdx.set(b, idx));
    const activeSet = new Set<number>(orderedIndices);

    for (const srcIdx of orderedIndices) {
      const srcBone = srcBones[srcIdx]!;
      const parentSrcIdx = srcBone.parent ? srcBoneToIdx.get(srcBone.parent) : undefined;
      let parentBone: Bone | undefined = options.fallbackRoot?.bone;
      let parentBindWorld: Matrix4 | undefined = options.fallbackRoot?.bindWorld;
      if (parentSrcIdx !== undefined && (options.fallbackRoot ? parentSrcIdx > 0 : true)) {
        const clonedParent = clonedBySrcIdx.get(parentSrcIdx);
        if (clonedParent) {
          parentBone = clonedParent;
          parentBindWorld = bindWorldByBone.get(clonedParent);
        } else {
          const existing = retainedByName.get(srcBones[parentSrcIdx]!.name);
          if (existing) {
            parentBone = existing.bone;
            parentBindWorld = boneBindWorldMatrix(tempSkeleton, existing.idx);
          } else if (!options.fallbackRoot) {
            parentBone = undefined;
            parentBindWorld = undefined;
          }
        }
      } else if (!options.fallbackRoot) {
        parentBone = undefined;
        parentBindWorld = undefined;
      }
      if (!parentBone || !parentBindWorld) return null;

      const srcBindWorld = boneBindWorldMatrix(sourceSkeleton, srcIdx);
      const newBindWorld = options.transformBindWorld(srcBindWorld, parentSrcIdx, parentBindWorld);
      const newBindInv = newBindWorld.clone().invert();
      const localMatrix = parentBindWorld.clone().invert().multiply(newBindWorld);

      const cloned = new Bone();
      cloned.name = srcBone.name;
      cloned.position.setFromMatrixPosition(localMatrix);
      cloned.quaternion.setFromRotationMatrix(localMatrix);
      cloned.scale.set(1, 1, 1);
      copySpringBoneNodeMetadata(srcBone, cloned);

      clonedBySrcIdx.set(srcIdx, cloned);
      bindWorldByBone.set(cloned, newBindWorld);
      appendedBones.push(cloned);
      appendedParents.push(parentBone);
      appendedInverses.push(newBindInv);
      activeSpringJointNames.push(cloned.name);
    }

    // Clone unweighted spring tip child bones as pure scene-graph children (never added to
    // sharedSkeleton.bones so the skin palette stays compact while VRMC_springBone tips resolve).
    const [tsx, tsy, tsz] = options.tipScale ?? [1, 1, 1];
    for (const srcIdx of orderedIndices) {
      const srcBone = srcBones[srcIdx]!;
      const clonedParent = clonedBySrcIdx.get(srcIdx);
      if (!clonedParent) continue;
      for (const child of srcBone.children) {
        const childSrcIdx = srcBoneToIdx.get(child);
        if (childSrcIdx !== undefined && activeSet.has(childSrcIdx)) continue;
        if (!(child instanceof Bone)) continue;
        const tip = new Bone();
        tip.name = child.name;
        tip.position.set(child.position.x * tsx, child.position.y * tsy, child.position.z * tsz);
        tip.quaternion.copy(child.quaternion);
        tip.scale.set(1, 1, 1);
        copySpringBoneNodeMetadata(child, tip);
        appendedTipBones.push(tip);
        appendedTipParents.push(clonedParent);
      }
    }
  }

  return {
    appendedBones,
    appendedParents,
    appendedInverses,
    appendedTipBones,
    appendedTipParents,
    activeSpringJointNames,
    remappedSkeleton: {
      bones: [...retainedBones, ...appendedBones],
      boneInverses: [...retainedInverses, ...appendedInverses],
    } as Skeleton,
  };
}

function attachAppendedSpringBones(skeleton: Skeleton, plan: PreparedSpringChainAppend): void {
  if (!plan.appendedBones.length && !plan.appendedTipBones.length) return;
  for (let i = 0; i < plan.appendedBones.length; i++) {
    const bone = plan.appendedBones[i]!;
    const parent = plan.appendedParents[i]!;
    parent.add(bone);
    skeleton.bones.push(bone);
    skeleton.boneInverses.push(plan.appendedInverses[i]!);
  }
  for (let i = 0; i < plan.appendedTipBones.length; i++) {
    plan.appendedTipParents[i]!.add(plan.appendedTipBones[i]!);
  }
  if (plan.appendedBones.length) {
    syncSkeletonBufferSize(skeleton);
  }
}

/**
 * Prepare a shared hair mesh's headFit geometry transform and active weighted spring-chain
 * bone clones without mutating the source mesh/geometry or sharedSkeleton yet.
 * Matches `hair_card_gen/binding.py`: transforms positions, inverse-transpose normals/proxyNormals,
 * scaled tangents, scaled morph deltas, and appends ONLY weighted spring joints (excluding
 * unweighted end handles) under the target `head` bone within the 96-joint cap.
 */
function prepareSharedHairBind(
  sourceGeometry: BufferGeometry,
  sourceSkeleton: Skeleton | undefined,
  retainedBones: readonly Bone[],
  retainedInverses: readonly Matrix4[],
  options: BindSharedHairOptions,
  meshClearance?: HairClearanceMetadata,
): PreparedSharedHairBind | null {
  const clearance = options.clearance ?? meshClearance;
  const fit = resolveHairHeadFit(clearance, options.baseAssetId, options.headFit);
  const targetHeadIdx = retainedBones.findIndex(b => b.name === 'head');
  const appendSprings = options.appendSpringChains !== false;

  const srcBones = sourceSkeleton?.bones ?? [];
  const srcHeadIdx = srcBones.findIndex(b => b.name === 'head');
  const hasExplicitFit = Boolean(
    options.headFit
    || (options.baseAssetId && clearance?.headFits?.[options.baseAssetId]),
  );

  // Collect active weighted joints from skinIndex/skinWeight (never appending unweighted end handles).
  const activeIndices = sourceSkeleton ? collectActiveSkinBoneIndices(sourceGeometry) : new Set<number>();

  // Include ancestor bones up to source head so appended spring chains remain connected.
  const activeSpringIndices: number[] = [];
  if (appendSprings && sourceSkeleton && srcHeadIdx === 0 && targetHeadIdx >= 0) {
    const retainedNames = new Set(retainedBones.map(b => b.name));
    const needed = new Set<number>();
    const boneToIndex = new Map<Object3D, number>();
    srcBones.forEach((b, i) => boneToIndex.set(b, i));
    for (const idx of activeIndices) {
      if (idx <= 0 || idx >= srcBones.length) continue;
      let cursor: number | undefined = idx;
      while (cursor !== undefined && cursor > 0) {
        if (needed.has(cursor)) break;
        const bone: Bone = srcBones[cursor]!;
        if (retainedNames.has(bone.name)) break;
        const parentIdx: number | undefined = bone.parent ? boneToIndex.get(bone.parent) : undefined;
        if (parentIdx === undefined) {
          throw new Error('Detached hair spring joint ' + bone.name);
        }
        needed.add(cursor);
        cursor = parentIdx;
      }
    }
    for (let i = 1; i < srcBones.length; i++) {
      if (needed.has(i)) activeSpringIndices.push(i);
    }
  }

  const wantsHeadFit = hasExplicitFit || Boolean(fit.sourceHeadM && targetHeadIdx >= 0);
  if (!wantsHeadFit && activeSpringIndices.length === 0) {
    return null;
  }

  if (targetHeadIdx < 0) {
    throw new Error('Shared hair binding requires a "head" bone on the shared skeleton');
  }
  if (retainedBones.length + activeSpringIndices.length > 96) {
    throw new RangeError(
      `Shared skeleton with appended hair springs exceeds 96 joints (${retainedBones.length + activeSpringIndices.length})`,
    );
  }

  const tempSkeleton = {
    bones: retainedBones as Bone[],
    boneInverses: retainedInverses as Matrix4[],
  } as Skeleton;
  const targetHeadWorld = boneBindWorldMatrix(tempSkeleton, targetHeadIdx);
  const pivot = new Vector3().setFromMatrixPosition(targetHeadWorld);
  const origin = new Vector3(
    pivot.x + fit.offsetM[0],
    pivot.y + fit.offsetM[1],
    pivot.z + fit.offsetM[2],
  );
  const sourceHead = fit.sourceHeadM
    ? new Vector3(fit.sourceHeadM[0], fit.sourceHeadM[1], fit.sourceHeadM[2])
    : (sourceSkeleton && srcHeadIdx >= 0
      ? new Vector3().setFromMatrixPosition(boneBindWorldMatrix(sourceSkeleton, srcHeadIdx))
      : pivot.clone());

  const [sx, sy, sz] = fit.scale;
  const isIdentityTransform = Math.abs(sx - 1) < 1e-7
    && Math.abs(sy - 1) < 1e-7
    && Math.abs(sz - 1) < 1e-7
    && origin.distanceTo(sourceHead) < 1e-7;

  let geometry = sourceGeometry;
  let ownsGeometry = false;
  if (!isIdentityTransform) {
    geometry = sourceGeometry.clone();
    ownsGeometry = true;
    const posAttr = sourceGeometry.getAttribute('position');
    if (posAttr) {
      geometry.setAttribute('position', transformVectorAttribute(posAttr, 'position', origin, sourceHead, fit.scale));
    }
    const nrmAttr = sourceGeometry.getAttribute('normal');
    if (nrmAttr) {
      geometry.setAttribute('normal', transformVectorAttribute(nrmAttr, 'normal', origin, sourceHead, fit.scale));
    }
    const rawProxy = sourceGeometry.getAttribute('_proxy_normal')
      ?? sourceGeometry.getAttribute('_PROXY_NORMAL')
      ?? sourceGeometry.getAttribute('proxyNormal');
    if (rawProxy && rawProxy.itemSize === 3) {
      const transformedProxy = transformVectorAttribute(rawProxy, 'normal', origin, sourceHead, fit.scale);
      if (sourceGeometry.hasAttribute('_proxy_normal')) geometry.setAttribute('_proxy_normal', transformedProxy);
      if (sourceGeometry.hasAttribute('_PROXY_NORMAL')) geometry.setAttribute('_PROXY_NORMAL', transformedProxy);
      geometry.setAttribute('proxyNormal', transformedProxy);
    }
    const tanAttr = sourceGeometry.getAttribute('tangent');
    if (tanAttr && tanAttr.itemSize === 4) {
      geometry.setAttribute('tangent', transformVectorAttribute(tanAttr, 'tangent', origin, sourceHead, fit.scale));
    }
    const morphPositions = sourceGeometry.morphAttributes.position;
    if (morphPositions?.length) {
      const morphMode = sourceGeometry.morphTargetsRelative ? 'delta' : 'position';
      geometry.morphAttributes = {
        ...geometry.morphAttributes,
        position: morphPositions.map(target => transformVectorAttribute(target, morphMode, origin, sourceHead, fit.scale)),
      };
    }
    geometry.boundingBox = geometry.boundingSphere = null;
  }

  const targetHeadBone = retainedBones[targetHeadIdx]!;
  const springPlan: PreparedSpringChainAppend = activeSpringIndices.length > 0 && sourceSkeleton
    ? buildAppendedSpringChainPlan(sourceSkeleton, retainedBones, retainedInverses, activeSpringIndices, {
      errorLabel: 'hair',
      fallbackRoot: { bone: targetHeadBone, bindWorld: targetHeadWorld },
      transformBindWorld: (srcBindWorld) => {
        const srcPos = new Vector3().setFromMatrixPosition(srcBindWorld);
        const newPos = new Vector3(
          origin.x + (srcPos.x - sourceHead.x) * sx,
          origin.y + (srcPos.y - sourceHead.y) * sy,
          origin.z + (srcPos.z - sourceHead.z) * sz,
        );
        return srcBindWorld.clone().setPosition(newPos);
      },
      tipScale: fit.scale,
    })!
    : {
      appendedBones: [],
      appendedParents: [],
      appendedInverses: [],
      appendedTipBones: [],
      appendedTipParents: [],
      activeSpringJointNames: [],
      remappedSkeleton: {
        bones: [...retainedBones],
        boneInverses: [...retainedInverses],
      } as Skeleton,
    };

  return {
    ...springPlan,
    geometry,
    appliedFit: fit,
    ownsGeometry,
  };
}

function detachAppendedSpringBones(skeleton: Skeleton, bones: readonly Bone[]): void {
  if (!bones.length) return;
  const toRemove = new Set<Bone>(bones);
  for (const bone of bones) bone.removeFromParent();
  for (let i = skeleton.bones.length - 1; i >= 0; i--) {
    if (toRemove.has(skeleton.bones[i]!)) {
      skeleton.bones.splice(i, 1);
      skeleton.boneInverses.splice(i, 1);
    }
  }
  syncSkeletonBufferSize(skeleton);
}

/**
 * Append active weighted wearable spring-chain bones (e.g. Standard/Mobile VRMC_springBone
 * cloak chains parented under `upperChest`/`chest`/`spine`/`hips`) onto the shared skeleton
 * within the hard 96-joint cap, leaving unmapped root bones to fail closed in `bindShared`.
 */
function prepareWearableSpringChainBind(
  sourceGeometry: BufferGeometry,
  sourceSkeleton: Skeleton | undefined,
  retainedBones: readonly Bone[],
  retainedInverses: readonly Matrix4[],
): PreparedSpringChainAppend | null {
  if (!sourceSkeleton?.bones.length) return null;
  const activeIndices = collectActiveSkinBoneIndices(sourceGeometry);
  if (activeIndices.size === 0) return null;

  const retainedNames = new Set(retainedBones.map(b => b.name));
  const srcBones = sourceSkeleton.bones;
  const srcBoneToIdx = new Map<Object3D, number>();
  srcBones.forEach((b, idx) => srcBoneToIdx.set(b, idx));

  const needed = new Set<number>();
  for (const idx of activeIndices) {
    if (idx < 0 || idx >= srcBones.length) continue;
    let cursor: number | undefined = idx;
    const chain: number[] = [];
    let anchored = false;
    while (cursor !== undefined) {
      const bone: Bone = srcBones[cursor]!;
      if (retainedNames.has(bone.name) || needed.has(cursor)) {
        anchored = true;
        break;
      }
      chain.push(cursor);
      const parentIdx: number | undefined = bone.parent ? srcBoneToIdx.get(bone.parent) : undefined;
      if (parentIdx === undefined) break;
      cursor = parentIdx;
    }
    if (!anchored) continue;
    for (const c of chain) needed.add(c);
  }

  if (needed.size === 0) return null;
  const orderedIndices: number[] = [];
  for (let i = 0; i < srcBones.length; i++) {
    if (needed.has(i)) orderedIndices.push(i);
  }

  return buildAppendedSpringChainPlan(sourceSkeleton, retainedBones, retainedInverses, orderedIndices, {
    errorLabel: 'wearable',
    transformBindWorld: (srcBindWorld, parentSrcIdx, parentBindWorld) => {
      const srcParentBindWorld = boneBindWorldMatrix(sourceSkeleton, parentSrcIdx!);
      const localMatrix = srcParentBindWorld.clone().invert().multiply(srcBindWorld);
      return parentBindWorld.clone().multiply(localMatrix);
    },
  });
}

/**
 * Bind a shared hairstyle SkinnedMesh onto a target base's shared skeleton:
 * - Applies `headFits[baseAssetId]` (scale + offsetM) to positions, inverse-transpose normals/proxyNormals,
 *   tangents, and morph targets (`hatTuck`, `goggleTuck`) without mutating source GLB buffers.
 * - Appends only active weighted spring joints under the target `head` bone (<= 96 joints total)
 *   and returns a `detach()` cleanup handle.
 */
export function bindSharedHairToSkeleton(
  mesh: SkinnedMesh,
  sharedSkeleton: Skeleton,
  options: BindSharedHairOptions = {},
): BoundSharedHairResult {
  validateSkeleton(sharedSkeleton);
  const prepared = prepareSharedHairBind(
    mesh.geometry,
    mesh.skeleton,
    sharedSkeleton.bones,
    sharedSkeleton.boneInverses,
    options,
    readMeshClearance(mesh),
  );
  const sourceGeometry = mesh.geometry;
  const sourceSkeleton = mesh.skeleton;
  if (!prepared) {
    ensureHairProxyNormalAttribute(mesh.geometry);
    bindShared(mesh, sharedSkeleton);
    return {
      geometry: mesh.geometry,
      appliedFit: resolveHairHeadFit(options.clearance ?? readMeshClearance(mesh), options.baseAssetId, options.headFit),
      appendedBones: [],
      activeSpringJointNames: [],
      detach() {},
    };
  }

  attachAppendedSpringBones(sharedSkeleton, prepared);

  const working = new SkinnedMesh(prepared.geometry, mesh.material);
  working.name = mesh.name;
  working.skeleton = sourceSkeleton;
  working.bindMatrix.copy(mesh.bindMatrix);
  ensureHairProxyNormalAttribute(working.geometry);
  try {
    bindShared(working, sharedSkeleton);
  } catch (error) {
    for (const tip of prepared.appendedTipBones) tip.removeFromParent();
    detachAppendedSpringBones(sharedSkeleton, prepared.appendedBones);
    if (prepared.ownsGeometry) prepared.geometry.dispose();
    if (working.geometry !== prepared.geometry && working.geometry !== sourceGeometry) {
      working.geometry.dispose();
    }
    throw error;
  }

  if (prepared.ownsGeometry && working.geometry !== prepared.geometry) {
    prepared.geometry.dispose();
  }
  mesh.geometry = working.geometry;
  mesh.bindMode = AttachedBindMode;
  mesh.bind(sharedSkeleton, mesh.bindMatrix);

  let detached = false;
  return {
    geometry: mesh.geometry,
    appliedFit: prepared.appliedFit,
    appendedBones: prepared.appendedBones,
    activeSpringJointNames: prepared.activeSpringJointNames,
    detach() {
      if (detached) return;
      detached = true;
      for (const tip of prepared.appendedTipBones) tip.removeFromParent();
      detachAppendedSpringBones(sharedSkeleton, prepared.appendedBones);
      if (mesh.geometry !== sourceGeometry) {
        mesh.geometry.dispose();
        mesh.geometry = sourceGeometry;
      }
      mesh.skeleton = sourceSkeleton;
    },
  };
}

/**
 * Compute the rigid socket local offset matrix for 1-GLB forehead accessories
 * directly from active hairstyle clearance metadata (for use with `RigidSocketBatch`).
 * When `baseAssetId` is supplied and `clearance.headFits[baseAssetId]` exists, scales and
 * shifts the offset to match the shared head fit.
 */
export function resolveHairClearanceOffset(
  clearance?: HairClearanceMetadata | null,
  baseAssetId?: string,
): Matrix4 {
  const matrix = new Matrix4();
  if (!clearance) return matrix;
  const offset = clearance.foreheadOffsetM;
  let x = offset && Number.isFinite(offset[0]) ? offset[0] : 0;
  let y = offset && Number.isFinite(offset[1]) ? offset[1] : 0;
  let z = offset && Number.isFinite(offset[2]) ? offset[2] : 0;
  const fit = baseAssetId && clearance.headFits ? clearance.headFits[baseAssetId] : undefined;
  if (fit) {
    if (isValidVec3Tuple(fit.scale)) {
      x *= fit.scale[0];
      y *= fit.scale[1];
      z *= fit.scale[2];
    }
    if (isValidVec3Tuple(fit.offsetM)) {
      x += fit.offsetM[0];
      y += fit.offsetM[1];
      z += fit.offsetM[2];
    }
  }
  const pitch = typeof clearance.foreheadPitchRad === 'number' && Number.isFinite(clearance.foreheadPitchRad)
    ? clearance.foreheadPitchRad
    : 0;
  if (pitch !== 0) {
    matrix.makeRotationX(pitch);
  }
  matrix.setPosition(x, y, z);
  return matrix;
}

interface PreparedPart extends AvatarPart {
  convert?: (positions: Float32Array) => void;
  tempGeometry?: BufferGeometry;
}

function asPart(part: AvatarPart | SkinnedMesh): PreparedPart {
  if (!('mesh' in part)) return { mesh: part };
  if (!part.sourceToRest) return { ...part };
  const mesh = part.mesh.clone(false);
  const convert = fitGarmentRestPose(mesh, part.sourceToRest);
  return { ...part, mesh, sourceToRest: undefined, convert, tempGeometry: mesh.geometry };
}

function pbrMaps(material: SkinnedMesh['material']) {
  if (Array.isArray(material)) throw new Error('Each body or wearable slot requires a single material');
  if (material instanceof AvatarMaterial) return material.sourceMaps;
  const pbr = material as Partial<MeshStandardMaterial>;
  return { map: pbr.map, normalMap: pbr.normalMap, ormMap: pbr.roughnessMap ?? pbr.metalnessMap ?? pbr.aoMap };
}

function palette(material: AvatarMaterial): Pick<
  AvatarMaterialOptions,
  'tints' | 'tintStrength' | 'tintMode' | 'skinReferenceColor'
  | 'unmaskedTintColor' | 'unmaskedTintReferenceColor' | 'unmaskedTintStrength'
> {
  return {
    tints: [material.uTintR.value, material.uTintG.value, material.uTintB.value, material.uTintA.value],
    tintStrength: material.uTintStrength.value,
    tintMode: material.tintMode,
    skinReferenceColor: material.uSkinReferenceColor.value,
    unmaskedTintColor: material.uUnmaskedTintColor.value,
    unmaskedTintReferenceColor: material.uUnmaskedTintReferenceColor.value,
    unmaskedTintStrength: material.uUnmaskedTintStrength.value,
  };
}

// Keep the current controls when a caller mounts an existing groom with new maps.
function hairSettings(m: AvatarHairMaterial): AvatarHairMaterialOptions {
  return {
    hairCenter: m.uHairCenter.value, hairRadii: m.uHairRadii.value, normalTransfer: m.uNormalTransfer.value,
    flowMap: m.flowMap, depthMap: m.depthMap, depthMapChannels: m.depthMapChannels,
    strandIdVariation: m.uStrandIdVariation.value, tangentMode: m.tangentMode, rootMode: m.rootMode,
    anisotropy: m.uAnisotropy.value, primaryShift: m.uPrimaryShift.value, specSharpness: m.uSpecSharpness.value,
    secondaryShift: m.uSecondaryShift.value, secondaryStrength: m.uSecondaryStrength.value,
    rimTransmission: m.uRimTransmission.value, rootAO: m.uRootAO.value, fiberDetail: m.uFiberDetail.value,
    alphaMode: m.alphaMode, alphaCutoff: m.alphaMode === 'mask' ? m.maskCutoff : undefined,
    hashAlphaFloor: m.hashAlphaFloor, shadowAlphaCutoff: m.uShadowAlphaCutoff.value,
    alphaToCoverage: m.alphaToCoverage, studioCards: m.studioCards,
    hairMask: m.hairMask ?? undefined,
  };
}

function isHairFlowTexture(tex: Texture | null | undefined, hint: unknown): tex is Texture {
  if (!tex) return false;
  if (typeof hint === 'string' && hint.length > 0) {
    return !tex.name || tex.name === hint || /^hair_flow\b|flow/i.test(tex.name);
  }
  return /^hair_flow\b|_flow$/i.test(tex.name);
}

function isHairDepthTexture(tex: Texture | null | undefined, hint: unknown): tex is Texture {
  if (!tex) return false;
  if (typeof hint === 'string' && hint.length > 0) {
    return !tex.name || tex.name === hint || /^hair_depth\b|depth/i.test(tex.name);
  }
  return /^hair_depth\b|hair.*depth|_depth$/i.test(tex.name);
}

interface ResolvedHairMaps {
  readonly map?: Texture | null;
  readonly normalMap?: Texture | null;
  readonly ormMap?: Texture | null;
  readonly tintMaskMap?: Texture | null;
  readonly flowMap?: Texture | null;
  readonly depthMap?: Texture | null;
  readonly depthMapChannels?: 'r' | 'rgb';
  readonly inferredCardAlpha?: { readonly alphaMode: 'mask'; readonly alphaCutoff: number };
  readonly detected: boolean;
}

/**
 * Extract flowMap (hair_flow) and depthMap (hair_depth) cleanly from glTF MeshStandardMaterial
 * slots and material extras/userData without texture.clone(), preventing hair_flow from being
 * misinterpreted as a tangent normalMap or hair_depth (B=strandId) as an ORM metalnessMap.
 */
function resolveHairSourceMaps(
  material: SkinnedMesh['material'],
  hairOptions?: AvatarHairMaterialOptions,
): ResolvedHairMaps {
  const base = pbrMaps(material);
  if (material instanceof AvatarHairMaterial) {
    return {
      ...base,
      flowMap: material.flowMap,
      depthMap: material.depthMap,
      depthMapChannels: material.depthMapChannels,
      detected: Boolean(material.flowMap || material.depthMap),
    };
  }
  const pbr = material as Partial<MeshStandardMaterial>;
  const meta = (pbr.userData ?? {}) as Record<string, unknown>;
  const flowHint = meta.flowMap;
  const depthHint = meta.depthMap;

  let flowMap: Texture | null | undefined;
  let normalMap = base.normalMap;
  if (flowHint instanceof Texture) {
    flowMap = flowHint;
    if (normalMap === flowMap) normalMap = null;
  } else if (isHairFlowTexture(pbr.normalMap, flowHint)) {
    flowMap = pbr.normalMap;
    normalMap = null;
  }

  let depthMap: Texture | null | undefined;
  let ormMap = base.ormMap;
  if (depthHint instanceof Texture) {
    depthMap = depthHint;
    if (ormMap === depthMap) ormMap = null;
  } else {
    for (const candidate of [pbr.aoMap, pbr.roughnessMap, pbr.metalnessMap]) {
      if (isHairDepthTexture(candidate, depthHint)) {
        depthMap = candidate;
        if (ormMap === depthMap) ormMap = null;
        break;
      }
    }
  }

  const metaChannels = meta.depthMapChannels === 'r' || meta.depthMapChannels === 'rgb'
    ? meta.depthMapChannels
    : undefined;
  const detected = Boolean(flowMap || depthMap);
  const inferredCardAlpha = hairOptions?.alphaMode === undefined
    && detected
    && typeof pbr.alphaTest === 'number'
    && pbr.alphaTest > 0
    ? { alphaMode: 'mask' as const, alphaCutoff: pbr.alphaTest }
    : undefined;

  return {
    map: base.map,
    normalMap,
    ormMap,
    tintMaskMap: 'tintMaskMap' in base ? base.tintMaskMap : undefined,
    ...(flowMap !== undefined ? { flowMap } : {}),
    ...(depthMap !== undefined ? { depthMap } : {}),
    ...(metaChannels !== undefined ? { depthMapChannels: metaChannels } : {}),
    ...(inferredCardAlpha ? { inferredCardAlpha } : {}),
    detected,
  };
}

function realisticHeadSettings(m: AvatarMaterial): Partial<AvatarMaterialOptions> {
  return {
    skinSssStrength: m.uSkinSssStrength.value,
    ...(m.skinLutMap ? { skinLutMap: m.skinLutMap } : {}),
    ...(m.microPoreMap ? {
      microPoreMap: m.microPoreMap,
      microPoreTiling: m.uMicroPoreTiling.value,
      microPoreStrength: m.uMicroPoreStrength.value,
    } : {}),
    ...(m.microPoreMaskMap ? { microPoreMaskMap: m.microPoreMaskMap } : {}),
    ...(m.wrinkleMap ? {
      wrinkleMap: m.wrinkleMap,
      wrinkleWeights: m.uWrinkleWeights.value,
      wrinkleStrength: m.uWrinkleStrength.value,
      wrinkleChannelOrder: m.wrinkleChannelOrder,
    } : {}),
    ...(m.cosmeticDecalMap ? {
      cosmeticDecalMap: m.cosmeticDecalMap,
      cosmeticMarkUvOffset: m.uFacialMarkUvOffset.value,
    } : {}),
  };
}

function adaptPbr(material: SkinnedMesh['material'], options: AvatarMaterialOptions) {
  const pbr = material as Partial<MeshStandardMaterial>;
  const live = material instanceof AvatarMaterial ? material : null;
  const result = createAvatarMaterial({
    color: pbr.color, roughness: pbr.roughness, metalness: pbr.metalness, normalScale: pbr.normalScale,
    ...pbrMaps(material),
    ...(live && {
      celStrength: live.uCelStrength, faceCenter: live.uFaceCenter.value,
      faceRadii: live.uFaceRadii.value, faceNormalBlend: live.uFaceNormalBlend.value, ...palette(live),
      ...realisticHeadSettings(live),
    }),
    ...options,
  });
  if (live) {
    result.setMicroPoreEnabled(live.microPoreEnabled);
  }
  if (live && options.skinDetails === undefined && options.skinUndertone === undefined) {
    result.uSkinUndertone.value = live.uSkinUndertone.value;
    result.uFreckles.value = live.uFreckles.value;
    result.uLipTintColor.value.copy(live.uLipTintColor.value);
    result.uLipTintStrength.value = live.uLipTintStrength.value;
    result.uEyeAccentStrength.value = live.uEyeAccentStrength.value;
    result.uBlushStrength.value = live.uBlushStrength.value;
    result.uFacialMarkIndex.value = live.uFacialMarkIndex.value;
  }
  if (!Array.isArray(material)) {
    result.vertexColors = material.vertexColors;
    result.side = material.side;
    result.transparent = material.transparent;
    result.forceSinglePass = material.forceSinglePass;
    result.opacity = material.opacity;
    result.alphaTest = material.alphaTest;
    if (pbr.emissive) result.emissive.copy(pbr.emissive);
    result.emissiveMap = pbr.emissiveMap ?? null;
    result.emissiveIntensity = pbr.emissiveIntensity ?? 1;
  }
  return result;
}

function resolveLayer(part: AvatarPart, { tier, material }: AvatarBakeOptions) {
  const pbr = part.mesh.material as Partial<MeshStandardMaterial>;
  const source: AvatarTextureLayers<Texture | null> = { ...pbrMaps(part.mesh.material), ...part.textures };
  const textures: AvatarTextureLayers = {};
  for (const role of roles) {
    const texture = source[role];
    if (!texture) continue;
    if (!('isCompressedTexture' in texture) || !texture.isCompressedTexture) {
      throw new TypeError('Bake requires KTX2Loader compressed textures for ' + role);
    }
    const layer = texture as CompressedTexture;
    const size = tier === 'mobile' ? 512 : 1024;
    if (tier && (layer.image.width !== size || layer.image.height !== size)) {
      throw new RangeError(tier + ' layers require ' + size + 'px square maps');
    }
    textures[role] = layer;
  }
  const liveMat = part.mesh.material instanceof AvatarMaterial && !(part.mesh.material instanceof AvatarHairMaterial)
    ? part.mesh.material : null;
  const factors: AvatarSlotFactors = {
    color: pbr.color ?? new Color(), roughness: material?.roughness ?? pbr.roughness ?? 1,
    metalness: material?.metalness ?? pbr.metalness ?? 0,
    normalScale: material?.normalScale ?? pbr.normalScale ?? new Vector2(1, 1),
    map: !!textures.map, normalMap: !!textures.normalMap,
    ormMap: !!textures.ormMap, tintMaskMap: !!textures.tintMaskMap,
    unmaskedTint: Boolean(liveMat && liveMat.uUnmaskedTintStrength.value > 0),
    ...(liveMat && textures.tintMaskMap && !material?.tints ? {
      tints: [
        liveMat.uTintR.value.clone(),
        liveMat.uTintG.value.clone(),
        liveMat.uTintB.value.clone(),
        liveMat.uTintA.value.clone(),
      ] as const,
    } : {}),
  };
  return { textures, factors };
}

/** Convert the coarse preview mask only for slots that lack a precise triangle list. */
function previewGroup(body: SkinnedMesh, mask: number, originalIds?: TriangleIndices): number[] {
  const g = body.geometry, region = g.getAttribute('_region_id');
  if (!region) throw new Error('A preview mask needs _region_id or a baked deleteGroup');
  const ids: number[] = [];
  const end = g.index?.count ?? region.count;
  for (let i = 0; i < end; i += 3) {
    const bit = region.getX(g.index?.getX(i) ?? i);
    validateRegion(bit);
    if (mask & (1 << bit)) ids.push(originalIds?.[i / 3] ?? i / 3);
  }
  return ids;
}

/**
 * Non-destructive canonical commit bake supporting 2-draw opaque cel and 3-draw card hair
 * contracts. Render the returned group under the same rig root without the editor parts.
 * Socket props and optional outline passes are separate.
 */
export function bakeAvatar(input: AvatarBakeInput): BakedAvatar {
  const tempGeometries: BufferGeometry[] = [];
  const body = asPart(input.body);
  if (body.tempGeometry) tempGeometries.push(body.tempGeometry);
  const wearables = (input.wearables ?? []).map(part => {
    const prepared = asPart(part);
    if (prepared.tempGeometry) tempGeometries.push(prepared.tempGeometry);
    return prepared;
  });
  const parts: PreparedPart[] = [body, ...wearables];

  try {
    const hairIndices: number[] = [];
    for (let i = 0; i < parts.length; i++) {
      if (parts[i]!.mesh.material instanceof AvatarHairMaterial) hairIndices.push(i);
    }
    if (hairIndices.length > 1) {
      throw new Error('The merged avatar supports one hair slot');
    }
    const hairIndex = hairIndices[0] ?? -1;
    const hairPart = hairIndex >= 0 ? parts[hairIndex] : undefined;
    const hairMat = hairPart?.mesh.material instanceof AvatarHairMaterial ? hairPart.mesh.material : undefined;
    if (hairPart) {
      ensureHairProxyNormalAttribute(hairPart.mesh.geometry);
    }
    if (hairIndex === 0 && hairMat && hairMat.alphaMode !== 'opaque') {
      throw new Error('Body cannot use alpha hair cards');
    }
    const hasCardHair = Boolean(hairIndex > 0 && hairPart && hairMat && hairMat.alphaMode !== 'opaque');

    const clothIndices: number[] = [];
    for (let i = 0; i < parts.length; i++) {
      const part = parts[i]!;
      if (part.clothPanel === true || isSeparableClothPanelMesh(part.mesh)) {
        clothIndices.push(i);
      }
    }
    if (clothIndices.includes(0)) {
      throw new Error('Body cannot be a separable cloth panel');
    }
    if (clothIndices.length > 1) {
      throw new Error('The merged avatar supports at most 1 active cloth panel');
    }
    const clothIndex = clothIndices[0] ?? -1;
    const clothPart = clothIndex >= 0 ? parts[clothIndex] : undefined;
    if (clothIndex >= 0 && clothIndex === hairIndex) {
      throw new Error('Hair slot cannot also be a separable cloth panel');
    }

    const opaqueParts = parts.filter((_, idx) => (!hasCardHair || idx !== hairIndex) && idx !== clothIndex);
    const opaqueHairLayer = hasCardHair || !hairPart ? -1 : opaqueParts.indexOf(hairPart);
    const opaqueHair = opaqueHairLayer >= 0 ? hairMat : undefined;

    const skeleton = input.skeleton ?? body.mesh.skeleton;
    validateSkeleton(skeleton);
    const head = splitHead(input.head, skeleton);

    let traitBake: TraitCommitBakeResult | undefined;
    const resolvedTraitWeights: TraitWeightsInput | undefined = input.traitBasis
      ? (
        input.traitWeights ?? (
          input.recipe
            ? traitWeightsForBasis(input.recipe, input.traitBasis.byName.keys())
            : (input.proportions || input.faceFeatures)
              ? traitWeightsForBasis(
                { proportions: input.proportions, faceFeatures: input.faceFeatures },
                input.traitBasis.byName.keys(),
              )
              : {}
        )
      )
      : undefined;

    if (input.traitBasis && resolvedTraitWeights) {
      const traitBody = body.mesh.clone(false);
      traitBake = commitBakeTraits(
        { Body: traitBody, Head: head },
        skeleton,
        input.traitBasis,
        resolvedTraitWeights,
        {
          cloneGeometries: true,
          relocateBones: input.relocateTraitBones ?? true,
          root: input.root,
          relocationOwner: input.relocationOwner,
          clamp: input.traitClamp,
        },
      );
      if (traitBody.geometry !== body.mesh.geometry) {
        tempGeometries.push(traitBody.geometry);
        body.mesh = traitBody;
      }

      // Project any caged garments against the trait-deformed unpruned body before pruning hidden triangles.
      const hasCagedWearables = wearables.some(part => part.cage !== undefined);
      if (hasCagedWearables) {
        const bodyPosAttr = body.mesh.geometry.getAttribute('position');
        let bodyPositions: Float32Array;
        if (bodyPosAttr.array instanceof Float32Array && bodyPosAttr.itemSize === 3) {
          bodyPositions = bodyPosAttr.array;
        } else {
          bodyPositions = new Float32Array(bodyPosAttr.count * 3);
          for (let i = 0; i < bodyPosAttr.count; i++) {
            bodyPositions[i * 3] = bodyPosAttr.getX(i);
            bodyPositions[i * 3 + 1] = bodyPosAttr.getY(i);
            bodyPositions[i * 3 + 2] = bodyPosAttr.getZ(i);
          }
        }
        for (const part of wearables) {
          if (!part.cage) continue;
          const projectedMesh = part.mesh.clone(false);
          const projectedGeo = part.mesh.geometry.clone();
          const projectedPos = new Float32BufferAttribute(part.cage.vertexCount * 3, 3);
          const points = part.cage.project(bodyPositions, projectedPos.array as Float32Array);
          part.convert?.(points);
          projectedGeo.setAttribute('position', projectedPos);
          projectedGeo.boundingBox = projectedGeo.boundingSphere = null;
          projectedMesh.geometry = projectedGeo;
          tempGeometries.push(projectedGeo);
          part.mesh = projectedMesh;
        }
      }
    }

    const groups: DeleteGroup[] = [];
    let previewMask = (input.hideRegionMask ?? 0) >>> 0;
    for (const part of parts) {
      if (part.deleteGroup) groups.push(part.deleteGroup);
      else previewMask = (previewMask | (part.hideRegionMask ?? 0)) >>> 0;
    }
    if (previewMask) groups.push(previewGroup(body.mesh, previewMask, input.sourceTriangleIds));
    const layers = opaqueParts.map(part => resolveLayer(part, input));
    let size: number | undefined;
    for (const layer of layers) {
      for (const map of Object.values(layer.textures)) {
        size ??= map.image.width;
        if (map.image.width !== size || map.image.height !== size) throw new Error('Expected a uniform square texture tier');
      }
    }
    const { geometry, prunedTriangles } = mergeBody(opaqueParts.map(part => part.mesh), skeleton, groups, input.sourceTriangleIds);
    const clothIndexCount = clothPart
      ? (clothPart.mesh.geometry.index?.count ?? clothPart.mesh.geometry.getAttribute('position').count)
      : 0;
    if (input.tier === 'mobile' && (geometry.index!.count + clothIndexCount) > 15000 * 3) {
      geometry.dispose();
      throw new RangeError('Mobile dressed body exceeds 15000 triangles');
    }
    const textures: BakedAvatar['textures'] = {};
    for (const role of roles) {
      const slots = layers.map(layer => layer.textures[role]);
      const valid = slots.find(layer => layer !== undefined);
      // Missing maps use a valid block stream and a neutral shader factor. This
      // avoids fabricating compressed zero blocks (invalid for some GPU formats).
      if (valid) textures[role] = packCompressedArrayTexture(slots.map(layer => layer ?? valid));
    }
    const live = body.mesh.material;
    // AvatarRecipe defines one four-color suit palette. An explicit recipe wins.
    const tinted = opaqueParts.map(part => part.mesh.material)
      .filter((m): m is AvatarMaterial => m instanceof AvatarMaterial && m !== opaqueHair && !!m.tintMaskMap);
    const dye = tinted.find(m => m.uTintStrength.value > 0) ?? tinted[0];
    const unmasked = opaqueParts.map(part => part.mesh.material)
      .find((m): m is AvatarMaterial => m instanceof AvatarMaterial && m !== opaqueHair && m.uUnmaskedTintStrength.value > 0);
    const { faceCenter, faceRadii, faceNormalBlend, ...style } = input.material ?? {};
    const tintedLayers = layers.filter(layer => layer.factors.tints);
    const hasDistinctSlotTints = tintedLayers.length > 1 && tintedLayers.some(layer =>
      layer.factors.tints!.some((c, i) => !c.equals(tintedLayers[0]!.factors.tints![i]!)));
    if (!hasDistinctSlotTints) {
      for (const layer of layers) delete layer.factors.tints;
    }
    const materialOptions: AvatarMaterialOptions = {
      ...(dye && !style.tints && palette(dye)),
      ...(unmasked && style.unmaskedTintColor === undefined && {
        unmaskedTintColor: unmasked.uUnmaskedTintColor.value,
        unmaskedTintReferenceColor: unmasked.uUnmaskedTintReferenceColor.value,
        unmaskedTintStrength: unmasked.uUnmaskedTintStrength.value,
      }),
      celStrength: style.mode ? undefined : hairMat ? hairMat.uCelStrength :
        live instanceof AvatarMaterial ? live.uCelStrength.value : undefined,
      ...style, ...textures, slots: layers.map(layer => layer.factors), liveRegions: false,
    };
    const material = opaqueHair
      ? opaqueHair.forSlot(opaqueHairLayer, materialOptions, opaqueParts[opaqueHairLayer]!.mesh.geometry)
      : createAvatarMaterial(materialOptions);
    let ownedHeadMaterial: AvatarMaterial | undefined;
    // An existing node graph can contain custom eye shading. Keep it intact.
    if (head.material instanceof MeshStandardMaterial &&
      (hairMat instanceof AvatarHairMaterial || style.mode || style.celStrength !== undefined ||
        faceCenter || faceRadii || faceNormalBlend !== undefined)) {
      ownedHeadMaterial = adaptPbr(head.material, {
        celStrength: material.uCelStrength, faceCenter, faceRadii, faceNormalBlend, liveRegions: false,
      });
      head.material = ownedHeadMaterial;
    }
    if (traitBake && head.material instanceof AvatarMaterial) {
      syncAvatarFaceEllipsoid(head.material, traitBake.faceEllipsoidDelta, faceCenter, faceRadii);
    }
    material.vertexColors = geometry.hasAttribute('color');
    const bodyWearables = new SkinnedMesh(geometry, material);
    bodyWearables.name = 'Body_Wearables';
    bodyWearables.bindMode = AttachedBindMode;
    bodyWearables.bind(skeleton, body.mesh.bindMatrix);
    bodyWearables.castShadow = body.mesh.castShadow;
    bodyWearables.receiveShadow = body.mesh.receiveShadow;

    let hairCards: SkinnedMesh<BufferGeometry, AvatarHairMaterial> | undefined;
    let ownedHairGeometry: BufferGeometry | undefined;
    let ownedHairMaterial: AvatarHairMaterial | undefined;
    if (hasCardHair && hairPart && hairMat) {
      const committedHair = hairPart.mesh.clone(false) as SkinnedMesh<BufferGeometry, AvatarHairMaterial>;
      committedHair.name = 'Hair_Cards';
      committedHair.visible = true;
      ensureHairProxyNormalAttribute(committedHair.geometry);
      if (hairPart.mesh.morphTargetDictionary) {
        committedHair.morphTargetDictionary = { ...hairPart.mesh.morphTargetDictionary };
      }
      if (hairPart.mesh.morphTargetInfluences) {
        committedHair.morphTargetInfluences = [...hairPart.mesh.morphTargetInfluences];
      }
      bindShared(committedHair, skeleton);
      const committedHairTempIdx = tempGeometries.indexOf(committedHair.geometry);
      if (committedHairTempIdx >= 0) {
        tempGeometries.splice(committedHairTempIdx, 1);
        ownedHairGeometry = committedHair.geometry;
      } else if (committedHair.geometry !== hairPart.mesh.geometry) {
        ownedHairGeometry = committedHair.geometry;
      }
      ownedHairMaterial = createAvatarHairMaterial({
        color: hairMat.color,
        roughness: hairMat.roughness,
        metalness: hairMat.metalness,
        normalScale: hairMat.normalScale,
        celStrength: material.uCelStrength,
        ...hairSettings(hairMat),
        ...palette(hairMat),
        ...pbrMaps(hairMat),
        ...(hairPart.textures ?? {}),
      });
      ownedHairMaterial.vertexColors = hairMat.vertexColors;
      ownedHairMaterial.side = hairMat.side;
      ownedHairMaterial.opacity = hairMat.opacity;
      committedHair.material = ownedHairMaterial;
      committedHair.castShadow = hairPart.mesh.castShadow;
      committedHair.receiveShadow = hairPart.mesh.receiveShadow;
      committedHair.renderOrder = hairPart.mesh.renderOrder;
      hairCards = committedHair;
    }

    let clothPanel: SkinnedMesh | undefined;
    let ownedClothGeometry: BufferGeometry | undefined;
    let ownedClothMaterial: AvatarMaterial | undefined;
    if (clothPart) {
      const committedCloth = clothPart.mesh.clone(false);
      committedCloth.name = clothPart.mesh.name || 'Cloak_Panel';
      committedCloth.visible = true;
      committedCloth.userData = { ...clothPart.mesh.userData, foundryClothPanel: true };
      if (clothPart.mesh.morphTargetDictionary) {
        committedCloth.morphTargetDictionary = { ...clothPart.mesh.morphTargetDictionary };
      }
      if (clothPart.mesh.morphTargetInfluences) {
        committedCloth.morphTargetInfluences = [...clothPart.mesh.morphTargetInfluences];
      }
      bindShared(committedCloth, skeleton);
      const committedClothTempIdx = tempGeometries.indexOf(committedCloth.geometry);
      if (committedClothTempIdx >= 0) {
        tempGeometries.splice(committedClothTempIdx, 1);
        ownedClothGeometry = committedCloth.geometry;
      } else if (committedCloth.geometry !== clothPart.mesh.geometry) {
        ownedClothGeometry = committedCloth.geometry;
      }
      if (clothPart.mesh.material instanceof MeshStandardMaterial || clothPart.mesh.material instanceof AvatarMaterial) {
        ownedClothMaterial = adaptPbr(clothPart.mesh.material, {
          celStrength: material.uCelStrength,
          ...(style.tints ? { tints: style.tints } : {}),
          ...(style.tintStrength !== undefined ? { tintStrength: style.tintStrength } : {}),
          ...(clothPart.textures ?? {}),
          liveRegions: false,
        });
        // Keep COLOR_0 geometry attribute intact for XPBD freedom weights without darkening albedo.
        ownedClothMaterial.vertexColors = false;
        committedCloth.material = ownedClothMaterial;
      }
      committedCloth.castShadow = clothPart.mesh.castShadow;
      committedCloth.receiveShadow = clothPart.mesh.receiveShadow;
      committedCloth.renderOrder = clothPart.mesh.renderOrder;
      clothPanel = committedCloth;
    }

    const group = new Group();
    group.name = 'Avatar';
    group.add(bodyWearables, head);
    if (hairCards) group.add(hairCards);
    if (clothPanel) group.add(clothPanel);
    const drawCalls = (2 + (hairCards ? 1 : 0) + (clothPanel ? 1 : 0)) as 2 | 3 | 4;
    const ownedHead = head.geometry !== input.head.geometry ? head.geometry : undefined;
    let disposed = false;
    return {
      group, bodyWearables, head,
      ...(hairCards ? { hairCards } : {}),
      ...(clothPanel ? { clothPanel } : {}),
      drawCalls, textures, prunedTriangles,
      ...(traitBake ? { traitBake } : {}),
      dispose() {
        if (disposed) return;
        disposed = true;
        group.removeFromParent();
        geometry.dispose();
        material.dispose();
        ownedHead?.dispose();
        ownedHeadMaterial?.dispose();
        ownedHairGeometry?.dispose();
        ownedHairMaterial?.dispose();
        ownedClothGeometry?.dispose();
        ownedClothMaterial?.dispose();
        for (const texture of Object.values(textures)) texture.dispose();
      },
    };
  } finally {
    for (const tempGeo of tempGeometries) tempGeo.dispose();
  }
}

function sourceState(mesh: SkinnedMesh) {
  const { geometry, material, skeleton, bindMode, boundingBox, boundingSphere } = mesh;
  return { geometry, material, skeleton, bindMode, boundingBox, boundingSphere,
    mask: material instanceof AvatarMaterial ? material.uHideRegionMask.value : 0,
    inverse: mesh.bindMatrixInverse.clone() };
}

function readSpringBoneExtension(data: Record<string, unknown> | undefined): Record<string, unknown> | undefined {
  const ext = (data?.gltfExtensions ?? data?.extensions) as Record<string, unknown> | undefined;
  const spring = ext?.VRMC_springBone as { springs?: unknown[] } | undefined;
  return spring?.springs?.length ? (spring as Record<string, unknown>) : undefined;
}

/**
 * Resolve VRMC_springBone metadata from explicit hairSpringSource, mesh.userData, or
 * mesh.parent.userData and remap node indices onto the live mounted bones under headBone.
 */
function buildMountedHairSpringSource(
  mesh: SkinnedMesh,
  sharedSkeleton: Skeleton,
  headBone: Bone | undefined,
  explicitSource?: VrmCoreSource | Object3D | null,
  previousParent?: Object3D | null,
): VrmCoreSource | null {
  const rawSource: VrmCoreSource | undefined = explicitSource
    ? ('scene' in explicitSource ? explicitSource : { scene: explicitSource })
    : undefined;
  const springExt =
    (rawSource?.parser?.json?.extensions?.VRMC_springBone as { springs?: unknown[] } | undefined)?.springs?.length
      ? rawSource!.parser!.json!.extensions!.VRMC_springBone
      : readSpringBoneExtension(rawSource?.userData)
        ?? readSpringBoneExtension(rawSource?.scene.userData)
        ?? readSpringBoneExtension(mesh.userData)
        ?? readSpringBoneExtension(previousParent?.userData);
  if (!springExt) return null;

  const anchor = headBone ?? sharedSkeleton.bones.find(b => b.name === 'head') ?? mesh;
  const liveByName = new Map<string, Object3D>();
  const liveByIndex = new Map<number, Object3D>();
  for (const bone of sharedSkeleton.bones) {
    if (bone.name) liveByName.set(bone.name, bone);
  }
  anchor.traverse(node => {
    if (node.name) liveByName.set(node.name, node);
    const idx = node.userData.gltfNodeIndex ?? node.userData.nodeIndex;
    if (Number.isInteger(idx)) liveByIndex.set(idx as number, node);
  });

  const nodes: Object3D[] = [];
  const registerMapped = (idx: number, srcNode?: Object3D, nodeName?: string) => {
    const byIdx = liveByIndex.get(idx);
    if (byIdx) {
      nodes[idx] = byIdx;
      return;
    }
    const name = nodeName ?? srcNode?.name;
    if (name && liveByName.has(name)) {
      nodes[idx] = liveByName.get(name)!;
      return;
    }
    if (srcNode) nodes[idx] = srcNode;
  };

  if (rawSource?.nodes) {
    rawSource.nodes.forEach((node, i) => {
      if (node) registerMapped(i, node);
    });
  }
  if (rawSource?.parser?.json?.nodes) {
    rawSource.parser.json.nodes.forEach((def, i) => {
      if (!nodes[i]) registerMapped(i, undefined, def.name);
    });
  }
  rawSource?.scene.traverse(node => {
    const idx = rawSource.parser?.associations?.get(node)?.nodes
      ?? node.userData.gltfNodeIndex
      ?? node.userData.nodeIndex;
    if (Number.isInteger(idx) && !nodes[idx as number]) {
      registerMapped(idx as number, node);
    }
  });
  for (const [idx, node] of liveByIndex) {
    if (!nodes[idx]) nodes[idx] = node;
  }

  return {
    scene: anchor,
    parser: rawSource?.parser,
    nodes: nodes.length > 0 ? nodes : undefined,
    userData: { gltfExtensions: { VRMC_springBone: springExt } },
  };
}

interface MountedPart extends AvatarPart {
  source: ReturnType<typeof sourceState>;
  convert?: (positions: Float32Array) => void;
  visible: boolean;
  appendedSpringBones?: Bone[];
  appendedTipBones?: Bone[];
  unregisterHairSprings?: () => void;
  hairSpringSource?: VrmCoreSource | Object3D | null;
  vrmSolverOverride?: VrmCoreSolver | null;
  sourceParent?: Object3D | null;
}

function detach(part: MountedPart, sharedSkeleton?: Skeleton): void {
  const { mesh, source, appendedSpringBones, appendedTipBones } = part;
  // Unregister hair springs BEFORE detaching spring bones from the skeleton so
  // VrmCoreSolver restores rest rotations cleanly and drops all segment references.
  part.unregisterHairSprings?.();
  part.unregisterHairSprings = undefined;
  mesh.removeFromParent();
  if (appendedTipBones?.length) {
    for (const tip of appendedTipBones) tip.removeFromParent();
  }
  if (appendedSpringBones?.length && sharedSkeleton) {
    detachAppendedSpringBones(sharedSkeleton, appendedSpringBones);
  }
  if (mesh.geometry !== source.geometry) mesh.geometry.dispose();
  if (mesh.material !== source.material && mesh.material instanceof AvatarMaterial) mesh.material.dispose();
  const { inverse, mask, ...props } = source;
  if (mesh.material === source.material && mesh.material instanceof AvatarMaterial) {
    mesh.material.uHideRegionMask.value = mask;
  }
  Object.assign(mesh, props);
  mesh.bindMatrixInverse.copy(inverse);
}

/**
 * Slot names "body" and "head" identify the two base meshes. Other slots are
 * modular wearables in insertion order. No skeleton, texture or bone is cloned.
 */
export class AvatarLiveRig {
  readonly sharedSkeleton: Skeleton;
  readonly root: Object3D;
  private readonly mounted = new Map<string, MountedPart>();
  private wearableMask = 0;
  private manualMask = 0;
  private combinedMask = 0;
  private committed?: BakedAvatar;
  private committedTraitRelocation = false;
  private headPoseNormals?: PoseCorrectNormalsUpdater;
  private headPoseNormalsMesh?: SkinnedMesh;
  private headAge01 = DEFAULT_PROPORTIONS.age01;
  private targetHairTuck: HairHeadgearTuckState = { hatTuck: 0, goggleTuck: 0, hideHair: false };
  private currentHatTuck = 0;
  private currentGoggleTuck = 0;
  private _baseAssetId?: string;
  private _vrmSolver?: VrmCoreSolver | null;

  constructor(
    sharedSkeleton: Skeleton,
    root: Object3D = new Group(),
    options: { baseAssetId?: string; vrmSolver?: VrmCoreSolver | null } = {},
  ) {
    this.sharedSkeleton = sharedSkeleton;
    this.root = root;
    this._baseAssetId = options.baseAssetId;
    this._vrmSolver = options.vrmSolver ?? null;
    validateSkeleton(sharedSkeleton);
    for (const bone of sharedSkeleton.bones) if (!bone.parent) root.add(bone);
  }

  get baseAssetId(): string | undefined { return this._baseAssetId; }
  setBaseAssetId(assetId: string | undefined): void { this._baseAssetId = assetId; }

  get vrmSolver(): VrmCoreSolver | null { return this._vrmSolver ?? null; }

  /** Attach or swap the VrmCoreSolver used for mounted hair spring chains (cleanly re-registering active hair). */
  setVrmSolver(solver: VrmCoreSolver | null | undefined): void {
    const next = solver ?? null;
    if (this._vrmSolver === next) return;
    this._vrmSolver = next;
    const hairPart = this.mounted.get('hair');
    if (hairPart && !hairPart.vrmSolverOverride) {
      hairPart.unregisterHairSprings?.();
      hairPart.unregisterHairSprings = undefined;
      if (next) {
        hairPart.unregisterHairSprings = this.registerMountedHairSprings(
          next,
          hairPart.mesh,
          hairPart.hairSpringSource,
          hairPart.sourceParent,
        );
      }
    }
  }

  private registerMountedHairSprings(
    solver: VrmCoreSolver | null | undefined,
    mesh: SkinnedMesh,
    explicitSource?: VrmCoreSource | Object3D | null,
    previousParent?: Object3D | null,
  ): (() => void) | undefined {
    if (!solver) return undefined;
    const headBone = this.sharedSkeleton.bones.find(b => b.name === 'head');
    const springSource = buildMountedHairSpringSource(
      mesh,
      this.sharedSkeleton,
      headBone,
      explicitSource,
      previousParent,
    );
    if (!springSource) return undefined;
    this.root.updateMatrixWorld(true);
    return solver.registerHairSprings(springSource, headBone);
  }

  get parts(): ReadonlyMap<string, AvatarPart> { return this.mounted; }
  get hideRegionMask(): number { return this.combinedMask; }
  get activeClothPanel(): SkinnedMesh | undefined {
    if (this.committed) return this.committed.clothPanel;
    for (const part of this.mounted.values()) {
      if (part.clothPanel === true || isSeparableClothPanelMesh(part.mesh)) {
        return part.mesh;
      }
    }
    return undefined;
  }
  get hairTuckState(): HairHeadgearTuckState {
    return {
      hatTuck: this.currentHatTuck,
      goggleTuck: this.currentGoggleTuck,
      hideHair: this.targetHairTuck.hideHair,
    };
  }

  private activeHeadMesh(): SkinnedMesh | undefined {
    return this.committed?.head ?? this.mounted.get('head')?.mesh;
  }

  private disposeHeadPoseNormals(): void {
    this.headPoseNormals?.dispose();
    this.headPoseNormals = undefined;
    this.headPoseNormalsMesh = undefined;
  }

  private ensureHeadPoseNormals(head = this.activeHeadMesh()): PoseCorrectNormalsUpdater | undefined {
    if (!head) {
      this.disposeHeadPoseNormals();
      return undefined;
    }
    if (this.headPoseNormals && this.headPoseNormalsMesh === head) {
      return this.headPoseNormals;
    }
    this.disposeHeadPoseNormals();
    const geometry = head.geometry;
    const position = geometry.getAttribute('position');
    const normal = geometry.getAttribute('normal');
    const morphs = geometry.morphAttributes;
    if (
      !position || !normal || normal.count !== position.count
      || !morphs.position?.length
      || morphs.normal?.length
      || 'tangent' in morphs
    ) {
      return undefined;
    }
    this.headPoseNormals = new PoseCorrectNormalsUpdater(head);
    this.headPoseNormalsMesh = head;
    return this.headPoseNormals;
  }

  /** Lazily attach and return the PoseCorrectNormalsUpdater for the active Explorer Head mesh. */
  getHeadPoseNormalsUpdater(): PoseCorrectNormalsUpdater | undefined {
    return this.ensureHeadPoseNormals();
  }

  /**
   * Update Explorer Head expression normals (<= 0.5 ms when weights change, 0 ms no-op idle)
   * and sync AvatarMaterial uWrinkleWeights when expression channels change.
   */
  updateHeadExpressionNormals(epsilon = 1e-4): boolean {
    const head = this.activeHeadMesh();
    if (!head) return false;
    const updater = this.ensureHeadPoseNormals(head);
    const updated = updater ? updater.update(head.morphTargetInfluences, epsilon) : false;
    if (updated && head.material instanceof AvatarMaterial) {
      head.material.updateWrinkleWeights(head.morphTargetInfluences, this.headAge01, head.morphTargetDictionary);
    }
    return updated;
  }

  /**
   * Write ARKit-52 expression weights onto the active Explorer Head mesh, sync AvatarMaterial
   * uWrinkleWeights (combining ARKit channels with age01), and refresh pose-correct normals.
   */
  setArkitWeights(
    weights: ArkitWeightsInput,
    options: { age01?: number; epsilon?: number; merge?: boolean; updateNormals?: boolean } = {},
  ): boolean {
    const head = this.activeHeadMesh();
    if (!head) return false;
    if (options.age01 !== undefined) this.headAge01 = clamp01(options.age01);
    const influences = head.morphTargetInfluences;
    const dict = head.morphTargetDictionary;
    if (influences && influences.length > 0) {
      if (weights && (Array.isArray(weights) || ArrayBuffer.isView(weights) || typeof (weights as ArrayLike<number>).length === 'number')) {
        const arr = weights as ArrayLike<number>;
        const limit = Math.min(arr.length, influences.length);
        for (let i = 0; i < limit; i++) {
          influences[i] = clamp01(arr[i] ?? 0);
        }
        if (!options.merge) {
          for (let i = limit; i < influences.length; i++) influences[i] = 0;
        }
      } else {
        if (!options.merge) {
          for (let i = 0; i < influences.length; i++) influences[i] = 0;
        }
        if (weights && typeof weights === 'object') {
          const rec = weights as Readonly<Partial<Record<string, number>>>;
          for (const [name, value] of Object.entries(rec)) {
            if (value === undefined) continue;
            const idx = dict?.[name] ?? (ARKIT_INDEX as Readonly<Record<string, number>>)[name];
            if (idx !== undefined && idx >= 0 && idx < influences.length) {
              influences[idx] = clamp01(value);
            }
          }
        }
      }
    }
    if (head.material instanceof AvatarMaterial) {
      head.material.updateWrinkleWeights(influences ?? weights, this.headAge01, dict);
    }
    if (options.updateNormals === false) return false;
    return this.updateHeadExpressionNormals(options.epsilon);
  }

  /** Apply skinDetails (undertone, freckles, lip/eye/blush, facialMark) and age01 onto Explorer Head. */
  applySkinDetails(details?: Partial<AvatarSkinDetails>, age01?: number): boolean {
    if (age01 !== undefined) this.headAge01 = clamp01(age01);
    const head = this.activeHeadMesh();
    if (!head || !(head.material instanceof AvatarMaterial)) return false;
    head.material.applySkinDetails(details, age01);
    head.material.updateWrinkleWeights(head.morphTargetInfluences, this.headAge01, head.morphTargetDictionary);
    return true;
  }

  private applyHairTuckWeightsToMeshes(): void {
    const hairPart = this.mounted.get('hair');
    const liveHair = hairPart?.mesh;
    if (liveHair) {
      setHairHatTuck(liveHair, this.currentHatTuck);
      setHairGoggleTuck(liveHair, this.currentGoggleTuck);
      if (this.committed) {
        hairPart.visible = !this.targetHairTuck.hideHair;
      } else {
        liveHair.visible = !this.targetHairTuck.hideHair;
      }
    }
    if (this.committed?.hairCards) {
      setHairHatTuck(this.committed.hairCards, this.currentHatTuck);
      setHairGoggleTuck(this.committed.hairCards, this.currentGoggleTuck);
      this.committed.hairCards.visible = !this.targetHairTuck.hideHair;
    }
  }

  /**
   * Drive both hatTuck (helmet_explorer + hairMode 'tuck') and goggleTuck (goggles_forehead),
   * cleanly returning to 0 when headgear is unequipped (0 permanent dent).
   */
  setHairTuck(
    input?: HairHeadgearTuckInput | null,
    options: { smooth?: boolean } = {},
  ): HairHeadgearTuckState {
    this.targetHairTuck = resolveHairHeadgearTuck(input);
    if (!options.smooth) {
      this.currentHatTuck = this.targetHairTuck.hatTuck;
      this.currentGoggleTuck = this.targetHairTuck.goggleTuck;
    }
    this.applyHairTuckWeightsToMeshes();
    return this.hairTuckState;
  }

  /** Smoothly ease current hatTuck/goggleTuck weights toward their target headgear state. */
  stepHairTuck(dt: number, responseHz = 14): boolean {
    const step = Number.isFinite(dt) && dt > 0 ? dt : 0;
    const rate = Number.isFinite(responseHz) && responseHz > 0 ? responseHz : 14;
    const alpha = step > 0 ? 1 - Math.exp(-rate * step) : 1;
    const ease = (current: number, target: number): number => {
      const next = current + (target - current) * alpha;
      return Math.abs(target - next) <= 1e-4 ? target : next;
    };
    const nextHat = ease(this.currentHatTuck, this.targetHairTuck.hatTuck);
    const nextGoggle = ease(this.currentGoggleTuck, this.targetHairTuck.goggleTuck);
    const changed = nextHat !== this.currentHatTuck || nextGoggle !== this.currentGoggleTuck;
    this.currentHatTuck = nextHat;
    this.currentGoggleTuck = nextGoggle;
    if (changed) this.applyHairTuckWeightsToMeshes();
    return changed;
  }

  /**
   * Apply live AvatarRecipe appearance settings (shaderMode/celStrength, palette, skinDetails,
   * age01 wrinkles, and headgear hatTuck/goggleTuck) onto mounted and committed meshes in place.
   */
  applyRecipe(
    recipe: Partial<Pick<AvatarRecipe, 'shaderMode' | 'celStrength' | 'palette' | 'skinDetails' | 'proportions' | 'wearables'>>,
  ): void {
    const celValue = recipe.celStrength !== undefined
      ? clamp01(recipe.celStrength)
      : recipe.shaderMode !== undefined
        ? (recipe.shaderMode === 'cel' ? 1 : 0)
        : undefined;
    if (celValue !== undefined) {
      for (const { mesh } of this.mounted.values()) {
        if (mesh.material instanceof AvatarMaterial) mesh.material.uCelStrength.value = celValue;
      }
      if (this.committed) {
        this.committed.bodyWearables.material.uCelStrength.value = celValue;
        if (this.committed.head.material instanceof AvatarMaterial) {
          this.committed.head.material.uCelStrength.value = celValue;
        }
        if (this.committed.hairCards) {
          this.committed.hairCards.material.uCelStrength.value = celValue;
        }
        if (this.committed.clothPanel?.material instanceof AvatarMaterial) {
          this.committed.clothPanel.material.uCelStrength.value = celValue;
        }
      }
    }

    if (recipe.palette) {
      const pal = recipe.palette;
      const head = this.activeHeadMesh();
      if (head?.material instanceof AvatarMaterial && head.material.tintMode === 'head-skin-iris') {
        head.material.uTintR.value.set(pal.skinHex);
        head.material.uTintG.value.set(pal.irisHex);
        head.material.uTintStrength.value = 1;
      }
      const hairMeshes = [this.mounted.get('hair')?.mesh, this.committed?.hairCards];
      for (const hairMesh of hairMeshes) {
        if (hairMesh?.material instanceof AvatarHairMaterial) {
          if (hairMesh.material.tintMaskMap) {
            hairMesh.material.uTintR.value.set(pal.hairHex);
            hairMesh.material.uTintStrength.value = 1;
          } else {
            hairMesh.material.color.set(pal.hairHex);
          }
        }
      }
      const applyGarmentPalette = (mat: unknown, isBody: boolean): void => {
        if (!(mat instanceof AvatarMaterial) || mat instanceof AvatarHairMaterial || mat.tintMode === 'head-skin-iris') {
          return;
        }
        if (isBody || mat.uUnmaskedTintStrength.value > 0) {
          mat.uUnmaskedTintColor.value.set(pal.skinHex);
        }
        if (mat.tintMaskMap) {
          mat.uTintR.value.set(pal.suitPrimaryHex);
          if (pal.suitSecondaryHex) mat.uTintG.value.set(pal.suitSecondaryHex);
          mat.uTintB.value.set(pal.suitAccentHex);
          if (pal.metalTrimHex) mat.uTintA.value.set(pal.metalTrimHex);
          if (mat.uTintStrength.value <= 0) mat.uTintStrength.value = 1;
        }
      };
      for (const [slotName, part] of this.mounted) {
        if (slotName === 'head' || slotName === 'hair') continue;
        applyGarmentPalette(part.mesh.material, slotName === 'body');
      }
      if (this.committed) {
        applyGarmentPalette(this.committed.bodyWearables.material, true);
        if (this.committed.clothPanel) {
          applyGarmentPalette(this.committed.clothPanel.material, false);
        }
      }
    }

    const rawProps = recipe.proportions;
    const age01 = rawProps?.age01 !== undefined
      ? clamp01(rawProps.age01)
      : rawProps?.age !== undefined
        ? clamp01((rawProps.age - 0.15) / 0.70)
        : undefined;
    if (recipe.skinDetails !== undefined || age01 !== undefined) {
      const details = recipe.skinDetails !== undefined ? sanitizeSkinDetails(recipe.skinDetails) : undefined;
      if (details !== undefined) {
        this.applySkinDetails(details, age01);
      } else if (age01 !== undefined) {
        this.headAge01 = age01;
        const head = this.activeHeadMesh();
        if (head?.material instanceof AvatarMaterial) {
          head.material.updateWrinkleWeights(head.morphTargetInfluences, this.headAge01, head.morphTargetDictionary);
        }
      }
    }

    if (recipe.wearables) {
      this.setHairTuck({
        headAccessory: recipe.wearables.headAccessory,
        hairMode: recipe.wearables.hairMode,
      });
    }
  }

  mount(slot: string, mesh: SkinnedMesh, options: AvatarMountOptions = {}): void {
    if (!slot) throw new Error('Expected a named avatar slot');
    for (const [name, part] of this.mounted) {
      if (name !== slot && mesh === part.mesh) throw new Error('A mesh cannot occupy two slots');
    }
    const previous = this.mounted.get(slot);
    const source = previous?.mesh === mesh ? previous.source : sourceState(mesh);
    if (options.cage && options.cage.vertexCount !== source.geometry.getAttribute('position')?.count) {
      throw new Error('Cage and garment vertex counts differ');
    }
    const region = source.geometry.getAttribute('_region_id');
    if (region) {
      if (region.normalized || region.itemSize !== 1 || region.count !== source.geometry.getAttribute('position').count) {
        throw new Error('Expected a scalar unnormalized _region_id per vertex');
      }
      for (let i = 0; i < region.count; i++) validateRegion(region.getX(i));
    }
    // Prepare independent streams before touching the incoming mesh or the old slot.
    const groom = source.material instanceof AvatarHairMaterial ? source.material : undefined;
    const isHairSlot = slot === 'hair' || Boolean(options.hair) || Boolean(groom);
    const previousSprings = new Set<Bone>(previous?.appendedSpringBones ?? []);
    const retainedBones: Bone[] = [];
    const retainedInverses: Matrix4[] = [];
    for (let i = 0; i < this.sharedSkeleton.bones.length; i++) {
      const bone = this.sharedSkeleton.bones[i]!;
      if (previousSprings.has(bone)) continue;
      retainedBones.push(bone);
      retainedInverses.push(this.sharedSkeleton.boneInverses[i]!);
    }

    const isClothPanel = options.clothPanel === true || isSeparableClothPanelMesh(mesh);
    const preparedHair = isHairSlot
      ? prepareSharedHairBind(
        source.geometry,
        source.skeleton,
        retainedBones,
        retainedInverses,
        {
          baseAssetId: options.baseAssetId ?? this._baseAssetId,
          clearance: options.hairClearance,
          headFit: options.headFit,
          appendSpringChains: options.appendSpringChains,
        },
        readMeshClearance(mesh),
      )
      : null;
    const preparedWearableSprings = !isHairSlot
      && (isClothPanel || options.appendSpringChains === true)
      && options.appendSpringChains !== false
      ? prepareWearableSpringChainBind(source.geometry, source.skeleton, retainedBones, retainedInverses)
      : null;

    const staged = new SkinnedMesh(preparedHair ? preparedHair.geometry : source.geometry, source.material);
    staged.name = mesh.name;
    staged.skeleton = source.skeleton;
    staged.bindMatrix.copy(mesh.bindMatrix);
    const convert = options.sourceToRest && fitGarmentRestPose(staged, options.sourceToRest);
    try {
      bindShared(
        staged,
        preparedHair?.remappedSkeleton ?? preparedWearableSprings?.remappedSkeleton ?? this.sharedSkeleton,
      );
    } catch (error) {
      if (preparedHair?.ownsGeometry) preparedHair.geometry.dispose();
      if (staged.geometry !== source.geometry && staged.geometry !== preparedHair?.geometry) {
        staged.geometry.dispose();
      }
      throw error;
    }
    if (preparedHair?.ownsGeometry && staged.geometry !== preparedHair.geometry) {
      preparedHair.geometry.dispose();
    }
    if (options.cage && !convert) {
      const attr = staged.geometry.getAttribute('position');
      const position = new Float32BufferAttribute(attr.count * 3, 3);
      for (let i = 0; i < attr.count; i++) position.setXYZ(i, attr.getX(i), attr.getY(i), attr.getZ(i));
      if (staged.geometry === source.geometry) staged.geometry = staged.geometry.clone();
      staged.geometry.setAttribute('position', position);
    }
    const hasProxy = ensureHairProxyNormalAttribute(staged.geometry);
    const needsMask = slot === 'body' && region &&
      (!(source.material instanceof AvatarMaterial) || !source.material.maskNode);
    const hairMaps = resolveHairSourceMaps(source.material, options.hair);
    const autoHair = slot === 'hair' && !groom && (hairMaps.detected || hasProxy);
    if (options.hair || autoHair || (groom && options.textures)) {
      const body = this.mounted.get('body')?.mesh.material;
      const pbr = source.material as Partial<MeshStandardMaterial>;
      const cel = groom?.uCelStrength ?? (body instanceof AvatarMaterial ? body.uCelStrength : undefined);
      staged.material = createAvatarHairMaterial({
        color: pbr.color, roughness: pbr.roughness, metalness: pbr.metalness, normalScale: pbr.normalScale,
        celStrength: options.hair?.mode ? undefined : cel,
        ...(groom && hairSettings(groom)),
        ...(source.material instanceof AvatarMaterial && !options.hair?.tints && palette(source.material)),
        ...(hairMaps.inferredCardAlpha ?? {}),
        map: hairMaps.map,
        normalMap: hairMaps.normalMap,
        ormMap: hairMaps.ormMap,
        tintMaskMap: hairMaps.tintMaskMap,
        ...(hairMaps.flowMap !== undefined ? { flowMap: hairMaps.flowMap } : {}),
        ...(hairMaps.depthMap !== undefined ? { depthMap: hairMaps.depthMap } : {}),
        ...(hairMaps.depthMapChannels !== undefined ? { depthMapChannels: hairMaps.depthMapChannels } : {}),
        ...options.hair, ...options.textures,
      });
      staged.material.vertexColors = pbr.vertexColors ?? false;
    } else if (!groom && (
      needsMask || options.textures || options.head
      || (isClothPanel && !(source.material instanceof AvatarMaterial))
      || (options.tintMode && (!(source.material instanceof AvatarMaterial) || source.material.tintMode !== options.tintMode))
    )) {
      staged.material = adaptPbr(source.material, {
        ...(options.tintMode ? { tintMode: options.tintMode } : {}),
        ...(options.head ?? {}),
        ...(options.textures ?? {}),
      });
    }
    if (isClothPanel) {
      const clothMats = Array.isArray(staged.material) ? staged.material : [staged.material];
      for (const clothMat of clothMats) {
        if ('vertexColors' in clothMat) clothMat.vertexColors = false;
      }
    }
    this.resumeEditing();
    if (slot === 'head') this.disposeHeadPoseNormals();
    const sourceParent = mesh.parent;
    if (previous) detach(previous, this.sharedSkeleton);
    const springAppend = preparedHair ?? preparedWearableSprings;
    if (springAppend && springAppend.appendedBones.length > 0) {
      attachAppendedSpringBones(this.sharedSkeleton, springAppend);
    }
    mesh.geometry = staged.geometry;
    mesh.material = staged.material;
    mesh.bindMode = AttachedBindMode;
    mesh.bind(this.sharedSkeleton, mesh.bindMatrix);
    if (convert || preparedHair || preparedWearableSprings) Object.assign(mesh, { boundingBox: null, boundingSphere: null });
    const mountedPart: MountedPart = {
      ...options,
      ...(isClothPanel ? { clothPanel: true } : {}),
      mesh,
      source,
      sourceToRest: undefined,
      convert,
      visible: mesh.visible,
      ...(springAppend?.appendedBones.length ? { appendedSpringBones: springAppend.appendedBones } : {}),
      ...(springAppend?.appendedTipBones.length ? { appendedTipBones: springAppend.appendedTipBones } : {}),
      ...(options.hairSpringSource !== undefined ? { hairSpringSource: options.hairSpringSource } : {}),
      ...(options.vrmSolver !== undefined ? { vrmSolverOverride: options.vrmSolver } : {}),
      sourceParent,
    };
    this.root.add(mesh);
    if (isHairSlot) {
      const solver = options.vrmSolver !== undefined ? options.vrmSolver : this._vrmSolver;
      try {
        mountedPart.unregisterHairSprings = this.registerMountedHairSprings(
          solver,
          mesh,
          options.hairSpringSource,
          sourceParent,
        );
      } catch (error) {
        detach(mountedPart, this.sharedSkeleton);
        throw error;
      }
    }
    this.mounted.set(slot, mountedPart);
    if (slot === 'hair' && (this.currentHatTuck > 0 || this.currentGoggleTuck > 0 || this.targetHairTuck.hideHair)) {
      this.applyHairTuckWeightsToMeshes();
    }
    this.refreshWearableMask();
  }

  unmount(slot: string): SkinnedMesh | undefined {
    const part = this.mounted.get(slot);
    if (!part) return;
    this.resumeEditing();
    if (slot === 'head') this.disposeHeadPoseNormals();
    this.mounted.delete(slot);
    detach(part, this.sharedSkeleton);
    this.refreshWearableMask();
    return part.mesh;
  }

  /** Release editor-owned streams and materials. The caller retains ownership of rig and source assets. */
  dispose(): void {
    this.disposeHeadPoseNormals();
    this.resumeEditing();
    for (const part of this.mounted.values()) detach(part, this.sharedSkeleton);
    this.mounted.clear();
    this.manualMask = this.wearableMask = this.combinedMask = 0;
  }

  /** Rigid prop transforms are socket-local. Never add the attachment to the skin palette. */
  mountSocket(socketName: string, prop: Object3D): void {
    if (!/^Socket_[A-Za-z0-9_]+$/.test(socketName)) throw new Error('Expected a Socket_* name');
    const socket = this.root.getObjectByName(socketName);
    if (!socket || this.sharedSkeleton.bones.some(b => b === socket)) throw new Error('Missing rigid socket ' + socketName);
    if (prop.getObjectById(socket.id)) throw new Error('Cyclic socket attachment');
    prop.traverse(node => {
      if ('isSkinnedMesh' in node || this.sharedSkeleton.bones.some(b => b === node)) {
        throw new Error('Expected a rigid attachment outside skin.joints');
      }
    });
    socket.add(prop);
  }

  setHideRegionMask(mask: number): void {
    this.resumeEditing();
    this.manualMask = mask >>> 0;
    this.applyMask();
  }

  setRegionHidden(region: number, hidden: boolean): void {
    validateRegion(region);
    const bit = 1 << region;
    this.setHideRegionMask(hidden ? this.manualMask | bit : this.manualMask & ~bit);
  }

  private refreshWearableMask(): void {
    let mask = 0;
    for (const part of this.mounted.values()) {
      const partMask = part.hideRegionMask !== undefined
        ? (part.hideRegionMask >>> 0)
        : resolveDeleteGroupRegionMask(part.deleteGroup);
      mask = (mask | partMask) >>> 0;
    }
    this.wearableMask = mask;
    this.applyMask();
  }

  private applyMask(): void {
    this.combinedMask = (this.manualMask | this.wearableMask) >>> 0;
    const material = this.mounted.get('body')?.mesh.material;
    if (material instanceof AvatarMaterial) material.uHideRegionMask.value = this.combinedMask;
  }

  /** Update already-bound positions before skinning. Body topology stays unpruned during editing. */
  reproject(bodyPositions: Float32Array): void {
    this.resumeEditing();
    for (const { mesh, cage, convert } of this.mounted.values()) {
      if (!cage) continue;
      const position = mesh.geometry.getAttribute('position');
      const points = cage.project(bodyPositions, position.array as Float32Array);
      convert?.(points);
      position.needsUpdate = true;
      mesh.geometry.boundingBox = mesh.geometry.boundingSphere = null;
      Object.assign(mesh, { boundingBox: null, boundingSphere: null });
    }
  }

  /** Swap only after a complete bake, preserving the editor if any validation fails. */
  commit(options: AvatarBakeOptions = {}): BakedAvatar {
    const body = this.mounted.get('body'), head = this.mounted.get('head');
    if (!body || !head) throw new Error('Mount body and head before committing');
    const wearables = [...this.mounted.values()].filter(part => part !== body && part !== head);
    const result = bakeAvatar({
      ...options, body, hideRegionMask: this.manualMask,
      head: head.mesh, wearables, skeleton: this.sharedSkeleton, root: options.root ?? this.root,
    });
    this.disposeHeadPoseNormals();
    if (this.committed) this.committed.dispose();
    else for (const part of this.mounted.values()) {
      part.visible = part.mesh.visible;
      part.mesh.visible = false;
    }
    this.committed = result;
    this.committedTraitRelocation = Boolean(result.traitBake && (options.relocateTraitBones ?? true));
    this.root.add(result.group);
    if (result.hairCards && (this.currentHatTuck > 0 || this.currentGoggleTuck > 0 || this.targetHairTuck.hideHair)) {
      this.applyHairTuckWeightsToMeshes();
    }
    return result;
  }

  resumeEditing(): void {
    if (!this.committed) return;
    this.disposeHeadPoseNormals();
    this.committed.dispose();
    this.committed = undefined;
    if (this.committedTraitRelocation) {
      this.committedTraitRelocation = false;
      clearSkeletonTraitRelocation(this.sharedSkeleton, this.root);
    }
    for (const { mesh, visible } of this.mounted.values()) mesh.visible = visible;
  }
}

function validateRegion(id: number): void {
  if (!Number.isInteger(id) || id < 0 || id > 31) throw new RangeError('Region ID must be in [0, 31]');
}
