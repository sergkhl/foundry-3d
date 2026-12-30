import {
  AttachedBindMode, BufferGeometry, Color, Float32BufferAttribute, Group, Matrix4, MeshStandardMaterial, Object3D, SkinnedMesh, Vector2,
  type CompressedArrayTexture, type CompressedTexture, type Skeleton, type Texture,
} from 'three/webgpu';
import { clamp01 } from './arkitNames.ts';
import {
  AvatarMaterial, createAvatarMaterial, type AvatarMaterialOptions, type AvatarSlotFactors, type AvatarTintMode,
} from './avatarMaterialTsl.ts';
import { AvatarHairMaterial, createAvatarHairMaterial, type AvatarHairMaterialOptions } from './hairMaterialTsl.ts';
import {
  traitWeightsForBasis,
  type AvatarFaceFeatures, type AvatarProportions, type ModularTraitRecipeInput,
} from './avatarRecipe.ts';
import { type CageProjector, type TriangleIndices } from './cage.ts';
import { fitGarmentRestPose, type RestPoseTransforms } from './garmentRestPose.ts';
import { packCompressedArrayTexture } from './compressedLayers.ts';
import { bindShared, mergeBody, splitHead, validateSkeleton, type DeleteGroup } from './skinGeometry.ts';
import {
  clearSkeletonTraitRelocation, commitBakeTraits, syncAvatarFaceEllipsoid,
  type AvatarTraitBasis, type TraitCommitBakeResult, type TraitDisplacementClampOptions,
  type TraitRelocationOwner, type TraitWeightsInput,
} from './traitBasis.ts';

export * from './cage.ts';
export * from './compressedLayers.ts';
export type { RestPoseTransforms } from './garmentRestPose.ts';
export type { DeleteGroup } from './skinGeometry.ts';

const roles = ['map', 'normalMap', 'ormMap', 'tintMaskMap'] as const;
export type AvatarTextureLayers<T = CompressedTexture> = Partial<Record<typeof roles[number], T>>;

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
}
export interface AvatarPart extends AvatarPartOptions { mesh: SkinnedMesh }

export interface AvatarMountOptions extends AvatarPartOptions {
  /** Opt into a hair graph on the mounted slot, using its PBR maps by default. */
  hair?: AvatarHairMaterialOptions;
  /** Override tintMode when adapting a mounted non-hair slot's AvatarMaterial. */
  tintMode?: AvatarTintMode;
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
  /** Dedicated draw 3 for alpha-tested / alpha-hash hair cards (preserving hatTuck morph target). */
  readonly hairCards?: SkinnedMesh<BufferGeometry, AvatarHairMaterial>;
  /** Exact committed avatar draw calls: 2 (opaque cel hair or no card hair) or 3 (with Hair_Cards). */
  readonly drawCalls: 2 | 3;
  textures: AvatarTextureLayers<CompressedArrayTexture>;
  prunedTriangles: number;
  /** Summary of deterministic CPU Commit Bake when `traitBasis` was supplied (always 0 trait morphs). */
  traitBake?: TraitCommitBakeResult;
  /** Releases only resources owned by the bake. Shared skeleton and input maps stay live. */
  dispose(): void;
}

export interface HairClearanceMetadata {
  readonly foreheadOffsetM?: readonly [number, number, number];
  readonly foreheadPitchRad?: number;
}

/**
 * Set the `"hatTuck"` (or `"hat_tuck"`) morph target weight across a hair mesh or avatar subtree.
 * Clamps weight to [0, 1] and returns true if at least one morph channel was updated.
 */
export function setHairHatTuck(target: Object3D | SkinnedMesh | null | undefined, weight: number): boolean {
  if (!target) return false;
  const clamped = clamp01(weight);
  let updated = false;
  target.traverse(node => {
    const mesh = node as Partial<SkinnedMesh>;
    const dict = mesh.morphTargetDictionary;
    const influences = mesh.morphTargetInfluences;
    if (!dict || !influences) return;
    const idx = dict.hatTuck ?? dict.hat_tuck;
    if (idx !== undefined && idx >= 0 && idx < influences.length) {
      influences[idx] = clamped;
      updated = true;
    }
  });
  return updated;
}

/**
 * Compute the rigid socket local offset matrix for 1-GLB forehead accessories
 * directly from active hairstyle clearance metadata (for use with `RigidSocketBatch`).
 */
export function resolveHairClearanceOffset(clearance?: HairClearanceMetadata | null): Matrix4 {
  const matrix = new Matrix4();
  if (!clearance) return matrix;
  const offset = clearance.foreheadOffsetM;
  const x = offset && Number.isFinite(offset[0]) ? offset[0] : 0;
  const y = offset && Number.isFinite(offset[1]) ? offset[1] : 0;
  const z = offset && Number.isFinite(offset[2]) ? offset[2] : 0;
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

function adaptPbr(material: SkinnedMesh['material'], options: AvatarMaterialOptions) {
  const pbr = material as Partial<MeshStandardMaterial>;
  const live = material instanceof AvatarMaterial ? material : null;
  const result = createAvatarMaterial({
    color: pbr.color, roughness: pbr.roughness, metalness: pbr.metalness, normalScale: pbr.normalScale,
    ...pbrMaps(material),
    ...(live && {
      celStrength: live.uCelStrength, faceCenter: live.uFaceCenter.value,
      faceRadii: live.uFaceRadii.value, faceNormalBlend: live.uFaceNormalBlend.value, ...palette(live),
    }),
    ...options,
  });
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
    if (hairIndex === 0 && hairMat && hairMat.alphaMode !== 'opaque') {
      throw new Error('Body cannot use alpha hair cards');
    }
    const hasCardHair = Boolean(hairIndex > 0 && hairPart && hairMat && hairMat.alphaMode !== 'opaque');
    const opaqueParts = hasCardHair ? parts.filter((_, idx) => idx !== hairIndex) : parts;
    const opaqueHairLayer = hasCardHair ? -1 : hairIndex;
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
    let previewMask = input.hideRegionMask ?? 0;
    for (const part of parts) {
      if (part.deleteGroup) groups.push(part.deleteGroup);
      else previewMask |= part.hideRegionMask ?? 0;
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
    if (input.tier === 'mobile' && geometry.index!.count > 15000 * 3) {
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
    const unmasked = tinted.find(m => m.uUnmaskedTintStrength.value > 0);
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
      if (hairPart.mesh.morphTargetDictionary) {
        committedHair.morphTargetDictionary = { ...hairPart.mesh.morphTargetDictionary };
      }
      if (hairPart.mesh.morphTargetInfluences) {
        committedHair.morphTargetInfluences = [...hairPart.mesh.morphTargetInfluences];
      }
      bindShared(committedHair, skeleton);
      if (hairPart.tempGeometry && committedHair.geometry === hairPart.tempGeometry) {
        const idx = tempGeometries.indexOf(hairPart.tempGeometry);
        if (idx >= 0) tempGeometries.splice(idx, 1);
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

    const group = new Group();
    group.name = 'Avatar';
    if (hairCards) {
      group.add(bodyWearables, head, hairCards);
    } else {
      group.add(bodyWearables, head);
    }
    const drawCalls: 2 | 3 = hairCards ? 3 : 2;
    const ownedHead = head.geometry !== input.head.geometry ? head.geometry : undefined;
    let disposed = false;
    return {
      group, bodyWearables, head, ...(hairCards ? { hairCards } : {}), drawCalls, textures, prunedTriangles,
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

interface MountedPart extends AvatarPart {
  source: ReturnType<typeof sourceState>;
  convert?: (positions: Float32Array) => void;
  visible: boolean;
}

function detach({ mesh, source }: MountedPart): void {
  mesh.removeFromParent();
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

  constructor(sharedSkeleton: Skeleton, root: Object3D = new Group()) {
    this.sharedSkeleton = sharedSkeleton;
    this.root = root;
    validateSkeleton(sharedSkeleton);
    for (const bone of sharedSkeleton.bones) if (!bone.parent) root.add(bone);
  }

  get parts(): ReadonlyMap<string, AvatarPart> { return this.mounted; }
  get hideRegionMask(): number { return this.combinedMask; }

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
    const staged = new SkinnedMesh(source.geometry, source.material);
    staged.name = mesh.name;
    staged.skeleton = source.skeleton;
    staged.bindMatrix.copy(mesh.bindMatrix);
    const convert = options.sourceToRest && fitGarmentRestPose(staged, options.sourceToRest);
    bindShared(staged, this.sharedSkeleton);
    if (options.cage && !convert) {
      const attr = staged.geometry.getAttribute('position');
      const position = new Float32BufferAttribute(attr.count * 3, 3);
      for (let i = 0; i < attr.count; i++) position.setXYZ(i, attr.getX(i), attr.getY(i), attr.getZ(i));
      if (staged.geometry === source.geometry) staged.geometry = staged.geometry.clone();
      staged.geometry.setAttribute('position', position);
    }
    const needsMask = slot === 'body' && region &&
      (!(source.material instanceof AvatarMaterial) || !source.material.maskNode);
    const groom = source.material instanceof AvatarHairMaterial ? source.material : undefined;
    if (options.hair || (groom && options.textures)) {
      const body = this.mounted.get('body')?.mesh.material;
      const pbr = source.material as Partial<MeshStandardMaterial>;
      const cel = groom?.uCelStrength ?? (body instanceof AvatarMaterial ? body.uCelStrength : undefined);
      staged.material = createAvatarHairMaterial({
        color: pbr.color, roughness: pbr.roughness, metalness: pbr.metalness, normalScale: pbr.normalScale,
        celStrength: options.hair?.mode ? undefined : cel,
        ...(groom && hairSettings(groom)),
        ...(source.material instanceof AvatarMaterial && !options.hair?.tints && palette(source.material)),
        ...pbrMaps(source.material), ...options.hair, ...options.textures,
      });
      staged.material.vertexColors = pbr.vertexColors ?? false;
    } else if (!groom && (needsMask || options.textures || (options.tintMode && (!(source.material instanceof AvatarMaterial) || source.material.tintMode !== options.tintMode)))) {
      staged.material = adaptPbr(source.material, {
        ...(options.tintMode ? { tintMode: options.tintMode } : {}),
        ...(options.textures ?? {}),
      });
    }
    this.resumeEditing();
    if (previous) detach(previous);
    mesh.geometry = staged.geometry;
    mesh.material = staged.material;
    mesh.bindMode = AttachedBindMode;
    mesh.bind(this.sharedSkeleton, mesh.bindMatrix);
    if (convert) Object.assign(mesh, { boundingBox: null, boundingSphere: null });
    this.mounted.set(slot, { ...options, mesh, source, sourceToRest: undefined, convert, visible: mesh.visible });
    this.root.add(mesh);
    this.refreshWearableMask();
  }

  unmount(slot: string): SkinnedMesh | undefined {
    const part = this.mounted.get(slot);
    if (!part) return;
    this.resumeEditing();
    this.mounted.delete(slot);
    detach(part);
    this.refreshWearableMask();
    return part.mesh;
  }

  /** Release editor-owned streams and materials. The caller retains ownership of rig and source assets. */
  dispose(): void {
    this.resumeEditing();
    for (const part of this.mounted.values()) detach(part);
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
    this.wearableMask = 0;
    for (const part of this.mounted.values()) this.wearableMask |= part.hideRegionMask ?? 0;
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
    if (this.committed) this.committed.dispose();
    else for (const part of this.mounted.values()) {
      part.visible = part.mesh.visible;
      part.mesh.visible = false;
    }
    this.committed = result;
    this.committedTraitRelocation = Boolean(result.traitBake && (options.relocateTraitBones ?? true));
    this.root.add(result.group);
    return result;
  }

  resumeEditing(): void {
    if (!this.committed) return;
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
