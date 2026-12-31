import {
  Box3, BufferAttribute, Color, DoubleSide, NoColorSpace, RepeatWrapping, Texture, Vector2, Vector3,
  type AnimationClip, type BufferGeometry, type Material, type MeshPhysicalNodeMaterial,
  type MeshStandardMaterial, type Node, type Object3D, type SkinnedMesh,
} from 'three/webgpu';
import { attribute, float, mix, positionGeometry, smoothstep, uv, vec2, vertexStage } from 'three/tsl';
import { DEFAULT_HAIR_ALPHA_CUTOFF, resolveHairAlphaMode } from '@foundry-3d/webgpu-kit';
import { ARKIT_COUNT, ARKIT_NAMES, clamp01 } from '../arkitNames.ts';
import { AvatarMaterial } from '../avatarMaterialTsl.ts';
import {
  AvatarHairMaterial, type AvatarHairAlphaMode, type AvatarHairAlphaResolution,
} from '../hairMaterialTsl.ts';
import {
  DEFAULT_PORTRAIT_EYE_PALETTE, RealisticEyeMaterial, createRealisticCaruncleMaterial, createRealisticConjunctivaMaterial,
  createRealisticCorneaMaterial, createRealisticTearLineMaterial,
  type PortraitEyePalette, type RealisticCaruncleMaterial, type RealisticConjunctivaMaterial,
  type RealisticCorneaMaterial, type RealisticLidState, type RealisticTearLineMaterial,
} from '../realisticEyeMaterialTsl.ts';
import { RealisticSkinMaterial, type RimDepthTransmissionConfig } from '../realisticSkinMaterialTsl.ts';
import {
  parsePortraitSpeechCalibration, resolveSpeechCalibration,
  type PortraitSpeechCalibrationConfig, type ResolvedSpeechCalibration,
} from '../speechCalibration.ts';
import type { TutorFacePoseOutput, TutorFaceRigTargets } from '../tutorFaceDriver.ts';
import { VrmCoreSolver, type VrmCoreSource } from '../vrmCoreSolver.ts';
import { applyMorphAwareVelocityFix, type MorphVelocityTracker } from './morphVelocityFix.ts';
import {
  computeArkitWrinkleWeights, createDefaultArkitWrinkleTexture, createPoseCorrectNormalsUpdater,
  type ArkitWrinkleWeights, type PoseCorrectNormalsUpdater,
} from './poseCorrectNormals.ts';
import {
  DEFAULT_MICRO_STRAND_COLORS, MicroStrandRibbons, parseMicroStrandBuffers,
  type MicroStrandColorPalette, type MicroStrandData, type MicroStrandTier,
} from './microStrandRibbons.ts';
import {
  RealisticOralMaterial, computeLipAperture, createRealisticOralMaterial, type RealisticOralPart,
} from './oralMaterialsTsl.ts';
import type { PortraitStyle } from './portraitStudioRig.ts';

export * from './morphVelocityFix.ts';
export * from './poseCorrectNormals.ts';
export {
  DEFAULT_PORTRAIT_EYE_PALETTE,
  type PortraitEyePalette,
} from '../realisticEyeMaterialTsl.ts';
export {
  parsePortraitSpeechCalibration,
  resolveSpeechCalibration,
  type PortraitSpeechCalibrationConfig,
  type ResolvedSpeechCalibration,
} from '../speechCalibration.ts';

export type PortraitDisposable = { dispose(): void };
export type PortraitReflectionTarget = { readonly texture: Texture; dispose(): void };
export type PortraitSkinnedMesh = SkinnedMesh<BufferGeometry, Material>;

const DEFAULT_ORAL_LINING_UV_RECT: readonly [number, number, number, number] = [0.866, 0.0, 1.0, 0.063];
const DEFAULT_UPPER_LASH_CARD_HEX = '#1b120e';
const DEFAULT_LOWER_LASH_CARD_HEX = '#32241d';
const HEX_COLOR_RE = /^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$/;

/** Optional per-subject hair card / scalp optical calibration overrides. */
export interface PortraitHairCalibration {
  readonly hairCenter?: readonly [number, number, number];
  readonly hairRadii?: readonly [number, number, number];
  readonly normalTransfer?: number;
  readonly anisotropy?: number;
  readonly specSharpness?: number;
  readonly secondaryStrength?: number;
  readonly rootAO?: number;
  readonly rimTransmission?: number;
  readonly fiberDetail?: number;
}

/** Declarative per-subject portrait appearance configuration read from manifest or GLB extras. */
export interface PortraitAppearanceConfig {
  /** GPU micro-strand fiber colors (upper/lower lash, brow, hairline, flyaways, transmitted tint). */
  microStrandColors?: Partial<MicroStrandColorPalette>;
  /** Optional dye hex applied to `AvatarHairMaterial` meshes via live `material.color` uniform. */
  hairTintHex?: string;
  /** Optional hair optical calibration overrides (anisotropy, spec sharpness, rim transmission, etc.). */
  hairCalibration?: Partial<PortraitHairCalibration>;
  /** Ocular appearance overrides (iris/sclera tint, limbal darken, cornea/tear finish, caruncle/conjunctiva). */
  eyePalette?: Partial<PortraitEyePalette>;
  /** Optional per-subject speech calibration overrides (profile, gains, aperture budget, thresholds). */
  speechCalibration?: PortraitSpeechCalibrationConfig;
  /** Optional skin lip satin wetness strength [0, 1] (default 0.14). */
  lipWetStrength?: number;
  /** Optional skin lip satin roughness [0, 1] (default 0.36). */
  lipWetRoughness?: number;
}

/** Sources accepted by `extractPortraitAppearance`. */
export interface PortraitAppearanceSource {
  readonly manifest?: unknown;
  readonly gltfJson?: unknown;
  readonly root?: Object3D;
}

/** Default studio portrait appearance preserving 100% parity for shipping busts when extras are omitted. */
export const DEFAULT_PORTRAIT_APPEARANCE: Readonly<{
  microStrandColors: Readonly<Required<MicroStrandColorPalette>>;
  eyePalette: Readonly<{
    irisTintHex: string;
    scleraTintHex: string;
    limbalDarken: number;
    irisSssStrength: number;
    irisCausticTint: readonly [number, number, number];
    pupilScale: number;
    irisRoughness: number;
    upperLidShadow: number;
    lowerLidShadow: number;
    corneaRoughness: number;
    corneaSpecularIntensity: number;
    corneaIor: number;
    tearLineRoughness: number;
    tearLineSpecularIntensity: number;
    tearLineMeniscusStrength: number;
    conjunctivaRecessHex: string;
  }>;
  lipWetStrength: number;
  lipWetRoughness: number;
}> = Object.freeze({
  microStrandColors: DEFAULT_MICRO_STRAND_COLORS,
  eyePalette: Object.freeze({
    irisTintHex: DEFAULT_PORTRAIT_EYE_PALETTE.irisTintHex,
    scleraTintHex: DEFAULT_PORTRAIT_EYE_PALETTE.scleraTintHex,
    limbalDarken: DEFAULT_PORTRAIT_EYE_PALETTE.limbalDarken,
    irisSssStrength: DEFAULT_PORTRAIT_EYE_PALETTE.irisSssStrength,
    irisCausticTint: DEFAULT_PORTRAIT_EYE_PALETTE.irisCausticTint,
    pupilScale: DEFAULT_PORTRAIT_EYE_PALETTE.pupilScale,
    irisRoughness: DEFAULT_PORTRAIT_EYE_PALETTE.irisRoughness,
    upperLidShadow: DEFAULT_PORTRAIT_EYE_PALETTE.upperLidShadow,
    lowerLidShadow: DEFAULT_PORTRAIT_EYE_PALETTE.lowerLidShadow,
    corneaRoughness: DEFAULT_PORTRAIT_EYE_PALETTE.corneaRoughness,
    corneaSpecularIntensity: DEFAULT_PORTRAIT_EYE_PALETTE.corneaSpecularIntensity,
    corneaIor: DEFAULT_PORTRAIT_EYE_PALETTE.corneaIor,
    tearLineRoughness: DEFAULT_PORTRAIT_EYE_PALETTE.tearLineRoughness,
    tearLineSpecularIntensity: DEFAULT_PORTRAIT_EYE_PALETTE.tearLineSpecularIntensity,
    tearLineMeniscusStrength: DEFAULT_PORTRAIT_EYE_PALETTE.tearLineMeniscusStrength,
    conjunctivaRecessHex: DEFAULT_PORTRAIT_EYE_PALETTE.conjunctivaRecessHex,
  }),
  lipWetStrength: 0.14,
  lipWetRoughness: 0.36,
});

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function parseHexColor(value: unknown): string | undefined {
  if (typeof value !== 'string') return undefined;
  const trimmed = value.trim();
  return HEX_COLOR_RE.test(trimmed) ? trimmed : undefined;
}

function parseFinite(value: unknown, min = -Infinity, max = Infinity): number | undefined {
  if (typeof value !== 'number' || !Number.isFinite(value)) return undefined;
  return Math.max(min, Math.min(max, value));
}

function parseVec3Tuple(value: unknown, nonNegative = false): readonly [number, number, number] | undefined {
  if (!Array.isArray(value) || value.length !== 3) return undefined;
  const [x, y, z] = value;
  if (typeof x !== 'number' || typeof y !== 'number' || typeof z !== 'number') return undefined;
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return undefined;
  if (nonNegative && (x < 0 || y < 0 || z < 0)) return undefined;
  return [x, y, z] as const;
}

function parseMicroStrandColors(raw: unknown): Partial<MicroStrandColorPalette> | undefined {
  if (!isRecord(raw)) return undefined;
  const out: Partial<MicroStrandColorPalette> = {};
  const upperLashHex = parseHexColor(raw.upperLashHex);
  const lowerLashHex = parseHexColor(raw.lowerLashHex);
  const browHex = parseHexColor(raw.browHex);
  const hairlineHex = parseHexColor(raw.hairlineHex);
  const flyawayHex = parseHexColor(raw.flyawayHex);
  const transmittedTint = parseVec3Tuple(raw.transmittedTint, true);
  if (upperLashHex) out.upperLashHex = upperLashHex;
  if (lowerLashHex) out.lowerLashHex = lowerLashHex;
  if (browHex) out.browHex = browHex;
  if (hairlineHex) out.hairlineHex = hairlineHex;
  if (flyawayHex) out.flyawayHex = flyawayHex;
  if (transmittedTint) out.transmittedTint = transmittedTint;
  return Object.keys(out).length ? out : undefined;
}

function parseHairCalibration(raw: unknown): Partial<PortraitHairCalibration> | undefined {
  if (!isRecord(raw)) return undefined;
  const out: {
    hairCenter?: readonly [number, number, number];
    hairRadii?: readonly [number, number, number];
    normalTransfer?: number;
    anisotropy?: number;
    specSharpness?: number;
    secondaryStrength?: number;
    rootAO?: number;
    rimTransmission?: number;
    fiberDetail?: number;
  } = {};
  const hairCenter = parseVec3Tuple(raw.hairCenter);
  const hairRadii = parseVec3Tuple(raw.hairRadii, true);
  if (hairCenter) out.hairCenter = hairCenter;
  if (hairRadii) out.hairRadii = hairRadii;
  const normalTransfer = parseFinite(raw.normalTransfer, 0, 1);
  const anisotropy = parseFinite(raw.anisotropy, 0, 2);
  const specSharpness = parseFinite(raw.specSharpness, 4, 512);
  const secondaryStrength = parseFinite(raw.secondaryStrength, 0, 2);
  const rootAO = parseFinite(raw.rootAO, 0, 1);
  const rimTransmission = parseFinite(raw.rimTransmission, 0, 2);
  const fiberDetail = parseFinite(raw.fiberDetail, 0, 1);
  if (normalTransfer !== undefined) out.normalTransfer = normalTransfer;
  if (anisotropy !== undefined) out.anisotropy = anisotropy;
  if (specSharpness !== undefined) out.specSharpness = specSharpness;
  if (secondaryStrength !== undefined) out.secondaryStrength = secondaryStrength;
  if (rootAO !== undefined) out.rootAO = rootAO;
  if (rimTransmission !== undefined) out.rimTransmission = rimTransmission;
  if (fiberDetail !== undefined) out.fiberDetail = fiberDetail;
  return Object.keys(out).length ? out : undefined;
}

function parseEyePalette(raw: unknown): Partial<PortraitEyePalette> | undefined {
  if (!isRecord(raw)) return undefined;
  const out: Partial<PortraitEyePalette> = {};
  const irisTintHex = parseHexColor(raw.irisTintHex);
  const scleraTintHex = parseHexColor(raw.scleraTintHex);
  const caruncleHex = parseHexColor(raw.caruncleHex);
  const conjunctivaIvoryHex = parseHexColor(raw.conjunctivaIvoryHex);
  const conjunctivaRecessHex = parseHexColor(raw.conjunctivaRecessHex);
  const irisCausticTint = parseVec3Tuple(raw.irisCausticTint, true);
  if (irisTintHex) out.irisTintHex = irisTintHex;
  if (scleraTintHex) out.scleraTintHex = scleraTintHex;
  if (caruncleHex) out.caruncleHex = caruncleHex;
  if (conjunctivaIvoryHex) out.conjunctivaIvoryHex = conjunctivaIvoryHex;
  if (conjunctivaRecessHex) out.conjunctivaRecessHex = conjunctivaRecessHex;
  if (irisCausticTint) out.irisCausticTint = irisCausticTint;

  const limbalDarken = parseFinite(raw.limbalDarken, 0, 1);
  const irisSssStrength = parseFinite(raw.irisSssStrength, 0, 1);
  const pupilScale = parseFinite(raw.pupilScale, 0.65, 1.45);
  const scleraRoughness = parseFinite(raw.scleraRoughness, 0.04, 1);
  const irisRoughness = parseFinite(raw.irisRoughness, 0.04, 1);
  const upperLidShadow = parseFinite(raw.upperLidShadow, 0, 1);
  const lowerLidShadow = parseFinite(raw.lowerLidShadow, 0, 1);
  const corneaRoughness = parseFinite(raw.corneaRoughness, 0, 1);
  const corneaSpecularIntensity = parseFinite(raw.corneaSpecularIntensity, 0, 4);
  const corneaIor = parseFinite(raw.corneaIor, 1.0, 2.5);
  const tearLineRoughness = parseFinite(raw.tearLineRoughness, 0, 1);
  const tearLineSpecularIntensity = parseFinite(raw.tearLineSpecularIntensity, 0, 4);
  const tearLineMeniscusStrength = parseFinite(raw.tearLineMeniscusStrength, 0, 1);

  if (limbalDarken !== undefined) out.limbalDarken = limbalDarken;
  if (irisSssStrength !== undefined) out.irisSssStrength = irisSssStrength;
  if (pupilScale !== undefined) out.pupilScale = pupilScale;
  if (scleraRoughness !== undefined) out.scleraRoughness = scleraRoughness;
  if (irisRoughness !== undefined) out.irisRoughness = irisRoughness;
  if (upperLidShadow !== undefined) out.upperLidShadow = upperLidShadow;
  if (lowerLidShadow !== undefined) out.lowerLidShadow = lowerLidShadow;
  if (corneaRoughness !== undefined) out.corneaRoughness = corneaRoughness;
  if (corneaSpecularIntensity !== undefined) out.corneaSpecularIntensity = corneaSpecularIntensity;
  if (corneaIor !== undefined) out.corneaIor = corneaIor;
  if (tearLineRoughness !== undefined) out.tearLineRoughness = tearLineRoughness;
  if (tearLineSpecularIntensity !== undefined) out.tearLineSpecularIntensity = tearLineSpecularIntensity;
  if (tearLineMeniscusStrength !== undefined) out.tearLineMeniscusStrength = tearLineMeniscusStrength;

  return Object.keys(out).length ? out : undefined;
}

function mergeSpeechCalibration(
  base?: PortraitSpeechCalibrationConfig,
  next?: PortraitSpeechCalibrationConfig,
): PortraitSpeechCalibrationConfig | undefined {
  if (!base) return next;
  if (!next) return base;
  return {
    ...(base.profile !== undefined ? { profile: base.profile } : {}),
    ...(next.profile !== undefined ? { profile: next.profile } : {}),
    ...(base.archetype !== undefined ? { archetype: base.archetype } : {}),
    ...(next.archetype !== undefined ? { archetype: next.archetype } : {}),
    ...(next.gains === null
      ? { gains: null }
      : next.gains !== undefined
        ? { gains: { ...(base.gains ?? {}), ...next.gains } }
        : base.gains !== undefined
          ? { gains: base.gains }
          : {}),
    ...(base.aperture || next.aperture ? { aperture: { ...base.aperture, ...next.aperture } } : {}),
    ...(base.thresholds || next.thresholds ? { thresholds: { ...base.thresholds, ...next.thresholds } } : {}),
  };
}

function mergeAppearanceConfigs(
  base: PortraitAppearanceConfig,
  next?: Partial<PortraitAppearanceConfig> | null,
): PortraitAppearanceConfig {
  if (!next) return { ...base };
  const merged: PortraitAppearanceConfig = { ...base };
  if (next.microStrandColors) {
    merged.microStrandColors = { ...base.microStrandColors, ...next.microStrandColors };
  }
  if (next.hairTintHex !== undefined) merged.hairTintHex = next.hairTintHex;
  if (next.hairCalibration) {
    merged.hairCalibration = { ...base.hairCalibration, ...next.hairCalibration };
  }
  if (next.eyePalette) {
    merged.eyePalette = { ...base.eyePalette, ...next.eyePalette };
  }
  if (next.speechCalibration !== undefined) {
    merged.speechCalibration = mergeSpeechCalibration(base.speechCalibration, next.speechCalibration);
  }
  if (next.lipWetStrength !== undefined) merged.lipWetStrength = next.lipWetStrength;
  if (next.lipWetRoughness !== undefined) merged.lipWetRoughness = next.lipWetRoughness;
  return merged;
}

function parseAppearanceBlock(raw: unknown): PortraitAppearanceConfig {
  if (!isRecord(raw)) return {};
  const out: PortraitAppearanceConfig = {};
  const microStrandColors = parseMicroStrandColors(raw.microStrandColors);
  const hairTintHex = parseHexColor(raw.hairTintHex);
  const hairCalibration = parseHairCalibration(raw.hairCalibration);
  const eyePalette = parseEyePalette(raw.eyePalette);
  const speechCalibration = parsePortraitSpeechCalibration(raw.speechCalibration);
  const lipWetStrength = parseFinite(raw.lipWetStrength, 0, 1);
  const lipWetRoughness = parseFinite(raw.lipWetRoughness, 0, 1);
  if (microStrandColors) out.microStrandColors = microStrandColors;
  if (hairTintHex) out.hairTintHex = hairTintHex;
  if (hairCalibration) out.hairCalibration = hairCalibration;
  if (eyePalette) out.eyePalette = eyePalette;
  if (speechCalibration) out.speechCalibration = speechCalibration;
  if (lipWetStrength !== undefined) out.lipWetStrength = lipWetStrength;
  if (lipWetRoughness !== undefined) out.lipWetRoughness = lipWetRoughness;
  return out;
}

function parseHintsAppearance(hints: unknown): PortraitAppearanceConfig {
  if (!isRecord(hints)) return {};
  let acc: PortraitAppearanceConfig = {};
  if (isRecord(hints.microStrands)) {
    const colors = parseMicroStrandColors(hints.microStrands.colors);
    if (colors) acc = mergeAppearanceConfigs(acc, { microStrandColors: colors });
  }
  if (isRecord(hints.eyes)) {
    const palette = parseEyePalette(hints.eyes.palette);
    if (palette) acc = mergeAppearanceConfigs(acc, { eyePalette: palette });
  }
  if (isRecord(hints.hair)) {
    const tintHex = parseHexColor(hints.hair.tintHex);
    const calibration = parseHairCalibration(hints.hair.calibration);
    if (tintHex || calibration) {
      acc = mergeAppearanceConfigs(acc, {
        ...(tintHex ? { hairTintHex: tintHex } : {}),
        ...(calibration ? { hairCalibration: calibration } : {}),
      });
    }
  }
  acc = mergeAppearanceConfigs(acc, parseAppearanceBlock(hints));
  acc = mergeAppearanceConfigs(acc, parseAppearanceBlock(hints.appearance));
  acc = mergeAppearanceConfigs(acc, parseAppearanceBlock(hints.portraitAppearance));
  return acc;
}

function parseContainerAppearance(container: unknown): PortraitAppearanceConfig {
  if (!isRecord(container)) return {};
  let acc: PortraitAppearanceConfig = {};
  if (container.foundryTutorBust) acc = mergeAppearanceConfigs(acc, parseHintsAppearance(container.foundryTutorBust));
  acc = mergeAppearanceConfigs(acc, parseAppearanceBlock(container));
  acc = mergeAppearanceConfigs(acc, parseAppearanceBlock(container.appearance));
  acc = mergeAppearanceConfigs(acc, parseAppearanceBlock(container.portraitAppearance));
  return acc;
}

function hasAnyAppearance(config: PortraitAppearanceConfig): boolean {
  return Object.keys(config).length > 0;
}

function extractRawPortraitAppearance(source: PortraitAppearanceSource = {}): PortraitAppearanceConfig {
  let acc: PortraitAppearanceConfig = {};
  if (source.root?.userData) {
    acc = mergeAppearanceConfigs(acc, parseContainerAppearance(source.root.userData));
  }
  if (isRecord(source.gltfJson)) {
    if (isRecord(source.gltfJson.asset) && source.gltfJson.asset.extras) {
      acc = mergeAppearanceConfigs(acc, parseContainerAppearance(source.gltfJson.asset.extras));
    }
    if (source.gltfJson.extras) {
      acc = mergeAppearanceConfigs(acc, parseContainerAppearance(source.gltfJson.extras));
    }
    if (Array.isArray(source.gltfJson.scenes) && isRecord(source.gltfJson.scenes[0]) && source.gltfJson.scenes[0].extras) {
      acc = mergeAppearanceConfigs(acc, parseContainerAppearance(source.gltfJson.scenes[0].extras));
    }
  }
  if (source.manifest !== undefined) {
    acc = mergeAppearanceConfigs(acc, parseContainerAppearance(source.manifest));
  }
  return acc;
}

function resolvePortraitAppearance(raw: PortraitAppearanceConfig): PortraitAppearanceConfig {
  return {
    microStrandColors: {
      ...DEFAULT_PORTRAIT_APPEARANCE.microStrandColors,
      ...raw.microStrandColors,
    },
    ...(raw.hairTintHex !== undefined ? { hairTintHex: raw.hairTintHex } : {}),
    ...(raw.hairCalibration ? { hairCalibration: { ...raw.hairCalibration } } : {}),
    eyePalette: {
      ...DEFAULT_PORTRAIT_APPEARANCE.eyePalette,
      ...raw.eyePalette,
    },
    ...(raw.speechCalibration !== undefined ? { speechCalibration: raw.speechCalibration } : {}),
    lipWetStrength: raw.lipWetStrength ?? DEFAULT_PORTRAIT_APPEARANCE.lipWetStrength,
    lipWetRoughness: raw.lipWetRoughness ?? DEFAULT_PORTRAIT_APPEARANCE.lipWetRoughness,
  };
}

/**
 * Extract declarative `appearance` / `portraitAppearance` fields from portrait manifest,
 * GLB JSON extras (`scenes[0].extras`, `asset.extras`, `foundryTutorBust`), or scene root `userData`,
 * falling back to exact shipping defaults when absent.
 */
export function extractPortraitAppearance(source: PortraitAppearanceSource = {}): PortraitAppearanceConfig {
  return resolvePortraitAppearance(extractRawPortraitAppearance(source));
}

export interface ZeroDeltaMorphReclaimResult {
  readonly reclaimed: boolean;
  readonly vertexCount: number;
  readonly morphCount: number;
  readonly reclaimedBytes: number;
}

/** Run before the first render, while r187 has yet to pack its morph texture. */
export function decoupleZeroDeltaMorphs(mesh: PortraitSkinnedMesh, epsilon = 1e-6): ZeroDeltaMorphReclaimResult {
  const geometry = mesh.geometry;
  const vertexCount = geometry.getAttribute('position')?.count ?? 0;
  const morphCount = geometry.morphAttributes.position?.length ?? 0;
  const keep = { reclaimed: false, vertexCount, morphCount, reclaimedBytes: 0 };
  if (!vertexCount || !morphCount || !Number.isFinite(epsilon) || epsilon < 0) return keep;

  // Keep the whole dictionary if any attribute deforms. Include custom
  // tangent targets and color morphs as well as the standard glTF channels.
  for (const [name, targets] of Object.entries(geometry.morphAttributes)) {
    if (!targets?.length) continue;
    const base = geometry.getAttribute(name);
    if (targets.length !== morphCount || (!geometry.morphTargetsRelative && !base)) return keep;
    for (const target of targets) {
      if (target.count !== vertexCount) return keep;
      for (let i = 0; i < vertexCount; i++) {
        for (let c = 0; c < target.itemSize; c++) {
          const delta = target.getComponent(i, c) - (geometry.morphTargetsRelative ? 0 : base.getComponent(i, c));
          if (!(Math.abs(delta) <= epsilon)) return keep;
        }
      }
    }
  }
  geometry.morphAttributes = {};
  mesh.morphTargetInfluences = undefined;
  mesh.morphTargetDictionary = undefined;
  // One RGBA32F texel per position per morph on the portrait primitives.
  return { reclaimed: true, vertexCount, morphCount, reclaimedBytes: vertexCount * morphCount * 16 };
}

/**
 * Pre-widen standalone unnormalized 8/16-bit integer vertex attributes (such as glTF
 * JOINTS_0 Uint8Array/Uint16Array skinIndex) to 32-bit before the first WebGPU upload.
 * Three.js WebGPUAttributeUtils widens them in place during createAttribute(), after
 * RenderObject has already hashed the pre-widened TypedArray name into initialCacheKey;
 * doing it once at bind time prevents a spurious RenderObject dispose and pipeline
 * recompile on the first material.version change with zero extra GPU or JS memory.
 */
function preWidenWebGpuIntAttributes(geometry: BufferGeometry): void {
  for (const attr of Object.values(geometry.attributes)) {
    if (!(attr instanceof BufferAttribute) || attr.normalized) continue;
    const array = attr.array;
    if (array instanceof Uint8Array || array instanceof Uint16Array) {
      attr.array = new Uint32Array(array);
    } else if (array instanceof Int8Array || array instanceof Int16Array) {
      attr.array = new Int32Array(array);
    }
  }
}

export interface DynamicFaceOptions {
  /** Driver angles avoid any bind-pose rotation on the eyeball joints. */
  pose?: Pick<TutorFacePoseOutput, 'leftEyePitchRad' | 'rightEyePitchRad' | 'pupilScale'>
    & Partial<Pick<TutorFacePoseOutput, 'leftEyeYawRad' | 'rightEyeYawRad'>>;
  /** Skip pose-normal uploads for changes up to this amount (default 1e-4). */
  epsilon?: number;
}

export interface PortraitBindingHints {
  id: string;
  skin: {
    material: string;
    wrinkleTextureIndex?: number;
    microPoreTextureIndex?: number;
    oralLiningUvRect?: [number, number, number, number];
  };
  microStrands?: {
    attachmentsBufferView: number;
    pointsBufferView: number;
    standardCount: number;
    ultraCount: number;
    pointCountPerStrand: number;
    colors?: Partial<MicroStrandColorPalette>;
  };
  eyes: {
    interior: string[];
    cornea: string[];
    tearLine: string;
    caruncle?: string;
    lining?: string;
    irisUvCenter: [number, number];
    irisUvRadius: number;
    irisUvLinear?: boolean;
    bakedLidShadow?: boolean;
    palette?: Partial<PortraitEyePalette>;
  };
  hair: {
    materials: string[];
    threeAttribute: string;
    bindAs: string;
    shadowCasters: string[];
    tintHex?: string;
    calibration?: Partial<PortraitHairCalibration>;
  };
  appearance?: PortraitAppearanceConfig;
  portraitAppearance?: PortraitAppearanceConfig;
  speechCalibration?: PortraitSpeechCalibrationConfig;
}

/** Structural GLTF / scene input accepted by the portrait bust binder. */
export interface PortraitGltfSource extends VrmCoreSource {
  animations?: readonly AnimationClip[];
  parser?: VrmCoreSource['parser'] & {
    getDependency?(type: 'texture' | 'bufferView', index: number): Promise<unknown>;
    json?: {
      scenes?: readonly { extras?: { foundryTutorBust?: PortraitBindingHints; [key: string]: unknown } }[];
      nodes?: readonly { name?: string; extensions?: Record<string, unknown>; [key: string]: unknown }[];
      extensions?: Record<string, unknown>;
      [key: string]: unknown;
    };
  };
}

export interface PortraitHairMaterialConfig {
  /** True for realistic multi-card busts (carrying `foundryTutorBust` hints). */
  realistic: boolean;
  /** Base coverage mode. The realistic groom resolves soft layers separately. */
  alphaMode: AvatarHairAlphaMode;
  /** Enable MSAA alpha-to-coverage at the edge of the depth-writing cards. */
  alphaToCoverage?: boolean;
  /** Specialize the fixed photorealistic preset when there is no material editor. */
  studioCards?: boolean;
  /** Optional declarative hair dye hex applied via `material.color` without texture cloning. */
  hairTintHex?: string;
  /** Optional per-subject optical calibration overrides. */
  hairCalibration?: Partial<PortraitHairCalibration>;
}

export interface PortraitBustBindOptions {
  /** Expected portrait asset ID (validated against `foundryTutorBust.id` on realistic busts). */
  id: string;
  /** Portrait shading tier (`'realistic'` or `'stylized'`). */
  style: PortraitStyle;
  /** Initial hair card alpha mode. */
  hairAlphaMode: AvatarHairAlphaMode;
  /** Enable MSAA alpha-to-coverage on hair cards when in mask mode. */
  hairAlphaToCoverage?: boolean;
  /** Optional Desktop Ultra correlated micro-pore RGBA detail tile. */
  microPoreMap?: Texture | null;
  /** Optional quantized GPU micro-strand data anchored to Head skin triangles. */
  microStrandData?: MicroStrandData | null;
  /** Micro-strand ribbon density tier ('standard' = 256, 'ultra' = 1,024). */
  microStrandTier?: MicroStrandTier;
  /** Factory for the wet-eye reflection target (required for `style === 'realistic'`). */
  createEyeReflection?: () => PortraitReflectionTarget;
  /** Explicit binding hints override; defaults to `gltf.parser.json.scenes[0].extras.foundryTutorBust`. */
  hints?: PortraitBindingHints;
  /** Optional portrait manifest metadata carrying declarative `appearance` / `portraitAppearance` fields. */
  manifest?: unknown;
  /** Optional runtime appearance overrides applied immediately after bind (resettable via `applyAppearanceOverrides(null)`). */
  appearance?: Partial<PortraitAppearanceConfig>;
  /** Fixed step frequency for `VrmCoreSolver` in Hz (default 90). */
  solverFixedHz?: number;
  /** Enforce canonical 52-channel ARKit morph dictionary on face primitives (default true). */
  requireCanonicalArkit52?: boolean;
  /** Remove entire all-zero morph sets before discovery (default true). */
  reclaimZeroDeltaMorphs?: boolean;
  /** Borrow a baked linear RGBA head tile. Omit for the shared fallback or pass null to disable. */
  wrinkleMap?: Texture | null;
  /** Optional abort signal checked before GPU material allocation. */
  signal?: AbortSignal;
  /**
   * Optional per-mesh pre-bind hook invoked before morph discovery and material replacement
   * (seam for Wave 1 zero-delta morph decoupling).
   */
  prepareMesh?: (mesh: PortraitSkinnedMesh, raw: MeshStandardMaterial) => void;
  /**
   * Optional post-creation hook for every bound `RealisticSkinMaterial`
   * (seam for Wave 1 rim-depth transmission and micro-pore configuration).
   */
  onSkinMaterial?: (material: RealisticSkinMaterial, raw: MeshStandardMaterial, mesh: PortraitSkinnedMesh) => void;
  /**
   * Optional post-creation hook for every bound `AvatarHairMaterial`, re-invoked
   * when `setHairAlphaMode()` rebuilds hair card materials.
   */
  onHairMaterial?: (material: AvatarHairMaterial, raw: MeshStandardMaterial, mesh: PortraitSkinnedMesh) => void;
}

export function readPortraitBindingHints(gltf: PortraitGltfSource): PortraitBindingHints | undefined {
  return gltf.parser?.json?.scenes?.[0]?.extras?.foundryTutorBust;
}

export interface PortraitEmbeddedAssets {
  wrinkleMap?: Texture;
  microPoreMap?: Texture;
  microStrandData?: MicroStrandData;
}

/** Resolve the extra GLB dependencies that no glTF material references.
 * The caller owns the returned textures, just like the raw scene textures. */
export async function loadPortraitEmbeddedAssets(
  gltf: PortraitGltfSource,
  { signal, loadMicroPores = true }: { signal?: AbortSignal; loadMicroPores?: boolean } = {},
): Promise<PortraitEmbeddedAssets> {
  signal?.throwIfAborted();
  const hints = readPortraitBindingHints(gltf);
  const wrinkles = hints?.skin?.wrinkleTextureIndex;
  const pores = loadMicroPores ? hints?.skin?.microPoreTextureIndex : undefined;
  const strands = hints?.microStrands;
  if (wrinkles === undefined && pores === undefined && !strands) return {};

  const parser = gltf.parser;
  if (!parser?.getDependency) throw new Error('Missing portrait GLTF dependency loader.');
  const getDependency = parser.getDependency.bind(parser);
  function dependency(kind: 'texture' | 'bufferView', index: number) {
    if (!Number.isSafeInteger(index) || index < 0) throw new Error('Invalid portrait ' + kind + ' index.');
    return getDependency(kind, index);
  }
  const assets: PortraitEmbeddedAssets = {};
  async function loadMap(key: 'wrinkleMap' | 'microPoreMap', index: number) {
    const map = await dependency('texture', index);
    if (!(map instanceof Texture)) throw new Error('Missing portrait texture ' + index);
    // These KTX2 tiles contain four independent data channels, including A.
    map.colorSpace = NoColorSpace;
    map.premultiplyAlpha = false;
    if (key === 'microPoreMap') map.wrapS = map.wrapT = RepeatWrapping;
    map.needsUpdate = true;
    assets[key] = map;
  }
  async function buffer(index: number) {
    const view = await dependency('bufferView', index);
    if (!(view instanceof ArrayBuffer || view instanceof Uint8Array)) {
      throw new Error('Missing portrait buffer view ' + index);
    }
    return view;
  }
  async function loadStrands(layout: NonNullable<PortraitBindingHints['microStrands']>) {
    const [attachments, points] = await Promise.all([
      buffer(layout.attachmentsBufferView), buffer(layout.pointsBufferView),
    ]);
    signal?.throwIfAborted();
    const data = parseMicroStrandBuffers(attachments, points);
    if (data.kinds.length !== layout.ultraCount || !Number.isInteger(layout.standardCount) ||
        layout.standardCount < 1 || layout.standardCount > layout.ultraCount ||
        data.pointCounts.some(n => n !== layout.pointCountPerStrand)) {
      throw new Error('Portrait micro-strand data does not match the declared layout.');
    }
    assets.microStrandData = data;
  }

  // KTX2 worker requests cannot be canceled. Drain sibling requests before
  // releasing their results on an abort or a failed decode.
  const results = await Promise.allSettled([
    wrinkles !== undefined && loadMap('wrinkleMap', wrinkles),
    pores !== undefined && loadMap('microPoreMap', pores),
    strands && loadStrands(strands),
  ]);
  const failed = results.find(r => r.status === 'rejected');
  if (signal?.aborted || failed) {
    assets.wrinkleMap?.dispose();
    assets.microPoreMap?.dispose();
    signal?.throwIfAborted();
    throw failed?.reason;
  }
  return assets;
}

/** Construct a calibrated `AvatarHairMaterial` for either a portrait scalp shell or hair cards. */
export function createPortraitHairMaterial(
  raw: MeshStandardMaterial,
  config: PortraitHairMaterialConfig,
): AvatarHairMaterial {
  // HairScalp carries RGBA root coverage and the card atlas. Only the
  // stylized Scalp is an opaque shell with arbitrary UVs.
  const realisticCards = config.realistic || raw.name === 'HairScalp';
  const shell = raw.name === 'Scalp';
  const scalp = raw.name === 'HairScalp', baby = raw.name === 'HairBaby';
  // The fine layers contain partial density throughout each strand. Four MSAA
  // samples cannot represent these fades. Composite them over the combed depth
  // in both tiers, retaining explicit opaque mode for callers that request it.
  const soft = realisticCards && config.alphaMode !== 'opaque' && (scalp || baby || raw.name === 'HairFlyaways');
  const cal = config.hairCalibration;
  const center = cal?.hairCenter
    ? new Vector3(cal.hairCenter[0], cal.hairCenter[1], cal.hairCenter[2])
    : realisticCards ? new Vector3(0, 1.607, 0.019) : new Vector3(0, 1.645, 0);
  const radii = cal?.hairRadii
    ? new Vector3(cal.hairRadii[0], cal.hairRadii[1], cal.hairRadii[2])
    : realisticCards ? new Vector3(0.077, 0.096, 0.09) : new Vector3(0.097, 0.106, 0.108);
  const material = new AvatarHairMaterial({
    color: config.hairTintHex ?? raw.color,
    roughness: raw.roughness,
    metalness: raw.metalness,
    map: raw.map,
    studioCards: config.studioCards && config.realistic && !shell,
    alphaMode: shell ? 'opaque' : soft ? 'blend' : config.alphaMode,
    alphaCutoff: scalp && !raw.alphaTest ? undefined : raw.alphaTest,
    // The combed atlas keeps a faint fringe even in filtered gutter texels.
    hashAlphaFloor: realisticCards ? 0.28 : 0,
    alphaToCoverage: !shell && !soft && config.alphaMode === 'mask' && Boolean(config.alphaToCoverage),
    hairCenter: center,
    hairRadii: radii,
    normalTransfer: cal?.normalTransfer ?? (shell ? 0.36 : realisticCards ? 0.74 : 0.7),
    anisotropy: cal?.anisotropy ?? (realisticCards ? 0.56 : 0.65),
    specSharpness: cal?.specSharpness ?? (realisticCards ? 122 : 96),
    secondaryStrength: cal?.secondaryStrength ?? (realisticCards ? 0.30 : 0.38),
    rootAO: cal?.rootAO ?? (soft && (scalp || baby) ? 0.08 : realisticCards ? 0.24 : 0.55),
    rimTransmission: cal?.rimTransmission ?? (realisticCards ? 0.48 : 0.65),
    fiberDetail: cal?.fiberDetail ?? (realisticCards ? 0.43 : 0.35),
    tintMaskMap: realisticCards ? null : raw.aoMap,
    ...(shell ? {
      normalMap: raw.normalMap,
      normalScale: raw.normalScale,
      ormMap: raw.roughnessMap,
      rootMode: 'height' as const,
      tangentMode: 'cranial' as const,
    } : {
      flowMap: raw.normalMap,
      depthMap: realisticCards ? raw.aoMap : raw.roughnessMap,
    }),
  });
  if (!shell) {
    material.userData.hairGeometryStyle = 'cards';
    material.userData.hairMaskCutoff = scalp && !raw.alphaTest ? DEFAULT_HAIR_ALPHA_CUTOFF : raw.alphaTest;
  }
  if (realisticCards && scalp && raw.vertexColors) {
    // Three already multiplies in the interpolated RGBA fade. Ease just
    // the first half of the root ramp, where overlapping strips accumulate.
    const root = attribute('color', 'vec4').a;
    material.setBlendCoverageMultiplier(mix(0.45, 1, smoothstep(0, 0.55, root)));
  }
  if (soft && baby) material.opacity = 0.62;
  material.vertexColors = raw.vertexColors;
  material.side = raw.side;
  return material;
}

function configureHairLayer(
  mesh: PortraitSkinnedMesh, raw: MeshStandardMaterial, material: AvatarHairMaterial,
  originalOrder: number, hints?: PortraitBindingHints,
): void {
  // Older assets also nominate blended flyaways, which would cast a
  // detached, hard-edged shadow onto the shirt.
  const primary = hints ? raw.name === 'HairCombed' && hints.hair.shadowCasters.includes(raw.name)
    : !raw.transparent && (raw.name === 'Scalp' || raw.name === 'Cards');
  mesh.castShadow = primary && material.depthWrite && !material.transparent;
  // Composite over combed depth in a stable order, from the undercoat
  // against the skin to the temple wisps and finally the outer flyaways.
  mesh.renderOrder = !material.transparent ? originalOrder
    : raw.name === 'HairScalp' ? -3 : raw.name === 'HairBaby' ? -2 : -1;
}

interface HairCardEntry {
  readonly mesh: PortraitSkinnedMesh;
  readonly raw: MeshStandardMaterial;
  readonly renderOrder: number;
  readonly variants: Map<string, AvatarHairMaterial>;
}

interface BoundHairEntry {
  readonly mesh: PortraitSkinnedMesh;
  readonly raw: MeshStandardMaterial;
  readonly baseColor: Color;
  readonly baseCenter: Vector3;
  readonly baseRadii: Vector3;
  readonly baseNormalTransfer: number;
  readonly baseAnisotropy: number;
  readonly baseSpecSharpness: number;
  readonly baseSecondaryStrength: number;
  readonly baseRimTransmission: number;
  readonly baseFiberDetail: number;
}

interface BoundFacialCardEntry {
  readonly mesh: PortraitSkinnedMesh;
  readonly material: MeshStandardMaterial;
  readonly kind: 0 | 1 | 2;
  readonly defaultColor: Color;
}

interface BoundEyeInteriorEntry {
  readonly material: RealisticEyeMaterial;
  readonly baseRoughness: number;
}

interface BoundCorneaEntry {
  readonly material: RealisticCorneaMaterial;
  readonly baseIor: number;
  readonly baseUpperLidShadow: number;
}

// Shade the mucosal mouth lining strictly inside its dedicated UV island
// (leaving 100% of exterior face/chin skin untouched) with soft inner depth
// falloff modulated by live lip aperture, and attenuate deep tongue specular.
function shadeOralCavity(
  face: PortraitSkinnedMesh,
  rect: readonly [number, number, number, number],
  tongue?: PortraitSkinnedMesh,
) {
  const skin = face.material;
  if (skin instanceof RealisticSkinMaterial && skin.colorNode) {
    const [u0, v0, u1, v1] = rect;
    const width = Math.max(1e-5, u1 - u0);
    const height = Math.max(1e-5, v1 - v0);
    const coord = uv();
    const inLining = coord.x.greaterThanEqual(u0)
      .and(coord.x.lessThanEqual(u1))
      .and(coord.y.greaterThanEqual(v0))
      .and(coord.y.lessThanEqual(v1))
      .select(float(1), float(0));
    // Match portrait_skin's elliptical mucosal island: outer wet rim (1) -> deep interior (0).
    const nu = coord.x.sub(u0).div(width);
    const nv = coord.y.sub(v0).div(height);
    const rim = smoothstep(0.66, 1.04, vec2(nu.sub(0.455).div(0.27), nv.sub(0.54).div(0.19)).length());
    const aperture = skin.uJawOpen.clamp();
    const deepShade = aperture.mul(0.18).add(0.03);
    const rimShade = aperture.mul(0.58).add(0.22);
    const cavityShade = mix(deepShade, rimShade, rim);
    skin.colorNode = (skin.colorNode as Node<'vec3'>).mul(mix(float(1), cavityShade, inLining));
  }

  const oral = tongue?.material;
  if (!(tongue && oral instanceof RealisticOralMaterial)) return;
  const position = tongue.geometry.getAttribute('position');
  if (!position) return;
  const bounds = new Box3(), point = new Vector3();
  // geometry.boundingBox also encloses every extreme morph target.
  for (let i = 0; i < position.count; i++) bounds.expandByPoint(point.fromBufferAttribute(position, i));
  const { z: depth } = bounds.getSize(new Vector3());
  if (!depth) return;
  const midDepth = 0.5 * (bounds.min.z + bounds.max.z);
  // Only the front of the tongue can see the studio softboxes. Keep its
  // moist highlight while suppressing the bright reflection on the root.
  const tip = vertexStage(smoothstep(midDepth, bounds.max.z, positionGeometry.z));
  const exposure = tip.mul(0.83).add(0.07);
  oral.specularIntensityNode = (oral.specularIntensityNode as Node<'float'>).mul(exposure);
  oral.clearcoatNode = (oral.clearcoatNode as Node<'float'>).mul(exposure);
  oral.roughnessNode = (oral.roughnessNode as Node<'float'>).add(exposure.oneMinus().mul(0.08));
}

/**
 * Owns all loaded bust GPU resources, bound TSL portrait materials, VRM-Core solver,
 * and discovered ARKit morph targets for a talking-head portrait bust.
 */
export class PortraitBustBinding {
  readonly root: Object3D;
  readonly hints?: PortraitBindingHints;
  readonly meshes: PortraitSkinnedMesh[] = [];
  readonly morphMeshes: PortraitSkinnedMesh[] = [];
  readonly faceMeshes: PortraitSkinnedMesh[] = [];
  readonly skinMeshes: PortraitSkinnedMesh[] = [];
  readonly eyeMeshes: PortraitSkinnedMesh[] = [];
  readonly skinMaterials: RealisticSkinMaterial[] = [];
  readonly oralMaterials: RealisticOralMaterial[] = [];
  readonly hairCardMeshes: PortraitSkinnedMesh[] = [];
  readonly poseNormalUpdaters: PoseCorrectNormalsUpdater[] = [];
  readonly morphVelocityTrackers: MorphVelocityTracker[] = [];
  microStrandRibbons?: MicroStrandRibbons;
  reclaimedMorphBytes = 0;
  reclaimedMorphVertices = 0;
  reclaimedMorphMeshes = 0;
  readonly targets: TutorFaceRigTargets;
  private readonly asymmetry = new Float32Array(4);
  private readonly wrinkles = computeArkitWrinkleWeights(undefined, undefined);
  private readonly resources = new Set<PortraitDisposable>();
  private readonly poreStrengths = new Map<RealisticSkinMaterial, number>();
  private readonly cards: HairCardEntry[] = [];
  private readonly facialCards: {
    mesh: PortraitSkinnedMesh; opacity: number; firstStrand: number; kind: 0 | 1 | 2;
  }[] = [];
  private readonly facialCardEntries: BoundFacialCardEntry[] = [];
  private readonly hairMeshes: PortraitSkinnedMesh[] = [];
  private readonly hairEntries: BoundHairEntry[] = [];
  private readonly eyeInteriorEntries: BoundEyeInteriorEntry[] = [];
  private readonly corneaEntries: BoundCorneaEntry[] = [];
  private readonly eyeEnvMaterials: MeshPhysicalNodeMaterial[] = [];
  private reflection?: PortraitReflectionTarget;
  private leftEyeMaterial?: RealisticEyeMaterial;
  private rightEyeMaterial?: RealisticEyeMaterial;
  private leftCorneaMaterial?: RealisticCorneaMaterial;
  private rightCorneaMaterial?: RealisticCorneaMaterial;
  private tearLineMaterial?: RealisticTearLineMaterial;
  private caruncleMaterial?: RealisticCaruncleMaterial;
  private conjunctivaMaterial?: RealisticConjunctivaMaterial;
  private caruncleBaseColor?: Color;
  private conjunctivaBaseColor?: Color;
  private baselineRawAppearance: PortraitAppearanceConfig = {};
  private overrideRawAppearance: Partial<PortraitAppearanceConfig> | null = null;
  private hasLipWetnessOverride = false;
  private onHairMaterial?: PortraitBustBindOptions['onHairMaterial'];
  private _alphaMode: AvatarHairAlphaMode = 'opaque';
  private _alphaToCoverage = false;
  private _primaryFaceMesh?: PortraitSkinnedMesh;
  private _solver?: VrmCoreSolver;

  constructor(gltf: PortraitGltfSource, hintsOverride?: PortraitBindingHints) {
    this.root = gltf.scene;
    this.hints = hintsOverride ?? readPortraitBindingHints(gltf);
    this.targets = { meshes: this.morphMeshes };
    // Claim ownership of all loaded geometries, skeletons, raw materials and textures
    // before any validation or material adaptation can throw.
    gltf.scene.traverse(node => {
      const mesh = node as PortraitSkinnedMesh;
      if (!mesh.isSkinnedMesh) return;
      this.meshes.push(mesh);
      this.resources.add(mesh.geometry).add(mesh.skeleton).add(mesh.material);
      for (const map of Object.values(mesh.material)) {
        if (map instanceof Texture) {
          map.anisotropy = 8;
          this.resources.add(map);
        }
      }
    });
  }

  get alphaMode(): AvatarHairAlphaMode {
    return this._alphaMode;
  }

  get alphaToCoverage(): boolean {
    return this._alphaMode === 'mask' && this._alphaToCoverage;
  }

  get solver(): VrmCoreSolver {
    if (!this._solver) throw new Error('Portrait bust has not been bound.');
    return this._solver;
  }

  get primaryFaceMesh(): PortraitSkinnedMesh {
    if (!this._primaryFaceMesh) throw new Error('Portrait bust has no bound face mesh.');
    return this._primaryFaceMesh;
  }

  get hairMaterials(): readonly AvatarHairMaterial[] {
    return this.hairMeshes.map(mesh => mesh.material as AvatarHairMaterial);
  }

  get eyeMaterials(): {
    readonly left?: RealisticEyeMaterial;
    readonly right?: RealisticEyeMaterial;
    readonly leftCornea?: RealisticCorneaMaterial;
    readonly rightCornea?: RealisticCorneaMaterial;
    readonly tearLine?: RealisticTearLineMaterial;
    readonly caruncle?: RealisticCaruncleMaterial;
    readonly conjunctiva?: RealisticConjunctivaMaterial;
  } {
    return {
      left: this.leftEyeMaterial,
      right: this.rightEyeMaterial,
      leftCornea: this.leftCorneaMaterial,
      rightCornea: this.rightCorneaMaterial,
      tearLine: this.tearLineMaterial,
      caruncle: this.caruncleMaterial,
      conjunctiva: this.conjunctivaMaterial,
    };
  }

  /** Effective resolved portrait appearance (extracted manifest/GLB baseline plus active runtime overrides). */
  get appearance(): Readonly<PortraitAppearanceConfig> {
    return resolvePortraitAppearance(this.effectiveRawAppearance());
  }

  private effectiveRawAppearance(): PortraitAppearanceConfig {
    return mergeAppearanceConfigs(this.baselineRawAppearance, this.overrideRawAppearance);
  }

  /** Merge additional manifest-level baseline appearance fields (e.g. from `PortraitBustController`). */
  mergeBaselineAppearance(baseline: Partial<PortraitAppearanceConfig>): void {
    const parsed = parseAppearanceBlock(baseline);
    if (!hasAnyAppearance(parsed)) return;
    this.baselineRawAppearance = mergeAppearanceConfigs(this.baselineRawAppearance, parsed);
    this.applyCurrentAppearance();
  }

  /** Update GPU micro-strand fiber colors (and lash/brow backing cards) live, or pass null to reset to baseline. */
  setMicroStrandColors(palette: Partial<MicroStrandColorPalette> | null): void {
    if (palette === null) {
      if (this.overrideRawAppearance?.microStrandColors !== undefined) {
        const next = { ...this.overrideRawAppearance };
        delete next.microStrandColors;
        this.overrideRawAppearance = hasAnyAppearance(next) ? next : null;
      }
    } else {
      const parsed = parseMicroStrandColors(palette);
      if (parsed) {
        this.overrideRawAppearance = {
          ...(this.overrideRawAppearance ?? {}),
          microStrandColors: {
            ...(this.overrideRawAppearance?.microStrandColors ?? {}),
            ...parsed,
          },
        };
      }
    }
    this.applyMicroStrandAppearance();
  }

  /**
   * Apply declarative runtime appearance overrides (micro-strand colors, hair tint/calibration,
   * eye palette, lip satin finish) live on GPU uniforms without shader recompiles or texture cloning.
   * Pass `null` to reset all overrides cleanly back to the bust's bound baseline.
   */
  applyAppearanceOverrides(overrides: Partial<PortraitAppearanceConfig> | null): void {
    if (overrides === null) {
      this.overrideRawAppearance = null;
    } else {
      const parsed = parseAppearanceBlock(overrides);
      this.overrideRawAppearance = hasAnyAppearance(parsed) ? parsed : {};
    }
    this.applyCurrentAppearance();
  }

  private applyMicroStrandAppearance(): void {
    const raw = this.effectiveRawAppearance();
    const resolved = resolvePortraitAppearance(raw);
    this.microStrandRibbons?.setColors(resolved.microStrandColors ?? DEFAULT_MICRO_STRAND_COLORS);
    for (const entry of this.facialCardEntries) {
      const hex = entry.kind === 0
        ? raw.microStrandColors?.upperLashHex
        : entry.kind === 1
          ? raw.microStrandColors?.lowerLashHex
          : raw.microStrandColors?.browHex;
      if (hex) entry.material.color.set(hex);
      else entry.material.color.copy(entry.defaultColor);
    }
  }

  private applyCurrentAppearance(): void {
    const raw = this.effectiveRawAppearance();
    const resolved = resolvePortraitAppearance(raw);

    // 1. Micro-strand ribbons + lash/brow backing cards.
    this.applyMicroStrandAppearance();

    // 2. Hair card / scalp dye tint and optical uniforms (live GPU updates, zero texture cloning).
    const realistic = !!this.hints;
    const cal = raw.hairCalibration;
    for (const entry of this.hairEntries) {
      const cardEntry = this.cards.find(c => c.mesh === entry.mesh);
      const materials = new Set<AvatarHairMaterial>();
      if (entry.mesh.material instanceof AvatarHairMaterial) materials.add(entry.mesh.material);
      if (cardEntry) {
        for (const variant of cardEntry.variants.values()) materials.add(variant);
      }
      const realisticCards = realistic || entry.raw.name === 'HairScalp';
      const scalp = entry.raw.name === 'HairScalp', baby = entry.raw.name === 'HairBaby';
      const soft = realisticCards && this._alphaMode !== 'opaque' && (scalp || baby || entry.raw.name === 'HairFlyaways');
      const defaultRootAO = soft && (scalp || baby) ? 0.08 : realisticCards ? 0.24 : 0.55;
      for (const mat of materials) {
        if (raw.hairTintHex) mat.color.set(raw.hairTintHex);
        else mat.color.copy(entry.baseColor);
        if (cal?.hairCenter) mat.uHairCenter.value.set(cal.hairCenter[0], cal.hairCenter[1], cal.hairCenter[2]);
        else mat.uHairCenter.value.copy(entry.baseCenter);
        if (cal?.hairRadii) mat.uHairRadii.value.set(cal.hairRadii[0], cal.hairRadii[1], cal.hairRadii[2]);
        else mat.uHairRadii.value.copy(entry.baseRadii);
        mat.uNormalTransfer.value = clamp01(cal?.normalTransfer ?? entry.baseNormalTransfer);
        mat.uAnisotropy.value = cal?.anisotropy ?? entry.baseAnisotropy;
        mat.uSpecSharpness.value = cal?.specSharpness ?? entry.baseSpecSharpness;
        mat.uSecondaryStrength.value = cal?.secondaryStrength ?? entry.baseSecondaryStrength;
        mat.uRimTransmission.value = cal?.rimTransmission ?? entry.baseRimTransmission;
        mat.uFiberDetail.value = clamp01(cal?.fiberDetail ?? entry.baseFiberDetail);
        mat.uRootAO.value = clamp01(cal?.rootAO ?? defaultRootAO);
      }
    }

    // 3. Realistic eye interior, cornea, tear line, caruncle, conjunctiva.
    const rawEye = raw.eyePalette;
    const eyePalette = resolved.eyePalette!;
    for (const entry of this.eyeInteriorEntries) {
      entry.material.applyEyePalette({
        irisTintHex: eyePalette.irisTintHex,
        scleraTintHex: eyePalette.scleraTintHex,
        limbalDarken: eyePalette.limbalDarken,
        irisSssStrength: eyePalette.irisSssStrength,
        irisCausticTint: eyePalette.irisCausticTint,
        scleraRoughness: rawEye?.scleraRoughness ?? entry.baseRoughness,
        upperLidShadow: eyePalette.upperLidShadow,
        lowerLidShadow: eyePalette.lowerLidShadow,
        ...(rawEye?.pupilScale !== undefined ? { pupilScale: rawEye.pupilScale } : {}),
      });
    }
    for (const entry of this.corneaEntries) {
      entry.material.roughness = clamp01(eyePalette.corneaRoughness ?? DEFAULT_PORTRAIT_EYE_PALETTE.corneaRoughness);
      const spec = Math.max(0, eyePalette.corneaSpecularIntensity ?? DEFAULT_PORTRAIT_EYE_PALETTE.corneaSpecularIntensity);
      entry.material.specularIntensity = spec;
      entry.material.uSpecularIntensity.value = spec;
      entry.material.ior = rawEye?.corneaIor ?? entry.baseIor;
      entry.material.uUpperLidShadow.value = clamp01(rawEye?.upperLidShadow ?? entry.baseUpperLidShadow);
    }
    if (this.tearLineMaterial) {
      this.tearLineMaterial.roughness = clamp01(eyePalette.tearLineRoughness ?? DEFAULT_PORTRAIT_EYE_PALETTE.tearLineRoughness);
      this.tearLineMaterial.specularIntensity = Math.max(
        0,
        eyePalette.tearLineSpecularIntensity ?? DEFAULT_PORTRAIT_EYE_PALETTE.tearLineSpecularIntensity,
      );
      this.tearLineMaterial.uMeniscusStrength.value = clamp01(
        eyePalette.tearLineMeniscusStrength ?? DEFAULT_PORTRAIT_EYE_PALETTE.tearLineMeniscusStrength,
      );
    }
    if (this.caruncleMaterial) {
      if (rawEye?.caruncleHex) this.caruncleMaterial.color.set(rawEye.caruncleHex);
      else if (this.caruncleBaseColor) this.caruncleMaterial.color.copy(this.caruncleBaseColor);
    }
    if (this.conjunctivaMaterial) {
      const scleraTint = new Color(eyePalette.scleraTintHex ?? DEFAULT_PORTRAIT_EYE_PALETTE.scleraTintHex);
      if (rawEye?.conjunctivaIvoryHex) {
        this.conjunctivaMaterial.uIvoryColor.value.set(rawEye.conjunctivaIvoryHex);
      } else if (this.conjunctivaBaseColor) {
        this.conjunctivaMaterial.uIvoryColor.value.copy(this.conjunctivaBaseColor).multiply(scleraTint);
      } else {
        this.conjunctivaMaterial.uIvoryColor.value.set(DEFAULT_PORTRAIT_EYE_PALETTE.conjunctivaIvoryHex);
      }
      this.conjunctivaMaterial.color.copy(this.conjunctivaMaterial.uIvoryColor.value);
      this.conjunctivaMaterial.uRecessColor.value.set(
        eyePalette.conjunctivaRecessHex ?? DEFAULT_PORTRAIT_EYE_PALETTE.conjunctivaRecessHex,
      );
      this.conjunctivaMaterial.uUpperLidShadow.value = clamp01(rawEye?.upperLidShadow ?? 0.78);
      this.conjunctivaMaterial.uLowerLidShadow.value = clamp01(rawEye?.lowerLidShadow ?? 0.28);
    }

    // 4. Optional skin lip satin override (never clobber manual setLipWetness() unless overridden).
    const overrideHasLip = this.overrideRawAppearance?.lipWetStrength !== undefined
      || this.overrideRawAppearance?.lipWetRoughness !== undefined;
    if (overrideHasLip) {
      this.hasLipWetnessOverride = true;
      this.setLipWetness(
        resolved.lipWetStrength ?? DEFAULT_PORTRAIT_APPEARANCE.lipWetStrength,
        resolved.lipWetRoughness ?? DEFAULT_PORTRAIT_APPEARANCE.lipWetRoughness,
      );
    } else if (this.hasLipWetnessOverride) {
      this.hasLipWetnessOverride = false;
      const baseResolved = resolvePortraitAppearance(this.baselineRawAppearance);
      this.setLipWetness(
        baseResolved.lipWetStrength ?? DEFAULT_PORTRAIT_APPEARANCE.lipWetStrength,
        baseResolved.lipWetRoughness ?? DEFAULT_PORTRAIT_APPEARANCE.lipWetRoughness,
      );
    }
  }

  /** Sync custom eye reflection envMaps (`Eye_Cornea`, `Eye_TearLine`, `Eye_Caruncle`) with studio orbit. */
  setEyeEnvMapRotationY(rad: number): void {
    const yaw = Number.isFinite(rad) ? rad : 0;
    for (let i = 0; i < this.eyeEnvMaterials.length; i++) {
      this.eyeEnvMaterials[i]!.envMapRotation.y = yaw;
    }
  }

  /** @internal Called by `bindPortraitBust` inside an ownership-preserving try/catch. */
  bind(gltf: PortraitGltfSource, options: PortraitBustBindOptions): void {
    options.signal?.throwIfAborted();
    const hints = this.hints;
    this.onHairMaterial = options.onHairMaterial;

    let baselineRaw = extractRawPortraitAppearance({
      manifest: options.manifest,
      gltfJson: gltf.parser?.json,
      root: gltf.scene,
    });
    if (hints) baselineRaw = mergeAppearanceConfigs(parseHintsAppearance(hints), baselineRaw);
    this.baselineRawAppearance = baselineRaw;
    if (options.appearance) {
      const parsedOverride = parseAppearanceBlock(options.appearance);
      this.overrideRawAppearance = hasAnyAppearance(parsedOverride) ? parsedOverride : null;
      this.hasLipWetnessOverride = parsedOverride.lipWetStrength !== undefined || parsedOverride.lipWetRoughness !== undefined;
    } else {
      this.overrideRawAppearance = null;
      this.hasLipWetnessOverride = false;
    }
    const effectiveRaw = this.effectiveRawAppearance();
    const effectiveAppearance = resolvePortraitAppearance(effectiveRaw);
    const effectiveEyePalette = effectiveAppearance.eyePalette!;
    const rawEyePalette = effectiveRaw.eyePalette;

    if (options.style === 'realistic') {
      if (hints?.id !== options.id) throw new Error('Missing realistic tutor bindings.');
      if (!options.createEyeReflection) throw new Error('Missing eye reflection factory.');
      this.reflection = options.createEyeReflection();
      this.resources.add(this.reflection);
    }

    if (options.prepareMesh) {
      for (const mesh of this.meshes) {
        options.prepareMesh(mesh, mesh.material as MeshStandardMaterial);
      }
    }

    if (options.reclaimZeroDeltaMorphs !== false) {
      const reclaimed = new Set<BufferGeometry>();
      for (const mesh of this.meshes) {
        if (reclaimed.has(mesh.geometry)) {
          // GLTFLoader can share one geometry across multiple nodes.
          mesh.morphTargetInfluences = undefined;
          mesh.morphTargetDictionary = undefined;
          this.reclaimedMorphMeshes++;
          continue;
        }
        const result = decoupleZeroDeltaMorphs(mesh);
        if (!result.reclaimed) continue;
        reclaimed.add(mesh.geometry);
        this.reclaimedMorphBytes += result.reclaimedBytes;
        this.reclaimedMorphVertices += result.vertexCount;
        this.reclaimedMorphMeshes++;
      }
    }
    for (const mesh of this.meshes) {
      if (mesh.morphTargetInfluences?.length) this.morphMeshes.push(mesh);
    }
    const widenedGeometries = new Set<BufferGeometry>();
    for (const mesh of this.meshes) {
      if (widenedGeometries.has(mesh.geometry)) continue;
      widenedGeometries.add(mesh.geometry);
      preWidenWebGpuIntAttributes(mesh.geometry);
    }
    for (const mesh of this.morphMeshes) {
      if (mesh.morphTargetInfluences?.length === ARKIT_COUNT) this.faceMeshes.push(mesh);
    }

    const requireArkit = options.requireCanonicalArkit52 ?? true;
    if (requireArkit) {
      const valid = this.faceMeshes.length > 0 && this.faceMeshes.every(
        mesh => ARKIT_NAMES.every((name, i) => mesh.morphTargetDictionary?.[name] === i),
      );
      if (!valid) throw new Error('Missing canonical tutor face channels.');
    }

    const mode = options.hairAlphaMode;
    this._alphaToCoverage = mode === 'mask' && Boolean(options.hairAlphaToCoverage);
    const caruncleName = hints?.eyes.caruncle ?? 'Eye_Caruncle';
    const liningName = hints?.eyes.lining ?? 'Eye_Conjunctiva';
    let defaultWrinkles: Texture | undefined;
    let tongue: PortraitSkinnedMesh | undefined;
    for (const mesh of this.meshes) {
      const raw = mesh.material as MeshStandardMaterial;
      const renderOrder = mesh.renderOrder;
      const { name, userData: meta, color, roughness, metalness, map, normalMap, normalScale } = raw;
      const pbr = { color, roughness, metalness };
      mesh.frustumCulled = false;
      mesh.receiveShadow = true;
      // The stylized busts combine the anatomy into Avatar. The primary
      // groom is opted in separately, after choosing its coverage mode.
      mesh.castShadow = !raw.transparent && name === (hints?.skin.material ?? 'Avatar');
      let material: Material = raw;
      let card = false;

      if (name === 'Avatar') {
        material = new AvatarMaterial({
          ...pbr,
          map,
          normalMap,
          normalScale,
          ormMap: raw.roughnessMap,
          mode: 'stylized-pbr',
          liveRegions: false,
          celStrength: 0,
        });
      } else if (hints && name === hints.skin.material) {
        // A body primitive may use the same skin material with a different UV chart.
        let wrinkleMap = mesh.morphTargetInfluences?.length ? options.wrinkleMap : null;
        if (wrinkleMap === undefined) {
          const baked = (raw as MeshStandardMaterial & { wrinkleMap?: Texture }).wrinkleMap ?? meta.wrinkleMap;
          if (baked instanceof Texture) {
            wrinkleMap = baked;
          } else {
            if (!defaultWrinkles) {
              defaultWrinkles = createDefaultArkitWrinkleTexture();
              this.attachResource(defaultWrinkles);
            }
            wrinkleMap = defaultWrinkles;
          }
        }
        const skinOptions = {
          ...pbr,
          map,
          normalMap,
          normalScale,
          ormSssMap: raw.roughnessMap,
          cavityStrength: raw.aoMapIntensity,
          wrinkleMap,
          rimTransmissionStrength: 1,
          // Soft satin with a broad highlight across the natural lip creases.
          lipWetStrength: effectiveAppearance.lipWetStrength ?? DEFAULT_PORTRAIT_APPEARANCE.lipWetStrength,
          lipWetRoughness: effectiveAppearance.lipWetRoughness ?? DEFAULT_PORTRAIT_APPEARANCE.lipWetRoughness,
          ...(options.microPoreMap ? { microPoreMap: options.microPoreMap } : {}),
        };
        const skin = new RealisticSkinMaterial(skinOptions);
        if (!options.onSkinMaterial && skin.metalness === 0) skin.metalnessNode = float(0);
        this.attachResource(skin);
        this.skinMeshes.push(mesh);
        this.skinMaterials.push(skin);
        options.onSkinMaterial?.(skin, raw, mesh);
        if (skin.microPoreMap) this.poreStrengths.set(skin, skin.uMicroPoreStrength.value);
        material = skin;
      } else if (hints?.eyes.interior.includes(name)) {
        const { irisUvCenter, irisUvRadius, irisUvLinear } = hints.eyes;
        const eye = new RealisticEyeMaterial({
          map,
          irisUvCenter: new Vector2(irisUvCenter[0], irisUvCenter[1]),
          irisUvRadius,
          ...(irisUvLinear !== undefined ? { irisUvLinear } : {}),
          irisTint: effectiveEyePalette.irisTintHex,
          scleraTint: effectiveEyePalette.scleraTintHex,
          limbalDarken: effectiveEyePalette.limbalDarken,
          irisSssStrength: effectiveEyePalette.irisSssStrength,
          irisCausticTint: effectiveEyePalette.irisCausticTint,
          pupilScale: effectiveEyePalette.pupilScale,
          irisRoughness: effectiveEyePalette.irisRoughness,
          upperLidShadow: effectiveEyePalette.upperLidShadow,
          lowerLidShadow: effectiveEyePalette.lowerLidShadow,
          eyeRoughness: rawEyePalette?.scleraRoughness ?? roughness,
        });
        this.eyeInteriorEntries.push({ material: eye, baseRoughness: roughness });
        if (meta.gazeBone === 'leftEye') {
          this.leftEyeMaterial = eye;
          this.targets.leftEyeMaterial = eye;
        } else if (meta.gazeBone === 'rightEye') {
          this.rightEyeMaterial = eye;
          this.targets.rightEyeMaterial = eye;
        }
        mesh.castShadow = false;
        this.eyeMeshes.push(mesh);
        material = eye;
      } else if (hints && (hints.eyes.cornea.includes(name) || hints.eyes.tearLine === name)) {
        const tear = hints.eyes.tearLine === name;
        const { irisUvCenter, irisUvRadius } = hints.eyes;
        const baseIor = typeof meta.ior === 'number'
          ? meta.ior
          : (tear ? 1.336 : DEFAULT_PORTRAIT_EYE_PALETTE.corneaIor);
        const surface = tear
          ? createRealisticTearLineMaterial({
            ior: baseIor,
            roughness: effectiveEyePalette.tearLineRoughness,
            specularIntensity: effectiveEyePalette.tearLineSpecularIntensity,
            meniscusStrength: effectiveEyePalette.tearLineMeniscusStrength,
          })
          : createRealisticCorneaMaterial({
            irisUvCenter: new Vector2(irisUvCenter[0], irisUvCenter[1]),
            irisUvRadius,
            ior: rawEyePalette?.corneaIor ?? baseIor,
            roughness: effectiveEyePalette.corneaRoughness,
            specularIntensity: effectiveEyePalette.corneaSpecularIntensity,
            ...(rawEyePalette?.upperLidShadow !== undefined ? { upperLidShadow: rawEyePalette.upperLidShadow } : {}),
          });
        if (tear) {
          this.tearLineMaterial = surface as RealisticTearLineMaterial;
        } else {
          const cornea = surface as RealisticCorneaMaterial;
          this.corneaEntries.push({ material: cornea, baseIor, baseUpperLidShadow: 0.82 });
          if (meta.gazeBone === 'leftEye' || name === hints.eyes.cornea[0] || /_L$/i.test(name)) {
            this.leftCorneaMaterial = cornea;
          } else if (meta.gazeBone === 'rightEye' || name === hints.eyes.cornea[1] || /_R$/i.test(name)) {
            this.rightCorneaMaterial = cornea;
          }
        }
        if (this.reflection) {
          surface.envMap = this.reflection.texture;
          surface.envMapIntensity = tear ? 1.15 : 1.0;
          this.eyeEnvMaterials.push(surface);
        }
        mesh.castShadow = false;
        mesh.renderOrder = tear ? 2 : 1;
        this.eyeMeshes.push(mesh);
        material = surface;
      } else if (hints && name === caruncleName) {
        this.caruncleBaseColor = color.clone();
        const caruncle = createRealisticCaruncleMaterial({
          color: rawEyePalette?.caruncleHex ?? color,
          roughness: Math.min(roughness || 0.24, 0.28),
        });
        if (this.reflection) {
          caruncle.envMap = this.reflection.texture;
          caruncle.envMapIntensity = 0.55;
          this.eyeEnvMaterials.push(caruncle);
        }
        mesh.castShadow = false;
        mesh.receiveShadow = false;
        this.caruncleMaterial = caruncle;
        this.eyeMeshes.push(mesh);
        material = caruncle;
      } else if (hints && name === liningName) {
        // Match Eye_Interior's peripheral sclera reflectance (calibrated GLB baseColor * scleraTint)
        // and disable directional cast-shadow reception so Head shadow maps never black out eye corners.
        this.conjunctivaBaseColor = color ? color.clone() : undefined;
        const scleraTint = new Color(effectiveEyePalette.scleraTintHex ?? DEFAULT_PORTRAIT_EYE_PALETTE.scleraTintHex);
        const calibratedIvory = rawEyePalette?.conjunctivaIvoryHex
          ?? (color ? color.clone().multiply(scleraTint) : undefined);
        const conjunctiva = createRealisticConjunctivaMaterial({
          ...(calibratedIvory ? { ivoryColor: calibratedIvory } : {}),
          ...(effectiveEyePalette.conjunctivaRecessHex ? { recessColor: effectiveEyePalette.conjunctivaRecessHex } : {}),
          ...(rawEyePalette?.upperLidShadow !== undefined ? { upperLidShadow: rawEyePalette.upperLidShadow } : {}),
          ...(rawEyePalette?.lowerLidShadow !== undefined ? { lowerLidShadow: rawEyePalette.lowerLidShadow } : {}),
        });
        mesh.castShadow = false;
        mesh.receiveShadow = false;
        this.conjunctivaMaterial = conjunctiva;
        this.eyeMeshes.push(mesh);
        material = conjunctiva;
      } else if (hints?.hair.materials.includes(name) || name === 'Cards' || name === 'HairScalp' || name === 'Scalp') {
        if (name !== 'Scalp') {
          const proxy = mesh.geometry.getAttribute(hints?.hair.threeAttribute ?? '_proxy_normal');
          if (proxy?.itemSize !== 3) throw new Error('Missing hair proxy normal on ' + name);
          mesh.geometry.setAttribute(hints?.hair.bindAs ?? 'proxyNormal', proxy);
          card = true;
          this.hairCardMeshes.push(mesh);
          this._alphaMode = mode;
        }
        if (name === 'HairScalp' && (!raw.vertexColors || mesh.geometry.getAttribute('color')?.itemSize !== 4)) {
          throw new Error('Missing RGBA scalp coverage.');
        }
        const realisticCards = !!hints || raw.name === 'HairScalp';
        const shell = raw.name === 'Scalp';
        const hair = createPortraitHairMaterial(raw, {
          realistic: !!hints,
          studioCards: !options.onHairMaterial,
          alphaMode: mode,
          alphaToCoverage: this._alphaToCoverage,
          hairTintHex: effectiveRaw.hairTintHex,
          hairCalibration: effectiveRaw.hairCalibration,
        });
        this.hairEntries.push({
          mesh,
          raw,
          baseColor: raw.color.clone(),
          baseCenter: realisticCards ? new Vector3(0, 1.607, 0.019) : new Vector3(0, 1.645, 0),
          baseRadii: realisticCards ? new Vector3(0.077, 0.096, 0.09) : new Vector3(0.097, 0.106, 0.108),
          baseNormalTransfer: shell ? 0.36 : realisticCards ? 0.74 : 0.7,
          baseAnisotropy: realisticCards ? 0.56 : 0.65,
          baseSpecSharpness: realisticCards ? 122 : 96,
          baseSecondaryStrength: realisticCards ? 0.30 : 0.38,
          baseRimTransmission: realisticCards ? 0.48 : 0.65,
          baseFiberDetail: realisticCards ? 0.43 : 0.35,
        });
        this.attachResource(hair);
        this.hairMeshes.push(mesh);
        configureHairLayer(mesh, raw, hair, renderOrder, hints);
        options.onHairMaterial?.(hair, raw, mesh);
        material = hair;
      } else if (hints && /^(Teeth|Tongue|Gum|Enamel|Oral)/i.test(name)) {
        const part: RealisticOralPart = /tongue/i.test(name)
          ? 'tongue'
          : /enamel/i.test(name)
            ? 'enamel'
            : /^gum/i.test(name)
              ? 'gum'
              : 'teethGums';
        if (part === 'tongue') tongue = mesh;
        const oral = createRealisticOralMaterial({
          part, map, color,
          upperArch: /upper/i.test(name),
          ...(part === 'tongue' ? { oralBounceStrength: 0.26 }
            : { oralBounceStrength: 0.40, oralBounceColor: 0xffdfcf }),
        });
        this.attachResource(oral);
        this.oralMaterials.push(oral);
        material = oral;
      } else if (/^(Eyelash|Eyebrow)/.test(name)) {
        mesh.castShadow = false;
        mesh.renderOrder = 3;
        material.depthWrite = false;
        material.forceSinglePass = true;
        const brow = name.startsWith('Eyebrow');
        const kind: 0 | 1 | 2 = brow ? 2 : name.includes('Lower') ? 1 : 0;
        const defaultColor = brow
          ? raw.color.clone()
          : new Color(kind === 0 ? DEFAULT_UPPER_LASH_CARD_HEX : DEFAULT_LOWER_LASH_CARD_HEX);
        if (!brow) {
          raw.color.copy(defaultColor);
          raw.roughness = 0.9;
        }
        const overrideHex = kind === 0
          ? effectiveRaw.microStrandColors?.upperLashHex
          : kind === 1
            ? effectiveRaw.microStrandColors?.lowerLashHex
            : effectiveRaw.microStrandColors?.browHex;
        if (overrideHex) raw.color.set(overrideHex);
        this.facialCardEntries.push({ mesh, material: raw, kind, defaultColor });
        if (options.microStrandData && mesh.visible) {
          const firstStrand = options.microStrandData.kinds.indexOf(kind);
          if (firstStrand >= 0) {
            this.facialCards.push({ mesh, opacity: raw.opacity, firstStrand, kind });
          }
        }
      }

      material.side = raw.side;
      this.resources.add(material);
      mesh.material = material;
      // Even rigid eye, body and hair primitives need identical held bone
      // blends on Metal. Only morphing meshes allocate a history texture.
      const velocity = applyMorphAwareVelocityFix(mesh, material);
      this.attachResource(velocity);
      if (mesh.geometry.morphAttributes.position?.length) this.morphVelocityTrackers.push(velocity);
      if (card && material instanceof AvatarHairMaterial) {
        const initKey = `${material.alphaMode}:${material.alphaToCoverage ? 1 : 0}`;
        this.cards.push({ mesh, raw, renderOrder, variants: new Map([[initKey, material]]) });
      }
    }

    if (hints && (!this.targets.leftEyeMaterial || !this.targets.rightEyeMaterial)) {
      throw new Error('Incomplete tutor eye bindings.');
    }

    this._solver = new VrmCoreSolver(gltf, { fixedHz: options.solverFixedHz ?? 90 });
    const { head, neck, leftEye, rightEye } = this._solver.humanoidBones;
    Object.assign(this.targets, { head, neck, leftEye, rightEye });

    this._primaryFaceMesh = this.skinMeshes.find(m => m.morphTargetInfluences?.length === ARKIT_COUNT)
      ?? this.faceMeshes[0]
      ?? this.morphMeshes[0];
    if (this._primaryFaceMesh && this._primaryFaceMesh.material instanceof RealisticSkinMaterial) {
      shadeOralCavity(
        this._primaryFaceMesh,
        hints?.skin.oralLiningUvRect ?? DEFAULT_ORAL_LINING_UV_RECT,
        tongue,
      );
    }

    for (const mesh of this.morphMeshes) {
      const geometry = mesh.geometry, morphs = geometry.morphAttributes;
      if (!morphs.position?.length) continue;
      let updater: PoseCorrectNormalsUpdater | undefined;
      if ((this.skinMeshes.includes(mesh) || mesh === this._primaryFaceMesh) &&
          geometry.hasAttribute('normal') && !morphs.normal?.length && !('tangent' in morphs)) {
        updater = createPoseCorrectNormalsUpdater(mesh);
        this.poseNormalUpdaters.push(updater);
        this.attachResource(updater);
      }
      // r188 normally visits every shape for every vertex in both velocity
      // rows. Lids, lashes and mouth pieces use very few of the 52 channels.
      if (hints && this.faceMeshes.includes(mesh) && !(mesh.material instanceof AvatarMaterial) &&
          !this.meshes.some(other => other !== mesh && other.geometry === geometry)) {
        this.morphVelocityTrackers.find(tracker => tracker.mesh === mesh)?.useFacePositions(updater?.positions);
      }
    }
    this.setMicroPoreEnabled(options.microStrandTier === 'ultra');
    if (options.microStrandData && this._primaryFaceMesh) {
      const ribbons = new MicroStrandRibbons({
        source: this._primaryFaceMesh,
        data: options.microStrandData,
        tier: options.microStrandTier ?? 'standard',
        colors: effectiveAppearance.microStrandColors,
      });
      this.microStrandRibbons = ribbons;
      this.attachResource(ribbons);
      this.setMicroStrandTier(options.microStrandTier ?? 'standard');
    }
  }

  /** Adjust the finish in place, preserving each skin's roughness when omitted. */
  setLipWetness(strength: number, roughness?: number): void {
    for (const skin of this.skinMaterials) {
      skin.uLipWetStrength.value = clamp01(strength);
      if (roughness !== undefined) skin.uLipWetRoughness.value = clamp01(roughness);
    }
  }

  /** Preserve each skin's calibrated strength across quality switches. */
  setMicroPoreEnabled(enabled: boolean): void {
    for (const [skin, strength] of this.poreStrengths) {
      skin.setMicroPoreEnabled(enabled);
      skin.uMicroPoreStrength.value = enabled ? strength : 0;
    }
  }

  /** The pass owns the depth texture. Refresh the copied light transforms after each render. */
  setRimDepthTransmission(uniforms: RimDepthTransmissionConfig | null): void {
    for (const skin of this.skinMaterials) {
      if (uniforms) skin.setRimDepthTransmission(uniforms);
      else skin.clearRimDepthTransmission();
    }
  }

  setMicroStrandTier(tier: MicroStrandTier): void {
    const ribbons = this.microStrandRibbons;
    if (!ribbons) return;
    ribbons.setTier(tier);
    const missing = 1 - ribbons.activeStrands / ribbons.capacity;
    for (const { mesh, opacity, firstStrand, kind } of this.facialCards) {
      // Brows are painted into the skin. The lid needs its own continuous
      // line behind the individual curled lashes, including at full density.
      const backing = kind === 2 ? 0 : kind === 0 ? 0.70 + 0.30 * missing : 0.58 + 0.34 * missing;
      const coverage = firstStrand >= ribbons.activeStrands ? 1 : backing;
      mesh.visible = coverage > 0;
      mesh.material.opacity = opacity * coverage;
    }
  }

  /**
   * Call after TutorFaceDriver.applyToRig and before rendering. The returned
   * weights are reused. Velocity history is committed by the MRT after draw.
   */
  updateDynamicFace(options?: DynamicFaceOptions): Readonly<ArkitWrinkleWeights> {
    for (let i = 0; i < this.poseNormalUpdaters.length; i++) {
      this.poseNormalUpdaters[i]!.updateIfChanged(options?.epsilon);
    }
    const face = this._primaryFaceMesh;
    const influences = face?.morphTargetInfluences;
    const dict = face?.morphTargetDictionary;
    const w = computeArkitWrinkleWeights(influences, dict, this.wrinkles, this.asymmetry);
    const aperture = computeLipAperture(influences, dict);
    const pose = options?.pose;
    if (pose) {
      this.leftEyeMaterial?.setPupilScale(pose.pupilScale);
      this.rightEyeMaterial?.setPupilScale(pose.pupilScale);
    }
    for (let i = 0; i < this.skinMaterials.length; i++) {
      const skin = this.skinMaterials[i]!;
      skin.setWrinkleWeights?.(w.nasolabial, w.glabella, w.forehead, w.crowsFeet);
      skin.uWrinkleAsymmetry.value.fromArray(this.asymmetry);
      skin.setJawOpen?.(aperture);
    }
    for (let i = 0; i < this.oralMaterials.length; i++) {
      this.oralMaterials[i]!.setJawOpen(aperture);
    }
    if (influences && dict) {
      const read = (key: string) => {
        const idx = dict[key];
        return idx === undefined ? 0 : (influences[idx] ?? 0);
      };
      const leftLid: RealisticLidState = {
        blink: read('eyeBlinkLeft'),
        wide: read('eyeWideLeft'),
        squint: read('eyeSquintLeft'),
        gazePitch: pose?.leftEyePitchRad ?? -(this._solver?.humanoidBones.leftEye?.rotation.x ?? 0),
        gazeYaw: pose?.leftEyeYawRad ?? (this._solver?.humanoidBones.leftEye?.rotation.y ?? 0),
      };
      const rightLid: RealisticLidState = {
        blink: read('eyeBlinkRight'),
        wide: read('eyeWideRight'),
        squint: read('eyeSquintRight'),
        gazePitch: pose?.rightEyePitchRad ?? -(this._solver?.humanoidBones.rightEye?.rotation.x ?? 0),
        gazeYaw: pose?.rightEyeYawRad ?? (this._solver?.humanoidBones.rightEye?.rotation.y ?? 0),
      };
      this.leftEyeMaterial?.setLidState(leftLid);
      this.rightEyeMaterial?.setLidState(rightLid);
      this.leftCorneaMaterial?.setLidState(leftLid);
      this.rightCorneaMaterial?.setLidState(rightLid);
      this.conjunctivaMaterial?.setLidState(leftLid, rightLid);
      this.caruncleMaterial?.setLidState(leftLid, rightLid);
    }
    this.microStrandRibbons?.updateFromSourceMesh();
    // Only the velocity MRT knows the renderer frameId. Its object-update
    // hook prepares history once, even when the mesh is drawn repeatedly.
    return w;
  }

  setHairAlphaMode(mode: AvatarHairAlphaMode, alphaToCoverage = this._alphaToCoverage): void {
    alphaToCoverage = mode === 'mask' && alphaToCoverage;
    if (this._alphaMode === mode && this._alphaToCoverage === alphaToCoverage) return;
    if (!this.cards.length) return;
    this._alphaToCoverage = alphaToCoverage;
    const realistic = !!this.hints;
    const effectiveRaw = this.effectiveRawAppearance();
    const customRootAO = effectiveRaw.hairCalibration?.rootAO;
    for (const card of this.cards) {
      const { mesh, raw, renderOrder, variants } = card;
      const current = mesh.material;
      if (!(current instanceof AvatarHairMaterial)) continue;
      const realisticCards = realistic || raw.name === 'HairScalp';
      const scalp = raw.name === 'HairScalp', baby = raw.name === 'HairBaby';
      const soft = realisticCards && mode !== 'opaque' && (scalp || baby || raw.name === 'HairFlyaways');
      const layerMode: AvatarHairAlphaMode = soft ? 'blend' : mode;
      const layerA2c = !soft && mode === 'mask' && alphaToCoverage;
      const key = `${layerMode}:${layerA2c ? 1 : 0}`;
      let material = variants.get(key);
      if (!material) {
        // Lazily compile one lean sibling AvatarHairMaterial per active card alpha mode
        // (borrowing identical Texture instances, 0 texture.clone()). Subsequent warm
        // Standard <-> Ultra toggles swap the cached material directly so WebGPURenderer
        // reuses its cached RenderObject pipeline with 0 shader recompiles and 0 mask overhead.
        material = createPortraitHairMaterial(raw, {
          realistic,
          studioCards: !this.onHairMaterial,
          alphaMode: layerMode,
          alphaToCoverage: layerA2c,
          hairTintHex: effectiveRaw.hairTintHex,
          hairCalibration: effectiveRaw.hairCalibration,
        });
        material.side = raw.side;
        this.attachResource(material);
        const velocity = applyMorphAwareVelocityFix(mesh, material);
        this.attachResource(velocity);
        if (mesh.geometry.morphAttributes.position?.length) this.morphVelocityTrackers.push(velocity);
        variants.set(key, material);
      }
      if (material !== current) {
        material.syncParametersFrom(current);
        mesh.material = material;
      }
      material.uRootAO.value = customRootAO !== undefined
        ? clamp01(customRootAO)
        : (soft && (scalp || baby) ? 0.08 : realisticCards ? 0.24 : 0.55);
      material.opacity = soft && baby ? 0.62 : raw.opacity;
      configureHairLayer(mesh, raw, material, renderOrder, this.hints);
      this.onHairMaterial?.(material, raw, mesh);
    }
    this._alphaMode = mode;
  }

  /** Register an auxiliary GPU resource (e.g. pose-normal updater or micro-strand ribbons) for disposal with this bust. */
  attachResource(resource: PortraitDisposable): void {
    this.resources.add(resource);
  }

  dispose(): void {
    for (const resource of this.resources) resource.dispose();
    this.resources.clear();
    this.poreStrengths.clear();
    this.hairEntries.length = 0;
    this.facialCardEntries.length = 0;
    this.eyeInteriorEntries.length = 0;
    this.corneaEntries.length = 0;
    this.eyeEnvMaterials.length = 0;
    this.poseNormalUpdaters.length = this.morphVelocityTrackers.length = 0;
  }
}

/**
 * Bind a parsed portrait bust GLTF into calibrated TSL materials, VRM-Core rig,
 * and ARKit face targets. Releases all loaded GPU resources if binding fails or aborts.
 */
export function bindPortraitBust(
  gltf: PortraitGltfSource,
  options: PortraitBustBindOptions,
): PortraitBustBinding {
  const binding = new PortraitBustBinding(gltf, options.hints);
  try {
    binding.bind(gltf, options);
    return binding;
  } catch (error) {
    binding.dispose();
    throw error;
  }
}
