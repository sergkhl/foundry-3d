/** Wire types, defaults, bounds, and strict v1.0.0 parsing for contracts/avatar-recipe.schema.json. */

export const CANONICAL_AVATAR_ARCHETYPE = 'hero_tripo_p2' as const;
export type CanonicalAvatarArchetype = typeof CANONICAL_AVATAR_ARCHETYPE;
export type AvatarArchetype = CanonicalAvatarArchetype;
export type AvatarShaderMode = 'stylized-pbr' | 'cel';

/** Recommended stylization bounds shared across player studios (aligned with contracts/avatar-recipe.schema.json). */
export const AVATAR_CARTOON_MIN = 0.45;
export const AVATAR_CARTOON_MAX = 0.65;

export const CANONICAL_BODY_TYPES = Object.freeze(['masculine', 'feminine'] as const);
export type AvatarBodyType = (typeof CANONICAL_BODY_TYPES)[number];
export const DEFAULT_BODY_TYPE: AvatarBodyType = 'masculine';

export const DEFAULT_LEGACY_BASE_ASSET_ID = 'protagonist-human' as const;
export const CANONICAL_MODULAR_BASE_ASSET_IDS = Object.freeze({
  masculine: 'protagonist-masculine',
  feminine: 'protagonist-feminine',
} as const);
export type CanonicalModularBaseAssetId =
  (typeof CANONICAL_MODULAR_BASE_ASSET_IDS)[AvatarBodyType];

export const CANONICAL_FACE_ARCHETYPES = Object.freeze([
  'balanced',
  'angular',
  'soft',
  'sculpted',
  'heroic',
  'delicate',
] as const);
export type AvatarFaceArchetype = (typeof CANONICAL_FACE_ARCHETYPES)[number];

export const CANONICAL_EYEBROW_VARIANTS = Object.freeze([
  'neutral',
  'arched',
  'hooded',
  'defined',
] as const);
export type AvatarEyeBrowVariant = (typeof CANONICAL_EYEBROW_VARIANTS)[number];

export const CANONICAL_NOSE_VARIANTS = Object.freeze([
  'straight',
  'aquiline',
  'button',
  'broad',
] as const);
export type AvatarNoseVariant = (typeof CANONICAL_NOSE_VARIANTS)[number];

export const CANONICAL_JAW_CHIN_VARIANTS = Object.freeze([
  'balanced',
  'square',
  'tapered',
  'strong',
] as const);
export type AvatarJawChinVariant = (typeof CANONICAL_JAW_CHIN_VARIANTS)[number];

export const CANONICAL_LIP_VARIANTS = Object.freeze([
  'balanced',
  'full',
  'defined',
  'subtle',
] as const);
export type AvatarLipVariant = (typeof CANONICAL_LIP_VARIANTS)[number];

export const CANONICAL_SKIN_UNDERTONES = Object.freeze([
  'cool',
  'neutral',
  'warm',
] as const);
export type AvatarSkinUndertone = (typeof CANONICAL_SKIN_UNDERTONES)[number];

export const CANONICAL_FACIAL_MARKS = Object.freeze([
  'none',
  'brow_scar',
  'cheek_scar',
  'nose_bridge_band',
] as const);
export type AvatarFacialMark = (typeof CANONICAL_FACIAL_MARKS)[number];

export const CANONICAL_HAIRSTYLE_IDS = Object.freeze([
  'hair_swept_part',
  'hair_textured_crop',
  'hair_feathered_layers',
  'hair_bound_knot',
  'hair_curly_crown',
  'hair_coily_locs',
] as const);

export type CanonicalHairstyleId = (typeof CANONICAL_HAIRSTYLE_IDS)[number];

/** Electrochromic helmet visor opacity bounds (0.15 clear glass to 0.95 dark HUD). */
export const VISOR_OPACITY_MIN = 0.15;
export const VISOR_OPACITY_MAX = 0.95;
export const DEFAULT_VISOR_OPACITY = 0.25;

export const CANONICAL_HAIR_MODES = Object.freeze(['tuck', 'hide'] as const);
export type AvatarHairMode = (typeof CANONICAL_HAIR_MODES)[number];
export const DEFAULT_HAIR_MODE: AvatarHairMode = 'tuck';

export const CANONICAL_HEAD_ACCESSORY_IDS = Object.freeze([
  'goggles_forehead',
  'helmet_explorer',
] as const);
export type CanonicalHeadAccessoryId = (typeof CANONICAL_HEAD_ACCESSORY_IDS)[number];

export const BODY_TRAIT_IDS = Object.freeze([
  'muscle',
  'weight',
  'shoulderVolume',
  'hipVolume',
  'chestBuild',
  'agePosture',
] as const);

export const FACE_TRAIT_IDS = Object.freeze([
  'jawWidth',
  'chinLength',
  'cheekFullness',
  'noseBridge',
  'noseWidth',
  'browHeight',
  'eyeTilt',
  'lipFullness',
] as const);

export const CANONICAL_TRAIT_IDS = Object.freeze([
  ...BODY_TRAIT_IDS,
  ...FACE_TRAIT_IDS,
] as const);

export type AvatarBodyTraitId = (typeof BODY_TRAIT_IDS)[number];
export type AvatarFaceTraitId = (typeof FACE_TRAIT_IDS)[number];
export type AvatarTraitId = (typeof CANONICAL_TRAIT_IDS)[number];

const CANONICAL_TRAIT_SET: ReadonlySet<string> = new Set(CANONICAL_TRAIT_IDS);

export function isCanonicalTraitId(value: unknown): value is AvatarTraitId {
  return typeof value === 'string' && CANONICAL_TRAIT_SET.has(value);
}

export const MODULAR_BODY_TRAIT_IDS = Object.freeze([
  'build',
  'age',
] as const);

export const MODULAR_FACE_TRAIT_IDS = Object.freeze([
  'faceArchetype_angular',
  'faceArchetype_soft',
  'faceArchetype_sculpted',
  'faceArchetype_heroic',
  'faceArchetype_delicate',
  'eyeBrow_arched',
  'eyeBrow_hooded',
  'eyeBrow_defined',
  'nose_aquiline',
  'nose_button',
  'nose_broad',
  'jawChin_square',
  'jawChin_tapered',
  'jawChin_strong',
  'lip_full',
  'lip_defined',
  'lip_subtle',
] as const);

export const MODULAR_TRAIT_IDS = Object.freeze([
  ...MODULAR_BODY_TRAIT_IDS,
  ...MODULAR_FACE_TRAIT_IDS,
] as const);

export type ModularAvatarBodyTraitId = (typeof MODULAR_BODY_TRAIT_IDS)[number];
export type ModularAvatarFaceTraitId = (typeof MODULAR_FACE_TRAIT_IDS)[number];
export type ModularAvatarTraitId = (typeof MODULAR_TRAIT_IDS)[number];
export type AnyAvatarTraitId = AvatarTraitId | ModularAvatarTraitId;

const MODULAR_TRAIT_SET: ReadonlySet<string> = new Set(MODULAR_TRAIT_IDS);

export function isModularTraitId(value: unknown): value is ModularAvatarTraitId {
  return typeof value === 'string' && MODULAR_TRAIT_SET.has(value);
}

export function isAnyTraitId(value: unknown): value is AnyAvatarTraitId {
  return isCanonicalTraitId(value) || isModularTraitId(value);
}

const CANONICAL_HAIRSTYLE_SET: ReadonlySet<string> = new Set(CANONICAL_HAIRSTYLE_IDS);

export function isCanonicalHairstyleId(value: unknown): value is CanonicalHairstyleId {
  return typeof value === 'string' && CANONICAL_HAIRSTYLE_SET.has(value);
}

const CANONICAL_HAIR_MODE_SET: ReadonlySet<string> = new Set(CANONICAL_HAIR_MODES);

export function isCanonicalHairMode(value: unknown): value is AvatarHairMode {
  return typeof value === 'string' && CANONICAL_HAIR_MODE_SET.has(value);
}

const CANONICAL_HEAD_ACCESSORY_SET: ReadonlySet<string> = new Set(CANONICAL_HEAD_ACCESSORY_IDS);

export function isCanonicalHeadAccessoryId(value: unknown): value is CanonicalHeadAccessoryId {
  return typeof value === 'string' && CANONICAL_HEAD_ACCESSORY_SET.has(value);
}

const CANONICAL_BODY_TYPE_SET: ReadonlySet<string> = new Set(CANONICAL_BODY_TYPES);

export function isCanonicalBodyType(value: unknown): value is AvatarBodyType {
  return typeof value === 'string' && CANONICAL_BODY_TYPE_SET.has(value);
}

const CANONICAL_FACE_ARCHETYPE_SET: ReadonlySet<string> = new Set(CANONICAL_FACE_ARCHETYPES);

export function isCanonicalFaceArchetype(value: unknown): value is AvatarFaceArchetype {
  return typeof value === 'string' && CANONICAL_FACE_ARCHETYPE_SET.has(value);
}

const CANONICAL_EYEBROW_VARIANT_SET: ReadonlySet<string> = new Set(CANONICAL_EYEBROW_VARIANTS);

export function isCanonicalEyeBrowVariant(value: unknown): value is AvatarEyeBrowVariant {
  return typeof value === 'string' && CANONICAL_EYEBROW_VARIANT_SET.has(value);
}

const CANONICAL_NOSE_VARIANT_SET: ReadonlySet<string> = new Set(CANONICAL_NOSE_VARIANTS);

export function isCanonicalNoseVariant(value: unknown): value is AvatarNoseVariant {
  return typeof value === 'string' && CANONICAL_NOSE_VARIANT_SET.has(value);
}

const CANONICAL_JAW_CHIN_VARIANT_SET: ReadonlySet<string> = new Set(CANONICAL_JAW_CHIN_VARIANTS);

export function isCanonicalJawChinVariant(value: unknown): value is AvatarJawChinVariant {
  return typeof value === 'string' && CANONICAL_JAW_CHIN_VARIANT_SET.has(value);
}

const CANONICAL_LIP_VARIANT_SET: ReadonlySet<string> = new Set(CANONICAL_LIP_VARIANTS);

export function isCanonicalLipVariant(value: unknown): value is AvatarLipVariant {
  return typeof value === 'string' && CANONICAL_LIP_VARIANT_SET.has(value);
}

const CANONICAL_SKIN_UNDERTONE_SET: ReadonlySet<string> = new Set(CANONICAL_SKIN_UNDERTONES);

export function isCanonicalSkinUndertone(value: unknown): value is AvatarSkinUndertone {
  return typeof value === 'string' && CANONICAL_SKIN_UNDERTONE_SET.has(value);
}

const CANONICAL_FACIAL_MARK_SET: ReadonlySet<string> = new Set(CANONICAL_FACIAL_MARKS);

export function isCanonicalFacialMark(value: unknown): value is AvatarFacialMark {
  return typeof value === 'string' && CANONICAL_FACIAL_MARK_SET.has(value);
}

export interface AvatarFaceFeatures {
  faceArchetype: AvatarFaceArchetype;
  eyeBrowVariant: AvatarEyeBrowVariant;
  noseVariant: AvatarNoseVariant;
  jawChinVariant: AvatarJawChinVariant;
  lipVariant: AvatarLipVariant;
}

export interface AvatarSkinDetails {
  undertone: AvatarSkinUndertone;
  freckles: number;
  lipTintHex?: string;
  lipTintStrength: number;
  eyeAccentStrength: number;
  blushStrength: number;
  facialMark: AvatarFacialMark;
}

export interface AvatarBodyBones {
  shoulderWidth: number;
  waistWidth: number;
  hipWidth: number;
  torsoLength: number;
  legLength: number;
  armLength: number;
  limbThickness: number;
}

export interface AvatarProportions {
  cartoon01: number;
  heightM: number;
  gender: number;
  age: number;
  build01?: number;
  age01?: number;
  muscle: number;
  weight: number;
  headScale?: number;
  eyeScale?: number;
  shoulderVolume?: number;
  hipVolume?: number;
  chestBuild?: number;
  agePosture?: number;
  jawWidth?: number;
  chinLength?: number;
  cheekFullness?: number;
  noseBridge?: number;
  noseWidth?: number;
  browHeight?: number;
  eyeTilt?: number;
  lipFullness?: number;
  bodyBones?: Partial<AvatarBodyBones>;
}

type ProportionControls = Required<Omit<AvatarProportions, 'bodyBones'>>;
type Bounds<T> = { readonly [K in keyof T]: readonly [number, number] };

export type SanitizedAvatarProportions = ProportionControls & { bodyBones: AvatarBodyBones };

export interface AvatarPalette {
  skinHex: string;
  hairHex: string;
  irisHex: string;
  irisRimHex?: string;
  suitPrimaryHex: string;
  suitSecondaryHex?: string;
  suitAccentHex: string;
  metalTrimHex?: string;
}

export interface AvatarWearables {
  hair: CanonicalHairstyleId;
  undersuit: string;
  tops?: string | null;
  bottoms?: string | null;
  suit?: string | null;
  boots: string;
  outerwear?: string | null;
  gloves?: string | null;
  headAccessory?: string | null;
  faceAccessory?: string | null;
  backAccessory?: string | null;
  visorOpacity?: number;
  hairMode?: AvatarHairMode;
}

export interface AvatarBakedAsset {
  recipeHash?: string;
  glbUrl?: string;
  tier?: 'desktop' | 'mobile';
}

export interface AvatarRecipe {
  schemaVersion: '1.0.0';
  displayName?: string;
  bodyType?: AvatarBodyType;
  presetId?: string;
  baseArchetype: AvatarArchetype;
  heroAssetId?: string;
  shaderMode: AvatarShaderMode;
  celStrength: number;
  proportions: SanitizedAvatarProportions;
  faceFeatures?: AvatarFaceFeatures;
  skinDetails?: AvatarSkinDetails;
  palette: AvatarPalette;
  wearables: AvatarWearables;
  bakedAsset?: AvatarBakedAsset;
}

export const DEFAULT_FACE_FEATURES: Readonly<AvatarFaceFeatures> = Object.freeze({
  faceArchetype: 'balanced',
  eyeBrowVariant: 'neutral',
  noseVariant: 'straight',
  jawChinVariant: 'balanced',
  lipVariant: 'balanced',
});

export const DEFAULT_SKIN_DETAILS: Readonly<AvatarSkinDetails> = Object.freeze({
  undertone: 'neutral',
  freckles: 0,
  lipTintStrength: 0,
  eyeAccentStrength: 0,
  blushStrength: 0,
  facialMark: 'none',
});

export const DEFAULT_BODY_BONES: Readonly<AvatarBodyBones> = Object.freeze({
  shoulderWidth: 1,
  waistWidth: 1,
  hipWidth: 1,
  torsoLength: 1,
  legLength: 1,
  armLength: 1,
  limbThickness: 1,
});

export const BODY_BONE_BOUNDS: Readonly<Bounds<AvatarBodyBones>> = Object.freeze({
  shoulderWidth: [0.82, 1.22] as const,
  waistWidth: [0.78, 1.25] as const,
  hipWidth: [0.82, 1.25] as const,
  torsoLength: [0.88, 1.14] as const,
  legLength: [0.88, 1.14] as const,
  armLength: [0.88, 1.14] as const,
  limbThickness: [0.82, 1.24] as const,
});

export const DEFAULT_PROPORTIONS: Readonly<ProportionControls> = Object.freeze({
  cartoon01: 0.55,
  heightM: 1.74,
  gender: 0.5,
  age: 0.32,
  build01: 0.45,
  age01: 0.25,
  muscle: 0.45,
  weight: 0.45,
  headScale: 1.04,
  eyeScale: 1.12,
  shoulderVolume: 0,
  hipVolume: 0,
  chestBuild: 0,
  agePosture: 0,
  jawWidth: 0,
  chinLength: 0,
  cheekFullness: 0,
  noseBridge: 0,
  noseWidth: 0,
  browHeight: 0,
  eyeTilt: 0,
  lipFullness: 0,
});

export const PROPORTION_BOUNDS: Readonly<Bounds<ProportionControls>> = Object.freeze({
  cartoon01: [0, 1] as const,
  heightM: [1.45, 2] as const,
  gender: [0, 1] as const,
  age: [0.15, 0.85] as const,
  build01: [0, 1] as const,
  age01: [0, 1] as const,
  muscle: [0, 1] as const,
  weight: [0, 1] as const,
  headScale: [0.85, 1.25] as const,
  eyeScale: [0.85, 1.35] as const,
  shoulderVolume: [-1, 1] as const,
  hipVolume: [-1, 1] as const,
  chestBuild: [-1, 1] as const,
  agePosture: [-1, 1] as const,
  jawWidth: [-1, 1] as const,
  chinLength: [-1, 1] as const,
  cheekFullness: [-1, 1] as const,
  noseBridge: [-1, 1] as const,
  noseWidth: [-1, 1] as const,
  browHeight: [-1, 1] as const,
  eyeTilt: [-1, 1] as const,
  lipFullness: [-1, 1] as const,
});

export const DEFAULT_AVATAR_RECIPE: AvatarRecipe = {
  schemaVersion: '1.0.0',
  displayName: 'Dome Explorer',
  baseArchetype: CANONICAL_AVATAR_ARCHETYPE,
  heroAssetId: 'protagonist-human',
  shaderMode: 'stylized-pbr',
  celStrength: 0,
  proportions: {
    ...DEFAULT_PROPORTIONS,
    bodyBones: { ...DEFAULT_BODY_BONES },
  },
  palette: {
    skinHex: '#e6be9e',
    hairHex: '#2f2926',
    irisHex: '#4e9eb9',
    irisRimHex: '#1c3b4a',
    suitPrimaryHex: '#24313f',
    suitSecondaryHex: '#f4eee4',
    suitAccentHex: '#e5c37a',
    metalTrimHex: '#6c7176',
  },
  wearables: {
    hair: 'hair_swept_part',
    undersuit: 'undersuit_dome_v1',
    outerwear: null,
    gloves: null,
    boots: 'boots_plaza_v1',
    headAccessory: null,
    faceAccessory: null,
    backAccessory: null,
    visorOpacity: DEFAULT_VISOR_OPACITY,
    hairMode: DEFAULT_HAIR_MODE,
  },
};

export function cloneAvatarRecipe<T extends AvatarRecipe>(recipe: T): T {
  return {
    ...recipe,
    proportions: {
      ...recipe.proportions,
      ...(recipe.proportions.bodyBones ? { bodyBones: { ...recipe.proportions.bodyBones } } : {}),
    },
    ...(recipe.faceFeatures ? { faceFeatures: { ...recipe.faceFeatures } } : {}),
    ...(recipe.skinDetails ? { skinDetails: { ...recipe.skinDetails } } : {}),
    palette: { ...recipe.palette },
    wearables: { ...recipe.wearables },
    ...(recipe.bakedAsset ? { bakedAsset: { ...recipe.bakedAsset } } : {}),
  };
}

function sortKeysDeep(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(sortKeysDeep);
  if (value && typeof value === 'object') {
    const out: Record<string, unknown> = {};
    const recordVal = value as Record<string, unknown>;
    for (const key of Object.keys(recordVal).sort()) {
      const v = recordVal[key];
      if (v !== undefined) out[key] = sortKeysDeep(v);
    }
    return out;
  }
  return value;
}

/** Deterministic canonical JSON excluding bakedAsset (matches ComputeFabric recipeHash input). */
export function canonicalAvatarRecipeJson(recipe: AvatarRecipe): string {
  const { bakedAsset: _ignored, ...rest } = recipe;
  return JSON.stringify(sortKeysDeep(rest));
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function bounded(value: unknown, [min, max]: readonly [number, number], fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? Math.max(min, Math.min(max, value)) : fallback;
}

const HEX_COLOR_RE = /^#[0-9a-fA-F]{6}$/;

export function sanitizeBodyBones(raw?: unknown): AvatarBodyBones {
  const result: AvatarBodyBones = { ...DEFAULT_BODY_BONES };
  if (isRecord(raw)) {
    for (const key of Object.keys(result) as (keyof AvatarBodyBones)[]) {
      result[key] = bounded(raw[key], BODY_BONE_BOUNDS[key], result[key]);
    }
  }
  return result;
}

export function sanitizeProportions(raw?: unknown): SanitizedAvatarProportions {
  const result: ProportionControls = { ...DEFAULT_PROPORTIONS };
  if (isRecord(raw)) {
    for (const key of Object.keys(result) as (keyof ProportionControls)[]) {
      result[key] = bounded(raw[key], PROPORTION_BOUNDS[key], result[key]);
    }
  }
  return { ...result, bodyBones: sanitizeBodyBones(isRecord(raw) ? raw.bodyBones : undefined) };
}

export function sanitizeFaceFeatures(raw?: unknown): AvatarFaceFeatures {
  const result: AvatarFaceFeatures = { ...DEFAULT_FACE_FEATURES };
  if (isRecord(raw)) {
    if (isCanonicalFaceArchetype(raw.faceArchetype)) result.faceArchetype = raw.faceArchetype;
    if (isCanonicalEyeBrowVariant(raw.eyeBrowVariant)) result.eyeBrowVariant = raw.eyeBrowVariant;
    if (isCanonicalNoseVariant(raw.noseVariant)) result.noseVariant = raw.noseVariant;
    if (isCanonicalJawChinVariant(raw.jawChinVariant)) result.jawChinVariant = raw.jawChinVariant;
    if (isCanonicalLipVariant(raw.lipVariant)) result.lipVariant = raw.lipVariant;
  }
  return result;
}

export function sanitizeSkinDetails(raw?: unknown): AvatarSkinDetails {
  const result: AvatarSkinDetails = { ...DEFAULT_SKIN_DETAILS };
  if (isRecord(raw)) {
    if (isCanonicalSkinUndertone(raw.undertone)) result.undertone = raw.undertone;
    result.freckles = bounded(raw.freckles, [0, 1], result.freckles);
    if (typeof raw.lipTintHex === 'string' && HEX_COLOR_RE.test(raw.lipTintHex)) {
      result.lipTintHex = raw.lipTintHex;
    }
    result.lipTintStrength = bounded(raw.lipTintStrength, [0, 1], result.lipTintStrength);
    result.eyeAccentStrength = bounded(raw.eyeAccentStrength, [0, 1], result.eyeAccentStrength);
    result.blushStrength = bounded(raw.blushStrength, [0, 1], result.blushStrength);
    if (isCanonicalFacialMark(raw.facialMark)) result.facialMark = raw.facialMark;
  }
  return result;
}

function piecewiseUnitTraitWeight(value: number): number {
  const raw = value >= 0.45 ? (value - 0.45) / 0.55 : (value - 0.45) / 0.45;
  const clamped = Math.max(-1, Math.min(1, raw));
  return clamped === 0 ? 0 : clamped;
}

export interface ResolveBaseAssetOptions {
  /**
   * Controls modular base resolution when `recipe.heroAssetId` is omitted or set to the
   * legacy default (`protagonist-human`):
   * - `undefined` (default): explicit `bodyType` (`masculine` | `feminine`) resolves to
   *   `protagonist-masculine` / `protagonist-feminine`, while omitted `bodyType` falls
   *   back to `protagonist-human` for full backward compatibility.
   * - `true`: even recipes without an explicit `bodyType` resolve to the default modular
   *   base (`protagonist-masculine`).
   * - `false`: recipes without an explicit non-default `heroAssetId` stay on
   *   `protagonist-human`.
   */
  preferModularBases?: boolean;
}

/**
 * Resolve the canonical base asset ID for an AvatarRecipe.
 *
 * Precedence:
 * 1. An explicit non-default `recipe.heroAssetId` (any non-empty ID other than
 *    `protagonist-human`, e.g. `protagonist-feminine` or a custom hero ID) is returned as-is.
 * 2. When `preferModularBases !== false`, an explicit `bodyType` maps `feminine` ->
 *    `protagonist-feminine` and `masculine` -> `protagonist-masculine`.
 * 3. When `bodyType` is omitted, `preferModularBases: true` selects the default modular base
 *    (`protagonist-masculine`); otherwise this falls back to `protagonist-human`.
 */
export function resolveBaseAssetIdForRecipe(
  recipe: Pick<AvatarRecipe, 'heroAssetId' | 'bodyType'> = {},
  options: ResolveBaseAssetOptions = {},
): string {
  const explicitHero = typeof recipe.heroAssetId === 'string' ? recipe.heroAssetId.trim() : '';
  if (explicitHero.length > 0 && explicitHero !== DEFAULT_LEGACY_BASE_ASSET_ID) {
    return explicitHero;
  }
  if (options.preferModularBases === false) {
    return DEFAULT_LEGACY_BASE_ASSET_ID;
  }
  if (recipe.bodyType === 'feminine') {
    return CANONICAL_MODULAR_BASE_ASSET_IDS.feminine;
  }
  if (recipe.bodyType === 'masculine') {
    return CANONICAL_MODULAR_BASE_ASSET_IDS.masculine;
  }
  if (options.preferModularBases === true) {
    return CANONICAL_MODULAR_BASE_ASSET_IDS[DEFAULT_BODY_TYPE];
  }
  return DEFAULT_LEGACY_BASE_ASSET_ID;
}

export interface ModularTraitRecipeInput {
  readonly proportions?: Partial<AvatarProportions>;
  readonly faceFeatures?: Partial<AvatarFaceFeatures>;
}

/**
 * Convert AvatarRecipe proportions and curated faceFeatures into weights for all
 * 19 pre-authored modular sculpt traits:
 * - `build` in [-1, 1]: `build01` (or fallback `(muscle + weight) * 0.5`) piecewise-linear centered at 0.45.
 * - `age` in [0, 1]: `age01` (or fallback `(age - 0.15) / 0.70` clamped to [0, 1]).
 * - 17 curated face variants: one-hot `1` for each selected non-default variant, `0` for all others
 *   (default variants `balanced` / `neutral` / `straight` map to all `0`).
 */
export function modularTraitWeightsFromRecipe(
  recipe: ModularTraitRecipeInput = {},
): Record<ModularAvatarTraitId, number> {
  const rawProps = isRecord(recipe.proportions) ? recipe.proportions : undefined;
  const p = sanitizeProportions(rawProps);
  const hasBuild01 = typeof rawProps?.build01 === 'number' && Number.isFinite(rawProps.build01);
  const build01 = hasBuild01
    ? bounded(rawProps.build01, PROPORTION_BOUNDS.build01, DEFAULT_PROPORTIONS.build01)
    : (p.muscle + p.weight) * 0.5;
  const build = piecewiseUnitTraitWeight(build01);

  const hasAge01 = typeof rawProps?.age01 === 'number' && Number.isFinite(rawProps.age01);
  const hasAge = typeof rawProps?.age === 'number' && Number.isFinite(rawProps.age);
  const rawAge = hasAge01
    ? bounded(rawProps.age01, PROPORTION_BOUNDS.age01, DEFAULT_PROPORTIONS.age01)
    : hasAge
      ? Math.max(0, Math.min(1, (p.age - 0.15) / 0.70))
      : DEFAULT_PROPORTIONS.age01;
  const age = rawAge === 0 ? 0 : rawAge;

  const features = sanitizeFaceFeatures(recipe.faceFeatures);

  return {
    build,
    age,
    faceArchetype_angular: features.faceArchetype === 'angular' ? 1 : 0,
    faceArchetype_soft: features.faceArchetype === 'soft' ? 1 : 0,
    faceArchetype_sculpted: features.faceArchetype === 'sculpted' ? 1 : 0,
    faceArchetype_heroic: features.faceArchetype === 'heroic' ? 1 : 0,
    faceArchetype_delicate: features.faceArchetype === 'delicate' ? 1 : 0,
    eyeBrow_arched: features.eyeBrowVariant === 'arched' ? 1 : 0,
    eyeBrow_hooded: features.eyeBrowVariant === 'hooded' ? 1 : 0,
    eyeBrow_defined: features.eyeBrowVariant === 'defined' ? 1 : 0,
    nose_aquiline: features.noseVariant === 'aquiline' ? 1 : 0,
    nose_button: features.noseVariant === 'button' ? 1 : 0,
    nose_broad: features.noseVariant === 'broad' ? 1 : 0,
    jawChin_square: features.jawChinVariant === 'square' ? 1 : 0,
    jawChin_tapered: features.jawChinVariant === 'tapered' ? 1 : 0,
    jawChin_strong: features.jawChinVariant === 'strong' ? 1 : 0,
    lip_full: features.lipVariant === 'full' ? 1 : 0,
    lip_defined: features.lipVariant === 'defined' ? 1 : 0,
    lip_subtle: features.lipVariant === 'subtle' ? 1 : 0,
  };
}

/**
 * Automatically resolve either legacy 14-trait weights or modular 19-trait weights
 * for a recipe based on the trait names defined by a loaded F3DT basis.
 */
export function traitWeightsForBasis(
  recipe: ModularTraitRecipeInput,
  basisTraitNames: Iterable<string>,
): Record<AvatarTraitId, number> | Record<ModularAvatarTraitId, number> {
  for (const name of basisTraitNames) {
    if (isModularTraitId(name)) {
      return modularTraitWeightsFromRecipe(recipe);
    }
  }
  return traitWeightsFromProportions(recipe.proportions);
}

/**
 * Convert AvatarProportions slider values into signed [-1, 1] basis weights for all
 * 14 canonical static traits (piecewise-linear centered at 0.45 for muscle & weight).
 */
export function traitWeightsFromProportions(
  proportions: Partial<AvatarProportions> = {},
): Record<AvatarTraitId, number> {
  const p = sanitizeProportions(proportions);
  return {
    muscle: piecewiseUnitTraitWeight(p.muscle),
    weight: piecewiseUnitTraitWeight(p.weight),
    shoulderVolume: p.shoulderVolume || 0,
    hipVolume: p.hipVolume || 0,
    chestBuild: p.chestBuild || 0,
    agePosture: p.agePosture || 0,
    jawWidth: p.jawWidth || 0,
    chinLength: p.chinLength || 0,
    cheekFullness: p.cheekFullness || 0,
    noseBridge: p.noseBridge || 0,
    noseWidth: p.noseWidth || 0,
    browHeight: p.browHeight || 0,
    eyeTilt: p.eyeTilt || 0,
    lipFullness: p.lipFullness || 0,
  };
}

function requiredString(value: unknown, field: string): string {
  if (typeof value !== 'string' || value.length === 0) throw new TypeError(`Invalid avatar ${field}`);
  return value;
}

function color(value: unknown): string {
  if (typeof value !== 'string' || !HEX_COLOR_RE.test(value)) {
    throw new TypeError('Invalid avatar color');
  }
  return value;
}

function strictUnitNumber(value: unknown, field: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new TypeError(`Invalid avatar ${field}`);
  }
  if (value < 0 || value > 1) {
    throw new RangeError(`Avatar ${field} out of range [0, 1]`);
  }
  return value;
}

const OPTIONAL_PALETTE_KEYS = ['irisRimHex', 'suitSecondaryHex', 'metalTrimHex'] as const;
const OPTIONAL_WEARABLE_KEYS = [
  'tops',
  'bottoms',
  'suit',
  'outerwear',
  'gloves',
  'headAccessory',
  'faceAccessory',
  'backAccessory',
] as const;

const FACE_FEATURE_ALLOWED_KEYS: ReadonlySet<string> = new Set([
  'faceArchetype',
  'eyeBrowVariant',
  'noseVariant',
  'jawChinVariant',
  'lipVariant',
]);

const SKIN_DETAIL_ALLOWED_KEYS: ReadonlySet<string> = new Set([
  'undertone',
  'freckles',
  'lipTintHex',
  'lipTintStrength',
  'eyeAccentStrength',
  'blushStrength',
  'facialMark',
]);

function parseFaceFeaturesStrict(raw: unknown): AvatarFaceFeatures {
  if (!isRecord(raw)) {
    throw new TypeError('Invalid avatar faceFeatures');
  }
  for (const key of Object.keys(raw)) {
    if (!FACE_FEATURE_ALLOWED_KEYS.has(key)) {
      throw new TypeError(`Unexpected avatar faceFeatures property "${key}"`);
    }
  }
  const result: AvatarFaceFeatures = { ...DEFAULT_FACE_FEATURES };
  if (raw.faceArchetype !== undefined) {
    if (!isCanonicalFaceArchetype(raw.faceArchetype)) {
      throw new TypeError(`Invalid avatar faceArchetype "${String(raw.faceArchetype)}"`);
    }
    result.faceArchetype = raw.faceArchetype;
  }
  if (raw.eyeBrowVariant !== undefined) {
    if (!isCanonicalEyeBrowVariant(raw.eyeBrowVariant)) {
      throw new TypeError(`Invalid avatar eyeBrowVariant "${String(raw.eyeBrowVariant)}"`);
    }
    result.eyeBrowVariant = raw.eyeBrowVariant;
  }
  if (raw.noseVariant !== undefined) {
    if (!isCanonicalNoseVariant(raw.noseVariant)) {
      throw new TypeError(`Invalid avatar noseVariant "${String(raw.noseVariant)}"`);
    }
    result.noseVariant = raw.noseVariant;
  }
  if (raw.jawChinVariant !== undefined) {
    if (!isCanonicalJawChinVariant(raw.jawChinVariant)) {
      throw new TypeError(`Invalid avatar jawChinVariant "${String(raw.jawChinVariant)}"`);
    }
    result.jawChinVariant = raw.jawChinVariant;
  }
  if (raw.lipVariant !== undefined) {
    if (!isCanonicalLipVariant(raw.lipVariant)) {
      throw new TypeError(`Invalid avatar lipVariant "${String(raw.lipVariant)}"`);
    }
    result.lipVariant = raw.lipVariant;
  }
  return result;
}

function parseSkinDetailsStrict(raw: unknown): AvatarSkinDetails {
  if (!isRecord(raw)) {
    throw new TypeError('Invalid avatar skinDetails');
  }
  for (const key of Object.keys(raw)) {
    if (!SKIN_DETAIL_ALLOWED_KEYS.has(key)) {
      throw new TypeError(`Unexpected avatar skinDetails property "${key}"`);
    }
  }
  const result: AvatarSkinDetails = { ...DEFAULT_SKIN_DETAILS };
  if (raw.undertone !== undefined) {
    if (!isCanonicalSkinUndertone(raw.undertone)) {
      throw new TypeError(`Invalid avatar skinDetails.undertone "${String(raw.undertone)}"`);
    }
    result.undertone = raw.undertone;
  }
  if (raw.freckles !== undefined) {
    result.freckles = strictUnitNumber(raw.freckles, 'skinDetails.freckles');
  }
  if (raw.lipTintHex !== undefined) {
    result.lipTintHex = color(raw.lipTintHex);
  }
  if (raw.lipTintStrength !== undefined) {
    result.lipTintStrength = strictUnitNumber(raw.lipTintStrength, 'skinDetails.lipTintStrength');
  }
  if (raw.eyeAccentStrength !== undefined) {
    result.eyeAccentStrength = strictUnitNumber(raw.eyeAccentStrength, 'skinDetails.eyeAccentStrength');
  }
  if (raw.blushStrength !== undefined) {
    result.blushStrength = strictUnitNumber(raw.blushStrength, 'skinDetails.blushStrength');
  }
  if (raw.facialMark !== undefined) {
    if (!isCanonicalFacialMark(raw.facialMark)) {
      throw new TypeError(`Invalid avatar skinDetails.facialMark "${String(raw.facialMark)}"`);
    }
    result.facialMark = raw.facialMark;
  }
  return result;
}

/**
 * Strictly validate and return a detached v1.0.0 AvatarRecipe.
 * Rejects non-1.0.0 schema versions, non-canonical archetypes, and non-canonical hairstyle IDs.
 */
export function parseAvatarRecipe(raw: unknown): AvatarRecipe {
  if (!isRecord(raw) || raw.schemaVersion !== '1.0.0') {
    throw new TypeError('Unsupported avatar recipe schemaVersion');
  }
  const { baseArchetype, shaderMode, palette: p, wearables: w, bakedAsset: baked } = raw;
  if (baseArchetype !== CANONICAL_AVATAR_ARCHETYPE) {
    throw new TypeError('Invalid avatar baseArchetype');
  }
  if (shaderMode !== 'stylized-pbr' && shaderMode !== 'cel') {
    throw new TypeError('Invalid avatar shaderMode');
  }
  if (!isRecord(raw.proportions)) {
    throw new TypeError('Expected avatar proportions');
  }
  if (!isRecord(p) || !isRecord(w)) {
    throw new TypeError('Expected avatar palette and wearables');
  }

  const palette: AvatarPalette = {
    skinHex: color(p.skinHex),
    hairHex: color(p.hairHex),
    irisHex: color(p.irisHex),
    suitPrimaryHex: color(p.suitPrimaryHex),
    suitAccentHex: color(p.suitAccentHex),
  };
  for (const k of OPTIONAL_PALETTE_KEYS) {
    if (p[k] !== undefined) palette[k] = color(p[k]);
  }

  const hair = requiredString(w.hair, 'hair');
  if (!isCanonicalHairstyleId(hair)) {
    throw new TypeError(`Invalid avatar hairstyle "${hair}"`);
  }
  const wearables: AvatarWearables = {
    hair,
    undersuit: requiredString(w.undersuit, 'undersuit'),
    boots: requiredString(w.boots, 'boots'),
  };
  for (const k of OPTIONAL_WEARABLE_KEYS) {
    if (w[k] !== undefined) {
      wearables[k] = w[k] === null ? null : requiredString(w[k], k);
    }
  }
  if (w.visorOpacity !== undefined) {
    if (typeof w.visorOpacity !== 'number' || !Number.isFinite(w.visorOpacity)) {
      throw new TypeError('Invalid avatar visorOpacity');
    }
    wearables.visorOpacity = Math.max(VISOR_OPACITY_MIN, Math.min(VISOR_OPACITY_MAX, w.visorOpacity));
  }
  if (w.hairMode !== undefined) {
    if (!isCanonicalHairMode(w.hairMode)) {
      throw new TypeError(`Invalid avatar hairMode "${String(w.hairMode)}"`);
    }
    wearables.hairMode = w.hairMode;
  }

  const recipe: AvatarRecipe = {
    schemaVersion: '1.0.0',
    baseArchetype,
    shaderMode,
    proportions: sanitizeProportions(raw.proportions),
    palette,
    wearables,
    celStrength: bounded(raw.celStrength, [0, 1], 0),
  };

  if (raw.displayName !== undefined) {
    if (typeof raw.displayName !== 'string') throw new TypeError('Invalid avatar displayName');
    const name = raw.displayName;
    if (!name || [...name].length > 64) throw new RangeError('Invalid avatar displayName length');
    recipe.displayName = name;
  }
  if (raw.bodyType !== undefined) {
    if (!isCanonicalBodyType(raw.bodyType)) {
      throw new TypeError(`Invalid avatar bodyType "${String(raw.bodyType)}"`);
    }
    recipe.bodyType = raw.bodyType;
  }
  if (raw.presetId !== undefined) {
    if (typeof raw.presetId !== 'string') throw new TypeError('Invalid avatar presetId');
    const presetId = raw.presetId;
    if (!presetId || [...presetId].length > 64) {
      throw new RangeError('Invalid avatar presetId length');
    }
    recipe.presetId = presetId;
  }
  if (raw.heroAssetId !== undefined) {
    recipe.heroAssetId = requiredString(raw.heroAssetId, 'heroAssetId');
  }
  if (raw.faceFeatures !== undefined) {
    recipe.faceFeatures = parseFaceFeaturesStrict(raw.faceFeatures);
  }
  if (raw.skinDetails !== undefined) {
    recipe.skinDetails = parseSkinDetailsStrict(raw.skinDetails);
  }
  if (baked !== undefined) {
    if (!isRecord(baked)) throw new TypeError('Invalid avatar bakedAsset');
    const bakedAsset: AvatarBakedAsset = {};
    if (baked.recipeHash !== undefined) bakedAsset.recipeHash = requiredString(baked.recipeHash, 'recipeHash');
    if (baked.glbUrl !== undefined) bakedAsset.glbUrl = requiredString(baked.glbUrl, 'glbUrl');
    if (baked.tier !== undefined) {
      if (baked.tier !== 'desktop' && baked.tier !== 'mobile') throw new TypeError('Invalid bakedAsset tier');
      bakedAsset.tier = baked.tier;
    }
    recipe.bakedAsset = bakedAsset;
  }
  return recipe;
}

/**
 * Parse a persisted AvatarRecipe strictly, returning a detached clone of
 * `DEFAULT_AVATAR_RECIPE` when the stored row is invalid, stale, or corrupt.
 */
export function parseAvatarRecipeOrDefault(raw: unknown): AvatarRecipe {
  try {
    return parseAvatarRecipe(raw);
  } catch {
    return cloneAvatarRecipe(DEFAULT_AVATAR_RECIPE);
  }
}
