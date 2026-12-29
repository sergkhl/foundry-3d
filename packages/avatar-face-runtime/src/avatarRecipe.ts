/** Wire types, defaults, bounds, and strict v1.0.0 parsing for contracts/avatar-recipe.schema.json. */

export const CANONICAL_AVATAR_ARCHETYPE = 'hero_tripo_p2' as const;
export type CanonicalAvatarArchetype = typeof CANONICAL_AVATAR_ARCHETYPE;
export type AvatarArchetype = CanonicalAvatarArchetype;
export type AvatarShaderMode = 'stylized-pbr' | 'cel';

/** Recommended stylization bounds shared across player studios (aligned with contracts/avatar-recipe.schema.json). */
export const AVATAR_CARTOON_MIN = 0.45;
export const AVATAR_CARTOON_MAX = 0.65;

export const CANONICAL_HAIRSTYLE_IDS = Object.freeze([
  'hair_swept_part',
  'hair_textured_crop',
  'hair_feathered_layers',
  'hair_bound_knot',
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
  baseArchetype: AvatarArchetype;
  heroAssetId?: string;
  shaderMode: AvatarShaderMode;
  celStrength: number;
  proportions: SanitizedAvatarProportions;
  palette: AvatarPalette;
  wearables: AvatarWearables;
  bakedAsset?: AvatarBakedAsset;
}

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

function piecewiseUnitTraitWeight(value: number): number {
  const raw = value >= 0.45 ? (value - 0.45) / 0.55 : (value - 0.45) / 0.45;
  const clamped = Math.max(-1, Math.min(1, raw));
  return clamped === 0 ? 0 : clamped;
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
  if (typeof value !== 'string' || !/^#[0-9a-fA-F]{6}$/.test(value)) {
    throw new TypeError('Invalid avatar color');
  }
  return value;
}

const OPTIONAL_PALETTE_KEYS = ['irisRimHex', 'suitSecondaryHex', 'metalTrimHex'] as const;
const OPTIONAL_WEARABLE_KEYS = ['outerwear', 'gloves', 'headAccessory', 'faceAccessory', 'backAccessory'] as const;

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
  if (raw.heroAssetId !== undefined) {
    recipe.heroAssetId = requiredString(raw.heroAssetId, 'heroAssetId');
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
