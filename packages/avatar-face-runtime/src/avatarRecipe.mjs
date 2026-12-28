/** Wire defaults, bounds, and canonical migration for contracts/avatar-recipe.schema.json. */
export const CANONICAL_AVATAR_ARCHETYPE = 'hero_tripo_p2';

/** Recommended stylization bounds shared across player studios (aligned with contracts/avatar-recipe.schema.json). */
export const AVATAR_CARTOON_MIN = 0.45;
export const AVATAR_CARTOON_MAX = 0.65;

export const CANONICAL_HAIRSTYLE_IDS = Object.freeze([
  'hair_swept_part',
  'hair_textured_crop',
  'hair_feathered_layers',
  'hair_bound_knot',
]);

export const LEGACY_HAIRSTYLE_MIGRATION = Object.freeze({
  hair_explorer_crop: 'hair_textured_crop',
  hair_short_crop: 'hair_textured_crop',
  hair_swept_hero_cards: 'hair_swept_part',
  hair_side_part: 'hair_swept_part',
  hair_windswept_bob: 'hair_feathered_layers',
});

export function migrateHairstyleId(id) {
  return LEGACY_HAIRSTYLE_MIGRATION[id] ?? id;
}

export function migrateAvatarArchetype(archetype) {
  return archetype === 'mpfb2_anny_hm08' ? CANONICAL_AVATAR_ARCHETYPE : archetype;
}

export const DEFAULT_BODY_BONES = Object.freeze({
  shoulderWidth: 1, waistWidth: 1, hipWidth: 1, torsoLength: 1, legLength: 1, armLength: 1, limbThickness: 1,
});
export const BODY_BONE_BOUNDS = Object.freeze({
  shoulderWidth: [0.82, 1.22], waistWidth: [0.78, 1.25], hipWidth: [0.82, 1.25],
  torsoLength: [0.88, 1.14], legLength: [0.88, 1.14], armLength: [0.88, 1.14], limbThickness: [0.82, 1.24],
});

export const DEFAULT_PROPORTIONS = Object.freeze({
  cartoon01: 0.55, heightM: 1.74, gender: 0.5, age: 0.32, muscle: 0.45, weight: 0.45,
  headScale: 1.04, eyeScale: 1.12, jawWidth: 0, noseBridge: 0, browHeight: 0,
});
export const PROPORTION_BOUNDS = Object.freeze({
  cartoon01: [0, 1], heightM: [1.45, 2], gender: [0, 1], age: [0.15, 0.85], muscle: [0, 1], weight: [0, 1],
  headScale: [0.85, 1.25], eyeScale: [0.85, 1.35], jawWidth: [-1, 1], noseBridge: [-1, 1], browHeight: [-1, 1],
});

export const DEFAULT_AVATAR_RECIPE = {
  schemaVersion: '1.1.0',
  displayName: 'Dome Explorer',
  baseArchetype: CANONICAL_AVATAR_ARCHETYPE,
  heroAssetId: 'protagonist-human-v1',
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
  },
};

export function cloneAvatarRecipe(recipe) {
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

function sortKeysDeep(value) {
  if (Array.isArray(value)) return value.map(sortKeysDeep);
  if (value && typeof value === 'object') {
    const out = {};
    for (const key of Object.keys(value).sort()) {
      const v = value[key];
      if (v !== undefined) out[key] = sortKeysDeep(v);
    }
    return out;
  }
  return value;
}

/** Deterministic canonical JSON excluding bakedAsset (matches ComputeFabric recipeHash input). */
export function canonicalAvatarRecipeJson(recipe) {
  const { bakedAsset: _ignored, ...rest } = recipe;
  return JSON.stringify(sortKeysDeep(rest));
}

function record(value) {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function bounded(value, [min, max], fallback) {
  return typeof value === 'number' && Number.isFinite(value) ? Math.max(min, Math.min(max, value)) : fallback;
}

export function sanitizeBodyBones(raw) {
  const result = { ...DEFAULT_BODY_BONES };
  if (record(raw)) {
    for (const key of Object.keys(result)) {
      result[key] = bounded(raw[key], BODY_BONE_BOUNDS[key], result[key]);
    }
  }
  return result;
}

export function sanitizeProportions(raw) {
  const result = { ...DEFAULT_PROPORTIONS };
  if (record(raw)) {
    for (const key of Object.keys(result)) {
      result[key] = bounded(raw[key], PROPORTION_BOUNDS[key], result[key]);
    }
  }
  return { ...result, bodyBones: sanitizeBodyBones(record(raw) ? raw.bodyBones : undefined) };
}

function requiredString(value, field) {
  if (typeof value !== 'string') throw new TypeError('Invalid avatar ' + field);
  return value;
}

function color(value) {
  if (typeof value !== 'string' || !/^#[0-9a-fA-F]{6}$/.test(value)) throw new TypeError('Invalid avatar color');
  return value;
}

/**
 * Return a detached, normalized v1.1.0 recipe:
 * - Upgrades schemaVersion '1.0.0' -> '1.1.0'
 * - Migrates legacy baseArchetype 'mpfb2_anny_hm08' -> 'hero_tripo_p2'
 * - Migrates legacy hairstyle IDs to the 4 canonical IDs
 * - Populates missing proportions and bodyBones defaults within contract bounds
 */
export function migrateAvatarRecipe(raw) {
  if (!record(raw) || (raw.schemaVersion !== '1.0.0' && raw.schemaVersion !== '1.1.0')) {
    throw new TypeError('Unsupported avatar recipe schemaVersion');
  }
  const { baseArchetype, shaderMode, palette: p, wearables: w, bakedAsset: baked } = raw;
  if (baseArchetype !== 'mpfb2_anny_hm08' && baseArchetype !== 'hero_tripo_p2') {
    throw new TypeError('Invalid avatar baseArchetype');
  }
  if (shaderMode !== 'stylized-pbr' && shaderMode !== 'cel') throw new TypeError('Invalid avatar shaderMode');
  if (!record(p) || !record(w)) throw new TypeError('Expected avatar palette and wearables');
  const palette = {
    skinHex: color(p.skinHex), hairHex: color(p.hairHex), irisHex: color(p.irisHex),
    suitPrimaryHex: color(p.suitPrimaryHex), suitAccentHex: color(p.suitAccentHex),
  };
  for (const k of ['irisRimHex', 'suitSecondaryHex', 'metalTrimHex']) {
    if (p[k] !== undefined) palette[k] = color(p[k]);
  }
  const wearables = {
    hair: migrateHairstyleId(requiredString(w.hair, 'hair')),
    undersuit: requiredString(w.undersuit, 'undersuit'),
    boots: requiredString(w.boots, 'boots'),
  };
  for (const k of ['outerwear', 'gloves', 'headAccessory', 'faceAccessory', 'backAccessory']) {
    if (w[k] !== undefined) wearables[k] = w[k] === null ? null : requiredString(w[k], k);
  }
  const recipe = {
    schemaVersion: '1.1.0',
    baseArchetype: migrateAvatarArchetype(baseArchetype),
    shaderMode,
    proportions: sanitizeProportions(raw.proportions),
    palette,
    wearables,
    celStrength: bounded(raw.celStrength, [0, 1], 0),
  };
  if (raw.displayName !== undefined) {
    const name = requiredString(raw.displayName, 'displayName');
    if (!name || [...name].length > 64) throw new RangeError('Invalid avatar displayName length');
    recipe.displayName = name;
  }
  if (raw.heroAssetId !== undefined) recipe.heroAssetId = requiredString(raw.heroAssetId, 'heroAssetId');
  if (baked !== undefined) {
    if (!record(baked)) throw new TypeError('Invalid avatar bakedAsset');
    recipe.bakedAsset = {};
    for (const k of ['recipeHash', 'glbUrl']) {
      if (baked[k] !== undefined) recipe.bakedAsset[k] = requiredString(baked[k], k);
    }
    if (baked.tier !== undefined) {
      if (baked.tier !== 'desktop' && baked.tier !== 'mobile') throw new TypeError('Invalid bakedAsset tier');
      recipe.bakedAsset.tier = baked.tier;
    }
  }
  return recipe;
}
