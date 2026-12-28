/** Wire types, defaults, and canonical migration for contracts/avatar-recipe.schema.json. */
export declare const CANONICAL_AVATAR_ARCHETYPE = 'hero_tripo_p2';
export type CanonicalAvatarArchetype = typeof CANONICAL_AVATAR_ARCHETYPE;
export type LegacyAvatarArchetype = 'mpfb2_anny_hm08';
export type AvatarArchetype = CanonicalAvatarArchetype | LegacyAvatarArchetype;
export type AvatarRecipeShaderMode = 'stylized-pbr' | 'cel';

export declare const AVATAR_CARTOON_MIN = 0.45;
export declare const AVATAR_CARTOON_MAX = 0.65;

export declare const CANONICAL_HAIRSTYLE_IDS: readonly [
  'hair_swept_part',
  'hair_textured_crop',
  'hair_feathered_layers',
  'hair_bound_knot',
];
export type CanonicalHairstyleId = (typeof CANONICAL_HAIRSTYLE_IDS)[number];

export declare const LEGACY_HAIRSTYLE_MIGRATION: Readonly<Record<string, CanonicalHairstyleId>>;

export declare function migrateHairstyleId(id: string): string;
export declare function migrateAvatarArchetype(archetype: AvatarArchetype): CanonicalAvatarArchetype;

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
  jawWidth?: number;
  noseBridge?: number;
  browHeight?: number;
  bodyBones?: Partial<AvatarBodyBones>;
}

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
  hair: string;
  undersuit: string;
  boots: string;
  outerwear?: string | null;
  gloves?: string | null;
  headAccessory?: string | null;
  faceAccessory?: string | null;
  backAccessory?: string | null;
}

export interface AvatarBakedAsset {
  recipeHash?: string;
  glbUrl?: string;
  tier?: 'desktop' | 'mobile';
}

interface RecipeFields {
  displayName?: string;
  baseArchetype: AvatarArchetype;
  heroAssetId?: string;
  shaderMode: AvatarRecipeShaderMode;
  celStrength?: number;
  proportions: AvatarProportions;
  palette: AvatarPalette;
  wearables: AvatarWearables;
  bakedAsset?: AvatarBakedAsset;
}

export interface AvatarRecipeV1_0 extends RecipeFields { schemaVersion: '1.0.0' }
export interface AvatarRecipeV1_1 extends RecipeFields { schemaVersion: '1.1.0' }
export type AvatarRecipe = AvatarRecipeV1_0 | AvatarRecipeV1_1;

type Controls = Required<Omit<AvatarProportions, 'bodyBones'>>;
type Bounds<T> = { readonly [K in keyof T]: readonly [number, number] };
export type SanitizedAvatarProportions = Controls & { bodyBones: AvatarBodyBones };

export interface NormalizedAvatarRecipe extends AvatarRecipeV1_1 {
  baseArchetype: CanonicalAvatarArchetype;
  celStrength: number;
  proportions: SanitizedAvatarProportions;
}

export declare const DEFAULT_BODY_BONES: Readonly<AvatarBodyBones>;
export declare const BODY_BONE_BOUNDS: Readonly<Bounds<AvatarBodyBones>>;
export declare const DEFAULT_PROPORTIONS: Readonly<Controls>;
export declare const PROPORTION_BOUNDS: Readonly<Bounds<Controls>>;
export declare const DEFAULT_AVATAR_RECIPE: NormalizedAvatarRecipe;

export declare function cloneAvatarRecipe<T extends AvatarRecipe>(recipe: T): T;
export declare function canonicalAvatarRecipeJson(recipe: AvatarRecipe): string;
export declare function sanitizeBodyBones(raw?: unknown): AvatarBodyBones;
export declare function sanitizeProportions(raw?: unknown): SanitizedAvatarProportions;
export declare function migrateAvatarRecipe(raw: unknown): NormalizedAvatarRecipe;
