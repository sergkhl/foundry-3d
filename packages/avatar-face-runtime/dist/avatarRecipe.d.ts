/** Wire types, defaults, bounds, and strict v1.0.0 parsing for contracts/avatar-recipe.schema.json. */
export declare const CANONICAL_AVATAR_ARCHETYPE: 'hero_tripo_p2';
export type CanonicalAvatarArchetype = typeof CANONICAL_AVATAR_ARCHETYPE;
export type AvatarArchetype = CanonicalAvatarArchetype;
export type AvatarShaderMode = 'stylized-pbr' | 'cel';
/** Recommended stylization bounds shared across player studios (aligned with contracts/avatar-recipe.schema.json). */
export declare const AVATAR_CARTOON_MIN = 0.45;
export declare const AVATAR_CARTOON_MAX = 0.65;
export declare const CANONICAL_BODY_TYPES: readonly ["masculine", "feminine"];
export type AvatarBodyType = (typeof CANONICAL_BODY_TYPES)[number];
export declare const DEFAULT_BODY_TYPE: AvatarBodyType;
export declare const DEFAULT_LEGACY_BASE_ASSET_ID: 'protagonist-human';
export declare const CANONICAL_MODULAR_BASE_ASSET_IDS: Readonly<{
    readonly masculine: 'protagonist-masculine';
    readonly feminine: 'protagonist-feminine';
}>;
export type CanonicalModularBaseAssetId = (typeof CANONICAL_MODULAR_BASE_ASSET_IDS)[AvatarBodyType];
export declare const CANONICAL_FACE_ARCHETYPES: readonly ["balanced", "angular", "soft", "sculpted", "heroic", "delicate"];
export type AvatarFaceArchetype = (typeof CANONICAL_FACE_ARCHETYPES)[number];
export declare const CANONICAL_EYEBROW_VARIANTS: readonly ["neutral", "arched", "hooded", "defined"];
export type AvatarEyeBrowVariant = (typeof CANONICAL_EYEBROW_VARIANTS)[number];
export declare const CANONICAL_NOSE_VARIANTS: readonly ["straight", "aquiline", "button", "broad"];
export type AvatarNoseVariant = (typeof CANONICAL_NOSE_VARIANTS)[number];
export declare const CANONICAL_JAW_CHIN_VARIANTS: readonly ["balanced", "square", "tapered", "strong"];
export type AvatarJawChinVariant = (typeof CANONICAL_JAW_CHIN_VARIANTS)[number];
export declare const CANONICAL_LIP_VARIANTS: readonly ["balanced", "full", "defined", "subtle"];
export type AvatarLipVariant = (typeof CANONICAL_LIP_VARIANTS)[number];
export declare const CANONICAL_SKIN_UNDERTONES: readonly ["cool", "neutral", "warm"];
export type AvatarSkinUndertone = (typeof CANONICAL_SKIN_UNDERTONES)[number];
export declare const CANONICAL_FACIAL_MARKS: readonly ["none", "brow_scar", "cheek_scar", "nose_bridge_band"];
export type AvatarFacialMark = (typeof CANONICAL_FACIAL_MARKS)[number];
export declare const CANONICAL_HAIRSTYLE_IDS: readonly ["hair_swept_part", "hair_textured_crop", "hair_feathered_layers", "hair_bound_knot", "hair_curly_crown", "hair_coily_locs"];
export type CanonicalHairstyleId = (typeof CANONICAL_HAIRSTYLE_IDS)[number];
/** Electrochromic helmet visor opacity bounds (0.15 clear glass to 0.95 dark HUD). */
export declare const VISOR_OPACITY_MIN = 0.15;
export declare const VISOR_OPACITY_MAX = 0.95;
export declare const DEFAULT_VISOR_OPACITY = 0.25;
export declare const CANONICAL_HAIR_MODES: readonly ["tuck", "hide"];
export type AvatarHairMode = (typeof CANONICAL_HAIR_MODES)[number];
export declare const DEFAULT_HAIR_MODE: AvatarHairMode;
export declare const CANONICAL_HEAD_ACCESSORY_IDS: readonly ["goggles_forehead", "helmet_explorer"];
export type CanonicalHeadAccessoryId = (typeof CANONICAL_HEAD_ACCESSORY_IDS)[number];
export declare const BODY_TRAIT_IDS: readonly ["muscle", "weight", "shoulderVolume", "hipVolume", "chestBuild", "agePosture"];
export declare const FACE_TRAIT_IDS: readonly ["jawWidth", "chinLength", "cheekFullness", "noseBridge", "noseWidth", "browHeight", "eyeTilt", "lipFullness"];
export declare const CANONICAL_TRAIT_IDS: readonly ["muscle", "weight", "shoulderVolume", "hipVolume", "chestBuild", "agePosture", "jawWidth", "chinLength", "cheekFullness", "noseBridge", "noseWidth", "browHeight", "eyeTilt", "lipFullness"];
export type AvatarBodyTraitId = (typeof BODY_TRAIT_IDS)[number];
export type AvatarFaceTraitId = (typeof FACE_TRAIT_IDS)[number];
export type AvatarTraitId = (typeof CANONICAL_TRAIT_IDS)[number];
export declare function isCanonicalTraitId(value: unknown): value is AvatarTraitId;
export declare const MODULAR_BODY_TRAIT_IDS: readonly ["build", "age"];
export declare const MODULAR_FACE_TRAIT_IDS: readonly ["faceArchetype_angular", "faceArchetype_soft", "faceArchetype_sculpted", "faceArchetype_heroic", "faceArchetype_delicate", "eyeBrow_arched", "eyeBrow_hooded", "eyeBrow_defined", "nose_aquiline", "nose_button", "nose_broad", "jawChin_square", "jawChin_tapered", "jawChin_strong", "lip_full", "lip_defined", "lip_subtle"];
export declare const MODULAR_TRAIT_IDS: readonly ["build", "age", "faceArchetype_angular", "faceArchetype_soft", "faceArchetype_sculpted", "faceArchetype_heroic", "faceArchetype_delicate", "eyeBrow_arched", "eyeBrow_hooded", "eyeBrow_defined", "nose_aquiline", "nose_button", "nose_broad", "jawChin_square", "jawChin_tapered", "jawChin_strong", "lip_full", "lip_defined", "lip_subtle"];
export type ModularAvatarBodyTraitId = (typeof MODULAR_BODY_TRAIT_IDS)[number];
export type ModularAvatarFaceTraitId = (typeof MODULAR_FACE_TRAIT_IDS)[number];
export type ModularAvatarTraitId = (typeof MODULAR_TRAIT_IDS)[number];
export type AnyAvatarTraitId = AvatarTraitId | ModularAvatarTraitId;
export declare function isModularTraitId(value: unknown): value is ModularAvatarTraitId;
export declare function isAnyTraitId(value: unknown): value is AnyAvatarTraitId;
export declare function isCanonicalHairstyleId(value: unknown): value is CanonicalHairstyleId;
export declare function isCanonicalHairMode(value: unknown): value is AvatarHairMode;
export declare function isCanonicalHeadAccessoryId(value: unknown): value is CanonicalHeadAccessoryId;
export declare function isCanonicalBodyType(value: unknown): value is AvatarBodyType;
export declare function isCanonicalFaceArchetype(value: unknown): value is AvatarFaceArchetype;
export declare function isCanonicalEyeBrowVariant(value: unknown): value is AvatarEyeBrowVariant;
export declare function isCanonicalNoseVariant(value: unknown): value is AvatarNoseVariant;
export declare function isCanonicalJawChinVariant(value: unknown): value is AvatarJawChinVariant;
export declare function isCanonicalLipVariant(value: unknown): value is AvatarLipVariant;
export declare function isCanonicalSkinUndertone(value: unknown): value is AvatarSkinUndertone;
export declare function isCanonicalFacialMark(value: unknown): value is AvatarFacialMark;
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
type Bounds<T> = {
    readonly [K in keyof T]: readonly [number, number];
};
export type SanitizedAvatarProportions = ProportionControls & {
    bodyBones: AvatarBodyBones;
};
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
export declare const DEFAULT_FACE_FEATURES: Readonly<AvatarFaceFeatures>;
export declare const DEFAULT_SKIN_DETAILS: Readonly<AvatarSkinDetails>;
export declare const DEFAULT_BODY_BONES: Readonly<AvatarBodyBones>;
export declare const BODY_BONE_BOUNDS: Readonly<Bounds<AvatarBodyBones>>;
export declare const DEFAULT_PROPORTIONS: Readonly<ProportionControls>;
export declare const PROPORTION_BOUNDS: Readonly<Bounds<ProportionControls>>;
export declare const DEFAULT_AVATAR_RECIPE: AvatarRecipe;
export declare function cloneAvatarRecipe<T extends AvatarRecipe>(recipe: T): T;
/** Deterministic canonical JSON excluding bakedAsset (matches ComputeFabric recipeHash input). */
export declare function canonicalAvatarRecipeJson(recipe: AvatarRecipe): string;
export declare function sanitizeBodyBones(raw?: unknown): AvatarBodyBones;
export declare function sanitizeProportions(raw?: unknown): SanitizedAvatarProportions;
export declare function sanitizeFaceFeatures(raw?: unknown): AvatarFaceFeatures;
export declare function sanitizeSkinDetails(raw?: unknown): AvatarSkinDetails;
export interface ResolveBaseAssetOptions {
    /**
     * Controls modular base resolution when `recipe.heroAssetId` is omitted or set to the
     * legacy default (`protagonist-human`):
     * - `true` / `undefined` (default): maps `bodyType: 'feminine'` -> `protagonist-feminine`
     *   and `bodyType: 'masculine'` or omitted `bodyType` -> `protagonist-masculine`.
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
 * 2. When `preferModularBases === false`, returns `protagonist-human`.
 * 3. Otherwise (default `preferModularBases: true`), maps `bodyType: 'feminine'` ->
 *    `protagonist-feminine` and `masculine` / omitted `bodyType` -> `protagonist-masculine`.
 */
export declare function resolveBaseAssetIdForRecipe(recipe?: Pick<AvatarRecipe, 'heroAssetId' | 'bodyType'>, options?: ResolveBaseAssetOptions): string;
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
export declare function modularTraitWeightsFromRecipe(recipe?: ModularTraitRecipeInput): Record<ModularAvatarTraitId, number>;
/**
 * Automatically resolve either legacy 14-trait weights or modular 19-trait weights
 * for a recipe based on the trait names defined by a loaded F3DT basis.
 */
export declare function traitWeightsForBasis(recipe: ModularTraitRecipeInput, basisTraitNames: Iterable<string>): Record<AvatarTraitId, number> | Record<ModularAvatarTraitId, number>;
/**
 * Convert AvatarProportions slider values into signed [-1, 1] basis weights for all
 * 14 canonical static traits (piecewise-linear centered at 0.45 for muscle & weight).
 */
export declare function traitWeightsFromProportions(proportions?: Partial<AvatarProportions>): Record<AvatarTraitId, number>;
/**
 * Strictly validate and return a detached v1.0.0 AvatarRecipe.
 * Rejects non-1.0.0 schema versions, non-canonical archetypes, and non-canonical hairstyle IDs.
 */
export declare function parseAvatarRecipe(raw: unknown): AvatarRecipe;
/**
 * Parse a persisted AvatarRecipe strictly, returning a detached clone of
 * `DEFAULT_AVATAR_RECIPE` when the stored row is invalid, stale, or corrupt.
 */
export declare function parseAvatarRecipeOrDefault(raw: unknown): AvatarRecipe;
export {};
