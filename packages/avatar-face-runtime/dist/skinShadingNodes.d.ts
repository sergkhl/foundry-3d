import { DataTexture, Vector4, type Node, type Texture } from 'three/webgpu';
import type { AvatarFacialMark, AvatarSkinUndertone } from './avatarRecipe.ts';
export declare const PRE_INTEGRATED_SKIN_LUT_SIZE = 64;
export declare const PRE_INTEGRATED_SKIN_MIN_RADIUS_MM = 2.5;
/** Hard runtime cap on Explorer cosmetic/scar decal mip-0 resolution (<= 88 KiB 8bpp resident VRAM). */
export declare const COSMETIC_DECAL_MAX_SIZE = 256;
export declare const COSMETIC_DECAL_MAX_RESIDENT_VRAM_BYTES: number;
/** Compute conservative 8bpp block-compressed (UASTC/BC7/ASTC-4x4) GPU resident mip-chain VRAM in bytes. */
export declare function computeKtx2ResidentBlock8bppBytes(width: number, height: number, levels?: number): number;
/**
 * Strip oversized top mip level(s) from a raw KTX2 buffer (e.g. 512px -> 256px) without
 * recompression so GPU uploads stay <= 256px and <= 88 KiB resident VRAM (8bpp full mip chain).
 * Returns the original Uint8Array unchanged when already within maxSize.
 */
export declare function capCosmeticDecalKtx2Bytes(bytes: Uint8Array, maxSize?: number): Uint8Array;
/**
 * Enforce the <= 256px mip-0 cosmetic decal cap in place (zero texture.clone(), zero duplicate GPU textures)
 * so Explorer stays <= 88 KiB resident VRAM even when callers pass a full 512px KTX2Loader CompressedTexture.
 */
export declare function enforceCosmeticDecalMaxSize<T extends Texture>(map: T, maxSize?: number): T;
/** Signed undertone scalar: cool (-1), neutral (0), warm (+1). */
export declare const SKIN_UNDERTONE_VALUE: Readonly<Record<AvatarSkinUndertone, number>>;
/** Shader uniform index for single-draw facial mark UV-box gating. */
export declare const FACIAL_MARK_INDEX: Readonly<Record<AvatarFacialMark, number>>;
export interface FacialMarkUvBox {
    readonly index: 1 | 2 | 3;
    readonly uMin: number;
    readonly uMax: number;
    readonly vMin: number;
    readonly vMax: number;
}
/**
 * Locked disjoint glTF UV boxes for the three facial marks packed into Channel A
 * of the 512px linear-UASTC RGBA cosmeticDecalMap (synchronized with asset baking).
 */
export declare const FACIAL_MARK_UV_BOXES: Readonly<Record<Exclude<AvatarFacialMark, 'none'>, FacialMarkUvBox>>;
/**
 * Default UV offset (0, 44 / 512 = 0.0859375) applied when sampling and box-gating
 * Explorer cosmeticDecalMap Channel A marks while preserving RGB coordinates.
 */
export declare const DEFAULT_FACIAL_MARK_UV_OFFSET: readonly [number, number];
/** RGBA channel packing order for 128x128 wrinkle maps. */
export type WrinkleChannelOrder = 'explorer' | 'portrait';
/** Explorer head_wrinkle.ktx2 RGBA channel order: R=forehead, G=glabella, B=crowsFeet, A=nasolabial. */
export declare const EXPLORER_WRINKLE_CHANNELS: readonly ["forehead", "glabella", "crowsFeet", "nasolabial"];
/** Portrait bust ARKit wrinkle RGBA channel order: R=nasolabial, G=glabella, B=forehead, A=crowsFeet. */
export declare const PORTRAIT_WRINKLE_CHANNELS: readonly ["nasolabial", "glabella", "forehead", "crowsFeet"];
/** Resolve a channel order identifier or manifest wrinkleChannels array into 'explorer' | 'portrait'. */
export declare function resolveWrinkleChannelOrder(orderOrChannels?: WrinkleChannelOrder | readonly string[] | null, fallback?: WrinkleChannelOrder): WrinkleChannelOrder;
/** Resolve an undertone name or signed scalar into [-1, 1]. */
export declare function resolveSkinUndertoneValue(undertone?: AvatarSkinUndertone | number | null): number;
/** Resolve a canonical facial mark ID or numeric index into 0 | 1 | 2 | 3. */
export declare function resolveFacialMarkIndex(mark?: AvatarFacialMark | number | null): 0 | 1 | 2 | 3;
/** Penner / FaceWorks ring integral. Stores the full linear response, with no albedo baked in. */
export declare function createPreIntegratedSkinLutTexture(): DataTexture;
/**
 * Shared 64x64 Penner/FaceWorks pre-integrated RGB curvature SSS LUT singleton.
 * Reused directly by both RealisticSkinMaterial and AvatarMaterial (0 duplicate LUT textures).
 */
export declare function getSharedPreIntegratedSkinLutTexture(): DataTexture;
/** Screen-space geometric curvature estimate (1/m scaled to LUT range), independent of camera distance. */
export declare function computeSkinCurvature(wrap: Node<'float'>): Node<'float'>;
/** Sample the level-0 pre-integrated Penner RGB curvature LUT at texel-center endpoints. */
export declare function samplePreIntegratedSkinLut(lutMap: Texture, nl: Node<'float'>, curvature: Node<'float'>): Node<'vec3'>;
/** Reoriented Normal Mapping (RNM): rotate tangent-space detail by shortest rotation from +Z to base. */
export declare function reorientTangentNormal(base: Node<'vec3'>, detail: Node<'vec3'>): Node<'vec3'>;
export interface MicroPoreDetailInput {
    /** Linear 128x128 or 256x256 RGBA tile (RG=tangent XY, B=cavity AO, A=roughness variance). Null skips sampling. */
    microPoreMap: Texture | null | undefined;
    tiling: Node<'float'>;
    strength: Node<'float'>;
    baseTangent: Node<'vec3'>;
    /** Optional [0, 1] head-UV zone mask excluding lips, eyelids, or non-skin surfaces. */
    zoneMask?: Node<'float'> | null;
    /** Optional cavity strength multiplier for channel B AO (default 1). */
    cavityStrength?: Node<'float'> | null;
}
export interface MicroPoreDetailResult {
    readonly tangent: Node<'vec3'>;
    readonly aoFactor: Node<'float'>;
    readonly roughnessDelta: Node<'float'>;
    readonly active: boolean;
}
/**
 * Sample a tiled RNM micro-pore detail map with unwrapped dFdx/dFdy gradients and
 * Nyquist fwidth fade. Produces zero texture lookups when microPoreMap is null.
 */
export declare function sampleMicroPoreDetail(input: MicroPoreDetailInput): MicroPoreDetailResult;
export interface WrinkleDetailInput {
    /** Linear 128x128 RGBA wrinkle crease masks (R=nasolabial, G=glabella, B=forehead, A=crowsFeet). */
    wrinkleMap: Texture | null | undefined;
    weights: Node<'vec4'>;
    strength: Node<'float'>;
    baseTangent: Node<'vec3'>;
    /** Optional signed half-difference per channel for asymmetric left/right poses. */
    asymmetry?: Node<'vec4'> | null;
}
export interface WrinkleDetailResult {
    readonly tangent: Node<'vec3'>;
    readonly aoFactor: Node<'float'>;
    readonly roughnessDelta: Node<'float'>;
    readonly creaseShade: Node<'float'> | null;
    readonly active: boolean;
}
/**
 * Sample a 128x128 RGBA wrinkle crease atlas driven by 4-channel expression/age weights,
 * computing RNM finite-difference normal tilt, crease AO, roughness lift, and diffuse crease shading.
 */
export declare function sampleWrinkleDetail(input: WrinkleDetailInput): WrinkleDetailResult;
export interface UndertoneAndMelaninSkinInput {
    baseRgb: Node<'vec3'>;
    skinColor: Node<'vec3'>;
    skinReferenceColor: Node<'vec3'>;
    /** Signed undertone shift: -1 = cool, 0 = neutral, +1 = warm. */
    undertone: Node<'float'>;
}
export interface UndertoneAndMelaninSkinResult {
    readonly skinRgb: Node<'vec3'>;
    /** Normalized melanin richness [0 = very fair, 1 = deep]. */
    readonly melanin: Node<'float'>;
    readonly targetLuma: Node<'float'>;
}
/** Apply cool (-1), neutral (0), or warm (+1) undertone color balance to linear skin RGB. */
export declare function applySkinUndertoneShift(rgb: Node<'vec3'>, undertone: Node<'float'>): Node<'vec3'>;
/**
 * Upgrade head-skin-iris complexion blending with Cool/Neutral/Warm undertone shift
 * and melanin-aware blush/AO calibration across the full skin-tone range (preventing
 * washed-out highlights on light skin or muddy-grey crevices on deep skin).
 */
export declare function evaluateUndertoneAndMelaninSkin(input: UndertoneAndMelaninSkinInput): UndertoneAndMelaninSkinResult;
export interface CosmeticAndScarDecalInput {
    /** Single 512px linear-UASTC RGBA decal mask (R=lips, G=eye accent, B=blush/freckles, A=disjoint UV-box marks). */
    cosmeticDecalMap: Texture | null | undefined;
    albedoRgb: Node<'vec3'>;
    skinMask: Node<'float'>;
    melanin: Node<'float'>;
    lipTintColor: Node<'vec3'>;
    lipTintStrength: Node<'float'>;
    eyeAccentStrength: Node<'float'>;
    blushStrength: Node<'float'>;
    freckles: Node<'float'>;
    facialMarkIndex: Node<'float'>;
    /** Optional UV offset applied exclusively to Channel A mark sampling & UV-box gating (e.g. (0, 44 / 512)). */
    facialMarkUvOffset?: Node<'vec2'> | null;
}
export interface CosmeticAndScarDecalResult {
    readonly albedoRgb: Node<'vec3'>;
    readonly roughnessDelta: Node<'float'>;
    readonly aoFactor: Node<'float'>;
    readonly sssMultiplier: Node<'float'>;
    readonly scarNormalTilt: Node<'vec3'> | null;
    readonly lipMask: Node<'float'>;
    readonly eyeAccentMask: Node<'float'>;
    readonly scarMask: Node<'float'>;
    readonly bandMask: Node<'float'>;
    readonly active: boolean;
}
/**
 * Blend the single-draw 512px linear-UASTC RGBA cosmeticDecalMap directly into skin albedo,
 * roughness, normal tilt, and SSS mask with 0 extra draw calls.
 * RGB channels (lips, eye accent, blush/freckles) sample at original uv(); Channel A
 * samples and box-gates at uv() + facialMarkUvOffset when provided.
 */
export declare function applyCosmeticAndScarDecal(input: CosmeticAndScarDecalInput): CosmeticAndScarDecalResult;
export type ArkitWeightsInput = Readonly<Partial<Record<string, number>>> | ArrayLike<number> | null | undefined;
export interface ComputeWrinkleWeightsOptions {
    /** Target RGBA channel packing order ('explorer' default: forehead/glabella/crowsFeet/nasolabial; 'portrait': nasolabial/glabella/forehead/crowsFeet). */
    readonly channelOrder?: WrinkleChannelOrder;
    /** Optional morphTargetDictionary for array-like influence inputs. */
    readonly dictionary?: Readonly<Record<string, number>>;
}
/**
 * Pure CPU helper combining ARKit facial expression channels (`browInnerUp`,
 * `browDownLeft/Right`, `eyeSquintLeft/Right`, `mouthSmileLeft/Right`, plus secondary
 * cheek/brow/nose channels) with the `age01` macro into 4-channel `wrinkleMap` weights:
 * - `'explorer'` (default, matching head_wrinkle.ktx2): `(R=forehead, G=glabella, B=crowsFeet, A=nasolabial)`
 * - `'portrait'` (RealisticSkinMaterial bust maps): `(R=nasolabial, G=glabella, B=forehead, A=crowsFeet)`
 */
export declare function computeWrinkleWeightsFromArkitAndAge(arkitWeights?: ArkitWeightsInput, age01?: number, outVec4?: Vector4, optionsOrDict?: WrinkleChannelOrder | ComputeWrinkleWeightsOptions | Readonly<Record<string, number>>): Vector4;
