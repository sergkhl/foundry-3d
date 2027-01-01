import {
  ClampToEdgeWrapping, CompressedTexture, DataTexture, LinearFilter, LinearSRGBColorSpace, RGBAFormat,
  UnsignedByteType, Vector4,
  type Node, type Texture,
} from 'three/webgpu';
import {
  dot, float, floor, fract, mix, normalViewGeometry, positionGeometry, positionView, sin, smoothstep,
  texture, textureSize, uv, vec2, vec3, vec4,
} from 'three/tsl';
import { ARKIT_INDEX, clamp01 } from './arkitNames.ts';
import type { AvatarFacialMark, AvatarSkinUndertone } from './avatarRecipe.ts';

export const PRE_INTEGRATED_SKIN_LUT_SIZE = 64;
export const PRE_INTEGRATED_SKIN_MIN_RADIUS_MM = 2.5;

/** Hard runtime cap on Explorer cosmetic/scar decal mip-0 resolution (<= 88 KiB 8bpp resident VRAM). */
export const COSMETIC_DECAL_MAX_SIZE = 256;
export const COSMETIC_DECAL_MAX_RESIDENT_VRAM_BYTES = 88 * 1024;

const KTX2_MAGIC_BYTES = [0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a] as const;

/** Compute conservative 8bpp block-compressed (UASTC/BC7/ASTC-4x4) GPU resident mip-chain VRAM in bytes. */
export function computeKtx2ResidentBlock8bppBytes(
  width: number,
  height: number,
  levels = Math.floor(Math.log2(Math.max(1, width, height))) + 1,
): number {
  if (!(width > 0) || !(height > 0) || !(levels > 0)) return 0;
  let total = 0;
  for (let i = 0; i < levels; i++) {
    const mipW = Math.max(1, width >> i);
    const mipH = Math.max(1, height >> i);
    total += Math.ceil(mipW / 4) * Math.ceil(mipH / 4) * 16;
  }
  return total;
}

/**
 * Strip oversized top mip level(s) from a raw KTX2 buffer (e.g. 512px -> 256px) without
 * recompression so GPU uploads stay <= 256px and <= 88 KiB resident VRAM (8bpp full mip chain).
 * Returns the original Uint8Array unchanged when already within maxSize.
 */
export function capCosmeticDecalKtx2Bytes(
  bytes: Uint8Array,
  maxSize = COSMETIC_DECAL_MAX_SIZE,
): Uint8Array {
  if (!Number.isInteger(maxSize) || maxSize < 4) {
    throw new RangeError(`Expected integer maxSize >= 4, got ${maxSize}`);
  }
  if (bytes.byteLength < 80) {
    throw new Error(`Invalid KTX2 buffer: too short (${bytes.byteLength} bytes)`);
  }
  for (let i = 0; i < KTX2_MAGIC_BYTES.length; i++) {
    if (bytes[i] !== KTX2_MAGIC_BYTES[i]) {
      throw new Error('Invalid KTX2 magic in cosmetic decal buffer');
    }
  }

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const width = view.getUint32(20, true);
  const height = view.getUint32(24, true);
  const depth = view.getUint32(28, true);
  const layers = view.getUint32(32, true);
  const faces = view.getUint32(36, true);
  const levelCount = view.getUint32(40, true);
  const supercompression = view.getUint32(44, true);
  const dfdOffset = view.getUint32(48, true);
  const dfdLength = view.getUint32(52, true);
  const kvdOffset = view.getUint32(56, true);
  const kvdLength = view.getUint32(60, true);
  const sgdLength = Number(view.getBigUint64(72, true));

  if (width <= 0 || height <= 0 || depth !== 0 || faces !== 1 || (layers !== 0 && layers !== 1)) {
    throw new Error(`Expected 2D KTX2 texture for cosmetic decal, got ${width}x${height}`);
  }
  if (width <= maxSize && height <= maxSize) {
    return bytes;
  }
  if (sgdLength !== 0) {
    throw new Error('Cannot drop top mip levels from KTX2 with non-empty supercompression global data');
  }
  if (levelCount < 2 || 80 + levelCount * 24 > bytes.byteLength) {
    throw new Error(`KTX2 cosmetic decal (${width}x${height}) has no <= ${maxSize}px mip chain to promote`);
  }

  let dropLevels = 0;
  while (
    dropLevels < levelCount
    && (Math.max(1, width >> dropLevels) > maxSize || Math.max(1, height >> dropLevels) > maxSize)
  ) {
    dropLevels++;
  }
  if (dropLevels >= levelCount) {
    throw new Error(`KTX2 cosmetic decal (${width}x${height}) has no mip level <= ${maxSize}px`);
  }

  const newWidth = Math.max(1, width >> dropLevels);
  const newHeight = Math.max(1, height >> dropLevels);
  const newLevelCount = levelCount - dropLevels;
  if (dfdOffset < 80 + levelCount * 24 || dfdLength < 16 || dfdOffset + dfdLength > bytes.byteLength) {
    throw new Error('Invalid KTX2 DFD bounds in cosmetic decal');
  }
  if (kvdLength > 0 && (kvdOffset < dfdOffset + dfdLength || kvdOffset + kvdLength > bytes.byteLength)) {
    throw new Error('Invalid KTX2 KVD bounds in cosmetic decal');
  }

  const kept: Array<{
    newIndex: number;
    oldOffset: number;
    byteLength: number;
    uncompressedByteLength: number;
    newOffset: number;
  }> = [];
  for (let i = dropLevels; i < levelCount; i++) {
    const entryOffset = 80 + i * 24;
    const oldOffset = Number(view.getBigUint64(entryOffset, true));
    const byteLength = Number(view.getBigUint64(entryOffset + 8, true));
    const uncompressedByteLength = Number(view.getBigUint64(entryOffset + 16, true));
    if (byteLength <= 0 || oldOffset < 80 + levelCount * 24 || oldOffset + byteLength > bytes.byteLength) {
      throw new Error(`Invalid KTX2 mip level ${i} byte range`);
    }
    kept.push({
      newIndex: i - dropLevels,
      oldOffset,
      byteLength,
      uncompressedByteLength,
      newOffset: 0,
    });
  }

  const newDfdOffset = 80 + newLevelCount * 24;
  const newKvdOffset = kvdLength > 0 ? newDfdOffset + dfdLength : 0;
  let cursor = newDfdOffset + dfdLength + kvdLength;
  const levelAlign = supercompression === 0 ? 16 : 1;

  // Preserve original ascending payload order (smallest mip first for Zstd toktx outputs).
  const byOrder = [...kept].sort((a, b) => a.oldOffset - b.oldOffset);
  for (const item of byOrder) {
    if (levelAlign > 1) {
      const rem = cursor % levelAlign;
      if (rem !== 0) cursor += levelAlign - rem;
    }
    item.newOffset = cursor;
    cursor += item.byteLength;
  }

  const out = new Uint8Array(cursor);
  out.set(bytes.subarray(0, 80), 0);
  const outView = new DataView(out.buffer, out.byteOffset, out.byteLength);
  outView.setUint32(20, newWidth, true);
  outView.setUint32(24, newHeight, true);
  outView.setUint32(40, newLevelCount, true);
  outView.setUint32(48, newDfdOffset, true);
  outView.setUint32(56, newKvdOffset, true);
  outView.setBigUint64(64, 0n, true);
  outView.setBigUint64(72, 0n, true);

  for (const item of kept) {
    const entryOffset = 80 + item.newIndex * 24;
    outView.setBigUint64(entryOffset, BigInt(item.newOffset), true);
    outView.setBigUint64(entryOffset + 8, BigInt(item.byteLength), true);
    outView.setBigUint64(entryOffset + 16, BigInt(item.uncompressedByteLength), true);
  }
  out.set(bytes.subarray(dfdOffset, dfdOffset + dfdLength), newDfdOffset);
  if (kvdLength > 0) {
    out.set(bytes.subarray(kvdOffset, kvdOffset + kvdLength), newKvdOffset);
  }
  for (const item of byOrder) {
    out.set(bytes.subarray(item.oldOffset, item.oldOffset + item.byteLength), item.newOffset);
  }
  return out;
}

function boxDownsampleRgba8Half(
  src: Uint8Array,
  width: number,
  height: number,
): { data: Uint8Array; width: number; height: number } {
  const nextW = Math.max(1, width >> 1);
  const nextH = Math.max(1, height >> 1);
  const dst = new Uint8Array(nextW * nextH * 4);
  for (let y = 0; y < nextH; y++) {
    const y0 = y * 2;
    const y1 = Math.min(height - 1, y0 + 1);
    for (let x = 0; x < nextW; x++) {
      const x0 = x * 2;
      const x1 = Math.min(width - 1, x0 + 1);
      const i00 = (y0 * width + x0) * 4;
      const i10 = (y0 * width + x1) * 4;
      const i01 = (y1 * width + x0) * 4;
      const i11 = (y1 * width + x1) * 4;
      const outIdx = (y * nextW + x) * 4;
      for (let c = 0; c < 4; c++) {
        dst[outIdx + c] = Math.round((src[i00 + c]! + src[i10 + c]! + src[i01 + c]! + src[i11 + c]!) * 0.25);
      }
    }
  }
  return { data: dst, width: nextW, height: nextH };
}

/**
 * Enforce the <= 256px mip-0 cosmetic decal cap in place (zero texture.clone(), zero duplicate GPU textures)
 * so Explorer stays <= 88 KiB resident VRAM even when callers pass a full 512px KTX2Loader CompressedTexture.
 */
export function enforceCosmeticDecalMaxSize<T extends Texture>(
  map: T,
  maxSize = COSMETIC_DECAL_MAX_SIZE,
): T {
  if (!Number.isInteger(maxSize) || maxSize < 4) {
    throw new RangeError(`Expected integer maxSize >= 4, got ${maxSize}`);
  }
  const mips = Array.isArray(map.mipmaps) ? (map.mipmaps as Array<{ width?: number; height?: number; data?: ArrayBufferView }>) : [];
  if (map instanceof CompressedTexture || ('isCompressedTexture' in map && (map as { isCompressedTexture?: boolean }).isCompressedTexture)) {
    if (mips.length > 0) {
      const top = mips[0]!;
      const topW = top.width ?? (map.image as { width?: number } | undefined)?.width ?? 0;
      const topH = top.height ?? (map.image as { height?: number } | undefined)?.height ?? 0;
      if (topW > maxSize || topH > maxSize) {
        const keepIdx = mips.findIndex(
          m => typeof m.width === 'number' && typeof m.height === 'number' && m.width <= maxSize && m.height <= maxSize,
        );
        if (keepIdx < 0) {
          throw new RangeError(
            `cosmeticDecalMap (${topW}x${topH}) exceeds ${maxSize}px max size and has no <= ${maxSize}px mip level`,
          );
        }
        mips.splice(0, keepIdx);
        const promoted = mips[0]!;
        map.image = { width: promoted.width!, height: promoted.height! };
        map.needsUpdate = true;
      }
      const finalW = mips[0]!.width ?? 0;
      const finalH = mips[0]!.height ?? 0;
      if (maxSize <= COSMETIC_DECAL_MAX_SIZE && computeKtx2ResidentBlock8bppBytes(finalW, finalH, mips.length) > COSMETIC_DECAL_MAX_RESIDENT_VRAM_BYTES) {
        throw new RangeError(
          `cosmeticDecalMap (${finalW}x${finalH}, ${mips.length} mips) exceeds ${COSMETIC_DECAL_MAX_RESIDENT_VRAM_BYTES} B resident VRAM cap`,
        );
      }
    }
    return map;
  }

  const img = map.image as { width?: number; height?: number; data?: ArrayBufferView } | null | undefined;
  const imgW = img?.width ?? 0;
  const imgH = img?.height ?? 0;
  if (img && (imgW > maxSize || imgH > maxSize)) {
    if (img.data instanceof Uint8Array && img.data.byteLength === imgW * imgH * 4) {
      let curData: Uint8Array = img.data;
      let curW = imgW;
      let curH = imgH;
      while (curW > maxSize || curH > maxSize) {
        const next = boxDownsampleRgba8Half(curData, curW, curH);
        curData = next.data;
        curW = next.width;
        curH = next.height;
      }
      img.data = curData;
      img.width = curW;
      img.height = curH;
      if (mips.length > 0) mips.length = 0;
      map.needsUpdate = true;
      return map;
    }
    throw new RangeError(
      `cosmeticDecalMap (${imgW}x${imgH}) exceeds ${maxSize}px max size and cannot drop mip-0 in place`,
    );
  }
  return map;
}

/** Signed undertone scalar: cool (-1), neutral (0), warm (+1). */
export const SKIN_UNDERTONE_VALUE: Readonly<Record<AvatarSkinUndertone, number>> = Object.freeze({
  cool: -1,
  neutral: 0,
  warm: 1,
});

/** Shader uniform index for single-draw facial mark UV-box gating. */
export const FACIAL_MARK_INDEX: Readonly<Record<AvatarFacialMark, number>> = Object.freeze({
  none: 0,
  brow_scar: 1,
  cheek_scar: 2,
  nose_bridge_band: 3,
});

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
export const FACIAL_MARK_UV_BOXES: Readonly<Record<Exclude<AvatarFacialMark, 'none'>, FacialMarkUvBox>> = Object.freeze({
  brow_scar: Object.freeze({ index: 1, uMin: 0.55, uMax: 0.72, vMin: 0.22, vMax: 0.36 }),
  cheek_scar: Object.freeze({ index: 2, uMin: 0.24, uMax: 0.42, vMin: 0.43, vMax: 0.56 }),
  nose_bridge_band: Object.freeze({ index: 3, uMin: 0.42, uMax: 0.58, vMin: 0.36, vMax: 0.44 }),
});

/**
 * Default UV offset (0, 44 / 512 = 0.0859375) applied when sampling and box-gating
 * Explorer cosmeticDecalMap Channel A marks while preserving RGB coordinates.
 */
export const DEFAULT_FACIAL_MARK_UV_OFFSET: readonly [number, number] = Object.freeze([0, 44 / 512]);

/** RGBA channel packing order for 128x128 wrinkle maps. */
export type WrinkleChannelOrder = 'explorer' | 'portrait';

/** Explorer head_wrinkle.ktx2 RGBA channel order: R=forehead, G=glabella, B=crowsFeet, A=nasolabial. */
export const EXPLORER_WRINKLE_CHANNELS = Object.freeze([
  'forehead',
  'glabella',
  'crowsFeet',
  'nasolabial',
] as const);

/** Portrait bust ARKit wrinkle RGBA channel order: R=nasolabial, G=glabella, B=forehead, A=crowsFeet. */
export const PORTRAIT_WRINKLE_CHANNELS = Object.freeze([
  'nasolabial',
  'glabella',
  'forehead',
  'crowsFeet',
] as const);

/** Resolve a channel order identifier or manifest wrinkleChannels array into 'explorer' | 'portrait'. */
export function resolveWrinkleChannelOrder(
  orderOrChannels?: WrinkleChannelOrder | readonly string[] | null,
  fallback: WrinkleChannelOrder = 'explorer',
): WrinkleChannelOrder {
  if (orderOrChannels === 'explorer' || orderOrChannels === 'portrait') return orderOrChannels;
  if (Array.isArray(orderOrChannels) && orderOrChannels.length >= 4) {
    if (orderOrChannels[0] === 'nasolabial' && orderOrChannels[2] === 'forehead') return 'portrait';
    if (orderOrChannels[0] === 'forehead' && orderOrChannels[3] === 'nasolabial') return 'explorer';
  }
  return fallback;
}

/** Resolve an undertone name or signed scalar into [-1, 1]. */
export function resolveSkinUndertoneValue(undertone?: AvatarSkinUndertone | number | null): number {
  if (typeof undertone === 'number') {
    return Number.isFinite(undertone) ? Math.max(-1, Math.min(1, undertone)) : 0;
  }
  if (undertone === 'cool' || undertone === 'neutral' || undertone === 'warm') {
    return SKIN_UNDERTONE_VALUE[undertone];
  }
  return 0;
}

/** Resolve a canonical facial mark ID or numeric index into 0 | 1 | 2 | 3. */
export function resolveFacialMarkIndex(mark?: AvatarFacialMark | number | null): 0 | 1 | 2 | 3 {
  if (typeof mark === 'number' && Number.isFinite(mark)) {
    const rounded = Math.round(mark);
    if (rounded === 1 || rounded === 2 || rounded === 3) return rounded;
    return 0;
  }
  if (mark === 'brow_scar') return 1;
  if (mark === 'cheek_scar') return 2;
  if (mark === 'nose_bridge_band') return 3;
  return 0;
}

let sharedSkinLut: DataTexture | undefined;

// GPU Gems 3, ch. 14, skin diffusion fit. Each row is variance (mm^2) and RGB energy.
const SKIN_DIFFUSION_PROFILE = [
  [0.0064, 0.233, 0.455, 0.649],
  [0.0484, 0.100, 0.336, 0.344],
  [0.187,  0.118, 0.198, 0.000],
  [0.567,  0.113, 0.007, 0.007],
  [1.99,   0.358, 0.004, 0.000],
  [7.41,   0.078, 0.000, 0.000],
] as const;

/** Penner / FaceWorks ring integral. Stores the full linear response, with no albedo baked in. */
export function createPreIntegratedSkinLutTexture(): DataTexture {
  // Pair opposite arc offsets. The Gaussian kernel is independent of both axes.
  const step = 0.08;
  const kernel = Array.from({ length: 128 }, (_, i) => {
    const mm = (i + 0.5) * step;
    let r = 0, g = 0, b = 0;
    for (const [variance, red, green, blue] of SKIN_DIFFUSION_PROFILE) {
      const mass = step * Math.exp(-0.5 * mm * mm / variance) / Math.sqrt(2 * Math.PI * variance);
      r += mass * red;
      g += mass * green;
      b += mass * blue;
    }
    return { mm, r, g, b, cos: 0, sin: 0 };
  });
  const bytes = new Uint8Array(PRE_INTEGRATED_SKIN_LUT_SIZE * PRE_INTEGRATED_SKIN_LUT_SIZE * 4);
  let offset = 0;
  for (let y = 0; y < PRE_INTEGRATED_SKIN_LUT_SIZE; y++) {
    const curvature = y / (PRE_INTEGRATED_SKIN_LUT_SIZE - 1) / PRE_INTEGRATED_SKIN_MIN_RADIUS_MM;
    for (const tap of kernel) {
      const angle = tap.mm * curvature;
      tap.cos = angle > Math.PI ? 0 : Math.cos(angle);
      tap.sin = angle > Math.PI ? 0 : Math.sin(angle);
    }
    for (let x = 0; x < PRE_INTEGRATED_SKIN_LUT_SIZE; x++) {
      const nl = 2 * x / (PRE_INTEGRATED_SKIN_LUT_SIZE - 1) - 1;
      const tangent = Math.sqrt(1 - nl * nl);
      let r = 0, g = 0, b = 0;
      for (const tap of kernel) {
        const a = nl * tap.cos, h = tangent * tap.sin;
        const light = Math.max(0, a + h) + Math.max(0, a - h);
        r += light * tap.r;
        g += light * tap.g;
        b += light * tap.b;
      }
      bytes[offset++] = Math.round(r * 255);
      bytes[offset++] = Math.round(g * 255);
      bytes[offset++] = Math.round(b * 255);
      bytes[offset++] = 255;
    }
  }
  const lut = new DataTexture(bytes, PRE_INTEGRATED_SKIN_LUT_SIZE, PRE_INTEGRATED_SKIN_LUT_SIZE, RGBAFormat, UnsignedByteType);
  lut.name = 'PreIntegratedSkin';
  lut.magFilter = lut.minFilter = LinearFilter;
  lut.wrapS = lut.wrapT = ClampToEdgeWrapping;
  lut.colorSpace = LinearSRGBColorSpace;
  lut.generateMipmaps = false;
  lut.needsUpdate = true;
  return lut;
}

/**
 * Shared 64x64 Penner/FaceWorks pre-integrated RGB curvature SSS LUT singleton.
 * Reused directly by both RealisticSkinMaterial and AvatarMaterial (0 duplicate LUT textures).
 */
export function getSharedPreIntegratedSkinLutTexture(): DataTexture {
  return (sharedSkinLut ??= createPreIntegratedSkinLutTexture());
}

/** Screen-space geometric curvature estimate (1/m scaled to LUT range), independent of camera distance. */
export function computeSkinCurvature(wrap: Node<'float'>): Node<'float'> {
  return normalViewGeometry.fwidth().length()
    .div(positionView.fwidth().length().max(1e-6))
    .mul(PRE_INTEGRATED_SKIN_MIN_RADIUS_MM / 1000 / 0.42)
    .mul(wrap)
    .clamp();
}

/** Sample the level-0 pre-integrated Penner RGB curvature LUT at texel-center endpoints. */
export function samplePreIntegratedSkinLut(
  lutMap: Texture,
  nl: Node<'float'>,
  curvature: Node<'float'>,
): Node<'vec3'> {
  const lutUV = vec2(nl.mul(0.5).add(0.5), curvature);
  return texture(
    lutMap,
    lutUV.mul((PRE_INTEGRATED_SKIN_LUT_SIZE - 1) / PRE_INTEGRATED_SKIN_LUT_SIZE)
      .add(0.5 / PRE_INTEGRATED_SKIN_LUT_SIZE),
    0,
  ).rgb;
}

/** Reoriented Normal Mapping (RNM): rotate tangent-space detail by shortest rotation from +Z to base. */
export function reorientTangentNormal(base: Node<'vec3'>, detail: Node<'vec3'>): Node<'vec3'> {
  const t = base.add(vec3(0, 0, 1));
  const u = detail.mul(vec3(-1, -1, 1));
  return t.mul(dot(t, u)).sub(u.mul(t.z)).normalize();
}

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
export function sampleMicroPoreDetail(input: MicroPoreDetailInput): MicroPoreDetailResult {
  const { microPoreMap, tiling, strength, baseTangent, zoneMask, cavityStrength } = input;
  if (!microPoreMap) {
    return {
      tangent: baseTangent,
      aoFactor: float(1),
      roughnessDelta: float(0),
      active: false,
    };
  }
  const tiled = uv().mul(tiling.max(0.01));
  // Use unwrapped gradients so mip selection stays continuous at tile seams
  // even with a clamp sampler. Never mutate or clone a borrowed texture.
  const pores = texture(microPoreMap, tiled.fract()).grad(tiled.dFdx(), tiled.dFdy());
  const dims = vec2(textureSize(pores) as Node as Node<'uvec2'>);
  const footprint = tiled.fwidth().mul(dims);
  const resolved = smoothstep(1, 7, footprint.x.max(footprint.y)).oneMinus();
  const amount = zoneMask
    ? strength.clamp().mul(zoneMask).mul(resolved)
    : strength.clamp().mul(resolved);
  const xy = pores.rg.mul(2).sub(1).mul(amount);
  const detail = vec3(xy, dot(xy, xy).oneMinus().max(1e-5).sqrt());
  const tangent = reorientTangentNormal(baseTangent, detail);
  const aoWeight = cavityStrength ? amount.mul(cavityStrength.clamp()) : amount;
  const aoFactor = mix(float(1), pores.b, aoWeight);
  const roughnessDelta = pores.a.mul(amount).mul(0.10);
  return { tangent, aoFactor, roughnessDelta, active: true };
}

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
export function sampleWrinkleDetail(input: WrinkleDetailInput): WrinkleDetailResult {
  const { wrinkleMap, weights: rawWeights, strength: rawStrength, baseTangent, asymmetry } = input;
  if (!wrinkleMap) {
    return {
      tangent: baseTangent,
      aoFactor: float(1),
      roughnessDelta: float(0),
      creaseShade: null,
      active: false,
    };
  }
  let weights: Node<'vec4'>;
  if (asymmetry) {
    // Character-left is +X in bind space. Blend through the nose bridge
    // to keep the central brow and forehead continuous on asymmetric poses.
    const side = smoothstep(-0.018, 0.018, positionGeometry.x).mul(2).sub(1);
    weights = rawWeights.sub(asymmetry.abs()).add(asymmetry.mul(side)).clamp();
  } else {
    weights = rawWeights.clamp();
  }
  const mask = texture(wrinkleMap, uv());
  const center = dot(mask, weights);
  const dx = dot(texture(wrinkleMap, uv().add(vec2(1 / 128, 0))), weights).sub(center);
  const dy = dot(texture(wrinkleMap, uv().add(vec2(0, 1 / 128))), weights).sub(center);
  // A high signal is a depression. Its positive gradient tilts the normal inward.
  const strength = rawStrength.clamp();
  const crevice = center.clamp().mul(strength);
  // RNM is linear in the detail vector up to its final normalization.
  const tangent = reorientTangentNormal(baseTangent, vec3(vec2(dx, dy).mul(strength), 1));
  const roughnessDelta = crevice.mul(0.12);
  const aoFactor = crevice.mul(0.36).oneMinus();
  // Indirect AO alone gets lost under the key. Keep the diffuse shadow
  // inside the crease, with a linear response to each live ARKit/age weight.
  const creaseShade = dot(mask.pow2(), weights).clamp().mul(strength).mul(0.4).oneMinus();
  return { tangent, aoFactor, roughnessDelta, creaseShade, active: true };
}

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
export function applySkinUndertoneShift(rgb: Node<'vec3'>, undertone: Node<'float'>): Node<'vec3'> {
  const u = undertone.clamp(-1, 1);
  const coolShift = mix(vec3(1, 1, 1), vec3(1.03, 0.96, 1.06), u.negate().clamp());
  const warmShift = mix(vec3(1, 1, 1), vec3(1.06, 1.01, 0.88), u.clamp());
  return rgb.mul(coolShift).mul(warmShift);
}

/**
 * Upgrade head-skin-iris complexion blending with Cool/Neutral/Warm undertone shift
 * and melanin-aware blush/AO calibration across the full skin-tone range (preventing
 * washed-out highlights on light skin or muddy-grey crevices on deep skin).
 */
export function evaluateUndertoneAndMelaninSkin(
  input: UndertoneAndMelaninSkinInput,
): UndertoneAndMelaninSkinResult {
  const { baseRgb, skinColor, skinReferenceColor, undertone } = input;
  const shiftedSkin = applySkinUndertoneShift(skinColor, undertone);
  const targetLuma = shiftedSkin.dot(vec3(0.2126, 0.7152, 0.0722)).clamp(0.01, 1);
  const melanin = smoothstep(0.55, 0.06, targetLuma);

  const ref = skinReferenceColor.max(vec3(0.08));
  const refLuma = ref.dot(vec3(0.2126, 0.7152, 0.0722)).max(0.08);
  const luma = baseRgb.dot(vec3(0.2126, 0.7152, 0.0722)).max(0);
  const relLuma = luma.div(refLuma).clamp(0, 2.2);
  const relDetail = baseRgb.div(ref).clamp(0, 2.4);
  // Deep skin keeps slightly more luminance-locked chroma so peach reference highlights do not desaturate it.
  const detailMix = mix(float(0.65), float(0.50), melanin);
  const rawMod = mix(vec3(relLuma), relDetail, detailMix);
  const over = rawMod.sub(1).max(0);
  const skinMod = rawMod.min(1).add(over.div(over.add(1)).mul(0.25));

  // Calibrate shadow/AO saturation by melanin so deep skin crevices stay warm-umber
  // rather than muddy grey, while fair skin retains soft rosy shadow depth.
  const shadowDepth = skinMod.dot(vec3(0.2126, 0.7152, 0.0722)).oneMinus().clamp();
  const aoWarmth = mix(vec3(1.03, 0.98, 0.96), vec3(1.12, 0.94, 0.84), melanin);
  const calibratedMod = skinMod.mul(mix(vec3(1, 1, 1), aoWarmth, shadowDepth.mul(0.55)));
  const skinRgb = shiftedSkin.mul(calibratedMod);
  return { skinRgb, melanin, targetLuma };
}

function uvBoxMask(coord: Node<'vec2'>, box: FacialMarkUvBox): Node<'float'> {
  const inside = coord.x.greaterThanEqual(box.uMin)
    .and(coord.x.lessThan(box.uMax))
    .and(coord.y.greaterThanEqual(box.vMin))
    .and(coord.y.lessThan(box.vMax));
  return inside.select(float(1), float(0));
}

function freckleLayer(coord: Node<'vec2'>, freq: number, seedX: number, seedY: number, threshold: number): Node<'float'> {
  const p = coord.mul(freq).add(vec2(seedX, seedY));
  const cell = floor(p);
  const f = fract(p);
  const h1 = fract(sin(dot(cell, vec2(127.1, 311.7))).mul(43758.5453));
  const h2 = fract(sin(dot(cell, vec2(269.5, 183.3))).mul(43758.5453));
  const h3 = fract(sin(dot(cell, vec2(419.2, 371.9))).mul(43758.5453));
  const center = vec2(h1, h2).mul(0.5).add(0.25);
  const radius = h3.mul(0.15).add(0.16);
  const dist = f.sub(center).length();
  const spot = smoothstep(radius, radius.mul(0.35), dist);
  const present = smoothstep(threshold, threshold + 0.14, h3);
  return spot.mul(present);
}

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
export function applyCosmeticAndScarDecal(input: CosmeticAndScarDecalInput): CosmeticAndScarDecalResult {
  const {
    cosmeticDecalMap, albedoRgb, skinMask, melanin,
    lipTintColor, lipTintStrength, eyeAccentStrength, blushStrength, freckles, facialMarkIndex,
    facialMarkUvOffset,
  } = input;
  if (!cosmeticDecalMap) {
    return {
      albedoRgb,
      roughnessDelta: float(0),
      aoFactor: float(1),
      sssMultiplier: float(1),
      scarNormalTilt: null,
      lipMask: float(0),
      eyeAccentMask: float(0),
      scarMask: float(0),
      bandMask: float(0),
      active: false,
    };
  }

  const coord = uv();
  const decal = texture(cosmeticDecalMap, coord).clamp();
  const lipMask = decal.r;
  const eyeAccentMask = decal.g;
  const zoneB = decal.b.mul(skinMask.clamp());

  // Channel B: Melanin-aware cheek blush + Nyquist-faded organic freckles.
  const blushWeight = zoneB.mul(blushStrength.clamp());
  const blushTint = mix(vec3(0.86, 0.42, 0.40), vec3(0.52, 0.16, 0.17), melanin);
  let rgb: Node<'vec3'> = mix(
    albedoRgb,
    albedoRgb.mul(mix(vec3(1, 1, 1), blushTint, float(0.72))).add(blushTint.mul(0.05)),
    blushWeight.mul(0.65),
  );

  const nyquistFade = smoothstep(0.9, 2.8, coord.mul(92).fwidth().length()).oneMinus();
  const dots = freckleLayer(coord, 58, 0, 0, 0.42)
    .max(freckleLayer(coord, 92, 13.7, 29.3, 0.50).mul(0.85))
    .mul(nyquistFade);
  const freckleZone = zoneB.max(0).pow(0.55);
  const freckleWeight = freckleZone.mul(freckles.clamp()).mul(dots).mul(0.92).clamp();
  const frecklePigment = mix(vec3(0.42, 0.23, 0.13), vec3(0.24, 0.12, 0.07), melanin);
  rgb = rgb.mul(mix(vec3(1, 1, 1), frecklePigment, freckleWeight));

  // Channel R: Lip vermilion tint preserving natural melanin & crease luminance.
  const lipWeight = lipMask.mul(lipTintStrength.clamp());
  const lipLuma = rgb.dot(vec3(0.2126, 0.7152, 0.0722));
  const lipMod = lipLuma.div(0.28).clamp(0.10, 1.35);
  rgb = mix(rgb, lipTintColor.mul(lipMod), lipWeight.mul(0.82));

  // Channel G: Lash-line / eye accent darkening.
  const eyeWeight = eyeAccentMask.mul(eyeAccentStrength.clamp());
  rgb = mix(rgb, rgb.mul(vec3(0.16, 0.13, 0.12)), eyeWeight.mul(0.88));

  // Channel A: Three disjoint UV-box-gated facial marks selected by uFacialMarkIndex.
  // When facialMarkUvOffset is supplied, both sampling and UV-box gating use uv + offset
  // while leaving RGB channels at their original head UV coordinates.
  const markCoord = facialMarkUvOffset ? coord.add(facialMarkUvOffset) : coord;
  const markAlpha = facialMarkUvOffset ? texture(cosmeticDecalMap, markCoord).a.clamp() : decal.a;

  const selBrow = facialMarkIndex.sub(FACIAL_MARK_INDEX.brow_scar).abs().lessThan(0.5).select(float(1), float(0));
  const selCheek = facialMarkIndex.sub(FACIAL_MARK_INDEX.cheek_scar).abs().lessThan(0.5).select(float(1), float(0));
  const selBand = facialMarkIndex.sub(FACIAL_MARK_INDEX.nose_bridge_band).abs().lessThan(0.5).select(float(1), float(0));

  const browMask = markAlpha.mul(uvBoxMask(markCoord, FACIAL_MARK_UV_BOXES.brow_scar)).mul(selBrow);
  const cheekMask = markAlpha.mul(uvBoxMask(markCoord, FACIAL_MARK_UV_BOXES.cheek_scar)).mul(selCheek);
  const scarMask = browMask.add(cheekMask).clamp();
  const bandMask = markAlpha.mul(uvBoxMask(markCoord, FACIAL_MARK_UV_BOXES.nose_bridge_band)).mul(selBand).clamp();

  // brow_scar & cheek_scar: subtle warm-pale/rosy scar tissue + roughness/normal ridge shift.
  const fairScar = mix(rgb.mul(vec3(1.12, 0.92, 0.89)), vec3(0.78, 0.52, 0.48), float(0.32));
  const deepScar = mix(rgb.mul(vec3(1.26, 1.12, 1.05)), vec3(0.48, 0.31, 0.27), float(0.25));
  const scarColor = mix(fairScar, deepScar, melanin);
  rgb = mix(rgb, scarColor, scarMask.mul(0.92));

  // nose_bridge_band: clean matte neutral athletic / survey tape strip over the nose bridge.
  const bandColor = vec3(0.74, 0.70, 0.64);
  rgb = mix(rgb, bandColor, bandMask);

  const roughnessDelta = lipWeight.mul(-0.14)
    .add(eyeWeight.mul(0.04))
    .add(scarMask.mul(-0.07))
    .add(bandMask.mul(0.24));
  const aoFactor = scarMask.mul(0.14).oneMinus();
  const sssMultiplier = scarMask.mul(0.35).oneMinus().mul(bandMask.oneMinus()).clamp();
  const scarSlope = scarMask.mul(scarMask.oneMinus()).mul(0.55);
  const scarNormalTilt = vec3(scarSlope, scarSlope.mul(-0.6), float(1));

  return {
    albedoRgb: rgb,
    roughnessDelta,
    aoFactor,
    sssMultiplier,
    scarNormalTilt,
    lipMask,
    eyeAccentMask,
    scarMask,
    bandMask,
    active: true,
  };
}

export type ArkitWeightsInput =
  | Readonly<Partial<Record<string, number>>>
  | ArrayLike<number>
  | null
  | undefined;

function isArrayLikeWeights(value: ArkitWeightsInput): value is ArrayLike<number> {
  if (!value || typeof value !== 'object') return false;
  if (Array.isArray(value) || ArrayBuffer.isView(value)) return true;
  return typeof (value as ArrayLike<number>).length === 'number';
}

function readArkitChannel(
  weights: ArkitWeightsInput,
  name: keyof typeof ARKIT_INDEX,
  dictionary?: Readonly<Record<string, number>>,
): number {
  if (!weights) return 0;
  if (isArrayLikeWeights(weights)) {
    const idx = dictionary ? dictionary[name] : ARKIT_INDEX[name];
    if (idx === undefined || idx < 0 || idx >= weights.length) return 0;
    return clamp01(weights[idx] ?? 0);
  }
  return clamp01(weights[name] ?? 0);
}

export interface ComputeWrinkleWeightsOptions {
  /** Target RGBA channel packing order ('explorer' default: forehead/glabella/crowsFeet/nasolabial; 'portrait': nasolabial/glabella/forehead/crowsFeet). */
  readonly channelOrder?: WrinkleChannelOrder;
  /** Optional morphTargetDictionary for array-like influence inputs. */
  readonly dictionary?: Readonly<Record<string, number>>;
}

function isWrinkleOptionsObject(
  value: WrinkleChannelOrder | ComputeWrinkleWeightsOptions | Readonly<Record<string, number>> | undefined,
): value is ComputeWrinkleWeightsOptions {
  if (!value || typeof value !== 'object') return false;
  return ('channelOrder' in value && typeof value.channelOrder === 'string')
    || ('dictionary' in value && typeof value.dictionary === 'object');
}

/**
 * Pure CPU helper combining ARKit facial expression channels (`browInnerUp`,
 * `browDownLeft/Right`, `eyeSquintLeft/Right`, `mouthSmileLeft/Right`, plus secondary
 * cheek/brow/nose channels) with the `age01` macro into 4-channel `wrinkleMap` weights:
 * - `'explorer'` (default, matching head_wrinkle.ktx2): `(R=forehead, G=glabella, B=crowsFeet, A=nasolabial)`
 * - `'portrait'` (RealisticSkinMaterial bust maps): `(R=nasolabial, G=glabella, B=forehead, A=crowsFeet)`
 */
export function computeWrinkleWeightsFromArkitAndAge(
  arkitWeights?: ArkitWeightsInput,
  age01 = 0,
  outVec4: Vector4 = new Vector4(),
  optionsOrDict?: WrinkleChannelOrder | ComputeWrinkleWeightsOptions | Readonly<Record<string, number>>,
): Vector4 {
  let channelOrder: WrinkleChannelOrder = 'explorer';
  let dictionary: Readonly<Record<string, number>> | undefined;
  if (optionsOrDict === 'explorer' || optionsOrDict === 'portrait') {
    channelOrder = optionsOrDict;
  } else if (isWrinkleOptionsObject(optionsOrDict)) {
    channelOrder = optionsOrDict.channelOrder ?? 'explorer';
    dictionary = optionsOrDict.dictionary;
  } else if (optionsOrDict && typeof optionsOrDict === 'object') {
    dictionary = optionsOrDict;
  }

  const smileL = readArkitChannel(arkitWeights, 'mouthSmileLeft', dictionary);
  const smileR = readArkitChannel(arkitWeights, 'mouthSmileRight', dictionary);
  const cheekL = readArkitChannel(arkitWeights, 'cheekSquintLeft', dictionary);
  const cheekR = readArkitChannel(arkitWeights, 'cheekSquintRight', dictionary);
  const sneerL = readArkitChannel(arkitWeights, 'noseSneerLeft', dictionary);
  const sneerR = readArkitChannel(arkitWeights, 'noseSneerRight', dictionary);
  const browDownL = readArkitChannel(arkitWeights, 'browDownLeft', dictionary);
  const browDownR = readArkitChannel(arkitWeights, 'browDownRight', dictionary);
  const browInnerUp = readArkitChannel(arkitWeights, 'browInnerUp', dictionary);
  const browOuterL = readArkitChannel(arkitWeights, 'browOuterUpLeft', dictionary);
  const browOuterR = readArkitChannel(arkitWeights, 'browOuterUpRight', dictionary);
  const eyeSquintL = readArkitChannel(arkitWeights, 'eyeSquintLeft', dictionary);
  const eyeSquintR = readArkitChannel(arkitWeights, 'eyeSquintRight', dictionary);

  const nasoExpr = Math.max(smileL, smileR, cheekL, cheekR, sneerL, sneerR);
  const glabellaExpr = Math.max(browDownL, browDownR);
  const foreheadExpr = Math.max(browInnerUp, browOuterL, browOuterR);
  const crowsExpr = Math.max(eyeSquintL, eyeSquintR, cheekL, cheekR, smileL * 0.5, smileR * 0.5);

  const age = clamp01(age01);
  // Smooth monotonic ramp from young (0) to mature (1) so baseline age lines stay
  // subtle on young adults (0.25) and clearly sculpted on mature presets (0.75-1.0).
  const ageCurve = age * (0.35 + 0.65 * age);
  const nasoAge = 0.58 * ageCurve;
  const glabellaAge = 0.38 * ageCurve;
  const foreheadAge = 0.52 * ageCurve;
  const crowsAge = 0.48 * ageCurve;

  // Screen-blend expression over age floor: exact expression at age=0, smooth saturation at 1.
  const nasolabial = clamp01(nasoAge + (1 - nasoAge) * nasoExpr);
  const glabella = clamp01(glabellaAge + (1 - glabellaAge) * glabellaExpr);
  const forehead = clamp01(foreheadAge + (1 - foreheadAge) * foreheadExpr);
  const crowsFeet = clamp01(crowsAge + (1 - crowsAge) * crowsExpr);

  if (channelOrder === 'portrait') {
    outVec4.set(nasolabial, glabella, forehead, crowsFeet);
  } else {
    outVec4.set(forehead, glabella, crowsFeet, nasolabial);
  }
  return outVec4;
}
