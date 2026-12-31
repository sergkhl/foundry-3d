import {
  BackSide, BufferAttribute, Color, MeshBasicNodeMaterial, Uint32BufferAttribute, Vector2, Vector3, Vector4,
  type ColorRepresentation, type Node, type NodeBuilder, type PhysicalLightingModel, type Texture, type UniformNode,
} from 'three/webgpu';
import {
  Fn, and, attribute, bool, float, lodDither, materialNormal, mix,
  normalLocal, normalMap, positionGeometry, positionLocal, smoothstep, texture,
  uint, uniform, uniformArray, uv, varying, vec3, vec4,
} from 'three/tsl';
import { clamp01 } from './arkitNames.ts';
import type { AvatarSkinDetails, AvatarSkinUndertone } from './avatarRecipe.ts';
import {
  AvatarLightingModel, StudioStandardNodeMaterial, assertTextureFormat, hasRgbaChannels, isLdrTexture, isLinear, slotLayer,
} from './avatarMaterialNodes.ts';
import {
  DEFAULT_FACIAL_MARK_UV_OFFSET, applyCosmeticAndScarDecal, applySkinUndertoneShift,
  computeWrinkleWeightsFromArkitAndAge, evaluateUndertoneAndMelaninSkin,
  getSharedPreIntegratedSkinLutTexture, reorientTangentNormal, resolveFacialMarkIndex,
  resolveSkinUndertoneValue, sampleMicroPoreDetail, sampleWrinkleDetail,
  type ArkitWeightsInput, type WrinkleChannelOrder,
} from './skinShadingNodes.ts';

export type AvatarShaderMode = 'stylized-pbr' | 'cel';
export type AvatarTintMode = 'linear-luma' | 'garment-rgba' | 'head-skin-iris';

/** Committed layers can differ in PBR factors or omit individual maps. */
export interface AvatarSlotFactors {
  color: Color;
  roughness: number;
  metalness: number;
  normalScale: Vector2;
  map: boolean;
  normalMap: boolean;
  ormMap: boolean;
  tintMaskMap: boolean;
  /** Optional per-slot linear RGB channel dyes [R, G, B, A] when merged slots need distinct palettes. */
  tints?: readonly [Color, Color, Color, Color];
  /** Whether unmasked (rgba sum == 0) texels in this merged slot receive unmasked skin tinting. */
  unmaskedTint?: boolean;
}

export interface AvatarMaterialOptions {
  slots?: readonly AvatarSlotFactors[];
  normalScale?: Vector2;
  mode?: AvatarShaderMode;
  /** Share a live uniform across related meshes, or supply a scalar initial value. */
  celStrength?: number | UniformNode<'float', number>;
  color?: ColorRepresentation;
  roughness?: number;
  metalness?: number;
  /** Ordinary 2D maps for editing or array textures indexed by aSlotLayer after baking. */
  map?: Texture | null;
  normalMap?: Texture | null;
  ormMap?: Texture | null;
  /** Linear UASTC data. Alpha is an independent fourth region. */
  tintMaskMap?: Texture | null;
  /** Multi-channel tint mode: garment-rgba (default) or head-skin-iris (R=skin, G=iris). */
  tintMode?: AvatarTintMode;
  /** Neutral base skin color used to calibrate relative shading/blush in head-skin-iris mode. */
  skinReferenceColor?: ColorRepresentation;
  tints?: readonly [ColorRepresentation, ColorRepresentation, ColorRepresentation, ColorRepresentation];
  tintStrength?: number;
  /** Optional color applied to unmasked (rgba == 0) texels such as bare hands or buzz-fade scalp. */
  unmaskedTintColor?: ColorRepresentation;
  /** Calibrated reference color for relative luma modulation of unmasked texels (default #e6be9e). */
  unmaskedTintReferenceColor?: ColorRepresentation;
  /** Strength [0, 1] of unmasked texel modulation (default 0). */
  unmaskedTintStrength?: number;
  /** Center and radii are in mesh bind space, in meters. */
  faceCenter?: Vector3;
  faceRadii?: Vector3;
  faceNormalBlend?: number;
  /** Disable for committed meshes so the fragment shader contains no discard. */
  liveRegions?: boolean;
  /** Opt into Three.js r188 screen-door LOD crossfade dithering on beauty and shadow passes. */
  lodDither?: boolean;
  /** Optional Penner pre-integrated curvature SSS strength [0, 1] for head skin (0 = off). */
  skinSssStrength?: number;
  /** Optional linear replacement for the shared 64x64 Penner skin SSS LUT singleton. */
  skinLutMap?: Texture | null;
  /** Optional linear 128x128 or 256x256 RGBA micro-pore detail tile (Desktop/Ultra opt-in; null = zero overhead). */
  microPoreMap?: Texture | null;
  /** Optional head-UV mask for micro-pores (R channel); falls back to skin mask minus lips/eyelids. */
  microPoreMaskMap?: Texture | null;
  microPoreTiling?: number;
  microPoreStrength?: number;
  /** Optional linear 128x128 RGBA ARKit + age wrinkle crease mask (null = zero overhead). */
  wrinkleMap?: Texture | null;
  wrinkleWeights?: Vector4;
  wrinkleStrength?: number;
  /** Wrinkle RGBA channel packing order (default 'explorer': forehead, glabella, crowsFeet, nasolabial). */
  wrinkleChannelOrder?: WrinkleChannelOrder;
  /** Optional single-draw 512px linear-UASTC RGBA cosmetic & scar decal mask (0 extra draw calls). */
  cosmeticDecalMap?: Texture | null;
  /** Optional UV offset applied when sampling & box-gating cosmeticDecalMap Channel A (default (0, 44 / 512)). */
  cosmeticMarkUvOffset?: Vector2 | readonly [number, number];
  /** Base skin undertone shift ('cool' | 'neutral' | 'warm') for head-skin-iris mode. */
  skinUndertone?: AvatarSkinUndertone;
  /** Optional AvatarRecipe skin details (undertone, freckles, lip tint, eye accent, blush, facial mark). */
  skinDetails?: Partial<AvatarSkinDetails>;
  /** Optional age01 macro [0, 1] used to seed baseline wrinkle weights. */
  age01?: number;
}

function slotUniforms(slots: readonly AvatarSlotFactors[]) {
  const hasPerSlotUnmasked = slots.some(s => s.unmaskedTint !== undefined);
  const pack = (read: (slot: AvatarSlotFactors) => Vector4) =>
    uniformArray<'vec4'>(slots.map(read), 'vec4').element(slotLayer);
  return {
    base: pack(s => new Vector4(s.color.r, s.color.g, s.color.b, Number(s.map))),
    surface: pack(s => new Vector4(s.roughness, s.metalness, Number(s.ormMap), Number(s.tintMaskMap))),
    scale: pack(s => new Vector4(
      s.normalMap ? s.normalScale.x : 0,
      s.normalMap ? s.normalScale.y : 0,
      Number(hasPerSlotUnmasked ? Boolean(s.unmaskedTint) : true),
      0,
    )),
  };
}

function isLayered(map: Texture): boolean {
  return 'isCompressedArrayTexture' in map || 'isDataArrayTexture' in map;
}

function sampleMap(map: Texture) {
  const texel = texture(map, uv());
  if (isLayered(map)) {
    return texel.depth(slotLayer);
  }
  return texel;
}

interface AvatarSkinDetailBranch {
  readonly normal: Node<'vec3'>;
  readonly ao: Node<'float'> | null;
  readonly roughness: Node<'float'> | null;
}

const DEFAULT_LIP_TINT_HEX = '#b85c5e';
/** Exact normalization factor 1 / (1 / 1.06)^0.55 so garmentShade(1.0) === 1.0 with zero ceramic white blowout. */
const GARMENT_SHADE_NORM = Math.pow(1.06, 0.55);

/**
 * Evaluate the scalar luminance shading factor applied to RGBA garment dyes in `AvatarMaterial.tintAlbedo()`.
 * Strictly bounded to [0, 1] so bright neutral ceramic whites (e.g. `#f5f4f0`, `#f4eee4`) stay crisp with
 * zero clipping, blowout, or hue shift while dark-to-mid fabrics retain smooth luminance lift.
 */
export function evaluateGarmentShade(
  luma: number,
  mode: Exclude<AvatarTintMode, 'head-skin-iris'> = 'garment-rgba',
): number {
  const safeLuma = Number.isFinite(luma) ? Math.max(0, luma) : 0;
  if (mode === 'linear-luma') return Math.min(1, safeLuma);
  return Math.min(1, Math.pow(safeLuma / (safeLuma + 0.06), 0.55) * GARMENT_SHADE_NORM);
}

export class AvatarMaterial extends StudioStandardNodeMaterial {
  readonly uCelStrength: UniformNode<'float', number>;
  readonly uFaceCenter = uniform(new Vector3()).setName('uFaceCenter');
  readonly uFaceRadii = uniform(new Vector3(0.09, 0.12, 0.1)).setName('uFaceRadii');
  readonly uFaceNormalBlend = uniform(0).setName('uFaceNormalBlend');
  readonly uTintR = uniform(new Color()).setName('uTintR');
  readonly uTintG = uniform(new Color()).setName('uTintG');
  readonly uTintB = uniform(new Color()).setName('uTintB');
  readonly uTintA = uniform(new Color()).setName('uTintA');
  readonly uTintStrength = uniform(0).setName('uTintStrength');
  readonly uSkinReferenceColor = uniform(new Color(0xe6be9e)).setName('uSkinReferenceColor');
  readonly uUnmaskedTintColor = uniform(new Color(0xe6be9e)).setName('uUnmaskedTintColor');
  readonly uUnmaskedTintReferenceColor = uniform(new Color(0xe6be9e)).setName('uUnmaskedTintReferenceColor');
  readonly uUnmaskedTintStrength = uniform(0).setName('uUnmaskedTintStrength');
  readonly uHideRegionMask = uniform(0, 'uint').setName('uHideRegionMask');
  readonly uSkinSssStrength = uniform(0).setName('uSkinSssStrength');
  readonly uSkinUndertone = uniform(0).setName('uSkinUndertone');
  readonly uMicroPoreStrength = uniform(0).setName('uMicroPoreStrength');
  readonly uMicroPoreTiling = uniform(18).setName('uMicroPoreTiling');
  readonly uWrinkleWeights = uniform(new Vector4(0, 0, 0, 0)).setName('uWrinkleWeights');
  readonly uWrinkleStrength = uniform(0.55).setName('uWrinkleStrength');
  readonly uFreckles = uniform(0).setName('uFreckles');
  readonly uLipTintColor = uniform(new Color(DEFAULT_LIP_TINT_HEX)).setName('uLipTintColor');
  readonly uLipTintStrength = uniform(0).setName('uLipTintStrength');
  readonly uEyeAccentStrength = uniform(0).setName('uEyeAccentStrength');
  readonly uBlushStrength = uniform(0).setName('uBlushStrength');
  readonly uFacialMarkIndex = uniform(0).setName('uFacialMarkIndex');
  readonly uFacialMarkUvOffset = uniform(
    new Vector2(DEFAULT_FACIAL_MARK_UV_OFFSET[0], DEFAULT_FACIAL_MARK_UV_OFFSET[1]),
  ).setName('uFacialMarkUvOffset');
  readonly tintMode: AvatarTintMode;
  readonly tintMaskMap: Texture | null;
  readonly skinLutMap: Texture | null;
  readonly microPoreMap: Texture | null;
  readonly microPoreMaskMap: Texture | null;
  readonly wrinkleMap: Texture | null;
  readonly wrinkleChannelOrder: WrinkleChannelOrder;
  readonly cosmeticDecalMap: Texture | null;
  readonly lodDitherEnabled: boolean;
  readonly sourceMaps: Pick<AvatarMaterialOptions, 'map' | 'normalMap' | 'ormMap' | 'tintMaskMap'>;
  private readonly slotUnmasked: Node<'float'> | null = null;
  private readonly slotTints: {
    r: Node<'vec3'>;
    g: Node<'vec3'>;
    b: Node<'vec3'>;
    a: Node<'vec3'>;
  } | null = null;
  private readonly skinSssMask: Node<'float'> | null = null;
  private readonly skinDetailWithPores: AvatarSkinDetailBranch | null = null;
  private readonly skinDetailWithoutPores: AvatarSkinDetailBranch | null = null;
  private poresEnabled = true;
  private age01Value = 0;

  constructor(options: AvatarMaterialOptions = {}) {
    super();
    this.name = 'Avatar';
    this.tintMode = options.tintMode ?? 'garment-rgba';
    if (options.skinReferenceColor !== undefined) this.uSkinReferenceColor.value.set(options.skinReferenceColor);
    this.color.set(options.color ?? 0xffffff);
    this.roughness = options.roughness ?? (options.ormMap ? 1 : 0.68);
    this.metalness = options.metalness ?? (options.ormMap ? 1 : 0);
    this.uCelStrength = typeof options.celStrength === 'object' ? options.celStrength :
      uniform(clamp01(options.celStrength ?? (options.mode === 'cel' ? 1 : 0))).setName('uCelStrength');
    if (options.faceCenter) this.uFaceCenter.value.copy(options.faceCenter);
    if (options.faceRadii) this.uFaceRadii.value.copy(options.faceRadii);
    this.uFaceNormalBlend.value = clamp01(options.faceNormalBlend ?? 0);
    this.uTintStrength.value = clamp01(options.tintStrength ?? (options.tints ? 1 : 0));
    if (options.unmaskedTintColor !== undefined) this.uUnmaskedTintColor.value.set(options.unmaskedTintColor);
    if (options.unmaskedTintReferenceColor !== undefined) {
      this.uUnmaskedTintReferenceColor.value.set(options.unmaskedTintReferenceColor);
    }
    this.uUnmaskedTintStrength.value = clamp01(options.unmaskedTintStrength ?? 0);
    const dyes = [this.uTintR, this.uTintG, this.uTintB, this.uTintA];
    options.tints?.forEach((tint, i) => dyes[i]!.value.set(tint));

    this.tintMaskMap = options.tintMaskMap ?? null;
    const {
      map, normalMap: normals, ormMap, tintMaskMap,
      microPoreMap = null, microPoreMaskMap = null, wrinkleMap = null, cosmeticDecalMap = null,
    } = options;
    assertTextureFormat(normals, 'Normal map', { linear: true });
    assertTextureFormat(ormMap, 'ORM map', { linear: true });
    assertTextureFormat(options.skinLutMap, 'skinLutMap', { ldr: true, linear: true, unpremultiplied: true });
    assertTextureFormat(microPoreMap, 'microPoreMap', { ldr: true, linear: true, unpremultiplied: true, rgba: true });
    assertTextureFormat(microPoreMaskMap, 'microPoreMaskMap', { ldr: true, linear: true, unpremultiplied: true });
    assertTextureFormat(wrinkleMap, 'wrinkleMap', { ldr: true, linear: true, unpremultiplied: true, rgba: true });
    assertTextureFormat(cosmeticDecalMap, 'cosmeticDecalMap', { ldr: true, linear: true, unpremultiplied: true, rgba: true });

    this.microPoreMap = microPoreMap;
    this.microPoreMaskMap = microPoreMaskMap;
    this.wrinkleMap = wrinkleMap;
    this.wrinkleChannelOrder = options.wrinkleChannelOrder ?? 'explorer';
    this.cosmeticDecalMap = cosmeticDecalMap;
    if (options.cosmeticMarkUvOffset) {
      if (options.cosmeticMarkUvOffset instanceof Vector2) {
        this.uFacialMarkUvOffset.value.copy(options.cosmeticMarkUvOffset);
      } else {
        const [uOff, vOff] = options.cosmeticMarkUvOffset;
        this.uFacialMarkUvOffset.value.set(
          Number.isFinite(uOff) ? uOff : DEFAULT_FACIAL_MARK_UV_OFFSET[0],
          Number.isFinite(vOff) ? vOff : DEFAULT_FACIAL_MARK_UV_OFFSET[1],
        );
      }
    }
    const wantsSkinLut = (options.skinSssStrength ?? 0) > 0
      || Boolean(microPoreMap || wrinkleMap || cosmeticDecalMap);
    this.skinLutMap = options.skinLutMap !== undefined
      ? options.skinLutMap
      : (wantsSkinLut ? getSharedPreIntegratedSkinLutTexture() : null);

    this.uSkinSssStrength.value = clamp01(options.skinSssStrength ?? 0);
    this.uSkinUndertone.value = resolveSkinUndertoneValue(options.skinDetails?.undertone ?? options.skinUndertone ?? 'neutral');
    this.uMicroPoreTiling.value = options.microPoreTiling ?? this.uMicroPoreTiling.value;
    this.uMicroPoreStrength.value = this.microPoreMap ? clamp01(options.microPoreStrength ?? 0.35) : 0;
    this.uWrinkleStrength.value = clamp01(options.wrinkleStrength ?? this.uWrinkleStrength.value);
    if (options.skinDetails) {
      this.applySkinDetails(options.skinDetails, options.age01);
    } else if (options.age01 !== undefined) {
      this.updateWrinkleWeights(undefined, options.age01);
    }
    if (options.wrinkleWeights) {
      this.uWrinkleWeights.value.set(
        clamp01(options.wrinkleWeights.x),
        clamp01(options.wrinkleWeights.y),
        clamp01(options.wrinkleWeights.z),
        clamp01(options.wrinkleWeights.w),
      );
    }

    // Alpha-tested shadows sample material.map as a plain 2D texture in
    // addition to colorNode.a. Keep arrays on the layer-aware graph only.
    this.map = map && !isLayered(map) ? map : null;
    this.normalMap = normals ?? null;
    this.aoMap = this.roughnessMap = this.metalnessMap = ormMap ?? null;
    this.sourceMaps = { map, normalMap: normals, ormMap, tintMaskMap };
    const slot = options.slots?.length ? slotUniforms(options.slots) : null;
    this.slotUnmasked = slot ? slot.scale.z : null;
    if (options.slots?.length && options.slots.some(s => s.tints)) {
      const fallback = [this.uTintR.value, this.uTintG.value, this.uTintB.value, this.uTintA.value] as const;
      const packTint = (idx: 0 | 1 | 2 | 3) =>
        uniformArray<'vec3'>(options.slots!.map(s => {
          const c = s.tints?.[idx] ?? fallback[idx];
          return new Vector3(c.r, c.g, c.b);
        }), 'vec3').element(slotLayer);
      this.slotTints = { r: packTint(0), g: packTint(1), b: packTint(2), a: packTint(3) };
    }
    const color = uniform(this.color);
    const albedo = slot ? color.rgb.mul(slot.base.rgb) : color.rgb;
    const texel = map ? sampleMap(map) : vec4(1);
    const base = vec4(albedo, 1).mul(slot ? mix(vec4(1), texel, slot.base.w) : texel);
    let rgbaMask: Node<'vec4'> | null = null;
    this.colorNode = base;
    if (this.tintMaskMap) {
      const mask = this.tintMaskMap;
      if (!isLinear(mask) || mask.premultiplyAlpha || !isLdrTexture(mask) || !hasRgbaChannels(mask)) {
        throw new Error('Tint masks require four independent linear UASTC channels');
      }
      rgbaMask = sampleMap(mask).clamp().mul(slot?.surface.w ?? 1);
      const rgba = rgbaMask;
      this.colorNode = Fn(() => this.tintAlbedo(base, rgba))();
    } else if (
      this.tintMode === 'head-skin-iris'
      && (this.skinLutMap || this.cosmeticDecalMap || this.wrinkleMap || this.microPoreMap
        || options.skinUndertone !== undefined || options.skinDetails !== undefined)
    ) {
      this.colorNode = vec4(applySkinUndertoneShift(base.rgb, this.uSkinUndertone), base.a);
    }

    if (options.normalScale) this.normalScale.copy(options.normalScale);
    const headSkinMask: Node<'float'> = this.tintMode === 'head-skin-iris'
      ? (rgbaMask ? rgbaMask.r.div(rgbaMask.dot(vec4(1)).max(1)) : float(1))
      : float(0);
    const hasSkinDetailMaps = Boolean(this.cosmeticDecalMap || this.wrinkleMap || this.microPoreMap);

    if (!hasSkinDetailMaps) {
      this.normalNode = normals ? normalMap(sampleMap(normals), slot?.scale.xy ?? uniform(this.normalScale)) : materialNormal;
      if (ormMap || slot) {
        const orm = ormMap ? mix(vec4(1), sampleMap(ormMap), slot?.surface.z ?? 1) : vec4(1);
        if (ormMap) this.aoNode = orm.r;
        this.roughnessNode = orm.g.mul(slot?.surface.x ?? uniform(this.roughness).onObjectUpdate(() => this.roughness));
        this.metalnessNode = orm.b.mul(slot?.surface.y ?? uniform(this.metalness).onObjectUpdate(() => this.metalness));
      }
      this.skinSssMask = this.skinLutMap && this.tintMode === 'head-skin-iris' ? headSkinMask : null;
    } else {
      const orm = ormMap ? mix(vec4(1), sampleMap(ormMap), slot?.surface.z ?? 1) : null;
      let ao: Node<'float'> = orm ? orm.r : float(1);
      const baseRoughness = uniform(this.roughness).onObjectUpdate(() => this.roughness);
      let surfaceRoughness: Node<'float'> = (orm ? orm.g : float(1)).mul(slot?.surface.x ?? baseRoughness);
      if (orm || slot) {
        this.metalnessNode = (orm ? orm.b : float(1)).mul(slot?.surface.y ?? uniform(this.metalness).onObjectUpdate(() => this.metalness));
      }

      let colorOut = this.colorNode as Node<'vec4'>;
      const melaninSource = this.tintMaskMap && this.tintMode === 'head-skin-iris'
        ? applySkinUndertoneShift(this.uTintR.rgb, this.uSkinUndertone)
        : base.rgb;
      const melanin = smoothstep(0.55, 0.06, melaninSource.dot(vec3(0.2126, 0.7152, 0.0722)).clamp(0.01, 1));

      const decal = this.cosmeticDecalMap
        ? applyCosmeticAndScarDecal({
          cosmeticDecalMap: this.cosmeticDecalMap,
          albedoRgb: colorOut.rgb,
          skinMask: this.tintMode === 'head-skin-iris' ? headSkinMask : float(1),
          melanin,
          lipTintColor: this.uLipTintColor.rgb,
          lipTintStrength: this.uLipTintStrength,
          eyeAccentStrength: this.uEyeAccentStrength,
          blushStrength: this.uBlushStrength,
          freckles: this.uFreckles,
          facialMarkIndex: this.uFacialMarkIndex,
          facialMarkUvOffset: this.uFacialMarkUvOffset,
        })
        : null;
      if (decal) {
        colorOut = vec4(decal.albedoRgb, colorOut.a);
        surfaceRoughness = surfaceRoughness.add(decal.roughnessDelta);
        ao = ao.mul(decal.aoFactor);
      }

      const normalScaleNode = slot?.scale.xy ?? uniform(this.normalScale);
      const baseNormal = normals ? sampleMap(normals).rgb.mul(2).sub(1) : vec3(0, 0, 1);
      let tangent = vec3(baseNormal.xy.mul(normalScaleNode), baseNormal.z.max(1e-4)).normalize();
      if (decal?.scarNormalTilt) {
        tangent = reorientTangentNormal(tangent, decal.scarNormalTilt);
      }

      if (this.wrinkleMap) {
        const wrinkle = sampleWrinkleDetail({
          wrinkleMap: this.wrinkleMap,
          weights: this.uWrinkleWeights,
          strength: this.uWrinkleStrength,
          baseTangent: tangent,
        });
        tangent = wrinkle.tangent;
        surfaceRoughness = surfaceRoughness.add(wrinkle.roughnessDelta);
        ao = ao.mul(wrinkle.aoFactor);
        if (wrinkle.creaseShade) {
          colorOut = vec4(colorOut.rgb.mul(wrinkle.creaseShade), colorOut.a);
        }
      }

      this.colorNode = colorOut;
      const withoutPores: AvatarSkinDetailBranch = {
        normal: normalMap(tangent.mul(0.5).add(0.5)),
        ao: ao.clamp(),
        roughness: surfaceRoughness.clamp(),
      };
      this.skinDetailWithoutPores = withoutPores;

      if (this.microPoreMap) {
        let poreZone: Node<'float'>;
        if (this.microPoreMaskMap) {
          poreZone = texture(this.microPoreMaskMap, uv()).r;
        } else {
          poreZone = this.tintMode === 'head-skin-iris' ? headSkinMask : float(1);
          if (decal) {
            poreZone = poreZone
              .mul(decal.lipMask.oneMinus())
              .mul(decal.eyeAccentMask.mul(0.85).oneMinus())
              .mul(decal.bandMask.oneMinus());
          }
        }
        const pores = sampleMicroPoreDetail({
          microPoreMap: this.microPoreMap,
          tiling: this.uMicroPoreTiling,
          strength: this.uMicroPoreStrength,
          baseTangent: tangent,
          zoneMask: poreZone,
        });
        tangent = pores.tangent;
        ao = ao.mul(pores.aoFactor);
        surfaceRoughness = surfaceRoughness.add(pores.roughnessDelta);
        this.skinDetailWithPores = {
          normal: normalMap(tangent.mul(0.5).add(0.5)),
          ao: ao.clamp(),
          roughness: surfaceRoughness.clamp(),
        };
      } else {
        this.skinDetailWithPores = withoutPores;
      }

      this.applySkinDetailBranch();
      this.skinSssMask = this.skinLutMap && this.tintMode === 'head-skin-iris'
        ? (decal ? headSkinMask.mul(decal.sssMultiplier) : headSkinMask)
        : null;
    }
    const regionMask = options.liveRegions !== false
      ? Fn(({ geometry }) => {
        const attr = geometry?.getAttribute('_region_id');
        if (!geometry || !attr) return bool(true);
        // WebGPU has no 1-component uint8/uint16 vertex format (only uint32); widen GLB scalar byte/short masks,
        // including Meshopt-decoded InterleavedBufferAttribute streams.
        if (attr.itemSize === 1 && (!(attr instanceof BufferAttribute) || !(attr.array instanceof Uint32Array))) {
          const widened = new Uint32Array(attr.count);
          for (let i = 0; i < attr.count; i++) widened[i] = attr.getX(i);
          geometry.setAttribute('_region_id', new Uint32BufferAttribute(widened, 1));
        }
        const region = varying(attribute('_region_id', 'uint'), 'vRegion').setInterpolation('flat');
        return this.uHideRegionMask.bitAnd(uint(1).shiftLeft(region)).equal(uint(0));
      })()
      : null;

    this.lodDitherEnabled = options.lodDither === true;
    if (this.lodDitherEnabled) {
      const ditherMask = lodDither();
      this.maskNode = regionMask ? and(regionMask, ditherMask) : ditherMask;
      this.maskShadowNode = lodDither();
      this.userData._avatarLodDitherEnabled = true;
    } else if (regionMask) {
      this.maskNode = regionMask;
    }
  }

  private applySkinDetailBranch(): void {
    const branch = this.poresEnabled ? this.skinDetailWithPores : this.skinDetailWithoutPores;
    if (!branch) return;
    this.normalNode = branch.normal;
    if (branch.ao) this.aoNode = branch.ao;
    if (branch.roughness) this.roughnessNode = branch.roughness;
  }

  /** Toggle tiled micro-pore sampling between Desktop-Ultra (true) and Standard (false). */
  setMicroPoreEnabled(enabled: boolean): void {
    if (!this.microPoreMap || this.poresEnabled === enabled) return;
    this.poresEnabled = enabled;
    this.applySkinDetailBranch();
    this.needsUpdate = true;
  }

  /** Update live skin detail, cosmetic, facial mark, and optional age01 uniforms in place. */
  applySkinDetails(details?: Partial<AvatarSkinDetails>, age01?: number): void {
    if (!details) {
      this.uSkinUndertone.value = 0;
      this.uFreckles.value = 0;
      this.uLipTintColor.value.set(DEFAULT_LIP_TINT_HEX);
      this.uLipTintStrength.value = 0;
      this.uEyeAccentStrength.value = 0;
      this.uBlushStrength.value = 0;
      this.uFacialMarkIndex.value = 0;
    } else {
      if (details.undertone !== undefined) {
        this.uSkinUndertone.value = resolveSkinUndertoneValue(details.undertone);
      }
      if (details.freckles !== undefined) {
        this.uFreckles.value = clamp01(details.freckles);
      }
      if (details.lipTintHex !== undefined) {
        this.uLipTintColor.value.set(details.lipTintHex);
      }
      if (details.lipTintStrength !== undefined) {
        this.uLipTintStrength.value = clamp01(details.lipTintStrength);
      }
      if (details.eyeAccentStrength !== undefined) {
        this.uEyeAccentStrength.value = clamp01(details.eyeAccentStrength);
      }
      if (details.blushStrength !== undefined) {
        this.uBlushStrength.value = clamp01(details.blushStrength);
      }
      if (details.facialMark !== undefined) {
        this.uFacialMarkIndex.value = resolveFacialMarkIndex(details.facialMark);
      }
    }
    if (age01 !== undefined) {
      this.updateWrinkleWeights(undefined, age01);
    }
  }

  /** Recompute live 4-channel uWrinkleWeights from ARKit channels and age01 without allocations. */
  updateWrinkleWeights(
    arkitWeights?: ArkitWeightsInput,
    age01?: number,
    dictionary?: Readonly<Record<string, number>>,
  ): Vector4 {
    if (age01 !== undefined) this.age01Value = clamp01(age01);
    return computeWrinkleWeightsFromArkitAndAge(arkitWeights, this.age01Value, this.uWrinkleWeights.value, {
      channelOrder: this.wrinkleChannelOrder,
      dictionary,
    });
  }

  protected tintAlbedo(base: Node<'vec4'>, rgba: Node<'vec4'>, value?: Node<'float'>): Node<'vec4'> {
    const luma = base.rgb.dot(vec3(0.2126, 0.7152, 0.0722)).max(0);
    // Lift dark-to-mid fabric luminance smoothly while keeping deep black seams dark and
    // normalizing the bright end to <= 1.0 so crisp ceramic whites never blow out or hue-shift.
    const garmentShade = luma.div(luma.add(0.06)).pow(0.55).mul(GARMENT_SHADE_NORM).clamp(0, 1);
    const strength = this.uTintStrength.clamp();
    if (this.tintMode === 'head-skin-iris') {
      // R = skin tone calibrated relative to neutral peach base with cool/neutral/warm
      // undertone shift and melanin-aware blush/AO calibration across the full skin range.
      const { skinRgb } = evaluateUndertoneAndMelaninSkin({
        baseRgb: base.rgb,
        skinColor: this.uTintR.rgb,
        skinReferenceColor: this.uSkinReferenceColor.rgb,
        undertone: this.uSkinUndertone,
      });

      // G = iris chroma/luminance recolor keeping dark pupil/limbal contrast and
      // white catchlights intact, with zero bleed onto unmasked sclera (rgba.g == 0).
      const pupilGate = smoothstep(0.015, 0.08, luma);
      const fiberLift = luma.div(luma.add(0.10)).pow(0.55).mul(1.35);
      const irisShade = mix(luma.mul(1.5), fiberLift, pupilGate);
      const maxC = base.r.max(base.g).max(base.b);
      const minC = base.r.min(base.g).min(base.b);
      const catchlight = smoothstep(0.68, 0.90, luma).mul(smoothstep(0.22, 0.05, maxC.sub(minC)));
      const irisRgb = mix(this.uTintG.rgb.mul(irisShade), base.rgb, catchlight);

      // Normalize only when channels overlap (> 1), preserving zero bleed when a channel is 0.
      // Channel B masks both eyebrows (upper face) and lips (lower face / cosmeticDecalMap.r):
      // keep lips in natural rosy vermilion harmonized with skinRgb (avoiding eyebrow-brown lipstick)
      // while tinting eyebrows with uTintB.
      const total = rgba.dot(vec4(1));
      const norm = total.max(1);
      const wR = rgba.r.div(norm).mul(strength);
      const wG = rgba.g.div(norm).mul(strength);
      const isLip = uv().y.smoothstep(0.36, 0.42);
      const wLip = rgba.b.mul(isLip).div(norm).mul(strength);
      const bBrow = rgba.b.mul(isLip.oneMinus());
      const baSum = bBrow.add(rgba.a);
      const wBA = baSum.div(norm).mul(strength);
      const baDye = this.uTintB.mul(bBrow).add(this.uTintA.mul(rgba.a)).div(baSum.max(1e-5)).mul(value ?? garmentShade);
      const skinRatio = skinRgb.div(base.rgb.max(vec3(0.05))).clamp(0.08, 1.30);
      const naturalLipRgb = base.rgb.mul(skinRatio).mul(vec3(1.06, 0.86, 0.84));
      const keep = float(1).sub(wR.add(wG).add(wLip).add(wBA)).clamp();
      const blended = base.rgb.mul(keep).add(skinRgb.mul(wR)).add(irisRgb.mul(wG)).add(naturalLipRgb.mul(wLip)).add(baDye.mul(wBA));
      return vec4(blended, base.a);
    }
    // Normalize filtered overlaps without amplifying near-zero atlas padding.
    // Coverage preserves original albedo where every channel is zero.
    const total = rgba.dot(vec4(1));
    const tintR = this.slotTints ? this.slotTints.r : this.uTintR;
    const tintG = this.slotTints ? this.slotTints.g : this.uTintG;
    const tintB = this.slotTints ? this.slotTints.b : this.uTintB;
    const tintA = this.slotTints ? this.slotTints.a : this.uTintA;
    const dye = tintR.mul(rgba.r).add(tintG.mul(rgba.g))
      .add(tintB.mul(rgba.b)).add(tintA.mul(rgba.a)).div(total.max(1e-5));
    const amount = total.clamp().mul(strength);
    const shade = value ?? (this.tintMode === 'linear-luma' ? luma.clamp(0, 1) : garmentShade);
    const unmaskedRefLuma = this.uUnmaskedTintReferenceColor.rgb.dot(vec3(0.2126, 0.7152, 0.0722)).max(0.05);
    const unmaskedRgb = this.uUnmaskedTintColor.rgb.mul(luma.div(unmaskedRefLuma).clamp(0, 2.2));
    const unmaskedWeight = this.uUnmaskedTintStrength.clamp().mul(this.slotUnmasked ?? 1);
    const baseRgb = mix(base.rgb, unmaskedRgb, unmaskedWeight);
    return vec4(mix(baseRgb, dye.mul(shade), amount), base.a);
  }

  protected setupBindNormal(_builder: NodeBuilder): void {
    // The gradient of the ellipsoid is (p - center) / radii^2. Transfer
    // before Three.js skins normalLocal so animated heads retain the same field.
    const radii = this.uFaceRadii.abs().max(1e-5);
    const gradient = positionGeometry.sub(this.uFaceCenter).div(radii.mul(radii));
    const smooth = gradient.div(gradient.length().max(1e-6));
    const amount = this.uFaceNormalBlend.clamp().mul(this.uCelStrength.clamp());
    const blended = mix(normalLocal, smooth, amount);
    normalLocal.assign(blended.length().greaterThan(1e-6).select(blended.normalize(), normalLocal));
  }

  override setupPosition(builder: NodeBuilder): Node {
    this.setupBindNormal(builder);
    return super.setupPosition(builder);
  }

  override setupLightingModel(): PhysicalLightingModel {
    const skinSss = this.skinLutMap && this.tintMode === 'head-skin-iris'
      ? {
        skinLutMap: this.skinLutMap,
        strength: this.uSkinSssStrength,
        skinMask: this.skinSssMask ?? float(1),
      }
      : undefined;
    return new AvatarLightingModel(this.uCelStrength, skinSss);
  }
}

export function createAvatarMaterial(options: AvatarMaterialOptions = {}): AvatarMaterial {
  return new AvatarMaterial(options);
}

/** Separate, optional inverted hull pass. _INK is lowercased by GLTFLoader. */
export function createInkOutlineMaterial(options: { color?: ColorRepresentation; thickness?: number } = {}) {
  const material = new MeshBasicNodeMaterial({ color: options.color ?? 0x121320, side: BackSide });
  material.name = 'Avatar_Ink';
  const ink = attribute('_ink', 'float').clamp();
  const width = float(Math.max(0, options.thickness ?? 0.002));
  material.positionNode = positionLocal.add(normalLocal.normalize().mul(ink).mul(width));
  material.maskNode = ink.greaterThan(0);
  return material;
}
