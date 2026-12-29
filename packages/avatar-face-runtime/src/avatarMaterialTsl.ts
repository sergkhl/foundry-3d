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
import {
  AvatarLightingModel, StudioStandardNodeMaterial, assertTextureFormat, hasRgbaChannels, isLdrTexture, isLinear, slotLayer,
} from './avatarMaterialNodes.ts';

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
  readonly tintMode: AvatarTintMode;
  readonly tintMaskMap: Texture | null;
  readonly lodDitherEnabled: boolean;
  readonly sourceMaps: Pick<AvatarMaterialOptions, 'map' | 'normalMap' | 'ormMap' | 'tintMaskMap'>;
  private readonly slotUnmasked: Node<'float'> | null = null;
  private readonly slotTints: {
    r: Node<'vec3'>;
    g: Node<'vec3'>;
    b: Node<'vec3'>;
    a: Node<'vec3'>;
  } | null = null;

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
    const { map, normalMap: normals, ormMap, tintMaskMap } = options;
    assertTextureFormat(normals, 'Normal map', { linear: true });
    assertTextureFormat(ormMap, 'ORM map', { linear: true });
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
    this.colorNode = base;
    if (this.tintMaskMap) {
      const mask = this.tintMaskMap;
      if (!isLinear(mask) || mask.premultiplyAlpha || !isLdrTexture(mask) || !hasRgbaChannels(mask)) {
        throw new Error('Tint masks require four independent linear UASTC channels');
      }
      const rgba = sampleMap(mask).clamp().mul(slot?.surface.w ?? 1);
      this.colorNode = Fn(() => this.tintAlbedo(base, rgba))();
    }
    if (options.normalScale) this.normalScale.copy(options.normalScale);
    this.normalNode = normals ? normalMap(sampleMap(normals), slot?.scale.xy ?? uniform(this.normalScale)) : materialNormal;
    if (ormMap || slot) {
      const orm = ormMap ? mix(vec4(1), sampleMap(ormMap), slot?.surface.z ?? 1) : vec4(1);
      if (ormMap) this.aoNode = orm.r;
      this.roughnessNode = orm.g.mul(slot?.surface.x ?? uniform(this.roughness).onObjectUpdate(() => this.roughness));
      this.metalnessNode = orm.b.mul(slot?.surface.y ?? uniform(this.metalness).onObjectUpdate(() => this.metalness));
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

  protected tintAlbedo(base: Node<'vec4'>, rgba: Node<'vec4'>, value?: Node<'float'>): Node<'vec4'> {
    const luma = base.rgb.dot(vec3(0.2126, 0.7152, 0.0722)).max(0);
    // Lift dark-to-mid fabric luminance smoothly while keeping deep black seams dark
    // and preserving surface crease/normal detail across the full dye luminance range.
    const garmentShade = luma.div(luma.add(0.06)).pow(0.55).mul(1.12);
    const strength = this.uTintStrength.clamp();
    if (this.tintMode === 'head-skin-iris') {
      // R = skin tone calibrated relative to neutral peach base so light (#F6DEC8)
      // to deep (#5B3724) keeps natural blush, warmth, and AO without flat washout.
      const ref = this.uSkinReferenceColor.rgb.max(vec3(0.08));
      const refLuma = ref.dot(vec3(0.2126, 0.7152, 0.0722)).max(0.08);
      const relLuma = luma.div(refLuma).clamp(0, 2.2);
      const relDetail = base.rgb.div(ref).clamp(0, 2.4);
      const rawMod = mix(vec3(relLuma), relDetail, float(0.65));
      const over = rawMod.sub(1).max(0);
      const skinMod = rawMod.min(1).add(over.div(over.add(1)).mul(0.25));
      const skinRgb = this.uTintR.rgb.mul(skinMod);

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
      const total = rgba.dot(vec4(1));
      const norm = total.max(1);
      const wR = rgba.r.div(norm).mul(strength);
      const wG = rgba.g.div(norm).mul(strength);
      const baSum = rgba.b.add(rgba.a);
      const wBA = baSum.div(norm).mul(strength);
      const baDye = this.uTintB.mul(rgba.b).add(this.uTintA.mul(rgba.a)).div(baSum.max(1e-5)).mul(value ?? garmentShade);
      const keep = float(1).sub(wR.add(wG).add(wBA)).clamp();
      const blended = base.rgb.mul(keep).add(skinRgb.mul(wR)).add(irisRgb.mul(wG)).add(baDye.mul(wBA));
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
    const shade = value ?? (this.tintMode === 'linear-luma' ? luma : garmentShade);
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
    return new AvatarLightingModel(this.uCelStrength);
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
