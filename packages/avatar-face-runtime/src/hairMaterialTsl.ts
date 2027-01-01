// Hair optics adapted from vibegameengine/mesh-2-hair (6_hairShaderMaterial.ts).
// Copyright (c) 2026 VibeGameEngine, MIT. See ../LICENSE.mesh-2-hair.
import {
  DoubleSide, FrontSide, RedFormat, RGFormat, Vector3, type BufferGeometry, type LightingModelDirectInput, type Node, type NodeBuilder,
  type PhysicalLightingModel, type SkinnedMesh, type Texture, type UniformNode,
} from 'three/webgpu';
import {
  Fn, If, ambientOcclusion, atan, attribute, cross, diffuseContribution, dot, float, luminance, materialOpacity, mix, modelViewMatrix,
  normalLocal, normalView, normalViewGeometry, positionGeometry, positionView, positionViewDirection,
  reference, referenceBuffer, smoothstep, tangentGeometry, tangentLocal, texture, uint, uniform, uv, varying, vec2, vec3, vec4,
} from 'three/tsl';
import {
  DEFAULT_HAIR_ALPHA_CUTOFF,
  resolveHairAlphaMode,
  type HairAlphaResolution,
} from '@foundry-3d/webgpu-kit';
import { clamp01 } from './arkitNames.ts';
import { AvatarMaterial, type AvatarMaterialOptions } from './avatarMaterialTsl.ts';
import { AvatarLightingModel, assertTextureFormat, slotLayer } from './avatarMaterialNodes.ts';

export type AvatarHairAlphaMode = 'opaque' | 'mask' | 'alphaHash' | 'blend';

export interface AvatarHairAlphaModeOptions {
  /** Alpha cutoff threshold for 'mask' mode (clamped to [0, 1], default: preserved cutoff or 0.38). */
  alphaCutoff?: number;
  /** Enable MSAA alpha-to-coverage on depth-writing card modes. */
  alphaToCoverage?: boolean;
  /** Render double-sided cards (default: true for non-opaque modes, false for opaque). */
  doubleSide?: boolean;
  /** Start of the 0.04-wide edge ramp for hash or MSAA coverage. */
  hashAlphaFloor?: number;
}

export interface AvatarHairAlphaResolution extends Omit<HairAlphaResolution, 'alphaMode'> {
  readonly alphaMode: AvatarHairAlphaMode;
  readonly alphaToCoverage?: boolean;
}

export interface AvatarHairMaterialOptions extends Omit<AvatarMaterialOptions,
  'faceCenter' | 'faceRadii' | 'faceNormalBlend' | 'liveRegions' | 'slots'> {
  /** Bind-space ellipsoid in meters. A vec3 proxyNormal attribute takes priority. */
  hairCenter?: Vector3;
  hairRadii?: Vector3;
  normalTransfer?: number;
  /** Signed UV flow encoded as linear RG in [0, 1]. +V runs from root to tip. */
  flowMap?: Texture | null;
  /** Linear R relief, optionally G ambient visibility and B strand ID. */
  depthMap?: Texture | null;
  /** RGB/RGBA depth maps default to rgb (R=relief, G=ambient visibility, B=strandId). Single-channel and legacy 16:1 maps default to r. */
  depthMapChannels?: 'r' | 'rgb';
  strandIdVariation?: number;
  /** Ignore atlas tangents when their direction has no relation to the groom. */
  tangentMode?: 'auto' | 'cranial';
  /** Use bind-space height when the hair has arbitrary atlas UVs. */
  rootMode?: 'uv' | 'height';
  anisotropy?: number;
  primaryShift?: number;
  specSharpness?: number;
  secondaryShift?: number;
  secondaryStrength?: number;
  rimTransmission?: number;
  rootAO?: number;
  fiberDetail?: number;
  alphaMode?: AvatarHairAlphaMode;
  alphaCutoff?: number;
  /** Start of the 0.04-wide edge ramp for hash or MSAA coverage. Zero preserves the authored alpha. */
  hashAlphaFloor?: number;
  /** Deterministic rejection in the shadow pass of hashed or blended cards. */
  shadowAlphaCutoff?: number;
  alphaToCoverage?: boolean;
  /** Fixed dielectric studio cards with no cel bands. General grooms
   * with editable metalness, cel strength or a mixed mask use the full model. */
  studioCards?: boolean;
  /** Optional vertex weight for a mesh that also contains non-hair surfaces. */
  hairMask?: Node<'float'>;
}

function depthChannels(map: Texture | null): 'r' | 'rgb' {
  if (!map || map.format === RedFormat || map.format === RGFormat) return 'r';
  // The legacy 16:1 2048x128 portrait atlas shares the hair_blonde_depth name
  // with unrelated G/B packing; keep it on single-channel relief.
  const width = map.width || (map.image as { width?: number } | undefined)?.width || 0;
  const height = map.height || (map.image as { height?: number } | undefined)?.height || 0;
  if (map.name === 'hair_blonde_depth' && height > 0 && width === 16 * height) return 'r';
  return 'rgb';
}

// WGSL select evaluates both branches, including at a pole or with L == -V.
function safeNormalize3(v: Node<'vec3'>, fallback: Node<'vec3'>): Node<'vec3'> {
  const lengthSq = dot(v, v);
  const unit = v.div(lengthSq.max(1e-12).sqrt());
  return lengthSq.greaterThan(1e-10).select(unit, fallback);
}

// Keep the fallback finite on degenerate UV frames without divergent control
// flow in the overlapping studio cards. A zero-length input never reaches rsqrt.
function cardDirection(v: Node<'vec3'>, fallback: Node<'vec3'>): Node<'vec3'> {
  const d = dot(v, v);
  const unit = v.mul(d.max(1e-12).inverseSqrt());
  return vec3(d).greaterThan(vec3(1e-10)).select(unit, fallback);
}

function transferNormal(hair: AvatarHairMaterial, weight: Node<'float'>, hasProxy: boolean) {
  const radii = hair.uHairRadii.abs().max(1e-5);
  const proxy = hasProxy ? attribute('proxyNormal', 'vec3') :
    positionGeometry.sub(hair.uHairCenter).div(radii.mul(radii));
  const original = safeNormalize3(normalLocal, vec3(0, 1, 0));
  const sculpt = safeNormalize3(proxy, original);
  const blended = mix(original, sculpt, hair.uNormalTransfer.clamp().mul(weight));
  normalLocal.assign(safeNormalize3(blended, original));
}

// Three skins tangentLocal only for authored tangents. A cranial axis is a
// direction (w = 0), so head roll must rotate it without applying translation.
function cranialAxis(mesh: SkinnedMesh) {
  const down = vec4(0, -1, 0, 0);
  if (!mesh.isSkinnedMesh) return down;
  const joints = attribute('skinIndex', 'uvec4'), weights = attribute('skinWeight', 'vec4');
  // The ReferenceNode declaration omits its buffer element accessor.
  const buffer = referenceBuffer('skeleton.boneMatrices', 'mat4', mesh.skeleton.bones.length, null);
  const bones = buffer as typeof buffer & { element(i: Node<'uint'>): Node<'mat4'> };
  const axis = reference('bindMatrix', 'mat4', null).mul(down);
  const rotate = (i: Node<'uint'>) => bones.element(i).mul(axis);
  const posed = rotate(joints.x).mul(weights.x).add(rotate(joints.y).mul(weights.y))
    .add(rotate(joints.z).mul(weights.z)).add(rotate(joints.w).mul(weights.w));
  return reference('bindMatrixInverse', 'mat4', null).mul(posed);
}

function strandTangent(builder: NodeBuilder, hair: AvatarHairMaterial, hasTangent: boolean) {
  // All lighting vectors are in view space. The double cross projects the
  // crown-to-tip axis onto the deformed volume, independent of the UV seams.
  const n = normalViewGeometry;
  const cranial = !hair.flowMap && (hair.tangentMode === 'cranial' || !hasTangent);
  const axis = cranial ? cranialAxis(builder.object as SkinnedMesh) : vec4(0, -1, 0, 0);
  const down = varying(modelViewMatrix.mul(axis).xyz, 'vHairDown');
  const pole = n.z.abs().lessThan(0.9).select(vec3(0, 0, 1), vec3(1, 0, 0));
  const crown = safeNormalize3(cross(n, cross(down, n)), safeNormalize3(cross(n, pole), vec3(1, 0, 0)));
  const flowMap = hair.flowMap;
  if (cranial) return crown;

  let axisU: Node<'vec3'>, axisV: Node<'vec3'>;
  if (hasTangent) {
    // tangentLocal has already passed through Three's skinning and instancing.
    const view = modelViewMatrix.mul(vec4(tangentLocal, 0)).xyz;
    if (hair.studioCards && flowMap) {
      const frame = varying(vec4(view, tangentGeometry.w), 'vHairTangent');
      const t = frame.xyz;
      // Store the authored handedness with the tangent in one slot. Keep
      // the crown fallback on degenerate tangents and mirrored UV seams.
      const fallback = cardDirection(cross(n, cross(down, n)), cross(n, pole).normalize());
      const u = cardDirection(t.sub(n.mul(dot(n, t))), fallback);
      const v = cardDirection(cross(n, u).mul(frame.w), fallback);
      const flow = texture(flowMap, uv()).rg.mul(2).sub(1);
      return cardDirection(u.mul(flow.x).add(v.mul(flow.y)), v);
    }
    const t = varying(view, 'vHairTangent');
    axisU = safeNormalize3(t.sub(n.mul(dot(n, t))), crown);
    if (!flowMap) return axisU;
    axisV = safeNormalize3(cross(n, axisU).mul(tangentGeometry.w), crown);
  } else {
    if (!flowMap) return crown;
    // Reconstruct the signed UV frame for cards without a baked glTF tangent.
    // Remove the pixel footprint before testing the length in meters. Otherwise
    // a close-up of a small card can look like a degenerate UV chart.
    const s = uv(), dx = s.dFdx(), dy = s.dFdy();
    const u = positionView.dFdx().mul(dy.y).sub(positionView.dFdy().mul(dx.y));
    const v = positionView.dFdy().mul(dx.x).sub(positionView.dFdx().mul(dy.x));
    const det = dx.x.mul(dy.y).sub(dx.y.mul(dy.x));
    const scale = det.sign().div(det.abs().max(1e-12));
    axisU = safeNormalize3(u.mul(scale), cross(crown, n));
    axisV = safeNormalize3(v.mul(scale), crown);
  }
  const flow = texture(flowMap, uv()).rg.mul(2).sub(1);
  return safeNormalize3(axisU.mul(flow.x).add(axisV.mul(flow.y)), axisV);
}

/** Per-fragment terms shared by all directional, point and spot lights. */
function fiberSurface(material: AvatarMaterial, hair: AvatarHairMaterial, weight: Node<'float'>, source?: BufferGeometry) {
  // Merging can synthesize tangents and pad UVs. Keep the source groom's frame.
  const hasUV = source?.hasAttribute('uv'), hasTangent = source?.hasAttribute('tangent');
  const useUV = (builder: NodeBuilder) => hair.rootMode === 'uv' && (hasUV ?? builder.geometry?.hasAttribute('uv'));
  const tip = Fn(builder => {
    if (useUV(builder)) return uv().y.clamp();
    const height = positionGeometry.y.sub(hair.uHairCenter.y).div(hair.uHairRadii.y.abs().max(1e-5));
    return height.oneMinus().mul(0.72).clamp();
  })();
  const depth = hair.depthMap ? texture(hair.depthMap, uv()) : null;
  const relief = depth ? depth.r.clamp() : float(1);
  const packed = hair.depthMapChannels === 'rgb' ? depth : null;
  const visibility = packed ? mix(float(1), packed.g.clamp(), float(0.24)) : float(1);
  const strand = packed ? packed.b.clamp().mul(2).sub(1).mul(hair.uStrandIdVariation.clamp()) : float(0);
  const root = smoothstep(0, 0.52, tip).oneMinus().mul(hair.uRootAO.clamp()).mul(0.72).oneMinus();
  const cavity = relief.oneMinus().mul(hair.uRootAO.clamp()).mul(0.55).oneMinus();
  const ao = root.mul(cavity).mul(visibility).clamp(0.14, 1);
  const mapAO = material.aoNode as Node<'float'> | null;
  material.aoNode = mix(float(1), ao, weight).mul(mapAO ?? 1);

  const grain = Fn(builder => {
    let phase: Node<'float'>;
    if (useUV(builder)) {
      phase = uv().x.mul(2 * Math.PI * 41).add(uv().y.mul(4).sin());
    } else {
      // Use azimuth around the bind-space volume for atlas or UV-free hair.
      // Vary the spacing so repeated grooves do not look like a comb.
      const p = positionGeometry.sub(hair.uHairCenter).div(hair.uHairRadii.abs().max(1e-5));
      const azimuth = atan(p.x, p.z.add(1e-6));
      phase = azimuth.mul(324).add(azimuth.mul(97).add(p.y.mul(3)).sin().mul(1.4));
    }
    // Fade out each harmonic as its projected frequency approaches Nyquist.
    const width = phase.fwidth();
    return phase.sin().mul(0.6).mul(smoothstep(1.2, Math.PI, width).oneMinus())
      .add(phase.mul(1.75).sin().mul(0.4).mul(smoothstep(0.7, Math.PI / 1.75, width).oneMinus()));
  })();
  const detail = grain.mul(hair.uFiberDetail.clamp());
  const albedo = material.colorNode as Node<'vec4'>;
  const value = detail.mul(0.16).add(strand.mul(0.42)).mul(weight).add(1);
  material.colorNode = vec4(albedo.rgb.mul(value), albedo.a);
  const groove = hair.depthMap ? relief.sub(0.5).mul(0.16).mul(hair.uFiberDetail.clamp()) : float(0);
  const tangent = Fn(builder => strandTangent(builder, hair, hasTangent ?? builder.geometry?.hasAttribute('tangent') ?? false))();
  const shift = detail.mul(0.055).add(groove).add(strand.mul(0.19));
  // A studio card has no normal map. Shifting its unit tangent along the
  // orthogonal surface normal cannot collapse either lobe to zero.
  const shifted = (amount: Node<'float'>) => {
    const axis = tangent.add(normalView.mul(amount));
    return hair.studioCards ? axis.normalize() : safeNormalize3(axis, tangent);
  };
  const r = shifted(hair.uPrimaryShift.add(shift));
  const trt = shifted(hair.uSecondaryShift.sub(shift.mul(1.2)));

  // TT takes a shorter path through pigment. Lift linear luminance toward its
  // square root with one gain for all channels, preserving dye hue and black.
  const pigment = diffuseContribution.div(luminance(diffuseContribution).max(0.01).sqrt());
  const warmth = smoothstep(0, 0.15, pigment.r.sub(pigment.b));
  const tint = pigment.mul(mix(vec3(1), vec3(1.22, 0.88, 0.68), warmth));
  const fresnel = dot(normalView, positionViewDirection).abs().clamp().oneMinus().pow(4.2);
  const rim = tint.mul(fresnel).mul(tip.mul(0.65).add(0.35)).mul(hair.uRimTransmission.max(0));
  return {
    tangent,
    r,
    trt,
    rim,
    warmth,
    exposure: hair.depthMap ? smoothstep(0.12, 0.72, relief) : float(1),
  };
}

function strandSpecular(t: Node<'vec3'>, h: Node<'vec3'>, exponent: Node<'float'>, card: boolean) {
  const th = dot(t, h).clamp(-1, 1);
  const sinSquared = th.mul(th).oneMinus().max(1e-4);
  // Match the ribbon lobe on overlapping cards. The half exponent consumes
  // squared sin(theta) directly, avoiding two square roots per studio light.
  const lobe = card ? sinSquared.pow(exponent.mul(0.5)) : sinSquared.sqrt().pow(exponent);
  return smoothstep(-1, 0, th).mul(lobe);
}

class HairLightingModel extends AvatarLightingModel {
  private readonly hair: AvatarHairMaterial;
  private surface: ReturnType<typeof fiberSurface>;
  private readonly cel: Node<'float'>;
  private readonly mask: Node<'float'> | null;
  private readonly sharpness: Node<'float'>;
  private readonly sheenColor: Node<'vec3'>;
  private readonly glintColor: Node<'vec3'>;
  private readonly cards: LightingModelDirectInput[] = [];

  constructor(
    hair: AvatarHairMaterial,
    surface: ReturnType<typeof fiberSurface>,
    cel: UniformNode<'float', number>,
    mask: Node<'float'> | null,
  ) {
    super(cel);
    this.hair = hair;
    this.surface = surface;
    this.cel = cel.clamp();
    this.mask = mask;
    this.sharpness = hair.uSpecSharpness.max(4);
    this.sheenColor = mix(vec3(1, 0.97, 0.92), diffuseContribution, 0.18).mul(0.24);
    this.glintColor = diffuseContribution.mul(2.8).add(vec3(0.14, 0.09, 0.05))
      .mul(hair.uSecondaryStrength.max(0)).mul(this.cel.mul(0.65).oneMinus());
  }

  override start(builder: NodeBuilder): void {
    // Keep derivatives, flow sampling and both shifted tangents outside the
    // per-light branches. Each lighting model belongs to one shader build.
    if (this.mask) {
      const s = this.surface;
      this.surface = {
        tangent: s.tangent.toConst('hairTangent'), r: s.r.toConst('hairR'),
        trt: s.trt.toConst('hairTRT'), rim: s.rim.toConst('hairTT'),
        warmth: s.warmth.toConst('hairWarmth'), exposure: s.exposure,
      };
    }
    super.start(builder);
  }

  override direct(input: LightingModelDirectInput, builder: NodeBuilder): void {
    const light = input.lightColor as Node<'vec3'>;
    const mask = this.mask;
    if (!mask) {
      if (!this.hair.studioCards) this.directHair(input, light);
      else this.cards.push(input);
      return;
    }
    // Keep the accumulators outside conditional blocks so Three initializes
    // them once. Only a fractional mask needs both BRDFs for the same pixel.
    const directDiffuse = vec3(0).toVar(), directSpecular = vec3(0).toVar();
    const branch = { ...input, reflectedLight: { ...input.reflectedLight, directDiffuse, directSpecular } };
    const radiance = light.toConst();
    If(mask.lessThan(1), () => {
      super.direct({ ...branch, lightColor: radiance.mul(mask.oneMinus()) }, builder);
    });
    If(mask.greaterThan(0), () => {
      this.directHair(branch, radiance.mul(mask));
    });
    (input.reflectedLight.directDiffuse as Node<'vec3'>).addAssign(directDiffuse);
    (input.reflectedLight.directSpecular as Node<'vec3'>).addAssign(directSpecular);
  }

  override indirect(builder: NodeBuilder): void {
    // r188 calls indirect after visiting the analytic lights. Evaluate the
    // studio's four directions together before adding the environment.
    const lights = this.cards;
    if (lights.length === 4) this.directCards(lights);
    else for (const light of lights) this.directHair(light, light.lightColor as Node<'vec3'>);
    super.indirect(builder);
  }

  private directCards(lights: LightingModelDirectInput[]): void {
    const { hair, surface } = this;
    const directions = lights.map(input => (input.lightDirection as Node<'vec3'>).toConst());
    // Light colors already carry per-light attenuation and PCF visibility.
    const rgb = lights.map(input => (input.lightColor as Node<'vec3'>).toConst());
    const v = positionViewDirection;
    const half = directions.map(l => cardDirection(l.add(v), surface.tangent).toConst());
    const project = (axis: Node<'vec3'>, vectors: Node<'vec3'>[]) =>
      vec4(dot(axis, vectors[0]!), dot(axis, vectors[1]!), dot(axis, vectors[2]!), dot(axis, vectors[3]!));
    const nl = project(normalView, directions).toConst();
    const lobe = (axis: Node<'vec3'>, exponent: Node<'float'>) => {
      const d = project(axis, half).toConst();
      const sine = d.pow2().oneMinus().max(1e-4);
      return smoothstep(vec4(-1), vec4(0), d).mul(sine.pow(vec4(exponent.mul(0.5))));
    };
    const wrap = nl.add(0.32).mul(1 / 1.32).clamp();
    const primary = lobe(surface.r, this.sharpness);
    const secondary = lobe(surface.trt, this.sharpness.mul(0.45));

    // Accumulate each lobe in light space first. Apply dye, exposure and AO
    // once per fiber, including on both sides of the translucent undercoat.
    const sum = (weight: Node<'vec4'>, colors: Node<'vec3'>[] = rgb) =>
      colors[0]!.mul(weight.x).add(colors[1]!.mul(weight.y)).add(colors[2]!.mul(weight.z)).add(colors[3]!.mul(weight.w));
    const diffuse = sum(wrap).mul(diffuseContribution).mul(1 / Math.PI);
    const back = project(v, directions).negate().clamp().pow2();
    const tt = back.mul(smoothstep(vec4(-0.45), vec4(0.2), nl));
    const neutral = rgb.map(light => vec3(luminance(light)).min(light.mul(3)));
    const transmission = mix(sum(tt, neutral), sum(tt), surface.warmth).mul(surface.rim);
    const gate = nl.add(0.32).clamp();
    const specular = sum(primary.mul(gate)).mul(this.sheenColor).add(sum(secondary.mul(gate)).mul(this.glintColor));
    const { directDiffuse, directSpecular } = lights[0]!.reflectedLight;
    (directDiffuse as Node<'vec3'>).addAssign(diffuse.add(transmission).mul(ambientOcclusion));
    (directSpecular as Node<'vec3'>).addAssign(
      specular.mul(hair.uAnisotropy.max(0)).mul(surface.exposure).mul(ambientOcclusion),
    );
  }

  private directHair(input: LightingModelDirectInput, lightColor: Node<'vec3'>): void {
    const { hair, surface } = this;
    const n = normalView, v = positionViewDirection, l = input.lightDirection as Node<'vec3'>;
    const h = safeNormalize3(l.add(v), surface.tangent);
    const nl = dot(n, l);
    const cel = this.cel;
    const wrap = nl.add(0.32).div(1.32).clamp();

    // Scheuermann's two shifted Kajiya-Kay lobes. The broad TRT reflection
    // passes through pigment twice. The narrower surface reflection stays clean.
    const card = hair.alphaMode !== 'opaque';
    const primary = strandSpecular(surface.r, h, this.sharpness, card);
    const secondary = strandSpecular(surface.trt, h, this.sharpness.mul(0.45), card);
    const weights = vec2(wrap, primary).toVar();
    // The uniform is live, but at zero the entire draw can skip the three cel bands.
    If(cel.greaterThan(0), () => {
      const bands = smoothstep(0.29, 0.31, weights.x).mul(0.54).add(smoothstep(0.68, 0.7, weights.x).mul(0.46));
      const ring = smoothstep(0.54, 0.66, weights.y);
      weights.assign(mix(weights, vec2(bands, ring), cel));
    });
    const diffuse = diffuseContribution.mul(weights.x).mul(1 / Math.PI);
    const sheen = this.sheenColor.mul(weights.y);
    const glint = this.glintColor.mul(secondary);
    const gate = nl.add(0.32).clamp().mul(surface.exposure);
    const specular = sheen.add(glint).mul(hair.uAnisotropy.max(0)).mul(gate);

    // Approximate Marschner TT forward scattering. Light color already includes
    // distance, spot falloff and shadows. Occlusion also suppresses buried fibers.
    const back = dot(l.negate(), v).clamp().pow2();
    const light = lightColor.mul(ambientOcclusion);
    // Keep cool and silver dyes legible under warm backlights. Limit the
    // correction per channel so a saturated light cannot supply a missing hue.
    const neutral = vec3(luminance(light)).min(light.mul(3));
    const transmission = surface.rim.mul(back).mul(smoothstep(-0.45, 0.2, nl))
      .mul(mix(neutral, light, surface.warmth));
    const directDiffuse = input.reflectedLight.directDiffuse as Node<'vec3'>;
    const directSpecular = input.reflectedLight.directSpecular as Node<'vec3'>;
    directDiffuse.addAssign(diffuse.mul(light).add(transmission));
    directSpecular.addAssign(specular.mul(light));
  }
}

export class AvatarHairMaterial extends AvatarMaterial {
  readonly uHairCenter = uniform(new Vector3()).setName('uHairCenter');
  readonly uHairRadii = uniform(new Vector3(0.1, 0.13, 0.11)).setName('uHairRadii');
  readonly uNormalTransfer = uniform(0.7).setName('uNormalTransfer');
  readonly uAnisotropy = uniform(0.65).setName('uAnisotropy');
  readonly uPrimaryShift = uniform(-0.14).setName('uPrimaryShift');
  readonly uSpecSharpness = uniform(96).setName('uSpecSharpness');
  readonly uSecondaryShift = uniform(0.22).setName('uSecondaryShift');
  readonly uSecondaryStrength = uniform(0.38).setName('uSecondaryStrength');
  readonly uRimTransmission = uniform(0.8).setName('uRimTransmission');
  readonly uRootAO = uniform(0.55).setName('uRootAO');
  readonly uFiberDetail = uniform(0.35).setName('uFiberDetail');
  readonly uStrandIdVariation = uniform(0.14).setName('uStrandIdVariation');
  readonly uShadowAlphaCutoff = uniform(0.35).setName('uShadowAlphaCutoff');
  alphaMode: AvatarHairAlphaMode;
  readonly flowMap: Texture | null;
  readonly depthMap: Texture | null;
  readonly depthMapChannels: 'r' | 'rgb';
  readonly tangentMode: 'auto' | 'cranial';
  readonly rootMode: 'uv' | 'height';
  readonly studioCards: boolean;
  readonly hairMask: Node<'float'> | null;
  private readonly surface: ReturnType<typeof fiberSurface>;
  private readonly baseAlphaNode: Node<'float'>;
  private readonly baseAlbedoNode: Node<'vec4'>;
  private hashAlphaFloorValue: number;
  private maskCutoffValue: number;
  private blendCoverageMultiplier: Node<'float'> | null = null;
  private alphaInitialized = false;
  private appliedHashFloor = -1;
  private appliedMaskCutoff = -1;
  private readonly initOptions: AvatarHairMaterialOptions;

  constructor(options: AvatarHairMaterialOptions = {}) {
    super({ ...options, liveRegions: false });
    this.initOptions = { ...options };
    this.name = 'AvatarHair';
    this.flowMap = options.flowMap ?? null;
    this.depthMap = options.depthMap ?? null;
    this.depthMapChannels = options.depthMapChannels ?? depthChannels(this.depthMap);
    assertTextureFormat(this.flowMap, 'flowMap', { linear: true, unpremultiplied: true });
    assertTextureFormat(this.depthMap, 'depthMap', { linear: true, unpremultiplied: true });
    this.alphaMode = options.alphaMode ?? 'opaque';
    this.hashAlphaFloorValue = clamp01(options.hashAlphaFloor ?? 0);
    this.maskCutoffValue = clamp01(options.alphaCutoff ?? DEFAULT_HAIR_ALPHA_CUTOFF);
    this.tangentMode = options.tangentMode ?? 'auto';
    this.rootMode = options.rootMode ?? 'uv';
    this.hairMask = options.hairMask?.clamp() ?? null;
    this.studioCards = !!options.studioCards && this.alphaMode !== 'opaque' && !!this.flowMap &&
      !this.normalMap && !this.hairMask && !options.ormMap && this.metalness === 0 && this.uCelStrength.value === 0;
    if (this.studioCards) this.metalnessNode = float(0);
    if (options.hairCenter) this.uHairCenter.value.copy(options.hairCenter);
    if (options.hairRadii) this.uHairRadii.value.copy(options.hairRadii);
    this.uNormalTransfer.value = clamp01(options.normalTransfer ?? this.uNormalTransfer.value);
    this.uAnisotropy.value = options.anisotropy ?? this.uAnisotropy.value;
    this.uPrimaryShift.value = options.primaryShift ?? this.uPrimaryShift.value;
    this.uSpecSharpness.value = options.specSharpness ?? this.uSpecSharpness.value;
    this.uSecondaryShift.value = options.secondaryShift ?? this.uSecondaryShift.value;
    this.uSecondaryStrength.value = options.secondaryStrength ?? this.uSecondaryStrength.value;
    this.uRimTransmission.value = options.rimTransmission ?? this.uRimTransmission.value;
    this.uRootAO.value = clamp01(options.rootAO ?? this.uRootAO.value);
    this.uFiberDetail.value = clamp01(options.fiberDetail ?? this.uFiberDetail.value);
    this.uStrandIdVariation.value = clamp01(options.strandIdVariation ?? this.uStrandIdVariation.value);
    this.uShadowAlphaCutoff.value = clamp01(options.shadowAlphaCutoff ?? this.uShadowAlphaCutoff.value);
    // Keep alpha independent of fiberSurface's RGB computations. Otherwise
    // even discarded texels evaluate the strand relief and procedural grain.
    this.baseAlphaNode = (this.colorNode as Node<'vec4'>).a;
    this.surface = fiberSurface(this, this, this.hairMask ?? float(1));
    this.baseAlbedoNode = this.colorNode as Node<'vec4'>;
    if (this.alphaMode !== 'opaque') {
      this.userData.hairGeometryStyle = 'cards';
      this.userData.hairMaskCutoff = this.maskCutoffValue;
      this.configureAlphaState(this.alphaMode, {
        alphaCutoff: this.maskCutoffValue,
        alphaToCoverage: options.alphaToCoverage ?? false,
        doubleSide: true,
        hashAlphaFloor: this.hashAlphaFloorValue,
      });
    } else {
      this.alphaInitialized = true;
      this.appliedHashFloor = this.hashAlphaFloorValue;
      this.appliedMaskCutoff = this.maskCutoffValue;
    }
  }

  get hashAlphaFloor(): number {
    return this.hashAlphaFloorValue;
  }

  get maskCutoff(): number {
    return this.maskCutoffValue;
  }

  /**
   * Optional coverage multiplier applied to `opacityNode` while `alphaMode === 'blend'`
   * (for example root ramp easing on soft portrait scalp layers), preserved across
   * in-place alpha mode transitions.
   */
  setBlendCoverageMultiplier(multiplier: Node<'float'> | null): void {
    this.blendCoverageMultiplier = multiplier;
    if (this.alphaMode === 'blend') {
      this.setupCoverage(this.baseAlphaNode, this.hashAlphaFloorValue, this.maskCutoffValue);
      this.needsUpdate = true;
    }
  }

  private configureAlphaState(
    mode: AvatarHairAlphaMode,
    options: { alphaCutoff: number; alphaToCoverage: boolean; doubleSide: boolean; hashAlphaFloor: number },
  ): boolean {
    const nextSide = options.doubleSide ? DoubleSide : FrontSide;
    const nextTransparent = mode === 'blend';
    const nextDepthWrite = mode !== 'blend';
    const nextPremultiplied = mode === 'blend';
    const nextForceSinglePass = mode === 'blend';
    const nextAlphaHash = mode === 'alphaHash';
    const nextAlphaToCoverage = mode === 'mask' || mode === 'alphaHash' ? options.alphaToCoverage : false;
    const nextCutoff = clamp01(options.alphaCutoff);
    const nextHashFloor = clamp01(options.hashAlphaFloor);
    const useHashedRamp = (nextAlphaHash || nextAlphaToCoverage) && nextHashFloor > 0;
    const nextAlphaTest = mode === 'mask' && !useHashedRamp ? nextCutoff : 0;

    const changed = !this.alphaInitialized
      || this.alphaMode !== mode
      || this.side !== nextSide
      || this.transparent !== nextTransparent
      || this.depthWrite !== nextDepthWrite
      || this.premultipliedAlpha !== nextPremultiplied
      || this.forceSinglePass !== nextForceSinglePass
      || this.alphaHash !== nextAlphaHash
      || this.alphaToCoverage !== nextAlphaToCoverage
      || this.alphaTest !== nextAlphaTest
      || (mode !== 'opaque' && this.appliedHashFloor !== nextHashFloor)
      || (mode === 'mask' && this.appliedMaskCutoff !== nextCutoff);

    if (!changed) return false;

    this.alphaMode = mode;
    this.side = nextSide;
    this.transparent = nextTransparent;
    this.depthWrite = nextDepthWrite;
    this.premultipliedAlpha = nextPremultiplied;
    this.forceSinglePass = nextForceSinglePass;
    this.alphaHash = nextAlphaHash;
    this.alphaToCoverage = nextAlphaToCoverage;
    this.alphaTest = nextAlphaTest;
    this.alphaInitialized = true;
    this.appliedHashFloor = nextHashFloor;
    this.appliedMaskCutoff = nextCutoff;

    if (mode === 'opaque') {
      this.colorNode = this.baseAlbedoNode;
      this.opacityNode = null;
      this.maskNode = null;
      this.maskShadowNode = null;
    } else {
      this.setupCoverage(this.baseAlphaNode, nextHashFloor, nextCutoff);
    }
    return true;
  }

  private setupCoverage(baseAlpha: Node<'float'>, hashFloor: number, maskCutoff: number): void {
    // Reset coverage nodes before rebuilding so in-place switches never leak stale pass hooks.
    this.maskNode = null;
    this.maskShadowNode = null;
    // For alpha coverage Renderer._getShadowNodes multiplies map.a * colorNode.a but
    // ignores opacityNode. Move the shared albedo alpha to opacityNode for
    // the beauty pass, leaving the renderer's single map factor in shadows.
    const albedo = this.baseAlbedoNode;
    // Array textures stay on the layered path in AvatarMaterial. Sample
    // their coverage directly so shadow shaders never need the fiber BRDF.
    const map = this.sourceMaps.map;
    const alpha = !map ? float(1) : this.map ? texture(map, uv()).a : texture(map, uv()).depth(slotLayer).a;
    const shadowFactor = Fn(builder => {
      const opacity = reference('opacity', 'float', this);
      return this.vertexColors && builder.geometry?.getAttribute('color')?.itemSize === 4
        ? opacity.mul(attribute('color', 'vec4').a) : opacity;
    })();
    this.colorNode = Fn(builder => {
      if (builder.material && 'isShadowPassMaterial' in builder.material) {
        return vec4(0, 0, 0, this.map ? shadowFactor : shadowFactor.mul(alpha));
      }
      return vec4(albedo.rgb, 1);
    })();
    // Confine stochastic or MSAA coverage to the same narrow transition.
    // The interior of a combed lock must cover every sample, even over white.
    let coverage = baseAlpha;
    if ((this.alphaHash || this.alphaToCoverage) && hashFloor > 0) {
      const start = Math.min(hashFloor, 0.96);
      // Prefilter the coverage by just under one mip. Color and strand
      // relief still use the original footprint, as does shadow coverage.
      const matte = this.map ? texture(this.map, uv()).bias(float(0.8)).a : baseAlpha;
      coverage = smoothstep(start, start + 0.04, matte);
      // r188 runs maskNode before diffuse color and the stochastic threshold.
      // Transparent gutters cannot pass either test, so reject them up front.
      this.maskNode = coverage.greaterThan(0);
      if (this.alphaMode === 'mask') {
        // r188 would widen the ramp again with fwidth(alphaTest). Use the
        // authored, unbiased cutoff only in the single-sample shadow pass.
        this.maskShadowNode = alpha.mul(shadowFactor).greaterThan(maskCutoff);
        this.alphaTest = 0;
      }
    }
    this.opacityNode = this.alphaMode === 'blend' && this.blendCoverageMultiplier
      ? materialOpacity.mul(coverage).mul(this.blendCoverageMultiplier)
      : materialOpacity.mul(coverage);
    if (this.alphaMode === 'blend') {
      // MRT velocity does not blend. Empty texels must leave the visible
      // surface's vector intact. Three applies COLOR_0.a to beauty separately.
      this.maskNode = baseAlpha.mul(shadowFactor).greaterThan(1 / 255);
    }
    // The shadow override copies alphaTest, but neither alphaHash nor
    // alphaToCoverage. maskShadowNode discards depth without requiring
    // transmitted shadow maps, unlike castShadowNode.
    if (this.alphaHash || this.alphaMode === 'blend') {
      this.maskShadowNode = alpha.mul(shadowFactor).greaterThan(this.uShadowAlphaCutoff.clamp());
    }
  }

  protected override setupBindNormal(builder: NodeBuilder): void {
    transferNormal(this, this.hairMask ?? float(1), builder.geometry?.hasAttribute('proxyNormal') ?? false);
  }

  override tintAlbedo(base: Node<'vec4'>, rgba: Node<'vec4'>): Node<'vec4'> {
    // Lift dark melanin while keeping painted strand contrast and texture alpha.
    const luma = base.rgb.dot(vec3(0.2126, 0.7152, 0.0722));
    const dyeValue = luma.max(0).sqrt().mul(0.7).add(0.3);
    const dyed = super.tintAlbedo(base, rgba, dyeValue);
    return this.hairMask ? mix(base, dyed, this.hairMask) : dyed;
  }

  override setupLightingModel(): PhysicalLightingModel {
    return new HairLightingModel(this, this.surface, this.uCelStrength, this.hairMask);
  }

  /**
   * Switch between `'opaque'`, `'mask'`, `'alphaHash'`, and `'blend'` in place on the
   * same `AvatarHairMaterial` instance (keeping borrowed textures and velocity hooks intact).
   * Returns true when any material state changed and sets `needsUpdate = true`.
   */
  setAlphaMode(mode: AvatarHairAlphaMode, options: AvatarHairAlphaModeOptions = {}): boolean {
    if (options.hashAlphaFloor !== undefined) {
      this.hashAlphaFloorValue = clamp01(options.hashAlphaFloor);
    }
    if (options.alphaCutoff !== undefined) {
      this.maskCutoffValue = clamp01(options.alphaCutoff);
      if (this.userData?.hairGeometryStyle === 'cards' || mode !== 'opaque') {
        this.userData.hairMaskCutoff = this.maskCutoffValue;
      }
    }
    const changed = this.configureAlphaState(mode, {
      alphaCutoff: this.maskCutoffValue,
      alphaToCoverage: options.alphaToCoverage ?? (mode === 'mask' ? this.alphaToCoverage : false),
      doubleSide: options.doubleSide ?? (mode !== 'opaque'),
      hashAlphaFloor: this.hashAlphaFloorValue,
    });
    if (changed) this.needsUpdate = true;
    return changed;
  }

  /**
   * Apply a `@foundry-3d/webgpu-kit` `HairAlphaResolution` (or extended `AvatarHairAlphaResolution`)
   * in place on this material without destroying or reconstructing the material instance.
   * Sculpted solid hair meshes stay opaque; hybrid V-cambered hair cards switch cleanly
   * between `'mask'`, `'alphaHash'`, `'blend'`, and `'opaque'` (plus `alphaToCoverage`).
   * Returns true when any material state changed (and sets `needsUpdate = true`).
   */
  applyHairAlphaResolution(resolution: AvatarHairAlphaResolution): boolean {
    const isCardSurface =
      this.userData?.hairGeometryStyle === 'cards'
      || this.alphaMode !== 'opaque'
      || this.alphaHash
      || this.alphaTest > 0;
    if (!isCardSurface && resolution.alphaMode !== 'blend') {
      const sculpted = resolveHairAlphaMode({
        tier: resolution.tier,
        geometryStyle: 'sculpted',
        enableTraa: resolution.useTraa,
      });
      return this.setAlphaMode(sculpted.alphaMode, {
        alphaCutoff: sculpted.alphaCutoff,
        alphaToCoverage: false,
        doubleSide: sculpted.doubleSide,
      });
    }

    const storedCutoff = typeof this.userData?.hairMaskCutoff === 'number'
      ? this.userData.hairMaskCutoff
      : (this.alphaTest > 0 ? this.alphaTest : this.maskCutoffValue);
    this.userData.hairGeometryStyle = 'cards';
    this.userData.hairMaskCutoff = storedCutoff;

    if (resolution.alphaMode === 'blend') {
      return this.setAlphaMode('blend', {
        alphaCutoff: storedCutoff,
        alphaToCoverage: false,
        doubleSide: resolution.doubleSide,
      });
    }
    if (resolution.alphaMode === 'opaque') {
      return this.setAlphaMode('opaque', {
        alphaCutoff: storedCutoff,
        alphaToCoverage: false,
        doubleSide: resolution.doubleSide,
      });
    }

    const resolved = resolveHairAlphaMode({
      tier: resolution.tier,
      geometryStyle: 'cards',
      enableTraa: resolution.useTraa,
      isFilmExport: resolution.tier === 'film16spp'
        || (resolution.alphaMode === 'alphaHash' && !resolution.useTraa),
      alphaCutoff: storedCutoff,
    });
    return this.setAlphaMode(resolved.alphaMode, {
      alphaCutoff: storedCutoff,
      alphaToCoverage: resolution.alphaToCoverage ?? false,
      doubleSide: resolution.doubleSide,
    });
  }

  /**
   * Copy live scalar/color uniforms from another `AvatarHairMaterial` without
   * mutating shader graph structure or cloning textures.
   */
  syncParametersFrom(source: AvatarHairMaterial): void {
    this.color.copy(source.color);
    this.roughness = source.roughness;
    this.metalness = source.metalness;
    this.opacity = source.opacity;
    this.uCelStrength.value = source.uCelStrength.value;
    this.uHairCenter.value.copy(source.uHairCenter.value);
    this.uHairRadii.value.copy(source.uHairRadii.value);
    this.uNormalTransfer.value = source.uNormalTransfer.value;
    this.uAnisotropy.value = source.uAnisotropy.value;
    this.uPrimaryShift.value = source.uPrimaryShift.value;
    this.uSpecSharpness.value = source.uSpecSharpness.value;
    this.uSecondaryShift.value = source.uSecondaryShift.value;
    this.uSecondaryStrength.value = source.uSecondaryStrength.value;
    this.uRimTransmission.value = source.uRimTransmission.value;
    this.uRootAO.value = source.uRootAO.value;
    this.uFiberDetail.value = source.uFiberDetail.value;
    this.uStrandIdVariation.value = source.uStrandIdVariation.value;
    this.uShadowAlphaCutoff.value = source.uShadowAlphaCutoff.value;
    this.uTintR.value.copy(source.uTintR.value);
    this.uTintG.value.copy(source.uTintG.value);
    this.uTintB.value.copy(source.uTintB.value);
    this.uTintA.value.copy(source.uTintA.value);
    this.uTintStrength.value = source.uTintStrength.value;
    this.uUnmaskedTintColor.value.copy(source.uUnmaskedTintColor.value);
    this.uUnmaskedTintReferenceColor.value.copy(source.uUnmaskedTintReferenceColor.value);
    this.uUnmaskedTintStrength.value = source.uUnmaskedTintStrength.value;
  }

  /**
   * Create a lean sibling `AvatarHairMaterial` compiled strictly for `resolution`
   * while borrowing the exact same Texture instances (zero `texture.clone()`).
   * Swapping cached siblings on a mesh avoids warm shader/pipeline recompiles
   * across Standard (`mask`) <-> Ultra (`alphaHash`) toggles with zero fragment overhead.
   */
  cloneForAlphaResolution(resolution: AvatarHairAlphaResolution): AvatarHairMaterial {
    const variant = new AvatarHairMaterial({
      ...this.initOptions,
      alphaMode: resolution.alphaMode,
      alphaCutoff: this.maskCutoffValue,
      alphaToCoverage: resolution.alphaToCoverage ?? false,
      hashAlphaFloor: this.hashAlphaFloorValue,
    });
    variant.name = this.name;
    variant.userData = { ...this.userData };
    variant.syncParametersFrom(this);
    if (this.blendCoverageMultiplier) {
      variant.setBlendCoverageMultiplier(this.blendCoverageMultiplier);
    }
    variant.applyHairAlphaResolution(resolution);
    return variant;
  }

  /** Static convenience helper delegating to `material.applyHairAlphaResolution(resolution)`. */
  static applyHairAlphaResolution(material: AvatarHairMaterial, resolution: AvatarHairAlphaResolution): boolean {
    return material.applyHairAlphaResolution(resolution);
  }

  /** Retain this groom's optical controls and independent palette on a baked body. */
  forSlot(layer: number, options: AvatarMaterialOptions, source: BufferGeometry): AvatarMaterial {
    return new HairSlotMaterial(this, layer, options, source);
  }
}

class HairSlotMaterial extends AvatarMaterial {
  private readonly hair: AvatarHairMaterial;
  private readonly slotWeight: Node<'float'>;
  private readonly weight: Node<'float'>;
  private readonly hasProxy: boolean;
  private readonly surface: ReturnType<typeof fiberSurface>;

  // Three's Material.clone() constructs the destination without arguments.
  constructor(hair = new AvatarHairMaterial(), layer = 0, options: AvatarMaterialOptions = {},
    source?: BufferGeometry) {
    super({ ...options, liveRegions: false });
    this.hair = hair;
    // Suit and hair can both use a complete RGBA palette in the same draw.
    this.uTintR.setName('uSuitTintR');
    this.uTintG.setName('uSuitTintG');
    this.uTintB.setName('uSuitTintB');
    this.uTintA.setName('uSuitTintA');
    this.uTintStrength.setName('uSuitTintStrength');
    this.uUnmaskedTintColor.setName('uSuitUnmaskedTintColor');
    this.uUnmaskedTintReferenceColor.setName('uSuitUnmaskedTintReferenceColor');
    this.uUnmaskedTintStrength.setName('uSuitUnmaskedTintStrength');
    this.slotWeight = slotLayer.equal(uint(layer)).select(float(1), float(0));
    this.weight = hair.hairMask ? this.slotWeight.mul(hair.hairMask) : this.slotWeight;
    this.hasProxy = source?.hasAttribute('proxyNormal') ?? false;
    this.surface = fiberSurface(this, hair, this.weight, source);
  }

  protected override setupBindNormal(): void {
    transferNormal(this.hair, this.weight, this.hasProxy);
  }

  protected override tintAlbedo(base: Node<'vec4'>, rgba: Node<'vec4'>): Node<'vec4'> {
    return mix(super.tintAlbedo(base, rgba), this.hair.tintAlbedo(base, rgba), this.slotWeight);
  }

  override setupLightingModel(): PhysicalLightingModel {
    return new HairLightingModel(this.hair, this.surface, this.uCelStrength, this.weight);
  }
}

export function createAvatarHairMaterial(options: AvatarHairMaterialOptions = {}): AvatarHairMaterial {
  return new AvatarHairMaterial(options);
}
