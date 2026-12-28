import {
  Color, MeshPhysicalNodeMaterial, MeshStandardNodeMaterial,
  Vector2, type ColorRepresentation, type Material, type Node, type Texture,
} from 'three/webgpu';
import {
  atan, bitangentView, dot, float, materialClearcoatRoughness, materialNormal, materialOpacity, materialRoughness,
  mix, normalView, normalViewGeometry,
  parallaxDirection, positionViewDirection, sRGBTransferEOTF, sRGBTransferOETF, smoothstep, texture, uniform, uv, vec3,
} from 'three/tsl';
import { clamp01 } from './arkitNames.js';
import { assertTextureFormat } from './avatarMaterialNodes.js';

export interface RealisticEyeMaterialOptions {
  /** One projected sRGB iris/sclera tile, using glTF UVs with V = 0 at the top. */
  map?: Texture | null;
  irisParallaxDepth?: number;
  irisUvCenter?: Vector2;
  irisUvRadius?: number;
  pupilScale?: number;
  limbalDarken?: number;
  scleraTint?: ColorRepresentation;
  scleraVesselStrength?: number;
  scleraVesselColor?: ColorRepresentation;
  /** Undo portrait_face.eye_map's fixed sRGB lid tint. Auto-detected for eye_L/R. */
  bakedLidShadow?: boolean;
  upperLidShadow?: number;
  lowerLidShadow?: number;
  upperLidClearance?: number;
  lowerLidClearance?: number;
  gazePitch?: number;
  blinkAmount?: number;
  eyeRoughness?: number;
}

export interface RealisticLidState {
  blink?: number;
  wide?: number;
  squint?: number;
  /** Radians, positive up, like TutorFaceDriver.leftEyePitchRad. */
  gazePitch?: number;
}

const CORNEA_IOR = 1.376;

function isPortraitTile(map: Texture | null) {
  return /^eye_[LR]$/i.test(map?.name ?? '');
}

// Trace the refracted view ray through a shallow bowl, in units of iris radii.
// The maximum slope after refraction is 1/sqrt(ior^2 - 1). Limiting the depth
// to 0.42 radii keeps the displacement below (1 - r), even at grazing angles.
function irisCoordinates(eye: RealisticEyeMaterial) {
  const radius = eye.uIrisUvRadius.max(1e-5);
  const point = uv().sub(eye.uIrisUvCenter).div(radius);
  const r = point.length();
  // Three supplies a skinned tangent frame or reconstructs it from UV derivatives.
  const view = parallaxDirection as Node<'vec3'>;
  const xy = view.xy.div(dot(view, view).max(1e-12).sqrt());
  const slope = xy.div(float(CORNEA_IOR ** 2).sub(dot(xy, xy)).max(1e-12).sqrt());
  const depth = eye.uIrisParallaxDepth.div(radius).clamp(0, 0.42);
  const bowl = r.mul(r).oneMinus().clamp().mul(smoothstep(0.76, 1, r).oneMinus());
  const recessed = point.sub(slope.mul(depth).mul(bowl));

  // Map the dilated pupil back to the source disk. Pin the outer iris fibers
  // and limbus so pupil changes cannot stretch the sclera or the eyelid shadow.
  const pupil = eye.uPupilScale.clamp(0.65, 1.45);
  const pin = smoothstep(pupil.mul(0.3), 0.96, recessed.length());
  const dilated = recessed.mul(mix(pupil.reciprocal(), float(1), pin));
  const iris = smoothstep(0.975, 1, r).oneMinus();
  const sampleUV = uv().add(dilated.sub(point).mul(radius).mul(iris));
  return { point, r, iris, dilated, sampleUV };
}

// Pale blue-gray stroma with radial fibers, a warm inner collarette and a
// dark pupil. Catchlights belong to the independently lit wet surface.
function proceduralIris(point: Node<'vec2'>) {
  const r = point.length();
  const angle = atan(point.y, point.x.add(1e-6));
  const footprint = point.fwidth().length();
  const detail = smoothstep(0.012, 0.05, footprint).oneMinus();
  const strands = angle.mul(51).add(r.mul(7)).sin().mul(0.12)
    .add(angle.mul(93).sub(r.mul(4)).sin().mul(0.075))
    .add(angle.mul(137).add(r.mul(13)).sin().mul(0.04)).mul(detail);
  const blue = vec3(0.27, 0.35, 0.42).mul(strands.add(1)).mul(smoothstep(0.76, 1, r).mul(0.38).oneMinus());
  const inner = smoothstep(0.31, 0.52, r.add(strands.mul(0.18)));
  const stroma = mix(vec3(0.36, 0.29, 0.17), blue, inner);
  const edge = footprint.mul(0.48).clamp(0.008, 0.05);
  return mix(vec3(0.003, 0.006, 0.011), stroma, smoothstep(float(0.3).sub(edge), edge.add(0.3), r));
}

// Differentiate signed distances before taking abs, even at the centerline.
// Below a pixel, share coverage between adjacent samples and conserve width.
function scleraVessels(point: Node<'vec2'>, r: Node<'float'>) {
  const x = point.x.abs(), y = point.y;
  const corner = smoothstep(1.05, 1.34, r).mul(smoothstep(1.12, 1.84, x));
  const line = (d: Node<'float'>, width: number) => {
    const pixels = d.fwidth().max(0.0001).reciprocal();
    const radius = pixels.mul(width);
    const edge = d.abs().mul(pixels).sub(radius.max(0.5));
    return smoothstep(-0.5, 0.5, edge).oneMinus().mul(radius.mul(2).min(1));
  };
  const vein = (offset: number, phase: number, branch: number) => {
    const t = x.mul(8 + phase).add(point.x.mul(2.7)).add(phase);
    const wander = t.sin().mul(0.036).add(t.mul(2.73).sin().mul(0.011));
    const path = y.sub(wander).sub(offset).sub(x.sub(1.9).mul(offset * -0.37));
    const fork = float(branch).sub(x).max(0);
    const child = path.add(fork.mul(t.sin().mul(0.09).add(offset > 0 ? 0.38 : -0.46)));
    return line(path, 0.007).max(line(child, 0.004).mul(smoothstep(0, 0.065, fork)).mul(0.74));
  };
  return corner.mul(vein(-0.23, 1.4, 1.81).max(vein(0.12, 3.8, 1.7)).max(vein(0.38, 6.1, 1.94)));
}

function lidVisibility(eye: RealisticEyeMaterial, point: Node<'vec2'>) {
  // In globe UVs the lids travel down when looking up. The lower margin
  // follows less of the globe rotation. Both meet on the same arc at closure.
  const pitch = eye.uGazePitch.clamp(-0.7, 0.7).sin();
  const curve = point.x.pow2().min(4);
  const lower = eye.uLowerLidClearance.clamp(0, 1.25).mul(0.84).sub(curve.mul(0.10)).add(pitch.mul(1.26));
  const upper = curve.mul(0.14).sub(0.62).add(pitch.mul(0.85));
  const open = eye.uUpperLidClearance.clamp(0, 1.25).mul(eye.uBlinkAmount.clamp().oneMinus());
  const margin = mix(lower, upper.min(lower), open);
  const top = smoothstep(-0.22, 0.26, point.y.sub(margin)).oneMinus().mul(eye.uUpperLidShadow.clamp());
  const bottom = smoothstep(-0.19, 0.12, point.y.sub(lower)).mul(eye.uLowerLidShadow.clamp());
  return top.max(bottom).oneMinus();
}

/** One instance per eye, so a wink can shadow either lash line independently. */
export class RealisticEyeMaterial extends MeshStandardNodeMaterial {
  readonly uIrisParallaxDepth = uniform(0.045).setName('uIrisParallaxDepth');
  readonly uIrisUvCenter = uniform(new Vector2(0.5, 0.5)).setName('uIrisUvCenter');
  readonly uIrisUvRadius = uniform(0.24).setName('uIrisUvRadius');
  readonly uPupilScale = uniform(1).setName('uPupilScale');
  readonly uLimbalDarken = uniform(0.35).setName('uLimbalDarken');
  readonly uScleraTint = uniform(new Color('#f6f0ea')).setName('uScleraTint');
  readonly uScleraVesselStrength = uniform(0.18).setName('uScleraVesselStrength');
  readonly uScleraVesselColor = uniform(new Color('#c76d6a')).setName('uScleraVesselColor');
  readonly uUpperLidShadow = uniform(0.42).setName('uUpperLidShadow');
  readonly uLowerLidShadow = uniform(0.16).setName('uLowerLidShadow');
  readonly uUpperLidClearance = uniform(1).setName('uUpperLidClearance');
  readonly uLowerLidClearance = uniform(1).setName('uLowerLidClearance');
  readonly uGazePitch = uniform(0).setName('uGazePitch');
  readonly uBlinkAmount = uniform(0).setName('uBlinkAmount');
  readonly uEyeRoughness = uniform(0.18).setName('uEyeRoughness');
  private bakedLidShadow: boolean;

  constructor(options: RealisticEyeMaterialOptions = {}) {
    super();
    this.name = 'RealisticEyeInterior';
    this.map = options.map ?? null;
    assertTextureFormat(this.map, 'Eye albedo', { ldr: true });
    this.uIrisParallaxDepth.value = options.irisParallaxDepth ?? this.uIrisParallaxDepth.value;
    if (options.irisUvCenter) this.uIrisUvCenter.value.copy(options.irisUvCenter);
    this.uIrisUvRadius.value = options.irisUvRadius ?? this.uIrisUvRadius.value;
    this.uPupilScale.value = Math.max(0.65, Math.min(1.45, options.pupilScale ?? 1));
    this.uLimbalDarken.value = options.limbalDarken ?? this.uLimbalDarken.value;
    if (options.scleraTint !== undefined) this.uScleraTint.value.set(options.scleraTint);
    this.uScleraVesselStrength.value = clamp01(options.scleraVesselStrength ?? this.uScleraVesselStrength.value);
    if (options.scleraVesselColor !== undefined) this.uScleraVesselColor.value.set(options.scleraVesselColor);
    this.bakedLidShadow = options.bakedLidShadow ?? isPortraitTile(this.map);
    this.uUpperLidShadow.value = options.upperLidShadow ?? this.uUpperLidShadow.value;
    this.uLowerLidShadow.value = options.lowerLidShadow ?? this.uLowerLidShadow.value;
    this.uUpperLidClearance.value = options.upperLidClearance ?? 1;
    this.uLowerLidClearance.value = options.lowerLidClearance ?? 1;
    this.uGazePitch.value = options.gazePitch ?? 0;
    this.uBlinkAmount.value = clamp01(options.blinkAmount ?? 0);
    this.uEyeRoughness.value = options.eyeRoughness ?? this.uEyeRoughness.value;
    this.setupEyeNodes();
  }

  /** Clearances describe the pre-blink aperture. A legacy driver can still
   * update just the blink without leaving a stale, twice-applied closure. */
  setLidState({ blink = 0, wide = 0, squint = 0, gazePitch = 0 }: RealisticLidState): void {
    this.uBlinkAmount.value = clamp01(blink);
    this.uUpperLidClearance.value = 1 + 0.22 * clamp01(wide) - 0.2 * clamp01(squint);
    this.uLowerLidClearance.value = 1 + 0.06 * clamp01(wide) - 0.72 * clamp01(squint);
    this.uGazePitch.value = Number.isFinite(gazePitch) ? gazePitch : 0;
  }

  override copy(source: Material): this {
    const controls = (['uIrisParallaxDepth', 'uIrisUvCenter', 'uIrisUvRadius', 'uPupilScale',
      'uLimbalDarken', 'uScleraTint', 'uScleraVesselStrength', 'uScleraVesselColor',
      'uUpperLidShadow', 'uLowerLidShadow', 'uUpperLidClearance', 'uLowerLidClearance',
      'uGazePitch', 'uBlinkAmount', 'uEyeRoughness'] as const)
      .map(key => ({ key, node: this[key] }));
    super.copy(source);
    if (source instanceof RealisticEyeMaterial) {
      this.bakedLidShadow = source.bakedLidShadow;
      // NodeMaterial.copy shares nodes. A cloned fellow eye needs its own
      // blink, pupil and calibration, while retaining the same texture.
      for (const { key, node } of controls) {
        const value = source[key].value;
        node.value = typeof value === 'number' ? value : value.clone();
        Object.assign(this, { [key]: node });
      }
      this.setupEyeNodes();
    }
    return this;
  }

  private setupEyeNodes(): void {
    const { point, r, iris, dilated, sampleUV } = irisCoordinates(this);
    const sclera = this.uScleraTint.rgb;
    const stroma = smoothstep(0.966, 1.05, r).oneMinus();
    let base: Node<'vec3'>;
    if (this.map) {
      let tile: Node<'vec3'> = texture(this.map, sampleUV).rgb;
      if (this.bakedLidShadow) {
        // Invert only the exported sclera ramp, in the baker's color space.
        const lid = smoothstep(0.25, 1.15, point.y.negate()).mul(stroma.oneMinus());
        const srgb = sRGBTransferOETF(tile) as Node<'vec3'>;
        const restored = srgb.add(vec3(26, 28, 24).mul(lid.div(255)));
        tile = sRGBTransferEOTF(restored.clamp()) as Node<'vec3'>;
      }
      base = tile.mul(mix(sclera, vec3(1), iris));
    } else {
      base = mix(sclera, proceduralIris(dilated), stroma);
    }
    // The portrait tile falls to ~30% of mid-iris luminance before shading.
    // Bring its outer band to the procedural base (~70%) before darkening
    // once. Keep unknown tiles on the gentler, uncalibrated response.
    const portrait = isPortraitTile(this.map);
    const limbus = smoothstep(portrait ? 0.75 : 0.8, 0.965, r).mul(stroma);
    const darken = this.uLimbalDarken.clamp();
    const edge = portrait ? darken.oneMinus().mul(0.7 / 0.3) : darken.mul(this.map ? 0.5 : 1).oneMinus();
    const ring = mix(float(1), edge, limbus);
    const corner = smoothstep(1.03, 2.03, r);
    const warmth = mix(vec3(1), vec3(1, 0.89, 0.84), corner);
    const vessels = scleraVessels(point, r).mul(this.uScleraVesselStrength.clamp());
    const tissue = mix(base.mul(ring).mul(warmth), this.uScleraVesselColor.rgb, vessels);
    this.colorNode = tissue.mul(lidVisibility(this, point));
    this.normalNode = materialNormal;
    this.aoNode = corner.mul(0.23).oneMinus();
    this.roughness = this.uEyeRoughness.value;
    this.roughnessNode = this.uEyeRoughness.clamp();
    this.metalness = 0;
  }
}

export function createRealisticEyeInteriorMaterial(options: RealisticEyeMaterialOptions = {}): RealisticEyeMaterial {
  return new RealisticEyeMaterial(options);
}

export interface RealisticWetEyeMaterialOptions {
  color?: ColorRepresentation;
  /** Face-on coverage. The Fresnel ramp increases it gently toward the rim. */
  opacity?: number;
  roughness?: number;
  clearcoat?: number;
  clearcoatRoughness?: number;
  ior?: number;
  specularIntensity?: number;
}

function wetSurface(name: string, options: Required<RealisticWetEyeMaterialOptions>, rimGain: number) {
  const material = new MeshPhysicalNodeMaterial({
    ...options, metalness: 0, transparent: true, depthWrite: false, depthTest: true,
  });
  material.name = name;
  // Refraction is handled by the iris. No screen-space transmission buffer
  // or opaque white diffuse layer is needed for the wet catchlight.
  const fresnel = dot(normalView, positionViewDirection).abs().clamp().oneMinus().pow(5);
  material.opacityNode = materialOpacity.mul(fresnel.mul(rimGain).add(1)).clamp();
  return material;
}

/** Transparent outer dome, with a dark diffuse base to preserve iris contrast. */
export function createRealisticCorneaMaterial(options: RealisticWetEyeMaterialOptions = {}): MeshPhysicalNodeMaterial {
  return wetSurface('RealisticCornea', {
    color: 0x080c10, opacity: 0.055, roughness: 0.02, clearcoat: 1, clearcoatRoughness: 0.015,
    ior: CORNEA_IOR, specularIntensity: 1, ...options,
  }, 3.5);
}

export interface RealisticTearLineMaterialOptions extends RealisticWetEyeMaterialOptions {
  meniscusStrength?: number;
}

/** Lower-lid meniscus and warm inner caruncle. V runs across the wet strip. */
export function createRealisticTearLineMaterial(options: RealisticTearLineMaterialOptions = {}) {
  const { meniscusStrength = 0.65, ...wet } = options;
  const material = wetSurface('RealisticTearLine', {
    color: 0xcb8179, opacity: 0.16, roughness: 0.03, clearcoat: 1, clearcoatRoughness: 0.02,
    ior: 1.336, specularIntensity: 1, ...wet,
  }, 1.65);
  const uMeniscusStrength = uniform(clamp01(meniscusStrength)).setName('uMeniscusStrength');
  const slope = uv().y.mul(2).sub(1).mul(uMeniscusStrength.clamp()).mul(0.95);
  const arc = slope.pow2().oneMinus().max(0.001).sqrt();
  // r187 exposes the UV-derived view bitangent as an untyped MathNode.
  const across = bitangentView as unknown as Node<'vec3'>;
  const curved = normalViewGeometry.mul(arc).add(across.mul(slope)).normalize();
  material.normalNode = curved;
  material.clearcoatNormalNode = curved;
  // Three filters geometric normals only. Spread the GGX lobe over roughly
  // one pixel of the meniscus arc so a subpixel glint survives camera motion.
  // GGX alpha is perceptual roughness squared.
  const filtered = slope.fwidth().mul(0.6).min(0.2).sqrt();
  material.roughnessNode = materialRoughness.max(filtered);
  material.clearcoatRoughnessNode = materialClearcoatRoughness.max(filtered);
  return Object.assign(material, { uMeniscusStrength });
}
