import {
  AdditiveBlending, Color, EquirectangularReflectionMapping, MeshStandardMaterial, Node, Vector2,
  type ColorRepresentation, type LightingModelDirectInput, type Material, type MeshPhysicalNodeMaterial,
  type MeshStandardNodeMaterial, type NodeBuilder, type Texture, type UniformNode,
} from 'three/webgpu';
import {
  atan, attribute, bitangentView, diffuseContribution, dot, equirectUV, float, materialEnvRotation,
  materialNormal, materialOpacity, materialRoughness,
  mix, normalView, normalViewGeometry, parallaxDirection, positionGeometry, positionViewDirection,
  smoothstep, tangentView, texture, uniform, uv, vec2, vec3, vec4,
} from 'three/tsl';
import { clamp01 } from './arkitNames.ts';
import {
  StudioLightingModel, StudioPhysicalNodeMaterial, StudioStandardNodeMaterial, assertTextureFormat,
} from './avatarMaterialNodes.ts';

export interface RealisticEyeMaterialOptions {
  /** One projected sRGB iris/sclera tile, using glTF UVs with V = 0 at the top. */
  map?: Texture | null;
  irisParallaxDepth?: number;
  irisUvCenter?: Vector2;
  irisUvRadius?: number;
  /** True for linearized polar UVs (default). Pass false for legacy nonuniform GNM eye UVs. */
  irisUvLinear?: boolean;
  pupilScale?: number;
  limbalDarken?: number;
  scleraTint?: ColorRepresentation;
  /** Opposite-side concave refracted iris caustic / translucent SSS strength. */
  irisSssStrength?: number;
  upperLidShadow?: number;
  lowerLidShadow?: number;
  upperLidClearance?: number;
  lowerLidClearance?: number;
  gazePitch?: number;
  gazeYaw?: number;
  blinkAmount?: number;
  /** Moist sclera roughness. Iris stroma stays matte behind the cornea. */
  eyeRoughness?: number;
}

export interface RealisticLidState {
  blink?: number;
  wide?: number;
  squint?: number;
  /** Radians, positive up, like TutorFaceDriver.leftEyePitchRad. */
  gazePitch?: number;
  /** Radians, positive character-left, like TutorFaceDriver.leftEyeYawRad. */
  gazeYaw?: number;
}

const CORNEA_IOR = 1.376;
const PUPIL_BASE_RADIUS = 0.30;
const LEGACY_UV_EXPONENT = 0.58;
const ORBITAL_YAW_SCALE = 2.1;

function lidClearances(wide = 0, squint = 0) {
  const w = clamp01(wide), s = clamp01(squint);
  return {
    upper: 1 + 0.22 * w - 0.2 * s,
    lower: 1 + 0.06 * w - 0.72 * s,
  };
}

// Compute orbital-space eyelid shadow visibility in [0, 1] (1 = fully unshadowed).
// Offsetting by gazeYaw keeps the arched lid shadow anchored to the orbital aperture
// when the eyeball rotates horizontally; calibrated pitch avoids lower-iris overshadowing.
function orbitalLidVisibility(
  point: Node<'vec2'>,
  blink: Node<'float'>,
  upperClearance: Node<'float'>,
  lowerClearance: Node<'float'>,
  upperShadow: Node<'float'>,
  lowerShadow: Node<'float'>,
  gazePitch: Node<'float'>,
  gazeYaw: Node<'float'>,
) {
  const pitch = gazePitch.clamp(-0.65, 0.65).sin();
  const yaw = gazeYaw.clamp(-0.7, 0.7).sin();
  const orbitalX = point.x.add(yaw.mul(ORBITAL_YAW_SCALE));
  const curve = orbitalX.pow2().min(3.2);
  const lower = lowerClearance.clamp(0, 1.25).mul(0.88).sub(curve.mul(0.11)).add(pitch.mul(0.62));
  const upper = curve.mul(0.26).sub(0.46).add(pitch.mul(0.82));
  const open = upperClearance.clamp(0, 1.25).mul(blink.clamp().oneMinus());
  const margin = mix(lower, upper.min(lower), open);
  const top = smoothstep(-0.34, 0.56, point.y.sub(margin)).oneMinus().mul(upperShadow.clamp());
  const bottom = smoothstep(-0.18, 0.22, point.y.sub(lower)).mul(lowerShadow.clamp());
  return top.max(bottom).oneMinus();
}

// Trace the refracted view ray onto a nearly planar central iris bowl so oblique
// views shift the pupil cleanly without egg-shaped distortion, then dilate/constrict
// strictly around the physical pupil edge while pinning the limbus at r = 1.
function irisCoordinates(eye: RealisticEyeMaterial) {
  const radius = eye.uIrisUvRadius.max(1e-5);
  const uvPoint = uv().sub(eye.uIrisUvCenter).div(radius);
  const rUv = uvPoint.length();
  const iris = smoothstep(0.975, 1, rUv).oneMinus();

  // Optional compact fallback radial remap for older nonuniform GNM polar eye UVs.
  const linearR = eye.irisUvLinear ? rUv : rUv.max(1e-5).pow(LEGACY_UV_EXPONENT);
  const point = eye.irisUvLinear ? uvPoint : uvPoint.mul(linearR.div(rUv.max(1e-5)));
  const r = eye.irisUvLinear ? rUv : linearR;

  const view = parallaxDirection as Node<'vec3'>;
  const xy = view.xy.div(dot(view, view).max(1e-12).sqrt());
  const slope = xy.div(float(CORNEA_IOR ** 2).sub(dot(xy, xy)).max(1e-12).sqrt());
  const depth = eye.uIrisParallaxDepth.div(radius).clamp(0, 0.30);
  // Flat across pupil & inner stroma, tapering smoothly to zero at the limbus.
  const bowl = smoothstep(0.65, 0.98, r).oneMinus();
  const recessed = point.sub(slope.mul(depth).mul(bowl));

  const rr = recessed.length();
  const pupil = eye.uPupilScale.clamp(0.65, 1.45);
  const targetPupil = pupil.mul(PUPIL_BASE_RADIUS);
  const inPupil = rr.div(pupil);
  const stromaT = rr.sub(targetPupil).div(float(1).sub(targetPupil).max(0.05)).clamp();
  const inStroma = float(PUPIL_BASE_RADIUS).add(float(1 - PUPIL_BASE_RADIUS).mul(stromaT));
  const rSrc = rr.lessThanEqual(targetPupil).select(inPupil, inStroma).min(1);
  const dilated = recessed.mul(rSrc.div(rr.max(1e-5)));

  const mappedPoint = eye.irisUvLinear
    ? dilated
    : dilated.mul(rSrc.max(1e-5).pow(1 / LEGACY_UV_EXPONENT - 1));
  const sampleUV = uv().add(mappedPoint.sub(uvPoint).mul(radius).mul(iris));
  return { uvPoint, point, r, rSrc, iris, dilated, sampleUV };
}

// Pale blue-gray stroma with radial fibers, a warm inner collarette and a
// dark pupil. Catchlights belong to the independently lit wet cornea.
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
  return mix(vec3(0.003, 0.006, 0.011), stroma, smoothstep(float(PUPIL_BASE_RADIUS).sub(edge), edge.add(PUPIL_BASE_RADIUS), r));
}

interface EyeLightingContext {
  readonly point: Node<'vec2'>;
  readonly irisMask: Node<'float'>;
  readonly stromaRing: Node<'float'>;
  readonly lidShadow: Node<'float'>;
  readonly socketShade: Node<'float'>;
}

/**
 * Dedicated ocular lighting model for `Eye_Interior`:
 * - Concave refracted iris caustic / opposite-side translucent SSS glow across stroma
 * - Matte iris stroma (`F0 ~ 0.008`, `roughness ~ 0.44`) separated from moist sclera
 * - Proper orbital-space eyelid cast shadow on direct & indirect lighting
 */
export class RealisticEyeLightingModel extends StudioLightingModel {
  private readonly ctx: EyeLightingContext;
  private readonly radial: Node<'vec3'>;
  private readonly concaveNormal: Node<'vec3'>;
  private readonly stromaColor: Node<'vec3'>;
  private readonly specScale: Node<'float'>;

  constructor(eye: RealisticEyeMaterial, ctx: EyeLightingContext) {
    super();
    this.ctx = ctx;
    // The iris frame, stroma pigmentation and eyelid occlusion are independent
    // of light direction. Share them across the key, fill and both rim lights.
    const { point, irisMask, stromaRing, lidShadow, socketShade } = ctx;
    const tView = tangentView as unknown as Node<'vec3'>;
    const bView = bitangentView as unknown as Node<'vec3'>;
    this.radial = tView.mul(point.x).add(bView.mul(point.y));
    this.concaveNormal = normalViewGeometry.sub(this.radial.mul(0.42)).normalize();
    this.stromaColor = diffuseContribution.mul(vec3(1.16, 1.01, 0.84))
      .mul(stromaRing).mul(eye.uIrisSssStrength.clamp()).mul(1 / Math.PI);
    this.specScale = mix(float(0.65), float(0.14), irisMask).mul(lidShadow).mul(socketShade);
  }

  override direct(input: LightingModelDirectInput, builder: NodeBuilder): void {
    const { irisMask, lidShadow, socketShade } = this.ctx;
    const directDiffuse = input.reflectedLight.directDiffuse as Node<'vec3'>;
    const directSpecular = input.reflectedLight.directSpecular as Node<'vec3'>;
    const beforeDiff = directDiffuse.toVar();
    const beforeSpec = directSpecular.toVar();

    super.direct(input, builder);

    const addedDiff = directDiffuse.sub(beforeDiff);
    const addedSpec = directSpecular.sub(beforeSpec);

    // Refract light through the corneal dome onto the opposite side of the concave iris.
    const l = input.lightDirection as Node<'vec3'>;
    const light = input.lightColor as Node<'vec3'>;
    const concaveNL = dot(this.concaveNormal, l).clamp();
    const irisDiffuse = diffuseContribution.mul(concaveNL).mul(light).mul(1 / Math.PI);

    // Opposite-side focused translucent caustic across iris stroma (never inside the black pupil).
    const opposite = dot(this.radial, l).negate().clamp();
    const frontLit = smoothstep(-0.15, 0.45, dot(normalViewGeometry, l));
    const caustic = this.stromaColor.mul(light).mul(opposite.mul(opposite.sqrt())).mul(frontLit);

    const finalDiff = mix(addedDiff, irisDiffuse.add(caustic), irisMask).mul(lidShadow).mul(socketShade);
    // Suppress plastic F0 specular haze over iris/pupil behind the cornea (F0 ~ 0.008).
    directDiffuse.assign(beforeDiff.add(finalDiff));
    directSpecular.assign(beforeSpec.add(addedSpec.mul(this.specScale)));
  }

  override indirect(builder: NodeBuilder): void {
    const { irisMask, lidShadow, socketShade } = this.ctx;
    const { reflectedLight } = builder.context as {
      reflectedLight: { indirectSpecular: Node<'vec3'> };
    };
    const beforeSpec = reflectedLight.indirectSpecular.toVar();
    super.indirect(builder);
    const addedSpec = reflectedLight.indirectSpecular.sub(beforeSpec);
    const specScale = mix(float(0.55), float(0.14), irisMask).mul(lidShadow).mul(socketShade);
    reflectedLight.indirectSpecular.assign(beforeSpec.add(addedSpec.mul(specScale)));
  }
}

/** One instance per eye, so a wink or gaze can shadow either lash line independently. */
export class RealisticEyeMaterial extends StudioStandardNodeMaterial {
  readonly uIrisParallaxDepth = uniform(0.036).setName('uIrisParallaxDepth');
  readonly uIrisUvCenter = uniform(new Vector2(0.5, 0.5)).setName('uIrisUvCenter');
  readonly uIrisUvRadius = uniform(0.24).setName('uIrisUvRadius');
  readonly uPupilScale = uniform(1.08).setName('uPupilScale');
  readonly uLimbalDarken = uniform(0.38).setName('uLimbalDarken');
  readonly uScleraTint = uniform(new Color('#ebe0d6')).setName('uScleraTint');
  readonly uIrisSssStrength = uniform(0.48).setName('uIrisSssStrength');
  readonly uUpperLidShadow = uniform(0.78).setName('uUpperLidShadow');
  readonly uLowerLidShadow = uniform(0.24).setName('uLowerLidShadow');
  readonly uUpperLidClearance = uniform(1).setName('uUpperLidClearance');
  readonly uLowerLidClearance = uniform(1).setName('uLowerLidClearance');
  readonly uGazePitch = uniform(0).setName('uGazePitch');
  readonly uGazeYaw = uniform(0).setName('uGazeYaw');
  readonly uBlinkAmount = uniform(0).setName('uBlinkAmount');
  readonly uEyeRoughness = uniform(0.16).setName('uEyeRoughness');
  irisUvLinear: boolean;
  private lightingCtx!: EyeLightingContext;

  constructor(options: RealisticEyeMaterialOptions = {}) {
    super();
    this.name = 'RealisticEyeInterior';
    this.map = options.map ?? null;
    assertTextureFormat(this.map, 'Eye albedo', { ldr: true });
    this.irisUvLinear = options.irisUvLinear ?? true;
    this.uIrisParallaxDepth.value = options.irisParallaxDepth ?? this.uIrisParallaxDepth.value;
    if (options.irisUvCenter) this.uIrisUvCenter.value.copy(options.irisUvCenter);
    this.uIrisUvRadius.value = options.irisUvRadius ?? this.uIrisUvRadius.value;
    this.setPupilScale(options.pupilScale ?? this.uPupilScale.value);
    this.uLimbalDarken.value = options.limbalDarken ?? this.uLimbalDarken.value;
    if (options.scleraTint !== undefined) this.uScleraTint.value.set(options.scleraTint);
    this.uIrisSssStrength.value = clamp01(options.irisSssStrength ?? this.uIrisSssStrength.value);
    this.uUpperLidShadow.value = options.upperLidShadow ?? this.uUpperLidShadow.value;
    this.uLowerLidShadow.value = options.lowerLidShadow ?? this.uLowerLidShadow.value;
    this.uUpperLidClearance.value = options.upperLidClearance ?? 1;
    this.uLowerLidClearance.value = options.lowerLidClearance ?? 1;
    this.uGazePitch.value = options.gazePitch ?? 0;
    this.uGazeYaw.value = options.gazeYaw ?? 0;
    this.uBlinkAmount.value = clamp01(options.blinkAmount ?? 0);
    this.uEyeRoughness.value = options.eyeRoughness ?? this.uEyeRoughness.value;
    this.setupEyeNodes();
  }

  setPupilScale(scale: number): void {
    this.uPupilScale.value = Number.isFinite(scale) ? Math.max(0.65, Math.min(1.45, scale)) : 1;
  }

  /** Clearances describe the pre-blink aperture. Supports both pitch and yaw for orbital-space lid occlusion. */
  setLidState({ blink = 0, wide = 0, squint = 0, gazePitch = 0, gazeYaw = 0 }: RealisticLidState): void {
    this.uBlinkAmount.value = clamp01(blink);
    const { upper, lower } = lidClearances(wide, squint);
    this.uUpperLidClearance.value = upper;
    this.uLowerLidClearance.value = lower;
    this.uGazePitch.value = Number.isFinite(gazePitch) ? gazePitch : 0;
    this.uGazeYaw.value = Number.isFinite(gazeYaw) ? gazeYaw : 0;
  }

  override copy(source: Material): this {
    if (!(source instanceof RealisticEyeMaterial)) return super.copy(source);
    MeshStandardMaterial.prototype.copy.call(this, source);
    this.envNode = source.envNode;
    this.irisUvLinear = source.irisUvLinear;
    for (const key of [
      'uIrisParallaxDepth', 'uIrisUvRadius', 'uPupilScale', 'uLimbalDarken', 'uIrisSssStrength',
      'uUpperLidShadow', 'uLowerLidShadow', 'uUpperLidClearance', 'uLowerLidClearance',
      'uGazePitch', 'uGazeYaw', 'uBlinkAmount', 'uEyeRoughness',
    ] as const) this[key].value = source[key].value;
    this.uIrisUvCenter.value.copy(source.uIrisUvCenter.value);
    this.uScleraTint.value.copy(source.uScleraTint.value);
    this.setupEyeNodes();
    this.needsUpdate = true;
    return this;
  }

  private setupEyeNodes(): void {
    const { uvPoint, point, r, rSrc, iris, dilated, sampleUV } = irisCoordinates(this);
    const sclera = this.uScleraTint.rgb;
    const stroma = smoothstep(0.96, 1.04, r).oneMinus();
    const base: Node<'vec3'> = this.map
      ? texture(this.map, sampleUV).rgb.mul(mix(sclera, vec3(1), iris))
      : mix(sclera, proceduralIris(dilated), stroma);

    // Subtle tonal depth inside the iris preserves rich blue-slate fiber contrast under AgX.
    const deepBase = mix(base, base.max(0).pow(vec3(1.24)), stroma);
    // Strictly darken the outer limbal band [0.76..1.00] fading cleanly to 1.0 in the sclera.
    const limbalBand = smoothstep(0.76, 0.98, r).mul(smoothstep(0.98, 1.08, r).oneMinus());
    const ring = float(1).sub(this.uLimbalDarken.clamp().mul(limbalBand));
    const corner = smoothstep(1.02, 2.02, r);
    const warmth = mix(vec3(1), vec3(1, 0.89, 0.84), corner);
    const tissue = deepBase.mul(ring).mul(warmth);

    const lidShadow = orbitalLidVisibility(
      uvPoint, this.uBlinkAmount, this.uUpperLidClearance, this.uLowerLidClearance,
      this.uUpperLidShadow, this.uLowerLidShadow, this.uGazePitch, this.uGazeYaw,
    );
    const socketShade = corner.mul(0.28).oneMinus();
    const stromaRing = smoothstep(0.28, 0.42, rSrc).mul(smoothstep(0.98, 0.78, r));
    const irisPoint = point.div(r.max(1));
    this.lightingCtx = { point: irisPoint, irisMask: stroma, stromaRing, lidShadow, socketShade };

    this.colorNode = tissue;
    this.normalNode = materialNormal;
    this.aoNode = corner.mul(0.42).oneMinus().mul(lidShadow);
    this.roughness = this.uEyeRoughness.value;
    this.roughnessNode = mix(this.uEyeRoughness.clamp(0.06, 0.8), float(0.44), stroma);
    this.metalness = 0;
  }

  override setupLightingModel(): RealisticEyeLightingModel {
    return new RealisticEyeLightingModel(this, this.lightingCtx);
  }
}

export function createRealisticEyeInteriorMaterial(options: RealisticEyeMaterialOptions = {}): RealisticEyeMaterial {
  return new RealisticEyeMaterial(options);
}

// r188 EnvironmentNode converts even a tiny equirectangular envMap to a
// 256-face PMREM. A contextual color expression bypasses that conversion
// while retaining Three's radiance, irradiance, clearcoat and intensity paths.
class WetEyeMaterial extends StudioPhysicalNodeMaterial {
  override setupEnvironment(builder: NodeBuilder) {
    const env = super.setupEnvironment(builder);
    const map = this.envMap;
    if (env && !this.envNode && map?.mapping === EquirectangularReflectionMapping && map.userData.eyeReflectionGGX) {
      const maxLod = map.mipmaps.length - 1;
      // Each isolated lobe has a different direction and roughness. Fn would
      // cache the first (specular) expression across all three contexts.
      const sample = new Node('vec3');
      sample.setup = ({ context }) => {
        const { getUV, getTextureLevel } = context as {
          getUV(): Node<'vec3'>;
          getTextureLevel(): Node<'float'>;
        };
        const direction = materialEnvRotation.mul(vec4(getUV(), 0)).xyz.toConst();
        const roughness = getTextureLevel().clamp();
        const lod = roughness.mul(maxLod).mul(float(2).sub(roughness));
        return texture(map, equirectUV(direction)).level(lod).rgb;
      };
      env.envNode = sample;
    }
    return env;
  }
}

export interface RealisticWetEyeMaterialOptions {
  color?: ColorRepresentation;
  /** Face-on alpha attenuation (defaults to 0 for premultiplied-alpha additive specular). */
  opacity?: number;
  roughness?: number;
  ior?: number;
  specularIntensity?: number;
}

export interface RealisticCorneaMaterialOptions extends RealisticWetEyeMaterialOptions {
  irisUvCenter?: Vector2;
  irisUvRadius?: number;
  upperLidShadow?: number;
  upperLidClearance?: number;
  gazePitch?: number;
  gazeYaw?: number;
  blinkAmount?: number;
}

export type RealisticCorneaMaterial = MeshPhysicalNodeMaterial & {
  readonly uIrisUvCenter: UniformNode<'vec2', Vector2>;
  readonly uIrisUvRadius: UniformNode<'float', number>;
  readonly uUpperLidShadow: UniformNode<'float', number>;
  readonly uUpperLidClearance: UniformNode<'float', number>;
  readonly uGazePitch: UniformNode<'float', number>;
  readonly uGazeYaw: UniformNode<'float', number>;
  readonly uBlinkAmount: UniformNode<'float', number>;
  setLidState(state: RealisticLidState): void;
};

/**
 * Additive single-lobe corneal specular dome (`color = 0`, pure Fresnel reflection).
 * Avoids RenderOutputNode's premultipliedAlpha zero-alpha wipeout so studio lights and
 * PMREM softboxes produce crisp, wet catchlights without darkening the underlying iris,
 * while upper-lid overhang naturally masks reflections at the very top of the eye.
 */
export function createRealisticCorneaMaterial(options: RealisticCorneaMaterialOptions = {}): RealisticCorneaMaterial {
  const {
    irisUvCenter,
    irisUvRadius = 0.24,
    upperLidShadow = 0.82,
    upperLidClearance = 1,
    gazePitch = 0,
    gazeYaw = 0,
    blinkAmount = 0,
    color = 0x000000,
    opacity = 1,
    roughness = 0.018,
    ior = CORNEA_IOR,
    specularIntensity = 1,
  } = options;
  const material = new WetEyeMaterial({
    color, opacity, roughness, ior, specularIntensity, clearcoat: 0, metalness: 0,
    transparent: true, blending: AdditiveBlending, premultipliedAlpha: false, depthWrite: false, depthTest: true,
  });
  material.name = 'RealisticCornea';

  const uIrisUvCenter = uniform(irisUvCenter ? irisUvCenter.clone() : new Vector2(0.5, 0.5)).setName('uIrisUvCenter');
  const uIrisUvRadius = uniform(irisUvRadius).setName('uIrisUvRadius');
  const uUpperLidShadow = uniform(clamp01(upperLidShadow)).setName('uUpperLidShadow');
  const uUpperLidClearance = uniform(upperLidClearance).setName('uUpperLidClearance');
  const uGazePitch = uniform(gazePitch).setName('uGazePitch');
  const uGazeYaw = uniform(gazeYaw).setName('uGazeYaw');
  const uBlinkAmount = uniform(clamp01(blinkAmount)).setName('uBlinkAmount');

  // Use bind-space eyeball normal rather than cornea UV radius so lid occlusion
  // matches physical corneal elevation regardless of the cornea mesh UV chart.
  const bindNormal = attribute('normal', 'vec3');
  const point = vec2(bindNormal.x, bindNormal.y.negate()).mul(1.75);
  const pitch = uGazePitch.clamp(-0.65, 0.65).sin();
  const yaw = uGazeYaw.clamp(-0.7, 0.7).sin();
  const orbitalX = point.x.add(yaw.mul(ORBITAL_YAW_SCALE));
  const curve = orbitalX.pow2().min(3.2);
  const lower = float(0.88).sub(curve.mul(0.11)).add(pitch.mul(0.62));
  const upper = curve.mul(0.24).sub(0.68).add(pitch.mul(0.82));
  const open = uUpperLidClearance.clamp(0, 1.25).mul(uBlinkAmount.clamp().oneMinus());
  const margin = mix(lower, upper.min(lower), open);
  const lidMask = smoothstep(-0.22, 0.24, point.y.sub(margin)).oneMinus().mul(uUpperLidShadow.clamp()).oneMinus();
  // Soften extreme grazing-angle Fresnel rim on the sclera periphery behind the lids
  // while preserving 100% full catchlight strength across the front corneal dome.
  const frontDome = smoothstep(0.18, 0.58, dot(normalView, positionViewDirection).abs().clamp());

  // Apply lidMask once in linear space on specularIntensityNode so Standard and Desktop Ultra
  // attenuate upper-lid reflections identically without squaring lidMask.
  material.opacityNode = materialOpacity.clamp();
  material.specularIntensityNode = float(specularIntensity).mul(lidMask).mul(frontDome);

  return Object.assign(material, {
    uIrisUvCenter, uIrisUvRadius, uUpperLidShadow, uUpperLidClearance, uGazePitch, uGazeYaw, uBlinkAmount,
    setLidState({ blink = 0, wide = 0, squint = 0, gazePitch: gp = 0, gazeYaw: gy = 0 }: RealisticLidState) {
      uBlinkAmount.value = clamp01(blink);
      uUpperLidClearance.value = lidClearances(wide, squint).upper;
      uGazePitch.value = Number.isFinite(gp) ? gp : 0;
      uGazeYaw.value = Number.isFinite(gy) ? gy : 0;
    },
  });
}

export interface RealisticTearLineMaterialOptions extends RealisticWetEyeMaterialOptions {
  meniscusStrength?: number;
}

/**
 * Premultiplied-alpha single-lobe lower-lid capillary meniscus.
 * Concave perturbation `-(2v - 1)` tilts lower-lid side (`v < 0.5`) up `+Y` and
 * globe side (`v > 0.5`) down `-Y` to reinforce the baked meniscus cleanly.
 */
export function createRealisticTearLineMaterial(options: RealisticTearLineMaterialOptions = {}) {
  const {
    meniscusStrength = 0.65,
    color = 0x000000,
    opacity = 0.88,
    roughness = 0.025,
    ior = 1.336,
    specularIntensity = 1.15,
  } = options;
  const material = new WetEyeMaterial({
    color, opacity, roughness, ior, specularIntensity, clearcoat: 0, metalness: 0,
    transparent: true, blending: AdditiveBlending, premultipliedAlpha: false, depthWrite: false, depthTest: true,
  });
  material.name = 'RealisticTearLine';

  const uMeniscusStrength = uniform(clamp01(meniscusStrength)).setName('uMeniscusStrength');
  const slope = float(1).sub(uv().y.mul(2)).mul(uMeniscusStrength.clamp()).mul(0.95);
  const arc = slope.pow2().oneMinus().max(0.001).sqrt();
  // Three exposes the UV-derived view bitangent as an untyped MathNode.
  const across = bitangentView as unknown as Node<'vec3'>;
  const curved = normalViewGeometry.mul(arc).add(across.mul(slope)).normalize();
  material.normalNode = curved;
  // Spread the GGX lobe over roughly one pixel of the meniscus arc so subpixel glints remain stable.
  const filtered = slope.fwidth().mul(0.6).min(0.2).sqrt();
  material.roughnessNode = materialRoughness.max(filtered);
  material.opacityNode = materialOpacity.clamp();
  return Object.assign(material, { uMeniscusStrength });
}

export interface RealisticCaruncleMaterialOptions {
  color?: ColorRepresentation;
  roughness?: number;
  clearcoat?: number;
  clearcoatRoughness?: number;
  ior?: number;
  blinkAmount?: number;
}

export type RealisticCaruncleMaterial = MeshPhysicalNodeMaterial & {
  readonly uBlinkAmount: UniformNode<'float', number>;
  readonly uBlinkAmountRight: UniformNode<'float', number>;
  setLidState(left: RealisticLidState, right?: RealisticLidState): void;
};

/** Moist pinkish fleshy medial canthus caruncle with subtle wet specular and blink darkening. */
export function createRealisticCaruncleMaterial(options: RealisticCaruncleMaterialOptions = {}): RealisticCaruncleMaterial {
  const {
    color = '#ba746f',
    roughness = 0.24,
    clearcoat = 0.28,
    clearcoatRoughness = 0.14,
    ior = 1.37,
    blinkAmount = 0,
  } = options;
  const material = new WetEyeMaterial({
    color, roughness, clearcoat, clearcoatRoughness, ior, metalness: 0,
    transparent: false, depthWrite: true,
  });
  material.name = 'RealisticCaruncle';

  const uBlinkAmount = uniform(clamp01(blinkAmount)).setName('uBlinkAmount');
  const uBlinkAmountRight = uniform(clamp01(blinkAmount)).setName('uBlinkAmountRight');
  const isLeft = positionGeometry.x.greaterThanEqual(0);
  const blink = isLeft.select(uBlinkAmount, uBlinkAmountRight).clamp();
  // Caruncle UV.y runs from medial duct (0) toward the recessed conjunctival fold (1).
  const recess = smoothstep(0.05, 0.35, uv().y).mul(smoothstep(0.95, 0.60, uv().y));
  const lidShade = mix(float(0.84), float(0.32), blink);
  const base = uniform(material.color).rgb;
  material.colorNode = base.mul(mix(float(0.76), float(1), recess)).mul(lidShade);
  material.aoNode = mix(float(0.54), float(0.86), recess).mul(lidShade);

  return Object.assign(material, {
    uBlinkAmount, uBlinkAmountRight,
    setLidState(left: RealisticLidState, right: RealisticLidState = left) {
      uBlinkAmount.value = clamp01(left.blink ?? 0);
      uBlinkAmountRight.value = clamp01(right.blink ?? 0);
    },
  });
}

export interface RealisticConjunctivaMaterialOptions {
  /** Warm ivory sclera-adjacent base color. */
  ivoryColor?: ColorRepresentation;
  /** Soft pinkish orbital recess tint. */
  recessColor?: ColorRepresentation;
  roughness?: number;
  upperLidShadow?: number;
  lowerLidShadow?: number;
  upperLidClearance?: number;
  lowerLidClearance?: number;
  blinkAmount?: number;
}

export type RealisticConjunctivaMaterial = MeshStandardNodeMaterial & {
  readonly uBlinkAmount: UniformNode<'float', number>;
  readonly uUpperLidClearance: UniformNode<'float', number>;
  readonly uLowerLidClearance: UniformNode<'float', number>;
  readonly uBlinkAmountRight: UniformNode<'float', number>;
  readonly uUpperLidClearanceRight: UniformNode<'float', number>;
  readonly uLowerLidClearanceRight: UniformNode<'float', number>;
  readonly uUpperLidShadow: UniformNode<'float', number>;
  readonly uLowerLidShadow: UniformNode<'float', number>;
  setLidState(left: RealisticLidState, right?: RealisticLidState): void;
};

interface ConjunctivaLightingContext {
  readonly lidVis: Node<'float'>;
  readonly cornerShade: Node<'float'>;
}

class RealisticConjunctivaLightingModel extends StudioLightingModel {
  private readonly ctx: ConjunctivaLightingContext;

  constructor(ctx: ConjunctivaLightingContext) {
    super();
    this.ctx = ctx;
  }

  override direct(input: LightingModelDirectInput, builder: NodeBuilder): void {
    const { lidVis, cornerShade } = this.ctx;
    const directDiffuse = input.reflectedLight.directDiffuse as Node<'vec3'>;
    const directSpecular = input.reflectedLight.directSpecular as Node<'vec3'>;
    const beforeDiff = directDiffuse.toVar();
    const beforeSpec = directSpecular.toVar();

    super.direct(input, builder);

    const addedDiff = directDiffuse.sub(beforeDiff);
    const addedSpec = directSpecular.sub(beforeSpec);
    // Match Cycles' ScleralDiffusion wrap so grazing shadow-side eye corners stay
    // softly illuminated instead of dropping into dark crevices under off-axis keys.
    const l = input.lightDirection as Node<'vec3'>;
    const light = input.lightColor as Node<'vec3'>;
    const wrapNL = dot(normalViewGeometry, l).add(0.45).div(1.45).clamp();
    const wrapDiff = diffuseContribution.mul(wrapNL).mul(light).mul(1 / Math.PI);
    const blendedDiff = mix(addedDiff, wrapDiff, float(0.28)).mul(lidVis).mul(cornerShade);
    directDiffuse.assign(beforeDiff.add(blendedDiff));
    directSpecular.assign(beforeSpec.add(addedSpec.mul(float(0.45)).mul(lidVis).mul(cornerShade)));
  }

  override indirect(builder: NodeBuilder): void {
    const { lidVis, cornerShade } = this.ctx;
    const { reflectedLight } = builder.context as {
      reflectedLight: { indirectSpecular: Node<'vec3'> };
    };
    const beforeSpec = reflectedLight.indirectSpecular.toVar();
    super.indirect(builder);
    const addedSpec = reflectedLight.indirectSpecular.sub(beforeSpec);
    reflectedLight.indirectSpecular.assign(beforeSpec.add(addedSpec.mul(float(0.45)).mul(lidVis).mul(cornerShade)));
  }
}

/**
 * Warm-ivory-to-soft-pink orbital socket lining (`Eye_Conjunctiva`) with continuous
 * peripheral sclera brightness at the eyeball edge, subtle warm-pink canthal depth,
 * and single-applied live orbital lid occlusion (no double-darkening or cast-shadow cliff).
 */
export function createRealisticConjunctivaMaterial(
  options: RealisticConjunctivaMaterialOptions = {},
): RealisticConjunctivaMaterial {
  const {
    ivoryColor = '#c3a89c',
    recessColor = '#b8857d',
    roughness = 0.34,
    upperLidShadow = 0.78,
    lowerLidShadow = 0.28,
    upperLidClearance = 1,
    lowerLidClearance = 1,
    blinkAmount = 0,
  } = options;
  const material = new StudioStandardNodeMaterial({
    color: ivoryColor, roughness, metalness: 0, transparent: false, depthWrite: true,
  });
  material.name = 'RealisticConjunctiva';

  const uBlinkAmount = uniform(clamp01(blinkAmount)).setName('uBlinkAmount');
  const uUpperLidClearance = uniform(upperLidClearance).setName('uUpperLidClearance');
  const uLowerLidClearance = uniform(lowerLidClearance).setName('uLowerLidClearance');
  const uBlinkAmountRight = uniform(clamp01(blinkAmount)).setName('uBlinkAmountRight');
  const uUpperLidClearanceRight = uniform(upperLidClearance).setName('uUpperLidClearanceRight');
  const uLowerLidClearanceRight = uniform(lowerLidClearance).setName('uLowerLidClearanceRight');
  const uUpperLidShadow = uniform(clamp01(upperLidShadow)).setName('uUpperLidShadow');
  const uLowerLidShadow = uniform(clamp01(lowerLidShadow)).setName('uLowerLidShadow');

  const isLeft = positionGeometry.x.greaterThanEqual(0);
  const blink = isLeft.select(uBlinkAmount, uBlinkAmountRight);
  const upperC = isLeft.select(uUpperLidClearance, uUpperLidClearanceRight);
  const lowerC = isLeft.select(uLowerLidClearance, uLowerLidClearanceRight);

  // Eye_Conjunctiva UVs map orbital XY linearly at 20 UV/m (1 mm = 0.02 UV, +v = down).
  // Match Eye_Interior's compressed peripheral scale (~0.118 per mm -> 1.35 at 11.45 mm)
  // so lid occlusion and color transition seamlessly across the globe silhouette.
  const relMm = uv().sub(vec2(0.5, 0.5)).mul(vec2(50, 50));
  const rMm = relMm.length();
  const canthusDepth = smoothstep(11.3, 15.2, rMm);
  const lidPoint = vec2(relMm.x.mul(0.118).clamp(-1.55, 1.55), relMm.y.mul(0.118));
  const rawLidVis = orbitalLidVisibility(
    lidPoint, blink, upperC, lowerC, uUpperLidShadow, uLowerLidShadow, float(0), float(0),
  );
  // Keep open-eye canthal penumbra soft like Cycles (>= 0.56) while still darkening cleanly on blink.
  const minOpenVis = mix(float(0.56), float(0.08), blink.clamp());
  const lidVis = rawLidVis.max(minOpenVis);
  const cornerShade = mix(float(0.93), float(0.76), canthusDepth);
  const socketAO = mix(float(0.90), float(0.74), canthusDepth).mul(lidVis);

  const ivory = uniform(new Color(ivoryColor)).rgb;
  const pink = uniform(new Color(recessColor)).rgb;
  // Pure surface reflectance: seamless peripheral sclera match at the globe edge
  // warming gently into moist pinkish-ivory toward the lateral canthus and medial plica.
  material.colorNode = mix(ivory, pink, canthusDepth.mul(0.58));
  material.aoNode = socketAO;
  material.roughnessNode = float(roughness);
  const lightingCtx: ConjunctivaLightingContext = { lidVis, cornerShade };
  material.setupLightingModel = () => new RealisticConjunctivaLightingModel(lightingCtx);

  return Object.assign(material, {
    uBlinkAmount, uUpperLidClearance, uLowerLidClearance,
    uBlinkAmountRight, uUpperLidClearanceRight, uLowerLidClearanceRight,
    uUpperLidShadow, uLowerLidShadow,
    setLidState(left: RealisticLidState, right: RealisticLidState = left) {
      const l = lidClearances(left.wide, left.squint);
      const rState = lidClearances(right.wide, right.squint);
      uBlinkAmount.value = clamp01(left.blink ?? 0);
      uUpperLidClearance.value = l.upper;
      uLowerLidClearance.value = l.lower;
      uBlinkAmountRight.value = clamp01(right.blink ?? 0);
      uUpperLidClearanceRight.value = rState.upper;
      uLowerLidClearanceRight.value = rState.lower;
    },
  });
}
