import {
  AgXToneMapping, CubeRenderTarget, CustomToneMapping, DataTexture, DataUtils, DirectionalLight, EquirectangularReflectionMapping,
  Group, HalfFloatType, HemisphereLight, LinearFilter, LinearMipmapLinearFilter, LinearSRGBColorSpace, MathUtils, PMREMGenerator,
  BasicShadowMap, PCFShadowMap, PerspectiveCamera, RepeatWrapping, RGBAFormat, Scene, Vector3, VSMShadowMap,
  type Node, type ToneMapping, type WebGPURenderer,
} from 'three/webgpu';
import {
  BasicShadowFilter, Fn, PCFShadowFilter, VSMShadowFilter, clamp as tslClamp, dot, float, fract,
  interleavedGradientNoise, log2, mat3, max, mix, mul, pow, reference, renderGroup, screenCoordinate,
  smoothstep, texture, vec2, vec3, viewportCoordinate, viewportUV,
} from 'three/tsl';

import { StudioKeyShadow } from './studioDepth.ts';

const { clamp, degToRad } = MathUtils;

export const DEFAULT_MAX_ORBIT_YAW_RAD = degToRad(28);
export const DEFAULT_MAX_ORBIT_PITCH_RAD = degToRad(14);
export const DEFAULT_PORTRAIT_HEADROOM_RATIO = 0.038;
/** True portrait studio vertical FOV (~114 mm eq desktop portrait / ~76 mm eq mobile strip). */
export const DEFAULT_PORTRAIT_STUDIO_FOV_DEG = 18;
const DEFAULT_SHADOW_MAP_SIZE = 1024;
/** PCF radius in texels at 1024. Standard has no TRAA to filter a wide penumbra. */
export const DEFAULT_PORTRAIT_SHADOW_RADIUS_STANDARD = 4.75;
export const DEFAULT_PORTRAIT_SHADOW_RADIUS_ULTRA = 6.5;
/** Blender 5.x OCIO AgX Medium-High Contrast log-space contrast slope around middle gray (0.18 -> 10/16.5). */
export const AGX_MEDIUM_HIGH_CONTRAST = 1.16;
export const AGX_MIDDLE_GRAY_LOG_PIVOT = 10 / 16.5;

const LINEAR_REC2020_TO_LINEAR_SRGB = mat3(
  vec3(1.6605, -0.1246, -0.0182),
  vec3(-0.5876, 1.1329, -0.1006),
  vec3(-0.0728, -0.0083, 1.1187),
);
const LINEAR_SRGB_TO_LINEAR_REC2020 = mat3(
  vec3(0.6274, 0.0691, 0.0164),
  vec3(0.3293, 0.9195, 0.0880),
  vec3(0.0433, 0.0113, 0.8956),
);
const AGX_INSET_MATRIX = mat3(
  vec3(0.856627153315983, 0.137318972929847, 0.11189821299995),
  vec3(0.0951212405381588, 0.761241990602591, 0.0767994186031903),
  vec3(0.0482516061458583, 0.101439036467562, 0.811302368396859),
);
const AGX_OUTSET_MATRIX = mat3(
  vec3(1.1271005818144368, -0.1413297634984383, -0.14132976349843826),
  vec3(-0.11060664309660323, 1.157823702216272, -0.11060664309660294),
  vec3(-0.016493938717834573, -0.016493938717834257, 1.2519364065950405),
);

/**
 * Three.js AgX view transform with Blender's `AgX - Medium High Contrast` log-space
 * grading primary (`contrast = 1.20` about middle gray `0.18`). Registered on the
 * portrait renderer's `NodeLibrary` so Standard and Desktop Ultra share identical
 * filmic midtone punch and deep shadow roll-off with zero extra render passes.
 */
export const agxMediumHighContrastToneMapping = Fn(([color, exposure]: [Node<'vec3'>, Node<'float'>]) => {
  const colortone = vec3(color).toVar();
  const minEv = float(-12.47393);
  const maxEv = float(4.026069);
  colortone.mulAssign(exposure);
  colortone.assign(LINEAR_SRGB_TO_LINEAR_REC2020.mul(colortone));
  colortone.assign(AGX_INSET_MATRIX.mul(colortone));
  colortone.assign(max(colortone, 1e-10));
  colortone.assign(log2(colortone));
  colortone.assign(colortone.sub(minEv).div(maxEv.sub(minEv)));
  // Apply Blender's Medium High Contrast primary around 18% gray in normalized AgX Log space.
  colortone.assign(
    tslClamp(
      colortone.sub(AGX_MIDDLE_GRAY_LOG_PIVOT).mul(AGX_MEDIUM_HIGH_CONTRAST).add(AGX_MIDDLE_GRAY_LOG_PIVOT),
      0.0,
      1.0,
    ),
  );
  const x = colortone;
  const x2 = x.mul(x).toVar();
  const x4 = x2.mul(x2).toVar();
  const poly = float(15.5).mul(x4.mul(x2))
    .sub(mul(40.14, x4.mul(x)))
    .add(mul(31.96, x4))
    .sub(mul(6.868, x2.mul(x)))
    .add(mul(0.4298, x2))
    .add(mul(0.1191, x))
    .sub(0.00232);
  colortone.assign(AGX_OUTSET_MATRIX.mul(poly));
  colortone.assign(pow(max(vec3(0.0), colortone), vec3(2.2)));
  colortone.assign(LINEAR_REC2020_TO_LINEAR_SRGB.mul(colortone));
  colortone.assign(tslClamp(colortone, 0.0, 1.0));
  return colortone;
}, { color: 'vec3', exposure: 'float', return: 'vec3' }) as unknown as (color: Node, exposure: Node) => Node;

export type PortraitStyle = 'stylized' | 'realistic';
export type PortraitAgxLook = 'medium-high-contrast' | 'base';
export type StudioSoftboxShape = 'rect' | 'disc' | 'octabox';

export interface StudioLightSpec {
  readonly color: number;
  readonly intensity: number;
  readonly position: readonly [number, number, number];
}

export interface StudioSoftboxSpec {
  readonly position: readonly [number, number, number];
  readonly width: number;
  readonly height: number;
  readonly power: number;
  readonly rgb: readonly [number, number, number];
  readonly shape?: StudioSoftboxShape;
  /** Optional dome baffle / egg-crate grid falloff in [0, 1]. */
  readonly gridFalloff?: number;
}

export interface StudioNegativeFillSpec {
  readonly direction: readonly [number, number, number];
  /** Absorption fraction in [0, 1] on the shadow-side hemisphere. */
  readonly strength: number;
  /** Cosine spread in (0, 2] controlling the angular width of the negative-fill V-flat. */
  readonly spread?: number;
}

export interface StudioStyleLightingSpec {
  readonly key: StudioLightSpec;
  readonly fill: StudioLightSpec;
  readonly rim: StudioLightSpec;
  /** Optional elevated non-shadow hair/shoulder separation kicker light. */
  readonly hairRim?: StudioLightSpec;
  /** Optional per-style hemisphere ground tint (darker studio floor prevents under-chin washout). */
  readonly hemiGround?: number;
  readonly hemiIntensity: number;
  readonly environmentIntensity: number;
  readonly ambientScale: number;
  /** Optional directional negative-fill absorption flag baked into the studio PMREM. */
  readonly negativeFill?: StudioNegativeFillSpec;
  readonly softboxes: readonly StudioSoftboxSpec[];
}

export interface PortraitStudioLightingPreset {
  readonly name: string;
  readonly backdrop: {
    readonly edge: readonly [number, number, number];
    readonly center: readonly [number, number, number];
    readonly keyLift: readonly [number, number, number];
    readonly sheen: readonly [number, number, number];
  };
  readonly hemiSky: number;
  readonly hemiGround: number;
  readonly pmremAmbientBase: readonly [number, number, number];
  readonly pmremAmbientGradient: readonly [number, number, number];
  readonly realistic: StudioStyleLightingSpec;
  readonly stylized: StudioStyleLightingSpec;
  readonly eyeSoftboxes: readonly StudioSoftboxSpec[];
}

/**
 * Default warm editorial tungsten-daylight portrait lighting calibrated for AgX tone mapping:
 * charcoal-espresso sweep, warm ~4000K key on +X, neutral-warm wrap fill on -X,
 * golden-amber rim on -X/-Z, and physically scaled studio softboxes for skin and wet eyes.
 */
export const WARM_STUDIO_LIGHTING_PRESET: PortraitStudioLightingPreset = Object.freeze<PortraitStudioLightingPreset>({
  name: 'warm-editorial-studio',
  backdrop: {
    edge: [0.022, 0.015, 0.011],
    center: [0.084, 0.058, 0.040],
    keyLift: [0.042, 0.025, 0.011],
    sheen: [0.014, 0.010, 0.006],
  },
  hemiSky: 0xffeede,
  hemiGround: 0xffcca3,
  pmremAmbientBase: [0.17, 0.145, 0.12],
  pmremAmbientGradient: [0.070, 0.060, 0.050],
  realistic: {
    // Soft editorial loop key (+33.9 deg az, +28.6 deg el): strong cheekbone/jaw modeling
    // while keeping front hair-lock and nose-bridge shadows off the shadow eyelid & upper lip.
    key: { color: 0xffe1be, intensity: 2.75, position: [0.82, 0.80, 1.22] },
    fill: { color: 0xf0e1d2, intensity: 0.40, position: [-0.93, 0.23, 1.03] },
    // Rake the ear from below the rear waves for RimDepthTransmissionPass. A high rim
    // hits the hair first, leaving the visible helix in the groom's transmission shadow.
    rim: { color: 0xffc482, intensity: 1.18, position: [-0.60, -1.68, -0.68] },
    // Elevated non-shadow hair & shoulder separation rim (-144.7 deg az, +37.3 deg el).
    hairRim: { color: 0xffd098, intensity: 1.10, position: [-0.82, 1.08, -1.16] },
    hemiGround: 0x544035,
    hemiIntensity: 0.06,
    environmentIntensity: 0.42,
    ambientScale: 0.50,
    negativeFill: { direction: [-0.90, -0.10, 0.25], strength: 0.62, spread: 1.15 },
    softboxes: [
      { position: [0.56, 0.52, 0.84], width: 0.58, height: 0.58, power: 5.2, rgb: [1.0, 0.90, 0.78], shape: 'octabox', gridFalloff: 0.55 },
      { position: [-0.63, 0.21, 0.84], width: 0.34, height: 0.44, power: 0.42, rgb: [0.96, 0.90, 0.85], shape: 'disc', gridFalloff: 0.40 },
      { position: [0.32, 0.22, 0.92], width: 0.14, height: 0.14, power: 9.5, rgb: [1.0, 0.93, 0.84], shape: 'disc', gridFalloff: 0.35 },
      { position: [-0.36, 0.09, 0.95], width: 0.09, height: 0.14, power: 0.85, rgb: [0.97, 0.92, 0.88], shape: 'disc', gridFalloff: 0.30 },
      { position: [-0.58, 0.56, -0.82], width: 0.68, height: 0.26, power: 5.8, rgb: [1.0, 0.81, 0.55], shape: 'rect', gridFalloff: 0.45 },
      { position: [0.72, 0.28, -0.64], width: 0.42, height: 0.22, power: 2.2, rgb: [1.0, 0.85, 0.66], shape: 'rect', gridFalloff: 0.40 },
    ],
  },
  stylized: {
    // Align direct lights and PMREM softboxes on the same +X key / -X fill / -X rim axes.
    key: { color: 0xffe5c6, intensity: 2.85, position: [0.84, 0.89, 1.20] },
    fill: { color: 0xf3e6d8, intensity: 0.80, position: [-0.95, 0.37, 0.97] },
    rim: { color: 0xffcf96, intensity: 2.65, position: [-0.70, 0.96, -1.10] },
    hemiIntensity: 0.28,
    environmentIntensity: 0.62,
    ambientScale: 0.84,
    softboxes: [
      { position: [0.45, 0.43, 0.95], width: 0.38, height: 0.42, power: 4.2, rgb: [1.0, 0.90, 0.78], shape: 'octabox', gridFalloff: 0.35 },
      { position: [-0.56, 0.28, 0.81], width: 0.34, height: 0.50, power: 1.2, rgb: [0.96, 0.90, 0.85], shape: 'disc', gridFalloff: 0.25 },
      { position: [0.29, 0.18, 0.97], width: 0.14, height: 0.14, power: 9.0, rgb: [1.0, 0.94, 0.86], shape: 'disc', gridFalloff: 0.25 },
      { position: [-0.37, 0.08, 0.97], width: 0.08, height: 0.13, power: 2.6, rgb: [0.96, 0.92, 0.88], shape: 'disc', gridFalloff: 0.25 },
      { position: [-0.51, 0.60, -0.80], width: 0.80, height: 0.24, power: 2.8, rgb: [1.0, 0.82, 0.58], shape: 'rect', gridFalloff: 0.30 },
    ],
  },
  // Additive single-lobe Eye_Cornea reflects Fresnel F0 (~0.025) at the sharpest level.
  // a 340-radiance warm studio octabox reaches ~4.5 linear (~0.97 sRGB under AgX Med-High
  // in both Standard and Desktop Ultra) while low wet ambient keeps the pupil jet-black.
  eyeSoftboxes: [
    { position: [0.32, 0.25, 0.91], width: 0.22, height: 0.22, power: 340.0, rgb: [1.0, 0.95, 0.88], shape: 'octabox', gridFalloff: 0.35 },
    { position: [-0.46, 0.12, 0.88], width: 0.12, height: 0.12, power: 46.0, rgb: [0.97, 0.93, 0.88], shape: 'disc', gridFalloff: 0.30 },
    { position: [0.58, 0.52, 0.82], width: 0.44, height: 0.44, power: 2.2, rgb: [1.0, 0.91, 0.82], shape: 'octabox', gridFalloff: 0.40 },
    { position: [-0.56, 0.54, -0.82], width: 0.72, height: 0.24, power: 3.4, rgb: [1.0, 0.80, 0.54], shape: 'rect', gridFalloff: 0.35 },
  ],
});

export interface PortraitRendererOptions {
  toneMapping?: ToneMapping;
  toneMappingExposure?: number;
  /** AgX contrast look registered on the portrait renderer's NodeLibrary (default 'medium-high-contrast'). */
  look?: PortraitAgxLook;
}

interface ToneMappingLibraryLike {
  addToneMapping?(toneMappingNode: (color: Node, exposure: Node) => Node, toneMapping: ToneMapping): void;
  getToneMappingFunction?(toneMapping: ToneMapping): ((color: Node, exposure: Node) => Node) | null;
}

/** Configure canonical AgX tone mapping (Medium High Contrast look) and calibrated exposure for portrait studio rendering. */
export function configurePortraitRenderer<
  T extends { toneMapping: ToneMapping; toneMappingExposure: number; library?: ToneMappingLibraryLike },
>(renderer: T, options: PortraitRendererOptions = {}): T {
  const look = options.look ?? 'medium-high-contrast';
  if (
    options.toneMapping === undefined
    && look === 'medium-high-contrast'
    && typeof renderer.library?.addToneMapping === 'function'
  ) {
    if (renderer.library.getToneMappingFunction?.(CustomToneMapping) !== agxMediumHighContrastToneMapping) {
      renderer.library.addToneMapping(agxMediumHighContrastToneMapping, CustomToneMapping);
    }
    renderer.toneMapping = CustomToneMapping;
  } else {
    renderer.toneMapping = options.toneMapping ?? AgXToneMapping;
  }
  renderer.toneMappingExposure = options.toneMappingExposure ?? 0.98;
  return renderer;
}

export interface PortraitFraming {
  eyeHeightM: number;
  bustCenterY: number;
  /** Optional actual top-of-crown (or cat-ear tip) height in meters for tight headroom framing. */
  crownHeightM?: number;
  defaultCameraDistM: number;
  cameraFovDeg: number;
  supportsCatExtras?: boolean;
}

export interface PortraitRigConfig {
  style: PortraitStyle;
  framing: PortraitFraming;
}

export interface PortraitFrameResult {
  aspect: number;
  heightM: number;
  focusY: number;
  distance: number;
  fov: number;
}

export type StudioCameraZone = 'full' | 'torso' | 'face';

export interface StudioCameraFrameOptions {
  zone: StudioCameraZone;
  referenceHeightM: number;
  headWorldY: number;
  chestWorldY: number;
  /** Optional actual top-of-crown/hair world Y relative to feet (meters) so extreme combined proportions stay unclipped. */
  subjectTopY?: number;
  stageWidth: number;
  stageHeight: number;
  canvasWidth: number;
  canvasHeight: number;
}

export interface StudioCameraFrameResult {
  targetY: number;
  distance: number;
  fov: number;
}

export interface PortraitStudioRigOptions {
  /** Lighting preset (defaults to `WARM_STUDIO_LIGHTING_PRESET`). */
  preset?: PortraitStudioLightingPreset;
  /** Custom scene background node. Defaults to warm editorial studio sweep; pass null to disable. */
  backgroundNode?: Node | null;
  /** Square key shadow map resolution in texels (default 1024). */
  shadowMapSize?: number;
  /** Maximum drag-to-peek yaw offset in radians (default 28 deg). */
  maxYawRad?: number;
  /** Maximum drag-to-peek pitch offset in radians (default 14 deg). */
  maxPitchRad?: number;
  /** Runtime portrait vertical FOV override preserving manifest span (defaults to 18 deg; pass null to use manifest FOV). */
  fovOverrideDeg?: number | null;
}

/**
 * Fit the authored portrait tightly to the visible panel with configurable headroom
 * above the actual crown/cat-ears and an optional explicit top inset in CSS pixels.
 * Keeps the cut torso edge anchored below the bottom of the frame across desktop
 * portrait cards, compact mobile strips, and tall narrow panes.
 */
export function portraitFrame(
  f: PortraitFraming,
  width: number,
  height: number,
  topInsetPx = 0,
  headroomRatio = DEFAULT_PORTRAIT_HEADROOM_RATIO,
  fovOverrideDeg?: number,
): PortraitFrameResult {
  const aspect = width / height;
  const manifestHalfFov = Math.tan(degToRad(f.cameraFovDeg) / 2);
  const span = 2 * f.defaultCameraDistM * manifestHalfFov;
  const fov = Number.isFinite(fovOverrideDeg) && fovOverrideDeg! > 0
    ? clamp(fovOverrideDeg!, 10, 90)
    : f.cameraFovDeg;
  const halfFov = fov === f.cameraFovDeg ? manifestHalfFov : Math.tan(degToRad(fov) / 2);
  const eyeOffset = f.eyeHeightM - f.bustCenterY;
  const cat = Boolean(f.supportsCatExtras);
  const compact = MathUtils.smoothstep(aspect, 0.8, 1.4);
  const crown = Number.isFinite(f.crownHeightM)
    ? f.crownHeightM!
    : cat
      ? f.eyeHeightM + 0.47 * span
      : Math.max(f.eyeHeightM + 0.28 * span, f.bustCenterY + 0.43 * span);

  // Tighten vertical framing on compact landscape strips while keeping head + shoulders balanced.
  const portraitHeight = span * (1 - 0.12 * compact) - Math.max(0, eyeOffset) * 0.52;
  // Leave room for Neko's swept fringe, tightening towards the ears in very
  // tall panes while keeping the cut edge of the torso below the frame.
  const clearance = MathUtils.smoothstep(aspect, 0.35, 0.68);
  const widthM = cat ? span * (0.61 + 0.16 * clearance) : Math.max(0.24, span * 0.50);
  const crop = Math.max(portraitHeight, widthM / aspect);

  const headroom = clamp(Number.isFinite(headroomRatio) ? headroomRatio : DEFAULT_PORTRAIT_HEADROOM_RATIO, 0, 0.25);
  const insetPx = Number.isFinite(topInsetPx) ? Math.max(0, topInsetPx) : 0;
  const insetFrac = clamp(insetPx / height, 0, 0.42);
  const heightM = crop / (1 - insetFrac);
  const topMarginFrac = insetFrac + headroom * (1 - insetFrac);
  const bottomFloor = f.bustCenterY - span * (cat ? 0.76 : 0.56);
  const focusY = Math.max(
    crown - (0.5 - topMarginFrac) * heightM,
    bottomFloor + heightM * 0.5,
  );
  return { aspect, heightM, focusY, distance: heightM / (2 * halfFov), fov };
}

/**
 * Generalize responsive framing for Avatar Studio across full-body, torso, and face
 * close-up zones, accounting for both stage aspect ratio and partial-canvas stage height.
 */
export function computeStudioCameraFrame(opts: StudioCameraFrameOptions): StudioCameraFrameResult {
  const h = Number.isFinite(opts.referenceHeightM) && opts.referenceHeightM > 0.2 ? opts.referenceHeightM : 1.74;
  const headY = Number.isFinite(opts.headWorldY) ? opts.headWorldY : h * 0.88;
  const chestY = Number.isFinite(opts.chestWorldY) ? opts.chestWorldY : h * 0.72;
  const canvasW = Math.max(1, Number.isFinite(opts.canvasWidth) ? opts.canvasWidth : 1);
  const canvasH = Math.max(1, Number.isFinite(opts.canvasHeight) ? opts.canvasHeight : 1);
  const stageW = Math.max(1, Number.isFinite(opts.stageWidth) ? opts.stageWidth : canvasW);
  const stageH = Math.max(1, Number.isFinite(opts.stageHeight) ? opts.stageHeight : canvasH);

  const stageAspect = stageW / stageH;
  const stageHeightFrac = clamp(stageH / canvasH, 0.25, 1);
  // Reserve ~7-8% top & bottom breathing margin across both desktop stages and compact mobile viewports.
  const baseFill = clamp(1 - 44 / Math.max(120, stageH), 0.72, 0.84);
  const scaleH = Math.max(0.2, headY / 0.88);
  const subjectTop = Number.isFinite(opts.subjectTopY) && opts.subjectTopY! > 0 ? opts.subjectTopY! : 0;
  const headCrownY = subjectTop > 0 ? Math.max(headY + 0.08 * scaleH, subjectTop) : headY + 0.14 * scaleH;
  const crownY = Math.max(h, headCrownY);

  let fov: number;
  let targetY: number;
  let subjectHeightM: number;
  let minWidthM: number;
  let fill: number;

  if (opts.zone === 'face') {
    fov = 26;
    targetY = headY + 0.032 * scaleH;
    subjectHeightM = Math.max(0.24 * scaleH, (headCrownY - headY) * 2.1);
    minWidthM = 0.24 * scaleH;
    fill = clamp(baseFill + 0.02, 0.74, 0.86);
  } else if (opts.zone === 'torso') {
    fov = 32;
    const cuffsApproxY = Math.max(0, chestY - 0.28 * scaleH);
    const torsoTopY = Math.max(headY + 0.115 * scaleH, subjectTop);
    targetY = 0.5 * (torsoTopY + cuffsApproxY) - 0.015 * scaleH;
    subjectHeightM = Math.max(0.55 * scaleH, torsoTopY - cuffsApproxY);
    minWidthM = 0.48 * scaleH;
    fill = clamp(baseFill + 0.04, 0.76, 0.88);
  } else {
    fov = 38;
    // Lock Full to a fixed reference envelope covering up to 2.00 m (+ hair) so Height edits
    // visibly scale the avatar, expanding smoothly only when combined bodyBones + headScale exceed it.
    const fixedSpan = h * 1.185;
    const fullSpan = Math.max(fixedSpan, crownY);
    targetY = fullSpan * 0.504;
    subjectHeightM = fullSpan;
    minWidthM = 0.48 * fullSpan;
    fill = baseFill;
  }

  const visibleStageHeightM = Math.max(subjectHeightM / fill, minWidthM / stageAspect);
  const canvasHeightM = visibleStageHeightM / stageHeightFrac;
  const halfFov = Math.tan(degToRad(fov / 2));
  return { targetY, distance: canvasHeightM / (2 * halfFov), fov };
}

/** Closed-form critical damping from the release pose, with zero initial velocity. */
export class PortraitOrbit {
  yaw = 0;
  pitch = 0;
  readonly maxYawRad: number;
  readonly maxPitchRad: number;
  private returnAge = 0;
  private startYaw = 0;
  private startPitch = 0;
  private returning = false;

  constructor(maxYawRad = DEFAULT_MAX_ORBIT_YAW_RAD, maxPitchRad = DEFAULT_MAX_ORBIT_PITCH_RAD) {
    this.maxYawRad = Math.max(0, maxYawRad);
    this.maxPitchRad = Math.max(0, maxPitchRad);
  }

  get isReturning(): boolean {
    return this.returning;
  }

  set(yaw: number, pitch: number): void {
    this.returning = false;
    this.yaw = clamp(Number.isFinite(yaw) ? yaw : 0, -this.maxYawRad, this.maxYawRad);
    this.pitch = clamp(Number.isFinite(pitch) ? pitch : 0, -this.maxPitchRad, this.maxPitchRad);
  }

  release(): void {
    this.startYaw = this.yaw;
    this.startPitch = this.pitch;
    this.returnAge = 0;
    this.returning = true;
  }

  step(dt: number, reducedMotion = false): void {
    if (!this.returning) return;
    this.returnAge += Math.max(0, dt);
    const t = 9 * this.returnAge;
    const remaining = (1 + t) * Math.exp(-t);
    if (reducedMotion || remaining < 0.0001) {
      this.set(0, 0);
    } else {
      this.yaw = this.startYaw * remaining;
      this.pitch = this.startPitch * remaining;
    }
  }
}

/**
 * Screen-space warm editorial studio sweep: charcoal-espresso edges fading into
 * a soft amber-taupe center vignette, subtle feathered diagonal studio gobo falloff,
 * and zero-mean procedural linen/canvas micro-grain to break up dark 8-bit banding.
 */
export function createPortraitStudioBackdrop(
  preset: PortraitStudioLightingPreset = WARM_STUDIO_LIGHTING_PRESET,
): Node {
  const { edge, center, keyLift, sheen } = preset.backdrop;
  const uv = viewportUV;
  const radius = uv.sub(vec2(0.50, 0.40)).mul(vec2(1.12, 0.92)).length();
  const glow = smoothstep(0.08, 0.72, radius).oneMinus();
  const warmKey = smoothstep(0.05, 0.58, uv.sub(vec2(0.68, 0.36)).length()).oneMinus();
  const goboAxis = uv.x.add(uv.y.mul(0.36));
  const goboSlash = smoothstep(0, 0.24, goboAxis.sub(0.86).abs()).oneMinus();
  const goboShadow = smoothstep(0, 0.18, goboAxis.sub(0.50).abs()).oneMinus().mul(0.14);
  // Broad painterly studio muslin tonal breakup (no periodic grid) + luminance-scaled 1-px IGN micro-grain.
  const mottle = uv.x.mul(5.2).add(uv.y.mul(3.1)).sin()
    .mul(uv.x.mul(3.7).sub(uv.y.mul(4.6)).cos())
    .mul(0.055);
  const ign = fract(float(52.9829189).mul(fract(dot(viewportCoordinate, vec2(0.06711056, 0.00583715))))).sub(0.5);
  const lit = mix(vec3(edge[0], edge[1], edge[2]), vec3(center[0], center[1], center[2]), glow)
    .mul(goboShadow.oneMinus().add(mottle))
    .add(vec3(keyLift[0], keyLift[1], keyLift[2]).mul(warmKey.mul(glow)))
    .add(vec3(sheen[0], sheen[1], sheen[2]).mul(goboSlash.mul(glow)));
  return lit.mul(ign.mul(0.055).add(1.0)).max(vec3(0.002));
}

interface SoftboxPanel {
  readonly nx: number;
  readonly ny: number;
  readonly nz: number;
  readonly ux: number;
  readonly uy: number;
  readonly uz: number;
  readonly vx: number;
  readonly vy: number;
  readonly vz: number;
  readonly power: number;
  readonly r: number;
  readonly g: number;
  readonly b: number;
  readonly shapeCode: 0 | 1 | 2;
  readonly gridFalloff: number;
  readonly inner: number;
}

function buildSoftboxPanels(specs: readonly StudioSoftboxSpec[]): readonly SoftboxPanel[] {
  const up = new Vector3(0, 1, 0);
  return specs.map(spec => {
    const [x, y, z] = spec.position;
    const normal = new Vector3(x, y, z).normalize();
    const u = new Vector3().crossVectors(up, normal).normalize().divideScalar(spec.width);
    const v = new Vector3().crossVectors(normal, u).normalize().divideScalar(spec.height);
    const shape = spec.shape ?? 'rect';
    const gridFalloff = clamp(spec.gridFalloff ?? 0, 0, 1);
    return {
      nx: normal.x, ny: normal.y, nz: normal.z,
      ux: u.x, uy: u.y, uz: u.z,
      vx: v.x, vy: v.y, vz: v.z,
      power: spec.power,
      r: spec.rgb[0], g: spec.rgb[1], b: spec.rgb[2],
      shapeCode: shape === 'disc' ? 1 : shape === 'octabox' ? 2 : 0,
      gridFalloff,
      inner: gridFalloff > 0 ? 0.43 - 0.05 * gridFalloff : 0.43,
    };
  });
}

function fastSmoothstep(x: number, e0: number, e1: number): number {
  if (x <= e0) return 0;
  if (x >= e1) return 1;
  const t = (x - e0) / (e1 - e0);
  return t * t * (3 - 2 * t);
}

/**
 * Linear warm studio PMREM environment for studio portraits.
 * Supports disc/octabox modifiers, egg-crate grid collimation, and directional negative fill
 * at zero per-frame GPU cost. Wet eye surfaces (`wet = true`) use physically scaled warm
 * studio octaboxes matched to the active key/fill orientation for corneal reflections.
 */
export function createStudioReflection(
  renderer: WebGPURenderer,
  wet: boolean,
  style: PortraitStyle = 'stylized',
  preset: PortraitStudioLightingPreset = WARM_STUDIO_LIGHTING_PRESET,
): CubeRenderTarget {
  const source = studioSource(wet, style, preset, wet ? 1024 : 512);
  // Info records the name on first upload. Supply a named destination with
  // r188's 256..8 GGX levels before the generator renders the first face.
  const target = new CubeRenderTarget(256, {
    minFilter: LinearMipmapLinearFilter, generateMipmaps: false,
    type: HalfFloatType, colorSpace: LinearSRGBColorSpace, depthBuffer: false,
  });
  target.texture.name = wet ? 'PMREM_Eye' : 'PMREM_Studio';
  target.texture.isPMREMTexture = true;
  const levels: { width: number; height: number }[] = target.texture.mipmaps;
  for (let size = 256; size >= 8; size >>= 1) levels.push({ width: size, height: size });
  const generator = new PMREMGenerator(renderer);
  try {
    return generator.fromEquirectangular(source, target);
  } catch (error) {
    target.dispose();
    throw error;
  } finally {
    source.dispose();
    generator.dispose();
  }
}

interface EyeSample {
  x: number; y: number; z: number;
  r: number; g: number; b: number;
}

const EYE_AMBIENT = 0.42;

function studioSource(
  wet: boolean, style: PortraitStyle, preset: PortraitStudioLightingPreset, width: number, samples?: EyeSample[],
): DataTexture {
  const height = width / 2;
  const pixels = new Uint16Array(width * height * 4);
  const styleSpec = preset[style];
  const panels = buildSoftboxPanels(wet ? preset.eyeSoftboxes : styleSpec.softboxes);
  const panelCount = panels.length;
  const ambient = wet ? EYE_AMBIENT : styleSpec.ambientScale;
  const [baseR, baseG, baseB] = preset.pmremAmbientBase;
  const [gradR, gradG, gradB] = preset.pmremAmbientGradient;
  const negFill = !wet && styleSpec.negativeFill
    ? (() => {
      const dir = new Vector3(...styleSpec.negativeFill.direction).normalize();
      return {
        dx: dir.x,
        dy: dir.y,
        dz: dir.z,
        strength: clamp(styleSpec.negativeFill.strength, 0, 0.95),
        edge0: 1 - clamp(styleSpec.negativeFill.spread ?? 1.1, 0.2, 2.0),
      };
    })()
    : null;

  const cosLon = new Float32Array(width);
  const sinLon = new Float32Array(width);
  for (let x = 0; x < width; x++) {
    const lon = ((x + 0.5) / width - 0.5) * 2 * Math.PI;
    cosLon[x] = Math.cos(lon);
    sinLon[x] = Math.sin(lon);
  }

  const half = DataUtils.toHalfFloat;
  const halfOne = half(1);
  let i = 0;
  for (let y = 0; y < height; y++) {
    const lat = ((y + 0.5) / height - 0.5) * Math.PI;
    const horizontal = Math.cos(lat);
    const vertical = Math.sin(lat);
    const floorDamp = negFill ? 1 - 0.40 * fastSmoothstep(-vertical, -0.05, 0.55) : 1;
    const rowBaseAmb = ambient * floorDamp;
    const rowR = baseR + vertical * gradR;
    const rowG = baseG + vertical * gradG;
    const rowB = baseB + vertical * gradB;
    for (let x = 0; x < width; x++) {
      const rx = cosLon[x]! * horizontal;
      const ry = vertical;
      const rz = sinLon[x]! * horizontal;
      let ambScale = rowBaseAmb;
      if (negFill) {
        const dotNf = rx * negFill.dx + ry * negFill.dy + rz * negFill.dz;
        ambScale *= 1 - negFill.strength * fastSmoothstep(dotNf, negFill.edge0, 1);
      }
      let r = rowR * ambScale;
      let g = rowG * ambScale;
      let b = rowB * ambScale;
      for (let p = 0; p < panelCount; p++) {
        const box = panels[p]!;
        const z = rx * box.nx + ry * box.ny + rz * box.nz;
        if (z <= 0) continue;
        const invZ = 1 / z;
        const du = (rx * box.ux + ry * box.uy + rz * box.uz) * invZ;
        const dv = (rx * box.vx + ry * box.vy + rz * box.vz) * invZ;
        const ax = du < 0 ? -du : du;
        const ay = dv < 0 ? -dv : dv;
        let edge: number;
        if (box.shapeCode === 1) {
          edge = Math.sqrt(ax * ax + ay * ay);
        } else if (box.shapeCode === 2) {
          const maxAxis = ax > ay ? ax : ay;
          const diag = (ax + ay) * Math.SQRT1_2;
          const octagon = maxAxis > diag ? maxAxis : diag;
          edge = octagon * 0.72 + Math.sqrt(ax * ax + ay * ay) * 0.28;
        } else {
          edge = ax > ay ? ax : ay;
        }
        if (edge >= 0.54) continue;
        const radial = edge < 0.50 ? edge * 2 : 1;
        const gridAtten = 1 - box.gridFalloff * 0.42 * radial * radial;
        const gain = box.power * gridAtten * (1 - fastSmoothstep(edge, box.inner, 0.54));
        r += gain * box.r;
        g += gain * box.g;
        b += gain * box.b;
      }
      if (samples && (r !== rowR * ambScale || g !== rowG * ambScale || b !== rowB * ambScale)) {
        const area = horizontal * (2 * Math.PI ** 2 / (width * height));
        samples.push({
          x: rx, y: ry, z: rz,
          r: (r - rowR * ambScale) * area,
          g: (g - rowG * ambScale) * area,
          b: (b - rowB * ambScale) * area,
        });
      }
      pixels[i++] = half(r);
      pixels[i++] = half(g);
      pixels[i++] = half(b);
      pixels[i++] = halfOne;
    }
  }
  const source = new DataTexture(pixels, width, height, RGBAFormat, HalfFloatType);
  source.mapping = EquirectangularReflectionMapping;
  source.minFilter = source.magFilter = LinearFilter;
  source.colorSpace = LinearSRGBColorSpace;
  source.needsUpdate = true;
  return source;
}

// The cornea needs a sharp highlight, but the tear film uses a derivative-
// filtered roughness and the caruncle also needs diffuse irradiance. Integrate
// only the luminous panel texels once at bind time. A plain box mip would mix
// a 340-radiance softbox into the wrong side of the eye at high roughness.
function filterEyeReflection(map: DataTexture, samples: EyeSample[], preset: PortraitStudioLightingPreset): void {
  const { width, height, data } = map.image;
  const levels = [{ width, height, data: data! }];
  const base = preset.pmremAmbientBase, gradient = preset.pmremAmbientGradient;
  const half = DataUtils.toHalfFloat;
  // Stop at 16x8 to retain directional diffuse light across the tear duct.
  const maxLod = 4;
  for (let lod = 1; lod <= maxLod; lod++) {
    const w = width >> lod, h = height >> lod;
    const pixels = new Uint16Array(w * h * 4);
    // r188 GGX for V=N, with weight mu / (a - b*mu)^2. The zeroth
    // and first moments over the hemisphere normalize the panel integral
    // and filter the linear sky gradient without sampling the empty studio.
    const slope2 = (1 - Math.sqrt(1 - lod / maxLod)) ** 4;
    // Bilinear reconstruction adds a tent filter with angular variance
    // (2*pi/w)^2 / 6. Compensate in half-angle space on glossy levels,
    // tapering the correction to zero at the cosine-weighted diffuse level.
    const alpha2 = slope2 - (1 - slope2) * (Math.PI / w) ** 2 / 6;
    const a = 1 + alpha2, b = 1 - alpha2, c = 2 * alpha2;
    const log = Math.log(c / a);
    const mass = b === 0 ? 1 / 8 : (b / c + log) / (b * b);
    const moment = b === 0 ? 1 / 12 : (a * a / c + 2 * a * log - c) / (b ** 3);
    const scale = 1 / (2 * Math.PI * mass);
    let i = 0;
    for (let y = 0; y < h; y++) {
      const lat = ((y + 0.5) / h - 0.5) * Math.PI;
      const ny = Math.sin(lat), horizontal = Math.cos(lat);
      const sky = ny * moment / mass;
      for (let x = 0; x < w; x++) {
        const lon = ((x + 0.5) / w - 0.5) * 2 * Math.PI;
        const nx = horizontal * Math.cos(lon), nz = horizontal * Math.sin(lon);
        let r = 0, g = 0, blue = 0;
        for (const s of samples) {
          const mu = nx * s.x + ny * s.y + nz * s.z;
          if (mu <= 0) continue;
          const d = a - b * mu;
          const weight = mu / (d * d);
          r += weight * s.r;
          g += weight * s.g;
          blue += weight * s.b;
        }
        pixels[i++] = half(r * scale + EYE_AMBIENT * (base[0] + sky * gradient[0]));
        pixels[i++] = half(g * scale + EYE_AMBIENT * (base[1] + sky * gradient[1]));
        pixels[i++] = half(blue * scale + EYE_AMBIENT * (base[2] + sky * gradient[2]));
        pixels[i++] = half(1);
      }
    }
    levels.push({ width: w, height: h, data: pixels });
  }
  map.mipmaps = levels;
}

function makeStudioLight(name: string, parent: Group): DirectionalLight {
  const light = new DirectionalLight();
  light.name = name;
  parent.add(light, light.target);
  return light;
}

// Use the same five Vogel disk taps and interleaved gradient noise as r188
// PCF. Rotate the disk as a unit so each fragment needs one sine/cosine pair.
function studioShadowFilter(renderer: WebGPURenderer, light: DirectionalLight) {
  type Filter = NonNullable<typeof light.shadow.filterNode>;
  const radius = reference('radius', 'float', light.shadow).setGroup(renderGroup);
  const mapSize = reference('mapSize', 'vec2', light.shadow).setGroup(renderGroup);
  const filter: Filter = inputs => {
    const { depthTexture, shadowCoord } = inputs;
    const type = renderer.shadowMap.type;
    if (type !== PCFShadowMap || depthTexture.isArrayTexture) {
      // r188 accepts one object here. The declarations still use positional arguments.
      const native = type === VSMShadowMap ? VSMShadowFilter : type === BasicShadowMap ? BasicShadowFilter : PCFShadowFilter;
      return (native as unknown as Filter)({ depthTexture, shadowCoord, shadow: inputs.shadow, depthLayer: inputs.depthLayer });
    }
    const phi = interleavedGradientNoise(screenCoordinate.xy).mul(2 * Math.PI);
    const rotation = vec2(phi.cos(), phi.sin());
    const scale = vec2(radius).div(mapSize);
    const x = rotation.mul(scale), y = vec2(rotation.y.negate(), rotation.x).mul(scale);
    const tap = (i: number) => {
      const r = Math.sqrt((i + 0.5) / 5);
      const theta = i * 2.399963229728653;
      const offset = x.mul(r * Math.cos(theta)).add(y.mul(r * Math.sin(theta)));
      return texture(depthTexture, shadowCoord.xy.add(offset)).compare(shadowCoord.z);
    };
    return tap(0).add(tap(1)).add(tap(2)).add(tap(3)).add(tap(4)).mul(0.2);
  };
  return filter;
}

function applyLightSpec(light: DirectionalLight, spec: StudioLightSpec, scale: number): void {
  light.color.setHex(spec.color);
  light.intensity = spec.intensity * scale;
  light.position.set(spec.position[0], spec.position[1], spec.position[2]);
}

/**
 * Shared portrait studio rig with warm editorial octabox/negative-fill PMREM,
 * dual-rim separation (ear transmission + elevated hair/shoulder kicker), eye-catchlight
 * factory, true portrait focal length framing, and critically damped drag-to-peek orbit.
 */
export class PortraitStudioRig {
  readonly preset: PortraitStudioLightingPreset;
  readonly scene = new Scene();
  readonly camera = new PerspectiveCamera(DEFAULT_PORTRAIT_STUDIO_FOV_DEG, 1, 0.20, 8);
  readonly orbit: PortraitOrbit;
  readonly lightGroup = new Group();
  readonly hemiLight: HemisphereLight;
  readonly keyLight: DirectionalLight;
  readonly fillLight: DirectionalLight;
  readonly rimLight: DirectionalLight;
  readonly hairRimLight: DirectionalLight;
  private readonly renderer: WebGPURenderer;
  /** @internal WebGPU depth scheduling for this rig's render list. */
  readonly keyShadow: StudioKeyShadow;
  private readonly ownedBackground?: Node;
  private readonly fovOverrideDeg?: number;
  private environment?: CubeRenderTarget;
  private environmentStyle?: PortraitStyle;
  private eyeTexture?: DataTexture;
  private eyeUsers = 0;
  private framing?: PortraitFraming;
  private frame?: PortraitFrameResult;
  private focusZ = 0;
  private topInsetPx = 0;
  private headroomRatio = DEFAULT_PORTRAIT_HEADROOM_RATIO;
  private qualityMode: 'standard' | 'desktop-ultra' = 'desktop-ultra';

  constructor(renderer: WebGPURenderer, options: PortraitStudioRigOptions = {}) {
    this.renderer = renderer;
    this.preset = options.preset ?? WARM_STUDIO_LIGHTING_PRESET;
    this.fovOverrideDeg = options.fovOverrideDeg === undefined
      ? DEFAULT_PORTRAIT_STUDIO_FOV_DEG
      : options.fovOverrideDeg ?? undefined;
    this.orbit = new PortraitOrbit(options.maxYawRad, options.maxPitchRad);
    this.hemiLight = new HemisphereLight(this.preset.hemiSky, this.preset.hemiGround);
    this.keyLight = makeStudioLight('key', this.lightGroup);
    this.fillLight = makeStudioLight('fill', this.lightGroup);
    this.rimLight = makeStudioLight('rim', this.lightGroup);
    this.hairRimLight = makeStudioLight('hairRim', this.lightGroup);
    this.hairRimLight.castShadow = false;
    this.hairRimLight.intensity = 0;
    this.scene.add(this.lightGroup, this.hemiLight);

    if (options.backgroundNode === undefined) {
      this.ownedBackground = createPortraitStudioBackdrop(this.preset);
      this.scene.backgroundNode = this.ownedBackground;
    } else {
      this.scene.backgroundNode = options.backgroundNode;
    }

    const shadowMapSize = options.shadowMapSize ?? DEFAULT_SHADOW_MAP_SIZE;
    this.keyLight.castShadow = true;
    this.keyLight.shadow.mapSize.set(shadowMapSize, shadowMapSize);
    this.keyLight.shadow.bias = -0.000061;
    this.keyLight.shadow.filterNode = studioShadowFilter(renderer, this.keyLight);
    this.keyLight.shadow.shadowNode = this.keyShadow = new StudioKeyShadow(this.keyLight, this);
  }

  get currentFrame(): Readonly<PortraitFrameResult> | undefined {
    return this.frame;
  }

  /** Overlapping bust bindings can share the same pixels. Rotation is per material. */
  createEyeReflection(): { readonly texture: DataTexture; dispose(): void } {
    if (!this.eyeTexture) {
      const samples: EyeSample[] = [];
      const texture = studioSource(true, this.environmentStyle ?? 'realistic', this.preset, 256, samples);
      texture.name = 'EyeReflection_Equirect';
      texture.userData.eyeReflectionGGX = true;
      texture.wrapS = RepeatWrapping;
      texture.minFilter = LinearMipmapLinearFilter;
      filterEyeReflection(texture, samples, this.preset);
      this.eyeTexture = texture;
    }
    const texture = this.eyeTexture;
    this.eyeUsers++;
    let released = false;
    return {
      texture,
      dispose: () => {
        if (released) return;
        released = true;
        if (--this.eyeUsers === 0) {
          this.eyeTexture = undefined;
          texture.dispose();
        }
      },
    };
  }

  /** Adjust realistic PCF penumbra radius for Standard (no TRAA) vs Desktop Ultra (TRAA). */
  setQualityMode(mode: 'standard' | 'desktop-ultra'): void {
    this.qualityMode = mode;
    this.updateShadowRadius();
  }

  private updateShadowRadius(): void {
    // r188 multiplies shadow.radius by 1 / mapSize. Keep penumbra widths
    // fixed in world space, including for explicit 512 and 2048 overrides.
    const radius = this.environmentStyle !== 'realistic' ? 3.75
      : this.qualityMode === 'desktop-ultra' ? DEFAULT_PORTRAIT_SHADOW_RADIUS_ULTRA
        : DEFAULT_PORTRAIT_SHADOW_RADIUS_STANDARD;
    const shadow = this.keyLight.shadow;
    shadow.radius = radius * shadow.mapSize.x / DEFAULT_SHADOW_MAP_SIZE;
  }

  configure(config: PortraitRigConfig, width: number, height: number): void {
    const f = this.framing = config.framing;
    const real = config.style === 'realistic';
    const styleSpec = this.preset[config.style];
    if (this.environmentStyle !== config.style) {
      const next = createStudioReflection(this.renderer, false, config.style, this.preset);
      this.scene.environment = next.texture;
      this.environment?.dispose();
      this.environment = next;
      this.environmentStyle = config.style;
    }
    this.focusZ = real ? 0.043 : 0.036;
    this.lightGroup.position.set(0, f.eyeHeightM, real ? 0.04 : 0.02);

    const scale = f.supportsCatExtras ? 0.82 : 1;
    applyLightSpec(this.keyLight, styleSpec.key, scale);
    applyLightSpec(this.fillLight, styleSpec.fill, scale);
    applyLightSpec(this.rimLight, styleSpec.rim, scale);
    if (styleSpec.hairRim) {
      applyLightSpec(this.hairRimLight, styleSpec.hairRim, scale);
    } else {
      this.hairRimLight.intensity = 0;
    }

    const shadow = this.keyLight.shadow;
    const radius = real ? 0.31 : 0.43;
    this.updateShadowRadius();
    shadow.intensity = real ? 0.44 : 0.64;
    // Both the depth interval and the physical filter footprint are unchanged.
    // On the realistic bust 0.42 mm plus the 0.16 mm depth bias stays subtexel.
    shadow.normalBias = real ? 0.00042 : 0.0006;
    Object.assign(shadow.camera, {
      left: -radius, right: radius, top: radius, bottom: -radius, near: 0.55, far: 3.1,
    });
    shadow.camera.updateProjectionMatrix();

    this.hemiLight.groundColor.setHex(styleSpec.hemiGround ?? this.preset.hemiGround);
    this.hemiLight.intensity = styleSpec.hemiIntensity;
    this.scene.environmentIntensity = styleSpec.environmentIntensity;
    this.resize(width, height);
  }

  resize(
    width: number,
    height: number,
    topInsetPx = this.topInsetPx,
    headroomRatio = this.headroomRatio,
  ): void {
    this.topInsetPx = topInsetPx;
    this.headroomRatio = headroomRatio;
    if (!this.framing || width <= 0 || height <= 0) return;
    const frame = this.frame = portraitFrame(
      this.framing, width, height, topInsetPx, headroomRatio, this.fovOverrideDeg,
    );
    this.camera.aspect = frame.aspect;
    this.camera.fov = frame.fov;
    this.camera.updateProjectionMatrix();
  }

  update(dt: number, time: number, reduced = false): void {
    if (!this.frame) return;
    this.orbit.step(dt, reduced);
    const { distance, focusY } = this.frame;
    const breath = reduced ? 0 : Math.sin(1.37 * time) + 0.28 * Math.sin(2.53 * time + 1);
    const yaw = this.orbit.yaw + (reduced ? 0 : 0.006 * Math.sin(0.47 * time));
    const pitch = this.orbit.pitch + 0.003 * breath;
    const radius = (distance + 0.0018 * breath) * Math.cos(pitch);
    this.camera.position.set(
      radius * Math.sin(yaw),
      focusY + distance * Math.sin(pitch),
      this.focusZ + radius * Math.cos(yaw),
    );
    this.camera.lookAt(0, focusY + 0.00065 * breath, this.focusZ);
    this.camera.updateMatrixWorld();
    this.lightGroup.rotation.y = this.scene.environmentRotation.y = 0.56 * yaw;
  }

  dispose(): void {
    this.keyShadow.attach();
    this.scene.environment = null;
    this.scene.backgroundNode = null;
    this.environment?.dispose();
    this.ownedBackground?.dispose();
    this.keyLight.dispose();
    this.fillLight.dispose();
    this.rimLight.dispose();
    this.hairRimLight.dispose();
    this.hemiLight.dispose();
    this.scene.clear();
  }
}
