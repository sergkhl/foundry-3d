import {
  DataTexture, DataUtils, DirectionalLight, EquirectangularReflectionMapping, Group, HalfFloatType,
  HemisphereLight, LinearFilter, LinearSRGBColorSpace, MathUtils, PMREMGenerator, PerspectiveCamera,
  RGBAFormat, Scene, Vector3,
  type CubeRenderTarget, type Node, type WebGPURenderer,
} from 'three/webgpu';
import { mix, smoothstep, vec2, vec3, viewportUV } from 'three/tsl';

const { clamp, degToRad } = MathUtils;

export const DEFAULT_MAX_ORBIT_YAW_RAD = degToRad(28);
export const DEFAULT_MAX_ORBIT_PITCH_RAD = degToRad(14);
export const DEFAULT_PORTRAIT_HEADROOM_RATIO = 0.038;

export type PortraitStyle = 'stylized' | 'realistic';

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
  /** Custom scene background node. Defaults to smoked-glass studio radiance; pass null to disable. */
  backgroundNode?: Node | null;
  /** Square key shadow map resolution in texels (default 2048). */
  shadowMapSize?: number;
  /** Maximum drag-to-peek yaw offset in radians (default 28 deg). */
  maxYawRad?: number;
  /** Maximum drag-to-peek pitch offset in radians (default 14 deg). */
  maxPitchRad?: number;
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
): PortraitFrameResult {
  const aspect = width / height;
  const halfFov = Math.tan(degToRad(f.cameraFovDeg) / 2);
  const span = 2 * f.defaultCameraDistM * halfFov;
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
  return { aspect, heightM, focusY, distance: heightM / (2 * halfFov), fov: f.cameraFovDeg };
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
 * Screen-space radiance keeps the backdrop still while the subject turns.
 * A broad cool pool, warm reflection and oblique highlight fade into obsidian edges.
 */
export function createSmokedGlassBackdrop(): Node {
  const uv = viewportUV;
  const radius = uv.sub(vec2(0.51, 0.39)).mul(vec2(1.12, 0.91)).length();
  const glow = smoothstep(0.08, 0.7, radius).oneMinus();
  const warm = smoothstep(0.04, 0.57, uv.sub(vec2(0.28, 0.38)).length()).oneMinus();
  const sheen = smoothstep(0, 0.19, uv.x.add(uv.y.mul(0.32)).sub(0.88).abs()).oneMinus();
  return mix(vec3(0.026, 0.03, 0.042), vec3(0.074, 0.09, 0.118), glow)
    .add(vec3(0.065, 0.034, 0.009).mul(warm.mul(glow)))
    .add(vec3(0.009, 0.012, 0.016).mul(sheen.mul(glow)));
}

interface SoftboxPanel {
  readonly normal: Vector3;
  readonly u: Vector3;
  readonly v: Vector3;
  readonly power: number;
  readonly rgb: readonly [number, number, number];
}

/**
 * Linear softbox PMREM environment for studio portraits.
 * Only wet eye surfaces (cornea/tearline) use `wet = true` with high-luminance
 * catchlights so skin and hair highlights stay within exposure.
 */
export function createStudioReflection(
  renderer: WebGPURenderer, wet: boolean, style: PortraitStyle = 'stylized',
): CubeRenderTarget {
  const width = 1024;
  const height = 512;
  const pixels = new Uint16Array(width * height * 4);
  const up = new Vector3(0, 1, 0);
  const makePanel = (
    x: number, y: number, z: number,
    w: number, h: number,
    power: number,
    rgb: readonly [number, number, number],
  ): SoftboxPanel => {
    const normal = new Vector3(x, y, z).normalize();
    const u = new Vector3().crossVectors(up, normal).normalize();
    const v = new Vector3().crossVectors(normal, u);
    return { normal, u: u.divideScalar(w), v: v.divideScalar(h), power, rgb };
  };
  // Keep the broad sky dimmer than the key. Narrow, brighter strips break up
  // the wet lip and hair highlights without lifting the shadow side of the face.
  const portrait = !wet && style === 'realistic';
  const panels: readonly SoftboxPanel[] = portrait ? [
    makePanel(0.51, 0.44, 0.95, 0.39, 0.49, 5.2, [1, 0.95, 0.90]),
    makePanel(-0.63, 0.21, 0.84, 0.28, 0.46, 1.1, [0.80, 0.90, 1]),
    makePanel(-0.24, 0.17, 0.97, 0.132, 0.15, 14, [1, 0.97, 0.94]),
    makePanel(0.32, 0.09, 0.97, 0.064, 0.18, 9, [0.86, 0.96, 1]),
    makePanel(0.57, 0.48, -0.86, 0.64, 0.27, 4.5, [1, 0.85, 0.66]),
  ] : [
    makePanel(0.43, 0.43, 0.95, 0.31, 0.39, 3.6, [1, 0.94, 0.85]),
    makePanel(-0.56, 0.28, 0.81, 0.32, 0.52, 1.4, [0.8, 0.9, 1]),
    makePanel(-0.29, 0.18, 0.97, 0.136, 0.155, wet ? 390 : 9, [1, 0.98, 0.97]),
    makePanel(0.37, 0.075, 0.97, 0.053, 0.128, wet ? 145 : 5, [0.86, 0.96, 1]),
    makePanel(-0.51, 0.6, -0.8, 0.8, 0.24, 2.6, [1, 0.95, 0.83]),
  ];
  const ray = new Vector3();
  const ambient = portrait ? 0.67 : 1;
  const half = DataUtils.toHalfFloat;
  let i = 0;
  for (let y = 0; y < height; y++) {
    const lat = ((y + 0.5) / height - 0.5) * Math.PI;
    const horizontal = Math.cos(lat);
    const vertical = Math.sin(lat);
    for (let x = 0; x < width; x++) {
      const lon = ((x + 0.5) / width - 0.5) * 2 * Math.PI;
      ray.set(Math.cos(lon) * horizontal, vertical, Math.sin(lon) * horizontal);
      let r = (0.19 + vertical * 0.075) * ambient;
      let g = (0.20 + vertical * 0.099) * ambient;
      let b = (0.22 + vertical * 0.123) * ambient;
      for (const box of panels) {
        const z = ray.dot(box.normal);
        if (z <= 0) continue;
        const edge = Math.max(Math.abs(ray.dot(box.u)), Math.abs(ray.dot(box.v))) / z;
        if (edge >= 0.54) continue;
        const gain = box.power * (1 - MathUtils.smoothstep(edge, 0.43, 0.54));
        r += gain * box.rgb[0];
        g += gain * box.rgb[1];
        b += gain * box.rgb[2];
      }
      pixels[i++] = half(r);
      pixels[i++] = half(g);
      pixels[i++] = half(b);
      pixels[i++] = half(1);
    }
  }
  const source = new DataTexture(pixels, width, height, RGBAFormat, HalfFloatType);
  source.mapping = EquirectangularReflectionMapping;
  source.minFilter = source.magFilter = LinearFilter;
  source.colorSpace = LinearSRGBColorSpace;
  source.needsUpdate = true;
  const generator = new PMREMGenerator(renderer);
  try {
    return generator.fromEquirectangular(source);
  } finally {
    source.dispose();
    generator.dispose();
  }
}

type LightTuple = readonly [colorHex: number, intensity: number, x: number, y: number, z: number];

const REALISTIC_LIGHT_RIG: readonly [LightTuple, LightTuple, LightTuple] = [
  [0xfff2e9, 2.28, 0.80, 0.77, 1.26],
  [0xddeaff, 0.54, -0.93, 0.23, 1.03],
  // Rake the ear from below the rear waves. A high rim hits the hair
  // first, leaving the visible helix in the groom's transmission shadow.
  [0xffd3aa, 1.18, -0.60, -1.68, -0.68],
];

const STYLIZED_LIGHT_RIG: readonly [LightTuple, LightTuple, LightTuple] = [
  [0xfff1dd, 2.72, -0.84, 0.89, 1.2],
  [0xd4e6ff, 1.09, 0.95, 0.37, 0.97],
  [0xffdfbc, 3.05, 0.7, 0.96, -1.1],
];

function makeStudioLight(name: string, parent: Group): DirectionalLight {
  const light = new DirectionalLight();
  light.name = name;
  parent.add(light, light.target);
  return light;
}

/**
 * Shared 3-point portrait studio rig with calibrated PMREM, eye-catchlight
 * factory, responsive framing, and critically damped drag-to-peek orbit.
 */
export class PortraitStudioRig {
  readonly scene = new Scene();
  readonly camera = new PerspectiveCamera(22, 1, 0.05, 8);
  readonly orbit: PortraitOrbit;
  readonly lightGroup = new Group();
  readonly hemiLight = new HemisphereLight(0xe7f1ff, 0xffd9c3);
  readonly keyLight: DirectionalLight;
  readonly fillLight: DirectionalLight;
  readonly rimLight: DirectionalLight;
  private readonly renderer: WebGPURenderer;
  private readonly ownedBackground?: Node;
  private environment?: CubeRenderTarget;
  private environmentStyle?: PortraitStyle;
  private framing?: PortraitFraming;
  private frame?: PortraitFrameResult;
  private focusZ = 0;
  private topInsetPx = 0;
  private headroomRatio = DEFAULT_PORTRAIT_HEADROOM_RATIO;

  constructor(renderer: WebGPURenderer, options: PortraitStudioRigOptions = {}) {
    this.renderer = renderer;
    this.orbit = new PortraitOrbit(options.maxYawRad, options.maxPitchRad);
    this.keyLight = makeStudioLight('key', this.lightGroup);
    this.fillLight = makeStudioLight('fill', this.lightGroup);
    this.rimLight = makeStudioLight('rim', this.lightGroup);
    this.scene.add(this.lightGroup, this.hemiLight);

    if (options.backgroundNode === undefined) {
      this.ownedBackground = createSmokedGlassBackdrop();
      this.scene.backgroundNode = this.ownedBackground;
    } else {
      this.scene.backgroundNode = options.backgroundNode;
    }

    const shadowMapSize = options.shadowMapSize ?? 2048;
    this.keyLight.castShadow = true;
    this.keyLight.shadow.mapSize.set(shadowMapSize, shadowMapSize);
    this.keyLight.shadow.bias = -0.000061;
  }

  get currentFrame(): Readonly<PortraitFrameResult> | undefined {
    return this.frame;
  }

  /** Owned by the realistic bust binding and released with its eye materials. */
  createEyeReflection(): CubeRenderTarget {
    return createStudioReflection(this.renderer, true);
  }

  configure(config: PortraitRigConfig, width: number, height: number): void {
    const f = this.framing = config.framing;
    const real = config.style === 'realistic';
    if (this.environmentStyle !== config.style) {
      const next = createStudioReflection(this.renderer, false, config.style);
      this.scene.environment = next.texture;
      this.environment?.dispose();
      this.environment = next;
      this.environmentStyle = config.style;
    }
    this.focusZ = real ? 0.043 : 0.036;
    this.lightGroup.position.set(0, f.eyeHeightM, real ? 0.04 : 0.02);

    const scale = f.supportsCatExtras ? 0.82 : 1;
    const preset = real ? REALISTIC_LIGHT_RIG : STYLIZED_LIGHT_RIG;
    const lights: readonly [DirectionalLight, DirectionalLight, DirectionalLight] = [
      this.keyLight, this.fillLight, this.rimLight,
    ];
    for (let i = 0; i < 3; i++) {
      const light = lights[i]!;
      const [colorHex, intensity, x, y, z] = preset[i]!;
      light.color.setHex(colorHex);
      light.intensity = intensity * scale;
      light.position.set(x, y, z);
    }

    const shadow = this.keyLight.shadow;
    const radius = real ? 0.295 : 0.43;
    shadow.radius = real ? 11 : 7.5;
    shadow.intensity = real ? 0.57 : 0.63;
    shadow.normalBias = real ? 0.00032 : 0.0006;
    Object.assign(shadow.camera, {
      left: -radius, right: radius, top: radius, bottom: -radius, near: 0.55, far: 3.1,
    });
    shadow.camera.updateProjectionMatrix();

    this.hemiLight.intensity = real ? 0.15 : 0.39;
    this.scene.environmentIntensity = real ? 0.56 : 0.76;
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
    const frame = this.frame = portraitFrame(this.framing, width, height, topInsetPx, headroomRatio);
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
    this.scene.environment = null;
    this.scene.backgroundNode = null;
    this.environment?.dispose();
    this.ownedBackground?.dispose();
    this.keyLight.dispose();
    this.fillLight.dispose();
    this.rimLight.dispose();
    this.hemiLight.dispose();
    this.scene.clear();
  }
}
