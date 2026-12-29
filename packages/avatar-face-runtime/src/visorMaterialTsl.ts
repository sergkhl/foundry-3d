import {
  Color, FrontSide,
  type ColorRepresentation, type Material, type Node, type Texture, type UniformNode,
} from 'three/webgpu';
import {
  dot, float, mix, normalView, positionViewDirection, smoothstep, texture, uniform, uv, vec2, vec3,
} from 'three/tsl';
import { clamp01 } from './arkitNames.ts';
import { StudioPhysicalNodeMaterial } from './avatarMaterialNodes.ts';
import { DEFAULT_VISOR_OPACITY, VISOR_OPACITY_MAX, VISOR_OPACITY_MIN } from './avatarRecipe.ts';

export interface AvatarVisorMaterialOptions {
  /** Electrochromic tint density clamped to [0.15, 0.95] (default: 0.25 clear glass). */
  visorOpacity?: number;
  /** Emissive HUD trace color driven by recipe suitAccentHex (default: '#e5c37a'). */
  hudEmissiveHex?: ColorRepresentation;
  /** Emissive HUD trace intensity multiplier (default: 1.35). */
  hudEmissiveIntensity?: number;
  /** Optional KTX2 texture carrying HUD reticle/circuit alpha or luminance mask. */
  hudMaskMap?: Texture | null;
  /** Dark aerospace polycarbonate glass base tint (default: '#0b121c'). */
  baseTintHex?: ColorRepresentation;
  /** Share a live cel uniform or supply a scalar [0, 1] for stepped Fresnel/specular edges (default: 0). */
  celStrength?: number | UniformNode<'float', number>;
  /** Glossy aerospace polycarbonate roughness (default: 0.06). */
  roughness?: number;
  /** Outer clearcoat weight (default: 1.0). */
  clearcoat?: number;
}

function clampVisorOpacity(value: number): number {
  if (!Number.isFinite(value)) return DEFAULT_VISOR_OPACITY;
  return Math.max(VISOR_OPACITY_MIN, Math.min(VISOR_OPACITY_MAX, value));
}

function proceduralPeripheralHudMask(): Node<'float'> {
  const st = uv();
  const centered = st.sub(0.5).mul(2);
  const ax = centered.x.abs();
  const ay = centered.y.abs();

  // Curved elliptical perimeter arc near the visor rim.
  const radial = vec2(centered.x.mul(0.92), centered.y.mul(1.08)).length();
  const outerArc = smoothstep(0.78, 0.84, radial).mul(smoothstep(0.97, 0.91, radial));

  // Peripheral side corner brackets and subtle alignment ticks.
  const sideBand = smoothstep(0.66, 0.71, ax).mul(smoothstep(0.93, 0.88, ax));
  const vertBracket = smoothstep(0.32, 0.37, ay).mul(smoothstep(0.76, 0.71, ay));
  const horizTick = smoothstep(0.62, 0.67, ax).mul(smoothstep(0.84, 0.79, ax))
    .mul(smoothstep(0.03, 0.01, ay.sub(0.54).abs()));
  const bracketMask = sideBand.mul(vertBracket).mul(0.65).max(horizTick);

  // Subtle perimeter scanline modulation confined strictly to the outer arc.
  const scanWave = st.y.mul(180).sin().mul(0.5).add(0.5);
  const rimScan = outerArc.mul(mix(float(0.35), float(0.85), scanWave));

  // Central eye keep-out ellipse keeps the ARKit-52 eyes unobscured in clear mode.
  const eyeClear = smoothstep(0.52, 0.68, vec2(centered.x.mul(0.85), centered.y.mul(1.15)).length());
  return bracketMask.max(rimScan).mul(eyeClear).clamp();
}

/**
 * WebGPU TSL electrochromic aerospace polycarbonate HUD visor material.
 * Smoothly transitions from clear glass (`uVisorOpacity = 0.15`, Fresnel rim up to ~0.48)
 * to opaque reflective dark electrochromic armor (`uVisorOpacity = 0.95`) with live
 * suit-accent HUD emissive traces and optional stepped cel Fresnel shading.
 */
export class AvatarVisorMaterial extends StudioPhysicalNodeMaterial {
  readonly uVisorOpacity = uniform(DEFAULT_VISOR_OPACITY).setName('uVisorOpacity');
  readonly uHudEmissiveColor = uniform(new Color('#e5c37a')).setName('uHudEmissiveColor');
  readonly uHudEmissiveIntensity = uniform(1.35).setName('uHudEmissiveIntensity');
  readonly uBaseTintColor = uniform(new Color('#0b121c')).setName('uBaseTintColor');
  readonly uCelStrength: UniformNode<'float', number>;
  hudMaskMap: Texture | null;

  constructor(options: AvatarVisorMaterialOptions = {}) {
    super();
    this.name = 'AvatarVisor';
    this.transparent = true;
    this.depthWrite = false;
    this.side = FrontSide;
    this.roughness = clamp01(options.roughness ?? 0.06);
    this.clearcoat = clamp01(options.clearcoat ?? 1.0);
    this.clearcoatRoughness = 0.04;
    this.ior = 1.585;
    this.reflectivity = 0.9;
    this.metalness = 0;

    this.uVisorOpacity.value = clampVisorOpacity(options.visorOpacity ?? DEFAULT_VISOR_OPACITY);
    if (options.hudEmissiveHex !== undefined) this.uHudEmissiveColor.value.set(options.hudEmissiveHex);
    const intensity = options.hudEmissiveIntensity ?? 1.35;
    this.uHudEmissiveIntensity.value = Number.isFinite(intensity) ? Math.max(0, intensity) : 1.35;
    if (options.baseTintHex !== undefined) this.uBaseTintColor.value.set(options.baseTintHex);
    this.uCelStrength = typeof options.celStrength === 'object'
      ? options.celStrength
      : uniform(clamp01(options.celStrength ?? 0)).setName('uCelStrength');
    this.hudMaskMap = options.hudMaskMap ?? null;

    this.setupVisorNodes();
  }

  setVisorOpacity(opacity: number): void {
    this.uVisorOpacity.value = clampVisorOpacity(opacity);
  }

  setHudEmissiveHex(hex: ColorRepresentation): void {
    this.uHudEmissiveColor.value.set(hex);
  }

  setCelStrength(strength: number): void {
    this.uCelStrength.value = clamp01(strength);
  }

  override copy(source: Material): this {
    if (source === this) return this;
    if (!(source instanceof AvatarVisorMaterial)) return super.copy(source);
    const { uVisorOpacity, uHudEmissiveColor, uHudEmissiveIntensity, uBaseTintColor, uCelStrength } = this;
    super.copy(source);
    Object.assign(this, {
      uVisorOpacity,
      uHudEmissiveColor,
      uHudEmissiveIntensity,
      uBaseTintColor,
      uCelStrength,
      hudMaskMap: source.hudMaskMap,
    });
    this.setVisorOpacity(source.uVisorOpacity.value);
    uHudEmissiveColor.value.copy(source.uHudEmissiveColor.value);
    uHudEmissiveIntensity.value = source.uHudEmissiveIntensity.value;
    uBaseTintColor.value.copy(source.uBaseTintColor.value);
    this.setCelStrength(source.uCelStrength.value);
    this.setupVisorNodes();
    this.needsUpdate = true;
    return this;
  }

  private setupVisorNodes(): void {
    const ndotv = dot(normalView, positionViewDirection).clamp(0, 1);
    const rawFresnel = ndotv.oneMinus().pow(3.2);
    const cel = this.uCelStrength.clamp();
    // Crisp stepped Fresnel edge when celStrength > 0; smooth physical Fresnel when cel = 0.
    const celFresnel = smoothstep(0.18, 0.24, rawFresnel).mul(0.55)
      .add(smoothstep(0.58, 0.65, rawFresnel).mul(0.45));
    const fresnel = mix(rawFresnel, celFresnel, cel);

    const baseOpacity = this.uVisorOpacity.clamp(VISOR_OPACITY_MIN, VISOR_OPACITY_MAX);
    const electro = smoothstep(VISOR_OPACITY_MIN, VISOR_OPACITY_MAX, baseOpacity);

    // Clear glass (0.15) lifts to ~0.48 at grazing angles so the curved glass reads crisply
    // while keeping the animated ARKit-52 face and tucked hair inside clear; dark HUD mode (0.95)
    // becomes rich reflective dark polycarbonate armor.
    const fresnelOpacityLift = mix(float(0.33), float(0.04), electro);
    this.opacityNode = baseOpacity.add(fresnel.mul(fresnelOpacityLift)).clamp(VISOR_OPACITY_MIN, 0.99);

    const rimTint = mix(vec3(0.55, 0.72, 0.88), this.uHudEmissiveColor.rgb, 0.35);
    const bodyTint = mix(this.uBaseTintColor.rgb, this.uBaseTintColor.rgb.mul(0.55), electro);
    this.colorNode = bodyTint.add(rimTint.mul(fresnel).mul(mix(float(0.18), float(0.32), electro)));

    // Transition smoothly from dielectric clear polycarbonate to reflective dark electrochromic metallic glass.
    this.metalnessNode = mix(float(0.04), float(0.68), electro);
    this.roughnessNode = mix(float(this.roughness), float(Math.max(0.02, this.roughness * 0.5)), cel);

    let hudMask: Node<'float'>;
    if (this.hudMaskMap) {
      const maskTex = texture(this.hudMaskMap, uv());
      // Supports linear R/RGB masks (A=1), alpha-only masks (RGB=1), single-channel RedFormat, and RGBA masks.
      hudMask = maskTex.r.min(maskTex.a).clamp();
    } else {
      hudMask = proceduralPeripheralHudMask();
    }

    const hudBoost = mix(float(0.65), float(1.45), electro);
    const rimAccent = fresnel.mul(0.14).mul(electro);
    this.emissiveNode = this.uHudEmissiveColor.rgb
      .mul(this.uHudEmissiveIntensity.max(0))
      .mul(hudBoost)
      .mul(hudMask.add(rimAccent));
  }
}

export function createAvatarVisorMaterial(options: AvatarVisorMaterialOptions = {}): AvatarVisorMaterial {
  return new AvatarVisorMaterial(options);
}
