import {
  LinearSRGBColorSpace, NoColorSpace, PhysicalLightingModel, RGB_BPTC_SIGNED_Format, RGB_BPTC_UNSIGNED_Format,
  RGBAFormat, RGBA_ASTC_4x4_Format, RGBA_BPTC_Format, RGBA_ETC2_EAC_Format, RGBA_S3TC_DXT5_Format,
  UnsignedByteType, type LightingModelDirectInput, type Node, type NodeBuilder, type Texture, type UniformNode,
} from 'three/webgpu';
import { attribute, diffuseContribution, mix, normalView, smoothstep, varying, vec3 } from 'three/tsl';

/** GPU texture formats carrying four independent RGBA channels (including UASTC transcodes). */
export const RGBA_TEXTURE_FORMATS: ReadonlySet<number> = new Set<number>([
  RGBAFormat,
  RGBA_ASTC_4x4_Format,
  RGBA_BPTC_Format,
  RGBA_ETC2_EAC_Format,
  RGBA_S3TC_DXT5_Format,
]);

export function isLinear(map: Texture): boolean {
  return map.colorSpace === NoColorSpace || map.colorSpace === LinearSRGBColorSpace;
}

export function isLdrTexture(map: Texture): boolean {
  return map.type === UnsignedByteType
    && map.format !== RGB_BPTC_SIGNED_Format
    && map.format !== RGB_BPTC_UNSIGNED_Format;
}

export function hasRgbaChannels(map: Texture): boolean {
  return RGBA_TEXTURE_FORMATS.has(map.format);
}

export interface TextureValidationOptions {
  ldr?: boolean;
  linear?: boolean;
  unpremultiplied?: boolean;
  rgba?: boolean;
}

/** Shared TSL map validator for LDR, linear, unpremultiplied, and four-channel RGBA data maps. */
export function assertTextureFormat(
  map: Texture | null | undefined,
  role: string,
  options: TextureValidationOptions = {},
): void {
  if (!map) return;
  if (options.ldr && !isLdrTexture(map)) {
    throw new Error(`${role} requires an LDR texture`);
  }
  if (options.linear && options.unpremultiplied) {
    if (!isLinear(map) || map.premultiplyAlpha) {
      throw new Error(`${role} requires unpremultiplied linear data`);
    }
  } else if (options.linear && !isLinear(map)) {
    throw new Error(`${role} requires linear data`);
  } else if (options.unpremultiplied && map.premultiplyAlpha) {
    throw new Error(`${role} requires unpremultiplied data`);
  }
  if (options.rgba && !hasRgbaChannels(map)) {
    throw new Error(`${role} requires four independent RGBA channels`);
  }
}

export class AvatarLightingModel extends PhysicalLightingModel {
  private readonly strength: UniformNode<'float'>;

  constructor(strength: UniformNode<'float'>) {
    super();
    this.strength = strength;
  }

  override direct(input: LightingModelDirectInput, builder: NodeBuilder): void {
    // Isolate this light's diffuse lobe. The standard implementation still
    // contributes specular, shadowing, environment and occlusion normally.
    const pbr = vec3(0).toVar();
    super.direct({ ...input, reflectedLight: { ...input.reflectedLight, directDiffuse: pbr } }, builder);
    const nl = normalView.dot(input.lightDirection as Node<'vec3'>);
    const wrap = nl.add(0.32).div(1.32).clamp();
    // Let the jaw turn through a wider shadow transition. Fixed widths also
    // work inside the hair mask branch, where derivatives can be non-uniform.
    const bands = smoothstep(0.12, 0.30, wrap).add(smoothstep(0.67, 0.77, wrap)).mul(0.5);
    const scattering = wrap.mul(vec3(1.0, 0.74, 0.62));
    const cel = mix(vec3(bands), scattering, 0.18)
      .mul(diffuseContribution).mul(input.lightColor as Node<'vec3'>).mul(1 / Math.PI);
    const direct = input.reflectedLight.directDiffuse as Node<'vec3'>;
    direct.addAssign(mix(pbr, cel, this.strength.clamp()));
  }
}

/** Use a flat integer varying so adjacent atlas layers never interpolate. */
export const slotLayer = varying(attribute('aSlotLayer', 'uint'), 'vSlotLayer').setInterpolation('flat');
