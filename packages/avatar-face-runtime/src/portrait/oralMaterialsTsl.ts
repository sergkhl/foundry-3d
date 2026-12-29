import {
  Color,
  type ColorRepresentation, type Material, type Node, type NodeBuilder, type Texture,
} from 'three/webgpu';
import { color, float, luminance, mix, smoothstep, texture, uniform, uv, vec3 } from 'three/tsl';
import { clamp01 } from '../arkitNames.ts';
import { StudioLightingModel, StudioPhysicalNodeMaterial } from '../avatarMaterialNodes.ts';
import { lipOpeningLimit } from '../speechCalibration.ts';

/** Visible oral aperture in rig units. The incisors and tongue receive light on
 * parted, rounded (OW/UW), and dental (TH) shapes, but never through a sealed lip seam. */
export function computeLipAperture(
  values: ArrayLike<number> | undefined, dictionary: Readonly<Record<string, number>> | undefined,
): number {
  if (!values || !dictionary) return 0;
  const read = (key: string) => clamp01(values[dictionary[key] ?? -1] ?? 0);
  const jaw = read('jawOpen'), close = read('mouthClose');
  const parted = Math.min(
    1,
    0.29 * (read('mouthUpperUpLeft') + read('mouthUpperUpRight'))
      + 0.24 * (read('mouthLowerDownLeft') + read('mouthLowerDownRight'))
      + 0.09 * (read('mouthStretchLeft') + read('mouthStretchRight'))
      + 0.45 * read('mouthFunnel')
      + 0.25 * read('tongueOut'),
  );
  return clamp01((jaw + (1 - jaw) * parted) * (1 - close) * lipOpeningLimit(close));
}

export type RealisticOralPart = 'enamel' | 'gum' | 'tongue' | 'teethGums';

export interface RealisticOralMaterialOptions {
  part: RealisticOralPart;
  /** Borrowed sRGB base color. The arch runs along U, gum to incisal edge along V. */
  map?: Texture | null;
  color?: ColorRepresentation;
  /** Only upper enamel receives the additional light through the lip aperture. */
  upperArch?: boolean;
  jawOpen?: number;
  oralBounceColor?: ColorRepresentation;
  oralBounceStrength?: number;
}

const enamel = color('#ebe2d0').rgb;
const gum = color('#a95559').rgb;
const tongue = color('#a34c54').rgb;

function enamelMask(rgb: Node<'vec3'>) {
  // Classify before applying the GLB base-color factor. The lower arch is
  // substantially darker than the upper one even with the same atlas.
  const peak = rgb.r.max(rgb.g).max(rgb.b);
  const saturation = peak.sub(rgb.g.min(rgb.b).min(rgb.r)).div(peak.max(0.001));
  const neutral = smoothstep(0.36, 0.63, saturation).oneMinus();
  return neutral.mul(smoothstep(0.025, 0.075, luminance(rgb)));
}

function papillae() {
  // Jitter one papilla per cell. Fade out the relief before the cells alias.
  const p = uv().mul(118);
  const id = p.floor();
  const jitter = id.x.mul(17.73).add(id.y.mul(41.3));
  const xy = p.fract().sub(0.5);
  const x = xy.x.add(jitter.sin().mul(0.15));
  const y = xy.y.add(jitter.mul(1.43).cos().mul(0.15));
  const bump = smoothstep(0.01, 0.11, x.pow2().add(y.pow2())).oneMinus();
  return bump.sub(0.18).mul(smoothstep(0.24, 0.85, p.fwidth().length()).oneMinus());
}

/** Light-responsive oral cavity bounce: scales warm interreflection by received studio light. */
export class RealisticOralLightingModel extends StudioLightingModel {
  private readonly oral: RealisticOralMaterial;
  private readonly bounceFactor: Node<'float'>;

  constructor(oral: RealisticOralMaterial, bounceFactor: Node<'float'>) {
    super(oral.clearcoat > 0);
    this.oral = oral;
    this.bounceFactor = bounceFactor;
  }

  override indirect(builder: NodeBuilder): void {
    super.indirect(builder);
    const { reflectedLight } = builder.context as {
      reflectedLight: { directDiffuse: Node<'vec3'>; indirectDiffuse: Node<'vec3'> };
    };
    // Scale oral bounce strictly by received light so it vanishes in an unlit scene
    // and adapts naturally to warm studio light color temperature and exposure.
    const received = reflectedLight.directDiffuse.add(reflectedLight.indirectDiffuse);
    const bounce = received.mul(this.oral.uOralBounceColor.rgb)
      .mul(this.bounceFactor).mul(this.oral.uOralBounceStrength.max(0));
    reflectedLight.indirectDiffuse.addAssign(bounce);
  }
}

/** Shared, opaque oral shading. Moisture uses a narrow dielectric coat so
 * the incisal lift needs neither a second draw nor a transmission pass. */
export class RealisticOralMaterial extends StudioPhysicalNodeMaterial {
  readonly part: RealisticOralPart;
  readonly upperArch: boolean;
  readonly uJawOpen = uniform(0).setName('uJawOpen');
  readonly uOralBounceColor = uniform(new Color('#f2a08f')).setName('uOralBounceColor');
  readonly uOralBounceStrength = uniform(0.22).setName('uOralBounceStrength');
  private bounceFactor!: Node<'float'>;

  constructor(options: RealisticOralMaterialOptions = { part: 'teethGums' }) {
    super();
    this.part = options.part;
    this.upperArch = options.upperArch ?? false;
    this.name = 'RealisticOral_' + this.part;
    this.map = options.map ?? null;
    this.color.set(options.color ?? 0xffffff);
    this.metalness = 0;
    this.roughness = this.part === 'tongue' ? 0.26 : this.part === 'gum' ? 0.30 : 0.16;
    this.clearcoat = this.part === 'tongue' ? 0.36 : 0.24;
    this.clearcoatRoughness = this.part === 'tongue' ? 0.115 : 0.14;
    this.setJawOpen(options.jawOpen ?? 0);
    if (options.oralBounceColor !== undefined) this.uOralBounceColor.value.set(options.oralBounceColor);
    this.uOralBounceStrength.value = Math.max(0, options.oralBounceStrength ?? this.uOralBounceStrength.value);
    this.setupOralNodes();
  }

  /** Accepts effective lip aperture. A jaw-only value remains valid. */
  setJawOpen(value: number): void {
    this.uJawOpen.value = clamp01(value);
  }

  override copy(source: Material): this {
    if (source === this) return this;
    if (!(source instanceof RealisticOralMaterial)) return super.copy(source);
    // StudioPhysicalNodeMaterial shares the maps and any custom environment.
    // Restore the destination's live controls before rebuilding the oral graph.
    const { uJawOpen, uOralBounceColor, uOralBounceStrength } = this;
    super.copy(source);
    Object.assign(this, { part: source.part, upperArch: source.upperArch, uJawOpen, uOralBounceColor, uOralBounceStrength });
    this.setJawOpen(source.uJawOpen.value);
    uOralBounceColor.value.copy(source.uOralBounceColor.value);
    uOralBounceStrength.value = source.uOralBounceStrength.value;
    this.setupOralNodes();
    this.needsUpdate = true;
    return this;
  }

  private setupOralNodes(): void {
    const aperture = smoothstep(0, 0.82, this.uJawOpen.clamp());
    let visibility = mix(float(0.09), float(0.96), aperture);
    let bounce = aperture;
    const sample = this.map ? texture(this.map, uv()).rgb : null;
    const tint = uniform(this.color).rgb;
    let tissue: Node<'vec3'>;
    if (this.part === 'tongue' || this.part === 'gum') {
      const isTongue = this.part === 'tongue';
      tissue = sample ?? (isTongue ? tongue : gum);
      this.roughnessNode = isTongue ? papillae().mul(0.043).add(this.roughness) : float(this.roughness);
      this.iorNode = float(1.37);
    } else {
      // portrait_face.mouth_maps spans ten crowns with 1% gutters.
      const u = uv().x.sub(0.01).div(0.098).clamp(0, 9.999);
      const edge = u.fract().mul(2).sub(1).abs();
      const enamelOnly = this.part === 'enamel';
      const tooth = enamelOnly ? float(1) : sample ? enamelMask(sample)
        : smoothstep(0.255, 0.31, uv().y.sub(edge.pow(3).mul(0.092)));
      if (this.upperArch) {
        // Let light reach the upper incisors early in a syllable. Fade
        // the lift out at closure and keep the gum and tongue in shadow.
        const opening = smoothstep(0.12, 0.34, this.uJawOpen).mul(tooth);
        visibility = mix(visibility, float(1), opening.mul(0.26));
        bounce = aperture.add(opening.mul(0.16));
      }
      const pigment = sample ?? (enamelOnly ? enamel : mix(gum, enamel, tooth));
      const tone = u.floor().mul(4.1).sin().mul(0.026).mul(tooth);
      const incisal = smoothstep(0.63, 0.87, uv().y).mul(smoothstep(0.9, 1, uv().y).oneMinus()).mul(tooth);
      // Softened warm-neutral translucent incisal lift so enamel looks natural under warm studio light.
      tissue = pigment.mul(vec3(1).add(vec3(0.55, 0.15, -1).mul(tone)))
        .add(vec3(0.014, 0.017, 0.021).mul(incisal));
      // Resolve constant enamel factors here so WGSL never has to infer
      // the type of an all-literal mix() inside the physical BRDF.
      this.roughnessNode = enamelOnly ? float(0.16) : mix(float(0.30), float(0.16), tooth);
      this.iorNode = enamelOnly ? float(1.54) : mix(float(1.37), float(1.54), tooth);
    }
    // AO affects indirect lighting. Attenuate direct light and the wet
    // highlights as well to avoid white teeth glowing through a lip seam.
    const pigment = tissue.mul(tint);
    this.aoNode = visibility;
    this.colorNode = pigment.mul(visibility);
    this.specularIntensityNode = visibility;
    this.clearcoatNode = visibility.mul(this.clearcoat);
    this.bounceFactor = bounce;
  }

  override setupLightingModel(): RealisticOralLightingModel {
    return new RealisticOralLightingModel(this, this.bounceFactor);
  }
}

export function createRealisticOralMaterial(options: RealisticOralMaterialOptions): RealisticOralMaterial {
  return new RealisticOralMaterial(options);
}
