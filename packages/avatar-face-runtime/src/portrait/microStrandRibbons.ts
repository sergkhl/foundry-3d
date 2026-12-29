import {
  Color, DoubleSide, Float32BufferAttribute, InstancedBufferAttribute, InstancedBufferGeometry, InstancedInterleavedBuffer,
  InterleavedBufferAttribute, Matrix4, Mesh, Quaternion, SkinnedMesh, Sphere, StorageBufferAttribute, Vector3,
  type LightingModelDirectInput, type MeshStandardNodeMaterial, type Node, type NodeBuilder, type UniformNode,
} from 'three/webgpu';
import {
  OnBeforeObjectUpdate, attribute, cameraProjectionMatrix, cameraWorldMatrix, cross, diffuseContribution, dot, float,
  instanceIndex, modelViewMatrix, modelWorldMatrixInverse, normalLocal, normalView, positionLocal,
  positionPrevious, positionViewDirection, smoothstep, storage, uint, uniform, varyingProperty, vec3, vec4,
  vertexIndex, viewportSize,
} from 'three/tsl';
import { unzipSync } from 'three/addons/libs/fflate.module.js';
import { StudioLightingModel, StudioStandardNodeMaterial } from '../avatarMaterialNodes.ts';

export type MicroStrandTier = 'standard' | 'ultra';
const limits = { standard: 256, ultra: 1024 };

/** Live GPU color palette for portrait micro-strand ribbons (lashes, brows, hairline, flyaways). */
export interface MicroStrandColorPalette {
  upperLashHex: string;
  lowerLashHex: string;
  browHex: string;
  hairlineHex: string;
  flyawayHex: string;
  /** Linear RGB forward-scattering transmission multiplier (TT lobe). */
  transmittedTint?: readonly [number, number, number];
}

/** Live GPU uniforms backing a `MicroStrandRibbons` material. */
export interface MicroStrandColorUniforms {
  readonly uUpperLashColor: UniformNode<'color', Color>;
  readonly uLowerLashColor: UniformNode<'color', Color>;
  readonly uBrowColor: UniformNode<'color', Color>;
  readonly uHairlineColor: UniformNode<'color', Color>;
  readonly uFlyawayColor: UniformNode<'color', Color>;
  readonly uTransmittedTint: UniformNode<'vec3', Vector3>;
}

/** Default blonde/neutral studio micro-strand palette preserving shipping bust parity. */
export const DEFAULT_MICRO_STRAND_COLORS: Readonly<Required<MicroStrandColorPalette>> = Object.freeze({
  upperLashHex: '#140E0C',
  lowerLashHex: '#221915',
  browHex: '#68594B',
  hairlineHex: '#bc9466',
  flyawayHex: '#d7b788',
  transmittedTint: Object.freeze([1.25, 0.83, 0.53] as const),
});

const HEX_COLOR_RE = /^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$/;

function parseHexColor(value: unknown): string | undefined {
  if (typeof value !== 'string') return undefined;
  const trimmed = value.trim();
  return HEX_COLOR_RE.test(trimmed) ? trimmed : undefined;
}

function isValidTintTuple(value: unknown): value is readonly [number, number, number] {
  return Array.isArray(value) && value.length === 3
    && value.every(v => typeof v === 'number' && Number.isFinite(v) && v >= 0);
}

/** Decoded curves_groom.EncodedStrands. Arrays are borrowed and immutable
 * for the lifetime of the ribbons. The ordering defines the tier prefixes. */
export interface MicroStrandData {
  /** Three final split Head vertex indices per strand, in winding order. */
  readonly corners: Uint16Array;
  /** Normalized B and C weights. A is 1 - B - C. */
  readonly weights: Float32Array;
  /** 0 upper lash, 1 lower lash, 2 brow, 3 hairline, 4 flyaway. */
  readonly kinds: Uint8Array;
  readonly pointCounts: Uint8Array;
  /** Point indices, in units of vec4. */
  readonly firstPoints: Uint32Array;
  /** Local frame x, y, z and physical radius, all in meters. */
  readonly points: Float32Array;
}

type Bytes = ArrayBuffer | Uint8Array;

function bytes(input: Bytes): Uint8Array {
  return input instanceof Uint8Array ? input : new Uint8Array(input);
}

function view(input: Bytes): DataView {
  const data = bytes(input);
  return new DataView(data.buffer, data.byteOffset, data.byteLength);
}

function allocate(strands: number, points: number): MicroStrandData {
  return {
    corners: new Uint16Array(strands * 3), weights: new Float32Array(strands * 2),
    kinds: new Uint8Array(strands), pointCounts: new Uint8Array(strands),
    firstPoints: new Uint32Array(strands), points: new Float32Array(points * 4),
  };
}

function validate(data: MicroStrandData): void {
  const { corners, weights, kinds, pointCounts, firstPoints, points } = data;
  const n = kinds.length;
  if (!n || corners.length !== 3 * n || weights.length !== 2 * n ||
      pointCounts.length !== n || firstPoints.length !== n) {
    throw new Error('Invalid micro-strand attachment arrays');
  }
  let cursor = 0;
  for (let s = 0; s < n; ++s) {
    const b = weights[2 * s]!, c = weights[2 * s + 1]!;
    if (!(b >= 0 && c >= 0 && b + c <= 1 + 1e-7) || kinds[s]! > 4) {
      throw new Error('Invalid micro-strand weights or portrait kind at ' + s);
    }
    if (pointCounts[s]! < 2 || firstPoints[s] !== cursor) throw new Error('Invalid point range at strand ' + s);
    cursor += pointCounts[s]!;
  }
  if (points.length !== cursor * 4) throw new Error('Micro-strand point count mismatch');
  for (let i = 0; i < points.length; ++i) {
    if (!Number.isFinite(points[i]) || (i % 4 === 3 && points[i]! < 0)) throw new Error('Invalid micro-strand point');
  }
}

/** Exact little-endian 16-byte attachment and 8-byte point records. */
export function parseMicroStrandBuffers(attachments: Bytes, points: Bytes): MicroStrandData {
  const a = view(attachments), p = view(points);
  if (a.byteLength % 16 || p.byteLength % 8) throw new Error('Expected 16-byte attachments and 8-byte points');
  const data = allocate(a.byteLength / 16, p.byteLength / 8);
  for (let s = 0, i = 0; i < a.byteLength; ++s, i += 16) {
    for (let k = 0; k < 3; ++k) data.corners[s * 3 + k] = a.getUint16(i + 2 * k, true);
    data.kinds[s] = a.getUint8(i + 6);
    data.pointCounts[s] = a.getUint8(i + 7);
    data.weights[2 * s] = a.getUint16(i + 8, true) / 65535;
    data.weights[2 * s + 1] = a.getUint16(i + 10, true) / 65535;
    data.firstPoints[s] = a.getUint32(i + 12, true);
  }
  for (let j = 0, i = 0; i < p.byteLength; j += 4, i += 8) {
    for (let k = 0; k < 3; ++k) data.points[j + k] = p.getInt16(i + 2 * k, true) / 65536;
    data.points[j + 3] = p.getUint16(i + 6, true) * 1e-6;
  }
  validate(data);
  return data;
}

// The baker saves np.frombuffer(..., np.uint8) in a 1D NPY array. Only
// accept that representation. Never evaluate Python or deserialize objects.
function npyBytes(file: Uint8Array | undefined): Uint8Array {
  if (!file || file.length < 12 || file[0] !== 0x93 || String.fromCharCode(...file.subarray(1, 6)) !== 'NUMPY') {
    throw new Error('Missing or invalid micro-strand NPY array');
  }
  const major = file[6]!;
  if (major < 1 || major > 3) throw new Error('Unsupported NPY version');
  const start = major === 1 ? 10 : 12;
  const length = major === 1 ? view(file).getUint16(8, true) : view(file).getUint32(8, true);
  const header = new TextDecoder().decode(file.subarray(start, start + length));
  const size = /['"]shape['"]\s*:\s*\(\s*(\d+)\s*,\s*\)/.exec(header);
  if (!/['"]descr['"]\s*:\s*['"]\|u1['"]/.test(header) || !size || start + length + Number(size[1]) !== file.length) {
    throw new Error('Expected a one-dimensional uint8 NPY array of the declared length');
  }
  return file.subarray(start + length);
}

/** Load the stored or DEFLATE-compressed micro_strands.npz sidecar. */
export function parseMicroStrandNpz(input: Bytes): MicroStrandData {
  const files = unzipSync(bytes(input), {
    filter: file => file.name === 'attachments.npy' || file.name === 'points.npy',
  });
  return parseMicroStrandBuffers(npyBytes(files['attachments.npy']), npyBytes(files['points.npy']));
}

/** Deterministic, nine-point test curves on the triangle (0, 1, 2). */
export function createTestMicroStrandData(count = limits.ultra, seed = 5017): MicroStrandData {
  if (!Number.isSafeInteger(count) || count < 1) throw new RangeError('Expected a positive strand count');
  const data = allocate(count, count * 9);
  const random = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
  const kinds = [0, 2, 1, 3, 2, 0, 3, 2, 4, 0, 2, 3, 1, 2, 0, 3];
  for (let s = 0; s < count; ++s) {
    const b = random(), kind = kinds[s % kinds.length]!;
    data.corners.set([0, 1, 2], s * 3);
    data.weights[2 * s] = b;
    data.weights[2 * s + 1] = random() * (1 - b);
    data.kinds[s] = kind;
    data.pointCounts[s] = 9;
    data.firstPoints[s] = 9 * s;
    const curl = (kind === 1 ? -1 : 1) * (0.003 + 0.003 * random());
    const lean = 0.006 * (random() - 0.5);
    for (let j = 0; j < 9; ++j) {
      const t = j / 8, i = (s * 9 + j) * 4;
      data.points[i] = lean * t;
      data.points[i + 1] = curl * t * t;
      data.points[i + 2] = 0.00004 + 0.0045 * t;
      data.points[i + 3] = (kind === 0 ? 40 : 28) * 1e-6 * (1 - 0.94 * t ** 1.4);
    }
  }
  return data;
}

/** Combine influences by joint index. Keep the source skin's four-joint
 * limit and renormalize after truncation. */
function attachSkin(geometry: InstancedBufferGeometry, head: SkinnedMesh, data: MicroStrandData, capacity: number) {
  const indices = head.geometry.getAttribute('skinIndex'), weights = head.geometry.getAttribute('skinWeight');
  if (!head.skeleton || indices?.itemSize !== 4 || weights?.itemSize !== 4) {
    throw new Error('Expected a bound Head with four skin indices and weights per vertex');
  }
  // Three widens standalone uint16 attributes. Interleaving keeps one
  // 16-byte instance record (uint16x4, unorm16x4) resident on the GPU.
  const skin = new Uint16Array(capacity * 8);
  const influence = new Map<number, number>();
  for (let s = 0; s < capacity; ++s) {
    influence.clear();
    const b = data.weights[s * 2]!, c = data.weights[s * 2 + 1]!;
    for (let k = 0; k < 3; ++k) {
      const index = data.corners[3 * s + k]!, bary = k === 0 ? 1 - b - c : k === 1 ? b : c;
      for (let j = 0; j < 4; ++j) {
        const weight = bary * weights.getComponent(index, j);
        if (weight <= 0) continue;
        const bone = indices.getComponent(index, j);
        if (!head.skeleton.bones[bone]) throw new Error('Missing Head joint ' + bone);
        influence.set(bone, (influence.get(bone) ?? 0) + weight);
      }
    }
    const top = [...influence].sort((a, b) => b[1] - a[1]).slice(0, 4);
    const total = top.reduce((sum, [, w]) => sum + w, 0);
    if (!(total > 0)) throw new Error('Missing Head skin weights for strand ' + s);
    let remaining = 65535;
    for (let j = top.length - 1; j >= 0; --j) {
      const [joint, weight] = top[j]!;
      skin[8 * s + j] = joint;
      const quantized = j === 0 ? remaining : Math.round(weight / total * 65535);
      skin[8 * s + 4 + j] = quantized;
      remaining -= quantized;
    }
  }
  const record = new InstancedInterleavedBuffer(skin, 8);
  geometry.setAttribute('skinIndex', new InterleavedBufferAttribute(record, 4, 0));
  geometry.setAttribute('skinWeight', new InterleavedBufferAttribute(record, 4, 4, true));
}

function stripGeometry(data: MicroStrandData, capacity: number) {
  const geometry = new InstancedBufferGeometry();
  const counts = data.pointCounts.subarray(0, capacity);
  const rows = counts.reduce((a, b) => Math.max(a, b), 2);
  if (counts.some(n => n !== rows)) {
    // Variable-length grooms clamp unused rows to the last point, leaving
    // only degenerate tail triangles. The portrait needs no range attribute.
    const ranges = new Uint32Array(capacity * 2);
    for (let i = 0; i < capacity; ++i) {
      ranges[2 * i] = data.firstPoints[i]!;
      ranges[2 * i + 1] = counts[i]! - 1;
    }
    geometry.setAttribute('strandRange', new InstancedBufferAttribute(ranges, 2));
  }
  const indices = [];
  for (let i = 0; i < 2 * (rows - 1); i += 2) indices.push(i, i + 1, i + 2, i + 2, i + 1, i + 3);
  geometry.setIndex(indices);
  geometry.setDrawRange(0, indices.length);
  // Only one copy of this strip. Its local position and fiber axis are
  // replaced from storage before Three's standard skeletal transform.
  geometry.setAttribute('position', new Float32BufferAttribute(rows * 6, 3));
  geometry.setAttribute('normal', new Float32BufferAttribute(rows * 6, 3));
  return geometry;
}

function unit(v: Node<'vec3'>, fallback: Node<'vec3'>) {
  const d = dot(v, v);
  return d.greaterThan(1e-10).select(v.mul(d.max(1e-12).inverseSqrt()), fallback);
}

// Width coordinate, root-to-tip fraction, kind and integrated subpixel coverage.
const fiber = varyingProperty('vec4', 'vMicroFiber');
const fiberAxis = varyingProperty('vec3', 'vMicroAxis');
const fiberSide = varyingProperty('vec3', 'vMicroSide');

// Integrate the strip over a square pixel. The two projected pixel axes
// give a trapezoidal filter. A linear ramp alone loses energy at 45 degrees.
function ribbonFootprint(x: Node<'float'>) {
  const span = x.fwidth(), dx = x.dFdx().abs();
  const a = dx.max(span.sub(dx)).max(1e-5);
  const b = span.sub(a).max(a.mul(0.0001));
  const extent = a.add(b);
  const integral = (t: Node<'float'>) => {
    const u = t.add(extent.mul(0.5)).clamp(0, extent);
    const v = u.min(b);
    return u.sub(v.mul(0.5)).mul(v).sub(u.sub(a).max(0).pow2().mul(0.5));
  };
  const coverage = integral(x.add(1)).sub(integral(x.sub(1))).div(a.mul(b)).clamp();
  // Resolve the cylindrical lobe only when pixels actually sample distinct
  // sides of the fiber. At subpixel sizes the center normal stays stable.
  const resolved = smoothstep(0.16, 2.25, a.pow2().add(b.pow2())).oneMinus();
  return { coverage, across: x.clamp(-0.985, 0.985).mul(resolved) };
}

class MicroFiberLighting extends StudioLightingModel {
  // The two shifted axes and pigmentation are common to all four lights.
  private reflection!: Node<'vec3'>;
  private internal!: Node<'vec3'>;
  private readonly lash = fiber.z.lessThan(1.5);
  private readonly fair = fiber.z.greaterThan(2.5);
  private readonly glintScale = fiber.y.mul(0.4).add(0.6);
  private readonly secondaryScale = this.fair.select(0.46, this.lash.select(0.05, 0.24));
  private readonly transmittedColor: Node<'vec3'>;

  constructor(uTransmittedTint: Node<'vec3'>) {
    super();
    this.transmittedColor = diffuseContribution.mul(uTransmittedTint)
      .mul(fiber.z.greaterThan(3.5).select(0.85, this.fair.select(0.52, this.lash.select(0, 0.19))))
      .mul(fiber.y.mul(0.7).add(0.3));
  }

  override start(builder: NodeBuilder): void {
    const axis = unit(fiberAxis, vec3(0, 1, 0)).toConst('microAxis');
    this.reflection = unit(axis.add(normalView.mul(-0.11)), axis).toConst('microR');
    this.internal = unit(axis.add(normalView.mul(0.22)), axis).toConst('microTRT');
    super.start(builder);
  }

  override direct(input: LightingModelDirectInput): void {
    const l = input.lightDirection as Node<'vec3'>, v = positionViewDirection;
    const light = input.lightColor as Node<'vec3'>;
    const h = unit(l.add(v), normalView).toConst();
    const nl = dot(normalView, l);
    const front = nl.add(0.33).div(1.33).clamp();
    // Shifted Kajiya-Kay lobes for surface reflection and pigmented TRT.
    // Taking half the exponent operates directly on squared sin(theta).
    const lobe = (axis: Node<'vec3'>, exponent: number) => {
      const along = dot(axis, h);
      return along.pow2().oneMinus().clamp().pow(exponent * 0.5).mul(smoothstep(-1, 0, along));
    };
    const highlight = lobe(this.reflection, 92).toConst();
    const primary = vec3(1, 0.96, 0.9).mul(this.lash.select(highlight.pow2().mul(0.006), highlight.mul(0.16)));
    const secondary = diffuseContribution.mul(lobe(this.internal, 39)).mul(this.secondaryScale);
    const glint = primary.add(secondary).mul(front).mul(this.glintScale);
    const back = dot(l.negate(), v).clamp().pow2();
    const tt = this.transmittedColor.mul(back);
    const diffuse = diffuseContribution.mul(front).mul(1 / Math.PI);
    (input.reflectedLight.directDiffuse as Node<'vec3'>).addAssign(diffuse.add(tt).mul(light));
    (input.reflectedLight.directSpecular as Node<'vec3'>).addAssign(glint.mul(light));
  }

  override indirect(builder: NodeBuilder): void {
    super.indirect(builder);
    // The studio PMREM has bright softboxes, even on the shaded lid.
    const { reflectedLight } = builder.context as { reflectedLight: { indirectSpecular: Node<'vec3'> } };
    reflectedLight.indirectSpecular.mulAssign(this.lash.select(0.08, 1));
  }
}

class MicroRibbonMaterial extends StudioStandardNodeMaterial {
  readonly uUpperLashColor = uniform(new Color(DEFAULT_MICRO_STRAND_COLORS.upperLashHex)).setName('uUpperLashColor');
  readonly uLowerLashColor = uniform(new Color(DEFAULT_MICRO_STRAND_COLORS.lowerLashHex)).setName('uLowerLashColor');
  readonly uBrowColor = uniform(new Color(DEFAULT_MICRO_STRAND_COLORS.browHex)).setName('uBrowColor');
  readonly uHairlineColor = uniform(new Color(DEFAULT_MICRO_STRAND_COLORS.hairlineHex)).setName('uHairlineColor');
  readonly uFlyawayColor = uniform(new Color(DEFAULT_MICRO_STRAND_COLORS.flyawayHex)).setName('uFlyawayColor');
  readonly uTransmittedTint = uniform(
    new Vector3(...DEFAULT_MICRO_STRAND_COLORS.transmittedTint),
  ).setName('uTransmittedTint');
  private readonly controls;
  private readonly prepareMotion: (frame: number) => number;

  constructor(
    points: StorageBufferAttribute,
    missing: Node<'float'>,
    prepareMotion: (frame: number) => number,
    colors?: Partial<MicroStrandColorPalette>,
  ) {
    super({ side: DoubleSide, transparent: true, depthWrite: false, metalness: 0, roughness: 0.41 });
    this.name = 'MicroStrandFibers';
    this.metalnessNode = float(0);
    this.forceSinglePass = true;
    this.controls = storage(points, 'vec4').toReadOnly();
    this.prepareMotion = prepareMotion;
    const kind = fiber.z;
    const lashes = kind.lessThan(0.5).select(this.uUpperLashColor.rgb, this.uLowerLashColor.rgb);
    const wisps = kind.lessThan(3.5).select(this.uHairlineColor.rgb, this.uFlyawayColor.rgb);
    const dye = kind.lessThan(1.5).select(lashes, kind.lessThan(2.5).select(this.uBrowColor.rgb, wisps));
    const root = smoothstep(0, 0.52, fiber.y).mul(0.46).add(0.54);
    this.colorNode = dye.mul(root);
    this.roughnessNode = kind.lessThan(1.5).select(0.64, kind.lessThan(2.5).select(0.5, 0.4));

    const side = unit(fiberSide, vec3(1, 0, 0));
    const face = unit(cross(side, fiberAxis), positionViewDirection);
    const { across: x, coverage } = ribbonFootprint(fiber.x);
    this.normalNode = face.mul(x.pow2().oneMinus().max(0).sqrt()).add(side.mul(x)).normalize();
    // Sparse prefixes still need compensation for brows and fair wisps.
    // The lash width floor already accounts for most of the missing area.
    const density = kind.lessThan(1.5).select(missing.mul(0.45).add(1), missing.mul(2).add(1).mul(0.88));
    this.opacityNode = coverage.mul(fiber.w).mul(density).clamp();
    if (colors) this.applyColors(colors);
  }

  applyColors(palette: Partial<MicroStrandColorPalette>): void {
    const upperLashHex = parseHexColor(palette.upperLashHex);
    const lowerLashHex = parseHexColor(palette.lowerLashHex);
    const browHex = parseHexColor(palette.browHex);
    const hairlineHex = parseHexColor(palette.hairlineHex);
    const flyawayHex = parseHexColor(palette.flyawayHex);
    if (upperLashHex) this.uUpperLashColor.value.set(upperLashHex);
    if (lowerLashHex) this.uLowerLashColor.value.set(lowerLashHex);
    if (browHex) this.uBrowColor.value.set(browHex);
    if (hairlineHex) this.uHairlineColor.value.set(hairlineHex);
    if (flyawayHex) this.uFlyawayColor.value.set(flyawayHex);
    if (isValidTintTuple(palette.transmittedTint)) {
      this.uTransmittedTint.value.set(
        palette.transmittedTint[0],
        palette.transmittedTint[1],
        palette.transmittedTint[2],
      );
    }
  }

  override setupLightingModel(): StudioLightingModel {
    return new MicroFiberLighting(this.uTransmittedTint);
  }

  override setupPosition(builder: NodeBuilder): Node {
    const { geometry } = builder;
    if (!geometry) throw new Error('Micro-strand ribbons require strip geometry');
    const rows = geometry.getAttribute('position').count / 2;
    const range = geometry.hasAttribute('strandRange') ? attribute('strandRange', 'uvec2') : null;
    const first = range ? range.x : instanceIndex.mul(uint(rows));
    const last = range ? range.y : uint(rows - 1);
    const raw = vertexIndex.div(uint(2));
    const row = range ? raw.greaterThan(last).select(last, raw) : raw;
    const tip = float(row).div(float(last));
    const index = first.add(row).mul(uint(2));
    const point = this.controls.element(index).toConst('strandPoint');
    const tangent = this.controls.element(index.add(uint(1))).toConst('strandTangent');
    positionLocal.assign(point.xyz);
    // Three skins normalLocal as a direction with w=0. Here it carries the
    // centerline tangent, while the actual normal is cylindrical per pixel.
    normalLocal.assign(tangent.xyz);
    const velocity = builder.renderer.getMRT()?.has('velocity');
    if (velocity) {
      const moving = uniform(0);
      OnBeforeObjectUpdate(({ frameId }) => { moving.value = this.prepareMotion(frameId); });
      const shift = attribute('strandShift', 'vec4'), q = attribute('strandRotation', 'vec4');
      const root = this.controls.element(first.mul(uint(2))).xyz;
      const d = point.xyz.sub(root);
      const rotation = cross(q.xyz, cross(q.xyz, d).add(d.mul(q.w))).mul(2);
      positionPrevious.assign(point.xyz.add(shift.xyz.mul(shift.w).add(rotation).mul(moving)));
    }
    super.setupPosition(builder);

    const center = modelViewMatrix.mul(vec4(positionLocal, 1)).xyz.toConst('strandCenter');
    const axis = unit(modelViewMatrix.mul(vec4(normalLocal, 0)).xyz, vec3(0, 1, 0)).toConst('strandAxis');
    const eye = builder.camera && 'isOrthographicCamera' in builder.camera
      ? vec3(0, 0, 1) : unit(center.negate(), vec3(0, 0, 1)).toConst('strandEye');
    const side = unit(cross(axis, eye), vec3(1, 0, 0)).toConst('strandSide');
    const localSide = modelWorldMatrixInverse.mul(cameraWorldMatrix.mul(vec4(side, 0))).xyz;

    // Differentiate the perspective divide along the expansion direction.
    // This also covers orthographic cameras, offset viewports and model scale.
    const clip = cameraProjectionMatrix.mul(vec4(center, 1));
    const delta = cameraProjectionMatrix.mul(vec4(side, 0));
    const w = clip.w.abs().max(1e-5);
    const pixels = delta.xy.sub(clip.xy.mul(delta.w.div(w))).mul(viewportSize).length().div(w.mul(2)).max(1e-5);
    const taper = smoothstep(0.76, 1, tip).mul(0.32).oneMinus();
    const pixelsPerMeter = pixels.div(localSide.length().max(1e-6));
    const physical = point.w.mul(2).mul(taper).mul(pixelsPerMeter);
    // Widen the integration domain AND its covered fraction. Widening the
    // strip alone would dilute the same subpixel area over more samples.
    const lash = tangent.w.lessThan(1.5);
    const upper = tangent.w.lessThan(0.5);
    const rootWidth = upper.select(1.02, 0.8).mul(pixelsPerMeter.mul(0.00027).clamp(0.58, 1));
    const lashWidth = rootWidth.mul(smoothstep(upper.select(0.18, 0.34), 1, tip).oneMinus());
    const covered = lash.and(point.w.greaterThan(0)).select(physical.max(lashWidth), physical);
    const width = covered.max(lash.select(1.48, 1.25)).toConst('strandWidthPx');
    // Include the farthest pixel corner in the filtered edge on diagonals.
    const padded = width.add(Math.SQRT2);
    const sign = float(vertexIndex.mod(uint(2))).mul(2).sub(1);
    fiber.assign(vec4(sign.mul(padded.div(width)), tip, tangent.w, covered.div(width)));
    fiberAxis.assign(axis);
    fiberSide.assign(side);
    const offset = localSide.mul(sign).mul(padded).div(pixels.mul(2)).toConst('strandOffset');
    positionLocal.addAssign(offset);
    // Use the same edge for both samples. Otherwise a stationary ribbon
    // reports motion away from its centerline in the TRAA velocity target.
    if (velocity) positionPrevious.addAssign(offset);
    return positionLocal;
  }
}

export interface MicroStrandRibbonOptions {
  /** The final split Head skin primitive in meters. Plain meshes also work for previews. */
  source: Mesh;
  data: MicroStrandData;
  tier?: MicroStrandTier;
  /** Hard allocation limit. Also the initial count if tier is omitted. */
  maxStrands?: number;
  /** Optional initial color palette overrides (defaults to `DEFAULT_MICRO_STRAND_COLORS`). */
  colors?: Partial<MicroStrandColorPalette>;
}

/** One draw, parented directly to the source. Call updateFromSourceMesh()
 * after applying the face driver. Skeleton-only motion needs no CPU work.
 * The source mesh, skeleton, morph targets and input data stay caller-owned. */
export class MicroStrandRibbons {
  readonly mesh: Mesh<InstancedBufferGeometry, MeshStandardNodeMaterial>;
  /** Two adjacent vec4s per point: Head-local xyz/radius and unit tangent/kind. */
  readonly controlBuffer: StorageBufferAttribute;
  readonly capacity: number;
  /** Live GPU uniforms for upper/lower lash, brow, hairline, flyaway and transmitted tint. */
  readonly colorUniforms: MicroStrandColorUniforms;
  private readonly ribbonMaterial: MicroRibbonMaterial;
  private readonly currentColors: {
    upperLashHex: string;
    lowerLashHex: string;
    browHex: string;
    hairlineHex: string;
    flyawayHex: string;
    transmittedTint: [number, number, number];
  } = {
    upperLashHex: DEFAULT_MICRO_STRAND_COLORS.upperLashHex,
    lowerLashHex: DEFAULT_MICRO_STRAND_COLORS.lowerLashHex,
    browHex: DEFAULT_MICRO_STRAND_COLORS.browHex,
    hairlineHex: DEFAULT_MICRO_STRAND_COLORS.hairlineHex,
    flyawayHex: DEFAULT_MICRO_STRAND_COLORS.flyawayHex,
    transmittedTint: [
      DEFAULT_MICRO_STRAND_COLORS.transmittedTint[0],
      DEFAULT_MICRO_STRAND_COLORS.transmittedTint[1],
      DEFAULT_MICRO_STRAND_COLORS.transmittedTint[2],
    ],
  };
  private readonly source: Mesh;
  private readonly data: MicroStrandData;
  private readonly indices: number[] = [];
  private readonly positions: Vector3[] = [];
  private readonly corners: Uint16Array;
  private readonly prefixVertices: Uint32Array;
  private readonly pose: number[] = [];
  private readonly origin = new Vector3();
  private readonly x = new Vector3();
  private readonly y = new Vector3();
  private readonly z = new Vector3();
  private readonly tangent = new Vector3();
  private readonly basis = new Matrix4();
  private readonly orientation = new Quaternion();
  private readonly delta = new Quaternion();
  private readonly missing = uniform(0);
  private previous?: Float32Array;
  private pending?: {
    pose: Float32Array;
    shift: InstancedBufferAttribute;
    rotation: InstancedBufferAttribute;
  };
  private previousCount = 0;
  private motionFrame = -1;
  private motionVersion = -1;
  private moving = 0;
  private disposed = false;

  constructor({ source, data, tier, maxStrands, colors }: MicroStrandRibbonOptions) {
    validate(data);
    if (maxStrands !== undefined && (!Number.isSafeInteger(maxStrands) || maxStrands < 1)) {
      throw new RangeError('Expected a positive maxStrands');
    }
    this.source = source;
    this.data = data;
    const capacity = this.capacity = Math.min(data.kinds.length, maxStrands ?? limits.ultra);
    this.corners = new Uint16Array(3 * capacity);
    this.prefixVertices = new Uint32Array(capacity);
    const compact = new Map<number, number>();
    const position = source.geometry.getAttribute('position');
    for (let i = 0; i < this.corners.length; ++i) {
      const index = data.corners[i]!;
      if (!position || index >= position.count) throw new RangeError('Invalid Head micro-strand vertex ' + index);
      if (!compact.has(index)) {
        compact.set(index, this.indices.length);
        this.indices.push(index);
        this.positions.push(new Vector3());
      }
      this.corners[i] = compact.get(index)!;
      if (i % 3 === 2) this.prefixVertices[Math.floor(i / 3)] = compact.size;
    }
    const geometry = stripGeometry(data, capacity);
    geometry.instanceCount = Math.min(capacity, tier ? limits[tier] : maxStrands ?? limits.standard);
    const pointCapacity = data.firstPoints[capacity - 1]! + data.pointCounts[capacity - 1]!;
    this.controlBuffer = new StorageBufferAttribute(pointCapacity * 2, 4);
    this.controlBuffer.name = 'MicroStrandControls';
    // Only fetched by velocity MRT pipelines. A rigid attachment needs one
    // displacement and rotation per strand, not another buffer of 9 points.
    geometry.setAttribute('strandShift', new InstancedBufferAttribute(new Int16Array(4 * capacity), 4, true));
    geometry.setAttribute('strandRotation', new InstancedBufferAttribute(new Int16Array(4 * capacity), 4, true));
    this.missing.value = 1 - geometry.instanceCount / capacity;
    const material = new MicroRibbonMaterial(this.controlBuffer, this.missing, frame => this.prepareMotion(frame));
    this.ribbonMaterial = material;
    this.colorUniforms = {
      uUpperLashColor: material.uUpperLashColor,
      uLowerLashColor: material.uLowerLashColor,
      uBrowColor: material.uBrowColor,
      uHairlineColor: material.uHairlineColor,
      uFlyawayColor: material.uFlyawayColor,
      uTransmittedTint: material.uTransmittedTint,
    };
    if (colors) this.setColors(colors);
    if (source instanceof SkinnedMesh) {
      attachSkin(geometry, source, data, capacity);
      const mesh = new SkinnedMesh(geometry, material);
      mesh.bindMode = source.bindMode;
      mesh.bind(source.skeleton, source.bindMatrix);
      // The template positions are placeholders. Avoid Three trying to
      // compute bounds with a per-instance attribute indexed by vertex.
      mesh.boundingSphere = new Sphere();
      this.mesh = mesh;
    } else {
      this.mesh = new Mesh(geometry, material);
    }
    this.mesh.name = 'MicroStrandRibbons';
    // Camera-facing subpixel fibers are beauty-only, including in the MRT.
    this.mesh.castShadow = this.mesh.receiveShadow = false;
    this.mesh.layers.mask = source.layers.mask;
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 4;
    this.mesh.raycast = () => {};
    this.updateFromSourceMesh(true);
    source.add(this.mesh);
  }

  get activeStrands(): number { return this.mesh.geometry.instanceCount; }

  /** Snapshot of the currently active micro-strand color palette. */
  get colors(): Readonly<Required<MicroStrandColorPalette>> {
    return {
      upperLashHex: this.currentColors.upperLashHex,
      lowerLashHex: this.currentColors.lowerLashHex,
      browHex: this.currentColors.browHex,
      hairlineHex: this.currentColors.hairlineHex,
      flyawayHex: this.currentColors.flyawayHex,
      transmittedTint: [
        this.currentColors.transmittedTint[0],
        this.currentColors.transmittedTint[1],
        this.currentColors.transmittedTint[2],
      ] as const,
    };
  }

  /** Update micro-strand fiber colors live on the GPU with zero shader recompile or texture cloning. */
  setColors(palette: Partial<MicroStrandColorPalette>): void {
    if (this.disposed) return;
    const upperLashHex = parseHexColor(palette.upperLashHex);
    const lowerLashHex = parseHexColor(palette.lowerLashHex);
    const browHex = parseHexColor(palette.browHex);
    const hairlineHex = parseHexColor(palette.hairlineHex);
    const flyawayHex = parseHexColor(palette.flyawayHex);
    if (upperLashHex) this.currentColors.upperLashHex = upperLashHex;
    if (lowerLashHex) this.currentColors.lowerLashHex = lowerLashHex;
    if (browHex) this.currentColors.browHex = browHex;
    if (hairlineHex) this.currentColors.hairlineHex = hairlineHex;
    if (flyawayHex) this.currentColors.flyawayHex = flyawayHex;
    if (isValidTintTuple(palette.transmittedTint)) {
      this.currentColors.transmittedTint = [
        palette.transmittedTint[0],
        palette.transmittedTint[1],
        palette.transmittedTint[2],
      ];
    }
    this.ribbonMaterial.applyColors(palette);
  }

  /** Reset all micro-strand fiber uniforms back to `DEFAULT_MICRO_STRAND_COLORS`. */
  resetColors(): void {
    this.setColors(DEFAULT_MICRO_STRAND_COLORS);
  }

  setTier(tier: MicroStrandTier): void {
    if (this.disposed) return;
    const previous = this.activeStrands;
    this.mesh.geometry.instanceCount = Math.min(limits[tier], this.capacity);
    this.missing.value = 1 - this.activeStrands / this.capacity;
    this.previousCount = Math.min(this.previousCount, this.activeStrands);
    if (tier === 'standard') this.pending = undefined;
    if (this.activeStrands > previous) this.updateFromSourceMesh(true);
  }

  /** Return true only if the CPU rewrote the active storage prefix. Force
   * after externally editing the source's bind-space vertex attributes. */
  updateFromSourceMesh(force = false): boolean {
    if (this.disposed) return false;
    const weights = this.source.morphTargetInfluences;
    const count = weights?.length ?? 0;
    let changed = force || this.pose.length !== count;
    for (let i = 0; i < count; ++i) {
      const value = weights![i]!;
      if (this.pose[i] !== value) {
        changed = true;
        this.pose[i] = value;
      }
    }
    if (!changed) return false;
    this.pose.length = count;
    const active = this.activeStrands;
    const vertexCount = this.prefixVertices[active - 1]!;
    for (let i = 0; i < vertexCount; ++i) {
      // Mesh.getVertexAttribute implements both relative and absolute morphs.
      // Call it on Mesh.prototype directly so r188's Mesh.getVertexPosition ->
      // this.getVertexAttribute dispatch cannot invoke SkinnedMesh's second skeletal transform.
      Mesh.prototype.getVertexAttribute.call(this.source, 'position', this.indices[i]!, this.positions[i]!);
    }
    for (let s = 0; s < active; ++s) this.writeStrand(s);
    const end = this.data.firstPoints[active - 1]! + this.data.pointCounts[active - 1]!;
    this.controlBuffer.clearUpdateRanges();
    this.controlBuffer.addUpdateRange(0, end * 8);
    this.controlBuffer.needsUpdate = true;
    return true;
  }

  private attachmentFrame(s: number): void {
    const { data, corners, positions, origin, x, y, z } = this;
    const a = positions[corners[s * 3]!]!;
    x.subVectors(positions[corners[s * 3 + 1]!]!, a);
    y.subVectors(positions[corners[s * 3 + 2]!]!, a);
    origin.copy(a).addScaledVector(x, data.weights[2 * s]!).addScaledVector(y, data.weights[2 * s + 1]!);
    // A lid triangle can briefly collapse. Keep its frame finite then.
    if (x.lengthSq() < 1e-20) x.set(1, 0, 0);
    x.normalize();
    z.crossVectors(x, y);
    if (z.lengthSq() < 1e-20) {
      if (Math.abs(x.y) < 0.9) y.set(0, 1, 0);
      else y.set(0, 0, 1);
      z.crossVectors(x, y);
    }
    z.normalize();
    y.crossVectors(z, x);
  }

  // Stage motion while the attachment basis is hot. Only the first velocity
  // draw needs to rebuild that basis, e.g. after switching out of Standard.
  private stageMotion(s: number): void {
    const { pose, shift, rotation } = this.pending!;
    const { basis, orientation: q, delta, controlBuffer } = this;
    q.setFromRotationMatrix(basis.makeBasis(this.x, this.y, this.z));
    const i = 7 * s, root = 8 * this.data.firstPoints[s]!;
    const x = pose[i] = controlBuffer.array[root]!;
    const y = pose[i + 1] = controlBuffer.array[root + 1]!;
    const z = pose[i + 2] = controlBuffer.array[root + 2]!;
    q.toArray(pose, i + 3);
    if (s < this.previousCount) {
      // Each SNORM16 vec4 encodes either direction * scale or a unit quaternion.
      const previous = this.previous!;
      const dx = previous[i]! - x, dy = previous[i + 1]! - y, dz = previous[i + 2]! - z;
      const scale = Math.max(1, Math.ceil(Math.max(Math.abs(dx), Math.abs(dy), Math.abs(dz)) * 32767)) / 32767;
      shift.setXYZW(s, dx / scale, dy / scale, dz / scale, scale);
      delta.fromArray(previous, i + 3).multiply(q.conjugate()).normalize();
      rotation.setXYZW(s, delta.x, delta.y, delta.z, delta.w);
    } else {
      shift.setXYZW(s, 0, 0, 0, 0);
      rotation.setXYZW(s, 0, 0, 0, 1);
    }
  }

  // Only commit a rendered pose, once per frame. Intermediate driver updates
  // must neither advance history nor overwrite the live velocity attributes.
  private prepareMotion(frame: number): number {
    if (this.motionFrame === frame) return this.moving;
    this.motionFrame = frame;
    if (this.motionVersion === this.controlBuffer.version) {
      this.moving = 0;
      return 0;
    }
    const previous = this.previous ??= new Float32Array(this.capacity * 7);
    const shift = this.mesh.geometry.getAttribute('strandShift');
    const rotation = this.mesh.geometry.getAttribute('strandRotation');
    if (!this.pending) {
      this.pending = {
        pose: new Float32Array(previous.length),
        shift: new InstancedBufferAttribute(new Int16Array(this.capacity * 4), 4, true),
        rotation: new InstancedBufferAttribute(new Int16Array(this.capacity * 4), 4, true),
      };
      for (let s = 0; s < this.activeStrands; ++s) {
        this.attachmentFrame(s);
        this.stageMotion(s);
      }
    }
    previous.set(this.pending.pose);
    shift.array.set(this.pending.shift.array);
    rotation.array.set(this.pending.rotation.array);
    shift.needsUpdate = rotation.needsUpdate = true;
    this.moving = Number(this.previousCount > 0);
    this.previousCount = this.activeStrands;
    this.motionVersion = this.controlBuffer.version;
    return this.moving;
  }

  private writeStrand(s: number): void {
    this.attachmentFrame(s);
    const { data, origin, x, y, z, tangent } = this;
    const points = data.points, out = this.controlBuffer.array;
    const first = data.firstPoints[s]!, end = first + data.pointCounts[s]!;
    for (let p = first; p < end; ++p) {
      const i = p * 4, j = p * 8;
      const u = points[i]!, v = points[i + 1]!, w = points[i + 2]!;
      out[j] = origin.x + x.x * u + y.x * v + z.x * w;
      out[j + 1] = origin.y + x.y * u + y.y * v + z.y * w;
      out[j + 2] = origin.z + x.z * u + y.z * v + z.z * w;
      out[j + 3] = points[i + 3]!;
      out[j + 7] = data.kinds[s]!;
    }
    for (let p = first; p < end; ++p) {
      const lo = Math.max(first, p - 1) * 8, hi = Math.min(end - 1, p + 1) * 8;
      tangent.set(out[hi]! - out[lo]!, out[hi + 1]! - out[lo + 1]!, out[hi + 2]! - out[lo + 2]!);
      if (tangent.lengthSq() < 1e-20) tangent.copy(z);
      tangent.normalize().toArray(out, 8 * p + 4);
    }
    if (this.pending) this.stageMotion(s);
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.mesh.removeFromParent();
    this.mesh.geometry.dispose();
    this.mesh.material.dispose();
    this.controlBuffer.dispose();
  }
}
