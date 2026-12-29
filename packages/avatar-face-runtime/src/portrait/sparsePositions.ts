import type { BufferAttribute, BufferGeometry, InterleavedBufferAttribute } from 'three/webgpu';

type Attribute = BufferAttribute | InterleavedBufferAttribute;

export function snapshot(attribute: Attribute, size: 3 | 4): Float32Array {
  const data = new Float32Array(attribute.count * size);
  for (let i = 0, j = 0; i < attribute.count; i++, j += size) {
    data[j] = attribute.getX(i);
    data[j + 1] = attribute.getY(i);
    data[j + 2] = attribute.getZ(i);
    if (size === 4) data[j + 3] = attribute.getW(i);
  }
  return data;
}

function sparseTarget(target: Attribute, rest: Float32Array, relative: boolean) {
  const vertices: number[] = [], deltas: number[] = [];
  if (target.count * 3 !== rest.length) throw new RangeError('Mismatched morph vertex count.');
  for (let i = 0, j = 0; i < target.count; i++, j += 3) {
    const x = target.getX(i) - (relative ? 0 : rest[j]!);
    const y = target.getY(i) - (relative ? 0 : rest[j + 1]!);
    const z = target.getZ(i) - (relative ? 0 : rest[j + 2]!);
    if (x === 0 && y === 0 && z === 0) continue;
    vertices.push(i);
    deltas.push(x, y, z);
  }
  const Index = target.count <= 65536 ? Uint16Array : Uint32Array;
  return { vertices: new Index(vertices), deltas: new Float32Array(deltas) };
}

/** Shared bind-space deltas for pose-correct frames and rendered positions. */
export class SparsePositions {
  readonly rest: Float32Array;
  readonly morphs: ReturnType<typeof sparseTarget>[];

  constructor(geometry: BufferGeometry) {
    this.rest = snapshot(geometry.getAttribute('position'), 3);
    this.morphs = (geometry.morphAttributes.position ?? []).map(
      target => sparseTarget(target, this.rest, geometry.morphTargetsRelative),
    );
  }

  /** Match the vertex shader's Float32 accumulation order. The normal estimator's
   * double-precision positions may also lag a sub-epsilon expression change. */
  blend(weights: Float32Array, out: Float32Array): void {
    out.set(this.rest);
    for (let m = 0; m < this.morphs.length; m++) {
      const weight = weights[m]!;
      if (!weight) continue;
      const { vertices, deltas } = this.morphs[m]!;
      for (let j = 0, d = 0; j < vertices.length; ++j, d += 3) {
        const p = 3 * vertices[j]!;
        out[p]! += weight * deltas[d]!;
        out[p + 1]! += weight * deltas[d + 1]!;
        out[p + 2]! += weight * deltas[d + 2]!;
      }
    }
  }
}
