export const CAGE_RECORD_BYTES = 20;

export interface CageData {
  readonly count: number;
  readonly triangleIndices: Uint32Array;
  readonly barycentric: Float32Array;
  readonly normalOffsets: Float32Array;
}

/** Headerless P0-C <Iffff records in decoded, split garment POSITION order. */
export function readCageBin(input: ArrayBuffer | ArrayBufferView): CageData {
  const view = ArrayBuffer.isView(input)
    ? new DataView(input.buffer, input.byteOffset, input.byteLength) : new DataView(input);
  const count = view.byteLength / CAGE_RECORD_BYTES;
  if (!count || !Number.isInteger(count)) throw new RangeError('Expected complete 20-byte cage records');
  const triangleIndices = new Uint32Array(count);
  const barycentric = new Float32Array(count * 3);
  const normalOffsets = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const p = i * CAGE_RECORD_BYTES;
    triangleIndices[i] = view.getUint32(p, true);
    let sum = 0;
    for (let j = 0; j < 3; j++) {
      const w = view.getFloat32(p + 4 + j * 4, true);
      if (!(w >= 0 && w <= 1)) throw new RangeError('Invalid barycentric coordinate');
      barycentric[i * 3 + j] = w;
      sum += w;
    }
    normalOffsets[i] = view.getFloat32(p + 16, true);
    if (Math.abs(sum - 1) > 5e-7 || !Number.isFinite(normalOffsets[i])) {
      throw new RangeError('Invalid cage weights or signed offset');
    }
  }
  return { count, triangleIndices, barycentric, normalOffsets };
}

export type TriangleIndices = Uint32Array | Uint16Array | Uint8Array | readonly number[];

/** Bind-space projection onto the original, unpruned triangle list. No per-vertex allocations. */
export function reprojectCagePositions(
  cage: CageData, body: Float32Array, triangles: TriangleIndices,
  out: Float32Array = new Float32Array(cage.count * 3),
): Float32Array {
  const { count, triangleIndices, barycentric, normalOffsets } = cage;
  if (body.length % 3 || triangles.length % 3 || out.length !== count * 3 ||
    triangleIndices.length !== count || barycentric.length !== count * 3 || normalOffsets.length !== count) {
    throw new RangeError('Cage and mesh dimensions differ');
  }
  if (body.buffer === out.buffer && body.byteOffset < out.byteOffset + out.byteLength &&
    out.byteOffset < body.byteOffset + body.byteLength) throw new Error('Output overlaps source body');
  const vertices = body.length / 3;
  for (let i = 0; i < count; i++) {
    const t = triangleIndices[i]! * 3;
    if (t >= triangles.length) throw new RangeError('Cage triangle exceeds body topology');
    const ia = triangles[t]!, ib = triangles[t + 1]!, ic = triangles[t + 2]!;
    if (ia >= vertices || ib >= vertices || ic >= vertices || ia < 0 || ib < 0 || ic < 0 ||
      !Number.isInteger(ia) || !Number.isInteger(ib) || !Number.isInteger(ic)) {
      throw new RangeError('Triangle vertex exceeds body topology');
    }
    const a = ia * 3, b = ib * 3, c = ic * 3;
    const ax = body[a]!, ay = body[a + 1]!, az = body[a + 2]!;
    const bx = body[b]!, by = body[b + 1]!, bz = body[b + 2]!;
    const cx = body[c]!, cy = body[c + 1]!, cz = body[c + 2]!;
    const ux = bx - ax, uy = by - ay, uz = bz - az;
    const vx = cx - ax, vy = cy - ay, vz = cz - az;
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const scale = normalOffsets[i]! / Math.sqrt(Math.max(1e-26, nx * nx + ny * ny + nz * nz));
    const p = i * 3;
    const wa = barycentric[p]!, wb = barycentric[p + 1]!, wc = barycentric[p + 2]!;
    out[p] = wa * ax + wb * bx + wc * cx + nx * scale;
    out[p + 1] = wa * ay + wb * by + wc * cy + ny * scale;
    out[p + 2] = wa * az + wb * bz + wc * cz + nz * scale;
  }
  return out;
}

/** Cache residuals for anchors clamped to edges, which cannot encode a tangential offset in 20 bytes. */
export class CageProjector {
  private readonly cage: CageData;
  private readonly triangles: TriangleIndices;
  private readonly residual: Float32Array;
  private readonly bodyLength: number;

  constructor(
    cage: CageData, bindBody: Float32Array,
    triangles: TriangleIndices, bindGarment: Float32Array,
  ) {
    this.cage = cage;
    this.triangles = triangles;
    this.bodyLength = bindBody.length;
    this.residual = reprojectCagePositions(cage, bindBody, triangles);
    if (this.residual.length !== bindGarment.length) throw new RangeError('Cage and garment vertex counts differ');
    for (let i = 0; i < bindGarment.length; i++) this.residual[i] = bindGarment[i]! - this.residual[i]!;
  }

  get vertexCount(): number { return this.cage.count; }

  project(body: Float32Array, out?: Float32Array): Float32Array {
    if (body.length !== this.bodyLength) throw new RangeError('Body topology changed');
    const positions = reprojectCagePositions(this.cage, body, this.triangles, out);
    for (let i = 0; i < positions.length; i++) positions[i] = positions[i]! + this.residual[i]!;
    return positions;
  }
}
