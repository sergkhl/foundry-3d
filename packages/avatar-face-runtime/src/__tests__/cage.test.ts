import { describe, expect, it } from 'vitest';
import { CAGE_RECORD_BYTES, CageProjector, readCageBin, reprojectCagePositions } from '../index.ts';

function records(entries: number[][]) {
  const buf = new Uint8Array(2 + CAGE_RECORD_BYTES * entries.length);
  const view = new DataView(buf.buffer, 1);
  entries.forEach(([id, ...values], i) => {
    view.setUint32(i * 20, id!, true);
    values.forEach((v, j) => view.setFloat32(i * 20 + 4 * (j + 1), v, true));
  });
  return buf.subarray(1, -1);
}

const body = new Float32Array([0, 0, 0, 2, 0, 0, 0, 4, 0, 0, 0, 2]);
const triangles = new Uint16Array([0, 1, 2, 0, 2, 3]);

describe('cage wire format and reprojection', () => {
  it('decodes unaligned little-endian P0-C records with signed offsets and recomputes deformed normals', () => {
    const input = records([[0, 0.25, 0.25, 0.5, 0.125], [1, 0, 0.5, 0.5, -0.25]]);
    const cage = readCageBin(input);
    expect(cage).toEqual(readCageBin(input.slice().buffer));
    expect(cage.count).toBe(2);
    expect(cage.triangleIndices).toEqual(new Uint32Array([0, 1]));
    const out = new Float32Array(6);
    expect(reprojectCagePositions(cage, body, triangles, out)).toBe(out);
    expect([...out]).toEqual([0.5, 2, 0.125, -0.25, 2, 1]);
    const sculpt = body.slice();
    sculpt.set([0, 0, 4], 6);
    reprojectCagePositions(cage, sculpt, triangles, out);
    expect([...out]).toEqual([0.5, -0.125, 2, 0, 0, 3]);
  });

  it('caches tangential bind residuals and projects them before animation', () => {
    const cage = readCageBin(records([[0, 1, 0, 0, 0.25]]));
    const bind = new Float32Array([-0.125, 0.25, 0.25]);
    const projector = new CageProjector(cage, body, triangles, bind);
    expect(projector.project(body)).toEqual(bind);
    const sculpt = body.map(v => v + 2);
    expect([...projector.project(sculpt)]).toEqual([1.875, 2.25, 2.25]);
    expect(() => projector.project(body.subarray(0, 9))).toThrow(/topology/);
    expect(() => new CageProjector(cage, body, triangles, body)).toThrow(/counts/);
  });

  it('rejects malformed cages, wrong topology and aliasing before overwriting body coordinates', () => {
    expect(() => readCageBin(new ArrayBuffer(19))).toThrow(/20-byte/);
    expect(() => readCageBin(new ArrayBuffer(0))).toThrow(/20-byte/);
    expect(() => readCageBin(records([[0, 0.2, 0.2, 0.1, 0]]))).toThrow(/weights/);
    expect(() => readCageBin(records([[0, 0, 0, 1, NaN]]))).toThrow(/offset/);
    expect(() => readCageBin(records([[0, -1, 1, 1, 0]]))).toThrow(/barycentric/);
    const cage = readCageBin(records([[1, 1, 0, 0, 0]]));
    expect(() => reprojectCagePositions(cage, body, [0, 1, 2])).toThrow(/triangle/);
    expect(() => reprojectCagePositions(cage, body, [0, 1, 2, 1, 2, 4])).toThrow(/vertex/);
    expect(() => reprojectCagePositions(cage, body, triangles, body.subarray(0, 3))).toThrow(/overlaps/);
  });

  it('reprojects a changing 11500-vertex sculpt under 2 ms at p95 after warmup', () => {
    const count = 11500;
    const p = Float32Array.from({ length: 3 * 22000 }, (_, i) => Math.sin(i * 1.2) + Math.cos(i * 2.3));
    const faces = Uint32Array.from({ length: 3 * 43000 }, (_, i) => (i * 5317) % 22000);
    const cage = readCageBin(records(Array.from({ length: count }, (_, i) =>
      [(i * 571) % 43000, 0.33, 0.33, 0.34, 0.002])));
    const out = new Float32Array(3 * count);
    const projector = new CageProjector(cage, p, faces, reprojectCagePositions(cage, p, faces));
    const times = [];
    for (let i = 0; i < 150; i++) {
      p[0] = i / 300;
      const start = performance.now();
      projector.project(p, out);
      if (i >= 50) times.push(performance.now() - start);
    }
    expect(out.every(Number.isFinite)).toBe(true);
    expect(times.sort((a, b) => a - b)[94]).toBeLessThan(process.env.CI ? 8 : 2);
  });
});
