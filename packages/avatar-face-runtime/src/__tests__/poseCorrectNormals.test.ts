import { describe, expect, it } from 'vitest';
import {
  BufferAttribute, BufferGeometry, Float32BufferAttribute, LinearFilter, NoColorSpace, PlaneGeometry,
  Quaternion, RGBAFormat, SkinnedMesh, UnsignedByteType, Vector3,
} from 'three/webgpu';
import { ARKIT_COUNT, ARKIT_NAMES } from '../arkitNames.js';
import {
  PoseCorrectNormalsUpdater, computeArkitWrinkleWeights, createDefaultArkitWrinkleTexture,
  createPoseCorrectNormalsUpdater,
} from '../portrait/poseCorrectNormals.js';

function planeMorph(deform: (point: Vector3) => Vector3, columns = 32) {
  const geometry = new PlaneGeometry(2, 1, columns, 8);
  geometry.computeTangents();
  const positions = geometry.getAttribute('position');
  const delta = new Float32BufferAttribute(positions.count * 3, 3);
  for (let i = 0; i < positions.count; i++) {
    const rest = new Vector3().fromBufferAttribute(positions, i);
    const d = deform(rest.clone()).sub(rest);
    delta.setXYZ(i, d.x, d.y, d.z);
  }
  geometry.morphTargetsRelative = true;
  geometry.morphAttributes.position = [delta];
  return new SkinnedMesh(geometry);
}

function percentile(values: number[], fraction: number): number {
  values.sort((a, b) => a - b);
  return values[Math.floor(values.length * fraction)]!;
}

describe('PoseCorrectNormalsUpdater', () => {
  it('leaves authored rest data alone, compares against the applied pose and restores exact arrays', () => {
    const mesh = planeMorph(p => p.setZ(p.x * 0.6));
    const { geometry, morphTargetInfluences: w } = mesh;
    const n = geometry.getAttribute('normal') as BufferAttribute;
    const t = geometry.getAttribute('tangent') as BufferAttribute;
    const p = geometry.getAttribute('position') as BufferAttribute;
    n.setXYZ(0, 0, 0.6, 0.8);
    t.setW(0, -1);
    const restN = n.array.slice(), restT = t.array.slice(), restP = p.array.slice();
    const initialN = n.version, initialT = t.version;
    const updater = createPoseCorrectNormalsUpdater(mesh);
    expect(updater.update()).toBe(false);
    w![0] = 0.00009;
    expect(updater.updateIfChanged()).toBe(false);
    expect([n.version, t.version, updater.updateCount]).toEqual([initialN, initialT, 0]);
    expect(updater.lastUpdateMs).toBe(0);
    w![0] = 0.00012;
    expect(updater.updateIfChanged()).toBe(true);
    expect(updater.update([1])).toBe(true);
    expect(updater.update([1])).toBe(false);
    expect([n.version, t.version, updater.updateCount]).toEqual([initialN + 2, initialT + 2, 2]);
    expect(updater.lastUpdateMs).toBe(0);
    expect(geometry.getAttribute('normal')).toBe(n);
    expect(geometry.getAttribute('tangent')).toBe(t);
    expect(t.getW(0)).toBe(-1);
    expect(n.array).not.toEqual(restN);
    expect(t.array).not.toEqual(restT);
    expect(p.array).toEqual(restP);
    expect(p.version).toBe(0);
    w![0] = 0;
    expect(updater.updateIfChanged()).toBe(true);
    expect(updater.activeMorphVertices).toBe(0);
    expect(n.array).toEqual(restN);
    expect(t.array).toEqual(restT);
    expect(updater.updateIfChanged()).toBe(false);
  });

  it('rotates authored seam normals, tangents and in-plane twist under arbitrary rigid motion', () => {
    const q = new Quaternion().setFromAxisAngle(new Vector3(1, 0.35, -0.9).normalize(), 1.3);
    const mesh = planeMorph(p => p.applyQuaternion(q).addScalar(0.3), 8);
    const n = mesh.geometry.getAttribute('normal'), t = mesh.geometry.getAttribute('tangent');
    const expectedN: Vector3[] = [], expectedT: Vector3[] = [];
    for (let i = 0; i < n.count; i++) {
      const tilt = (i % 3 - 1) * 0.31;
      const axis = new Vector3(Math.sin(tilt), 0, Math.cos(tilt));
      const tangent = new Vector3(Math.cos(tilt), 0, -Math.sin(tilt));
      n.setXYZ(i, axis.x, axis.y, axis.z);
      t.setXYZW(i, tangent.x, tangent.y, tangent.z, i % 2 ? -1 : 1);
      expectedN.push(axis.applyQuaternion(q));
      expectedT.push(tangent.applyQuaternion(q));
    }
    const updater = new PoseCorrectNormalsUpdater(mesh);
    expect(updater.update([1])).toBe(true);
    for (let i = 0; i < n.count; i++) {
      const normal = new Vector3().fromBufferAttribute(n, i);
      const tangent = new Vector3().fromBufferAttribute(t, i);
      expect(normal.distanceTo(expectedN[i]!)).toBeLessThan(2e-6);
      expect(tangent.distanceTo(expectedT[i]!)).toBeLessThan(2e-6);
      expect(normal.length()).toBeCloseTo(1, 6);
      expect(tangent.length()).toBeCloseTo(1, 6);
      expect(normal.dot(tangent)).toBeCloseTo(0, 6);
      expect(t.getW(i)).toBe(i % 2 ? -1 : 1);
    }
  });

  it('reduces p90 angular error on a cylindrical bend for both surface vectors', () => {
    const k = 0.94;
    const mesh = planeMorph(p => p.set(Math.sin(k * p.x) / k, p.y, (1 - Math.cos(k * p.x)) / k), 64);
    const p = mesh.geometry.getAttribute('position'), n = mesh.geometry.getAttribute('normal');
    const t = mesh.geometry.getAttribute('tangent');
    const updater = createPoseCorrectNormalsUpdater(mesh);
    updater.update([1]);
    const frozen: number[] = [], normalError: number[] = [], tangentError: number[] = [];
    const degrees = 180 / Math.PI;
    for (let i = 0; i < p.count; i++) {
      const angle = k * p.getX(i);
      const expectedN = new Vector3(-Math.sin(angle), 0, Math.cos(angle));
      const expectedT = new Vector3(Math.cos(angle), 0, Math.sin(angle));
      frozen.push(Math.abs(angle) * degrees);
      normalError.push(expectedN.angleTo(new Vector3().fromBufferAttribute(n, i)) * degrees);
      tangentError.push(expectedT.angleTo(new Vector3().fromBufferAttribute(t, i)) * degrees);
    }
    const before = percentile(frozen, 0.9), normal = percentile(normalError, 0.9), tangent = percentile(tangentError, 0.9);
    console.info(`Bend p90 degrees: frozen ${before.toFixed(3)}, normal ${normal.toFixed(3)}, tangent ${tangent.toFixed(3)}`);
    expect(before).toBeGreaterThan(45);
    expect(normal).toBeLessThan(0.5);
    expect(tangent).toBeLessThan(0.5);
  });

  it('updates stationary neighbors, retires inactive regions and tolerates degenerate triangles without tangents', () => {
    const g = new BufferGeometry();
    g.setAttribute('position', new Float32BufferAttribute([0, 0, 0, 1, 0, 0, 0, 1, 0, 2, 0, 0, 3, 0, 0, 2, 1, 0], 3));
    const n = new Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1], 3);
    g.setAttribute('normal', n);
    g.morphTargetsRelative = true;
    g.morphAttributes.position = [
      new Float32BufferAttribute(18, 3).setZ(1, 1),
      new Float32BufferAttribute(18, 3).setZ(5, -1),
      new Float32BufferAttribute(18, 3).setX(1, -1),
    ];
    const mesh = new SkinnedMesh(g);
    const updater = new PoseCorrectNormalsUpdater(mesh);
    updater.update([1, 0, 0]);
    expect(updater.activeMorphVertices).toBe(1);
    expect(n.getX(0)).toBeCloseTo(-Math.SQRT1_2);
    expect(n.getX(2)).toBeCloseTo(-Math.SQRT1_2);
    updater.update([0, 1, 0]);
    expect(n.getX(0)).toBe(0);
    expect(n.getY(3)).toBeCloseTo(Math.SQRT1_2);
    updater.update([0, 1, 1]);
    expect(n.getZ(0)).toBe(1);
    expect(n.array.every(Number.isFinite)).toBe(true);
    updater.dispose();
    updater.dispose();
    expect(n.getZ(3)).toBe(1);
    expect(updater.update([1])).toBe(false);
  });

  it('evaluates absolute morphs as deviations from the original positions', () => {
    const mesh = planeMorph(p => p.setZ(-p.y));
    const g = mesh.geometry;
    const delta = g.morphAttributes.position![0]!, p = g.getAttribute('position');
    for (let i = 0; i < p.count; i++) delta.setXYZ(i, p.getX(i), p.getY(i), delta.getZ(i));
    g.morphTargetsRelative = false;
    const updater = new PoseCorrectNormalsUpdater(mesh);
    updater.update([0.5]);
    expect(g.getAttribute('normal').getY(0)).toBeCloseTo(1 / Math.sqrt(5));
    expect(g.getAttribute('normal').getZ(0)).toBeCloseTo(2 / Math.sqrt(5));
  });

  it('skips empty channels on a posed mesh and recovers from an invalid weight', () => {
    const mesh = planeMorph(p => p.setZ(p.x));
    const n = mesh.geometry.getAttribute('normal') as BufferAttribute;
    mesh.geometry.morphAttributes.position!.push(new Float32BufferAttribute(n.count * 3, 3));
    const updater = new PoseCorrectNormalsUpdater(mesh);
    expect(updater.update([0, 1])).toBe(false);
    expect(updater.update([1, 0])).toBe(true);
    const version = n.version;
    expect(updater.update([1, 1])).toBe(false);
    expect(n.version).toBe(version);
    expect(updater.update([NaN, 1])).toBe(true);
    expect(n.getZ(0)).toBe(1);
    expect(updater.update([1, 1])).toBe(true);
    expect(n.getX(0)).toBeCloseTo(-Math.SQRT1_2);
    expect(n.array.every(Number.isFinite)).toBe(true);
  });

  it('stays within 0.5 ms for a warmed update of 3,910 vertices and 52 active sparse channels', () => {
    const g = new PlaneGeometry(0.25, 0.23, 45, 84);
    g.computeTangents();
    g.morphTargetsRelative = true;
    const vertices = g.getAttribute('position').count;
    // 45,760 nonzero deltas (archived bust has 45,582). Overlap the
    // supports but move every vertex and vary every channel on every frame.
    g.morphAttributes.position = ARKIT_NAMES.map((name, m) => {
      const delta = new Float32BufferAttribute(vertices * 3, 3);
      delta.name = name;
      for (let j = 0; j < 880; j++) {
        delta.setXYZ((j + m * 239) % vertices, 0.00004 * Math.cos((j + m) * 0.11),
          0.00006 * Math.sin(j * 0.01 + m), 0.00017 * Math.sin((j + m) * 0.06));
      }
      return delta;
    });
    const mesh = new SkinnedMesh(g);
    const updater = new PoseCorrectNormalsUpdater(mesh);
    const poses = Array.from({ length: 128 }, (_, i) =>
      Array.from({ length: ARKIT_COUNT }, (_, m) => 0.5 + 0.49 * Math.sin(i * 0.1 + m)));
    const samples: number[] = [];
    for (let i = -200; i < 400; i++) {
      mesh.morphTargetInfluences = poses[i & 127]!;
      const start = performance.now();
      updater.updateIfChanged();
      const elapsed = performance.now() - start;
      if (i >= 0) samples.push(elapsed);
    }
    const median = percentile(samples, 0.5), p90 = percentile(samples, 0.9);
    console.info(`Pose normals (ms, 400 frames): median ${median.toFixed(4)}, p90 ${p90.toFixed(4)}`);
    expect(updater.vertexCount).toBe(3910);
    expect(updater.activeMorphVertices).toBe(3910);
    expect(updater.updateCount).toBe(600);
    expect(median).toBeLessThanOrEqual(process.env.CI ? 3 : 0.5);
    expect(updater.lastUpdateMs).toBeGreaterThan(0);
    const n = g.getAttribute('normal') as BufferAttribute, t = g.getAttribute('tangent') as BufferAttribute;
    expect(n.array.byteLength + t.array.byteLength).toBe(109480);
    const versions = [n.version, t.version];
    expect(updater.updateIfChanged()).toBe(false);
    expect(updater.lastUpdateMs).toBe(0);
    expect([n.version, t.version]).toEqual(versions);
  });

  it('uses angle-weighted normals so large deformed triangles do not overpower corner normals', () => {
    // Shared vertex 0 meets one tiny right triangle (leg 0.1) in XY and one huge right triangle (leg 10)
    // hinged up by 90 deg in XZ. Angle weighting gives equal PI/2 weight to both (45 deg normal),
    // whereas area weighting would tilt almost entirely onto the huge triangle.
    const g = new BufferGeometry();
    g.setAttribute('position', new Float32BufferAttribute([
      0, 0, 0,  0.1, 0, 0,  0, 0.1, 0,  0, -10, 0,  10, 0, 0,
    ], 3));
    g.setIndex([0, 1, 2, 0, 3, 4]);
    const n = new Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1], 3);
    g.setAttribute('normal', n);
    g.morphTargetsRelative = true;
    // Rotate the huge triangle around +X by 90 deg (y = -10 -> z = -10) so its normal points -Y instead of +Z.
    const delta = new Float32BufferAttribute(15, 3);
    delta.setXYZ(3, 0, 10, -10);
    g.morphAttributes.position = [delta];
    const updater = new PoseCorrectNormalsUpdater(new SkinnedMesh(g));
    updater.update([1]);
    // Equal PI/2 angles on both triangles -> normal rotates halfway between +Z and -Y (ny ≈ -sqrt(1/2), nz ≈ sqrt(1/2)).
    expect(n.getY(0)).toBeCloseTo(-Math.SQRT1_2, 3);
    expect(n.getZ(0)).toBeCloseTo(Math.SQRT1_2, 3);
  });

  it('welds coincident UV-seam vertices with matching morphs while keeping separating lip seams independent', () => {
    // Triangle A (0,1,2) and Triangle B (3,4,5) meet along a UV seam where vertex 0 and 3 are coincident
    // and share identical morph deltas; vertex 6 is also coincident at rest but separates under morph 0
    // (like an opposing sealed lip).
    const g = new BufferGeometry();
    g.setAttribute('position', new Float32BufferAttribute([
      0, 0, 0,   1, 0, 0,   0, 1, 0,
      0, 0, 0,   0, 1, 0,  -1, 0, 0,
      0, 0, 0,   0, -1, 0,  1, 0, 0,
    ], 3));
    g.setIndex([0, 1, 2, 3, 4, 5, 6, 7, 8]);
    const n = new Float32BufferAttribute(Array(9).fill([0, 0, 1]).flat(), 3);
    g.setAttribute('normal', n);
    g.morphTargetsRelative = true;
    const delta = new Float32BufferAttribute(27, 3);
    // Tilt only Triangle A's far corner (vertex 1) up in +Z, and move opposing vertex 6 downward.
    delta.setZ(1, 1);
    delta.setY(6, -0.5);
    g.morphAttributes.position = [delta];
    const updater = new PoseCorrectNormalsUpdater(new SkinnedMesh(g));
    updater.update([1]);
    // Welded UV-seam twins 0 and 3 must share the exact same smooth normal frame!
    expect(n.getX(3)).toBeCloseTo(n.getX(0), 6);
    expect(n.getY(3)).toBeCloseTo(n.getY(0), 6);
    expect(n.getZ(3)).toBeCloseTo(n.getZ(0), 6);
    expect(n.getX(0)).toBeLessThan(-0.1);
    // Separating opposing vertex 6 must NOT be welded to 0/3 (its triangle stays in XY -> normal remains +Z).
    expect(n.getX(6)).toBeCloseTo(0, 6);
    expect(n.getZ(6)).toBeCloseTo(1, 6);
  });

  it('unlatches a previously active small morph weight when it drops to exact zero', () => {
    const g = new BufferGeometry();
    g.setAttribute('position', new Float32BufferAttribute([0, 0, 0, 1, 0, 0, 0, 1, 0], 3));
    const n = new Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1], 3);
    g.setAttribute('normal', n);
    g.morphTargetsRelative = true;
    g.morphAttributes.position = [
      new Float32BufferAttribute(9, 3).setZ(1, 1),
      new Float32BufferAttribute(9, 3).setZ(2, 1),
    ];
    const updater = new PoseCorrectNormalsUpdater(new SkinnedMesh(g));
    // Trigger an update via channel 1 while channel 0 is non-zero but <= epsilon.
    expect(updater.update([5e-5, 0.5], 1e-4)).toBe(true);
    expect(updater.update([5e-5, 0], 1e-4)).toBe(true);
    expect(n.getX(0)).not.toBe(0);
    // Dropping channel 0 from 5e-5 (<= epsilon) to 0 MUST update and restore exact rest normal.
    expect(updater.update([0, 0], 1e-4)).toBe(true);
    expect(n.getX(0)).toBe(0);
    expect(n.getZ(0)).toBe(1);
    expect(updater.activeMorphVertices).toBe(0);
  });
});

describe('ARKit wrinkle channels', () => {
  it('uses dictionary indices and bilateral maxima without injecting mouthUpperUp into nasolabial', () => {
    const dictionary = {
      jawOpen: 0, mouthSmileRight: 1, cheekSquintLeft: 2, browDownRight: 3,
      browInnerUp: 4, browOuterUpLeft: 5, noseSneerRight: 6, eyeSquintRight: 7,
      mouthUpperUpLeft: 8, mouthUpperUpRight: 9,
    };
    const out = computeArkitWrinkleWeights([0.25, 0.8, 0.3, 0.65, 0.4, 0.55, 0.9, 0.1, 1, 1], dictionary);
    expect(out).toEqual({ nasolabial: 0.9, glabella: 0.65, forehead: 0.55, crowsFeet: 0.4, jawOpen: 0.25 });
    expect(computeArkitWrinkleWeights([0.2, 0, 0, 0, 0, 0, 0, 0, 1, 1], dictionary)).toEqual({
      nasolabial: 0, glabella: 0, forehead: 0, crowsFeet: 0, jawOpen: 0.2,
    });
    expect(computeArkitWrinkleWeights([2, 0.2, 0.7, -1, NaN, 0.4, 0.1, 0.85, 0, 0], dictionary, out)).toBe(out);
    expect(out).toEqual({ nasolabial: 0.7, glabella: 0, forehead: 0.4, crowsFeet: 0.85, jawOpen: 1 });
    expect(computeArkitWrinkleWeights(undefined, undefined)).toEqual({
      nasolabial: 0, glabella: 0, forehead: 0, crowsFeet: 0, jawOpen: 0,
    });
  });

  it('generates deterministic unpremultiplied linear RGBA crease masks on the portrait UV chart', () => {
    const a = createDefaultArkitWrinkleTexture(), b = createDefaultArkitWrinkleTexture();
    const pixels = a.image.data!, second = b.image.data!;
    expect([a.image.width, a.image.height, pixels.byteLength]).toEqual([128, 128, 65536]);
    expect([a.format, a.type, a.colorSpace]).toEqual([RGBAFormat, UnsignedByteType, NoColorSpace]);
    expect([a.generateMipmaps, a.flipY, a.premultiplyAlpha]).toEqual([false, false, false]);
    expect(a.minFilter).toBe(LinearFilter);
    expect(pixels.every((v, i) => v === second[i])).toBe(true);
    for (const [channel, x, y] of [[0, 56, 69], [1, 62, 38], [2, 62, 26], [3, 47, 47]] as const) {
      const i = (y * 128 + x) * 4;
      expect(pixels[i + channel]).toBeGreaterThan(210);
      expect(pixels[i + (channel + 1) % 4]).toBeLessThan(8);
      expect(pixels[channel]).toBe(0);
    }
    a.dispose();
    b.dispose();
  });
});
