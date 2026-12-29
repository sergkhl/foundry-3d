import { describe, expect, it, vi } from 'vitest';
import {
  Bone, BufferAttribute, BufferGeometry, DetachedBindMode, Float32BufferAttribute, Group, Mesh, PlaneGeometry, Skeleton,
  SkinnedMesh, SphereGeometry, Uint16BufferAttribute, Vector3,
} from 'three/webgpu';
import {
  buildBoneConvexHulls, OpenClothSim, shouldEnableOpenClothSim, type BoneConvexHull, type BoneConvexHullSet,
} from '../cloth/index.ts';

function bodyRig() {
  const root = new Group();
  root.position.set(0.37, 0.1, -0.6);
  root.rotation.y = 0.23;
  const hips = new Bone(), chest = new Bone(), left = new Bone(), right = new Bone();
  hips.name = 'hips';
  chest.name = 'chest';
  left.name = 'leftUpperLeg';
  right.name = 'rightUpperLeg';
  hips.position.y = 1;
  chest.position.y = 0.34;
  left.position.set(0.115, -0.09, 0);
  right.position.set(-0.115, -0.09, 0);
  hips.add(chest, left, right);
  const geometry = new BufferGeometry(), sphere = new SphereGeometry(1, 16, 8);
  const points: number[] = [], joints: number[] = [], weights: number[] = [];
  const unit = sphere.getAttribute('position');
  const part = (id: number, x: number, y: number, rx: number, ry: number, rz: number) => {
    for (let i = 0; i < unit.count; i++) {
      points.push(x + rx * unit.getX(i), y + ry * unit.getY(i), rz * unit.getZ(i));
      joints.push(0, id, 0, 0);
      weights.push(0, 1, 0, 0);
    }
  };
  part(0, 0, 1, 0.22, 0.2, 0.146);
  part(1, 0, 1.34, 0.255, 0.31, 0.157);
  part(2, 0.115, 0.68, 0.105, 0.30, 0.116);
  part(3, -0.115, 0.68, 0.105, 0.30, 0.116);
  // A low-confidence outlier must not expand the chest by default.
  points.push(0, 1.34, 0.9);
  joints.push(0, 1, 2, 3);
  weights.push(0.25, 0.31, 0.22, 0.22);
  geometry.setAttribute('position', new Float32BufferAttribute(points, 3));
  geometry.setAttribute('skinIndex', new Uint16BufferAttribute(joints, 4));
  geometry.setAttribute('skinWeight', new Float32BufferAttribute(weights, 4));
  const body = new SkinnedMesh(geometry);
  body.add(hips);
  root.add(body);
  root.updateMatrixWorld(true);
  body.bind(new Skeleton([hips, chest, left, right]));
  sphere.dispose();
  return { root, body, hips, chest, left, right };
}

function coatRig() {
  const rig = bodyRig(), geometry = new PlaneGeometry(0.55, 0.94, 15, 15).translate(0, 1.02, 0.185);
  const bind = geometry.getAttribute('position');
  const joints = new Uint16BufferAttribute(4 * bind.count, 4);
  const weights = new Float32BufferAttribute(4 * bind.count, 4);
  for (let i = 0; i < bind.count; i++) {
    const chest = Math.max(0, Math.min(1, (bind.getY(i) - 1.05) / 0.29));
    joints.setXYZW(i, 0, 1, 0, 0);
    weights.setXYZW(i, 1 - chest, chest, 0, 0);
  }
  geometry.setAttribute('skinIndex', joints);
  geometry.setAttribute('skinWeight', weights);
  const coat = new SkinnedMesh(geometry);
  rig.root.add(coat);
  rig.root.updateMatrixWorld(true);
  coat.bind(rig.body.skeleton, rig.body.bindMatrix);
  const hulls = buildBoneConvexHulls(rig.body);
  const sim = new OpenClothSim(coat, {
    hulls, particleRadiusM: 0.003, maxDistanceM: 0.32,
    pinWeightFn: i => Math.min(1, Math.floor(i / 16) / 6),
  });
  function animate(frame: number): void {
    const t = frame / 60;
    rig.hips.rotation.set(0.12 * Math.sin(7 * t), Math.sin(9.5 * t), 0.15 * Math.sin(8.1 * t));
    rig.hips.position.y = 1 + 0.21 * Math.max(0, Math.sin(5.7 * t));
    rig.chest.rotation.set(0.14 * Math.sin(11 * t), 0.55 * Math.sin(13.1 * t), 0.09 * Math.sin(10 * t));
    rig.left.rotation.x = 0.56 * Math.sin(9 * t);
    rig.right.rotation.x = -rig.left.rotation.x;
    sim.setWind(9 * Math.sin(7 * t), 0, 14 * Math.sin(5 * t) - 5);
    rig.root.updateMatrixWorld(true);
  }
  return { ...rig, coat, bind, geometry, hulls, sim, animate };
}

// Independent half-space measurement on these unit-scale bones. Always read
// through Three's actual skinning path, including the final mesh transform.
function surfaceDistance(p: Vector3, hulls: BoneConvexHullSet, local: Vector3): number {
  let clearance = Infinity;
  for (const hull of hulls.hulls) {
    local.copy(p).applyMatrix4(hull.matrixWorldInverse);
    let faceDistance = -Infinity;
    for (const face of hull.planes) faceDistance = Math.max(faceDistance, local.dot(face.normal) - face.distance);
    clearance = Math.min(clearance, faceDistance);
  }
  return clearance;
}

// Sutherland-Hodgman clipping checks the entire rendered triangle, including
// corners missed by vertex, midpoint and centroid sampling. Each plane can
// add at most one vertex to the convex polygon.
function triangleClipper() {
  const first = Array.from({ length: 3 + 32 }, () => new Vector3());
  const second = first.map(() => new Vector3());
  return (hull: BoneConvexHull, a: Vector3, b: Vector3, c: Vector3): boolean => {
    let polygon = first, out = second, count = 3;
    polygon[0]!.copy(a).applyMatrix4(hull.matrixWorldInverse);
    polygon[1]!.copy(b).applyMatrix4(hull.matrixWorldInverse);
    polygon[2]!.copy(c).applyMatrix4(hull.matrixWorldInverse);
    for (let k = 0; k < hull.planes.length; k++) {
      const plane = hull.planes[k]!;
      let prev = polygon[count - 1]!, d0 = plane.normal.dot(prev) - plane.distance;
      let written = 0;
      for (let j = 0; j < count; j++) {
        const next = polygon[j]!, d1 = plane.normal.dot(next) - plane.distance;
        if ((d0 < 0) !== (d1 < 0)) out[written++]!.lerpVectors(prev, next, d0 / (d0 - d1));
        if (d1 < 0) out[written++]!.copy(next);
        prev = next;
        d0 = d1;
      }
      if (written < 3) return false;
      count = written;
      polygon = out;
      out = polygon === first ? second : first;
    }
    return true;
  };
}

describe('Desktop-Ultra cloth', () => {
  it('requires both a supported tier and explicit boolean opt-in', () => {
    for (const tier of ['mobile', 'standard', 'desktop-ultra', 'ultra'] as const) {
      expect(shouldEnableOpenClothSim(tier, false)).toBe(false);
      expect(shouldEnableOpenClothSim(tier, true)).toBe(tier === 'desktop-ultra' || tier === 'ultra');
    }
    expect(shouldEnableOpenClothSim('ultra', 1 as unknown as boolean)).toBe(false);
  });

  it('fits closed outward supports in bind space, even on an animated skeleton', () => {
    const { body, chest } = bodyRig();
    chest.rotation.y = 1.25;
    const set = buildBoneConvexHulls(body);
    expect(set.hulls.map(h => h.bone.name)).toEqual(['hips', 'chest', 'leftUpperLeg', 'rightUpperLeg']);
    expect(set.skinMarginM).toBe(0.006);
    const points = body.geometry.getAttribute('position'), joints = body.geometry.getAttribute('skinIndex');
    const p = new Vector3();
    for (const hull of set.hulls) {
      expect(hull.planes.length).toBeLessThanOrEqual(32);
      expect(hull.boundingSphere.radius).toBeLessThan(0.5);
      for (const face of hull.planes) {
        expect(face.normal.length()).toBeCloseTo(1, 10);
        expect(face.normal.dot(hull.boundingSphere.center)).toBeLessThan(face.distance);
        let max = -Infinity;
        for (let i = 0; i < points.count - 1; i++) {
          if (joints.getY(i) !== hull.boneIndex) continue;
          p.fromBufferAttribute(points, i).applyMatrix4(body.bindMatrix)
            .applyMatrix4(body.skeleton.boneInverses[hull.boneIndex]!);
          max = Math.max(max, face.normal.dot(p) - face.distance);
        }
        expect(max).toBeCloseTo(0, 9);
      }
      // All six bounding planes are present, so no direction can escape the half-space intersection.
      for (let axis = 0; axis < 3; axis++) {
        for (const sign of [-1, 1]) {
          expect(hull.planes.some(f => f.normal.getComponent(axis) === sign)).toBe(true);
        }
      }
    }
    const filtered = buildBoneConvexHulls(body, { boneNames: ['chest'], weightThreshold: 0.3 });
    expect(filtered.hulls).toHaveLength(1);
    expect(filtered.hulls[0]!.boundingSphere.radius).toBeGreaterThan(0.6);
    expect(buildBoneConvexHulls(body, { boneNames: [] }).hulls).toHaveLength(0);
  });

  it('rejects distant points and preserves meter clearance under detached, scaled skinning', () => {
    const { body, chest } = bodyRig();
    body.bindMode = DetachedBindMode;
    const set = buildBoneConvexHulls(body, { boneNames: ['chest'], skinMarginM: 0.007 });
    const p = new Vector3(100, -200, 300), push = new Vector3(1, 1, 1);
    expect(set.resolvePointCollision(p, 0.004, push)).toBe(false);
    expect(p.toArray()).toEqual([100, -200, 300]);
    expect(push.length()).toBe(0);
    body.position.x += 0.24;
    chest.rotation.set(0.28, 0.79, -0.21);
    chest.scale.set(1.4, 1.2, 0.7);
    set.updateWorldTransforms();
    const hull = set.hulls[0]!;
    p.set(0, 0, 0.147).applyMatrix4(hull.matrixWorld);
    const before = p.clone();
    expect(set.resolvePointCollision(p, 0.004, push)).toBe(true);
    expect(push.length()).toBeCloseTo(0.01 * 0.7 + 0.011, 5);
    expect(before.add(push).distanceTo(p)).toBeLessThan(1e-10);
    expect(set.resolvePointCollision(p, 0.004)).toBe(false);
    expect(p.applyMatrix4(hull.matrixWorldInverse).z).toBeGreaterThan(0.157 + 0.011 / 0.7);
  });

  it('escapes overlapping joint volumes even when their nearest faces oppose each other', () => {
    const { body } = bodyRig();
    const hulls = buildBoneConvexHulls(body, { boneNames: ['hips', 'chest'] });
    const p = new Vector3(0, 1.115, 0).applyMatrix4(body.matrixWorld);
    expect(hulls.resolvePointCollision(p, 0.003)).toBe(true);
    expect(surfaceDistance(p, hulls, new Vector3())).toBeGreaterThan(0.009);
    expect(hulls.resolvePointCollision(p, 0.003)).toBe(false);
  });

  it('damps tangential motion at contact without reducing clearance', () => {
    const { body, root } = bodyRig();
    const hulls = buildBoneConvexHulls(body, { boneNames: ['chest'] });
    const wind = new Vector3(18, 0, 0).applyQuaternion(root.quaternion);
    function slide(friction: number): number {
      const mesh = new Mesh(new PlaneGeometry(0.02, 0.02).translate(0, 1.34, 0.165));
      root.add(mesh);
      const sim = new OpenClothSim(mesh, {
        hulls, friction, gravity: [0, 0, 0], damping: 0, poseDamping: 0, substeps: 1,
      });
      sim.setWind(wind.x, wind.y, wind.z);
      sim.step(1 / 60);
      expect(sim.inspect().activeCollisions).toBe(4);
      const p = mesh.geometry.getAttribute('position');
      // Internal stretch corrections can shift individual corners. The
      // four equal masses preserve their center of mass along the face.
      const centerX = () => (p.getX(0) + p.getX(1) + p.getX(2) + p.getX(3)) / 4;
      const x = centerX();
      expect(p.getZ(0)).toBeGreaterThan(0.166);
      sim.setWind(0, 0, 0);
      sim.step(1 / 60);
      expect(p.getZ(0)).toBeGreaterThan(0.166);
      const traveled = centerX() - x;
      sim.dispose();
      root.remove(mesh);
      return traveled;
    }
    expect(slide(0)).toBeCloseTo(18 / 3600, 6);
    expect(slide(0.5)).toBeCloseTo(9 / 3600, 6);
    expect(slide(1)).toBeCloseTo(0, 6);
  });

  it('uploads normals that follow the rendered surface under blended skinning', () => {
    const { sim, coat, geometry, animate } = coatRig();
    for (let i = 0; i < 30; i++) {
      animate(i);
      sim.step(1 / 60);
    }
    const reference = geometry.clone(), pos = reference.getAttribute('position');
    const p = new Vector3(), expected = new Vector3();
    for (let i = 0; i < pos.count; i++) {
      coat.getVertexPosition(i, p);
      pos.setXYZ(i, p.x, p.y, p.z);
    }
    reference.computeVertexNormals();
    const normals = reference.getAttribute('normal');
    let maxError = 0;
    for (let i = 0; i < pos.count; i++) {
      coat.getVertexAttribute('normal', i, p).normalize();
      maxError = Math.max(maxError, p.distanceTo(expected.fromBufferAttribute(normals, i)));
    }
    expect(maxError).toBeLessThan(1e-5);
    reference.dispose();
    sim.dispose();
    expect(coat.geometry).toBe(geometry);
    expect(coat.boundingBox).toBeNull();
    expect(coat.boundingSphere).toBeNull();
  });

  it('leaves caller resources untouched when setup fails and skips degenerate hulls', () => {
    const geometry = new PlaneGeometry(0.5, 0.8);
    const mesh = new Mesh(geometry);
    expect(() => new OpenClothSim(mesh, { pinColorChannel: 0 })).toThrow(/color/);
    expect(() => new OpenClothSim(mesh, { pinMask: [true] })).toThrow(/mask/);
    expect(() => new OpenClothSim(mesh, { pinnedIndices: [4] })).toThrow(/index/);
    expect(() => new OpenClothSim(mesh, { pinWeightFn: () => NaN })).toThrow(/weight/);
    expect(() => new OpenClothSim(mesh, { substeps: 0 })).toThrow(/pass/);
    expect(mesh.geometry).toBe(geometry);
    const skin = new SkinnedMesh(geometry);
    expect(() => buildBoneConvexHulls(skin)).toThrow(/skin/);
    geometry.setAttribute('skinIndex', new Uint16BufferAttribute(16, 4));
    const weights = new Float32BufferAttribute(16, 4);
    for (let i = 0; i < 4; i++) weights.setX(i, 1);
    geometry.setAttribute('skinWeight', weights);
    skin.bind(new Skeleton([new Bone()]));
    expect(buildBoneConvexHulls(skin).hulls).toHaveLength(0);
    expect(() => buildBoneConvexHulls(skin, { skinMarginM: -1 })).toThrow(/margin/);
  });

  it('combines color freedom, UV, index and mask pins on a moving socket', () => {
    const socket = new Group(), geometry = new PlaneGeometry(0.5, 0.7, 3, 2);
    const bind = geometry.getAttribute('position');
    const colors = new Float32BufferAttribute(4 * bind.count, 4);
    for (let i = 0; i < bind.count; i++) colors.setW(i, 1);
    colors.setW(4, 0);
    colors.setW(7, 0.25);
    geometry.setAttribute('color', colors);
    const mask = new Uint8Array(bind.count);
    mask[6] = 1;
    const mesh = new Mesh(geometry);
    socket.add(mesh);
    const sim = new OpenClothSim(mesh, {
      pinColorChannel: 3, pinUvVThreshold: 0.95, pinnedIndices: [5], pinMask: mask,
      gravity: [0, 0, 0], maxDistanceM: 0.2, substeps: 1, iterations: 1,
      stretchCompliance: 1, bendCompliance: 1, poseDamping: 0,
    });
    socket.position.set(0.2, 1, 0.7);
    socket.rotation.set(0.2, 0.4, 0);
    sim.step(1 / 60);
    const point = new Vector3(), anchor = new Vector3();
    for (let i = 0; i < bind.count; i++) {
      mesh.getVertexPosition(i, point).applyMatrix4(mesh.matrixWorld);
      anchor.fromBufferAttribute(bind, i).applyMatrix4(mesh.matrixWorld);
      expect(point.distanceTo(anchor)).toBeCloseTo(i < 7 ? 0 : i === 7 ? 0.05 : 0.2, 6);
    }
    sim.resetToPose();
    expect(mesh.geometry.getAttribute('position').array).toEqual(bind.array);
    sim.dispose();
  });

  it('resists a fold about a shared edge while preserving an authored rest angle', () => {
    function displacement(bendCompliance: number): number {
      const geometry = new BufferGeometry();
      geometry.setAttribute('position', new Float32BufferAttribute([
        0, 0, 0, 0.1, 0, 0, 0, 0.1, 0, 0, -0.08, 0.06,
      ], 3));
      geometry.setIndex([0, 1, 2, 1, 0, 3]);
      const mesh = new Mesh(geometry);
      const sim = new OpenClothSim(mesh, {
        pinnedIndices: [0, 1, 2], gravity: [0, 0, 0], bendCompliance, stretchCompliance: 0,
      });
      expect(sim.inspect()).toMatchObject({ distanceConstraints: 5, bendingConstraints: 1 });
      sim.step(1 / 60);
      const p = new Vector3();
      expect(mesh.getVertexPosition(3, p).z).toBeCloseTo(0.06, 6);
      sim.setWind(0, 0, 24);
      for (let i = 0; i < 10; i++) sim.step(1 / 60);
      const moved = mesh.getVertexPosition(3, p).z - 0.06;
      sim.dispose();
      return moved;
    }
    expect(Math.abs(displacement(0))).toBeLessThan(1e-5);
    expect(displacement(100)).toBeGreaterThan(0.02);
  });

  it('clamps frame time and speed and recovers cleanly from non-finite inputs', () => {
    const mesh = new Mesh(new PlaneGeometry(0.2, 0.3));
    const sim = new OpenClothSim(mesh, {
      substeps: 1, maxSpeedMps: 1, gravity: [0, 0, 0], poseDamping: 0, damping: 0,
    });
    const pos = mesh.geometry.getAttribute('position');
    sim.setWind(0, 0, 90);
    sim.step(5);
    expect(pos.getZ(0)).toBeCloseTo(90 / (30 * 30), 6);
    sim.setWind(0, 0, 0);
    sim.step(1 / 60);
    expect(pos.getZ(0)).toBeCloseTo(0.1 + 1 / 60, 6);
    sim.step(NaN);
    sim.step(-1);
    expect(pos.getZ(0)).toBeCloseTo(0.1 + 1 / 60, 6);
    sim.setWind(Infinity, NaN, 0);
    sim.step(1 / 60);
    expect(pos.getZ(0)).toBe(0);
    sim.setWind(0, 0, 10);
    sim.step(1 / 60);
    expect(pos.getZ(0)).toBeCloseTo(10 / 3600, 6);
    sim.dispose();
  });

  it('holds finite bind data across a hidden socket and restarts at its new transform', () => {
    const geometry = new PlaneGeometry(0.3, 0.5, 4, 4), mesh = new Mesh(geometry);
    const sim = new OpenClothSim(mesh, { gravity: [0, 0, 0], pinUvVThreshold: 1 });
    sim.setWind(0, 0, 50);
    sim.step(1 / 60);
    mesh.scale.setScalar(0);
    sim.step(1 / 60);
    expect(mesh.geometry.getAttribute('position').array).toEqual(geometry.getAttribute('position').array);
    expect(mesh.geometry.getAttribute('normal').array).toEqual(geometry.getAttribute('normal').array);
    sim.setWind(0, 0, 0);
    mesh.position.set(0.5, 1.2, 1.8);
    mesh.scale.setScalar(1);
    sim.step(1 / 60);
    const p = new Vector3(), bind = new Vector3();
    for (let i = 0; i < 25; i++) {
      mesh.getVertexPosition(i, p);
      bind.fromBufferAttribute(geometry.getAttribute('position'), i);
      expect(p.distanceTo(bind)).toBeLessThan(1e-6);
    }
    sim.dispose();
  });

  it('isolates shared buffers, stops all updates on disable and releases only owned geometry', () => {
    const { body } = bodyRig();
    const geometry = new PlaneGeometry(0.4, 0.6, 3, 3);
    const mesh = new Mesh(geometry), other = new Mesh(geometry);
    const original = geometry.getAttribute('position').array.slice();
    const normals = geometry.getAttribute('normal').array.slice();
    const sim = new OpenClothSim(mesh, {
      body, hullOptions: { boneNames: ['hips'] }, enabled: false, pinUvVThreshold: 1,
    });
    expect(sim.inspect()).toMatchObject({ enabled: false, hullCount: 1 });
    expect(mesh.geometry).toBe(geometry);
    sim.setEnabled(true);
    const active = mesh.geometry, pos = active.getAttribute('position'), normal = active.getAttribute('normal');
    if (!(pos instanceof BufferAttribute && normal instanceof BufferAttribute)) throw new Error('Expected packed buffers');
    const disposeActive = vi.spyOn(active, 'dispose'), disposeSource = vi.spyOn(geometry, 'dispose');
    const updateBody = vi.spyOn(body, 'updateWorldMatrix');
    const posVersion = pos.version, normalVersion = normal.version;
    sim.setWind(0, 0, 9);
    sim.step(1 / 60);
    expect(active.getAttribute('position')).toBe(pos);
    expect(active.getAttribute('normal')).toBe(normal);
    expect(pos.version).toBeGreaterThan(posVersion);
    expect(normal.version).toBeGreaterThan(normalVersion);
    expect(pos.array).not.toEqual(original);
    expect(other.geometry.getAttribute('position').array).toEqual(original);
    expect(other.geometry.getAttribute('normal').array).toEqual(normals);
    expect(updateBody).toHaveBeenCalled();
    sim.setEnabled(false);
    expect(mesh.geometry).toBe(geometry);
    updateBody.mockClear();
    const version = pos.version;
    for (let i = 0; i < 30; i++) sim.step(1 / 60);
    expect(updateBody).not.toHaveBeenCalled();
    expect(pos.version).toBe(version);
    expect(sim.inspect().lastStepMs).toBe(0);
    sim.setEnabled(true);
    expect(mesh.geometry).toBe(active);
    expect(pos.array).toEqual(original);
    sim.step(1 / 60);
    sim.dispose();
    sim.dispose();
    sim.setEnabled(true);
    sim.step(1 / 60);
    expect(disposeActive).toHaveBeenCalledTimes(1);
    expect(disposeSource).not.toHaveBeenCalled();
    expect(mesh.geometry).toBe(geometry);
    expect(sim.inspect()).toEqual({
      enabled: false, particleCount: 0, distanceConstraints: 0, bendingConstraints: 0,
      hullCount: 0, lastStepMs: 0, activeCollisions: 0, maxTetherResidualM: 0,
    });
    vi.restoreAllMocks();
  });

  it('keeps a 256-particle skinned coat clear and attached during 600 steps and settles under gravity', () => {
    const { sim, coat, hulls, animate, geometry, bind } = coatRig();
    expect(sim.inspect()).toMatchObject({
      enabled: true, particleCount: 256, distanceConstraints: 705, bendingConstraints: 645, hullCount: 4,
    });
    const p = new Vector3(), anchor = new Vector3(), local = new Vector3(), lastHem = new Vector3();
    let elapsed = 0, minClearance = Infinity, maxPin = 0, swing = 0, contacts = 0, maxResidual = 0;
    let peakTravel = 0, tailTravel = 0, maxNormalError = 0, maxExcess = 0, peakStretch = 0;
    let minEdgeClearance = Infinity, minFaceClearance = Infinity;
    const intersects = triangleClipper();
    let triangleChecks = 0;
    const world = Array.from({ length: bind.count }, () => new Vector3());
    const original = bind.array.slice(), index = geometry.index!;
    const lengths = new Float32Array(index.count);
    for (let k = 0; k < index.count; k++) {
      const next = k % 3 === 2 ? k - 2 : k + 1;
      lengths[k] = p.fromBufferAttribute(bind, index.getX(k)).distanceTo(local.fromBufferAttribute(bind, index.getX(next)));
    }
    const frames = 600;
    for (let i = 0; i < 30; i++) sim.step(1 / 60);
    sim.resetToPose();
    for (let frame = 0; frame < frames + 300; frame++) {
      if (frame < frames) animate(frame);
      else if (frame === frames) {
        animate(0);
        sim.setWind(0, 0, 0);
      }
      const start = performance.now();
      sim.step(1 / 60);
      if (frame < frames) elapsed += performance.now() - start;
      const stats = sim.inspect();
      contacts += stats.activeCollisions;
      maxResidual = Math.max(maxResidual, stats.maxTetherResidualM);
      const normals = coat.geometry.getAttribute('normal');
      for (let i = 0; i < bind.count; i++) {
        coat.getVertexPosition(i, p).applyMatrix4(coat.matrixWorld);
        coat.applyBoneTransform(i, anchor.fromBufferAttribute(bind, i)).applyMatrix4(coat.matrixWorld);
        if (!Number.isFinite(p.x + p.y + p.z)) throw new Error('Non-finite particle ' + i + ' at frame ' + frame);
        world[i]!.copy(p);
        minClearance = Math.min(minClearance, surfaceDistance(p, hulls, local));
        const reach = 0.32 * Math.min(1, Math.floor(i / 16) / 6);
        maxExcess = Math.max(maxExcess, p.distanceTo(anchor) - reach);
        maxNormalError = Math.max(maxNormalError, Math.abs(local.fromBufferAttribute(normals, i).length() - 1));
        if (i < 16) maxPin = Math.max(maxPin, p.distanceTo(anchor));
        if (i === 248) {
          if (frame < frames) swing = Math.max(swing, p.distanceTo(anchor));
          if (frame > 0 && frame < frames) peakTravel = Math.max(peakTravel, p.distanceTo(lastHem));
          if (frame >= frames + 270) tailTravel = Math.max(tailTravel, p.distanceTo(lastHem));
          lastHem.copy(p);
        }
      }
      for (let k = 0; k < index.count; k++) {
        const next = k % 3 === 2 ? k - 2 : k + 1;
        const a = world[index.getX(k)]!, b = world[index.getX(next)]!;
        const edge = a.distanceTo(b);
        peakStretch = Math.max(peakStretch, edge / lengths[k]!);
        minEdgeClearance = Math.min(minEdgeClearance, surfaceDistance(p.lerpVectors(a, b, 0.5), hulls, local));
        if (k % 3 === 0) {
          const c = world[index.getX(k + 2)]!;
          p.addVectors(a, b).add(c).multiplyScalar(1 / 3);
          minFaceClearance = Math.min(minFaceClearance, surfaceDistance(p, hulls, local));
          for (const hull of hulls.hulls) {
            if (intersects(hull, a, b, c)) {
              throw new Error('Triangle ' + k / 3 + ' penetrates ' + hull.bone.name + ' at frame ' + frame);
            }
            triangleChecks++;
          }
        }
      }
    }
    const average = elapsed / frames;
    console.log('openClothSim 600 steps', {
      averageMs: average, minClearanceM: minClearance, maxPinErrorM: maxPin, contacts,
      minMidpointClearanceM: minEdgeClearance, minCentroidClearanceM: minFaceClearance, triangleChecks,
      maxTetherResidualM: maxResidual, measuredTetherExcessM: maxExcess, peakStretch,
      swingM: swing, peakTravelM: peakTravel, settledTravelM: tailTravel,
    });
    expect(average).toBeLessThan(2);
    expect(contacts).toBeGreaterThan(100);
    expect(minClearance).toBeGreaterThanOrEqual(hulls.skinMarginM + 0.003 - 1e-4);
    expect(minEdgeClearance).toBeGreaterThan(0);
    expect(minFaceClearance).toBeGreaterThan(0);
    expect(triangleChecks).toBe(900 * 450 * 4);
    expect(maxPin).toBeLessThan(1e-6);
    expect(maxResidual).toBeLessThan(1e-6);
    expect(maxExcess).toBeLessThan(1e-6);
    expect(peakStretch).toBeLessThan(1.4);
    expect(maxNormalError).toBeLessThan(1e-5);
    expect(swing).toBeGreaterThan(0.1);
    expect(peakTravel).toBeGreaterThan(0.02);
    expect(tailTravel).toBeLessThan(0.0002);
    sim.setEnabled(false);
    expect(coat.geometry).toBe(geometry);
    expect(coat.geometry.getAttribute('position').array).toEqual(original);
    expect(sim.inspect()).toMatchObject({ enabled: false, lastStepMs: 0, activeCollisions: 0 });
    sim.dispose();
  });
});
