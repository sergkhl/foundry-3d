import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  Bone, BufferGeometry, Float32BufferAttribute, Group, Matrix4, PlaneGeometry, Skeleton, SkinnedMesh,
  Uint16BufferAttribute, Vector3,
} from 'three/webgpu';
import {
  ARKIT_COUNT, ARKIT_NAMES, AvatarProportionSolver, AvatarTraitApplier, BODY_TRAIT_IDS,
  CANONICAL_F3DT_SOCKETS, CANONICAL_TRAIT_IDS, CageProjector, DEFAULT_AVATAR_RECIPE,
  DEFAULT_MAX_BODY_DISPLACEMENT_M, DEFAULT_MAX_FACE_DISPLACEMENT_M, DEFAULT_MAX_JOINT_DELTA_M,
  DEFAULT_PROPORTIONS, FACE_TRAIT_IDS, MODULAR_BODY_TRAIT_IDS, MODULAR_TRAIT_IDS, PROPORTION_BOUNDS,
  TRAIT_BASIS_MAGIC, applyTraitsPreview, bakeAvatar, commitBakeTraits, isCanonicalTraitId,
  modularTraitWeightsFromRecipe, parseAvatarRecipe, parseTraitBasis, sanitizeProportions,
  serializeTraitBasis, traitWeightsFromProportions,
  type AvatarRecipe, type AvatarTraitBasis, type AvatarTraitEntry,
} from '../index.ts';

function buildQuadGrid(name: string, withArkit = false, withSeam = false) {
  const geo = new PlaneGeometry(0.4, 0.6, 4, 4);
  if (withSeam) {
    // Duplicate vertex 12 at identical rest position/normal to simulate a UV seam split.
    const pos = geo.getAttribute('position');
    const norm = geo.getAttribute('normal');
    const uv = geo.getAttribute('uv');
    const n = pos.count;
    const newPos = new Float32Array((n + 1) * 3);
    const newNorm = new Float32Array((n + 1) * 3);
    const newUv = new Float32Array((n + 1) * 2);
    newPos.set(pos.array as Float32Array);
    newNorm.set(norm.array as Float32Array);
    newUv.set(uv.array as Float32Array);
    newPos[n * 3] = pos.getX(12);
    newPos[n * 3 + 1] = pos.getY(12);
    newPos[n * 3 + 2] = pos.getZ(12);
    newNorm[n * 3] = norm.getX(12);
    newNorm[n * 3 + 1] = norm.getY(12);
    newNorm[n * 3 + 2] = norm.getZ(12);
    newUv[n * 2] = 0.99;
    newUv[n * 2 + 1] = 0.99;
    geo.setAttribute('position', new Float32BufferAttribute(newPos, 3));
    geo.setAttribute('normal', new Float32BufferAttribute(newNorm, 3));
    geo.setAttribute('uv', new Float32BufferAttribute(newUv, 2));
    // Rewire one triangle sharing vertex 12 to use its UV-seam twin n.
    const idx = Array.from(geo.index!.array);
    for (let i = 0; i < idx.length; i += 3) {
      if (idx[i] === 12 || idx[i + 1] === 12 || idx[i + 2] === 12) {
        if (idx[i] === 12) idx[i] = n;
        else if (idx[i + 1] === 12) idx[i + 1] = n;
        else idx[i + 2] = n;
        break;
      }
    }
    geo.setIndex(idx);
  }
  const count = geo.getAttribute('position').count;
  const skinIndex = new Uint16BufferAttribute(count * 4, 4);
  const skinWeight = new Float32BufferAttribute(count * 4, 4);
  for (let i = 0; i < count; i++) skinWeight.setX(i, 1);
  geo.setAttribute('skinIndex', skinIndex);
  geo.setAttribute('skinWeight', skinWeight);
  if (withArkit) {
    geo.morphTargetsRelative = true;
    geo.morphAttributes.position = ARKIT_NAMES.map(morphName =>
      Object.assign(new Float32BufferAttribute(count * 3, 3), { name: morphName }),
    );
  }
  geo.name = name;
  return geo;
}

function makeRig() {
  const scene = new Group();
  const root = Object.assign(new Bone(), { name: 'root' });
  const hips = Object.assign(new Bone(), { name: 'hips' });
  hips.position.set(0, 0.95, 0);
  const spine = Object.assign(new Bone(), { name: 'spine' });
  spine.position.set(0, 0.12, 0);
  const head = Object.assign(new Bone(), { name: 'head' });
  head.position.set(0, 0.55, 0);
  const leftEye = Object.assign(new Bone(), { name: 'leftEye' });
  leftEye.position.set(0.032, 0.04, 0.068);
  const rightEye = Object.assign(new Bone(), { name: 'rightEye' });
  rightEye.position.set(-0.032, 0.04, 0.068);
  const jaw = Object.assign(new Bone(), { name: 'jaw' });
  jaw.position.set(0, -0.02, 0.04);
  const socketHead = Object.assign(new Group(), { name: 'Socket_Head' });
  socketHead.position.set(0, 0.08, 0.02);

  const leftUpperLeg = Object.assign(new Bone(), { name: 'leftUpperLeg' });
  leftUpperLeg.position.set(0.09, 0, 0);
  const leftLowerLeg = Object.assign(new Bone(), { name: 'leftLowerLeg' });
  leftLowerLeg.position.set(0, -0.45, 0);
  const leftFoot = Object.assign(new Bone(), { name: 'leftFoot' });
  leftFoot.position.set(0, -0.45, 0);
  const rightUpperLeg = Object.assign(new Bone(), { name: 'rightUpperLeg' });
  rightUpperLeg.position.set(-0.09, 0, 0);
  const rightLowerLeg = Object.assign(new Bone(), { name: 'rightLowerLeg' });
  rightLowerLeg.position.set(0, -0.45, 0);
  const rightFoot = Object.assign(new Bone(), { name: 'rightFoot' });
  rightFoot.position.set(0, -0.45, 0);

  scene.add(root);
  root.add(hips);
  hips.add(spine, leftUpperLeg, rightUpperLeg);
  spine.add(head);
  head.add(leftEye, rightEye, jaw, socketHead);
  leftUpperLeg.add(leftLowerLeg);
  leftLowerLeg.add(leftFoot);
  rightUpperLeg.add(rightLowerLeg);
  rightLowerLeg.add(rightFoot);
  scene.updateMatrixWorld(true);

  const bones = [
    root, hips, spine, head, leftEye, rightEye, jaw,
    leftUpperLeg, leftLowerLeg, leftFoot, rightUpperLeg, rightLowerLeg, rightFoot,
  ];
  const skeleton = new Skeleton(bones);
  return { scene, skeleton, bones, head, leftEye, rightEye, jaw, socketHead };
}

function buildBasis(
  bodyVerts: number,
  headVerts: number,
  quantization: 'int16_scale' | 'float32' = 'int16_scale',
): AvatarTraitBasis {
  const traits: AvatarTraitEntry[] = CANONICAL_TRAIT_IDS.map((name, idx): AvatarTraitEntry => {
    const scope = idx < 6 ? 'body' : 'face';
    if (name === 'muscle') {
      return {
        name,
        scope,
        meshes: {
          Body: {
            count: 3,
            scale: 0.05,
            indices: new Uint32Array([0, 6, 12]),
            deltas: new Float32Array([0.02, 0.01, 0.04, 0.03, 0, 0.05, 0.01, 0.02, 0.03]),
          },
        },
        jointDeltas: {},
        socketDeltas: {},
      };
    }
    if (name === 'jawWidth') {
      return {
        name,
        scope,
        meshes: {
          Head: {
            count: 2,
            scale: 0.02,
            indices: new Uint32Array([12, headVerts - 1]),
            deltas: new Float32Array([0.015, -0.005, 0.02, 0.015, -0.005, 0.02]),
          },
        },
        jointDeltas: { jaw: [0, -0.006, 0.004] },
        socketDeltas: {},
      };
    }
    if (name === 'browHeight') {
      return {
        name,
        scope,
        meshes: {
          Head: {
            count: 1,
            scale: 0.015,
            indices: new Uint32Array([5]),
            deltas: new Float32Array([0, 0.012, 0.004]),
          },
        },
        jointDeltas: {
          leftEye: [0.004, 0.005, 0.002],
          rightEye: [-0.004, 0.005, 0.002],
        },
        socketDeltas: {
          Socket_Head: [0, 0.008, 0.003],
        },
      };
    }
    return {
      name,
      scope,
      meshes: scope === 'body'
        ? { Body: { count: 1, scale: 0.01, indices: new Uint32Array([idx % bodyVerts]), deltas: new Float32Array([0.002, 0.003, 0.004]) } }
        : { Head: { count: 1, scale: 0.01, indices: new Uint32Array([idx % headVerts]), deltas: new Float32Array([0.001, -0.002, 0.003]) } },
      jointDeltas: {},
      socketDeltas: {},
    };
  });

  const raw = serializeTraitBasis({
    version: 1,
    assetId: 'protagonist-human',
    tier: 'desktop',
    quantization,
    meshes: { Body: { vertexCount: bodyVerts }, Head: { vertexCount: headVerts } },
    traits,
  });
  return parseTraitBasis(raw);
}

describe('14 canonical traits in AvatarRecipe', () => {
  it('exposes the 14 canonical trait IDs, bounds, defaults, and piecewise-linear proportion mapping', () => {
    expect(CANONICAL_TRAIT_IDS).toEqual([
      'muscle', 'weight', 'shoulderVolume', 'hipVolume', 'chestBuild', 'agePosture',
      'jawWidth', 'chinLength', 'cheekFullness', 'noseBridge', 'noseWidth', 'browHeight', 'eyeTilt', 'lipFullness',
    ]);
    expect(BODY_TRAIT_IDS).toEqual(CANONICAL_TRAIT_IDS.slice(0, 6));
    expect(FACE_TRAIT_IDS).toEqual(CANONICAL_TRAIT_IDS.slice(6));
    for (const id of CANONICAL_TRAIT_IDS) {
      expect(isCanonicalTraitId(id)).toBe(true);
      expect(PROPORTION_BOUNDS[id]).toBeDefined();
      expect(DEFAULT_PROPORTIONS[id]).toBeDefined();
    }
    expect(isCanonicalTraitId('unknownTrait')).toBe(false);

    const neutral = traitWeightsFromProportions(DEFAULT_PROPORTIONS);
    for (const id of CANONICAL_TRAIT_IDS) expect(neutral[id]).toBe(0);

    expect(traitWeightsFromProportions({ muscle: 0, weight: 1 }).muscle).toBeCloseTo(-1, 8);
    expect(traitWeightsFromProportions({ muscle: 0, weight: 1 }).weight).toBeCloseTo(1, 8);
    expect(traitWeightsFromProportions({ muscle: 0.45, weight: 0.45 }).muscle).toBe(0);
    expect(traitWeightsFromProportions({ muscle: 0.225, weight: 0.725 }).muscle).toBeCloseTo(-0.5, 8);
    expect(traitWeightsFromProportions({ muscle: 0.225, weight: 0.725 }).weight).toBeCloseTo(0.5, 8);

    const clamped = sanitizeProportions({
      shoulderVolume: 5, hipVolume: -3, chestBuild: 0.4, agePosture: -0.2,
      chinLength: 0.6, cheekFullness: -0.5, noseWidth: 0.8, eyeTilt: -0.7, lipFullness: 2,
    });
    expect(clamped.shoulderVolume).toBe(1);
    expect(clamped.hipVolume).toBe(-1);
    expect(clamped.chestBuild).toBe(0.4);
    expect(clamped.agePosture).toBe(-0.2);
    expect(clamped.chinLength).toBe(0.6);
    expect(clamped.cheekFullness).toBe(-0.5);
    expect(clamped.noseWidth).toBe(0.8);
    expect(clamped.eyeTilt).toBe(-0.7);
    expect(clamped.lipFullness).toBe(1);

    const parsed = parseAvatarRecipe({
      ...DEFAULT_AVATAR_RECIPE,
      proportions: { ...DEFAULT_AVATAR_RECIPE.proportions, eyeTilt: 0.35, lipFullness: -0.25 },
    });
    expect(parsed.proportions.eyeTilt).toBe(0.35);
    expect(parsed.proportions.lipFullness).toBe(-0.25);
  });
});

describe('F3DT binary trait basis codec', () => {
  it('roundtrips both int16_scale and float32 payloads, including unaligned Uint8Array views', () => {
    for (const quantization of ['int16_scale', 'float32'] as const) {
      const basis = buildBasis(25, 26, quantization);
      const bytes = serializeTraitBasis(basis);
      const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      expect(view.getUint32(0, true)).toBe(TRAIT_BASIS_MAGIC);
      expect(view.getUint32(4, true)).toBe(1);
      expect(view.getUint32(8, true) % 4).toBe(0);
      expect(view.getUint32(12, true)).toBe(0);

      // Copy into an unaligned byte offset (+1) to verify DataView alignment safety.
      const padded = new Uint8Array(bytes.byteLength + 3);
      padded.set(bytes, 1);
      const decoded = parseTraitBasis(padded.subarray(1, 1 + bytes.byteLength));
      expect(decoded.assetId).toBe('protagonist-human');
      expect(decoded.tier).toBe('desktop');
      expect(decoded.quantization).toBe(quantization);
      expect(decoded.traits).toHaveLength(14);
      expect(decoded.byName.get('browHeight')?.jointDeltas.leftEye).toEqual([0.004, 0.005, 0.002]);
      expect(decoded.byName.get('browHeight')?.socketDeltas.Socket_Head).toEqual([0, 0.008, 0.003]);

      const muscleDelta = decoded.byName.get('muscle')!.meshes.Body!;
      expect(Array.from(muscleDelta.indices)).toEqual([0, 6, 12]);
      const tol = quantization === 'int16_scale' ? 1e-5 : 1e-7;
      expect(Math.abs(muscleDelta.deltas[0]! - 0.02)).toBeLessThan(tol);
      expect(Math.abs(muscleDelta.deltas[2]! - 0.04)).toBeLessThan(tol);
      expect(Math.abs(muscleDelta.deltas[5]! - 0.05)).toBeLessThan(tol);
    }
  });

  it('strictly rejects malformed F3DT headers, bad magic/version, and out-of-range indices', () => {
    const valid = serializeTraitBasis(buildBasis(25, 26, 'float32'));
    expect(() => parseTraitBasis(valid.subarray(0, 8))).toThrow(/truncated/);

    const badMagic = valid.slice();
    badMagic[0] = 0x00;
    expect(() => parseTraitBasis(badMagic)).toThrow(/magic/);

    const badVersion = valid.slice();
    new DataView(badVersion.buffer).setUint32(4, 2, true);
    expect(() => parseTraitBasis(badVersion)).toThrow(/version/);

    const badReserved = valid.slice();
    new DataView(badReserved.buffer).setUint32(12, 99, true);
    expect(() => parseTraitBasis(badReserved)).toThrow(/reserved/);

    const badHeaderLen = valid.slice();
    new DataView(badHeaderLen.buffer).setUint32(8, 17, true);
    expect(() => parseTraitBasis(badHeaderLen)).toThrow(/4-byte/);

    // Corrupt a payload vertex index past vertexCount.
    const badIndex = valid.slice();
    const headerLen = new DataView(badIndex.buffer).getUint32(8, true);
    new DataView(badIndex.buffer).setUint32(16 + headerLen, 9999, true);
    expect(() => parseTraitBasis(badIndex)).toThrow(/out of bounds/);
  });
});

describe('AvatarTraitApplier preview & CPU Commit Bake', () => {
  it('scrubs live preview without mutating shared source buffers, preserves UV-seam normals, and syncs AvatarProportionSolver', () => {
    const { scene, skeleton, leftEye, jaw, socketHead } = makeRig();
    const bodyGeo = buildQuadGrid('Body', false, false);
    const headGeo = buildQuadGrid('Head', true, true);
    const body = new SkinnedMesh(bodyGeo);
    body.name = 'Body';
    body.bind(skeleton, new Matrix4());
    const head = new SkinnedMesh(headGeo);
    head.name = 'Head';
    head.bind(skeleton, new Matrix4());
    scene.add(body, head);

    const srcBodyPos = (bodyGeo.getAttribute('position').array as Float32Array).slice();
    const srcHeadPos = (headGeo.getAttribute('position').array as Float32Array).slice();
    const basis = buildBasis(bodyGeo.getAttribute('position').count, headGeo.getAttribute('position').count, 'float32');

    const applier = new AvatarTraitApplier(basis, { Body: body, Head: head });
    const solver = new AvatarProportionSolver(scene);

    const eyeRest = leftEye.position.clone();
    const jawRest = jaw.position.clone();
    const socketRest = socketHead.position.clone();

    const preview = applier.applyPreview({ muscle: 1, jawWidth: 1, browHeight: 0.5 });
    expect(preview.affectedVertices).toBeGreaterThanOrEqual(5);
    expect(preview.jointPositionDeltas.get('leftEye')).toEqual([0.002, 0.0025, 0.001]);
    expect(preview.jointPositionDeltas.get('jaw')).toEqual([0, -0.006, 0.004]);
    expect(preview.socketDeltas.get('Socket_Head')).toEqual([0, 0.004, 0.0015]);

    // Shared source geometry arrays must remain completely untouched.
    expect(Array.from(bodyGeo.getAttribute('position').array as Float32Array)).toEqual(Array.from(srcBodyPos));
    expect(Array.from(headGeo.getAttribute('position').array as Float32Array)).toEqual(Array.from(srcHeadPos));

    // Preview mesh vertices moved and UV-seam twin vertices share identical smooth normals.
    expect(body.geometry.getAttribute('position').getZ(0)).toBeCloseTo(srcBodyPos[2]! + 0.04, 6);
    const hNorm = head.geometry.getAttribute('normal');
    const twin = head.geometry.getAttribute('position').count - 1;
    expect(hNorm.getX(twin)).toBeCloseTo(hNorm.getX(12), 6);
    expect(hNorm.getY(twin)).toBeCloseTo(hNorm.getY(12), 6);
    expect(hNorm.getZ(twin)).toBeCloseTo(hNorm.getZ(12), 6);

    // Sync eye, jaw, and socket in real time via AvatarProportionSolver.
    solver.apply({ heightM: DEFAULT_PROPORTIONS.heightM, headScale: 1, cartoon01: DEFAULT_PROPORTIONS.cartoon01 }, {
      jointPositionDeltas: preview.jointPositionDeltas,
    });
    expect(leftEye.position.x).toBeCloseTo(eyeRest.x + 0.002, 6);
    expect(leftEye.position.y).toBeCloseTo(eyeRest.y + 0.0025, 6);
    expect(jaw.position.y).toBeCloseTo(jawRest.y - 0.006, 6);
    expect(socketHead.position.y).toBeCloseTo(socketRest.y + 0.004, 6);

    // Reset and dispose restore exact source geometry references.
    applier.reset();
    expect(body.geometry.getAttribute('position').getZ(0)).toBeCloseTo(srcBodyPos[2]!, 6);
    applier.dispose();
    expect(body.geometry).toBe(bodyGeo);
    expect(head.geometry).toBe(headGeo);

    // One-shot helper also works and rejects vertex count mismatch.
    const oneShot = applyTraitsPreview({ Body: body }, basis, { muscle: 0.5 });
    expect(body.geometry.getAttribute('position').getZ(0)).toBeCloseTo(srcBodyPos[2]! + 0.02, 6);
    oneShot.applier.dispose();
    expect(() => new AvatarTraitApplier(basis, { Body: new PlaneGeometry(1, 1, 1, 1) })).toThrow(/mismatch/);
  });

  it('commits deterministic CPU trait bake, relocates leftEye/jaw/sockets without mutating shared boneInverses, and keeps 0 trait morphs', () => {
    const { scene, skeleton, leftEye, jaw, socketHead } = makeRig();
    const originalInverses = skeleton.boneInverses;
    const savedInverses = originalInverses.map(m => m.clone());
    const eyeIdx = skeleton.bones.indexOf(leftEye);

    const bodyGeo = buildQuadGrid('Body', false, false);
    const headGeo = buildQuadGrid('Head', true, true);
    // Place vertex 5 right at leftEye world position and weight it 100% to leftEye to test pure pivot rotation!
    const eyeWorld = leftEye.getWorldPosition(new Vector3());
    headGeo.getAttribute('position').setXYZ(5, eyeWorld.x, eyeWorld.y, eyeWorld.z);
    headGeo.getAttribute('skinIndex').setXYZW(5, eyeIdx, 0, 0, 0);
    headGeo.getAttribute('skinWeight').setXYZW(5, 1, 0, 0, 0);

    const body = new SkinnedMesh(bodyGeo);
    body.name = 'Body';
    body.bind(skeleton, new Matrix4());
    const head = new SkinnedMesh(headGeo);
    head.name = 'Head';
    head.bind(skeleton, new Matrix4());
    scene.add(body, head);

    const basis = buildBasis(bodyGeo.getAttribute('position').count, headGeo.getAttribute('position').count, 'float32');
    // Match vertex 5 delta exactly to leftEye delta so vertex 5 stays at the relocated eye pivot.
    const brow = basis.byName.get('browHeight')!;
    brow.meshes.Head!.deltas.set([0.004, 0.005, 0.002]);

    const result = commitBakeTraits({ Body: body, Head: head }, skeleton, basis, {
      muscle: 0.75,
      jawWidth: -0.5,
      browHeight: 1.0,
    });

    expect(result.postCommitTraitMorphCount).toBe(0);
    expect(result.affectedVertices).toBeGreaterThanOrEqual(5);
    expect(body.geometry).not.toBe(bodyGeo);
    expect(head.geometry).not.toBe(headGeo);
    expect(Object.keys(body.geometry.morphAttributes)).toHaveLength(0);
    expect(head.geometry.morphAttributes.position).toHaveLength(ARKIT_COUNT);

    // Shared source boneInverses array & matrices must NOT be mutated in place.
    expect(skeleton.boneInverses).not.toBe(originalInverses);
    expect(originalInverses).toEqual(savedInverses);

    // Relocated eye & jaw & socket positions updated cleanly.
    const newEyeWorld = leftEye.getWorldPosition(new Vector3());
    expect(newEyeWorld.distanceTo(eyeWorld.clone().add(new Vector3(0.004, 0.005, 0.002)))).toBeLessThan(1e-6);
    expect(jaw.position.y).toBeCloseTo(-0.02 + 0.003, 6);
    expect(socketHead.position.y).toBeCloseTo(0.08 + 0.008, 6);

    // Rotating leftEye in gaze must rotate around the NEW relocated pivot with zero drift.
    leftEye.quaternion.setFromAxisAngle(new Vector3(0, 1, 0), 0.35);
    scene.updateMatrixWorld(true);
    const skinnedPivot = head.getVertexPosition(5, new Vector3());
    expect(skinnedPivot.distanceTo(newEyeWorld)).toBeLessThan(1e-6);
  });

  it('integrates trait bake with bakeAvatar and projects garment cages against trait-deformed unpruned body before pruning', () => {
    const { skeleton } = makeRig();
    const bodyGeo = buildQuadGrid('Body', false, false);
    const headGeo = buildQuadGrid('Head', true, false);
    const body = new SkinnedMesh(bodyGeo);
    body.name = 'Body';
    body.bind(skeleton, new Matrix4());
    const head = new SkinnedMesh(headGeo);
    head.name = 'Head';
    head.bind(skeleton, new Matrix4());

    // Build a 1-triangle wearable anchored via CageProjector to body triangle 0 (vertices 0, 5, 1).
    const bodyPos = bodyGeo.getAttribute('position').array as Float32Array;
    const bodyIdx = bodyGeo.index!.array as Uint16Array;
    const i0 = bodyIdx[0]!, i1 = bodyIdx[1]!, i2 = bodyIdx[2]!;
    const garmentGeo = new BufferGeometry();
    const garmentPos = new Float32Array([
      bodyPos[i0 * 3]!, bodyPos[i0 * 3 + 1]!, bodyPos[i0 * 3 + 2]!,
      bodyPos[i1 * 3]!, bodyPos[i1 * 3 + 1]!, bodyPos[i1 * 3 + 2]!,
      bodyPos[i2 * 3]!, bodyPos[i2 * 3 + 1]!, bodyPos[i2 * 3 + 2]!,
    ]);
    garmentGeo.setAttribute('position', new Float32BufferAttribute(garmentPos, 3));
    garmentGeo.setAttribute('normal', new Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
    garmentGeo.setAttribute('uv', new Float32BufferAttribute([0, 0, 1, 0, 0, 1], 2));
    garmentGeo.setAttribute('skinIndex', new Uint16BufferAttribute(12, 4));
    garmentGeo.setAttribute('skinWeight', new Float32BufferAttribute([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], 4));
    garmentGeo.setIndex([0, 1, 2]);
    const jacket = new SkinnedMesh(garmentGeo);
    jacket.name = 'Jacket';
    jacket.bind(skeleton, new Matrix4());

    const cage = new CageProjector({
      count: 3,
      triangleIndices: new Uint32Array([0, 0, 0]),
      barycentric: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]),
      normalOffsets: new Float32Array([0, 0, 0]),
    }, bodyPos, bodyIdx, garmentPos);

    const basis = buildBasis(bodyGeo.getAttribute('position').count, headGeo.getAttribute('position').count, 'float32');
    const origBodyZ0 = bodyGeo.getAttribute('position').getZ(i0);
    const origJacketZ0 = garmentGeo.getAttribute('position').getZ(0);

    // Prune body triangle 0 (the exact triangle the jacket is caged to!) while baking muscle = 1.0 (+0.04 Z on vertex 0).
    const bodyPart = { mesh: body };
    const jacketPart = { mesh: jacket, cage, deleteGroup: [0] };
    const baked = bakeAvatar({
      body: bodyPart,
      head,
      skeleton,
      wearables: [jacketPart],
      traitBasis: basis,
      proportions: { muscle: 1.0, jawWidth: 0.5 },
    });

    // Caller AvatarPart.mesh references must never be mutated with temporary clones.
    expect(bodyPart.mesh).toBe(body);
    expect(jacketPart.mesh).toBe(jacket);

    expect(baked.prunedTriangles).toBe(1);
    expect(baked.traitBake?.postCommitTraitMorphCount).toBe(0);
    expect(baked.bodyWearables.geometry.morphAttributes).toEqual({});
    expect(baked.head.geometry.morphAttributes.position).toHaveLength(ARKIT_COUNT);

    // Locate the jacket slot (aSlotLayer === 1) vertex 0 in merged Body_Wearables and confirm it moved +0.04 in Z!
    const mergedPos = baked.bodyWearables.geometry.getAttribute('position');
    const slotLayer = baked.bodyWearables.geometry.getAttribute('aSlotLayer');
    let firstJacketVert = -1;
    for (let i = 0; i < slotLayer.count; i++) {
      if (slotLayer.getX(i) === 1) {
        firstJacketVert = i;
        break;
      }
    }
    expect(firstJacketVert).toBeGreaterThanOrEqual(0);
    expect(mergedPos.getZ(firstJacketVert)).toBeCloseTo(origJacketZ0 + 0.04, 5);

    // Original input geometries were never mutated.
    expect(bodyGeo.getAttribute('position').getZ(i0)).toBe(origBodyZ0);
    expect(garmentGeo.getAttribute('position').getZ(0)).toBe(origJacketZ0);

    baked.dispose();
  });

  it('enforces coupled displacement norm clamping on stacked body/face/joint extremes identically in preview and commit', () => {
    const { scene, skeleton } = makeRig();
    const bodyGeo = buildQuadGrid('Body', false, false);
    const headGeo = buildQuadGrid('Head', true, false);
    const body = new SkinnedMesh(bodyGeo);
    body.name = 'Body';
    body.bind(skeleton, new Matrix4());
    const head = new SkinnedMesh(headGeo);
    head.name = 'Head';
    head.bind(skeleton, new Matrix4());
    scene.add(body, head);

    // Build an adversarial basis where multiple body and face traits stack constructively on vertex 0 and leftEye.
    const traits: AvatarTraitEntry[] = CANONICAL_TRAIT_IDS.map((name, idx): AvatarTraitEntry => ({
      name,
      scope: idx < 6 ? 'body' : 'face',
      meshes: idx < 6
        ? { Body: { count: 1, scale: 0.04, indices: new Uint32Array([0]), deltas: new Float32Array([0.03, 0, 0.025]) } }
        : { Head: { count: 1, scale: 0.02, indices: new Uint32Array([0]), deltas: new Float32Array([0.012, 0.008, 0.01]) } },
      jointDeltas: idx >= 6 ? { leftEye: [0.006, 0.005, 0.004] } : {},
      socketDeltas: idx >= 6 ? { Socket_Head: [0, 0.007, 0.005] } : {},
    }));
    const basis = parseTraitBasis(serializeTraitBasis({
      version: 1,
      assetId: 'protagonist-human',
      tier: 'desktop',
      quantization: 'float32',
      meshes: {
        Body: { vertexCount: bodyGeo.getAttribute('position').count },
        Head: { vertexCount: headGeo.getAttribute('position').count },
      },
      traits,
    }));

    const restBody0 = new Vector3().fromBufferAttribute(bodyGeo.getAttribute('position'), 0);
    const restHead0 = new Vector3().fromBufferAttribute(headGeo.getAttribute('position'), 0);
    const allMax: Record<string, number> = Object.fromEntries(CANONICAL_TRAIT_IDS.map(id => [id, 1]));

    const applier = new AvatarTraitApplier(basis, { Body: body, Head: head });
    const preview = applier.applyPreview(allMax);
    expect(preview.clampedVertices).toBe(2);
    const previewBody0 = new Vector3().fromBufferAttribute(body.geometry.getAttribute('position'), 0);
    const previewHead0 = new Vector3().fromBufferAttribute(head.geometry.getAttribute('position'), 0);
    expect(previewBody0.distanceTo(restBody0)).toBeCloseTo(DEFAULT_MAX_BODY_DISPLACEMENT_M, 5);
    expect(previewHead0.distanceTo(restHead0)).toBeCloseTo(DEFAULT_MAX_FACE_DISPLACEMENT_M, 5);
    const eyeDelta = preview.jointDeltas.get('leftEye')!;
    expect(Math.hypot(eyeDelta[0], eyeDelta[1], eyeDelta[2])).toBeCloseTo(DEFAULT_MAX_JOINT_DELTA_M, 5);
    const sockDelta = preview.socketDeltas.get('Socket_Head')!;
    expect(Math.hypot(sockDelta[0], sockDelta[1], sockDelta[2])).toBeCloseTo(DEFAULT_MAX_JOINT_DELTA_M, 5);

    // Commit directly on the preview meshes must match preview identically (zero double-bake / zero double-relocation).
    const commit = commitBakeTraits({ Body: body, Head: head }, skeleton, basis, allMax);
    expect(commit.clampedVertices).toBe(2);
    const commitBody0 = new Vector3().fromBufferAttribute(body.geometry.getAttribute('position'), 0);
    const commitHead0 = new Vector3().fromBufferAttribute(head.geometry.getAttribute('position'), 0);
    expect(commitBody0.distanceTo(previewBody0)).toBeLessThan(1e-6);
    expect(commitHead0.distanceTo(previewHead0)).toBeLessThan(1e-6);
    expect(commit.faceEllipsoidDelta).toEqual(preview.faceEllipsoidDelta);

    // Optional coupled weight-norm budget scales weights smoothly before clamping.
    const budgeted = applier.applyPreview(allMax, { maxFaceWeightNorm: 1.0, maxBodyWeightNorm: 1.0 });
    expect(budgeted.jointDeltas.get('leftEye')![0]).toBeLessThan(eyeDelta[0]);
    applier.dispose();
  });

  it('prevents double-relocation across repeated standalone commitBakeTraits calls', () => {
    const { scene, skeleton, leftEye, jaw, socketHead } = makeRig();
    const originalInverses = skeleton.boneInverses;
    const savedInverses = originalInverses.map(m => m.clone());
    const bodyGeo = buildQuadGrid('Body', false, false);
    const headGeo = buildQuadGrid('Head', true, false);
    const body = new SkinnedMesh(bodyGeo);
    body.name = 'Body';
    body.bind(skeleton, new Matrix4());
    const head = new SkinnedMesh(headGeo);
    head.name = 'Head';
    head.bind(skeleton, new Matrix4());
    scene.add(body, head);

    const basis = buildBasis(bodyGeo.getAttribute('position').count, headGeo.getAttribute('position').count, 'float32');
    const eyeRest = leftEye.position.clone();
    const jawRest = jaw.position.clone();
    const socketRest = socketHead.position.clone();

    const first = commitBakeTraits({ Body: body, Head: head }, skeleton, basis, { browHeight: 1, jawWidth: 0.5 });
    const firstEye = leftEye.position.clone();
    const firstJaw = jaw.position.clone();
    const firstSocket = socketHead.position.clone();
    const firstInverses = skeleton.boneInverses.map(m => m.clone());

    // Calling commitBakeTraits a second time with identical weights must be strictly idempotent.
    const second = commitBakeTraits({ Body: body, Head: head }, skeleton, basis, { browHeight: 1, jawWidth: 0.5 });
    expect(leftEye.position.distanceTo(firstEye)).toBeLessThan(1e-7);
    expect(jaw.position.distanceTo(firstJaw)).toBeLessThan(1e-7);
    expect(socketHead.position.distanceTo(firstSocket)).toBeLessThan(1e-7);
    expect(leftEye.position.distanceTo(eyeRest.clone().add(new Vector3(0.004, 0.005, 0.002)))).toBeLessThan(1e-6);
    expect(jaw.position.distanceTo(jawRest.clone().add(new Vector3(0, -0.003, 0.002)))).toBeLessThan(1e-6);
    expect(socketHead.position.distanceTo(socketRest.clone().add(new Vector3(0, 0.008, 0.003)))).toBeLessThan(1e-6);
    expect(second.boneInverses).toEqual(firstInverses);
    expect(first.boneInverses).toEqual(firstInverses);
    expect(originalInverses).toEqual(savedInverses);

    // Committing zero weights restores exact neutral positions and original boneInverses reference.
    commitBakeTraits({ Body: body, Head: head }, skeleton, basis, {});
    expect(leftEye.position).toEqual(eyeRest);
    expect(jaw.position).toEqual(jawRest);
    expect(socketHead.position).toEqual(socketRest);
    expect(skeleton.boneInverses).toBe(originalInverses);
  });
});

function makeModularRig() {
  const rig = makeRig();
  const upperChest = Object.assign(new Bone(), { name: 'upperChest' });
  upperChest.position.set(0, 0.24, 0);
  const spine = rig.bones.find(b => b.name === 'spine')!;
  const hips = rig.bones.find(b => b.name === 'hips')!;
  spine.remove(rig.head);
  spine.add(upperChest);
  upperChest.add(rig.head);

  const socketHeadTop = Object.assign(new Group(), { name: 'Socket_HeadTop' });
  socketHeadTop.position.set(0, 0.21, 0);
  const socketForehead = Object.assign(new Group(), { name: 'Socket_Forehead' });
  socketForehead.position.set(0, 0.11, 0.085);
  const socketEyeBridge = Object.assign(new Group(), { name: 'Socket_EyeBridge' });
  socketEyeBridge.position.set(0, 0.065, 0.088);
  rig.head.add(socketHeadTop, socketForehead, socketEyeBridge);

  const socketChest = Object.assign(new Group(), { name: 'Socket_Chest' });
  socketChest.position.set(0, 0.085, 0.12);
  const socketBack = Object.assign(new Group(), { name: 'Socket_Back' });
  socketBack.position.set(0, 0.085, -0.105);
  upperChest.add(socketChest, socketBack);

  const socketWaist = Object.assign(new Group(), { name: 'Socket_Waist' });
  socketWaist.position.set(0, 0.075, 0);
  hips.add(socketWaist);

  rig.scene.updateMatrixWorld(true);
  const bones = [...rig.bones, upperChest];
  const skeleton = new Skeleton(bones);
  return {
    ...rig,
    bones,
    skeleton,
    upperChest,
    sockets: {
      Socket_Head: rig.socketHead,
      Socket_HeadTop: socketHeadTop,
      Socket_Forehead: socketForehead,
      Socket_EyeBridge: socketEyeBridge,
      Socket_Chest: socketChest,
      Socket_Back: socketBack,
      Socket_Waist: socketWaist,
    },
  };
}

function buildModularBasis(
  assetId: 'protagonist-masculine' | 'protagonist-feminine',
  bodyVerts: number,
  headVerts: number,
  quantization: 'int16_scale' | 'float32' = 'int16_scale',
): AvatarTraitBasis {
  const traits: AvatarTraitEntry[] = MODULAR_TRAIT_IDS.map((name, idx): AvatarTraitEntry => {
    const scope = idx < MODULAR_BODY_TRAIT_IDS.length ? 'body' : 'face';
    if (name === 'build') {
      return {
        name,
        scope,
        meshes: {
          Body: {
            count: 3,
            scale: 0.04,
            indices: new Uint32Array([0, 6, 12]),
            deltas: new Float32Array([0.018, 0.004, 0.032, 0.022, 0, 0.028, 0.012, 0.006, 0.02]),
          },
          Head: {
            count: 1,
            scale: 0.01,
            indices: new Uint32Array([2]),
            deltas: new Float32Array([0.003, -0.001, 0.004]),
          },
        },
        jointDeltas: { jaw: [0, -0.0015, 0.001] },
        socketDeltas: {
          Socket_Head: [0, 0.001, 0.0005],
          Socket_HeadTop: [0, 0.002, 0],
          Socket_Forehead: [0, 0.001, 0.0015],
          Socket_EyeBridge: [0, 0.0005, 0.001],
          Socket_Chest: [0, 0.003, 0.011],
          Socket_Back: [0, 0.002, -0.009],
          Socket_Waist: [0, -0.002, 0.007],
        },
      };
    }
    if (name === 'age') {
      return {
        name,
        scope,
        meshes: {
          Body: {
            count: 2,
            scale: 0.02,
            indices: new Uint32Array([1, 7]),
            deltas: new Float32Array([0.004, -0.006, 0.008, 0.003, -0.004, 0.006]),
          },
          Head: {
            count: 2,
            scale: 0.01,
            indices: new Uint32Array([3, 4]),
            deltas: new Float32Array([0.001, -0.003, 0.002, -0.001, -0.002, 0.002]),
          },
        },
        jointDeltas: { jaw: [0, -0.002, -0.001] },
        socketDeltas: {
          Socket_Chest: [0, -0.002, 0.003],
          Socket_Back: [0, -0.001, -0.002],
          Socket_Waist: [0, -0.001, 0.002],
        },
      };
    }
    if (name === 'faceArchetype_sculpted') {
      return {
        name,
        scope,
        meshes: {
          Head: {
            count: 2,
            scale: 0.015,
            indices: new Uint32Array([12, headVerts - 1]),
            deltas: new Float32Array([0.006, 0.002, 0.005, 0.006, 0.002, 0.005]),
          },
        },
        jointDeltas: {
          leftEye: [0.002, 0.0015, 0.001],
          rightEye: [-0.002, 0.0015, 0.001],
          jaw: [0, -0.002, 0.002],
        },
        socketDeltas: {
          Socket_Head: [0, 0.003, 0.001],
          Socket_HeadTop: [0, 0.004, -0.001],
          Socket_Forehead: [0, 0.003, 0.004],
          Socket_EyeBridge: [0, 0.002, 0.003],
        },
      };
    }
    if (name === 'eyeBrow_arched') {
      return {
        name,
        scope,
        meshes: {
          Head: {
            count: 1,
            scale: 0.01,
            indices: new Uint32Array([5]),
            deltas: new Float32Array([0, 0.005, 0.002]),
          },
        },
        jointDeltas: {
          leftEye: [0.001, 0.0025, 0.001],
          rightEye: [-0.001, 0.0025, 0.001],
        },
        socketDeltas: {
          Socket_Forehead: [0, 0.002, 0.0015],
          Socket_EyeBridge: [0, 0.0015, 0.001],
        },
      };
    }
    if (name === 'jawChin_tapered') {
      return {
        name,
        scope,
        meshes: {
          Head: {
            count: 1,
            scale: 0.01,
            indices: new Uint32Array([8]),
            deltas: new Float32Array([-0.004, -0.003, 0.002]),
          },
        },
        jointDeltas: { jaw: [0, -0.003, 0.0015] },
        socketDeltas: {},
      };
    }
    return {
      name,
      scope,
      meshes: {
        Head: {
          count: 1,
          scale: 0.01,
          indices: new Uint32Array([idx % headVerts]),
          deltas: new Float32Array([0.001, -0.0015, 0.0025]),
        },
      },
      jointDeltas: {},
      socketDeltas: {},
    };
  });

  const raw = serializeTraitBasis({
    version: 1,
    assetId,
    tier: 'desktop',
    quantization,
    meshes: { Body: { vertexCount: bodyVerts }, Head: { vertexCount: headVerts } },
    traits,
  });
  return parseTraitBasis(raw);
}

describe('Modular 19-trait F3DT bases (protagonist-masculine & protagonist-feminine)', () => {
  it.each(['protagonist-masculine', 'protagonist-feminine'] as const)(
    'roundtrips 19-trait modular F3DT binaries, defaults missing torso sockets on 4-socket files, and rejects invalid/mixed headers (%s)',
    assetId => {
      for (const quantization of ['int16_scale', 'float32'] as const) {
        const basis = buildModularBasis(assetId, 25, 26, quantization);
        const bytes = serializeTraitBasis(basis);
        const decoded = parseTraitBasis(bytes);
        expect(decoded.assetId).toBe(assetId);
        expect(decoded.basisKind).toBe('modular-19');
        expect(decoded.traits).toHaveLength(19);
        expect(decoded.traits.map(t => t.name)).toEqual([...MODULAR_TRAIT_IDS]);

        const buildTrait = decoded.byName.get('build')!;
        for (const sock of CANONICAL_F3DT_SOCKETS) {
          expect(buildTrait.socketDeltas[sock]).toBeDefined();
        }
        expect(buildTrait.socketDeltas.Socket_Chest).toEqual([0, 0.003, 0.011]);
        expect(buildTrait.socketDeltas.Socket_Back).toEqual([0, 0.002, -0.009]);
        expect(buildTrait.socketDeltas.Socket_Waist).toEqual([0, -0.002, 0.007]);

        // Traits that omit torso sockets still expose [0, 0, 0] defaults for all 7 canonical sockets.
        const archTrait = decoded.byName.get('eyeBrow_arched')!;
        expect(archTrait.socketDeltas.Socket_Chest).toEqual([0, 0, 0]);
        expect(archTrait.socketDeltas.Socket_Back).toEqual([0, 0, 0]);
        expect(archTrait.socketDeltas.Socket_Waist).toEqual([0, 0, 0]);
      }

      // Legacy 14-trait binary defaults missing torso sockets to [0, 0, 0] and sets basisKind='legacy-14'.
      const legacy = buildBasis(25, 26, 'float32');
      expect(legacy.basisKind).toBe('legacy-14');
      expect(legacy.byName.get('browHeight')?.socketDeltas.Socket_Chest).toEqual([0, 0, 0]);
      expect(legacy.byName.get('browHeight')?.socketDeltas.Socket_Back).toEqual([0, 0, 0]);
      expect(legacy.byName.get('browHeight')?.socketDeltas.Socket_Waist).toEqual([0, 0, 0]);

      // Reject invalid assetId and mixed legacy+modular traits.
      expect(() =>
        serializeTraitBasis({
          version: 1,
          assetId: 'Invalid_Asset',
          tier: 'desktop',
          quantization: 'float32',
          meshes: { Body: { vertexCount: 25 }, Head: { vertexCount: 26 } },
          traits: [],
        }),
      ).toThrow(/assetId/);

      const mixed = [
        buildBasis(25, 26, 'float32').traits[0]!,
        buildModularBasis(assetId, 25, 26, 'float32').traits[0]!,
      ];
      expect(() =>
        serializeTraitBasis({
          version: 1,
          assetId,
          tier: 'desktop',
          quantization: 'float32',
          meshes: { Body: { vertexCount: 25 }, Head: { vertexCount: 26 } },
          traits: mixed,
        }),
      ).toThrow(/mix/);
    },
  );

  it.each(['protagonist-masculine', 'protagonist-feminine'] as const)(
    'evaluates AvatarRecipe seamlessly in preview and commitBakeTraits across all 7 sockets and 3 facial joints with < 1e-5 parity (%s)',
    assetId => {
      const { scene, skeleton, leftEye, rightEye, jaw, sockets } = makeModularRig();
      const bodyGeo = buildQuadGrid('Body', false, false);
      const headGeo = buildQuadGrid('Head', true, true);
      const body = new SkinnedMesh(bodyGeo);
      body.name = 'Body';
      body.bind(skeleton, new Matrix4());
      const head = new SkinnedMesh(headGeo);
      head.name = 'Head';
      head.bind(skeleton, new Matrix4());
      scene.add(body, head);

      const basis = buildModularBasis(
        assetId,
        bodyGeo.getAttribute('position').count,
        headGeo.getAttribute('position').count,
        'float32',
      );
      const recipe: AvatarRecipe = {
        ...DEFAULT_AVATAR_RECIPE,
        bodyType: assetId === 'protagonist-feminine' ? 'feminine' : 'masculine',
        heroAssetId: assetId,
        proportions: {
          ...DEFAULT_AVATAR_RECIPE.proportions,
          build01: 0.85,
          age01: 0.6,
        },
        faceFeatures: {
          faceArchetype: 'sculpted',
          eyeBrowVariant: 'arched',
          noseVariant: 'aquiline',
          jawChinVariant: 'tapered',
          lipVariant: 'defined',
        },
      };

      const applier = new AvatarTraitApplier(basis, { Body: body, Head: head });
      const previewFromRecipe = applier.applyPreview(recipe);
      const previewBodyPos = (body.geometry.getAttribute('position').array as Float32Array).slice();
      const previewHeadPos = (head.geometry.getAttribute('position').array as Float32Array).slice();
      const previewHeadNorm = (head.geometry.getAttribute('normal').array as Float32Array).slice();

      // Explicit modularTraitWeightsFromRecipe must produce bit-identical preview results.
      const previewFromWeights = applier.applyPreview(modularTraitWeightsFromRecipe(recipe));
      expect(previewFromRecipe.affectedVertices).toBe(previewFromWeights.affectedVertices);
      expect(previewFromRecipe.handlesBodyVolume).toBe(true);
      expect(Array.from(body.geometry.getAttribute('position').array as Float32Array)).toEqual(Array.from(previewBodyPos));
      expect(Array.from(head.geometry.getAttribute('position').array as Float32Array)).toEqual(Array.from(previewHeadPos));

      // All 7 canonical sockets and all 3 facial joints must have accumulated non-zero deltas.
      for (const sock of CANONICAL_F3DT_SOCKETS) {
        expect(previewFromRecipe.socketDeltas.has(sock)).toBe(true);
      }
      for (const joint of ['leftEye', 'rightEye', 'jaw'] as const) {
        expect(previewFromRecipe.jointDeltas.has(joint)).toBe(true);
      }

      // Snapshot rest positions before standalone commitBakeTraits.
      const restJoints = {
        leftEye: leftEye.position.clone(),
        rightEye: rightEye.position.clone(),
        jaw: jaw.position.clone(),
      };
      const restSockets = Object.fromEntries(
        CANONICAL_F3DT_SOCKETS.map(k => [k, sockets[k].position.clone()]),
      );

      // Commit directly using the AvatarRecipe on the preview meshes (no double-bake, no double-relocation).
      const commit = commitBakeTraits({ Body: body, Head: head }, skeleton, basis, recipe);
      expect(commit.postCommitTraitMorphCount).toBe(0);
      expect(commit.handlesBodyVolume).toBe(true);
      expect(head.geometry.morphAttributes.position).toHaveLength(ARKIT_COUNT);
      expect(commit.faceEllipsoidDelta).toEqual(previewFromRecipe.faceEllipsoidDelta);

      // Vertex positions and normals match preview within < 1e-6.
      const commitBodyPos = body.geometry.getAttribute('position').array as Float32Array;
      const commitHeadPos = head.geometry.getAttribute('position').array as Float32Array;
      const commitHeadNorm = head.geometry.getAttribute('normal').array as Float32Array;
      for (let i = 0; i < previewBodyPos.length; i++) {
        expect(Math.abs(commitBodyPos[i]! - previewBodyPos[i]!)).toBeLessThan(1e-6);
      }
      for (let i = 0; i < previewHeadPos.length; i++) {
        expect(Math.abs(commitHeadPos[i]! - previewHeadPos[i]!)).toBeLessThan(1e-6);
        expect(Math.abs(commitHeadNorm[i]! - previewHeadNorm[i]!)).toBeLessThan(1e-6);
      }

      // Every joint and all 7 sockets moved by exact preview delta (zero drift).
      for (const [name, node] of [['leftEye', leftEye], ['rightEye', rightEye], ['jaw', jaw]] as const) {
        const d = previewFromRecipe.jointDeltas.get(name)!;
        const expected = restJoints[name].clone().add(new Vector3(d[0], d[1], d[2]));
        expect(node.position.distanceTo(expected)).toBeLessThan(1e-6);
      }
      for (const sock of CANONICAL_F3DT_SOCKETS) {
        const d = previewFromRecipe.socketDeltas.get(sock)!;
        const expected = restSockets[sock]!.clone().add(new Vector3(d[0], d[1], d[2]));
        expect(sockets[sock].position.distanceTo(expected)).toBeLessThan(1e-6);
      }

      // Repeated commitBakeTraits is strictly idempotent (zero double-relocation).
      commitBakeTraits({ Body: body, Head: head }, skeleton, basis, recipe);
      for (const sock of CANONICAL_F3DT_SOCKETS) {
        const d = previewFromRecipe.socketDeltas.get(sock)!;
        const expected = restSockets[sock]!.clone().add(new Vector3(d[0], d[1], d[2]));
        expect(sockets[sock].position.distanceTo(expected)).toBeLessThan(1e-6);
      }

      // One-shot applyTraitsPreview also accepts AvatarRecipe directly.
      const oneShot = applyTraitsPreview({ Body: new SkinnedMesh(bodyGeo) }, basis, recipe);
      expect(oneShot.handlesBodyVolume).toBe(true);
      oneShot.applier.dispose();
      applier.dispose();
    },
  );

  it('enforces coupled anti-monster clamping on modular-19 bases (no negative sculpt inversion, exclusive group cap, L2 bounds)', () => {
    const { scene, skeleton } = makeModularRig();
    const bodyGeo = buildQuadGrid('Body', false, false);
    const headGeo = buildQuadGrid('Head', true, false);
    const body = new SkinnedMesh(bodyGeo);
    body.name = 'Body';
    body.bind(skeleton, new Matrix4());
    const head = new SkinnedMesh(headGeo);
    head.name = 'Head';
    head.bind(skeleton, new Matrix4());
    scene.add(body, head);

    const traits: AvatarTraitEntry[] = MODULAR_TRAIT_IDS.map((name, idx): AvatarTraitEntry => ({
      name,
      scope: idx < 2 ? 'body' : 'face',
      meshes: idx < 2
        ? {
          Body: { count: 1, scale: 0.08, indices: new Uint32Array([0]), deltas: new Float32Array([0.06, 0, 0.05]) },
          Head: { count: 1, scale: 0.02, indices: new Uint32Array([0]), deltas: new Float32Array([0.012, 0.008, 0.01]) },
        }
        : {
          Head: { count: 1, scale: 0.02, indices: new Uint32Array([0]), deltas: new Float32Array([0.015, 0.01, 0.012]) },
        },
      jointDeltas: idx >= 2 ? { leftEye: [0.01, 0.008, 0.008] } : {},
      socketDeltas: idx < 2
        ? { Socket_Chest: [0, 0.02, 0.02] }
        : { Socket_Forehead: [0, 0.01, 0.01] },
    }));
    const basis = parseTraitBasis(serializeTraitBasis({
      version: 1,
      assetId: 'protagonist-masculine',
      tier: 'desktop',
      quantization: 'float32',
      meshes: {
        Body: { vertexCount: bodyGeo.getAttribute('position').count },
        Head: { vertexCount: headGeo.getAttribute('position').count },
      },
      traits,
    }));

    const restBody0 = new Vector3().fromBufferAttribute(bodyGeo.getAttribute('position'), 0);
    const restHead0 = new Vector3().fromBufferAttribute(headGeo.getAttribute('position'), 0);
    const applier = new AvatarTraitApplier(basis, { Body: body, Head: head });

    // Negative age / negative face feature weights clamp cleanly to 0 (no inverted monster geometry).
    const negativeAttempt = applier.applyPreview({ age: -1, faceArchetype_angular: -1, nose_aquiline: -1 });
    expect(negativeAttempt.affectedVertices).toBe(0);

    // Stacking multiple mutually exclusive faceArchetype_* variants normalizes group sum to <= 1.
    const singlePick = applier.applyPreview(
      { faceArchetype_angular: 1 },
      { maxFaceDisplacementM: Infinity, maxJointDeltaM: Infinity },
    );
    const stackedSameGroup = applier.applyPreview(
      { faceArchetype_angular: 1, faceArchetype_soft: 1, faceArchetype_heroic: 1 },
      { maxFaceDisplacementM: Infinity, maxJointDeltaM: Infinity },
    );
    expect(stackedSameGroup.jointDeltas.get('leftEye')![0]).toBeCloseTo(
      singlePick.jointDeltas.get('leftEye')![0],
      6,
    );

    // Coupled build + age + all 5 curated pickers clamp identically in preview and commit.
    const extremeRecipe: AvatarRecipe = {
      ...DEFAULT_AVATAR_RECIPE,
      proportions: { ...DEFAULT_AVATAR_RECIPE.proportions, build01: 1, age01: 1 },
      faceFeatures: {
        faceArchetype: 'heroic',
        eyeBrowVariant: 'defined',
        noseVariant: 'broad',
        jawChinVariant: 'strong',
        lipVariant: 'full',
      },
    };
    const preview = applier.applyPreview(extremeRecipe);
    expect(preview.clampedVertices).toBe(2);
    const previewBody0 = new Vector3().fromBufferAttribute(body.geometry.getAttribute('position'), 0);
    const previewHead0 = new Vector3().fromBufferAttribute(head.geometry.getAttribute('position'), 0);
    expect(previewBody0.distanceTo(restBody0)).toBeCloseTo(DEFAULT_MAX_BODY_DISPLACEMENT_M, 5);
    expect(previewHead0.distanceTo(restHead0)).toBeCloseTo(DEFAULT_MAX_FACE_DISPLACEMENT_M, 5);
    const chestDelta = preview.socketDeltas.get('Socket_Chest')!;
    expect(Math.hypot(chestDelta[0], chestDelta[1], chestDelta[2])).toBeCloseTo(DEFAULT_MAX_JOINT_DELTA_M, 5);
    const eyeDelta = preview.jointDeltas.get('leftEye')!;
    expect(Math.hypot(eyeDelta[0], eyeDelta[1], eyeDelta[2])).toBeCloseTo(DEFAULT_MAX_JOINT_DELTA_M, 5);

    const commit = commitBakeTraits({ Body: body, Head: head }, skeleton, basis, extremeRecipe);
    const commitBody0 = new Vector3().fromBufferAttribute(body.geometry.getAttribute('position'), 0);
    const commitHead0 = new Vector3().fromBufferAttribute(head.geometry.getAttribute('position'), 0);
    expect(commitBody0.distanceTo(previewBody0)).toBeLessThan(1e-6);
    expect(commitHead0.distanceTo(previewHead0)).toBeLessThan(1e-6);
    expect(commit.socketDeltas.get('Socket_Chest')).toEqual(preview.socketDeltas.get('Socket_Chest'));
    applier.dispose();
  });

  it('contracts/check-contracts.mjs validates modular-19 F3DT, 7-socket landmarks, <= 64 skin joints, KHR_character, head_nrm detail, and parity', async () => {
    interface CheckContractsModularModule {
      detectTraitBasisKind: (header: unknown, label?: string) => 'legacy-14' | 'modular-19';
      validateTraitBasisBuffer: (
        buf: Uint8Array,
        label?: string,
        options?: { expectedAssetId?: string; expectedBasisKind?: string },
      ) => Record<string, unknown>;
      validateLandmarksDoc: (
        doc: unknown,
        label?: string,
        options?: { requireTorsoSockets?: boolean; expectedAssetId?: string },
      ) => void;
      validateModularBaseGlb: (
        gltf: unknown,
        label?: string,
        options?: { tier?: string; requireHeadNormal?: boolean; metadata?: Record<string, unknown> },
      ) => { hasKhrCharacter: boolean; uniqueSkinJoints: number; hasHeadNormalMap: boolean };
      validateBaseVertexCountParity: (input: {
        landmarks?: Record<string, unknown> | null;
        glbByTier?: Record<string, unknown>;
        f3dtByTier?: Record<string, unknown>;
        label?: string;
        expectedAssetId?: string;
        expectedBasisKind?: string;
      }) => Record<string, unknown>;
    }

    const repoRoot = resolve(import.meta.dirname, '../../../..');
    const mod = (await import(
      pathToFileURL(resolve(repoRoot, 'contracts/check-contracts.mjs')).href
    )) as CheckContractsModularModule;

    for (const assetId of ['protagonist-masculine', 'protagonist-feminine'] as const) {
      const basis = buildModularBasis(assetId, 12000, 5200, 'int16_scale');
      const f3dtBytes = serializeTraitBasis(basis);
      const header = mod.validateTraitBasisBuffer(f3dtBytes, `${assetId}.bin`, {
        expectedAssetId: assetId,
        expectedBasisKind: 'modular-19',
      });
      expect(mod.detectTraitBasisKind(header)).toBe('modular-19');

      // 7-socket modular landmarks.json
      const landmarks = {
        schemaVersion: '1.0.0',
        assetId,
        coordinateSystem: 'gltf_yup_plusz_forward',
        headVertexCount: 5200,
        bodyVertexCount: 12000,
        sockets: Object.fromEntries(CANONICAL_F3DT_SOCKETS.map((s, i) => [s, { worldPosition: [0, 1 + i * 0.1, 0] }])),
        joints: { head: [0, 1.55, 0], leftEye: [0.03, 1.61, 0.06], rightEye: [-0.03, 1.61, 0.06], jaw: [0, 1.53, 0.04] },
        scalpCap: { boundsMin: [-0.08, 1.53, -0.1], boundsMax: [0.08, 1.74, 0.09] },
        vertexCountsByTier: { desktop: { Head: 5200, Body: 12000 } },
      };
      expect(() => mod.validateLandmarksDoc(landmarks, `${assetId}/landmarks.json`, {
        requireTorsoSockets: true,
        expectedAssetId: assetId,
      })).not.toThrow();

      // Missing torso socket must be rejected for modular bases.
      const missingWaist = structuredClone(landmarks);
      delete (missingWaist.sockets as Record<string, unknown>).Socket_Waist;
      expect(() => mod.validateLandmarksDoc(missingWaist, `${assetId}/landmarks.json`, {
        requireTorsoSockets: true,
      })).toThrow(/Socket_Waist/);

      // Modular base GLB with <= 64 skin joints, KHR_character, 52 ARKit POSITION-only morphs, _REGION_ID, and head_nrm.
      const makeModularGlb = (jointCount: number, withHeadNormal = true, withKhr = true) => ({
        nodes: Array.from({ length: jointCount }, (_, i) => ({ name: i === 0 ? 'hips' : `joint_${i}` })),
        skins: [{ name: 'ModularRig', joints: Array.from({ length: jointCount }, (_, i) => i) }],
        accessors: [{ count: 5200 }, { count: 12000 }, { count: 12000 }],
        bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 4096 }],
        images: [{ name: 'desktop_head_nrm', mimeType: 'image/ktx2', bufferView: 0 }],
        textures: [{ extensions: { KHR_texture_basisu: { source: 0 } } }],
        materials: [
          { name: 'Face', ...(withHeadNormal ? { normalTexture: { index: 0, scale: 1 } } : {}) },
          { name: 'Body' },
        ],
        meshes: [
          {
            name: 'Head',
            primitives: [{
              attributes: { POSITION: 0 },
              material: 0,
              targets: Array.from({ length: ARKIT_COUNT }, () => ({ POSITION: 0 })),
            }],
          },
          {
            name: 'Body',
            primitives: [{ attributes: { POSITION: 1, _REGION_ID: 2 }, material: 1 }],
          },
        ],
        extensionsUsed: withKhr ? ['KHR_texture_basisu', 'VRMC_vrm', 'KHR_character'] : ['KHR_texture_basisu', 'VRMC_vrm'],
        extensions: {
          VRMC_vrm: { humanoid: { humanBones: { hips: { node: 0 } } } },
          ...(withKhr ? {
            KHR_character: {
              specVersion: '1.0',
              skeleton: { root: 0, humanoid: { hips: 0 } },
            },
          } : {}),
        },
      });

      const validGlb = makeModularGlb(60, true, true);
      const stats = mod.validateModularBaseGlb(validGlb, `${assetId}_desktop.glb`, {
        tier: 'desktop',
        metadata: { headNormalStd255: 9.5 },
      });
      expect(stats.hasKhrCharacter).toBe(true);
      expect(stats.uniqueSkinJoints).toBe(60);
      expect(stats.hasHeadNormalMap).toBe(true);

      // Parity check across landmarks + GLB + modular-19 F3DT passes cleanly.
      expect(() => mod.validateBaseVertexCountParity({
        landmarks,
        glbByTier: { desktop: validGlb },
        f3dtByTier: { desktop: header },
        label: assetId,
        expectedAssetId: assetId,
        expectedBasisKind: 'modular-19',
      })).not.toThrow();

      // Negative checks: > 64 skin joints, missing KHR_character, missing head_nrm, flat headNormalStd255 < 6.
      expect(() => mod.validateModularBaseGlb(makeModularGlb(65, true, true))).toThrow(/64/);
      expect(() => mod.validateModularBaseGlb(makeModularGlb(60, true, false))).toThrow(/KHR_character/);
      expect(() => mod.validateModularBaseGlb(makeModularGlb(60, false, true))).toThrow(/head_nrm/);
      expect(() => mod.validateModularBaseGlb(validGlb, `${assetId}_desktop.glb`, {
        tier: 'desktop',
        metadata: { headNormalStd255: 0.95 },
      })).toThrow(/headNormalStd255/);
    }
  });
});
