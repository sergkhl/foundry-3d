/// <reference types="node" />
import { existsSync, readFileSync } from 'node:fs';
import { describe, expect, it, vi } from 'vitest';
import {
  Bone, BufferAttribute, BufferGeometry, DataArrayTexture, DataTexture, Float32BufferAttribute, Group, Matrix4, MeshStandardMaterial,
  MeshStandardNodeMaterial, NodeFrame, PerspectiveCamera, RenderTarget, Scene, Skeleton, SkinnedMesh, Texture,
  Uint16BufferAttribute, Vector3, WebGPURenderer, WGSLNodeBuilder, type Material, type Node,
} from 'three/webgpu';
import { lights, mrt, output, velocity } from 'three/tsl';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { ARKIT_COUNT, ARKIT_INDEX, ARKIT_NAMES } from '../arkitNames.ts';
import { TutorFaceDriver, createVisemeFrame, type VisemeId } from '../tutorFaceDriver.ts';
import {
  PortraitBustBinding, applyMorphAwareVelocityFix, bindPortraitBust, createDefaultArkitWrinkleTexture,
  decoupleZeroDeltaMorphs, type PortraitBindingHints, type PortraitSkinnedMesh,
} from '../portrait/index.ts';

function primitive(count: number, name = 'Skin', channels: number = ARKIT_COUNT, material: Material = new MeshStandardMaterial()) {
  const geometry = new BufferGeometry();
  const position = new Float32BufferAttribute(count * 3, 3);
  position.setX(1, 1).setY(2, 1);
  geometry.setAttribute('position', position);
  const normal = new Float32BufferAttribute(count * 3, 3);
  const weights = new Float32BufferAttribute(count * 4, 4);
  for (let i = 0; i < count; i++) {
    normal.setZ(i, 1);
    weights.setX(i, 1);
  }
  geometry.setIndex([0, 1, 2]);
  geometry.setAttribute('normal', normal);
  geometry.setAttribute('skinIndex', new Uint16BufferAttribute(count * 4, 4));
  geometry.setAttribute('skinWeight', weights);
  geometry.morphTargetsRelative = true;
  geometry.morphAttributes.position = ARKIT_NAMES.slice(0, channels).map(channel => {
    const target = new Float32BufferAttribute(count * 3, 3);
    target.name = channel;
    return target;
  });
  material.name = name;
  const mesh = new SkinnedMesh(geometry, material);
  mesh.name = name;
  mesh.bind(new Skeleton([new Bone()]));
  return mesh;
}

const hints: PortraitBindingHints = {
  id: 'realistic-female',
  skin: { material: 'Skin' },
  eyes: {
    interior: ['Eye_Interior_L', 'Eye_Interior_R'], cornea: ['Eye_Cornea_L', 'Eye_Cornea_R'],
    tearLine: 'Eye_TearLine', irisUvCenter: [0.5, 0.5], irisUvRadius: 0.19,
  },
  hair: { materials: [], threeAttribute: '_proxy_normal', bindAs: 'proxyNormal', shadowCasters: [] },
};

function fixture() {
  const scene = new Group(), leftEye = new Bone(), rightEye = new Bone();
  const skin = primitive(3910);
  skin.geometry.morphAttributes.position![ARKIT_INDEX.jawOpen]!.setZ(1, 0.4);
  const lower = primitive(301, 'Teeth_Gums_Lower'), tongue = primitive(189, 'Tongue');
  for (const m of [lower, tongue]) m.geometry.morphAttributes.position![ARKIT_INDEX.jawOpen]!.setY(1, -0.02);
  const empty = [
    primitive(385, 'Eye_Interior_L'), primitive(265, 'Eye_Cornea_L'),
    primitive(385, 'Eye_Interior_R'), primitive(265, 'Eye_Cornea_R'), primitive(301, 'Teeth_Gums_Upper'),
  ];
  empty[0]!.material.userData.gazeBone = 'leftEye';
  empty[2]!.material.userData.gazeBone = 'rightEye';
  scene.add(leftEye, rightEye, skin, lower, tongue, ...empty);
  const humanBones = { leftEye: { node: 0 }, rightEye: { node: 1 } };
  const gltf = { scene, nodes: [leftEye, rightEye], userData: { VRMC_vrm: { humanoid: { humanBones } } } };
  return { gltf, skin, lower, tongue, empty, leftEye, rightEye };
}

const options = {
  hints, id: hints.id, style: 'realistic', hairAlphaMode: 'mask',
  createEyeReflection: () => ({ texture: new Texture(), dispose() {} }),
} as const;

const baseline = new URL('../../../../scratch/verify/realistic_v2_baseline/realistic_female.glb', import.meta.url);
const rebaked = new URL('../../../../assets-library/tutors/realistic-female/realistic_female.glb', import.meta.url);

async function loadPortrait(file: URL) {
  // Keep the original sparse accessors and rig. Only KTX2 transcoding
  // requires a device, so substitute empty texture handles.
  const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).register(() => ({
    name: 'KHR_texture_basisu', loadTexture: async () => new Texture(),
  }));
  return loader.parseAsync(new Uint8Array(readFileSync(file)).buffer, '');
}

describe('zero-delta morph reclaim and portrait integration', () => {
  it('decouples only whole, all-zero primitives, including all normal and tangent targets in the decision', () => {
    const mesh = primitive(385), geometry = mesh.geometry;
    const last = geometry.morphAttributes.position![51]!;
    last.setZ(384, -1.1e-6);
    expect(decoupleZeroDeltaMorphs(mesh).reclaimedBytes).toBe(0);
    last.setZ(384, 0.9e-6);
    const normals = ARKIT_NAMES.map(() => new Float32BufferAttribute(385 * 3, 3));
    const tangents = ARKIT_NAMES.map(() => new Float32BufferAttribute(385 * 3, 3));
    Object.assign(geometry.morphAttributes, { normal: normals, tangent: tangents });
    normals[20]!.setX(10, 0.1);
    expect(decoupleZeroDeltaMorphs(mesh).reclaimed).toBe(false);
    normals[20]!.setX(10, 0);
    tangents[50]!.setY(384, -0.2);
    expect(decoupleZeroDeltaMorphs(mesh).reclaimed).toBe(false);
    tangents[50]!.setY(384, 0);
    expect(decoupleZeroDeltaMorphs(mesh)).toEqual({
      reclaimed: true, vertexCount: 385, morphCount: 52, reclaimedBytes: 385 * 52 * 16,
    });
    expect(geometry.morphAttributes).toEqual({});
    expect(mesh.morphTargetInfluences).toBeUndefined();
    expect(mesh.morphTargetDictionary).toBeUndefined();
    expect(decoupleZeroDeltaMorphs(mesh).reclaimed).toBe(false);
  });

  it('preserves absolute targets that collapse the mesh and removes rest-equivalent absolute targets', () => {
    const mesh = primitive(3, 'Skin', 1);
    mesh.geometry.morphTargetsRelative = false;
    expect(decoupleZeroDeltaMorphs(mesh).reclaimed).toBe(false);
    mesh.geometry.morphAttributes.position = [mesh.geometry.getAttribute('position').clone()];
    expect(decoupleZeroDeltaMorphs(mesh).reclaimedBytes).toBe(48);
  });

  it('reclaims 1,332,032 B before discovery and drives face frames, wrinkle controls, jaw and disposal', () => {
    const { gltf, skin, lower, tongue, empty, leftEye, rightEye } = fixture();
    const setWrinkleWeights = vi.fn(), setJawOpen = vi.fn();
    const attached = vi.spyOn(PortraitBustBinding.prototype, 'attachResource');
    const binding = bindPortraitBust(gltf, {
      ...options, onSkinMaterial: material => { Object.assign(material, { setWrinkleWeights, setJawOpen }); },
    });
    const wrinkle = attached.mock.calls.find(([resource]) => resource instanceof DataTexture)![0];
    attached.mockRestore();
    const release = vi.spyOn(wrinkle, 'dispose');
    expect([binding.reclaimedMorphMeshes, binding.reclaimedMorphVertices, binding.reclaimedMorphBytes])
      .toEqual([5, 1601, 1332032]);
    expect(binding.faceMeshes).toEqual([skin, lower, tongue]);
    expect(binding.targets.meshes).toEqual(binding.faceMeshes);
    expect(binding.primaryFaceMesh).toBe(skin);
    expect(skin.geometry.getAttribute('position').count).toBe(3910);
    for (const mesh of binding.faceMeshes) {
      expect(mesh.geometry.morphAttributes.position).toHaveLength(52);
      expect(mesh.morphTargetInfluences).toHaveLength(52);
      expect(mesh.morphTargetDictionary).toEqual(ARKIT_INDEX);
    }
    for (const mesh of empty) {
      expect(mesh.morphTargetInfluences).toBeUndefined();
      expect(mesh.geometry.morphAttributes).toEqual({});
    }
    expect(binding.targets.leftEye).toBe(leftEye);
    expect(binding.targets.rightEye).toBe(rightEye);
    expect(binding.poseNormalUpdaters).toHaveLength(1);
    expect(binding.morphVelocityTrackers).toHaveLength(3);
    const updater = binding.poseNormalUpdaters[0]!, tracker = binding.morphVelocityTrackers[0]!;
    const releaseTracker = vi.spyOn(tracker, 'dispose');
    skin.morphTargetInfluences![ARKIT_INDEX.jawOpen] = 0.5;
    skin.morphTargetInfluences![ARKIT_INDEX.mouthSmileLeft] = 0.8;
    expect(binding.updateDynamicFace()).toEqual({
      nasolabial: 0.8, glabella: 0, forehead: 0, crowsFeet: 0.4, jawOpen: 0.5,
    });
    expect(setWrinkleWeights).toHaveBeenCalledWith(0.8, 0, 0, 0.4);
    expect(setJawOpen).toHaveBeenCalledWith(0.5);
    const bias = binding.skinMaterials[0]!.uWrinkleAsymmetry.value;
    expect(bias.x).toBeCloseTo(0.4);
    expect(bias.w).toBeCloseTo(0.2);
    skin.morphTargetInfluences![ARKIT_INDEX.mouthSmileRight] = 0.8;
    binding.updateDynamicFace();
    expect(bias.x).toBe(0);
    expect(bias.w).toBe(0);
    expect(updater.updateCount).toBe(1);
    expect(skin.geometry.getAttribute('normal').getX(0)).toBeLessThan(0);
    tracker.updatePreviousMorphState();
    skin.morphTargetInfluences![ARKIT_INDEX.jawOpen] = 0.6;
    binding.updateDynamicFace({ epsilon: 0.2 });
    expect(updater.updateCount).toBe(1);
    expect(tracker.previousInfluences[ARKIT_INDEX.jawOpen]).toBe(0.5);
    binding.updateDynamicFace();
    expect(updater.updateCount).toBe(2);
    binding.dispose();
    binding.dispose();
    expect(release).toHaveBeenCalledOnce();
    expect(releaseTracker).toHaveBeenCalledOnce();
    expect(skin.geometry.getAttribute('normal').getX(0)).toBe(0);
  });

  it('keeps an opt-out, borrows a supplied wrinkle texture and validates every surviving ARKit face', () => {
    const { gltf, empty } = fixture();
    const baked = createDefaultArkitWrinkleTexture();
    const release = vi.spyOn(baked, 'dispose');
    const binding = bindPortraitBust(gltf, { ...options, reclaimZeroDeltaMorphs: false, wrinkleMap: baked });
    expect(binding.reclaimedMorphBytes).toBe(0);
    expect(binding.faceMeshes).toHaveLength(8);
    for (const mesh of empty) expect(mesh.geometry.morphAttributes.position).toHaveLength(52);
    const material = binding.skinMaterials[0]!;
    if ('wrinkleMap' in material) expect(material.wrinkleMap).toBe(baked);
    binding.dispose();
    expect(release).not.toHaveBeenCalled();
    baked.dispose();
    const invalid = fixture();
    delete invalid.lower.morphTargetDictionary!.jawOpen;
    expect(() => bindPortraitBust(invalid.gltf, options)).toThrow('Missing canonical tutor face channels');
  });

  it('counts shared geometry once, clears both nodes and works with a skin lacking expression setters', () => {
    const { gltf, skin, empty } = fixture();
    empty[2]!.geometry = empty[0]!.geometry;
    const binding = bindPortraitBust(gltf, {
      ...options, wrinkleMap: null,
      onSkinMaterial: material => { Object.assign(material, { setWrinkleWeights: undefined, setJawOpen: undefined }); },
    });
    try {
      expect(binding.reclaimedMorphMeshes).toBe(5);
      expect(binding.reclaimedMorphVertices).toBe(1601 - 385);
      expect(binding.reclaimedMorphBytes).toBe((1601 - 385) * 52 * 16);
      for (const mesh of empty) {
        expect(mesh.morphTargetInfluences).toBeUndefined();
        expect(mesh.morphTargetDictionary).toBeUndefined();
      }
      skin.morphTargetInfluences![ARKIT_INDEX.jawOpen] = 0.65;
      expect(binding.updateDynamicFace().jawOpen).toBe(0.65);
      expect(binding.poseNormalUpdaters[0]!.updateCount).toBe(1);
    } finally {
      binding.dispose();
    }
  });

  it('recognizes HairScalp outside the hints and keeps its root fade and tracker across alpha modes', () => {
    const { gltf } = fixture();
    const card = primitive(3, 'HairScalp', 0), shell = primitive(3, 'Scalp', 0);
    const coverage = new Float32BufferAttribute([1, 1, 1, 0, 1, 1, 1, 0.5, 1, 1, 1, 1], 4);
    card.material.vertexColors = true;
    card.geometry.setAttribute('color', coverage);
    card.geometry.setAttribute('_proxy_normal', card.geometry.getAttribute('normal'));
    gltf.scene.add(card, shell);
    const binding = bindPortraitBust(gltf, options);
    const original = card.material, opaque = shell.material;
    const tracker = applyMorphAwareVelocityFix(card, original);
    const release = vi.spyOn(original, 'dispose');
    try {
      expect(binding.hairCardMeshes).toEqual([card]);
      expect(original).toMatchObject({
        alphaMode: 'blend', alphaTest: 0, alphaToCoverage: false, transparent: true, depthWrite: false,
        premultipliedAlpha: true, forceSinglePass: true,
      });
      expect(original.vertexColors).toBe(true);
      binding.setHairAlphaMode('alphaHash');
      expect(card.material).toBe(original);
      expect(release).not.toHaveBeenCalled();
      expect(Object.hasOwn(original, 'setupPosition')).toBe(true);
      expect(applyMorphAwareVelocityFix(card, card.material)).toBe(tracker);
      expect(card.material).toMatchObject({
        alphaMode: 'blend', alphaHash: false, alphaTest: 0, transparent: true, depthWrite: false,
        premultipliedAlpha: true, forceSinglePass: true,
      });
      expect(card.material.vertexColors).toBe(true);
      expect(card.geometry.getAttribute('color')).toBe(coverage);
      expect(shell.material).toBe(opaque);
      expect(shell.material.alphaHash).toBe(false);
      expect(shell.material.alphaTest).toBe(0);
    } finally {
      binding.dispose();
    }
    expect(release).toHaveBeenCalledOnce();
    expect(Object.hasOwn(card.material, 'setupPosition')).toBe(false);
  });

  async function checkLipSeam(file: URL) {
    const gltf = await loadPortrait(file);
    const binding = bindPortraitBust(gltf, { ...options, hints: undefined });
    try {
      const head = binding.primaryFaceMesh, geometry = head.geometry;
      const position = geometry.getAttribute('position');
      const jaw = geometry.morphAttributes.position![ARKIT_INDEX.jawOpen]!;
      // Identify coincident upper and lower wet edges by relative jaw travel,
      // independently of the asset's vertex order or a hand-picked center.
      const seen = new Map<string, number>(), seam: [number, number][] = [];
      for (let i = 0; i < position.count; i++) {
        const key = [position.getX(i), position.getY(i), position.getZ(i)].join('/');
        const other = seen.get(key);
        if (other === undefined) seen.set(key, i);
        else if (Math.abs(jaw.getY(other) - jaw.getY(i)) > 0.015) {
          seam.push(jaw.getY(other) > jaw.getY(i) ? [other, i] : [i, other]);
        }
      }
      expect(seam.length).toBeGreaterThan(15);
      const driver = new TutorFaceDriver({ speechProfile: 'realistic-female/lam-int8' });
      gltf.scene.updateMatrixWorld(true);
      const offsetsMm = (id: VisemeId) => {
        driver.update({ dt: 0, speech: createVisemeFrame(id), reducedMotion: true });
        driver.applyToMeshes(binding.faceMeshes);
        return seam.map(([upper, lower]) => head.getVertexPosition(upper, new Vector3())
          .sub(head.getVertexPosition(lower, new Vector3())).multiplyScalar(1000));
      };
      // On the rebake a seal slides the lower wet edge behind the upper one.
      // Measure the signed opening separately from the inward travel of FF.
      const seal = offsetsMm('PP');
      expect(Math.max(...seal.map(v => v.y))).toBeLessThan(0.01);
      if (file === baseline) expect(Math.max(...seal.map(v => v.length()))).toBeLessThan(0.01);
      const ff = offsetsMm('FF'), ss = offsetsMm('SS'), ih = offsetsMm('ih');
      const eh = offsetsMm('E'), aa = offsetsMm('aa');
      for (let i = 0; i < seam.length; i++) {
        expect(ff[i]!.y).toBeGreaterThan(1);
        expect(ff[i]!.length()).toBeLessThan(8);
        expect(ff[i]!.y).toBeLessThan(ss[i]!.y);
        expect(ss[i]!.length()).toBeLessThan(8);
        expect(ih[i]!.y).toBeGreaterThan(ss[i]!.y + 0.1);
        expect(ih[i]!.length()).toBeLessThan(8.5);
        expect(eh[i]!.y).toBeGreaterThan(ih[i]!.y);
        expect(aa[i]!.y).toBeGreaterThan(eh[i]!.y + 2);
        expect(aa[i]!.y).toBeGreaterThan(7.5);
      }
      if (file === rebaked) {
        expect(Math.max(...ff.map(v => v.z))).toBeGreaterThan(4);
        expect(Math.max(...offsetsMm('TH').map(v => v.y))).toBeLessThan(8.5);
        // The tongue tip should appear in the opening, just behind the wet edges.
        const material = binding.oralMaterials.find(m => m.part === 'tongue');
        const tongue = binding.faceMeshes.find(mesh => mesh.material === material)!;
        const tip = new Vector3(0, 0, -Infinity), vertex = new Vector3();
        for (let i = 0; i < tongue.geometry.getAttribute('position').count; i++) {
          tongue.getVertexPosition(i, vertex);
          if (vertex.z > tip.z) tip.copy(vertex);
        }
        const [u, l] = seam.reduce((a, b) => position.getZ(a[0]) > position.getZ(b[0]) ? a : b);
        const upper = head.getVertexPosition(u, new Vector3()), lower = head.getVertexPosition(l, new Vector3());
        expect(tip.y).toBeGreaterThan(lower.y);
        expect(tip.y).toBeLessThan(upper.y);
        expect(tip.z).toBeGreaterThan(lower.z - 0.009);
        expect(tip.z).toBeLessThan(upper.z);
      }
    } finally {
      binding.dispose();
    }
  }

  it.skipIf(!existsSync(baseline))('seals PP and separates the syllables on the archived lip seam', () => checkLipSeam(baseline));
  it.skipIf(!existsSync(rebaked))('tucks FF and presents the TH tip between the rebaked lip edges', () => checkLipSeam(rebaked));

  it.skipIf(!existsSync(baseline))('decodes the archived meshopt GLB and retains gaze, hair coverage and all 12 deformers', async () => {
    const gltf = await loadPortrait(baseline);
    const byName = new Map<string, PortraitSkinnedMesh>();
    const binding = bindPortraitBust(gltf, {
      ...options, hints: undefined, prepareMesh: (mesh, raw) => { byName.set(raw.name, mesh); },
    });
    try {
      expect(binding.reclaimedMorphBytes).toBe(1_332_032);
      expect(binding.reclaimedMorphVertices).toBe(1_601);
      expect(binding.reclaimedMorphMeshes).toBe(5);
      for (const name of [...hints.eyes.interior, ...hints.eyes.cornea, 'Teeth_Gums_Upper']) {
        expect(byName.get(name)!.geometry.morphAttributes).toEqual({});
      }
      expect(binding.targets.leftEye).toBe(gltf.scene.getObjectByName('leftEye'));
      expect(binding.targets.rightEye).toBe(gltf.scene.getObjectByName('rightEye'));
      expect(binding.faceMeshes).toHaveLength(12);
      expect(binding.morphVelocityTrackers).toHaveLength(12);
      expect(binding.faceMeshes.every(m => m.geometry.morphAttributes.position?.length === 52)).toBe(true);
      const head = binding.primaryFaceMesh;
      expect(head.geometry.getAttribute('position').count).toBe(3910);
      head.morphTargetInfluences!.fill(0.5);
      binding.updateDynamicFace();
      expect(binding.poseNormalUpdaters[0]!.activeMorphVertices).toBe(2346);
      expect(head.geometry.getAttribute('normal').array.every(Number.isFinite)).toBe(true);
      const left = binding.targets.leftEye!.quaternion.clone(), right = binding.targets.rightEye!.quaternion.clone();
      const driver = new TutorFaceDriver();
      driver.setDebugOverride({ jawOpen: 0.7, mouthSmileLeft: 0.8 });
      driver.update({ dt: 0.3, gazeX: 0.6, gazeY: 0.5, reducedMotion: true });
      driver.applyToRig(binding.targets);
      expect(binding.updateDynamicFace().jawOpen).toBe(0.7);
      expect(binding.targets.leftEye!.quaternion.angleTo(left)).toBeGreaterThan(0.01);
      expect(binding.targets.rightEye!.quaternion.angleTo(right)).toBeGreaterThan(0.01);
      for (const mesh of binding.faceMeshes) expect(mesh.morphTargetInfluences![ARKIT_INDEX.jawOpen]).toBe(0.7);
      const scalp = byName.get('HairScalp')!;
      expect(binding.hairCardMeshes).toContain(scalp);
      expect(scalp.material.vertexColors).toBe(true);
      expect(scalp.geometry.getAttribute('color').itemSize).toBe(4);
      expect(scalp.geometry.getAttribute('proxyNormal')).toBe(scalp.geometry.getAttribute('_proxy_normal'));
      binding.setHairAlphaMode('alphaHash');
      expect(scalp.material).toMatchObject({ alphaHash: false, premultipliedAlpha: true, depthWrite: false });
      expect(scalp.material.vertexColors).toBe(true);
    } finally {
      binding.dispose();
    }
  });

  it.skipIf(!existsSync(rebaked))('binds Eye_Conjunctiva/Eye_Caruncle with castShadow=false and welds UV-seam lip normals on rebaked GLB', async () => {
    const gltf = await loadPortrait(rebaked);
    const byName = new Map<string, PortraitSkinnedMesh>();
    const binding = bindPortraitBust(gltf, {
      ...options, hints: undefined, prepareMesh: (mesh, raw) => { byName.set(raw.name, mesh); },
    });
    try {
      const conjunctiva = byName.get('Eye_Conjunctiva')!;
      const caruncle = byName.get('Eye_Caruncle')!;
      expect(conjunctiva.castShadow).toBe(false);
      expect(conjunctiva.receiveShadow).toBe(false);
      expect(caruncle.castShadow).toBe(false);
      expect(caruncle.receiveShadow).toBe(false);
      expect(binding.eyeMaterials.conjunctiva).toBe(conjunctiva.material);
      expect(binding.eyeMaterials.caruncle).toBe(caruncle.material);
      expect(binding.eyeMeshes.every(m => !m.castShadow)).toBe(true);
      const casters = binding.meshes.filter(mesh => mesh.castShadow);
      expect(casters).toEqual([...binding.skinMeshes, byName.get('HairCombed')]);
      expect(casters.every(mesh => !mesh.material.transparent && mesh.material.depthWrite)).toBe(true);
      expect(casters.reduce((sum, mesh) => sum + mesh.geometry.index!.count / 3, 0)).toBe(21836);

      // Verify coincident UV-seam lip vertices with identical morph deltas stay smoothly welded after posing.
      const head = binding.primaryFaceMesh;
      const pos = head.geometry.getAttribute('position');
      const norm = head.geometry.getAttribute('normal');
      const morphs = head.geometry.morphAttributes.position!;
      const seamPairs: [number, number][] = [];
      const seen = new Map<string, number[]>();
      for (let i = 0; i < pos.count; i++) {
        const key = `${Math.round(pos.getX(i) * 1e5)},${Math.round(pos.getY(i) * 1e5)},${Math.round(pos.getZ(i) * 1e5)}`;
        let list = seen.get(key);
        if (!list) { list = []; seen.set(key, list); }
        for (const prev of list) {
          const sameMorph = morphs.every(m =>
            Math.abs(m.getX(i) - m.getX(prev)) <= 1e-5
            && Math.abs(m.getY(i) - m.getY(prev)) <= 1e-5
            && Math.abs(m.getZ(i) - m.getZ(prev)) <= 1e-5,
          );
          if (sameMorph) seamPairs.push([prev, i]);
        }
        list.push(i);
      }
      expect(seamPairs.length).toBeGreaterThan(50);
      head.morphTargetInfluences![ARKIT_INDEX.jawOpen] = 0.6;
      head.morphTargetInfluences![ARKIT_INDEX.mouthSmileLeft] = 0.7;
      binding.updateDynamicFace();
      const na = new Vector3(), nb = new Vector3();
      for (const [a, b] of seamPairs) {
        na.fromBufferAttribute(norm, a);
        nb.fromBufferAttribute(norm, b);
        expect(na.angleTo(nb)).toBeLessThan(1e-4);
      }
    } finally {
      binding.dispose();
    }
  });
});

type UniformBinding = { name: string; node: { value: unknown; isArrayBufferNode?: boolean } };

/** Real r188 build products and node events omitted by @types/three. */
function buildGraph(mesh: PortraitSkinnedMesh, withVelocity: boolean) {
  const renderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement });
  Object.assign(renderer, { hasFeature: () => false, _bindings: { getSharedBindGroup: (g: unknown) => g } });
  if (withVelocity) {
    const target = new RenderTarget(8, 8, { count: 2 });
    target.textures[0]!.name = 'output';
    target.textures[1]!.name = 'velocity';
    renderer.setRenderTarget(target);
    renderer.setMRT(mrt({ output, velocity }));
  }
  const builder = new WGSLNodeBuilder(mesh, renderer) as WGSLNodeBuilder & {
    scene: Scene; lightsNode: ReturnType<typeof lights>; getUniformBufferLimit(): number;
    build(): void; vertexShader: string; fragmentShader: string;
    uniforms: { vertex: UniformBinding[] };
    updateBeforeNodes: Node[]; updateNodes: Node[]; updateAfterNodes: Node[];
  };
  const camera = new PerspectiveCamera(90, 1, 0.1, 10);
  camera.position.z = 2;
  camera.updateMatrixWorld();
  builder.camera = camera;
  builder.scene = new Scene();
  builder.lightsNode = lights([]);
  builder.getUniformBufferLimit = () => 65536;
  builder.build();
  const frame = new NodeFrame() as NodeFrame & { updateAfterNode(node: Node): void };
  Object.assign(frame, { camera, object: mesh, material: mesh.material, renderer, scene: builder.scene });
  const uniforms = builder.uniforms.vertex.map(u => u.node);
  const arrayUniforms = uniforms.filter(u => u.isArrayBufferNode).map(u => u.value as Float32Array);
  return {
    vertex: builder.vertexShader, fragment: builder.fragmentShader, camera,
    held: builder.uniforms.vertex.find(u => u.name === 'portraitPoseHeld')?.node,
    history: uniforms.find(u => u.value instanceof DataTexture && u.value.name === 'Previous morph influences')?.value as DataTexture | undefined,
    morph: uniforms.find(u => u.value instanceof DataArrayTexture)?.value as DataArrayTexture | undefined,
    weights: arrayUniforms[0],
    previousWeights: arrayUniforms[1],
    draw(id: number) {
      frame.frameId = id;
      frame.renderId++;
      for (const node of builder.updateBeforeNodes) frame.updateBeforeNode(node);
      for (const node of builder.updateNodes) frame.updateNode(node);
      for (const node of builder.updateAfterNodes) frame.updateAfterNode(node);
    },
  };
}

describe('r188 morph-aware velocity', () => {
  it('pairs with Three.js r188 native morph velocity in one loop, guards held poses, and allocates zero extra morph textures', () => {
    const material = new MeshStandardNodeMaterial(), original = material.setupPosition;
    const mesh = primitive(3, 'Skin', 52, material);
    const stock = buildGraph(mesh, true);
    expect(stock.vertex).not.toContain('portraitPoseHeld');
    expect(stock.vertex).not.toContain('positionPrevious = varyings.positionLocal');
    const tracker = applyMorphAwareVelocityFix(mesh, material);
    expect(applyMorphAwareVelocityFix(mesh, material)).toBe(tracker);
    const beauty = buildGraph(mesh, false);
    expect(beauty.history).toBeUndefined();
    expect(beauty.held).toBeUndefined();
    expect(beauty.vertex).not.toContain('positionPrevious');
    expect(beauty.vertex.match(/i < 52/g)).toHaveLength(1);
    const fixed = buildGraph(mesh, true);
    expect(fixed.vertex).toContain('portraitPoseHeld');
    expect(fixed.vertex.lastIndexOf('positionPrevious = varyings.positionLocal')).toBeGreaterThan(
      fixed.vertex.lastIndexOf('skinWeight.x'),
    );
    expect(fixed.morph).toBe(stock.morph);
    expect(fixed.history).toBeUndefined();
    expect(fixed.previousWeights).toBeInstanceOf(Float32Array);
    expect(fixed.vertex.match(/texture_2d_array<f32>/g)).toHaveLength(1);
    // r188 computes current and previous morph deltas inside a single morph loop.
    expect(fixed.vertex.match(/i < 52/g)).toHaveLength(1);
    expect(fixed.vertex).toMatch(/positionPrevious = .*skinWeight\.x/);
    expect(fixed.vertex).toMatch(/positionLocal = .*skinWeight\.x/);
    expect(fixed.fragment).toContain('vec4<f32>( positionPrevious, 1.0 )');
    expect(fixed.fragment).toMatch(/\.xy \/ .* - .*\.xy \//);
    tracker.dispose();
    tracker.dispose();
    expect(material.setupPosition).toBe(original);
    expect(buildGraph(mesh, true).held).toBeUndefined();
    mesh.geometry.dispose();
  });

  it('shares sparse positions with depth and retains the last rendered velocity pose across tier changes', () => {
    const { gltf, skin, lower } = fixture();
    const binding = bindPortraitBust(gltf, options);
    const jaw = ARKIT_INDEX.jawOpen;
    const current = skin.geometry.getAttribute('portraitCurrent') as BufferAttribute;
    const prior = skin.geometry.getAttribute('portraitPrevious') as BufferAttribute;
    const targets = skin.geometry.morphAttributes.position;
    try {
      const standard = buildGraph(skin, false), ultra = buildGraph(skin, true);
      expect(standard.vertex).toContain('portraitCurrent');
      expect(standard.vertex).not.toContain('portraitPrevious');
      expect(ultra.vertex).toContain('portraitPrevious');
      expect(ultra.vertex).toContain('skinWeight');
      expect(ultra.morph).toBeUndefined();
      expect(buildGraph(lower, true).morph).toBeUndefined();
      expect(skin.geometry.morphAttributes.position).toBe(targets);
      expect(skin.geometry.getAttribute('position').getZ(1)).toBe(0);

      const pose = skin.morphTargetInfluences!;
      pose[jaw] = 0.5;
      standard.draw(11);
      expect(current.getZ(1)).toBeCloseTo(0.2);
      pose[jaw] = 0.25;
      ultra.draw(12);
      expect(current.getZ(1)).toBeCloseTo(0.1);
      expect(prior.getZ(1)).toBe(current.getZ(1));
      const previousVersion = prior.version;
      ultra.draw(12);
      expect(prior.version).toBe(previousVersion);
      pose[jaw] = 0.875;
      standard.draw(13);
      expect(current.getZ(1)).toBeCloseTo(0.35);
      pose[jaw] = 0.75;
      ultra.draw(14);
      expect(current.getZ(1)).toBeCloseTo(0.3);
      expect(prior.getZ(1)).toBeCloseTo(0.1);
      const version = current.version;
      ultra.draw(15);
      expect(ultra.held?.value).toBe(true);
      expect(current.version).toBe(version);
      expect(prior.getZ(1)).toBe(current.getZ(1));
      // Smaller than the threshold for rebuilding the CPU normal frames.
      pose[jaw] = 0.75001;
      ultra.draw(16);
      expect(current.getZ(1)).toBeGreaterThan(prior.getZ(1));
      pose[jaw] = 0;
      standard.draw(17);
      expect(current.getZ(1)).toBe(0);
    } finally {
      binding.dispose();
    }
    expect(skin.geometry.hasAttribute('portraitCurrent')).toBe(false);
    expect(skin.geometry.hasAttribute('portraitPrevious')).toBe(false);
  });

  it('keeps shared geometry and non-position morphs on native Three blending', () => {
    const { gltf, skin, lower, tongue } = fixture();
    gltf.scene.add(skin.clone());
    lower.geometry.morphTargetsRelative = false;
    tongue.geometry.morphAttributes.normal = tongue.geometry.morphAttributes.position;
    const binding = bindPortraitBust(gltf, options);
    try {
      for (const mesh of [skin, lower, tongue]) {
        expect(mesh.geometry.hasAttribute('portraitCurrent')).toBe(false);
        expect(mesh.geometry.hasAttribute('portraitPrevious')).toBe(false);
      }
    } finally {
      binding.dispose();
    }
  });

  it('prepares once per renderer frame, including manual preparation and repeated velocity draws', () => {
    const { gltf, skin } = fixture(), binding = bindPortraitBust(gltf, options);
    try {
      const tracker = binding.morphVelocityTrackers[0]!;
      const prepare = vi.spyOn(tracker, 'prepareFrame');
      const capture = vi.spyOn(tracker, 'updatePreviousMorphState');
      const graph = buildGraph(skin, true);
      skin.morphTargetInfluences![ARKIT_INDEX.jawOpen] = 0.5;
      binding.updateDynamicFace();
      binding.updateDynamicFace();
      expect(prepare).not.toHaveBeenCalled();
      graph.draw(21);
      graph.draw(21);
      expect(prepare).toHaveBeenCalledExactlyOnceWith(21);
      expect(capture).toHaveBeenCalledOnce();
      tracker.prepareFrame(22);
      graph.draw(22);
      graph.draw(22);
      expect(prepare).toHaveBeenCalledTimes(2);
      expect(capture).toHaveBeenCalledTimes(2);
      expect(tracker.previousInfluences[ARKIT_INDEX.jawOpen]).toBe(0.5);
    } finally {
      binding.dispose();
    }
  });

  it('gives zero held NDC velocity and correct signed morph and bone motion using the live r188 graph inputs', () => {
    const mesh = primitive(3, 'Tongue', 2);
    const targets = mesh.geometry.morphAttributes.position!;
    targets[0]!.setX(0, 0.5);
    targets[1]!.setY(0, 0.25);
    const tracker = applyMorphAwareVelocityFix(mesh, mesh.material);
    const graph = buildGraph(mesh, true);
    const atlas = graph.morph!.image.data as Float32Array;
    const pose = mesh.morphTargetInfluences!;
    // The first vertex has bone weight 1 and rest xyz = 0. Read the actual
    // texture layers, padded Three uniform buffers and current/previous bones.
    function motion(id: number) {
      graph.draw(id);
      const current = new Vector3(), previous = new Vector3();
      for (let i = 0; i < targets.length; i++) {
        const delta = new Vector3().fromArray(atlas, i * 3 * 4);
        current.addScaledVector(delta, graph.weights![i * 4]!);
        previous.addScaledVector(delta, graph.previousWeights![i * 4]!);
      }
      current.applyMatrix4(new Matrix4().fromArray(mesh.skeleton.boneMatrices!)).project(graph.camera);
      previous.applyMatrix4(new Matrix4().fromArray(mesh.skeleton.previousBoneMatrices!)).project(graph.camera);
      return current.sub(previous);
    }
    pose[0] = 0.75;
    pose[1] = 0.25;
    expect(motion(1).length()).toBe(0);
    expect(graph.held!.value).toBe(true);
    expect(motion(2).length()).toBe(0);
    expect(graph.held!.value).toBe(true);
    pose[0] = 0.25;
    pose[1] = 0.75;
    const moving = motion(3);
    expect(graph.held!.value).toBe(false);
    expect(moving.x).toBeCloseTo(-0.125, 7);
    expect(moving.y).toBeCloseTo(0.0625, 7);
    expect(motion(3)).toEqual(moving);
    expect(graph.held!.value).toBe(false);
    expect(motion(4).length()).toBe(0);
    expect(graph.held!.value).toBe(true);
    const bone = mesh.skeleton.bones[0]!;
    bone.position.x = 0.25;
    bone.updateMatrixWorld(true);
    expect(motion(5).x).toBeCloseTo(0.125, 7);
    expect(graph.held!.value).toBe(false);
    expect(motion(6).length()).toBe(0);
    expect(graph.held!.value).toBe(true);
    pose.fill(0);
    expect(motion(7).y).toBeCloseTo(-0.09375, 7);
    expect(motion(8).length()).toBe(0);
    tracker.dispose();
    expect(Object.hasOwn(mesh.material, 'setupPosition')).toBe(false);
    mesh.geometry.dispose();
  });

  it('ignores unused joints but preserves small genuine changes to active bones and expressions', () => {
    const mesh = primitive(3, 'Skin', 2, new MeshStandardNodeMaterial());
    const head = new Bone(), eye = new Bone();
    mesh.bind(new Skeleton([head, eye]));
    mesh.geometry.getAttribute('skinIndex').setY(0, 1); // zero weight
    const tracker = applyMorphAwareVelocityFix(mesh, mesh.material);
    const graph = buildGraph(mesh, true);
    mesh.morphTargetInfluences![1] = 0.85;
    graph.draw(1);
    eye.rotation.x = 0.3;
    eye.updateMatrixWorld();
    graph.draw(2);
    expect(graph.held!.value).toBe(true);
    head.position.z = 1e-7;
    head.updateMatrixWorld();
    graph.draw(3);
    expect(graph.held!.value).toBe(false);
    mesh.morphTargetInfluences![1] = 0.850001;
    graph.draw(4);
    expect(graph.held!.value).toBe(false);
    graph.draw(5);
    expect(graph.held!.value).toBe(true);
    tracker.dispose();
    mesh.geometry.dispose();
  });

  it('keeps bone-only gaze velocity after reclaim without allocating either morph texture', () => {
    const mesh = primitive(3, 'Eye_Interior_L');
    expect(decoupleZeroDeltaMorphs(mesh).reclaimed).toBe(true);
    const tracker = applyMorphAwareVelocityFix(mesh, mesh.material);
    const graph = buildGraph(mesh, true);
    expect(graph.morph).toBeUndefined();
    expect(graph.history).toBeUndefined();
    expect(graph.vertex).not.toContain('texture_2d_array');
    graph.draw(1);
    graph.draw(2);
    expect(graph.held!.value).toBe(true);
    const eye = mesh.skeleton.bones[0]!;
    eye.rotation.y = 0.16;
    eye.updateMatrixWorld();
    graph.draw(3);
    expect(graph.held!.value).toBe(false);
    expect(mesh.skeleton.boneMatrices).not.toEqual(mesh.skeleton.previousBoneMatrices);
    graph.draw(4);
    expect(graph.held!.value).toBe(true);
    tracker.dispose();
    mesh.geometry.dispose();
  });

  it('retains spring-only motion across a shared depth draw, reweighting and repeated draws in the same frame', () => {
    const mesh = primitive(3, 'HairCombed', 0, new MeshStandardNodeMaterial());
    const depth = primitive(3, 'HeadDepth', 0, new MeshStandardNodeMaterial());
    mesh.geometry.morphAttributes = depth.geometry.morphAttributes = {};
    const head = new Bone(), shoulder = new Bone();
    const skeleton = new Skeleton([head, shoulder]);
    mesh.bind(skeleton);
    depth.bind(skeleton);
    const index = mesh.geometry.getAttribute('skinIndex'), weights = mesh.geometry.getAttribute('skinWeight');
    index.setW(2, 1);
    const tracker = applyMorphAwareVelocityFix(mesh, mesh.material);
    const graph = buildGraph(mesh, true), prepass = buildGraph(depth, false);
    try {
      graph.draw(1);
      expect(graph.held!.value).toBe(true);
      const before = skeleton.boneMatrices!.slice();
      // The spring starts influencing the last vertex after the first pose.
      weights.setXYZW(2, 0.92, 0, 0, 0.08);
      weights.needsUpdate = true;
      shoulder.rotation.x = 0.09;
      shoulder.updateMatrixWorld();
      prepass.draw(2);
      for (let pass = 0; pass < 2; pass++) {
        graph.draw(2);
        expect(graph.held!.value).toBe(false);
        expect(skeleton.previousBoneMatrices).toEqual(before);
        expect(skeleton.boneMatrices!.slice(0, 16)).toEqual(before.slice(0, 16));
        expect(skeleton.boneMatrices!.slice(16)).not.toEqual(before.slice(16));
      }
      graph.draw(3);
      expect(graph.held!.value).toBe(true);
      expect(skeleton.previousBoneMatrices).toEqual(skeleton.boneMatrices);
      expect(graph.history).toBeUndefined();
    } finally {
      tracker.dispose();
      mesh.geometry.dispose();
      depth.geometry.dispose();
      skeleton.dispose();
    }
  });

  it('keeps independent histories on shared materials and restores the hook only after the last tracker', () => {
    const material = new MeshStandardNodeMaterial();
    const setup = material.setupPosition;
    const a = primitive(3, 'Skin', 2, material), b = primitive(3, 'Skin', 2, material);
    const first = applyMorphAwareVelocityFix(a, material), second = applyMorphAwareVelocityFix(b, material);
    const one = buildGraph(a, true), two = buildGraph(b, true);
    a.morphTargetInfluences![0] = 0.25;
    b.morphTargetInfluences![0] = 0.75;
    one.draw(1);
    two.draw(1);
    expect(first.previousInfluences[0]).toBe(0.25);
    expect(second.previousInfluences[0]).toBe(0.75);
    first.dispose();
    expect(material.setupPosition).not.toBe(setup);
    expect(buildGraph(a, true).held).toBeUndefined();
    expect(buildGraph(b, true).held).toBeDefined();
    second.dispose();
    expect(material.setupPosition).toBe(setup);
    a.geometry.dispose();
    b.geometry.dispose();
  });
});
