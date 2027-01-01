import { assert, describe, expect, it, vi } from 'vitest';
import {
  AttachedBindMode, Bone, BufferGeometry, Color, CompressedArrayTexture, CompressedTexture,
  DetachedBindMode, DoubleSide, Float32BufferAttribute, Group, Int8BufferAttribute,
  InterleavedBuffer, InterleavedBufferAttribute, Matrix4, Mesh, MeshStandardMaterial,
  NodeFrame, PerspectiveCamera, Quaternion, RGBA_ASTC_4x4_Format, RenderTarget, Scene, Skeleton,
  SkinnedMesh, SRGBColorSpace, Texture, Uint8BufferAttribute, Uint16BufferAttribute, Vector3,
  WGSLNodeBuilder, WebGPURenderer, type Node,
} from 'three/webgpu';
import { lights, mrt, output, velocity } from 'three/tsl';
import * as runtimeExports from '../index.ts';
import {
  ARKIT_COUNT, ARKIT_NAMES, AvatarLiveRig, AvatarMaterial, AvatarProportionSolver, AvatarTraitApplier,
  CANONICAL_F3DT_SOCKETS, CANONICAL_TRAIT_IDS, CageProjector, DEFAULT_AVATAR_RECIPE,
  MODULAR_BODY_TRAIT_IDS, MODULAR_TRAIT_IDS, VrmCoreSolver, applyMorphAwareVelocityFix, bakeAvatar,
  createAvatarMaterial, parseTraitBasis, serializeTraitBasis, updateCompressedArrayLayer,
  type AvatarRecipe, type AvatarTraitEntry,
} from '../index.ts';

function skeletonOf(...names: string[]) {
  const bones = names.map(name => Object.assign(new Bone(), { name }));
  for (const child of bones.slice(1)) bones[0]!.add(child);
  return new Skeleton(bones);
}

function skin(skeleton: Skeleton, triangles = 1, head = false) {
  const g = new BufferGeometry();
  const n = triangles * 3;
  const p = new Float32BufferAttribute(n * 3, 3);
  const weights = new Uint8BufferAttribute(n * 4, 4, true);
  const uv = new InterleavedBufferAttribute(new InterleavedBuffer(new Float32Array(n * 3), 3), 2, 1);
  for (let i = 0; i < n; i++) {
    const x = Number(i % 3 === 1), y = Number(i % 3 === 2);
    p.setXYZ(i, Math.floor(i / 3) * 2 + x, y, 0);
    uv.setXY(i, x, y);
    weights.setX(i, 1);
  }
  g.setAttribute('position', p);
  g.setAttribute('uv', uv);
  g.setAttribute('skinWeight', weights);
  g.setAttribute('skinIndex', new Uint16BufferAttribute(n * 4, 4));
  g.setIndex(Array.from({ length: n }, (_, i) => i));
  if (head) {
    g.morphTargetsRelative = true;
    g.morphAttributes.position = ARKIT_NAMES.map(name => Object.assign(new Float32BufferAttribute(n * 3, 3), { name }));
  }
  const mesh = new SkinnedMesh(g, new MeshStandardMaterial());
  mesh.bind(skeleton, new Matrix4());
  return mesh;
}

function fixture() {
  const skeleton = skeletonOf('hips', 'leftUpperArm');
  const body = skin(skeleton, 3);
  body.geometry.setAttribute('_region_id', new Uint8BufferAttribute([31, 31, 31, 0, 0, 0, 2, 2, 2], 1));
  const head = skin(skeleton, 1, true);
  return { skeleton, body, head };
}

function ktx(seed: number, size = 4) {
  return new CompressedTexture([{
    width: size, height: size, data: new Uint8Array(size * size).fill(seed),
  }], size, size, RGBA_ASTC_4x4_Format);
}

describe('shared skeleton live edits', () => {
  it('binds 10 parts without changing the palette, combines overlapping masks and clears bit 31', () => {
    const { skeleton, body, head } = fixture();
    const inverses = skeleton.boneInverses.map(m => m.clone());
    const rig = new AvatarLiveRig(skeleton);
    rig.mount('head', head);
    for (let i = 0; i < 8; i++) {
      const garment = skin(skeletonOf('leftUpperArm'));
      const source = garment.geometry;
      garment.bindMode = DetachedBindMode;
      rig.mount('slot' + i, garment, { hideRegionMask: i < 2 ? 1 : 0 });
      expect(garment.skeleton).toBe(skeleton);
      expect(garment.bindMode).toBe(AttachedBindMode);
      expect(garment.geometry.getAttribute('skinIndex').getX(0)).toBe(1);
      expect(source.getAttribute('skinIndex').getX(0)).toBe(0);
    }
    rig.mount('body', body);
    expect(rig.parts.size).toBe(10);
    expect(skeleton.boneInverses).toEqual(inverses);
    expect(body.material).toBeInstanceOf(AvatarMaterial);
    const material = body.material;
    assert.instanceOf(material, AvatarMaterial);
    const version = material.version;
    rig.setRegionHidden(31, true);
    expect(material.uHideRegionMask.value).toBe(0x80000001);
    rig.unmount('slot0');
    expect(rig.hideRegionMask).toBe(0x80000001);
    rig.mount('slot1', skin(skeleton));
    expect(rig.hideRegionMask).toBe(0x80000000);
    rig.setRegionHidden(31, false);
    expect(material.uHideRegionMask.value).toBe(0);
    expect(material.version).toBe(version);
    expect(() => rig.setRegionHidden(32, true)).toThrow(/Region/);
    expect(() => rig.mount('boots', body)).toThrow(/two slots/);
  });

  it('keeps a rigid prop socket-local and out of the joint palette', () => {
    const skeleton = skeletonOf('hips', 'head');
    const socket = Object.assign(new Group(), { name: 'Socket_Forehead' });
    skeleton.bones[1]!.add(socket);
    const rig = new AvatarLiveRig(skeleton);
    const goggles = new Mesh();
    goggles.position.z = 0.1;
    rig.mountSocket('Socket_Forehead', goggles);
    expect(goggles.parent).toBe(socket);
    expect(goggles.position.z).toBe(0.1);
    expect(skeleton.bones).toHaveLength(2);
    expect(() => rig.mountSocket('Socket_Forehead', skin(skeleton))).toThrow(/rigid/);
    expect(() => rig.mountSocket('Socket_Forehead', rig.root)).toThrow(/Cyclic/);
    expect(() => rig.mountSocket('head', new Group())).toThrow(/Socket/);
    expect(() => new AvatarLiveRig(skeletonOf('hips', 'Socket_Hip'))).toThrow(/outside/);
  });

  it('uses bind-space residuals before a rest-pose rotation on every sculpt without drift', () => {
    const { skeleton, body, head } = fixture();
    const jacket = skin(skeletonOf('leftUpperArm'));
    const original = jacket.geometry;
    const source = original.getAttribute('position').array as Float32Array;
    const cage = new CageProjector({
      count: 3, triangleIndices: new Uint32Array(3), normalOffsets: new Float32Array(3),
      barycentric: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]),
    }, source, [0, 1, 2], source);
    const sourceToRest = { leftUpperArm: new Matrix4().makeRotationZ(Math.PI / 2) };
    const wrong = new AvatarLiveRig(skeleton);
    expect(() => wrong.mount('jacket', skin(skeleton, 2), { cage })).toThrow(/vertex counts/);
    const rig = new AvatarLiveRig(skeleton);
    rig.mount('body', body);
    rig.mount('head', head);
    rig.mount('jacket', jacket, { cage, sourceToRest });
    const pos = jacket.geometry.getAttribute('position');
    expect(pos.getY(1)).toBeCloseTo(1);
    const moved = source.map((n, i) => n + Number(i % 3 === 0));
    rig.reproject(moved);
    rig.reproject(moved);
    expect(pos.getY(1)).toBeCloseTo(2);
    expect(pos.getX(2)).toBeCloseTo(-1);
    expect(source[3]).toBe(1);
    const result = rig.commit();
    expect(result.bodyWearables.geometry.getAttribute('position').getY(10)).toBeCloseTo(2);
    rig.resumeEditing();
    rig.unmount('jacket');
    expect(jacket.geometry).toBe(original);
    rig.mount('jacket', jacket, { cage, sourceToRest });
    expect(jacket.geometry.getAttribute('position').getY(1)).toBeCloseTo(1);
  });

  it('restores original masks, binding and geometry when leaving the editor', () => {
    const { skeleton, body, head } = fixture();
    const material = createAvatarMaterial();
    material.uHideRegionMask.value = 5;
    const model = new SkinnedMesh(body.geometry, material);
    model.bind(skeleton, new Matrix4());
    const coat = skin(skeletonOf('leftUpperArm'));
    const oldSkin = coat.skeleton, oldGeometry = coat.geometry, oldMaterial = coat.material;
    coat.bindMode = DetachedBindMode;
    const rig = new AvatarLiveRig(skeleton);
    rig.mount('body', model);
    rig.mount('head', head);
    rig.mount('coat', coat, { hideRegionMask: 1, textures: { map: ktx(3) } });
    const dispose = vi.spyOn(coat.geometry, 'dispose');
    expect(material.uHideRegionMask.value).toBe(1);
    expect(coat.geometry.getAttribute('skinIndex').getX(2)).toBe(1);
    const baked = rig.commit();
    rig.dispose();
    rig.dispose();
    expect(baked.group.parent).toBeNull();
    expect(rig.parts.size).toBe(0);
    expect(material.uHideRegionMask.value).toBe(5);
    expect(coat.skeleton).toBe(oldSkin);
    expect(coat.geometry).toBe(oldGeometry);
    expect(coat.material).toBe(oldMaterial);
    expect(coat.bindMode).toBe(DetachedBindMode);
    expect(dispose).toHaveBeenCalledOnce();
  });

  it('keeps the previous slot intact if the replacement is invalid', () => {
    const { skeleton } = fixture();
    const rig = new AvatarLiveRig(skeleton);
    const coat = skin(skeleton);
    rig.mount('coat', coat);
    expect(() => rig.mount('coat', skin(skeletonOf('unknown')))).toThrow(/Unmapped/);
    expect(rig.parts.get('coat')?.mesh).toBe(coat);
    expect(coat.parent).toBe(rig.root);
    expect(() => rig.commit()).toThrow(/body and head/);
    const invalid = skin(skeleton);
    invalid.geometry.setAttribute('_region_id', new Uint8BufferAttribute([32, 0, 1], 1));
    expect(() => rig.mount('coat', invalid)).toThrow(/Region/);
  });
});

describe('bake-on-commit', () => {
  it('unions exact IDs on reordered topology, compacts attributes, and preserves Head influences', () => {
    const { skeleton, body, head } = fixture();
    const coat = skin(skeletonOf('leftUpperArm'));
    coat.bindMatrix.makeTranslation(0, 0, 0.2);
    coat.geometry.setIndex(null);
    coat.geometry.setAttribute('_ink', new Int8BufferAttribute([127, 127, 127], 1, true));
    coat.geometry.setAttribute('color', new Uint8BufferAttribute([255, 0, 0, 0, 255, 0, 0, 0, 255], 3, true));
    const gloves = skin(skeleton);
    body.geometry.addGroup(0, 3, 0);
    head.morphTargetInfluences![0] = 0.75;
    const result = bakeAvatar({
      body, head, sourceTriangleIds: new Uint32Array([8, 5, 3]),
      wearables: [
        { mesh: coat, deleteGroup: { source_triangles: 10, triangle_indices: [5, 8] } },
        { mesh: gloves, deleteGroup: new Set([8]) },
      ],
    });
    expect(result.group.children).toEqual([result.bodyWearables, result.head]);
    expect(result.group.children.map(m => m.name)).toEqual(['Body_Wearables', 'Head']);
    expect(result.prunedTriangles).toBe(2);
    const mesh = result.bodyWearables, g = mesh.geometry;
    expect(mesh.skeleton).toBe(skeleton);
    expect(result.head.skeleton).toBe(skeleton);
    expect(result.head.geometry).toBe(head.geometry);
    expect(result.head.morphTargetInfluences![0]).toBe(0.75);
    result.head.morphTargetInfluences![0] = 0;
    expect(head.morphTargetInfluences![0]).toBe(0.75);
    expect(mesh.material.maskNode).toBeNull();
    expect(g.groups).toHaveLength(0);
    expect(g.morphAttributes).toEqual({});
    expect(g.index!.count).toBe(9);
    expect(g.getAttribute('position').count).toBe(9);
    expect(g.getAttribute('position').getX(0)).toBe(4);
    expect(g.getAttribute('position').getZ(4)).toBeCloseTo(0.2);
    expect(g.getAttribute('uv').getX(4)).toBe(1);
    expect(g.getAttribute('skinIndex').getX(4)).toBe(1);
    expect(g.getAttribute('skinWeight').getX(4)).toBe(1);
    expect(g.getAttribute('_ink').getX(4)).toBe(1);
    expect(g.getAttribute('color').getW(4)).toBe(1);
    expect(g.getAttribute('color').getX(0)).toBe(1);
    expect(g.hasAttribute('_region_id')).toBe(false);
    expect([...g.getAttribute('aSlotLayer').array]).toEqual([0, 0, 0, 1, 1, 1, 2, 2, 2]);
    expect(body.geometry.index!.count).toBe(9);
    expect(body.geometry.groups).toHaveLength(1);
    expect(coat.geometry.index).toBeNull();
  });

  it('keeps manual hides independent of precise garment deletion and coarse preview flags', () => {
    const { skeleton, body, head } = fixture();
    const rig = new AvatarLiveRig(skeleton);
    rig.mount('body', body);
    rig.mount('head', head);
    rig.mount('coat', skin(skeleton), { hideRegionMask: 1, deleteGroup: [2] });
    rig.setRegionHidden(31, true);
    const result = rig.commit();
    expect(result.prunedTriangles).toBe(2);
    expect(result.bodyWearables.geometry.getAttribute('position').getX(0)).toBe(2);
    expect(body.visible).toBe(false);
    expect(head.visible).toBe(false);
    expect(result.group.parent).toBe(rig.root);
    expect(() => rig.commit({ sourceTriangleIds: [4] })).toThrow(/source ID/);
    expect(result.group.parent).toBe(rig.root);
    rig.setRegionHidden(31, false);
    expect(body.visible).toBe(true);
    expect(head.visible).toBe(true);
    expect(result.group.parent).toBeNull();
  });

  it('preserves the live palette, packs each map by layer, and disposes only owned resources once', () => {
    const { skeleton, body, head } = fixture();
    const rig = new AvatarLiveRig(skeleton);
    body.material.map = ktx(5);
    const coat = skin(skeleton);
    const tintMaskMap = ktx(12);
    rig.mount('body', body);
    rig.mount('head', head);
    rig.mount('coat', coat, { textures: { map: ktx(31), normalMap: ktx(41), ormMap: ktx(51), tintMaskMap } });
    const dye = coat.material;
    assert.instanceOf(dye, AvatarMaterial);
    expect(dye.tintMaskMap).toBe(tintMaskMap);
    dye.uTintG.value.set(0xff7a3d);
    dye.uTintStrength.value = 0.625;
    const result = rig.commit();
    const mat = result.bodyWearables.material;
    expect(mat.uTintG.value).toEqual(new Color(0xff7a3d));
    expect(mat.uTintStrength.value).toBe(0.625);
    const { map, normalMap, ormMap } = result.textures;
    for (const array of [map, normalMap, ormMap, result.textures.tintMaskMap]) {
      expect(array).toBeInstanceOf(CompressedArrayTexture);
      expect(array!.image.depth).toBe(2);
    }
    expect(map!.mipmaps[0]!.data[0]).toBe(5);
    expect(map!.mipmaps[0]!.data[16]).toBe(31);
    map!.clearLayerUpdates();
    updateCompressedArrayLayer(map!, 1, ktx(74));
    expect(map!.layerUpdates).toEqual(new Set([1]));
    const release = vi.spyOn(map!, 'dispose');
    const original = vi.spyOn(tintMaskMap, 'dispose');
    const sharedHead = vi.spyOn(head.geometry, 'dispose');
    rig.resumeEditing();
    result.dispose();
    expect(release).toHaveBeenCalledTimes(1);
    expect(original).not.toHaveBeenCalled();
    expect(sharedHead).not.toHaveBeenCalled();
  });

  it('rejects invalid triangle correspondence and mixed sizes across different map roles', () => {
    const { body, head } = fixture();
    const deleteGroup = { source_triangles: 8, triangle_indices: [3] };
    for (const sourceTriangleIds of [[0, -1, 1], [3, 4, 4.5], [0, 8, 1]]) {
      expect(() => bakeAvatar({ body: { mesh: body, deleteGroup }, head, sourceTriangleIds }))
        .toThrow(/source ID/);
    }
    body.material.map = ktx(4);
    body.material.normalMap = ktx(4, 8);
    expect(() => bakeAvatar({ body, head })).toThrow(/uniform square/);
  });

  it('rejects topology, PBR, tier and split-head violations before replacing the preview', () => {
    const { skeleton, body, head } = fixture();
    const coat = skin(skeleton);
    const bake = () => bakeAvatar({ body, head, wearables: [coat] });
    expect(() => bakeAvatar({
      body, head, wearables: [{ mesh: coat, deleteGroup: { source_triangles: 100, triangle_indices: [2] } }],
    })).toThrow(/topology/);
    expect(() => bakeAvatar({ body: { mesh: body, deleteGroup: [-1] }, head })).toThrow(/triangle/);
    coat.material.map = new Texture();
    expect(bake).toThrow(/compressed/);
    coat.material.map = ktx(7);
    expect(() => bakeAvatar({ body, head, tier: 'mobile', wearables: [coat] })).toThrow(/512/);
    coat.material.map = ktx(7, 512);
    const mobile = bakeAvatar({ body, head, tier: 'mobile', wearables: [coat] });
    expect(mobile.textures.map!.image.width).toBe(512);
    const overBudget = skin(skeleton);
    overBudget.geometry.setIndex(new Array<number>(15000 * 3).fill(0));
    expect(() => bakeAvatar({ body, head, tier: 'mobile', wearables: [overBudget] })).toThrow(/15000/);
    coat.geometry.morphAttributes.position = head.geometry.morphAttributes.position;
    expect(bake).toThrow(/zero morphs/);
    delete coat.geometry.morphAttributes.position;
    head.material.side = DoubleSide;
    head.material.transparent = true;
    expect(bake).toThrow(/single-pass/);
    head.material.transparent = false;
    head.geometry.morphAttributes.normal = head.geometry.morphAttributes.position;
    expect(bake).toThrow(/position-only/);
    delete head.geometry.morphAttributes.normal;
    delete head.morphTargetDictionary!.jawOpen;
    expect(bake).toThrow(/canonical/);
    head.geometry.setAttribute('position', new Float32BufferAttribute(7001 * 3, 3));
    expect(bake).toThrow(/7000/);
  });

  it('transfers ellipsoid normals only to a PBR head and leaves custom head graphs intact', () => {
    const { body, head } = fixture();
    const center = new Vector3(0, 1.65, 0.01);
    const original = head.material;
    const release = vi.spyOn(original, 'dispose');
    const material = { celStrength: 0.9, faceCenter: center, faceNormalBlend: 0.7 };
    const bake = bakeAvatar({ body, head, material });
    const face = bake.head.material;
    assert.instanceOf(face, AvatarMaterial);
    expect(face.uFaceCenter.value).toEqual(center);
    expect(face.uFaceNormalBlend.value).toBe(0.7);
    expect(face.uCelStrength.value).toBe(0.9);
    bake.bodyWearables.material.uCelStrength.value = 0.3;
    expect(face.uCelStrength.value).toBe(0.3);
    expect(bake.bodyWearables.material.uFaceNormalBlend.value).toBe(0);
    const owned = vi.spyOn(face, 'dispose');
    bake.dispose();
    expect(release).not.toHaveBeenCalled();
    expect(owned).toHaveBeenCalledOnce();
    const custom = new SkinnedMesh(head.geometry, createAvatarMaterial({ mode: 'cel' }));
    custom.bind(head.skeleton, head.bindMatrix);
    expect(bakeAvatar({ body, head: custom, material }).head.material).toBe(custom.material);
  });

  it('rejects color-transformed masks in the editor and preserves explicit mode choices', () => {
    const { skeleton, body, head } = fixture();
    const rig = new AvatarLiveRig(skeleton);
    const bad = ktx(1);
    bad.colorSpace = SRGBColorSpace;
    expect(() => rig.mount('coat', skin(skeleton), { textures: { tintMaskMap: bad } })).toThrow(/linear/);
    const liveBody = new SkinnedMesh(body.geometry, createAvatarMaterial({ mode: 'cel' }));
    liveBody.bind(skeleton, new Matrix4());
    liveBody.material.uCelStrength.value = 0.7;
    const baked = bakeAvatar({ body: liveBody, head });
    expect(baked.bodyWearables.material.uCelStrength.value).toBe(0.7);
    const pbr = bakeAvatar({ body: liveBody, head, material: { mode: 'stylized-pbr' } });
    expect(pbr.bodyWearables.material.uCelStrength.value).toBe(0);
  });

  it('preserves Body unmasked hand skin tint on slot 0 while keeping Jacket slot 1 unmaskedTint disabled in bake', () => {
    const { skeleton, body, head } = fixture();
    const rig = new AvatarLiveRig(skeleton);
    const bodyMat = createAvatarMaterial({
      tintMode: 'linear-luma',
      tintMaskMap: ktx(10),
      tints: ['#24313f', '#f4eee4', '#e5c37a', '#6c7176'],
      tintStrength: 1,
      unmaskedTintColor: '#5b3724',
      unmaskedTintReferenceColor: '#c39c87',
      unmaskedTintStrength: 1,
    });
    const jacketMat = createAvatarMaterial({
      tintMode: 'linear-luma',
      tintMaskMap: ktx(20),
      tints: ['#24313f', '#121820', '#e5c37a', '#6c7176'],
      tintStrength: 1,
      unmaskedTintStrength: 0,
    });
    const liveBody = new SkinnedMesh(body.geometry, bodyMat);
    liveBody.bind(skeleton, new Matrix4());
    const jacket = new SkinnedMesh(skin(skeleton).geometry, jacketMat);
    jacket.bind(skeleton, new Matrix4());
    rig.mount('body', liveBody);
    rig.mount('head', head);
    rig.mount('outerwear', jacket);

    const baked = rig.commit();
    const mergedMat = baked.bodyWearables.material;
    expect(mergedMat.uUnmaskedTintColor.value).toEqual(new Color('#5b3724'));
    expect(mergedMat.uUnmaskedTintReferenceColor.value).toEqual(new Color('#c39c87'));
    expect(mergedMat.uUnmaskedTintStrength.value).toBe(1);
    rig.dispose();
  });

  it('retires bakeAvatarToTwoDrawCalls and maintains < 1e-5 preview vs post-commit parity for eyes, jaw, sockets, and Cel ellipsoid', () => {
    expect('bakeAvatarToTwoDrawCalls' in runtimeExports).toBe(false);
    expect(typeof bakeAvatar).toBe('function');

    const root = new Group();
    const hips = Object.assign(new Bone(), { name: 'hips' });
    hips.position.set(0, 0.95, 0);
    const spine = Object.assign(new Bone(), { name: 'spine' });
    spine.position.set(0, 0.14, 0);
    const upperChest = Object.assign(new Bone(), { name: 'upperChest' });
    upperChest.position.set(0, 0.24, 0);
    const headBone = Object.assign(new Bone(), { name: 'head' });
    headBone.position.set(0, 0.22, 0);
    const leftEye = Object.assign(new Bone(), { name: 'leftEye' });
    leftEye.position.set(0.032, 0.04, 0.068);
    const rightEye = Object.assign(new Bone(), { name: 'rightEye' });
    rightEye.position.set(-0.032, 0.04, 0.068);
    const jaw = Object.assign(new Bone(), { name: 'jaw' });
    jaw.position.set(0, -0.02, 0.04);
    const socketHead = Object.assign(new Group(), { name: 'Socket_Head' });
    socketHead.position.set(0, 0.01, 0);
    const socketForehead = Object.assign(new Group(), { name: 'Socket_Forehead' });
    socketForehead.position.set(0, 0.09, 0.085);
    const socketChest = Object.assign(new Group(), { name: 'Socket_Chest' });
    socketChest.position.set(0, 0.08, 0.12);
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

    root.add(hips);
    hips.add(spine, leftUpperLeg, rightUpperLeg);
    spine.add(upperChest);
    upperChest.add(headBone, socketChest);
    headBone.add(leftEye, rightEye, jaw, socketHead, socketForehead);
    leftUpperLeg.add(leftLowerLeg);
    leftLowerLeg.add(leftFoot);
    rightUpperLeg.add(rightLowerLeg);
    rightLowerLeg.add(rightFoot);
    root.updateMatrixWorld(true);

    const skeleton = new Skeleton([
      hips, spine, upperChest, headBone, leftEye, rightEye, jaw,
      leftUpperLeg, leftLowerLeg, leftFoot, rightUpperLeg, rightLowerLeg, rightFoot,
    ]);
    const body = skin(skeleton, 2);
    body.name = 'Body';
    const baseFaceCenter = new Vector3(0, 1.62, 0.015);
    const baseFaceRadii = new Vector3(0.092, 0.118, 0.104);
    const headMat = createAvatarMaterial({
      mode: 'cel',
      faceCenter: baseFaceCenter,
      faceRadii: baseFaceRadii,
      faceNormalBlend: 0.75,
    });
    const headTemplate = skin(skeleton, 1, true);
    const head = new SkinnedMesh(headTemplate.geometry, headMat);
    head.name = 'Head';
    head.bind(skeleton, new Matrix4());
    root.add(body, head);

    const traits: AvatarTraitEntry[] = CANONICAL_TRAIT_IDS.map((name, idx): AvatarTraitEntry => ({
      name,
      scope: idx < 6 ? 'body' : 'face',
      meshes: name === 'jawWidth'
        ? { Head: { count: 2, scale: 0.015, indices: new Uint32Array([0, 1]), deltas: new Float32Array([0.008, -0.004, 0.006, -0.006, -0.003, 0.005]) } }
        : name === 'muscle'
          ? { Body: { count: 2, scale: 0.02, indices: new Uint32Array([0, 1]), deltas: new Float32Array([0.01, 0, 0.015, 0.01, 0, 0.015]) } }
          : {},
      jointDeltas: name === 'jawWidth'
        ? { jaw: [0, -0.005, 0.004] }
        : name === 'browHeight'
          ? { leftEye: [0.003, 0.004, 0.002], rightEye: [-0.003, 0.004, 0.002] }
          : {},
      socketDeltas: name === 'browHeight'
        ? { Socket_Head: [0, 0.005, 0.002], Socket_Forehead: [0, 0.006, 0.003] }
        : name === 'muscle'
          ? { Socket_Chest: [0, 0.004, 0.007] }
          : {},
    }));
    const basis = parseTraitBasis(serializeTraitBasis({
      version: 1,
      assetId: 'protagonist-human',
      tier: 'desktop',
      quantization: 'float32',
      meshes: {
        Body: { vertexCount: body.geometry.getAttribute('position').count },
        Head: { vertexCount: head.geometry.getAttribute('position').count },
      },
      traits,
    }));

    const liveRig = new AvatarLiveRig(skeleton, root);
    liveRig.mount('body', body);
    liveRig.mount('head', head);
    const solver = new AvatarProportionSolver(root, {
      skeleton,
      traitBasis: basis,
      headMaterials: [headMat],
      baseFaceCenter,
      baseFaceRadii,
    });
    const applier = new AvatarTraitApplier(basis, { Body: body, Head: head });

    const weights = { muscle: 0.8, jawWidth: 0.75, browHeight: 0.6 };
    const proportions = { heightM: 1.84, muscle: 0.89, jawWidth: 0.75, browHeight: 0.6 };
    const preview = applier.applyPreview(weights);
    solver.apply(proportions, { traitResult: preview });

    const previewSnapshot = {
      leftEye: leftEye.getWorldPosition(new Vector3()),
      rightEye: rightEye.getWorldPosition(new Vector3()),
      jaw: jaw.getWorldPosition(new Vector3()),
      socketHead: socketHead.getWorldPosition(new Vector3()),
      socketForehead: socketForehead.getWorldPosition(new Vector3()),
      socketChest: socketChest.getWorldPosition(new Vector3()),
      faceCenter: headMat.uFaceCenter.value.clone(),
      faceRadii: headMat.uFaceRadii.value.clone(),
    };
    expect(previewSnapshot.faceCenter.distanceTo(baseFaceCenter)).toBeGreaterThan(1e-5);

    const baked = liveRig.commit({ traitBasis: basis, traitWeights: weights });
    const committedHeadMat = baked.head.material;
    assert.instanceOf(committedHeadMat, AvatarMaterial);

    expect(leftEye.getWorldPosition(new Vector3()).distanceTo(previewSnapshot.leftEye)).toBeLessThan(1e-5);
    expect(rightEye.getWorldPosition(new Vector3()).distanceTo(previewSnapshot.rightEye)).toBeLessThan(1e-5);
    expect(jaw.getWorldPosition(new Vector3()).distanceTo(previewSnapshot.jaw)).toBeLessThan(1e-5);
    expect(socketHead.getWorldPosition(new Vector3()).distanceTo(previewSnapshot.socketHead)).toBeLessThan(1e-5);
    expect(socketForehead.getWorldPosition(new Vector3()).distanceTo(previewSnapshot.socketForehead)).toBeLessThan(1e-5);
    expect(socketChest.getWorldPosition(new Vector3()).distanceTo(previewSnapshot.socketChest)).toBeLessThan(1e-5);
    expect(committedHeadMat.uFaceCenter.value.distanceTo(previewSnapshot.faceCenter)).toBeLessThan(1e-5);
    expect(committedHeadMat.uFaceRadii.value.distanceTo(previewSnapshot.faceRadii)).toBeLessThan(1e-5);

    // Subsequent proportion apply() without re-passing trait deltas keeps exact committed parity.
    solver.apply(proportions);
    expect(leftEye.getWorldPosition(new Vector3()).distanceTo(previewSnapshot.leftEye)).toBeLessThan(1e-5);
    expect(socketForehead.getWorldPosition(new Vector3()).distanceTo(previewSnapshot.socketForehead)).toBeLessThan(1e-5);
    expect(committedHeadMat.uFaceCenter.value.distanceTo(previewSnapshot.faceCenter)).toBeLessThan(1e-5);

    // Resuming editing clears committed relocation cleanly back to neutral rest.
    liveRig.resumeEditing();
    expect(solver.hasCommittedTraitRelocation).toBe(false);
    expect(headMat.uFaceCenter.value.distanceTo(baseFaceCenter)).toBeLessThan(1e-6);

    applier.dispose();
    liveRig.dispose();
    headMat.dispose();
  });

  it.each(['protagonist-masculine', 'protagonist-feminine'] as const)(
    'commits modular-19 F3DT bases via AvatarRecipe with < 1e-5 preview vs post-commit parity across all 7 sockets, 3 facial joints, Cel ellipsoid, and caged wearables (%s)',
    assetId => {
      const root = new Group();
      const hips = Object.assign(new Bone(), { name: 'hips' });
      hips.position.set(0, 0.95, 0);
      const spine = Object.assign(new Bone(), { name: 'spine' });
      spine.position.set(0, 0.14, 0);
      const upperChest = Object.assign(new Bone(), { name: 'upperChest' });
      upperChest.position.set(0, 0.24, 0);
      const headBone = Object.assign(new Bone(), { name: 'head' });
      headBone.position.set(0, 0.22, 0);
      const leftEye = Object.assign(new Bone(), { name: 'leftEye' });
      leftEye.position.set(0.032, 0.04, 0.068);
      const rightEye = Object.assign(new Bone(), { name: 'rightEye' });
      rightEye.position.set(-0.032, 0.04, 0.068);
      const jaw = Object.assign(new Bone(), { name: 'jaw' });
      jaw.position.set(0, -0.02, 0.04);

      const socketHead = Object.assign(new Group(), { name: 'Socket_Head' });
      socketHead.position.set(0, 0.01, 0);
      const socketHeadTop = Object.assign(new Group(), { name: 'Socket_HeadTop' });
      socketHeadTop.position.set(0, 0.21, 0);
      const socketForehead = Object.assign(new Group(), { name: 'Socket_Forehead' });
      socketForehead.position.set(0, 0.09, 0.085);
      const socketEyeBridge = Object.assign(new Group(), { name: 'Socket_EyeBridge' });
      socketEyeBridge.position.set(0, 0.065, 0.089);
      const socketChest = Object.assign(new Group(), { name: 'Socket_Chest' });
      socketChest.position.set(0, 0.08, 0.12);
      const socketBack = Object.assign(new Group(), { name: 'Socket_Back' });
      socketBack.position.set(0, 0.08, -0.102);
      const socketWaist = Object.assign(new Group(), { name: 'Socket_Waist' });
      socketWaist.position.set(0, 0.075, 0);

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

      root.add(hips);
      hips.add(spine, socketWaist, leftUpperLeg, rightUpperLeg);
      spine.add(upperChest);
      upperChest.add(headBone, socketChest, socketBack);
      headBone.add(leftEye, rightEye, jaw, socketHead, socketHeadTop, socketForehead, socketEyeBridge);
      leftUpperLeg.add(leftLowerLeg);
      leftLowerLeg.add(leftFoot);
      rightUpperLeg.add(rightLowerLeg);
      rightLowerLeg.add(rightFoot);
      root.updateMatrixWorld(true);

      const socketMap = {
        Socket_Head: socketHead,
        Socket_HeadTop: socketHeadTop,
        Socket_Forehead: socketForehead,
        Socket_EyeBridge: socketEyeBridge,
        Socket_Chest: socketChest,
        Socket_Back: socketBack,
        Socket_Waist: socketWaist,
      };

      const skeleton = new Skeleton([
        hips, spine, upperChest, headBone, leftEye, rightEye, jaw,
        leftUpperLeg, leftLowerLeg, leftFoot, rightUpperLeg, rightLowerLeg, rightFoot,
      ]);
      const body = skin(skeleton, 2);
      body.name = 'Body';
      const baseFaceCenter = new Vector3(0, 1.62, 0.015);
      const baseFaceRadii = new Vector3(0.092, 0.118, 0.104);
      const headMat = createAvatarMaterial({
        mode: 'cel',
        faceCenter: baseFaceCenter,
        faceRadii: baseFaceRadii,
        faceNormalBlend: 0.75,
      });
      const headTemplate = skin(skeleton, 1, true);
      const head = new SkinnedMesh(headTemplate.geometry, headMat);
      head.name = 'Head';
      head.bind(skeleton, new Matrix4());
      root.add(body, head);

      const bodyPosArr = body.geometry.getAttribute('position').array as Float32Array;
      const bodyIdxArr = Array.from(body.geometry.index!.array);
      const tshirt = skin(skeleton, 1);
      tshirt.name = 'TShirt';
      const tshirtPos = tshirt.geometry.getAttribute('position').array as Float32Array;
      for (let i = 0; i < 9; i++) tshirtPos[i] = bodyPosArr[i]!;
      const tshirtCage = new CageProjector({
        count: 3,
        triangleIndices: new Uint32Array([0, 0, 0]),
        barycentric: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]),
        normalOffsets: new Float32Array([0, 0, 0]),
      }, bodyPosArr, bodyIdxArr, tshirtPos);

      const modularTraits: AvatarTraitEntry[] = MODULAR_TRAIT_IDS.map((name, idx): AvatarTraitEntry => ({
        name,
        scope: idx < MODULAR_BODY_TRAIT_IDS.length ? 'body' : 'face',
        meshes: name === 'build'
          ? { Body: { count: 3, scale: 0.03, indices: new Uint32Array([0, 1, 2]), deltas: new Float32Array([0, 0, 0.02, 0, 0, 0.02, 0, 0, 0.02]) } }
          : name === 'faceArchetype_sculpted'
            ? { Head: { count: 2, scale: 0.015, indices: new Uint32Array([0, 1]), deltas: new Float32Array([0.006, -0.003, 0.005, -0.005, -0.002, 0.004]) } }
            : {},
        jointDeltas: name === 'eyeBrow_arched'
          ? { leftEye: [0.0025, 0.0035, 0.0015], rightEye: [-0.0025, 0.0035, 0.0015] }
          : name === 'jawChin_tapered'
            ? { jaw: [0, -0.004, 0.0025] }
            : {},
        socketDeltas: name === 'build'
          ? { Socket_Chest: [0, 0.004, 0.009], Socket_Back: [0, 0.002, -0.007], Socket_Waist: [0, -0.002, 0.005] }
          : name === 'faceArchetype_sculpted'
            ? {
              Socket_Head: [0, 0.003, 0.001],
              Socket_HeadTop: [0, 0.004, 0],
              Socket_Forehead: [0, 0.005, 0.003],
              Socket_EyeBridge: [0, 0.002, 0.002],
            }
            : {},
      }));
      const basis = parseTraitBasis(serializeTraitBasis({
        version: 1,
        assetId,
        tier: 'desktop',
        quantization: 'float32',
        meshes: {
          Body: { vertexCount: body.geometry.getAttribute('position').count },
          Head: { vertexCount: head.geometry.getAttribute('position').count },
        },
        traits: modularTraits,
      }));

      const recipe: AvatarRecipe = {
        ...DEFAULT_AVATAR_RECIPE,
        bodyType: assetId === 'protagonist-feminine' ? 'feminine' : 'masculine',
        heroAssetId: assetId,
        proportions: {
          ...DEFAULT_AVATAR_RECIPE.proportions,
          heightM: 1.82,
          build01: 1.0,
          age01: 0.4,
        },
        faceFeatures: {
          faceArchetype: 'sculpted',
          eyeBrowVariant: 'arched',
          noseVariant: 'aquiline',
          jawChinVariant: 'tapered',
          lipVariant: 'defined',
        },
      };

      const liveRig = new AvatarLiveRig(skeleton, root);
      liveRig.mount('body', body);
      liveRig.mount('head', head);
      liveRig.mount('tops', tshirt, { cage: tshirtCage, deleteGroup: [0] });
      const solver = new AvatarProportionSolver(root, {
        skeleton,
        traitBasis: basis,
        headMaterials: [headMat],
        baseFaceCenter,
        baseFaceRadii,
      });
      const applier = new AvatarTraitApplier(basis, { Body: body, Head: head });

      const preview = applier.applyPreview(recipe);
      solver.apply(recipe, { traitResult: preview });

      const previewSnap = {
        leftEye: leftEye.getWorldPosition(new Vector3()),
        rightEye: rightEye.getWorldPosition(new Vector3()),
        jaw: jaw.getWorldPosition(new Vector3()),
        sockets: Object.fromEntries(CANONICAL_F3DT_SOCKETS.map(k => [k, socketMap[k].getWorldPosition(new Vector3())])),
        faceCenter: headMat.uFaceCenter.value.clone(),
        faceRadii: headMat.uFaceRadii.value.clone(),
      };

      const baked = liveRig.commit({ traitBasis: basis, recipe });
      expect(baked.traitBake?.postCommitTraitMorphCount).toBe(0);
      expect(baked.head.geometry.morphAttributes.position).toHaveLength(ARKIT_COUNT);
      const committedHeadMat = baked.head.material;
      assert.instanceOf(committedHeadMat, AvatarMaterial);

      // Verify caged tshirt projected against the modular build=+1 deformed body (+0.02 Z) before pruning.
      const mergedPos = baked.bodyWearables.geometry.getAttribute('position');
      const slotLayer = baked.bodyWearables.geometry.getAttribute('aSlotLayer');
      let firstTopVert = -1;
      for (let i = 0; i < slotLayer.count; i++) {
        if (slotLayer.getX(i) === 1) {
          firstTopVert = i;
          break;
        }
      }
      expect(firstTopVert).toBeGreaterThanOrEqual(0);
      expect(mergedPos.getZ(firstTopVert)).toBeCloseTo(0.02, 5);

      // Verify < 1e-5 preview vs post-commit parity across all 3 facial joints, all 7 sockets, and Cel ellipsoid.
      expect(leftEye.getWorldPosition(new Vector3()).distanceTo(previewSnap.leftEye)).toBeLessThan(1e-5);
      expect(rightEye.getWorldPosition(new Vector3()).distanceTo(previewSnap.rightEye)).toBeLessThan(1e-5);
      expect(jaw.getWorldPosition(new Vector3()).distanceTo(previewSnap.jaw)).toBeLessThan(1e-5);
      for (const sock of CANONICAL_F3DT_SOCKETS) {
        expect(socketMap[sock].getWorldPosition(new Vector3()).distanceTo(previewSnap.sockets[sock]!)).toBeLessThan(1e-5);
      }
      expect(committedHeadMat.uFaceCenter.value.distanceTo(previewSnap.faceCenter)).toBeLessThan(1e-5);
      expect(committedHeadMat.uFaceRadii.value.distanceTo(previewSnap.faceRadii)).toBeLessThan(1e-5);

      // Also verify direct bakeAvatar with separate proportions + faceFeatures works identically.
      liveRig.resumeEditing();
      expect(solver.hasCommittedTraitRelocation).toBe(false);
      expect(headMat.uFaceCenter.value.distanceTo(baseFaceCenter)).toBeLessThan(1e-6);

      const directBaked = bakeAvatar({
        body,
        head,
        skeleton,
        root,
        traitBasis: basis,
        proportions: recipe.proportions,
        faceFeatures: recipe.faceFeatures,
      });
      expect(directBaked.traitBake?.postCommitTraitMorphCount).toBe(0);
      expect(directBaked.traitBake?.socketDeltas.has('Socket_Chest')).toBe(true);
      expect(directBaked.traitBake?.socketDeltas.has('Socket_Back')).toBe(true);
      expect(directBaked.traitBake?.socketDeltas.has('Socket_Waist')).toBe(true);
      directBaked.dispose();

      applier.dispose();
      liveRig.dispose();
      headMat.dispose();
    },
  );
});

describe('AvatarLiveRig hair spring registration and MorphVelocityTracker compatibility', () => {
  function buildVelocityGraph(mesh: SkinnedMesh) {
    const renderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement });
    Object.assign(renderer, { hasFeature: () => false, _bindings: { getSharedBindGroup: (g: unknown) => g } });
    const target = new RenderTarget(8, 8, { count: 2 });
    target.textures[0]!.name = 'output';
    target.textures[1]!.name = 'velocity';
    renderer.setRenderTarget(target);
    renderer.setMRT(mrt({ output, velocity }));

    const builder = new WGSLNodeBuilder(mesh, renderer) as WGSLNodeBuilder & {
      scene: Scene; lightsNode: ReturnType<typeof lights>; getUniformBufferLimit(): number;
      build(): void;
      uniforms: { vertex: Array<{ name: string; node: { value: unknown } }> };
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
    return {
      held: builder.uniforms.vertex.find(u => u.name === 'portraitPoseHeld')?.node,
      draw(id: number) {
        frame.frameId = id;
        frame.renderId++;
        for (const node of builder.updateBeforeNodes) frame.updateBeforeNode(node);
        for (const node of builder.updateNodes) frame.updateNode(node);
        for (const node of builder.updateAfterNodes) frame.updateAfterNode(node);
      },
    };
  }

  function makeSpringHairMesh(prefix: string): { mesh: SkinnedMesh; sourceGroup: Group } {
    const sourceGroup = new Group();
    const head = Object.assign(new Bone(), { name: 'head' });
    head.position.set(0, 1.55, 0);
    head.userData.gltfNodeIndex = 0;
    const lock0 = Object.assign(new Bone(), { name: `${prefix}_0` });
    lock0.position.set(0.05, 0.04, -0.05);
    lock0.userData.gltfNodeIndex = 1;
    const lock1 = Object.assign(new Bone(), { name: `${prefix}_1` });
    lock1.position.set(0, -0.08, -0.02);
    lock1.userData.gltfNodeIndex = 2;
    // Unweighted spring tip child (excluded from skin palette, retained as tip for VrmCoreSolver).
    const lockEnd = Object.assign(new Bone(), { name: `${prefix}_end` });
    lockEnd.position.set(0, -0.06, -0.01);
    lockEnd.userData.gltfNodeIndex = 3;
    head.add(lock0);
    lock0.add(lock1);
    lock1.add(lockEnd);
    sourceGroup.add(head);
    sourceGroup.updateMatrixWorld(true);

    const hairSkeleton = new Skeleton([head, lock0, lock1, lockEnd]);
    const g = new BufferGeometry();
    g.setAttribute('position', new Float32BufferAttribute([
      0, 1.60, 0,
      0.05, 1.59, -0.05,
      0.05, 1.51, -0.07,
    ], 3));
    g.setAttribute('normal', new Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
    g.setAttribute('uv', new Float32BufferAttribute([0, 0, 1, 0, 0, 1], 2));
    g.setAttribute('skinIndex', new Uint16BufferAttribute([
      0, 0, 0, 0,
      1, 0, 0, 0,
      2, 0, 0, 0,
    ], 4));
    g.setAttribute('skinWeight', new Float32BufferAttribute([
      1, 0, 0, 0,
      1, 0, 0, 0,
      1, 0, 0, 0,
    ], 4));
    g.setIndex([0, 1, 2]);
    const mesh = new SkinnedMesh(g, new MeshStandardMaterial({ name: 'Hair_Cards' }));
    mesh.name = 'Body_Hair';
    mesh.bind(hairSkeleton, new Matrix4());
    sourceGroup.add(mesh);
    sourceGroup.userData.gltfExtensions = {
      VRMC_springBone: {
        springs: [{
          name: `${prefix}_chain`,
          joints: [
            { node: 1, gravityDir: [1, 0, 0], gravityPower: 0.8, stiffness: 0.4, dragForce: 0.15 },
            { node: 2, gravityDir: [1, 0, 0], gravityPower: 0.8, stiffness: 0.4, dragForce: 0.15 },
            { node: 3 },
          ],
        }],
      },
    };
    return { mesh, sourceGroup };
  }

  it('wires VrmCoreSolver.registerHairSprings on hair mount/swap/unmount without breaking MorphVelocityTracker', () => {
    const root = new Group();
    const hips = Object.assign(new Bone(), { name: 'hips' });
    hips.position.set(0, 0.95, 0);
    const spine = Object.assign(new Bone(), { name: 'spine' });
    spine.position.set(0, 0.25, 0);
    const chest = Object.assign(new Bone(), { name: 'chest' });
    chest.position.set(0, 0.20, 0);
    const headBone = Object.assign(new Bone(), { name: 'head' });
    headBone.position.set(0, 0.15, 0);
    hips.add(spine);
    spine.add(chest);
    chest.add(headBone);
    root.add(hips);
    root.updateMatrixWorld(true);

    // 4 base bones -> 4x4 boneTexture (64 floats); appending 2 hair bones crosses to 8x8 (256 floats)!
    const sharedSkeleton = new Skeleton([hips, spine, chest, headBone]);
    const solver = new VrmCoreSolver({
      scene: root,
      nodes: [hips, spine, chest, headBone],
      userData: {
        gltfExtensions: {
          VRMC_vrm: { humanoid: { humanBones: { hips: { node: 0 }, head: { node: 3 } } } },
        },
      },
    });
    const registerSpy = vi.spyOn(solver, 'registerHairSprings');

    const headTemplate = skin(sharedSkeleton, 1, true);
    const head = new SkinnedMesh(headTemplate.geometry, createAvatarMaterial({ liveRegions: false }));
    head.name = 'Head';
    head.bind(sharedSkeleton, new Matrix4());
    // Weight head strictly to headBone (index 3).
    const headSkinIdx = head.geometry.getAttribute('skinIndex');
    for (let i = 0; i < headSkinIdx.count; i++) headSkinIdx.setX(i, 3);

    const body = skin(sharedSkeleton, 1, false);
    body.name = 'Body';

    const rig = new AvatarLiveRig(sharedSkeleton, root, { vrmSolver: solver });
    rig.mount('body', body);
    rig.mount('head', head);

    // Attach MorphVelocityTracker to Head BEFORE mounting hair springs and run initial velocity frames.
    const tracker = applyMorphAwareVelocityFix(head, head.material);
    const velGraph = buildVelocityGraph(head);
    velGraph.draw(1);
    velGraph.draw(2);
    expect(velGraph.held?.value).toBe(true);
    const velSkel = sharedSkeleton as Skeleton & { previousBoneMatrices?: Float32Array };
    expect(velSkel.previousBoneMatrices?.length).toBe(sharedSkeleton.boneMatrices?.length);
    expect(sharedSkeleton.boneMatrices?.length).toBe(64);

    // 1. Mount Hair A: appends weighted spring bones (not tip), crosses boneTexture power-of-two boundary
    //    (4 -> 6 bones, 64 -> 256 floats), registers springs on VrmCoreSolver, and keeps velocity synced.
    const { mesh: hairA } = makeSpringHairMesh('hairA');
    rig.mount('hair', hairA, { hair: { alphaMode: 'mask' } });
    expect(registerSpy).toHaveBeenCalledTimes(1);
    expect(sharedSkeleton.bones.map(b => b.name)).toEqual(['hips', 'spine', 'chest', 'head', 'hairA_0', 'hairA_1']);
    expect(sharedSkeleton.boneMatrices?.length).toBe(256);
    expect(velSkel.previousBoneMatrices?.length).toBe(sharedSkeleton.boneMatrices?.length);

    const hairA0 = sharedSkeleton.bones.find(b => b.name === 'hairA_0')!;
    const hairA1 = sharedSkeleton.bones.find(b => b.name === 'hairA_1')!;
    const restA0 = hairA0.quaternion.clone();
    const restA1 = hairA1.quaternion.clone();

    // Stepping VrmCoreSolver actively swings mounted hair spring joints while Head stays held!
    solver.step(0.1);
    expect(hairA0.quaternion.angleTo(restA0)).toBeGreaterThan(0.01);
    expect(hairA1.quaternion.angleTo(restA1)).toBeGreaterThan(0.01);

    // MorphVelocityTracker draws cleanly after skeleton expansion and active hair spring swing!
    expect(() => velGraph.draw(3)).not.toThrow();
    expect(() => velGraph.draw(4)).not.toThrow();
    expect(velGraph.held?.value).toBe(true);

    // 2. Swap to Hair B: unregisters Hair A springs cleanly before detaching Hair A bones, registers Hair B.
    const { mesh: hairB } = makeSpringHairMesh('hairB');
    rig.mount('hair', hairB, { hair: { alphaMode: 'mask' } });
    expect(registerSpy).toHaveBeenCalledTimes(2);
    expect(sharedSkeleton.bones.map(b => b.name)).toEqual(['hips', 'spine', 'chest', 'head', 'hairB_0', 'hairB_1']);
    // Hair A bones were restored to rest before detachment.
    expect(hairA0.quaternion.angleTo(restA0)).toBeLessThan(1e-6);

    const hairB0 = sharedSkeleton.bones.find(b => b.name === 'hairB_0')!;
    const restB0 = hairB0.quaternion.clone();
    solver.step(0.1);
    expect(hairB0.quaternion.angleTo(restB0)).toBeGreaterThan(0.01);
    // Hair A is unregistered so stepping solver never touches detached Hair A bones again.
    expect(hairA0.quaternion.angleTo(restA0)).toBeLessThan(1e-6);
    expect(() => velGraph.draw(5)).not.toThrow();
    expect(velGraph.held?.value).toBe(true);

    // 3. Unmount Hair B: unregisters springs, shrinks boneTexture cleanly back to 4x4 (64 floats), velocity stays intact.
    rig.unmount('hair');
    expect(sharedSkeleton.bones.map(b => b.name)).toEqual(['hips', 'spine', 'chest', 'head']);
    expect(sharedSkeleton.boneMatrices?.length).toBe(64);
    expect(velSkel.previousBoneMatrices?.length).toBe(sharedSkeleton.boneMatrices?.length);
    expect(hairB0.quaternion.angleTo(restB0)).toBeLessThan(1e-6);
    solver.step(0.1);
    expect(hairB0.quaternion.angleTo(restB0)).toBeLessThan(1e-6);
    expect(() => velGraph.draw(6)).not.toThrow();
    expect(() => velGraph.draw(7)).not.toThrow();
    expect(velGraph.held?.value).toBe(true);

    // 4. Genuine Head bone motion is still detected (held === false) after hair mount/unmount cycle.
    headBone.rotation.y = 0.2;
    headBone.updateMatrixWorld(true);
    velGraph.draw(8);
    expect(velGraph.held?.value).toBe(false);
    velGraph.draw(9);
    expect(velGraph.held?.value).toBe(true);

    tracker.dispose();
    rig.dispose();
  });

  it('appends wearable cloak spring chains via velocity-safe syncSkeletonBufferSize and detaches cleanly on unmount', () => {
    const root = new Group();
    const hips = Object.assign(new Bone(), { name: 'hips' });
    hips.position.set(0, 0.95, 0);
    const spine = Object.assign(new Bone(), { name: 'spine' });
    spine.position.set(0, 0.20, 0);
    const upperChest = Object.assign(new Bone(), { name: 'upperChest' });
    upperChest.position.set(0, 0.25, 0);
    const headBone = Object.assign(new Bone(), { name: 'head' });
    headBone.position.set(0, 0.18, 0);
    hips.add(spine);
    spine.add(upperChest);
    upperChest.add(headBone);
    root.add(hips);
    root.updateMatrixWorld(true);

    // 4 base bones -> 4x4 boneTexture (64 floats); appending 2 cloak spring bones crosses to 8x8 (256 floats).
    const sharedSkeleton = new Skeleton([hips, spine, upperChest, headBone]);
    const headTemplate = skin(sharedSkeleton, 1, true);
    const head = new SkinnedMesh(headTemplate.geometry, createAvatarMaterial({ liveRegions: false }));
    head.name = 'Head';
    head.bind(sharedSkeleton, new Matrix4());
    const headSkinIdx = head.geometry.getAttribute('skinIndex');
    for (let i = 0; i < headSkinIdx.count; i++) headSkinIdx.setX(i, 3);

    const body = skin(sharedSkeleton, 1, false);
    body.name = 'Body';

    const rig = new AvatarLiveRig(sharedSkeleton, root);
    rig.mount('body', body);
    rig.mount('head', head);

    const tracker = applyMorphAwareVelocityFix(head, head.material);
    const velGraph = buildVelocityGraph(head);
    velGraph.draw(1);
    velGraph.draw(2);
    expect(velGraph.held?.value).toBe(true);
    const velSkel = sharedSkeleton as Skeleton & {
      previousBoneMatrices?: Float32Array;
      previousBoneTexture?: { image: { width: number; height: number } } | null;
    };
    expect(sharedSkeleton.boneMatrices?.length).toBe(64);
    expect(velSkel.previousBoneMatrices?.length).toBe(64);

    // Build a separable cloak panel wearable with VRMC_springBone chain + unweighted tip under upperChest.
    const cloakGroup = new Group();
    const srcUpperChest = Object.assign(new Bone(), { name: 'upperChest' });
    srcUpperChest.position.set(0, 1.40, 0);
    const drape0 = Object.assign(new Bone(), { name: 'Cloak_Center_0' });
    drape0.position.set(0, -0.25, -0.10);
    const drape1 = Object.assign(new Bone(), { name: 'Cloak_Center_1' });
    drape1.position.set(0, -0.35, -0.05);
    const drapeEnd = Object.assign(new Bone(), { name: 'Cloak_Center_end' });
    drapeEnd.position.set(0, -0.25, -0.02);
    srcUpperChest.add(drape0);
    drape0.add(drape1);
    drape1.add(drapeEnd);
    cloakGroup.add(srcUpperChest);
    cloakGroup.updateMatrixWorld(true);

    const cloakSkel = new Skeleton([srcUpperChest, drape0, drape1, drapeEnd]);
    const g = new BufferGeometry();
    g.setAttribute('position', new Float32BufferAttribute([
      0, 1.40, -0.08,
      0, 1.15, -0.18,
      0, 0.80, -0.23,
    ], 3));
    g.setAttribute('normal', new Float32BufferAttribute([0, 0, -1, 0, 0, -1, 0, 0, -1], 3));
    g.setAttribute('uv', new Float32BufferAttribute([0.5, 1, 0.5, 0.5, 0.5, 0], 2));
    g.setAttribute('skinIndex', new Uint16BufferAttribute([
      0, 0, 0, 0,
      1, 0, 0, 0,
      2, 0, 0, 0,
    ], 4));
    g.setAttribute('skinWeight', new Float32BufferAttribute([
      1, 0, 0, 0,
      1, 0, 0, 0,
      1, 0, 0, 0,
    ], 4));
    g.setIndex([0, 1, 2]);
    const cloakPanel = new SkinnedMesh(g, new MeshStandardMaterial({ name: 'Cloak_Mat' }));
    cloakPanel.name = 'Cloak_Panel';
    cloakPanel.userData.clothPanel = true;
    cloakPanel.bind(cloakSkel, new Matrix4());
    cloakGroup.add(cloakPanel);

    // Mount cloak panel (preparedHair is null, preparedWearableSprings is active -> no null-dereference!).
    rig.mount('backAccessory', cloakPanel, { clothPanel: true });
    expect(sharedSkeleton.bones.map(b => b.name)).toEqual([
      'hips', 'spine', 'upperChest', 'head', 'Cloak_Center_0', 'Cloak_Center_1',
    ]);
    // Unweighted tip child is attached under Cloak_Center_1 in scene graph without inflating skin palette.
    const liveDrape1 = sharedSkeleton.bones.find(b => b.name === 'Cloak_Center_1')!;
    expect(liveDrape1.children.map(c => c.name)).toEqual(['Cloak_Center_end']);
    expect(sharedSkeleton.boneMatrices?.length).toBe(256);
    expect(velSkel.previousBoneMatrices?.length).toBe(256);
    expect(velSkel.previousBoneTexture?.image).toMatchObject({ width: 8, height: 8 });
    expect(() => velGraph.draw(3)).not.toThrow();
    expect(() => velGraph.draw(4)).not.toThrow();
    expect(velGraph.held?.value).toBe(true);

    // Unmount cloak panel: spring bones & tips detach and velocity buffers shrink cleanly back to 64 floats.
    rig.unmount('backAccessory');
    expect(sharedSkeleton.bones.map(b => b.name)).toEqual(['hips', 'spine', 'upperChest', 'head']);
    expect(upperChest.children.map(c => c.name)).toEqual(['head']);
    expect(liveDrape1.children).toHaveLength(0);
    expect(sharedSkeleton.boneMatrices?.length).toBe(64);
    expect(velSkel.previousBoneMatrices?.length).toBe(64);
    expect(() => velGraph.draw(5)).not.toThrow();
    expect(() => velGraph.draw(6)).not.toThrow();
    expect(velGraph.held?.value).toBe(true);

    tracker.dispose();
    rig.dispose();
  });
});
