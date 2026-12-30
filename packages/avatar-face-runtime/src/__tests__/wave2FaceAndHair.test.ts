import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { assert, describe, expect, it, vi } from 'vitest';
import {
  Bone, BufferAttribute, BufferGeometry, CompressedTexture, DataTexture, DirectionalLight,
  Float32BufferAttribute, LinearFilter, LinearSRGBColorSpace, Matrix4, Mesh, MeshStandardMaterial,
  PerspectiveCamera, PlaneGeometry, RGFormat, RGBAFormat, RGBA_ASTC_4x4_Format, RGBA_BPTC_Format,
  RedFormat, Scene, Skeleton, SkinnedMesh, Texture, Uint16BufferAttribute, UnsignedByteType,
  Vector3, WGSLNodeBuilder, WebGPURenderer, type Light, type Material, type Node,
} from 'three/webgpu';
import { lights } from 'three/tsl';
import {
  ARKIT_COUNT, ARKIT_INDEX, ARKIT_NAMES, AvatarHairMaterial, AvatarLiveRig, AvatarMaterial,
  CANONICAL_HAIRSTYLE_IDS, DEFAULT_AVATAR_RECIPE, FACIAL_MARK_INDEX, PoseCorrectNormalsUpdater,
  applyHairHeadgearTuck, bakeAvatar, bindSharedHairToSkeleton, createAvatarHairMaterial,
  createAvatarMaterial, ensureHairProxyNormalAttribute, resolveHairClearanceOffset,
  resolveHairHeadFit, resolveHairHeadgearTuck, setHairGoggleTuck, setHairHatTuck,
  type HairClearanceMetadata,
} from '../index.ts';

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../../..');

function compileMeshWgsl(mesh: Mesh, sceneLights: Light[] = [new DirectionalLight()]) {
  const renderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement });
  Object.assign(renderer, { hasFeature: () => false, _bindings: { getSharedBindGroup: (g: unknown) => g } });
  Object.assign(renderer.backend, { renderer });
  const builder = new WGSLNodeBuilder(mesh, renderer) as WGSLNodeBuilder & {
    scene: Scene; lightsNode: ReturnType<typeof lights>; getUniformBufferLimit(): number;
    build(): void; vertexShader: string; fragmentShader: string;
    uniforms: { fragment: { name: string; node: Node & { value?: unknown } }[] };
  };
  builder.getUniformBufferLimit = () => 65536;
  builder.camera = new PerspectiveCamera();
  builder.scene = new Scene();
  builder.lightsNode = lights(sceneLights);
  builder.build();
  expect(builder.vertexShader + builder.fragmentShader).not.toMatch(/NaN|Infinity|undefined/);
  return {
    vertex: builder.vertexShader,
    fragment: builder.fragmentShader,
    binding: (name: string) => builder.uniforms.fragment.find(u => u.name === name)?.node,
  };
}

function makeSkeleton(...names: string[]) {
  const bones = names.map(name => Object.assign(new Bone(), { name }));
  for (const child of bones.slice(1)) bones[0]!.add(child);
  return new Skeleton(bones);
}

function makeKtx(name: string, size = 4, format: typeof RGBA_BPTC_Format | typeof RGBA_ASTC_4x4_Format = RGBA_BPTC_Format) {
  const tex = new CompressedTexture([{
    width: size, height: size, data: new Uint8Array(size * size).fill(128),
  }], size, size, format);
  tex.name = name;
  tex.colorSpace = LinearSRGBColorSpace;
  tex.premultiplyAlpha = false;
  return tex;
}

function makeLinearRgba(size = 128): DataTexture {
  const tex = new DataTexture(new Uint8Array(size * size * 4), size, size, RGBAFormat, UnsignedByteType);
  tex.colorSpace = LinearSRGBColorSpace;
  tex.minFilter = tex.magFilter = LinearFilter;
  tex.premultiplyAlpha = false;
  tex.needsUpdate = true;
  return tex;
}

function makeSkinnedMesh(
  skeleton: Skeleton,
  options: {
    material?: Material;
    proxyAttr?: '_proxy_normal' | '_PROXY_NORMAL' | 'proxyNormal';
    hairMorphs?: readonly string[];
    headArkit52?: boolean;
  } = {},
) {
  const g = new PlaneGeometry(0.2, 0.2, 2, 2);
  const count = g.getAttribute('position').count;
  g.setAttribute('skinIndex', new Uint16BufferAttribute(count * 4, 4));
  const weights = new Float32BufferAttribute(count * 4, 4);
  for (let i = 0; i < count; i++) weights.setXYZW(i, 1, 0, 0, 0);
  g.setAttribute('skinWeight', weights);
  if (options.proxyAttr) {
    const proxy = new Float32BufferAttribute(count * 3, 3);
    for (let i = 0; i < count; i++) proxy.setXYZ(i, 0, 0.7071, 0.7071);
    g.setAttribute(options.proxyAttr, proxy);
  }
  if (options.headArkit52) {
    g.morphTargetsRelative = true;
    g.morphAttributes.position = ARKIT_NAMES.map(name => {
      const delta = new Float32BufferAttribute(count * 3, 3);
      delta.setXYZ(0, 0.002, -0.004, 0.003);
      delta.name = name;
      return delta;
    });
  } else if (options.hairMorphs?.length) {
    g.morphTargetsRelative = true;
    g.morphAttributes.position = options.hairMorphs.map(name => {
      const delta = new Float32BufferAttribute(count * 3, 3);
      for (let i = 0; i < count; i++) delta.setXYZ(i, 0, -0.015, -0.01);
      delta.name = name;
      return delta;
    });
  }
  const mesh = new SkinnedMesh(g, options.material ?? new MeshStandardMaterial());
  mesh.bind(skeleton, new Matrix4());
  return mesh;
}

function percentile(values: number[], fraction: number): number {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length * fraction)]!;
}

describe('Wave 2 Track 2B: hair depthChannels generalization', () => {
  it('activates native RGB strandId on Explorer and generic depth maps while keeping R/RG and legacy 16:1 maps on R', () => {
    const explorerDepth = Object.assign(new Texture(), {
      name: 'hair_depth',
      image: { width: 1024, height: 1024 },
    });
    const explorerHair = createAvatarHairMaterial({ depthMap: explorerDepth });
    expect(explorerHair.depthMapChannels).toBe('rgb');
    const code = compileMeshWgsl(new Mesh(new PlaneGeometry(), explorerHair));
    expect(code.binding('uStrandIdVariation')).toBe(explorerHair.uStrandIdVariation);

    // Unnamed RGBA compressed atlas also defaults to rgb.
    const genericCompressed = makeKtx('custom_hair_atlas', 512);
    const genericHair = createAvatarHairMaterial({ depthMap: genericCompressed });
    expect(genericHair.depthMapChannels).toBe('rgb');

    // 4:1 hair_blonde_depth remains rgb, whereas legacy 16:1 2048x128 stays r.
    const blonde4to1 = Object.assign(new Texture(), {
      name: 'hair_blonde_depth',
      image: { width: 1024, height: 256 },
    });
    const blondeLegacy16to1 = Object.assign(new Texture(), {
      name: 'hair_blonde_depth',
      image: { width: 2048, height: 128 },
    });
    expect(createAvatarHairMaterial({ depthMap: blonde4to1 }).depthMapChannels).toBe('rgb');
    expect(createAvatarHairMaterial({ depthMap: blondeLegacy16to1 }).depthMapChannels).toBe('r');

    // RedFormat and RGFormat stay r.
    const redDepth = Object.assign(new Texture(), { name: 'hair_depth', format: RedFormat });
    const rgDepth = Object.assign(new Texture(), { name: 'hair_depth', format: RGFormat });
    expect(createAvatarHairMaterial({ depthMap: redDepth }).depthMapChannels).toBe('r');
    expect(createAvatarHairMaterial({ depthMap: rgDepth }).depthMapChannels).toBe('r');

    // Explicit overrides are strictly honored.
    expect(createAvatarHairMaterial({ depthMap: explorerDepth, depthMapChannels: 'r' }).depthMapChannels).toBe('r');
    expect(createAvatarHairMaterial({ depthMap: redDepth, depthMapChannels: 'rgb' }).depthMapChannels).toBe('rgb');
  });
});

describe('Wave 2 Track 2B: _proxy_normal aliasing and hair_flow / hair_depth wiring', () => {
  it.each(['_proxy_normal', '_PROXY_NORMAL'] as const)(
    'aliases %s onto proxyNormal with zero buffer copy in AvatarLiveRig.mount and preserves it across 2-draw and 3-draw bakeAvatar',
    attrName => {
      const skeleton = makeSkeleton('hips', 'head');
      const rig = new AvatarLiveRig(skeleton);
      const body = makeSkinnedMesh(skeleton);
      const head = makeSkinnedMesh(skeleton, { headArkit52: true });
      const hair = makeSkinnedMesh(skeleton, { proxyAttr: attrName });
      const rawProxy = hair.geometry.getAttribute(attrName);

      rig.mount('body', body);
      rig.mount('head', head);
      rig.mount('hair', hair, { hair: { alphaMode: 'mask' } });

      expect(hair.geometry.hasAttribute('proxyNormal')).toBe(true);
      expect(hair.geometry.getAttribute('proxyNormal')).toBe(rawProxy);

      // Compiled live hair vertex shader uses proxyNormal and NEVER falls back to (0, 0, 0) uHairCenter.
      const liveWgsl = compileMeshWgsl(hair);
      expect(liveWgsl.vertex).toContain('dot( proxyNormal, proxyNormal )');
      expect(liveWgsl.vertex).not.toContain('position - object.uHairCenter');

      // 3-draw card commit bake preserves proxyNormal on Hair_Cards.
      const baked3 = rig.commit();
      expect(baked3.drawCalls).toBe(3);
      expect(baked3.hairCards?.geometry.hasAttribute('proxyNormal')).toBe(true);
      expect(baked3.hairCards?.geometry.getAttribute('proxyNormal')).toBe(rawProxy);
      const cardWgsl = compileMeshWgsl(baked3.hairCards!);
      expect(cardWgsl.vertex).toContain('dot( proxyNormal, proxyNormal )');
      expect(cardWgsl.vertex).not.toContain('position - object.uHairCenter');

      // Direct 2-draw opaque bakeAvatar (without prior mount) also aliases _proxy_normal/_PROXY_NORMAL and merges it cleanly.
      const opaqueHair = makeSkinnedMesh(skeleton, {
        proxyAttr: attrName,
        material: createAvatarHairMaterial({ alphaMode: 'opaque', mode: 'cel' }),
      });
      const baked2 = bakeAvatar({ body, head, wearables: [opaqueHair] });
      expect(baked2.drawCalls).toBe(2);
      expect(baked2.bodyWearables.geometry.hasAttribute('proxyNormal')).toBe(true);
      const opaqueWgsl = compileMeshWgsl(baked2.bodyWearables);
      expect(opaqueWgsl.vertex).toContain('dot( proxyNormal, proxyNormal )');
      expect(opaqueWgsl.vertex).not.toContain('position - object.uHairCenter');

      expect(ensureHairProxyNormalAttribute(null)).toBe(false);
      baked2.dispose();
      rig.dispose();
    },
  );

  it('wires hair_flow -> flowMap and hair_depth -> depthMap (native rgb) cleanly with zero texture.clone()', () => {
    const skeleton = makeSkeleton('hips', 'head');
    const rig = new AvatarLiveRig(skeleton);
    const body = makeSkinnedMesh(skeleton);
    const head = makeSkinnedMesh(skeleton, { headArkit52: true });

    const hairAlbedo = makeKtx('hair_albedo', 4);
    const hairFlow = makeKtx('hair_flow', 4);
    const hairDepth = makeKtx('hair_depth', 4);
    const cloneSpies = [hairAlbedo, hairFlow, hairDepth].map(t => vi.spyOn(t, 'clone'));

    const gltfHairMaterial = new MeshStandardMaterial({
      name: 'Hair_Cards',
      map: hairAlbedo,
      normalMap: hairFlow,
      aoMap: hairDepth,
      roughnessMap: hairDepth,
      metalnessMap: hairDepth,
      alphaTest: 0.35,
    });
    gltfHairMaterial.userData = {
      flowMap: 'hair_flow',
      depthMap: 'hair_depth',
      depthMapChannels: 'rgb',
    };

    const hair = makeSkinnedMesh(skeleton, {
      material: gltfHairMaterial,
      proxyAttr: '_proxy_normal',
      hairMorphs: ['hatTuck', 'goggleTuck'],
    });

    rig.mount('body', body);
    rig.mount('head', head);
    // Even without explicit options.hair, glTF hair_flow/hair_depth + _proxy_normal auto-wire onto AvatarHairMaterial.
    rig.mount('hair', hair);

    const mountedMat = hair.material;
    assert.instanceOf(mountedMat, AvatarHairMaterial);
    expect(mountedMat.map).toBe(hairAlbedo);
    expect(mountedMat.flowMap).toBe(hairFlow);
    expect(mountedMat.depthMap).toBe(hairDepth);
    expect(mountedMat.depthMapChannels).toBe('rgb');
    expect(mountedMat.normalMap).toBeNull();
    expect(mountedMat.roughnessMap).toBeNull();
    expect(mountedMat.metalnessMap).toBeNull();
    expect(mountedMat.alphaMode).toBe('mask');
    expect(mountedMat.maskCutoff).toBeCloseTo(0.35, 6);

    const wgsl = compileMeshWgsl(hair);
    expect(wgsl.vertex).toContain('dot( proxyNormal, proxyNormal )');
    expect(wgsl.fragment).toContain('.xy * vec2<f32>( 2.0 )');
    expect(wgsl.binding('uStrandIdVariation')).toBe(mountedMat.uStrandIdVariation);

    // Committed 3-draw Hair_Cards preserves flowMap, depthMap, rgb strandId, and zero texture clones.
    const baked = rig.commit();
    expect(baked.drawCalls).toBe(3);
    expect(baked.hairCards?.material.flowMap).toBe(hairFlow);
    expect(baked.hairCards?.material.depthMap).toBe(hairDepth);
    expect(baked.hairCards?.material.depthMapChannels).toBe('rgb');

    for (const spy of cloneSpies) expect(spy).not.toHaveBeenCalled();
    rig.dispose();
  });
});

describe('Wave 2 Track 2B: hatTuck and goggleTuck morph drivers', () => {
  it('activates hatTuck for explorer-helmet, goggleTuck for forehead-goggles, and resets cleanly to 0 with zero permanent dent', () => {
    const skeleton = makeSkeleton('hips', 'head');
    const rig = new AvatarLiveRig(skeleton);
    const body = makeSkinnedMesh(skeleton);
    const head = makeSkinnedMesh(skeleton, { headArkit52: true });
    const hair = makeSkinnedMesh(skeleton, {
      hairMorphs: ['hatTuck', 'goggleTuck'],
      proxyAttr: '_proxy_normal',
    });

    rig.mount('body', body);
    rig.mount('head', head);
    rig.mount('hair', hair, { hair: { alphaMode: 'mask' } });

    const hatIdx = hair.morphTargetDictionary!.hatTuck!;
    const goggleIdx = hair.morphTargetDictionary!.goggleTuck!;

    // Helmet + tuck activates hatTuck only.
    expect(rig.setHairTuck({ headAccessory: 'explorer-helmet', hairMode: 'tuck' })).toEqual({
      hatTuck: 1, goggleTuck: 0, hideHair: false,
    });
    expect(hair.morphTargetInfluences![hatIdx]).toBe(1);
    expect(hair.morphTargetInfluences![goggleIdx]).toBe(0);
    expect(hair.visible).toBe(true);

    // Helmet + hide hides hair and zeroes both tucks.
    expect(rig.setHairTuck({ headAccessory: 'helmet_explorer', hairMode: 'hide' })).toEqual({
      hatTuck: 0, goggleTuck: 0, hideHair: true,
    });
    expect(hair.morphTargetInfluences![hatIdx]).toBe(0);
    expect(hair.morphTargetInfluences![goggleIdx]).toBe(0);
    expect(hair.visible).toBe(false);

    // Forehead goggles activates goggleTuck only and restores visibility.
    expect(rig.setHairTuck({ headAccessory: 'forehead-goggles' })).toEqual({
      hatTuck: 0, goggleTuck: 1, hideHair: false,
    });
    expect(hair.morphTargetInfluences![hatIdx]).toBe(0);
    expect(hair.morphTargetInfluences![goggleIdx]).toBe(1);
    expect(hair.visible).toBe(true);

    // Smoothly returns to exact 0 when unequipped (0 permanent dent).
    rig.setHairTuck({ headAccessory: null }, { smooth: true });
    expect(hair.morphTargetInfluences![goggleIdx]).toBe(1);
    expect(rig.stepHairTuck(0.05)).toBe(true);
    expect(hair.morphTargetInfluences![goggleIdx]).toBeGreaterThan(0);
    expect(hair.morphTargetInfluences![goggleIdx]).toBeLessThan(1);
    for (let i = 0; i < 60; i++) rig.stepHairTuck(1 / 60);
    expect(hair.morphTargetInfluences![hatIdx]).toBe(0);
    expect(hair.morphTargetInfluences![goggleIdx]).toBe(0);
    expect(rig.stepHairTuck(1 / 60)).toBe(false);

    // Preserved across 3-draw commit and synced on Hair_Cards.
    const baked = rig.commit();
    rig.setHairTuck({ headAccessory: 'goggles_forehead' });
    expect(baked.hairCards?.morphTargetInfluences![goggleIdx]).toBe(1);
    expect(baked.hairCards?.morphTargetInfluences![hatIdx]).toBe(0);
    rig.setHairTuck({ headAccessory: null });
    expect(baked.hairCards?.morphTargetInfluences![goggleIdx]).toBe(0);

    // Standalone alias helpers also work for snake_case morph targets.
    const snakeHair = makeSkinnedMesh(skeleton, { hairMorphs: ['hat_tuck', 'goggle_tuck'] });
    expect(setHairHatTuck(snakeHair, 0.5)).toBe(true);
    expect(setHairGoggleTuck(snakeHair, 0.75)).toBe(true);
    expect(snakeHair.morphTargetInfluences).toEqual([0.5, 0.75]);
    const applied = applyHairHeadgearTuck(snakeHair, { headAccessory: null });
    expect(applied).toMatchObject({ hatTuck: 0, goggleTuck: 0, hideHair: false, updatedHatTuck: true, updatedGoggleTuck: true });
    expect(snakeHair.morphTargetInfluences).toEqual([0, 0]);
    expect(resolveHairHeadgearTuck(undefined)).toEqual({ hatTuck: 0, goggleTuck: 0, hideHair: false });

    rig.dispose();
  });
});

describe('Wave 2 Track 2A: PoseCorrectNormalsUpdater + skinDetails + age01 on Explorer Head', () => {
  it('wires skinDetails, age01 wrinkles, and PoseCorrectNormalsUpdater on Explorer Head (<= 0.5 ms changed, 0 ms idle)', () => {
    const skeleton = makeSkeleton('hips', 'head');
    const body = makeSkinnedMesh(skeleton);

    // Realistic Explorer Head scale: 3,910 vertices with 52 sparse position-only ARKit morphs.
    const headGeo = new PlaneGeometry(0.25, 0.23, 45, 84);
    headGeo.computeTangents();
    const vertCount = headGeo.getAttribute('position').count;
    headGeo.setAttribute('skinIndex', new Uint16BufferAttribute(vertCount * 4, 4));
    const skinWeight = new Float32BufferAttribute(vertCount * 4, 4);
    for (let i = 0; i < vertCount; i++) skinWeight.setXYZW(i, 1, 0, 0, 0);
    headGeo.setAttribute('skinWeight', skinWeight);
    headGeo.morphTargetsRelative = true;
    headGeo.morphAttributes.position = ARKIT_NAMES.map((name, m) => {
      const delta = new Float32BufferAttribute(vertCount * 3, 3);
      delta.name = name;
      for (let j = 0; j < 880; j++) {
        delta.setXYZ(
          (j + m * 239) % vertCount,
          0.00004 * Math.cos((j + m) * 0.11),
          0.00006 * Math.sin(j * 0.01 + m),
          0.00017 * Math.sin((j + m) * 0.06),
        );
      }
      return delta;
    });

    const wrinkleMap = makeLinearRgba(128);
    const cosmeticDecalMap = makeLinearRgba(512);
    const microPoreMap = makeLinearRgba(128);
    const tintMaskMap = makeLinearRgba(64);
    const headMat = createAvatarMaterial({
      tintMode: 'head-skin-iris',
      tintMaskMap,
      tints: ['#e6be9e', '#4e9eb9', '#000000', '#000000'],
      tintStrength: 1,
      skinSssStrength: 0.42,
      wrinkleMap,
      cosmeticDecalMap,
      microPoreMap,
      liveRegions: false,
    });
    const head = new SkinnedMesh(headGeo, headMat);
    head.bind(skeleton, new Matrix4());
    const restNormals = (headGeo.getAttribute('normal') as BufferAttribute).array.slice();

    const hair = makeSkinnedMesh(skeleton, { hairMorphs: ['hatTuck', 'goggleTuck'], proxyAttr: '_proxy_normal' });
    const rig = new AvatarLiveRig(skeleton);
    rig.mount('body', body);
    rig.mount('head', head);
    rig.mount('hair', hair, { hair: { alphaMode: 'mask' } });

    // applyRecipe wires skinDetails, age01 wrinkles, palette, and headgear tuck onto Head & Hair live.
    rig.applyRecipe({
      ...DEFAULT_AVATAR_RECIPE,
      proportions: { ...DEFAULT_AVATAR_RECIPE.proportions, age01: 0.7 },
      skinDetails: {
        undertone: 'cool',
        freckles: 0.45,
        lipTintHex: '#c14b5f',
        lipTintStrength: 0.65,
        eyeAccentStrength: 0.5,
        blushStrength: 0.4,
        facialMark: 'cheek_scar',
      },
      wearables: {
        ...DEFAULT_AVATAR_RECIPE.wearables,
        headAccessory: 'goggles_forehead',
      },
    });

    expect(headMat.uSkinUndertone.value).toBe(-1);
    expect(headMat.uFreckles.value).toBeCloseTo(0.45, 6);
    expect(headMat.uLipTintStrength.value).toBeCloseTo(0.65, 6);
    expect(headMat.uEyeAccentStrength.value).toBeCloseTo(0.5, 6);
    expect(headMat.uBlushStrength.value).toBeCloseTo(0.4, 6);
    expect(headMat.uFacialMarkIndex.value).toBe(FACIAL_MARK_INDEX.cheek_scar);
    expect(headMat.uWrinkleWeights.value.x).toBeGreaterThan(0.2);
    expect(hair.morphTargetInfluences![hair.morphTargetDictionary!.goggleTuck!]).toBe(1);

    // PoseCorrectNormalsUpdater attaches lazily to Explorer Head.
    const updater = rig.getHeadPoseNormalsUpdater();
    assert.instanceOf(updater, PoseCorrectNormalsUpdater);
    expect(updater.vertexCount).toBe(3910);

    // Expression change updates both normals and uWrinkleWeights (Explorer order: R=forehead, G=glabella, B=crowsFeet, A=nasolabial).
    const changed = rig.setArkitWeights({
      browInnerUp: 0.75,
      browDownRight: 0.65,
      eyeSquintLeft: 0.6,
      mouthSmileLeft: 0.85,
    });
    expect(changed).toBe(true);
    expect(headMat.uWrinkleWeights.value.x).toBeGreaterThan(0.75); // forehead
    expect(headMat.uWrinkleWeights.value.y).toBeGreaterThan(0.65); // glabella
    expect(headMat.uWrinkleWeights.value.z).toBeGreaterThan(0.6);  // crowsFeet
    expect(headMat.uWrinkleWeights.value.w).toBeGreaterThan(0.85); // nasolabial

    // Idle frame with identical weights is a strict 0 ms no-op with zero attribute version bump.
    const normalAttr = headGeo.getAttribute('normal') as BufferAttribute;
    const versionAfterChange = normalAttr.version;
    expect(rig.updateHeadExpressionNormals()).toBe(false);
    expect(updater.lastUpdateMs).toBe(0);
    expect(normalAttr.version).toBe(versionAfterChange);

    // Benchmark warmed changed updates across 52 active ARKit channels: median <= 0.5 ms (<= 3 ms on CI).
    const poses = Array.from({ length: 64 }, (_, i) =>
      Array.from({ length: ARKIT_COUNT }, (_, m) => 0.5 + 0.49 * Math.sin(i * 0.13 + m)));
    const samples: number[] = [];
    for (let i = -120; i < 200; i++) {
      const start = performance.now();
      rig.setArkitWeights(poses[i & 63]!);
      const elapsed = performance.now() - start;
      if (i >= 0) samples.push(elapsed);
    }
    const medianMs = percentile(samples, 0.5);
    expect(medianMs).toBeLessThanOrEqual(process.env.CI ? 3 : 0.5);

    // Idle check immediately after benchmark is still 0 ms no-op.
    const versionBeforeIdle = normalAttr.version;
    expect(rig.updateHeadExpressionNormals()).toBe(false);
    expect(updater.lastUpdateMs).toBe(0);
    expect(normalAttr.version).toBe(versionBeforeIdle);

    // Disposal restores authored rest normals cleanly.
    rig.dispose();
    expect(normalAttr.array).toEqual(restNormals);
    expect(head.morphTargetInfluences![ARKIT_INDEX.mouthSmileLeft]).toBeDefined();
    headMat.dispose();
  });
});

describe('Wave 2 Track 2B: shared hair headFits and active weighted spring-chain binding', () => {
  function buildBaseSkeleton(headY: number): { skeleton: Skeleton; headBone: Bone } {
    const hips = Object.assign(new Bone(), { name: 'hips' });
    hips.position.set(0, 0.95, 0);
    const spine = Object.assign(new Bone(), { name: 'spine' });
    spine.position.set(0, 0.35, 0);
    const headBone = Object.assign(new Bone(), { name: 'head' });
    headBone.position.set(0, headY - 1.30, 0);
    hips.add(spine);
    spine.add(headBone);
    hips.updateMatrixWorld(true);
    return { skeleton: new Skeleton([hips, spine, headBone]), headBone };
  }

  function buildSharedHairFixture(clearance: HairClearanceMetadata, chainPrefix = 'hair_00'): SkinnedMesh {
    const [shx, shy, shz] = clearance.sourceHeadM!;
    const head = Object.assign(new Bone(), { name: 'head' });
    head.position.set(shx, shy, shz);
    const spring0 = Object.assign(new Bone(), { name: `${chainPrefix}_0` });
    spring0.position.set(0.04, 0.08, -0.05);
    const spring1 = Object.assign(new Bone(), { name: `${chainPrefix}_1` });
    spring1.position.set(0.01, -0.06, -0.03);
    // Unweighted spring end handle must NOT be appended to the skin palette.
    const springEnd = Object.assign(new Bone(), { name: `${chainPrefix}_end` });
    springEnd.position.set(0, -0.04, -0.01);
    head.add(spring0);
    spring0.add(spring1);
    spring1.add(springEnd);
    head.updateMatrixWorld(true);
    const hairSkeleton = new Skeleton([head, spring0, spring1, springEnd]);

    const g = new BufferGeometry();
    // Vertex 0 weighted to head(0); vertex 1 weighted to spring0(1); vertex 2 weighted to spring1(2).
    // Vertex weights NEVER touch springEnd(3).
    g.setAttribute('position', new Float32BufferAttribute([
      shx + 0.05, shy + 0.10, shz + 0.04,
      shx + 0.06, shy + 0.02, shz - 0.06,
      shx + 0.07, shy - 0.04, shz - 0.08,
    ], 3));
    const nLen = Math.hypot(0.6, 0.8, 0);
    g.setAttribute('normal', new Float32BufferAttribute([
      0.6 / nLen, 0.8 / nLen, 0,
      0.6 / nLen, 0.8 / nLen, 0,
      0.6 / nLen, 0.8 / nLen, 0,
    ], 3));
    g.setAttribute('_proxy_normal', new Float32BufferAttribute([
      0.6 / nLen, 0.8 / nLen, 0,
      0.6 / nLen, 0.8 / nLen, 0,
      0.6 / nLen, 0.8 / nLen, 0,
    ], 3));
    g.setAttribute('tangent', new Float32BufferAttribute([
      0, 0.6, 0.8, -1,
      0, 0.6, 0.8, 1,
      0, 0.6, 0.8, -1,
    ], 4));
    g.setAttribute('uv', new Float32BufferAttribute([0, 0, 1, 0, 0, 1], 2));
    g.setAttribute('skinIndex', new Uint16BufferAttribute([
      0, 0, 0, 0,
      1, 0, 0, 0,
      2, 3, 0, 0,
    ], 4));
    g.setAttribute('skinWeight', new Float32BufferAttribute([
      1, 0, 0, 0,
      1, 0, 0, 0,
      1, 0, 0, 0,
    ], 4));
    g.setIndex([0, 1, 2]);
    g.morphTargetsRelative = true;
    const hatDelta = new Float32BufferAttribute([0.01, -0.02, -0.01, 0.01, -0.02, -0.01, 0.01, -0.02, -0.01], 3);
    hatDelta.name = 'hatTuck';
    const goggleDelta = new Float32BufferAttribute([0, -0.01, -0.015, 0, -0.01, -0.015, 0, -0.01, -0.015], 3);
    goggleDelta.name = 'goggleTuck';
    g.morphAttributes.position = [hatDelta, goggleDelta];

    const mesh = new SkinnedMesh(g, new MeshStandardMaterial({ name: 'Hair_Cards' }));
    mesh.name = 'Body_Hair';
    mesh.userData.clearance = clearance;
    mesh.bind(hairSkeleton, new Matrix4());
    return mesh;
  }

  it('applies manifest headFits scale/offset and binds only active weighted spring chains across feminine, masculine, and human bases', () => {
    const hairManifestPath = resolve(REPO_ROOT, 'assets-library/wearables/protagonist-hair/manifest.json');
    const hairManifest = JSON.parse(readFileSync(hairManifestPath, 'utf8')) as {
      metadata: {
        styles: string[];
        morphTargets: string[];
        stylesClearance: Record<string, HairClearanceMetadata>;
      };
    };

    expect(hairManifest.metadata.styles).toEqual([...CANONICAL_HAIRSTYLE_IDS]);
    expect(hairManifest.metadata.morphTargets).toEqual(['hatTuck', 'goggleTuck']);

    const sweptClearance = hairManifest.metadata.stylesClearance.hair_swept_part!;
    const femFit = resolveHairHeadFit(sweptClearance, 'protagonist-feminine');
    const mascFit = resolveHairHeadFit(sweptClearance, 'protagonist-masculine');
    const humanFit = resolveHairHeadFit(sweptClearance, 'protagonist-human');
    expect(femFit.scale).toEqual([0.9131, 0.8849, 0.8927]);
    expect(femFit.offsetM).toEqual([0, 0.000267, 0.00167]);
    expect(mascFit.scale).toEqual([1, 1, 1]);
    expect(humanFit.scale).toEqual([1, 1, 1]);

    // Mount onto protagonist-feminine with different head height and animated head rotation.
    const femHeadY = 1.51;
    const { skeleton: femSkel, headBone: femHead } = buildBaseSkeleton(femHeadY);
    // Simulate an animated pose on the head bone before mounting hair.
    femHead.rotation.y = 0.45;
    femHead.updateMatrixWorld(true);

    const hairA = buildSharedHairFixture(sweptClearance, 'hair_00');
    const sourcePosBefore = Array.from(hairA.geometry.getAttribute('position').array);
    const rig = new AvatarLiveRig(femSkel, undefined, { baseAssetId: 'protagonist-feminine' });
    const body = makeSkinnedMesh(femSkel);
    const head = makeSkinnedMesh(femSkel, { headArkit52: true });
    rig.mount('body', body);
    rig.mount('head', head);
    rig.mount('hair', hairA, { hair: { alphaMode: 'mask' } });

    // Only the 2 active weighted spring joints are appended (hair_00_end is excluded from skin palette).
    expect(femSkel.bones.map(b => b.name)).toEqual(['hips', 'spine', 'head', 'hair_00_0', 'hair_00_1']);
    expect(femSkel.bones.find(b => b.name === 'hair_00_end')).toBeUndefined();
    expect(femSkel.boneInverses).toHaveLength(5);

    // Source GLB positions stay 100% unmutated; mounted geometry matches binding.py exact formulas.
    const mountedPos = hairA.geometry.getAttribute('position');
    const [sx, sy, sz] = femFit.scale;
    const [ox, oy, oz] = femFit.offsetM;
    expect(mountedPos.getX(0)).toBeCloseTo(0 + ox + 0.05 * sx, 6);
    expect(mountedPos.getY(0)).toBeCloseTo(femHeadY + oy + 0.10 * sy, 6);
    expect(mountedPos.getZ(0)).toBeCloseTo(0 + oz + 0.04 * sz, 6);

    // Inverse-transpose normals & proxyNormals: normalize(n / scale).
    const expN = new Vector3(0.6 / sx, 0.8 / sy, 0).normalize();
    const mountedN = hairA.geometry.getAttribute('normal');
    const mountedProxy = hairA.geometry.getAttribute('proxyNormal');
    expect(mountedN.getX(0)).toBeCloseTo(expN.x, 5);
    expect(mountedN.getY(0)).toBeCloseTo(expN.y, 5);
    expect(mountedProxy.getX(0)).toBeCloseTo(expN.x, 5);
    expect(mountedProxy.getY(0)).toBeCloseTo(expN.y, 5);

    // Tangent direction scales with scale and preserves handedness w.
    const expT = new Vector3(0, 0.6 * sy, 0.8 * sz).normalize();
    const mountedT = hairA.geometry.getAttribute('tangent');
    expect(mountedT.getY(0)).toBeCloseTo(expT.y, 5);
    expect(mountedT.getZ(0)).toBeCloseTo(expT.z, 5);
    expect(mountedT.getW(0)).toBe(-1);
    expect(mountedT.getW(1)).toBe(1);

    // Morph targets (hatTuck, goggleTuck) are scaled cleanly by headFit.scale.
    const mountedHatMorph = hairA.geometry.morphAttributes.position![0]!;
    expect(mountedHatMorph.getX(0)).toBeCloseTo(0.01 * sx, 6);
    expect(mountedHatMorph.getY(0)).toBeCloseTo(-0.02 * sy, 6);
    expect(mountedHatMorph.getZ(0)).toBeCloseTo(-0.01 * sz, 6);

    // Skin indices remap onto [head=2, hair_00_0=3, hair_00_1=4].
    const mountedSkin = hairA.geometry.getAttribute('skinIndex');
    expect(mountedSkin.getX(0)).toBe(2);
    expect(mountedSkin.getX(1)).toBe(3);
    expect(mountedSkin.getX(2)).toBe(4);

    // Appended spring bone rest bind-inverse position matches origin + (src - sourceHeadM) * scale
    // regardless of the head bone's live animation rotation.
    const spring0BindWorld = femSkel.boneInverses[3]!.clone().invert();
    const spring0BindPos = new Vector3().setFromMatrixPosition(spring0BindWorld);
    expect(spring0BindPos.x).toBeCloseTo(ox + 0.04 * sx, 6);
    expect(spring0BindPos.y).toBeCloseTo(femHeadY + oy + 0.08 * sy, 6);
    expect(spring0BindPos.z).toBeCloseTo(oz - 0.05 * sz, 6);

    // Swapping to a second hairstyle detaches hairA's spring bones cleanly (0 joint leaks).
    const hairB = buildSharedHairFixture(hairManifest.metadata.stylesClearance.hair_coily_locs!, 'locs_00');
    rig.mount('hair', hairB, { hair: { alphaMode: 'mask' } });
    expect(femSkel.bones.map(b => b.name)).toEqual(['hips', 'spine', 'head', 'locs_00_0', 'locs_00_1']);
    expect(Array.from(hairA.geometry.getAttribute('position').array)).toEqual(sourcePosBefore);

    // Committing 3-draw Hair_Cards succeeds with appended active spring chains on the shared skeleton.
    const baked = rig.commit();
    expect(baked.drawCalls).toBe(3);
    expect(baked.hairCards?.skeleton).toBe(femSkel);

    // Unmounting hair / disposing rig removes appended spring bones back to exact base count.
    rig.dispose();
    expect(femSkel.bones.map(b => b.name)).toEqual(['hips', 'spine', 'head']);
    expect(femSkel.boneInverses).toHaveLength(3);

    // Standalone bindSharedHairToSkeleton works on protagonist-human (identity scale, target head pivot shift) and detaches cleanly.
    const { skeleton: humanSkel } = buildBaseSkeleton(1.60);
    const hairHuman = buildSharedHairFixture(sweptClearance, 'human_hair');
    const bound = bindSharedHairToSkeleton(hairHuman, humanSkel, { baseAssetId: 'protagonist-human' });
    expect(bound.activeSpringJointNames).toEqual(['human_hair_0', 'human_hair_1']);
    expect(humanSkel.bones.map(b => b.name)).toEqual(['hips', 'spine', 'head', 'human_hair_0', 'human_hair_1']);
    expect(hairHuman.geometry.getAttribute('position').getY(0)).toBeCloseTo(1.60 + 0.10, 6);
    bound.detach();
    expect(humanSkel.bones.map(b => b.name)).toEqual(['hips', 'spine', 'head']);

    // resolveHairClearanceOffset scales and offsets foreheadOffsetM when baseAssetId is supplied.
    const unscaled = resolveHairClearanceOffset(sweptClearance);
    const femClearance = resolveHairClearanceOffset(sweptClearance, 'protagonist-feminine');
    expect(new Vector3().setFromMatrixPosition(unscaled).y).toBeCloseTo(0.008, 6);
    expect(new Vector3().setFromMatrixPosition(femClearance).y).toBeCloseTo(0.008 * sy + oy, 6);
    expect(new Vector3().setFromMatrixPosition(femClearance).z).toBeCloseTo(0.0015 * sz + oz, 6);
  });
});
