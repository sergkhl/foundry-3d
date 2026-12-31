import { assert, describe, expect, it, vi } from 'vitest';
import {
  AmbientLight, AttachedBindMode, Bone, BoxGeometry, BufferGeometry, Color, CompressedTexture,
  DirectionalLight, DoubleSide, Float32BufferAttribute, FrontSide, Group, HemisphereLight,
  LinearSRGBColorSpace, Matrix4, Mesh, MeshStandardMaterial, PerspectiveCamera, PlaneGeometry,
  RGBAFormat, RGBA_ASTC_4x4_Format, SRGBColorSpace, Scene, Skeleton, SkinnedMesh, Texture,
  Uint16BufferAttribute, Uint8BufferAttribute, UnsignedByteType, Vector3, WGSLNodeBuilder, WebGPURenderer,
  type Light, type Material, type Node,
} from 'three/webgpu';
import { lights, uniform } from 'three/tsl';
import * as runtimeExports from '../index.ts';
import {
  ARKIT_NAMES, AvatarHairMaterial, AvatarLiveRig, AvatarMaterial, AvatarVisorMaterial,
  CANONICAL_HAIR_MODES, CANONICAL_HEAD_ACCESSORY_IDS, DEFAULT_AVATAR_RECIPE, DEFAULT_HAIR_MODE,
  DEFAULT_VISOR_OPACITY, VISOR_OPACITY_MAX, VISOR_OPACITY_MIN,
  bakeAvatar, bindPortraitBust, createAvatarHairMaterial,
  createAvatarMaterial, createAvatarVisorMaterial, createRigidSocketBatch, isCanonicalHairMode,
  isCanonicalHeadAccessoryId, parseAvatarRecipe, resolveHairClearanceOffset, setHairHatTuck,
  type PortraitBindingHints, type PortraitGltfSource,
} from '../index.ts';

function compileWgsl(material: Material, sceneLights: Light[] = [new DirectionalLight(), new AmbientLight(), new HemisphereLight()]) {
  const renderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement });
  Object.assign(renderer, { hasFeature: () => false, _bindings: { getSharedBindGroup: (g: unknown) => g } });
  const builder = new WGSLNodeBuilder(new Mesh(new PlaneGeometry(), material), renderer) as WGSLNodeBuilder & {
    scene: Scene; lightsNode: ReturnType<typeof lights>; getUniformBufferLimit(): number;
    build(): void; vertexShader: string; fragmentShader: string;
    uniforms: { fragment: { name: string; node: Node }[] };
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

function makeSkinned(skeleton: Skeleton, options: {
  triangles?: number;
  head?: boolean;
  hatTuckMorph?: 'hatTuck' | 'hat_tuck';
  material?: Material;
} = {}) {
  const triangles = options.triangles ?? 1;
  const g = new BufferGeometry();
  const n = triangles * 3;
  const p = new Float32BufferAttribute(n * 3, 3);
  const uvAttr = new Float32BufferAttribute(n * 2, 2);
  const weights = new Float32BufferAttribute(n * 4, 4);
  for (let i = 0; i < n; i++) {
    const x = Number(i % 3 === 1), y = Number(i % 3 === 2);
    p.setXYZ(i, Math.floor(i / 3) * 2 + x, y, 0);
    uvAttr.setXY(i, x, y);
    weights.setXYZW(i, 1, 0, 0, 0);
  }
  g.setAttribute('position', p);
  g.setAttribute('uv', uvAttr);
  g.setAttribute('skinWeight', weights);
  g.setAttribute('skinIndex', new Uint16BufferAttribute(n * 4, 4));
  g.setIndex(Array.from({ length: n }, (_, i) => i));
  if (options.head) {
    g.morphTargetsRelative = true;
    g.morphAttributes.position = ARKIT_NAMES.map(name => Object.assign(new Float32BufferAttribute(n * 3, 3), { name }));
  } else if (options.hatTuckMorph) {
    g.morphTargetsRelative = true;
    const delta = new Float32BufferAttribute(n * 3, 3);
    for (let i = 0; i < n; i++) delta.setXYZ(i, 0, -0.02, -0.01);
    delta.name = options.hatTuckMorph;
    g.morphAttributes.position = [delta];
  }
  const mesh = new SkinnedMesh(g, options.material ?? new MeshStandardMaterial());
  mesh.bind(skeleton, new Matrix4());
  return mesh;
}

function makeKtx(seed: number, size = 4) {
  return new CompressedTexture([{
    width: size, height: size, data: new Uint8Array(size * size).fill(seed),
  }], size, size, RGBA_ASTC_4x4_Format);
}

describe('AvatarVisorMaterial (Electrochromic TSL HUD Visor)', () => {
  it('compiles WGSL in clear (0.15) and dark HUD (0.95) modes with procedural peripheral fallback and cel Fresnel', () => {
    const sharedCel = uniform(0).setName('sharedVisorCel');
    const visor = createAvatarVisorMaterial({
      visorOpacity: 0.15,
      hudEmissiveHex: '#3ce0ff',
      hudEmissiveIntensity: 1.5,
      celStrength: sharedCel,
    });
    expect(visor).toBeInstanceOf(AvatarVisorMaterial);
    expect(visor.transparent).toBe(true);
    expect(visor.depthWrite).toBe(false);
    expect(visor.side).toBe(FrontSide);
    expect(visor.roughness).toBeCloseTo(0.06, 6);
    expect(visor.clearcoat).toBe(1);
    expect(visor.uVisorOpacity.value).toBeCloseTo(0.15, 6);
    expect(visor.uHudEmissiveColor.value).toEqual(new Color('#3ce0ff'));
    expect(visor.uHudEmissiveIntensity.value).toBeCloseTo(1.5, 6);
    expect(visor.uBaseTintColor.value).toEqual(new Color('#0b121c'));
    expect(visor.uCelStrength).toBe(sharedCel);

    const code = compileWgsl(visor);
    expect(code.fragment).toContain('object.uVisorOpacity');
    expect(code.fragment).toContain('object.uHudEmissiveColor');
    expect(code.fragment).toContain('object.uHudEmissiveIntensity');
    expect(code.fragment).toContain('object.uBaseTintColor');
    expect(code.fragment).toContain('object.sharedVisorCel');
    expect(code.fragment).toContain('3.2');
    expect(code.fragment).toContain('0.65');
    expect(code.fragment).toContain('1.45');
    expect(code.fragment).not.toContain('textureSample(');

    // Live updates mutate uniforms in place with strict clamping and zero material version bump.
    const version = visor.version;
    visor.setVisorOpacity(0.95);
    expect(visor.uVisorOpacity.value).toBeCloseTo(0.95, 6);
    visor.setVisorOpacity(0.01);
    expect(visor.uVisorOpacity.value).toBeCloseTo(VISOR_OPACITY_MIN, 6);
    visor.setVisorOpacity(2.5);
    expect(visor.uVisorOpacity.value).toBeCloseTo(VISOR_OPACITY_MAX, 6);
    visor.setVisorOpacity(Number.NaN);
    expect(visor.uVisorOpacity.value).toBeCloseTo(DEFAULT_VISOR_OPACITY, 6);
    visor.setHudEmissiveHex('#e5c37a');
    expect(visor.uHudEmissiveColor.value).toEqual(new Color('#e5c37a'));
    visor.setCelStrength(1);
    expect(sharedCel.value).toBe(1);
    visor.setCelStrength(-4);
    expect(sharedCel.value).toBe(0);
    expect(visor.version).toBe(version);
    visor.dispose();
  });

  it('samples hudMaskMap and preserves zero texture.clone() on copy() and clone()', () => {
    const hudMaskMap = new Texture();
    hudMaskMap.colorSpace = LinearSRGBColorSpace;
    const prevMap = new Texture();
    const cloneSpy = vi.spyOn(hudMaskMap, 'clone');
    const prevCopySpy = vi.spyOn(prevMap, 'copy');

    const source = createAvatarVisorMaterial({
      visorOpacity: 0.85,
      hudEmissiveHex: '#ffaa33',
      hudEmissiveIntensity: 1.8,
      baseTintHex: '#081018',
      hudMaskMap,
      celStrength: 1,
    });
    const reused = createAvatarVisorMaterial({ hudMaskMap: prevMap });
    const sourceCode = compileWgsl(source);
    expect(sourceCode.fragment).toContain('textureSample(');

    for (const copy of [source.clone(), reused.copy(source)]) {
      expect(copy.hudMaskMap).toBe(hudMaskMap);
      expect(copy.uVisorOpacity.value).toBeCloseTo(0.85, 6);
      expect(copy.uHudEmissiveColor.value).toEqual(new Color('#ffaa33'));
      expect(copy.uHudEmissiveIntensity.value).toBeCloseTo(1.8, 6);
      expect(copy.uBaseTintColor.value).toEqual(new Color('#081018'));
      expect(copy.uCelStrength.value).toBe(1);
      expect(copy.uVisorOpacity).not.toBe(source.uVisorOpacity);
      expect(compileWgsl(copy).fragment).toBe(sourceCode.fragment);
      copy.setVisorOpacity(0.2);
      copy.dispose();
    }
    expect(source.uVisorOpacity.value).toBeCloseTo(0.85, 6);
    expect(cloneSpy).not.toHaveBeenCalled();
    expect(prevCopySpy).not.toHaveBeenCalled();
    source.dispose();
  });
});

describe('Native 3-draw card commit bake, hatTuck, and clearance offsets', () => {
  it('commits alpha-tested hair cards as draw 3 with hatTuck preserved vs 2-draw opaque cel bake', () => {
    expect('bakeAvatarToTwoDrawCalls' in runtimeExports).toBe(false);
    expect(typeof bakeAvatar).toBe('function');
    const skeleton = makeSkeleton('hips', 'head');
    const body = makeSkinned(skeleton, { triangles: 2 });
    const head = makeSkinned(skeleton, { triangles: 1, head: true });
    const jacket = makeSkinned(skeleton, { triangles: 1 });
    const hairMap = makeKtx(11);
    const hairFlow = makeKtx(22);
    const hairMapCloneSpy = vi.spyOn(hairMap, 'clone');
    const hairFlowCloneSpy = vi.spyOn(hairFlow, 'clone');

    const cardHairMat = createAvatarHairMaterial({
      alphaMode: 'mask',
      alphaCutoff: 0.41,
      map: hairMap,
      flowMap: hairFlow,
      tints: ['#2f2926', '#403834', '#504640', '#1d1917'],
    });
    const cardHair = makeSkinned(skeleton, {
      triangles: 2,
      hatTuckMorph: 'hatTuck',
      material: cardHairMat,
    });
    cardHair.morphTargetInfluences![0] = 0.35;

    const baked3 = bakeAvatar({
      body,
      head,
      wearables: [jacket, cardHair],
      material: { mode: 'cel' },
    });

    expect(baked3.drawCalls).toBe(3);
    expect(baked3.hairCards).toBeDefined();
    expect(baked3.group.children).toEqual([baked3.bodyWearables, baked3.head, baked3.hairCards]);
    expect(baked3.group.children.map(c => c.name)).toEqual(['Body_Wearables', 'Head', 'Hair_Cards']);
    expect(baked3.hairCards!.skeleton).toBe(skeleton);
    expect(baked3.hairCards!.bindMode).toBe(AttachedBindMode);
    expect(baked3.hairCards!.material).toBeInstanceOf(AvatarHairMaterial);
    expect(baked3.hairCards!.material.alphaMode).toBe('mask');
    expect(baked3.hairCards!.material.alphaTest).toBeCloseTo(0.41, 6);
    expect(baked3.hairCards!.material.uCelStrength).toBe(baked3.bodyWearables.material.uCelStrength);
    expect(baked3.hairCards!.material.uCelStrength.value).toBe(1);
    assert.instanceOf(baked3.head.material, AvatarMaterial);
    expect(baked3.head.material.uCelStrength).toBe(baked3.bodyWearables.material.uCelStrength);
    expect(baked3.hairCards!.material.map).toBe(hairMap);
    expect(baked3.hairCards!.material.flowMap).toBe(hairFlow);
    expect(hairMapCloneSpy).not.toHaveBeenCalled();
    expect(hairFlowCloneSpy).not.toHaveBeenCalled();

    // Preserves hatTuck morph target and detaches influences from source mesh.
    expect(baked3.hairCards!.geometry.morphAttributes.position).toHaveLength(1);
    expect(baked3.hairCards!.morphTargetDictionary).toEqual({ hatTuck: 0 });
    expect(baked3.hairCards!.morphTargetInfluences![0]).toBeCloseTo(0.35, 6);
    expect(setHairHatTuck(baked3.hairCards, 1.4)).toBe(true);
    expect(baked3.hairCards!.morphTargetInfluences![0]).toBe(1);
    expect(cardHair.morphTargetInfluences![0]).toBeCloseTo(0.35, 6);
    expect(setHairHatTuck(baked3.group, -0.5)).toBe(true);
    expect(baked3.hairCards!.morphTargetInfluences![0]).toBe(0);
    expect(setHairHatTuck(baked3.group, 0.72)).toBe(true);
    expect(baked3.hairCards!.morphTargetInfluences![0]).toBeCloseTo(0.72, 6);

    // Supports hat_tuck alias and safely returns false on null or morphless meshes.
    const aliasHair = makeSkinned(skeleton, { triangles: 1, hatTuckMorph: 'hat_tuck' });
    expect(setHairHatTuck(aliasHair, 0.65)).toBe(true);
    expect(aliasHair.morphTargetInfluences![0]).toBeCloseTo(0.65, 6);
    expect(setHairHatTuck(null, 1)).toBe(false);
    expect(setHairHatTuck(body, 1)).toBe(false);

    // Disposal releases owned hairCards material without touching source material/geometry/maps.
    const sourceMatDispose = vi.spyOn(cardHairMat, 'dispose');
    const sourceGeoDispose = vi.spyOn(cardHair.geometry, 'dispose');
    const sourceMapDispose = vi.spyOn(hairMap, 'dispose');
    const committedHairMatDispose = vi.spyOn(baked3.hairCards!.material, 'dispose');
    baked3.dispose();
    baked3.dispose();
    expect(committedHairMatDispose).toHaveBeenCalledOnce();
    expect(sourceMatDispose).not.toHaveBeenCalled();
    expect(sourceGeoDispose).not.toHaveBeenCalled();
    expect(sourceMapDispose).not.toHaveBeenCalled();

    // 2-draw opaque cel commit bake merges opaque hair into Body_Wearables.
    const opaqueHair = makeSkinned(skeleton, {
      triangles: 1,
      material: createAvatarHairMaterial({ alphaMode: 'opaque', mode: 'cel' }),
    });
    const baked2 = bakeAvatar({ body, head, wearables: [opaqueHair] });
    expect(baked2.drawCalls).toBe(2);
    expect(baked2.hairCards).toBeUndefined();
    expect(baked2.group.children).toEqual([baked2.bodyWearables, baked2.head]);
    baked2.dispose();
  });

  it('computes resolveHairClearanceOffset and integrates cleanly with RigidSocketBatch', () => {
    expect(resolveHairClearanceOffset().equals(new Matrix4())).toBe(true);
    expect(resolveHairClearanceOffset({ foreheadOffsetM: [Number.NaN, 0.01, Infinity], foreheadPitchRad: Number.NaN })
      .elements[13]).toBeCloseTo(0.01, 6);

    const clearance = resolveHairClearanceOffset({
      foreheadOffsetM: [0.002, 0.018, 0.014],
      foreheadPitchRad: -0.22,
    });
    const expected = new Matrix4().makeRotationX(-0.22).setPosition(0.002, 0.018, 0.014);
    for (let i = 0; i < 16; i++) {
      expect(clearance.elements[i]).toBeCloseTo(expected.elements[i]!, 6);
    }

    const scene = new Scene();
    const head = new Group();
    head.position.set(0, 1.56, 0);
    const socketForehead = new Group();
    socketForehead.name = 'Socket_Forehead';
    socketForehead.position.set(0, 0.11, 0.09);
    head.add(socketForehead);
    scene.add(head);

    const batch = createRigidSocketBatch({ maxInstances: 4, maxVertices: 512, maxIndices: 1536 });
    scene.add(batch.mesh);
    const gogglesGeo = new BoxGeometry(0.14, 0.05, 0.06);
    const id = batch.addAttachment(socketForehead, gogglesGeo, clearance);
    batch.updateMatrices();
    expect(batch.drawCallCount).toBe(1);

    const actual = batch.getInstanceMatrix(id);
    const expectedWorld = socketForehead.matrixWorld.clone().multiply(clearance);
    const expectedLocal = batch.mesh.matrixWorld.clone().invert().multiply(expectedWorld);
    for (let i = 0; i < 16; i++) {
      expect(actual.elements[i]).toBeCloseTo(expectedLocal.elements[i]!, 6);
    }
    const pos = new Vector3().setFromMatrixPosition(actual);
    expect(pos.x).toBeCloseTo(0.002, 6);
    expect(pos.y).toBeCloseTo(1.56 + 0.11 + 0.018, 6);
    expect(pos.z).toBeCloseTo(0.09 + 0.014, 6);

    batch.dispose();
    gogglesGeo.dispose();
  });
});

describe('AvatarRecipe Wave 2 visorOpacity and hairMode contracts', () => {
  it('exports canonical constants and strictly validates and clamps visorOpacity and hairMode', () => {
    expect(VISOR_OPACITY_MIN).toBe(0.15);
    expect(VISOR_OPACITY_MAX).toBe(0.95);
    expect(DEFAULT_VISOR_OPACITY).toBe(0.25);
    expect(CANONICAL_HAIR_MODES).toEqual(['tuck', 'hide']);
    expect(DEFAULT_HAIR_MODE).toBe('tuck');
    expect(CANONICAL_HEAD_ACCESSORY_IDS).toEqual(['goggles_forehead', 'helmet_explorer']);
    expect(isCanonicalHairMode('tuck')).toBe(true);
    expect(isCanonicalHairMode('hide')).toBe(true);
    expect(isCanonicalHairMode('invalid')).toBe(false);
    expect(isCanonicalHeadAccessoryId('goggles_forehead')).toBe(true);
    expect(isCanonicalHeadAccessoryId('helmet_explorer')).toBe(true);
    expect(isCanonicalHeadAccessoryId('crown')).toBe(false);

    // Default recipe includes defaults and round-trips idempotently.
    expect(DEFAULT_AVATAR_RECIPE.wearables.visorOpacity).toBe(0.25);
    expect(DEFAULT_AVATAR_RECIPE.wearables.hairMode).toBe('tuck');
    expect(parseAvatarRecipe(DEFAULT_AVATAR_RECIPE)).toEqual(DEFAULT_AVATAR_RECIPE);

    // Existing 1.0.0 recipes omitting Wave 2 fields remain valid.
    const { visorOpacity: _vo, hairMode: _hm, ...legacyWearables } = DEFAULT_AVATAR_RECIPE.wearables;
    const legacyParsed = parseAvatarRecipe({ ...DEFAULT_AVATAR_RECIPE, wearables: legacyWearables });
    expect(legacyParsed.wearables.visorOpacity).toBeUndefined();
    expect(legacyParsed.wearables.hairMode).toBeUndefined();

    // Clamping finite visorOpacity into [0.15, 0.95] and accepting both hairMode values.
    const clampedLow = parseAvatarRecipe({
      ...DEFAULT_AVATAR_RECIPE,
      wearables: { ...DEFAULT_AVATAR_RECIPE.wearables, headAccessory: 'helmet_explorer', visorOpacity: 0.02, hairMode: 'tuck' },
    });
    expect(clampedLow.wearables.visorOpacity).toBe(0.15);
    expect(clampedLow.wearables.hairMode).toBe('tuck');

    const clampedHigh = parseAvatarRecipe({
      ...DEFAULT_AVATAR_RECIPE,
      wearables: { ...DEFAULT_AVATAR_RECIPE.wearables, headAccessory: 'helmet_explorer', visorOpacity: 1.4, hairMode: 'hide' },
    });
    expect(clampedHigh.wearables.visorOpacity).toBe(0.95);
    expect(clampedHigh.wearables.hairMode).toBe('hide');

    // Rejects invalid hairMode strings and non-finite/non-number visorOpacity.
    expect(() => parseAvatarRecipe({
      ...DEFAULT_AVATAR_RECIPE,
      wearables: { ...DEFAULT_AVATAR_RECIPE.wearables, hairMode: 'invalid' },
    })).toThrow(/hairMode/);
    expect(() => parseAvatarRecipe({
      ...DEFAULT_AVATAR_RECIPE,
      wearables: { ...DEFAULT_AVATAR_RECIPE.wearables, hairMode: 42 },
    })).toThrow(/hairMode/);
    for (const badOpacity of [Number.NaN, Number.POSITIVE_INFINITY, '0.5', null]) {
      expect(() => parseAvatarRecipe({
        ...DEFAULT_AVATAR_RECIPE,
        wearables: { ...DEFAULT_AVATAR_RECIPE.wearables, visorOpacity: badOpacity },
      })).toThrow(/visorOpacity/);
    }
  });
});

describe('portraitBustBinder in-place setHairAlphaMode', () => {
  function makeTexture(linear: boolean) {
    const tex = new Texture();
    tex.format = RGBAFormat;
    tex.type = UnsignedByteType;
    tex.colorSpace = linear ? LinearSRGBColorSpace : SRGBColorSpace;
    tex.premultiplyAlpha = false;
    return tex;
  }

  function makeRealisticBustFixture(): PortraitGltfSource {
    const root = new Group();
    const hips = Object.assign(new Bone(), { name: 'hips' });
    const neck = Object.assign(new Bone(), { name: 'neck' });
    const head = Object.assign(new Bone(), { name: 'head' });
    const leftEye = Object.assign(new Bone(), { name: 'leftEye' });
    const rightEye = Object.assign(new Bone(), { name: 'rightEye' });
    hips.add(neck);
    neck.add(head);
    head.add(leftEye, rightEye);
    root.add(hips);
    const nodes = [hips, neck, head, leftEye, rightEye];
    const skeleton = new Skeleton(nodes);
    const vrmExtension = {
      VRMC_vrm: {
        specVersion: '1.0',
        humanoid: {
          humanBones: {
            hips: { node: 0 }, neck: { node: 1 }, head: { node: 2 },
            leftEye: { node: 3 }, rightEye: { node: 4 },
          },
        },
      },
    };
    const hints: PortraitBindingHints = {
      id: 'realistic-female',
      skin: { material: 'Skin' },
      eyes: {
        interior: ['Eye_Interior_L', 'Eye_Interior_R'],
        cornea: ['Eye_Cornea_L'],
        tearLine: 'Eye_TearLine',
        irisUvCenter: [0.5, 0.5],
        irisUvRadius: 0.19,
      },
      hair: {
        materials: ['HairScalp', 'HairCombed', 'HairFlyaways'],
        threeAttribute: '_proxy_normal',
        bindAs: 'proxyNormal',
        shadowCasters: ['HairCombed'],
      },
    };

    const makePart = (name: string, mat: MeshStandardMaterial, opts: { arkit?: boolean; proxy?: boolean; rgba?: boolean } = {}) => {
      const geo = new BufferGeometry();
      geo.setAttribute('position', new Float32BufferAttribute([0, 0, 0, 1, 0, 0, 0, 1, 0], 3));
      geo.setAttribute('normal', new Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
      geo.setAttribute('uv', new Float32BufferAttribute([0, 0, 1, 0, 0, 1], 2));
      if (opts.proxy) geo.setAttribute('_proxy_normal', new Float32BufferAttribute([0, 1, 0, 0, 1, 0, 0, 1, 0], 3));
      if (opts.rgba) geo.setAttribute('color', new Float32BufferAttribute([1, 1, 1, 0.9, 1, 1, 1, 0.5, 1, 1, 1, 0.2], 4));
      const m = new SkinnedMesh(geo, mat);
      m.name = name;
      m.bind(skeleton);
      if (opts.arkit) {
        m.morphTargetDictionary = Object.fromEntries(ARKIT_NAMES.map((k, i) => [k, i]));
        m.morphTargetInfluences = new Array<number>(ARKIT_NAMES.length).fill(0);
      }
      return m;
    };

    const skinMat = new MeshStandardMaterial({ name: 'Skin', map: makeTexture(false), normalMap: makeTexture(true), roughnessMap: makeTexture(true) });
    const eyeLMat = Object.assign(new MeshStandardMaterial({ name: 'Eye_Interior_L', map: makeTexture(false) }), { userData: { gazeBone: 'leftEye' } });
    const eyeRMat = Object.assign(new MeshStandardMaterial({ name: 'Eye_Interior_R', map: makeTexture(false) }), { userData: { gazeBone: 'rightEye' } });
    const hairScalpMat = new MeshStandardMaterial({
      name: 'HairScalp', map: makeTexture(false), normalMap: makeTexture(true), aoMap: makeTexture(true),
      alphaTest: 0.38, vertexColors: true, side: DoubleSide,
    });
    const hairCombedMat = new MeshStandardMaterial({
      name: 'HairCombed', map: makeTexture(false), normalMap: makeTexture(true), aoMap: makeTexture(true),
      alphaTest: 0.25, side: DoubleSide,
    });
    const hairFlyawaysMat = new MeshStandardMaterial({
      name: 'HairFlyaways', map: makeTexture(false), normalMap: makeTexture(true), aoMap: makeTexture(true),
      alphaTest: 0.25, side: DoubleSide,
    });

    root.add(
      makePart('Head_Skin', skinMat, { arkit: true }),
      makePart('Eye_Interior_L', eyeLMat, { arkit: true }),
      makePart('Eye_Interior_R', eyeRMat, { arkit: true }),
      makePart('HairScalp', hairScalpMat, { proxy: true, rgba: true }),
      makePart('HairCombed', hairCombedMat, { proxy: true }),
      makePart('HairFlyaways', hairFlyawaysMat, { proxy: true }),
    );

    return {
      scene: root,
      nodes,
      userData: { gltfExtensions: vrmExtension },
      parser: { json: { scenes: [{ extras: { foundryTutorBust: hints } }], extensions: vrmExtension } },
    };
  }

  it('caches lean per-mode card materials with zero disposal or warm version bumps across alphaHash <-> mask <-> blend switches', () => {
    const binding = bindPortraitBust(makeRealisticBustFixture(), {
      id: 'realistic-female',
      style: 'realistic',
      hairAlphaMode: 'mask',
      hairAlphaToCoverage: true,
      createEyeReflection: () => ({ texture: makeTexture(false), dispose: vi.fn() }),
    });
    try {
      const initialByMesh = new Map(binding.hairCardMeshes.map(m => [m.name, m.material as AvatarHairMaterial]));
      const disposeSpies = [...initialByMesh.values()].map(mat => vi.spyOn(mat, 'dispose'));

      const combedMesh = binding.hairCardMeshes.find(m => m.name === 'HairCombed')!;
      const scalpMesh = binding.hairCardMeshes.find(m => m.name === 'HairScalp')!;
      const flyMesh = binding.hairCardMeshes.find(m => m.name === 'HairFlyaways')!;
      const combedMaskA2cMat = initialByMesh.get('HairCombed')!;
      const scalpMat = initialByMesh.get('HairScalp')!;
      const flyMat = initialByMesh.get('HairFlyaways')!;

      const assertNoDisposalAndSharedMaps = () => {
        for (const spy of disposeSpies) expect(spy).not.toHaveBeenCalled();
        expect(scalpMesh.material).toBe(scalpMat);
        expect(flyMesh.material).toBe(flyMat);
        expect((combedMesh.material as AvatarHairMaterial).map).toBe(combedMaskA2cMat.map);
      };

      binding.setHairAlphaMode('alphaHash');
      assertNoDisposalAndSharedMaps();
      const combedHashMat = combedMesh.material as AvatarHairMaterial;
      expect(combedHashMat).not.toBe(combedMaskA2cMat);
      expect(combedHashMat.alphaMode).toBe('alphaHash');
      expect(combedHashMat.alphaHash).toBe(true);
      expect(combedHashMat.alphaToCoverage).toBe(false);
      expect(combedMesh.castShadow).toBe(true);
      expect(scalpMat.alphaMode).toBe('blend');
      expect(scalpMat.premultipliedAlpha).toBe(true);
      expect(scalpMesh.renderOrder).toBe(-3);
      expect(flyMesh.renderOrder).toBe(-1);

      // Verify lean alphaHash WGSL compiles cleanly with pixScale while mask omits it.
      expect(compileWgsl(combedHashMat).fragment).toContain('pixScale');
      expect(compileWgsl(combedMaskA2cMat).fragment).not.toContain('pixScale');

      const vMaskA2c = combedMaskA2cMat.version;
      const vHash = combedHashMat.version;
      binding.setHairAlphaMode('mask', true);
      assertNoDisposalAndSharedMaps();
      expect(combedMesh.material).toBe(combedMaskA2cMat);
      expect(combedMaskA2cMat.version).toBe(vMaskA2c);
      expect(combedMaskA2cMat.alphaMode).toBe('mask');
      expect(combedMaskA2cMat.alphaHash).toBe(false);
      expect(combedMaskA2cMat.alphaToCoverage).toBe(true);
      expect(combedMaskA2cMat.alphaTest).toBe(0);

      // Warm return to alphaHash reuses the cached sibling material with 0 version bumps.
      binding.setHairAlphaMode('alphaHash');
      assertNoDisposalAndSharedMaps();
      expect(combedMesh.material).toBe(combedHashMat);
      expect(combedHashMat.version).toBe(vHash);

      binding.setHairAlphaMode('mask', false);
      assertNoDisposalAndSharedMaps();
      const combedMaskHardMat = combedMesh.material as AvatarHairMaterial;
      expect(combedMaskHardMat.alphaMode).toBe('mask');
      expect(combedMaskHardMat.alphaToCoverage).toBe(false);
      expect(combedMaskHardMat.alphaTest).toBeCloseTo(0.25, 6);

      binding.setHairAlphaMode('blend');
      assertNoDisposalAndSharedMaps();
      const combedBlendMat = combedMesh.material as AvatarHairMaterial;
      expect(combedBlendMat.alphaMode).toBe('blend');
      expect(combedBlendMat.transparent).toBe(true);
      expect(combedBlendMat.depthWrite).toBe(false);
      expect(combedBlendMat.premultipliedAlpha).toBe(true);
      expect(combedMesh.castShadow).toBe(false);

      binding.setHairAlphaMode('mask', true);
      assertNoDisposalAndSharedMaps();
      expect(combedMesh.material).toBe(combedMaskA2cMat);
      expect(combedMaskA2cMat.alphaMode).toBe('mask');
      expect(combedMaskA2cMat.transparent).toBe(false);
      expect(combedMaskA2cMat.depthWrite).toBe(true);
      expect(combedMesh.castShadow).toBe(true);
    } finally {
      binding.dispose();
    }
  });
});
