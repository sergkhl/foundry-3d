import { assert, describe, expect, it, vi } from 'vitest';
import {
  AmbientLight, Bone, Color, CompressedTexture, DirectionalLight, DoubleSide, Float32BufferAttribute, FloatType,
  FrontSide, HemisphereLight, LinearSRGBColorSpace, Mesh, MeshStandardMaterial, MeshStandardNodeMaterial,
  PerspectiveCamera, PlaneGeometry, PointLight, RGBA_BPTC_Format, RGB_ETC2_Format, Scene, Skeleton, SkinnedMesh,
  SpotLight, SRGBColorSpace, Texture, Uint16BufferAttribute, Vector3, WebGPURenderer, WGSLNodeBuilder,
  type Light, type Material, type Node,
} from 'three/webgpu';
import { attribute, lights, uniform } from 'three/tsl';
import {
  ARKIT_NAMES, AvatarHairMaterial, AvatarLiveRig, AvatarMaterial, createAvatarHairMaterial, createAvatarMaterial,
} from '../index.ts';
import { resolveHairAlphaMode } from '@foundry-3d/webgpu-kit';

/** Exercise the real node builder without requesting a browser device. */
function shader(mesh: Mesh, sceneLights: Light[] = [new DirectionalLight()]) {
  const renderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement });
  Object.assign(renderer, { hasFeature: () => false, _bindings: { getSharedBindGroup: (g: unknown) => g } });
  // @types/three omits the build products and the device-dependent buffer limit.
  const builder = new WGSLNodeBuilder(mesh, renderer) as WGSLNodeBuilder & {
    scene: Scene; lightsNode: ReturnType<typeof lights>; getUniformBufferLimit(): number;
    build(): void; vertexShader: string; fragmentShader: string;
    uniforms: { fragment: { name: string; node: Node }[] };
  };
  builder.getUniformBufferLimit = () => 65536;
  builder.camera = new PerspectiveCamera();
  builder.scene = new Scene();
  builder.lightsNode = lights(sceneLights);
  builder.build();
  return {
    vertex: builder.vertexShader, fragment: builder.fragmentShader,
    binding: (name: string) => builder.uniforms.fragment.find(u => u.name === name)?.node,
  };
}

function skinned(skeleton: Skeleton, material: Material = new MeshStandardMaterial(), morphs = 0) {
  const g = new PlaneGeometry();
  g.setAttribute('skinIndex', new Uint16BufferAttribute(16, 4));
  g.setAttribute('skinWeight', new Float32BufferAttribute([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], 4));
  if (morphs) {
    g.morphTargetsRelative = true;
    g.morphAttributes.position = ARKIT_NAMES.slice(0, morphs).map(name =>
      Object.assign(new Float32BufferAttribute(12, 3), { name }));
  }
  const mesh = new SkinnedMesh(g, material);
  mesh.bind(skeleton);
  return mesh;
}

describe('AvatarHairMaterial', () => {
  it('defaults to a lit opaque groom with no fragment discard, even on a region-tagged mesh', () => {
    const m = createAvatarHairMaterial();
    expect(m).toBeInstanceOf(AvatarHairMaterial);
    expect(m).toBeInstanceOf(MeshStandardNodeMaterial);
    expect(m.lights).toBe(true);
    expect(m.alphaMode).toBe('opaque');
    expect(m.transparent).toBe(false);
    expect(m.depthWrite).toBe(true);
    expect(m.side).toBe(FrontSide);
    expect(m.alphaTest).toBe(0);
    expect(m.alphaHash).toBe(false);
    expect(m.alphaTestNode).toBeNull();
    expect(m.maskNode).toBeNull();
    expect(m.uCelStrength.value).toBe(0);
    expect(m.uPrimaryShift.value).toBeLessThan(0);
    expect(m.uSecondaryShift.value).toBeGreaterThan(0);
    expect(m.uSecondaryStrength.value).toBeGreaterThan(0);
    const g = new PlaneGeometry();
    g.setAttribute('_region_id', new Uint16BufferAttribute(4, 1));
    const { vertex, fragment } = shader(new Mesh(g, m), [new DirectionalLight(), new AmbientLight(), new HemisphereLight()]);
    expect(fragment).not.toMatch(/discard|uHideRegionMask|pixScale/);
    expect(vertex).toContain('position - object.uHairCenter');
    expect(vertex).toContain('object.uHairRadii');
    expect(fragment).toContain('cross( normalViewGeometry, cross(');
    for (const stage of [vertex, fragment]) {
      expect(stage).toMatch(/sqrt\( max\( \w+, 1e-12 \)/);
      expect(stage).not.toContain('inverseSqrt(');
    }
    for (const feature of ['uSpecSharpness', 'uPrimaryShift', 'uSecondaryShift', 'uSecondaryStrength',
      'uRimTransmission', 'uRootAO', 'uFiberDetail', 'directSpecular +', 'directDiffuse +']) {
      expect(fragment).toContain(feature);
    }
    expect(fragment.match(/pow\( sqrt\( max\(/g)).toHaveLength(2);
    expect(fragment.match(/\birradiance = \( irradiance \+/g)).toHaveLength(2);
    expect(fragment).not.toMatch(/\bradiance = \( radiance \+/);
  });

  it('shares cel and updates the compiled optical and dye uniforms without a material rebuild', () => {
    const body = createAvatarMaterial({ celStrength: uniform(0.25).setName('styleMix') });
    const m = createAvatarHairMaterial({
      celStrength: body.uCelStrength, tintMaskMap: new Texture(), tints: [0x112233, 0x456789, 0xabcdef, 0x33ffdd],
    });
    const code = shader(new Mesh(new PlaneGeometry(), m));
    const version = m.version;
    expect(m.uCelStrength).toBe(body.uCelStrength);
    expect(code.binding('styleMix')).toBe(body.uCelStrength);
    expect(code.binding('uRimTransmission')).toBe(m.uRimTransmission);
    for (const suffix of 'RGBA') expect(code.fragment).toContain('object.uTint' + suffix);
    expect(m.uTintStrength.value).toBe(1);
    expect(m.uTintA.value).toEqual(new Color(0x33ffdd));
    body.uCelStrength.value = 1;
    m.uRimTransmission.value = 0.05;
    m.uTintA.value.set(0x00f4be);
    expect(m.uCelStrength.value).toBe(1);
    expect(code.binding('uRimTransmission')).toMatchObject({ value: 0.05 });
    expect(code.binding('uTintA')).toMatchObject({ value: new Color(0x00f4be) });
    expect(m.version).toBe(version);
    expect(createAvatarHairMaterial({ mode: 'cel' }).uCelStrength.value).toBe(1);
    const clamped = createAvatarHairMaterial({ celStrength: -3, normalTransfer: 2, rootAO: 3, fiberDetail: -1 });
    expect(clamped.uCelStrength.value).toBe(0);
    expect(clamped.uNormalTransfer.value).toBe(1);
    expect(clamped.uRootAO.value).toBe(1);
    expect(clamped.uFiberDetail.value).toBe(0);
  });

  it('shares borrowed avatar and groom maps when cloning or reusing a textured material', () => {
    const maps = {
      map: new Texture(), normalMap: new Texture(), ormMap: new Texture(),
      tintMaskMap: new Texture(), flowMap: new Texture(), depthMap: new Texture(),
    };
    const cloneCalls = Object.values(maps).map(map => vi.spyOn(map, 'clone'));
    const previous = new Texture(), overwrite = vi.spyOn(previous, 'copy');
    const source = createAvatarHairMaterial(maps);
    const reused = createAvatarHairMaterial({
      map: previous, normalMap: previous, ormMap: previous, tintMaskMap: previous,
      flowMap: previous, depthMap: previous,
    });
    const geometry = new PlaneGeometry();
    const original = shader(new Mesh(geometry, source));
    for (const copy of [source.clone(), reused.copy(source)]) {
      for (const key of ['map', 'normalMap', 'tintMaskMap', 'flowMap', 'depthMap'] as const) {
        expect(copy[key]).toBe(maps[key]);
      }
      expect(copy.roughnessMap).toBe(maps.ormMap);
      expect(copy.aoMap).toBe(maps.ormMap);
      expect(copy.metalnessMap).toBe(maps.ormMap);
      expect(shader(new Mesh(geometry, copy)).fragment).toBe(original.fragment);
      copy.dispose();
    }
    expect(overwrite).not.toHaveBeenCalled();
    for (const clone of cloneCalls) expect(clone).not.toHaveBeenCalled();
    source.dispose();
  });

  it('uses native single-pass cutoff and hashed coverage on double-sided cards only', () => {
    const map = new Texture();
    const mask = createAvatarHairMaterial({ map, alphaMode: 'mask' });
    const hash = createAvatarHairMaterial({ map, alphaMode: 'alphaHash', alphaCutoff: 0.63 });
    expect(mask.alphaTest).toBe(0.38);
    expect(mask.alphaHash).toBe(false);
    expect(createAvatarHairMaterial({ alphaMode: 'mask', alphaCutoff: 0.65 }).alphaTest).toBe(0.65);
    expect(hash.alphaTest).toBe(0);
    expect(hash.alphaHash).toBe(true);
    for (const m of [mask, hash]) {
      expect(m.side).toBe(DoubleSide);
      expect(m.transparent).toBe(false);
      expect(m.map).toBe(map);
      const { fragment } = shader(new Mesh(new PlaneGeometry(), m));
      expect(fragment.match(/discard;/g)).toHaveLength(1);
      // Both mask and alphaHash share one unified uniform-gated shader (0 recompiles on warm toggle).
      expect(fragment).toContain('pixScale');
      expect(fragment).toContain('uAlphaHashEnabled');
      expect(m.uAlphaHashEnabled.value).toBe(m === hash ? 1 : 0);
    }
    const opaque = createAvatarHairMaterial({ map, alphaCutoff: 0.7 });
    expect(shader(new Mesh(new PlaneGeometry(), opaque)).fragment).not.toContain('discard');
  });

  it('rejects sRGB data, premultiplication and invalid tint channels just like AvatarMaterial', () => {
    const map = new Texture();
    map.colorSpace = SRGBColorSpace;
    for (const role of ['flowMap', 'depthMap', 'tintMaskMap', 'normalMap', 'ormMap']) {
      expect(() => createAvatarHairMaterial({ [role]: map })).toThrow(/linear/);
    }
    expect(createAvatarHairMaterial({ map }).map).toBe(map);
    map.colorSpace = LinearSRGBColorSpace;
    map.premultiplyAlpha = true;
    expect(() => createAvatarHairMaterial({ flowMap: map })).toThrow(/unpremultiplied/);
    expect(() => createAvatarHairMaterial({ tintMaskMap: map })).toThrow(/independent/);
    map.premultiplyAlpha = false;
    map.type = FloatType;
    expect(() => createAvatarHairMaterial({ tintMaskMap: map })).toThrow(/linear UASTC/);
    const rgb = new CompressedTexture([], 4, 4, RGB_ETC2_Format);
    expect(() => createAvatarHairMaterial({ tintMaskMap: rgb })).toThrow(/four independent/);
    const rgba = new CompressedTexture([], 4, 4, RGBA_BPTC_Format);
    expect(createAvatarHairMaterial({ tintMaskMap: rgba }).tintMaskMap).toBe(rgba);
  });

  it('packs both fiber lobes for the four fixed studio lights and keeps flexible materials on the general path', () => {
    const map = new Texture(), flowMap = new Texture(), depthMap = new Texture();
    const options = { map, flowMap, depthMap, alphaMode: 'blend' as const, studioCards: true };
    const m = createAvatarHairMaterial(options);
    const mesh = skinned(new Skeleton([new Bone()]), m);
    mesh.geometry.computeTangents();
    const lamps = Array.from({ length: 4 }, () => new DirectionalLight());
    const { vertex, fragment } = shader(mesh, lamps);
    expect(m.studioCards).toBe(true);
    expect(m.side).toBe(DoubleSide);
    expect(m.forceSinglePass && m.premultipliedAlpha).toBe(true);
    expect(vertex).toMatch(/varyings\.vHairTangent = vec4<f32>.*\.w/);
    expect(fragment.match(/smoothstep\( vec4<f32>\( -1\.0/g)).toHaveLength(2);
    expect(fragment).toContain('inverseSqrt( max(');
    expect(fragment.indexOf('discard;')).toBeLessThan(fragment.indexOf('vHairTangent.xyz'));
    expect(fragment).not.toMatch(/NaN|Infinity|undefined/);
    const threeLights = shader(mesh, lamps.slice(0, 3)).fragment;
    expect(threeLights).not.toContain('smoothstep( vec4<f32>( -1.0');
    expect(threeLights).toContain('uRimTransmission');
    for (const extra of [{ celStrength: 0.5 }, { metalness: 0.2 }, { normalMap: new Texture() }, { flowMap: null }]) {
      const general = createAvatarHairMaterial({ ...options, ...extra });
      expect(general.studioCards).toBe(false);
      general.dispose();
    }
    mesh.geometry.dispose();
    m.dispose();
    mesh.skeleton.dispose();
  });

  it('transfers a proxy before morphs and skinning, then rotates flow in the skinned tangent frame', () => {
    const m = createAvatarHairMaterial({
      flowMap: new Texture(), depthMap: new Texture(), hairCenter: new Vector3(0, 1.5, 0),
    });
    const mesh = skinned(new Skeleton([new Bone()]), m, 1);
    mesh.geometry.setAttribute('proxyNormal', mesh.geometry.getAttribute('normal').clone());
    mesh.geometry.computeTangents();
    const { vertex, fragment } = shader(mesh);
    expect(vertex).toContain('dot( proxyNormal, proxyNormal )');
    expect(vertex).not.toContain('position - object.uHairCenter');
    expect(vertex).toContain('object.uNormalTransfer');
    expect(vertex.indexOf('object.uNormalTransfer')).toBeLessThan(vertex.indexOf('textureLoad('));
    expect(vertex.indexOf('textureLoad(')).toBeLessThan(vertex.indexOf('skinWeight.x'));
    expect(vertex.indexOf('skinWeight.x')).toBeLessThan(vertex.indexOf('varyings.vHairTangent ='));
    expect(fragment).toContain('vHairTangent');
    expect(fragment).toContain('.xy * vec2<f32>( 2.0 )');
    // Flow and relief use implicit gradients. The DFG LUT uses level zero.
    expect(fragment.match(/textureSample\(/g)).toHaveLength(2);
    expect(fragment.match(/textureSampleLevel\(.*, 0\.0 \)\.xy/g)).toHaveLength(1);
    expect(fragment).not.toContain('discard');
  });

  it('uses UV derivatives for unframed flow and supports atlas or UV-free sculpted hair', () => {
    const g = new PlaneGeometry();
    const cards = createAvatarHairMaterial({ flowMap: new Texture() });
    const frame = shader(new Mesh(g, cards));
    expect(frame.fragment).toContain('dpdx( v_positionView )');
    expect(frame.fragment).not.toContain('inverseSqrt(');
    g.computeTangents();
    expect(shader(new Mesh(g, createAvatarHairMaterial())).vertex).toContain('vHairTangent');
    const cranial = createAvatarHairMaterial({ tangentMode: 'cranial', rootMode: 'height' });
    expect(shader(new Mesh(g, cranial)).vertex).not.toContain('vHairTangent');
    g.deleteAttribute('uv');
    g.deleteAttribute('tangent');
    const bare = shader(new Mesh(g, createAvatarHairMaterial()));
    expect(bare.vertex).not.toMatch(/\buv :/);
    expect(bare.fragment).toContain('object.uHairCenter.y');
    expect(bare.fragment).not.toContain('discard');
  });

  it('rotates the cranial axis with all four skin weights when a head rolls', () => {
    const mesh = skinned(new Skeleton([new Bone()]), createAvatarHairMaterial());
    const { vertex } = shader(mesh);
    const axis = vertex.split('\n').find(line => line.includes('varyings.vHairDown ='));
    expect(vertex).toContain('vec4<f32>( 0.0, -1.0, 0.0, 0.0 )');
    for (const channel of 'xyzw') {
      expect(axis).toContain('skinIndex.' + channel);
      expect(axis).toContain('skinWeight.' + channel);
    }
    mesh.geometry.computeTangents();
    const framed = shader(mesh);
    expect(framed.vertex).toContain('vHairTangent');
    expect(framed.vertex).not.toMatch(/varyings\.vHairDown = .*skinWeight/);
  });

  it('masks only hair shading on a combined mesh and keeps texture alpha out of the dye mask', () => {
    const g = new PlaneGeometry();
    g.setAttribute('_hair', new Float32BufferAttribute([0, 0, 1, 1], 1));
    const m = createAvatarHairMaterial({ hairMask: attribute('_hair', 'float'), map: new Texture(),
      tintMaskMap: new Texture(), tints: [0, 1, 2, 3] });
    const { vertex, fragment } = shader(new Mesh(g, m));
    expect(vertex).toContain('_hair');
    expect(fragment).toContain('object.uTintA');
    expect(fragment).toContain('object.uRimTransmission');
    expect(fragment).toContain('smoothstep( 0.67, 0.77,');
    expect(fragment).not.toContain('floor(');
    expect(fragment).not.toContain('discard');
    const clone = shader(new Mesh(g, m.clone()));
    expect(clone.vertex).toEqual(vertex);
    expect(clone.fragment).toEqual(fragment);
  });

  it('preserves silver and teal in TT by gating both warm tint and light on red over blue', () => {
    const g = new PlaneGeometry();
    g.setAttribute('_hair', new Float32BufferAttribute([0, 0, 1, 1], 1));
    const m = createAvatarHairMaterial({
      hairMask: attribute('_hair', 'float'), tintMaskMap: new Texture(),
      tints: [0x1e2a42, 0x475b74, 0xabcde2, 0x00b3ab],
    });
    const { fragment } = shader(new Mesh(g, m));
    // Track the post-dye RGB through the generated WGSL without fixing node IDs.
    const pigment = fragment.match(/let (\w+) = \( DiffuseContribution \/ vec3<f32>\( sqrt\(/)?.[1];
    assert.isDefined(pigment);
    const warmth = fragment.match(/let hairWarmth = (\w+);/)?.[1];
    assert.isDefined(warmth);
    expect(fragment).toContain(`let ${warmth} = smoothstep( 0.0, 0.15, ( ${pigment}.x - ${pigment}.z )`);
    const tt = fragment.split('\n').find(line => line.includes('let hairTT ='));
    expect(tt).toContain(`${pigment} * mix( vec3<f32>( 1.0, 1.0, 1.0 )`);
    expect(tt).toContain(`, ${warmth} )`);
    expect(tt).not.toContain('+ vec3<f32>');
    expect(fragment).toMatch(/hairTT \* .*smoothstep\( -0.45, 0.2, .*mix\( min\( .*hairWarmth \)/);
  });

  it('shares the strand frame across lights and accumulates every light on a mixed mesh', () => {
    const g = new PlaneGeometry();
    g.setAttribute('_hair', new Float32BufferAttribute([0, 0.25, 0.75, 1], 1));
    const m = createAvatarHairMaterial({
      hairMask: attribute('_hair', 'float'), flowMap: new Texture(), depthMap: new Texture(),
    });
    const rig = [new DirectionalLight(), new PointLight(), new SpotLight()];
    const { fragment } = shader(new Mesh(g, m), rig);
    expect(fragment.match(/textureSample\(/g)).toHaveLength(2);
    expect(fragment.match(/textureSampleLevel\(/g)).toHaveLength(1);
    for (const uniformName of ['uPrimaryShift', 'uSecondaryShift', 'uRimTransmission']) {
      expect(fragment.split('object.' + uniformName)).toHaveLength(2);
    }
    for (const term of ['directDiffuse', 'directSpecular']) {
      expect(fragment.match(new RegExp('\\b' + term + ' = vec3<f32>', 'g'))).toHaveLength(1);
      expect(fragment.match(new RegExp('\\b' + term + ' = \\( ' + term + ' \\+', 'g'))).toHaveLength(rig.length);
    }
  });

  it('retains independent live hair and suit palettes in a two-draw opaque bake, then restores the source', () => {
    const skeleton = new Skeleton([new Bone()]);
    const rig = new AvatarLiveRig(skeleton);
    const ktx = () => new CompressedTexture([{ data: new Uint8Array(16), width: 4, height: 4 }], 4, 4, RGBA_BPTC_Format);
    const body = createAvatarMaterial({ mode: 'cel', tintMaskMap: ktx(), tints: [0x220000, 0, 0, 0] });
    rig.mount('body', skinned(skeleton, body));
    rig.mount('head', skinned(skeleton, new MeshStandardMaterial(), 52));
    const groom = skinned(skeleton);
    const original = groom.material;
    rig.mount('hair', groom, { hair: { tints: [0x009999, 0, 0, 0] }, textures: { tintMaskMap: ktx() } });
    const hair = groom.material;
    assert.instanceOf(hair, AvatarHairMaterial);
    expect(hair.uCelStrength).toBe(body.uCelStrength);
    const dispose = vi.spyOn(hair, 'dispose');
    const baked = rig.commit();
    expect(baked.group.children).toHaveLength(2);
    expect(baked.bodyWearables.material.uCelStrength).toBe(hair.uCelStrength);
    assert.instanceOf(baked.head.material, AvatarMaterial);
    expect(baked.head.material.uCelStrength).toBe(hair.uCelStrength);
    expect(baked.bodyWearables.material.uTintR.value).toEqual(body.uTintR.value);
    const code = shader(baked.bodyWearables);
    expect(code.vertex).toContain('varyings.vSlotLayer == 1u');
    expect(code.fragment).toContain('vSlotLayer == 1u');
    expect(code.fragment).toContain('texture_2d_array');
    expect(code.fragment).not.toContain('discard');
    expect(code.binding('uTintR')).toBe(hair.uTintR);
    expect(code.binding('uSuitTintR')).toBe(baked.bodyWearables.material.uTintR);
    expect(code.binding('uRootAO')).toBe(hair.uRootAO);
    const copy = baked.bodyWearables.clone();
    copy.material = copy.material.clone();
    expect(shader(copy).fragment).toEqual(code.fragment);
    rig.resumeEditing();
    expect(dispose).not.toHaveBeenCalled();
    rig.dispose();
    expect(groom.material).toBe(original);
    expect(dispose).toHaveBeenCalledOnce();
  });

  it('keeps a preassigned groom and its edited values when mounting texture overrides', () => {
    const skeleton = new Skeleton([new Bone()]);
    const rig = new AvatarLiveRig(skeleton);
    const original = createAvatarHairMaterial({
      alphaMode: 'mask', alphaCutoff: 0.6, flowMap: new Texture(), rootMode: 'height',
      mode: 'cel', hairCenter: new Vector3(0, 1.6, 0), tints: [0x034567, 0, 0, 0],
    });
    original.uSecondaryStrength.value = 0.19;
    const mesh = skinned(skeleton, original);
    const mask = new CompressedTexture([], 4, 4, RGBA_BPTC_Format);
    rig.mount('hair', mesh, { textures: { tintMaskMap: mask } });
    const mounted = mesh.material;
    assert.instanceOf(mounted, AvatarHairMaterial);
    expect(mounted.uCelStrength).toBe(original.uCelStrength);
    expect(mounted.uHairCenter.value).toEqual(original.uHairCenter.value);
    expect(mounted.uSecondaryStrength.value).toBe(0.19);
    expect(mounted.alphaTest).toBe(0.6);
    expect(mounted.flowMap).toBe(original.flowMap);
    expect(mounted.tintMaskMap).toBe(mask);
    expect(mounted.uTintR.value).toEqual(original.uTintR.value);
    expect(shader(mesh).fragment).toContain('object.uHairCenter.y');
    rig.dispose();
    expect(mesh.material).toBe(original);
    expect(original.tintMaskMap).toBeNull();
  });

  it('keeps UV-free hair on the cranial frame when the merged body supplies other attributes', () => {
    const skeleton = new Skeleton([new Bone()]);
    const rig = new AvatarLiveRig(skeleton);
    const body = skinned(skeleton);
    body.geometry.computeTangents();
    body.geometry.setAttribute('proxyNormal', body.geometry.getAttribute('normal').clone());
    const hair = skinned(skeleton, createAvatarHairMaterial());
    hair.geometry.deleteAttribute('uv');
    rig.mount('body', body);
    rig.mount('head', skinned(skeleton, new MeshStandardMaterial(), 52));
    rig.mount('hair', hair);
    const baked = rig.commit();
    const { vertex, fragment } = shader(baked.bodyWearables);
    expect(baked.bodyWearables.geometry.hasAttribute('tangent')).toBe(true);
    expect(vertex).not.toContain('vHairTangent');
    expect(vertex).toContain('position - object.uHairCenter');
    expect(fragment).toContain('object.uHairCenter.y');
    expect(fragment).toContain('cross( normalViewGeometry, cross(');
    rig.dispose();
  });

  it('commits masked hair cards into a dedicated third draw and restores live preview on resume', () => {
    const skeleton = new Skeleton([new Bone()]);
    const rig = new AvatarLiveRig(skeleton);
    const hair = skinned(skeleton);
    rig.mount('body', skinned(skeleton));
    rig.mount('head', skinned(skeleton, new MeshStandardMaterial(), 52));
    rig.mount('hair', hair, { hair: { alphaMode: 'mask' } });
    const baked = rig.commit();
    expect(baked.drawCalls).toBe(3);
    expect(baked.hairCards?.name).toBe('Hair_Cards');
    expect(baked.hairCards?.material).toBeInstanceOf(AvatarHairMaterial);
    expect(baked.hairCards?.material.alphaMode).toBe('mask');
    expect(baked.group.children).toEqual([baked.bodyWearables, baked.head, baked.hairCards]);
    expect(hair.visible).toBe(false);
    rig.resumeEditing();
    expect(hair.visible).toBe(true);
    expect(hair.material).toBeInstanceOf(AvatarHairMaterial);
    expect(hair.material).toBeInstanceOf(AvatarMaterial);
    rig.dispose();
  });

  it('toggles hybrid card alpha modes via AvatarHairMaterial.applyHairAlphaResolution while keeping sculpted hair opaque', () => {
    const cards = createAvatarHairMaterial({ alphaMode: 'mask', alphaCutoff: 0.42 });
    const sculpted = createAvatarHairMaterial({ alphaMode: 'opaque' });
    const ultraTraa = resolveHairAlphaMode({ tier: 'ultra', geometryStyle: 'cards', enableTraa: true });
    const standard = resolveHairAlphaMode({ tier: 'standard', geometryStyle: 'cards', enableTraa: false });

    expect(AvatarHairMaterial.applyHairAlphaResolution(sculpted, ultraTraa)).toBe(false);
    expect(sculpted.alphaMode).toBe('opaque');
    expect(sculpted.alphaHash).toBe(false);
    expect(sculpted.side).toBe(FrontSide);

    expect(cards.applyHairAlphaResolution(ultraTraa)).toBe(true);
    expect(cards.alphaMode).toBe('alphaHash');
    expect(cards.alphaHash).toBe(true);
    expect(cards.alphaTest).toBe(0);
    expect(cards.side).toBe(DoubleSide);
    expect(cards.applyHairAlphaResolution(ultraTraa)).toBe(false);

    expect(AvatarHairMaterial.applyHairAlphaResolution(cards, standard)).toBe(true);
    expect(cards.alphaMode).toBe('mask');
    expect(cards.alphaHash).toBe(false);
    expect(cards.alphaTest).toBeCloseTo(0.42, 6);
    expect(cards.side).toBe(DoubleSide);
  });

  it('modulates unmasked undercut/hairline scalp pixels toward skin tone while gating cuff regions via hairMask', () => {
    const g = new PlaneGeometry();
    g.setAttribute('_hair', new Float32BufferAttribute([0, 0, 1, 1], 1));
    const m = createAvatarHairMaterial({
      hairMask: attribute('_hair', 'float'),
      tintMaskMap: new Texture(),
      tints: [0x221c19, 0x2f2926, 0x453d38, 0x3b332f],
      tintStrength: 1,
      unmaskedTintColor: '#5b3724',
      unmaskedTintReferenceColor: '#c9a28d',
      unmaskedTintStrength: 1,
    });
    expect(m.uUnmaskedTintColor.value).toEqual(new Color('#5b3724'));
    expect(m.uUnmaskedTintReferenceColor.value).toEqual(new Color('#c9a28d'));
    expect(m.uUnmaskedTintStrength.value).toBe(1);
    const { fragment } = shader(new Mesh(g, m));
    expect(fragment).toContain('object.uUnmaskedTintColor');
    expect(fragment).toContain('object.uUnmaskedTintReferenceColor');
    expect(fragment).toContain('object.uUnmaskedTintStrength');
  });
});
