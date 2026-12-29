import { describe, expect, it, vi } from 'vitest';
import {
  AmbientLight, Bone, Color, CompressedTexture, CubeTexture, DirectionalLight, Float32BufferAttribute,
  HalfFloatType, HemisphereLight, LinearSRGBColorSpace, Mesh,
  MeshPhysicalNodeMaterial, MeshStandardNodeMaterial, PerspectiveCamera, PhysicalLightingModel,
  PlaneGeometry, PointLight, RGBA_BPTC_Format, RGB_BPTC_UNSIGNED_Format, RGB_ETC2_Format, Scene,
  Skeleton, SkinnedMesh, SpotLight, SRGBColorSpace, Texture, Uint16BufferAttribute, Vector2,
  WebGPURenderer, WGSLNodeBuilder, type Material, type Node,
} from 'three/webgpu';
import { lights, pmremTexture } from 'three/tsl';
import { ARKIT_INDEX, ARKIT_NAMES } from '../arkitNames.ts';
import { createAvatarMaterial } from '../avatarMaterialTsl.ts';
import { createAvatarHairMaterial } from '../hairMaterialTsl.ts';
import {
  RealisticSkinLightingModel, RealisticSkinMaterial, createRealisticSkinMaterial,
} from '../realisticSkinMaterialTsl.ts';
import {
  RealisticEyeLightingModel, RealisticEyeMaterial,
  createRealisticCaruncleMaterial, createRealisticConjunctivaMaterial,
  createRealisticCorneaMaterial, createRealisticEyeInteriorMaterial,
  createRealisticTearLineMaterial,
} from '../realisticEyeMaterialTsl.ts';
import { createRealisticOralMaterial } from '../portrait/oralMaterialsTsl.ts';
import { TutorFaceDriver } from '../tutorFaceDriver.ts';

// Exercise the real builder on Node without creating a browser or WebGPU device.
function shader(material: Material, tangents = false) {
  const geometry = new PlaneGeometry();
  if (tangents) geometry.computeTangents();
  return meshShader(new Mesh(geometry, material));
}

function meshShader(mesh: Mesh, studio = false) {
  const renderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement });
  Object.assign(renderer, { hasFeature: () => false, _bindings: { getSharedBindGroup: (g: unknown) => g } });
  Object.assign(renderer.backend, { renderer });
  const builder = new WGSLNodeBuilder(mesh, renderer) as WGSLNodeBuilder & {
    scene: Scene; lightsNode: ReturnType<typeof lights>; environmentNode: Node; build(): void;
    getUniformBufferLimit(): number;
    vertexShader: string; fragmentShader: string;
    uniforms: { fragment: { name: string; node: Node }[] };
  };
  builder.getUniformBufferLimit = () => 65536;
  builder.camera = new PerspectiveCamera();
  builder.scene = new Scene();
  if (studio) {
    builder.lightsNode = lights([new DirectionalLight(), new AmbientLight(), new HemisphereLight()]);
    const cube = Object.assign(new CubeTexture(), { isPMREMTexture: true, mipmaps: [{ width: 16 }] });
    builder.environmentNode = pmremTexture(cube);
  } else {
    builder.lightsNode = lights([new DirectionalLight(), new PointLight(), new SpotLight()]);
  }
  builder.build();
  expect(builder.fragmentShader).not.toMatch(/discard|NaN|Infinity|undefined/);
  return {
    vertex: builder.vertexShader, fragment: builder.fragmentShader,
    binding: (name: string) => builder.uniforms.fragment.find(u => u.name === name)?.node,
  };
}

function albedo(): Texture {
  const tex = new Texture();
  tex.colorSpace = SRGBColorSpace;
  return tex;
}

function expectOpaqueSurface(material: MeshStandardNodeMaterial) {
  expect(material).toBeInstanceOf(MeshStandardNodeMaterial);
  expect(material.lights).toBe(true);
  expect(material.transparent).toBe(false);
  expect(material.depthWrite).toBe(true);
  expect(material.alphaTest).toBe(0);
  expect(material.alphaHash).toBe(false);
  expect(material.maskNode).toBeNull();
  for (const node of [material.colorNode, material.normalNode, material.roughnessNode, material.aoNode]) {
    expect(node?.isNode).toBe(true);
  }
  expect(material.setupLightingModel()).toBeInstanceOf(PhysicalLightingModel);
}

describe('studio lighting', () => {
  it.each([
    ['skin', createRealisticSkinMaterial],
    ['eye interior', createRealisticEyeInteriorMaterial],
    ['mouth', () => createRealisticOralMaterial({ part: 'gum' })],
  ] as const)('shares the %s environment on clone and clears it when copying an untextured source', (_, create) => {
    const source = create();
    const cube = Object.assign(new CubeTexture(), { isPMREMTexture: true, mipmaps: [{ width: 16 }] });
    const clone = vi.spyOn(cube, 'clone');
    source.envNode = pmremTexture(cube);
    const copy = source.clone();
    expect(copy.envNode).toBe(source.envNode);
    expect(shader(copy).fragment).toContain('diffuseEnvironment');
    source.envNode = null;
    copy.copy(source);
    expect(copy.envNode).toBeNull();
    expect(shader(copy).fragment).not.toContain('diffuseEnvironment');
    expect(clone).not.toHaveBeenCalled();
    copy.dispose();
    source.dispose();
    cube.dispose();
  });

  it.each([
    ['cel', () => createAvatarMaterial({ mode: 'cel', liveRegions: false })],
    ['hair', createAvatarHairMaterial],
    ['skin', createRealisticSkinMaterial],
    ['eye interior', createRealisticEyeInteriorMaterial],
    ['conjunctiva', createRealisticConjunctivaMaterial],
    ['cornea', createRealisticCorneaMaterial],
    ['tear line', createRealisticTearLineMaterial],
    ['caruncle', createRealisticCaruncleMaterial],
    ['mouth', () => createRealisticOralMaterial({ part: 'teethGums' })],
  ] as const)('combines diffuse fill once and limits %s reflections to the PMREM', (part, create) => {
    const material = create();
    const { fragment } = meshShader(new Mesh(new PlaneGeometry(), material), true);
    expect(fragment.match(/\birradiance = \( irradiance \+/g)).toHaveLength(3);
    expect(fragment.match(/\bradiance = \( radiance \+/g)).toHaveLength(1);
    expect(fragment).toMatch(/\bradiance = \( radiance \+ \( \w+\.xyz \*/);
    expect(fragment).toContain('reflect( ( - positionViewDirection ), normalView )');
    expect(fragment).toMatch(/\bindirectDiffuse = .*irradiance \* .*totalScatteringDielectric .*\* vec3<f32>\( ambientOcclusion \)/);
    expect(fragment).toMatch(/\bindirectSpecular = .*\bradiance \* (\w+) .*diffuseEnvironment \* .* - \1 \)/);
    const coat = part === 'mouth' || part === 'caruncle';
    // Count the cube lookups by binding. The DFG and skin LUTs also use explicit levels.
    const cube = fragment.match(/var (\w+) : texture_cube<f32>/)?.[1];
    expect(cube).toBeDefined();
    expect(fragment.split('textureSampleLevel( ' + cube + ',').length - 1).toBe(coat ? 3 : 2);
    if (coat) {
      expect(fragment.match(/clearcoatRadiance = \( clearcoatRadiance \+/g)).toHaveLength(1);
      expect(fragment).toMatch(/clearcoatSpecularIndirect = .*clearcoatRadiance \* .*\* vec3<f32>\( ambientOcclusion \)/);
    }
    if (part === 'eye interior') {
      expect(fragment).toMatch(/indirectSpecular = .*mix\( 0\.55, 0\.14,/);
    }
    if (part === 'conjunctiva') {
      expect(fragment).toMatch(/indirectSpecular = .*vec3<f32>\( 0\.45 \)/);
    }
    material.dispose();
  });
});

describe('RealisticSkinMaterial', () => {
  it('exposes the live skin controls and builds an opaque graph with or without texture maps', () => {
    const skin = createRealisticSkinMaterial();
    expect(skin).toBeInstanceOf(RealisticSkinMaterial);
    expectOpaqueSurface(skin);
    expect(skin.setupLightingModel()).toBeInstanceOf(RealisticSkinLightingModel);
    expect(skin.uSssStrength.value).toBe(0.55);
    expect(skin.uSssWrap.value).toBe(0.42);
    expect(skin.uSssTint.value).toEqual(new Color('#e85a3a'));
    expect(skin.uSssBackScatter.value).toBe(0.28);
    expect(skin.uSecondarySpecStrength.value).toBe(0.24);
    expect(skin.uSecondaryRoughness.value).toBe(0.22);
    expect(skin.uPeachFuzzStrength.value).toBe(0.16);
    expect(skin.uPeachFuzzColor.value).toEqual(new Color('#f7e4d8'));
    expect(skin.uCavityStrength.value).toBe(1);
    expect(skin.uPoreNormalStrength.value).toBe(1);
    expect(skin.metalness).toBe(0);
    expect(skin.metalnessMap).toBeNull();
    const code = shader(skin);
    expect(code.fragment).not.toContain('textureSample(');
    // One DFG lookup and one pre-integrated skin lookup per direct light.
    expect(code.fragment.match(/textureSampleLevel\(/g)).toHaveLength(4);
    expect(code.fragment).toContain('irradiance *');
    expect(code.fragment).toContain('multiScatteringCompensation');
    expect(code.fragment).toContain('fwidth( normalViewGeometry )');
    expect(code.fragment).toContain('fwidth( v_positionView )');
    expect(code.fragment).toMatch(/sqrt\( max\( dot\( \w+, \w+ \), 1e-12 \)/);
  });

  it('uses the same packed texel for all four roles and accumulates the two GGX lobes for each light', () => {
    const map = albedo(), normalMap = new Texture(), ormSssMap = new Texture();
    ormSssMap.colorSpace = LinearSRGBColorSpace;
    const scale = new Vector2(0.8, -0.8);
    const skin = createRealisticSkinMaterial({ map, normalMap, ormSssMap, normalScale: scale,
      color: '#feeae0', roughness: 0.93, metalness: 0.01 });
    expectOpaqueSurface(skin);
    expect(skin.map).toBe(map);
    expect(skin.normalMap).toBe(normalMap);
    expect(skin.normalScale).toEqual(scale);
    expect(skin.normalScale).not.toBe(scale);
    expect(skin.ormSssMap).toBe(ormSssMap);
    expect(skin.aoMap).toBe(ormSssMap);
    expect(skin.roughnessMap).toBe(ormSssMap);
    expect(skin.metalnessMap).toBeNull();
    expect(skin.metalness).toBe(0.01);
    expect(skin.roughness).toBe(0.93);
    expect(skin.color).toEqual(new Color('#feeae0'));
    const code = shader(skin, true);
    const f = code.fragment;
    expect(f.match(/textureSample\(/g)).toHaveLength(3); // albedo, packed RGBA, normal
    expect(f.match(/textureSampleLevel\(/g)).toHaveLength(4);
    const packed = f.match(/AmbientOcclusion = mix\( 1\.0, (\w+)\.x, clamp\( object\.uCavityStrength/)?.[1];
    expect(packed).toBeDefined();
    expect(f).toContain(packed + '.y * object.');
    expect(f).toContain(packed + '.z * clamp( object.uSssStrength');
    expect(f).toContain(packed + '.w * clamp( object.uSecondarySpecStrength');
    expect(f).toContain('NORMAL_TBNViewMatrix');
    expect(f.match(/directDiffuse = \( directDiffuse \+/g)).toHaveLength(3);
    expect(f.match(/directSpecular = \( directSpecular \+/g)).toHaveLength(3);
    const distribution = f.match(/fn (\w+) \( alpha : f32, dotNH : f32 \)/)?.[1];
    expect(distribution).toBeDefined();
    expect(f.split(distribution + '(')).toHaveLength(7); // six lookups, one per lobe and per light
    for (const name of ['uSssStrength', 'uSssWrap', 'uSssTint', 'uSssBackScatter', 'uSecondarySpecStrength',
      'uSecondaryRoughness', 'uPeachFuzzStrength', 'uPeachFuzzColor', 'uCavityStrength', 'uPoreNormalStrength'] as const) {
      expect(code.binding(name)).toBe(skin[name]);
    }
    const version = skin.version;
    skin.uSssStrength.value = 0.35;
    skin.uPeachFuzzColor.value.set('#ead7cc');
    skin.uPoreNormalStrength.value = 0.82;
    expect(code.binding('uSssStrength')).toMatchObject({ value: 0.35 });
    expect(code.binding('uPeachFuzzColor')).toMatchObject({ value: new Color('#ead7cc') });
    expect(code.binding('uPoreNormalStrength')).toMatchObject({ value: 0.82 });
    expect(skin.version).toBe(version);
    expect(shader(skin).fragment).toContain('dpdx( v_positionView )');
  });

  it('honors zero strengths and independent option values without sharing mutable controls', () => {
    const skin = createRealisticSkinMaterial({ sssStrength: 0, sssWrap: 0.25, sssTint: 0xcc6755, sssBackScatter: 0,
      secondarySpecStrength: 0, secondaryRoughness: 0.25, peachFuzzStrength: 0, peachFuzzColor: 0xfedcba,
      cavityStrength: 0, poreNormalStrength: 0 });
    expect(skin.uSssStrength.value).toBe(0);
    expect(skin.uSssWrap.value).toBe(0.25);
    expect(skin.uSssTint.value).toEqual(new Color(0xcc6755));
    expect(skin.uSssBackScatter.value).toBe(0);
    expect(skin.uSecondarySpecStrength.value).toBe(0);
    expect(skin.uSecondaryRoughness.value).toBe(0.25);
    expect(skin.uPeachFuzzStrength.value).toBe(0);
    expect(skin.uPeachFuzzColor.value).toEqual(new Color(0xfedcba));
    expect(skin.uCavityStrength.value).toBe(0);
    expect(skin.uPoreNormalStrength.value).toBe(0);
    expect(new RealisticSkinMaterial().uSssTint.value).not.toBe(skin.uSssTint.value);
  });

  it('builds the skin graph on a skinned 52-target head driven by the shared rig helper', () => {
    const geometry = new PlaneGeometry();
    geometry.computeTangents();
    geometry.setAttribute('skinIndex', new Uint16BufferAttribute(16, 4));
    geometry.setAttribute('skinWeight', new Float32BufferAttribute([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], 4));
    geometry.morphTargetsRelative = true;
    geometry.morphAttributes.position = ARKIT_NAMES.map(name =>
      Object.assign(new Float32BufferAttribute(12, 3), { name }));
    const material = createRealisticSkinMaterial({ normalMap: new Texture(), ormSssMap: new Texture() });
    const mesh = new SkinnedMesh(geometry, material);
    const head = new Bone();
    mesh.bind(new Skeleton([head]));
    const driver = new TutorFaceDriver();
    driver.setDebugOverride({ eyeBlinkLeft: 1, jawOpen: 0.36 });
    driver.update({ dt: 0, gazeX: 0.4 });
    driver.applyToRig({ meshes: [mesh], head });
    expect(mesh.morphTargetInfluences).toHaveLength(52);
    expect(mesh.morphTargetInfluences?.[ARKIT_INDEX.eyeBlinkLeft]).toBe(1);
    expect(mesh.morphTargetInfluences?.[ARKIT_INDEX.jawOpen]).toBe(0.36);
    const { vertex, fragment } = meshShader(mesh);
    expect(vertex).toContain('textureLoad(');
    expect(vertex).toContain('skinWeight.x');
    expect(vertex.indexOf('textureLoad(')).toBeLessThan(vertex.indexOf('skinWeight.x'));
    expect(fragment).toContain('object.uPoreNormalStrength');
    expect(fragment).toContain('object.uSssBackScatter');
  });

  it('accepts linear data and rejects sRGB, premultiplied, missing-alpha and HDR data maps', () => {
    const tex = new Texture();
    const rgba = new CompressedTexture([], 4, 4, RGBA_BPTC_Format);
    expect(createRealisticSkinMaterial({ normalMap: tex, ormSssMap: rgba }).ormSssMap).toBe(rgba);
    tex.colorSpace = LinearSRGBColorSpace;
    expect(createRealisticSkinMaterial({ normalMap: tex, ormSssMap: tex }).normalMap).toBe(tex);
    expect(() => createRealisticSkinMaterial({ normalMap: albedo() })).toThrow(/normalMap.*linear/);
    expect(() => createRealisticSkinMaterial({ ormSssMap: albedo() })).toThrow(/ormSssMap.*linear/);
    tex.premultiplyAlpha = true;
    expect(() => createRealisticSkinMaterial({ ormSssMap: tex })).toThrow(/unpremultiplied/);
    const rgb = new CompressedTexture([], 4, 4, RGB_ETC2_Format);
    expect(() => createRealisticSkinMaterial({ ormSssMap: rgb })).toThrow(/four independent/);
    const hdr = new CompressedTexture([], 4, 4, RGB_BPTC_UNSIGNED_Format);
    expect(() => createRealisticSkinMaterial({ map: hdr })).toThrow(/LDR/);
    tex.type = HalfFloatType;
    expect(() => createRealisticSkinMaterial({ normalMap: tex })).toThrow(/LDR/);
    expect(() => createRealisticEyeInteriorMaterial({ map: tex })).toThrow(/LDR/);
  });
});

describe('RealisticEyeMaterial', () => {
  it('builds a procedural blue-gray iris, concave lighting model and matte stroma without extra lookups', () => {
    const eye = createRealisticEyeInteriorMaterial();
    expect(eye).toBeInstanceOf(RealisticEyeMaterial);
    expectOpaqueSurface(eye);
    expect(eye.setupLightingModel()).toBeInstanceOf(RealisticEyeLightingModel);
    expect(eye.map).toBeNull();
    expect(eye.irisUvLinear).toBe(true);
    expect(eye.uIrisParallaxDepth.value).toBe(0.036);
    expect(eye.uIrisUvCenter.value).toEqual(new Vector2(0.5, 0.5));
    expect(eye.uIrisUvRadius.value).toBe(0.24);
    expect(eye.uPupilScale.value).toBe(1.08);
    expect(eye.uLimbalDarken.value).toBe(0.38);
    expect(eye.uScleraTint.value).toEqual(new Color('#ebe0d6'));
    expect(eye.uIrisSssStrength.value).toBe(0.48);
    expect(eye.uUpperLidShadow.value).toBe(0.78);
    expect(eye.uLowerLidShadow.value).toBe(0.24);
    expect(eye.uGazePitch.value).toBe(0);
    expect(eye.uGazeYaw.value).toBe(0);
    expect(eye.uBlinkAmount.value).toBe(0);
    expect(eye.uEyeRoughness.value).toBe(0.16);
    const code = shader(eye);
    expect(code.fragment).not.toContain('textureSample(');
    expect(code.fragment.match(/textureSampleLevel\(/g)).toHaveLength(1);
    expect(code.fragment).toContain('atan2(');
    expect(code.fragment).toContain('fwidth(');
    expect(code.fragment).toContain('dpdx( v_positionView )');
    expect(code.fragment).toContain('positionViewDirection * TBNViewMatrix');
    expect(code.fragment).toContain('clamp( object.uPupilScale, 0.65, 1.45 )');
    expect(code.fragment).toContain('smoothstep( 0.76, 0.98,');
    expect(code.fragment).not.toContain('2.333333');
    expect(code.fragment).not.toContain('26.0, 28.0, 24.0');
    // Matte iris stroma roughness (0.44) and F0 specular suppression (0.2) separated from wet sclera.
    expect(code.fragment).toContain('0.44');
    expect(code.fragment).toContain('object.uIrisSssStrength');
    expect(code.fragment).toContain('object.uGazeYaw');
    for (const name of ['uIrisParallaxDepth', 'uIrisUvCenter', 'uIrisUvRadius', 'uPupilScale', 'uLimbalDarken',
      'uScleraTint', 'uIrisSssStrength', 'uUpperLidShadow', 'uLowerLidShadow', 'uGazePitch', 'uGazeYaw',
      'uBlinkAmount', 'uEyeRoughness'] as const) {
      expect(code.binding(name)).toBe(eye[name]);
    }
  });

  it('samples one projected tile, pins the sclera, supports legacy UV fallback and keeps controls live', () => {
    const center = new Vector2(0.53, 0.46);
    const map = albedo();
    const eye = createRealisticEyeInteriorMaterial({
      map, irisParallaxDepth: 0.035, irisUvCenter: center, irisUvRadius: 0.26, pupilScale: 5,
      limbalDarken: 0.28, scleraTint: '#f8e9df', upperLidShadow: 0.51, blinkAmount: 0.3, eyeRoughness: 0.24,
    });
    expect(eye.uIrisUvCenter.value).toEqual(center);
    expect(eye.uIrisUvCenter.value).not.toBe(center);
    expect(eye.uIrisParallaxDepth.value).toBe(0.035);
    expect(eye.uIrisUvRadius.value).toBe(0.26);
    expect(eye.uPupilScale.value).toBe(1.45);
    expect(eye.uLimbalDarken.value).toBe(0.28);
    expect(eye.uScleraTint.value).toEqual(new Color('#f8e9df'));
    expect(eye.uUpperLidShadow.value).toBe(0.51);
    expect(eye.uBlinkAmount.value).toBe(0.3);
    expect(eye.uEyeRoughness.value).toBe(0.24);
    expect(createRealisticEyeInteriorMaterial({ pupilScale: 0 }).uPupilScale.value).toBe(0.65);
    expect(eye.map).toBe(map);
    const code = shader(eye, true);
    const f = code.fragment;
    expect(f.match(/textureSample\(/g)).toHaveLength(1);
    expect(f.match(/textureSampleLevel\(/g)).toHaveLength(1);
    expect(f).not.toContain('atan2(');
    expect(f).not.toContain('0.58');
    expect(code.vertex).toContain('v_tangentView');
    expect(f).toContain('positionViewDirection * TBNViewMatrix');
    expect(f).toContain('max( object.uIrisUvRadius, 0.00001 )');
    expect(f).toContain('1e-12');
    expect(f).toContain('object.uIrisParallaxDepth');
    expect(f).toContain('clamp( object.uPupilScale, 0.65, 1.45 )');
    const disk = f.match(/let (\w+) = \( 1\.0 - smoothstep\( 0\.975, 1\.0,/)?.[1];
    expect(disk).toBeDefined();
    expect(f.split('\n').find(line => line.includes('textureSample('))).toContain('* vec2<f32>( ' + disk + ' )');
    // Optional fallback radial remap activates only when irisUvLinear is explicitly false.
    const legacy = createRealisticEyeInteriorMaterial({ map, irisUvLinear: false });
    expect(shader(legacy, true).fragment).toContain('0.58');
    const version = eye.version;
    eye.uIrisUvCenter.value.set(0.48, 0.47);
    eye.uPupilScale.value = 1.25;
    eye.uBlinkAmount.value = 0.83;
    expect(code.binding('uIrisUvCenter')).toMatchObject({ value: new Vector2(0.48, 0.47) });
    expect(code.binding('uPupilScale')).toMatchObject({ value: 1.25 });
    expect(code.binding('uBlinkAmount')).toMatchObject({ value: 0.83 });
    expect(eye.version).toBe(version);
  });

  it('drives independent compiled lash shadows from the same final blink weights as the meshes', () => {
    const leftEyeMaterial = new RealisticEyeMaterial({ map: albedo(), pupilScale: 1.16 });
    const rightEyeMaterial = leftEyeMaterial.clone();
    expect(rightEyeMaterial.map).toBe(leftEyeMaterial.map);
    expect(rightEyeMaterial.uPupilScale.value).toBe(1.16);
    rightEyeMaterial.uPupilScale.value = 1.12;
    rightEyeMaterial.uIrisUvCenter.value.x = 0.49;
    expect(leftEyeMaterial.uPupilScale.value).toBe(1.16);
    expect(leftEyeMaterial.uIrisUvCenter.value.x).toBe(0.5);
    const left = shader(leftEyeMaterial), right = shader(rightEyeMaterial);
    const driver = new TutorFaceDriver();
    const morphTargetInfluences = [0, 0];
    driver.setDebugOverride({ eyeBlinkLeft: 0.17, eyeBlinkRight: 1 });
    driver.update({ dt: 0 });
    driver.applyToRig({
      leftEyeMaterial, rightEyeMaterial,
      meshes: [{ morphTargetDictionary: { eyeBlinkLeft: 0, eyeBlinkRight: 1 }, morphTargetInfluences }],
    });
    expect(morphTargetInfluences).toEqual([0.17, 1]);
    expect(left.binding('uBlinkAmount')).toMatchObject({ value: morphTargetInfluences[0] });
    expect(right.binding('uBlinkAmount')).toMatchObject({ value: morphTargetInfluences[1] });
    expect(left.binding('uBlinkAmount')).not.toBe(right.binding('uBlinkAmount'));
  });
});

describe('transparent cornea, tear line, caruncle and conjunctiva', () => {
  it('builds single-lobe additive wet surfaces with clean specular catchlights and cornea lid masking', () => {
    const cornea = createRealisticCorneaMaterial();
    const tear = createRealisticTearLineMaterial();
    expect(cornea.roughness).toBe(0.018);
    expect(cornea.ior).toBe(1.376);
    expect(cornea.opacity).toBe(1);
    expect(cornea.color).toEqual(new Color(0x000000));
    expect(tear.roughness).toBe(0.025);
    expect(tear.ior).toBe(1.336);
    expect(tear.opacity).toBe(0.88);
    expect(tear.color).toEqual(new Color(0x000000));
    for (const material of [cornea, tear]) {
      expect(material).toBeInstanceOf(MeshPhysicalNodeMaterial);
      expect(material.transparent).toBe(true);
      expect(material.premultipliedAlpha).toBe(false);
      expect(material.depthWrite).toBe(false);
      expect(material.depthTest).toBe(true);
      expect(material.clearcoat).toBe(0);
      expect(material.metalness).toBe(0);
      expect(material.transmission).toBe(0);
      expect(material.opacityNode?.isNode).toBe(true);
      expect(material.maskNode).toBeNull();
      const { fragment } = shader(material);
      expect(fragment).not.toContain('clearcoatSpecularDirect');
      expect(fragment).not.toContain('textureSample(');
      expect(fragment.match(/textureSampleLevel\(/g)).toHaveLength(1);
      expect(fragment).toMatch(/textureSampleLevel\(.*, 0\.0 \)\.xy/);
    }
    const corneaCode = shader(cornea);
    expect(corneaCode.binding('uUpperLidShadow')).toBe(cornea.uUpperLidShadow);
    expect(corneaCode.binding('uBlinkAmount')).toBe(cornea.uBlinkAmount);
    expect(corneaCode.binding('uGazeYaw')).toBe(cornea.uGazeYaw);
    cornea.setLidState({ blink: 0.4, wide: 0.5, gazePitch: -0.1, gazeYaw: 0.22 });
    expect(cornea.uBlinkAmount.value).toBe(0.4);
    expect(cornea.uGazePitch.value).toBe(-0.1);
    expect(cornea.uGazeYaw.value).toBe(0.22);

    const tuned = createRealisticTearLineMaterial({ color: '#101010', opacity: 0.05, roughness: 0.045, ior: 1.35 });
    expect(tuned.color).toEqual(new Color('#101010'));
    expect(tuned.opacity).toBe(0.05);
    expect(tuned.roughness).toBe(0.045);
    expect(tuned.ior).toBe(1.35);
  });

  it('builds dedicated opaque caruncle and conjunctiva materials with live orbital lid AO', () => {
    const caruncle = createRealisticCaruncleMaterial();
    const conjunctiva = createRealisticConjunctivaMaterial();
    expect(caruncle).toBeInstanceOf(MeshPhysicalNodeMaterial);
    expect(caruncle.transparent).toBe(false);
    expect(caruncle.roughness).toBeCloseTo(0.24);
    expect(caruncle.clearcoat).toBeCloseTo(0.28);
    expect(conjunctiva).toBeInstanceOf(MeshStandardNodeMaterial);
    expect(conjunctiva.transparent).toBe(false);
    expect(conjunctiva.roughness).toBeCloseTo(0.34);

    const carCode = shader(caruncle);
    const conjCode = shader(conjunctiva);
    expect(carCode.binding('uBlinkAmount')).toBe(caruncle.uBlinkAmount);
    expect(conjCode.binding('uBlinkAmount')).toBe(conjunctiva.uBlinkAmount);
    expect(conjCode.binding('uUpperLidClearance')).toBe(conjunctiva.uUpperLidClearance);
    expect(conjCode.binding('uLowerLidClearance')).toBe(conjunctiva.uLowerLidClearance);
    expect(conjCode.fragment).toContain('AmbientOcclusion =');

    caruncle.setLidState({ blink: 0.6 }, { blink: 0.1 });
    expect(caruncle.uBlinkAmount.value).toBe(0.6);
    expect(caruncle.uBlinkAmountRight.value).toBe(0.1);
    conjunctiva.setLidState({ blink: 0.8, squint: 0.5 }, { blink: 0.2, wide: 0.4 });
    expect(conjunctiva.uBlinkAmount.value).toBe(0.8);
    expect(conjunctiva.uBlinkAmountRight.value).toBe(0.2);
    expect(conjunctiva.uLowerLidClearance.value).toBeLessThan(1);
    expect(conjunctiva.uUpperLidClearanceRight.value).toBeGreaterThan(1);
    caruncle.dispose();
    conjunctiva.dispose();
  });

  it('releases each material without disposing borrowed albedo, normal or packed textures', () => {
    const map = albedo(), normalMap = new Texture(), ormSssMap = new Texture();
    const borrowed = [map, normalMap, ormSssMap].map(tex => vi.spyOn(tex, 'dispose'));
    const materials = [
      createRealisticSkinMaterial({ map, normalMap, ormSssMap }), createRealisticEyeInteriorMaterial({ map }),
      createRealisticCorneaMaterial(), createRealisticTearLineMaterial(),
      createRealisticCaruncleMaterial(), createRealisticConjunctivaMaterial(),
    ];
    for (const material of materials) {
      const onDispose = vi.fn();
      material.addEventListener('dispose', onDispose);
      material.dispose();
      expect(onDispose).toHaveBeenCalledOnce();
    }
    for (const dispose of borrowed) expect(dispose).not.toHaveBeenCalled();
  });

  it('shares wet eye maps and clears stale bindings on repeated physical material copies', () => {
    const source = createRealisticCorneaMaterial(), target = createRealisticCorneaMaterial();
    const previous = new CubeTexture(), env = new CubeTexture();
    const clone = vi.spyOn(env, 'clone'), overwrite = vi.spyOn(previous, 'copy');
    source.envMap = env;
    target.envMap = previous;
    expect(target.copy(source).envMap).toBe(env);
    expect(source.clone().envMap).toBe(env);
    expect(target.copy(target).envMap).toBe(env);
    source.envMap = null;
    expect(target.copy(source).envMap).toBeNull();
    expect(clone).not.toHaveBeenCalled();
    expect(overwrite).not.toHaveBeenCalled();
  });
});
