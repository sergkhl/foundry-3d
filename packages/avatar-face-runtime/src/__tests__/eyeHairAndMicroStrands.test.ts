import { assert, describe, expect, it, vi } from 'vitest';
import {
  AmbientLight, Bone, BufferGeometry, Color, CubeTexture, DataArrayTexture, DirectionalLight, Float32BufferAttribute,
  HemisphereLight, Mesh, MeshPhysicalNodeMaterial, MeshStandardMaterial,
  NoBlending, NodeFrame, NodeMaterial, OrthographicCamera, PerspectiveCamera, PlaneGeometry, Quaternion,
  RedFormat, RenderTarget, Scene, Skeleton,
  SkinnedMesh, StorageBufferAttribute, Texture, Uint16BufferAttribute, Uint32BufferAttribute, Vector3, WebGPURenderer, WGSLNodeBuilder,
  type Material, type Node,
} from 'three/webgpu';
import { lights, mrt, output, velocity } from 'three/tsl';
import { zipSync } from 'three/addons/libs/fflate.module.js';
import { RealisticEyeMaterial, createRealisticTearLineMaterial } from '../realisticEyeMaterialTsl.ts';
import { AvatarHairMaterial } from '../hairMaterialTsl.ts';
import { createPortraitHairMaterial } from '../portrait/portraitBustBinder.ts';
import {
  RealisticOralLightingModel, RealisticOralMaterial, computeLipAperture, createRealisticOralMaterial,
} from '../portrait/oralMaterialsTsl.ts';
import {
  MicroStrandRibbons, createTestMicroStrandData, parseMicroStrandBuffers, parseMicroStrandNpz,
} from '../portrait/microStrandRibbons.ts';

// Compile the actual graph without a device. For shadows, intercept
// the draw only after Renderer.renderObject has prepared the real override.
function shader(input: Material | Mesh, pass: 'color' | 'shadow' | 'velocity' = 'color', orthographic = false) {
  const mesh = input instanceof Mesh ? input : new Mesh(new PlaneGeometry(), input);
  const renderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement });
  Object.assign(renderer, { hasFeature: () => false, _bindings: { getSharedBindGroup: (g: unknown) => g } });
  Object.assign(renderer.backend, { renderer });
  const camera = orthographic ? new OrthographicCamera() : new PerspectiveCamera();
  const scene = new Scene(), lightsNode = lights([new DirectionalLight(), new AmbientLight(), new HemisphereLight()]);
  if (pass === 'velocity') {
    const target = new RenderTarget(8, 8, { count: 2 });
    target.textures[0]!.name = 'output';
    target.textures[1]!.name = 'velocity';
    renderer.setRenderTarget(target);
    renderer.setMRT(mrt({ output, velocity }));
  }
  const build = (target: Mesh) => {
    const builder = new WGSLNodeBuilder(target, renderer) as WGSLNodeBuilder & {
      getUniformBufferLimit(): number; build(): void; vertexShader: string; fragmentShader: string;
      uniforms: { fragment: { name: string; node: Node }[] }; updateBeforeNodes: Node[];
    };
    Object.assign(builder, { getUniformBufferLimit: () => 65536, scene, lightsNode, camera });
    builder.build();
    const frame = Object.assign(new NodeFrame(), { renderer, camera, scene, object: target, material: target.material });
    expect(builder.vertexShader + builder.fragmentShader).not.toMatch(/NaN|Infinity|undefined/);
    return {
      vertex: builder.vertexShader, fragment: builder.fragmentShader,
      binding: (name: string) => builder.uniforms.fragment.find(u => u.name === name)?.node,
      beforeDraw(id: number) {
        frame.frameId = id;
        for (const node of builder.updateBeforeNodes) frame.updateBeforeNode(node);
      },
    };
  };
  if (pass !== 'shadow') return build(mesh);
  scene.overrideMaterial = Object.assign(new NodeMaterial(), { isShadowPassMaterial: true, blending: NoBlending });
  let result: ReturnType<typeof build> | undefined;
  Object.assign(renderer, {
    _handleObjectFunction: (_object: Mesh, material: Material) => { result = build(new Mesh(mesh.geometry, material)); },
  });
  renderer.renderObject(mesh, scene, camera, mesh.geometry, mesh.material as Material, null, lightsNode);
  if (!result) throw new Error('Missing shadow override');
  return result;
}

describe('eye aperture, sclera and tear film', () => {
  it('tracks two lid clearances, pitch and gaze yaw while leaving blink independently drivable', () => {
    const eye = new RealisticEyeMaterial();
    expect(eye.uUpperLidClearance.value).toBe(1);
    expect(eye.uLowerLidClearance.value).toBe(1);
    expect(eye.uGazePitch.value).toBe(0);
    expect(eye.uGazeYaw.value).toBe(0);
    expect(eye.uLowerLidShadow.value).toBe(0.24);
    const code = shader(eye), version = eye.version;
    eye.setLidState({ blink: 0.52, squint: 0.65, gazePitch: -0.22, gazeYaw: 0.31 });
    expect(eye.uUpperLidClearance.value).toBeLessThan(1);
    expect(eye.uLowerLidClearance.value).toBeLessThan(eye.uUpperLidClearance.value);
    expect(code.binding('uGazePitch')).toMatchObject({ value: -0.22 });
    expect(code.binding('uGazeYaw')).toMatchObject({ value: 0.31 });
    expect(code.binding('uBlinkAmount')).toMatchObject({ value: 0.52 });
    for (const key of ['uUpperLidClearance', 'uLowerLidClearance', 'uUpperLidShadow', 'uLowerLidShadow', 'uGazeYaw'] as const) {
      expect(code.binding(key)).toBe(eye[key]);
    }
    eye.uBlinkAmount.value = 1;
    expect(code.binding('uBlinkAmount')).toMatchObject({ value: 1 });
    eye.setLidState({ wide: 1, blink: -0.4 });
    expect(eye.uUpperLidClearance.value).toBeGreaterThan(1);
    expect(eye.uBlinkAmount.value).toBe(0);
    expect(eye.uGazePitch.value).toBe(0);
    expect(eye.uGazeYaw.value).toBe(0);
    expect(eye.version).toBe(version);
  });

  it('strictly darkens the limbus without baked-lid undo or duplicate procedural capillaries', () => {
    const map = Object.assign(new Texture(), { name: 'eye_L' });
    const eye = new RealisticEyeMaterial({ map, gazePitch: 0.24, gazeYaw: -0.18, lowerLidClearance: 0.4 });
    const other = eye.clone();
    other.uIrisSssStrength.value = 0.9;
    other.setLidState({ blink: 1, gazeYaw: 0.35 });
    expect(eye.uIrisSssStrength.value).toBe(0.48);
    expect(eye.uLowerLidClearance.value).toBe(0.4);
    expect(eye.uGazePitch.value).toBe(0.24);
    expect(eye.uGazeYaw.value).toBe(-0.18);
    const code = shader(eye);
    expect(code.binding('uIrisSssStrength')).toBe(eye.uIrisSssStrength);
    expect(code.binding('uLimbalDarken')).toBe(eye.uLimbalDarken);
    // Clean single tile lookup + DFG only, no OETF/EOTF lid restore, no brightening bull's-eye halo.
    expect(code.fragment.match(/textureSample\(/g)).toHaveLength(1);
    expect(code.fragment.match(/textureSampleLevel\(/g)).toHaveLength(1);
    expect(code.fragment).toContain('smoothstep( 0.76, 0.98,');
    expect(code.fragment).toContain('smoothstep( 0.98, 1.08,');
    expect(code.fragment).not.toContain('26.0, 28.0, 24.0');
    expect(code.fragment).not.toContain('2.333333');
    // Lid shadow attenuates direct lighting and ambient occlusion rather than tinting flat albedo only.
    expect(code.fragment).toContain('AmbientOcclusion =');
    expect(code.fragment).toContain('directDiffuse =');
  });

  it('bends the single-lobe meniscus normal concavely -(2v - 1) and filters subpixel roughness', () => {
    const tear = createRealisticTearLineMaterial();
    expect(tear.uMeniscusStrength.value).toBe(0.65);
    expect(tear.premultipliedAlpha).toBe(false);
    expect(tear.clearcoat).toBe(0);
    expect(tear.normalNode?.isNode).toBe(true);
    expect(tear.clearcoatNormalNode).toBeNull();
    const code = shader(tear);
    expect(code.binding('uMeniscusStrength')).toBe(tear.uMeniscusStrength);
    expect(code.fragment).toContain('bitangentView');
    // Concave sign: 1.0 - (v * 2.0) tilts lower lid (v < 0.5) up +Y and globe (v > 0.5) down -Y.
    expect(code.fragment).toMatch(/1\.0 - \( \w+\.y \* 2\.0 \)/);
    expect(code.fragment.split('\n').find(line => line.trim().startsWith('Roughness ='))).toMatch(/sqrt\( min\( \( fwidth\(/);
    expect(code.fragment).not.toContain('clearcoatSpecularDirect');
    expect(createRealisticTearLineMaterial({ meniscusStrength: 0 }).uMeniscusStrength.value).toBe(0);
  });
});

describe('oral cavity', () => {
  it.each([['enamel', 0.16], ['gum', 0.30], ['tongue', 0.26], ['teethGums', 0.16]] as const)(
    'gates %s visibility, light-responsive bounce and wet highlights on a single live jaw uniform', (part, roughness) => {
      const oral = createRealisticOralMaterial({ part, jawOpen: -1 });
      expect(oral).toBeInstanceOf(MeshPhysicalNodeMaterial);
      expect(oral.setupLightingModel()).toBeInstanceOf(RealisticOralLightingModel);
      expect(oral.part).toBe(part);
      expect(oral.roughness).toBe(roughness);
      expect(oral.uJawOpen.value).toBe(0);
      expect(oral.clearcoat).toBeGreaterThan(0);
      const code = shader(oral), version = oral.version;
      expect(code.binding('uOralBounceColor')).toBe(oral.uOralBounceColor);
      expect(code.binding('uOralBounceStrength')).toBe(oral.uOralBounceStrength);
      expect(code.fragment).toContain('AmbientOcclusion =');
      expect(code.fragment).toContain('clearcoatSpecularDirect');
      expect(code.fragment.match(/\birradiance = \( irradiance \+/g)).toHaveLength(2);
      expect(code.fragment).not.toMatch(/\b(radiance|clearcoatRadiance) = \( \1 \+/);
      // Oral bounce scales strictly by received studio light instead of fixed unlit emissive.
      expect(code.fragment).not.toMatch(/EmissiveColor = .*uOralBounceColor/);
      expect(code.fragment).toMatch(/indirectDiffuse = \( indirectDiffuse \+ .*directDiffuse \+ indirectDiffuse.*uOralBounceColor.*uOralBounceStrength/);
      if (part === 'tongue') expect(code.fragment).toContain('fwidth(');
      if (part === 'enamel') {
        expect(code.fragment).toContain('Roughness = min( ( max( 0.16,');
        expect(code.fragment).toContain('IOR = 1.54;');
      }
      oral.setJawOpen(0.4);
      expect(code.binding('uJawOpen')).toMatchObject({ value: 0.4 });
      oral.setJawOpen(2);
      expect(oral.uJawOpen.value).toBe(1);
      expect(oral.version).toBe(version);
    });

  it('includes mouthFunnel and tongueOut in computeLipAperture while keeping sealed lips dark', () => {
    const dict = { jawOpen: 0, mouthClose: 1, mouthFunnel: 2, tongueOut: 3 };
    expect(computeLipAperture([0.05, 0, 0.6, 0], dict)).toBeCloseTo(0.05 + 0.95 * (0.45 * 0.6), 5);
    expect(computeLipAperture([0.03, 0, 0, 0.8], dict)).toBeCloseTo(0.03 + 0.97 * (0.25 * 0.8), 5);
    expect(computeLipAperture([0.2, 0.88, 0.5, 0.5], dict)).toBe(0);
  });

  it('lifts only visible upper enamel through the lip aperture, including after a clone', () => {
    const gate = 'smoothstep( 0.12, 0.34, object.uJawOpen )';
    const upper = new RealisticOralMaterial({ part: 'teethGums', upperArch: true, map: new Texture() });
    expect(shader(upper).fragment).toContain(gate);
    const clone = upper.clone();
    expect(clone.upperArch).toBe(true);
    expect(shader(clone).fragment).toContain(gate);
    expect(clone.uJawOpen).not.toBe(upper.uJawOpen);
    for (const part of ['tongue', 'gum', 'teethGums'] as const) {
      const shaded = new RealisticOralMaterial({ part, upperArch: part !== 'teethGums', map: new Texture() });
      expect(shader(shaded).fragment).not.toContain(gate);
    }
  });

  it('shares borrowed maps on clone and copy into an already textured mouth, keeping controls local', () => {
    const map = new Texture(), previous = new Texture(), clearcoatMap = new Texture();
    const cloneMap = vi.spyOn(map, 'clone'), cloneCoat = vi.spyOn(clearcoatMap, 'clone');
    const overwrite = vi.spyOn(previous, 'copy');
    const source = new RealisticOralMaterial({
      part: 'teethGums', upperArch: true, map, jawOpen: 0.4, oralBounceColor: 0xdd5588, oralBounceStrength: 0.31,
    });
    source.clearcoatMap = clearcoatMap;
    const target = new RealisticOralMaterial({ part: 'tongue', map: previous });
    const jaw = target.uJawOpen, version = target.version;
    expect(target.copy(source)).toBe(target);
    expect(target.version).toBeGreaterThan(version);
    expect(target.uJawOpen).toBe(jaw);
    for (const copy of [target, source.clone()]) {
      expect(copy.map).toBe(map);
      expect(copy.clearcoatMap).toBe(clearcoatMap);
      expect(copy.part).toBe('teethGums');
      expect(copy.upperArch).toBe(true);
      const { binding } = shader(copy);
      for (const key of ['uJawOpen', 'uOralBounceColor', 'uOralBounceStrength'] as const) {
        expect(binding(key)).toBe(copy[key]);
        expect(copy[key]).not.toBe(source[key]);
        expect(copy[key].value).toEqual(source[key].value);
      }
      copy.setJawOpen(1);
      copy.uOralBounceColor.value.set(0);
      copy.dispose();
    }
    expect(source.uJawOpen.value).toBe(0.4);
    expect(source.uOralBounceColor.value).toEqual(new Color(0xdd5588));
    expect(cloneMap).not.toHaveBeenCalled();
    expect(cloneCoat).not.toHaveBeenCalled();
    expect(overwrite).not.toHaveBeenCalled();
  });

  it('uses a shared texture-derived mask for enamel roughness, IOR and tooth tint', () => {
    const map = new Texture(), dispose = vi.spyOn(map, 'dispose');
    const oral = new RealisticOralMaterial({ part: 'teethGums', map, color: 0x888888, oralBounceStrength: 0 });
    const { fragment } = shader(oral);
    const mask = fragment.match(/let (\w+) = .*smoothstep\( 0\.36, 0\.63, .*min\( .*\.y, .*\.z/)?.[1];
    expect(mask).toBeDefined();
    expect(fragment).toContain('mix( 0.3, 0.16, ' + mask);
    expect(fragment).toContain('mix( 1.37, 1.54, ' + mask);
    expect(fragment).toContain('floor(');
    expect(fragment).toContain('smoothstep( 0.63, 0.87,');
    expect(oral.uOralBounceStrength.value).toBe(0);
    const copy = oral.clone();
    copy.setJawOpen(0.7);
    expect(copy.map).toBe(map);
    expect(oral.uJawOpen.value).toBe(0);
    copy.dispose();
    oral.dispose();
    expect(dispose).not.toHaveBeenCalled();
  });
});

describe('card coverage and depth', () => {
  it('rejects empty blonde card texels before the strand BRDF and reserves MSAA for the combed edge', () => {
    const raw = new MeshStandardMaterial({
      name: 'HairCombed', alphaTest: 0.25, map: new Texture(), aoMap: new Texture(), normalMap: new Texture(),
    });
    const standard = { realistic: true, alphaMode: 'mask' as const, alphaToCoverage: true };
    const combed = createPortraitHairMaterial(raw, standard);
    const main = shader(combed).fragment;
    expect(main.match(/textureSampleBias\(/g)).toHaveLength(1);
    expect(main).toContain('smoothstep( 0.28, 0.32,');
    expect(main).not.toMatch(/fwidth\( DiffuseColor.w \)|pow\( sqrt\( max\(/);
    // Unified card shader gates alphaHash via uAlphaHashEnabled (0 shader recompiles on Standard <-> Ultra).
    expect(main).toContain('uAlphaHashEnabled');
    expect(combed.uAlphaHashEnabled.value).toBe(0);
    expect(main.match(/discard;/g)).toHaveLength(2);
    expect(main.indexOf('discard;')).toBeLessThan(main.indexOf('textureSample('));
    const shadow = shader(combed, 'shadow').fragment;
    expect(shadow.match(/textureSample\(/g)).toHaveLength(1);
    expect(shadow.match(/discard;/g)).toHaveLength(1);
    expect(shadow).toContain('uMaskCutoff');
    expect(combed.uMaskCutoff.value).toBeCloseTo(0.25, 6);
    expect(shadow).not.toMatch(/textureSampleBias|uFiberDetail|pixScale|fwidth/);
    for (const name of ['HairScalp', 'HairBaby', 'HairFlyaways']) {
      raw.name = name;
      const soft = createPortraitHairMaterial(raw, standard);
      const color = shader(soft).fragment;
      expect(color).not.toMatch(/textureSampleBias|pixScale|fwidth\( DiffuseColor.w \)/);
      expect(color.match(/discard;/g)).toHaveLength(1);
      const early = color.slice(0, color.indexOf('discard;'));
      expect(early.match(/textureSample\(/g)).toHaveLength(1);
      expect(early).not.toContain('object.uFiberDetail');
      expect(soft.alphaToCoverage).toBe(false);
      soft.dispose();
    }
    combed.dispose();
    raw.dispose();
  });

  it('tests map alpha once in the mask shadow override and preserves RGBA vertex fade', () => {
    const material = new AvatarHairMaterial({ map: new Texture(), alphaMode: 'mask', alphaToCoverage: true });
    const g = new PlaneGeometry();
    g.setAttribute('color', new Float32BufferAttribute(16, 4));
    material.vertexColors = true;
    const mesh = new Mesh(g, material);
    expect(material.alphaToCoverage).toBe(true);
    expect(material.opacityNode?.isNode).toBe(true);
    expect(shader(mesh).fragment).toContain('fwidth( DiffuseColor.w )');
    const code = shader(mesh, 'shadow');
    expect(code.fragment).toContain('uMaskCutoff');
    expect(code.vertex).toContain('color : vec4<f32>');
    expect(code.fragment.match(/discard;/g)!.length).toBeGreaterThanOrEqual(1);
    expect(code.fragment).not.toMatch(/uFiberDetail|pixScale|fwidth/);
    expect(new AvatarHairMaterial({ alphaToCoverage: true }).alphaToCoverage).toBe(false);
  });

  it('keeps the beauty hash and gives the shadow map an independent, live cutoff', () => {
    const material = new AvatarHairMaterial({
      map: new Texture(), tintMaskMap: new Texture(), depthMap: new Texture(), alphaMode: 'alphaHash',
      shadowAlphaCutoff: 0.43, alphaToCoverage: true,
    });
    expect(new AvatarHairMaterial({ alphaMode: 'alphaHash' }).uShadowAlphaCutoff.value).toBe(0.35);
    expect(material.alphaToCoverage).toBe(true);
    expect(material.alphaTest).toBe(0);
    expect(material.maskShadowNode?.isNode).toBe(true);
    const main = shader(material), shadow = shader(material, 'shadow');
    expect(main.fragment).toContain('pixScale');
    expect(main.fragment).not.toContain('uShadowAlphaCutoff');
    expect(shadow.fragment).not.toMatch(/pixScale|uTint|uFiberDetail/);
    expect(shadow.fragment.match(/discard;/g)).toHaveLength(1);
    expect(shadow.binding('uShadowAlphaCutoff')).toMatchObject({ value: 0.43 });
    material.uShadowAlphaCutoff.value = 0.27;
    expect(shadow.binding('uShadowAlphaCutoff')).toMatchObject({ value: 0.27 });
  });

  it('feathers the hashed fringe without changing shadow coverage or generic hair', () => {
    const map = new Texture();
    const hair = new AvatarHairMaterial({ map, alphaMode: 'alphaHash', hashAlphaFloor: 0.28 });
    const { fragment } = shader(hair);
    expect(fragment).toContain('smoothstep( 0.28, 0.32,');
    expect(fragment.match(/textureSampleBias\(/g)).toHaveLength(1);
    expect(fragment.match(/discard;/g)).toHaveLength(2); // Empty gutter, then native stochastic edge.
    expect(fragment.indexOf('discard;')).toBeLessThan(fragment.indexOf('textureSample('));
    expect(shader(hair, 'shadow').fragment).not.toContain('textureSampleBias');
    expect(shader(new AvatarHairMaterial({ map, alphaMode: 'alphaHash' })).fragment).not.toContain('textureSampleBias');
  });

  it('premultiplies soft strands once, rejects empty velocity texels and keeps a deterministic shadow', () => {
    const hair = new AvatarHairMaterial({ map: new Texture(), alphaMode: 'blend', alphaToCoverage: true });
    expect(hair).toMatchObject({
      transparent: true, depthWrite: false, depthTest: true, premultipliedAlpha: true,
      forceSinglePass: true, alphaToCoverage: false, alphaHash: false, alphaTest: 0,
    });
    const { fragment } = shader(hair, 'velocity');
    expect(fragment).not.toMatch(/pixScale|uShadowAlphaCutoff/);
    expect(fragment.match(/textureSample\(/g)).toHaveLength(1); // Shared RGBA
    expect(fragment.match(/textureSampleLevel\(/g)).toHaveLength(1); // DFG
    expect(fragment.match(/discard;/g)).toHaveLength(1);
    const shadow = shader(hair, 'shadow');
    expect(shadow.fragment).toContain('uShadowAlphaCutoff');
    expect(shadow.fragment).not.toMatch(/pixScale|uFiberDetail/);
  });

  it('preserves the selected array layer in all shadow modes without evaluating dye or fiber detail', () => {
    const geometry = new PlaneGeometry();
    geometry.setAttribute('aSlotLayer', new Uint32BufferAttribute(4, 1));
    for (const alphaMode of ['mask', 'alphaHash', 'blend'] as const) {
      const material = new AvatarHairMaterial({ map: new DataArrayTexture(), tintMaskMap: new Texture(), alphaMode });
      const { fragment } = shader(new Mesh(geometry, material), 'shadow');
      expect(fragment.match(/textureLoad\(/g)).toHaveLength(1);
      expect(fragment).toContain('i32( vSlotLayer )');
      expect(fragment.match(/discard;/g)!.length).toBeGreaterThanOrEqual(1);
      expect(fragment).not.toMatch(/uFiberDetail|uTint/);
    }
  });

  it('uses one RGB depth sample for relief, visibility and strand variation, retaining R-only maps', () => {
    const depthMap = Object.assign(new Texture(), { name: 'hair_blonde_depth', image: { width: 1024, height: 256 } });
    const hair = new AvatarHairMaterial({ depthMap });
    const code = shader(hair);
    expect(hair.uStrandIdVariation.value).toBe(0.14);
    expect(code.binding('uStrandIdVariation')).toBe(hair.uStrandIdVariation);
    const texel = code.fragment.match(/(\w+) = textureSample\(/)?.[1];
    expect(texel).toBeDefined();
    for (const channel of 'xyz') expect(code.fragment).toContain('clamp( ' + texel + '.' + channel);
    expect(code.fragment.match(/textureSample\(/g)).toHaveLength(1); // Packed atlas
    expect(code.fragment.match(/textureSampleLevel\(/g)).toHaveLength(1); // DFG
    const genericRgb = new AvatarHairMaterial({ depthMap: new Texture() });
    expect(genericRgb.depthMapChannels).toBe('rgb');
    expect(shader(genericRgb).fragment).toContain('uStrandIdVariation');
    const singleChannel = new AvatarHairMaterial({ depthMap: Object.assign(new Texture(), { format: RedFormat }) });
    expect(shader(singleChannel).fragment).not.toContain('uStrandIdVariation');
    expect(shader(new AvatarHairMaterial({ depthMap, depthMapChannels: 'r' })).fragment).not.toContain('uStrandIdVariation');
    const rgb = new AvatarHairMaterial({ depthMap: new Texture(), depthMapChannels: 'rgb', strandIdVariation: 0 });
    expect(shader(rgb).binding('uStrandIdVariation')).toMatchObject({ value: 0 });
  });

  it('ignores the differently packed old blonde atlas and true single-channel textures', () => {
    const name = 'hair_blonde_depth';
    const legacy = Object.assign(new Texture(), { name, image: { width: 2048, height: 128 } });
    const red = Object.assign(new Texture(), { name, format: RedFormat, image: { width: 1024, height: 256 } });
    for (const depthMap of [legacy, red]) {
      const hair = new AvatarHairMaterial({ depthMap });
      expect(hair.depthMapChannels).toBe('r');
      expect(shader(hair).binding('uStrandIdVariation')).toBeUndefined();
    }
  });
});

// Exact output of curves_groom.encode_micro_strands on a unit XY triangle.
// Two unequal paths exercise a nonzero first-point offset and signed residuals.
const unpack = (hex: string) => Uint8Array.from(hex.match(/../g)!, pair => Number.parseInt(pair, 16));
const attachments = unpack('0000010002000003333366660000000000000100020004026666333303000000');
const points = unpack('0000000008002a00f0ff400018001b00d8ff80003800030000000000f8ff5e018c00d0ff41000100');

function npy(bytes: Uint8Array): Uint8Array {
  const array = new Uint8Array(128 + bytes.length);
  array.set([147, 78, 85, 77, 80, 89, 1, 0, 118, 0]);
  const header = "{'descr': '|u1', 'fortran_order': False, 'shape': (" + bytes.length + ",), }";
  array.set(new TextEncoder().encode(header.padEnd(117) + '\n'), 10);
  array.set(bytes, 128);
  return array;
}

describe('quantized micro-strand inputs', () => {
  it('round-trips the exact LE attachment and point records including sliced byte views', () => {
    const slice = new Uint8Array(points.length + 5);
    slice.set(points, 3);
    const data = parseMicroStrandBuffers(attachments.buffer, slice.subarray(3, -2));
    expect([...data.corners]).toEqual([0, 1, 2, 0, 1, 2]);
    expect([...data.kinds]).toEqual([0, 4]);
    expect([...data.pointCounts]).toEqual([3, 2]);
    expect([...data.firstPoints]).toEqual([0, 3]);
    const a = new DataView(new ArrayBuffer(2 * 16)), p = new DataView(new ArrayBuffer(5 * 8));
    for (let s = 0; s < 2; ++s) {
      const i = s * 16;
      for (let k = 0; k < 3; ++k) a.setUint16(i + 2 * k, data.corners[3 * s + k]!, true);
      a.setUint8(i + 6, data.kinds[s]!);
      a.setUint8(i + 7, data.pointCounts[s]!);
      a.setUint16(i + 8, Math.round(data.weights[2 * s]! * 65535), true);
      a.setUint16(i + 10, Math.round(data.weights[2 * s + 1]! * 65535), true);
      a.setUint32(i + 12, data.firstPoints[s]!, true);
    }
    for (let i = 0; i < 5; ++i) {
      for (let k = 0; k < 3; ++k) p.setInt16(8 * i + 2 * k, data.points[4 * i + k]! * 65536, true);
      p.setUint16(8 * i + 6, Math.round(data.points[4 * i + 3]! * 1e6), true);
    }
    expect(new Uint8Array(a.buffer)).toEqual(attachments);
    expect(new Uint8Array(p.buffer)).toEqual(points);
  });

  it.each([0, 6] as const)('loads a NumPy sidecar with ZIP level %s', level => {
    const archive = zipSync({ 'points.npy': npy(points), 'attachments.npy': npy(attachments) }, { level });
    expect(parseMicroStrandNpz(archive)).toEqual(parseMicroStrandBuffers(attachments, points));
  });

  it('rejects truncated records, malformed ranges, invalid barycentrics and mismatched arrays', () => {
    expect(() => parseMicroStrandBuffers(attachments.subarray(1), points)).toThrow(/16-byte/);
    expect(() => parseMicroStrandBuffers(attachments, points.subarray(1))).toThrow(/8-byte/);
    expect(() => parseMicroStrandBuffers(attachments, points.subarray(8))).toThrow(/count/);
    const bad = attachments.slice();
    bad[28] = 24; // Byte offset where the encoder expects a point index.
    expect(() => parseMicroStrandBuffers(bad, points)).toThrow(/range/);
    bad[9] = 255;
    expect(() => parseMicroStrandBuffers(bad, points)).toThrow(/weights/);
    expect(() => parseMicroStrandNpz(zipSync({ 'points.npy': npy(points) }))).toThrow(/NPY/);
  });
});

function skinnedHead(relative = true) {
  const geometry = new BufferGeometry();
  const base = [0, 0, 0, 1, 0, 0, 0, 1, 0, 8, 8, 8];
  const pose = [0.25, 0, 0.5, 0.25, 1, 0.5, 0.25, 0, 1.5, 8, 8, 8];
  geometry.setIndex([0, 1, 2]);
  geometry.setAttribute('position', new Float32BufferAttribute(base, 3));
  geometry.morphTargetsRelative = relative;
  geometry.morphAttributes.position = [
    new Float32BufferAttribute(relative ? pose.map((v, i) => v - base[i]!) : pose, 3),
  ];
  geometry.setAttribute('skinIndex', new Uint16BufferAttribute([0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], 4));
  geometry.setAttribute('skinWeight', new Float32BufferAttribute([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], 4));
  const head = new SkinnedMesh(geometry);
  const bones = [new Bone(), new Bone()];
  head.position.set(0.1, 1.6, 0.05);
  head.add(...bones);
  head.bind(new Skeleton(bones));
  return head;
}

describe('batched live micro-strands', () => {
  it('attenuates the lash reflection from the material environment and keeps both fill lights diffuse', () => {
    const ribbons = new MicroStrandRibbons({ source: skinnedHead(), data: createTestMicroStrandData(2) });
    const environment = Object.assign(new CubeTexture(), { isPMREMTexture: true, mipmaps: [{ width: 16 }] });
    ribbons.mesh.material.envMap = environment;
    const { fragment } = shader(ribbons.mesh);
    expect(fragment.match(/\birradiance = \( irradiance \+/g)).toHaveLength(3);
    expect(fragment.match(/\bradiance = \( radiance \+/g)).toHaveLength(1);
    expect(fragment).toMatch(/indirectSpecular = .*\bradiance \* .*diffuseEnvironment/);
    expect(fragment).toMatch(/(\w+) = 0\.08;[\s\S]*indirectSpecular = \( indirectSpecular \* vec3<f32>\( \1 \)/);
    ribbons.dispose();
    environment.dispose();
  });

  it.each([true, false])('reconstructs a rotated attachment frame with relative morphs = %s', relative => {
    const source = skinnedHead(relative), data = parseMicroStrandBuffers(attachments, points);
    const base = source.geometry.getAttribute('position');
    const reads = vi.spyOn(base, 'getX');
    const ribbons = new MicroStrandRibbons({ source, data });
    const buffer = ribbons.controlBuffer, storage = buffer.array;
    expect(reads.mock.calls).toEqual([[0], [1], [2]]); // Two strands, three shared vertices, one unused.
    expect(buffer).toBeInstanceOf(StorageBufferAttribute);
    expect(buffer.itemSize).toBe(4);
    expect(buffer.count).toBe(10);
    const point = (i: number) => new Vector3().fromArray(storage, 8 * i);
    const axis = (i: number) => new Vector3().fromArray(storage, 8 * i + 4);
    expect(point(0).distanceTo(new Vector3(0.2, 0.4, 8 / 65536))).toBeLessThan(1e-7);
    expect(storage[3]).toBeCloseTo(42e-6, 10);
    expect(storage[8 * 3 + 7]).toBe(4);
    const version = buffer.version;
    expect(ribbons.updateFromSourceMesh()).toBe(false);
    expect(buffer.version).toBe(version);
    expect(reads).toHaveBeenCalledTimes(3);
    source.morphTargetInfluences![0] = 1;
    expect(ribbons.updateFromSourceMesh()).toBe(true);
    expect(reads).toHaveBeenCalledTimes(6);
    expect(buffer.version).toBe(version + 1);
    expect(buffer.array).toBe(storage);
    // The posed local X,Y,Z axes now follow world Y,Z,X, respectively.
    expect(point(0).distanceTo(new Vector3(0.25 + 8 / 65536, 0.2, 0.9))).toBeLessThan(1e-7);
    expect(point(1).distanceTo(new Vector3(0.25 + 24 / 65536, 0.2 - 16 / 65536, 0.9 + 64 / 65536))).toBeLessThan(1e-7);
    expect(point(3).distanceTo(new Vector3(0.25 - 8 / 65536, 0.4, 0.7))).toBeLessThan(1e-7);
    expect(axis(1).distanceTo(point(2).sub(point(0)).normalize())).toBeLessThan(1e-6);
    expect(axis(3).distanceTo(point(4).sub(point(3)).normalize())).toBeLessThan(1e-6);
    expect(ribbons.updateFromSourceMesh()).toBe(false);
    expect(ribbons.updateFromSourceMesh(true)).toBe(true);
    expect(shader(ribbons.mesh).vertex).toContain('strandRange');
    ribbons.dispose();
  });

  it('shares the skeleton in Head space and skins the stored center and tangent exactly once', () => {
    const source = skinnedHead();
    const ribbons = new MicroStrandRibbons({ source, data: parseMicroStrandBuffers(attachments, points) });
    const mesh = ribbons.mesh;
    assert.instanceOf(mesh, SkinnedMesh);
    expect(mesh.parent).toBe(source);
    expect(mesh.skeleton).toBe(source.skeleton);
    expect(mesh.bindMatrix).toEqual(source.bindMatrix);
    expect(mesh.geometry.getAttribute('skinIndex').count).toBe(2);
    expect(mesh.geometry.getAttribute('skinWeight').normalized).toBe(true);
    expect(mesh.geometry.getAttribute('skinIndex').getX(0)).toBe(1);
    expect(mesh.geometry.getAttribute('skinWeight').getX(0)).toBeCloseTo(0.6);
    expect(mesh.geometry.getAttribute('skinWeight').getY(0)).toBeCloseTo(0.4);
    source.skeleton.bones[1]!.position.x += 0.1;
    source.updateMatrixWorld(true);
    expect(mesh.matrixWorld).toEqual(source.matrixWorld);
    expect(mesh.applyBoneTransform(0, new Vector3(0.2, 0.4, 0)).x).toBeCloseTo(0.26);
    expect(ribbons.updateFromSourceMesh()).toBe(false);
    expect(ribbons.controlBuffer.array[0]).toBeCloseTo(0.2);
    const { vertex } = shader(mesh);
    expect(vertex).toMatch(/positionLocal = strandPoint\.xyz[\s\S]+skinWeight\.x[\s\S]+let strandCenter/);
    expect(vertex).toMatch(/normalLocal = strandTangent\.xyz[\s\S]+skinWeight\.x/);
    ribbons.dispose();
  });

  it('switches 4096 and 16384 triangles on one strip without extra Head morphs or shader allocations', () => {
    const source = skinnedHead(), data = createTestMicroStrandData();
    const original = source.geometry.morphAttributes.position;
    const ribbons = new MicroStrandRibbons({ source, data, tier: 'standard' });
    const { mesh, controlBuffer } = ribbons;
    const { geometry, material } = mesh;
    const triangles = () => geometry.instanceCount * geometry.drawRange.count / 3;
    expect(source.children.filter(c => c instanceof Mesh)).toEqual([mesh]);
    expect(geometry.groups).toHaveLength(0);
    expect(geometry.index?.count).toBe(48);
    expect(material.forceSinglePass).toBe(true);
    expect(material.depthWrite).toBe(false);
    expect(mesh.castShadow || mesh.receiveShadow).toBe(false);
    expect(ribbons.activeStrands).toBe(256);
    expect(triangles()).toBe(4096);
    expect(controlBuffer.updateRanges).toEqual([{ start: 0, count: 256 * 9 * 8 }]);
    const { vertex, fragment } = shader(mesh);
    expect(vertex.match(/var<storage, read>/g)).toHaveLength(1);
    expect(vertex).toMatch(/let strandPoint = (\w+)\.value\[ (\w+) \];\s*let strandTangent = \1\.value\[ \( \2 \+ 1u \) \];/);
    for (const varying of ['vMicroFiber', 'vMicroAxis', 'vMicroSide']) {
      expect(vertex).toContain('varyings.' + varying + ' =');
      expect(fragment).toContain(varying);
    }
    expect(vertex).toContain('@builtin( instance_index )');
    expect(vertex).toContain('let strandWidthPx = max(');
    expect(vertex).toContain('= 1.48;');
    expect(vertex).toContain('= 1.25;');
    expect(fragment).toContain('fwidth( vMicroFiber.x )');
    for (const axis of ['microAxis', 'microR', 'microTRT']) {
      expect(fragment.split('let ' + axis + ' =')).toHaveLength(2);
    }
    expect(fragment).toContain('vMicroFiber.w');
    expect(fragment).toContain('directSpecular +');
    expect(fragment).toContain('directDiffuse +');
    expect(fragment.match(/\birradiance = \( irradiance \+/g)).toHaveLength(2);
    expect(fragment).not.toMatch(/\bradiance = \( radiance \+/);
    expect(fragment).not.toContain('discard');
    const version = material.version;
    ribbons.setTier('ultra');
    expect(ribbons.activeStrands).toBe(1024);
    expect(triangles()).toBe(16384);
    expect(controlBuffer.array[1024 * 9 * 8 - 5]).toBeGreaterThan(0);
    expect(ribbons.updateFromSourceMesh()).toBe(false);
    ribbons.setTier('standard');
    expect(triangles()).toBe(4096);
    expect(ribbons.controlBuffer).toBe(controlBuffer);
    expect(ribbons.mesh.material).toBe(material);
    expect(material.version).toBe(version);
    expect(ribbons.mesh.geometry).toBe(geometry);
    expect(source.geometry.morphAttributes.position).toBe(original);
    expect(original).toHaveLength(1);
    expect(original![0]!.count).toBe(4);
    expect(geometry.morphAttributes.position).toBeUndefined();
    ribbons.dispose();
  });

  it('evaluates only the vertices referenced by the active prefix, even after a tier change', () => {
    const source = skinnedHead(), data = createTestMicroStrandData(300);
    data.corners[256 * 3 + 2] = 3;
    const reads = vi.spyOn(source.geometry.getAttribute('position'), 'getX');
    const ribbons = new MicroStrandRibbons({ source, data, tier: 'standard', maxStrands: 280 });
    expect(reads.mock.calls).toEqual([[0], [1], [2]]);
    reads.mockClear();
    ribbons.setTier('ultra');
    expect(reads.mock.calls).toEqual([[0], [1], [2], [3]]);
    expect(ribbons.activeStrands).toBe(280);
    reads.mockClear();
    ribbons.setTier('standard');
    source.morphTargetInfluences![0] = 0.8;
    ribbons.updateFromSourceMesh();
    expect(reads.mock.calls).toEqual([[0], [1], [2]]);
    expect(ribbons.controlBuffer.updateRanges).toEqual([{ start: 0, count: 256 * 9 * 8 }]);
    ribbons.dispose();
  });

  it('keeps a collapsed triangle and coincident points finite on an unskinned preview', () => {
    const source = new Mesh(new BufferGeometry());
    source.geometry.setAttribute('position', new Float32BufferAttribute(9, 3));
    const data = createTestMicroStrandData(2);
    data.points.fill(0, 0, 9 * 4);
    const ribbons = new MicroStrandRibbons({ source, data });
    expect(ribbons.mesh).not.toBeInstanceOf(SkinnedMesh);
    expect(ribbons.controlBuffer.array.every(Number.isFinite)).toBe(true);
    expect(new Vector3().fromArray(ribbons.controlBuffer.array, 4).length()).toBeCloseTo(1);
    expect(ribbons.updateFromSourceMesh()).toBe(false);
    expect(shader(ribbons.mesh, 'velocity', true).vertex).not.toContain('skinWeight');
    ribbons.dispose();
  });

  it('reprojects a rotating tip to its last rendered position only for a velocity target', () => {
    const source = skinnedHead();
    const ribbons = new MicroStrandRibbons({ source, data: parseMicroStrandBuffers(attachments, points) });
    const { mesh, controlBuffer } = ribbons;
    expect(shader(mesh).vertex).not.toContain('strandRotation');
    const graph = shader(mesh, 'velocity', true);
    expect(graph.vertex).toMatch(/positionPrevious = .*strandShift/);
    expect(graph.vertex).toContain('positionPrevious + strandOffset');
    const point = (i: number) => new Vector3().fromArray(controlBuffer.array, i * 8);
    const tip = point(2);
    graph.beforeDraw(1);
    // The 0.3 pose was never rendered and must not replace the last frame.
    for (const value of [0.3, 1]) {
      source.morphTargetInfluences![0] = value;
      ribbons.updateFromSourceMesh();
    }
    graph.beforeDraw(2);
    const shift = mesh.geometry.getAttribute('strandShift');
    const rotation = mesh.geometry.getAttribute('strandRotation');
    const previousRoot = point(0).addScaledVector(new Vector3().fromBufferAttribute(shift, 0), shift.getW(0));
    const q = new Quaternion(rotation.getX(0), rotation.getY(0), rotation.getZ(0), rotation.getW(0));
    const previousTip = point(2).sub(point(0)).applyQuaternion(q).add(previousRoot);
    expect(previousTip.distanceTo(tip)).toBeLessThan(0.00002);
    const held = Array.from(rotation.array);
    source.morphTargetInfluences![0] = 0.65;
    ribbons.updateFromSourceMesh();
    // The driver may advance twice between draws. A second draw in frame 2
    // keeps its original motion even after the next pose has been staged.
    graph.beforeDraw(2);
    expect(Array.from(rotation.array)).toEqual(held);
    graph.beforeDraw(3);
    expect(Array.from(rotation.array)).not.toEqual(held);
    const next = Array.from(rotation.array);
    graph.beforeDraw(4);
    expect(Array.from(rotation.array)).toEqual(next);
    ribbons.dispose();
  });

  it('respects explicit capacity, rejects invalid vertex indices and releases only owned resources once', () => {
    const source = skinnedHead(), data = createTestMicroStrandData(12);
    expect(data).toEqual(createTestMicroStrandData(12));
    const ribbons = new MicroStrandRibbons({ source, data, maxStrands: 7 });
    ribbons.setTier('ultra');
    expect(ribbons.activeStrands).toBe(7);
    expect(ribbons.controlBuffer.count).toBe(7 * 9 * 2);
    const own = [ribbons.mesh.material, ribbons.mesh.geometry, ribbons.controlBuffer].map(v => vi.spyOn(v, 'dispose'));
    const borrowed = [source.geometry, source.skeleton].map(v => vi.spyOn(v, 'dispose'));
    ribbons.dispose();
    ribbons.dispose();
    expect(ribbons.mesh.parent).toBeNull();
    expect(ribbons.updateFromSourceMesh(true)).toBe(false);
    for (const dispose of own) expect(dispose).toHaveBeenCalledOnce();
    for (const dispose of borrowed) expect(dispose).not.toHaveBeenCalled();
    data.corners[0] = 4;
    expect(() => new MicroStrandRibbons({ source, data })).toThrow(/Head.*vertex/);
  });
});
