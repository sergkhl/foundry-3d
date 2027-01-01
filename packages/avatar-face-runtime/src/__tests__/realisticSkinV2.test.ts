import { describe, expect, it, vi } from 'vitest';
import {
  ClampToEdgeWrapping, Color, CompressedTexture, CubeTexture, DataTexture, DepthTexture,
  DirectionalLight, FloatType, HalfFloatType, HemisphereLight, LinearFilter, LinearSRGBColorSpace,
  Matrix4, Mesh, PerspectiveCamera, PlaneGeometry, PointLight, RGB_ETC2_Format, RGBAFormat,
  Scene, SRGBColorSpace, Texture, UnsignedByteType, Vector2, Vector3, Vector4, WebGPURenderer,
  WGSLNodeBuilder, type Node,
} from 'three/webgpu';
import { lights, pmremTexture } from 'three/tsl';
import {
  createPreIntegratedSkinLutTexture, createRealisticSkinMaterial, RealisticSkinMaterial,
  type RimDepthTransmissionConfig,
} from '../realisticSkinMaterialTsl.ts';

function tile(size = 128) {
  const map = new DataTexture(null, size, size);
  map.minFilter = map.magFilter = LinearFilter;
  return map;
}

// Build the actual graphs. Stub only the GPU device limits and bind-group cache.
function shader(skin: RealisticSkinMaterial, tangents = true, environment = false, reversedDepthBuffer = false) {
  const renderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement, reversedDepthBuffer });
  Object.assign(renderer, { hasFeature: () => false, _bindings: { getSharedBindGroup: (g: unknown) => g } });
  Object.assign(renderer.backend, { renderer });
  const geometry = new PlaneGeometry();
  if (tangents) geometry.computeTangents();
  const builder = new WGSLNodeBuilder(new Mesh(geometry, skin), renderer) as WGSLNodeBuilder & {
    getUniformBufferLimit(): number; build(): void; scene: Scene;
    lightsNode: ReturnType<typeof lights>; environmentNode: Node;
    fragmentShader: string; vertexShader: string;
    uniforms: { fragment: { name: string; node: Node & { value?: unknown } }[] };
  };
  builder.getUniformBufferLimit = () => 65536;
  builder.camera = new PerspectiveCamera();
  builder.scene = new Scene();
  builder.lightsNode = lights([new DirectionalLight(), new PointLight(), new HemisphereLight()]);
  if (environment) {
    // A prefiltered cube avoids invoking a PMREM render in this device-free test.
    const cube = Object.assign(new CubeTexture(), { isPMREMTexture: true, mipmaps: [{ width: 16 }] });
    builder.environmentNode = pmremTexture(cube);
  }
  builder.build();
  const fragment = builder.fragmentShader;
  expect(fragment + builder.vertexShader).not.toMatch(/NaN|Infinity|undefined|discard/);
  return {
    fragment, vertex: builder.vertexShader,
    binding: (name: string) => builder.uniforms.fragment.find(u => u.name === name)?.node,
    textureName: (map: Texture) => builder.uniforms.fragment.find(u => u.node.value === map)?.name,
  };
}

describe('Pre-integrated RGB skin diffusion', () => {
  it('generates deterministic 16 KiB linear RGBA8 without mip storage', () => {
    const lut = createPreIntegratedSkinLutTexture();
    expect(lut).toBeInstanceOf(DataTexture);
    expect(lut.image).toMatchObject({ width: 64, height: 64 });
    expect(lut.image.data).toBeInstanceOf(Uint8Array);
    expect(lut.image.data?.byteLength).toBe(16384);
    expect(lut.image.data).toEqual(createPreIntegratedSkinLutTexture().image.data);
    expect(lut.format).toBe(RGBAFormat);
    expect(lut.type).toBe(UnsignedByteType);
    expect(lut.colorSpace).toBe(LinearSRGBColorSpace);
    expect([lut.minFilter, lut.magFilter]).toEqual([LinearFilter, LinearFilter]);
    expect([lut.wrapS, lut.wrapT]).toEqual([ClampToEdgeWrapping, ClampToEdgeWrapping]);
    expect(lut.generateMipmaps).toBe(false);
    expect(lut.version).toBeGreaterThan(0);
  });

  it('is monotone in signed N.L, Lambertian on flat skin and warmest near curved terminators', () => {
    const data = createPreIntegratedSkinLutTexture().image.data as Uint8Array;
    const rgb = (x: number, y: number) => Array.from(data.slice(4 * (64 * y + x), 4 * (64 * y + x) + 3));
    let monotone = true, opaque = true;
    for (let i = 0; i < data.length; i += 4) {
      opaque &&= data[i + 3] === 255;
      if (i % 256 === 0) continue;
      for (let c = 0; c < 3; c++) monotone &&= data[i + c]! >= data[i + c - 4]!;
    }
    expect(monotone).toBe(true);
    expect(opaque).toBe(true);
    expect(rgb(0, 0)).toEqual([0, 0, 0]);
    expect(rgb(63, 0)).toEqual([255, 255, 255]);
    expect(rgb(31, 0)).toEqual([0, 0, 0]);
    const [r, g, b] = rgb(31, 63);
    expect(r).toBeGreaterThan(rgb(31, 32)[0]!);
    expect(r).toBeGreaterThan(g! * 2);
    expect(g).toBeGreaterThan(b!);
    expect(b).toBeGreaterThan(0);
    expect(rgb(63, 63)[0]).toBeLessThan(255); // energy moves away from the peak
  });

  it('shares the default LUT, samples the override per direct light and leaves ownership intact', () => {
    const a = createRealisticSkinMaterial(), b = new RealisticSkinMaterial();
    expect(a.skinLutMap).toBe(b.skinLutMap);
    const custom = tile(64);
    const skin = new RealisticSkinMaterial({ skinLutMap: custom });
    const code = shader(skin);
    expect(code.textureName(custom)).toBeDefined();
    expect(code.fragment.split('textureSampleLevel( ' + code.textureName(custom) + ',')).toHaveLength(3);
    expect(code.fragment).toContain('length( fwidth( normalViewGeometry ) )');
    expect(code.fragment).toContain('max( length( fwidth( v_positionView ) )');
    const dispose = vi.spyOn(custom, 'dispose');
    skin.dispose();
    expect(dispose).not.toHaveBeenCalled();
  });

  it('clones live controls without copying into the default LUT or aliasing the original graph', () => {
    const shared = new RealisticSkinMaterial().skinLutMap;
    const originalImage = shared.image;
    const source = new RealisticSkinMaterial({ ...rimConfig(), skinLutMap: tile(64), microPoreMap: tile(),
      wrinkleMap: tile(), diffuseNormalBlend: 0.61, sssTint: '#da5680', jawOpen: 0.45,
      lipWetStrength: 0.14, lipWetRoughness: 0.36 });
    source.setWrinkleWeights(1, 0, 0.23, 0.71);
    const copy = source.clone();
    expect(shared.image).toBe(originalImage);
    for (const key of ['microPoreMap', 'wrinkleMap', 'skinLutMap', 'rimDepthMap'] as const) {
      expect(copy[key]).toBe(source[key]);
    }
    expect(copy.uDiffuseNormalBlend.value).toBe(0.61);
    expect(copy.uLipWetStrength.value).toBe(0.14);
    expect(copy.uLipWetRoughness.value).toBe(0.36);
    expect(copy.uWrinkleWeights.value).toEqual(source.uWrinkleWeights.value);
    copy.setWrinkleWeights(0, 0, 0, 0);
    copy.setJawOpen(0.1);
    copy.uRimSigmaRgb.value.x = 37;
    copy.uSssTint.value.set(0);
    expect(source.uJawOpen.value).toBe(0.45);
    expect(source.uWrinkleWeights.value.x).toBe(1);
    expect(source.uRimSigmaRgb.value.x).toBe(18);
    expect(source.uSssTint.value).toEqual(new Color('#da5680'));
    const { binding } = shader(copy);
    for (const key of ['uJawOpen', 'uWrinkleWeights', 'uMicroPoreStrength', 'uRimLightViewProj',
      'uLipWetStrength', 'uLipWetRoughness'] as const) {
      expect(binding(key)).toBe(copy[key]);
      expect(binding(key)).not.toBe(source[key]);
    }
  });
});

describe('Skin normals, pores and expressions', () => {
  it('splits direct and PMREM irradiance from the sharp GGX and reflected PMREM normal', () => {
    const skin = new RealisticSkinMaterial({ normalMap: new Texture() });
    expect(skin.uDiffuseNormalBlend.value).toBe(0.35);
    const { fragment: f, binding } = shader(skin, true, true);
    expect(binding('uDiffuseNormalBlend')).toBe(skin.uDiffuseNormalBlend);
    expect(f).toContain('skinDiffuseNormal = normalize( mix( normalViewGeometry, normalView, clamp( object.uDiffuseNormalBlend');
    expect(f.match(/dot\( skinDiffuseNormal, /g)).toHaveLength(2);
    expect(f.match(/\birradiance = \( irradiance \+/g)).toHaveLength(2);
    expect(f).toMatch(/irradiance = \( irradiance \+ mix\( .*skinDiffuseNormal/);
    // Follow the smoothed normal through the rotated cube lookup into the shared accumulator.
    const direction = f.match(/let (\w+) = .*vec4<f32>\( skinDiffuseNormal, 0\.0 \).*1\.0 \) \);/)?.[1];
    expect(direction).toBeDefined();
    const lookup = f.split('\n').find(line => line.includes('textureSampleLevel(') && line.includes(direction + '.yz'));
    const texel = lookup?.trim().split(' ')[0];
    expect(f).toContain('irradiance = ( irradiance + ( ( ' + texel + '.xyz * vec3<f32>( 3.14159');
    expect(f).toMatch(/let (\w+) = irradiance;[\s\S]*irradiance = \( irradiance \+[\s\S]*diffuseEnvironment = \( \( irradiance - \1 \)/);
    expect(f.match(/\bradiance = \( radiance \+/g)).toHaveLength(1);
    expect(f).toContain('reflect( ( - positionViewDirection ), normalView )');
    expect(f).toContain('dot( normalView, positionViewDirection )');
    expect(f).not.toMatch(/uMicroPore|uWrinkle|uRim|texture_depth_2d/);
  });

  it('uses one correlated RGBA pore sample for RNM, AO and roughness with unwrapped derivatives', () => {
    const microPoreMap = tile(256), microPoreMaskMap = new Texture();
    const skin = new RealisticSkinMaterial({ microPoreMap, microPoreMaskMap, normalMap: new Texture() });
    expect(new RealisticSkinMaterial().uMicroPoreStrength.value).toBe(0);
    expect(skin.uMicroPoreStrength.value).toBe(0.45);
    expect(skin.uMicroPoreTiling.value).toBe(18);
    const { fragment: f, textureName } = shader(skin);
    expect(textureName(microPoreMaskMap)).toBeDefined();
    expect(f.match(/textureSampleGrad\(/g)).toHaveLength(1);
    const texel = f.match(/(\w+) = textureSampleGrad\( .*dpdx\( .*dpdy\(/)?.[1];
    expect(texel).toBeDefined();
    expect(f).toContain('textureDimensions( ' + textureName(microPoreMap));
    expect(f).toMatch(/fwidth\( .*textureDimensions/);
    expect(f).toContain(texel + '.xy *');
    expect(f.split('\n').find(line => line.includes('AmbientOcclusion ='))).toContain(texel + '.z');
    expect(f.split('\n').find(line => line.includes('Roughness ='))).toContain(texel + '.w');
    expect(f).toContain('vec3<f32>( -1.0, -1.0, 1.0 )');
    expect(f).toContain('NORMAL_TBNViewMatrix');
    const fallback = new RealisticSkinMaterial({ microPoreMap: tile(), microPoreTiling: 24, microPoreStrength: 0 });
    expect(fallback.uMicroPoreTiling.value).toBe(24);
    expect(fallback.uMicroPoreStrength.value).toBe(0);
    expect(shader(fallback, false).fragment).toContain('dpdx( v_positionView )');
  });

  it('gates pore RNM via uMicroPoreEnabled uniform in Standard with zero live shader recompiles or needsUpdate flips', () => {
    const microPoreMap = tile(), wrinkleMap = tile();
    const skin = new RealisticSkinMaterial({ normalMap: new Texture(), microPoreMap, wrinkleMap });
    const color = skin.colorNode, normal = skin.normalNode, ao = skin.aoNode, rough = skin.roughnessNode;
    const versionBefore = skin.version;
    const strengthBefore = skin.uMicroPoreStrength.value;

    const compiled = shader(skin);
    expect(compiled.binding('uMicroPoreEnabled')).toBe(skin.uMicroPoreEnabled);
    expect(compiled.fragment).toContain('object.uMicroPoreEnabled');
    expect(compiled.textureName(microPoreMap)).toBeDefined();
    expect(compiled.textureName(wrinkleMap)).toBeDefined();
    expect(compiled.fragment.match(/textureSampleGrad\(/g)).toHaveLength(1);
    expect(compiled.fragment.match(/0\.014 \)/g)).toHaveLength(1);
    expect(compiled.fragment).not.toMatch(/sqrt\( .*Roughness \* Roughness/);

    skin.setMicroPoreEnabled(false);
    expect(skin.microPoreEnabled).toBe(false);
    expect(skin.uMicroPoreEnabled.value).toBe(0);
    expect(skin.uMicroPoreStrength.value).toBe(strengthBefore);
    expect(skin.version).toBe(versionBefore);
    expect(skin.colorNode).toBe(color);
    expect(skin.normalNode).toBe(normal);
    expect(skin.aoNode).toBe(ao);
    expect(skin.roughnessNode).toBe(rough);

    const clonedDisabled = skin.clone();
    expect(clonedDisabled.microPoreEnabled).toBe(false);
    expect(clonedDisabled.uMicroPoreEnabled.value).toBe(0);
    clonedDisabled.dispose();

    skin.setMicroPoreEnabled(true);
    expect(skin.microPoreEnabled).toBe(true);
    expect(skin.uMicroPoreEnabled.value).toBe(1);
    expect(skin.uMicroPoreStrength.value).toBe(strengthBefore);
    expect(skin.version).toBe(versionBefore);
    expect(skin.normalNode).toBe(normal);
    expect(skin.colorNode).toBe(color);
  });

  it('rejects nonlinear, premultiplied, HDR, RGB and incorrectly sized detail maps', () => {
    const srgb = tile();
    srgb.colorSpace = SRGBColorSpace;
    const premultiplied = tile();
    premultiplied.premultiplyAlpha = true;
    const hdr = tile();
    hdr.type = HalfFloatType;
    const rgb = new CompressedTexture([], 128, 128, RGB_ETC2_Format);
    for (const role of ['microPoreMap', 'wrinkleMap'] as const) {
      expect(() => new RealisticSkinMaterial({ [role]: srgb })).toThrow(/linear/);
      expect(() => new RealisticSkinMaterial({ [role]: premultiplied })).toThrow(/unpremultiplied/);
      expect(() => new RealisticSkinMaterial({ [role]: hdr })).toThrow(/LDR/);
      expect(() => new RealisticSkinMaterial({ [role]: rgb })).toThrow(/four independent/);
    }
    expect(() => new RealisticSkinMaterial({ microPoreMap: tile(64) })).toThrow(/128x128.*256x256/);
    expect(() => new RealisticSkinMaterial({ wrinkleMap: tile(256) })).toThrow(/128x128/);
    expect(() => new RealisticSkinMaterial({ microPoreMaskMap: srgb })).toThrow(/linear/);
    expect(() => new RealisticSkinMaterial({ skinLutMap: srgb })).toThrow(/linear/);
  });

  it('drives wrinkle gradients and crevice roughness from four independent live channels', () => {
    const wrinkleMap = tile();
    const skin = new RealisticSkinMaterial({ wrinkleMap });
    const other = new RealisticSkinMaterial();
    expect(skin.uWrinkleStrength.value).toBe(0.62);
    const weights = skin.uWrinkleWeights.value;
    expect(weights.toArray()).toEqual([0, 0, 0, 0]);
    const code = shader(skin);
    expect(code.binding('uWrinkleWeights')).toBe(skin.uWrinkleWeights);
    expect(code.binding('uWrinkleStrength')).toBe(skin.uWrinkleStrength);
    expect(code.binding('uWrinkleAsymmetry')).toBe(skin.uWrinkleAsymmetry);
    skin.uWrinkleAsymmetry.value.set(0.1, -0.2, 0.3, 0);
    const clone = skin.clone();
    expect(clone.uWrinkleAsymmetry.value).toEqual(skin.uWrinkleAsymmetry.value);
    expect(clone.uWrinkleAsymmetry.value).not.toBe(skin.uWrinkleAsymmetry.value);
    clone.dispose();
    expect(code.fragment.split('textureSample( ' + code.textureName(wrinkleMap) + ',')).toHaveLength(4);
    expect(code.fragment).toContain('vec2<f32>( 0.0078125, 0.0 )');
    expect(code.fragment).toContain('vec2<f32>( 0.0, 0.0078125 )');
    expect(code.fragment).toMatch(/AmbientOcclusion = .*\* 0\.36/);
    expect(code.fragment).toContain('smoothstep( 0.95, 1.0,');
    expect(code.fragment).toContain('smoothstep( 0.48, 0.86,');
    const version = skin.version;
    skin.setWrinkleWeights(0.1, 0.2, 0.3, 0.4);
    expect(weights.toArray()).toEqual([0.1, 0.2, 0.3, 0.4]);
    skin.setWrinkleWeights(-1, 1.4, NaN, 0.5);
    expect(weights.toArray()).toEqual([0, 1, 0, 0.5]);
    expect(other.uWrinkleWeights.value.toArray()).toEqual([0, 0, 0, 0]);
    expect(skin.version).toBe(version);
  });

  it('steers the narrow wet lobe and aperture-dependent oral AO and bounce without rebuilding', () => {
    const skin = new RealisticSkinMaterial({ ormSssMap: new Texture() });
    expect(skin.uLipWetStrength.value).toBe(0.42);
    expect(skin.uLipWetRoughness.value).toBe(0.14);
    expect(skin.uJawOpen.value).toBe(0);
    const { binding, fragment } = shader(skin);
    for (const name of ['uLipWetStrength', 'uLipWetRoughness', 'uJawOpen'] as const) expect(binding(name)).toBe(skin[name]);
    expect(fragment).toContain('mix( object.uSecondaryRoughness, object.uLipWetRoughness');
    expect(fragment).toContain('indirectDiffuse + directDiffuse');
    const version = skin.version;
    skin.setJawOpen(0.42);
    expect(binding('uJawOpen')?.value).toBe(0.42);
    skin.setJawOpen(2);
    expect(skin.uJawOpen.value).toBe(1);
    skin.setJawOpen(NaN);
    expect(skin.uJawOpen.value).toBe(0);
    expect(skin.version).toBe(version);
  });

  it('dries baked lip roughness and color together below the original gloss strength', () => {
    const skin = new RealisticSkinMaterial({
      map: new Texture(), ormSssMap: new Texture(), lipWetStrength: 0.14, lipWetRoughness: 0.36,
    });
    const { binding, fragment } = shader(skin);
    expect(binding('uLipWetStrength')?.value).toBe(0.14);
    expect(fragment).toContain('lipGlossScale = clamp( ( object.uLipWetStrength / 0.42 ), 0.0, 1.0 )');
    const lips = fragment.match(/(\w+) = \( smoothstep\( 0\.68, 0\.88, /)?.[1];
    expect(lips).toBeDefined();
    // Legacy low-oil vermilion chroma fallback has been pruned in favor of baked oil/roughness lip channels.
    expect(fragment).not.toContain('smoothstep( 0.815, 0.96,');
    // At one third gloss, the baked 0.26 becomes 0.42. Outside the mask it stays unchanged.
    const baked = fragment.match(/(\w+) = \( \w+\.y \* object\.\w+ \)/)?.[1];
    expect(baked).toBeDefined();
    const finish = `mix( max( ${baked}, 0.5 ), min( ${baked}, 0.28 ), lipGlossScale )`;
    expect(fragment).toContain(`mix( ${baked}, ${finish}, ${lips} )`);
    expect(fragment).toContain(`vec3<f32>( 1.07, 1.01, 1.1 ), ( ${lips} * lipGlossScale )`);
  });

  it('attenuates only lip oil and merges both GGX lobes at zero wetness without rebuilding', () => {
    const skin = new RealisticSkinMaterial({ ormSssMap: new Texture(), lipWetStrength: 0 });
    const { binding, fragment } = shader(skin);
    const [, dryDown, lips] = fragment.match(/(\w+) = \( (\w+) \* \( 1\.0 - lipGlossScale \) \)/) ?? [];
    expect(dryDown).toBeDefined();
    expect(fragment).toContain(`${lips} * clamp( object.uLipWetStrength`);
    expect(fragment).toContain(`clamp( object.uSecondarySpecStrength, 0.0, 1.0 ) ) * mix( 1.0, 0.2, ${dryDown} )`);
    expect(fragment).toContain(`), Roughness, ${dryDown} )`);
    const version = skin.version;
    for (const strength of [0, 0.14, 0.42, 0.70, 0]) {
      skin.uLipWetStrength.value = strength;
      expect(binding('uLipWetStrength')?.value).toBe(strength);
    }
    expect(skin.version).toBe(version);
  });
});

function rimConfig(): RimDepthTransmissionConfig {
  return {
    rimDepthMap: new DepthTexture(512, 512, FloatType), rimLightViewProj: new Matrix4().makeScale(2, 2, 0.5),
    rimLightPos: new Vector3(1, 2, -3), rimLightColor: new Vector3(2, 1.8, 1.7),
    rimDepthNearFar: new Vector2(0.2, 0.8), isOrthographic: true,
  };
}

describe('Rim-light transmission', () => {
  it('builds one Beer-Lambert depth load for all lights with the complete Ultra graph', () => {
    const config = rimConfig();
    config.rimDepthMap.userData.rimDepthBlockerScale = 2 ** 20;
    const skin = new RealisticSkinMaterial({
      ...config, map: new Texture(), normalMap: new Texture(), ormSssMap: new Texture(),
      microPoreMap: tile(), microPoreMaskMap: new Texture(), wrinkleMap: tile(),
    });
    expect(skin.uRimTransmissionStrength.value).toBe(0.85);
    expect(skin.uRimSigmaRgb.value.toArray()).toEqual([18, 52, 88]);
    expect(skin.uRimLightViewProj.value).toEqual(config.rimLightViewProj);
    expect(skin.uRimDepthNearFar.value).toEqual(config.rimDepthNearFar);
    expect(skin.uRimLightPos.value).toEqual(config.rimLightPos);
    expect(skin.uRimLightColor.value).toEqual(config.rimLightColor);
    const { fragment: f, vertex, textureName, binding } = shader(skin, true, true);
    for (const name of ['uRimLightViewProj', 'uRimLightPos', 'uRimLightColor', 'uRimDepthNearFar',
      'uRimIsOrthographic', 'uRimTransmissionStrength', 'uRimSigmaRgb'] as const) expect(binding(name)).toBe(skin[name]);
    expect(vertex).toContain('v_positionWorld');
    expect(f).toContain('object.uRimLightViewProj * vec4<f32>( v_positionWorld, 1.0 )');
    expect(f).toContain(textureName(config.rimDepthMap) + ' : texture_depth_2d');
    expect(f.match(/textureLoad\(/g)).toHaveLength(1);
    expect(f).toContain('vec2<f32>( 0.5, -0.5 )');
    expect(f).toContain('1048576.0');
    expect(f).toContain('<= 0.042');
    expect(f).toContain('smoothstep( 0.008, 0.026,');
    expect(f).toContain('smoothstep( 0.026, 0.042,');
    expect(f).toContain('exp( ( - ( max( object.uRimSigmaRgb');
    expect(f).toContain('object.uRimDepthNearFar.y - object.uRimDepthNearFar.x');
  });

  it('converts a reversed hardware depth once and reads the blocker tag from the original texel', () => {
    const config = rimConfig();
    config.rimDepthMap.userData.rimDepthBlockerScale = 2 ** 20;
    const { fragment: f } = shader(new RealisticSkinMaterial(config), false, false, true);
    const raw = f.match(/(\w+) = textureLoad\(/)?.[1];
    expect(raw).toBeDefined();
    expect(f).toContain('1.0 - ' + raw);
    expect(f).toContain('fract( ( ' + raw + ' * 1048576.0 ) )');
    expect(f.match(/textureLoad\(/g)).toHaveLength(1);
  });

  it('binds, refreshes and removes borrowed depth without rebuilding for pose or color changes', () => {
    const skin = new RealisticSkinMaterial();
    const config = rimConfig();
    const dispose = vi.spyOn(config.rimDepthMap, 'dispose');
    expect(skin.uRimTransmissionStrength.value).toBe(0);
    const key = skin.customProgramCacheKey();
    skin.setRimDepthTransmission(config);
    expect(skin.customProgramCacheKey()).not.toBe(key);
    const version = skin.version;
    const pos = skin.uRimLightPos.value;
    config.rimLightPos.x = 1.25;
    expect(pos.x).toBe(1);
    skin.setRimDepthTransmission({ ...config, isOrthographic: false, rimLightColor: new Color(1, 0.2, 0.3),
      rimTransmissionStrength: 0, rimSigmaRgb: new Vector3(17, 54, 90) });
    expect(pos.x).toBe(1.25);
    expect(skin.uRimLightColor.value.toArray()).toEqual([1, 0.2, 0.3]);
    expect(skin.uRimSigmaRgb.value.toArray()).toEqual([17, 54, 90]);
    expect(skin.uRimIsOrthographic.value).toBe(false);
    expect(skin.uRimTransmissionStrength.value).toBe(0);
    expect(skin.version).toBe(version);
    expect(shader(skin).fragment).not.toContain('1048576.0');
    skin.clearRimDepthTransmission();
    skin.clearRimDepthTransmission();
    expect(skin.version).toBe(version + 1);
    expect(skin.rimDepthMap).toBeNull();
    expect(skin.uRimTransmissionStrength.value).toBe(0);
    expect(shader(skin).fragment).not.toContain('texture_depth_2d');
    skin.dispose();
    expect(dispose).not.toHaveBeenCalled();
  });

  it('honors explicit zero controls and rejects an invalid camera range before binding', () => {
    const skin = new RealisticSkinMaterial({ diffuseNormalBlend: 0, wrinkleStrength: 0,
      lipWetStrength: 0, lipWetRoughness: 0, jawOpen: -0.3, wrinkleWeights: new Vector4(2, 0.5, 0, 1) });
    expect(skin.uWrinkleWeights.value.toArray()).toEqual([1, 0.5, 0, 1]);
    for (const name of ['uDiffuseNormalBlend', 'uWrinkleStrength', 'uLipWetStrength', 'uLipWetRoughness',
      'uJawOpen'] as const) expect(skin[name].value).toBe(0);
    expect(() => skin.setRimDepthTransmission({ ...rimConfig(), rimDepthNearFar: new Vector2(2, 1) })).toThrow(/rimDepthNearFar/);
    expect(skin.rimDepthMap).toBeNull();
  });
});
