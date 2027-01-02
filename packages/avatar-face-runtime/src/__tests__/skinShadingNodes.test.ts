import { existsSync, readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it, vi } from 'vitest';
import {
  Color, CompressedTexture, DataTexture, DirectionalLight, FloatType, HalfFloatType, LinearFilter,
  LinearSRGBColorSpace, Mesh, PerspectiveCamera, PlaneGeometry, RGB_BPTC_SIGNED_Format,
  RGB_BPTC_UNSIGNED_Format, RGB_ETC2_Format, RGBAFormat, RGBA_ASTC_4x4_Format, RGBA_BPTC_Format,
  SRGBColorSpace, Scene, Texture, UnsignedByteType, Vector2, Vector4, WGSLNodeBuilder, WebGPURenderer,
  type Light, type Material, type Node,
} from 'three/webgpu';
import { lights } from 'three/tsl';
import {
  ARKIT_COUNT, ARKIT_INDEX, AvatarMaterial, COSMETIC_DECAL_MAX_RESIDENT_VRAM_BYTES,
  COSMETIC_DECAL_MAX_SIZE, DEFAULT_FACIAL_MARK_UV_OFFSET,
  EXPLORER_WRINKLE_CHANNELS, FACIAL_MARK_INDEX, FACIAL_MARK_UV_BOXES, PORTRAIT_WRINKLE_CHANNELS,
  PRE_INTEGRATED_SKIN_LUT_SIZE, RealisticSkinMaterial, SKIN_UNDERTONE_VALUE,
  capCosmeticDecalKtx2Bytes, computeKtx2ResidentBlock8bppBytes,
  computeWrinkleWeightsFromArkitAndAge, createAvatarMaterial, createPreIntegratedSkinLutTexture,
  createRealisticSkinMaterial, enforceCosmeticDecalMaxSize, getSharedPreIntegratedSkinLutTexture,
  resolveFacialMarkIndex, resolveSkinUndertoneValue, resolveWrinkleChannelOrder,
} from '../index.ts';

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../../..');
const ASSETS_ROOT = process.env.FOUNDRY_ASSETS_DIR
  ? resolve(process.env.FOUNDRY_ASSETS_DIR)
  : resolve(REPO_ROOT, 'assets-library');
const REAL_COSMETIC_DECAL_PATH = resolve(ASSETS_ROOT, 'bases/shared/head_cosmetic_decal.ktx2');

function buildSyntheticZstdKtx2(size: number, levelCount: number): Uint8Array {
  const magic = [0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a];
  const dfdOffset = 80 + levelCount * 24;
  const dfdLength = 44;
  const kvdOffset = dfdOffset + dfdLength;
  const kvdLength = 16;
  const payloads = Array.from({ length: levelCount }, (_, lv) => {
    const dim = Math.max(1, size >> lv);
    const blocks = Math.ceil(dim / 4) * Math.ceil(dim / 4);
    const bytes = new Uint8Array(8 + lv);
    new DataView(bytes.buffer).setUint32(0, 0xfd2fb528, true);
    bytes[4] = lv & 0xff;
    return { lv, bytes, uncompressedByteLength: blocks * 16 };
  });
  let cursor = kvdOffset + kvdLength;
  const offsets = new Array<number>(levelCount);
  for (let lv = levelCount - 1; lv >= 0; lv--) {
    offsets[lv] = cursor;
    cursor += payloads[lv]!.bytes.byteLength;
  }
  const buf = new Uint8Array(cursor);
  buf.set(magic, 0);
  const view = new DataView(buf.buffer);
  view.setUint32(20, size, true);
  view.setUint32(24, size, true);
  view.setUint32(28, 0, true);
  view.setUint32(32, 0, true);
  view.setUint32(36, 1, true);
  view.setUint32(40, levelCount, true);
  view.setUint32(44, 2, true); // Zstd supercompression
  view.setUint32(48, dfdOffset, true);
  view.setUint32(52, dfdLength, true);
  view.setUint32(56, kvdOffset, true);
  view.setUint32(60, kvdLength, true);
  view.setBigUint64(64, 0n, true);
  view.setBigUint64(72, 0n, true);
  for (let lv = 0; lv < levelCount; lv++) {
    const entry = 80 + lv * 24;
    view.setBigUint64(entry, BigInt(offsets[lv]!), true);
    view.setBigUint64(entry + 8, BigInt(payloads[lv]!.bytes.byteLength), true);
    view.setBigUint64(entry + 16, BigInt(payloads[lv]!.uncompressedByteLength), true);
    buf.set(payloads[lv]!.bytes, offsets[lv]!);
  }
  view.setUint32(dfdOffset, dfdLength, true);
  return buf;
}

function linearRgbaTile(size = 128): DataTexture {
  const tex = new DataTexture(new Uint8Array(size * size * 4), size, size, RGBAFormat, UnsignedByteType);
  tex.colorSpace = LinearSRGBColorSpace;
  tex.minFilter = tex.magFilter = LinearFilter;
  tex.premultiplyAlpha = false;
  tex.needsUpdate = true;
  return tex;
}

function compileWgsl(material: Material, sceneLights: Light[] = [new DirectionalLight()]) {
  const geo = new PlaneGeometry();
  geo.computeTangents();
  const renderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement });
  Object.assign(renderer, { hasFeature: () => false, _bindings: { getSharedBindGroup: (g: unknown) => g } });
  Object.assign(renderer.backend, { renderer });
  const builder = new WGSLNodeBuilder(new Mesh(geo, material), renderer) as WGSLNodeBuilder & {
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
    textureName: (map: Texture) => builder.uniforms.fragment.find(u => u.node.value === map)?.name,
  };
}

describe('skinShadingNodes shared Penner LUT singleton and format validation', () => {
  it('shares one exact 64x64 Penner SSS LUT singleton between AvatarMaterial and RealisticSkinMaterial with zero clones', () => {
    const shared = getSharedPreIntegratedSkinLutTexture();
    expect(getSharedPreIntegratedSkinLutTexture()).toBe(shared);
    expect(shared.image).toMatchObject({ width: PRE_INTEGRATED_SKIN_LUT_SIZE, height: PRE_INTEGRATED_SKIN_LUT_SIZE });
    expect(shared.image.data).toEqual(createPreIntegratedSkinLutTexture().image.data);

    const lutCloneSpy = vi.spyOn(shared, 'clone');
    const lutDisposeSpy = vi.spyOn(shared, 'dispose');

    const realistic = createRealisticSkinMaterial();
    const explorerHead = createAvatarMaterial({
      tintMode: 'head-skin-iris',
      skinSssStrength: 0.42,
      liveRegions: false,
    });
    const explorerWithMaps = createAvatarMaterial({
      tintMode: 'head-skin-iris',
      wrinkleMap: linearRgbaTile(128),
      liveRegions: false,
    });
    const plainGarment = createAvatarMaterial({ liveRegions: false });

    expect(realistic.skinLutMap).toBe(shared);
    expect(explorerHead.skinLutMap).toBe(shared);
    expect(explorerWithMaps.skinLutMap).toBe(shared);
    expect(plainGarment.skinLutMap).toBeNull();

    realistic.dispose();
    explorerHead.dispose();
    explorerWithMaps.dispose();
    plainGarment.dispose();

    expect(lutCloneSpy).not.toHaveBeenCalled();
    expect(lutDisposeSpy).not.toHaveBeenCalled();
    lutCloneSpy.mockRestore();
    lutDisposeSpy.mockRestore();
  });

  it('rejects UASTC_HDR, float HDR, sRGB, premultiplied, and 3-channel maps on microPoreMap, wrinkleMap, and cosmeticDecalMap', () => {
    const srgb = linearRgbaTile(128);
    srgb.colorSpace = SRGBColorSpace;
    const premul = linearRgbaTile(128);
    premul.premultiplyAlpha = true;
    const halfFloat = linearRgbaTile(128);
    halfFloat.type = HalfFloatType;
    const floatTex = linearRgbaTile(128);
    floatTex.type = FloatType;
    const uastcHdrUnsigned = new CompressedTexture([], 128, 128, RGB_BPTC_UNSIGNED_Format);
    const uastcHdrSigned = new CompressedTexture([], 128, 128, RGB_BPTC_SIGNED_Format);
    const rgbOnly = new CompressedTexture([], 128, 128, RGB_ETC2_Format);

    for (const role of ['microPoreMap', 'wrinkleMap', 'cosmeticDecalMap'] as const) {
      expect(() => createAvatarMaterial({ [role]: srgb })).toThrow(/linear/);
      expect(() => createAvatarMaterial({ [role]: premul })).toThrow(/unpremultiplied/);
      expect(() => createAvatarMaterial({ [role]: halfFloat })).toThrow(/LDR/);
      expect(() => createAvatarMaterial({ [role]: floatTex })).toThrow(/LDR/);
      expect(() => createAvatarMaterial({ [role]: uastcHdrUnsigned })).toThrow(/LDR/);
      expect(() => createAvatarMaterial({ [role]: uastcHdrSigned })).toThrow(/LDR/);
      expect(() => createAvatarMaterial({ [role]: rgbOnly })).toThrow(/four independent/);
    }

    // Valid linear LDR unpremultiplied RGBA UASTC transcodes pass cleanly.
    const validBptc = new CompressedTexture([], 512, 512, RGBA_BPTC_Format);
    const validAstc = new CompressedTexture([], 128, 128, RGBA_ASTC_4x4_Format);
    const mat = createAvatarMaterial({
      tintMode: 'head-skin-iris',
      microPoreMap: validAstc,
      wrinkleMap: validAstc,
      cosmeticDecalMap: validBptc,
      liveRegions: false,
    });
    expect(mat.microPoreMap).toBe(validAstc);
    expect(mat.wrinkleMap).toBe(validAstc);
    expect(mat.cosmeticDecalMap).toBe(validBptc);
    mat.dispose();
  });
});

describe('locked FACIAL_MARK_UV_BOXES contract and undertone/wrinkle helpers', () => {
  it('enforces exact locked coordinates and strict pairwise disjointness across the full UV square', () => {
    expect(FACIAL_MARK_UV_BOXES.brow_scar).toEqual({
      index: 1, uMin: 0.55, uMax: 0.72, vMin: 0.22, vMax: 0.36,
    });
    expect(FACIAL_MARK_UV_BOXES.cheek_scar).toEqual({
      index: 2, uMin: 0.24, uMax: 0.42, vMin: 0.43, vMax: 0.56,
    });
    expect(FACIAL_MARK_UV_BOXES.nose_bridge_band).toEqual({
      index: 3, uMin: 0.42, uMax: 0.58, vMin: 0.36, vMax: 0.44,
    });

    const boxes = Object.values(FACIAL_MARK_UV_BOXES);
    for (const box of boxes) {
      expect(box.uMin).toBeGreaterThanOrEqual(0);
      expect(box.uMax).toBeLessThanOrEqual(1);
      expect(box.vMin).toBeGreaterThanOrEqual(0);
      expect(box.vMax).toBeLessThanOrEqual(1);
      expect(box.uMin).toBeLessThan(box.uMax);
      expect(box.vMin).toBeLessThan(box.vMax);
    }
    for (let i = 0; i < boxes.length; i++) {
      for (let j = i + 1; j < boxes.length; j++) {
        const a = boxes[i]!;
        const b = boxes[j]!;
        const separated = a.uMax <= b.uMin || b.uMax <= a.uMin || a.vMax <= b.vMin || b.vMax <= a.vMin;
        expect(separated).toBe(true);
      }
    }

    // Half-open [min, max) containment matches the shader gate even on shared boundary lines (u=0.42, v=0.36).
    const testPoints: [number, number][] = [
      [0.42, 0.36], [0.42, 0.43], [0.42, 0.44], [0.55, 0.36], [0.58, 0.36],
    ];
    for (let iu = 0; iu <= 100; iu++) {
      for (let iv = 0; iv <= 100; iv++) {
        testPoints.push([iu / 100, iv / 100]);
      }
    }
    for (const [u, v] of testPoints) {
      let hits = 0;
      for (const box of boxes) {
        if (u >= box.uMin && u < box.uMax && v >= box.vMin && v < box.vMax) hits++;
      }
      expect(hits).toBeLessThanOrEqual(1);
    }

    expect(SKIN_UNDERTONE_VALUE).toEqual({ cool: -1, neutral: 0, warm: 1 });
    expect(FACIAL_MARK_INDEX).toEqual({ none: 0, brow_scar: 1, cheek_scar: 2, nose_bridge_band: 3 });
    expect(resolveSkinUndertoneValue('cool')).toBe(-1);
    expect(resolveSkinUndertoneValue('neutral')).toBe(0);
    expect(resolveSkinUndertoneValue('warm')).toBe(1);
    expect(resolveSkinUndertoneValue(3)).toBe(1);
    expect(resolveSkinUndertoneValue(Number.NaN)).toBe(0);
    expect(resolveFacialMarkIndex('none')).toBe(0);
    expect(resolveFacialMarkIndex('brow_scar')).toBe(1);
    expect(resolveFacialMarkIndex('cheek_scar')).toBe(2);
    expect(resolveFacialMarkIndex('nose_bridge_band')).toBe(3);
    expect(resolveFacialMarkIndex(99)).toBe(0);
  });

  it('computes 4-channel wrinkle weights in Explorer and Portrait channel orders monotonically with zero allocations', () => {
    const out = new Vector4();
    expect(computeWrinkleWeightsFromArkitAndAge({}, 0, out)).toBe(out);
    expect(out.toArray()).toEqual([0, 0, 0, 0]);

    // Default Explorer order matches head_wrinkle.ktx2: R=forehead, G=glabella, B=crowsFeet, A=nasolabial.
    computeWrinkleWeightsFromArkitAndAge({
      browInnerUp: 0.7,
      browDownRight: 0.6,
      eyeSquintLeft: 0.5,
      mouthSmileLeft: 0.8,
    }, 0, out);
    expect(out.x).toBeCloseTo(0.7, 6); // forehead
    expect(out.y).toBeCloseTo(0.6, 6); // glabella
    expect(out.z).toBeCloseTo(0.5, 6); // crowsFeet
    expect(out.w).toBeCloseTo(0.8, 6); // nasolabial

    // Portrait order preserves RealisticSkinMaterial's R=nasolabial, G=glabella, B=forehead, A=crowsFeet layout.
    const portraitOut = computeWrinkleWeightsFromArkitAndAge({
      browInnerUp: 0.7,
      browDownRight: 0.6,
      eyeSquintLeft: 0.5,
      mouthSmileLeft: 0.8,
    }, 0, new Vector4(), 'portrait');
    expect(portraitOut.x).toBeCloseTo(0.8, 6); // nasolabial
    expect(portraitOut.y).toBeCloseTo(0.6, 6); // glabella
    expect(portraitOut.z).toBeCloseTo(0.7, 6); // forehead
    expect(portraitOut.w).toBeCloseTo(0.5, 6); // crowsFeet
    expect(new RealisticSkinMaterial().wrinkleChannelOrder).toBe('portrait');

    // Canonical 52-element array input matches record input in Explorer order.
    const arr = new Float32Array(ARKIT_COUNT);
    arr[ARKIT_INDEX.browInnerUp] = 0.65;
    arr[ARKIT_INDEX.browDownLeft] = 0.45;
    arr[ARKIT_INDEX.eyeSquintRight] = 0.55;
    arr[ARKIT_INDEX.mouthSmileRight] = 0.75;
    const arrOut = computeWrinkleWeightsFromArkitAndAge(arr, 0);
    expect(arrOut.x).toBeCloseTo(0.65, 5);
    expect(arrOut.y).toBeCloseTo(0.45, 5);
    expect(arrOut.z).toBeCloseTo(0.55, 5);
    expect(arrOut.w).toBeCloseTo(0.75, 5);

    // Age01 drives smooth monotonic baseline wrinkles across all 4 channels.
    const young = computeWrinkleWeightsFromArkitAndAge({}, 0.25);
    const mid = computeWrinkleWeightsFromArkitAndAge({}, 0.6);
    const mature = computeWrinkleWeightsFromArkitAndAge({}, 1.0);
    for (const c of ['x', 'y', 'z', 'w'] as const) {
      expect(young[c]).toBeGreaterThan(0);
      expect(mid[c]).toBeGreaterThan(young[c]);
      expect(mature[c]).toBeGreaterThan(mid[c]);
      expect(mature[c]).toBeLessThanOrEqual(1);
    }

    // Active expression layered over age01 stays strictly above age baseline and <= 1.
    const combined = computeWrinkleWeightsFromArkitAndAge({ mouthSmileLeft: 0.5, browInnerUp: 1.5 }, 0.8);
    expect(combined.w).toBeGreaterThan(computeWrinkleWeightsFromArkitAndAge({}, 0.8).w);
    expect(combined.x).toBe(1);
  });

  it('aligns DEFAULT_FACIAL_MARK_UV_OFFSET, FACIAL_MARK_UV_BOXES, and wrinkleChannels with packed base manifests', () => {
    expect(DEFAULT_FACIAL_MARK_UV_OFFSET).toEqual([0, 44 / 512]);
    expect(EXPLORER_WRINKLE_CHANNELS).toEqual(['forehead', 'glabella', 'crowsFeet', 'nasolabial']);
    expect(PORTRAIT_WRINKLE_CHANNELS).toEqual(['nasolabial', 'glabella', 'forehead', 'crowsFeet']);
    expect(resolveWrinkleChannelOrder(EXPLORER_WRINKLE_CHANNELS)).toBe('explorer');
    expect(resolveWrinkleChannelOrder(PORTRAIT_WRINKLE_CHANNELS)).toBe('portrait');

    for (const baseId of ['protagonist-masculine', 'protagonist-feminine'] as const) {
      const manifestPath = resolve(REPO_ROOT, 'assets-library/bases', baseId, 'manifest.json');
      const manifest = JSON.parse(readFileSync(manifestPath, 'utf8')) as {
        files: { role: string; path: string }[];
        metadata: {
          skinDetails: {
            markUVOffset: [number, number];
            markBoxes: Record<string, [number, number, number, number]>;
            wrinkleChannels: string[];
          };
        };
      };
      const roles = new Set(manifest.files.map(f => f.role));
      expect(roles.has('cosmetic_decal_ktx2')).toBe(true);
      expect(roles.has('micro_pore_ktx2')).toBe(true);
      expect(roles.has('wrinkle_ktx2')).toBe(true);

      const meta = manifest.metadata.skinDetails;
      expect(meta.markUVOffset[0]).toBeCloseTo(DEFAULT_FACIAL_MARK_UV_OFFSET[0], 8);
      expect(meta.markUVOffset[1]).toBeCloseTo(DEFAULT_FACIAL_MARK_UV_OFFSET[1], 8);
      expect(resolveWrinkleChannelOrder(meta.wrinkleChannels)).toBe('explorer');
      expect(meta.wrinkleChannels).toEqual([...EXPLORER_WRINKLE_CHANNELS]);
      for (const key of ['brow_scar', 'cheek_scar', 'nose_bridge_band'] as const) {
        const box = FACIAL_MARK_UV_BOXES[key];
        expect(meta.markBoxes[key]).toEqual([box.uMin, box.vMin, box.uMax, box.vMax]);
      }
    }
  });
});

describe('AvatarMaterial lean realistic head WGSL and live skinDetails controls', () => {
  it('compiles single-draw Penner SSS, undertone/melanin skin, wrinkles, micro-pores, and cosmetic/scar decals', () => {
    const tintMaskMap = linearRgbaTile(64);
    const microPoreMap = linearRgbaTile(128);
    const wrinkleMap = linearRgbaTile(128);
    const cosmeticDecalMap = linearRgbaTile(512);
    const cloneSpies = [tintMaskMap, microPoreMap, wrinkleMap, cosmeticDecalMap].map(t => vi.spyOn(t, 'clone'));

    const head = createAvatarMaterial({
      tintMode: 'head-skin-iris',
      tintMaskMap,
      tints: ['#5b3724', '#4e9eb9', '#000000', '#000000'],
      tintStrength: 1,
      skinSssStrength: 0.45,
      microPoreMap,
      microPoreTiling: 20,
      microPoreStrength: 0.4,
      wrinkleMap,
      wrinkleStrength: 0.6,
      cosmeticDecalMap,
      skinDetails: {
        undertone: 'warm',
        freckles: 0.35,
        lipTintHex: '#b44858',
        lipTintStrength: 0.5,
        eyeAccentStrength: 0.4,
        blushStrength: 0.3,
        facialMark: 'brow_scar',
      },
      age01: 0.6,
      liveRegions: false,
    });

    expect(head).toBeInstanceOf(AvatarMaterial);
    expect(head.skinLutMap).toBe(getSharedPreIntegratedSkinLutTexture());
    expect(head.wrinkleChannelOrder).toBe('explorer');
    expect(head.uFacialMarkUvOffset.value.x).toBe(0);
    expect(head.uFacialMarkUvOffset.value.y).toBeCloseTo(44 / 512, 8);
    expect(head.uSkinSssStrength.value).toBeCloseTo(0.45, 6);
    expect(head.uSkinUndertone.value).toBe(1);
    expect(head.uMicroPoreTiling.value).toBe(20);
    expect(head.uMicroPoreStrength.value).toBeCloseTo(0.4, 6);
    expect(head.uWrinkleStrength.value).toBeCloseTo(0.6, 6);
    expect(head.uWrinkleWeights.value.x).toBeGreaterThan(0);
    expect(head.uFreckles.value).toBeCloseTo(0.35, 6);
    expect(head.uLipTintColor.value).toEqual(new Color('#b44858'));
    expect(head.uLipTintStrength.value).toBeCloseTo(0.5, 6);
    expect(head.uEyeAccentStrength.value).toBeCloseTo(0.4, 6);
    expect(head.uBlushStrength.value).toBeCloseTo(0.3, 6);
    expect(head.uFacialMarkIndex.value).toBe(FACIAL_MARK_INDEX.brow_scar);

    const code = compileWgsl(head);
    expect(code.fragment).not.toContain('discard');

    // Every new live uniform is compiled and bound directly to the material instance.
    for (const key of [
      'uSkinSssStrength', 'uSkinUndertone', 'uMicroPoreEnabled', 'uMicroPoreStrength', 'uMicroPoreTiling',
      'uWrinkleWeights', 'uWrinkleStrength', 'uFreckles', 'uLipTintColor', 'uLipTintStrength',
      'uEyeAccentStrength', 'uBlushStrength', 'uFacialMarkIndex', 'uFacialMarkUvOffset',
    ] as const) {
      expect(code.binding(key)).toBe(head[key]);
    }

    // RGB cosmetic channels sample at original uv(); Channel A samples & box-gates at uv() + uFacialMarkUvOffset.
    const decalName = code.textureName(cosmeticDecalMap);
    const wrinkleName = code.textureName(wrinkleMap);
    const poreName = code.textureName(microPoreMap);
    const lutName = code.textureName(head.skinLutMap!);
    expect(decalName).toBeDefined();
    expect(wrinkleName).toBeDefined();
    expect(poreName).toBeDefined();
    expect(lutName).toBeDefined();
    expect(code.fragment.split('textureSample( ' + decalName + ',')).toHaveLength(3);
    expect(code.fragment).toContain('object.uFacialMarkUvOffset');
    expect(code.fragment.split('textureSample( ' + wrinkleName + ',')).toHaveLength(4);
    expect(code.fragment.match(/textureSampleGrad\(/g)).toHaveLength(1);
    expect(code.fragment).toContain('textureDimensions( ' + poreName);
    expect(code.fragment).toContain('textureSampleLevel( ' + lutName + ',');
    expect(code.fragment).toContain('fwidth( normalViewGeometry )');
    expect(code.fragment).toContain('fwidth( v_positionView )');
    expect(code.fragment).toContain('vec3<f32>( -1.0, -1.0, 1.0 )');
    // Locked UV box constants present in compiled WGSL.
    expect(code.fragment).toContain('0.55');
    expect(code.fragment).toContain('0.72');
    expect(code.fragment).toContain('0.43');
    expect(code.fragment).toContain('0.56');
    expect(code.fragment).toContain('0.42');
    expect(code.fragment).toContain('0.58');

    // Live skinDetails + wrinkle + uFacialMarkUvOffset updates mutate uniforms in place with 0 version bumps.
    const version = head.version;
    head.applySkinDetails({
      undertone: 'cool',
      freckles: 0.8,
      lipTintHex: '#8d2f45',
      lipTintStrength: 0.9,
      eyeAccentStrength: 0.7,
      blushStrength: 0.5,
      facialMark: 'nose_bridge_band',
    });
    head.updateWrinkleWeights({ mouthSmileLeft: 0.9, browInnerUp: 0.6 }, 0.3);
    head.uFacialMarkUvOffset.value.set(0, 0);
    expect(head.uSkinUndertone.value).toBe(-1);
    expect(head.uFreckles.value).toBeCloseTo(0.8, 6);
    expect(head.uLipTintColor.value).toEqual(new Color('#8d2f45'));
    expect(head.uFacialMarkIndex.value).toBe(FACIAL_MARK_INDEX.nose_bridge_band);
    // Explorer order: x=forehead (0.6 + age), w=nasolabial (0.9 + age).
    expect(head.uWrinkleWeights.value.x).toBeGreaterThan(0.6);
    expect(head.uWrinkleWeights.value.w).toBeGreaterThan(0.9);
    expect(head.uFacialMarkUvOffset.value).toEqual(new Vector2(0, 0));
    expect(head.version).toBe(version);

    // Explicit cosmeticMarkUvOffset and portrait wrinkleChannelOrder options are honored.
    const customHead = createAvatarMaterial({
      tintMode: 'head-skin-iris',
      cosmeticDecalMap,
      cosmeticMarkUvOffset: new Vector2(0.01, 0.05),
      wrinkleMap,
      wrinkleChannelOrder: 'portrait',
      liveRegions: false,
    });
    expect(customHead.uFacialMarkUvOffset.value).toEqual(new Vector2(0.01, 0.05));
    expect(customHead.wrinkleChannelOrder).toBe('portrait');
    customHead.updateWrinkleWeights({ mouthSmileLeft: 0.9, browInnerUp: 0.2 }, 0);
    expect(customHead.uWrinkleWeights.value.x).toBeCloseTo(0.9, 6);
    expect(customHead.uWrinkleWeights.value.z).toBeCloseTo(0.2, 6);
    customHead.dispose();

    // Standard <-> Ultra pore toggle gates strictly via uMicroPoreEnabled with 0 needsUpdate / 0 shader recompiles.
    const versionBeforePoreToggle = head.version;
    const normalNodeBeforeToggle = head.normalNode;
    const strengthBeforeToggle = head.uMicroPoreStrength.value;
    head.setMicroPoreEnabled(false);
    expect(head.microPoreEnabled).toBe(false);
    expect(head.uMicroPoreEnabled.value).toBe(0);
    expect(head.uMicroPoreStrength.value).toBe(strengthBeforeToggle);
    expect(head.version).toBe(versionBeforePoreToggle);
    expect(head.normalNode).toBe(normalNodeBeforeToggle);
    head.setMicroPoreEnabled(true);
    expect(head.microPoreEnabled).toBe(true);
    expect(head.uMicroPoreEnabled.value).toBe(1);
    expect(head.version).toBe(versionBeforePoreToggle);
    expect(head.normalNode).toBe(normalNodeBeforeToggle);

    // Non-head-skin-iris garment/armor materials never sample the SSS LUT (0 armor SSS bleed).
    const armor = createAvatarMaterial({
      tintMode: 'garment-rgba',
      skinSssStrength: 0.8,
      liveRegions: false,
    });
    const armorCode = compileWgsl(armor);
    expect(armorCode.textureName(getSharedPreIntegratedSkinLutTexture())).toBeUndefined();
    expect(armorCode.fragment).not.toContain('uSkinSssStrength');

    // Cloning/copying AvatarMaterial preserves borrowed skin maps with zero texture.clone().
    const headClone = head.clone();
    expect(headClone.skinLutMap).toBe(head.skinLutMap);
    expect(headClone.microPoreMap).toBe(microPoreMap);
    expect(headClone.wrinkleMap).toBe(wrinkleMap);
    expect(headClone.cosmeticDecalMap).toBe(cosmeticDecalMap);
    headClone.dispose();

    for (const spy of cloneSpies) expect(spy).not.toHaveBeenCalled();
    head.dispose();
    armor.dispose();
  });

  it('enforces <= 256px / <= 88 KiB cosmetic decal VRAM cap cleanly at load time without mutating shared textures in AvatarMaterial', () => {
    // 1. Pre-transcode KTX2 mip-0 stripper drops a 512px 10-mip Zstd KTX2 decal to 256px (<= 88 KiB 8bpp).
    const raw = buildSyntheticZstdKtx2(512, 10);
    const capped = capCosmeticDecalKtx2Bytes(raw);
    const view = new DataView(capped.buffer, capped.byteOffset, capped.byteLength);
    expect(view.getUint32(20, true)).toBe(COSMETIC_DECAL_MAX_SIZE);
    expect(view.getUint32(24, true)).toBe(COSMETIC_DECAL_MAX_SIZE);
    expect(view.getUint32(40, true)).toBe(9);
    const residentBytes = computeKtx2ResidentBlock8bppBytes(256, 256, 9);
    expect(residentBytes).toBe(87408);
    expect(residentBytes).toBeLessThanOrEqual(COSMETIC_DECAL_MAX_RESIDENT_VRAM_BYTES);
    // Every kept Zstd mip level retains valid Zstd frame magic (0xfd2fb528).
    for (let lv = 0; lv < 9; lv++) {
      const offset = Number(view.getBigUint64(80 + lv * 24, true));
      expect(view.getUint32(offset, true)).toBe(0xfd2fb528);
    }
    // Idempotent when already <= 256px.
    expect(capCosmeticDecalKtx2Bytes(capped)).toBe(capped);

    // 2. AvatarMaterial constructor must NEVER mutate a shared cached CompressedTexture or trigger needsUpdate.
    const mipChain = Array.from({ length: 10 }, (_, lv) => {
      const dim = Math.max(1, 512 >> lv);
      const blocks = Math.ceil(dim / 4) * Math.ceil(dim / 4);
      return { width: dim, height: dim, data: new Uint8Array(blocks * 16) };
    });
    const full512 = new CompressedTexture(mipChain, 512, 512, RGBA_BPTC_Format);
    const initialVersion = full512.version;
    const cloneSpy = vi.spyOn(full512, 'clone');
    const mat = createAvatarMaterial({
      tintMode: 'head-skin-iris',
      cosmeticDecalMap: full512,
      liveRegions: false,
    });
    expect(mat.cosmeticDecalMap).toBe(full512);
    expect(full512.mipmaps).toHaveLength(10);
    expect(full512.mipmaps[0]).toMatchObject({ width: 512, height: 512 });
    expect(full512.image).toMatchObject({ width: 512, height: 512 });
    expect(full512.version).toBe(initialVersion);
    expect(cloneSpy).not.toHaveBeenCalled();
    mat.dispose();

    // 3. Standalone opt-in enforceCosmeticDecalMaxSize drops mip-0 in place when explicitly called.
    enforceCosmeticDecalMaxSize(full512);
    expect(full512.mipmaps).toHaveLength(9);
    expect(full512.mipmaps[0]).toMatchObject({ width: 256, height: 256 });
    expect(full512.image).toMatchObject({ width: 256, height: 256 });
    expect(computeKtx2ResidentBlock8bppBytes(256, 256, full512.mipmaps.length)).toBeLessThanOrEqual(
      COSMETIC_DECAL_MAX_RESIDENT_VRAM_BYTES,
    );

    // 4. Rejects an oversized single-mip CompressedTexture that lacks a <= 256px mip level.
    const single512 = new CompressedTexture(
      [{ width: 512, height: 512, data: new Uint8Array(128 * 128 * 16) }],
      512,
      512,
      RGBA_BPTC_Format,
    );
    expect(() => enforceCosmeticDecalMaxSize(single512)).toThrow(/256px/);

    // 5. Explicitly box-downsamples a raw 512px RGBA8 DataTexture to 256px when opt-in helper is invoked.
    const raw512 = linearRgbaTile(512);
    enforceCosmeticDecalMaxSize(raw512);
    expect(raw512.image).toMatchObject({ width: 256, height: 256 });
    expect((raw512.image.data as Uint8Array).byteLength).toBe(256 * 256 * 4);
  });

  it.skipIf(!existsSync(REAL_COSMETIC_DECAL_PATH))(
    'caps the real local head_cosmetic_decal.ktx2 payload to <= 256px / <= 88 KiB when present',
    () => {
      const raw = new Uint8Array(readFileSync(REAL_COSMETIC_DECAL_PATH));
      const capped = capCosmeticDecalKtx2Bytes(raw);
      const view = new DataView(capped.buffer, capped.byteOffset, capped.byteLength);
      expect(view.getUint32(20, true)).toBe(COSMETIC_DECAL_MAX_SIZE);
      expect(view.getUint32(24, true)).toBe(COSMETIC_DECAL_MAX_SIZE);
      expect(view.getUint32(40, true)).toBe(9);
      for (let lv = 0; lv < 9; lv++) {
        const offset = Number(view.getBigUint64(80 + lv * 24, true));
        expect(view.getUint32(offset, true)).toBe(0xfd2fb528);
      }
      expect(capCosmeticDecalKtx2Bytes(capped)).toBe(capped);
    },
  );
});
