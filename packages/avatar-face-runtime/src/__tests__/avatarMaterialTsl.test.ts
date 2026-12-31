import { describe, expect, it } from 'vitest';
import {
  AmbientLight, BackSide, Color, CompressedArrayTexture, DataArrayTexture, DirectionalLight, Float32BufferAttribute,
  HemisphereLight, InterleavedBuffer, InterleavedBufferAttribute, LinearSRGBColorSpace, Mesh, MeshStandardNodeMaterial,
  PerspectiveCamera, PlaneGeometry, RGBA_BPTC_Format, RGB_ETC2_Format,
  Scene, ShadowNode, SRGBColorSpace, Texture, Uint32BufferAttribute, Uint8BufferAttribute, Vector3, WebGPURenderer,
  WGSLNodeBuilder, type Light, type Material,
} from 'three/webgpu';
import { lights } from 'three/tsl';
import { createAvatarMaterial, createInkOutlineMaterial, evaluateGarmentShade } from '../index.ts';

/** Generate real WGSL on Node. Only device feature detection and bind group sharing require an initialized GPU. */
function shader(material: Material, sceneLights: Light[] = [new DirectionalLight()]) {
  const geo = new PlaneGeometry();
  geo.setAttribute('_ink', new Float32BufferAttribute([0, 1, 1, 0], 1));
  geo.setAttribute('_region_id', new Uint32BufferAttribute([31, 31, 0, 0], 1));
  geo.setAttribute('aSlotLayer', new Uint32BufferAttribute([0, 0, 1, 1], 1));
  const renderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement });
  Object.assign(renderer, { hasFeature: () => false, _bindings: { getSharedBindGroup: (g: unknown) => g } });
  // The builder's output fields are missing from @types/three.
  const builder = new WGSLNodeBuilder(new Mesh(geo, material), renderer) as WGSLNodeBuilder & {
    scene: Scene; lightsNode: ReturnType<typeof lights>; build(): void; vertexShader: string; fragmentShader: string;
  };
  builder.camera = new PerspectiveCamera();
  builder.scene = new Scene();
  builder.lightsNode = lights(sceneLights);
  builder.build();
  return { vertex: builder.vertexShader, fragment: builder.fragmentShader };
}

describe('Three.js WebGPU avatar materials', () => {
  it('retains standard PBR, blends into three softened diffuse bands and transfers normals in bind space', () => {
    const pbr = createAvatarMaterial();
    const faceCenter = new Vector3(0, 1.5, 0.02);
    const cel = createAvatarMaterial({ mode: 'cel', faceCenter, faceRadii: new Vector3(0.1, 0.13, 0.08),
      faceNormalBlend: 0.75 });
    expect(cel).toBeInstanceOf(MeshStandardNodeMaterial);
    expect(pbr.uCelStrength.value).toBe(0);
    expect(cel.uCelStrength.value).toBe(1);
    expect(cel.uFaceNormalBlend.value).toBe(0.75);
    expect(cel.uFaceCenter.value).toEqual(faceCenter);
    expect(cel.uFaceRadii.value.y).toBe(0.13);
    cel.uCelStrength.value = 0.5;
    expect(pbr.uCelStrength.value).toBe(0);
    const code = shader(cel);
    expect(code.vertex).toContain('position - object.uFaceCenter');
    expect(code.vertex).toContain('object.uFaceRadii');
    expect(code.fragment).toContain('directDiffuse + mix');
    expect(code.fragment).toContain('smoothstep( 0.12, 0.3,');
    expect(code.fragment).toContain('smoothstep( 0.67, 0.77,');
    expect(code.fragment).not.toContain('floor(');
    expect(code.fragment).toContain('directSpecular');
    expect(code.fragment).toContain('object.uCelStrength');
  });

  it('keeps ambient and hemisphere lights diffuse throughout the live PBR to cel blend', () => {
    const fill = [new AmbientLight(), new HemisphereLight()];
    // Control for the two new specular contributions in the r188 physical model.
    const standard = shader(new MeshStandardNodeMaterial(), fill).fragment;
    expect(standard.match(/\bradiance = \( radiance \+/g)).toHaveLength(2);
    const { fragment } = shader(createAvatarMaterial({ mode: 'cel' }), fill);
    expect(fragment.match(/\birradiance = \( irradiance \+/g)).toHaveLength(2);
    expect(fragment).not.toMatch(/\bradiance = \( radiance \+/);
    expect(fragment).toContain('indirectDiffuse = ( indirectDiffuse +');
    expect(fragment).toContain('0.6');
  });

  it('applies a uint32 hide mask and all four independent filter-normalized linear tint channels', () => {
    const mask = new Texture();
    mask.colorSpace = LinearSRGBColorSpace;
    const m = createAvatarMaterial({ tintMaskMap: mask, tints: [0xff0000, 0x00ff00, 0x0000ff, 0x808080],
      tintStrength: 0.8 });
    expect(m.uHideRegionMask.nodeType).toBe('uint');
    expect(m.uTintR.value).toEqual(new Color(0xff0000));
    expect(m.uTintG.value).toEqual(new Color(0x00ff00));
    expect(m.uTintB.value).toEqual(new Color(0x0000ff));
    expect(m.uTintA.value).toEqual(new Color(0x808080));
    expect(m.uTintStrength.value).toBe(0.8);
    const code = shader(m);
    expect(code.fragment).toContain('object.uHideRegionMask & ( 1u << vRegion )');
    expect(code.vertex).toContain('_region_id');
    for (const suffix of 'RGBA') expect(code.fragment).toContain('object.uTint' + suffix);
    expect(code.fragment).toContain('discard');
    // Widen 1-component uint8 GLB _region_id attributes to uint32 for WebGPU GPUVertexFormat compliance.
    const u8Geo = new PlaneGeometry();
    u8Geo.setAttribute('_region_id', new Uint8BufferAttribute([0, 3, 7, 31], 1));
    const u8Renderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement });
    Object.assign(u8Renderer, { hasFeature: () => false, _bindings: { getSharedBindGroup: (g: unknown) => g } });
    const u8Builder = new WGSLNodeBuilder(new Mesh(u8Geo, createAvatarMaterial()), u8Renderer) as WGSLNodeBuilder & {
      scene: Scene; lightsNode: ReturnType<typeof lights>; build(): void;
    };
    u8Builder.camera = new PerspectiveCamera();
    u8Builder.scene = new Scene();
    u8Builder.lightsNode = lights([new DirectionalLight()]);
    u8Builder.build();
    expect(u8Geo.getAttribute('_region_id').array).toBeInstanceOf(Uint32Array);
    expect(Array.from(u8Geo.getAttribute('_region_id').array)).toEqual([0, 3, 7, 31]);
    // Also widen Meshopt-decoded InterleavedBufferAttribute uint16 _region_id streams respecting stride & offset.
    const interGeo = new PlaneGeometry();
    const interleaved = new InterleavedBuffer(new Uint16Array([99, 2, 88, 5, 77, 14, 66, 31]), 2);
    interGeo.setAttribute('_region_id', new InterleavedBufferAttribute(interleaved, 1, 1, false));
    const interBuilder = new WGSLNodeBuilder(new Mesh(interGeo, createAvatarMaterial()), u8Renderer) as WGSLNodeBuilder & {
      scene: Scene; lightsNode: ReturnType<typeof lights>; build(): void;
    };
    interBuilder.camera = new PerspectiveCamera();
    interBuilder.scene = new Scene();
    interBuilder.lightsNode = lights([new DirectionalLight()]);
    interBuilder.build();
    expect(interGeo.getAttribute('_region_id').array).toBeInstanceOf(Uint32Array);
    expect(Array.from(interGeo.getAttribute('_region_id').array)).toEqual([2, 5, 14, 31]);
    mask.colorSpace = SRGBColorSpace;
    expect(() => createAvatarMaterial({ tintMaskMap: mask })).toThrow(/linear UASTC/);
    expect(() => createAvatarMaterial({ normalMap: mask })).toThrow(/linear data/);
    expect(() => createAvatarMaterial({ ormMap: mask })).toThrow(/linear data/);
    mask.colorSpace = LinearSRGBColorSpace;
    mask.premultiplyAlpha = true;
    expect(() => createAvatarMaterial({ tintMaskMap: mask })).toThrow(/independent/);
    const rgb = new CompressedArrayTexture([{ data: new Uint8Array(16), width: 4, height: 4 }],
      4, 4, 2, RGB_ETC2_Format);
    expect(() => createAvatarMaterial({ tintMaskMap: rgb })).toThrow(/four independent/);
  });

  it('indexes all committed maps by a flat slot layer without a discard instruction', () => {
    const array = () => new CompressedArrayTexture([{ data: new Uint8Array(32), width: 4, height: 4 }],
      4, 4, 2, RGBA_BPTC_Format);
    const m = createAvatarMaterial({ map: array(), tintMaskMap: array(), normalMap: array(), ormMap: array(),
      liveRegions: false });
    expect(m.maskNode).toBeNull();
    const code = shader(m);
    expect(code.vertex).toContain('aSlotLayer');
    expect(code.vertex).toContain('vSlotLayer');
    expect(code.fragment.match(/texture_2d_array/g)?.length).toBe(4);
    expect(code.fragment.match(/textureSample\(.*vSlotLayer/g)?.length).toBe(4);
    expect(code.fragment).not.toContain('discard');
  });

  it('skips opaque shadow albedo and samples alpha-tested array layers exactly once', () => {
    const renderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement });
    const shadow = new ShadowNode(new DirectionalLight(), null).getShadowMaterial();
    // An implicit material.map lookup would miss the required layer index.
    const overrides = renderer as WebGPURenderer & {
      _getShadowNodes(source: Material): Pick<typeof shadow, 'colorNode'>;
    };
    const compressed = new CompressedArrayTexture([{ data: new Uint8Array(32), width: 4, height: 4 }],
      4, 4, 2, RGBA_BPTC_Format);
    for (const map of [compressed, new DataArrayTexture(new Uint8Array(32), 2, 2, 2)]) {
      const material = createAvatarMaterial({ map, liveRegions: false });
      expect(overrides._getShadowNodes(material).colorNode).toBeNull();
      shadow.alphaTest = material.alphaTest = 0.5;
      shadow.colorNode = overrides._getShadowNodes(material).colorNode;
      const code = shader(shadow);
      const samples = code.fragment.split('\n').filter(line => /texture(?:Sample|Load)\(/.test(line));
      expect(samples).toHaveLength(1);
      expect(samples[0]).toContain('vSlotLayer');
      expect(code.fragment).toContain('discard');
      expect(material.sourceMaps.map).toBe(map);
    }
    const single = new Texture();
    expect(createAvatarMaterial({ map: single }).map).toBe(single);
  });

  it('builds the semantic inverted ink hull', () => {
    const ink = createInkOutlineMaterial({ thickness: 0.0016, color: 0x000011 });
    expect(ink.side).toBe(BackSide);
    expect(ink.positionNode?.isNode).toBe(true);
    const code = shader(ink);
    expect(code.vertex).toContain('_ink');
    expect(code.vertex).toContain('normalLocal');
    expect(code.fragment).toContain('discard');
  });

  it('supports garment-rgba lifted shading and head-skin-iris calibrated skin/iris tint modes', () => {
    const mask = new Texture();
    mask.colorSpace = LinearSRGBColorSpace;
    const garment = createAvatarMaterial({
      tintMaskMap: mask,
      tints: ['#24313f', '#17202a', '#e5c37a', '#9aa8b4'],
      tintStrength: 1,
    });
    expect(garment.tintMode).toBe('garment-rgba');
    const garmentCode = shader(garment);
    expect(garmentCode.fragment).toContain('pow(');
    expect(garmentCode.fragment).not.toContain('uSkinReferenceColor');

    const head = createAvatarMaterial({
      tintMaskMap: mask,
      tintMode: 'head-skin-iris',
      skinReferenceColor: '#e6be9e',
      tints: ['#5b3724', '#4e9eb9', '#000000', '#000000'],
      tintStrength: 1,
      liveRegions: false,
    });
    expect(head.tintMode).toBe('head-skin-iris');
    expect(head.uSkinReferenceColor.value).toEqual(new Color('#e6be9e'));
    expect(head.uTintR.value).toEqual(new Color('#5b3724'));
    expect(head.uTintG.value).toEqual(new Color('#4e9eb9'));
    const headCode = shader(head);
    expect(headCode.fragment).toContain('object.uSkinReferenceColor');
    expect(headCode.fragment).toContain('object.uTintR');
    expect(headCode.fragment).toContain('object.uTintG');
    expect(headCode.fragment).not.toContain('discard');
  });

  it('supports unmasked skin tinting on bare hands/scalp with per-slot gating on merged bakes', () => {
    const mask = new Texture();
    mask.colorSpace = LinearSRGBColorSpace;
    const body = createAvatarMaterial({
      tintMaskMap: mask,
      tintMode: 'linear-luma',
      tints: ['#24313f', '#f4eee4', '#e5c37a', '#6c7176'],
      tintStrength: 1,
      unmaskedTintColor: '#5b3724',
      unmaskedTintReferenceColor: '#c39c87',
      unmaskedTintStrength: 1,
    });
    expect(body.uUnmaskedTintColor.value).toEqual(new Color('#5b3724'));
    expect(body.uUnmaskedTintReferenceColor.value).toEqual(new Color('#c39c87'));
    expect(body.uUnmaskedTintStrength.value).toBe(1);
    const code = shader(body);
    expect(code.fragment).toContain('object.uUnmaskedTintColor');
    expect(code.fragment).toContain('object.uUnmaskedTintReferenceColor');
    expect(code.fragment).toContain('object.uUnmaskedTintStrength');
  });

  it('keeps Broadcast White ceramic dyes neutral and <= 1.0 with zero blowout or yellow boost', () => {
    const mask = new Texture();
    mask.colorSpace = LinearSRGBColorSpace;
    const ceramicGarment = createAvatarMaterial({
      tintMode: 'garment-rgba',
      tintMaskMap: mask,
      tints: ['#24313f', '#f5f4f0', '#e5c37a', '#6c7176'],
      tintStrength: 1,
    });
    const ceramicLinear = createAvatarMaterial({
      tintMode: 'linear-luma',
      tintMaskMap: mask,
      tints: ['#24313f', '#f4eee4', '#e5c37a', '#6c7176'],
      tintStrength: 1,
    });

    // WGSL for garment-rgba clamps garmentShade to <= 1.0 and drops the legacy 1.12 overshoot.
    const garmentCode = shader(ceramicGarment);
    expect(garmentCode.fragment).toContain('clamp(');
    expect(garmentCode.fragment).not.toContain('1.12');
    const linearCode = shader(ceramicLinear);
    expect(linearCode.fragment).toContain('clamp(');

    // Dark fabrics still lift cleanly while bright neutral ceramic albedos (0.88..0.95) stay <= 1.0.
    expect(evaluateGarmentShade(0, 'garment-rgba')).toBe(0);
    expect(evaluateGarmentShade(0.05, 'garment-rgba')).toBeGreaterThan(0.6);
    expect(evaluateGarmentShade(0.88, 'garment-rgba')).toBeGreaterThan(0.99);
    expect(evaluateGarmentShade(0.88, 'garment-rgba')).toBeLessThanOrEqual(1);
    expect(evaluateGarmentShade(0.95, 'garment-rgba')).toBeLessThanOrEqual(1);
    expect(evaluateGarmentShade(1.0, 'garment-rgba')).toBeCloseTo(1, 6);
    expect(evaluateGarmentShade(1.5, 'garment-rgba')).toBe(1);
    expect(evaluateGarmentShade(1.5, 'linear-luma')).toBe(1);

    // Verify exact channel-ratio preservation (zero hue shift / zero clipping > 1.0) on white ceramic dyes.
    for (const hex of ['#f5f4f0', '#f4eee4', '#ffffff'] as const) {
      const dye = new Color(hex);
      for (const mode of ['garment-rgba', 'linear-luma'] as const) {
        for (const luma of [0.88, 0.92, 0.95]) {
          const shade = evaluateGarmentShade(luma, mode);
          const r = dye.r * shade;
          const g = dye.g * shade;
          const b = dye.b * shade;
          expect(Math.max(r, g, b)).toBeLessThanOrEqual(1);
          expect(r / g).toBeCloseTo(dye.r / dye.g, 6);
          expect(g / b).toBeCloseTo(dye.g / dye.b, 6);
        }
      }
    }
  });
});
