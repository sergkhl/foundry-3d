import { describe, expect, it } from 'vitest';
import {
  CompressedArrayTexture, CompressedTexture, HalfFloatType, LinearSRGBColorSpace,
  RGBA_ASTC_4x4_Format, RGBA_BPTC_Format, SRGBColorSpace,
} from 'three/webgpu';
import { packCompressedArrayTexture, updateCompressedArrayLayer } from '../index.js';

function layer(seed: number) {
  const mips = [8, 4, 2, 1].map((size, level) => ({
    width: size, height: size,
    data: new Uint8Array(size === 8 ? 64 : 16).fill(seed + level),
  }));
  return new CompressedTexture(mips, 8, 8, RGBA_ASTC_4x4_Format);
}

describe('compressed array texture layers', () => {
  it('packs GPU blocks by mip and layer, then marks just one replacement for upload', () => {
    const src = [layer(0), layer(10), layer(20)];
    src[0]!.colorSpace = LinearSRGBColorSpace;
    const array = packCompressedArrayTexture(src);
    expect(array).toBeInstanceOf(CompressedArrayTexture);
    expect(array.image).toEqual({ width: 8, height: 8, depth: 3 });
    expect(array.generateMipmaps).toBe(false);
    expect(array.layerUpdates).toEqual(new Set([0, 1, 2]));
    expect(array.mipmaps.map(m => m.data.length)).toEqual([192, 48, 48, 48]);
    array.clearLayerUpdates();
    const version = array.version;
    updateCompressedArrayLayer(array, 1, layer(90));
    expect(array.version).toBe(version + 1);
    expect(array.layerUpdates).toEqual(new Set([1]));
    array.mipmaps.forEach(({ data }, i) => {
      const n = data.length / 3;
      expect(data.slice(0, n)).toEqual(src[0]!.mipmaps[i]!.data);
      expect(data.slice(n, n * 2)).toEqual(new Uint8Array(n).fill(90 + i));
      expect(data.slice(n * 2)).toEqual(src[2]!.mipmaps[i]!.data);
    });
    expect(src[1]!.mipmaps[0]!.data[0]).toBe(10);
  });

  it('rejects HDR, mismatched tiers and partial writes of malformed mip chains', () => {
    const a = layer(1), b = layer(2);
    const packed = packCompressedArrayTexture([a, b]);
    packed.clearLayerUpdates();
    const version = packed.version;
    const bad = layer(10);
    bad.mipmaps[3]!.data = new Uint8Array(4);
    expect(() => updateCompressedArrayLayer(packed, 0, bad)).toThrow(/mip/);
    expect(packed.mipmaps[0]!.data[0]).toBe(1);
    expect(packed.layerUpdates.size).toBe(0);
    expect(packed.version).toBe(version);
    expect(() => updateCompressedArrayLayer(packed, 2, a)).toThrow(/layer/);
    expect(() => packCompressedArrayTexture([])).toThrow(/layer/);
    expect(() => packCompressedArrayTexture([bad])).toThrow(/mip/);
    b.image.width = 4;
    expect(() => packCompressedArrayTexture([a, b])).toThrow(/tier/);
    b.image.width = 8;
    b.colorSpace = SRGBColorSpace;
    expect(() => packCompressedArrayTexture([a, b])).toThrow(/transfer/);
    b.colorSpace = a.colorSpace;
    b.format = RGBA_BPTC_Format;
    expect(() => packCompressedArrayTexture([a, b])).toThrow(/format/);
    b.type = HalfFloatType;
    expect(() => packCompressedArrayTexture([b])).toThrow(/LDR/);
  });
});
