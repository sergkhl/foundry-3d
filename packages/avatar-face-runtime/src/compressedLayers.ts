import {
  CompressedArrayTexture, LinearFilter, LinearSRGBColorSpace, NoColorSpace,
  RGB_BPTC_SIGNED_Format, RGB_BPTC_UNSIGNED_Format, TextureUtils, UnsignedByteType,
  type CompressedTexture,
} from 'three/webgpu';

function transfer(space: string): string {
  // GLTFLoader may strip the primaries on a normal/ORM map. Both are linear.
  return space === LinearSRGBColorSpace ? NoColorSpace : space;
}

function checkLayer(source: CompressedTexture, target: CompressedTexture, depth: number): void {
  if (!source?.isCompressedTexture || 'isCompressedArrayTexture' in source || 'isCompressedCubeTexture' in source ||
    source.type !== UnsignedByteType || source.format === RGB_BPTC_SIGNED_Format ||
    source.format === RGB_BPTC_UNSIGNED_Format) {
    throw new TypeError('Expected a single LDR compressed KTX2 layer');
  }
  const { width, height } = source.image;
  if (width !== target.image.width || height !== target.image.height || source.format !== target.format ||
    source.type !== target.type || transfer(source.colorSpace) !== transfer(target.colorSpace) ||
    source.premultiplyAlpha !== target.premultiplyAlpha || source.mipmaps.length !== target.mipmaps.length ||
    !source.mipmaps.length || !Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1 ||
    source.mipmaps.length > 1 + Math.floor(Math.log2(Math.max(width, height)))) {
    throw new RangeError('Texture layers must use a uniform tier, format, transfer and mip count');
  }
  for (let i = 0; i < source.mipmaps.length; i++) {
    const a = source.mipmaps[i]!, b = target.mipmaps[i]!;
    if (a.width !== b.width || a.height !== b.height || a.width !== Math.max(1, width >> i) ||
      a.height !== Math.max(1, height >> i) || !(a.data instanceof Uint8Array) || !a.data.length ||
      a.data.length * depth !== b.data.length ||
      a.data.byteLength !== TextureUtils.getByteLength(a.width, a.height, source.format, source.type)) {
      throw new RangeError('Invalid compressed mip layout at level ' + i);
    }
  }
}

/** Input is KTX2Loader output. Each mip contains complete GPU blocks contiguous in layer order. */
export function packCompressedArrayTexture(layers: readonly CompressedTexture[]): CompressedArrayTexture {
  const first = layers[0];
  if (!first) throw new RangeError('At least one compressed layer is required');
  for (const layer of layers) checkLayer(layer, first, 1);
  const mips = first.mipmaps.map(({ width, height, data }, mip) => {
    const packed = new Uint8Array(data.length * layers.length);
    layers.forEach((layer, i) => packed.set(layer.mipmaps[mip]!.data, i * data.length));
    return { width, height, data: packed };
  });
  const array = new CompressedArrayTexture(mips, first.image.width, first.image.height, layers.length,
    first.format, first.type);
  array.colorSpace = first.colorSpace;
  array.premultiplyAlpha = first.premultiplyAlpha;
  array.wrapS = first.wrapS;
  array.wrapT = first.wrapT;
  array.magFilter = first.magFilter;
  array.minFilter = mips.length === 1 ? LinearFilter : first.minFilter;
  array.anisotropy = first.anisotropy;
  for (let i = 0; i < layers.length; i++) array.addLayerUpdate(i);
  array.needsUpdate = true;
  return array;
}

/** Validate every mip before modifying any CPU data or scheduling a partial upload. */
export function updateCompressedArrayLayer(
  array: CompressedArrayTexture, layer: number, replacement: CompressedTexture,
): void {
  const depth = array.image.depth;
  if (!Number.isInteger(layer) || layer < 0 || layer >= depth) throw new RangeError('Invalid texture layer');
  checkLayer(replacement, array, depth);
  replacement.mipmaps.forEach(({ data }, i) => array.mipmaps[i]!.data.set(data, layer * data.length));
  array.addLayerUpdate(layer);
  array.needsUpdate = true;
}
