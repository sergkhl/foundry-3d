import { CompressedArrayTexture, type CompressedTexture } from 'three/webgpu';
/** Input is KTX2Loader output. Each mip contains complete GPU blocks contiguous in layer order. */
export declare function packCompressedArrayTexture(layers: readonly CompressedTexture[]): CompressedArrayTexture;
/** Validate every mip before modifying any CPU data or scheduling a partial upload. */
export declare function updateCompressedArrayLayer(array: CompressedArrayTexture, layer: number, replacement: CompressedTexture): void;
