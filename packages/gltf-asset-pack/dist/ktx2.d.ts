export declare const KTX2_MAGIC_HEX = "ab4b5458203230bb0d0a1a0a";
export declare const DFD_MODEL_ETC1S = 163;
export declare const DFD_MODEL_UASTC = 166;
export declare const DFD_MODEL_UASTC_HDR_4X4 = 167;
export declare const DFD_MODEL_UASTC_HDR_6X6 = 168;
export declare const VK_FORMAT_UNDEFINED = 0;
export declare const VK_FORMAT_ASTC_4X4_SFLOAT_BLOCK_EXT = 1000066000;
export declare const DFD_PRIMARIES_UNSPECIFIED = 0;
export declare const DFD_PRIMARIES_BT709 = 1;
export declare const DFD_TRANSFER_LINEAR = 1;
export declare const DFD_TRANSFER_SRGB = 2;
export type AllowedKtx2Codec = 'ETC1S' | 'UASTC';
export interface Ktx2HeaderInfo {
    vkFormat: number;
    width: number;
    height: number;
    depth: number;
    layers: number;
    faces: number;
    levels: number;
    expectedLevels: number;
    supercompression: number;
    colorModel: number;
    codec: AllowedKtx2Codec;
    transferFunction: number;
    transferName: 'linear' | 'srgb' | 'unknown';
    rgba8VramBytes: number;
    block4bppBytes: number;
    block8bppBytes: number;
    byteLength: number;
}
export interface Ktx2ValidateOptions {
    expectedSize?: number;
    label?: string;
}
export interface Ktx2EncodeSpec {
    codec: 'etc1s' | 'uastc';
    oetf: 'srgb' | 'linear';
    qlevel?: number;
    uastcQuality?: number;
    zcmp?: number;
}
/**
 * Checks KTX2 header & DFD bytes specifically for UASTC_HDR and throws immediately.
 * Per Foundry 3D invariant #4 and Three.js KTX2Loader.js:245, UASTC_HDR is never allowed
 * because WebGPU lacks ASTC HDR and transcodes it to uncompressed RGBA16F.
 */
export declare function assertNotUastcHdr(bytes: Uint8Array, label?: string): void;
/**
 * Parses and strictly validates a KTX2 binary buffer:
 * - KTX2 magic & 2D single-layer single-face layout
 * - Full mipmap pyramid and valid level byte ranges
 * - DFD colorModel strictly 163 (ETC1S) or 166 (LDR UASTC), HARD REJECT on UASTC_HDR
 * - Conservative RGBA8 VRAM + 4bpp/8bpp GPU block VRAM estimates
 */
export declare function parseAndValidateKtx2(bytes: Uint8Array, options?: Ktx2ValidateOptions): Ktx2HeaderInfo;
/** Reads the KHR_DF_PRIMARIES byte (DFD offset + 13) from a KTX2 buffer. */
export declare function readKtx2ColorPrimaries(bytes: Uint8Array, label?: string): number;
/**
 * Encodes a PNG file into a KTX2 file using local `toktx` and validates the output.
 * Strictly forbids UASTC_HDR at both API and post-encode validation layers.
 */
export declare function encodeKtx2WithToktx(pngPath: string, ktxPath: string, spec: Ktx2EncodeSpec, label?: string): Promise<{
    bytes: Uint8Array;
    header: Ktx2HeaderInfo;
}>;
