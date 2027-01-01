import { execFileSync } from 'node:child_process';
import { readFile } from 'node:fs/promises';

export const KTX2_MAGIC_HEX = 'ab4b5458203230bb0d0a1a0a';

export const DFD_MODEL_ETC1S = 163; // 0xA3 KHR_DF_MODEL_ETC1S
export const DFD_MODEL_UASTC = 166; // 0xA6 KHR_DF_MODEL_UASTC (LDR 4x4)
export const DFD_MODEL_UASTC_HDR_4X4 = 167; // 0xA7 KHR_DF_MODEL_UASTC_HDR_4x4 (FORBIDDEN)
export const DFD_MODEL_UASTC_HDR_6X6 = 168; // 0xA8 KHR_DF_MODEL_UASTC_HDR_6x6 (FORBIDDEN)

export const VK_FORMAT_UNDEFINED = 0;
export const VK_FORMAT_ASTC_4X4_SFLOAT_BLOCK_EXT = 1000066000;

export const DFD_PRIMARIES_UNSPECIFIED = 0; // KHR_DF_PRIMARIES_UNSPECIFIED
export const DFD_PRIMARIES_BT709 = 1; // KHR_DF_PRIMARIES_BT709

export const DFD_TRANSFER_LINEAR = 1; // KHR_DF_TRANSFER_LINEAR
export const DFD_TRANSFER_SRGB = 2; // KHR_DF_TRANSFER_SRGB

const KHR_DF_SAMPLE_DATATYPE_FLOAT = 0x80;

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

function prefix(label?: string): string {
  return label ? `[${label}] ` : '';
}

/**
 * Checks KTX2 header & DFD bytes specifically for UASTC_HDR and throws immediately.
 * Per Foundry 3D invariant #4 and Three.js KTX2Loader.js:245, UASTC_HDR is never allowed
 * because WebGPU lacks ASTC HDR and transcodes it to uncompressed RGBA16F.
 */
export function assertNotUastcHdr(bytes: Uint8Array, label?: string): void {
  const buf = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (buf.length < 80) {
    throw new Error(
      `${prefix(label)}Invalid KTX2: buffer too short (${buf.length} bytes; expected at least 80 bytes).`,
    );
  }
  const magicHex = buf.subarray(0, 12).toString('hex');
  if (magicHex !== KTX2_MAGIC_HEX) {
    throw new Error(
      `${prefix(label)}Invalid KTX2 magic: ${magicHex} (expected ${KTX2_MAGIC_HEX}).`,
    );
  }

  const vkFormat = buf.readUInt32LE(12);
  if (vkFormat === VK_FORMAT_ASTC_4X4_SFLOAT_BLOCK_EXT) {
    throw new Error(
      `${prefix(label)}Rejected UASTC_HDR KTX2 texture (vkFormat=${vkFormat} ASTC_4x4_SFLOAT_BLOCK_EXT). ` +
      'UASTC_HDR is forbidden because WebGPU explodes it to RGBA16F (Three.js KTX2Loader.js:245).',
    );
  }

  const dfdOffset = buf.readUInt32LE(48);
  const dfdLength = buf.readUInt32LE(52);
  if (dfdOffset < 80 || dfdLength < 16 || dfdOffset + dfdLength > buf.length) {
    throw new Error(
      `${prefix(label)}Invalid KTX2 DFD range: offset=${dfdOffset}, length=${dfdLength}, buffer=${buf.length}.`,
    );
  }
  const colorModel = buf[dfdOffset + 12];
  if (colorModel === DFD_MODEL_UASTC_HDR_4X4 || colorModel === DFD_MODEL_UASTC_HDR_6X6) {
    throw new Error(
      `${prefix(label)}Rejected UASTC_HDR KTX2 texture (DFD colorModel=${colorModel}). ` +
      'Only ETC1S (163) and LDR UASTC (166) are allowed; UASTC_HDR explodes to RGBA16F (Three.js KTX2Loader.js:245).',
    );
  }
  if (colorModel === DFD_MODEL_UASTC && dfdLength >= 44 && dfdOffset + 32 <= buf.length) {
    const sampleDataType = buf[dfdOffset + 31] ?? 0;
    if ((sampleDataType & KHR_DF_SAMPLE_DATATYPE_FLOAT) !== 0) {
      throw new Error(
        `${prefix(label)}Rejected UASTC_HDR float-sample KTX2 texture (DFD colorModel=166, sampleDataType=0x${sampleDataType.toString(16)}).`,
      );
    }
  }
}

/**
 * Parses and strictly validates a KTX2 binary buffer:
 * - KTX2 magic & 2D single-layer single-face layout
 * - Full mipmap pyramid and valid level byte ranges
 * - DFD colorModel strictly 163 (ETC1S) or 166 (LDR UASTC), HARD REJECT on UASTC_HDR
 * - Conservative RGBA8 VRAM + 4bpp/8bpp GPU block VRAM estimates
 */
export function parseAndValidateKtx2(
  bytes: Uint8Array,
  options: Ktx2ValidateOptions = {},
): Ktx2HeaderInfo {
  const p = prefix(options.label);
  const buf = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  if (buf.length < 80) {
    throw new Error(`${p}Invalid KTX2: buffer too short (${buf.length} bytes).`);
  }
  const magicHex = buf.subarray(0, 12).toString('hex');
  if (magicHex !== KTX2_MAGIC_HEX) {
    throw new Error(`${p}Invalid KTX2 magic: ${magicHex} (expected ${KTX2_MAGIC_HEX}).`);
  }

  // Hard reject UASTC_HDR before anything else.
  assertNotUastcHdr(bytes, options.label);

  const vkFormat = buf.readUInt32LE(12);
  if (vkFormat !== VK_FORMAT_UNDEFINED) {
    throw new Error(
      `${p}Unsupported KTX2 vkFormat=${vkFormat}: expected Basis Universal vkFormat=0 (ETC1S or LDR UASTC).`,
    );
  }

  const width = buf.readUInt32LE(20);
  const height = buf.readUInt32LE(24);
  const depth = buf.readUInt32LE(28);
  const rawLayers = buf.readUInt32LE(32);
  const layers = Math.max(1, rawLayers);
  const faces = buf.readUInt32LE(36);
  const levels = buf.readUInt32LE(40);
  const supercompression = buf.readUInt32LE(44);
  const dfdOffset = buf.readUInt32LE(48);
  const dfdLength = buf.readUInt32LE(52);

  if (width <= 0 || height <= 0 || depth !== 0 || faces !== 1 || layers !== 1) {
    throw new Error(
      `${p}Expected 2D KTX2 texture (depth=0, faces=1, layers=1), got ${width}x${height} depth=${depth} faces=${faces} layers=${layers}.`,
    );
  }

  if (options.expectedSize !== undefined && (width > options.expectedSize || height > options.expectedSize)) {
    throw new Error(
      `${p}KTX2 dimensions ${width}x${height} exceed expected max size ${options.expectedSize}px.`,
    );
  }

  const expectedLevels = Math.floor(Math.log2(Math.max(width, height))) + 1;
  if (levels !== expectedLevels) {
    throw new Error(
      `${p}KTX2 missing full mip chain: got ${levels} levels for ${width}x${height}, expected ${expectedLevels}.`,
    );
  }

  if (dfdOffset < 80 + levels * 24 || dfdLength < 16 || dfdOffset + dfdLength > buf.length) {
    throw new Error(
      `${p}Invalid KTX2 DFD range: offset=${dfdOffset}, length=${dfdLength}, buffer=${buf.length}.`,
    );
  }

  const colorModel = buf[dfdOffset + 12] ?? 0;
  const transferFunction = buf[dfdOffset + 14] ?? 0;

  if (colorModel !== DFD_MODEL_ETC1S && colorModel !== DFD_MODEL_UASTC) {
    throw new Error(
      `${p}Unsupported KTX2 DFD colorModel=${colorModel}: expected ETC1S (163) or UASTC (166).`,
    );
  }

  const levelTableEnd = 80 + levels * 24;
  if (levelTableEnd > buf.length) {
    throw new Error(`${p}Invalid KTX2 level index table exceeds buffer length.`);
  }

  let rgba8VramBytes = 0;
  let block4bppBytes = 0;
  let block8bppBytes = 0;
  for (let i = 0; i < levels; i++) {
    const entryOffset = 80 + i * 24;
    const byteOffset = Number(buf.readBigUInt64LE(entryOffset));
    const byteLength = Number(buf.readBigUInt64LE(entryOffset + 8));
    if (byteLength <= 0 || byteOffset < levelTableEnd || byteOffset + byteLength > buf.length) {
      throw new Error(
        `${p}Invalid KTX2 mip level ${i} byte range: offset=${byteOffset}, length=${byteLength}, buffer=${buf.length}.`,
      );
    }
    const mipW = Math.max(1, width >> i);
    const mipH = Math.max(1, height >> i);
    rgba8VramBytes += mipW * mipH * 4 * layers * faces;
    const blocks = Math.ceil(mipW / 4) * Math.ceil(mipH / 4) * layers * faces;
    block4bppBytes += blocks * 8;
    block8bppBytes += blocks * 16;
  }

  const transferName: 'linear' | 'srgb' | 'unknown' =
    transferFunction === DFD_TRANSFER_LINEAR
      ? 'linear'
      : transferFunction === DFD_TRANSFER_SRGB
        ? 'srgb'
        : 'unknown';

  return {
    vkFormat,
    width,
    height,
    depth,
    layers,
    faces,
    levels,
    expectedLevels,
    supercompression,
    colorModel,
    codec: colorModel === DFD_MODEL_ETC1S ? 'ETC1S' : 'UASTC',
    transferFunction,
    transferName,
    rgba8VramBytes,
    block4bppBytes,
    block8bppBytes,
    byteLength: buf.length,
  };
}

/** Reads the KHR_DF_PRIMARIES byte (DFD offset + 13) from a KTX2 buffer. */
export function readKtx2ColorPrimaries(bytes: Uint8Array, label?: string): number {
  const p = prefix(label);
  const buf = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (buf.length < 80) {
    throw new Error(`${p}Invalid KTX2: buffer too short (${buf.length} bytes).`);
  }
  const dfdOffset = buf.readUInt32LE(48);
  const dfdLength = buf.readUInt32LE(52);
  if (dfdLength < 16 || dfdOffset + 14 > buf.length) {
    throw new Error(`${p}Invalid KTX2 DFD range: offset=${dfdOffset}, length=${dfdLength}, buffer=${buf.length}.`);
  }
  return buf[dfdOffset + 13] ?? 0;
}

/**
 * Encodes a PNG file into a KTX2 file using local `toktx` and validates the output.
 * Strictly forbids UASTC_HDR at both API and post-encode validation layers.
 */
export async function encodeKtx2WithToktx(
  pngPath: string,
  ktxPath: string,
  spec: Ktx2EncodeSpec,
  label?: string,
): Promise<{ bytes: Uint8Array; header: Ktx2HeaderInfo }> {
  const codecStr = String(spec.codec).toLowerCase();
  if (codecStr.includes('hdr')) {
    throw new Error(`${prefix(label)}UASTC_HDR encoding is strictly forbidden.`);
  }
  if (codecStr !== 'etc1s' && codecStr !== 'uastc') {
    throw new Error(`${prefix(label)}Unsupported KTX2 codec "${spec.codec}": expected "etc1s" or "uastc".`);
  }

  const codecArgs =
    spec.codec === 'etc1s'
      ? ['--encode', 'etc1s', '--qlevel', String(spec.qlevel ?? 200)]
      : [
          '--encode',
          'uastc',
          '--uastc_quality',
          String(spec.uastcQuality ?? 2),
          '--zcmp',
          String(spec.zcmp ?? 18),
        ];

  const primariesArgs =
    spec.oetf === 'srgb' ? ['--assign_primaries', 'bt709'] : ['--assign_primaries', 'none'];

  const args = [
    '--t2',
    ...codecArgs,
    '--genmipmap',
    '--assign_oetf',
    spec.oetf,
    ...primariesArgs,
    ktxPath,
    pngPath,
  ];

  execFileSync('toktx', args, { stdio: 'pipe' });
  const raw = await readFile(ktxPath);
  const bytes = new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  const header = parseAndValidateKtx2(bytes, { label });

  const expectedCodec: AllowedKtx2Codec = spec.codec === 'etc1s' ? 'ETC1S' : 'UASTC';
  if (header.codec !== expectedCodec) {
    throw new Error(`${prefix(label)}toktx emitted ${header.codec}, expected ${expectedCodec}.`);
  }
  const expectedTransfer = spec.oetf === 'srgb' ? DFD_TRANSFER_SRGB : DFD_TRANSFER_LINEAR;
  if (header.transferFunction !== expectedTransfer) {
    throw new Error(
      `${prefix(label)}toktx emitted transferFunction=${header.transferFunction}, expected ${expectedTransfer} (${spec.oetf}).`,
    );
  }
  const expectedPrimaries = spec.oetf === 'srgb' ? DFD_PRIMARIES_BT709 : DFD_PRIMARIES_UNSPECIFIED;
  const colorPrimaries = readKtx2ColorPrimaries(bytes, label);
  if (colorPrimaries !== expectedPrimaries) {
    throw new Error(
      `${prefix(label)}toktx emitted colorPrimaries=${colorPrimaries}, expected ${expectedPrimaries} (${spec.oetf}).`,
    );
  }

  return { bytes, header };
}
