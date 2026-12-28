export const GLB_MAGIC = 0x46546c67; // "glTF"
export const GLB_VERSION = 2;
export const CHUNK_TYPE_JSON = 0x4e4f534a; // "JSON"
export const CHUNK_TYPE_BIN = 0x004e4942; // "BIN\0"

export interface ParsedGlb {
  json: Record<string, unknown>;
  bin: Uint8Array | null;
}

const textDecoder = new TextDecoder('utf-8');
const textEncoder = new TextEncoder();

export function parseGlb(bytes: Uint8Array): ParsedGlb {
  if (bytes.byteLength < 20) {
    throw new Error(`Invalid GLB: buffer too short (${bytes.byteLength} bytes).`);
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = view.getUint32(0, true);
  if (magic !== GLB_MAGIC) {
    throw new Error(`Invalid GLB magic: 0x${magic.toString(16)} (expected 0x${GLB_MAGIC.toString(16)}).`);
  }
  const version = view.getUint32(4, true);
  if (version !== GLB_VERSION) {
    throw new Error(`Unsupported GLB version: ${version} (expected ${GLB_VERSION}).`);
  }
  const totalLength = view.getUint32(8, true);
  if (totalLength > bytes.byteLength) {
    throw new Error(`Invalid GLB length: header claims ${totalLength} bytes, buffer has ${bytes.byteLength}.`);
  }

  const jsonLength = view.getUint32(12, true);
  const jsonType = view.getUint32(16, true);
  if (jsonType !== CHUNK_TYPE_JSON) {
    throw new Error(`Expected JSON chunk first, got chunk type 0x${jsonType.toString(16)}.`);
  }
  const jsonEnd = 20 + jsonLength;
  if (jsonEnd > totalLength) {
    throw new Error(`Invalid GLB JSON chunk length ${jsonLength} exceeds total length ${totalLength}.`);
  }

  const jsonText = textDecoder.decode(bytes.subarray(20, jsonEnd));
  const parsed: unknown = JSON.parse(jsonText);
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
    throw new Error('Invalid GLB JSON root: expected JSON object.');
  }

  let bin: Uint8Array | null = null;
  let offset = jsonEnd;
  while (offset + 8 <= totalLength) {
    const chunkLength = view.getUint32(offset, true);
    const chunkType = view.getUint32(offset + 4, true);
    const dataStart = offset + 8;
    const dataEnd = dataStart + chunkLength;
    if (dataEnd > totalLength) {
      throw new Error(`Invalid GLB chunk at offset ${offset}: length ${chunkLength} exceeds total length ${totalLength}.`);
    }
    if (chunkType === CHUNK_TYPE_BIN) {
      bin = bytes.slice(dataStart, dataEnd);
    }
    offset = dataEnd;
  }

  return { json: parsed as Record<string, unknown>, bin };
}

export function writeGlb(json: Record<string, unknown>, bin: Uint8Array | null): Uint8Array {
  const rawJson = textEncoder.encode(JSON.stringify(json));
  const jsonPad = (4 - (rawJson.byteLength % 4)) % 4;
  const jsonChunkLength = rawJson.byteLength + jsonPad;

  const hasBin = bin !== null && bin.byteLength > 0;
  const binPad = hasBin ? (4 - (bin.byteLength % 4)) % 4 : 0;
  const binChunkLength = hasBin ? bin.byteLength + binPad : 0;

  const totalLength = 12 + 8 + jsonChunkLength + (hasBin ? 8 + binChunkLength : 0);
  const out = new Uint8Array(totalLength);
  const view = new DataView(out.buffer);

  view.setUint32(0, GLB_MAGIC, true);
  view.setUint32(4, GLB_VERSION, true);
  view.setUint32(8, totalLength, true);

  view.setUint32(12, jsonChunkLength, true);
  view.setUint32(16, CHUNK_TYPE_JSON, true);
  out.set(rawJson, 20);
  for (let i = 0; i < jsonPad; i++) {
    out[20 + rawJson.byteLength + i] = 0x20;
  }

  if (hasBin && bin !== null) {
    const binHeaderOffset = 20 + jsonChunkLength;
    view.setUint32(binHeaderOffset, binChunkLength, true);
    view.setUint32(binHeaderOffset + 4, CHUNK_TYPE_BIN, true);
    out.set(bin, binHeaderOffset + 8);
    // Remaining padding bytes are already 0x00 in Uint8Array.
  }

  return out;
}
