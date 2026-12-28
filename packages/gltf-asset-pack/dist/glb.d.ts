export declare const GLB_MAGIC = 1179937895;
export declare const GLB_VERSION = 2;
export declare const CHUNK_TYPE_JSON = 1313821514;
export declare const CHUNK_TYPE_BIN = 5130562;
export interface ParsedGlb {
    json: Record<string, unknown>;
    bin: Uint8Array | null;
}
export declare function parseGlb(bytes: Uint8Array): ParsedGlb;
export declare function writeGlb(json: Record<string, unknown>, bin: Uint8Array | null): Uint8Array;
