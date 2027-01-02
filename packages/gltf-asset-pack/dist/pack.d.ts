import { type AnimPruneOptions, type AnimPruneReport } from './animPrune.ts';
import { type PackPresetName, type TextureRole } from './presets.ts';
import { type VerifyReport } from './verify.ts';
export interface ScalarOrmFallback {
    roughness: number;
    metallic: number;
}
export interface PackOptions {
    /** Input GLB file path or raw GLB bytes. */
    input: string | Uint8Array;
    /** Optional output GLB file path. Parent directories are created automatically. */
    output?: string;
    /** Canonical packing preset. */
    preset: PackPresetName;
    /** Max texture dimension (px) along width/height. Defaults to preset defaultMaxSize. */
    maxSize?: number;
    /** Enable static animation channel pruning (keeping root/hips & pinned bones). */
    pruneStaticAnim?: boolean;
    /** Fine-grained static animation pruner options. */
    animPruneOptions?: AnimPruneOptions;
    /** Drop MetallicRoughness and Occlusion textures for lightweight mobile tier. */
    dropOrm?: boolean;
    /** Optional scalar roughness/metallic values applied when dropOrm=true. */
    scalarOrm?: ScalarOrmFallback;
    /** Emit external .ktx2 files alongside output GLB and remove embedded textures. */
    splitTextures?: boolean;
    /** Preserve VRMC_vrm, VRMC_node_constraint, VRMC_springBone losslessly. Default: true. */
    preserveVrmExtensions?: boolean;
    /** Optional scratch directory for temporary PNG/KTX2 files during toktx encoding. */
    tempDir?: string;
}
export interface PackedTextureSummary {
    name: string;
    role: TextureRole;
    mimeType: string;
    codec: 'ETC1S' | 'UASTC' | 'WEBP';
    oetf: 'srgb' | 'linear';
    width: number;
    height: number;
    byteLength: number;
    externalPath?: string;
}
export interface PackResult {
    preset: PackPresetName;
    maxSize: number;
    inputBytes: number;
    outputBytes: number;
    bytesSaved: number;
    splitSharedTextures: number;
    droppedOrmTextures: number;
    textures: PackedTextureSummary[];
    externalTexturePaths: string[];
    animPrune: AnimPruneReport | null;
    vrmExtensionsPreserved: string[];
    verification: VerifyReport;
    bytes: Uint8Array;
    outputPath?: string;
}
/**
 * Packs a GLB according to one of the 3 canonical Foundry 3D presets:
 * - `game-etc1s-uastc`: ETC1S sRGB color + UASTC linear data + full mips + Meshopt (+ optional dropOrm)
 * - `studio-uastc-lossless`: UASTC quality 3 for all maps + full mips + Meshopt
 * - `demo-webp-exp`: WebP via sharp + EXT_texture_webp + Meshopt
 *
 * Guarantees:
 * - Hard rejection of UASTC_HDR on both input and output
 * - Automatic splitting of textures shared across color & linear data slots
 * - 100% lossless preservation of VRMC_vrm, VRMC_node_constraint, VRMC_springBone, _INK, and sparse morphs
 * - No destructive flatten/join/resample/quantize transforms
 */
export declare function packGlb(options: PackOptions): Promise<PackResult>;
