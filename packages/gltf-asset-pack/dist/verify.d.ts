import { type Ktx2HeaderInfo } from './ktx2.ts';
import { type PackPresetName, type TextureRole } from './presets.ts';
import { type VrmExtensionInspection } from './vrmExtensions.ts';
export interface VerifyBudgetOptions {
    maxBytes?: number;
    maxRgba8VramBytes?: number;
    maxTriangles?: number;
    maxSplitHeadVertices?: number;
    maxSplitHeadMorphVramMiB?: number;
    maxHairMorphVramMiB?: number;
    requireVrmCore?: boolean;
    requireKhrCharacter?: boolean;
    requireMeshopt?: boolean;
    requireRigidSocket?: boolean;
    requireHatTuckMorph?: boolean;
    requireGoggleTuckMorph?: boolean;
    expectedTextureFormat?: 'ktx2' | 'webp' | 'any';
    expectedPreset?: PackPresetName;
    expectedMaxTextureSize?: number;
}
export interface TextureVerifyReport {
    index: number;
    name: string;
    mimeType: string;
    byteLength: number;
    slots: string[];
    roles: TextureRole[];
    width: number;
    height: number;
    rgba8VramBytes: number;
    block4bppBytes: number;
    block8bppBytes: number;
    ktx2?: Ktx2HeaderInfo;
}
export interface SplitHeadMetrics {
    meshName: string;
    vertices: number;
    triangles: number;
    morphTargetCount: number;
    sparseMorphTargetCount: number;
    morphAttributes: string[];
    morphVramBytes: number;
    morphVramMiB: number;
}
export interface VerifyReport {
    ok: boolean;
    file?: string;
    bytes: number;
    errors: string[];
    warnings: string[];
    extensionsUsed: string[];
    extensionsRequired: string[];
    hasMeshopt: boolean;
    hasBasisu: boolean;
    hasWebP: boolean;
    vrm: VrmExtensionInspection;
    geometry: {
        meshCount: number;
        primitiveCount: number;
        nodeCount: number;
        vertexCount: number;
        triangleCount: number;
        skinCount: number;
        jointCounts: number[];
        maxSkinJoints: number;
        maxWeightsPerVertex: number;
        customAttributes: string[];
        hasInkAttribute: boolean;
        totalMorphTargets: number;
        sparseMorphTargets: number;
        splitHead: SplitHeadMetrics | null;
    };
    animations: {
        count: number;
        totalChannels: number;
        totalSamplers: number;
        names: string[];
    };
    textures: TextureVerifyReport[];
    vram: {
        rgba8VramBytes: number;
        block4bppBytes: number;
        block8bppBytes: number;
    };
}
/**
 * Verifies raw GLB bytes against KTX2/DFD invariants (hard fail on UASTC_HDR),
 * transfer/codec slot rules, VRM-Core index integrity, animation sanity,
 * and optional geometry/VRAM/payload budgets.
 */
export declare function verifyGlbBytes(rawBytes: Uint8Array, options?: VerifyBudgetOptions, fileLabel?: string): Promise<VerifyReport>;
/**
 * Reads a GLB file from disk and runs full deterministic verification.
 */
export declare function verifyGlbFile(filePath: string, options?: VerifyBudgetOptions): Promise<VerifyReport>;
