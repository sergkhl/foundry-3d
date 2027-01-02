/**
 * Live WebGPU VRAM telemetry and frame-time assertion gates built for Three.js r188
 * `renderer.info.resources` / `renderer.info.memory` and `THREE.GPUTimer`.
 */
export declare const BYTES_PER_MB: number;
export declare const DEFAULT_PORTRAIT_VRAM_BUDGET_MB = 22;
export type FrameTimeTier = 'standard' | 'ultra';
export declare const DEFAULT_FRAME_TIME_BUDGET_MS: Readonly<Record<FrameTimeTier, number>>;
export interface GpuResourceEntryLike {
    readonly type: string;
    readonly name?: string;
    readonly size: number;
    readonly creator?: readonly unknown[] | null;
}
export interface RendererMemoryInfoLike {
    readonly attributes?: number;
    readonly attributesSize?: number;
    readonly geometries?: number;
    readonly indexAttributes?: number;
    readonly indexAttributesSize?: number;
    readonly indirectStorageAttributes?: number;
    readonly indirectStorageAttributesSize?: number;
    readonly programs?: number;
    readonly programsSize?: number;
    readonly readbackBuffers?: number;
    readonly readbackBuffersSize?: number;
    readonly renderTargets?: number;
    readonly storageAttributes?: number;
    readonly storageAttributesSize?: number;
    readonly textures?: number;
    readonly texturesSize?: number;
    readonly uniformBuffers?: number;
    readonly uniformBuffersSize?: number;
    readonly total?: number;
}
/** Structural match for Three.js r188 `renderer.info` (live Set or serialized Playwright JSON). */
export interface RendererInfoLike {
    readonly resources?: Iterable<GpuResourceEntryLike> | null;
    readonly memory?: RendererMemoryInfoLike | null;
}
export interface GpuResourceEntry {
    readonly type: string;
    readonly name: string;
    readonly size: number;
    readonly creatorCount: number;
}
export interface GpuResourceTypeBreakdown {
    readonly count: number;
    readonly bytes: number;
    readonly mb: number;
}
export interface DuplicateResourceFinding {
    readonly type: string;
    readonly name: string;
    readonly size: number;
    readonly occurrences: number;
    readonly wastedBytes: number;
}
interface AssetVramUsage {
    /** Total resident bytes less identified renderer and post-processing textures. */
    readonly assetBytes: number;
    readonly assetMB: number;
}
/** Older serialized captures can omit the asset subtotal. New captures always include it. */
export interface LiveVramSnapshot extends Partial<AssetVramUsage> {
    readonly totalBytes: number;
    readonly totalMB: number;
    readonly resourceCount: number;
    readonly byType: Readonly<Record<string, GpuResourceTypeBreakdown>>;
    readonly memory: Readonly<Required<RendererMemoryInfoLike>>;
    readonly resources: readonly GpuResourceEntry[];
    readonly duplicateResources: readonly DuplicateResourceFinding[];
    readonly largestResources: readonly GpuResourceEntry[];
}
export interface CollectLiveVramOptions {
    /** Physical drawing buffer dimensions for unnamed fullscreen attachments, e.g. on a cold Standard frame. */
    drawingBufferSize?: {
        readonly width: number;
        readonly height: number;
    };
    /** Number of largest resources to keep in `largestResources` (default: 10). */
    topN?: number;
    /** Minimum byte size for unnamed duplicate texture detection (default: 262144 = 256 KiB). */
    minUnnamedDuplicateBytes?: number;
    /** Include unnamed large texture size-collision findings in `duplicateResources` (default: false). */
    includeUnnamedTextureDuplicates?: boolean;
}
export interface LiveVramBudgetOptions {
    /** Maximum total GPU memory in MB (default: 22.0). */
    maxTotalMB?: number;
    /** Optional ceiling in MB after removing identified renderer targets. Independent of maxTotalMB. */
    maxAssetMB?: number;
    /** Optional per-type ceilings in MB (e.g. `{ textures: 12.0, storageAttributes: 4.0 }`). */
    maxTypeMB?: Readonly<Record<string, number>>;
    /** Optional ceiling on active texture count. */
    maxTextureCount?: number;
    /** Optional ceiling on total tracked resource count. */
    maxResourceCount?: number;
    /** Fail when duplicate named texture allocations (e.g. from texture.clone()) exist (default: true). */
    failOnDuplicateTextures?: boolean;
    /** Fail when any duplicate named resource exists across all types (default: false). */
    failOnAnyDuplicates?: boolean;
    /** Context label formatted into error messages. */
    label?: string;
}
export interface LiveVramDiff {
    readonly deltaBytes: number;
    readonly deltaMB: number;
    readonly deltaResourceCount: number;
    readonly byTypeDeltaBytes: Readonly<Record<string, number>>;
}
export interface VramLeakBudgetOptions {
    /** Maximum allowed net VRAM growth in MB after a cycle (default: 0.25 MB). */
    maxGrowthMB?: number;
    /** Maximum allowed net resource count growth after a cycle (default: 0). */
    maxResourceGrowth?: number;
    /** Context label formatted into error messages. */
    label?: string;
}
export interface FrameTimeBudgetOptions {
    /** Quality tier default ceiling when `maxMs` is omitted ('standard': 3.5 ms, 'ultra': 4.5 ms). */
    tier?: FrameTimeTier;
    /** Explicit average GPU frame time ceiling in ms (overrides tier default). */
    maxMs?: number;
    /** Optional p95 GPU frame time measurement in ms. */
    p95Ms?: number | null;
    /** Optional p95 GPU frame time ceiling in ms. */
    maxP95Ms?: number;
    /** Optional sample count from `GPUTimer` / `PortraitGpuTimings`. */
    sampleCount?: number;
    /** Minimum required sample count when `sampleCount` is provided (default: 1). */
    minSamples?: number;
    /** Context label formatted into error messages. */
    label?: string;
}
export declare class VramBudgetError extends Error {
    readonly violations: readonly string[];
    constructor(message: string, violations: readonly string[]);
}
export declare class FrameTimeBudgetError extends Error {
    readonly avgMs: number | null;
    readonly maxMs: number;
    constructor(message: string, avgMs: number | null, maxMs: number);
}
/**
 * Detect duplicate GPU resource allocations (such as repeated named textures from `texture.clone()`).
 */
export declare function detectDuplicateResources(resources: readonly GpuResourceEntry[], options?: Pick<CollectLiveVramOptions, 'minUnnamedDuplicateBytes' | 'includeUnnamedTextureDuplicates'>): DuplicateResourceFinding[];
/**
 * Collect a structured live VRAM snapshot from Three.js r188 `renderer.info` (either a live
 * `Info` object with `resources: Set` or a JSON-serialized Playwright payload with `resources: Array`).
 */
export declare function collectLiveVramSnapshot(rendererInfo: RendererInfoLike | null | undefined, options?: CollectLiveVramOptions): LiveVramSnapshot & AssetVramUsage;
/**
 * Formats a concise plain-ASCII summary of a `LiveVramSnapshot` for logs and assertion failures.
 */
export declare function formatLiveVramReport(snapshot: LiveVramSnapshot, label?: string): string;
/**
 * Hard automated assertion gate enforcing Three.js r188 live GPU VRAM ceilings and
 * duplicate texture detection (catching `texture.clone()` VRAM regressions).
 */
export declare function assertLiveVramBudget(snapshot: LiveVramSnapshot, options?: LiveVramBudgetOptions): void;
/**
 * Computes net GPU memory and resource-count deltas between two snapshots (e.g. before/after
 * avatar swaps or Standard <-> Desktop Ultra toggles).
 */
export declare function diffLiveVramSnapshots(before: LiveVramSnapshot, after: LiveVramSnapshot): LiveVramDiff;
/**
 * Asserts that a swap/toggle/reload cycle did not leak GPU VRAM or tracked resources.
 */
export declare function assertNoVramLeak(before: LiveVramSnapshot, after: LiveVramSnapshot, options?: VramLeakBudgetOptions): LiveVramDiff;
/**
 * Hard automated assertion gate for Three.js r188 `THREE.GPUTimer` frame times.
 * Defaults match the portrait M2 Pro ceilings (Standard <= 3.5 ms, Desktop Ultra <= 4.5 ms).
 */
export declare function assertFrameTimeBudget(avgMs: number | null | undefined, options?: FrameTimeBudgetOptions): void;
export {};
