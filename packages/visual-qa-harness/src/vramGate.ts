/**
 * Live WebGPU VRAM telemetry and frame-time assertion gates built for Three.js r188
 * `renderer.info.resources` / `renderer.info.memory` and `THREE.GPUTimer`.
 */

export const BYTES_PER_MB = 1024 * 1024;
export const DEFAULT_PORTRAIT_VRAM_BUDGET_MB = 22.0;

export type FrameTimeTier = 'standard' | 'ultra';

export const DEFAULT_FRAME_TIME_BUDGET_MS: Readonly<Record<FrameTimeTier, number>> = Object.freeze({
  standard: 3.5,
  ultra: 4.5,
});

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
  drawingBufferSize?: { readonly width: number; readonly height: number };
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

export class VramBudgetError extends Error {
  readonly violations: readonly string[];

  constructor(message: string, violations: readonly string[]) {
    super(message);
    this.name = 'VramBudgetError';
    this.violations = violations;
  }
}

export class FrameTimeBudgetError extends Error {
  readonly avgMs: number | null;
  readonly maxMs: number;

  constructor(message: string, avgMs: number | null, maxMs: number) {
    super(message);
    this.name = 'FrameTimeBudgetError';
    this.avgMs = avgMs;
    this.maxMs = maxMs;
  }
}

const KNOWN_SIZED_MEMORY_TYPES = [
  'attributes',
  'indexAttributes',
  'indirectStorageAttributes',
  'programs',
  'readbackBuffers',
  'storageAttributes',
  'textures',
  'uniformBuffers',
] as const;

function nonNegativeInt(value: unknown): number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : 0;
}

function bytesToMB(bytes: number): number {
  return bytes / BYTES_PER_MB;
}

function formatMB(mb: number): string {
  return `${mb.toFixed(2)} MB`;
}

// On a cold Standard frame there may be no named full-resolution targets.
// Live r188 Info entries retain the render call that allocated the texture.
// Extract only the physical dimensions so snapshots never retain a scene.
function liveBufferSize(entries: readonly GpuResourceEntryLike[]): CollectLiveVramOptions['drawingBufferSize'] {
  for (const entry of entries) {
    if (entry.type !== 'textures' || !Array.isArray(entry.creator)) continue;
    for (const call of entry.creator) {
      const target = call?.renderTarget;
      if (target?.isPostProcessingRenderTarget === true &&
          Number.isSafeInteger(target.width) && target.width > 0 &&
          Number.isSafeInteger(target.height) && target.height > 0) {
        return { width: target.width, height: target.height };
      }
    }
  }
  return undefined;
}

// Serialized Info entries omit dimensions. Prefer a full-resolution depth
// reference to an inferred RGBA16F color size. Never exclude an unnamed
// texture by size threshold alone, as that would hide the face morph array.
function assetUsage(
  totalBytes: number,
  resources: readonly GpuResourceEntry[],
  drawingBufferSize?: CollectLiveVramOptions['drawingBufferSize'],
): AssetVramUsage {
  let depthPixels = 0, colorPixels = 0;
  let targetBytes = 0;
  for (const entry of resources) {
    if (entry.type !== 'textures') continue;
    const name = entry.name.trim();
    if (!name) continue;
    if (name === 'Pass / Depth' || name === 'TRAA / Previous Depth') depthPixels = Math.max(depthPixels, entry.size / 4);
    else if (name === 'output' || name === 'TRAA / History' || name === 'TRAA / Resolve'
      || name === 'Sharpen / Output' || name === 'Sharpen / Input') colorPixels = Math.max(colorPixels, entry.size / 8);
    if (name === 'Shadow / Depth' || name === 'Pass / Depth' || name === 'output' || name === 'velocity'
      || name === 'RimEntryDepth' || name === 'RimDepth' || name.startsWith('RimDepth / ') || name === 'EyeReflection_Equirect'
      || name.startsWith('Reflection / ') || name.startsWith('PMREM')
      || name.startsWith('TRAA / ') || name.startsWith('Sharpen / ')) {
      targetBytes += entry.size;
    }
  }
  const pixels = drawingBufferSize ? drawingBufferSize.width * drawingBufferSize.height : depthPixels || colorPixels;
  if (Number.isSafeInteger(pixels) && pixels > 0) {
    for (const entry of resources) {
      if (entry.type === 'textures' && !entry.name.trim()
        && (entry.size === pixels * 4 || entry.size === pixels * 8)) targetBytes += entry.size;
    }
  }
  // A memory-only or partial capture must still charge all unclassified bytes.
  const assetBytes = totalBytes - targetBytes;
  return { assetBytes, assetMB: bytesToMB(assetBytes) };
}

/**
 * Detect duplicate GPU resource allocations (such as repeated named textures from `texture.clone()`).
 */
export function detectDuplicateResources(
  resources: readonly GpuResourceEntry[],
  options?: Pick<CollectLiveVramOptions, 'minUnnamedDuplicateBytes' | 'includeUnnamedTextureDuplicates'>,
): DuplicateResourceFinding[] {
  const minUnnamedBytes = options?.minUnnamedDuplicateBytes ?? 256 * 1024;
  const includeUnnamed = options?.includeUnnamedTextureDuplicates ?? false;
  const groups = new Map<string, { type: string; name: string; size: number; count: number }>();

  for (const entry of resources) {
    if (entry.size <= 0) continue;
    const trimmed = entry.name.trim();
    if (trimmed.length === 0) {
      if (!includeUnnamed || entry.type !== 'textures' || entry.size < minUnnamedBytes) {
        continue;
      }
      const key = `${entry.type}\0<unnamed>\0${entry.size}`;
      const existing = groups.get(key);
      if (existing) existing.count += 1;
      else groups.set(key, { type: entry.type, name: '<unnamed>', size: entry.size, count: 1 });
      continue;
    }
    const key = `${entry.type}\0${trimmed}\0${entry.size}`;
    const existing = groups.get(key);
    if (existing) existing.count += 1;
    else groups.set(key, { type: entry.type, name: trimmed, size: entry.size, count: 1 });
  }

  const findings: DuplicateResourceFinding[] = [];
  for (const group of groups.values()) {
    if (group.count > 1) {
      findings.push({
        type: group.type,
        name: group.name,
        size: group.size,
        occurrences: group.count,
        wastedBytes: (group.count - 1) * group.size,
      });
    }
  }
  findings.sort((a, b) => b.wastedBytes - a.wastedBytes || a.type.localeCompare(b.type) || a.name.localeCompare(b.name));
  return findings;
}

/**
 * Collect a structured live VRAM snapshot from Three.js r188 `renderer.info` (either a live
 * `Info` object with `resources: Set` or a JSON-serialized Playwright payload with `resources: Array`).
 */
export function collectLiveVramSnapshot(
  rendererInfo: RendererInfoLike | null | undefined,
  options: CollectLiveVramOptions = {},
): LiveVramSnapshot & AssetVramUsage {
  const topN = Math.max(0, options.topN ?? 10);
  const rawResources = rendererInfo?.resources ? Array.from(rendererInfo.resources) : [];
  const rawMemory = rendererInfo?.memory ?? null;

  const resources: GpuResourceEntry[] = rawResources.map((item) => ({
    type: typeof item.type === 'string' && item.type.length > 0 ? item.type : 'unknown',
    name: typeof item.name === 'string' ? item.name : '',
    size: nonNegativeInt(item.size),
    creatorCount: Array.isArray(item.creator) ? item.creator.length : 0,
  }));

  const typeCounts = new Map<string, { count: number; bytes: number }>();
  let resourcesTotalBytes = 0;
  for (const entry of resources) {
    resourcesTotalBytes += entry.size;
    const bucket = typeCounts.get(entry.type) ?? { count: 0, bytes: 0 };
    bucket.count += 1;
    bucket.bytes += entry.size;
    typeCounts.set(entry.type, bucket);
  }

  // Reconcile against renderer.info.memory so memory-only snapshots or extra counters
  // (geometries, renderTargets) are always populated consistently.
  const memory: Record<keyof RendererMemoryInfoLike, number> = {
    attributes: 0,
    attributesSize: 0,
    geometries: nonNegativeInt(rawMemory?.geometries),
    indexAttributes: 0,
    indexAttributesSize: 0,
    indirectStorageAttributes: 0,
    indirectStorageAttributesSize: 0,
    programs: 0,
    programsSize: 0,
    readbackBuffers: 0,
    readbackBuffersSize: 0,
    renderTargets: nonNegativeInt(rawMemory?.renderTargets),
    storageAttributes: 0,
    storageAttributesSize: 0,
    textures: 0,
    texturesSize: 0,
    uniformBuffers: 0,
    uniformBuffersSize: 0,
    total: 0,
  };

  for (const type of KNOWN_SIZED_MEMORY_TYPES) {
    const bucket = typeCounts.get(type);
    const sizeKey = `${type}Size` as keyof RendererMemoryInfoLike;
    const memCount = nonNegativeInt(rawMemory?.[type]);
    const memSize = nonNegativeInt(rawMemory?.[sizeKey]);
    const count = bucket ? Math.max(bucket.count, memCount) : memCount;
    const bytes = bucket ? Math.max(bucket.bytes, memSize) : memSize;
    memory[type] = count;
    memory[sizeKey] = bytes;
    if (count > 0 || bytes > 0) {
      typeCounts.set(type, { count, bytes });
    }
  }

  if (memory.renderTargets > 0 && !typeCounts.has('renderTargets')) {
    typeCounts.set('renderTargets', { count: memory.renderTargets, bytes: 0 });
  }
  if (memory.geometries > 0 && !typeCounts.has('geometries')) {
    typeCounts.set('geometries', { count: memory.geometries, bytes: 0 });
  }

  let summedMemorySizes = 0;
  for (const type of KNOWN_SIZED_MEMORY_TYPES) {
    summedMemorySizes += memory[`${type}Size` as keyof RendererMemoryInfoLike];
  }
  const reportedTotal = nonNegativeInt(rawMemory?.total);
  const totalBytes = Math.max(resourcesTotalBytes, reportedTotal, summedMemorySizes);
  memory.total = totalBytes;

  const byType: Record<string, GpuResourceTypeBreakdown> = {};
  for (const [type, { count, bytes }] of Array.from(typeCounts.entries()).sort(([a], [b]) => a.localeCompare(b))) {
    byType[type] = { count, bytes, mb: bytesToMB(bytes) };
  }

  const duplicateResources = detectDuplicateResources(resources, options);
  const largestResources = resources
    .slice()
    .sort((a, b) => b.size - a.size || a.type.localeCompare(b.type) || a.name.localeCompare(b.name))
    .slice(0, topN);

  const resourceCount = resources.length > 0
    ? resources.length
    : KNOWN_SIZED_MEMORY_TYPES.reduce((acc, key) => acc + memory[key], 0);

  return {
    totalBytes,
    totalMB: bytesToMB(totalBytes),
    ...assetUsage(totalBytes, resources, options.drawingBufferSize ?? liveBufferSize(rawResources)),
    resourceCount,
    byType,
    memory,
    resources,
    duplicateResources,
    largestResources,
  };
}

/**
 * Formats a concise plain-ASCII summary of a `LiveVramSnapshot` for logs and assertion failures.
 */
export function formatLiveVramReport(snapshot: LiveVramSnapshot, label?: string): string {
  const prefix = label ? `[${label}] ` : '';
  const typeSummary = Object.entries(snapshot.byType)
    .filter(([, stats]) => stats.count > 0 || stats.bytes > 0)
    .map(([type, stats]) => `${type}=${stats.count} (${formatMB(stats.mb)})`)
    .join(', ');
  const lines = [
    `${prefix}Live GPU VRAM: ${formatMB(snapshot.totalMB)} (${snapshot.totalBytes} B, ${snapshot.resourceCount} resources)`,
  ];
  if (snapshot.assetMB !== undefined) lines.push(`  assets: ${formatMB(snapshot.assetMB)}`);
  if (typeSummary) {
    lines.push(`  breakdown: ${typeSummary}`);
  }
  if (snapshot.duplicateResources.length > 0) {
    const dupSummary = snapshot.duplicateResources
      .slice(0, 5)
      .map((d) => `${d.type}:"${d.name}" x${d.occurrences} (+${formatMB(bytesToMB(d.wastedBytes))})`)
      .join(', ');
    lines.push(`  duplicates: ${dupSummary}`);
  }
  if (snapshot.largestResources.length > 0) {
    const topSummary = snapshot.largestResources
      .slice(0, 5)
      .map((r) => `${r.type}:${r.name || '<unnamed>'}=${formatMB(bytesToMB(r.size))}`)
      .join(', ');
    lines.push(`  largest: ${topSummary}`);
  }
  return lines.join('\n');
}

/**
 * Hard automated assertion gate enforcing Three.js r188 live GPU VRAM ceilings and
 * duplicate texture detection (catching `texture.clone()` VRAM regressions).
 */
export function assertLiveVramBudget(
  snapshot: LiveVramSnapshot,
  options: LiveVramBudgetOptions = {},
): void {
  const maxTotalMB = options.maxTotalMB ?? DEFAULT_PORTRAIT_VRAM_BUDGET_MB;
  const failOnDuplicateTextures = options.failOnDuplicateTextures ?? true;
  const failOnAnyDuplicates = options.failOnAnyDuplicates ?? false;
  const violations: string[] = [];

  if (!Number.isFinite(snapshot.totalMB) || snapshot.totalMB < 0) {
    violations.push(`Invalid live VRAM measurement: ${String(snapshot.totalMB)}`);
  } else if (snapshot.totalMB > maxTotalMB) {
    violations.push(
      `Total GPU VRAM ${formatMB(snapshot.totalMB)} exceeds budget ${formatMB(maxTotalMB)}`,
    );
  }

  if (options.maxAssetMB !== undefined) {
    const assetMB = snapshot.assetMB ?? (snapshot.assetBytes !== undefined
      ? bytesToMB(snapshot.assetBytes) : assetUsage(snapshot.totalBytes, snapshot.resources).assetMB);
    if (!Number.isFinite(options.maxAssetMB) || options.maxAssetMB < 0) {
      violations.push(`Invalid asset VRAM budget: ${String(options.maxAssetMB)}`);
    } else if (!Number.isFinite(assetMB) || assetMB < 0) {
      violations.push(`Invalid asset VRAM measurement: ${String(assetMB)}`);
    } else if (assetMB > options.maxAssetMB) {
      violations.push(`Asset GPU VRAM ${formatMB(assetMB)} exceeds budget ${formatMB(options.maxAssetMB)}`);
    }
  }

  if (options.maxTypeMB) {
    for (const [type, limitMB] of Object.entries(options.maxTypeMB)) {
      const actualMB = snapshot.byType[type]?.mb ?? 0;
      if (actualMB > limitMB) {
        violations.push(
          `GPU resource type "${type}" uses ${formatMB(actualMB)}, exceeding limit ${formatMB(limitMB)}`,
        );
      }
    }
  }

  if (options.maxTextureCount !== undefined) {
    const textureCount = snapshot.byType.textures?.count ?? snapshot.memory.textures;
    if (textureCount > options.maxTextureCount) {
      violations.push(
        `Active GPU textures (${textureCount}) exceeds limit (${options.maxTextureCount})`,
      );
    }
  }

  if (options.maxResourceCount !== undefined && snapshot.resourceCount > options.maxResourceCount) {
    violations.push(
      `Active GPU resources (${snapshot.resourceCount}) exceeds limit (${options.maxResourceCount})`,
    );
  }

  if (failOnAnyDuplicates && snapshot.duplicateResources.length > 0) {
    for (const dup of snapshot.duplicateResources) {
      violations.push(
        `Duplicate GPU resource ${dup.type}:"${dup.name}" allocated ${dup.occurrences}x ` +
          `(+${formatMB(bytesToMB(dup.wastedBytes))} wasted)`,
      );
    }
  } else if (failOnDuplicateTextures) {
    const dupTextures = snapshot.duplicateResources.filter((d) => d.type === 'textures');
    for (const dup of dupTextures) {
      violations.push(
        `Duplicate GPU texture "${dup.name}" allocated ${dup.occurrences}x ` +
          `(+${formatMB(bytesToMB(dup.wastedBytes))} wasted)`,
      );
    }
  }

  if (violations.length > 0) {
    const header = options.label
      ? `Live VRAM budget failed for ${options.label}:`
      : 'Live VRAM budget failed:';
    const detail = violations.map((v, i) => `  ${i + 1}. ${v}`).join('\n');
    throw new VramBudgetError(
      `${header}\n${detail}\n${formatLiveVramReport(snapshot, options.label)}`,
      violations,
    );
  }
}

/**
 * Computes net GPU memory and resource-count deltas between two snapshots (e.g. before/after
 * avatar swaps or Standard <-> Desktop Ultra toggles).
 */
export function diffLiveVramSnapshots(
  before: LiveVramSnapshot,
  after: LiveVramSnapshot,
): LiveVramDiff {
  const deltaBytes = after.totalBytes - before.totalBytes;
  const deltaResourceCount = after.resourceCount - before.resourceCount;
  const allTypes = new Set([...Object.keys(before.byType), ...Object.keys(after.byType)]);
  const byTypeDeltaBytes: Record<string, number> = {};
  for (const type of Array.from(allTypes).sort()) {
    const delta = (after.byType[type]?.bytes ?? 0) - (before.byType[type]?.bytes ?? 0);
    if (delta !== 0) byTypeDeltaBytes[type] = delta;
  }
  return {
    deltaBytes,
    deltaMB: bytesToMB(deltaBytes),
    deltaResourceCount,
    byTypeDeltaBytes,
  };
}

/**
 * Asserts that a swap/toggle/reload cycle did not leak GPU VRAM or tracked resources.
 */
export function assertNoVramLeak(
  before: LiveVramSnapshot,
  after: LiveVramSnapshot,
  options: VramLeakBudgetOptions = {},
): LiveVramDiff {
  const maxGrowthMB = options.maxGrowthMB ?? 0.25;
  const maxResourceGrowth = options.maxResourceGrowth ?? 0;
  const diff = diffLiveVramSnapshots(before, after);
  const violations: string[] = [];

  if (diff.deltaMB > maxGrowthMB) {
    violations.push(
      `GPU VRAM grew by +${formatMB(diff.deltaMB)}, exceeding leak ceiling ${formatMB(maxGrowthMB)}`,
    );
  }
  if (diff.deltaResourceCount > maxResourceGrowth) {
    violations.push(
      `Tracked GPU resources grew by +${diff.deltaResourceCount}, exceeding leak ceiling ${maxResourceGrowth}`,
    );
  }

  if (violations.length > 0) {
    const header = options.label
      ? `GPU VRAM leak detected for ${options.label}:`
      : 'GPU VRAM leak detected:';
    throw new VramBudgetError(`${header}\n  - ${violations.join('\n  - ')}`, violations);
  }
  return diff;
}

/**
 * Hard automated assertion gate for Three.js r188 `THREE.GPUTimer` frame times.
 * Defaults match the portrait M2 Pro ceilings (Standard <= 3.5 ms, Desktop Ultra <= 4.5 ms).
 */
export function assertFrameTimeBudget(
  avgMs: number | null | undefined,
  options: FrameTimeBudgetOptions = {},
): void {
  const tier = options.tier ?? 'standard';
  const maxMs = options.maxMs ?? DEFAULT_FRAME_TIME_BUDGET_MS[tier];
  const prefix = options.label ? `[${options.label}] ` : '';

  if (options.sampleCount !== undefined) {
    const minSamples = options.minSamples ?? 1;
    if (!Number.isFinite(options.sampleCount) || options.sampleCount < minSamples) {
      throw new FrameTimeBudgetError(
        `${prefix}GPUTimer collected ${String(options.sampleCount)} sample(s), fewer than required minimum ${minSamples}`,
        typeof avgMs === 'number' && Number.isFinite(avgMs) ? avgMs : null,
        maxMs,
      );
    }
  }

  if (typeof avgMs !== 'number' || !Number.isFinite(avgMs) || avgMs < 0) {
    throw new FrameTimeBudgetError(
      `${prefix}Missing or invalid GPUTimer average frame time: ${String(avgMs)} (budget <= ${maxMs.toFixed(2)} ms for ${tier})`,
      null,
      maxMs,
    );
  }

  if (avgMs > maxMs) {
    throw new FrameTimeBudgetError(
      `${prefix}Average GPU frame time ${avgMs.toFixed(2)} ms exceeds ${tier} budget ${maxMs.toFixed(2)} ms`,
      avgMs,
      maxMs,
    );
  }

  if (options.maxP95Ms !== undefined) {
    const p95 = options.p95Ms;
    if (typeof p95 !== 'number' || !Number.isFinite(p95) || p95 < 0) {
      throw new FrameTimeBudgetError(
        `${prefix}Missing or invalid GPUTimer p95 frame time: ${String(p95)} (budget <= ${options.maxP95Ms.toFixed(2)} ms)`,
        avgMs,
        options.maxP95Ms,
      );
    }
    if (p95 > options.maxP95Ms) {
      throw new FrameTimeBudgetError(
        `${prefix}P95 GPU frame time ${p95.toFixed(2)} ms exceeds budget ${options.maxP95Ms.toFixed(2)} ms`,
        p95,
        options.maxP95Ms,
      );
    }
  }
}
