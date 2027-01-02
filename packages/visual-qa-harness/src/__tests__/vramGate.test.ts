import { describe, expect, it } from 'vitest';
import {
  BYTES_PER_MB,
  DEFAULT_FRAME_TIME_BUDGET_MS,
  DEFAULT_PORTRAIT_VRAM_BUDGET_MB,
  FrameTimeBudgetError,
  VramBudgetError,
  assertFrameTimeBudget,
  assertLiveVramBudget,
  assertNoVramLeak,
  collectLiveVramSnapshot,
  detectDuplicateResources,
  diffLiveVramSnapshots,
  formatLiveVramReport,
  type RendererInfoLike,
} from '../index.ts';

function mb(value: number): number {
  return Math.round(value * BYTES_PER_MB);
}

describe('vramGate (Three.js r188 renderer.info.resources + GPUTimer)', () => {
  it('collects live VRAM breakdown from a r188 renderer.info Set and memory stats', () => {
    const resources = new Set([
      { type: 'textures', name: 'skin_albedo', size: mb(4.0), creator: [{}] },
      { type: 'textures', name: 'skin_normal', size: mb(4.0), creator: [{}] },
      { type: 'attributes', name: 'position', size: mb(1.5), creator: null },
      { type: 'indexAttributes', name: 'indices', size: mb(0.5), creator: null },
      { type: 'storageAttributes', name: 'micro_strands', size: mb(1.0), creator: [{ computeNode: {} }] },
      { type: 'uniformBuffers', name: 'camera_ubo', size: 1024, creator: null },
    ]);
    const info: RendererInfoLike = {
      resources,
      memory: {
        textures: 2,
        texturesSize: mb(8.0),
        attributes: 1,
        attributesSize: mb(1.5),
        indexAttributes: 1,
        indexAttributesSize: mb(0.5),
        storageAttributes: 1,
        storageAttributesSize: mb(1.0),
        uniformBuffers: 1,
        uniformBuffersSize: 1024,
        renderTargets: 2,
        geometries: 4,
        total: mb(11.0) + 1024,
      },
    };

    const snapshot = collectLiveVramSnapshot(info);
    expect(snapshot.resourceCount).toBe(6);
    expect(snapshot.totalBytes).toBe(mb(11.0) + 1024);
    expect(snapshot.assetBytes).toBe(snapshot.totalBytes);
    expect(snapshot.assetMB).toBe(snapshot.totalMB);
    expect(snapshot.totalMB).toBeCloseTo(11.0 + 1024 / BYTES_PER_MB, 5);
    expect(snapshot.byType.textures).toEqual({ count: 2, bytes: mb(8.0), mb: 8.0 });
    expect(snapshot.byType.storageAttributes).toEqual({ count: 1, bytes: mb(1.0), mb: 1.0 });
    expect(snapshot.byType.renderTargets).toEqual({ count: 2, bytes: 0, mb: 0 });
    expect(snapshot.duplicateResources).toEqual([]);
    expect(snapshot.largestResources[0]?.name).toBe('skin_albedo');
    expect(snapshot.resources[0]?.creatorCount).toBe(1);

    expect(() => assertLiveVramBudget(snapshot, {
      maxTotalMB: DEFAULT_PORTRAIT_VRAM_BUDGET_MB,
      maxTypeMB: { textures: 10.0, storageAttributes: 2.0 },
      maxTextureCount: 16,
    })).not.toThrow();

    const report = formatLiveVramReport(snapshot, 'realistic-female');
    expect(report).toContain('[realistic-female]');
    expect(report).toContain('11.00 MB');
    expect(report).toContain('textures=2');
  });

  it('charges the bust separately from live r188 color, depth, velocity and post attachments', () => {
    const pixels = 720 * 900;
    const tex = (name: string, size: number) => ({ type: 'textures', name, size });
    const assets = [
      tex('skin_normal', mb(4)), tex('hair_blonde_albedo', mb(1.5)),
      tex('', 3940 * 52 * 16), // unnamed face morph array
      tex('velocity_mask', pixels * 4),
      { type: 'attributes', name: 'output', size: pixels * 8 },
      { type: 'storageAttributes', name: 'MicroStrandControls', size: 1024 * 9 * 32 },
    ];
    const targets = [
      tex('', pixels * 8), tex('  ', pixels * 4), tex('Shadow / Depth', mb(4)),
      tex('PMREM_Studio', 4193280), tex('EyeReflection_Equirect', 349184),
      tex('output', pixels * 8), tex('velocity', pixels * 4), tex('Pass / Depth', pixels * 4),
      tex('TRAA / History', pixels * 8), tex('TRAA / Resolve', pixels * 8),
      tex('TRAA / Previous Depth', pixels * 4), tex('Sharpen / Input', pixels * 8),
      tex('Sharpen / Output', pixels * 8), tex('RimEntryDepth', mb(0.25)), tex('RimDepth', mb(1)),
    ];
    const resources = [...assets, ...targets];
    const snapshot = collectLiveVramSnapshot({ resources: new Set(resources) }, { topN: 0 });
    expect(snapshot.totalBytes).toBe(resources.reduce((sum, item) => sum + item.size, 0));
    expect(snapshot.assetBytes).toBe(assets.reduce((sum, item) => sum + item.size, 0));
    expect(snapshot.assetMB).toBe(snapshot.assetBytes / BYTES_PER_MB);
    expect(formatLiveVramReport(snapshot)).toContain(`assets: ${snapshot.assetMB.toFixed(2)} MB`);
    expect(() => assertLiveVramBudget(snapshot, { maxTotalMB: snapshot.totalMB, maxAssetMB: 22 })).not.toThrow();
    expect(() => assertLiveVramBudget(snapshot, { maxAssetMB: 22 })).toThrow('Total GPU VRAM');
    expect(() => assertLiveVramBudget(snapshot, {
      maxAssetMB: snapshot.assetMB - 1 / BYTES_PER_MB, maxTotalMB: 100,
    })).toThrow('Asset GPU VRAM');
  });

  it('keeps named planar reflections in total VRAM and charges static reflection maps as assets', () => {
    const size = 979 * 612 * 8;
    const resources = [
      { type: 'textures', name: 'Reflection / Mirror 1', size },
      { type: 'textures', name: 'Reflection / Floor', size },
      { type: 'textures', name: 'Reflection map', size },
      { type: 'textures', name: '', size },
      { type: 'attributes', name: 'Reflection / Floor', size },
    ];
    const snapshot = collectLiveVramSnapshot({ resources });
    expect(snapshot.totalBytes).toBe(5 * size);
    expect(snapshot.assetBytes).toBe(3 * size);
    expect(snapshot.resourceCount).toBe(resources.length);
    expect(() => assertLiveVramBudget(snapshot, { maxTotalMB: 20, maxAssetMB: 16 })).toThrow('Total GPU VRAM');
  });

  it('uses the live r188 framebuffer on cold Standard frames and charges unknown textures', () => {
    const pixels = 720 * 900;
    const renderTarget = { isPostProcessingRenderTarget: true, width: 720, height: 900 };
    const creator = [{ renderTarget: null }, { renderTarget }];
    const snapshot = collectLiveVramSnapshot({ resources: new Set([
      { type: 'textures', name: '', size: pixels * 4, creator },
      { type: 'textures', name: '', size: pixels * 8, creator },
      { type: 'textures', name: '', size: 3940 * 52 * 16, creator },
      { type: 'textures', name: 'skin_albedo', size: pixels * 8, creator },
    ]) });
    expect(snapshot.assetBytes).toBe(3940 * 52 * 16 + pixels * 8);
    expect(snapshot.totalBytes - snapshot.assetBytes).toBe(pixels * 12);
    expect(JSON.stringify(snapshot)).not.toContain('isPostProcessingRenderTarget');
    const legacy = collectLiveVramSnapshot({ resources: [
      { type: 'textures', size: pixels * 4 }, { type: 'textures', size: pixels * 8 },
      { type: 'textures', name: 'TRAA / Previous Depth', size: pixels * 4 },
      { type: 'textures', name: 'output', size: pixels * 4 },
    ] });
    expect(legacy.assetBytes).toBe(0);
  });

  it('keeps incomplete and unclassified memory charged, including in legacy captures', () => {
    const size = { width: 390, height: 844 };
    const color = size.width * size.height * 8;
    const info = {
      resources: [{ type: 'textures', size: color }, { type: 'textures', name: '', size: color / 2 }],
      memory: { total: mb(22) + color * 1.5 },
    };
    expect(collectLiveVramSnapshot(info).assetBytes).toBe(info.memory.total);
    const snapshot = collectLiveVramSnapshot(info, { drawingBufferSize: size });
    expect(snapshot.assetMB).toBe(22);
    const { assetMB: _assetMB, ...bytesOnly } = snapshot;
    expect(() => assertLiveVramBudget(bytesOnly, { maxTotalMB: 26, maxAssetMB: 22 })).not.toThrow();
    expect(() => assertLiveVramBudget(snapshot, { maxAssetMB: NaN, maxTotalMB: 26 })).toThrow('Invalid asset VRAM budget');
    expect(() => assertLiveVramBudget(snapshot, { maxTotalMB: 26, maxAssetMB: 22 })).not.toThrow();
    const aggregate = collectLiveVramSnapshot({ memory: { texturesSize: mb(22) + 1 } });
    expect(aggregate.assetBytes).toBe(mb(22) + 1);
    const { assetMB, assetBytes, ...legacy } = aggregate;
    expect(() => assertLiveVramBudget(legacy, { maxTotalMB: 40 })).not.toThrow();
    expect(() => assertLiveVramBudget(legacy, { maxTotalMB: 40, maxAssetMB: 22 })).toThrow('Asset GPU VRAM');
    expect(() => assertLiveVramBudget({ ...snapshot, assetMB: NaN }, {
      maxTotalMB: 26, maxAssetMB: 22,
    })).toThrow('Invalid asset VRAM');
  });

  it('reports total, asset and duplicate violations together even for excluded PMREMs', () => {
    const snapshot = collectLiveVramSnapshot({
      resources: [
        { type: 'textures', name: 'skin', size: mb(23) },
        { type: 'textures', name: 'PMREM', size: mb(4) },
        { type: 'textures', name: 'PMREM', size: mb(4) },
      ],
    });
    expect([snapshot.assetMB, snapshot.totalMB]).toEqual([23, 31]);
    try {
      assertLiveVramBudget(snapshot, { maxTotalMB: 30, maxAssetMB: 22 });
      expect.unreachable('Expected a combined budget error');
    } catch (error) {
      expect(error).toBeInstanceOf(VramBudgetError);
      expect((error as VramBudgetError).violations).toEqual([
        expect.stringContaining('Total GPU VRAM 31.00 MB'),
        expect.stringContaining('Asset GPU VRAM 23.00 MB'),
        expect.stringContaining('Duplicate GPU texture "PMREM"'),
      ]);
    }
  });

  it('handles serialized Playwright arrays and detects duplicate textures from texture.clone()', () => {
    const serializedInfo: RendererInfoLike = {
      resources: [
        { type: 'textures', name: 'hair_atlas', size: mb(4.0) },
        { type: 'textures', name: 'hair_atlas', size: mb(4.0) },
        { type: 'attributes', name: 'skin_pos', size: mb(2.0) },
      ],
    };

    const snapshot = collectLiveVramSnapshot(serializedInfo);
    expect(snapshot.totalMB).toBeCloseTo(10.0, 5);
    expect(snapshot.duplicateResources).toEqual([
      {
        type: 'textures',
        name: 'hair_atlas',
        size: mb(4.0),
        occurrences: 2,
        wastedBytes: mb(4.0),
      },
    ]);

    expect(() =>
      assertLiveVramBudget(snapshot, { maxTotalMB: 22.0, label: 'portrait-clone-guard' }),
    ).toThrow(VramBudgetError);

    expect(() =>
      assertLiveVramBudget(snapshot, {
        maxTotalMB: 22.0,
        failOnDuplicateTextures: false,
      }),
    ).not.toThrow();

    // Optional unnamed duplicate detection flags repeated large unnamed textures when enabled.
    const unnamedDups = detectDuplicateResources(
      [
        { type: 'textures', name: '', size: mb(2.0), creatorCount: 0 },
        { type: 'textures', name: '', size: mb(2.0), creatorCount: 0 },
      ],
      { includeUnnamedTextureDuplicates: true },
    );
    expect(unnamedDups).toHaveLength(1);
    expect(unnamedDups[0]?.wastedBytes).toBe(mb(2.0));
  });

  it('fails hard when total VRAM, per-type budget, or texture count exceeds limits', () => {
    const overBudget = collectLiveVramSnapshot({
      resources: [
        { type: 'textures', name: 'atlas_a', size: mb(14.0) },
        { type: 'textures', name: 'atlas_b', size: mb(10.5) },
      ],
    });

    try {
      assertLiveVramBudget(overBudget, {
        maxTotalMB: 22.0,
        maxTypeMB: { textures: 16.0 },
        maxTextureCount: 1,
        label: 'bust-vram',
      });
      expect.unreachable('Expected VramBudgetError');
    } catch (err) {
      expect(err).toBeInstanceOf(VramBudgetError);
      const vramErr = err as VramBudgetError;
      expect(vramErr.violations).toHaveLength(3);
      expect(vramErr.message).toContain('24.50 MB');
      expect(vramErr.message).toContain('22.00 MB');
      expect(vramErr.message).toContain('bust-vram');
    }
  });

  it('computes VRAM diffs and flags leaks across swap/toggle cycles', () => {
    const before = collectLiveVramSnapshot({
      resources: [
        { type: 'textures', name: 'skin', size: mb(4.0) },
        { type: 'attributes', name: 'mesh', size: mb(1.0) },
      ],
    });
    const cleanAfter = collectLiveVramSnapshot({
      resources: [
        { type: 'textures', name: 'skin', size: mb(4.0) },
        { type: 'attributes', name: 'mesh', size: mb(1.0) },
      ],
    });
    const leakedAfter = collectLiveVramSnapshot({
      resources: [
        { type: 'textures', name: 'skin', size: mb(4.0) },
        { type: 'textures', name: 'orphaned_rt', size: mb(2.0) },
        { type: 'attributes', name: 'mesh', size: mb(1.0) },
      ],
    });

    const zeroDiff = diffLiveVramSnapshots(before, cleanAfter);
    expect(zeroDiff.deltaBytes).toBe(0);
    expect(zeroDiff.deltaResourceCount).toBe(0);
    expect(() => assertNoVramLeak(before, cleanAfter)).not.toThrow();

    expect(() => assertNoVramLeak(before, leakedAfter, { label: 'ultra-toggle' })).toThrow(VramBudgetError);
  });

  it('enforces THREE.GPUTimer frame time ceilings for Standard (3.5 ms) and Desktop Ultra (4.5 ms)', () => {
    expect(DEFAULT_FRAME_TIME_BUDGET_MS).toEqual({ standard: 3.5, ultra: 4.5 });

    expect(() => assertFrameTimeBudget(2.8, { tier: 'standard', sampleCount: 30 })).not.toThrow();
    expect(() => assertFrameTimeBudget(4.2, { tier: 'ultra', p95Ms: 5.1, maxP95Ms: 6.0 })).not.toThrow();

    expect(() => assertFrameTimeBudget(3.8, { tier: 'standard', label: 'portrait-std' })).toThrow(
      FrameTimeBudgetError,
    );
    expect(() => assertFrameTimeBudget(4.8, { tier: 'ultra' })).toThrow(FrameTimeBudgetError);
    expect(() => assertFrameTimeBudget(null, { tier: 'standard' })).toThrow(FrameTimeBudgetError);
    expect(() => assertFrameTimeBudget(2.0, { tier: 'standard', sampleCount: 0, minSamples: 10 })).toThrow(
      FrameTimeBudgetError,
    );
    expect(() => assertFrameTimeBudget(3.0, { tier: 'ultra', p95Ms: 7.5, maxP95Ms: 6.0 })).toThrow(
      FrameTimeBudgetError,
    );
  });
});
