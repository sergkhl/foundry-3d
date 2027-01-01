import { describe, expect, it, vi } from 'vitest';
import {
  HalfFloatType,
  OrthographicCamera,
  PerspectiveCamera,
  RenderTarget,
  Scene,
  type WebGPURenderer,
} from 'three/webgpu';
import { mrt, output, pass, uniform, velocity } from 'three/tsl';
import {
  compileFor,
  createDesktopUltraRcasNode,
  createDesktopUltraTraaNode,
  createForwardScenePass,
  createGpuTroubleTracker,
  DEFAULT_DESKTOP_ULTRA_RCAS_DENOISE,
  DEFAULT_DESKTOP_ULTRA_RCAS_SHARPNESS,
  DEFAULT_DESKTOP_ULTRA_TRAA_TUNING,
  DEFAULT_HAIR_ALPHA_CUTOFF,
  getGpuQueue,
  GPU_TROUBLE_PATTERN,
  GpuDone,
  GpuTroubleAssertionError,
  HAIR_QUALITY_TIERS,
  hasVelocityMrt,
  isActualWebGPU,
  isGpuTroubleText,
  quickYields,
  releaseTraaDepthHistory,
  resolveHairAlphaMode,
  waitForGpuDone,
  type ConsoleMessageLike,
  type ConsolePageLike,
  type RendererErrorTargetLike,
  type YieldScope,
} from '../index.ts';

interface CompileRecord {
  target: RenderTarget | null;
  depth: boolean;
  stencil: boolean;
  targetScene?: unknown;
}

function createFakeRenderer(options: {
  withQueue?: boolean;
  isWebGPU?: boolean;
  samples?: number;
} = {}) {
  const compiles: CompileRecord[] = [];
  const pendingCompiles: Array<() => void> = [];
  const pendingQueueWaits: Array<() => void> = [];
  let currentTarget: RenderTarget | null = null;
  let currentMrt: unknown = null;
  let renderCount = 0;

  const queue = options.withQueue
    ? {
        onSubmittedWorkDone: vi.fn(
          () =>
            new Promise<void>((resolve) => {
              pendingQueueWaits.push(resolve);
            }),
        ),
      }
    : undefined;

  const renderer = {
    depth: true,
    stencil: false,
    samples: options.samples ?? 4,
    contextNode: null,
    backend: {
      isWebGPUBackend: options.isWebGPU ?? true,
      device: queue ? { queue } : undefined,
    },
    setRenderTarget(target: RenderTarget | null) {
      currentTarget = target;
    },
    getRenderTarget: () => currentTarget,
    setMRT(nextMrt: unknown) {
      currentMrt = nextMrt;
    },
    getMRT: () => currentMrt,
    getDrawingBufferSize: (v: { set(x: number, y: number): unknown }) => v.set(640, 360),
    getOutputBufferType: () => HalfFloatType,
    render: vi.fn(() => {
      renderCount += 1;
    }),
    compileAsync: vi.fn((_scene: unknown, _camera: unknown, targetScene?: unknown) => {
      compiles.push({
        target: currentTarget,
        depth: renderer.depth,
        stencil: renderer.stencil,
        ...(targetScene !== undefined ? { targetScene } : {}),
      });
      return new Promise<void>((resolve) => pendingCompiles.push(resolve));
    }),
  };

  return {
    renderer: renderer as unknown as WebGPURenderer,
    compiles,
    queue,
    getCurrentTarget: () => currentTarget,
    getRenderCount: () => renderCount,
    finishCompiles: () => pendingCompiles.splice(0).forEach((resolve) => resolve()),
    finishQueue: () => pendingQueueWaits.splice(0).forEach((resolve) => resolve()),
  };
}

const settleMacrotask = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

describe('safariCompile', () => {
  it('installs a FIFO MessageChannel yield shim when scheduler.yield() is absent', async () => {
    const scope: YieldScope = {};
    expect(quickYields(scope)).toBe(true);
    expect(typeof scope.scheduler?.yield).toBe('function');

    const order: number[] = [];
    const promises = [1, 2, 3].map((n) => scope.scheduler!.yield!().then(() => order.push(n)));
    await Promise.all(promises);
    expect(order).toEqual([1, 2, 3]);
  });

  it('preserves native scheduler.yield() and sibling scheduler methods', () => {
    const nativeYield = () => Promise.resolve();
    const chromium: YieldScope = { scheduler: { yield: nativeYield } };
    expect(quickYields(chromium)).toBe(false);
    expect(chromium.scheduler?.yield).toBe(nativeYield);

    const postTask = () => 'ok';
    const safariLike: YieldScope = { scheduler: { postTask } };
    expect(quickYields(safariLike)).toBe(true);
    expect(safariLike.scheduler?.postTask).toBe(postTask);
    expect(typeof safariLike.scheduler?.yield).toBe('function');
  });

  it('compileFor installs quickYields and compiles against RenderTarget depth/stencil then restores previous target', async () => {
    const fake = createFakeRenderer();
    const yieldScope: YieldScope = {};
    const prevTarget = new RenderTarget(2, 2);
    fake.renderer.setRenderTarget(prevTarget);

    const lightTarget = new RenderTarget(1, 1, { depthBuffer: false, stencilBuffer: true });
    const compilePromise = compileFor(fake.renderer, new Scene(), new OrthographicCamera(), {
      target: lightTarget,
      yieldScope,
    });

    expect(typeof yieldScope.scheduler?.yield).toBe('function');
    expect(fake.compiles).toEqual([{ target: lightTarget, depth: false, stencil: true }]);
    // Renderer depth/stencil flags are restored immediately once compileAsync starts.
    expect(fake.renderer.depth).toBe(true);
    expect(fake.renderer.stencil).toBe(false);

    await settleMacrotask();
    expect(fake.getCurrentTarget()).toBe(lightTarget);

    fake.finishCompiles();
    await compilePromise;
    expect(fake.getCurrentTarget()).toBe(prevTarget);

    prevTarget.dispose();
    lightTarget.dispose();
  });

  it('compileFor also accepts a RenderTarget directly as the 4th argument and optionally waits for GPU', async () => {
    const fake = createFakeRenderer({ withQueue: true });
    const target = new RenderTarget(4, 4, { depthBuffer: true, stencilBuffer: false });

    const directPromise = compileFor(fake.renderer, new Scene(), new PerspectiveCamera(), target);
    expect(fake.compiles[0]).toEqual({ target, depth: true, stencil: false });
    fake.finishCompiles();
    await directPromise;
    expect(fake.getCurrentTarget()).toBeNull();

    let settled = false;
    const withGpuPromise = compileFor(fake.renderer, new Scene(), new PerspectiveCamera(), {
      waitForGpu: true,
      installQuickYields: false,
    }).then(() => {
      settled = true;
    });
    fake.finishCompiles();
    await settleMacrotask();
    expect(settled).toBe(false);
    expect(fake.queue?.onSubmittedWorkDone).toHaveBeenCalledTimes(1);

    fake.finishQueue();
    await withGpuPromise;
    expect(settled).toBe(true);

    target.dispose();
  });

  it('compileFor restores depth, stencil, and previous RenderTarget when compileAsync throws synchronously or rejects', async () => {
    const prevTarget = new RenderTarget(2, 2);
    const target = new RenderTarget(2, 2, { depthBuffer: false, stencilBuffer: true });

    let bound: RenderTarget | null = prevTarget;
    const syncThrowRenderer = {
      depth: true,
      stencil: false,
      setRenderTarget(next: RenderTarget | null) {
        bound = next;
      },
      getRenderTarget: () => bound,
      compileAsync() {
        throw new Error('sync shader failure');
      },
    } as unknown as WebGPURenderer;

    await expect(
      compileFor(syncThrowRenderer, new Scene(), new PerspectiveCamera(), {
        target,
        installQuickYields: false,
      }),
    ).rejects.toThrow('sync shader failure');
    expect(syncThrowRenderer.depth).toBe(true);
    expect(syncThrowRenderer.stencil).toBe(false);
    expect(bound).toBe(prevTarget);

    const asyncRejectRenderer = {
      depth: true,
      stencil: false,
      setRenderTarget(next: RenderTarget | null) {
        bound = next;
      },
      getRenderTarget: () => bound,
      compileAsync: () => Promise.reject(new Error('async pipeline failure')),
    } as unknown as WebGPURenderer;

    await expect(
      compileFor(asyncRejectRenderer, new Scene(), new PerspectiveCamera(), {
        target,
        installQuickYields: false,
      }),
    ).rejects.toThrow('async pipeline failure');
    expect(asyncRejectRenderer.depth).toBe(true);
    expect(asyncRejectRenderer.stencil).toBe(false);
    expect(bound).toBe(prevTarget);

    prevTarget.dispose();
    target.dispose();
  });

  it('detects actual WebGPU backend and extracts GPUQueue safely', () => {
    const realGpu = createFakeRenderer({ withQueue: true, isWebGPU: true });
    const fallbackWebGl = createFakeRenderer({ withQueue: false, isWebGPU: false });

    expect(isActualWebGPU(realGpu.renderer)).toBe(true);
    expect(getGpuQueue(realGpu.renderer)).toBe(realGpu.queue);

    expect(isActualWebGPU(fallbackWebGl.renderer)).toBe(false);
    expect(getGpuQueue(fallbackWebGl.renderer)).toBeNull();
    expect(getGpuQueue(null)).toBeNull();
  });

  it('waitForGpuDone awaits onSubmittedWorkDone, supports timeout, and falls back gracefully without queue', async () => {
    const noQueue = createFakeRenderer({ withQueue: false });
    const fallbackResult = await waitForGpuDone(noQueue.renderer);
    expect(fallbackResult).toEqual({ usedWebGpuQueue: false, elapsedMs: 0, timedOut: false });

    let clock = 100;
    const withQueue = createFakeRenderer({ withQueue: true });
    const waitPromise = waitForGpuDone(withQueue.renderer, { now: () => clock });
    clock = 108.5;
    withQueue.finishQueue();
    const okResult = await waitPromise;
    expect(okResult).toEqual({ usedWebGpuQueue: true, elapsedMs: 8.5, timedOut: false });

    const stalled = createFakeRenderer({ withQueue: true });
    const timedOutResult = await waitForGpuDone(stalled.renderer, { timeoutMs: 15 });
    expect(timedOutResult.usedWebGpuQueue).toBe(true);
    expect(timedOutResult.timedOut).toBe(true);
  });

  it('GpuDone tracks single-flight onSubmittedWorkDone timing and falls back gracefully without a queue', async () => {
    let clock = 50;
    const withQueue = createFakeRenderer({ withQueue: true });
    const done = new GpuDone(withQueue.renderer, { now: () => clock });
    expect(done.supported).toBe(true);
    expect(done.ms).toBeNull();

    const p1 = done.sample(50);
    expect(done.pending).toBe(true);
    // Second call while pending must not queue another onSubmittedWorkDone().
    const p2 = done.sample(52);
    expect(withQueue.queue?.onSubmittedWorkDone).toHaveBeenCalledTimes(1);
    expect(await p2).toBeNull();

    clock = 57.25;
    withQueue.finishQueue();
    expect(await p1).toBe(7.25);
    expect(done.ms).toBe(7.25);
    expect(done.sampleCount).toBe(1);
    expect(done.pending).toBe(false);

    done.reset();
    expect(done.ms).toBeNull();
    expect(done.sampleCount).toBe(0);
    done.dispose();

    let fallbackClock = 10;
    const noQueue = createFakeRenderer({ withQueue: false });
    const fallbackDone = new GpuDone(noQueue.renderer, { now: () => fallbackClock });
    expect(fallbackDone.supported).toBe(false);
    fallbackClock = 12.5;
    expect(await fallbackDone.sample(10)).toBe(2.5);
    expect(fallbackDone.sampleCount).toBe(1);
  });
});

describe('gpuTrouble', () => {
  it('GPU_TROUBLE_PATTERN matches WebGPU, Dawn, WGSL, TSL, NodeMaterial, validation, and device-lost messages', () => {
    const troubleMessages = [
      'THREE.WebGPURenderer: failed to initialize adapter',
      'Dawn: Tint failed to parse shader',
      'WGSL compilation error at line 18',
      'THREE.TSL: invalid node cast vec4 -> float',
      'THREE.NodeMaterial: shader build failed',
      'THREE.NodeBuilder: unresolved attribute skinIndex',
      'GPUValidationError: Attachment format mismatch',
      'GPUOutOfMemoryError: failed to create GPUBuffer',
      '[Invalid RenderPipeline] is invalid',
      'Depth-stencil format mismatch on render pipeline',
      'Uncaptured WebGPU validation error in pass',
      'Graphics device was lost (reason: destroyed)',
      'device-lost callback fired',
      'Failed to compile shader module',
    ];

    for (const msg of troubleMessages) {
      expect(GPU_TROUBLE_PATTERN.test(msg), msg).toBe(true);
      expect(isGpuTroubleText(msg), msg).toBe(true);
    }

    const benignMessages = [
      'Loaded character GLB in 84 ms',
      'AudioContext was not allowed to start',
      '404 Not Found: /favicon.ico',
      'User updated hair tint palette',
      'Network connection lost; retrying websocket',
    ];

    for (const msg of benignMessages) {
      expect(GPU_TROUBLE_PATTERN.test(msg), msg).toBe(false);
      expect(isGpuTroubleText(msg), msg).toBe(false);
    }
  });

  it('createGpuTroubleTracker records console, pageerror, gpu-error, and device-lost entries and asserts cleanly', () => {
    let t = 1000;
    const tracker = createGpuTroubleTracker({
      now: () => (t += 10),
      ignorePatterns: [/known-harmless-dawn-probe/i],
    });

    expect(tracker.hasTrouble()).toBe(false);
    expect(() => tracker.assertNoGpuTrouble('clean-boot')).not.toThrow();

    // Non-error/warning levels and non-matching warnings are ignored.
    expect(tracker.recordConsole('log', 'WebGPU ready')).toBe(false);
    expect(tracker.recordConsole('warning', 'AudioContext suspended')).toBe(false);
    expect(tracker.recordConsole('error', 'Dawn: known-harmless-dawn-probe')).toBe(false);
    expect(tracker.count).toBe(0);

    // Matching console error/warning + pageerror + gpu-error + device-lost are recorded.
    expect(tracker.recordConsole('warning', 'THREE.TSL: fallback tangent used', 'hair')).toBe(true);
    expect(tracker.recordPageError(new Error('TypeError: cannot read morphTargetDictionary'), 'boot')).toBe(true);
    expect(tracker.recordGpuError({ message: 'GPUValidationError: invalid bind group' }, 'pass')).toBe(true);
    expect(tracker.recordDeviceLost({ reason: 'destroyed', message: 'Device was lost' }, 'renderer')).toBe(true);

    expect(tracker.count).toBe(4);
    expect(tracker.hasTrouble()).toBe(true);
    expect(tracker.entries().map((e) => e.kind)).toEqual(['console', 'pageerror', 'gpu-error', 'device-lost']);

    let caught: unknown = null;
    try {
      tracker.assertNoGpuTrouble('avatar-scene');
    } catch (error) {
      caught = error;
    }
    expect(caught).toBeInstanceOf(GpuTroubleAssertionError);
    const err = caught as GpuTroubleAssertionError;
    expect(err.entries).toHaveLength(4);
    expect(err.message).toContain('avatar-scene');
    expect(err.message).toContain('THREE.TSL');
    expect(err.message).toContain('GPUValidationError');

    const cleared = tracker.clear();
    expect(cleared).toHaveLength(4);
    expect(tracker.count).toBe(0);
    expect(() => tracker.assertNoGpuTrouble('after-clear')).not.toThrow();
  });

  it('attaches to Playwright-like pages and Three.js renderer callbacks with clean detach', () => {
    const tracker = createGpuTroubleTracker();

    const listeners: Record<string, Array<(...args: unknown[]) => void>> = {
      console: [],
      pageerror: [],
    };
    const fakePage: ConsolePageLike = {
      on(event, listener) {
        listeners[event]!.push(listener as (...args: unknown[]) => void);
      },
      off(event, listener) {
        const list = listeners[event]!;
        const idx = list.indexOf(listener as (...args: unknown[]) => void);
        if (idx >= 0) list.splice(idx, 1);
      },
    };

    const detachPage = tracker.attachPage(fakePage, 'frame-01');
    const msg: ConsoleMessageLike = {
      type: () => 'error',
      text: () => '[Invalid RenderPipeline] color target mismatch',
    };
    listeners.console!.forEach((fn) => fn(msg));
    listeners.pageerror!.forEach((fn) => fn(new Error('Uncaught WGSL error')));
    expect(tracker.count).toBe(2);

    detachPage();
    listeners.console!.forEach((fn) => fn(msg));
    expect(tracker.count).toBe(2);

    const prevOnLost = vi.fn();
    const prevOnError = vi.fn();
    const deviceListeners: Array<(ev: unknown) => void> = [];
    const fakeRenderer: RendererErrorTargetLike = {
      onDeviceLost: prevOnLost,
      onError: prevOnError,
      backend: {
        device: {
          addEventListener(_event: 'uncapturederror', fn: (ev: unknown) => void) {
            deviceListeners.push(fn);
          },
          removeEventListener(_event: 'uncapturederror', fn: (ev: unknown) => void) {
            const idx = deviceListeners.indexOf(fn);
            if (idx >= 0) deviceListeners.splice(idx, 1);
          },
        },
      },
    };

    const detachRenderer = tracker.attachRenderer(fakeRenderer, 'gpu');
    fakeRenderer.onDeviceLost?.({ reason: 'unknown', message: 'Adapter reset' });
    fakeRenderer.onError?.({ message: 'WebGPU uncaptured validation error' });
    deviceListeners.forEach((fn) => fn({ error: new Error('GPUInternalError: command failure') }));

    expect(prevOnLost).toHaveBeenCalledTimes(1);
    expect(prevOnError).toHaveBeenCalledTimes(1);
    expect(tracker.count).toBe(5);

    detachRenderer();
    expect(fakeRenderer.onDeviceLost).toBe(prevOnLost);
    expect(fakeRenderer.onError).toBe(prevOnError);
    expect(deviceListeners).toHaveLength(0);
  });
});

describe('forwardScenePass', () => {
  it('creates a minimal single-target forward pass with depth and zero MRT overhead by default', async () => {
    const scene = new Scene();
    const camera = new PerspectiveCamera(45, 16 / 9, 0.1, 100);
    const forward = createForwardScenePass(scene, camera, {
      resolutionScale: 0.75,
      name: 'ForwardOpaque',
    });

    expect(forward.scenePass.isPassNode).toBe(true);
    expect(forward.scenePass.name).toBe('ForwardOpaque');
    expect(forward.scenePass.getMRT()).toBeNull();
    expect(forward.colorNode).toBeDefined();
    expect(forward.depthNode).not.toBeNull();
    expect(forward.emissiveNode).toBeNull();
    expect(forward.velocityNode).toBeNull();
    expect(forward.hasEmissive).toBe(false);
    expect(forward.hasVelocity).toBe(false);
    expect(forward.getResolutionScale()).toBe(0.75);

    // Safe sizing clamps degenerate zero/negative sizes to >= 1.
    forward.setSize(1280, 720);
    expect(forward.scenePass.renderTarget.width).toBe(960);
    expect(forward.scenePass.renderTarget.height).toBe(540);

    forward.setResolutionScale(1);
    forward.setSize(0, -10);
    expect(forward.scenePass.renderTarget.width).toBe(1);
    expect(forward.scenePass.renderTarget.height).toBe(1);

    // Direct forward bypass (future stereo XR compositor compatibility) runs zero post-processing.
    const fake = createFakeRenderer();
    forward.renderDirect(fake.renderer);
    expect(fake.getRenderCount()).toBe(1);

    // Precompile installs quickYields() and compiles scenePass cleanly.
    const yieldScope: YieldScope = {};
    const compilePromise = forward.compileAsync(fake.renderer, { yieldScope });
    expect(typeof yieldScope.scheduler?.yield).toBe('function');
    fake.finishCompiles();
    await compilePromise;
    expect(fake.compiles).toHaveLength(1);

    // Dispose is idempotent and turns subsequent calls into safe no-ops.
    expect(forward.disposed).toBe(false);
    forward.dispose();
    expect(forward.disposed).toBe(true);
    expect(() => forward.dispose()).not.toThrow();
    forward.setSize(800, 600);
    forward.renderDirect(fake.renderer);
    expect(fake.getRenderCount()).toBe(1);
  });

  it('attaches emissive and velocity MRT targets only when enabled and supports depthBuffer=false', () => {
    const scene = new Scene();
    const camera = new PerspectiveCamera();

    const withBoth = createForwardScenePass(scene, camera, {
      emissive: true,
      velocity: true,
      samples: 0,
    });
    expect(withBoth.hasEmissive).toBe(true);
    expect(withBoth.hasVelocity).toBe(true);
    expect(withBoth.emissiveNode).not.toBeNull();
    expect(withBoth.velocityNode).not.toBeNull();
    expect(withBoth.scenePass.getMRT()?.has('output')).toBe(true);
    expect(withBoth.scenePass.getMRT()?.has('emissive')).toBe(true);
    expect(withBoth.scenePass.getMRT()?.has('velocity')).toBe(true);
    expect(withBoth.scenePass.renderTarget.textures.map((t) => t.name)).toEqual([
      'output',
      'emissive',
      'velocity',
    ]);
    withBoth.dispose();

    const noDepth = createForwardScenePass(scene, camera, { depthBuffer: false });
    expect(noDepth.depthNode).toBeNull();
    expect(noDepth.scenePass.renderTarget.depthTexture).toBeNull();
    noDepth.dispose();
  });

  it('rejects non-positive resolutionScale values', () => {
    const scene = new Scene();
    const camera = new PerspectiveCamera();
    expect(() => createForwardScenePass(scene, camera, { resolutionScale: 0 })).toThrow(RangeError);
    expect(() => createForwardScenePass(scene, camera, { resolutionScale: -1 })).toThrow(RangeError);
  });
});

describe('hairQuality', () => {
  it('exposes the 4 canonical hair quality tiers and default 0.38 mask cutoff', () => {
    expect(HAIR_QUALITY_TIERS).toEqual(['mobile', 'standard', 'ultra', 'film16spp']);
    expect(DEFAULT_HAIR_ALPHA_CUTOFF).toBe(0.38);
  });

  it('resolves opaque, mask (0.38), and alphaHash modes accurately across all tiers and flags', () => {
    // Sculpted anime hair and explicit opaque fallback -> 'opaque'
    expect(resolveHairAlphaMode({ tier: 'mobile', geometryStyle: 'sculpted' })).toEqual({
      tier: 'mobile',
      alphaMode: 'opaque',
      alphaCutoff: 0,
      alphaHash: false,
      doubleSide: false,
      useTraa: false,
      requiresVelocityMrt: false,
      disableMsaa: false,
    });
    expect(resolveHairAlphaMode({ tier: 'mobile', opaqueFallback: true }).alphaMode).toBe('opaque');
    expect(resolveHairAlphaMode({ tier: 'standard', geometryStyle: 'sculpted' }).alphaMode).toBe('opaque');

    // Standard & Mobile hybrid V-cambered hair cards -> 'mask' with alphaCutoff 0.38
    expect(resolveHairAlphaMode({ tier: 'standard' })).toEqual({
      tier: 'standard',
      alphaMode: 'mask',
      alphaCutoff: 0.38,
      alphaHash: false,
      doubleSide: true,
      useTraa: false,
      requiresVelocityMrt: false,
      disableMsaa: false,
    });
    expect(resolveHairAlphaMode({ tier: 'mobile' })).toMatchObject({
      alphaMode: 'mask',
      alphaCutoff: 0.38,
      useTraa: false,
    });

    // TRAA is NEVER enabled on mobile or standard, even if enableTraa is mistakenly passed.
    expect(resolveHairAlphaMode({ tier: 'mobile', enableTraa: true })).toMatchObject({
      alphaMode: 'mask',
      alphaCutoff: 0.38,
      useTraa: false,
      requiresVelocityMrt: false,
      disableMsaa: false,
    });
    expect(resolveHairAlphaMode({ tier: 'standard', enableTraa: true })).toMatchObject({
      alphaMode: 'mask',
      alphaCutoff: 0.38,
      useTraa: false,
      requiresVelocityMrt: false,
    });

    // Desktop Ultra without opt-in TRAA stays clean mask; opt-in Ultra TRAA switches to alphaHash + TRAA.
    expect(resolveHairAlphaMode({ tier: 'ultra' })).toMatchObject({
      alphaMode: 'mask',
      alphaCutoff: 0.38,
      useTraa: false,
    });
    expect(resolveHairAlphaMode({ tier: 'ultra', enableTraa: true })).toEqual({
      tier: 'ultra',
      alphaMode: 'alphaHash',
      alphaCutoff: 0,
      alphaHash: true,
      doubleSide: true,
      useTraa: true,
      requiresVelocityMrt: true,
      disableMsaa: true,
    });

    // Offline 16spp film exports -> 'alphaHash' without real-time TRAA.
    expect(resolveHairAlphaMode({ tier: 'film16spp' })).toEqual({
      tier: 'film16spp',
      alphaMode: 'alphaHash',
      alphaCutoff: 0,
      alphaHash: true,
      doubleSide: true,
      useTraa: false,
      requiresVelocityMrt: false,
      disableMsaa: false,
    });
    expect(resolveHairAlphaMode({ tier: 'standard', isFilmExport: true })).toMatchObject({
      alphaMode: 'alphaHash',
      alphaHash: true,
      useTraa: false,
    });
  });

  it('bypasses TRAA and RCAS before touching the input unless Desktop Ultra is selected', () => {
    const camera = new PerspectiveCamera();
    const forward = createForwardScenePass(new Scene(), camera, { velocity: true, samples: 4 });
    const source = createDesktopUltraTraaNode(forward, camera, { tier: 'ultra' })!;
    const readTexture = vi.spyOn(source, 'getTextureNode');
    const rawPass = pass(new Scene(), camera, { samples: 4 });
    rawPass.setMRT(mrt({ output, velocity }));
    const readMrt = vi.spyOn(rawPass, 'getMRT');

    for (const options of [
      undefined,
      {},
      { enabled: true },
      { tier: 'mobile' },
      { tier: 'standard' },
      { tier: 'film16spp' },
      { tier: 'ultra', isMobile: true },
      { tier: 'ultra', enabled: false },
    ] as const) {
      expect(createDesktopUltraTraaNode(rawPass, camera, options)).toBeNull();
      expect(createDesktopUltraRcasNode(source, options)).toBeNull();
    }
    expect(readMrt).not.toHaveBeenCalled();
    expect(readTexture).not.toHaveBeenCalled();
    expect(rawPass.options.samples).toBe(4);
    expect(createDesktopUltraRcasNode(null, { tier: 'ultra' })).toBeNull();
    rawPass.dispose();
    source.dispose();
    forward.dispose();
  });

  it('applies the Desktop Ultra motion defaults to stock TRAA and preserves partial overrides', () => {
    expect(DEFAULT_DESKTOP_ULTRA_TRAA_TUNING).toEqual({
      depthThreshold: 0.0005,
      edgeDepthDiff: 0.001,
      maxVelocityLength: 48,
      useSubpixelCorrection: true,
    });
    const camera = new PerspectiveCamera();
    const forward = createForwardScenePass(new Scene(), camera, { velocity: true });
    const defaults = createDesktopUltraTraaNode(forward, camera, { tier: 'ultra' })!;
    expect(defaults).toMatchObject(DEFAULT_DESKTOP_ULTRA_TRAA_TUNING);
    expect(defaults.beautyNode).toBe(forward.colorNode);
    expect(defaults.depthNode).toBe(forward.depthNode);
    expect(defaults.velocityNode).toBe(forward.velocityNode);

    const custom = createDesktopUltraTraaNode(forward.scenePass, camera, {
      tier: 'ultra',
      depthThreshold: 0,
      useSubpixelCorrection: false,
    })!;
    expect(custom).toMatchObject({
      ...DEFAULT_DESKTOP_ULTRA_TRAA_TUNING,
      depthThreshold: 0,
      useSubpixelCorrection: false,
    });
    expect(defaults).toMatchObject(DEFAULT_DESKTOP_ULTRA_TRAA_TUNING);
    custom.dispose();
    defaults.dispose();
    forward.dispose();
  });

  it('uses the TRAA resolve texture directly for denoised RCAS at Standard FSR1 strength', () => {
    expect(DEFAULT_DESKTOP_ULTRA_RCAS_DENOISE).toBe(true);
    expect(DEFAULT_DESKTOP_ULTRA_RCAS_SHARPNESS).toBe(0.2);
    const camera = new PerspectiveCamera();
    const forward = createForwardScenePass(new Scene(), camera, { velocity: true });
    const traa = createDesktopUltraTraaNode(forward, camera, { tier: 'ultra' })!;
    const rcas = createDesktopUltraRcasNode(traa, { tier: 'ultra' })!;
    expect(rcas.isSharpenNode).toBe(true);
    expect(rcas.textureNode).toBe(traa.getTextureNode());
    expect(rcas.sharpness).toMatchObject({ value: DEFAULT_DESKTOP_ULTRA_RCAS_SHARPNESS });
    expect(rcas.denoise).toMatchObject({ value: DEFAULT_DESKTOP_ULTRA_RCAS_DENOISE });
    rcas.setSize(320, 180);
    expect(rcas.getTextureNode().value).toMatchObject({ width: 320, height: 180 });
    rcas.dispose();
    traa.dispose();
    forward.dispose();
  });

  it('retains the live sharpness uniform when switching presets on one TRAA resolve', () => {
    const camera = new PerspectiveCamera();
    const forward = createForwardScenePass(new Scene(), camera, { velocity: true });
    const traa = createDesktopUltraTraaNode(forward, camera, { tier: 'ultra' })!;
    const sharpness = uniform(DEFAULT_DESKTOP_ULTRA_RCAS_SHARPNESS);
    const rcas = createDesktopUltraRcasNode(traa, { tier: 'ultra', sharpness })!;
    expect([...rcas.sharpness.getChildren()]).toContain(sharpness);
    sharpness.value = 1.2;
    expect(rcas.textureNode).toBe(traa.getTextureNode());
    expect(rcas.denoise).toMatchObject({ value: true });
    rcas.dispose();
    traa.dispose();
    forward.dispose();
  });

  it.each([
    [-1, 0], [0, 0], [0.75, 0.75], [2, 2], [3, 2],
    [NaN, DEFAULT_DESKTOP_ULTRA_RCAS_SHARPNESS],
    [Infinity, DEFAULT_DESKTOP_ULTRA_RCAS_SHARPNESS],
  ])('clamps RCAS sharpness %s to %s and honors disabled denoise', (sharpness, expected) => {
    const camera = new PerspectiveCamera();
    const forward = createForwardScenePass(new Scene(), camera, { velocity: true });
    const traa = createDesktopUltraTraaNode(forward, camera, { tier: 'ultra' })!;
    const texture = traa.getTextureNode();
    const rcas = createDesktopUltraRcasNode(texture, {
      tier: 'ultra', isMobile: false, enabled: true, sharpness, denoise: false,
    })!;
    expect(rcas.textureNode).toBe(texture);
    expect(rcas.sharpness).toMatchObject({ value: expected });
    expect(rcas.denoise).toMatchObject({ value: false });
    rcas.dispose();
    traa.dispose();
    forward.dispose();
  });

  it('wraps Three.js 0.187.0 TRAANode only with a live velocity MRT and depth buffer', () => {
    const scene = new Scene();
    const camera = new PerspectiveCamera(45, 16 / 9, 0.1, 100);

    // Without velocity MRT -> returns null.
    const noVelocity = createForwardScenePass(scene, camera, { velocity: false });
    expect(hasVelocityMrt(noVelocity)).toBe(false);
    expect(createDesktopUltraTraaNode(noVelocity, camera, { tier: 'ultra' })).toBeNull();
    noVelocity.dispose();

    // Without depth buffer -> returns null even when velocity MRT is enabled.
    const noDepth = createForwardScenePass(scene, camera, { velocity: true, depthBuffer: false });
    expect(hasVelocityMrt(noDepth)).toBe(true);
    expect(createDesktopUltraTraaNode(noDepth, camera, { tier: 'ultra' })).toBeNull();
    expect(createDesktopUltraTraaNode(noDepth.scenePass, camera, { tier: 'ultra' })).toBeNull();
    noDepth.dispose();

    // With velocity MRT on ForwardScenePassHandle -> enforces samples=0 and builds real TRAANode.
    const withVelocity = createForwardScenePass(scene, camera, { velocity: true, samples: 4 });
    expect(hasVelocityMrt(withVelocity)).toBe(true);

    // Opt-in Desktop Ultra succeeds and disables MSAA on the pass.
    const traaNode = createDesktopUltraTraaNode(withVelocity, camera, {
      tier: 'ultra',
      depthThreshold: 0.0008,
      edgeDepthDiff: 0.002,
      maxVelocityLength: 96,
      useSubpixelCorrection: false,
    });
    expect(traaNode).not.toBeNull();
    expect(traaNode!.isTRAANode).toBe(true);
    expect(traaNode!.depthThreshold).toBe(0.0008);
    expect(traaNode!.edgeDepthDiff).toBe(0.002);
    expect(traaNode!.maxVelocityLength).toBe(96);
    expect(traaNode!.useSubpixelCorrection).toBe(false);
    expect(traaNode!.getTextureNode()).toBeDefined();
    expect(withVelocity.scenePass.options.samples).toBe(0);
    expect(withVelocity.scenePass.renderTarget.samples).toBe(0);

    traaNode!.setSize(1920, 1080);
    traaNode!.dispose();
    withVelocity.dispose();

    // Disposed pass returns null cleanly.
    expect(createDesktopUltraTraaNode(withVelocity, camera, { tier: 'ultra' })).toBeNull();

    // Raw Three.js PassNode with velocity MRT also works directly.
    const rawPass = pass(scene, camera);
    expect(hasVelocityMrt(rawPass)).toBe(false);
    expect(createDesktopUltraTraaNode(rawPass, camera, { tier: 'ultra' })).toBeNull();

    rawPass.setMRT(mrt({ output, velocity }));
    expect(hasVelocityMrt(rawPass)).toBe(true);
    const rawTraa = createDesktopUltraTraaNode(rawPass, camera, { tier: 'ultra' });
    expect(rawTraa).not.toBeNull();
    expect(rawTraa!.isTRAANode).toBe(true);
    expect(rawTraa).toMatchObject(DEFAULT_DESKTOP_ULTRA_TRAA_TUNING);
    expect(rawPass.renderTarget.samples).toBe(0);

    rawTraa!.dispose();
    rawPass.dispose();
  });

  it('releaseTraaDepthHistory safely shrinks and disposes r188 TRAA previous-depth history targets', () => {
    expect(() => releaseTraaDepthHistory(null)).not.toThrow();
    expect(() => releaseTraaDepthHistory(undefined)).not.toThrow();
    expect(() => releaseTraaDepthHistory({})).not.toThrow();
    expect(() => releaseTraaDepthHistory({ _reprojection: {} })).not.toThrow();

    const setSize = vi.fn();
    const disposeDepthTexture = vi.fn();
    const disposeTarget = vi.fn();
    const fakeTraa = {
      _reprojection: {
        _previousDepthRenderTarget: {
          setSize,
          dispose: disposeTarget,
          depthTexture: { dispose: disposeDepthTexture },
        },
      },
    };
    releaseTraaDepthHistory(fakeTraa);
    expect(setSize).toHaveBeenCalledWith(1, 1);
    expect(disposeDepthTexture).toHaveBeenCalledTimes(1);
    expect(disposeTarget).toHaveBeenCalledTimes(1);

    // Works cleanly on a real Three.js TRAANode as well.
    const scene = new Scene();
    const camera = new PerspectiveCamera();
    const forward = createForwardScenePass(scene, camera, { velocity: true });
    const realTraa = createDesktopUltraTraaNode(forward, camera, { tier: 'ultra' })!;
    expect(() => releaseTraaDepthHistory(realTraa)).not.toThrow();
    realTraa.dispose();
    forward.dispose();
  });
});
