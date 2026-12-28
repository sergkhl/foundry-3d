import type { Camera, Object3D, RenderTarget, Scene, WebGPURenderer } from 'three/webgpu';

export interface YieldScheduler {
  yield?: () => Promise<void>;
  postTask?: unknown;
}

export interface YieldScope {
  scheduler?: YieldScheduler;
}

export interface GpuQueueLike {
  onSubmittedWorkDone(): Promise<undefined | void>;
}

export interface WebGpuBackendLike {
  isWebGPUBackend?: boolean;
  device?: {
    queue?: GpuQueueLike;
  };
}

export interface WebGpuRendererLike {
  backend?: unknown;
}

export interface CompileForOptions {
  /** Optional offscreen RenderTarget whose depth/stencil attachments should be matched while compiling. */
  target?: RenderTarget | null;
  /** Optional target scene forwarded as the third argument to renderer.compileAsync(). */
  targetScene?: Scene | null;
  /** Optional progress callback forwarded to renderer.compileAsync(). */
  onProgress?: ((event: ProgressEvent) => void) | null;
  /** Install the Safari quickYields() scheduler shim before compiling (default: true). */
  installQuickYields?: boolean;
  /** Global-like scope passed to quickYields() when installQuickYields is true (default: globalThis). */
  yieldScope?: YieldScope;
  /** Wait for device.queue.onSubmittedWorkDone() after compileAsync() resolves (default: false). */
  waitForGpu?: boolean;
  /** Optional timeout in ms when waitForGpu is true. */
  waitForGpuTimeoutMs?: number;
}

export interface WaitForGpuDoneOptions {
  /** Optional timeout in milliseconds; resolves with timedOut=true if the queue does not settle in time. */
  timeoutMs?: number;
  /** Custom high-resolution clock in ms (defaults to performance.now). */
  now?: () => number;
}

export interface GpuDoneWaitResult {
  /** True when device.queue.onSubmittedWorkDone() was present and awaited. */
  readonly usedWebGpuQueue: boolean;
  /** Wall-clock wait duration in milliseconds. */
  readonly elapsedMs: number;
  /** True when timeoutMs elapsed before onSubmittedWorkDone() resolved. */
  readonly timedOut: boolean;
}

export interface GpuDoneOptions {
  /** Custom high-resolution clock in ms (defaults to performance.now). */
  now?: () => number;
}

interface RefableMessagePort extends MessagePort {
  ref?: () => void;
  unref?: () => void;
}

function defaultNow(): number {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

function isRenderTargetArg(value: unknown): value is RenderTarget {
  return (
    typeof value === 'object' &&
    value !== null &&
    'isRenderTarget' in value &&
    (value as { isRenderTarget?: unknown }).isRenderTarget === true
  );
}

/**
 * Checks whether a Three.js renderer is actually backed by WebGPU rather than
 * Three.js's WebGL fallback (where `isWebGPURenderer` can still be true).
 */
export function isActualWebGPU(renderer: WebGpuRendererLike | null | undefined): boolean {
  const backend = renderer?.backend as WebGpuBackendLike | undefined;
  return backend?.isWebGPUBackend === true;
}

/**
 * Extracts the WebGPU GPUQueue from a Three.js WebGPURenderer backend when available.
 */
export function getGpuQueue(renderer: WebGpuRendererLike | null | undefined): GpuQueueLike | null {
  const backend = renderer?.backend as WebGpuBackendLike | undefined;
  const queue = backend?.device?.queue;
  if (queue && typeof queue.onSubmittedWorkDone === 'function') {
    return queue;
  }
  return null;
}

/**
 * Installs a tight MessageChannel macrotask shim for `scheduler.yield()` on browsers
 * that do not provide it (notably Safari / WebKit).
 *
 * Three.js `compileAsync()` yields between shader compilation steps via `scheduler.yield()`,
 * falling back to frame waits or clamped `setTimeout` (4 ms clamping) when unavailable.
 * Replacing that fallback with a MessageChannel macrotask yield cuts Safari WebGPU shader
 * warm-up from ~30.3 s down to ~1.7 s while keeping input and frames responsive.
 *
 * Leaves an existing native `scheduler.yield()` untouched and preserves any other
 * properties on `scope.scheduler` (such as `postTask`).
 *
 * @returns `true` if the shim was installed, or `false` if `scheduler.yield` already existed.
 */
export function quickYields(scope: YieldScope = globalThis as YieldScope): boolean {
  if (typeof scope.scheduler?.yield === 'function') {
    return false;
  }

  let yieldToPage: () => Promise<void>;

  if (typeof MessageChannel === 'function') {
    const channel = new MessageChannel();
    const port1 = channel.port1 as RefableMessagePort;
    const port2 = channel.port2 as RefableMessagePort;
    // Avoid keeping Node.js event loops alive while no yield is in flight.
    port1.unref?.();
    port2.unref?.();
    const waiting: Array<() => void> = [];
    port1.onmessage = () => {
      const resolve = waiting.shift();
      if (waiting.length === 0) {
        port1.unref?.();
      }
      resolve?.();
    };
    yieldToPage = (): Promise<void> =>
      new Promise<void>((resolve) => {
        if (waiting.length === 0) {
          port1.ref?.();
        }
        waiting.push(resolve);
        channel.port2.postMessage(null);
      });
  } else {
    yieldToPage = (): Promise<void> =>
      new Promise<void>((resolve) => {
        setTimeout(resolve, 0);
      });
  }

  if (scope.scheduler) {
    scope.scheduler.yield = yieldToPage;
  } else {
    scope.scheduler = { yield: yieldToPage };
  }

  return true;
}

/**
 * Precompiles shaders for `scene` as viewed by `camera` with the Safari `quickYields()` guard.
 *
 * When an offscreen `RenderTarget` is supplied (either via `options.target` or directly as the
 * 4th argument), temporarily binds the target and applies its `depthBuffer` / `stencilBuffer`
 * flags while `renderer.compileAsync()` initializes so WebGPU pipelines match the target
 * attachments rather than the default canvas, then restores `depth`, `stencil`, and the
 * previous render target safely.
 */
export async function compileFor(
  renderer: WebGPURenderer,
  scene: Object3D,
  camera: Camera,
  options?: CompileForOptions | RenderTarget | null,
): Promise<void> {
  const opts: CompileForOptions = isRenderTargetArg(options) ? { target: options } : (options ?? {});

  if (opts.installQuickYields !== false) {
    quickYields(opts.yieldScope);
  }

  const invokeCompile = (): Promise<void> => {
    if (opts.onProgress !== undefined) {
      return renderer.compileAsync(scene, camera, opts.targetScene ?? null, opts.onProgress);
    }
    if (opts.targetScene !== undefined) {
      return renderer.compileAsync(scene, camera, opts.targetScene);
    }
    return renderer.compileAsync(scene, camera);
  };

  const target = opts.target ?? null;

  if (target !== null) {
    const previousTarget = typeof renderer.getRenderTarget === 'function' ? renderer.getRenderTarget() : null;
    const { depth, stencil } = renderer;
    renderer.setRenderTarget(target);
    renderer.depth = target.depthBuffer;
    renderer.stencil = target.stencilBuffer;

    try {
      let compiled: Promise<void>;
      try {
        compiled = invokeCompile();
      } finally {
        renderer.depth = depth;
        renderer.stencil = stencil;
      }
      await compiled;
    } finally {
      renderer.setRenderTarget(previousTarget);
    }
  } else {
    await invokeCompile();
  }

  if (opts.waitForGpu === true) {
    await waitForGpuDone(renderer, { timeoutMs: opts.waitForGpuTimeoutMs });
  }
}

/**
 * Awaits `device.queue.onSubmittedWorkDone()` on a WebGPU renderer with graceful fallback
 * when no WebGPU queue is present (for example in unit tests or before `renderer.init()`).
 */
export async function waitForGpuDone(
  renderer: WebGpuRendererLike | null | undefined,
  options: WaitForGpuDoneOptions = {},
): Promise<GpuDoneWaitResult> {
  const now = options.now ?? defaultNow;
  const queue = getGpuQueue(renderer);
  if (!queue) {
    return { usedWebGpuQueue: false, elapsedMs: 0, timedOut: false };
  }

  const startMs = now();
  const timeoutMs = options.timeoutMs;

  if (typeof timeoutMs === 'number' && Number.isFinite(timeoutMs) && timeoutMs > 0) {
    let timer: ReturnType<typeof setTimeout> | undefined;
    let timedOut = false;
    try {
      await Promise.race([
        queue.onSubmittedWorkDone(),
        new Promise<void>((resolve) => {
          timer = setTimeout(() => {
            timedOut = true;
            resolve();
          }, timeoutMs);
        }),
      ]);
    } finally {
      if (timer !== undefined) {
        clearTimeout(timer);
      }
    }
    return {
      usedWebGpuQueue: true,
      elapsedMs: Math.max(0, now() - startMs),
      timedOut,
    };
  }

  await queue.onSubmittedWorkDone();
  return {
    usedWebGpuQueue: true,
    elapsedMs: Math.max(0, now() - startMs),
    timedOut: false,
  };
}

/**
 * Zero-overhead GPU frame completion tracker backed by `device.queue.onSubmittedWorkDone()`.
 *
 * Avoids WebGPU timestamp queries (which add frame overhead on Safari / iOS) by polling at
 * most one `onSubmittedWorkDone()` promise at a time from a frame's submit timestamp.
 * Gracefully degrades to measuring elapsed wall time when no WebGPU queue is available.
 */
export class GpuDone {
  /** Most recently completed submit-to-done duration in milliseconds, or null before the first sample. */
  ms: number | null = null;
  /** Count of completed samples. */
  sampleCount = 0;
  /** True when the renderer exposed `device.queue.onSubmittedWorkDone()`. */
  readonly supported: boolean;

  private asking = false;
  private disposed = false;
  private readonly queue: GpuQueueLike | null;
  private readonly now: () => number;

  constructor(renderer: WebGpuRendererLike | null | undefined, options: GpuDoneOptions = {}) {
    this.queue = getGpuQueue(renderer);
    this.supported = this.queue !== null;
    this.now = options.now ?? defaultNow;
  }

  /** True while an `onSubmittedWorkDone()` probe is currently in flight. */
  get pending(): boolean {
    return this.asking;
  }

  /**
   * Starts a completion measurement from `firstMs` (defaults to `now()`).
   * If a probe is already in flight, returns the previous `ms` value without queueing a second probe.
   */
  sample(firstMs: number = this.now()): Promise<number | null> {
    if (this.disposed || this.asking) {
      return Promise.resolve(this.ms);
    }

    if (!this.queue) {
      this.ms = Math.max(0, this.now() - firstMs);
      this.sampleCount += 1;
      return Promise.resolve(this.ms);
    }

    this.asking = true;
    return this.queue
      .onSubmittedWorkDone()
      .then(() => {
        if (!this.disposed) {
          this.ms = Math.max(0, this.now() - firstMs);
          this.sampleCount += 1;
        }
        return this.ms;
      })
      .catch(() => this.ms)
      .finally(() => {
        this.asking = false;
      });
  }

  reset(): void {
    this.ms = null;
    this.sampleCount = 0;
  }

  dispose(): void {
    this.disposed = true;
  }
}
