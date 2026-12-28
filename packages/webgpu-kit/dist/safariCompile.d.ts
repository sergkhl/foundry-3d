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
/**
 * Checks whether a Three.js renderer is actually backed by WebGPU rather than
 * Three.js's WebGL fallback (where `isWebGPURenderer` can still be true).
 */
export declare function isActualWebGPU(renderer: WebGpuRendererLike | null | undefined): boolean;
/**
 * Extracts the WebGPU GPUQueue from a Three.js WebGPURenderer backend when available.
 */
export declare function getGpuQueue(renderer: WebGpuRendererLike | null | undefined): GpuQueueLike | null;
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
export declare function quickYields(scope?: YieldScope): boolean;
/**
 * Precompiles shaders for `scene` as viewed by `camera` with the Safari `quickYields()` guard.
 *
 * When an offscreen `RenderTarget` is supplied (either via `options.target` or directly as the
 * 4th argument), temporarily binds the target and applies its `depthBuffer` / `stencilBuffer`
 * flags while `renderer.compileAsync()` initializes so WebGPU pipelines match the target
 * attachments rather than the default canvas, then restores `depth`, `stencil`, and the
 * previous render target safely.
 */
export declare function compileFor(renderer: WebGPURenderer, scene: Object3D, camera: Camera, options?: CompileForOptions | RenderTarget | null): Promise<void>;
/**
 * Awaits `device.queue.onSubmittedWorkDone()` on a WebGPU renderer with graceful fallback
 * when no WebGPU queue is present (for example in unit tests or before `renderer.init()`).
 */
export declare function waitForGpuDone(renderer: WebGpuRendererLike | null | undefined, options?: WaitForGpuDoneOptions): Promise<GpuDoneWaitResult>;
/**
 * Zero-overhead GPU frame completion tracker backed by `device.queue.onSubmittedWorkDone()`.
 *
 * Avoids WebGPU timestamp queries (which add frame overhead on Safari / iOS) by polling at
 * most one `onSubmittedWorkDone()` promise at a time from a frame's submit timestamp.
 * Gracefully degrades to measuring elapsed wall time when no WebGPU queue is available.
 */
export declare class GpuDone {
    /** Most recently completed submit-to-done duration in milliseconds, or null before the first sample. */
    ms: number | null;
    /** Count of completed samples. */
    sampleCount: number;
    /** True when the renderer exposed `device.queue.onSubmittedWorkDone()`. */
    readonly supported: boolean;
    private asking;
    private disposed;
    private readonly queue;
    private readonly now;
    constructor(renderer: WebGpuRendererLike | null | undefined, options?: GpuDoneOptions);
    /** True while an `onSubmittedWorkDone()` probe is currently in flight. */
    get pending(): boolean;
    /**
     * Starts a completion measurement from `firstMs` (defaults to `now()`).
     * If a probe is already in flight, returns the previous `ms` value without queueing a second probe.
     */
    sample(firstMs?: number): Promise<number | null>;
    reset(): void;
    dispose(): void;
}
