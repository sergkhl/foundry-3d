/**
 * Matches WebGPU, Dawn, WGSL, pipeline, depth-stencil, and Three.js TSL/NodeMaterial
 * errors and warnings surfaced on browser console channels.
 */
export declare const GPU_TROUBLE_REGEX: RegExp;
/**
 * Matches known software rasterizers / fallback WebGPU adapters that must be
 * rejected during hardware Metal verification.
 */
export declare const SOFTWARE_ADAPTER_REGEX: RegExp;
/**
 * Standard Chromium flags for headless or headed WebGPU hardware verification.
 */
export declare const DEFAULT_WEBGPU_CHROMIUM_ARGS: readonly ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'];
export declare class SandboxBrowserError extends Error {
    constructor(message: string);
}
export declare class WebGpuAdapterError extends Error {
    constructor(message: string);
}
export interface FindCachedChromiumOptions {
    platform?: NodeJS.Platform;
    arch?: string;
    env?: NodeJS.ProcessEnv;
    homeDir?: string;
}
export interface WebGpuAdapterInfo {
    vendor?: string;
    architecture?: string;
    device?: string;
    description?: string;
    isFallbackAdapter?: boolean;
    /** Optional legacy alias used by probe wrappers (for example verify-webgpu.mjs). */
    fallback?: boolean;
    /** Optional CDP SystemInfo glRenderer or Dawn backend string. */
    backend?: string;
    /** Optional CDP SystemInfo dawnInfo lines. */
    dawnInfo?: readonly string[];
}
export interface AssertMetalAdapterOptions {
    /** Require Apple GPU vendor/description (default: true). */
    requireAppleVendor?: boolean;
    /** Require Metal in architecture, description, backend, or dawnInfo (default: true). */
    requireMetalBackend?: boolean;
}
export interface ValidatedMetalAdapterInfo {
    vendor: string;
    architecture: string;
    device: string;
    description: string;
    isFallbackAdapter: false;
    backend: string;
}
export interface PlaywrightConsoleMessageLike {
    type(): string;
    text(): string;
}
export interface PlaywrightPageLike {
    on(event: 'console', listener: (message: PlaywrightConsoleMessageLike) => void): unknown;
    on(event: 'pageerror', listener: (error: Error) => void): unknown;
    off?(event: 'console', listener: (message: PlaywrightConsoleMessageLike) => void): unknown;
    off?(event: 'pageerror', listener: (error: Error) => void): unknown;
}
export interface AttachGpuTroubleOptions {
    /** Optional prefix label (for example viewport or shot name) formatted as `${label}: ${text}`. */
    label?: string;
    /** Custom trouble detection regex (defaults to `GPU_TROUBLE_REGEX`). */
    pattern?: RegExp;
    /** Also capture unhandled `pageerror` events into `errors` (default: true). */
    capturePageErrors?: boolean;
    /** Capture all `console.error` messages even if they do not match `pattern` (default: false). */
    captureAllConsoleErrors?: boolean;
    /** Optional callback fired whenever an error entry is pushed. */
    onTrouble?: (entry: string) => void;
}
/**
 * Returns true when running inside a macOS sandbox (for example Codex seatbelt)
 * where Chromium cannot register its Mach port or initialize Metal WebGPU.
 */
export declare function isSandboxedForBrowser(env?: NodeJS.ProcessEnv, platform?: NodeJS.Platform): boolean;
/**
 * Fails fast when a macOS sandbox (`CODEX_SANDBOX`) is active so browser WebGPU
 * runs never silently fall back or crash waiting on Mach port registration.
 */
export declare function assertNotSandboxedForBrowser(env?: NodeJS.ProcessEnv, platform?: NodeJS.Platform): void;
/**
 * Resolves the default Playwright browser cache directory for the target platform.
 */
export declare function getDefaultPlaywrightCacheDir(options?: Pick<FindCachedChromiumOptions, 'platform' | 'env' | 'homeDir'>): string;
/**
 * Locates the newest installed full `ms-playwright/chromium-<rev>` binary
 * (ARM64 or x64 on macOS, plus Linux/Windows paths), ignoring incomplete
 * entries and `chromium_headless_shell-*`.
 */
export declare function findCachedChromiumExecutable(cacheDir?: string, options?: FindCachedChromiumOptions): Promise<string>;
/**
 * Asserts that a probed WebGPU adapter is a real hardware Apple Metal adapter:
 * - rejects missing/null adapters
 * - asserts `isFallbackAdapter === false`
 * - rejects SwiftShader, llvmpipe, WARP, and software adapters
 * - verifies Apple vendor and Metal backend by default
 */
export declare function assertRealMetalWebGpuAdapter(adapterInfo: WebGpuAdapterInfo | null | undefined, options?: AssertMetalAdapterOptions): ValidatedMetalAdapterInfo;
/**
 * Attaches Playwright console and pageerror listeners to trap WebGPU, Dawn, WGSL,
 * render-pipeline, depth-stencil, and Three.js TSL/NodeMaterial trouble.
 * Returns a cleanup callback that detaches both listeners when `page.off` is available.
 */
export declare function attachGpuTroubleListeners(page: PlaywrightPageLike, errors: string[], options?: AttachGpuTroubleOptions): () => void;
