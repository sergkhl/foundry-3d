/**
 * Canonical pattern matching WebGPU, Dawn, WGSL, THREE.TSL, NodeMaterial, validation,
 * pipeline, depth-stencil, and device-lost console errors and warnings.
 */
export declare const GPU_TROUBLE_PATTERN: RegExp;
export type GpuTroubleKind = 'console' | 'pageerror' | 'gpu-error' | 'device-lost';
export type GpuTroubleLevel = 'error' | 'warning';
export interface GpuTroubleEntry {
    readonly kind: GpuTroubleKind;
    readonly level: GpuTroubleLevel;
    readonly message: string;
    readonly label?: string;
    readonly timestampMs: number;
    readonly matchedPattern: boolean;
}
export interface GpuTroubleTrackerOptions {
    /** Override the canonical GPU_TROUBLE_PATTERN matcher. */
    pattern?: RegExp;
    /** Optional allowlist patterns; matching messages are ignored. */
    ignorePatterns?: readonly RegExp[];
    /** When true, also capture non-GPU console errors (warnings still require pattern match). Default: false. */
    captureAllConsoleErrors?: boolean;
    /** Custom clock in ms (defaults to Date.now). */
    now?: () => number;
}
export interface ConsoleMessageLike {
    type(): string;
    text(): string;
}
export interface ConsolePageLike {
    on(event: 'console', listener: (message: ConsoleMessageLike) => void): unknown;
    on(event: 'pageerror', listener: (error: unknown) => void): unknown;
    off?(event: 'console', listener: (message: ConsoleMessageLike) => void): unknown;
    off?(event: 'pageerror', listener: (error: unknown) => void): unknown;
}
export interface RendererErrorTargetLike {
    onDeviceLost?: (info: unknown) => void;
    onError?: (error: unknown) => void;
    backend?: unknown;
}
export declare class GpuTroubleAssertionError extends Error {
    readonly entries: readonly GpuTroubleEntry[];
    constructor(message: string, entries: readonly GpuTroubleEntry[]);
}
export interface GpuTroubleTracker {
    /** Returns a readonly snapshot of all collected trouble entries. */
    entries(): readonly GpuTroubleEntry[];
    /** Current number of collected trouble entries. */
    readonly count: number;
    /** True when at least one trouble entry has been captured. */
    hasTrouble(): boolean;
    /** Inspects a console error or warning and records it if it matches GPU_TROUBLE_PATTERN. */
    recordConsole(level: string, message: string, label?: string): boolean;
    /** Records an uncaught page error. */
    recordPageError(error: unknown, label?: string): boolean;
    /** Records an uncaptured WebGPU / renderer error. */
    recordGpuError(error: unknown, label?: string): boolean;
    /** Records a WebGPU device-lost event. */
    recordDeviceLost(info: unknown, label?: string): boolean;
    /** Attaches console and pageerror listeners to a Playwright-compatible page. Returns a detach function. */
    attachPage(page: ConsolePageLike, label?: string): () => void;
    /** Hooks renderer.onDeviceLost, renderer.onError, and device uncapturederror. Returns a detach function. */
    attachRenderer(renderer: RendererErrorTargetLike, label?: string): () => void;
    /** Clears and returns all collected entries. */
    clear(): GpuTroubleEntry[];
    /** Formats collected entries into a concise plain-ASCII report. */
    formatReport(context?: string): string;
    /** Throws GpuTroubleAssertionError if any trouble entries have been recorded. */
    assertNoGpuTrouble(context?: string): void;
}
/**
 * Tests whether a console or error string matches the canonical GPU trouble pattern.
 */
export declare function isGpuTroubleText(text: string, pattern?: RegExp): boolean;
/**
 * Creates a structured tracker for WebGPU / Dawn / WGSL / TSL / NodeMaterial console errors,
 * page errors, renderer errors, and device-lost events, with `assertNoGpuTrouble()` verification.
 */
export declare function createGpuTroubleTracker(options?: GpuTroubleTrackerOptions): GpuTroubleTracker;
