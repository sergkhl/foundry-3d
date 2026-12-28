/**
 * Canonical pattern matching WebGPU, Dawn, WGSL, THREE.TSL, NodeMaterial, validation,
 * pipeline, depth-stencil, and device-lost console errors and warnings.
 */
export const GPU_TROUBLE_PATTERN =
  /WebGPU|\bDawn\b|\bWGSL\b|THREE\.TSL|\bTSL\b|NodeMaterial|NodeBuilder|GPU(?:ValidationError|OutOfMemoryError|InternalError|PipelineError|UncapturedError|DeviceLost\w*|Device|Adapter|Queue|Buffer|Texture|ShaderModule|BindGroup\w*|CommandEncoder|CommandBuffer|RenderPass\w*|ComputePass\w*|RenderPipeline|ComputePipeline)|\b(?:render|compute)\s?pipeline\b|depth-?stencil|\[Invalid\s|validation\s+error|uncaptured\s+(?:gpu\s+)?error|device\s*(?:was\s*)?lost|device-lost|shader\s+module/i;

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

interface UncapturedErrorDeviceLike {
  addEventListener?(event: 'uncapturederror', listener: (event: unknown) => void): void;
  removeEventListener?(event: 'uncapturederror', listener: (event: unknown) => void): void;
}

export interface RendererErrorTargetLike {
  onDeviceLost?: (info: unknown) => void;
  onError?: (error: unknown) => void;
  backend?: unknown;
}

export class GpuTroubleAssertionError extends Error {
  readonly entries: readonly GpuTroubleEntry[];

  constructor(message: string, entries: readonly GpuTroubleEntry[]) {
    super(message);
    this.name = 'GpuTroubleAssertionError';
    this.entries = entries;
  }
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

function testRegexSafe(regex: RegExp, text: string): boolean {
  if (regex.global || regex.sticky) {
    regex.lastIndex = 0;
  }
  return regex.test(text);
}

/**
 * Tests whether a console or error string matches the canonical GPU trouble pattern.
 */
export function isGpuTroubleText(text: string, pattern: RegExp = GPU_TROUBLE_PATTERN): boolean {
  return testRegexSafe(pattern, text);
}

function extractMessage(value: unknown): string {
  if (typeof value === 'string') return value;
  if (value instanceof Error) return value.message || value.name;
  if (typeof value === 'object' && value !== null) {
    const obj = value as { error?: unknown; message?: unknown; reason?: unknown };
    if (obj.error !== undefined && obj.error !== value) {
      return extractMessage(obj.error);
    }
    const reason = typeof obj.reason === 'string' && obj.reason.trim() ? obj.reason.trim() : '';
    const message = typeof obj.message === 'string' && obj.message.trim() ? obj.message.trim() : '';
    if (reason && message && !message.includes(reason)) {
      return `${reason}: ${message}`;
    }
    if (message) return message;
    if (reason) return reason;
  }
  return String(value);
}

function normalizeConsoleLevel(level: string): GpuTroubleLevel | null {
  const lower = level.toLowerCase();
  if (lower === 'error') return 'error';
  if (lower === 'warning' || lower === 'warn') return 'warning';
  return null;
}

/**
 * Creates a structured tracker for WebGPU / Dawn / WGSL / TSL / NodeMaterial console errors,
 * page errors, renderer errors, and device-lost events, with `assertNoGpuTrouble()` verification.
 */
export function createGpuTroubleTracker(options: GpuTroubleTrackerOptions = {}): GpuTroubleTracker {
  const pattern = options.pattern ?? GPU_TROUBLE_PATTERN;
  const ignorePatterns = options.ignorePatterns ?? [];
  const captureAllConsoleErrors = options.captureAllConsoleErrors ?? false;
  const now = options.now ?? (() => Date.now());
  const collected: GpuTroubleEntry[] = [];

  const isIgnored = (message: string): boolean => ignorePatterns.some((re) => testRegexSafe(re, message));

  const pushEntry = (
    kind: GpuTroubleKind,
    level: GpuTroubleLevel,
    message: string,
    matchedPattern: boolean,
    label?: string,
  ): boolean => {
    if (isIgnored(message)) {
      return false;
    }
    collected.push({
      kind,
      level,
      message,
      ...(label !== undefined ? { label } : {}),
      timestampMs: now(),
      matchedPattern,
    });
    return true;
  };

  const recordConsole = (level: string, message: string, label?: string): boolean => {
    const normalized = normalizeConsoleLevel(level);
    if (!normalized) return false;
    const matched = testRegexSafe(pattern, message);
    if (!matched && !(captureAllConsoleErrors && normalized === 'error')) {
      return false;
    }
    return pushEntry('console', normalized, message, matched, label);
  };

  const recordPageError = (error: unknown, label?: string): boolean => {
    const message = extractMessage(error);
    return pushEntry('pageerror', 'error', message, testRegexSafe(pattern, message), label);
  };

  const recordGpuError = (error: unknown, label?: string): boolean => {
    const message = extractMessage(error);
    return pushEntry('gpu-error', 'error', message, testRegexSafe(pattern, message), label);
  };

  const recordDeviceLost = (info: unknown, label?: string): boolean => {
    const raw = extractMessage(info);
    const message = /device/i.test(raw) ? raw : `WebGPU device lost: ${raw}`;
    return pushEntry('device-lost', 'error', message, testRegexSafe(pattern, message), label);
  };

  const attachPage = (page: ConsolePageLike, label?: string): (() => void) => {
    const onConsole = (msg: ConsoleMessageLike) => {
      recordConsole(msg.type(), msg.text(), label);
    };
    const onPageError = (err: unknown) => {
      recordPageError(err, label);
    };
    page.on('console', onConsole);
    page.on('pageerror', onPageError);
    return () => {
      page.off?.('console', onConsole);
      page.off?.('pageerror', onPageError);
    };
  };

  const attachRenderer = (renderer: RendererErrorTargetLike, label?: string): (() => void) => {
    const prevOnDeviceLost = renderer.onDeviceLost;
    const prevOnError = renderer.onError;

    const wrappedOnDeviceLost = (info: unknown) => {
      recordDeviceLost(info, label);
      prevOnDeviceLost?.(info);
    };
    const wrappedOnError = (err: unknown) => {
      recordGpuError(err, label);
      prevOnError?.(err);
    };

    renderer.onDeviceLost = wrappedOnDeviceLost;
    renderer.onError = wrappedOnError;

    const backend = renderer.backend as { device?: UncapturedErrorDeviceLike } | undefined;
    const device = backend?.device;
    const onUncapturedError = (event: unknown) => {
      recordGpuError(event, label);
    };
    device?.addEventListener?.('uncapturederror', onUncapturedError);

    return () => {
      if (renderer.onDeviceLost === wrappedOnDeviceLost) {
        renderer.onDeviceLost = prevOnDeviceLost;
      }
      if (renderer.onError === wrappedOnError) {
        renderer.onError = prevOnError;
      }
      device?.removeEventListener?.('uncapturederror', onUncapturedError);
    };
  };

  const formatReport = (context?: string): string => {
    const header = context
      ? `GPU trouble detected in ${context} (${collected.length} issue${collected.length === 1 ? '' : 's'}):`
      : `GPU trouble detected (${collected.length} issue${collected.length === 1 ? '' : 's'}):`;
    if (collected.length === 0) {
      return context ? `No GPU trouble detected in ${context}.` : 'No GPU trouble detected.';
    }
    const lines = collected.map((entry, idx) => {
      const tag = entry.label ? `[${entry.kind}/${entry.level} @ ${entry.label}]` : `[${entry.kind}/${entry.level}]`;
      return `  ${idx + 1}. ${tag} ${entry.message}`;
    });
    return `${header}\n${lines.join('\n')}`;
  };

  const assertNoGpuTrouble = (context?: string): void => {
    if (collected.length > 0) {
      throw new GpuTroubleAssertionError(formatReport(context), [...collected]);
    }
  };

  return {
    entries: () => [...collected],
    get count() {
      return collected.length;
    },
    hasTrouble: () => collected.length > 0,
    recordConsole,
    recordPageError,
    recordGpuError,
    recordDeviceLost,
    attachPage,
    attachRenderer,
    clear: () => collected.splice(0),
    formatReport,
    assertNoGpuTrouble,
  };
}
