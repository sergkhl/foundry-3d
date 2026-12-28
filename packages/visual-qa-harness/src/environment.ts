import { constants as fsConstants } from 'node:fs';
import { access, readdir, stat } from 'node:fs/promises';
import { homedir } from 'node:os';
import { join } from 'node:path';

/**
 * Matches WebGPU, Dawn, WGSL, pipeline, depth-stencil, and Three.js TSL/NodeMaterial
 * errors and warnings surfaced on browser console channels.
 */
export const GPU_TROUBLE_REGEX =
  /WebGPU|GPU(?:Device|Error|Validation\w*|OutOfMemory\w*|Internal\w*|Buffer|Texture|Sampler|QuerySet|Command\w*|Render\w*|Compute\w*|Pipeline\w*|Adapter|Shader\w*|BindGroup\w*|CanvasContext)|render ?pipeline|compute ?pipeline|depth-?stencil|\[Invalid |\bDawn\b|\bWGSL\b|THREE\.(?:TSL|NodeMaterial)|device lost|uncaptured ?error/i;

/**
 * Matches known software rasterizers / fallback WebGPU adapters that must be
 * rejected during hardware Metal verification.
 */
export const SOFTWARE_ADAPTER_REGEX =
  /swiftshader|llvmpipe|lavapipe|software|subzero|basic render driver|microsoft basic|\bwarp\b|\bcpu\b/i;

/**
 * Standard Chromium flags for headless or headed WebGPU hardware verification.
 */
export const DEFAULT_WEBGPU_CHROMIUM_ARGS = [
  '--enable-unsafe-webgpu',
  '--ignore-gpu-blocklist',
] as const;

export class SandboxBrowserError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SandboxBrowserError';
  }
}

export class WebGpuAdapterError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'WebGpuAdapterError';
  }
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
export function isSandboxedForBrowser(
  env: NodeJS.ProcessEnv = process.env,
  platform: NodeJS.Platform = process.platform,
): boolean {
  if (platform !== 'darwin') return false;
  if (!('CODEX_SANDBOX' in env)) return false;
  const raw = env.CODEX_SANDBOX;
  if (raw === undefined) return false;
  const normalized = raw.trim().toLowerCase();
  if (normalized === '0' || normalized === 'false') return false;
  return true;
}

/**
 * Fails fast when a macOS sandbox (`CODEX_SANDBOX`) is active so browser WebGPU
 * runs never silently fall back or crash waiting on Mach port registration.
 */
export function assertNotSandboxedForBrowser(
  env: NodeJS.ProcessEnv = process.env,
  platform: NodeJS.Platform = process.platform,
): void {
  if (!isSandboxedForBrowser(env, platform)) return;
  const value = env.CODEX_SANDBOX?.trim() || 'set';
  throw new SandboxBrowserError(
    `Browser check was not run: macOS sandbox is active (CODEX_SANDBOX=${value}). ` +
      'Chromium cannot register its Mach port or initialize Metal WebGPU inside a macOS sandbox. ' +
      'Run outside the sandbox instead of falling back silently.',
  );
}

/**
 * Resolves the default Playwright browser cache directory for the target platform.
 */
export function getDefaultPlaywrightCacheDir(
  options?: Pick<FindCachedChromiumOptions, 'platform' | 'env' | 'homeDir'>,
): string {
  const env = options?.env ?? process.env;
  const custom = env.PLAYWRIGHT_BROWSERS_PATH?.trim();
  if (custom && custom !== '0') {
    return custom;
  }
  const platform = options?.platform ?? process.platform;
  const home = options?.homeDir ?? homedir();
  if (platform === 'darwin') {
    return join(home, 'Library', 'Caches', 'ms-playwright');
  }
  if (platform === 'win32') {
    const localAppData = env.LOCALAPPDATA?.trim() || join(home, 'AppData', 'Local');
    return join(localAppData, 'ms-playwright');
  }
  const xdgCache = env.XDG_CACHE_HOME?.trim() || join(home, '.cache');
  return join(xdgCache, 'ms-playwright');
}

function getChromiumRelativeBinaryCandidates(
  platform: NodeJS.Platform,
  arch: string,
): readonly string[] {
  if (platform === 'darwin') {
    const arm64Candidates = [
      'chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing',
      'chrome-mac-arm64/Chromium.app/Contents/MacOS/Chromium',
    ];
    const x64Candidates = [
      'chrome-mac-x64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing',
      'chrome-mac-x64/Chromium.app/Contents/MacOS/Chromium',
    ];
    const legacyUniversal = [
      'chrome-mac/Chromium.app/Contents/MacOS/Chromium',
      'chrome-mac/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing',
    ];
    return arch === 'arm64'
      ? [...arm64Candidates, ...legacyUniversal, ...x64Candidates]
      : [...x64Candidates, ...legacyUniversal, ...arm64Candidates];
  }
  if (platform === 'win32') {
    return ['chrome-win64/chrome.exe', 'chrome-win/chrome.exe'];
  }
  return ['chrome-linux64/chrome', 'chrome-linux/chrome'];
}

async function isReadableFile(filePath: string): Promise<boolean> {
  try {
    const info = await stat(filePath);
    if (!info.isFile()) return false;
    await access(filePath, fsConstants.R_OK);
    return true;
  } catch {
    return false;
  }
}

/**
 * Locates the newest installed full `ms-playwright/chromium-<rev>` binary
 * (ARM64 or x64 on macOS, plus Linux/Windows paths), ignoring incomplete
 * entries and `chromium_headless_shell-*`.
 */
export async function findCachedChromiumExecutable(
  cacheDir?: string,
  options?: FindCachedChromiumOptions,
): Promise<string> {
  const platform = options?.platform ?? process.platform;
  const arch = options?.arch ?? process.arch;
  const resolvedCacheDir = cacheDir ?? getDefaultPlaywrightCacheDir(options);

  let entries: string[];
  try {
    entries = await readdir(resolvedCacheDir);
  } catch (cause) {
    throw new Error(
      `Cached Playwright Chromium directory not accessible: ${resolvedCacheDir}. ` +
        'Install Playwright Chromium with: npx playwright install chromium',
      { cause },
    );
  }

  const revisions = entries
    .map((name) => {
      const match = /^chromium-(\d+)$/.exec(name);
      return match ? { name, rev: Number(match[1]) } : null;
    })
    .filter((entry): entry is { name: string; rev: number } => entry !== null)
    .sort((a, b) => b.rev - a.rev);

  const relativeCandidates = getChromiumRelativeBinaryCandidates(platform, arch);

  for (const { name } of revisions) {
    for (const rel of relativeCandidates) {
      const binaryPath = join(resolvedCacheDir, name, rel);
      if (await isReadableFile(binaryPath)) {
        return binaryPath;
      }
    }
  }

  throw new Error(
    `Cached Chromium executable missing in ${resolvedCacheDir} (platform=${platform}, arch=${arch}). ` +
      'Install Playwright Chromium with: npx playwright install chromium',
  );
}

/**
 * Asserts that a probed WebGPU adapter is a real hardware Apple Metal adapter:
 * - rejects missing/null adapters
 * - asserts `isFallbackAdapter === false`
 * - rejects SwiftShader, llvmpipe, WARP, and software adapters
 * - verifies Apple vendor and Metal backend by default
 */
export function assertRealMetalWebGpuAdapter(
  adapterInfo: WebGpuAdapterInfo | null | undefined,
  options?: AssertMetalAdapterOptions,
): ValidatedMetalAdapterInfo {
  if (!adapterInfo || typeof adapterInfo !== 'object') {
    throw new WebGpuAdapterError(
      'WebGPU adapter probe returned no adapter. Hardware Apple Metal WebGPU is required.',
    );
  }

  if (adapterInfo.isFallbackAdapter === true || adapterInfo.fallback === true) {
    throw new WebGpuAdapterError(
      `Fallback/software WebGPU adapter rejected (isFallbackAdapter=true): ${JSON.stringify(adapterInfo)}`,
    );
  }

  if (adapterInfo.isFallbackAdapter !== false && adapterInfo.fallback !== false) {
    throw new WebGpuAdapterError(
      `WebGPU adapter must explicitly report isFallbackAdapter === false; received: ${JSON.stringify(adapterInfo)}`,
    );
  }

  const vendor = adapterInfo.vendor ?? '';
  const architecture = adapterInfo.architecture ?? '';
  const device = adapterInfo.device ?? '';
  const description = adapterInfo.description ?? '';
  const backend = adapterInfo.backend ?? '';
  const dawnText = (adapterInfo.dawnInfo ?? []).join(' ');

  const allText = [vendor, architecture, device, description, backend, dawnText]
    .filter((part) => part.length > 0)
    .join(' ');

  if (SOFTWARE_ADAPTER_REGEX.test(allText)) {
    throw new WebGpuAdapterError(
      `Software/SwiftShader WebGPU adapter rejected on Metal verification: ${allText}`,
    );
  }

  const requireAppleVendor = options?.requireAppleVendor ?? true;
  if (requireAppleVendor) {
    const vendorText = [vendor, device, description, backend, dawnText].join(' ');
    if (!/\bapple\b/i.test(vendorText)) {
      throw new WebGpuAdapterError(
        `Expected an Apple hardware GPU adapter; received: ${JSON.stringify(adapterInfo)}`,
      );
    }
  }

  const requireMetalBackend = options?.requireMetalBackend ?? true;
  if (requireMetalBackend) {
    const backendText = [architecture, description, backend, dawnText].join(' ');
    if (!/\bmetal\b/i.test(backendText)) {
      throw new WebGpuAdapterError(
        `Expected an Apple Metal WebGPU backend; received: ${JSON.stringify(adapterInfo)}`,
      );
    }
  }

  return {
    vendor,
    architecture,
    device,
    description,
    isFallbackAdapter: false,
    backend,
  };
}

/**
 * Attaches Playwright console and pageerror listeners to trap WebGPU, Dawn, WGSL,
 * render-pipeline, depth-stencil, and Three.js TSL/NodeMaterial trouble.
 * Returns a cleanup callback that detaches both listeners when `page.off` is available.
 */
export function attachGpuTroubleListeners(
  page: PlaywrightPageLike,
  errors: string[],
  options?: AttachGpuTroubleOptions,
): () => void {
  const pattern = options?.pattern ?? GPU_TROUBLE_REGEX;
  const capturePageErrors = options?.capturePageErrors ?? true;
  const captureAllConsoleErrors = options?.captureAllConsoleErrors ?? false;
  const prefix = options?.label ? `${options.label}: ` : '';

  const record = (message: string): void => {
    const entry = `${prefix}${message}`;
    errors.push(entry);
    options?.onTrouble?.(entry);
  };

  const onConsole = (message: PlaywrightConsoleMessageLike): void => {
    const type = message.type();
    if (type !== 'error' && type !== 'warning') return;
    const text = message.text();
    if ((captureAllConsoleErrors && type === 'error') || pattern.test(text)) {
      record(text);
    }
  };

  const onPageError = (error: Error): void => {
    record(error instanceof Error ? error.message : String(error));
  };

  page.on('console', onConsole);
  if (capturePageErrors) {
    page.on('pageerror', onPageError);
  }

  return () => {
    page.off?.('console', onConsole);
    if (capturePageErrors) {
      page.off?.('pageerror', onPageError);
    }
  };
}
