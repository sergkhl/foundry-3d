import { execFile } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { GPU_TROUBLE_PATTERN as CANONICAL_GPU_TROUBLE_PATTERN } from '@foundry-3d/webgpu-kit/gpu-trouble';
import sharp from 'sharp';
import { afterEach, describe, expect, it } from 'vitest';
import {
  allocateWorktreePort,
  assertNotSandboxedForBrowser,
  assertRealMetalWebGpuAdapter,
  attachGpuTroubleListeners,
  composeComparisonPlate,
  composeContactSheet,
  composeRowContactSheet,
  DEFAULT_PRIMARY_CHECKOUT_PORT,
  DEFAULT_WORKTREE_PORT_MAX,
  DEFAULT_WORKTREE_PORT_MIN,
  findCachedChromiumExecutable,
  GPU_TROUBLE_PATTERN,
  hashWorktreePort,
  isGitWorktree,
  isSandboxedForBrowser,
  resolvePlaywrightPort,
  resolveUniqueWorktreePorts,
  runCli,
  SandboxBrowserError,
  validateSelectionHighlight,
  WebGpuAdapterError,
  type PlaywrightConsoleMessageLike,
  type PlaywrightPageLike,
} from '../index.ts';

const execFileAsync = promisify(execFile);
const PACKAGE_DIR = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const CLI_PATH = join(PACKAGE_DIR, 'src', 'cli.ts');

const tempDirs: string[] = [];

async function makeTempDir(prefix: string): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

async function makeSolidPng(
  width: number,
  height: number,
  color: { r: number; g: number; b: number; alpha?: number },
): Promise<Buffer> {
  return sharp({
    create: {
      width,
      height,
      channels: 4,
      background: { r: color.r, g: color.g, b: color.b, alpha: color.alpha ?? 1 },
    },
  })
    .png()
    .toBuffer();
}

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) {
      await rm(dir, { recursive: true, force: true });
    }
  }
});

describe('ports', () => {
  it('deterministically hashes worktree paths into 5300..5899 using the sha1 formula', () => {
    const samplePath = '/workspace/example-app-worktree';
    const expected =
      5300 + (parseInt(createHash('sha1').update(samplePath).digest('hex').slice(0, 8), 16) % 600);

    const p1 = hashWorktreePort(samplePath);
    const p2 = hashWorktreePort(samplePath);
    expect(p1).toBe(expected);
    expect(p2).toBe(p1);
    expect(p1).toBeGreaterThanOrEqual(DEFAULT_WORKTREE_PORT_MIN);
    expect(p1).toBeLessThanOrEqual(DEFAULT_WORKTREE_PORT_MAX);
  });

  it('supports custom port bounds and rejects invalid ranges or empty paths', () => {
    const port = hashWorktreePort('/tmp/custom-worktree', { min: 6100, max: 6110 });
    expect(port).toBeGreaterThanOrEqual(6100);
    expect(port).toBeLessThanOrEqual(6110);

    expect(() => hashWorktreePort('')).toThrow(/non-empty/);
    expect(() => hashWorktreePort('/tmp/a', { min: 5900, max: 5800 })).toThrow(RangeError);
    expect(() => hashWorktreePort('/tmp/a', { min: 0, max: 5800 })).toThrow(RangeError);
  });

  it('detects git worktrees vs primary checkouts for resolvePlaywrightPort', async () => {
    const root = await makeTempDir('vqa-port-git-');
    const primaryDir = join(root, 'primary');
    const worktreeDir = join(root, 'wt-feature');
    await mkdir(join(primaryDir, '.git'), { recursive: true });
    await mkdir(worktreeDir, { recursive: true });
    await writeFile(join(worktreeDir, '.git'), 'gitdir: ../primary/.git/worktrees/wt-feature\n', 'utf8');

    expect(isGitWorktree(primaryDir)).toBe(false);
    expect(isGitWorktree(worktreeDir)).toBe(true);
    expect(resolvePlaywrightPort(primaryDir)).toBe(DEFAULT_PRIMARY_CHECKOUT_PORT);
    expect(resolvePlaywrightPort(worktreeDir)).toBe(hashWorktreePort(worktreeDir));
    expect(resolvePlaywrightPort(worktreeDir, { overridePort: '6123' })).toBe(6123);
  });

  it('deterministically resolves hash collisions across multiple worktrees', () => {
    const paths = ['/tmp/wt-1', '/tmp/wt-2', '/tmp/wt-3', '/tmp/wt-4'];
    const map = resolveUniqueWorktreePorts(paths, { min: 5400, max: 5403 });
    expect(map.size).toBe(4);
    const ports = [...map.values()];
    expect(new Set(ports).size).toBe(4);
    for (const p of ports) {
      expect(p).toBeGreaterThanOrEqual(5400);
      expect(p).toBeLessThanOrEqual(5403);
    }

    expect(() =>
      resolveUniqueWorktreePorts([...paths, '/tmp/wt-5'], { min: 5400, max: 5403 }),
    ).toThrow(/No unreserved port left/);
  });

  it('allocates a live collision-free port when the hashed port is occupied', async () => {
    const wt = '/tmp/live-collision-worktree';
    const range = { min: 5750, max: 5753 };
    const hashed = hashWorktreePort(wt, range);

    const blocker = createServer();
    await new Promise<void>((resolveListen, rejectListen) => {
      blocker.once('error', rejectListen);
      blocker.listen({ port: hashed, host: '127.0.0.1', exclusive: true }, () => resolveListen());
    });

    try {
      const allocated = await allocateWorktreePort(wt, range);
      expect(allocated).not.toBe(hashed);
      expect(allocated).toBeGreaterThanOrEqual(range.min);
      expect(allocated).toBeLessThanOrEqual(range.max);

      await expect(
        allocateWorktreePort(wt, {
          ...range,
          reservedPorts: [5750, 5751, 5752, 5753],
        }),
      ).rejects.toThrow(/No available TCP port/);
    } finally {
      await new Promise<void>((resolveClose) => blocker.close(() => resolveClose()));
    }
  });
});

describe('environment', () => {
  it('fails fast when macOS CODEX_SANDBOX is active and passes when unset or non-darwin', () => {
    expect(isSandboxedForBrowser({ CODEX_SANDBOX: 'seatbelt' }, 'darwin')).toBe(true);
    expect(() => assertNotSandboxedForBrowser({ CODEX_SANDBOX: 'seatbelt' }, 'darwin')).toThrow(
      SandboxBrowserError,
    );
    expect(() => assertNotSandboxedForBrowser({ CODEX_SANDBOX: 'seatbelt' }, 'darwin')).toThrow(
      /macOS sandbox is active/,
    );

    expect(isSandboxedForBrowser({}, 'darwin')).toBe(false);
    expect(() => assertNotSandboxedForBrowser({}, 'darwin')).not.toThrow();
    expect(() => assertNotSandboxedForBrowser({ CODEX_SANDBOX: '0' }, 'darwin')).not.toThrow();
    expect(() => assertNotSandboxedForBrowser({ CODEX_SANDBOX: 'seatbelt' }, 'linux')).not.toThrow();
  });

  it('locates newest cached ms-playwright Chromium ARM64/x64 binary and skips incomplete entries', async () => {
    const cacheDir = await makeTempDir('vqa-ms-playwright-');

    // Headless shell must be ignored
    await mkdir(join(cacheDir, 'chromium_headless_shell-1300', 'chrome-mac-arm64'), { recursive: true });
    await writeFile(
      join(cacheDir, 'chromium_headless_shell-1300', 'chrome-mac-arm64', 'headless_shell'),
      'stub',
    );

    // Incomplete newest revision (missing binary) should be skipped
    await mkdir(join(cacheDir, 'chromium-1290', 'chrome-mac-arm64'), { recursive: true });

    // Older complete ARM64 + x64 binaries
    const arm1248 = join(
      cacheDir,
      'chromium-1248',
      'chrome-mac-arm64',
      'Google Chrome for Testing.app',
      'Contents',
      'MacOS',
      'Google Chrome for Testing',
    );
    const x641248 = join(
      cacheDir,
      'chromium-1248',
      'chrome-mac-x64',
      'Google Chrome for Testing.app',
      'Contents',
      'MacOS',
      'Google Chrome for Testing',
    );
    const arm1217 = join(
      cacheDir,
      'chromium-1217',
      'chrome-mac-arm64',
      'Google Chrome for Testing.app',
      'Contents',
      'MacOS',
      'Google Chrome for Testing',
    );

    for (const target of [arm1248, x641248, arm1217]) {
      await mkdir(dirname(target), { recursive: true });
      await writeFile(target, 'binary-stub');
    }

    const foundArm = await findCachedChromiumExecutable(cacheDir, {
      platform: 'darwin',
      arch: 'arm64',
    });
    expect(foundArm).toBe(arm1248);

    const foundX64 = await findCachedChromiumExecutable(cacheDir, {
      platform: 'darwin',
      arch: 'x64',
    });
    expect(foundX64).toBe(x641248);

    // Missing Linux binary in same cache throws clearly
    await expect(
      findCachedChromiumExecutable(cacheDir, { platform: 'linux', arch: 'x64' }),
    ).rejects.toThrow(/Cached Chromium executable missing/);
  });

  it('assertRealMetalWebGpuAdapter accepts Apple Metal hardware and rejects SwiftShader/fallback', () => {
    const valid = assertRealMetalWebGpuAdapter({
      vendor: 'apple',
      architecture: 'metal-3',
      description: 'Apple M2 Pro',
      isFallbackAdapter: false,
    });
    expect(valid.isFallbackAdapter).toBe(false);
    expect(valid.vendor).toBe('apple');

    // Accepts CDP backend Metal info when architecture is common-3
    const validViaBackend = assertRealMetalWebGpuAdapter({
      vendor: 'apple',
      architecture: 'common-3',
      backend: 'ANGLE (Apple, ANGLE Metal Renderer: Apple M2 Pro)',
      isFallbackAdapter: false,
    });
    expect(validViaBackend.isFallbackAdapter).toBe(false);

    // Rejects fallback adapter
    expect(() =>
      assertRealMetalWebGpuAdapter({
        vendor: 'apple',
        architecture: 'metal-3',
        isFallbackAdapter: true,
      }),
    ).toThrow(WebGpuAdapterError);

    // Rejects missing explicit isFallbackAdapter === false
    expect(() =>
      assertRealMetalWebGpuAdapter({
        vendor: 'apple',
        architecture: 'metal-3',
      }),
    ).toThrow(/isFallbackAdapter === false/);

    // Rejects SwiftShader even if isFallbackAdapter falsely says false
    expect(() =>
      assertRealMetalWebGpuAdapter({
        vendor: 'google',
        architecture: 'swiftshader',
        description: 'Google SwiftShader',
        isFallbackAdapter: false,
      }),
    ).toThrow(/SwiftShader/i);

    // Rejects null adapter
    expect(() => assertRealMetalWebGpuAdapter(null)).toThrow(WebGpuAdapterError);
  });

  it('traps WebGPU/Dawn/WGSL/pipeline console trouble and pageerror events cleanly', () => {
    const consoleListeners: Array<(msg: PlaywrightConsoleMessageLike) => void> = [];
    const pageErrorListeners: Array<(err: Error) => void> = [];

    const fakePage: PlaywrightPageLike = {
      on(event, listener) {
        if (event === 'console') {
          consoleListeners.push(listener as (msg: PlaywrightConsoleMessageLike) => void);
        } else {
          pageErrorListeners.push(listener as (err: Error) => void);
        }
      },
      off(event, listener) {
        if (event === 'console') {
          const idx = consoleListeners.indexOf(
            listener as (msg: PlaywrightConsoleMessageLike) => void,
          );
          if (idx >= 0) consoleListeners.splice(idx, 1);
        } else {
          const idx = pageErrorListeners.indexOf(listener as (err: Error) => void);
          if (idx >= 0) pageErrorListeners.splice(idx, 1);
        }
      },
    };

    expect(GPU_TROUBLE_PATTERN).toBe(CANONICAL_GPU_TROUBLE_PATTERN);
    expect(GPU_TROUBLE_PATTERN.test('[Invalid RenderPipeline] depth-stencil mismatch')).toBe(true);
    expect(GPU_TROUBLE_PATTERN.test('THREE.TSL: invalid node binding')).toBe(true);
    expect(GPU_TROUBLE_PATTERN.test('WGSL shader compilation failed in Dawn')).toBe(true);
    expect(GPU_TROUBLE_PATTERN.test('Loaded level assets in 14ms')).toBe(false);

    const errors: string[] = [];
    const detach = attachGpuTroubleListeners(fakePage, errors, { label: 'desktop' });

    const emitConsole = (type: string, text: string) => {
      for (const fn of consoleListeners) {
        fn({ type: () => type, text: () => text });
      }
    };

    emitConsole('log', 'WebGPU ready'); // info/log ignored
    emitConsole('warning', 'Benign CSS warning'); // non-GPU warning ignored
    emitConsole('warning', 'GPUValidationError: depth-stencil attachment format mismatch');
    emitConsole('error', 'Failed to create render pipeline: [Invalid ShaderModule]');
    for (const fn of pageErrorListeners) {
      fn(new Error('Uncaught TypeError in render loop'));
    }

    expect(errors).toEqual([
      'desktop: GPUValidationError: depth-stencil attachment format mismatch',
      'desktop: Failed to create render pipeline: [Invalid ShaderModule]',
      'desktop: Uncaught TypeError in render loop',
    ]);

    detach();
    emitConsole('error', 'WebGPU device lost after detach');
    expect(errors).toHaveLength(3);
  });
});

describe('contactSheet', () => {
  it('enforces subtle selection highlight guardrails (strokeWidth <= 2, opacity 0.45..0.65)', () => {
    expect(() =>
      validateSelectionHighlight({ shape: 'box', x: 0.1, y: 0.1, width: 0.3, height: 0.3, strokeWidth: 3 }),
    ).toThrow(RangeError);

    expect(() =>
      validateSelectionHighlight({ shape: 'box', x: 0.1, y: 0.1, width: 0.3, height: 0.3, strokeWidth: 0 }),
    ).toThrow(RangeError);

    expect(() =>
      validateSelectionHighlight({ shape: 'circle', x: 0.5, y: 0.5, radius: 0.2, opacity: 0.9 }),
    ).toThrow(RangeError);

    expect(() =>
      validateSelectionHighlight({ shape: 'circle', x: 0.5, y: 0.5, radius: 0.2, opacity: 0.2 }),
    ).toThrow(RangeError);

    const ok = validateSelectionHighlight({
      shape: 'circle',
      x: 0.5,
      y: 0.5,
      radius: 0.18,
      strokeWidth: 1.5,
      opacity: 0.55,
    });
    expect(ok.strokeWidth).toBe(1.5);
    expect(ok.opacity).toBe(0.55);
  });

  it('renders a real sharp PNG before/after comparison plate with subtle boxes and circles', async () => {
    const dir = await makeTempDir('vqa-sheet-compare-');
    const beforeImg = await makeSolidPng(200, 160, { r: 36, g: 44, b: 58 });
    const afterImg = await makeSolidPng(200, 160, { r: 42, g: 52, b: 64 });

    const plainOut = join(dir, 'compare-plain.png');
    const highlightedOut = join(dir, 'compare-highlighted.png');

    const plainRes = await composeComparisonPlate(
      [
        {
          label: 'Eye & Jaw Pass',
          before: { src: beforeImg },
          after: { src: afterImg },
        },
      ],
      plainOut,
      {
        title: 'Face Rig Comparison',
        subtitle: 'Subtle selection callouts on changed regions',
        tileWidth: 200,
        tileHeight: 160,
      },
    );

    const hiRes = await composeComparisonPlate(
      [
        {
          label: 'Eye & Jaw Pass',
          before: { src: beforeImg },
          after: { src: afterImg },
          highlights: [
            {
              shape: 'box',
              x: 0.15,
              y: 0.18,
              width: 0.32,
              height: 0.28,
              strokeWidth: 1.5,
              opacity: 0.55,
              label: 'eyes',
            },
            {
              shape: 'circle',
              x: 0.65,
              y: 0.68,
              radius: 0.18,
              strokeWidth: 1.5,
              opacity: 0.58,
              dashed: true,
              label: 'jaw',
            },
          ],
        },
      ],
      highlightedOut,
      {
        title: 'Face Rig Comparison',
        subtitle: 'Subtle selection callouts on changed regions',
        tileWidth: 200,
        tileHeight: 160,
      },
    );

    expect(hiRes.width).toBe(plainRes.width);
    expect(hiRes.height).toBe(plainRes.height);
    expect(hiRes.tileCount).toBe(2);

    const meta = await sharp(highlightedOut).metadata();
    expect(meta.format).toBe('png');
    expect(meta.width).toBe(hiRes.width);
    expect(meta.height).toBe(hiRes.height);

    // Verify subtle highlights actually drew pixels without saturating the image into heavy borders
    const plainRaw = await sharp(plainOut).raw().toBuffer();
    const hiRaw = await sharp(highlightedOut).raw().toBuffer();
    expect(hiRaw.length).toBe(plainRaw.length);

    let changedPixels = 0;
    let totalPixels = hiRaw.length / 4;
    for (let i = 0; i < hiRaw.length; i += 4) {
      const diff =
        Math.abs(hiRaw[i]! - plainRaw[i]!) +
        Math.abs(hiRaw[i + 1]! - plainRaw[i + 1]!) +
        Math.abs(hiRaw[i + 2]! - plainRaw[i + 2]!);
      if (diff > 6) changedPixels++;
    }
    expect(changedPixels).toBeGreaterThan(200);
    // Subtle callouts must modify only a modest area of the comparison plate, never overwhelm it
    expect(changedPixels / totalPixels).toBeLessThan(0.35);
  });

  it('supports deterministic blind-label mode (Candidate 1..N + mapping JSON)', async () => {
    const dir = await makeTempDir('vqa-sheet-blind-');
    const aPath = join(dir, 'model-a.png');
    const bPath = join(dir, 'model-b.png');
    const cPath = join(dir, 'model-c.png');
    await writeFile(aPath, await makeSolidPng(120, 120, { r: 180, g: 70, b: 70 }));
    await writeFile(bPath, await makeSolidPng(120, 120, { r: 70, g: 180, b: 90 }));
    await writeFile(cPath, await makeSolidPng(120, 120, { r: 70, g: 110, b: 200 }));

    const out1 = join(dir, 'blind-1.png');
    const out2 = join(dir, 'blind-2.png');
    const map1Path = join(dir, 'blind-1.json');
    const map2Path = join(dir, 'blind-2.json');

    const tiles = [
      { src: aPath, id: 'astra-v1', label: 'Astra Rig' },
      { src: bPath, id: 'neon-v1', label: 'Neon Rig' },
      { src: cPath, id: 'mpfb2-v1', label: 'MPFB2 Rig' },
    ];

    const res1 = await composeContactSheet(tiles, out1, {
      title: 'Blind Rig Bakeoff',
      columns: 3,
      blind: { enabled: true, seed: 'bakeoff-seed-42', mappingOutputPath: map1Path },
    });
    const res2 = await composeContactSheet(tiles, out2, {
      title: 'Blind Rig Bakeoff',
      columns: 3,
      blind: { enabled: true, seed: 'bakeoff-seed-42', mappingOutputPath: map2Path },
    });

    expect(res1.blindMapping).toBeDefined();
    expect(res1.blindMapping!.entries.map((e) => e.blindLabel)).toEqual([
      'Candidate 1',
      'Candidate 2',
      'Candidate 3',
    ]);
    // Same seed produces identical deterministic candidate ordering
    expect(res1.blindMapping!.entries.map((e) => e.id)).toEqual(
      res2.blindMapping!.entries.map((e) => e.id),
    );
    expect(new Set(res1.blindMapping!.entries.map((e) => e.id))).toEqual(
      new Set(['astra-v1', 'neon-v1', 'mpfb2-v1']),
    );

    const writtenMap = JSON.parse(await readFile(map1Path, 'utf8')) as {
      seed: string;
      entries: Array<{ blindLabel: string; id: string }>;
    };
    expect(writtenMap.seed).toBe('bakeoff-seed-42');
    expect(writtenMap.entries).toHaveLength(3);
  });

  it('composes row contact-sheet layouts (PNG + SVG + pixelated + row bg)', async () => {
    const dir = await makeTempDir('vqa-eva-row-');
    const spritePath = join(dir, 'frame-64.png');
    const iconPath = join(dir, 'badge.svg');
    await writeFile(spritePath, await makeSolidPng(32, 32, { r: 210, g: 120, b: 60 }));
    await writeFile(
      iconPath,
      '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64"><circle cx="32" cy="32" r="24" fill="#6bc49c"/></svg>',
      'utf8',
    );

    const outPath = join(dir, 'eva-sheet.png');
    const result = await composeRowContactSheet(
      {
        title: 'Eva-00 Frame & UI Check',
        bg: '#0d1015',
        rows: [
          {
            label: '64px pixelated 2x',
            bg: '#1b2232',
            items: [
              { src: 'frame-64.png', label: 'front', height: 64, pixelated: true },
              { src: 'badge.svg', label: 'icon', height: 48 },
            ],
          },
        ],
      },
      outPath,
      { baseDir: dir },
    );

    expect(result.tileCount).toBe(2);
    const meta = await sharp(outPath).metadata();
    expect(meta.format).toBe('png');
    expect(meta.width).toBe(result.width);
    expect(meta.height).toBe(result.height);
  });
});

describe('cli', () => {
  it('runs row layout JSON mode directly via node src/cli.ts contact-sheet', async () => {
    const dir = await makeTempDir('vqa-cli-');
    const imgA = join(dir, 'a.png');
    const imgB = join(dir, 'b.png');
    await writeFile(imgA, await makeSolidPng(64, 64, { r: 90, g: 140, b: 210 }));
    await writeFile(imgB, await makeSolidPng(64, 64, { r: 210, g: 150, b: 90 }));

    const layoutPath = join(dir, 'layout.json');
    const outPath = join(dir, 'sheet.png');
    await writeFile(
      layoutPath,
      JSON.stringify({
        title: 'CLI Row Sheet',
        bg: '#0d1015',
        rows: [
          {
            label: 'Row 1',
            bg: '#1b2232',
            items: [
              { src: 'a.png', label: 'Alpha', height: 64 },
              { src: 'b.png', label: 'Beta', height: 64, pixelated: true },
            ],
          },
        ],
      }),
      'utf8',
    );

    const { stdout, stderr } = await execFileAsync(process.execPath, [
      CLI_PATH,
      'contact-sheet',
      layoutPath,
      outPath,
    ]);
    expect(stderr).toBe('');
    const parsed = JSON.parse(stdout) as { wrote: string; width: number; height: number; tileCount: number };
    expect(parsed.wrote).toBe(resolve(outPath));
    expect(parsed.tileCount).toBe(2);

    const meta = await sharp(outPath).metadata();
    expect(meta.format).toBe('png');
    expect(meta.width).toBe(parsed.width);
    expect(meta.height).toBe(parsed.height);
  });

  it('supports tile + blind mode and port subcommand via runCli', async () => {
    const dir = await makeTempDir('vqa-cli-blind-');
    const img1 = join(dir, 'one.png');
    const img2 = join(dir, 'two.png');
    const outPng = join(dir, 'blind.png');
    const mapJson = join(dir, 'map.json');
    await writeFile(img1, await makeSolidPng(80, 80, { r: 100, g: 100, b: 180 }));
    await writeFile(img2, await makeSolidPng(80, 80, { r: 180, g: 100, b: 100 }));

    const res = await runCli([
      'contact-sheet',
      '--output',
      outPng,
      '--tile',
      `${img1}:First`,
      '--tile',
      `${img2}:Second`,
      '--columns',
      '2',
      '--blind',
      '--seed',
      'cli-seed',
      '--mapping-out',
      mapJson,
    ]);
    expect(res.exitCode).toBe(0);
    const savedMap = JSON.parse(await readFile(mapJson, 'utf8')) as {
      entries: Array<{ blindLabel: string }>;
    };
    expect(savedMap.entries.map((e) => e.blindLabel)).toEqual(['Candidate 1', 'Candidate 2']);

    const portRes = await runCli(['port', '/tmp/example-worktree', '--json']);
    expect(portRes.exitCode).toBe(0);
    const portInfo = JSON.parse(portRes.stdout) as { port: number };
    expect(portInfo.port).toBe(hashWorktreePort('/tmp/example-worktree'));
  });

  it('supports comparison pairs spec JSON and check-env failure path via runCli', async () => {
    const dir = await makeTempDir('vqa-cli-pairs-');
    const beforePath = join(dir, 'before.png');
    const afterPath = join(dir, 'after.png');
    const specPath = join(dir, 'pairs.json');
    const outPng = join(dir, 'pairs.png');
    await writeFile(beforePath, await makeSolidPng(120, 90, { r: 45, g: 55, b: 70 }));
    await writeFile(afterPath, await makeSolidPng(120, 90, { r: 45, g: 68, b: 64 }));
    await writeFile(
      specPath,
      JSON.stringify({
        title: 'CLI Before/After',
        tileWidth: 120,
        tileHeight: 90,
        pairs: [
          {
            label: 'Jawline',
            before: { src: 'before.png' },
            after: { src: 'after.png' },
            highlights: [
              {
                shape: 'box',
                x: 0.2,
                y: 0.2,
                width: 0.5,
                height: 0.4,
                cornersOnly: true,
                strokeWidth: 1.5,
                opacity: 0.52,
                label: 'jaw',
                labelPosition: 'bottom',
              },
            ],
          },
        ],
      }),
      'utf8',
    );

    const specRes = await runCli(['contact-sheet', '--spec', specPath, '--output', outPng]);
    expect(specRes.exitCode).toBe(0);
    const meta = await sharp(outPng).metadata();
    expect(meta.format).toBe('png');
    expect(meta.width).toBeGreaterThan(240);

    const envFail = await runCli(['check-env', '--cache-dir', join(dir, 'nonexistent-cache')]);
    expect(envFail.exitCode).toBe(1);
    expect(envFail.stderr).toMatch(/not accessible/);
  });
});
