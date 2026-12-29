# `@foundry-3d/visual-qa-harness`

Shared visual QA, WebGPU browser preflight, worktree port hashing, and sharp-based contact-sheet utilities for `foundry-3d` applications.

## Modules

### 1. Worktree Ports (`src/ports.ts`)
- `hashWorktreePort(worktreePath, options?)`: Deterministically hashes a worktree path via SHA-1 into `[5300..5899]` (customizable via `{ min, max }`).
- `isGitWorktree(cwd?)` and `resolvePlaywrightPort(cwd?, options?)`: Selects the worktree-hashed port for git worktrees (`.git` file) and falls back to `5273` for primary checkouts.
- `resolveUniqueWorktreePorts(worktreePaths, options?)`: Pure deterministic collision-free assignment across multiple worktrees using linear probing.
- `isPortAvailable(port, host?)` and `allocateWorktreePort(worktreePath, options?)`: Live TCP collision-free port allocator starting from `hashWorktreePort` and wrapping within `[min..max]`.

### 2. Browser & Metal WebGPU Preflight (`src/environment.ts`)
- `assertNotSandboxedForBrowser(env?, platform?)`: Fails fast with `SandboxBrowserError` when macOS `CODEX_SANDBOX` is active so browser WebGPU checks never crash on Mach port registration or silently fall back.
- `findCachedChromiumExecutable(cacheDir?, options?)`: Finds the newest full `ms-playwright/chromium-<rev>` executable (macOS ARM64/x64, Linux, Windows), skipping incomplete cache directories and `chromium_headless_shell-*`.
- `assertRealMetalWebGpuAdapter(adapterInfo, options?)`: Enforces `isFallbackAdapter === false`, rejects SwiftShader/llvmpipe/software adapters, and verifies Apple Metal hardware.
- `GPU_TROUBLE_PATTERN` (re-exported from `@foundry-3d/webgpu-kit/gpu-trouble`) and `attachGpuTroubleListeners(page, errors, options?)`: Traps WebGPU, Dawn, WGSL, pipeline, depth-stencil, `[Invalid ...]`, and Three.js TSL/NodeMaterial browser console errors/warnings plus unhandled `pageerror` exceptions.

### 3. Contact Sheets, Subtle Comparison Plates & Blind Mode (`src/contactSheet.ts`)
Built directly on `sharp` (no Chromium launch required):
- `composeContactSheet(tiles, outputPath, options?)`: Renders labeled grids with optional subtle selection highlights and deterministic blind-label mode (`Candidate 1..N` + mapping JSON).
- `composeComparisonPlate(pairs, outputPath, options?)`: Renders side-by-side Before / After comparison plates with subtle thin semi-transparent selection boxes or circles (`0 < strokeWidth <= 2`, `0.45 <= opacity <= 0.65`, muted coral on Before and soft mint on After). Heavy thick borders are rejected by validation.
- `composeRowContactSheet(layout, outputPath, options?)`: Row contact-sheet composer supporting labeled rows, per-row background colors, PNG/JPEG/WebP/SVG inputs, height scaling, and `pixelated: true` nearest-neighbor upscaling.

### 4. Frame-synced WebGPU video (`src/videoCapture.ts`)

Use an existing Playwright page with a running render loop. `beforeFrame(index, seconds)` lets the caller set the pose for the next render. Drive both takes from `seconds` to keep them aligned regardless of PNG readback time. The clip uses viewport CSS pixels and retains native canvas resolution.

```ts
import { captureCanvasFrames, encodeVideoFrames } from '@foundry-3d/visual-qa-harness';

// Supply the application's seek function and settle each mode before its take.
const take = (directory: string) => captureCanvasFrames(page, {
  directory, frameCount: 90, fps: 30, requireWebGpu: true,
  clip: { x: 340, y: 40, width: 600, height: 600 },
  beforeFrame: (_, seconds) => seekPose(seconds),
});

const left = await take('frames/standard');
await enableUltraAndSettle();
const right = await take('frames/ultra');
for (const speed of [1, 0.5] as const) {
  await encodeVideoFrames(left, `hair-${speed}x.mp4`, {
    speed,
    comparison: { right, labels: ['Standard B1', 'Desktop Ultra B2+TRAA'] },
  });
}
```

The caller owns the PNG directories. Without `requireWebGpu`, a 2D canvas can also be captured. Check `gpuSyncedFrames` on the result. Omit `comparison` to encode a single sequence.

Encoding needs local `ffmpeg` with `libx264` and `ffprobe` on PATH. Each MP4 is verified before replacing the destination. Use `probeVideoFile(path)` to read metadata or `assertValidVideoFile(path, { fps, frameCount, width, height, durationSeconds })` to check an existing export.

### 5. Live VRAM & GPUTimer Gates (`src/vramGate.ts`)
- `collectLiveVramSnapshot(rendererInfo, options?)`: Parses Three.js r188 `renderer.info.resources` + `renderer.info.memory` (live `Set` or serialized Playwright array) into byte/MB totals, per-type breakdowns, top largest resources, and duplicate texture findings.
- `assertLiveVramBudget(snapshot, options?)` and `assertNoVramLeak(before, after, options?)`: Enforces hard VRAM ceilings (default `22.0 MB` bust budget), duplicate texture checks (`texture.clone()` guard), and swap/toggle leak ceilings.
- `assertFrameTimeBudget(avgMs, options?)`: Enforces `THREE.GPUTimer` GPU frame-time ceilings (`standard <= 3.5 ms`, `ultra <= 4.5 ms`, plus optional `p95Ms` and `minSamples` checks).

## CLI Usage

Runnable directly via Node (TypeScript strip-types):

```bash
# Compose a labeled row contact sheet from JSON layout
node packages/visual-qa-harness/src/cli.ts contact-sheet layout.json out.png

# Labeled grid with deterministic blind-label plate mode
node packages/visual-qa-harness/src/cli.ts contact-sheet \
  --output blind-plate.png \
  --tile a.png:ModelA \
  --tile b.png:ModelB \
  --columns 2 \
  --blind \
  --seed eval-2026-12 \
  --mapping-out blind-mapping.json

# Worktree port lookup or live collision-free allocation
node packages/visual-qa-harness/src/cli.ts port /path/to/worktree --allocate --json

# Fail-fast sandbox + cached Chromium preflight
node packages/visual-qa-harness/src/cli.ts check-env --json
```

## Verification

```bash
pnpm --filter @foundry-3d/visual-qa-harness run typecheck
pnpm --filter @foundry-3d/visual-qa-harness run test
pnpm --filter @foundry-3d/visual-qa-harness run build
```
