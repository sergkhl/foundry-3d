# @foundry-3d/webgpu-kit

Shared WebGPU runtime utilities for Three.js `0.187.0` (`three/webgpu` and `three/tsl`) across `foundry-3d` applications.

## Modules

### 1. Safari Compile Guard & GPU Completion (`safariCompile.ts`)

- `quickYields(scope?)`: Installs a `MessageChannel` macrotask shim for `scheduler.yield()` on browsers without native support (notably Safari / WebKit). Eliminates Three.js `compileAsync()` frame-wait / 4 ms timer clamping stalls (reducing WebKit shader compile warm-up from ~30.3 s to ~1.7 s) while leaving native `scheduler.yield()` untouched.
- `compileFor(renderer, scene, camera, options?)`: Runs `renderer.compileAsync()` with `quickYields()` enabled by default. When given an offscreen `RenderTarget` (either directly or via `options.target`), temporarily synchronizes `renderer.depth` and `renderer.stencil` to match the target during pipeline setup and restores the previous render target on settlement.
- `GpuDone` / `waitForGpuDone(renderer, options?)`: Tracks GPU work completion through `device.queue.onSubmittedWorkDone()` with single-flight throttling (avoiding costly Safari timestamp queries) and graceful fallback when no WebGPU queue is attached.

```ts
import { compileFor, GpuDone, quickYields, waitForGpuDone } from '@foundry-3d/webgpu-kit';

quickYields();
await compileFor(renderer, scene, camera, { target: offscreenTarget, waitForGpu: true });

const gpuDone = new GpuDone(renderer);
const t0 = performance.now();
renderer.render(scene, camera);
void gpuDone.sample(t0);

await waitForGpuDone(renderer, { timeoutMs: 2000 });
```

### 2. GPU Trouble Pattern & Tracker (`gpuTrouble.ts`)

- `GPU_TROUBLE_PATTERN`: Canonical regex covering WebGPU, Dawn, WGSL, `THREE.TSL`, `NodeMaterial`, `NodeBuilder`, `GPU*` validation/pipeline/OOM errors, `depth-stencil` mismatches, `[Invalid ...]` Dawn messages, validation errors, and device-lost logs.
- `createGpuTroubleTracker(options?)`: Collects structured `console`, `pageerror`, `gpu-error`, and `device-lost` entries via direct recording, `attachPage(page)`, or `attachRenderer(renderer)`, and fails fast via `assertNoGpuTrouble(context?)`.

```ts
import { createGpuTroubleTracker } from '@foundry-3d/webgpu-kit';

const tracker = createGpuTroubleTracker();
const detachPage = tracker.attachPage(page, 'avatar-closeup');
// ... render and verify ...
detachPage();
tracker.assertNoGpuTrouble('avatar-closeup');
```

### 3. Decoupled Forward Scene Pass (`forwardScenePass.ts`)

- `createForwardScenePass(scene, camera, options?)`: Creates a standalone Three.js `PassNode` (`pass(scene, camera)`) that executes the forward/opaque scene pass BEFORE any optional `PostPipeline`.
- Carries zero post-processing imports and exposes `renderDirect(renderer)` so future stereo XR compositors (Meta VR Glasses) can bypass desktop post-processing in one flag without refactoring scene rendering.
- Allocates `emissive` and `velocity` MRT color attachments only when explicitly enabled.

```ts
import { createForwardScenePass } from '@foundry-3d/webgpu-kit';

const forward = createForwardScenePass(scene, camera, {
  resolutionScale: 1,
  emissive: true,
  velocity: false,
});

await forward.compileAsync(renderer);
// Optional desktop PostPipeline consumes forward.colorNode / forward.depthNode / forward.emissiveNode.
// Future XR stereo bypass executes forward.renderDirect(renderer) directly.
forward.dispose();
```

### 4. Hair Quality, Desktop Ultra TRAA and RCAS (`hairQuality.ts`)

- `HairQualityTier`: `'mobile' | 'standard' | 'ultra' | 'film16spp'`.
- `resolveHairAlphaMode({ tier, isFilmExport?, enableTraa?, geometryStyle?, opaqueFallback?, alphaCutoff? })`:
  - `'opaque'` (`alphaCutoff: 0`) for sculpted anime hair (`geometryStyle: 'sculpted'`) or explicit mobile opaque fallback (`opaqueFallback: true`).
  - `'mask'` (`alphaCutoff: 0.38`) for Standard and Mobile hybrid V-cambered hair cards (and Ultra without opt-in TRAA).
  - `'alphaHash'` for offline 16spp film exports (`tier: 'film16spp'` or `isFilmExport: true`) and opt-in Desktop Ultra TRAA (`tier: 'ultra', enableTraa: true`).

Both node factories require an explicit `tier: 'ultra'`. A missing tier, any other tier, `isMobile: true` or `enabled: false` returns `null` before allocating a render target.

`createDesktopUltraTraaNode` requires depth and velocity, disables MSAA and applies `DEFAULT_DESKTOP_ULTRA_TRAA_TUNING` to the stock Three.js resolve. History weight drops to zero at 48 pixels of motion. Override individual tuning fields in the options.

`createDesktopUltraRcasNode` accepts the TRAA node, its resolved texture or `null`. It uses FSR1's default sharpness of `0.2` and enables denoising to limit noise on alphaHash edges. Set `sharpness` between `0` and `2` for stronger to weaker sharpening.

```ts
import {
  createDesktopUltraRcasNode,
  createDesktopUltraTraaNode,
  createForwardScenePass,
  resolveHairAlphaMode,
} from '@foundry-3d/webgpu-kit';

const hair = resolveHairAlphaMode({ tier: 'ultra', enableTraa: true });
const forward = createForwardScenePass(scene, camera, {
  velocity: hair.requiresVelocityMrt,
  samples: hair.disableMsaa ? 0 : undefined,
});
const options = { tier: hair.tier, enabled: hair.useTraa };
const traaNode = createDesktopUltraTraaNode(forward, camera, options);
const rcasNode = createDesktopUltraRcasNode(traaNode, options);
const beauty = traaNode?.getTextureNode() ?? forward.colorNode;
const sharpBase = (rcasNode ?? beauty).rgb;

// After disposing the pipeline that uses sharpBase
rcasNode?.dispose();
traaNode?.dispose();
forward.dispose();
```
