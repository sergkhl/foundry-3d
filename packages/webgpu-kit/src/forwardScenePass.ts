import type { Camera, Node, Object3D, PassNode, PassNodeOptions, TextureNode, WebGPURenderer } from 'three/webgpu';
import { emissive, mrt, output, pass, velocity } from 'three/tsl';
import { quickYields, waitForGpuDone, type YieldScope } from './safariCompile.ts';

export interface ForwardScenePassOptions {
  /** Resolution scale in (0, 2] applied to the internal PassNode render target (default: 1). */
  resolutionScale?: number;
  /** Attach an `emissive` MRT color target for optional downstream bloom/flare (default: false). */
  emissive?: boolean;
  /** Attach a `velocity` MRT color target for optional Desktop Ultra TRAA or motion effects (default: false). */
  velocity?: boolean;
  /** Render opaque objects in this pass (default: true). */
  opaque?: boolean;
  /** Render transparent objects in this pass (default: true). */
  transparent?: boolean;
  /** Explicit MSAA sample count for the PassNode render target (set 0 when pairing with TRAA). */
  samples?: number;
  /** Allocate a depth buffer/texture on the forward render target (default: true). */
  depthBuffer?: boolean;
  /** Allocate a stencil buffer on the forward render target (default: false). */
  stencilBuffer?: boolean;
  /** Optional pass name for GPU debug markers. */
  name?: string;
  /** Additional Three.js PassNodeOptions merged into `pass(scene, camera, passOptions)`. */
  passOptions?: PassNodeOptions;
}

export interface ForwardScenePassCompileOptions {
  /** Install the Safari quickYields() guard before compiling the pass (default: true). */
  installQuickYields?: boolean;
  /** Scope passed to quickYields() when installQuickYields is true. */
  yieldScope?: YieldScope;
  /** Wait for device.queue.onSubmittedWorkDone() after compileAsync resolves (default: false). */
  waitForGpu?: boolean;
}

export interface ForwardScenePassHandle {
  /** Underlying Three.js PassNode executing the forward scene render before any optional PostPipeline. */
  readonly scenePass: PassNode;
  /** Beauty/color TextureNode (`output` attachment). */
  readonly colorNode: TextureNode;
  /** Depth TextureNode (`depth` attachment), or null if `depthBuffer: false` was requested. */
  readonly depthNode: TextureNode | null;
  /** Emissive MRT TextureNode when `emissive: true`, otherwise null. */
  readonly emissiveNode: TextureNode | null;
  /** Velocity MRT TextureNode when `velocity: true`, otherwise null. */
  readonly velocityNode: TextureNode | null;
  /** Source scene rendered by this pass. */
  readonly scene: Object3D;
  /** Source camera rendered by this pass. */
  readonly camera: Camera;
  /** True when the `emissive` MRT attachment is configured. */
  readonly hasEmissive: boolean;
  /** True when the `velocity` MRT attachment is configured. */
  readonly hasVelocity: boolean;
  /** True after `dispose()` has been called. */
  readonly disposed: boolean;
  /** Updates the PassNode resolution scale (clamped to a positive finite value). */
  setResolutionScale(scale: number): void;
  /** Returns the active PassNode resolution scale. */
  getResolutionScale(): number;
  /** Resizes the PassNode render target safely (clamps width and height to >= 1). */
  setSize(width: number, height: number): void;
  /** Precompiles the forward scene pass with the Safari quickYields() guard. */
  compileAsync(renderer: WebGPURenderer, options?: ForwardScenePassCompileOptions): Promise<void>;
  /**
   * Executes the forward scene directly on the renderer with zero post-processing overhead,
   * preserving 1-flag stereo bypass compatibility for future XR compositors (Meta VR Glasses).
   */
  renderDirect(renderer: WebGPURenderer): void;
  /** Disposes the underlying PassNode render target (idempotent). */
  dispose(): void;
}

function sanitizeResolutionScale(scale: number): number {
  if (!Number.isFinite(scale) || scale <= 0) {
    throw new RangeError(`ForwardScenePass resolutionScale must be a positive finite number, received ${scale}.`);
  }
  return scale;
}

function sanitizeDimension(value: number): number {
  if (!Number.isFinite(value)) return 1;
  return Math.max(1, Math.floor(value));
}

/**
 * Creates a canonical, decoupled forward scene pass (`Three.js r188 PassNode`) that executes
 * cleanly BEFORE any optional `PostPipeline`.
 *
 * Intentionally carries zero post-processing imports (no bloom, upscaler, blur, or RenderPipeline)
 * so consumers can wire optional desktop post-processing downstream OR bypass post-processing in
 * one flag for future stereo XR compositors (Meta VR Glasses).
 *
 * Only allocates extra MRT attachments (`emissive`, `velocity`) when explicitly requested so
 * WebGPU render pipeline attachment layouts stay minimal and match shaders cleanly.
 */
export function createForwardScenePass(
  scene: Object3D,
  camera: Camera,
  options: ForwardScenePassOptions = {},
): ForwardScenePassHandle {
  const depthBuffer = options.depthBuffer ?? options.passOptions?.depthBuffer ?? true;
  const stencilBuffer = options.stencilBuffer ?? options.passOptions?.stencilBuffer ?? false;
  const enableEmissive = options.emissive === true;
  const enableVelocity = options.velocity === true;

  const passOptions: PassNodeOptions = {
    ...options.passOptions,
    depthBuffer,
    stencilBuffer,
    ...(options.samples !== undefined ? { samples: options.samples } : {}),
  };

  const scenePass = pass(scene, camera, passOptions);
  if (options.name) {
    scenePass.name = options.name;
  }
  if (options.opaque !== undefined) {
    scenePass.opaque = options.opaque;
  }
  if (options.transparent !== undefined) {
    scenePass.transparent = options.transparent;
  }
  if (options.resolutionScale !== undefined) {
    scenePass.setResolutionScale(sanitizeResolutionScale(options.resolutionScale));
  }

  if (enableEmissive || enableVelocity) {
    const mrtOutputs: Record<string, Node> = { output };
    if (enableEmissive) {
      mrtOutputs.emissive = emissive;
    }
    if (enableVelocity) {
      mrtOutputs.velocity = velocity;
    }
    scenePass.setMRT(mrt(mrtOutputs));
  }

  const colorNode = scenePass.getTextureNode('output');
  const depthNode = depthBuffer ? scenePass.getTextureNode('depth') : null;
  const emissiveNode = enableEmissive ? scenePass.getTextureNode('emissive') : null;
  const velocityNode = enableVelocity ? scenePass.getTextureNode('velocity') : null;

  let isDisposed = false;

  return {
    scenePass,
    colorNode,
    depthNode,
    emissiveNode,
    velocityNode,
    scene,
    camera,
    hasEmissive: enableEmissive,
    hasVelocity: enableVelocity,
    get disposed() {
      return isDisposed;
    },
    setResolutionScale(scale: number) {
      if (isDisposed) return;
      scenePass.setResolutionScale(sanitizeResolutionScale(scale));
    },
    getResolutionScale() {
      return scenePass.getResolutionScale();
    },
    setSize(width: number, height: number) {
      if (isDisposed) return;
      scenePass.setSize(sanitizeDimension(width), sanitizeDimension(height));
    },
    async compileAsync(renderer: WebGPURenderer, compileOptions: ForwardScenePassCompileOptions = {}) {
      if (isDisposed) return;
      if (compileOptions.installQuickYields !== false) {
        quickYields(compileOptions.yieldScope);
      }
      await scenePass.compileAsync(renderer);
      if (compileOptions.waitForGpu === true) {
        await waitForGpuDone(renderer);
      }
    },
    renderDirect(renderer: WebGPURenderer) {
      if (isDisposed) return;
      renderer.render(scene, camera);
    },
    dispose() {
      if (isDisposed) return;
      isDisposed = true;
      scenePass.dispose();
    },
  };
}
