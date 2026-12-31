import { GPUTimer, RGFormat, RenderPipeline, type Node, type UniformNode, type WebGPURenderer } from 'three/webgpu';
import { Fn, If, ivec2, renderOutput, rtt, textureLoad, textureSize, uniform, uv, vec2, vec4 } from 'three/tsl';
import {
  DEFAULT_DESKTOP_ULTRA_RCAS_SHARPNESS,
  createDesktopUltraRcasNode,
  createDesktopUltraTraaNode,
  createForwardScenePass,
  resolveHairAlphaMode,
  type ForwardScenePassHandle,
  type HairAlphaResolution,
} from '@foundry-3d/webgpu-kit';
import type { MicroStrandTier } from './microStrandRibbons.ts';
import type { PortraitStudioRig, PortraitStyle } from './portraitStudioRig.ts';
import { rimMeasurements, ultraPipelines } from './studioDepth.ts';

export type PortraitQualityMode = 'standard' | 'desktop-ultra';

export interface PortraitQualityManifest {
  readonly style: PortraitStyle;
  readonly geometry?: { readonly hasHairCards?: boolean };
}

export interface PortraitQualitySettings extends HairAlphaResolution {
  readonly realisticUltra: boolean;
  readonly microStrandTier: MicroStrandTier;
  readonly alphaToCoverage: boolean;
}

/**
 * Resolve hair alpha mode, micro-strand density, and realistic Ultra feature gates
 * from the active quality mode and portrait bust manifest.
 */
export function resolvePortraitQualitySettings(
  mode: PortraitQualityMode,
  manifest: PortraitQualityManifest,
): PortraitQualitySettings {
  const ultra = mode === 'desktop-ultra';
  const hair = resolveHairAlphaMode({
    tier: ultra ? 'ultra' : 'standard',
    enableTraa: ultra,
    geometryStyle: manifest.geometry?.hasHairCards ? 'cards' : 'sculpted',
  });
  const realisticUltra = manifest.style === 'realistic' && ultra;
  const microStrandTier: MicroStrandTier = realisticUltra ? 'ultra' : 'standard';
  return {
    ...hair,
    realisticUltra,
    microStrandTier,
    alphaToCoverage: manifest.style === 'realistic' && hair.alphaMode === 'mask',
  };
}

export interface PortraitUltraPass {
  readonly forward: ForwardScenePassHandle;
  readonly pipeline: RenderPipeline;
  readonly realistic: UniformNode<'bool', boolean>;
  activate?(): void;
  reset(): void;
  dispose(): void;
}

/**
 * Build the Desktop Ultra portrait post-processing pass: forward beauty + velocity MRT,
 * TRAA temporal reprojection, tone-mapped LDR conversion before adaptive RCAS sharpening
 * (preventing FSR1 RCAS limiter inversion on HDR studio highlights), and a silhouette
 * disocclusion clamp that suppresses single-pixel hair fireflies while preserving eye catchlights.
 */
export function createPortraitUltraPass(
  renderer: WebGPURenderer,
  rig: PortraitStudioRig,
): PortraitUltraPass {
  const forward = createForwardScenePass(rig.scene, rig.camera, {
    name: 'Portrait beauty',
    velocity: true,
    depthBuffer: true,
    samples: 0,
  });
  // r188 emits vec2 NDC motion and Reprojection reads only velocity.xy.
  // Keep both signed half floats at full resolution without unused Z and W.
  if (forward.velocityNode) forward.velocityNode.value.format = RGFormat;
  const traa = createDesktopUltraTraaNode(forward, rig.camera, { tier: 'ultra' });
  const depth = forward.depthNode;
  if (!traa || !depth) {
    traa?.dispose();
    forward.dispose();
    throw new Error('Cannot initialize the portrait velocity and depth passes.');
  }
  // Apply renderer tone mapping (AgX) + sRGB output transfer and clamp into [0, 1]
  // BEFORE FSR1 RCAS so specular hair glints and warm eye catchlights (> 1.0 HDR)
  // never invert RCAS's [0, 1] contrast limiter.
  const ldr = renderOutput(traa.getTextureNode()) as unknown as Node<'vec4'>;
  const toneMapped = rtt(vec4(ldr.rgb.clamp(0, 1), ldr.a), null, null, { depthBuffer: false });
  toneMapped.value.name = 'Sharpen / Input';
  // RCAS uses exp2(-sharpness). Halve its lobe for the high-contrast
  // blonde silhouette, preserving the stylized preset on avatar swaps.
  const realistic = uniform(false);
  const sharpness = realistic.select(1.2, DEFAULT_DESKTOP_ULTRA_RCAS_SHARPNESS);
  const rcas = createDesktopUltraRcasNode(toneMapped, { tier: 'ultra', sharpness, denoise: true });
  if (!rcas) {
    toneMapped.dispose();
    traa.dispose();
    forward.dispose();
    throw new Error('Cannot initialize the portrait RCAS sharpening pass.');
  }
  // Disocclusion can leave a single bright sample after TRAA. Limit it
  // on the backdrop and at the silhouette, preserving eye catchlights
  // and skin detail. Include diagonal neighbors to keep fine wisps.
  const resolved = rcas.getTextureNode();
  const output = Fn(() => {
    const center = resolved.toVar();
    // Use the source UV even when the host renders into a sub-viewport.
    const size = vec2(textureSize(resolved) as Node as Node<'uvec2'>);
    const pixel = uv().mul(size).floor();
    const z = textureLoad(depth.value, ivec2(pixel)).r;
    const fromClearDepth = renderer.reversedDepthBuffer ? z : z.oneMinus();
    // At a silhouette the clear value falls inside this pixel's depth range.
    If(realistic.and(fromClearDepth.lessThanEqual(fromClearDepth.fwidth())), () => {
      const at = (x: number, y: number) => {
        const neighbor = pixel.add(vec2(x, y)).clamp(vec2(0), size.sub(1));
        return textureLoad(resolved.value, ivec2(neighbor)).rgb;
      };
      // Flat clear depth passes the silhouette test too. The maximum of
      // eight neighbors cannot be lower than any one of them, so a single
      // tap proves the clamp is a no-op over the smooth studio backdrop.
      const left = at(-1, 0);
      const limit = left.mul(1.10).add(0.004);
      If(center.r.greaterThan(limit.r).or(center.g.greaterThan(limit.g)).or(center.b.greaterThan(limit.b)), () => {
        const cross = left.max(at(1, 0)).max(at(0, -1)).max(at(0, 1));
        const peak = cross.max(at(-1, -1)).max(at(1, -1)).max(at(-1, 1)).max(at(1, 1));
        center.rgb.assign(center.rgb.min(peak.mul(1.10).add(0.004)));
      });
    });
    return center;
  })();
  const pipeline = new RenderPipeline(renderer, output);
  pipeline.outputColorTransform = false;
  ultraPipelines.set(renderer, rig);
  return {
    forward,
    pipeline,
    realistic,
    activate() {
      ultraPipelines.set(renderer, rig);
    },
    reset() {
      if (ultraPipelines.get(renderer) === rig) ultraPipelines.delete(renderer);
      // setSize releases the resident targets and invalidates temporal history.
      // Reuse the node graph so toggling Ultra never accumulates per-pass bindings.
      forward.setSize(1, 1);
      traa.setSize(1, 1);
      const traaReproj = (traa as unknown as {
        _reprojection?: {
          _previousDepthRenderTarget?: {
            setSize?: (w: number, h: number) => void;
            dispose?: () => void;
            depthTexture?: { dispose?: () => void };
          };
        };
      })._reprojection;
      traaReproj?._previousDepthRenderTarget?.setSize?.(1, 1);
      traaReproj?._previousDepthRenderTarget?.depthTexture?.dispose?.();
      traaReproj?._previousDepthRenderTarget?.dispose?.();
      toneMapped.setSize(1, 1);
      rcas.setSize(1, 1);
    },
    dispose() {
      if (ultraPipelines.get(renderer) === rig) ultraPipelines.delete(renderer);
      pipeline.dispose();
      rcas.dispose();
      toneMapped.dispose();
      traa.dispose();
      forward.dispose();
    },
  };
}

export interface GpuTimerSample {
  readonly start: number | null;
  readonly end: number | null;
  readonly delta: number;
}

export interface GpuTimerLike {
  begin(): void;
  end(): Promise<GpuTimerSample | null>;
}

export interface PortraitGpuTimingsOptions {
  /** Optional timer factory override for unit testing (defaults to `new GPUTimer(renderer)`). */
  createTimer?: (renderer: WebGPURenderer) => GpuTimerLike;
  /** Maximum concurrent in-flight GPU readbacks before dropping new starts (default: 8). */
  maxInFlight?: number;
}

export interface PortraitGpuTimingMetrics {
  readonly gpuFrameTimingAvailable: boolean;
  readonly gpuFrameSamples: number;
  readonly gpuFrameLastMs: number | null;
  readonly gpuFrameAvgMs: number | null;
  readonly gpuFrameMedianMs: number | null;
  readonly gpuFrameP95Ms: number | null;
  readonly rimDepthPassLastMs: number | null;
}

/**
 * Three.js r188 `THREE.GPUTimer` frame and rim-pass GPU timing collector for portrait frames.
 * Handles overlapping async readbacks, resets across avatar/quality swaps, and unsupported backends
 * cleanly without accessing private renderer internals.
 */
export class PortraitGpuTimings {
  private readonly frameTimer: GpuTimerLike | null;
  private readonly rimTimer: GpuTimerLike | null;
  private readonly maxInFlight: number;
  private enabled: boolean;
  private frameActive = false;
  private rimActive = false;
  private rimMeasuredThisFrame = false;
  private generation = 0;
  private readonly inFlight = new Set<Promise<void>>();
  private samples: number[] = [];
  pending?: Promise<void>;
  private count = 0;
  private lastMs: number | null = null;
  private rimMs: number | null = null;
  private readonly measureRim = (draw: () => boolean): boolean => {
    this.beginRimTimer();
    try { return draw(); } finally { this.endRimTimer(); }
  };

  constructor(private readonly renderer: WebGPURenderer, options: PortraitGpuTimingsOptions = {}) {
    this.maxInFlight = Math.max(1, options.maxInFlight ?? 8);
    this.enabled = typeof renderer.hasFeature === 'function' && renderer.hasFeature('timestamp-query');
    const createTimer = options.createTimer ?? ((r: WebGPURenderer): GpuTimerLike => new GPUTimer(r));
    if (this.enabled) {
      this.frameTimer = createTimer(renderer);
      this.rimTimer = createTimer(renderer);
    } else {
      this.frameTimer = null;
      this.rimTimer = null;
    }
  }

  reset(): void {
    this.clearRimScope();
    this.generation++;
    this.samples = [];
    this.count = 0;
    this.lastMs = this.rimMs = null;
  }

  startFrame(): void {
    if (!this.enabled || !this.frameTimer || this.frameActive || this.inFlight.size >= this.maxInFlight) return;
    try {
      this.frameTimer.begin();
      this.frameActive = true;
      this.rimMeasuredThisFrame = false;
    } catch {
      this.frameActive = false;
    }
  }

  startRimPass(): void {
    if (!this.enabled || !this.rimTimer || this.rimActive || this.inFlight.size >= this.maxInFlight) return;
    if (ultraPipelines.has(this.renderer)) {
      // The paired pipeline may encode the rim inside the beauty render.
      // Scope the nested timer to that draw. The frame timer stays live
      // from startFrame through the final canvas pass in either order.
      rimMeasurements.set(this.renderer, this.measureRim);
      return;
    }
    this.beginRimTimer();
  }

  private beginRimTimer(): void {
    if (!this.enabled || !this.rimTimer || this.rimActive || this.inFlight.size >= this.maxInFlight) return;
    try {
      this.rimTimer.begin();
      this.rimActive = true;
    } catch {
      this.rimActive = false;
    }
  }

  finishRimPass(): void {
    this.clearRimScope();
    this.endRimTimer();
  }

  private clearRimScope(): void {
    if (rimMeasurements.get(this.renderer) === this.measureRim) rimMeasurements.delete(this.renderer);
  }

  private endRimTimer(): void {
    if (!this.rimActive || !this.rimTimer) return;
    this.rimActive = false;
    this.rimMeasuredThisFrame = true;
    const gen = this.generation;
    let endPromise: Promise<GpuTimerSample | null>;
    try {
      endPromise = Promise.resolve(this.rimTimer.end());
    } catch {
      this.disableAndReset();
      return;
    }
    const work = endPromise
      .then((result) => {
        if (gen !== this.generation || !result) return;
        if (Number.isFinite(result.delta) && result.delta >= 0) {
          this.rimMs = result.delta;
        }
      })
      .catch(() => {
        if (gen === this.generation) this.disableAndReset();
      });
    this.trackPending(work);
  }

  finishFrame(rimDrawn = false): void {
    this.finishRimPass();
    if (!this.frameActive || !this.frameTimer) return;
    this.frameActive = false;
    const gen = this.generation;
    const rimMeasured = this.rimMeasuredThisFrame;
    this.rimMeasuredThisFrame = false;
    let endPromise: Promise<GpuTimerSample | null>;
    try {
      endPromise = Promise.resolve(this.frameTimer.end());
    } catch {
      this.disableAndReset();
      return;
    }
    const work = endPromise
      .then((result) => {
        if (gen !== this.generation) return;
        if (!result) {
          if (!rimDrawn) this.rimMs = 0;
          return;
        }
        if (!Number.isFinite(result.delta) || result.delta <= 0) return;
        this.lastMs = result.delta;
        this.samples[this.count++ % 180] = result.delta;
        if (!rimDrawn) {
          this.rimMs = 0;
        } else if (!rimMeasured) {
          this.rimMs = null;
        }
      })
      .catch(() => {
        // Never keep reporting stale timings if readback fails or the device is lost.
        if (gen === this.generation) this.disableAndReset();
      });
    this.trackPending(work);
  }

  private disableAndReset(): void {
    this.enabled = false;
    this.frameActive = false;
    this.rimActive = false;
    this.rimMeasuredThisFrame = false;
    this.reset();
  }

  private trackPending(work: Promise<void>): void {
    const tracked = work.finally(() => {
      this.inFlight.delete(tracked);
      if (this.inFlight.size === 0) this.pending = undefined;
    });
    this.inFlight.add(tracked);
    this.pending = Promise.all(this.inFlight).then(() => {});
  }

  metrics(): PortraitGpuTimingMetrics {
    const sorted = this.samples.slice().sort((a, b) => a - b);
    const n = sorted.length;
    let sum = 0;
    for (let i = 0; i < n; i++) sum += sorted[i]!;
    return {
      gpuFrameTimingAvailable: this.enabled,
      gpuFrameSamples: this.count,
      gpuFrameLastMs: this.lastMs,
      gpuFrameAvgMs: n ? sum / n : null,
      gpuFrameMedianMs: n ? (sorted[(n - 1) >> 1]! + sorted[n >> 1]!) / 2 : null,
      gpuFrameP95Ms: n ? sorted[Math.ceil(n * 0.95) - 1]! : null,
      rimDepthPassLastMs: this.rimMs,
    };
  }
}
