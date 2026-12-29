import { RenderPipeline, type Node, type UniformNode, type WebGPURenderer } from 'three/webgpu';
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
import type { MicroStrandTier } from './microStrandRibbons.js';
import type { PortraitStudioRig, PortraitStyle } from './portraitStudioRig.js';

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
  const toneMapped = rtt(vec4(ldr.rgb.clamp(0, 1), ldr.a));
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
      const cross = at(-1, 0).max(at(1, 0)).max(at(0, -1)).max(at(0, 1));
      const peak = cross.max(at(-1, -1)).max(at(1, -1)).max(at(-1, 1)).max(at(1, 1));
      center.rgb.assign(center.rgb.min(peak.mul(1.10).add(0.004)));
    });
    return center;
  })();
  const pipeline = new RenderPipeline(renderer, output);
  pipeline.outputColorTransform = false;
  return {
    forward,
    pipeline,
    realistic,
    reset() {
      // setSize releases the resident targets and invalidates temporal history.
      // Reuse the node graph so toggling Ultra never accumulates per-pass bindings.
      forward.setSize(1, 1);
      traa.setSize(1, 1);
      toneMapped.setSize(1, 1);
      rcas.setSize(1, 1);
    },
    dispose() {
      pipeline.dispose();
      rcas.dispose();
      toneMapped.dispose();
      traa.dispose();
      forward.dispose();
    },
  };
}

interface TimestampBufferLike {
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
}

// Three r187 exposes the timestamp pool at runtime but omits it from its types.
// Its public aggregate sums overlapping Metal encoders. Read the original
// pairs from the same resolve to measure elapsed GPU time across the whole frame.
type TimestampBackend = WebGPURenderer['backend'] & {
  trackTimestamp: boolean;
  timestampQueryPool?: { render?: { currentQueryIndex: number; resultBuffer: TimestampBufferLike } };
};

export interface PortraitGpuTimingMetrics {
  readonly gpuFrameTimingAvailable: boolean;
  readonly gpuFrameSamples: number;
  readonly gpuFrameLastMs: number | null;
  readonly gpuFrameMedianMs: number | null;
  readonly gpuFrameP95Ms: number | null;
  readonly rimDepthPassLastMs: number | null;
}

/**
 * r187 WebGPU timestamp query pool reader for portrait frames.
 * Reuses Three's readback buffer without extra GPU submissions or allocations.
 */
export class PortraitGpuTimings {
  private readonly renderer: WebGPURenderer;
  private readonly backend: TimestampBackend;
  private enabled: boolean;
  private samples: number[] = [];
  pending?: Promise<void>;
  private count = 0;
  private lastMs: number | null = null;
  private rimMs: number | null = null;

  constructor(renderer: WebGPURenderer) {
    this.renderer = renderer;
    this.backend = renderer.backend as TimestampBackend;
    this.enabled = renderer.hasFeature('timestamp-query') && !!this.backend.timestampQueryPool;
  }

  reset(): void {
    this.samples = [];
    this.count = 0;
    this.lastMs = this.rimMs = null;
  }

  startFrame(): void {
    this.backend.trackTimestamp = this.enabled && !this.pending;
  }

  finishFrame(rimDrawn: boolean): void {
    if (!this.backend.trackTimestamp) return;
    const pool = this.backend.timestampQueryPool?.render;
    if (pool?.currentQueryIndex) {
      this.pending = this.readFrame(pool.resultBuffer, pool.currentQueryIndex, rimDrawn)
        .catch(() => {
          // Never keep reporting stale timings if readback becomes unavailable.
          this.enabled = false;
          this.reset();
        })
        .finally(() => {
          this.pending = undefined;
        });
    }
    this.backend.trackTimestamp = false;
  }

  private async readFrame(buffer: TimestampBufferLike, count: number, rimDrawn: boolean): Promise<void> {
    const samples = this.samples;
    await this.renderer.resolveTimestampsAsync();
    // Reuse Three's readback buffer. No second GPU submission, render pass or
    // allocation. While mapped, skip sampling entirely on subsequent draws.
    const mapReadMode = (globalThis as { GPUMapMode?: { READ: number } }).GPUMapMode?.READ ?? 1;
    await buffer.mapAsync(mapReadMode, 0, count * 8);
    try {
      if (samples !== this.samples) return; // avatar, quality or size changed
      const ticks = new BigUint64Array(buffer.getMappedRange(0, count * 8));
      if (count < 2 || ticks.length < count) return;
      let first = ticks[0]!;
      let last = ticks[1]!;
      for (let i = 0; i + 1 < count; i += 2) {
        const start = ticks[i]!;
        const end = ticks[i + 1]!;
        if (end < start) return;
        if (start < first) first = start;
        if (end > last) last = end;
      }
      if (last <= first) return;
      this.lastMs = Number(last - first) / 1e6;
      samples[this.count++ % 180] = this.lastMs;
      // The rim is always the first submission when its cached depth is dirty.
      this.rimMs = rimDrawn ? Number(ticks[1]! - ticks[0]!) / 1e6 : 0;
    } finally {
      buffer.unmap();
    }
  }

  metrics(): PortraitGpuTimingMetrics {
    const sorted = this.samples.slice().sort((a, b) => a - b);
    const n = sorted.length;
    return {
      gpuFrameTimingAvailable: this.enabled,
      gpuFrameSamples: this.count,
      gpuFrameLastMs: this.lastMs,
      gpuFrameMedianMs: n ? (sorted[(n - 1) >> 1]! + sorted[n >> 1]!) / 2 : null,
      gpuFrameP95Ms: n ? sorted[Math.ceil(n * 0.95) - 1]! : null,
      rimDepthPassLastMs: this.rimMs,
    };
  }
}
