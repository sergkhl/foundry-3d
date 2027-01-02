import { RenderPipeline, type UniformNode, type WebGPURenderer } from 'three/webgpu';
import { type ForwardScenePassHandle, type HairAlphaResolution } from '@foundry-3d/webgpu-kit';
import type { MicroStrandTier } from './microStrandRibbons.ts';
import type { PortraitStudioRig, PortraitStyle } from './portraitStudioRig.ts';
export type PortraitQualityMode = 'standard' | 'desktop-ultra';
export interface PortraitQualityManifest {
    readonly style: PortraitStyle;
    readonly geometry?: {
        readonly hasHairCards?: boolean;
    };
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
export declare function resolvePortraitQualitySettings(mode: PortraitQualityMode, manifest: PortraitQualityManifest): PortraitQualitySettings;
export interface PortraitUltraPass {
    readonly forward: ForwardScenePassHandle;
    readonly pipeline: RenderPipeline;
    readonly realistic: UniformNode<'bool', boolean>;
    /** Mark this Ultra pass active/dormant for studio rim depth scheduling without disposing its pipelines. */
    setActive(active: boolean): void;
    reset(): void;
    dispose(): void;
}
/**
 * Build the Desktop Ultra portrait post-processing pass: forward beauty + velocity MRT,
 * TRAA temporal reprojection, tone-mapped LDR conversion before adaptive RCAS sharpening
 * (preventing FSR1 RCAS limiter inversion on HDR studio highlights), and a silhouette
 * disocclusion clamp that suppresses single-pixel hair fireflies while preserving eye catchlights.
 */
export declare function createPortraitUltraPass(renderer: WebGPURenderer, rig: PortraitStudioRig): PortraitUltraPass;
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
export declare class PortraitGpuTimings {
    private readonly renderer;
    private readonly frameTimer;
    private readonly rimTimer;
    private readonly maxInFlight;
    private enabled;
    private frameActive;
    private rimActive;
    private rimMeasuredThisFrame;
    private generation;
    private readonly inFlight;
    private samples;
    pending?: Promise<void>;
    private count;
    private lastMs;
    private rimMs;
    private readonly measureRim;
    constructor(renderer: WebGPURenderer, options?: PortraitGpuTimingsOptions);
    reset(): void;
    startFrame(): void;
    startRimPass(): void;
    private beginRimTimer;
    finishRimPass(): void;
    private clearRimScope;
    private endRimTimer;
    finishFrame(rimDrawn?: boolean): void;
    private disableAndReset;
    private trackPending;
    metrics(): PortraitGpuTimingMetrics;
}
