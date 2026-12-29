import { RenderPipeline, type UniformNode, type WebGPURenderer } from 'three/webgpu';
import { type ForwardScenePassHandle, type HairAlphaResolution } from '@foundry-3d/webgpu-kit';
import type { MicroStrandTier } from './microStrandRibbons.js';
import type { PortraitStudioRig, PortraitStyle } from './portraitStudioRig.js';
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
export declare class PortraitGpuTimings {
    private readonly renderer;
    private readonly backend;
    private enabled;
    private samples;
    pending?: Promise<void>;
    private count;
    private lastMs;
    private rimMs;
    constructor(renderer: WebGPURenderer);
    reset(): void;
    startFrame(): void;
    finishFrame(rimDrawn: boolean): void;
    private readFrame;
    metrics(): PortraitGpuTimingMetrics;
}
