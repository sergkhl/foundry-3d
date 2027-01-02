import { GPUTimer, RGFormat, RenderPipeline } from 'three/webgpu';
import { Fn, If, ivec2, renderOutput, rtt, textureLoad, textureSize, uniform, uv, vec2, vec4 } from 'three/tsl';
import { DEFAULT_DESKTOP_ULTRA_RCAS_SHARPNESS, createDesktopUltraRcasNode, createDesktopUltraTraaNode, createForwardScenePass, releaseTraaDepthHistory, resolveHairAlphaMode, } from '@foundry-3d/webgpu-kit';
import { rimMeasurements, ultraPipelines } from './studioDepth.js';
/**
 * Resolve hair alpha mode, micro-strand density, and realistic Ultra feature gates
 * from the active quality mode and portrait bust manifest.
 */
export function resolvePortraitQualitySettings(mode, manifest) {
    const ultra = mode === 'desktop-ultra';
    const hair = resolveHairAlphaMode({
        tier: ultra ? 'ultra' : 'standard',
        enableTraa: ultra,
        geometryStyle: manifest.geometry?.hasHairCards ? 'cards' : 'sculpted',
    });
    const realisticUltra = manifest.style === 'realistic' && ultra;
    const microStrandTier = realisticUltra ? 'ultra' : 'standard';
    return {
        ...hair,
        realisticUltra,
        microStrandTier,
        alphaToCoverage: manifest.style === 'realistic' && hair.alphaMode === 'mask',
    };
}
/**
 * Build the Desktop Ultra portrait post-processing pass: forward beauty + velocity MRT,
 * TRAA temporal reprojection, tone-mapped LDR conversion before adaptive RCAS sharpening
 * (preventing FSR1 RCAS limiter inversion on HDR studio highlights), and a silhouette
 * disocclusion clamp that suppresses single-pixel hair fireflies while preserving eye catchlights.
 */
export function createPortraitUltraPass(renderer, rig) {
    const forward = createForwardScenePass(rig.scene, rig.camera, {
        name: 'Portrait beauty',
        velocity: true,
        depthBuffer: true,
        samples: 0,
    });
    // r188 emits vec2 NDC motion and Reprojection reads only velocity.xy.
    // Keep both signed half floats at full resolution without unused Z and W.
    if (forward.velocityNode)
        forward.velocityNode.value.format = RGFormat;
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
    const ldr = renderOutput(traa.getTextureNode());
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
        const size = vec2(textureSize(resolved));
        const pixel = uv().mul(size).floor();
        const z = textureLoad(depth.value, ivec2(pixel)).r;
        const fromClearDepth = renderer.reversedDepthBuffer ? z : z.oneMinus();
        // At a silhouette the clear value falls inside this pixel's depth range.
        If(realistic.and(fromClearDepth.lessThanEqual(fromClearDepth.fwidth())), () => {
            const at = (x, y) => {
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
        setActive(active) {
            if (active) {
                ultraPipelines.set(renderer, rig);
            }
            else if (ultraPipelines.get(renderer) === rig) {
                ultraPipelines.delete(renderer);
            }
        },
        reset() {
            if (ultraPipelines.get(renderer) === rig)
                ultraPipelines.delete(renderer);
            // setSize releases the resident targets and invalidates temporal history.
            // Reuse the node graph so toggling Ultra never accumulates per-pass bindings.
            forward.setSize(1, 1);
            traa.setSize(1, 1);
            releaseTraaDepthHistory(traa);
            toneMapped.setSize(1, 1);
            rcas.setSize(1, 1);
        },
        dispose() {
            if (ultraPipelines.get(renderer) === rig)
                ultraPipelines.delete(renderer);
            pipeline.dispose();
            rcas.dispose();
            toneMapped.dispose();
            traa.dispose();
            forward.dispose();
        },
    };
}
/**
 * Three.js r188 `THREE.GPUTimer` frame and rim-pass GPU timing collector for portrait frames.
 * Handles overlapping async readbacks, resets across avatar/quality swaps, and unsupported backends
 * cleanly without accessing private renderer internals.
 */
export class PortraitGpuTimings {
    renderer;
    frameTimer;
    rimTimer;
    maxInFlight;
    enabled;
    frameActive = false;
    rimActive = false;
    rimMeasuredThisFrame = false;
    generation = 0;
    inFlight = new Set();
    samples = [];
    pending;
    count = 0;
    lastMs = null;
    rimMs = null;
    measureRim = (draw) => {
        this.beginRimTimer();
        try {
            return draw();
        }
        finally {
            this.endRimTimer();
        }
    };
    constructor(renderer, options = {}) {
        this.renderer = renderer;
        this.maxInFlight = Math.max(1, options.maxInFlight ?? 8);
        this.enabled = typeof renderer.hasFeature === 'function' && renderer.hasFeature('timestamp-query');
        const createTimer = options.createTimer ?? ((r) => new GPUTimer(r));
        if (this.enabled) {
            this.frameTimer = createTimer(renderer);
            this.rimTimer = createTimer(renderer);
        }
        else {
            this.frameTimer = null;
            this.rimTimer = null;
        }
    }
    reset() {
        this.clearRimScope();
        this.generation++;
        this.samples = [];
        this.count = 0;
        this.lastMs = this.rimMs = null;
    }
    startFrame() {
        if (!this.enabled || !this.frameTimer || this.frameActive || this.inFlight.size >= this.maxInFlight)
            return;
        try {
            this.frameTimer.begin();
            this.frameActive = true;
            this.rimMeasuredThisFrame = false;
        }
        catch {
            this.frameActive = false;
        }
    }
    startRimPass() {
        if (!this.enabled || !this.rimTimer || this.rimActive || this.inFlight.size >= this.maxInFlight)
            return;
        if (ultraPipelines.has(this.renderer)) {
            // The paired pipeline may encode the rim inside the beauty render.
            // Scope the nested timer to that draw. The frame timer stays live
            // from startFrame through the final canvas pass in either order.
            rimMeasurements.set(this.renderer, this.measureRim);
            return;
        }
        this.beginRimTimer();
    }
    beginRimTimer() {
        if (!this.enabled || !this.rimTimer || this.rimActive || this.inFlight.size >= this.maxInFlight)
            return;
        try {
            this.rimTimer.begin();
            this.rimActive = true;
        }
        catch {
            this.rimActive = false;
        }
    }
    finishRimPass() {
        this.clearRimScope();
        this.endRimTimer();
    }
    clearRimScope() {
        if (rimMeasurements.get(this.renderer) === this.measureRim)
            rimMeasurements.delete(this.renderer);
    }
    endRimTimer() {
        if (!this.rimActive || !this.rimTimer)
            return;
        this.rimActive = false;
        this.rimMeasuredThisFrame = true;
        const gen = this.generation;
        let endPromise;
        try {
            endPromise = Promise.resolve(this.rimTimer.end());
        }
        catch {
            this.disableAndReset();
            return;
        }
        const work = endPromise
            .then((result) => {
            if (gen !== this.generation || !result)
                return;
            if (Number.isFinite(result.delta) && result.delta >= 0) {
                this.rimMs = result.delta;
            }
        })
            .catch(() => {
            if (gen === this.generation)
                this.disableAndReset();
        });
        this.trackPending(work);
    }
    finishFrame(rimDrawn = false) {
        this.finishRimPass();
        if (!this.frameActive || !this.frameTimer)
            return;
        this.frameActive = false;
        const gen = this.generation;
        const rimMeasured = this.rimMeasuredThisFrame;
        this.rimMeasuredThisFrame = false;
        let endPromise;
        try {
            endPromise = Promise.resolve(this.frameTimer.end());
        }
        catch {
            this.disableAndReset();
            return;
        }
        const work = endPromise
            .then((result) => {
            if (gen !== this.generation)
                return;
            if (!result) {
                if (!rimDrawn)
                    this.rimMs = 0;
                return;
            }
            if (!Number.isFinite(result.delta) || result.delta <= 0)
                return;
            this.lastMs = result.delta;
            this.samples[this.count++ % 180] = result.delta;
            if (!rimDrawn) {
                this.rimMs = 0;
            }
            else if (!rimMeasured) {
                this.rimMs = null;
            }
        })
            .catch(() => {
            // Never keep reporting stale timings if readback fails or the device is lost.
            if (gen === this.generation)
                this.disableAndReset();
        });
        this.trackPending(work);
    }
    disableAndReset() {
        this.enabled = false;
        this.frameActive = false;
        this.rimActive = false;
        this.rimMeasuredThisFrame = false;
        this.reset();
    }
    trackPending(work) {
        const tracked = work.finally(() => {
            this.inFlight.delete(tracked);
            if (this.inFlight.size === 0)
                this.pending = undefined;
        });
        this.inFlight.add(tracked);
        this.pending = Promise.all(this.inFlight).then(() => { });
    }
    metrics() {
        const sorted = this.samples.slice().sort((a, b) => a - b);
        const n = sorted.length;
        let sum = 0;
        for (let i = 0; i < n; i++)
            sum += sorted[i];
        return {
            gpuFrameTimingAvailable: this.enabled,
            gpuFrameSamples: this.count,
            gpuFrameLastMs: this.lastMs,
            gpuFrameAvgMs: n ? sum / n : null,
            gpuFrameMedianMs: n ? (sorted[(n - 1) >> 1] + sorted[n >> 1]) / 2 : null,
            gpuFrameP95Ms: n ? sorted[Math.ceil(n * 0.95) - 1] : null,
            rimDepthPassLastMs: this.rimMs,
        };
    }
}
