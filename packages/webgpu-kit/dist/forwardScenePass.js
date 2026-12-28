import { emissive, mrt, output, pass, velocity } from 'three/tsl';
import { quickYields, waitForGpuDone } from './safariCompile.js';
function sanitizeResolutionScale(scale) {
    if (!Number.isFinite(scale) || scale <= 0) {
        throw new RangeError(`ForwardScenePass resolutionScale must be a positive finite number, received ${scale}.`);
    }
    return scale;
}
function sanitizeDimension(value) {
    if (!Number.isFinite(value))
        return 1;
    return Math.max(1, Math.floor(value));
}
/**
 * Creates a canonical, decoupled forward scene pass (`Three.js r187 PassNode`) that executes
 * cleanly BEFORE any optional `PostPipeline`.
 *
 * Intentionally carries zero post-processing imports (no bloom, upscaler, blur, or RenderPipeline)
 * so consumers can wire optional desktop post-processing downstream OR bypass post-processing in
 * one flag for future stereo XR compositors (Meta VR Glasses).
 *
 * Only allocates extra MRT attachments (`emissive`, `velocity`) when explicitly requested so
 * WebGPU render pipeline attachment layouts stay minimal and match shaders cleanly.
 */
export function createForwardScenePass(scene, camera, options = {}) {
    const depthBuffer = options.depthBuffer ?? options.passOptions?.depthBuffer ?? true;
    const stencilBuffer = options.stencilBuffer ?? options.passOptions?.stencilBuffer ?? false;
    const enableEmissive = options.emissive === true;
    const enableVelocity = options.velocity === true;
    const passOptions = {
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
        const mrtOutputs = { output };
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
        setResolutionScale(scale) {
            if (isDisposed)
                return;
            scenePass.setResolutionScale(sanitizeResolutionScale(scale));
        },
        getResolutionScale() {
            return scenePass.getResolutionScale();
        },
        setSize(width, height) {
            if (isDisposed)
                return;
            scenePass.setSize(sanitizeDimension(width), sanitizeDimension(height));
        },
        async compileAsync(renderer, compileOptions = {}) {
            if (isDisposed)
                return;
            if (compileOptions.installQuickYields !== false) {
                quickYields(compileOptions.yieldScope);
            }
            await scenePass.compileAsync(renderer);
            if (compileOptions.waitForGpu === true) {
                await waitForGpuDone(renderer);
            }
        },
        renderDirect(renderer) {
            if (isDisposed)
                return;
            renderer.render(scene, camera);
        },
        dispose() {
            if (isDisposed)
                return;
            isDisposed = true;
            scenePass.dispose();
        },
    };
}
