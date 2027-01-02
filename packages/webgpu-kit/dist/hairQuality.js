import { sharpen } from 'three/addons/tsl/display/SharpenNode.js';
import { traa } from 'three/addons/tsl/display/TRAANode.js';
export const HAIR_QUALITY_TIERS = ['mobile', 'standard', 'ultra', 'film16spp'];
/** Default alphaTest cutoff for Standard and Mobile hybrid V-cambered hair cards. */
export const DEFAULT_HAIR_ALPHA_CUTOFF = 0.38;
/** Retain r187 depth rejection and favor the current frame sooner during fast motion. */
export const DEFAULT_DESKTOP_ULTRA_TRAA_TUNING = Object.freeze({
    depthThreshold: 0.0005,
    edgeDepthDiff: 0.001,
    maxVelocityLength: 48,
    useSubpixelCorrection: true,
});
/** Match Standard's FSR1 RCAS strength, with noise attenuation for alphaHash edges. */
export const DEFAULT_DESKTOP_ULTRA_RCAS_SHARPNESS = 0.2;
export const DEFAULT_DESKTOP_ULTRA_RCAS_DENOISE = true;
function isDesktopUltra(options) {
    return options?.tier === 'ultra' && options.isMobile !== true && options.enabled !== false;
}
function clamp01(value) {
    if (!Number.isFinite(value))
        return DEFAULT_HAIR_ALPHA_CUTOFF;
    if (value <= 0)
        return 0;
    if (value >= 1)
        return 1;
    return value;
}
function isForwardScenePassHandle(source) {
    return 'scenePass' in source && 'colorNode' in source;
}
/**
 * Resolves the canonical hair alpha mode and temporal AA requirements across quality tiers:
 * - Sculpted anime hair (`geometryStyle: 'sculpted'`) or `opaqueFallback: true` -> `'opaque'`
 * - Offline 16spp film exports (`tier: 'film16spp'` or `isFilmExport: true`) -> `'alphaHash'`
 * - Desktop Ultra opt-in TRAA (`tier: 'ultra'` and `enableTraa: true`) -> `'alphaHash'` + TRAA
 * - Standard / Mobile (and Ultra without opt-in TRAA) hybrid V-cambered hair cards -> `'mask'` (`alphaCutoff: 0.38`)
 *
 * TRAA is strictly Desktop Ultra opt-in only and is never enabled on `'mobile'` or `'standard'`.
 */
export function resolveHairAlphaMode(options) {
    const { tier, isFilmExport = false, enableTraa = false, geometryStyle = 'cards', opaqueFallback = false, alphaCutoff = DEFAULT_HAIR_ALPHA_CUTOFF, } = options;
    if (geometryStyle === 'sculpted' || opaqueFallback) {
        return {
            tier,
            alphaMode: 'opaque',
            alphaCutoff: 0,
            alphaHash: false,
            doubleSide: false,
            useTraa: false,
            requiresVelocityMrt: false,
            disableMsaa: false,
        };
    }
    if (tier === 'film16spp' || isFilmExport) {
        return {
            tier,
            alphaMode: 'alphaHash',
            alphaCutoff: 0,
            alphaHash: true,
            doubleSide: true,
            useTraa: false,
            requiresVelocityMrt: false,
            disableMsaa: false,
        };
    }
    if (tier === 'ultra' && enableTraa) {
        return {
            tier,
            alphaMode: 'alphaHash',
            alphaCutoff: 0,
            alphaHash: true,
            doubleSide: true,
            useTraa: true,
            requiresVelocityMrt: true,
            disableMsaa: true,
        };
    }
    return {
        tier,
        alphaMode: 'mask',
        alphaCutoff: clamp01(alphaCutoff),
        alphaHash: false,
        doubleSide: true,
        useTraa: false,
        requiresVelocityMrt: false,
        disableMsaa: false,
    };
}
/**
 * Checks whether a `ForwardScenePassHandle` or raw Three.js `PassNode` has a `velocity`
 * MRT attachment configured.
 */
export function hasVelocityMrt(source) {
    if (isForwardScenePassHandle(source)) {
        return source.hasVelocity && source.velocityNode !== null;
    }
    const mrtNode = source.getMRT();
    if (!mrtNode)
        return false;
    if (typeof mrtNode.has === 'function') {
        return mrtNode.has('velocity');
    }
    return Boolean(mrtNode.outputNodes && 'velocity' in mrtNode.outputNodes);
}
/**
 * Wraps Three.js 0.187.0 `TRAANode` (`three/addons/tsl/display/TRAANode.js`) for opt-in
 * Desktop Ultra temporal reprojection anti-aliasing when a `velocity` MRT output is attached.
 *
 * Returns `null` (allocating zero GPU render targets) if:
 * - `options.enabled === false`, `options.isMobile === true`, or `options.tier` is not `'ultra'`
 * - the pass is already disposed
 * - `velocity` MRT is not attached to `scenePass`
 * - `depth` buffer/texture is unavailable on `scenePass`
 *
 * Enforces `samples = 0` on the source pass render target as required by Three.js `TRAANode`.
 */
export function createDesktopUltraTraaNode(scenePassSource, camera, options) {
    if (!isDesktopUltra(options))
        return null;
    if (isForwardScenePassHandle(scenePassSource)) {
        if (scenePassSource.disposed || !scenePassSource.hasVelocity || !scenePassSource.velocityNode || !scenePassSource.depthNode) {
            return null;
        }
        // Three.js TRAANode requires MSAA disabled on the beauty/depth pass.
        const passNode = scenePassSource.scenePass;
        passNode.options = { ...passNode.options, samples: 0 };
        passNode.renderTarget.samples = 0;
        const node = traa(scenePassSource.colorNode, scenePassSource.depthNode, scenePassSource.velocityNode, camera);
        applyTraaTuning(node, options);
        return node;
    }
    if (!hasVelocityMrt(scenePassSource)) {
        return null;
    }
    if (!scenePassSource.renderTarget.depthTexture) {
        return null;
    }
    scenePassSource.options = { ...scenePassSource.options, samples: 0 };
    scenePassSource.renderTarget.samples = 0;
    const beautyNode = scenePassSource.getTextureNode('output');
    const depthNode = scenePassSource.getTextureNode('depth');
    const velocityNode = scenePassSource.getTextureNode('velocity');
    const node = traa(beautyNode, depthNode, velocityNode, camera);
    applyTraaTuning(node, options);
    return node;
}
function applyTraaTuning(node, options) {
    const defaults = DEFAULT_DESKTOP_ULTRA_TRAA_TUNING;
    node.depthThreshold = options.depthThreshold ?? defaults.depthThreshold;
    node.edgeDepthDiff = options.edgeDepthDiff ?? defaults.edgeDepthDiff;
    node.maxVelocityLength = options.maxVelocityLength ?? defaults.maxVelocityLength;
    node.useSubpixelCorrection = options.useSubpixelCorrection ?? defaults.useSubpixelCorrection;
}
/**
 * Sharpen a TRAA result or its resolved texture. Passing the texture to sharpen()
 * avoids an extra implicit render target. Dispose the returned node separately.
 */
export function createDesktopUltraRcasNode(source, options) {
    if (!isDesktopUltra(options) || !source)
        return null;
    const texture = 'isTRAANode' in source ? source.getTextureNode() : source;
    const sharpness = options.sharpness ?? DEFAULT_DESKTOP_ULTRA_RCAS_SHARPNESS;
    return sharpen(texture, typeof sharpness !== 'number' ? sharpness.clamp(0, 2)
        : Number.isFinite(sharpness) ? Math.max(0, Math.min(2, sharpness)) : DEFAULT_DESKTOP_ULTRA_RCAS_SHARPNESS, options.denoise ?? DEFAULT_DESKTOP_ULTRA_RCAS_DENOISE);
}
/**
 * Safely shrink and dispose Three.js r188 TRAANode internal previous-depth history targets
 * (`_reprojection._previousDepthRenderTarget` and its `depthTexture`) when parking an Ultra
 * TRAA pipeline to Standard without disposing the reusable node graph.
 */
export function releaseTraaDepthHistory(traa) {
    if (!traa || typeof traa !== 'object')
        return;
    const prevDepth = traa._reprojection?._previousDepthRenderTarget;
    prevDepth?.setSize?.(1, 1);
    prevDepth?.depthTexture?.dispose?.();
    prevDepth?.dispose?.();
}
