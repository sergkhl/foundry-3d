import type { Camera, Node, PassNode, TextureNode } from 'three/webgpu';
import { type default as SharpenNode } from 'three/addons/tsl/display/SharpenNode.js';
import { type default as TRAANode } from 'three/addons/tsl/display/TRAANode.js';
import type { ForwardScenePassHandle } from './forwardScenePass.ts';
export declare const HAIR_QUALITY_TIERS: readonly ['mobile', 'standard', 'ultra', 'film16spp'];
export type HairQualityTier = (typeof HAIR_QUALITY_TIERS)[number];
export type HairAlphaMode = 'opaque' | 'mask' | 'alphaHash';
export type HairGeometryStyle = 'cards' | 'sculpted';
/** Default alphaTest cutoff for Standard and Mobile hybrid V-cambered hair cards. */
export declare const DEFAULT_HAIR_ALPHA_CUTOFF = 0.38;
/** Retain r187 depth rejection and favor the current frame sooner during fast motion. */
export declare const DEFAULT_DESKTOP_ULTRA_TRAA_TUNING: Readonly<{
    depthThreshold: 0.0005;
    edgeDepthDiff: 0.001;
    maxVelocityLength: 48;
    useSubpixelCorrection: true;
}>;
/** Match Standard's FSR1 RCAS strength, with noise attenuation for alphaHash edges. */
export declare const DEFAULT_DESKTOP_ULTRA_RCAS_SHARPNESS = 0.2;
export declare const DEFAULT_DESKTOP_ULTRA_RCAS_DENOISE = true;
export interface ResolveHairAlphaModeOptions {
    /** Target rendering quality tier. */
    tier: HairQualityTier;
    /** True for offline 16spp film exports, promoting hair cards to `'alphaHash'`. */
    isFilmExport?: boolean;
    /**
     * Opt-in Desktop Ultra TRAA. Honored ONLY when `tier === 'ultra'` and hair uses cards.
     * Never enabled on `'mobile'`, `'standard'`, or `'film16spp'`.
     */
    enableTraa?: boolean;
    /**
     * `'cards'` for hybrid V-cambered hair cards (default), or `'sculpted'` for solid
     * sculpted anime hair meshes / opaque mobile fallback.
     */
    geometryStyle?: HairGeometryStyle;
    /** Force opaque TBDR Early-Z fallback (for example low-end mobile or VR sculpted fallback). */
    opaqueFallback?: boolean;
    /** Override alphaTest cutoff for `'mask'` mode (clamped to [0, 1], default: 0.38). */
    alphaCutoff?: number;
}
export interface HairAlphaResolution {
    readonly tier: HairQualityTier;
    readonly alphaMode: HairAlphaMode;
    /** Alpha cutoff threshold (`0.38` default for `'mask'`, `0` for `'opaque'` and `'alphaHash'`). */
    readonly alphaCutoff: number;
    /** True when Three.js `material.alphaHash` should be enabled. */
    readonly alphaHash: boolean;
    /** True when hair cards should render double-sided (`DoubleSide`). */
    readonly doubleSide: boolean;
    /** True ONLY for opt-in Desktop Ultra TRAA; always false on mobile, standard, and film16spp. */
    readonly useTraa: boolean;
    /** True when the forward scene pass must attach the `velocity` MRT output. */
    readonly requiresVelocityMrt: boolean;
    /** True when the forward scene pass must disable MSAA (`samples: 0`) for TRAA compatibility. */
    readonly disableMsaa: boolean;
}
/**
 * Three.js r187 TRAANode with the runtime methods (`getTextureNode`, `setSize`, `dispose`)
 * that are present in `three/addons/tsl/display/TRAANode.js` but omitted in `@types/three`.
 */
export type DesktopUltraTraaNode = TRAANode & {
    getTextureNode(): TextureNode;
    setSize(width: number, height: number): void;
    dispose(): void;
};
interface DesktopUltraOptions {
    /** Only an explicit 'ultra' tier enables the effect. */
    tier?: HairQualityTier;
    /** Bypass the effect on mobile even when the tier is 'ultra'. */
    isMobile?: boolean;
    /** Pass false to disable this effect independently. */
    enabled?: boolean;
}
export interface DesktopUltraTraaOptions extends DesktopUltraOptions {
    /** Depth discontinuity threshold above which history is invalidated (default: 0.0005). */
    depthThreshold?: number;
    /** 3x3 neighborhood depth diff classifying an edge pixel (default: 0.001). */
    edgeDepthDiff?: number;
    /** Velocity pixel length where history weight drops to zero (default: 48). */
    maxVelocityLength?: number;
    /** Reduce blur under subpixel motion (default: true). */
    useSubpixelCorrection?: boolean;
}
export type DesktopUltraRcasNode = SharpenNode;
export interface DesktopUltraRcasOptions extends DesktopUltraOptions {
    /** RCAS stops in [0, 2]. A live node can change strength without resetting TRAA. */
    sharpness?: number | Node<'float'>;
    /** Attenuate sharpening in noisy parts of the resolved image (default: true). */
    denoise?: boolean;
}
export type TraaScenePassSource = ForwardScenePassHandle | PassNode;
/**
 * Resolves the canonical hair alpha mode and temporal AA requirements across quality tiers:
 * - Sculpted anime hair (`geometryStyle: 'sculpted'`) or `opaqueFallback: true` -> `'opaque'`
 * - Offline 16spp film exports (`tier: 'film16spp'` or `isFilmExport: true`) -> `'alphaHash'`
 * - Desktop Ultra opt-in TRAA (`tier: 'ultra'` and `enableTraa: true`) -> `'alphaHash'` + TRAA
 * - Standard / Mobile (and Ultra without opt-in TRAA) hybrid V-cambered hair cards -> `'mask'` (`alphaCutoff: 0.38`)
 *
 * TRAA is strictly Desktop Ultra opt-in only and is never enabled on `'mobile'` or `'standard'`.
 */
export declare function resolveHairAlphaMode(options: ResolveHairAlphaModeOptions): HairAlphaResolution;
/**
 * Checks whether a `ForwardScenePassHandle` or raw Three.js `PassNode` has a `velocity`
 * MRT attachment configured.
 */
export declare function hasVelocityMrt(source: TraaScenePassSource): boolean;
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
export declare function createDesktopUltraTraaNode(scenePassSource: TraaScenePassSource, camera: Camera, options?: DesktopUltraTraaOptions): DesktopUltraTraaNode | null;
/**
 * Sharpen a TRAA result or its resolved texture. Passing the texture to sharpen()
 * avoids an extra implicit render target. Dispose the returned node separately.
 */
export declare function createDesktopUltraRcasNode(source: DesktopUltraTraaNode | TextureNode | null, options?: DesktopUltraRcasOptions): DesktopUltraRcasNode | null;
/**
 * Safely shrink and dispose Three.js r188 TRAANode internal previous-depth history targets
 * (`_reprojection._previousDepthRenderTarget` and its `depthTexture`) when parking an Ultra
 * TRAA pipeline to Standard without disposing the reusable node graph.
 */
export declare function releaseTraaDepthHistory(traa: unknown): void;
export {};
