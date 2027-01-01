import type { Camera, Node, PassNode, TextureNode } from 'three/webgpu';
import { sharpen, type default as SharpenNode } from 'three/addons/tsl/display/SharpenNode.js';
import { traa, type default as TRAANode } from 'three/addons/tsl/display/TRAANode.js';
import type { ForwardScenePassHandle } from './forwardScenePass.ts';

export const HAIR_QUALITY_TIERS = ['mobile', 'standard', 'ultra', 'film16spp'] as const;

export type HairQualityTier = (typeof HAIR_QUALITY_TIERS)[number];

export type HairAlphaMode = 'opaque' | 'mask' | 'alphaHash';

export type HairGeometryStyle = 'cards' | 'sculpted';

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

function isDesktopUltra<T extends DesktopUltraOptions>(options?: T): options is T & { tier: 'ultra' } {
  return options?.tier === 'ultra' && options.isMobile !== true && options.enabled !== false;
}

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return DEFAULT_HAIR_ALPHA_CUTOFF;
  if (value <= 0) return 0;
  if (value >= 1) return 1;
  return value;
}

function isForwardScenePassHandle(source: TraaScenePassSource): source is ForwardScenePassHandle {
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
export function resolveHairAlphaMode(options: ResolveHairAlphaModeOptions): HairAlphaResolution {
  const {
    tier,
    isFilmExport = false,
    enableTraa = false,
    geometryStyle = 'cards',
    opaqueFallback = false,
    alphaCutoff = DEFAULT_HAIR_ALPHA_CUTOFF,
  } = options;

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
export function hasVelocityMrt(source: TraaScenePassSource): boolean {
  if (isForwardScenePassHandle(source)) {
    return source.hasVelocity && source.velocityNode !== null;
  }
  const mrtNode = source.getMRT();
  if (!mrtNode) return false;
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
export function createDesktopUltraTraaNode(
  scenePassSource: TraaScenePassSource,
  camera: Camera,
  options?: DesktopUltraTraaOptions,
): DesktopUltraTraaNode | null {
  if (!isDesktopUltra(options)) return null;

  if (isForwardScenePassHandle(scenePassSource)) {
    if (scenePassSource.disposed || !scenePassSource.hasVelocity || !scenePassSource.velocityNode || !scenePassSource.depthNode) {
      return null;
    }

    // Three.js TRAANode requires MSAA disabled on the beauty/depth pass.
    const passNode = scenePassSource.scenePass;
    passNode.options = { ...passNode.options, samples: 0 };
    passNode.renderTarget.samples = 0;

    const node = traa(
      scenePassSource.colorNode,
      scenePassSource.depthNode,
      scenePassSource.velocityNode,
      camera,
    ) as DesktopUltraTraaNode;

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

  const node = traa(beautyNode, depthNode, velocityNode, camera) as DesktopUltraTraaNode;
  applyTraaTuning(node, options);
  return node;
}

function applyTraaTuning(node: DesktopUltraTraaNode, options: DesktopUltraTraaOptions): void {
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
export function createDesktopUltraRcasNode(
  source: DesktopUltraTraaNode | TextureNode | null,
  options?: DesktopUltraRcasOptions,
): DesktopUltraRcasNode | null {
  if (!isDesktopUltra(options) || !source) return null;

  const texture = 'isTRAANode' in source ? source.getTextureNode() : source;
  const sharpness = options.sharpness ?? DEFAULT_DESKTOP_ULTRA_RCAS_SHARPNESS;
  return sharpen(
    texture,
    typeof sharpness !== 'number' ? sharpness.clamp(0, 2)
      : Number.isFinite(sharpness) ? Math.max(0, Math.min(2, sharpness)) : DEFAULT_DESKTOP_ULTRA_RCAS_SHARPNESS,
    options.denoise ?? DEFAULT_DESKTOP_ULTRA_RCAS_DENOISE,
  );
}

/**
 * Safely shrink and dispose Three.js r188 TRAANode internal previous-depth history targets
 * (`_reprojection._previousDepthRenderTarget` and its `depthTexture`) when parking an Ultra
 * TRAA pipeline to Standard without disposing the reusable node graph.
 */
export function releaseTraaDepthHistory(traa: unknown): void {
  if (!traa || typeof traa !== 'object') return;
  const prevDepth = (traa as {
    _reprojection?: {
      _previousDepthRenderTarget?: {
        setSize?: (w: number, h: number) => void;
        dispose?: () => void;
        depthTexture?: { dispose?: () => void };
      };
    };
  })._reprojection?._previousDepthRenderTarget;
  prevDepth?.setSize?.(1, 1);
  prevDepth?.depthTexture?.dispose?.();
  prevDepth?.dispose?.();
}
