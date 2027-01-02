/**
 * Zero-Three.js, zero-XPBD declarative cloth configuration contract and parser.
 * Safe to import on Standard and Mobile tiers with 0 B of OpenClothSim bundled.
 */
/** Hard upper bound on XPBD panel vertices (dense fitted garments > 300 verts are rejected). */
export declare const DECLARATIVE_CLOTH_MAX_VERTICES = 300;
/** Hard cap on simultaneously active XPBD cloth panels per avatar/controller. */
export declare const DECLARATIVE_CLOTH_MAX_ACTIVE_PANELS = 1;
export type DeclarativeClothTier = 'mobile' | 'standard' | 'desktop-ultra' | 'ultra';
/** Locked declarative cloth manifest contract synchronized across asset manifests and WebGPU consumers. */
export interface DeclarativeClothSimConfig {
    readonly panelMesh: string;
    readonly yokeMesh?: string;
    readonly anchorBone: string;
    readonly vertexCount?: number;
    readonly pinUvVThreshold?: number;
    readonly maxDistanceM?: number;
    readonly particleRadiusM?: number;
    readonly damping?: number;
    readonly poseDamping?: number;
    readonly friction?: number;
    readonly substeps?: number;
    readonly iterations?: number;
    readonly stretchCompliance?: number;
    readonly bendCompliance?: number;
    readonly hullBones?: readonly string[];
    readonly skinMarginM?: number;
    readonly fallback?: 'VRMC_springBone';
    readonly maxActivePanels?: number;
}
export declare const DEFAULT_DECLARATIVE_CLOTH_PARAMS: Readonly<{
    pinUvVThreshold: 0.93;
    maxDistanceM: 0.28;
    particleRadiusM: 0.009;
    damping: 0.036;
    poseDamping: 0.09;
    friction: 0.14;
    substeps: 4;
    iterations: 3;
    stretchCompliance: 0.00001;
    bendCompliance: 0.24;
    skinMarginM: 0.024;
    fallback: 'VRMC_springBone';
    maxActivePanels: 1;
}>;
export declare function shouldEnableOpenClothSim(tier: DeclarativeClothTier, optIn: boolean): boolean;
/**
 * Safely parse and validate a declarative cloth manifest (`metadata.clothSim` or glTF extras).
 * Returns `null` when absent, malformed, disabled, or when `vertexCount > 300` (hard-rejecting
 * dense fitted meshes from XPBD simulation).
 */
export declare function parseDeclarativeClothConfig(metadataOrExtras: unknown): DeclarativeClothSimConfig | null;
/** Alias for `parseDeclarativeClothConfig` matching `DeclarativeClothSimConfig`. */
export declare const parseDeclarativeClothSimConfig: typeof parseDeclarativeClothConfig;
