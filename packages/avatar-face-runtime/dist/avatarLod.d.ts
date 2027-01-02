import { LOD, NodeMaterial, type Object3D } from 'three/webgpu';
export interface AvatarLodLevel {
    /** Scene subtree (e.g., BakedAvatar.group or Mesh) rendered at this LOD tier. */
    object: Object3D;
    /** World-space camera distance threshold in meters (>= 0). */
    distance: number;
    /**
     * Crossfade band fraction in [0, 1] before `distance` when `transition` is true
     * (default: 0 for closest level, `defaultHysteresis` for coarser levels).
     */
    hysteresis?: number;
}
export interface CreateAvatarLodOptions {
    /** Enable Three.js r188 smooth crossfade transitions between adjacent LOD levels (default: true). */
    transition?: boolean;
    /** Default hysteresis / crossfade band fraction in [0, 1] for levels after level 0 (default: 0.15). */
    defaultHysteresis?: number;
    /** Automatically enable lodDither() + maskShadowNode on NodeMaterials in every level (default: matches transition). */
    enableLodDither?: boolean;
    /** Automatically update LOD during rendering (default: true). */
    autoUpdate?: boolean;
    /** Optional name for the LOD Object3D (default: 'AvatarLOD'). */
    name?: string;
}
/**
 * Enable Three.js r188 `lodDither()` screen-door crossfade masking on both beauty
 * (`maskNode`) and shadow (`maskShadowNode`) passes for a NodeMaterial (idempotent).
 */
export declare function enableAvatarLodDither<T extends NodeMaterial>(material: T): T;
/**
 * Build a Three.js r188 `LOD` configured for smooth `lod.transition` crossfades
 * with `lodDither()` beauty and shadow masking (`maskShadowNode`) on all level NodeMaterials.
 */
export declare function createAvatarLod(levels: readonly AvatarLodLevel[], options?: CreateAvatarLodOptions): LOD;
