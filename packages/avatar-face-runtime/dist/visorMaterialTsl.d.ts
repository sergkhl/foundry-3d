import { Color, type ColorRepresentation, type Material, type Texture, type UniformNode } from 'three/webgpu';
import { StudioPhysicalNodeMaterial } from './avatarMaterialNodes.ts';
export interface AvatarVisorMaterialOptions {
    /** Electrochromic tint density clamped to [0.15, 0.95] (default: 0.25 clear glass). */
    visorOpacity?: number;
    /** Emissive HUD trace color driven by recipe suitAccentHex (default: '#e5c37a'). */
    hudEmissiveHex?: ColorRepresentation;
    /** Emissive HUD trace intensity multiplier (default: 1.35). */
    hudEmissiveIntensity?: number;
    /** Optional KTX2 texture carrying HUD reticle/circuit alpha or luminance mask. */
    hudMaskMap?: Texture | null;
    /** Dark aerospace polycarbonate glass base tint (default: '#0b121c'). */
    baseTintHex?: ColorRepresentation;
    /** Share a live cel uniform or supply a scalar [0, 1] for stepped Fresnel/specular edges (default: 0). */
    celStrength?: number | UniformNode<'float', number>;
    /** Glossy aerospace polycarbonate roughness (default: 0.06). */
    roughness?: number;
    /** Outer clearcoat weight (default: 1.0). */
    clearcoat?: number;
}
/**
 * WebGPU TSL electrochromic aerospace polycarbonate HUD visor material.
 * Smoothly transitions from clear glass (`uVisorOpacity = 0.15`, Fresnel rim up to ~0.48)
 * to opaque reflective dark electrochromic armor (`uVisorOpacity = 0.95`) with live
 * suit-accent HUD emissive traces and optional stepped cel Fresnel shading.
 */
export declare class AvatarVisorMaterial extends StudioPhysicalNodeMaterial {
    readonly uVisorOpacity: UniformNode<"float", number>;
    readonly uHudEmissiveColor: UniformNode<"color", Color>;
    readonly uHudEmissiveIntensity: UniformNode<"float", number>;
    readonly uBaseTintColor: UniformNode<"color", Color>;
    readonly uCelStrength: UniformNode<'float', number>;
    hudMaskMap: Texture | null;
    constructor(options?: AvatarVisorMaterialOptions);
    setVisorOpacity(opacity: number): void;
    setHudEmissiveHex(hex: ColorRepresentation): void;
    setCelStrength(strength: number): void;
    copy(source: Material): this;
    private setupVisorNodes;
}
export declare function createAvatarVisorMaterial(options?: AvatarVisorMaterialOptions): AvatarVisorMaterial;
