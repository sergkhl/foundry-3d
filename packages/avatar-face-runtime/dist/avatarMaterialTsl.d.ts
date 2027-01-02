import { Color, MeshBasicNodeMaterial, Vector2, Vector3, Vector4, type ColorRepresentation, type Node, type NodeBuilder, type PhysicalLightingModel, type Texture, type UniformNode } from 'three/webgpu';
import type { AvatarSkinDetails, AvatarSkinUndertone } from './avatarRecipe.ts';
import { StudioStandardNodeMaterial } from './avatarMaterialNodes.ts';
import { type ArkitWeightsInput, type WrinkleChannelOrder } from './skinShadingNodes.ts';
export type AvatarShaderMode = 'stylized-pbr' | 'cel';
export type AvatarTintMode = 'linear-luma' | 'garment-rgba' | 'head-skin-iris';
/** Committed layers can differ in PBR factors or omit individual maps. */
export interface AvatarSlotFactors {
    color: Color;
    roughness: number;
    metalness: number;
    normalScale: Vector2;
    map: boolean;
    normalMap: boolean;
    ormMap: boolean;
    tintMaskMap: boolean;
    /** Optional per-slot linear RGB channel dyes [R, G, B, A] when merged slots need distinct palettes. */
    tints?: readonly [Color, Color, Color, Color];
    /** Whether unmasked (rgba sum == 0) texels in this merged slot receive unmasked skin tinting. */
    unmaskedTint?: boolean;
}
export interface AvatarMaterialOptions {
    slots?: readonly AvatarSlotFactors[];
    normalScale?: Vector2;
    mode?: AvatarShaderMode;
    /** Share a live uniform across related meshes, or supply a scalar initial value. */
    celStrength?: number | UniformNode<'float', number>;
    color?: ColorRepresentation;
    roughness?: number;
    metalness?: number;
    /** Ordinary 2D maps for editing or array textures indexed by aSlotLayer after baking. */
    map?: Texture | null;
    normalMap?: Texture | null;
    ormMap?: Texture | null;
    /** Linear UASTC data. Alpha is an independent fourth region. */
    tintMaskMap?: Texture | null;
    /** Multi-channel tint mode: garment-rgba (default) or head-skin-iris (R=skin, G=iris). */
    tintMode?: AvatarTintMode;
    /** Neutral base skin color used to calibrate relative shading/blush in head-skin-iris mode. */
    skinReferenceColor?: ColorRepresentation;
    tints?: readonly [ColorRepresentation, ColorRepresentation, ColorRepresentation, ColorRepresentation];
    tintStrength?: number;
    /** Optional color applied to unmasked (rgba == 0) texels such as bare hands or buzz-fade scalp. */
    unmaskedTintColor?: ColorRepresentation;
    /** Calibrated reference color for relative luma modulation of unmasked texels (default #e6be9e). */
    unmaskedTintReferenceColor?: ColorRepresentation;
    /** Strength [0, 1] of unmasked texel modulation (default 0). */
    unmaskedTintStrength?: number;
    /** Center and radii are in mesh bind space, in meters. */
    faceCenter?: Vector3;
    faceRadii?: Vector3;
    faceNormalBlend?: number;
    /** Disable for committed meshes so the fragment shader contains no discard. */
    liveRegions?: boolean;
    /** Opt into Three.js r188 screen-door LOD crossfade dithering on beauty and shadow passes. */
    lodDither?: boolean;
    /** Optional Penner pre-integrated curvature SSS strength [0, 1] for head skin (0 = off). */
    skinSssStrength?: number;
    /** Optional linear replacement for the shared 64x64 Penner skin SSS LUT singleton. */
    skinLutMap?: Texture | null;
    /** Optional linear 128x128 or 256x256 RGBA micro-pore detail tile (Desktop/Ultra opt-in; null = zero overhead). */
    microPoreMap?: Texture | null;
    /** Optional head-UV mask for micro-pores (R channel); falls back to skin mask minus lips/eyelids. */
    microPoreMaskMap?: Texture | null;
    microPoreTiling?: number;
    microPoreStrength?: number;
    /** Optional linear 128x128 RGBA ARKit + age wrinkle crease mask (null = zero overhead). */
    wrinkleMap?: Texture | null;
    wrinkleWeights?: Vector4;
    wrinkleStrength?: number;
    /** Wrinkle RGBA channel packing order (default 'explorer': forehead, glabella, crowsFeet, nasolabial). */
    wrinkleChannelOrder?: WrinkleChannelOrder;
    /** Optional single-draw linear-UASTC RGBA cosmetic & scar decal mask (capped <= 256px / <= 88 KiB resident VRAM, 0 extra draw calls). */
    cosmeticDecalMap?: Texture | null;
    /** Optional UV offset applied when sampling & box-gating cosmeticDecalMap Channel A (default (0, 44 / 512)). */
    cosmeticMarkUvOffset?: Vector2 | readonly [number, number];
    /** Base skin undertone shift ('cool' | 'neutral' | 'warm') for head-skin-iris mode. */
    skinUndertone?: AvatarSkinUndertone;
    /** Optional AvatarRecipe skin details (undertone, freckles, lip tint, eye accent, blush, facial mark). */
    skinDetails?: Partial<AvatarSkinDetails>;
    /** Optional age01 macro [0, 1] used to seed baseline wrinkle weights. */
    age01?: number;
}
/**
 * Evaluate the scalar luminance shading factor applied to RGBA garment dyes in `AvatarMaterial.tintAlbedo()`.
 * Strictly bounded to [0, 1] so bright neutral ceramic whites (e.g. `#f5f4f0`, `#f4eee4`) stay crisp with
 * zero clipping, blowout, or hue shift while dark-to-mid fabrics retain smooth luminance lift.
 */
export declare function evaluateGarmentShade(luma: number, mode?: Exclude<AvatarTintMode, 'head-skin-iris'>): number;
export declare class AvatarMaterial extends StudioStandardNodeMaterial {
    readonly uCelStrength: UniformNode<'float', number>;
    readonly uFaceCenter: UniformNode<"vec3", Vector3>;
    readonly uFaceRadii: UniformNode<"vec3", Vector3>;
    readonly uFaceNormalBlend: UniformNode<"float", number>;
    readonly uTintR: UniformNode<"color", Color>;
    readonly uTintG: UniformNode<"color", Color>;
    readonly uTintB: UniformNode<"color", Color>;
    readonly uTintA: UniformNode<"color", Color>;
    readonly uTintStrength: UniformNode<"float", number>;
    readonly uSkinReferenceColor: UniformNode<"color", Color>;
    readonly uUnmaskedTintColor: UniformNode<"color", Color>;
    readonly uUnmaskedTintReferenceColor: UniformNode<"color", Color>;
    readonly uUnmaskedTintStrength: UniformNode<"float", number>;
    readonly uHideRegionMask: UniformNode<"uint", number>;
    readonly uSkinSssStrength: UniformNode<"float", number>;
    readonly uSkinUndertone: UniformNode<"float", number>;
    readonly uMicroPoreEnabled: UniformNode<"float", number>;
    readonly uMicroPoreStrength: UniformNode<"float", number>;
    readonly uMicroPoreTiling: UniformNode<"float", number>;
    readonly uWrinkleWeights: UniformNode<"vec4", Vector4>;
    readonly uWrinkleStrength: UniformNode<"float", number>;
    readonly uFreckles: UniformNode<"float", number>;
    readonly uLipTintColor: UniformNode<"color", Color>;
    readonly uLipTintStrength: UniformNode<"float", number>;
    readonly uEyeAccentStrength: UniformNode<"float", number>;
    readonly uBlushStrength: UniformNode<"float", number>;
    readonly uFacialMarkIndex: UniformNode<"float", number>;
    readonly uFacialMarkUvOffset: UniformNode<"vec2", Vector2>;
    readonly tintMode: AvatarTintMode;
    readonly tintMaskMap: Texture | null;
    readonly skinLutMap: Texture | null;
    readonly microPoreMap: Texture | null;
    readonly microPoreMaskMap: Texture | null;
    readonly wrinkleMap: Texture | null;
    readonly wrinkleChannelOrder: WrinkleChannelOrder;
    readonly cosmeticDecalMap: Texture | null;
    readonly lodDitherEnabled: boolean;
    readonly sourceMaps: Pick<AvatarMaterialOptions, 'map' | 'normalMap' | 'ormMap' | 'tintMaskMap'>;
    private readonly slotUnmasked;
    private readonly slotTints;
    private readonly skinSssMask;
    private poresEnabled;
    private age01Value;
    constructor(options?: AvatarMaterialOptions);
    get microPoreEnabled(): boolean;
    /**
     * Toggle tiled micro-pore perturbation between Desktop-Ultra (true) and Standard (false)
     * strictly via the `uMicroPoreEnabled` uniform gate (0 live pipeline recompiles, 0 `needsUpdate`).
     */
    setMicroPoreEnabled(enabled: boolean): void;
    /** Update live skin detail, cosmetic, facial mark, and optional age01 uniforms in place. */
    applySkinDetails(details?: Partial<AvatarSkinDetails>, age01?: number): void;
    /** Recompute live 4-channel uWrinkleWeights from ARKit channels and age01 without allocations. */
    updateWrinkleWeights(arkitWeights?: ArkitWeightsInput, age01?: number, dictionary?: Readonly<Record<string, number>>): Vector4;
    protected tintAlbedo(base: Node<'vec4'>, rgba: Node<'vec4'>, value?: Node<'float'>): Node<'vec4'>;
    protected setupBindNormal(_builder: NodeBuilder): void;
    setupPosition(builder: NodeBuilder): Node;
    setupLightingModel(): PhysicalLightingModel;
}
export declare function createAvatarMaterial(options?: AvatarMaterialOptions): AvatarMaterial;
/** Separate, optional inverted hull pass. _INK is lowercased by GLTFLoader. */
export declare function createInkOutlineMaterial(options?: {
    color?: ColorRepresentation;
    thickness?: number;
}): MeshBasicNodeMaterial;
