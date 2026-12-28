import { Color, MeshBasicNodeMaterial, MeshStandardNodeMaterial, PhysicalLightingModel, Vector2, Vector3, type ColorRepresentation, type Node, type NodeBuilder, type Texture, type UniformNode } from 'three/webgpu';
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
}
export declare class AvatarMaterial extends MeshStandardNodeMaterial {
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
    readonly tintMode: AvatarTintMode;
    readonly tintMaskMap: Texture | null;
    readonly sourceMaps: Pick<AvatarMaterialOptions, 'map' | 'normalMap' | 'ormMap' | 'tintMaskMap'>;
    private readonly slotUnmasked;
    private readonly slotTints;
    constructor(options?: AvatarMaterialOptions);
    protected tintAlbedo(base: Node<'vec4'>, rgba: Node<'vec4'>, value?: Node<'float'>): Node<'vec4'>;
    protected setupBindNormal(_builder: NodeBuilder): void;
    setupPosition(builder: NodeBuilder): Node;
    setupLightingModel(): PhysicalLightingModel;
}
export declare function createAvatarMaterial(options?: AvatarMaterialOptions): AvatarMaterial;
export interface PolarIrisOptions {
    color?: ColorRepresentation | UniformNode<'color'>;
    rimColor?: ColorRepresentation;
    /** UV coordinates covering one iris. */
    coords?: Node<'vec2'>;
    pupilRadius?: number;
    catchlight?: number;
}
/** Radial fibers, pupil, dark limbal ring and a small upper catchlight in linear color. */
export declare function createPolarIrisNode(options?: PolarIrisOptions): Node<'vec3'>;
/** Separate, optional inverted hull pass. _INK is lowercased by GLTFLoader. */
export declare function createInkOutlineMaterial(options?: {
    color?: ColorRepresentation;
    thickness?: number;
}): MeshBasicNodeMaterial;
