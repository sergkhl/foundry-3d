import { Color, Matrix4, Vector2, Vector3, Vector4, type ColorRepresentation, type LightingModelDirectInput, type Material, type Node, type NodeBuilder, type Texture, type TextureNode } from 'three/webgpu';
import { StudioLightingModel, StudioStandardNodeMaterial } from './avatarMaterialNodes.ts';
import { createPreIntegratedSkinLutTexture, getSharedPreIntegratedSkinLutTexture, type WrinkleChannelOrder } from './skinShadingNodes.ts';
export { createPreIntegratedSkinLutTexture, getSharedPreIntegratedSkinLutTexture };
/** World units are meters. The projection uses WebGPU depth in [0, 1]. */
export interface RimDepthTransmissionConfig {
    rimDepthMap: Texture;
    rimLightViewProj: Matrix4;
    rimLightPos: Vector3;
    /** Linear light color including intensity. */
    rimLightColor: Vector3 | Color;
    rimDepthNearFar: Vector2;
    isOrthographic?: boolean;
    rimTransmissionStrength?: number;
    rimSigmaRgb?: Vector3;
}
export interface RealisticSkinMaterialOptions extends Partial<Omit<RimDepthTransmissionConfig, 'rimDepthMap'>> {
    /** Projected sRGB albedo. All maps remain owned by the caller. */
    map?: Texture | null;
    /** Linear tangent-space sculpt, pores and lip creases. */
    normalMap?: Texture | null;
    normalScale?: Vector2;
    /** Linear RGBA in cavity, roughness, translucency, surface oil order. */
    ormSssMap?: Texture | null;
    color?: ColorRepresentation;
    /** Multiplier when a zoned roughness map is present. */
    roughness?: number;
    metalness?: number;
    sssStrength?: number;
    sssWrap?: number;
    sssTint?: ColorRepresentation;
    sssBackScatter?: number;
    secondarySpecStrength?: number;
    secondaryRoughness?: number;
    peachFuzzStrength?: number;
    peachFuzzColor?: ColorRepresentation;
    cavityStrength?: number;
    poreNormalStrength?: number;
    /** Optional linear replacement for the shared RGB curvature lookup. */
    skinLutMap?: Texture | null;
    diffuseNormalBlend?: number;
    /** Linear 128 or 256 square tile. RG = tangent XY, B = cavity visibility, A = variance. */
    microPoreMap?: Texture | null;
    /** Red channel in head UV space. Paint zero on eyelids and vermilion. */
    microPoreMaskMap?: Texture | null;
    microPoreTiling?: number;
    microPoreStrength?: number;
    /** Linear 128 square RGBA crease signals in setWrinkleWeights order. */
    wrinkleMap?: Texture | null;
    wrinkleWeights?: Vector4;
    wrinkleStrength?: number;
    /** Zero dries the baked lip finish. At 0.42 and above the original gloss is preserved. */
    lipWetStrength?: number;
    lipWetRoughness?: number;
    jawOpen?: number;
    rimDepthMap?: Texture | null;
}
export declare class RealisticSkinLightingModel extends StudioLightingModel {
    private readonly skin;
    private readonly surface;
    constructor(skin: RealisticSkinMaterial, packed: Node<'vec4'>);
    direct(input: LightingModelDirectInput, _builder: NodeBuilder): void;
    indirect(builder: NodeBuilder): void;
}
/** Opaque skin. All supplied textures and the shared default LUT are borrowed. */
export declare class RealisticSkinMaterial extends StudioStandardNodeMaterial {
    readonly isRealisticSkinMaterial = true;
    readonly uSssStrength: import("three/webgpu").UniformNode<"float", number>;
    readonly uSssWrap: import("three/webgpu").UniformNode<"float", number>;
    readonly uSssTint: import("three/webgpu").UniformNode<"color", Color>;
    readonly uSssBackScatter: import("three/webgpu").UniformNode<"float", number>;
    readonly uSecondarySpecStrength: import("three/webgpu").UniformNode<"float", number>;
    readonly uSecondaryRoughness: import("three/webgpu").UniformNode<"float", number>;
    readonly uPeachFuzzStrength: import("three/webgpu").UniformNode<"float", number>;
    readonly uPeachFuzzColor: import("three/webgpu").UniformNode<"color", Color>;
    readonly uCavityStrength: import("three/webgpu").UniformNode<"float", number>;
    readonly uPoreNormalStrength: import("three/webgpu").UniformNode<"float", number>;
    readonly uDiffuseNormalBlend: import("three/webgpu").UniformNode<"float", number>;
    readonly uMicroPoreEnabled: import("three/webgpu").UniformNode<"float", number>;
    readonly uMicroPoreTiling: import("three/webgpu").UniformNode<"float", number>;
    readonly uMicroPoreStrength: import("three/webgpu").UniformNode<"float", number>;
    readonly uWrinkleWeights: import("three/webgpu").UniformNode<"vec4", Vector4>;
    readonly uWrinkleAsymmetry: import("three/webgpu").UniformNode<"vec4", Vector4>;
    readonly uWrinkleStrength: import("three/webgpu").UniformNode<"float", number>;
    readonly uLipWetStrength: import("three/webgpu").UniformNode<"float", number>;
    readonly uLipWetRoughness: import("three/webgpu").UniformNode<"float", number>;
    readonly lipGlossScale: import("three/webgpu").VarNode<"float", Node<"float">>;
    readonly uJawOpen: import("three/webgpu").UniformNode<"float", number>;
    readonly uRimLightViewProj: import("three/webgpu").UniformNode<"mat4", Matrix4>;
    readonly uRimLightPos: import("three/webgpu").UniformNode<"vec3", Vector3>;
    readonly uRimLightColor: import("three/webgpu").UniformNode<"vec3", Vector3>;
    readonly uRimDepthNearFar: import("three/webgpu").UniformNode<"vec2", Vector2>;
    readonly uRimIsOrthographic: import("three/webgpu").UniformNode<"bool", boolean>;
    readonly uRimTransmissionStrength: import("three/webgpu").UniformNode<"float", number>;
    readonly uRimSigmaRgb: import("three/webgpu").UniformNode<"vec3", Vector3>;
    readonly ormSssMap: Texture | null;
    readonly skinLutMap: Texture;
    readonly microPoreMap: Texture | null;
    readonly microPoreMaskMap: Texture | null;
    readonly wrinkleMap: Texture | null;
    readonly wrinkleChannelOrder: WrinkleChannelOrder;
    readonly diffuseNormal: import("three/webgpu").VarNode<"vec3", Node<"vec3">>;
    lipZone: Node<'float'>;
    rimDepthNode: TextureNode | null;
    private _rimStrength;
    private _packed;
    private _detail;
    private _poresEnabled;
    private _cachedRimDepthNodes;
    constructor(options?: RealisticSkinMaterialOptions);
    private setupSkinNodes;
    private applySkinDetail;
    get microPoreEnabled(): boolean;
    /**
     * Gate the three correlated pore channels via `uMicroPoreEnabled` without rebuilding
     * the shader graph (0 live pipeline recompiles, 0 `needsUpdate` flips).
     */
    setMicroPoreEnabled(enabled: boolean): void;
    copy(source: Material): this;
    setWrinkleWeights(nasolabial: number, glabella: number, forehead: number, crowsFeet: number): void;
    setJawOpen(v: number): void;
    get rimDepthMap(): Texture | null;
    /** Call after updating the pass. Pose and color changes update uniforms in place. */
    setRimDepthTransmission(config: RimDepthTransmissionConfig): void;
    clearRimDepthTransmission(): void;
    setupLightingModel(): RealisticSkinLightingModel;
}
export declare function createRealisticSkinMaterial(options?: RealisticSkinMaterialOptions): RealisticSkinMaterial;
