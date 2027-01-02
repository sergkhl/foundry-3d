import { EnvironmentNode, MeshPhysicalNodeMaterial, MeshStandardNodeMaterial, PhysicalLightingModel, type LightingModelDirectInput, type Material, type Node, type NodeBuilder, type Texture, type UniformNode } from 'three/webgpu';
/** GPU texture formats carrying four independent RGBA channels (including UASTC transcodes). */
export declare const RGBA_TEXTURE_FORMATS: ReadonlySet<number>;
export declare function isLinear(map: Texture): boolean;
export declare function isLdrTexture(map: Texture): boolean;
export declare function hasRgbaChannels(map: Texture): boolean;
export interface TextureValidationOptions {
    ldr?: boolean;
    linear?: boolean;
    unpremultiplied?: boolean;
    rgba?: boolean;
}
/** Shared TSL map validator for LDR, linear, unpremultiplied, and four-channel RGBA data maps. */
export declare function assertTextureFormat(map: Texture | null | undefined, role: string, options?: TextureValidationOptions): void;
export declare class StudioStandardNodeMaterial extends MeshStandardNodeMaterial {
    copy(source: Material): this;
    setupEnvironment(builder: NodeBuilder): EnvironmentNode | null;
    setupLightingModel(): PhysicalLightingModel;
}
export declare class StudioPhysicalNodeMaterial extends MeshPhysicalNodeMaterial {
    copy(source: Material): this;
    setupEnvironment(builder: NodeBuilder): EnvironmentNode | null;
    setupLightingModel(): StudioLightingModel;
}
/** Preserve the studio's calibrated response while using r188's unified irradiance. */
export declare class StudioLightingModel extends PhysicalLightingModel {
    readonly totalScatteringDielectric: Node<'vec3'>;
    diffuseEnvironment?: Node<'vec3'>;
    indirectRadiance(_radianceAt: Parameters<PhysicalLightingModel['indirectRadiance']>[0], _builder: NodeBuilder): void;
    indirect(builder: NodeBuilder): void;
}
export interface AvatarSkinSssConfig {
    readonly skinLutMap: Texture;
    readonly strength: Node<'float'>;
    /** Masked strictly by head-skin-iris skin channel so eyes, oral cavity, tape, and armor never bleed SSS. */
    readonly skinMask: Node<'float'>;
    readonly wrap?: Node<'float'>;
}
export declare class AvatarLightingModel extends StudioLightingModel {
    private readonly strength;
    private readonly skinSss?;
    private readonly skinCurvature?;
    constructor(strength: UniformNode<'float'>, skinSss?: AvatarSkinSssConfig);
    direct(input: LightingModelDirectInput, builder: NodeBuilder): void;
    indirect(builder: NodeBuilder): void;
}
/** Use a flat integer varying so adjacent atlas layers never interpolate. */
export declare const slotLayer: import("three/webgpu").VaryingNode<"uint">;
