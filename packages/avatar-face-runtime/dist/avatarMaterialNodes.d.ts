import { PhysicalLightingModel, type LightingModelDirectInput, type NodeBuilder, type Texture, type UniformNode } from 'three/webgpu';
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
export declare class AvatarLightingModel extends PhysicalLightingModel {
    private readonly strength;
    constructor(strength: UniformNode<'float'>);
    direct(input: LightingModelDirectInput, builder: NodeBuilder): void;
}
/** Use a flat integer varying so adjacent atlas layers never interpolate. */
export declare const slotLayer: import("three/webgpu").VaryingNode<"uint">;
