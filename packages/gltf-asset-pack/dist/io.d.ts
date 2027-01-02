import { NodeIO } from '@gltf-transform/core';
import type { Document, Material, Texture } from '@gltf-transform/core';
import type { TextureRole } from './presets.ts';
/**
 * Returns a shared, Meshopt-enabled @gltf-transform NodeIO instance.
 * Uses ERROR-level logging because VRMC_* extensions are handled losslessly
 * by our dedicated passthrough layer rather than @gltf-transform's extension registry.
 */
export declare function getNodeIO(): Promise<NodeIO>;
export interface MaterialTextureSlot {
    slotName: string;
    slug: string;
    role: TextureRole;
    get: (material: Material) => Texture | null;
    set: (material: Material, texture: Texture | null) => void;
}
export declare const STANDARD_TEXTURE_SLOTS: readonly MaterialTextureSlot[];
export declare function inferFallbackTextureRole(textureName: string): TextureRole;
export interface TextureSlotUsage {
    slots: string[];
    roles: Set<TextureRole>;
    primarySlug: string;
}
/**
 * Maps each Texture in a Document to all material slots and color/data roles that reference it.
 */
export declare function collectTextureUsage(doc: Document): Map<Texture, TextureSlotUsage>;
/**
 * Splits any Texture shared across conflicting color (sRGB) and linear data slots
 * by cloning the texture and updating the conflicting material slot reference.
 * Returns the final single role per Texture and how many textures were cloned.
 */
export declare function splitSharedColorDataTextures(doc: Document): {
    roleByTexture: Map<Texture, TextureRole>;
    slugByTexture: Map<Texture, string>;
    splitCount: number;
};
