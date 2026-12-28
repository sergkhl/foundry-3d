import { Logger, NodeIO } from '@gltf-transform/core';
import type { Document, Material, Texture } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import { MeshoptDecoder, MeshoptEncoder } from 'meshoptimizer';
import type { TextureRole } from './presets.ts';

let ioPromise: Promise<NodeIO> | null = null;

/**
 * Returns a shared, Meshopt-enabled @gltf-transform NodeIO instance.
 * Uses ERROR-level logging because VRMC_* extensions are handled losslessly
 * by our dedicated passthrough layer rather than @gltf-transform's extension registry.
 */
export function getNodeIO(): Promise<NodeIO> {
  if (!ioPromise) {
    ioPromise = Promise.all([MeshoptEncoder.ready, MeshoptDecoder.ready]).then(() =>
      new NodeIO()
        .setLogger(new Logger(Logger.Verbosity.ERROR))
        .registerExtensions(ALL_EXTENSIONS)
        .registerDependencies({
          'meshopt.encoder': MeshoptEncoder,
          'meshopt.decoder': MeshoptDecoder,
        }),
    );
  }
  return ioPromise;
}

export interface MaterialTextureSlot {
  slotName: string;
  slug: string;
  role: TextureRole;
  get: (material: Material) => Texture | null;
  set: (material: Material, texture: Texture | null) => void;
}

export const STANDARD_TEXTURE_SLOTS: readonly MaterialTextureSlot[] = [
  {
    slotName: 'BaseColor',
    slug: 'color',
    role: 'color',
    get: (m) => m.getBaseColorTexture(),
    set: (m, t) => {
      m.setBaseColorTexture(t);
    },
  },
  {
    slotName: 'Emissive',
    slug: 'emissive',
    role: 'color',
    get: (m) => m.getEmissiveTexture(),
    set: (m, t) => {
      m.setEmissiveTexture(t);
    },
  },
  {
    slotName: 'Normal',
    slug: 'normal',
    role: 'data',
    get: (m) => m.getNormalTexture(),
    set: (m, t) => {
      m.setNormalTexture(t);
    },
  },
  {
    slotName: 'MetallicRoughness',
    slug: 'orm',
    role: 'data',
    get: (m) => m.getMetallicRoughnessTexture(),
    set: (m, t) => {
      m.setMetallicRoughnessTexture(t);
    },
  },
  {
    slotName: 'Occlusion',
    slug: 'occlusion',
    role: 'data',
    get: (m) => m.getOcclusionTexture(),
    set: (m, t) => {
      m.setOcclusionTexture(t);
    },
  },
];

const DATA_NAME_PATTERN = /(tint|mask|idmask|normal|orm|rough|metal|occ|ao|bump|height|data|flow|anisotropy|depth)/i;

export function inferFallbackTextureRole(textureName: string): TextureRole {
  return DATA_NAME_PATTERN.test(textureName) ? 'data' : 'color';
}

export interface TextureSlotUsage {
  slots: string[];
  roles: Set<TextureRole>;
  primarySlug: string;
}

/**
 * Maps each Texture in a Document to all material slots and color/data roles that reference it.
 */
export function collectTextureUsage(doc: Document): Map<Texture, TextureSlotUsage> {
  const usage = new Map<Texture, TextureSlotUsage>();

  const ensure = (tex: Texture, fallbackSlug: string): TextureSlotUsage => {
    let entry = usage.get(tex);
    if (!entry) {
      entry = { slots: [], roles: new Set<TextureRole>(), primarySlug: fallbackSlug };
      usage.set(tex, entry);
    }
    return entry;
  };

  for (const material of doc.getRoot().listMaterials()) {
    for (const slot of STANDARD_TEXTURE_SLOTS) {
      const tex = slot.get(material);
      if (!tex) continue;
      const entry = ensure(tex, slot.slug);
      if (!entry.slots.includes(slot.slotName)) {
        entry.slots.push(slot.slotName);
      }
      entry.roles.add(slot.role);
    }
    const anisotropy = material.getExtension('KHR_materials_anisotropy') as
      | { getAnisotropyTexture?: () => Texture | null }
      | null;
    const flowTex = anisotropy?.getAnisotropyTexture?.() ?? null;
    if (flowTex) {
      const entry = ensure(flowTex, 'flow');
      if (!entry.slots.includes('Anisotropy')) {
        entry.slots.push('Anisotropy');
      }
      entry.roles.add('data');
    }
  }

  for (const tex of doc.getRoot().listTextures()) {
    if (!usage.has(tex)) {
      const role = inferFallbackTextureRole(tex.getName());
      usage.set(tex, {
        slots: [],
        roles: new Set<TextureRole>([role]),
        primarySlug: role === 'data' ? 'data' : 'color',
      });
    }
  }

  return usage;
}

/**
 * Splits any Texture shared across conflicting color (sRGB) and linear data slots
 * by cloning the texture and updating the conflicting material slot reference.
 * Returns the final single role per Texture and how many textures were cloned.
 */
export function splitSharedColorDataTextures(doc: Document): {
  roleByTexture: Map<Texture, TextureRole>;
  slugByTexture: Map<Texture, string>;
  splitCount: number;
} {
  const roleByTexture = new Map<Texture, TextureRole>();
  const slugByTexture = new Map<Texture, string>();
  let splitCount = 0;

  for (const material of doc.getRoot().listMaterials()) {
    for (const slot of STANDARD_TEXTURE_SLOTS) {
      let tex = slot.get(material);
      if (!tex) continue;

      const existingRole = roleByTexture.get(tex);
      if (existingRole !== undefined && existingRole !== slot.role) {
        const cloned = tex.clone();
        const baseName = tex.getName() || 'texture';
        cloned.setName(`${baseName}_${slot.slug}`);
        slot.set(material, cloned);
        tex = cloned;
        splitCount++;
      }

      roleByTexture.set(tex, slot.role);
      if (!slugByTexture.has(tex)) {
        slugByTexture.set(tex, slot.slug);
      }
    }
  }

  for (const tex of doc.getRoot().listTextures()) {
    if (!roleByTexture.has(tex)) {
      const role = inferFallbackTextureRole(tex.getName());
      roleByTexture.set(tex, role);
      slugByTexture.set(tex, role === 'data' ? 'data' : 'color');
    }
  }

  return { roleByTexture, slugByTexture, splitCount };
}
