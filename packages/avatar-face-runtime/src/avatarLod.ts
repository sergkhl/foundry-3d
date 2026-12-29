import {
  LOD, Mesh, NodeMaterial, type Material, type Node, type Object3D,
} from 'three/webgpu';
import { and, lodDither } from 'three/tsl';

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

const LOD_DITHER_FLAG = '_avatarLodDitherEnabled';

/**
 * Enable Three.js r188 `lodDither()` screen-door crossfade masking on both beauty
 * (`maskNode`) and shadow (`maskShadowNode`) passes for a NodeMaterial (idempotent).
 */
export function enableAvatarLodDither<T extends NodeMaterial>(material: T): T {
  if (material.userData[LOD_DITHER_FLAG] === true) return material;
  const beautyDither = lodDither();
  material.maskNode = material.maskNode
    ? and(material.maskNode as Node<'bool'>, beautyDither)
    : beautyDither;
  const shadowDither = lodDither();
  material.maskShadowNode = material.maskShadowNode
    ? and(material.maskShadowNode as Node<'bool'>, shadowDither)
    : shadowDither;
  material.userData[LOD_DITHER_FLAG] = true;
  material.needsUpdate = true;
  return material;
}

/**
 * Build a Three.js r188 `LOD` configured for smooth `lod.transition` crossfades
 * with `lodDither()` beauty and shadow masking (`maskShadowNode`) on all level NodeMaterials.
 */
export function createAvatarLod(
  levels: readonly AvatarLodLevel[],
  options: CreateAvatarLodOptions = {},
): LOD {
  if (!levels.length) {
    throw new RangeError('createAvatarLod requires at least one LOD level');
  }
  const defaultHysteresis = options.defaultHysteresis ?? 0.15;
  if (!Number.isFinite(defaultHysteresis) || defaultHysteresis < 0 || defaultHysteresis > 1) {
    throw new RangeError('defaultHysteresis must be finite and within [0, 1]');
  }

  const sorted = levels.map((level, idx) => {
    if (!level?.object) throw new TypeError(`LOD level ${idx} requires an Object3D`);
    if (!Number.isFinite(level.distance) || level.distance < 0) {
      throw new RangeError(`LOD level ${idx} distance must be a finite number >= 0`);
    }
    if (level.hysteresis !== undefined && (!Number.isFinite(level.hysteresis) || level.hysteresis < 0 || level.hysteresis > 1)) {
      throw new RangeError(`LOD level ${idx} hysteresis must be finite and within [0, 1]`);
    }
    return level;
  }).sort((a, b) => a.distance - b.distance);

  const lod = new LOD();
  lod.name = options.name ?? 'AvatarLOD';
  lod.transition = options.transition ?? true;
  lod.autoUpdate = options.autoUpdate ?? true;

  const shouldWireDither = options.enableLodDither ?? lod.transition;
  const visitedMaterials = new Set<Material>();

  for (let i = 0; i < sorted.length; i++) {
    const level = sorted[i]!;
    const hysteresis = level.hysteresis ?? (i === 0 ? 0 : defaultHysteresis);
    lod.addLevel(level.object, level.distance, hysteresis);

    if (shouldWireDither) {
      level.object.traverse(node => {
        if (!(node instanceof Mesh)) return;
        const mats = Array.isArray(node.material) ? node.material : [node.material];
        for (const mat of mats) {
          if (!mat || visitedMaterials.has(mat)) continue;
          visitedMaterials.add(mat);
          if (mat instanceof NodeMaterial) enableAvatarLodDither(mat);
        }
      });
    }
  }

  return lod;
}
