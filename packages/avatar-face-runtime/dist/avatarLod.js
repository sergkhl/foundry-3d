import { LOD, Mesh, NodeMaterial, } from 'three/webgpu';
import { and, lodDither } from 'three/tsl';
const LOD_DITHER_FLAG = '_avatarLodDitherEnabled';
/**
 * Enable Three.js r188 `lodDither()` screen-door crossfade masking on both beauty
 * (`maskNode`) and shadow (`maskShadowNode`) passes for a NodeMaterial (idempotent).
 */
export function enableAvatarLodDither(material) {
    if (material.userData[LOD_DITHER_FLAG] === true)
        return material;
    const beautyDither = lodDither();
    material.maskNode = material.maskNode
        ? and(material.maskNode, beautyDither)
        : beautyDither;
    const shadowDither = lodDither();
    material.maskShadowNode = material.maskShadowNode
        ? and(material.maskShadowNode, shadowDither)
        : shadowDither;
    material.userData[LOD_DITHER_FLAG] = true;
    material.needsUpdate = true;
    return material;
}
/**
 * Build a Three.js r188 `LOD` configured for smooth `lod.transition` crossfades
 * with `lodDither()` beauty and shadow masking (`maskShadowNode`) on all level NodeMaterials.
 */
export function createAvatarLod(levels, options = {}) {
    if (!levels.length) {
        throw new RangeError('createAvatarLod requires at least one LOD level');
    }
    const defaultHysteresis = options.defaultHysteresis ?? 0.15;
    if (!Number.isFinite(defaultHysteresis) || defaultHysteresis < 0 || defaultHysteresis > 1) {
        throw new RangeError('defaultHysteresis must be finite and within [0, 1]');
    }
    const sorted = levels.map((level, idx) => {
        if (!level?.object)
            throw new TypeError(`LOD level ${idx} requires an Object3D`);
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
    const visitedMaterials = new Set();
    for (let i = 0; i < sorted.length; i++) {
        const level = sorted[i];
        const hysteresis = level.hysteresis ?? (i === 0 ? 0 : defaultHysteresis);
        lod.addLevel(level.object, level.distance, hysteresis);
        if (shouldWireDither) {
            level.object.traverse(node => {
                if (!(node instanceof Mesh))
                    return;
                const mats = Array.isArray(node.material) ? node.material : [node.material];
                for (const mat of mats) {
                    if (!mat || visitedMaterials.has(mat))
                        continue;
                    visitedMaterials.add(mat);
                    if (mat instanceof NodeMaterial)
                        enableAvatarLodDither(mat);
                }
            });
        }
    }
    return lod;
}
