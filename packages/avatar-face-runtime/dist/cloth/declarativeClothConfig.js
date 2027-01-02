/**
 * Zero-Three.js, zero-XPBD declarative cloth configuration contract and parser.
 * Safe to import on Standard and Mobile tiers with 0 B of OpenClothSim bundled.
 */
/** Hard upper bound on XPBD panel vertices (dense fitted garments > 300 verts are rejected). */
export const DECLARATIVE_CLOTH_MAX_VERTICES = 300;
/** Hard cap on simultaneously active XPBD cloth panels per avatar/controller. */
export const DECLARATIVE_CLOTH_MAX_ACTIVE_PANELS = 1;
export const DEFAULT_DECLARATIVE_CLOTH_PARAMS = Object.freeze({
    pinUvVThreshold: 0.93,
    maxDistanceM: 0.28,
    particleRadiusM: 0.009,
    damping: 0.036,
    poseDamping: 0.09,
    friction: 0.14,
    substeps: 4,
    iterations: 3,
    stretchCompliance: 1e-5,
    bendCompliance: 0.24,
    skinMarginM: 0.024,
    fallback: 'VRMC_springBone',
    maxActivePanels: DECLARATIVE_CLOTH_MAX_ACTIVE_PANELS,
});
export function shouldEnableOpenClothSim(tier, optIn) {
    return optIn === true && (tier === 'desktop-ultra' || tier === 'ultra');
}
function isRecord(value) {
    return typeof value === 'object' && value !== null && !Array.isArray(value);
}
function nonEmptyString(value) {
    if (typeof value !== 'string')
        return undefined;
    const trimmed = value.trim();
    return trimmed.length > 0 ? trimmed : undefined;
}
function optionalFiniteRange(value, min, max, fallback) {
    if (value === undefined)
        return fallback;
    if (typeof value !== 'number' || !Number.isFinite(value) || value < min || value > max) {
        return null;
    }
    return value;
}
function optionalSafeIntRange(value, min, max, fallback) {
    if (value === undefined)
        return fallback;
    if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < min || value > max) {
        return null;
    }
    return value;
}
function extractClothSimCandidate(raw) {
    if (!isRecord(raw))
        return null;
    if ('clothSim' in raw) {
        return isRecord(raw.clothSim) ? raw.clothSim : null;
    }
    if (isRecord(raw.metadata) && 'clothSim' in raw.metadata) {
        return isRecord(raw.metadata.clothSim) ? raw.metadata.clothSim : null;
    }
    if (isRecord(raw.extras) && 'clothSim' in raw.extras) {
        return isRecord(raw.extras.clothSim) ? raw.extras.clothSim : null;
    }
    if (isRecord(raw.userData)) {
        const nested = extractClothSimCandidate(raw.userData);
        if (nested)
            return nested;
    }
    if (typeof raw.panelMesh === 'string') {
        return raw;
    }
    return null;
}
/**
 * Safely parse and validate a declarative cloth manifest (`metadata.clothSim` or glTF extras).
 * Returns `null` when absent, malformed, disabled, or when `vertexCount > 300` (hard-rejecting
 * dense fitted meshes from XPBD simulation).
 */
export function parseDeclarativeClothConfig(metadataOrExtras) {
    const candidate = extractClothSimCandidate(metadataOrExtras);
    if (!candidate)
        return null;
    if (candidate.enabled === false)
        return null;
    const panelMesh = nonEmptyString(candidate.panelMesh);
    const anchorBone = nonEmptyString(candidate.anchorBone);
    if (!panelMesh || !anchorBone)
        return null;
    let yokeMesh;
    if (candidate.yokeMesh !== undefined && candidate.yokeMesh !== null) {
        yokeMesh = nonEmptyString(candidate.yokeMesh);
        if (!yokeMesh || yokeMesh === panelMesh)
            return null;
    }
    let vertexCount;
    if (candidate.vertexCount !== undefined) {
        if (typeof candidate.vertexCount !== 'number'
            || !Number.isSafeInteger(candidate.vertexCount)
            || candidate.vertexCount < 3
            || candidate.vertexCount > DECLARATIVE_CLOTH_MAX_VERTICES) {
            return null;
        }
        vertexCount = candidate.vertexCount;
    }
    const pinUvVThreshold = optionalFiniteRange(candidate.pinUvVThreshold, 0, 1, DEFAULT_DECLARATIVE_CLOTH_PARAMS.pinUvVThreshold);
    const maxDistanceM = optionalFiniteRange(candidate.maxDistanceM, 0, 10, DEFAULT_DECLARATIVE_CLOTH_PARAMS.maxDistanceM);
    const particleRadiusM = optionalFiniteRange(candidate.particleRadiusM, 0, 1, DEFAULT_DECLARATIVE_CLOTH_PARAMS.particleRadiusM);
    const damping = optionalFiniteRange(candidate.damping, 0, 1, DEFAULT_DECLARATIVE_CLOTH_PARAMS.damping);
    const poseDamping = optionalFiniteRange(candidate.poseDamping, 0, 1, DEFAULT_DECLARATIVE_CLOTH_PARAMS.poseDamping);
    const friction = optionalFiniteRange(candidate.friction, 0, 1, DEFAULT_DECLARATIVE_CLOTH_PARAMS.friction);
    const substeps = optionalSafeIntRange(candidate.substeps, 1, 16, DEFAULT_DECLARATIVE_CLOTH_PARAMS.substeps);
    const iterations = optionalSafeIntRange(candidate.iterations, 1, 16, DEFAULT_DECLARATIVE_CLOTH_PARAMS.iterations);
    const stretchCompliance = optionalFiniteRange(candidate.stretchCompliance, 0, Number.MAX_SAFE_INTEGER, DEFAULT_DECLARATIVE_CLOTH_PARAMS.stretchCompliance);
    const bendCompliance = optionalFiniteRange(candidate.bendCompliance, 0, Number.MAX_SAFE_INTEGER, DEFAULT_DECLARATIVE_CLOTH_PARAMS.bendCompliance);
    const skinMarginM = optionalFiniteRange(candidate.skinMarginM, 0, 1, DEFAULT_DECLARATIVE_CLOTH_PARAMS.skinMarginM);
    if (pinUvVThreshold === null || maxDistanceM === null || particleRadiusM === null
        || damping === null || poseDamping === null || friction === null
        || substeps === null || iterations === null
        || stretchCompliance === null || bendCompliance === null || skinMarginM === null) {
        return null;
    }
    let hullBones;
    if (candidate.hullBones !== undefined) {
        if (!Array.isArray(candidate.hullBones))
            return null;
        const seen = new Set();
        const normalized = [];
        for (const item of candidate.hullBones) {
            const name = nonEmptyString(item);
            if (!name)
                return null;
            if (!seen.has(name)) {
                seen.add(name);
                normalized.push(name);
            }
        }
        hullBones = Object.freeze(normalized);
    }
    let fallback = DEFAULT_DECLARATIVE_CLOTH_PARAMS.fallback;
    if (candidate.fallback !== undefined) {
        if (candidate.fallback !== 'VRMC_springBone')
            return null;
        fallback = candidate.fallback;
    }
    let maxActivePanels = DECLARATIVE_CLOTH_MAX_ACTIVE_PANELS;
    if (candidate.maxActivePanels !== undefined) {
        if (typeof candidate.maxActivePanels !== 'number' || !Number.isSafeInteger(candidate.maxActivePanels) || candidate.maxActivePanels < 1) {
            return null;
        }
        maxActivePanels = Math.min(candidate.maxActivePanels, DECLARATIVE_CLOTH_MAX_ACTIVE_PANELS);
    }
    return Object.freeze({
        panelMesh,
        ...(yokeMesh !== undefined ? { yokeMesh } : {}),
        anchorBone,
        ...(vertexCount !== undefined ? { vertexCount } : {}),
        pinUvVThreshold,
        maxDistanceM,
        particleRadiusM,
        damping,
        poseDamping,
        friction,
        substeps,
        iterations,
        stretchCompliance,
        bendCompliance,
        ...(hullBones !== undefined ? { hullBones } : {}),
        skinMarginM,
        fallback,
        maxActivePanels,
    });
}
/** Alias for `parseDeclarativeClothConfig` matching `DeclarativeClothSimConfig`. */
export const parseDeclarativeClothSimConfig = parseDeclarativeClothConfig;
