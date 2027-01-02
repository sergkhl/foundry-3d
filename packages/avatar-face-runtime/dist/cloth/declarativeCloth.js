import { buildBoneConvexHulls } from './convexHullCollider.js';
import { DECLARATIVE_CLOTH_MAX_VERTICES, parseDeclarativeClothConfig, shouldEnableOpenClothSim, } from './declarativeClothConfig.js';
import { OpenClothSim, } from './openClothSim.js';
export { DECLARATIVE_CLOTH_MAX_ACTIVE_PANELS, DECLARATIVE_CLOTH_MAX_VERTICES, DEFAULT_DECLARATIVE_CLOTH_PARAMS, parseDeclarativeClothConfig, parseDeclarativeClothSimConfig, shouldEnableOpenClothSim, } from './declarativeClothConfig.js';
const activeHandleByBody = new WeakMap();
const activeHandleByPanel = new WeakMap();
function isMeshObject(node) {
    return Boolean(node && 'isMesh' in node && node.isMesh === true);
}
function findNamedMesh(root, name) {
    if (isMeshObject(root) && root.name === name)
        return root;
    let found = null;
    root.traverse(node => {
        if (!found && isMeshObject(node) && node.name === name) {
            found = node;
        }
    });
    return found;
}
function discoverConfigFromRoot(root) {
    const direct = parseDeclarativeClothConfig(root.userData);
    if (direct)
        return direct;
    let discovered = null;
    root.traverse(node => {
        if (!discovered) {
            discovered = parseDeclarativeClothConfig(node.userData);
        }
    });
    return discovered;
}
/**
 * Controller enforcing the hard <= 1 active XPBD cloth panel cap across wearable swaps
 * and quality tier switches (Desktop-Ultra XPBD <-> Standard/Mobile VRMC_springBone).
 */
export class DeclarativeClothController {
    active = null;
    get activeHandle() {
        if (this.active?.disposed)
            this.active = null;
        return this.active;
    }
    get activeCount() {
        return this.activeHandle ? 1 : 0;
    }
    /** @internal */
    _registerHandle(handle) {
        this.active = handle;
    }
    /** @internal */
    _clearHandleIfCurrent(handle) {
        if (this.active === handle)
            this.active = null;
    }
    mount(options) {
        const previous = this.activeHandle;
        const handle = mountDeclarativeClothWearable({
            ...options,
            previousHandle: previous,
            controller: this,
        });
        if (!handle && !shouldEnableOpenClothSim(options.tier, options.optIn ?? true)) {
            this.active = null;
        }
        return handle;
    }
    step(dt) {
        this.activeHandle?.step(dt);
    }
    setWind(x, y, z) {
        this.activeHandle?.setWind(x, y, z);
    }
    resetToPose() {
        this.activeHandle?.resetToPose();
    }
    inspect() {
        return this.activeHandle?.inspect() ?? null;
    }
    dispose() {
        this.activeHandle?.dispose();
        this.active = null;
    }
}
export function createDeclarativeClothController() {
    return new DeclarativeClothController();
}
/**
 * Mount a declarative XPBD cloth wearable (e.g. `explorer-survey-cloak`) on Desktop-Ultra only.
 *
 * - Returns `null` on `'mobile'` or `'standard'` (or `optIn === false`), leaving the mesh untouched
 *   for automatic `VRMC_springBone` fallback with zero XPBD overhead.
 * - Hard-rejects dense panel meshes (`> 300` verts), returning `null` without mutating the mesh.
 * - Enforces the hard `<= 1` active XPBD cloth panel cap (disposing `previousHandle`, controller
 *   active handle, or any prior handle bound to `bodyMesh`/`panelMesh` before activating the new one).
 * - Leaves `yokeMesh` (`Cloak_Yoke`) completely untouched as Tier-0 skinned geometry.
 */
export function mountDeclarativeClothWearable(options) {
    const { tier, optIn = true, wearableRoot, bodyMesh, previousHandle, controller } = options;
    if (!shouldEnableOpenClothSim(tier, optIn)) {
        if (previousHandle && !previousHandle.disposed)
            previousHandle.dispose();
        if (bodyMesh) {
            const priorOnBody = activeHandleByBody.get(bodyMesh);
            if (priorOnBody && !priorOnBody.disposed)
                priorOnBody.dispose();
        }
        const priorOnController = controller?.activeHandle;
        if (priorOnController && !priorOnController.disposed)
            priorOnController.dispose();
        return null;
    }
    const rawConfig = options.config !== undefined ? options.config : options.metadata;
    const config = rawConfig !== undefined
        ? parseDeclarativeClothConfig(rawConfig)
        : discoverConfigFromRoot(wearableRoot);
    if (!config)
        return null;
    const panelMesh = findNamedMesh(wearableRoot, config.panelMesh);
    if (!panelMesh)
        return null;
    const yokeMesh = config.yokeMesh ? findNamedMesh(wearableRoot, config.yokeMesh) : null;
    if (yokeMesh && yokeMesh === panelMesh)
        return null;
    const position = panelMesh.geometry?.getAttribute('position');
    const vertexCount = position?.count ?? 0;
    if (vertexCount < 3 || vertexCount > DECLARATIVE_CLOTH_MAX_VERTICES) {
        return null;
    }
    // Enforce hard <= 1 active XPBD cloth panel cap before allocating or attaching the new simulation.
    if (previousHandle && !previousHandle.disposed)
        previousHandle.dispose();
    const priorOnController = controller?.activeHandle;
    if (priorOnController && !priorOnController.disposed)
        priorOnController.dispose();
    if (bodyMesh) {
        const priorOnBody = activeHandleByBody.get(bodyMesh);
        if (priorOnBody && !priorOnBody.disposed)
            priorOnBody.dispose();
    }
    const priorOnPanel = activeHandleByPanel.get(panelMesh);
    if (priorOnPanel && !priorOnPanel.disposed)
        priorOnPanel.dispose();
    const hulls = options.hulls ?? (bodyMesh
        ? buildBoneConvexHulls(bodyMesh, {
            boneNames: config.hullBones,
            skinMarginM: config.skinMarginM,
            weightThreshold: options.hullWeightThreshold,
        })
        : null);
    const colorAttr = panelMesh.geometry.getAttribute('color');
    const uvAttr = panelMesh.geometry.getAttribute('uv');
    const pinColorChannel = options.pinColorChannel === null
        ? undefined
        : options.pinColorChannel !== undefined
            ? options.pinColorChannel
            : (colorAttr && colorAttr.itemSize >= 1 && colorAttr.count === vertexCount ? 0 : undefined);
    const pinUvVThreshold = uvAttr && uvAttr.itemSize >= 2 && uvAttr.count === vertexCount
        ? config.pinUvVThreshold
        : undefined;
    const simOptions = {
        enabled: true,
        ...(hulls ? { hulls } : {}),
        ...(pinColorChannel !== undefined ? { pinColorChannel } : {}),
        ...(pinUvVThreshold !== undefined ? { pinUvVThreshold } : {}),
        ...(options.pinWeightFn ? { pinWeightFn: options.pinWeightFn } : {}),
        ...(options.pinnedIndices ? { pinnedIndices: options.pinnedIndices } : {}),
        ...(options.pinMask ? { pinMask: options.pinMask } : {}),
        maxDistanceM: config.maxDistanceM,
        particleRadiusM: config.particleRadiusM,
        damping: config.damping,
        poseDamping: config.poseDamping,
        friction: config.friction,
        substeps: config.substeps,
        iterations: config.iterations,
        stretchCompliance: config.stretchCompliance,
        bendCompliance: config.bendCompliance,
        ...(options.gravity ? { gravity: options.gravity } : {}),
        ...(options.wind ? { wind: options.wind } : {}),
    };
    const sim = new OpenClothSim(panelMesh, simOptions);
    let disposed = false;
    const handle = {
        panelMesh,
        yokeMesh,
        sim,
        hulls,
        config,
        get disposed() {
            return disposed;
        },
        step(dt) {
            if (disposed)
                return;
            sim.step(dt);
        },
        setWind(x, y, z) {
            if (disposed)
                return;
            sim.setWind(x, y, z);
        },
        resetToPose() {
            if (disposed)
                return;
            sim.resetToPose();
        },
        setEnabled(enabled) {
            if (disposed)
                return;
            sim.setEnabled(enabled);
        },
        inspect() {
            const stats = sim.inspect();
            return {
                ...stats,
                disposed,
                panelMeshName: config.panelMesh,
                yokeMeshName: yokeMesh?.name ?? config.yokeMesh ?? null,
                anchorBone: config.anchorBone,
                activePanels: !disposed && stats.enabled ? 1 : 0,
            };
        },
        dispose() {
            if (disposed)
                return;
            disposed = true;
            sim.dispose();
            if (bodyMesh && activeHandleByBody.get(bodyMesh) === handle) {
                activeHandleByBody.delete(bodyMesh);
            }
            if (activeHandleByPanel.get(panelMesh) === handle) {
                activeHandleByPanel.delete(panelMesh);
            }
            controller?._clearHandleIfCurrent(handle);
        },
    };
    if (bodyMesh)
        activeHandleByBody.set(bodyMesh, handle);
    activeHandleByPanel.set(panelMesh, handle);
    controller?._registerHandle(handle);
    return handle;
}
