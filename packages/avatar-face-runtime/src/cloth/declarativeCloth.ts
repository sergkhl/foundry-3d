import type { Mesh, Object3D, SkinnedMesh } from 'three/webgpu';
import { buildBoneConvexHulls, type BoneConvexHullSet } from './convexHullCollider.ts';
import {
  DECLARATIVE_CLOTH_MAX_VERTICES, parseDeclarativeClothConfig, shouldEnableOpenClothSim,
  type DeclarativeClothSimConfig, type DeclarativeClothTier,
} from './declarativeClothConfig.ts';
import {
  OpenClothSim, type OpenClothSimOptions, type OpenClothSimStats,
} from './openClothSim.ts';

export {
  DECLARATIVE_CLOTH_MAX_ACTIVE_PANELS,
  DECLARATIVE_CLOTH_MAX_VERTICES,
  DEFAULT_DECLARATIVE_CLOTH_PARAMS,
  parseDeclarativeClothConfig,
  parseDeclarativeClothSimConfig,
  shouldEnableOpenClothSim,
  type DeclarativeClothSimConfig,
  type DeclarativeClothTier,
} from './declarativeClothConfig.ts';

export interface DeclarativeClothInspectStats extends OpenClothSimStats {
  readonly disposed: boolean;
  readonly panelMeshName: string;
  readonly yokeMeshName: string | null;
  readonly anchorBone: string;
  readonly activePanels: 0 | 1;
}

export interface DeclarativeClothHandle {
  readonly panelMesh: Mesh;
  readonly yokeMesh: Mesh | null;
  readonly sim: OpenClothSim;
  readonly hulls: BoneConvexHullSet | null;
  readonly config: DeclarativeClothSimConfig;
  readonly disposed: boolean;
  step(dt: number): void;
  setWind(x: number, y: number, z: number): void;
  resetToPose(): void;
  setEnabled(enabled: boolean): void;
  inspect(): DeclarativeClothInspectStats;
  dispose(): void;
}

export interface MountDeclarativeClothOptions {
  readonly tier: DeclarativeClothTier;
  /** Explicit Desktop-Ultra opt-in flag (defaults to true). */
  readonly optIn?: boolean;
  /** Mounted wearable root (or the panel mesh directly) containing config.panelMesh. */
  readonly wearableRoot: Object3D;
  /** Animated body SkinnedMesh used to fit 26-DOP per-bone hulls (optional if hulls provided). */
  readonly bodyMesh?: SkinnedMesh;
  /** Optional pre-built shared BoneConvexHullSet (reused without refitting). */
  readonly hulls?: BoneConvexHullSet;
  /** Declarative config or raw manifest/metadata/extras containing clothSim. */
  readonly config?: DeclarativeClothSimConfig | unknown;
  /** Optional alias for raw manifest/metadata/extras containing clothSim. */
  readonly metadata?: unknown;
  /** Previously active cloth handle to dispose before activating a new one (enforces <= 1 cap). */
  readonly previousHandle?: DeclarativeClothHandle | null;
  /** Optional controller enforcing <= 1 active XPBD cloth panel across swaps. */
  readonly controller?: DeclarativeClothController;
  /** Optional dominant bone weight threshold when fitting body hulls (default 0.35). */
  readonly hullWeightThreshold?: number;
  /** Optional COLOR_0 channel override for freedom weights (defaults to 0 when 'color' exists; null disables). */
  readonly pinColorChannel?: 0 | 1 | 2 | 3 | null;
  /** Optional additional pin weight function combined with COLOR_0.r and pinUvVThreshold. */
  readonly pinWeightFn?: OpenClothSimOptions['pinWeightFn'];
  /** Optional additional pinned vertex indices. */
  readonly pinnedIndices?: Iterable<number>;
  /** Optional per-vertex pin mask. */
  readonly pinMask?: ArrayLike<number | boolean>;
  /** Optional world gravity override in m/s^2. */
  readonly gravity?: readonly [number, number, number];
  /** Optional initial world wind acceleration in m/s^2. */
  readonly wind?: readonly [number, number, number];
}

const activeHandleByBody = new WeakMap<SkinnedMesh, DeclarativeClothHandle>();
const activeHandleByPanel = new WeakMap<Mesh, DeclarativeClothHandle>();

function isMeshObject(node: Object3D | null | undefined): node is Mesh {
  return Boolean(node && 'isMesh' in node && (node as { isMesh?: boolean }).isMesh === true);
}

function findNamedMesh(root: Object3D, name: string): Mesh | null {
  if (isMeshObject(root) && root.name === name) return root;
  let found: Mesh | null = null;
  root.traverse(node => {
    if (!found && isMeshObject(node) && node.name === name) {
      found = node;
    }
  });
  return found;
}

function discoverConfigFromRoot(root: Object3D): DeclarativeClothSimConfig | null {
  const direct = parseDeclarativeClothConfig(root.userData);
  if (direct) return direct;
  let discovered: DeclarativeClothSimConfig | null = null;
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
  private active: DeclarativeClothHandle | null = null;

  get activeHandle(): DeclarativeClothHandle | null {
    if (this.active?.disposed) this.active = null;
    return this.active;
  }

  get activeCount(): 0 | 1 {
    return this.activeHandle ? 1 : 0;
  }

  /** @internal */
  _registerHandle(handle: DeclarativeClothHandle | null): void {
    this.active = handle;
  }

  /** @internal */
  _clearHandleIfCurrent(handle: DeclarativeClothHandle): void {
    if (this.active === handle) this.active = null;
  }

  mount(options: Omit<MountDeclarativeClothOptions, 'controller' | 'previousHandle'>): DeclarativeClothHandle | null {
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

  step(dt: number): void {
    this.activeHandle?.step(dt);
  }

  setWind(x: number, y: number, z: number): void {
    this.activeHandle?.setWind(x, y, z);
  }

  resetToPose(): void {
    this.activeHandle?.resetToPose();
  }

  inspect(): DeclarativeClothInspectStats | null {
    return this.activeHandle?.inspect() ?? null;
  }

  dispose(): void {
    this.activeHandle?.dispose();
    this.active = null;
  }
}

export function createDeclarativeClothController(): DeclarativeClothController {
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
export function mountDeclarativeClothWearable(
  options: MountDeclarativeClothOptions,
): DeclarativeClothHandle | null {
  const { tier, optIn = true, wearableRoot, bodyMesh, previousHandle, controller } = options;

  if (!shouldEnableOpenClothSim(tier, optIn)) {
    if (previousHandle && !previousHandle.disposed) previousHandle.dispose();
    if (bodyMesh) {
      const priorOnBody = activeHandleByBody.get(bodyMesh);
      if (priorOnBody && !priorOnBody.disposed) priorOnBody.dispose();
    }
    const priorOnController = controller?.activeHandle;
    if (priorOnController && !priorOnController.disposed) priorOnController.dispose();
    return null;
  }

  const rawConfig = options.config !== undefined ? options.config : options.metadata;
  const config = rawConfig !== undefined
    ? parseDeclarativeClothConfig(rawConfig)
    : discoverConfigFromRoot(wearableRoot);
  if (!config) return null;

  const panelMesh = findNamedMesh(wearableRoot, config.panelMesh);
  if (!panelMesh) return null;

  const yokeMesh = config.yokeMesh ? findNamedMesh(wearableRoot, config.yokeMesh) : null;
  if (yokeMesh && yokeMesh === panelMesh) return null;

  const position = panelMesh.geometry?.getAttribute('position');
  const vertexCount = position?.count ?? 0;
  if (vertexCount < 3 || vertexCount > DECLARATIVE_CLOTH_MAX_VERTICES) {
    return null;
  }

  // Enforce hard <= 1 active XPBD cloth panel cap before allocating or attaching the new simulation.
  if (previousHandle && !previousHandle.disposed) previousHandle.dispose();
  const priorOnController = controller?.activeHandle;
  if (priorOnController && !priorOnController.disposed) priorOnController.dispose();
  if (bodyMesh) {
    const priorOnBody = activeHandleByBody.get(bodyMesh);
    if (priorOnBody && !priorOnBody.disposed) priorOnBody.dispose();
  }
  const priorOnPanel = activeHandleByPanel.get(panelMesh);
  if (priorOnPanel && !priorOnPanel.disposed) priorOnPanel.dispose();

  const hulls: BoneConvexHullSet | null = options.hulls ?? (
    bodyMesh
      ? buildBoneConvexHulls(bodyMesh, {
        boneNames: config.hullBones,
        skinMarginM: config.skinMarginM,
        weightThreshold: options.hullWeightThreshold,
      })
      : null
  );

  const colorAttr = panelMesh.geometry.getAttribute('color');
  const uvAttr = panelMesh.geometry.getAttribute('uv');
  const pinColorChannel: 0 | 1 | 2 | 3 | undefined = options.pinColorChannel === null
    ? undefined
    : options.pinColorChannel !== undefined
      ? options.pinColorChannel
      : (colorAttr && colorAttr.itemSize >= 1 && colorAttr.count === vertexCount ? 0 : undefined);
  const pinUvVThreshold: number | undefined = uvAttr && uvAttr.itemSize >= 2 && uvAttr.count === vertexCount
    ? config.pinUvVThreshold
    : undefined;

  const simOptions: OpenClothSimOptions = {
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

  const handle: DeclarativeClothHandle = {
    panelMesh,
    yokeMesh,
    sim,
    hulls,
    config,
    get disposed() {
      return disposed;
    },
    step(dt: number) {
      if (disposed) return;
      sim.step(dt);
    },
    setWind(x: number, y: number, z: number) {
      if (disposed) return;
      sim.setWind(x, y, z);
    },
    resetToPose() {
      if (disposed) return;
      sim.resetToPose();
    },
    setEnabled(enabled: boolean) {
      if (disposed) return;
      sim.setEnabled(enabled);
    },
    inspect(): DeclarativeClothInspectStats {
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
      if (disposed) return;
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

  if (bodyMesh) activeHandleByBody.set(bodyMesh, handle);
  activeHandleByPanel.set(panelMesh, handle);
  controller?._registerHandle(handle);

  return handle;
}
