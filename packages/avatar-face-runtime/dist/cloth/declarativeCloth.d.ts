import type { Mesh, Object3D, SkinnedMesh } from 'three/webgpu';
import { type BoneConvexHullSet } from './convexHullCollider.ts';
import { type DeclarativeClothSimConfig, type DeclarativeClothTier } from './declarativeClothConfig.ts';
import { OpenClothSim, type OpenClothSimOptions, type OpenClothSimStats } from './openClothSim.ts';
export { DECLARATIVE_CLOTH_MAX_ACTIVE_PANELS, DECLARATIVE_CLOTH_MAX_VERTICES, DEFAULT_DECLARATIVE_CLOTH_PARAMS, parseDeclarativeClothConfig, parseDeclarativeClothSimConfig, shouldEnableOpenClothSim, type DeclarativeClothSimConfig, type DeclarativeClothTier, } from './declarativeClothConfig.ts';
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
/**
 * Controller enforcing the hard <= 1 active XPBD cloth panel cap across wearable swaps
 * and quality tier switches (Desktop-Ultra XPBD <-> Standard/Mobile VRMC_springBone).
 */
export declare class DeclarativeClothController {
    private active;
    get activeHandle(): DeclarativeClothHandle | null;
    get activeCount(): 0 | 1;
    /** @internal */
    _registerHandle(handle: DeclarativeClothHandle | null): void;
    /** @internal */
    _clearHandleIfCurrent(handle: DeclarativeClothHandle): void;
    mount(options: Omit<MountDeclarativeClothOptions, 'controller' | 'previousHandle'>): DeclarativeClothHandle | null;
    step(dt: number): void;
    setWind(x: number, y: number, z: number): void;
    resetToPose(): void;
    inspect(): DeclarativeClothInspectStats | null;
    dispose(): void;
}
export declare function createDeclarativeClothController(): DeclarativeClothController;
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
export declare function mountDeclarativeClothWearable(options: MountDeclarativeClothOptions): DeclarativeClothHandle | null;
