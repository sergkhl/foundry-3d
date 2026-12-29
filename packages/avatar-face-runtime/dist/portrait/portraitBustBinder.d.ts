import { Texture, type AnimationClip, type BufferGeometry, type Material, type MeshStandardMaterial, type Object3D, type SkinnedMesh } from 'three/webgpu';
import { AvatarHairMaterial, type AvatarHairAlphaMode } from '../hairMaterialTsl.js';
import { RealisticEyeMaterial, type RealisticCaruncleMaterial, type RealisticConjunctivaMaterial, type RealisticCorneaMaterial } from '../realisticEyeMaterialTsl.js';
import { RealisticSkinMaterial, type RimDepthTransmissionConfig } from '../realisticSkinMaterialTsl.js';
import type { TutorFacePoseOutput, TutorFaceRigTargets } from '../tutorFaceDriver.js';
import { VrmCoreSolver, type VrmCoreSource } from '../vrmCoreSolver.js';
import { type MorphVelocityTracker } from './morphVelocityFix.js';
import { type ArkitWrinkleWeights, type PoseCorrectNormalsUpdater } from './poseCorrectNormals.js';
import { MicroStrandRibbons, type MicroStrandData, type MicroStrandTier } from './microStrandRibbons.js';
import { RealisticOralMaterial } from './oralMaterialsTsl.js';
import type { PortraitStyle } from './portraitStudioRig.js';
export * from './morphVelocityFix.js';
export * from './poseCorrectNormals.js';
export type PortraitDisposable = {
    dispose(): void;
};
export type PortraitReflectionTarget = {
    readonly texture: Texture;
    dispose(): void;
};
export type PortraitSkinnedMesh = SkinnedMesh<BufferGeometry, Material>;
export interface ZeroDeltaMorphReclaimResult {
    readonly reclaimed: boolean;
    readonly vertexCount: number;
    readonly morphCount: number;
    readonly reclaimedBytes: number;
}
/** Run before the first render, while r187 has yet to pack its morph texture. */
export declare function decoupleZeroDeltaMorphs(mesh: PortraitSkinnedMesh, epsilon?: number): ZeroDeltaMorphReclaimResult;
export interface DynamicFaceOptions {
    /** Driver angles avoid any bind-pose rotation on the eyeball joints. */
    pose?: Pick<TutorFacePoseOutput, 'leftEyePitchRad' | 'rightEyePitchRad' | 'pupilScale'> & Partial<Pick<TutorFacePoseOutput, 'leftEyeYawRad' | 'rightEyeYawRad'>>;
    /** Skip pose-normal uploads for changes up to this amount (default 1e-4). */
    epsilon?: number;
}
export interface PortraitBindingHints {
    id: string;
    skin: {
        material: string;
        wrinkleTextureIndex?: number;
        microPoreTextureIndex?: number;
        oralLiningUvRect?: [number, number, number, number];
    };
    microStrands?: {
        attachmentsBufferView: number;
        pointsBufferView: number;
        standardCount: number;
        ultraCount: number;
        pointCountPerStrand: number;
    };
    eyes: {
        interior: string[];
        cornea: string[];
        tearLine: string;
        caruncle?: string;
        lining?: string;
        irisUvCenter: [number, number];
        irisUvRadius: number;
        irisUvLinear?: boolean;
        bakedLidShadow?: boolean;
    };
    hair: {
        materials: string[];
        threeAttribute: string;
        bindAs: string;
        shadowCasters: string[];
    };
}
/** Structural GLTF / scene input accepted by the portrait bust binder. */
export interface PortraitGltfSource extends VrmCoreSource {
    animations?: readonly AnimationClip[];
    parser?: VrmCoreSource['parser'] & {
        getDependency?(type: 'texture' | 'bufferView', index: number): Promise<unknown>;
        json?: {
            scenes?: readonly {
                extras?: {
                    foundryTutorBust?: PortraitBindingHints;
                    [key: string]: unknown;
                };
            }[];
            nodes?: readonly {
                name?: string;
                extensions?: Record<string, unknown>;
                [key: string]: unknown;
            }[];
            extensions?: Record<string, unknown>;
            [key: string]: unknown;
        };
    };
}
export interface PortraitHairMaterialConfig {
    /** True for realistic multi-card busts (carrying `foundryTutorBust` hints). */
    realistic: boolean;
    /** Base coverage mode. The realistic groom resolves soft layers separately. */
    alphaMode: AvatarHairAlphaMode;
    /** Enable MSAA alpha-to-coverage for Standard mask mode A/B evaluation. */
    alphaToCoverage?: boolean;
}
export interface PortraitBustBindOptions {
    /** Expected portrait asset ID (validated against `foundryTutorBust.id` on realistic busts). */
    id: string;
    /** Portrait shading tier (`'realistic'` or `'stylized'`). */
    style: PortraitStyle;
    /** Initial hair card alpha mode. */
    hairAlphaMode: AvatarHairAlphaMode;
    /** Enable MSAA alpha-to-coverage on hair cards when in mask mode. */
    hairAlphaToCoverage?: boolean;
    /** Optional Desktop Ultra correlated micro-pore RGBA detail tile. */
    microPoreMap?: Texture | null;
    /** Optional quantized GPU micro-strand data anchored to Head skin triangles. */
    microStrandData?: MicroStrandData | null;
    /** Micro-strand ribbon density tier ('standard' = 256, 'ultra' = 1,024). */
    microStrandTier?: MicroStrandTier;
    /** Factory for the wet-eye PMREM reflection target (required for `style === 'realistic'`). */
    createEyeReflection?: () => PortraitReflectionTarget;
    /** Explicit binding hints override; defaults to `gltf.parser.json.scenes[0].extras.foundryTutorBust`. */
    hints?: PortraitBindingHints;
    /** Fixed step frequency for `VrmCoreSolver` in Hz (default 90). */
    solverFixedHz?: number;
    /** Enforce canonical 52-channel ARKit morph dictionary on face primitives (default true). */
    requireCanonicalArkit52?: boolean;
    /** Remove entire all-zero morph sets before discovery (default true). */
    reclaimZeroDeltaMorphs?: boolean;
    /** Borrow a baked linear RGBA head tile. Omit for the shared fallback or pass null to disable. */
    wrinkleMap?: Texture | null;
    /** Optional abort signal checked before GPU material allocation. */
    signal?: AbortSignal;
    /**
     * Optional per-mesh pre-bind hook invoked before morph discovery and material replacement
     * (seam for Wave 1 zero-delta morph decoupling).
     */
    prepareMesh?: (mesh: PortraitSkinnedMesh, raw: MeshStandardMaterial) => void;
    /**
     * Optional post-creation hook for every bound `RealisticSkinMaterial`
     * (seam for Wave 1 rim-depth transmission and micro-pore configuration).
     */
    onSkinMaterial?: (material: RealisticSkinMaterial, raw: MeshStandardMaterial, mesh: PortraitSkinnedMesh) => void;
    /**
     * Optional post-creation hook for every bound `AvatarHairMaterial`, re-invoked
     * when `setHairAlphaMode()` rebuilds hair card materials.
     */
    onHairMaterial?: (material: AvatarHairMaterial, raw: MeshStandardMaterial, mesh: PortraitSkinnedMesh) => void;
}
export declare function readPortraitBindingHints(gltf: PortraitGltfSource): PortraitBindingHints | undefined;
export interface PortraitEmbeddedAssets {
    wrinkleMap?: Texture;
    microPoreMap?: Texture;
    microStrandData?: MicroStrandData;
}
/** Resolve the extra GLB dependencies that no glTF material references.
 * The caller owns the returned textures, just like the raw scene textures. */
export declare function loadPortraitEmbeddedAssets(gltf: PortraitGltfSource, { signal, loadMicroPores }?: {
    signal?: AbortSignal;
    loadMicroPores?: boolean;
}): Promise<PortraitEmbeddedAssets>;
/** Construct a calibrated `AvatarHairMaterial` for either a portrait scalp shell or hair cards. */
export declare function createPortraitHairMaterial(raw: MeshStandardMaterial, config: PortraitHairMaterialConfig): AvatarHairMaterial;
/**
 * Owns all loaded bust GPU resources, bound TSL portrait materials, VRM-Core solver,
 * and discovered ARKit morph targets for a talking-head portrait bust.
 */
export declare class PortraitBustBinding {
    readonly root: Object3D;
    readonly hints?: PortraitBindingHints;
    readonly meshes: PortraitSkinnedMesh[];
    readonly morphMeshes: PortraitSkinnedMesh[];
    readonly faceMeshes: PortraitSkinnedMesh[];
    readonly skinMeshes: PortraitSkinnedMesh[];
    readonly eyeMeshes: PortraitSkinnedMesh[];
    readonly skinMaterials: RealisticSkinMaterial[];
    readonly oralMaterials: RealisticOralMaterial[];
    readonly hairCardMeshes: PortraitSkinnedMesh[];
    readonly poseNormalUpdaters: PoseCorrectNormalsUpdater[];
    readonly morphVelocityTrackers: MorphVelocityTracker[];
    microStrandRibbons?: MicroStrandRibbons;
    reclaimedMorphBytes: number;
    reclaimedMorphVertices: number;
    reclaimedMorphMeshes: number;
    readonly targets: TutorFaceRigTargets;
    private readonly asymmetry;
    private readonly wrinkles;
    private readonly resources;
    private readonly poreStrengths;
    private readonly cards;
    private readonly facialCards;
    private readonly hairMeshes;
    private readonly eyeEnvMaterials;
    private reflection?;
    private leftEyeMaterial?;
    private rightEyeMaterial?;
    private leftCorneaMaterial?;
    private rightCorneaMaterial?;
    private caruncleMaterial?;
    private conjunctivaMaterial?;
    private onHairMaterial?;
    private _alphaMode;
    private _alphaToCoverage;
    private _primaryFaceMesh?;
    private _solver?;
    constructor(gltf: PortraitGltfSource, hintsOverride?: PortraitBindingHints);
    get alphaMode(): AvatarHairAlphaMode;
    get alphaToCoverage(): boolean;
    get solver(): VrmCoreSolver;
    get primaryFaceMesh(): PortraitSkinnedMesh;
    get hairMaterials(): readonly AvatarHairMaterial[];
    get eyeMaterials(): {
        readonly left?: RealisticEyeMaterial;
        readonly right?: RealisticEyeMaterial;
        readonly leftCornea?: RealisticCorneaMaterial;
        readonly rightCornea?: RealisticCorneaMaterial;
        readonly caruncle?: RealisticCaruncleMaterial;
        readonly conjunctiva?: RealisticConjunctivaMaterial;
    };
    /** Sync custom eye reflection envMaps (`Eye_Cornea`, `Eye_TearLine`, `Eye_Caruncle`) with studio orbit. */
    setEyeEnvMapRotationY(rad: number): void;
    /** @internal Called by `bindPortraitBust` inside an ownership-preserving try/catch. */
    bind(gltf: PortraitGltfSource, options: PortraitBustBindOptions): void;
    /** Adjust the finish in place, preserving each skin's roughness when omitted. */
    setLipWetness(strength: number, roughness?: number): void;
    /** Preserve each skin's calibrated strength across quality switches. */
    setMicroPoreEnabled(enabled: boolean): void;
    /** The pass owns the depth texture. Refresh the copied light transforms after each render. */
    setRimDepthTransmission(uniforms: RimDepthTransmissionConfig | null): void;
    setMicroStrandTier(tier: MicroStrandTier): void;
    /**
     * Call after TutorFaceDriver.applyToRig and before rendering. The returned
     * weights are reused. Velocity history is committed by the MRT after draw.
     */
    updateDynamicFace(options?: DynamicFaceOptions): Readonly<ArkitWrinkleWeights>;
    setHairAlphaMode(mode: AvatarHairAlphaMode, alphaToCoverage?: boolean): void;
    /** Register an auxiliary GPU resource (e.g. pose-normal updater or micro-strand ribbons) for disposal with this bust. */
    attachResource(resource: PortraitDisposable): void;
    dispose(): void;
}
/**
 * Bind a parsed portrait bust GLTF into calibrated TSL materials, VRM-Core rig,
 * and ARKit face targets. Releases all loaded GPU resources if binding fails or aborts.
 */
export declare function bindPortraitBust(gltf: PortraitGltfSource, options: PortraitBustBindOptions): PortraitBustBinding;
