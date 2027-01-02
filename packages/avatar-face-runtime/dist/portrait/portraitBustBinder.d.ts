import { Texture, type AnimationClip, type BufferGeometry, type Material, type MeshStandardMaterial, type Object3D, type SkinnedMesh } from 'three/webgpu';
import { AvatarHairMaterial, type AvatarHairAlphaMode } from '../hairMaterialTsl.ts';
import { RealisticEyeMaterial, type PortraitEyePalette, type RealisticCaruncleMaterial, type RealisticConjunctivaMaterial, type RealisticCorneaMaterial, type RealisticTearLineMaterial } from '../realisticEyeMaterialTsl.ts';
import { RealisticSkinMaterial, type RimDepthTransmissionConfig } from '../realisticSkinMaterialTsl.ts';
import { type PortraitSpeechCalibrationConfig } from '../speechCalibration.ts';
import type { TutorFacePoseOutput, TutorFaceRigTargets } from '../tutorFaceDriver.ts';
import { VrmCoreSolver, type VrmCoreSource } from '../vrmCoreSolver.ts';
import { type MorphVelocityTracker } from './morphVelocityFix.ts';
import { type ArkitWrinkleWeights, type PoseCorrectNormalsUpdater } from './poseCorrectNormals.ts';
import { MicroStrandRibbons, type MicroStrandColorPalette, type MicroStrandData, type MicroStrandTier } from './microStrandRibbons.ts';
import { RealisticOralMaterial } from './oralMaterialsTsl.ts';
import type { PortraitStyle } from './portraitStudioRig.ts';
export * from './morphVelocityFix.ts';
export * from './poseCorrectNormals.ts';
export { DEFAULT_PORTRAIT_EYE_PALETTE, type PortraitEyePalette, } from '../realisticEyeMaterialTsl.ts';
export { parsePortraitSpeechCalibration, resolveSpeechCalibration, type PortraitSpeechCalibrationConfig, type ResolvedSpeechCalibration, } from '../speechCalibration.ts';
export type PortraitDisposable = {
    dispose(): void;
};
export type PortraitReflectionTarget = {
    readonly texture: Texture;
    dispose(): void;
};
export type PortraitSkinnedMesh = SkinnedMesh<BufferGeometry, Material>;
/** Optional per-subject hair card / scalp optical calibration overrides. */
export interface PortraitHairCalibration {
    readonly hairCenter?: readonly [number, number, number];
    readonly hairRadii?: readonly [number, number, number];
    readonly normalTransfer?: number;
    readonly anisotropy?: number;
    readonly specSharpness?: number;
    readonly secondaryStrength?: number;
    readonly rootAO?: number;
    readonly rimTransmission?: number;
    readonly fiberDetail?: number;
}
/** Declarative per-subject portrait appearance configuration read from manifest or GLB extras. */
export interface PortraitAppearanceConfig {
    /** GPU micro-strand fiber colors (upper/lower lash, brow, hairline, flyaways, transmitted tint). */
    microStrandColors?: Partial<MicroStrandColorPalette>;
    /** Optional dye hex applied to `AvatarHairMaterial` meshes via live `material.color` uniform. */
    hairTintHex?: string;
    /** Optional hair optical calibration overrides (anisotropy, spec sharpness, rim transmission, etc.). */
    hairCalibration?: Partial<PortraitHairCalibration>;
    /** Ocular appearance overrides (iris/sclera tint, limbal darken, cornea/tear finish, caruncle/conjunctiva). */
    eyePalette?: Partial<PortraitEyePalette>;
    /** Optional per-subject speech calibration overrides (profile, gains, aperture budget, thresholds). */
    speechCalibration?: PortraitSpeechCalibrationConfig;
    /** Optional skin lip satin wetness strength [0, 1] (default 0.14). */
    lipWetStrength?: number;
    /** Optional skin lip satin roughness [0, 1] (default 0.36). */
    lipWetRoughness?: number;
}
/** Sources accepted by `extractPortraitAppearance`. */
export interface PortraitAppearanceSource {
    readonly manifest?: unknown;
    readonly gltfJson?: unknown;
    readonly root?: Object3D;
}
/** Default studio portrait appearance preserving 100% parity for shipping busts when extras are omitted. */
export declare const DEFAULT_PORTRAIT_APPEARANCE: Readonly<{
    microStrandColors: Readonly<Required<MicroStrandColorPalette>>;
    eyePalette: Readonly<{
        irisTintHex: string;
        scleraTintHex: string;
        limbalDarken: number;
        irisSssStrength: number;
        irisCausticTint: readonly [number, number, number];
        pupilScale: number;
        irisRoughness: number;
        upperLidShadow: number;
        lowerLidShadow: number;
        corneaRoughness: number;
        corneaSpecularIntensity: number;
        corneaIor: number;
        tearLineRoughness: number;
        tearLineSpecularIntensity: number;
        tearLineMeniscusStrength: number;
        conjunctivaRecessHex: string;
    }>;
    lipWetStrength: number;
    lipWetRoughness: number;
}>;
/**
 * Extract declarative `appearance` / `portraitAppearance` fields from portrait manifest,
 * GLB JSON extras (`scenes[0].extras`, `asset.extras`, `foundryTutorBust`), or scene root `userData`,
 * falling back to exact shipping defaults when absent.
 */
export declare function extractPortraitAppearance(source?: PortraitAppearanceSource): PortraitAppearanceConfig;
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
        colors?: Partial<MicroStrandColorPalette>;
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
        palette?: Partial<PortraitEyePalette>;
    };
    hair: {
        materials: string[];
        threeAttribute: string;
        bindAs: string;
        shadowCasters: string[];
        tintHex?: string;
        calibration?: Partial<PortraitHairCalibration>;
    };
    appearance?: PortraitAppearanceConfig;
    portraitAppearance?: PortraitAppearanceConfig;
    speechCalibration?: PortraitSpeechCalibrationConfig;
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
    /** Enable MSAA alpha-to-coverage at the edge of the depth-writing cards. */
    alphaToCoverage?: boolean;
    /** Specialize the fixed photorealistic preset when there is no material editor. */
    studioCards?: boolean;
    /** Optional declarative hair dye hex applied via `material.color` without texture cloning. */
    hairTintHex?: string;
    /** Optional per-subject optical calibration overrides. */
    hairCalibration?: Partial<PortraitHairCalibration>;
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
    /** Factory for the wet-eye reflection target (required for `style === 'realistic'`). */
    createEyeReflection?: () => PortraitReflectionTarget;
    /** Explicit binding hints override; defaults to `gltf.parser.json.scenes[0].extras.foundryTutorBust`. */
    hints?: PortraitBindingHints;
    /** Optional portrait manifest metadata carrying declarative `appearance` / `portraitAppearance` fields. */
    manifest?: unknown;
    /** Optional runtime appearance overrides applied immediately after bind (resettable via `applyAppearanceOverrides(null)`). */
    appearance?: Partial<PortraitAppearanceConfig>;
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
    private readonly facialCardEntries;
    private readonly hairMeshes;
    private readonly hairEntries;
    private readonly eyeInteriorEntries;
    private readonly corneaEntries;
    private readonly eyeEnvMaterials;
    private reflection?;
    private leftEyeMaterial?;
    private rightEyeMaterial?;
    private leftCorneaMaterial?;
    private rightCorneaMaterial?;
    private tearLineMaterial?;
    private caruncleMaterial?;
    private conjunctivaMaterial?;
    private caruncleBaseColor?;
    private conjunctivaBaseColor?;
    private baselineRawAppearance;
    private overrideRawAppearance;
    private hasLipWetnessOverride;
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
        readonly tearLine?: RealisticTearLineMaterial;
        readonly caruncle?: RealisticCaruncleMaterial;
        readonly conjunctiva?: RealisticConjunctivaMaterial;
    };
    /** Effective resolved portrait appearance (extracted manifest/GLB baseline plus active runtime overrides). */
    get appearance(): Readonly<PortraitAppearanceConfig>;
    private effectiveRawAppearance;
    /** Merge additional manifest-level baseline appearance fields (e.g. from `PortraitBustController`). */
    mergeBaselineAppearance(baseline: Partial<PortraitAppearanceConfig>): void;
    /** Update GPU micro-strand fiber colors (and lash/brow backing cards) live, or pass null to reset to baseline. */
    setMicroStrandColors(palette: Partial<MicroStrandColorPalette> | null): void;
    /**
     * Apply declarative runtime appearance overrides (micro-strand colors, hair tint/calibration,
     * eye palette, lip satin finish) live on GPU uniforms without shader recompiles or texture cloning.
     * Pass `null` to reset all overrides cleanly back to the bust's bound baseline.
     */
    applyAppearanceOverrides(overrides: Partial<PortraitAppearanceConfig> | null): void;
    private applyMicroStrandAppearance;
    private applyCurrentAppearance;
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
