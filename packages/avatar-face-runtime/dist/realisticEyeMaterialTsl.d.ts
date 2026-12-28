import { Color, MeshPhysicalNodeMaterial, MeshStandardNodeMaterial, Vector2, type ColorRepresentation, type Material, type Texture } from 'three/webgpu';
export interface RealisticEyeMaterialOptions {
    /** One projected sRGB iris/sclera tile, using glTF UVs with V = 0 at the top. */
    map?: Texture | null;
    irisParallaxDepth?: number;
    irisUvCenter?: Vector2;
    irisUvRadius?: number;
    pupilScale?: number;
    limbalDarken?: number;
    scleraTint?: ColorRepresentation;
    scleraVesselStrength?: number;
    scleraVesselColor?: ColorRepresentation;
    /** Undo portrait_face.eye_map's fixed sRGB lid tint. Auto-detected for eye_L/R. */
    bakedLidShadow?: boolean;
    upperLidShadow?: number;
    lowerLidShadow?: number;
    upperLidClearance?: number;
    lowerLidClearance?: number;
    gazePitch?: number;
    blinkAmount?: number;
    eyeRoughness?: number;
}
export interface RealisticLidState {
    blink?: number;
    wide?: number;
    squint?: number;
    /** Radians, positive up, like TutorFaceDriver.leftEyePitchRad. */
    gazePitch?: number;
}
/** One instance per eye, so a wink can shadow either lash line independently. */
export declare class RealisticEyeMaterial extends MeshStandardNodeMaterial {
    readonly uIrisParallaxDepth: import("three/webgpu").UniformNode<"float", number>;
    readonly uIrisUvCenter: import("three/webgpu").UniformNode<"vec2", Vector2>;
    readonly uIrisUvRadius: import("three/webgpu").UniformNode<"float", number>;
    readonly uPupilScale: import("three/webgpu").UniformNode<"float", number>;
    readonly uLimbalDarken: import("three/webgpu").UniformNode<"float", number>;
    readonly uScleraTint: import("three/webgpu").UniformNode<"color", Color>;
    readonly uScleraVesselStrength: import("three/webgpu").UniformNode<"float", number>;
    readonly uScleraVesselColor: import("three/webgpu").UniformNode<"color", Color>;
    readonly uUpperLidShadow: import("three/webgpu").UniformNode<"float", number>;
    readonly uLowerLidShadow: import("three/webgpu").UniformNode<"float", number>;
    readonly uUpperLidClearance: import("three/webgpu").UniformNode<"float", number>;
    readonly uLowerLidClearance: import("three/webgpu").UniformNode<"float", number>;
    readonly uGazePitch: import("three/webgpu").UniformNode<"float", number>;
    readonly uBlinkAmount: import("three/webgpu").UniformNode<"float", number>;
    readonly uEyeRoughness: import("three/webgpu").UniformNode<"float", number>;
    private bakedLidShadow;
    constructor(options?: RealisticEyeMaterialOptions);
    /** Clearances describe the pre-blink aperture. A legacy driver can still
     * update just the blink without leaving a stale, twice-applied closure. */
    setLidState({ blink, wide, squint, gazePitch }: RealisticLidState): void;
    copy(source: Material): this;
    private setupEyeNodes;
}
export declare function createRealisticEyeInteriorMaterial(options?: RealisticEyeMaterialOptions): RealisticEyeMaterial;
export interface RealisticWetEyeMaterialOptions {
    color?: ColorRepresentation;
    /** Face-on coverage. The Fresnel ramp increases it gently toward the rim. */
    opacity?: number;
    roughness?: number;
    clearcoat?: number;
    clearcoatRoughness?: number;
    ior?: number;
    specularIntensity?: number;
}
/** Transparent outer dome, with a dark diffuse base to preserve iris contrast. */
export declare function createRealisticCorneaMaterial(options?: RealisticWetEyeMaterialOptions): MeshPhysicalNodeMaterial;
export interface RealisticTearLineMaterialOptions extends RealisticWetEyeMaterialOptions {
    meniscusStrength?: number;
}
/** Lower-lid meniscus and warm inner caruncle. V runs across the wet strip. */
export declare function createRealisticTearLineMaterial(options?: RealisticTearLineMaterialOptions): MeshPhysicalNodeMaterial & {
    uMeniscusStrength: import("three/webgpu").UniformNode<"float", number>;
};
