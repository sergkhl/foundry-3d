import { Color, DepthTexture, Matrix4, OrthographicCamera, RenderTarget, Vector2, Vector3, type Material, type Mesh, type Scene, type WebGPURenderer } from 'three/webgpu';
import { type HairQualityTier } from './hairQuality.ts';
interface RimView {
    /** Head bounding sphere in world meters. */
    center?: Vector3;
    radius?: number;
    /** World position of the rim light. The camera looks at center. */
    rimLightPos?: Vector3;
    /** Linear RGB including light intensity. Changing color alone does not redraw depth. */
    rimLightColor?: Vector3 | Color;
}
export interface RimDepthTransmissionOptions extends RimView {
    /** Calling the factory opts into Ultra. Other explicit tiers and mobile skip all draws. */
    tier?: HairQualityTier;
    isMobile?: boolean;
    enabled?: boolean;
    /** Three.js layer bitmask, default layer 0. Invisible subtrees remain hidden. */
    layerMask?: number;
    /** Restrict the pass to head geometry and occluders such as hair. */
    filter?: (mesh: Mesh) => boolean;
    /** Defaults to RealisticSkinMaterial. Other included surfaces block transmission. */
    isSkin?: (mesh: Mesh, material: Material) => boolean;
}
export interface RimDepthTransmissionFrame extends RimView {
    /** Optional external head/bone pose in addition to visible mesh transforms. */
    headMatrix?: Matrix4;
    /** When omitted, the pass compares the mesh morph influences directly. */
    morphHash?: number | string;
    force?: boolean;
}
export interface RimDepthShaderUniforms {
    readonly rimDepthMap: DepthTexture;
    /** Forward WebGPU projection (near = 0, far = 1) even with reversed-depth storage. */
    readonly rimLightViewProj: Matrix4;
    readonly rimLightPos: Vector3;
    readonly rimLightColor: Vector3;
    readonly rimDepthNearFar: Vector2;
    readonly isOrthographic: true;
}
export interface RimDepthTransmissionPass {
    readonly enabled: boolean;
    readonly disposed: boolean;
    readonly camera: OrthographicCamera;
    readonly renderTarget: RenderTarget;
    /** Render before the beauty pass. Returns true only when depth was redrawn. */
    render(renderer: WebGPURenderer, scene: Scene, frame?: RimDepthTransmissionFrame): boolean;
    /** Stable references, updated by render(). Borrowed until dispose(). */
    getShaderUniforms(): RimDepthShaderUniforms;
    dispose(): void;
}
/** A single depth-only target. Three allocates GPU storage on the first enabled render. */
export declare function createRimDepthTransmissionPass(options?: RimDepthTransmissionOptions): RimDepthTransmissionPass;
export {};
