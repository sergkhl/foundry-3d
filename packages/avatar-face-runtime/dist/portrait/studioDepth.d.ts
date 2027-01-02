import { NodeFrame, NodeMaterial, ShadowNode, type Camera, type DirectionalLight, type Mesh, type Node, type NodeBuilder, type WebGPURenderer } from 'three/webgpu';
import type { PortraitStudioRig } from './portraitStudioRig.ts';
type DrawRim = () => boolean;
type MeasureRim = (draw: DrawRim) => boolean;
type Filter = NonNullable<DirectionalLight['shadow']['filterNode']>;
export declare const ultraPipelines: WeakMap<WebGPURenderer, PortraitStudioRig>;
export declare const rimMeasurements: WeakMap<WebGPURenderer, MeasureRim>;
/** The rim pass creates a private depth material on first use and after
 * changes to the skin material. Catch it before Three builds its graph. */
export declare function bindRimPositions(head: Mesh, camera: Camera): () => void;
export declare class StudioKeyShadow extends ShadowNode {
    private readonly rig;
    private readonly snapshot;
    private pending?;
    private rim?;
    private ribbons?;
    private after?;
    private restore?;
    constructor(light: DirectionalLight, rig: PortraitStudioRig);
    setupShadowFilter(_builder: NodeBuilder, inputs: Parameters<Filter>[0] & {
        filterFn: Filter;
    }): Node<'float'>;
    getShadowMaterial(): NodeMaterial;
    attach(mesh?: Mesh): void;
    detach(mesh?: Mesh): void;
    cancelRim(mesh?: Mesh): void;
    private canSubmit;
    renderRim(renderer: WebGPURenderer, mesh: Mesh | undefined, draw: DrawRim, prepare: false | (() => void)): boolean;
    updateShadow(frame: NodeFrame): void;
}
export {};
