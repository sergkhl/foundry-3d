import {
  NodeFrame, NodeMaterial, PCFShadowMap, ShadowNode,
  type Camera, type DirectionalLight, type Mesh, type Node, type NodeBuilder, type Object3D, type WebGPURenderer,
} from 'three/webgpu';
import { Fn, float, mix, step } from 'three/tsl';
import type { PortraitStudioRig } from './portraitStudioRig.ts';
import { MorphVelocityTracker } from './morphVelocityFix.ts';

type DrawRim = () => boolean;
type MeasureRim = (draw: DrawRim) => boolean;
type Filter = NonNullable<DirectionalLight['shadow']['filterNode']>;

// A paired Ultra pass can encode depth inside the scene render. Bracket the
// actual GPU pass there, including when the depth cache skips a held pose.
export const ultraPipelines = new WeakMap<WebGPURenderer, PortraitStudioRig>();
export const rimMeasurements = new WeakMap<WebGPURenderer, MeasureRim>();

// Both passes own their override materials. Specialize only the generated
// position stage. Three still handles the original alpha and depth nodes.
const depthMaterials = new WeakSet<NodeMaterial>();
function useDepthPositions(material: NodeMaterial): void {
  if (depthMaterials.has(material)) return;
  depthMaterials.add(material);
  const setup = material.setupPosition;
  material.setupPosition = function (builder) {
    if (!this.positionNode && !('displacementMap' in this && this.displacementMap)) {
      const position = MorphVelocityTracker.setupDepthPosition(builder);
      if (position) return position;
    }
    return setup.call(this, builder);
  };
}

/** The rim pass creates a private depth material on first use and after
 * changes to the skin material. Catch it before Three builds its graph. */
export function bindRimPositions(head: Mesh, camera: Camera): () => void {
  const previous = head.onBeforeRender;
  const before: Mesh['onBeforeRender'] = (...args) => {
    previous.apply(head, args);
    const [, , view, , material] = args;
    if (view === camera && material !== head.material && material instanceof NodeMaterial) {
      useDepthPositions(material);
    }
  };
  head.onBeforeRender = before;
  return () => {
    if (head.onBeforeRender === before) head.onBeforeRender = previous;
  };
}

// WebGPU records the whole beauty pass before submitting it. Submitting the
// depth passes at the first receiver leaves the GPU waiting while the CPU
// encodes the rest of the bust. Issue them at the last ribbon draw instead.
// Both are submitted BEFORE beauty, in the same frame, with the same maps.
export class StudioKeyShadow extends ShadowNode {
  private readonly snapshot = new NodeFrame();
  private pending?: NodeFrame;
  private rim?: DrawRim;
  private ribbons?: Mesh;
  private after?: Mesh['onAfterRender'];
  private restore?: () => void;

  constructor(light: DirectionalLight, private readonly rig: PortraitStudioRig) {
    super(light);
  }

  // r188's directional shadow hook is missing from the type declarations.
  // The studio frustum covers almost the whole portrait. Let every lane
  // sample together, then apply the same inclusive bounds as ShadowNode.
  setupShadowFilter(_builder: NodeBuilder, inputs: Parameters<Filter>[0] & { filterFn: Filter }): Node<'float'> {
    const { shadowCoord: s, filterFn, ...params } = inputs;
    const inside = step(0, s.x).mul(step(s.x, 1)).mul(step(0, s.y)).mul(step(s.y, 1)).mul(step(s.z, 1));
    const visibility = Fn(({ context }) => {
      const filter = (context as { shadowFilter?: Filter }).shadowFilter ?? filterFn;
      return filter({ ...params, shadowCoord: s }) as Node<'float'>;
    })();
    return mix(float(1), visibility, inside);
  }

  override getShadowMaterial(): NodeMaterial {
    const material = super.getShadowMaterial();
    useDepthPositions(material);
    return material;
  }

  attach(mesh?: Mesh): void {
    this.restore?.();
    this.ribbons = mesh;
    this.rim = this.pending = undefined;
    if (!mesh) return;
    const previous = mesh.onAfterRender;
    const after: Mesh['onAfterRender'] = (...args) => {
      previous.apply(mesh, args);
      if (args[1] !== this.rig.scene || args[2] !== this.rig.camera) return;
      const frame = this.pending, draw = this.rim;
      this.rim = this.pending = undefined;
      draw?.();
      if (frame) super.updateShadow(frame);
    };
    mesh.onAfterRender = this.after = after;
    this.restore = () => {
      if (mesh.onAfterRender === after) mesh.onAfterRender = previous;
      this.after = undefined;
      this.restore = undefined;
    };
  }

  detach(mesh?: Mesh): void {
    if (mesh === this.ribbons) this.attach();
  }

  cancelRim(mesh?: Mesh): void {
    if (mesh === this.ribbons) this.rim = undefined;
  }

  private canSubmit(renderer: NonNullable<NodeFrame['renderer']>): boolean {
    const { scene, camera } = this.rig, mesh = this.ribbons;
    // Alternate cameras and custom draw lists must never depend on a later
    // draw. Bundles and culled subtrees can bypass per-object callbacks.
    if (!mesh || mesh.onAfterRender !== this.after || !('isWebGPUBackend' in renderer.backend) || !renderer.transparent ||
        renderer.getRenderObjectFunction() || scene.overrideMaterial || mesh.frustumCulled ||
        !mesh.layers.test(camera.layers) || Array.isArray(mesh.material) ||
        !mesh.material.visible || !mesh.material.transparent) return false;
    for (let o: Object3D | null = mesh; o !== scene; o = o.parent) {
      if (!o?.visible || 'isBundleGroup' in o || 'isLOD' in o) return false;
    }
    return true;
  }

  renderRim(renderer: WebGPURenderer, mesh: Mesh | undefined, draw: DrawRim, prepare: false | (() => void)): boolean {
    const measure = rimMeasurements.get(renderer);
    const render = measure ? () => measure(draw) : draw;
    if (mesh !== this.ribbons) return render();
    this.rim = undefined;
    if (!prepare || ultraPipelines.get(renderer) !== this.rig || !this.canSubmit(renderer)) return render();
    prepare();
    this.rim = render;
    return true;
  }

  override updateShadow(frame: NodeFrame): void {
    const { renderer, scene, camera } = frame, { map, mapSize } = this.shadow;
    if (!renderer || scene !== this.rig.scene || camera !== this.rig.camera ||
        renderer.shadowMap.type !== PCFShadowMap || !map || map.width !== mapSize.x ||
        map.height !== mapSize.y || this.pending || !this.canSubmit(renderer)) {
      this.pending = undefined;
      return super.updateShadow(frame);
    }
    // The receivers need the current matrix while recording their uniforms.
    this.shadow.updateMatrices(this.light);
    // Nested renders reuse Three's live NodeFrame.
    this.snapshot.renderer = renderer;
    this.snapshot.scene = scene;
    this.snapshot.camera = camera;
    this.pending = this.snapshot;
  }
}
