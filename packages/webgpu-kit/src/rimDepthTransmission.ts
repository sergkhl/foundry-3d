import {
  Color, DepthTexture, FloatType, FrontSide, Matrix4, NoBlending, NodeMaterial, OrthographicCamera,
  RendererUtils, RenderTarget, Vector2, Vector3, WebGPUCoordinateSystem,
  type Material, type Mesh, type Node, type Scene, type Skeleton, type SkinnedMesh, type Texture, type WebGPURenderer,
} from 'three/webgpu';
import { clipSpace, materialOpacity, texture, vec4 } from 'three/tsl';
import { DEFAULT_HAIR_ALPHA_CUTOFF, type HairQualityTier } from './hairQuality.ts';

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

const SIZE = 512;
// A 20-bit depth grid leaves ample precision for a portrait (< 1 um at a
// one-meter depth range). A half step marks a blocker, preserving depth order
// even when a hair card is immediately in front of or behind an ear.
const DEPTH_SCALE = 2 ** 20;
type SourceMaterial = NodeMaterial & { map?: Texture; alphaMap?: Texture; isRealisticSkinMaterial?: boolean };
interface Entry {
  skinPositionNode?: Node | null;
  blockerVersion: number;
  map?: Texture;
  alphaMap?: Texture;
  skin?: NodeMaterial;
  blocker?: NodeMaterial;
  lastDraw: number;
}

function release(entry: Entry): void {
  entry.skin?.dispose();
  entry.blocker?.dispose();
}

function entryMaterial(source: Material, skin: boolean): NodeMaterial {
  const original = source as SourceMaterial;
  const material = new NodeMaterial();
  material.name = skin ? 'RimSkinEntry' : 'RimBlocker';
  material.blending = NoBlending;
  material.colorWrite = false;
  material.fog = false;
  material.side = skin ? FrontSide : source.side;
  material.positionNode = original.castShadowPositionNode ?? original.positionNode ?? null;
  material.colorNode = vec4(1);
  // Orthographic clip.w is one. Use a fragment depth output so the winning
  // surface carries the tag in the same depth32float texel, with no color MRT.
  material.depthNode = clipSpace.z.mul(DEPTH_SCALE).floor().add(skin ? 0 : 0.5).div(DEPTH_SCALE);
  if (!skin) {
    material.maskNode = original.maskShadowNode ?? original.maskNode ?? null;
    if (!original.maskShadowNode && (source.alphaTest > 0 || source.alphaHash || source.transparent)) {
      // Respect a node material's own alpha exactly once, including card atlases.
      material.colorNode = original.colorNode ?? (original.map ? texture(original.map) : vec4(1));
      material.opacityNode = original.opacityNode ?? (original.alphaMap
        ? texture(original.alphaMap).g.mul(materialOpacity) : null);
      material.alphaHash = source.alphaHash;
    }
  }
  return material;
}

/** A single depth-only target. Three allocates GPU storage on the first enabled render. */
export function createRimDepthTransmissionPass(options: RimDepthTransmissionOptions = {}): RimDepthTransmissionPass {
  const enabled = (options.tier ?? 'ultra') === 'ultra' && !options.isMobile && options.enabled !== false;
  const rimDepthMap = new DepthTexture(SIZE, SIZE, FloatType);
  rimDepthMap.name = 'RimEntryDepth';
  rimDepthMap.userData.rimDepthBlockerScale = DEPTH_SCALE;
  const renderTarget = new RenderTarget(SIZE, SIZE, { count: 0, depthTexture: rimDepthMap });
  const camera = new OrthographicCamera();
  camera.coordinateSystem = WebGPUCoordinateSystem;
  camera.layers.mask = options.layerMask ?? 1;
  const uniforms: RimDepthShaderUniforms = {
    rimDepthMap, rimLightViewProj: new Matrix4(), rimLightPos: new Vector3(),
    rimLightColor: new Vector3(1, 1, 1), rimDepthNearFar: new Vector2(), isOrthographic: true,
  };
  const origin = new Vector3(), defaultLight = new Vector3(0.6, 0.35, -1);
  const lastCenter = new Vector3();
  let lastRadius = NaN;
  function updateView(frame: RimView): boolean {
    const center = frame.center ?? options.center ?? origin;
    const radius = frame.radius ?? options.radius ?? 0.18;
    const pos = frame.rimLightPos ?? options.rimLightPos ?? defaultLight;
    const color = frame.rimLightColor ?? options.rimLightColor;
    if (color instanceof Color) uniforms.rimLightColor.set(color.r, color.g, color.b);
    else if (color) uniforms.rimLightColor.copy(color);
    if (lastRadius === radius && center.equals(lastCenter) && pos.equals(uniforms.rimLightPos)) return false;
    const distance = center.distanceTo(pos);
    if (!(radius > 0 && distance > 0 && Number.isFinite(radius + distance))) {
      throw new RangeError('Expected a finite positive radius and a distinct rim light position');
    }
    lastCenter.copy(center);
    lastRadius = radius;
    uniforms.rimLightPos.copy(pos);
    camera.position.copy(pos);
    camera.up.set(0, 1, 0);
    if (Math.abs(pos.y - center.y) > distance * 0.999) camera.up.set(0, 0, 1);
    camera.lookAt(center);
    camera.left = camera.bottom = -radius;
    camera.right = camera.top = radius;
    camera.near = Math.max(0, distance - radius);
    camera.far = distance + radius;
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    uniforms.rimDepthNearFar.set(camera.near, camera.far);
    // The renderer can flip camera.projectionMatrix for reversed depth on first draw.
    uniforms.rimLightViewProj.makeOrthographic(-radius, radius, radius, -radius,
      camera.near, camera.far, WebGPUCoordinateSystem).multiply(camera.matrixWorldInverse);
    return true;
  }
  updateView(options);

  const materials = new Map<Material, Entry>();
  let drawNumber = 0;
  const isSkin = (mesh: Mesh, source: Material) =>
    options.isSkin?.(mesh, source) ?? (source as SourceMaterial).isRealisticSkinMaterial === true;

  function depthFor(mesh: Mesh, material: Material): NodeMaterial {
    const source = material as SourceMaterial;
    const posNode = source.castShadowPositionNode ?? source.positionNode ?? null;
    let entry = materials.get(source);
    if (!entry) {
      entry = {
        skinPositionNode: posNode,
        blockerVersion: source.version,
        map: source.map,
        alphaMap: source.alphaMap,
        lastDraw: drawNumber,
      };
      materials.set(source, entry);
    }
    entry.lastDraw = drawNumber;
    if (isSkin(mesh, source)) {
      // Skin depth entry depends only on positionNode; binding/clearing rimDepthMap
      // bumps source.version for the beauty pass without changing the skin depth shader.
      if (entry.skin && entry.skinPositionNode !== posNode) {
        entry.skin.dispose();
        entry.skin = undefined;
      }
      entry.skinPositionNode = posNode;
      return entry.skin ??= entryMaterial(source, true);
    }
    if (entry.blocker && (entry.blockerVersion !== source.version || entry.map !== source.map || entry.alphaMap !== source.alphaMap)) {
      entry.blocker.dispose();
      entry.blocker = undefined;
    }
    entry.blockerVersion = source.version;
    entry.map = source.map;
    entry.alphaMap = source.alphaMap;
    const depth = entry.blocker ??= entryMaterial(source, false);
    // Both are live material uniforms. Changing opacity or a nonzero alpha
    // cutoff does not increment Three's material version.
    if (!source.maskShadowNode) {
      depth.opacity = source.opacity;
      depth.alphaTest = source.alphaTest || (source.transparent && !source.alphaHash ? DEFAULT_HAIR_ALPHA_CUTOFF : 0);
    }
    return depth;
  }

  const selected = new Set<Mesh>();
  const skeletons = new Set<Skeleton>();
  const state = {} as RendererUtils.RendererAndSceneState;
  let pose = new Float64Array(256);
  let previous = new Float64Array(256);
  let poseLength = 0;
  let previousLength = -1;
  let lastHash: RimDepthTransmissionFrame['morphHash'];
  let activeMorphHash: RimDepthTransmissionFrame['morphHash'];
  let disposed = false, dirty = true;

  function ensurePoseCapacity(additional: number): void {
    const needed = poseLength + additional;
    if (needed <= pose.length) return;
    let nextCapacity = pose.length;
    while (nextCapacity < needed) nextCapacity *= 2;
    const grown = new Float64Array(nextCapacity);
    grown.set(pose.subarray(0, poseLength));
    pose = grown;
  }

  function pushMat4(elements: ArrayLike<number>): void {
    ensurePoseCapacity(16);
    const base = poseLength;
    for (let i = 0; i < 16; i++) pose[base + i] = elements[i]!;
    poseLength = base + 16;
  }

  function recordMaterial(mesh: Mesh, material: Material): void {
    const source = material as SourceMaterial;
    const skin = isSkin(mesh, source);
    ensurePoseCapacity(skin ? 3 : 10);
    let p = poseLength;
    pose[p++] = source.id;
    pose[p++] = source.visible ? 1 : 0;
    pose[p++] = skin ? 1 : 0;
    // Binding the output depth map changes the beauty skin's version only.
    if (!skin) {
      pose[p++] = source.version;
      pose[p++] = source.alphaTest;
      pose[p++] = source.opacity;
      pose[p++] = source.map?.id ?? -1;
      pose[p++] = source.map?.version ?? 0;
      pose[p++] = source.alphaMap?.id ?? -1;
      pose[p++] = source.alphaMap?.version ?? 0;
    }
    poseLength = p;
  }

  const visitMesh = (object: unknown): void => {
    const mesh = object as Mesh;
    if (!mesh.isMesh || !camera.layers.test(mesh.layers) || (options.filter && !options.filter(mesh))) return;
    selected.add(mesh);
    ensurePoseCapacity(18);
    let p = poseLength;
    pose[p++] = mesh.id;
    pose[p++] = mesh.geometry.id;
    const elements = mesh.matrixWorld.elements;
    for (let i = 0; i < 16; i++) pose[p++] = elements[i]!;
    poseLength = p;
    if (Array.isArray(mesh.material)) {
      for (let i = 0; i < mesh.material.length; i++) recordMaterial(mesh, mesh.material[i]!);
    } else recordMaterial(mesh, mesh.material);
    if ((mesh as SkinnedMesh).isSkinnedMesh) skeletons.add((mesh as SkinnedMesh).skeleton);
    if (activeMorphHash === undefined && mesh.morphTargetInfluences) {
      const influences = mesh.morphTargetInfluences;
      const count = influences.length;
      ensurePoseCapacity(count + 1);
      let mp = poseLength;
      pose[mp++] = count;
      for (let i = 0; i < count; i++) pose[mp++] = influences[i]!;
      poseLength = mp;
    }
  };

  return {
    camera, renderTarget, enabled,
    get disposed() { return disposed; },
    getShaderUniforms: () => uniforms,
    render(renderer, scene, frame = {}) {
      if (disposed || !enabled) return false;
      dirty = updateView(frame) || dirty || !!frame.force || lastHash !== frame.morphHash;
      selected.clear();
      skeletons.clear();
      poseLength = 0;
      activeMorphHash = frame.morphHash;
      if (frame.headMatrix) pushMat4(frame.headMatrix.elements);
      if (scene.matrixWorldAutoUpdate) scene.updateMatrixWorld();
      scene.traverseVisible(visitMesh);
      // A bone-only head turn or swinging hair can leave mesh.matrixWorld unchanged.
      for (const skeleton of skeletons) {
        const bones = skeleton.bones;
        for (let i = 0; i < bones.length; i++) pushMat4(bones[i]!.matrixWorld.elements);
      }
      if (!dirty && poseLength === previousLength) {
        let identical = true;
        for (let i = 0; i < poseLength; i++) {
          if (pose[i] !== previous[i]) {
            identical = false;
            break;
          }
        }
        if (identical) return false;
      }
      dirty = true;
      drawNumber++;
      const clear = renderer.getClearDepth();
      const autoUpdate = scene.matrixWorldAutoUpdate;
      RendererUtils.resetRendererState(renderer, state);
      RendererUtils.resetSceneState(scene, state);
      try {
        scene.matrixWorldAutoUpdate = false; // already updated for the pose snapshot
        renderer.setClearDepth(1);
        renderer.setRenderTarget(renderTarget);
        renderer.setRenderObjectFunction((object, scene, view, geometry, source, group, lights, clipping, id) => {
          const mesh = object as Mesh;
          if (!selected.has(mesh)) return;
          renderer.renderObject(mesh, scene, view, geometry, depthFor(mesh, source), group, lights, clipping, id);
        });
        renderer.render(scene, camera);
      } finally {
        scene.matrixWorldAutoUpdate = autoUpdate;
        renderer.setClearDepth(renderer.reversedDepthBuffer ? 1 - clear : clear);
        RendererUtils.restoreSceneState(scene, state);
        RendererUtils.restoreRendererState(renderer, state);
      }
      for (const [source, entry] of materials) {
        if (entry.lastDraw === drawNumber) continue;
        release(entry);
        materials.delete(source);
      }
      const swapped = previous;
      previous = pose;
      pose = swapped;
      previousLength = poseLength;
      lastHash = frame.morphHash;
      dirty = false;
      return true;
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      selected.clear();
      skeletons.clear();
      poseLength = 0;
      previousLength = -1;
      for (const entry of materials.values()) release(entry);
      materials.clear();
      renderTarget.dispose();
      rimDepthMap.dispose();
    },
  };
}
