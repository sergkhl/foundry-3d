import {
  DataTexture, FloatType, NodeMaterial, RedFormat,
  type BufferGeometry, type InstancedMesh, type Material, type Node, type NodeBuilder, type Object3D,
  type SkinnedMesh, type UniformNode,
} from 'three/webgpu';
import {
  If, OnAfterObjectUpdate, OnObjectUpdate, morphReference, normalGeometry, normalLocal,
  positionGeometry, positionLocal, positionPrevious, uniform,
} from 'three/tsl';

type PositionMaterial = Material & { setupPosition?: NodeMaterial['setupPosition'] };
interface MaterialHook {
  trackers: Map<Object3D, MorphVelocityTracker>;
  restore(): void;
}
const hooks = new WeakMap<Material, MaterialHook>();
type SkinAttribute = ReturnType<BufferGeometry['getAttribute']>;
const boneOffsets = new WeakMap<BufferGeometry, {
  index: SkinAttribute; weights: SkinAttribute;
  indexVersion: number; weightVersion: number;
  offsets: Uint32Array;
}>();

function version(attribute: SkinAttribute): number {
  return 'data' in attribute ? attribute.data.version : attribute.version;
}

// Hair and eye bones can move while the face stays still. Compare only
// matrices actually used by this primitive, at GPU (Float32) precision.
function bonesHeld({ geometry, skeleton }: SkinnedMesh): boolean {
  const current = skeleton.boneMatrices, previous = skeleton.previousBoneMatrices;
  if (!current || !previous || current === previous || current.length !== previous.length) return false;
  const index = geometry.getAttribute('skinIndex'), weights = geometry.getAttribute('skinWeight');
  if (!index || !weights) return false;
  // Rebinding a groom can add spring weights without replacing the geometry.
  // A stale joint set would treat a moving lock as a held head.
  let cached = boneOffsets.get(geometry);
  if (!cached || cached.index !== index || cached.weights !== weights ||
      cached.indexVersion !== version(index) || cached.weightVersion !== version(weights)) {
    const used = new Set<number>();
    for (let i = 0; i < index.count; i++) {
      for (let c = 0; c < index.itemSize; c++) {
        if (weights.getComponent(i, c) !== 0) used.add(index.getComponent(i, c) * 16);
      }
    }
    cached = { index, weights, indexVersion: version(index), weightVersion: version(weights), offsets: Uint32Array.from(used) };
    boneOffsets.set(geometry, cached);
  }
  const { offsets } = cached;
  for (let i = 0; i < offsets.length; i++) {
    const start = offsets[i]!;
    for (let j = start; j < start + 16; j++) if (current[j] !== previous[j]) return false;
  }
  return true;
}

function hookPosition(material: PositionMaterial): MaterialHook {
  const trackers = new Map<Object3D, MorphVelocityTracker>();
  const original = material.setupPosition;
  const own = Object.hasOwn(material, 'setupPosition');
  // r187's NodeLibrary copies enumerable properties of standard GLTF
  // materials to their NodeMaterial equivalents before calling setupPosition.
  const setup = original ?? NodeMaterial.prototype.setupPosition;
  function setupPosition(this: NodeMaterial, builder: NodeBuilder) {
    const tracker = trackers.get(builder.object);
    if (!tracker || !builder.renderer.getMRT()?.has('velocity')) return setup.call(this, builder);

    const held = uniform(false).setName('portraitPoseHeld');
    const morph = tracker.previousInfluences.length > 0;
    if (morph) tracker.setupPreviousPosition(held);
    const result = setup.call(this, builder);
    // Run after Skinning.js advances the bone buffers. Metal can round the
    // two blends differently even with identical inputs. Reuse the same
    // vertex exactly in this case, leaving camera/model motion untouched.
    OnObjectUpdate(({ object }) => {
      held.value = (!morph || tracker.weightsHeld()) && bonesHeld(object as SkinnedMesh);
    });
    If(held, () => { positionPrevious.assign(positionLocal); });
    return result;
  }
  material.setupPosition = setupPosition;
  material.needsUpdate = true;
  const hook = {
    trackers,
    restore() {
      hooks.delete(material);
      if (material.setupPosition !== setupPosition) return;
      if (own) material.setupPosition = original;
      else delete material.setupPosition;
      material.needsUpdate = true;
    },
  };
  hooks.set(material, hook);
  return hook;
}

/**
 * r187 Morph.js changes positionLocal only. Skinning.js then applies the
 * previous bones to positionPrevious, which still contains the rest vertex.
 * Seed that input with the previous morph before native skinning, leaving
 * VelocityNode's model/view history and TRAA's unjittered projection intact.
 */
export class MorphVelocityTracker {
  /** Snapshot of the last rendered weights. Never aliases the driver's array. */
  readonly mesh: SkinnedMesh;
  readonly previousInfluences: Float32Array;
  private readonly row: Float32Array;
  private hook?: MaterialHook;
  private texture?: DataTexture;
  private previousBase = 1;
  private baseCorrection?: UniformNode<'float', number>;
  private hasHistory = false;
  private preparedFrame = -1;
  private capturedFrame = -1;
  private disposed = false;

  constructor(mesh: SkinnedMesh, material?: Material) {
    this.mesh = mesh;
    const count = mesh.geometry.morphAttributes.position?.length ?? 0;
    this.previousInfluences = new Float32Array(count);
    this.row = new Float32Array(count + 1);
    if (count) this.prepareFrame();
    if (material) this.setMaterial(material);
  }

  /** Carry the same history through a material change such as an alpha-mode switch. */
  setMaterial(material: Material): void {
    if (this.disposed) return;
    this.detach();
    this.hook = hooks.get(material) ?? hookPosition(material);
    this.hook.trackers.set(this.mesh, this);
  }

  private detach(): void {
    if (this.hook?.trackers.get(this.mesh) === this) {
      this.hook.trackers.delete(this.mesh);
      if (!this.hook.trackers.size) this.hook.restore();
    }
    this.hook = undefined;
  }

  private capture(): void {
    const current = this.mesh.morphTargetInfluences;
    if (!current) return;
    let sum = 0;
    for (let i = 0; i < this.previousInfluences.length; i++) {
      const w = current[i] ?? 0;
      this.previousInfluences[i] = w;
      sum += w;
    }
    this.previousBase = this.mesh.geometry.morphTargetsRelative ? 1 : Math.fround(1 - sum);
  }

  /** Commit after rendering. The velocity pass calls this once per frame. */
  updatePreviousMorphState(): void {
    if (this.disposed) return;
    this.capture();
    this.hasHistory = true;
  }

  /**
   * Publish only the completed pose to the next draw. Never replace history
   * with a new expression before it was rendered. The first draw seeds both
   * sides identically, even if the driver changed weights since binding.
   */
  prepareFrame(frameId?: number): void {
    if (this.disposed || (frameId !== undefined && frameId === this.preparedFrame)) return;
    this.preparedFrame = frameId ?? -1;
    if (!this.hasHistory) this.capture();
    const { row, previousInfluences } = this;
    let changed = row[0] !== this.previousBase;
    row[0] = this.previousBase;
    for (let i = 0; i < previousInfluences.length; i++) {
      if (row[i + 1] !== previousInfluences[i]) {
        row[i + 1] = previousInfluences[i]!;
        changed = true;
      }
    }
    if (changed && this.texture) this.texture.needsUpdate = true;
    if (this.baseCorrection) {
      let sum = 0;
      const current = this.mesh.morphTargetInfluences!;
      for (let i = 0; i < current.length; i++) sum += current[i]!;
      this.baseCorrection.value = this.previousBase - Math.fround(1 - sum);
    }
  }

  /** @internal Compare against the row used by this draw, including repeated draws in one frame. */
  weightsHeld(): boolean {
    const live = this.mesh.morphTargetInfluences!;
    for (let i = 0; i < live.length; i++) if (Math.fround(live[i]!) !== this.row[i + 1]) return false;
    return !this.baseCorrection?.value;
  }

  /** @internal Called inside the material's vertex stack only for a velocity MRT. */
  setupPreviousPosition(held: Node<'bool'>): void {
    const { geometry } = this.mesh;
    if (!this.texture) {
      this.texture = new DataTexture(this.row, this.row.length, 1, RedFormat, FloatType);
      this.texture.name = 'Previous morph influences';
      this.texture.needsUpdate = true;
    }
    // Use morphReference's instanced-weight path (selected by count > 1)
    // as a second influence source. The actual draw is a single SkinnedMesh,
    // so instanceIndex is zero. Only one row is needed (212 B for ARKit-52).
    // The geometry key is identical: Three reuses its dense DataArrayTexture.
    const source = { geometry, count: 2, morphTexture: this.texture };
    // Keep initialization outside the branch so TSL does not reinitialize
    // positionPrevious from the geometry before the native skinning step.
    positionLocal.assign(positionGeometry);
    If(held.not(), () => { morphReference(source as InstancedMesh); });
    if (geometry.morphTargetsRelative) {
      positionPrevious.assign(positionLocal);
    } else {
      // Morph.js uses the live base coefficient for both calls. Correct
      // absolute morphs by the difference, exactly zero for a held pose.
      this.baseCorrection ??= uniform(0);
      positionPrevious.assign(positionLocal.add(positionGeometry.mul(this.baseCorrection)));
    }
    positionLocal.assign(positionGeometry);
    if (geometry.morphAttributes.normal && geometry.hasAttribute('normal')) normalLocal.assign(normalGeometry);

    OnObjectUpdate(({ frameId }) => {
      if (this.preparedFrame !== frameId) this.prepareFrame(frameId);
    });
    OnAfterObjectUpdate(({ frameId }) => {
      if (this.capturedFrame === frameId) return;
      this.capturedFrame = frameId;
      this.updatePreviousMorphState();
    });
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.detach();
    this.texture?.dispose();
    this.texture = undefined;
  }
}

/** Install before first render. One material can serve several independent meshes. */
export function applyMorphAwareVelocityFix(mesh: SkinnedMesh, material: Material): MorphVelocityTracker {
  return hooks.get(material)?.trackers.get(mesh) ?? new MorphVelocityTracker(mesh, material);
}
