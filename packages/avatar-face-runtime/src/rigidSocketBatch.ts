import {
  BatchedMesh, BufferAttribute, BufferGeometry, Float32BufferAttribute, Matrix4, MeshStandardNodeMaterial,
  Uint32BufferAttribute, type Material, type Object3D,
} from 'three/webgpu';

export interface RigidSocketBatchOptions {
  /** Shared material used for the single BatchedMesh draw call. */
  material?: Material;
  /** Maximum simultaneous rigid-socket instances (default: 32). */
  maxInstances?: number;
  /** Maximum combined vertex capacity across unique geometries in the batch (default: 32768). */
  maxVertices?: number;
  /** Maximum combined index capacity across unique geometries in the batch (default: 98304). */
  maxIndices?: number;
  /** Preserve and normalize 4-component vertex tangents across batched geometries (default: true). */
  includeTangents?: boolean;
  /** Optional name assigned to the BatchedMesh (default: 'RigidSocketBatch'). */
  name?: string;
  /** Per-object frustum culling on BatchedMesh (default: false for dynamic socket transforms). */
  perObjectFrustumCulled?: boolean;
}

interface AttachmentEntry {
  readonly id: number;
  readonly instanceId: number;
  readonly geometryId: number;
  readonly sourceGeometry: BufferGeometry;
  readonly socketNode: Object3D;
  localOffset?: Matrix4;
  visible: boolean;
}

interface CachedGeometryEntry {
  readonly geometryId: number;
  refCount: number;
}

function copyAttributeFloat32(source: BufferGeometry, name: string, itemSize: number): Float32Array {
  const attr = source.getAttribute(name);
  const count = source.getAttribute('position').count;
  const out = new Float32Array(count * itemSize);
  if (!attr) return out;
  for (let i = 0; i < count; i++) {
    const base = i * itemSize;
    for (let c = 0; c < itemSize; c++) {
      out[base + c] = attr.getComponent(i, c);
    }
  }
  return out;
}

/**
 * Normalize an incoming rigid-prop geometry into a canonical indexed layout
 * (position, normal, uv, and optional r188-preserved tangent) so arbitrary socket
 * accessories share one BatchedMesh attribute schema without mutating the source.
 */
function normalizeSocketGeometry(source: BufferGeometry, includeTangents: boolean): BufferGeometry {
  const posAttr = source.getAttribute('position');
  if (!posAttr || posAttr.count === 0 || posAttr.itemSize !== 3) {
    throw new RangeError('RigidSocketBatch geometry requires a non-empty vec3 position attribute');
  }
  const vertexCount = posAttr.count;
  const geo = new BufferGeometry();
  geo.setAttribute('position', new Float32BufferAttribute(copyAttributeFloat32(source, 'position', 3), 3));

  if (source.index) {
    const idxArray = new Uint32Array(source.index.count);
    for (let i = 0; i < source.index.count; i++) idxArray[i] = source.index.getX(i);
    geo.setIndex(new Uint32BufferAttribute(idxArray, 1));
  } else {
    const idxArray = new Uint32Array(vertexCount);
    for (let i = 0; i < vertexCount; i++) idxArray[i] = i;
    geo.setIndex(new Uint32BufferAttribute(idxArray, 1));
  }

  if (source.hasAttribute('normal')) {
    geo.setAttribute('normal', new Float32BufferAttribute(copyAttributeFloat32(source, 'normal', 3), 3));
  } else {
    geo.computeVertexNormals();
  }

  geo.setAttribute('uv', new Float32BufferAttribute(copyAttributeFloat32(source, 'uv', 2), 2));

  if (includeTangents) {
    const srcTangent = source.getAttribute('tangent');
    if (srcTangent && srcTangent.itemSize === 4 && srcTangent.count === vertexCount) {
      geo.setAttribute('tangent', new Float32BufferAttribute(copyAttributeFloat32(source, 'tangent', 4), 4));
    } else if (source.hasAttribute('uv') && (geo.index!.count % 3 === 0)) {
      geo.computeTangents();
      const computed = geo.getAttribute('tangent');
      if (!computed) {
        const fallback = new Float32Array(vertexCount * 4);
        for (let i = 0; i < vertexCount; i++) {
          fallback[i * 4] = 1;
          fallback[i * 4 + 3] = 1;
        }
        geo.setAttribute('tangent', new Float32BufferAttribute(fallback, 4));
      }
    } else {
      const fallback = new Float32Array(vertexCount * 4);
      for (let i = 0; i < vertexCount; i++) {
        fallback[i * 4] = 1;
        fallback[i * 4 + 3] = 1;
      }
      geo.setAttribute('tangent', new Float32BufferAttribute(fallback, 4));
    }
  }

  return geo;
}

/**
 * Single-draw-call rigid-socket accessory and crowd prop batcher backed by Three.js r188
 * BatchedMesh (preserving vertex tangents via PR #35653).
 */
export class RigidSocketBatch {
  readonly mesh: BatchedMesh;
  readonly includeTangents: boolean;
  private readonly ownsMaterial: boolean;
  private readonly entries = new Map<number, AttachmentEntry>();
  private readonly geometries = new Map<BufferGeometry, CachedGeometryEntry>();
  private readonly invBatchWorld = new Matrix4();
  private readonly tempMatrix = new Matrix4();
  private nextId = 1;
  private _visibleCount = 0;
  private disposed = false;

  constructor(options: RigidSocketBatchOptions = {}) {
    const maxInstances = options.maxInstances ?? 32;
    const maxVertices = options.maxVertices ?? 32768;
    const maxIndices = options.maxIndices ?? 98304;
    if (!Number.isInteger(maxInstances) || maxInstances <= 0) {
      throw new RangeError('RigidSocketBatch maxInstances must be a positive integer');
    }
    if (!Number.isInteger(maxVertices) || maxVertices <= 0 || !Number.isInteger(maxIndices) || maxIndices <= 0) {
      throw new RangeError('RigidSocketBatch vertex/index capacities must be positive integers');
    }
    this.includeTangents = options.includeTangents ?? true;
    const material = options.material ?? new MeshStandardNodeMaterial();
    this.ownsMaterial = options.material === undefined;
    this.mesh = new BatchedMesh(maxInstances, maxVertices, maxIndices, material);
    this.mesh.name = options.name ?? 'RigidSocketBatch';
    this.mesh.perObjectFrustumCulled = options.perObjectFrustumCulled ?? false;
    this.mesh.visible = false;
  }

  /** Number of GPU draw calls emitted by this batch (1 whenever at least one attachment is visible, else 0). */
  get drawCallCount(): number {
    return this._visibleCount > 0 ? 1 : 0;
  }

  get attachmentCount(): number {
    return this.entries.size;
  }

  get visibleCount(): number {
    return this._visibleCount;
  }

  get hasTangents(): boolean {
    return this.mesh.geometry.hasAttribute('tangent');
  }

  get isDisposed(): boolean {
    return this.disposed;
  }

  /**
   * Add a rigid socket attachment to the batch and return its stable attachment ID.
   * Identical BufferGeometry references are automatically deduplicated inside BatchedMesh.
   */
  addAttachment(
    socketNode: Object3D,
    geometry: BufferGeometry,
    localOffsetMatrix?: Matrix4,
  ): number {
    if (this.disposed) throw new Error('RigidSocketBatch has been disposed');
    if (!socketNode) throw new TypeError('RigidSocketBatch requires a valid socket Object3D');

    let cached = this.geometries.get(geometry);
    let newlyAddedGeometry = false;
    if (!cached) {
      const normalized = normalizeSocketGeometry(geometry, this.includeTangents);
      try {
        const geometryId = this.mesh.addGeometry(normalized);
        cached = { geometryId, refCount: 0 };
        this.geometries.set(geometry, cached);
        newlyAddedGeometry = true;
      } finally {
        normalized.dispose();
      }
    }

    let instanceId: number;
    try {
      instanceId = this.mesh.addInstance(cached.geometryId);
    } catch (err) {
      if (newlyAddedGeometry) {
        this.mesh.deleteGeometry(cached.geometryId);
        this.geometries.delete(geometry);
      }
      throw err;
    }

    cached.refCount++;
    const id = this.nextId++;
    const entry: AttachmentEntry = {
      id,
      instanceId,
      geometryId: cached.geometryId,
      sourceGeometry: geometry,
      socketNode,
      localOffset: localOffsetMatrix?.clone(),
      visible: true,
    };
    this.entries.set(id, entry);
    this._visibleCount++;
    this.mesh.visible = true;
    this.mesh.setVisibleAt(instanceId, true);
    this.syncSingleMatrix(entry, true);
    return id;
  }

  removeAttachment(id: number): boolean {
    if (this.disposed) return false;
    const entry = this.entries.get(id);
    if (!entry) return false;
    this.entries.delete(id);
    if (entry.visible) this._visibleCount--;
    this.mesh.deleteInstance(entry.instanceId);

    const cached = this.geometries.get(entry.sourceGeometry);
    if (cached) {
      cached.refCount--;
      if (cached.refCount <= 0) {
        this.mesh.deleteGeometry(cached.geometryId);
        this.geometries.delete(entry.sourceGeometry);
      }
    }
    this.mesh.visible = this._visibleCount > 0;
    return true;
  }

  setVisible(id: number, visible: boolean): void {
    if (this.disposed) throw new Error('RigidSocketBatch has been disposed');
    const entry = this.entries.get(id);
    if (!entry) throw new RangeError(`Unknown RigidSocketBatch attachment ${id}`);
    if (entry.visible === visible) return;
    entry.visible = visible;
    this._visibleCount += visible ? 1 : -1;
    this.mesh.setVisibleAt(entry.instanceId, visible);
    this.mesh.visible = this._visibleCount > 0;
  }

  getVisible(id: number): boolean {
    const entry = this.entries.get(id);
    if (!entry) throw new RangeError(`Unknown RigidSocketBatch attachment ${id}`);
    return entry.visible;
  }

  setLocalOffset(id: number, localOffsetMatrix?: Matrix4): void {
    if (this.disposed) throw new Error('RigidSocketBatch has been disposed');
    const entry = this.entries.get(id);
    if (!entry) throw new RangeError(`Unknown RigidSocketBatch attachment ${id}`);
    entry.localOffset = localOffsetMatrix?.clone();
    this.syncSingleMatrix(entry, true);
  }

  getInstanceMatrix(id: number, target = new Matrix4()): Matrix4 {
    const entry = this.entries.get(id);
    if (!entry) throw new RangeError(`Unknown RigidSocketBatch attachment ${id}`);
    return this.mesh.getMatrixAt(entry.instanceId, target);
  }

  /**
   * Sync every active attachment's instance matrix from its live Socket_* world matrix
   * multiplied by its optional local offset/clearance transform in BatchedMesh local space.
   * Zero per-frame heap allocations.
   */
  updateMatrices(updateWorldMatrices = true): void {
    if (this.disposed || this.entries.size === 0) return;
    if (updateWorldMatrices) this.mesh.updateWorldMatrix(true, false);
    this.invBatchWorld.copy(this.mesh.matrixWorld).invert();
    for (const entry of this.entries.values()) {
      if (updateWorldMatrices) entry.socketNode.updateWorldMatrix(true, false);
      this.tempMatrix.multiplyMatrices(this.invBatchWorld, entry.socketNode.matrixWorld);
      if (entry.localOffset) this.tempMatrix.multiply(entry.localOffset);
      this.mesh.setMatrixAt(entry.instanceId, this.tempMatrix);
    }
  }

  private syncSingleMatrix(entry: AttachmentEntry, updateWorldMatrices: boolean): void {
    if (updateWorldMatrices) {
      this.mesh.updateWorldMatrix(true, false);
      entry.socketNode.updateWorldMatrix(true, false);
    }
    this.invBatchWorld.copy(this.mesh.matrixWorld).invert();
    this.tempMatrix.multiplyMatrices(this.invBatchWorld, entry.socketNode.matrixWorld);
    if (entry.localOffset) this.tempMatrix.multiply(entry.localOffset);
    this.mesh.setMatrixAt(entry.instanceId, this.tempMatrix);
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.entries.clear();
    this.geometries.clear();
    this._visibleCount = 0;
    this.mesh.visible = false;
    this.mesh.removeFromParent();
    this.mesh.dispose();
    if (this.ownsMaterial) {
      const mat = this.mesh.material;
      if (Array.isArray(mat)) {
        for (const m of mat) m.dispose();
      } else {
        mat.dispose();
      }
    }
  }
}

export function createRigidSocketBatch(options?: RigidSocketBatchOptions): RigidSocketBatch {
  return new RigidSocketBatch(options);
}

/** Expose underlying BatchedMesh geometry attribute for diagnostics/tests. */
export function getRigidSocketBatchTangentAttribute(batch: RigidSocketBatch): BufferAttribute | undefined {
  const attr = batch.mesh.geometry.getAttribute('tangent');
  return attr instanceof BufferAttribute ? attr : undefined;
}
