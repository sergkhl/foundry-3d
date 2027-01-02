import { BufferAttribute, DynamicDrawUsage, NodeMaterial, } from 'three/webgpu';
import { If, OnAfterObjectUpdate, OnBeforeObjectUpdate, OnObjectUpdate, attribute, positionLocal, positionPrevious, skinning, uniform, } from 'three/tsl';
import { SparsePositions } from './sparsePositions.js';
const hooks = new WeakMap();
// Blend only affected vertices instead of walking every morph twice at
// every vertex in the velocity pass. Keep the original rows for raycasts
// and strand attachments.
class FacePositions {
    mesh;
    source;
    current;
    previous;
    weights;
    frame = -1;
    constructor(mesh, source) {
        this.mesh = mesh;
        this.source = source;
        const { geometry } = mesh;
        const stream = () => new BufferAttribute(new Float32Array(source.rest.length), 3).setUsage(DynamicDrawUsage);
        this.current = stream();
        this.previous = stream();
        this.weights = new Float32Array(geometry.morphAttributes.position.length).fill(NaN);
        geometry.setAttribute('portraitCurrent', this.current);
        geometry.setAttribute('portraitPrevious', this.previous);
    }
    update(frame, prior) {
        const { weights, current, previous, source } = this;
        const live = this.mesh.morphTargetInfluences;
        if (prior && this.frame !== frame) {
            this.frame = frame;
            // A Standard draw or a quality switch may separate two velocity draws.
            // Only copy the last blend if it describes the actual rendered history.
            let match = true;
            for (let i = 0; i < weights.length; ++i) {
                if (weights[i] !== prior[i]) {
                    match = false;
                    break;
                }
            }
            if (match)
                previous.array.set(current.array);
            else
                source.blend(prior, previous.array);
            previous.needsUpdate = true;
        }
        let changed = false;
        for (let i = 0; i < weights.length; ++i) {
            const w = Math.fround(live[i] ?? 0);
            if (weights[i] === w)
                continue;
            weights[i] = w;
            changed = true;
        }
        if (changed) {
            source.blend(weights, current.array);
            current.needsUpdate = true;
        }
    }
    dispose() {
        const { geometry } = this.mesh;
        this.current.dispose();
        this.previous.dispose();
        if (geometry.getAttribute('portraitCurrent') === this.current)
            geometry.deleteAttribute('portraitCurrent');
        if (geometry.getAttribute('portraitPrevious') === this.previous)
            geometry.deleteAttribute('portraitPrevious');
    }
}
const boneOffsets = new WeakMap();
function version(attribute) {
    return 'data' in attribute ? attribute.data.version : attribute.version;
}
// Hair and eye bones can move while the face stays still. Compare only
// matrices actually used by this primitive, at GPU (Float32) precision.
function bonesHeld({ geometry, skeleton }) {
    const current = skeleton.boneMatrices, previous = skeleton.previousBoneMatrices;
    if (!current || !previous || current === previous || current.length !== previous.length)
        return false;
    const index = geometry.getAttribute('skinIndex'), weights = geometry.getAttribute('skinWeight');
    if (!index || !weights)
        return false;
    // Rebinding a groom can add spring weights without replacing the geometry.
    // A stale joint set would treat a moving lock as a held head.
    let cached = boneOffsets.get(geometry);
    if (!cached || cached.index !== index || cached.weights !== weights ||
        cached.indexVersion !== version(index) || cached.weightVersion !== version(weights)) {
        const used = new Set();
        for (let i = 0; i < index.count; i++) {
            for (let c = 0; c < index.itemSize; c++) {
                if (weights.getComponent(i, c) !== 0)
                    used.add(index.getComponent(i, c) * 16);
            }
        }
        cached = { index, weights, indexVersion: version(index), weightVersion: version(weights), offsets: Uint32Array.from(used) };
        boneOffsets.set(geometry, cached);
    }
    const { offsets } = cached;
    for (let i = 0; i < offsets.length; i++) {
        const start = offsets[i];
        for (let j = start; j < start + 16; j++)
            if (current[j] !== previous[j])
                return false;
    }
    return true;
}
function hookPosition(material) {
    const trackers = new Map();
    const original = material.setupPosition;
    const own = Object.hasOwn(material, 'setupPosition');
    // r188's NodeLibrary copies enumerable properties of standard GLTF
    // materials to their NodeMaterial equivalents before calling setupPosition.
    const setup = original ?? NodeMaterial.prototype.setupPosition;
    function setupPosition(builder) {
        const tracker = trackers.get(builder.object);
        if (!tracker)
            return setup.call(this, builder);
        const velocity = !!builder.renderer.getMRT()?.has('velocity');
        const morph = tracker.previousInfluences.length > 0;
        if (velocity && morph)
            tracker.setupMorphHooks();
        const result = (!this.positionNode && !('displacementMap' in this && this.displacementMap)
            && tracker.setupFacePositions(velocity)) || setup.call(this, builder);
        if (!velocity)
            return result;
        const held = uniform(false).setName('portraitPoseHeld');
        // Run after Morph.js and Skinning.js advance their previous-frame buffers.
        // Metal can round the two blends differently even with identical inputs.
        // Reuse positionLocal exactly when held, leaving camera/model motion untouched.
        OnObjectUpdate(({ object }) => {
            held.value = (!morph || tracker.weightsHeld()) && bonesHeld(object);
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
            if (material.setupPosition !== setupPosition)
                return;
            if (own)
                material.setupPosition = original;
            else
                delete material.setupPosition;
            material.needsUpdate = true;
        },
    };
    hooks.set(material, hook);
    return hook;
}
/**
 * Pairs with Three.js r188 native morph + skinning velocity to guarantee exact
 * zero local motion on held poses (preventing Metal FP rounding jitter across
 * morph + skin blends while preserving unused-joint filtering and VelocityNode's
 * model/view history for TRAA).
 */
export class MorphVelocityTracker {
    /** Snapshot of the last rendered weights. Never aliases the driver's array. */
    mesh;
    previousInfluences;
    row;
    hook;
    positions;
    hasHistory = false;
    preparedFrame = -1;
    capturedFrame = -1;
    disposed = false;
    constructor(mesh, material) {
        this.mesh = mesh;
        const count = mesh.geometry.morphAttributes.position?.length ?? 0;
        this.previousInfluences = new Float32Array(count);
        this.row = new Float32Array(count);
        if (count)
            this.prepareFrame();
        if (material)
            this.setMaterial(material);
    }
    /** Carry the same history through a material change such as an alpha-mode switch. */
    setMaterial(material) {
        if (this.disposed)
            return;
        this.detach();
        this.hook = hooks.get(material) ?? hookPosition(material);
        this.hook.trackers.set(this.mesh, this);
    }
    /** @internal Studio depth overrides can use the same current positions. */
    static setupDepthPosition(builder) {
        const mesh = builder.object;
        if (!mesh.isSkinnedMesh || Array.isArray(mesh.material))
            return;
        return hooks.get(mesh.material)?.trackers.get(mesh)?.setupFacePositions(false);
    }
    /** @internal Only for bound, unshared, relative POSITION-only primitives. */
    useFacePositions(source) {
        const { geometry } = this.mesh;
        if (this.disposed || this.positions || !geometry.morphTargetsRelative ||
            geometry.morphAttributes.normal?.length || 'tangent' in geometry.morphAttributes ||
            !this.previousInfluences.length || geometry.morphAttributes.color ||
            geometry.hasAttribute('portraitCurrent') || geometry.hasAttribute('portraitPrevious'))
            return;
        this.positions = new FacePositions(this.mesh, source ?? new SparsePositions(geometry));
    }
    /** @internal Preserve Three's current and previous bone matrices and bind transforms. */
    setupFacePositions(velocity) {
        const positions = this.positions;
        if (!positions)
            return;
        OnBeforeObjectUpdate(({ frameId }) => {
            if (velocity && this.preparedFrame !== frameId)
                this.prepareFrame(frameId);
            positions.update(frameId, velocity ? this.row : undefined);
        });
        positionLocal.assign(attribute('portraitCurrent', 'vec3'));
        if (velocity)
            positionPrevious.assign(attribute('portraitPrevious', 'vec3'));
        skinning(this.mesh);
        return positionLocal;
    }
    detach() {
        if (this.hook?.trackers.get(this.mesh) === this) {
            this.hook.trackers.delete(this.mesh);
            if (!this.hook.trackers.size)
                this.hook.restore();
        }
        this.hook = undefined;
    }
    capture() {
        const current = this.mesh.morphTargetInfluences;
        if (!current)
            return;
        for (let i = 0; i < this.previousInfluences.length; i++) {
            this.previousInfluences[i] = current[i] ?? 0;
        }
    }
    /** Commit after rendering. The velocity pass calls this once per frame. */
    updatePreviousMorphState() {
        if (this.disposed)
            return;
        this.capture();
        this.hasHistory = true;
    }
    /**
     * Publish only the completed pose to the next draw. Never replace history
     * with a new expression before it was rendered. The first draw seeds both
     * sides identically, even if the driver changed weights since binding.
     */
    prepareFrame(frameId) {
        if (this.disposed || (frameId !== undefined && frameId === this.preparedFrame))
            return;
        this.preparedFrame = frameId ?? -1;
        if (!this.hasHistory)
            this.capture();
        const { row, previousInfluences } = this;
        for (let i = 0; i < previousInfluences.length; i++) {
            row[i] = previousInfluences[i];
        }
    }
    /** @internal Compare against the row used by this draw, including repeated draws in one frame. */
    weightsHeld() {
        const live = this.mesh.morphTargetInfluences;
        if (!live)
            return true;
        for (let i = 0; i < this.row.length; i++) {
            if (Math.fround(live[i] ?? 0) !== this.row[i])
                return false;
        }
        return true;
    }
    /** @internal Register per-frame morph history hooks inside the velocity graph. */
    setupMorphHooks() {
        OnObjectUpdate(({ frameId }) => {
            if (this.preparedFrame !== frameId)
                this.prepareFrame(frameId);
        });
        OnAfterObjectUpdate(({ frameId }) => {
            if (this.capturedFrame === frameId)
                return;
            this.capturedFrame = frameId;
            this.updatePreviousMorphState();
        });
    }
    dispose() {
        if (this.disposed)
            return;
        this.disposed = true;
        this.positions?.dispose();
        this.detach();
    }
}
/** Install before first render. One material can serve several independent meshes. */
export function applyMorphAwareVelocityFix(mesh, material) {
    return hooks.get(material)?.trackers.get(mesh) ?? new MorphVelocityTracker(mesh, material);
}
