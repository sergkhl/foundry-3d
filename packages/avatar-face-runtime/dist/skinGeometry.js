import { AttachedBindMode, BufferAttribute, BufferGeometry, DoubleSide, Matrix4, Uint16BufferAttribute, } from 'three/webgpu';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { ARKIT_COUNT, ARKIT_NAMES } from './arkitNames.js';
import { MIXAMO_TO_VRM_CORE } from './vrmCoreSolver.js';
export function validateSkeleton(skeleton) {
    if (!skeleton?.bones.length || skeleton.bones.length > 96)
        throw new RangeError('Expected 1 to 96 skin joints');
    if (skeleton.bones.some(bone => bone.name.startsWith('Socket_'))) {
        throw new Error('Rigid sockets must be outside skin.joints');
    }
}
/** Resolve small wearable palettes against the shared skeleton without changing cached geometry. */
function skinIndices(part, shared) {
    const g = part.geometry;
    const indices = g.getAttribute('skinIndex'), weights = g.getAttribute('skinWeight');
    const positions = g.getAttribute('position');
    if (!positions?.count || positions.itemSize !== 3 || indices?.itemSize !== 4 || indices.normalized ||
        weights?.itemSize !== 4 || indices.count !== positions.count || weights.count !== positions.count ||
        g.hasAttribute('joints_1') || g.hasAttribute('weights_1')) {
        throw new Error('Expected POSITION and four skin indices and weights per vertex');
    }
    const src = part.skeleton ?? shared;
    const palette = src.bones.map((bone, i) => {
        if (bone === shared.bones[i])
            return i;
        const name = MIXAMO_TO_VRM_CORE[bone.name] ?? bone.name;
        return shared.bones.findIndex(b => b === bone || (name && b.name === name));
    });
    let remap;
    for (let i = 0; i < indices.count; i++) {
        let sum = 0;
        for (let k = 0; k < 4; k++) {
            const original = indices.getComponent(i, k);
            const weight = weights.getComponent(i, k);
            if (!Number.isInteger(original) || original < 0)
                throw new RangeError('Invalid joint index');
            const target = palette[original] ?? -1;
            if (target < 0 && weight !== 0)
                throw new Error('Unmapped weighted joint ' + original + ' on ' + part.name);
            if (!(weight >= 0 && weight <= 1))
                throw new RangeError('Invalid vertex skin weight');
            sum += weight;
            if (target !== original) {
                if (!remap) {
                    remap = new Uint16BufferAttribute(indices.count * 4, 4);
                    for (let v = 0; v <= i; v++) {
                        remap.setXYZW(v, indices.getX(v), indices.getY(v), indices.getZ(v), indices.getW(v));
                    }
                }
                remap.setComponent(i, k, Math.max(0, target));
            }
            else if (remap) {
                remap.setComponent(i, k, original);
            }
        }
        if (Math.abs(sum - 1) > 0.01)
            throw new RangeError('Skin weights must sum to one');
    }
    return remap ?? indices;
}
export function bindShared(part, skeleton) {
    const remapped = skinIndices(part, skeleton);
    if (remapped !== part.geometry.getAttribute('skinIndex')) {
        part.geometry = part.geometry.clone();
        part.geometry.setAttribute('skinIndex', remapped);
    }
    part.bindMode = AttachedBindMode;
    part.bind(skeleton, part.bindMatrix);
}
export function splitHead(source, skeleton) {
    const g = source.geometry;
    const count = g.getAttribute('position')?.count;
    if (!count || count > 7000)
        throw new RangeError('Split head requires 1 to 7000 vertices');
    const morphs = g.morphAttributes.position;
    const dictionary = source.morphTargetDictionary;
    const ids = ARKIT_NAMES.map(name => dictionary?.[name]);
    if (morphs?.length !== ARKIT_COUNT || morphs.some(a => a.itemSize !== 3 || a.count !== count) ||
        Object.entries(g.morphAttributes).some(([name, data]) => name !== 'position' && data.length) ||
        new Set(ids).size !== ARKIT_COUNT || ids.some(i => i === undefined || !Number.isInteger(i) || i < 0 || i >= ARKIT_COUNT)) {
        throw new Error('Expected 52 canonical position-only ARKit morphs on Head');
    }
    if (Array.isArray(source.material) || source.material.transparent && !source.material.forceSinglePass &&
        source.material.side === DoubleSide)
        throw new Error('Head requires one single-pass material');
    // GLTFLoader already decoded sparse POSITION deltas. Share them and copy
    // only the influence vector so live and committed expression state diverge safely.
    const head = source.clone(false);
    head.name = 'Head';
    head.visible = true;
    bindShared(head, skeleton);
    return head;
}
function deletionSet(groups, triangleCount, originalIds) {
    if (originalIds && originalIds.length !== triangleCount)
        throw new RangeError('Expected one source ID per body triangle');
    const hidden = new Set();
    let topology;
    for (const group of groups) {
        const json = 'triangle_indices' in group;
        const sourceCount = json ? group.source_triangles : undefined;
        if (sourceCount !== undefined && (!Number.isSafeInteger(sourceCount) || sourceCount <= 0 ||
            (topology !== undefined && topology !== sourceCount)))
            throw new Error('Inconsistent delete group topology');
        topology ??= sourceCount;
        if (sourceCount !== undefined && sourceCount !== triangleCount && !originalIds) {
            throw new Error('Delete group topology differs. Supply sourceTriangleIds from the original bind mesh');
        }
        const limit = sourceCount ?? (originalIds ? Infinity : triangleCount);
        for (const id of json ? group.triangle_indices : group) {
            if (!Number.isSafeInteger(id) || id < 0 || id >= limit)
                throw new RangeError('Invalid delete group triangle ' + id);
            hidden.add(id);
        }
    }
    if (originalIds) {
        for (const id of originalIds) {
            if (!Number.isSafeInteger(id) || id < 0 || (topology !== undefined && id >= topology)) {
                throw new RangeError('Invalid source ID ' + id);
            }
        }
    }
    return hidden;
}
function triangleCount(g) {
    const count = (g.index?.count ?? g.getAttribute('position').count) / 3;
    if (!Number.isInteger(count) || count <= 0)
        throw new RangeError('Expected complete mesh triangles');
    return count;
}
/** Compact surviving indices before copying vertex attributes, including normalized and interleaved glTF data. */
function compact(mesh, slot, shared, layout, hidden, originalIds) {
    const g = mesh.geometry;
    const skin = skinIndices(mesh, shared);
    const count = g.getAttribute('position').count;
    const triangles = triangleCount(g);
    const map = new Int32Array(count).fill(-1);
    const vertices = [], indices = [];
    let removed = 0;
    for (let tri = 0; tri < triangles; tri++) {
        if (slot === 0 && hidden.has(originalIds?.[tri] ?? tri)) {
            removed++;
            continue;
        }
        for (let k = 0; k < 3; k++) {
            const vertex = g.index?.getX(tri * 3 + k) ?? tri * 3 + k;
            if (!Number.isInteger(vertex) || vertex < 0 || vertex >= count)
                throw new RangeError('Invalid vertex index');
            if (map[vertex] === -1) {
                map[vertex] = vertices.length;
                vertices.push(vertex);
            }
            indices.push(map[vertex]);
        }
    }
    const result = new BufferGeometry();
    result.setIndex(indices);
    for (const [key, size] of layout) {
        const input = key === 'skinIndex' ? skin : g.getAttribute(key);
        const array = key === 'skinIndex' ? new Uint16Array(vertices.length * size) : new Float32Array(vertices.length * size);
        if (key === 'color')
            array.fill(1);
        if (input) {
            if (input.count !== count)
                throw new RangeError('Mismatched vertex count for ' + key);
            for (let i = 0; i < vertices.length; i++) {
                for (let k = 0; k < input.itemSize; k++)
                    array[i * size + k] = input.getComponent(vertices[i], k);
            }
        }
        result.setAttribute(key, new BufferAttribute(array, size));
    }
    result.setAttribute('aSlotLayer', new BufferAttribute(new Uint32Array(vertices.length).fill(slot), 1));
    if (!g.hasAttribute('normal'))
        result.computeVertexNormals();
    if (layout.has('tangent') && !g.hasAttribute('tangent'))
        result.computeTangents();
    return { geometry: result, removed };
}
export function mergeBody(parts, skeleton, groups, originalIds) {
    const body = parts[0];
    const hidden = deletionSet(groups, triangleCount(body.geometry), originalIds);
    const layout = new Map([['position', 3], ['normal', 3], ['uv', 2], ['skinIndex', 4], ['skinWeight', 4]]);
    for (const part of parts) {
        if (Object.values(part.geometry.morphAttributes).some(targets => targets.length)) {
            throw new Error('Body and wearable geometry must have zero morphs');
        }
        for (const [key, a] of Object.entries(part.geometry.attributes)) {
            if (key === '_region_id' || key === 'aSlotLayer')
                continue;
            if (key === 'color' && (a.itemSize === 3 || a.itemSize === 4))
                layout.set(key, 4);
            else if (layout.has(key) && layout.get(key) !== a.itemSize)
                throw new Error('Incompatible attribute ' + key);
            else
                layout.set(key, a.itemSize);
        }
    }
    let prunedTriangles = 0;
    const inverse = body.bindMatrix.clone().invert();
    const geometries = parts.map((part, slot) => {
        const { geometry, removed } = compact(part, slot, skeleton, layout, hidden, originalIds);
        prunedTriangles += removed;
        if (!part.bindMatrix.equals(body.bindMatrix)) {
            geometry.applyMatrix4(new Matrix4().multiplyMatrices(inverse, part.bindMatrix));
        }
        return geometry;
    });
    const geometry = mergeGeometries(geometries, false);
    if (!geometry?.index?.count)
        throw new Error('Expected a nonempty merged body');
    geometry.name = 'Body_Wearables';
    return { geometry, prunedTriangles };
}
