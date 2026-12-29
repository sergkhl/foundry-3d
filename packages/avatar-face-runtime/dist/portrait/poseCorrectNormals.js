import { DataTexture, LinearFilter, NoColorSpace, RGBAFormat, UnsignedByteType, Vector3, } from 'three/webgpu';
import { clamp01 } from '../arkitNames.js';
const SEAM_WELD_EPS = 1e-5;
const SEAM_CELL_SCALE = 1 / SEAM_WELD_EPS;
function seamCellKey(cx, cy, cz) {
    return (Math.imul(cx, 73856093) ^ Math.imul(cy, 19349663) ^ Math.imul(cz, 83492791)) | 0;
}
function finiteWeight(weights, i) {
    const value = weights[i] ?? 0;
    return Number.isFinite(value) ? value : 0;
}
function snapshot(attribute, size) {
    const data = new Float32Array(attribute.count * size);
    for (let i = 0, j = 0; i < attribute.count; i++, j += size) {
        data[j] = attribute.getX(i);
        data[j + 1] = attribute.getY(i);
        data[j + 2] = attribute.getZ(i);
        if (size === 4)
            data[j + 3] = attribute.getW(i);
    }
    return data;
}
/** Expand set bits to a dense work list in vertex order without scanning every vertex. */
function unpackVertices(bits, start, words, out) {
    let count = 0;
    for (let i = 0; i < words; i++) {
        let word = bits[start + i];
        while (word) {
            out[count++] = i * 32 + 31 - Math.clz32(word & -word);
            word &= word - 1;
        }
    }
    return count;
}
function sparseMorph(target, rest, relative, frames) {
    const vertices = [], deltas = [];
    if (target.count * 3 !== rest.length)
        throw new RangeError('Mismatched morph vertex count.');
    // Two small bitsets per morph: moved vertices and all incident frames.
    // A stationary vertex also needs a new frame when its neighbor moves.
    const words = Math.ceil(target.count / 32);
    const membership = new Uint32Array(words * 2);
    for (let i = 0, j = 0; i < target.count; i++, j += 3) {
        const x = target.getX(i) - (relative ? 0 : rest[j]);
        const y = target.getY(i) - (relative ? 0 : rest[j + 1]);
        const z = target.getZ(i) - (relative ? 0 : rest[j + 2]);
        if (x === 0 && y === 0 && z === 0)
            continue;
        vertices.push(i);
        deltas.push(x, y, z);
        membership[i >>> 5] |= 1 << (i & 31);
        membership[words + (i >>> 5)] |= 1 << (i & 31);
        const g = frames.weldGroup[i];
        for (let k = frames.offsets[g]; k < frames.offsets[g + 1]; k++) {
            const other = frames.ends[k];
            membership[words + (other >>> 5)] |= 1 << (other & 31);
        }
    }
    // Ensure every welded UV-seam twin of an affected vertex is also marked dirty.
    const { weldGroup, weldMembers } = frames;
    for (let i = 0; i < target.count; i++) {
        if (!(membership[words + (i >>> 5)] & (1 << (i & 31))))
            continue;
        const members = weldMembers[weldGroup[i]];
        if (!members)
            continue;
        for (let m = 0; m < members.length; m++) {
            const twin = members[m];
            membership[words + (twin >>> 5)] |= 1 << (twin & 31);
        }
    }
    const Index = target.count <= 65536 ? Uint16Array : Uint32Array;
    return { membership, vertices: new Index(vertices), deltas: new Float32Array(deltas) };
}
/**
 * Weld coincident UV-seam vertices (within 1e-5 m) that move together across all
 * morph targets so split boundaries (such as exterior lip / wet mucosa seams) share
 * one continuous smooth normal frame, while sealed opposing surfaces (upper vs lower
 * lip that separate under jawOpen) stay strictly independent.
 */
function buildSeamWelds(rest, targets, relative) {
    const count = rest.length / 3;
    const weldGroup = new Uint32Array(count);
    const weldMembers = new Array(count);
    const buckets = new Map();
    const morphsMatch = (a, b) => {
        if (!targets?.length)
            return true;
        const pa = 3 * a, pb = 3 * b;
        for (let m = 0; m < targets.length; m++) {
            const target = targets[m];
            const dax = target.getX(a) - (relative ? 0 : rest[pa]);
            const dbx = target.getX(b) - (relative ? 0 : rest[pb]);
            if (Math.abs(dax - dbx) > SEAM_WELD_EPS)
                return false;
            const day = target.getY(a) - (relative ? 0 : rest[pa + 1]);
            const dby = target.getY(b) - (relative ? 0 : rest[pb + 1]);
            if (Math.abs(day - dby) > SEAM_WELD_EPS)
                return false;
            const daz = target.getZ(a) - (relative ? 0 : rest[pa + 2]);
            const dbz = target.getZ(b) - (relative ? 0 : rest[pb + 2]);
            if (Math.abs(daz - dbz) > SEAM_WELD_EPS)
                return false;
        }
        return true;
    };
    const epsSq = SEAM_WELD_EPS * SEAM_WELD_EPS;
    for (let i = 0; i < count; i++) {
        weldGroup[i] = i;
        const x = rest[3 * i], y = rest[3 * i + 1], z = rest[3 * i + 2];
        const cx = Math.floor(x * SEAM_CELL_SCALE);
        const cy = Math.floor(y * SEAM_CELL_SCALE);
        const cz = Math.floor(z * SEAM_CELL_SCALE);
        let matched = -1;
        // Check 3x3x3 neighbor cells via integer spatial hash (zero per-cell string allocations).
        search: for (let dx = -1; dx <= 1; dx++) {
            const hx = Math.imul(cx + dx, 73856093);
            for (let dy = -1; dy <= 1; dy++) {
                const hxy = hx ^ Math.imul(cy + dy, 19349663);
                for (let dz = -1; dz <= 1; dz++) {
                    const list = buckets.get((hxy ^ Math.imul(cz + dz, 83492791)) | 0);
                    if (!list)
                        continue;
                    for (let k = 0; k < list.length; k++) {
                        const rep = list[k];
                        const rx = rest[3 * rep] - x, ry = rest[3 * rep + 1] - y, rz = rest[3 * rep + 2] - z;
                        if (rx * rx + ry * ry + rz * rz <= epsSq && morphsMatch(rep, i)) {
                            matched = rep;
                            break search;
                        }
                    }
                }
            }
        }
        if (matched >= 0) {
            weldGroup[i] = matched;
            let group = weldMembers[matched];
            if (!group) {
                group = [matched];
                weldMembers[matched] = group;
            }
            group.push(i);
        }
        else {
            const key = seamCellKey(cx, cy, cz);
            let list = buckets.get(key);
            if (!list) {
                list = [];
                buckets.set(key, list);
            }
            list.push(i);
        }
    }
    return { weldGroup, weldMembers };
}
/**
 * The two other vertices of each incident triangle, in winding order, keyed by
 * welded representative `g = weldGroup[v]`. Every seam twin shares the exact same
 * one-ring and surface rotation frame so split UV boundaries never diverge.
 */
function incidentEdges(geometry, count, weldGroup) {
    const index = geometry.index;
    const length = index?.count ?? count;
    const offsets = new Uint32Array(count + 1);
    for (let i = 0; i + 2 < length; i += 3) {
        offsets[weldGroup[index?.getX(i) ?? i] + 1] += 2;
        offsets[weldGroup[index?.getX(i + 1) ?? i + 1] + 1] += 2;
        offsets[weldGroup[index?.getX(i + 2) ?? i + 2] + 1] += 2;
    }
    for (let i = 0; i < count; i++)
        offsets[i + 1] += offsets[i];
    const Index = count <= 65536 ? Uint16Array : Uint32Array;
    const ends = new Index(offsets[count]);
    const cursor = offsets.slice();
    function add(v, a, b) {
        const g = weldGroup[v];
        const j = cursor[g];
        ends[j] = a;
        ends[j + 1] = b;
        cursor[g] = j + 2;
    }
    for (let i = 0; i + 2 < length; i += 3) {
        const a = index?.getX(i) ?? i, b = index?.getX(i + 1) ?? i + 1, c = index?.getX(i + 2) ?? i + 2;
        add(a, b, c);
        add(b, c, a);
        add(c, a, b);
    }
    return { offsets, ends };
}
/**
 * Store F_rest(g)^T times each authored vector using angle-weighted vertex normals
 * (matching Cycles `_portrait.py:27-36`) over welded UV-seam one-rings. Welded twins
 * share the exact same orthonormal frame F(g) while keeping their own authored UV tangents.
 */
function restFrames(geometry, rest, normals, tangents) {
    const count = rest.length / 3;
    const { weldGroup, weldMembers } = buildSeamWelds(rest, geometry.morphAttributes.position, geometry.morphTargetsRelative);
    const { offsets, ends } = incidentEdges(geometry, count, weldGroup);
    const coefficients = new Float32Array(ends.length);
    const localNormal = new Float32Array(normals.length);
    const localTangent = tangents && new Float32Array(normals.length);
    const basis = new Float32Array(count * 9);
    const valid = new Uint8Array(count);
    const center = new Vector3(), a = new Vector3(), b = new Vector3(), cross = new Vector3();
    const authored = new Vector3(), direction = new Vector3();
    const n = new Vector3(), t = new Vector3(), bitangent = new Vector3();
    for (let i = 0; i < count; i++) {
        if (weldGroup[i] !== i)
            continue;
        center.fromArray(rest, 3 * i);
        n.setScalar(0);
        t.setScalar(0);
        direction.setScalar(0);
        if (tangents)
            direction.fromArray(tangents, 4 * i);
        for (let j = offsets[i]; j < offsets[i + 1]; j += 2) {
            a.fromArray(rest, 3 * ends[j]).sub(center);
            b.fromArray(rest, 3 * ends[j + 1]).sub(center);
            cross.crossVectors(a, b);
            const area = cross.length();
            const denom = a.lengthSq() * b.lengthSq();
            if (area === 0 || denom === 0)
                continue;
            const cos = a.dot(b) / Math.sqrt(denom);
            const angle = cos <= -1 ? Math.PI : cos >= 1 ? 0 : Math.acos(cos);
            n.addScaledVector(cross, angle / area);
            if (direction.lengthSq() === 0)
                direction.copy(a).normalize();
            // Project the rest tangent onto each triangle using the inverse edge
            // Gram matrix, weighted by double area. No UV derivatives at runtime.
            const da = direction.dot(a), db = direction.dot(b), ab = a.dot(b);
            coefficients[j] = (da * b.lengthSq() - db * ab) / area;
            coefficients[j + 1] = (db * a.lengthSq() - da * ab) / area;
            t.addScaledVector(a, coefficients[j]).addScaledVector(b, coefficients[j + 1]);
        }
        n.normalize();
        bitangent.crossVectors(n, t).normalize();
        if (bitangent.lengthSq() === 0)
            continue;
        t.crossVectors(bitangent, n);
        const o = 9 * i;
        basis[o] = t.x;
        basis[o + 1] = t.y;
        basis[o + 2] = t.z;
        basis[o + 3] = bitangent.x;
        basis[o + 4] = bitangent.y;
        basis[o + 5] = bitangent.z;
        basis[o + 6] = n.x;
        basis[o + 7] = n.y;
        basis[o + 8] = n.z;
        valid[i] = 1;
    }
    for (let i = 0; i < count; i++) {
        const g = weldGroup[i];
        if (!valid[g])
            continue;
        const o = 9 * g;
        t.set(basis[o], basis[o + 1], basis[o + 2]);
        bitangent.set(basis[o + 3], basis[o + 4], basis[o + 5]);
        n.set(basis[o + 6], basis[o + 7], basis[o + 8]);
        authored.fromArray(normals, 3 * i).normalize();
        localNormal[3 * i] = authored.dot(t);
        localNormal[3 * i + 1] = authored.dot(bitangent);
        localNormal[3 * i + 2] = authored.dot(n);
        if (localTangent) {
            direction.fromArray(tangents, 4 * i).normalize();
            localTangent[3 * i] = direction.dot(t);
            localTangent[3 * i + 1] = direction.dot(bitangent);
            localTangent[3 * i + 2] = direction.dot(n);
        }
    }
    return { offsets, ends, coefficients, localNormal, localTangent, weldGroup, weldMembers };
}
/**
 * CPU-only bind-space surface frames for POSITION-only morphs. The position
 * attribute stays at rest for Three's GPU morph and skinning stages. Call
 * after writing influences, before rendering. No per-frame scratch objects.
 */
export class PoseCorrectNormalsUpdater {
    vertexCount;
    /** Distinct vertices with a nonzero delta in at least one currently active target. */
    activeMorphVertices = 0;
    lastUpdateMs = 0;
    updateCount = 0;
    normal;
    tangent;
    rest;
    restNormals;
    restTangents;
    mesh;
    frames;
    morphs;
    weights;
    posed;
    active;
    masks;
    dirty;
    dirtyCount = 0;
    disposed = false;
    constructor(mesh) {
        this.mesh = mesh;
        const geometry = mesh.geometry;
        const position = geometry.getAttribute('position');
        const normal = geometry.getAttribute('normal'), tangent = geometry.getAttribute('tangent');
        if (!position || !normal || normal.count !== position.count || (tangent && tangent.count !== position.count)) {
            throw new Error('Pose correction requires matching position and normal attributes.');
        }
        if (geometry.morphAttributes.normal?.length || 'tangent' in geometry.morphAttributes) {
            throw new Error('Pose correction requires POSITION-only morphs.');
        }
        this.normal = normal;
        this.tangent = tangent;
        this.vertexCount = position.count;
        this.rest = snapshot(position, 3);
        this.restNormals = snapshot(normal, 3);
        this.restTangents = tangent && snapshot(tangent, 4);
        this.frames = restFrames(geometry, this.rest, this.restNormals, this.restTangents);
        this.morphs = (geometry.morphAttributes.position ?? []).map(target => sparseMorph(target, this.rest, geometry.morphTargetsRelative, this.frames));
        this.weights = new Float64Array(this.morphs.length);
        this.posed = new Float64Array(this.rest);
        this.active = new Uint32Array(position.count);
        this.masks = new Uint32Array(Math.ceil(position.count / 32) * 2);
        this.dirty = new Uint32Array(position.count);
    }
    updateIfChanged(epsilon = 1e-4) {
        return this.update(this.mesh.morphTargetInfluences, epsilon);
    }
    update(weights = this.mesh.morphTargetInfluences, epsilon = 1e-4) {
        this.lastUpdateMs = 0;
        if (this.disposed || !weights)
            return false;
        const last = this.weights;
        let changed = false, rebuild = false;
        for (let i = 0; i < last.length; i++) {
            const next = finiteWeight(weights, i), prior = last[i];
            // A primitive can expose all 52 channels with only a few live shapes.
            if (next === prior || !this.morphs[i].vertices.length)
                continue;
            if ((next === 0) !== (prior === 0))
                rebuild = true;
            // Always honor a previously active channel returning to exact zero so small
            // weights (<= epsilon) never stay latched after the morph turns off.
            if (Math.abs(next - prior) > epsilon || (prior !== 0 && next === 0))
                changed = true;
        }
        if (!changed)
            return false;
        const start = performance.now();
        const { rest, posed, active, morphs } = this;
        // Rebuild from rest to avoid drift over long speech sessions. Touch only
        // the previous/current union, including targets which just switched off.
        for (let k = 0; k < this.activeMorphVertices; k++) {
            const v = active[k], p = 3 * v;
            posed[p] = rest[p];
            posed[p + 1] = rest[p + 1];
            posed[p + 2] = rest[p + 2];
        }
        for (let m = 0; m < morphs.length; m++) {
            const weight = last[m] = finiteWeight(weights, m);
            if (weight === 0)
                continue;
            const { vertices, deltas } = morphs[m];
            for (let j = 0, d = 0; j < vertices.length; j++, d += 3) {
                const p = 3 * vertices[j];
                posed[p] += weight * deltas[d];
                posed[p + 1] += weight * deltas[d + 1];
                posed[p + 2] += weight * deltas[d + 2];
            }
        }
        // Strength changes alone never change the affected one-rings.
        const priorCount = this.dirtyCount;
        if (rebuild)
            this.rebuildFrames();
        for (let k = 0; k < this.dirtyCount; k++)
            this.rotate(this.dirty[k]);
        if (priorCount || this.dirtyCount)
            this.flagUpload();
        this.updateCount++;
        this.lastUpdateMs = performance.now() - start;
        return true;
    }
    rebuildFrames() {
        const { masks, dirty, morphs } = this;
        masks.fill(0);
        for (let m = 0; m < morphs.length; m++) {
            if (this.weights[m] === 0)
                continue;
            const membership = morphs[m].membership;
            for (let j = 0; j < masks.length; j++)
                masks[j] |= membership[j];
        }
        const words = masks.length >>> 1;
        // Restore retired regions exactly before replacing the old work list.
        for (let i = 0; i < this.dirtyCount; i++) {
            const v = dirty[i];
            if (!(masks[words + (v >>> 5)] & (1 << (v & 31))))
                this.restore(v);
        }
        this.activeMorphVertices = unpackVertices(masks, 0, words, this.active);
        this.dirtyCount = unpackVertices(masks, words, words, dirty);
    }
    flagUpload() {
        this.normal.needsUpdate = true;
        if (this.tangent)
            this.tangent.needsUpdate = true;
    }
    restore(v) {
        const n = this.restNormals, t = this.restTangents, p = 3 * v, q = 4 * v;
        this.normal.setXYZ(v, n[p], n[p + 1], n[p + 2]);
        if (t)
            this.tangent.setXYZW(v, t[q], t[q + 1], t[q + 2], t[q + 3]);
    }
    rotate(v) {
        const { offsets, ends, coefficients, localNormal, localTangent, weldGroup } = this.frames;
        const g = weldGroup[v];
        const posed = this.posed, p = 3 * v, gp = 3 * g;
        const x = posed[gp], y = posed[gp + 1], z = posed[gp + 2];
        let nx = 0, ny = 0, nz = 0, tx = 0, ty = 0, tz = 0;
        for (let j = offsets[g]; j < offsets[g + 1]; j += 2) {
            const a = 3 * ends[j], b = 3 * ends[j + 1];
            const ax = posed[a] - x, ay = posed[a + 1] - y, az = posed[a + 2] - z;
            const bx = posed[b] - x, by = posed[b + 1] - y, bz = posed[b + 2] - z;
            const cx = ay * bz - az * by;
            const cy = az * bx - ax * bz;
            const cz = ax * by - ay * bx;
            const c2 = cx * cx + cy * cy + cz * cz;
            const denom = (ax * ax + ay * ay + az * az) * (bx * bx + by * by + bz * bz);
            if (c2 > 0 && denom > 0) {
                const dotAB = ax * bx + ay * by + az * bz;
                const invLen = 1 / Math.sqrt(denom);
                const cos = dotAB * invLen;
                let scale;
                if (cos >= 0) {
                    // For acute/right corners, sqrt(1 - cos) cancels between acos(cos) and sin(acos(cos))
                    // (Abramowitz & Stegun 4.4.45, < 6.7e-5 rad error), avoiding Math.acos and a second sqrt(c2).
                    const a = cos > 1 ? 1 : cos;
                    const poly = ((-0.0187293 * a + 0.0742610) * a - 0.2121144) * a + 1.5707288;
                    scale = (poly * invLen) / Math.sqrt(1 + a);
                }
                else {
                    const a = cos < -1 ? 1 : -cos;
                    const poly = ((-0.0187293 * a + 0.0742610) * a - 0.2121144) * a + 1.5707288;
                    scale = (Math.PI - poly * Math.sqrt(1 - a)) / Math.sqrt(c2);
                }
                nx += cx * scale;
                ny += cy * scale;
                nz += cz * scale;
            }
            const u = coefficients[j], w = coefficients[j + 1];
            tx += u * ax + w * bx;
            ty += u * ay + w * by;
            tz += u * az + w * bz;
        }
        let bx = ny * tz - nz * ty, by = nz * tx - nx * tz, bz = nx * ty - ny * tx;
        const n2 = nx * nx + ny * ny + nz * nz, b2 = bx * bx + by * by + bz * bz;
        const nu = localNormal[p], nv = localNormal[p + 1], nw = localNormal[p + 2];
        if (!(n2 > 0 && b2 > 0) || (nu === 0 && nv === 0 && nw === 0)) {
            this.restore(v);
            return;
        }
        const sn = 1 / Math.sqrt(n2), sb = 1 / Math.sqrt(b2);
        nx *= sn;
        ny *= sn;
        nz *= sn;
        bx *= sb;
        by *= sb;
        bz *= sb;
        tx = by * nz - bz * ny;
        ty = bz * nx - bx * nz;
        tz = bx * ny - by * nx;
        this.normal.setXYZ(v, nu * tx + nv * bx + nw * nx, nu * ty + nv * by + nw * ny, nu * tz + nv * bz + nw * nz);
        if (localTangent) {
            const u = localTangent[p], w = localTangent[p + 1], h = localTangent[p + 2];
            this.tangent.setXYZW(v, u * tx + w * bx + h * nx, u * ty + w * by + h * ny, u * tz + w * bz + h * nz, this.restTangents[4 * v + 3]);
        }
    }
    /** Restore authored data if the geometry outlives this updater. */
    dispose() {
        if (this.disposed)
            return;
        this.disposed = true;
        this.activeMorphVertices = 0;
        for (let k = 0; k < this.dirtyCount; k++)
            this.restore(this.dirty[k]);
        if (this.dirtyCount)
            this.flagUpload();
        this.dirtyCount = 0;
    }
}
export function createPoseCorrectNormalsUpdater(mesh) {
    return new PoseCorrectNormalsUpdater(mesh);
}
function channel(values, index) {
    return clamp01(index === undefined ? 0 : values?.[index] ?? 0);
}
/** Use caller-owned buffers for allocation-free sampling. The optional
 * asymmetry is the signed half-difference in RGBA mask order. */
export function computeArkitWrinkleWeights(influences, dictionary, out = { nasolabial: 0, glabella: 0, forehead: 0, crowsFeet: 0, jawOpen: 0 }, asymmetry) {
    const d = dictionary, w = influences;
    const smileL = channel(w, d?.mouthSmileLeft), smileR = channel(w, d?.mouthSmileRight);
    const cheekL = channel(w, d?.cheekSquintLeft), cheekR = channel(w, d?.cheekSquintRight);
    const nasoL = Math.max(smileL, cheekL, channel(w, d?.noseSneerLeft));
    const nasoR = Math.max(smileR, cheekR, channel(w, d?.noseSneerRight));
    const downL = channel(w, d?.browDownLeft), downR = channel(w, d?.browDownRight);
    const inner = channel(w, d?.browInnerUp);
    const upL = Math.max(inner, channel(w, d?.browOuterUpLeft)), upR = Math.max(inner, channel(w, d?.browOuterUpRight));
    const eyeL = Math.max(cheekL, channel(w, d?.eyeSquintLeft), smileL * 0.5, 0.08 * channel(w, d?.eyeBlinkLeft));
    const eyeR = Math.max(cheekR, channel(w, d?.eyeSquintRight), smileR * 0.5, 0.08 * channel(w, d?.eyeBlinkRight));
    // Keep the public peak values. The shader reconstructs each side from
    // peak and signed difference so a wink doesn't crease the opposite eye.
    out.nasolabial = Math.max(nasoL, nasoR);
    out.glabella = Math.max(downL, downR);
    out.forehead = Math.max(upL, upR);
    out.crowsFeet = Math.max(eyeL, eyeR);
    if (asymmetry) {
        asymmetry[0] = (nasoL - nasoR) / 2;
        asymmetry[1] = (downL - downR) / 2;
        asymmetry[2] = (upL - upR) / 2;
        asymmetry[3] = (eyeL - eyeR) / 2;
    }
    out.jawOpen = channel(w, d?.jawOpen);
    return out;
}
function crease(distance, width, along, extent) {
    return Math.exp(-0.5 * ((distance / width) ** 2 + (along / extent) ** 2));
}
/** Independent linear crease masks on the portrait head UV chart, with glTF's top-left origin. */
export function createDefaultArkitWrinkleTexture() {
    const size = 128, pixels = new Uint8Array(size * size * 4);
    for (let y = 0; y < size; y++) {
        const v = (y + 0.5) / size;
        for (let x = 0; x < size; x++) {
            const u = Math.abs((x + 0.5) / size - 0.5);
            const i = (y * size + x) * 4;
            const fold = (v - 0.495) / 0.115;
            const temple = u - 0.098;
            const brow = v + 0.65 * u * u + 0.0015 * Math.sin(108 * u);
            pixels[i] = Math.round(255 * crease(u - (0.046 + 0.041 * fold - 0.018 * fold * fold), 0.005, v - 0.55, 0.046));
            pixels[i + 1] = Math.round(255 * crease(u - 0.01 - 2.2 * (v - 0.315) ** 2, 0.004, v - 0.302, 0.026));
            pixels[i + 2] = Math.round(255 * Math.max(crease(brow - 0.18, 0.004, u, 0.066) * 0.66, crease(brow - 0.21, 0.004, u, 0.075), crease(brow - 0.239, 0.004, u, 0.062) * 0.8));
            pixels[i + 3] = Math.round(255 * Math.max(crease(v - 0.364 + 0.58 * temple, 0.004, temple - 0.027, 0.016), crease(v - 0.37 - 0.06 * temple, 0.004, temple - 0.03, 0.018), crease(v - 0.376 - 0.64 * temple, 0.004, temple - 0.027, 0.016)));
        }
    }
    const texture = new DataTexture(pixels, size, size, RGBAFormat, UnsignedByteType);
    texture.name = 'ARKit wrinkle masks';
    texture.colorSpace = NoColorSpace;
    texture.minFilter = texture.magFilter = LinearFilter;
    texture.generateMipmaps = false;
    texture.needsUpdate = true;
    return texture;
}
