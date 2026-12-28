import { BufferAttribute, Matrix3, Matrix4, Vector3 } from 'three/webgpu';
import { MIXAMO_TO_VRM_CORE } from './vrmCoreSolver.js';
/**
 * Fit a legacy garment once, retaining a packed affine transform per vertex
 * for subsequent cage sculpts. Unlisted joints have identity transforms.
 */
export function fitGarmentRestPose(mesh, transforms) {
    const src = mesh.geometry;
    const pos = src.getAttribute('position'), nrm = src.getAttribute('normal'), tan = src.getAttribute('tangent');
    const joints = src.getAttribute('skinIndex'), weights = src.getAttribute('skinWeight');
    if (!mesh.skeleton || !joints || !weights || joints.itemSize !== 4 || weights.itemSize !== 4) {
        throw new Error('Rest pose conversion requires a source skin');
    }
    const inverse = mesh.bindMatrix.clone().invert();
    const palette = mesh.skeleton.bones.map(bone => {
        const change = transforms[MIXAMO_TO_VRM_CORE[bone.name] ?? bone.name];
        return change ? inverse.clone().multiply(change).multiply(mesh.bindMatrix) : new Matrix4();
    });
    const positions = new Float32Array(pos.count * 3);
    const normals = nrm && new BufferAttribute(new Float32Array(pos.count * 3), 3);
    const tangents = tan && new BufferAttribute(new Float32Array(pos.count * 4), 4);
    const affine = new Float32Array(pos.count * 12);
    const transform = new Matrix4(), normalMatrix = new Matrix3(), v = new Vector3();
    for (let i = 0; i < pos.count; i++) {
        const e = transform.elements;
        e.fill(0);
        let total = 0;
        for (let k = 0; k < 4; k++) {
            const w = weights.getComponent(i, k);
            if (!w)
                continue;
            const bone = palette[joints.getComponent(i, k)];
            if (!bone)
                throw new Error('Unknown source bind joint');
            total += w;
            for (let j = 0; j < 16; j++)
                e[j] = e[j] + w * bone.elements[j];
        }
        if (!total)
            throw new Error('Unweighted garment vertex');
        transform.multiplyScalar(1 / total);
        for (let j = 0; j < 4; j++) {
            const p = i * 12 + j * 3;
            affine[p] = e[j * 4];
            affine[p + 1] = e[j * 4 + 1];
            affine[p + 2] = e[j * 4 + 2];
        }
        v.fromBufferAttribute(pos, i).toArray(positions, i * 3);
        if (normals) {
            v.fromBufferAttribute(nrm, i).applyNormalMatrix(normalMatrix.getNormalMatrix(transform));
            normals.setXYZ(i, v.x, v.y, v.z);
        }
        if (tangents) {
            v.fromBufferAttribute(tan, i).transformDirection(transform);
            tangents.setXYZW(i, v.x, v.y, v.z, tan.getW(i));
        }
    }
    function convert(points) {
        for (let i = 0, j = 0; i < points.length; i += 3, j += 12) {
            const x = points[i], y = points[i + 1], z = points[i + 2];
            points[i] = affine[j] * x + affine[j + 3] * y + affine[j + 6] * z + affine[j + 9];
            points[i + 1] = affine[j + 1] * x + affine[j + 4] * y + affine[j + 7] * z + affine[j + 10];
            points[i + 2] = affine[j + 2] * x + affine[j + 5] * y + affine[j + 8] * z + affine[j + 11];
        }
    }
    convert(positions);
    const fitted = mesh.geometry = src.clone();
    fitted.setAttribute('position', new BufferAttribute(positions, 3));
    if (normals)
        fitted.setAttribute('normal', normals);
    if (tangents)
        fitted.setAttribute('tangent', tangents);
    fitted.boundingBox = fitted.boundingSphere = null;
    Object.assign(mesh, { boundingBox: null, boundingSphere: null });
    return convert;
}
