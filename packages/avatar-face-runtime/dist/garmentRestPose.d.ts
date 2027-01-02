import { Matrix4, type SkinnedMesh } from 'three/webgpu';
/** Joint deltas from the garment's original bind pose into the shared rest pose, in glTF meters. */
export type RestPoseTransforms = Readonly<Record<string, Matrix4>>;
/**
 * Fit a legacy garment once, retaining a packed affine transform per vertex
 * for subsequent cage sculpts. Unlisted joints have identity transforms.
 */
export declare function fitGarmentRestPose(mesh: SkinnedMesh, transforms: RestPoseTransforms): (points: Float32Array) => void;
