/** Pose the shipped VRM chains in each fitted head frame, returning skin matrices. */
import { readFileSync } from 'node:fs';
import { Bone, Group, Matrix4 } from 'three/webgpu';
import { VrmCoreSolver } from '../../packages/avatar-face-runtime/dist/vrmCoreSolver.js';

const { json, head, scale, offset, poses, dt, reset } = JSON.parse(readFileSync(0, 'utf8'));
const scene = new Group();
const nodes = json.nodes.map(({ name, translation }, i) => {
  const bone = new Bone();
  bone.name = name;
  if (i && translation) bone.position.fromArray(translation.map((v, j) => v * scale[j]));
  return bone;
});
for (const [i, node] of json.nodes.entries()) {
  for (const child of node.children ?? []) nodes[i].add(nodes[child]);
}
const skull = nodes[0];
scene.add(skull);
skull.position.fromArray(head);
for (const child of skull.children) {
  child.position.set(...child.position.toArray().map((v, i) => v + offset[i]));
}
for (const collider of json.extensions.VRMC_springBone.colliders) {
  const c = collider.shape.capsule;
  c.radius *= Math.min(...scale);
  for (const field of ['offset', 'tail']) c[field] = c[field].map((v, i) => v * scale[i] + offset[i]);
}
scene.updateMatrixWorld(true);
const solver = new VrmCoreSolver({scene, nodes, parser: {json}});
const joints = json.skins[0].joints.map(i => nodes[i]);
const inverse = joints.map(j => j.matrixWorld.clone().invert());
const matrices = new Float64Array(poses.length * joints.length * 16);
const transform = new Matrix4(), rootInverse = new Matrix4();
let start = 0;
for (const [f, matrix] of poses.entries()) {
  if (reset[f]) {
    skull.position.fromArray(head);
    skull.quaternion.identity();
    scene.updateMatrixWorld(true);
    solver.reset();
  }
  transform.fromArray(matrix);
  rootInverse.copy(transform).invert();
  skull.position.fromArray(head).applyMatrix4(transform);
  skull.quaternion.setFromRotationMatrix(transform);
  scene.updateMatrixWorld(true);
  solver.step(dt[f]);
  for (const [i, joint] of joints.entries()) {
    transform.multiplyMatrices(rootInverse, joint.matrixWorld).multiply(inverse[i]).toArray(matrices, start);
    start += 16;
  }
}
process.stdout.write(new Uint8Array(matrices.buffer));
