/** Read-only CPU probe against the workspace runtime, using decoded delivery streams. */
import { readFileSync, writeFileSync } from 'node:fs';
import { strict as assert } from 'node:assert';
import { Bone, BufferAttribute, BufferGeometry, Group, Matrix4, Quaternion, Skeleton, SkinnedMesh, Sphere, Vector3 } from 'three/webgpu';
import { isSeparableClothPanelMesh } from '../../packages/avatar-face-runtime/dist/avatarCustomizerEngine.js';
import { mountDeclarativeClothWearable } from '../../packages/avatar-face-runtime/dist/cloth/declarativeCloth.js';
import { VrmCoreSolver } from '../../packages/avatar-face-runtime/dist/vrmCoreSolver.js';

const input = JSON.parse(readFileSync(0, 'utf8'));
const json = input.gltf;
const scene = new Group();
const nodes = json.nodes.map(info => {
  const bone = new Bone();
  bone.name = info.name;
  if (info.translation) bone.position.fromArray(info.translation);
  return bone;
});
for (const [i, node] of json.nodes.entries()) {
  for (const child of node.children ?? []) nodes[i].add(nodes[child]);
}
scene.add(nodes[json.skins[0].skeleton]);
scene.updateMatrixWorld(true);
const bones = json.skins[0].joints.map(i => nodes[i]);
const inverse = input.inverse.map(m => new Matrix4().fromArray(m));
const skin = new Skeleton(bones, inverse);

function mount(name, data, skeleton) {
  const geometry = new BufferGeometry();
  for (const [key, [values, size]] of Object.entries(data.attributes)) {
    const Type = key === 'skinIndex' ? Uint16Array : Float32Array;
    geometry.setAttribute(key, new BufferAttribute(new Type(values), size));
  }
  geometry.setIndex(data.triangles);
  const mesh = new SkinnedMesh(geometry);
  mesh.name = name;
  mesh.userData = { ...json.nodes.find(node => node.name === name)?.extras };
  scene.add(mesh);
  mesh.bind(skeleton, new Matrix4());
  return mesh;
}
const body = mount('Body', input.body, new Skeleton(bones.slice(0, 64), inverse.slice(0, 64)));
const yoke = mount('Cloak_Yoke', input.yoke, skin);
const panel = mount('Cloak_Panel', input.panel, skin);
assert.equal(isSeparableClothPanelMesh(yoke), false);
assert.equal(isSeparableClothPanelMesh(panel), true);
const fallback = new VrmCoreSolver({scene, nodes, parser: {json}});
const options = {wearableRoot: scene, bodyMesh: body, metadata: json.scenes[0].extras};
const original = panel.geometry;
for (const tier of ['standard', 'mobile']) {
  assert.equal(mountDeclarativeClothWearable({...options, tier}), null);
  assert.equal(panel.geometry, original);
}
const vertex = new Vector3();
const sphere = new Sphere();
const times = [];
const cpuTimes = [];
const xpbdTimes = [];
const threadTimes = [];
const xpbdThreadTimes = [];
const passes = 5;
// On a discontinuous seek or initial mount, place the hem round the
// posed legs before sampling the first pose. No clip frames are skipped.
const settleSteps = 8;
const target = new Vector3();
const normal = new Vector3();
let maxPinErrorM = 0;
let maxDisplacementM = 0;
const identity = new Quaternion();
const count = original.attributes.position.count;
const frames = input.clips.reduce((acc, clip) => acc + clip.quaternions.length, 0);
const positions = new Float32Array(2 * frames * count * 3);
const sought = new Float32Array(positions.length);
let cursor = 0;
let seekCursor = 0;
let invalid = 0;
// Test the full faces as well as the particles. Work in each hull's
// local frame and clip only triangles without a common separating plane.
const world = Array.from({length: count}, () => new Vector3());
const local = world.map(() => new Vector3());
const outside = new Uint32Array(count);
const polygonA = Array.from({length: 35}, () => new Vector3());
const polygonB = polygonA.map(() => new Vector3());
let minClearanceM = Infinity;
let hullTriangleTests = 0;
let hullTriangleHits = 0;
function cutsHull(i, j, k, planes) {
  if ((outside[i] & outside[j] & outside[k]) !== 0) return false;
  let polygon = polygonA, out = polygonB, n = 3;
  polygon[0].copy(local[i]);
  polygon[1].copy(local[j]);
  polygon[2].copy(local[k]);
  for (const {normal, distance} of planes) {
    let start = polygon[n - 1], before = start.dot(normal) - distance;
    let size = 0;
    for (let p = 0; p < n; p++) {
      const end = polygon[p], after = end.dot(normal) - distance;
      if ((before < 0) !== (after < 0)) {
        out[size++].lerpVectors(start, end, before / (before - after));
      }
      if (after < 0) out[size++].copy(end);
      start = end;
      before = after;
    }
    if (size < 3) return false;
    n = size;
    const temp = out;
    out = polygon;
    polygon = temp;
  }
  return true;
}
function inspectHulls(handle) {
  const indices = original.index.array;
  for (const hull of handle.hulls.hulls) {
    const planes = hull.planes;
    assert(planes.length <= 32);
    for (let i = 0; i < count; i++) {
      const pos = local[i].copy(world[i]).applyMatrix4(hull.matrixWorldInverse);
      let gap = -Infinity;
      let mask = 0;
      for (let j = 0; j < planes.length; j++) {
        const face = planes[j];
        const d = (pos.dot(face.normal) - face.distance) * face.metersPerUnit;
        gap = Math.max(gap, d);
        if (d >= 0) mask |= 1 << j;
      }
      outside[i] = mask;
      minClearanceM = Math.min(minClearanceM, gap);
    }
    for (let i = 0; i < indices.length; i += 3) {
      hullTriangleTests++;
      if (cutsHull(indices[i], indices[i+1], indices[i+2], planes)) hullTriangleHits++;
    }
  }
}

const hitPoints = new Map();
let pinnedHits = 0;
let freeHits = 0;
let maxTetherResidualM = 0;
let swingRad = 0;
let contacts = 0;
const sample = (handle, save, seek = false, reference = -1) => {
  for (let i = 0; i < count; i++) {
    panel.getVertexPosition(i, vertex);
    if (!Number.isFinite(vertex.x + vertex.y + vertex.z)) invalid++;
    if (reference >= 0) {
      const off = reference + i * 3;
      if (Math.fround(vertex.x) !== positions[off] || Math.fround(vertex.y) !== positions[off + 1] ||
          Math.fround(vertex.z) !== positions[off + 2]) throw new Error('Non-repeatable panel sample');
    }
    if (seek) {
      vertex.toArray(sought, seekCursor);
      seekCursor += 3;
    } else if (save) {
      vertex.toArray(positions, cursor);
      cursor += 3;
    }
    if (handle) {
      target.fromBufferAttribute(original.attributes.position, i);
      panel.applyBoneTransform(i, target);
      normal.fromBufferAttribute(panel.geometry.attributes.normal, i);
      if (!Number.isFinite(normal.lengthSq())) invalid++;
      const displacement = target.distanceTo(vertex);
      if (original.attributes.uv.getY(i) >= handle.config.pinUvVThreshold) {
        maxPinErrorM = Math.max(maxPinErrorM, displacement);
      } else {
        maxDisplacementM = Math.max(maxDisplacementM, displacement);
      }
      sphere.set(vertex.applyMatrix4(panel.matrixWorld), handle.config.skinMarginM + handle.config.particleRadiusM);
      if (save || seek) world[i].copy(sphere.center);
      const hulls = handle.hulls.hulls;
      for (let j = 0; j < hulls.length; j++) {
        const hull = hulls[j];
        if (!hull.intersects(sphere)) continue;
        const bind = new Vector3().fromBufferAttribute(original.attributes.position, i);
        hitPoints.set(i, [bind.toArray(), hull.bone?.name]);
        if (original.attributes.uv.getY(i) >= handle.config.pinUvVThreshold) pinnedHits++;
        else freeHits++;
        break;
      }
    }
  }
  if (handle && (save || seek)) inspectHulls(handle);
};
function pose(clip, frame, i = 0) {
  const t = i / (clip.quaternions.length - 1);
  scene.rotation.y = clip.name === 'turn' ? Math.PI * t*t*(3-2*t) : 0;
  for (let i = 0; i < clip.joints.length; i++) bones[clip.joints[i]].quaternion.fromArray(frame, 4*i);
  scene.updateMatrixWorld(true);
}
function reset(clip, i = 0) {
  scene.rotation.y = 0;
  for (const node of bones) node.quaternion.identity();
  scene.updateMatrixWorld(true);
  if (clip) pose(clip, clip.quaternions[i], i);
  fallback.reset();
  if (clip) for (let i = 0; i < settleSteps; i++) fallback.step(fallback.fixedDt);
}
for (const clip of input.clips) {
  reset(clip);
  for (const [i,frame] of clip.quaternions.entries()) {
    pose(clip, frame, i);
    fallback.step(1 / clip.fps);
    for (const joint of bones.slice(64)) swingRad = Math.max(swingRad, joint.quaternion.angleTo(identity));
    sample(null, true);
  }
}
// Check every possible starting pose separately. A moving knee and a
// knee that was already flexed at mount can engage different colliders.
for (const clip of input.clips) {
  for (let i = 0; i < clip.quaternions.length; i++) {
    reset(clip, i);
    fallback.step(1 / clip.fps);
    sample(null, false, true);
  }
}
reset();
const handle = mountDeclarativeClothWearable({...options, tier:'desktop-ultra'});
assert(handle && handle.hulls && handle.yokeMesh);
assert.equal(handle.inspect().activePanels, 1);
// Warm the animated paths (including each timestep) before timing the next
// complete traversal. Never discard a measured frame, including clip starts.
for (const clip of input.clips) {
  reset(clip);
  handle.resetToPose();
  for (const [i, frame] of clip.quaternions.entries()) {
    pose(clip, frame, i);
    fallback.step(1 / clip.fps);
    handle.step(1 / clip.fps);
    sample(handle, true);
  }
}
// Match the runtime budget's process CPU and elapsed clocks. Record the
// render thread separately as well as individual spikes, including GC.
for (let pass = 0; pass < passes; pass++) {
  let reference = positions.length / 2;
  for (const clip of input.clips) {
    reset(clip);
    handle.resetToPose();
    for (const [i,frame] of clip.quaternions.entries()) {
      pose(clip, frame, i);
      const t0 = process.threadCpuUsage?.();
      const cpu = process.cpuUsage();
      const start = performance.now();
      // Run the skinned spring targets first on Ultra, too. Charge the
      // entire animated path against the budget, including the springs.
      fallback.step(1 / clip.fps);
      const threadStart = process.threadCpuUsage?.();
      const xpbdStart = process.cpuUsage();
      handle.step(1 / clip.fps);
      const stop = performance.now();
      const end = process.cpuUsage();
      const threadEnd = process.threadCpuUsage?.();
      const endUs = end.user + end.system;
      times.push(stop - start);
      xpbdTimes.push((endUs - xpbdStart.user - xpbdStart.system) / 1000);
      cpuTimes.push((endUs - cpu.user - cpu.system) / 1000);
      if (t0) {
        const endThreadUs = threadEnd.user + threadEnd.system;
        xpbdThreadTimes.push((endThreadUs - threadStart.user - threadStart.system) / 1000);
        threadTimes.push((endThreadUs - t0.user - t0.system) / 1000);
      }
      const stats = handle.inspect();
      contacts += stats.activeCollisions;
      maxTetherResidualM = Math.max(maxTetherResidualM, stats.maxTetherResidualM);
      sample(handle, false, false, reference);
      reference += count * 3;
    }
  }
}
function worstPoseMedian(series) {
  assert.equal(series.length, passes * frames);
  let worst = 0;
  for (let f = 0; f < frames; f++) {
    const samples = Array.from({length:passes}, (_,i) => series[i * frames + f]);
    worst = Math.max(worst, summary(samples).medianMs);
  }
  return worst;
}
function summary(series) {
  const sorted = series.toSorted((a,b) => a-b);
  const n = sorted.length;
  return {
    meanMs: sorted.reduce((a,b) => a+b, 0)/n,
    medianMs: sorted[Math.floor(.5*n)],
    p95Ms: sorted[Math.floor(.95*n)],
    maxMs: sorted.at(-1),
    overBudget: sorted.filter(ms => ms > 1.2).length,
  };
}
const seekTimes = [];
for (const clip of input.clips) {
  for (let i = 0; i < clip.quaternions.length; i++) {
    const before = process.cpuUsage();
    reset(clip, i);
    handle.resetToPose();
    fallback.step(1 / clip.fps);
    handle.step(1 / clip.fps);
    const elapsed = process.cpuUsage(before);
    seekTimes.push((elapsed.user + elapsed.system) / 1000);
    maxTetherResidualM = Math.max(maxTetherResidualM, handle.inspect().maxTetherResidualM);
    sample(handle, false, true);
  }
}
const stats = handle.inspect();
handle.dispose();
assert.equal(panel.geometry, original);
assert.equal(cursor, positions.length);
assert.equal(seekCursor, sought.length);
writeFileSync(process.argv[2], new Uint8Array(positions.buffer));
writeFileSync(process.argv[2] + '.seek', new Uint8Array(sought.buffer));
process.stdout.write(JSON.stringify({
  frames, particles: count, activeDraws: stats.activePanels, hulls: stats.hullCount,
  stretchEdges: stats.distanceConstraints, hinges: stats.bendingConstraints,
  minClearanceM, hullTriangleTests, hullTriangleHits,
  invalid, pinnedHits, freeHits, hitPoints: Array.from(hitPoints.values()).slice(0, 8), contacts, maxTetherResidualM, swingRad,
  passes, settleSteps, maxPinErrorM, maxDisplacementM, wall: summary(times), cpu: summary(cpuTimes),
  xpbdCpu: summary(xpbdTimes), xpbdThread: xpbdThreadTimes.length ? summary(xpbdThreadTimes) : null,
  seeks: seekTimes.length, seekCpu: summary(seekTimes),
  thread: threadTimes.length ? summary(threadTimes) : null,
  worstPoseMedianCpuMs: worstPoseMedian(cpuTimes),
  clips: Object.fromEntries(input.clips.map(c => [c.name, c.quaternions.length])),
}));
