"""Three.js dependency, morph and VRM playback probes for the offline baker."""

from __future__ import annotations

import json
import subprocess

import numpy as np
from avatar_rig_kit._portrait import require

from avatar_portrait_gnm._gnm_io import PACKED, ROOT, WORK, dump, save, sha

# Shared by the bake and the separate published-asset integration test.
THREE_LOAD = r"""
import fs from 'node:fs';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import * as T from 'three/webgpu';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { VrmCoreSolver } from './packages/avatar-face-runtime/src/vrmCoreSolver';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
assert.equal(process.permission.has('net'), false);
globalThis.self = globalThis;

// The Basis distribution ships with Three as a classic Emscripten script.
// Load this pinned workspace dependency in process, before reading the GLB.
const base = process.cwd() + '/node_modules/three/examples/jsm/libs/basis/';
const wrapper = fs.readFileSync(base + 'basis_transcoder.js', 'utf8');
const load = new Function('require', 'module', '__filename', '__dirname', wrapper + '\nreturn BASIS;');
const factory = load(createRequire(import.meta.url), {}, base + 'basis_transcoder.js', base);
const basis = await factory({ wasmBinary: fs.readFileSync(base + 'basis_transcoder.wasm') });
basis.initializeBasis();
const stats = { mips: 0, bytes: 0, uastc: 0, etc1s: 0, images: 0 };
const rgba = new WeakMap();
const ktx = {
  isKTX2Loader: true,
  parse(buffer, resolve, reject) {
    const file = new basis.KTX2File(new Uint8Array(buffer));
    try {
      assert(file.isValid() && file.startTranscoding());
      const w = file.getWidth(), h = file.getHeight(), mips = [];
      if (file.isUASTC()) stats.uastc++;
      else if (file.isETC1S()) stats.etc1s++;
      else assert.fail('Unexpected KTX2 format');
      const target = 10; // ASTC_4x4 LDR in the Basis transcoder.
      for (let i = 0; i < file.getLevels(); i++) {
        const data = new Uint8Array(file.getImageTranscodedSizeInBytes(i, 0, 0, target));
        assert(file.transcodeImage(data, i, 0, 0, target, 0, -1, -1));
        const width = Math.max(1, w >> i), height = Math.max(1, h >> i);
        assert.equal(data.length, Math.ceil(width / 4) * Math.ceil(height / 4) * 16);
        mips.push({ data, width, height });
        stats.mips++;
        stats.bytes += data.length;
      }
      const texture = new T.CompressedTexture(mips, w, h, T.RGBA_ASTC_4x4_Format, T.UnsignedByteType);
      // Match KTX2Loader's color labels. The glTF BasisU profile specifies
      // BT.709 for sRGB images and unspecified primaries for linear data.
      const dfd = new DataView(buffer);
      const color = file.getDFDTransferFunc() === 2;
      assert.equal(dfd.getUint8(dfd.getUint32(48, true) + 13), color ? 1 : 0);
      texture.colorSpace = color ? T.SRGBColorSpace : T.NoColorSpace;
      const decoded = new Uint8Array(w * h * 4);
      assert(file.transcodeImage(decoded, 0, 0, 0, 13, 0, -1, -1)); // RGBA32
      rgba.set(texture.source, [w, h, decoded]);
      texture.generateMipmaps = false;
      texture.needsUpdate = true;
      stats.images++;
      resolve(texture);
    } catch (error) {
      console.error(error);
      reject(error);
    } finally {
      file.close();
      file.delete();
    }
  },
};

const asset = fs.readFileSync(0);
const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).setKTX2Loader(ktx);
const bytes = asset.buffer.slice(asset.byteOffset, asset.byteOffset + asset.byteLength);
const { scene, parser, animations } = await loader.parseAsync(bytes, '');
const hints = scene.userData.foundryTutorBust;
const solver = new VrmCoreSolver({ scene, parser });
assert.equal(hints.id, 'realistic-female');
const meshes = [];
scene.traverse(m => { if (m.isMesh) meshes.push(m); });
const maps = await parser.getDependencies('texture');
assert.equal(new Set(maps.map(t => t.name)).size, stats.images);
"""

EXTRA_DEPENDENCIES = r"""
import { parseMicroStrandBuffers } from './packages/avatar-face-runtime/src/portrait/microStrandRibbons';
const {skin, microStrands: batch} = hints;
const details = {};
for (const [field, name, wrap] of [
  ['wrinkleTextureIndex', 'skin_wrinkles', T.ClampToEdgeWrapping],
  ['microPoreTextureIndex', 'skin_micro_pores', T.RepeatWrapping],
]) {
  const tex = await parser.getDependency('texture', skin[field]);
  assert.equal(tex.name, name);
  assert.equal(tex.colorSpace, T.NoColorSpace);
  assert(tex.wrapS === wrap && tex.wrapT === wrap);
  const [width, height, values] = rgba.get(tex.source);
  assert(width === 128 && height === 128 && tex.mipmaps.length === 8);
  const span = [0, 1, 2, 3].map(c => {
    const data = values.filter((_, i) => i % 4 === c);
    return Math.max(...data) - Math.min(...data);
  });
  assert(span.every(n => n > 50));
  details[name] = { index: skin[field], width, height, levels: tex.mipmaps.length, channelRanges: span };
}
const stream = async (key, size) => {
  const i = batch[key + 'BufferView'];
  const buffer = await parser.getDependency('bufferView', i);
  const view = parser.json.bufferViews[i];
  assert.equal(buffer.byteLength, size);
  const offset = 28 + asset.readUInt32LE(12) + (view.byteOffset || 0);
  assert.deepEqual(Buffer.from(buffer), asset.subarray(offset, offset + size));
  return buffer;
};
const data = parseMicroStrandBuffers(await stream('attachments', 16384), await stream('points', 73728));
assert.equal(batch.pointCountPerStrand, 9);
assert(data.pointCounts.every(n => n === 9));
assert.equal(data.kinds.length, 1024);
assert.equal(batch.standardCount, 256);
assert.equal(batch.ultraCount, 1024);
const populations = n => [0,1,2,3,4].map(k => data.kinds.slice(0, n).filter(i => i === k).length);
const counts = {standard: populations(256), ultra: populations(1024)};
assert.deepEqual(counts.standard, [64,32,80,64,16]);
assert.deepEqual(counts.ultra, [256,128,320,256,64]);
const skinMesh = meshes.find(m => m.material.name === 'Skin' && m.morphTargetInfluences);
assert(data.corners.every(i => i < skinMesh.geometry.attributes.position.count));
"""

# In degrees. Two values drive the head alone. A third adds roll and
# distributes the pitch and yaw between head and neck as TutorFaceDriver does.
SWEEPS = {
    "turn": [0, 20],
    "pitch": [10, 0],
    "diagonal": [8, -16],
    "neckTurn": [0, 30, 0],
    "neckNod": [17, 0, 0],
    "lookUp": [-12, 17, -3],
    "lookDown": [12, 17, 3],
    "turnPitch": [10, 23, 3.5],
    "turnTilt": [-10, 23, -3.5],
    "lookHigh": [-12, 26, -4],
    "lookLow": [12, 26, 4],
    "incline": [13, -17, 6],
}

PLAYBACK = r"""
import { decoupleZeroDeltaMorphs } from './packages/avatar-face-runtime/src/portrait/portraitBustBinder';
const reclaimed = meshes.map(m => decoupleZeroDeltaMorphs(m)).filter(r => r.reclaimed);
const reclaimBytes = reclaimed.reduce((v, m) => v + m.reclaimedBytes, 0);
const skeleton = skinMesh.skeleton;
const names = skeleton.bones.map(b => b.name);
const mixer = new T.AnimationMixer(scene);
const clips = {};
const frames = [];
const springs = parser.json.extensions.VRMC_springBone.springs.flatMap(s =>
  s.joints.slice(0, -1).map(({node}, i) => {
    const joint = scene.getObjectByName(parser.json.nodes[node].name);
    const tip = scene.getObjectByName(parser.json.nodes[s.joints[i+1].node].name);
    assert(joint && tip && tip.parent === joint);
    return {joint, tip, rest: joint.quaternion.clone(), maxMm:0};
  }));
function capture() {
  solver.step(1 / 60);
  scene.updateMatrixWorld(true);
  skeleton.update();
  assert(skeleton.boneMatrices.every(Number.isFinite));
  frames.push(skeleton.boneMatrices.slice(0, 16 * names.length));
  for (const s of springs) {
    const {joint, tip, rest} = s;
    const dist = tip.position.clone().applyQuaternion(joint.quaternion)
      .distanceTo(tip.position.clone().applyQuaternion(rest)) * 1000;
    s.maxMm = Math.max(s.maxMm, dist);
  }
}
for (const clip of animations) {
  const start = frames.length;
  const action = mixer.clipAction(clip);
  action.reset().play();
  solver.reset();
  for (let i = 0; i <= Math.round(clip.duration * 60); i++) {
    mixer.setTime(i / 60);
    capture();
  }
  clips[clip.name] = [start, frames.length];
  action.stop();
  solver.reset();
}
const {head, neck} = solver.humanoidBones;
const neutralHead = head.quaternion.clone();
const neutralNeck = neck.quaternion.clone();
const testsDegrees = __SWEEPS__;
for (const [name, [pitch, yaw, roll]] of Object.entries(testsDegrees)) {
  const start = frames.length;
  solver.reset();
  const coupled = roll !== undefined;
  const steps = coupled ? 160 : 120;
  for (let i = 0; i <= steps; i++) {
    const t = Math.sin(i * 2 * Math.PI / steps) * Math.PI / 180;
    const p = pitch * t, y = yaw * t;
    head.quaternion.copy(neutralHead).multiply(new T.Quaternion().setFromEuler(
      new T.Euler(coupled ? p * 0.7 : p, coupled ? y * 0.75 : y, (roll ?? 0) * t, 'YXZ')));
    if (coupled) neck.quaternion.copy(neutralNeck).multiply(new T.Quaternion().setFromEuler(
      new T.Euler(p * 0.3, y * 0.25, 0, 'YXZ')));
    capture();
  }
  head.quaternion.copy(neutralHead);
  neck.quaternion.copy(neutralNeck);
  clips[name] = [start, frames.length];
}
const offsets = Object.fromEntries(springs.map(s => [s.joint.name, s.maxMm]));
const report = {three: T.REVISION, details, counts, stats, reclaimBytes, clips, frames: frames.length,
  samplesPerSecond:60, testsDegrees, springMaxMm:offsets};
const header = Buffer.from(JSON.stringify({report,names}) + '\n');
process.stdout.write(Buffer.concat([header,...frames.map(f => Buffer.from(f.buffer))]));
""".replace("__SWEEPS__", json.dumps(SWEEPS))


def three_playback(memory):
    """Transcode every texture and solve the packed joint palette at 60 Hz."""
    engines = sorted((ROOT / "node_modules/.pnpm").glob("esbuild@*/node_modules/esbuild/bin/esbuild"))
    engine = engines[0] if engines else ROOT / "node_modules/.bin/esbuild"
    compiled = subprocess.run(
        [
            str(engine),
            "--bundle",
            "--format=esm",
            "--external:three",
            "--platform=node",
            "--target=node26",
            "--loader=ts",
        ],
        input=THREE_LOAD + EXTRA_DEPENDENCIES + PLAYBACK,
        check=True,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
    )
    args = [
        "node",
        "--permission",
        f"--allow-fs-read={ROOT}/node_modules/*",
        f"--allow-fs-read={ROOT}/package.json",
        "--input-type=module",
        "-e",
        compiled.stdout,
    ]
    result = subprocess.run(args, input=PACKED.read_bytes(), cwd=ROOT, stdout=subprocess.PIPE, check=True)
    header, payload = result.stdout.split(b"\n", 1)
    info = json.loads(header)
    report, names = info["report"], info["names"]
    require(memory["reclaimableMorphBytes"] == report["reclaimBytes"], "Unexpected runtime morph reclaim")
    require(memory["textures8bppMipBytes"] == report["stats"]["bytes"], "Unexpected ASTC footprint")
    palette = np.frombuffer(payload, dtype="<f4").reshape(report["frames"], len(names), 4, 4)
    save("spring_studies", palette=palette.transpose(0, 1, 3, 2), names=names)
    dump(WORK / "runtime.json", {**report, "glbSha256": sha(PACKED)})
    print(
        "Verified Three.js dependencies, reclaimed",
        report["reclaimBytes"],
        "bytes,",
        report["frames"],
        "solved frames",
    )


def _animated_stack(parts, names, frame):
    """Produce the actual weighted world positions in bounded batches."""
    points, faces, labels, joints, weights = [], [], [], [], []
    for part in parts:
        faces.append(part.faces + sum(map(len, points)))
        labels.extend([part.name] * len(part.faces))
        points.append(frame.world(part.xyz))
        for bone, w in part.weights.items():
            if np.any(w):
                joints.append((names[bone], len(points) - 1))
                weights.append(w)
    vertices = np.vstack(points)
    offsets = np.cumsum(list(map(len, points)), dtype=int)
    influences = []
    for (j, index), w in zip(joints, weights, strict=True):
        ids = np.flatnonzero(w) + offsets[index] - len(w)
        homogeneous = np.column_stack((vertices[ids], np.ones(len(ids))))
        influences.append((j, ids, homogeneous * w[w != 0, None]))

    def move(palette):
        result = np.zeros((len(palette), len(vertices), 3), dtype=np.float32)
        for j, ids, points4 in influences:
            result[:, ids] += points4 @ palette[:, j, :3].transpose(0, 2, 1)
        return result

    return vertices, np.vstack(faces), np.asarray(labels), move


def _clearance(strips, skin, threshold):
    from avatar_rig_kit._wearable_geometry import TriangleIndex

    from avatar_portrait_gnm.portrait_face import triangle_distance_squared

    # All pairs closer than the threshold have overlapping expanded AABBs.
    # Test triangle interiors, edges and corners, including thin helix folds.
    index = TriangleIndex(skin)
    smallest = float(threshold)
    intersections = 0
    for left, right in index.pairs(strips.min(1) - threshold, strips.max(1) + threshold):
        d2 = triangle_distance_squared(strips[left], skin[right])
        smallest = min(smallest, float(np.sqrt(d2.min())))
        intersections += int(np.count_nonzero(d2 <= 1e-12))
    return smallest, intersections


def _silhouette_probe():
    """Resolve the flyaways from their actual skin triangles after skinning."""
    from avatar_rig_kit.hair_card_gen.curves_groom import _ATTACHMENT, _POINT, _frames
    from mathutils import Vector

    from avatar_portrait_gnm._gnm_export import embedded_strands

    encoded = embedded_strands(PACKED)
    records = np.frombuffer(encoded.attachments, _ATTACHMENT)
    records = records[records["kind"] == 4]
    points = np.frombuffer(encoded.points, _POINT)
    local = points["xyz"][records["first"][:, None] + np.arange(9)] / 65536
    require(len(records) == 64, "Missing silhouette micro-strands")

    def probe(head, tree=None):
        anchor, axes = _frames(head, records)
        paths = anchor[:, None] + local @ axes
        if tree is None:
            return paths
        contacts = 0
        for path in paths.tolist():
            a = Vector(path[0])
            for i, point in enumerate(path[1:]):
                b = Vector(point)
                d = b - a
                length = d.length
                d.normalize()
                # Ignore the follicle's intentional contact with its triangle.
                skip = 2e-6 if i == 0 else 0
                if tree.ray_cast(a + d * skip, d, length - skip)[0] is not None:
                    contacts += 1
                    break
                a = b
        return contacts

    return probe


def _seam_probe(points, faces, labels):
    """Weld only matching bind positions to classify adjacent faces.

    Keep the posed vertices separate. The gap measurement must see both
    sides of every skin or cloth join, even at the center-back UV split.
    """
    from itertools import combinations

    from mathutils.bvhtree import BVHTree

    _, ids = np.unique(points.astype(np.float32), axis=0, return_inverse=True)
    ids = ids.ravel()
    groups = {key: faces[labels == key] for key in np.unique(labels).tolist()}
    links = list(combinations(groups, 2))
    adjacent = {key: [set(f) for f in ids[tris]] for key, tris in groups.items()}
    vertices = {key: {ids[i]: i for i in np.unique(tris)} for key, tris in groups.items()}
    triangles = {key: tris.tolist() for key, tris in groups.items()}
    pairs = [
        (vertices[left][i], vertices[right][i])
        for left, right in links
        for i in vertices[left].keys() & vertices[right].keys()
    ]
    require(bool(pairs), "Missing neck or hem seams")
    a, b = np.array(pairs).T

    def check(x):
        gap = np.linalg.norm(x[a] - x[b], axis=1).max()
        positions = x.tolist()
        trees = {
            key: BVHTree.FromPolygons(positions, tris, all_triangles=True) for key, tris in triangles.items()
        }
        hits = sum(
            adjacent[left][i].isdisjoint(adjacent[right][j])
            for left, right in links
            for i, j in trees[left].overlap(trees[right])
        )
        return float(gap * 1000), hits

    return check


def groom_studies(parts, *, stride=1, expressions=()):
    """Compare solve-space triangles with head, ears, neck, hem and garment."""
    from mathutils.bvhtree import BVHTree

    from avatar_portrait_gnm._gnm_hair import fitted_scalp
    from avatar_portrait_gnm._gnm_io import EYE_ANCHOR, Frame, cache, record
    from avatar_portrait_gnm.portrait_face import deform

    studies = cache("spring_studies")
    playback = record("runtime")
    require(playback["glbSha256"] == sha(PACKED), "Stale playback cache")
    palette = studies["palette"]
    names = {name: i for i, name in enumerate(studies["names"])}
    frame = Frame()
    hair = [p for p in parts if p.material.startswith("Hair")]
    by_name = {p.name: p for p in parts}
    blockers = [by_name[name] for name in ("Head", "Neck", "Collar", "Body_Bust")]
    h, hf, _, move_hair = _animated_stack(hair, names, frame)
    b, bf, labels, move_body = _animated_stack(blockers, names, frame)
    head = labels == "Head"
    # A triangle may sit entirely below the follicle bed without touching
    # the skin mesh. Test signed distance to the fitted surface as well.
    vertices = h[h[:, 1] >= EYE_ANCHOR[1]] - EYE_ANCHOR
    skin, normal = fitted_scalp().project(vertices)
    signed = ((vertices - skin) * normal).sum(1) * 1000
    crown = (h[hf, 1] >= EYE_ANCHOR[1]).any(1)
    distance, hits = _clearance(h[hf[crown]] * 1000, b[bf[head]] * 1000, 2.0)
    clearance, all_hits = _clearance(h[hf] * 1000, b[bf] * 1000, 2.0)
    projected = []
    for p in hair:
        a, c, d = p.xyz[p.faces].transpose(1, 0, 2)
        projected.extend((np.cross(c - a, d - a) * p.normal[p.faces].mean(1)).sum(1))
    report = {
        "hairTriangles": len(hf),
        "crownTriangles": int(crown.sum()),
        "crownVertices": len(vertices),
        "minScalpClearanceMm": float(signed.min()),
        "buriedCrownVertices": int((signed < 0).sum()),
        "minCrownClearanceMm": distance,
        "buriedCrownTriangles": hits,
        "minStaticClearanceMm": clearance,
        "staticIntersections": all_hits,
        "invertedCardTriangles": int((np.asarray(projected) <= 0).sum()),
        "frames": 0,
        "intersections": 0,
        "clips": {},
    }
    print("Static", report, flush=True)
    hair_tri, body_tri = hf.tolist(), bf.tolist()

    def tree(p, tri):
        return BVHTree.FromPolygons(p.tolist(), tri, all_triangles=True)

    probe = _silhouette_probe()
    check_seams = _seam_probe(b, bf, labels)
    report["garmentIntersections"] = 0
    report["maxSeamGapMm"] = 0.0
    report["shoulderFlyaways"] = int((probe(b)[:, -1, 1] < EYE_ANCHOR[1] - 0.135).sum())
    report["flyawayIntersections"] = 0
    report["expressionPoses"] = 0
    report["expressionIntersections"] = 0
    report["combinedFrames"] = 0
    report["combinedIntersections"] = 0
    report["combinedFlyawayIntersections"] = 0
    report["extremePoses"] = 0
    report["extremeIntersections"] = 0
    static = tree(h, hair_tri)
    face_tri = blockers[0].faces.tolist()
    expressions = tuple(expressions)
    offsets = []
    for expression in expressions:
        skin = frame.world(deform(blockers[0], expression))
        surface = tree(skin, face_tri)
        report["expressionIntersections"] += len(static.overlap(surface))
        report["flyawayIntersections"] += probe(skin, surface)
        report["expressionPoses"] += 1
        offsets.append((skin - b[: len(skin)]).astype(np.float32))
    # A jaw target can be clear at rest yet reach a swinging lock. Repeat
    # the expression set across the actual solved palettes, including the
    # turn and nod extrema. Transform morph deltas as vectors (w = 0).
    weights = [(names[k], v[:, None]) for k, v in blockers[0].weights.items() if np.any(v)]

    def posed_body(vertices, bones, delta):
        points = vertices.copy()
        for joint, weight in weights:
            points[: len(delta)] += (delta @ bones[joint, :3, :3].T) * weight
        return points

    for clip, (first, end) in playback["clips"].items():
        tests = list(range(first, end, stride))
        # Both peaks of each sine sweep are at odd quarter cycles. At
        # those frames check the full expression set, including jawLeft
        # and jawRight at maximum displacement in either direction.
        peaks = set()
        if clip in playback["testsDegrees"]:
            peaks = {first + round(f * (end - first - 1)) for f in (0.25, 0.75)}
        counts = {p.name: 0 for p in blockers}
        flyaways = 0
        crossings = 0
        struck = set()
        for start in range(0, len(tests), 32):
            ids = tests[start : start + 32]
            pose = palette[ids]
            for step, bones, x, y in zip(ids, pose, move_hair(pose), move_body(pose), strict=True):
                gap, contacts = check_seams(y)
                report["maxSeamGapMm"] = max(report["maxSeamGapMm"], gap)
                crossings += contacts
                body_tree = tree(y, body_tri)
                flyaways += probe(y, body_tree)
                hair_tree = tree(x, hair_tri)
                for i, j in hair_tree.overlap(body_tree):
                    counts[str(labels[j])] += 1
                    struck.add(i)
                if step in peaks:
                    for delta in offsets:
                        surface = tree(posed_body(y, bones, delta), body_tri)
                        report["extremePoses"] += 1
                        report["extremeIntersections"] += len(hair_tree.overlap(surface))
                if offsets:
                    posed = posed_body(y, bones, offsets[step % len(offsets)])
                    combined = tree(posed, body_tri)
                    hits = hair_tree.overlap(combined)
                    report["combinedFrames"] += 1
                    report["combinedIntersections"] += len(hits)
                    report["combinedFlyawayIntersections"] += probe(posed, combined)
                    if hits:
                        print(clip, step, expressions[step % len(offsets)], hits[:3], flush=True)
        if struck:
            q = (h[hf[sorted(struck)]].mean(1) - EYE_ANCHOR) * 1000
            print(
                clip,
                counts,
                len(struck),
                np.round([q.min(0), q.max(0)], 1).tolist(),
                sorted(struck)[:8],
                flush=True,
            )
        report["clips"][clip] = {
            "frames": len(tests),
            "intersections": counts,
            "flyaways": flyaways,
            "garmentIntersections": crossings,
        }
        report["garmentIntersections"] += crossings
        report["flyawayIntersections"] += flyaways
        report["frames"] += len(tests)
        report["intersections"] += sum(counts.values())
    print("Dynamic", report["frames"], "frames,", report["intersections"], "hits", flush=True)
    print(
        "Combined", report["combinedFrames"], "frames,", report["combinedIntersections"], "hits", flush=True
    )
    print(
        "Expressions",
        report["expressionPoses"],
        report["expressionIntersections"],
        "hits,",
        report["flyawayIntersections"],
        "flyaway contacts",
        flush=True,
    )
    return report
