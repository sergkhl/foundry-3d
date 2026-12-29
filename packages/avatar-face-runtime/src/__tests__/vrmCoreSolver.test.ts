import { describe, expect, it } from 'vitest';
import { Bone, Group, Object3D, Quaternion, Vector3 } from 'three/webgpu';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import rig from '../../../../contracts/humanoid-rig-v1.schema.json' with { type: 'json' };
import {
  computeConedLookAt, DEFAULT_CONED_LOOK_AT_OPTIONS, extractRollTwist, findHumanoidBone,
  resolveHumanoidBone, VRM_CORE_BONES, VrmCoreSolver,
} from '../index.ts';

const x = new Vector3(1, 0, 0), y = new Vector3(0, 1, 0), z = new Vector3(0, 0, 1);
const rotate = (axis: Vector3, angle: number) => new Quaternion().setFromAxisAngle(axis, angle);
const world = (object: Object3D) => object.getWorldPosition(new Vector3());

describe('VRM core reader and roll constraints', () => {
  it('reads a real GLTFLoader parser and all four procedural twists out of scene order', async () => {
    const twists = rig['x-canonical-bones'].defaultTwist4;
    const names = [...new Set(twists.flatMap(t => [t.parent, t.source, t.name]))];
    const index = (name: string) => names.indexOf(name);
    const bones = names.filter(name => !name.endsWith('Twist'));
    const nodes = names.map(name => {
      const t = twists.find(t => t.name === name);
      if (t) return {
        name, extensions: { VRMC_node_constraint: { specVersion: '1.0',
          constraint: { roll: { source: index(t.source), rollAxis: t.rollAxis, weight: t.weight } } } },
      };
      return { name, children: twists.filter(t => t.parent === name).map(t => index(t.name)) };
    });
    const humanBones = Object.fromEntries(bones.map(name => [name, { node: index(name) }]));
    const gltf = await new GLTFLoader().parseAsync(JSON.stringify({
      asset: { version: '2.0' }, nodes, scenes: [{ nodes: bones.map(index).reverse() }], scene: 0,
      extensionsUsed: ['VRMC_vrm', 'VRMC_node_constraint'],
      extensions: { VRMC_vrm: { specVersion: '1.0', humanoid: { humanBones } } },
    }), '');
    const solver = new VrmCoreSolver(gltf);
    for (const [i, t] of twists.entries()) {
      const swing = rotate(y, (i + 1) * 0.33);
      const twist = rotate(x, (i + 1) * 0.2);
      solver.humanoidBones[t.source]!.quaternion.copy(swing.multiply(twist));
    }
    solver.step(0);
    for (const [i, t] of twists.entries()) {
      const q = gltf.scene.getObjectByName(t.name)!.quaternion;
      expect(q.angleTo(rotate(x, (i + 1) * 0.1))).toBeLessThan(1e-6);
    }
  });

  it('removes swing around non-X axes and handles the undefined 180 degree swing', () => {
    expect(extractRollTwist(rotate(x, 1.3).multiply(rotate(y, -0.7)), 'Y')
      .angleTo(rotate(y, -0.7))).toBeLessThan(1e-6);
    expect(extractRollTwist(rotate(y, 0.4).multiply(rotate(z, 1.2)), 'Z')
      .angleTo(rotate(z, 1.2))).toBeLessThan(1e-6);
    expect(extractRollTwist(rotate(z, Math.PI), 'X').toArray()).toEqual([0, 0, 0, 1]);
  });

  it('uses the source and destination rest frames, and evaluates dependent twists once per tick', () => {
    const scene = new Group(), source = new Bone(), twist = new Bone(), dependent = new Bone();
    scene.add(dependent, twist, source);
    const rest = rotate(z, Math.PI / 2);
    twist.quaternion.copy(rest);
    source.quaternion.copy(rotate(x, -0.65));
    source.userData.gltfNodeIndex = 10;
    twist.userData.gltfNodeIndex = 15;
    dependent.userData.gltfNodeIndex = 3;
    const roll = (source: number, rollAxis: string) => ({
      VRMC_node_constraint: { constraint: { roll: { source, rollAxis, weight: 0.5 } } },
    });
    twist.userData.gltfExtensions = roll(10, 'X');
    dependent.userData.gltfExtensions = roll(15, 'Y');
    scene.userData.gltfExtensions = { VRMC_vrm: { humanoid: { humanBones: { leftHand: { node: 10 } } } } };
    const solver = new VrmCoreSolver(scene);
    expect(solver.humanoidBones.leftHand).toBe(source);
    source.quaternion.premultiply(rotate(y, 1.1));
    solver.step(1 / 60);
    expect(twist.quaternion.angleTo(rest.clone().multiply(rotate(x, 0.55)))).toBeLessThan(1e-6);
    expect(dependent.quaternion.angleTo(rotate(y, 0.275))).toBeLessThan(1e-6);
    solver.step(1 / 60);
    expect(dependent.quaternion.angleTo(rotate(y, 0.275))).toBeLessThan(1e-6);
    source.userData.gltfExtensions = roll(3, 'Y');
    expect(() => new VrmCoreSolver(scene)).toThrow(/Cyclic/);
  });

  it('covers all canonical humanoid names in VRM_CORE_BONES', () => {
    expect(VRM_CORE_BONES).toContain('leftThumbMetacarpal');
    expect(VRM_CORE_BONES).toContain('rightLittleDistal');
    expect(VRM_CORE_BONES).toContain('leftLowerArm');
    expect(new Set(VRM_CORE_BONES)).toEqual(
      new Set(['root', 'jaw', ...rig['x-canonical-bones'].core54]),
    );
  });
});

type Shape = {
  sphere?: { offset: number[]; radius: number };
  capsule?: { offset: number[]; tail: number[]; radius: number };
};
function spring(options: { shape?: Shape; gravity?: number; center?: number; hz?: number; drag?: number } = {}) {
  const scene = new Group(), anchor = new Object3D(), bone = new Bone(), tip = new Bone(), end = new Bone();
  const obstacle = new Object3D();
  scene.add(anchor, obstacle);
  anchor.add(bone);
  bone.add(tip);
  tip.add(end);
  tip.position.y = -1;
  end.position.y = -0.6;
  const forces = {
    gravityDir: [1, 0, 0], gravityPower: options.gravity ?? 0, stiffness: 0.8,
    dragForce: options.drag ?? 0.18, hitRadius: 0.05,
  };
  const extension = {
    colliders: options.shape ? [{ node: 4, shape: options.shape }] : [],
    colliderGroups: options.shape ? [{ colliders: [0] }] : [],
    springs: [{
      joints: [{ node: 1, ...forces }, { node: 2, ...forces }, { node: 3 }],
      center: options.center, colliderGroups: options.shape ? [0] : [],
    }],
  };
  const solver = new VrmCoreSolver({
    scene, nodes: [anchor, bone, tip, end, obstacle], userData: { gltfExtensions: { VRMC_springBone: extension } },
  }, { fixedHz: options.hz });
  return { scene, anchor, bone, tip, end, solver, obstacle };
}

describe('VRMC_springBone Verlet chains', () => {
  it('pushes a tip exactly on a sphere center out and preserves both lengths', () => {
    const s = spring({ shape: { sphere: { offset: [0, -1, 0], radius: 0.2 } } });
    s.solver.step(1 / 60);
    expect(world(s.tip).distanceTo(new Vector3(0, -1, 0))).toBeCloseTo(0.25, 6);
    expect(world(s.tip).distanceTo(world(s.bone))).toBeCloseTo(1, 7);
    expect(world(s.end).distanceTo(world(s.tip))).toBeCloseTo(0.6, 7);
  });

  it('resolves a transformed capsule side and a degenerate endpoint without NaNs', () => {
    const s = spring({ shape: { capsule: { offset: [-0.5, 0, 0], tail: [0.5, 0, 0], radius: 0.25 } } });
    s.obstacle.position.set(0, -1, 0.1);
    s.obstacle.rotation.y = Math.PI / 2;
    s.solver.step(1 / 60);
    const p = world(s.tip);
    expect(Math.hypot(p.x, p.y + 1)).toBeCloseTo(0.3, 6);
    expect(p.length()).toBeCloseTo(1, 7);
    const d = spring({ shape: { capsule: { offset: [0, -1, 0], tail: [0, -1, 0], radius: 0.15 } } });
    d.solver.step(1 / 60);
    expect(world(d.tip).distanceTo(new Vector3(0, -1, 0))).toBeCloseTo(0.2, 6);
  });

  it('separates angled capsule sides and caps while preserving the fixed segment length', () => {
    let seed = 1;
    const next = () => ((seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 2 ** 32);
    const vector = () => new Vector3(next() - 0.5, next() - 0.5, next() - 0.5).normalize();
    for (let i = 0; i < 64; i++) {
      const radius = 0.05 + next() * 0.6;
      const axis = vector();
      const contact = new Vector3(0, -1, 0).addScaledVector(vector(), radius * next());
      const a = contact.clone().addScaledVector(axis, -next());
      const b = contact.clone().addScaledVector(axis, next());
      const s = spring({ shape: { capsule: { offset: a.toArray(), tail: b.toArray(), radius } } });
      s.solver.step(1 / 60);
      const p = world(s.tip);
      const t = p.clone().sub(a).dot(axis);
      const closest = a.clone().addScaledVector(axis, Math.max(0, Math.min(t, a.distanceTo(b))));
      expect(p.length()).toBeCloseTo(1, 7);
      expect(p.distanceTo(closest)).toBeGreaterThanOrEqual(radius + 0.05 - 1e-6);
    }
  });

  it('substeps consistently at 60 and 90 Hz, clamps pauses and damps the chain', () => {
    for (const hz of [60, 90]) {
      const a = spring({ gravity: 1, hz }), b = spring({ gravity: 1, hz });
      a.solver.step(0.5 / hz);
      expect(world(a.tip).x).toBe(0);
      a.solver.step(0.5 / hz);
      expect(world(a.tip).x).toBeGreaterThan(0);
      a.solver.step(40);
      for (let i = 0; i <= hz / 10; i++) b.solver.step(1 / hz);
      expect(a.bone.quaternion.toArray()).toEqual(b.bone.quaternion.toArray());
      expect(a.tip.quaternion.toArray()).toEqual(b.tip.quaternion.toArray());
      const drag = spring({ gravity: 1, drag: 1, hz });
      drag.solver.step(0.1);
      expect(world(a.tip).x).toBeGreaterThan(world(drag.tip).x);
    }
  });

  it('uses center-relative inertia during a large root translation', () => {
    const centered = spring({ center: 0 });
    const free = spring();
    for (const { anchor, solver } of [centered, free]) {
      anchor.position.x = 2;
      solver.step(1 / 60);
    }
    expect(centered.bone.quaternion.angleTo(new Quaternion())).toBeCloseTo(0, 6);
    expect(free.bone.quaternion.angleTo(new Quaternion())).toBeGreaterThan(0.1);
  });

  it('scrubs identically after live play, forward and backward seeks, including fractional time', () => {
    const { solver, anchor, bone, tip, end } = spring({ gravity: 0.17, hz: 90,
      shape: { sphere: { offset: [0, -1, 0], radius: 0.11 } } });
    const pose = (t: number) => {
      anchor.position.set(Math.sin(t * 6) / 2, 0, Math.cos(2 * t) / 5);
      anchor.rotation.z = Math.cos(t * 3) * 0.3;
    };
    function at(t: number) {
      solver.evaluateAtTime(t, pose);
      return [...bone.quaternion.toArray(), ...tip.quaternion.toArray(), ...world(end).toArray()];
    }
    const a = at(0.742);
    at(1.883);
    at(0.19);
    anchor.scale.setScalar(2);
    solver.step(0.1);
    expect(at(0.742)).toEqual(a);
    expect(at(0.742)).toEqual(a);
    expect(at(0.747)).not.toEqual(a);
    expect(anchor.position.x).toBeCloseTo(Math.sin(0.747 * 6) / 2);
    expect(() => at(Infinity)).toThrow(RangeError);
  });

  it('registers and unregisters mounted hair spring chains directly on VrmCoreSolver', () => {
    const scene = new Group(), head = new Bone(), root = new Bone(), tip = new Bone();
    head.name = 'head';
    scene.add(head);
    const solver = new VrmCoreSolver({
      scene, nodes: [head], userData: { gltfExtensions: { VRMC_vrm: { humanoid: { humanBones: { head: { node: 0 } } } } } },
    });
    const staticGroom = new Group();
    expect(solver.registerHairSprings(staticGroom, head)).toBeUndefined();

    // Reparent spring bones onto head while keeping VRMC_springBone on the loaded groom source.
    head.add(root);
    root.add(tip);
    tip.position.set(0, -0.08, 0);
    root.userData.gltfNodeIndex = 1;
    tip.userData.gltfNodeIndex = 2;
    const groom = new Group();
    groom.userData.gltfExtensions = {
      VRMC_springBone: {
        springs: [{ joints: [{ node: 1, gravityDir: [1, 0, 0], gravityPower: 0.4 }, { node: 2 }] }],
      },
    };
    const unregister = solver.registerHairSprings(groom, head);
    expect(unregister).toBeTypeOf('function');
    solver.step(0.1);
    expect(root.quaternion.angleTo(new Quaternion())).toBeGreaterThan(0.01);
    unregister!();
    expect(root.quaternion.angleTo(new Quaternion())).toBeLessThan(1e-7);
    solver.step(0.1);
    expect(root.quaternion.angleTo(new Quaternion())).toBeLessThan(1e-7);
  });
});

describe('resolveHumanoidBone and computeConedLookAt', () => {
  it('resolves canonical VRM-Core humanoid names and rejects legacy Mixamo or PascalCase aliases', () => {
    expect(resolveHumanoidBone('hips')).toBe('hips');
    expect(resolveHumanoidBone('chest')).toBe('chest');
    expect(resolveHumanoidBone('upperChest')).toBe('upperChest');
    expect(resolveHumanoidBone('leftLittleIntermediate')).toBe('leftLittleIntermediate');
    expect(resolveHumanoidBone('rightLowerArm')).toBe('rightLowerArm');
    expect(resolveHumanoidBone('Hips')).toBeUndefined();
    expect(resolveHumanoidBone('Spine1')).toBeUndefined();
    expect(resolveHumanoidBone('mixamorig:Hips')).toBeUndefined();
    expect(resolveHumanoidBone('mixamorig_Hips')).toBeUndefined();
    expect(resolveHumanoidBone('mixamorig1:RightForeArm')).toBeUndefined();
    expect(resolveHumanoidBone('Hair_Strand_01')).toBeUndefined();

    const bones = new Map<string, Bone>([
      ['chest', new Bone()],
      ['leftHand', new Bone()],
    ]);
    expect(findHumanoidBone(bones, 'chest')).toBe(bones.get('chest'));
    expect(findHumanoidBone(bones, 'leftHand')).toBe(bones.get('leftHand'));
    expect(findHumanoidBone(bones, 'Spine1')).toBeUndefined();
    expect(findHumanoidBone(bones, 'mixamorig:Spine1')).toBeUndefined();
    expect(findHumanoidBone(bones, 'nonexistent')).toBeUndefined();
  });

  it('clamps look-at smoothly inside 60 deg, Hermite-fades across 60..80 deg, and hits zero without rear discontinuity', () => {
    const deg = Math.PI / 180;
    expect(DEFAULT_CONED_LOOK_AT_OPTIONS.maxYawRad).toBeCloseTo(42 * deg, 8);
    expect(DEFAULT_CONED_LOOK_AT_OPTIONS.maxPitchRad).toBeCloseTo(22 * deg, 8);
    expect(DEFAULT_CONED_LOOK_AT_OPTIONS.coneFullRad).toBeCloseTo(60 * deg, 8);
    expect(DEFAULT_CONED_LOOK_AT_OPTIONS.coneFadeRad).toBeCloseTo(80 * deg, 8);

    expect(computeConedLookAt({ x: 0, y: 0, z: 0 })).toEqual({ yaw: 0, pitch: 0, weight: 0 });
    const ahead = computeConedLookAt({ x: 0, y: 0, z: 1 });
    expect(ahead.weight).toBe(1);
    expect(ahead.yaw).toBeCloseTo(0, 8);
    expect(ahead.pitch).toBeCloseTo(0, 8);

    // Inside full cone (30 deg right, 10 deg up) -> exact unclamped angles, weight 1.
    const mild = computeConedLookAt({ x: Math.sin(30 * deg), y: 0, z: Math.cos(30 * deg) });
    expect(mild.weight).toBe(1);
    expect(mild.yaw).toBeCloseTo(30 * deg, 6);

    // Inside 60 deg cone but beyond maxYaw (55 deg) -> clamped to 42 deg with weight 1.
    const clamped = computeConedLookAt({ x: Math.sin(55 * deg), y: 0, z: Math.cos(55 * deg) });
    expect(clamped.weight).toBe(1);
    expect(clamped.yaw).toBeCloseTo(42 * deg, 6);

    // Steep pitch inside 60 deg cone (45 deg up) -> clamped to -22 deg with weight 1.
    const up = computeConedLookAt({ x: 0, y: 1, z: 1 });
    expect(up.weight).toBe(1);
    expect(up.pitch).toBeCloseTo(-22 * deg, 6);

    // Midpoint of Hermite fade (70 deg) -> weight = 0.5, yaw = 21 deg.
    const mid = computeConedLookAt({ x: Math.sin(70 * deg), y: 0, z: Math.cos(70 * deg) });
    expect(mid.weight).toBeCloseTo(0.5, 6);
    expect(mid.yaw).toBeCloseTo(21 * deg, 6);

    // Smooth monotonic decay across 60..80 deg.
    let prev = 1;
    for (let a = 60; a <= 80; a += 2) {
      const r = computeConedLookAt({ x: Math.sin(a * deg), y: 0, z: Math.cos(a * deg) });
      expect(r.weight).toBeLessThanOrEqual(prev + 1e-12);
      prev = r.weight;
    }
    expect(prev).toBe(0);

    // Behind 80 deg and across +-180 deg -> exact zero, zero discontinuity.
    const rearPos = computeConedLookAt({ x: 0.001, y: 0.1, z: -1 });
    const rearNeg = computeConedLookAt({ x: -0.001, y: 0.1, z: -1 });
    expect(rearPos).toEqual({ yaw: 0, pitch: 0, weight: 0 });
    expect(rearNeg).toEqual({ yaw: 0, pitch: 0, weight: 0 });
  });
});

function limitedSpring(options: {
  limit: Record<string, unknown>;
  tipDir?: [number, number, number];
  gravityDir?: [number, number, number];
  gravityPower?: number;
  stiffness?: number;
  dragForce?: number;
}) {
  const scene = new Group(), anchor = new Object3D(), bone = new Bone(), tip = new Bone();
  scene.add(anchor);
  anchor.add(bone);
  bone.add(tip);
  const [tx, ty, tz] = options.tipDir ?? [0, -1, 0];
  tip.position.set(tx, ty, tz);
  const solver = new VrmCoreSolver({
    scene,
    nodes: [anchor, bone, tip],
    userData: {
      gltfExtensions: {
        VRMC_springBone: {
          springs: [{
            joints: [
              {
                node: 1,
                stiffness: options.stiffness ?? 0.2,
                dragForce: options.dragForce ?? 0.1,
                gravityDir: options.gravityDir ?? [1, 0, 0],
                gravityPower: options.gravityPower ?? 25,
                extensions: {
                  VRMC_springBone_limit: { specVersion: '1.0', limit: options.limit },
                },
              },
              { node: 2 },
            ],
          }],
        },
      },
    },
  });
  return { scene, anchor, bone, tip, solver };
}

describe('VRMC_springBone_limit (Cone, Hinge, Spherical)', () => {
  it('clamps cone limits around bone rest axis, supports rotated frames, and stabilizes rapid 180 deg turns', () => {
    const maxAngle = 0.35;
    const s = limitedSpring({ limit: { cone: { angle: maxAngle } }, gravityDir: [1, 0.3, 0.4], gravityPower: 40 });
    for (let i = 0; i < 60; i++) s.solver.step(1 / 60);
    const restDown = new Vector3(0, -1, 0);
    const dir = world(s.tip).sub(world(s.bone));
    expect(dir.length()).toBeCloseTo(1, 6);
    expect(dir.angleTo(restDown)).toBeLessThanOrEqual(maxAngle + 1e-5);
    expect(dir.angleTo(restDown)).toBeGreaterThan(maxAngle - 0.01);

    // Zero cone angle locks bone strictly to rest axis.
    const locked = limitedSpring({ limit: { cone: { angle: 0 } }, gravityDir: [1, 0, 0], gravityPower: 50 });
    for (let i = 0; i < 20; i++) locked.solver.step(1 / 60);
    expect(world(locked.tip).sub(world(locked.bone)).angleTo(restDown)).toBeLessThan(1e-6);

    // Rotated cone frame tilts allowed cone axis cleanly off rest.
    const tilt = rotate(z, 0.5);
    const tilted = limitedSpring({
      limit: { cone: { angle: 0.1, rotation: tilt.toArray() as [number, number, number, number] } },
      tipDir: [0, 1, 0],
      gravityDir: [0, 1, 0],
      gravityPower: 20,
    });
    for (let i = 0; i < 30; i++) tilted.solver.step(1 / 60);
    const expectedCenter = new Vector3(0, 1, 0).applyQuaternion(tilt);
    expect(world(tilted.tip).sub(world(tilted.bone)).angleTo(expectedCenter)).toBeLessThanOrEqual(0.1 + 1e-5);

    // Rapid 180-deg head turn: direction stays inside cone in anchor's local frame without runaway velocity.
    const turn = limitedSpring({ limit: { cone: { angle: 0.4 } }, gravityPower: 0, dragForce: 0.05 });
    for (let i = 0; i < 60; i++) {
      turn.anchor.rotation.y = i < 10 ? (i / 10) * Math.PI : Math.PI;
      turn.solver.step(1 / 60);
      const localTip = turn.anchor.worldToLocal(world(turn.tip)).normalize();
      expect(localTip.angleTo(restDown)).toBeLessThanOrEqual(0.4 + 1e-5);
      expect(Number.isFinite(localTip.x + localTip.y + localTip.z)).toBe(true);
    }
  });

  it('constrains hinge limits strictly to 1 DOF in the hinge plane including rotated frames', () => {
    const maxAngle = 0.45;
    const h = limitedSpring({
      limit: { hinge: { angle: maxAngle } },
      tipDir: [0, 1, 0],
      gravityDir: [1, 0, 1.5],
      gravityPower: 35,
    });
    for (let i = 0; i < 45; i++) h.solver.step(1 / 60);
    const d = world(h.tip).sub(world(h.bone));
    expect(d.length()).toBeCloseTo(1, 6);
    expect(Math.abs(d.z)).toBeLessThan(1e-5);
    expect(Math.abs(Math.atan2(d.x, d.y))).toBeLessThanOrEqual(maxAngle + 1e-5);
    expect(Math.atan2(d.x, d.y)).toBeCloseTo(maxAngle, 3);

    // Rotate hinge plane by 90 deg around Y -> now swings purely in YZ (x == 0).
    const rotY = rotate(y, Math.PI / 2);
    const rotated = limitedSpring({
      limit: { hinge: { angle: 0.4, rotation: rotY.toArray() as [number, number, number, number] } },
      tipDir: [0, 1, 0],
      gravityDir: [1.5, 0, -1],
      gravityPower: 35,
    });
    for (let i = 0; i < 45; i++) rotated.solver.step(1 / 60);
    const rd = world(rotated.tip).sub(world(rotated.bone));
    expect(Math.abs(rd.x)).toBeLessThan(1e-5);
    expect(Math.abs(Math.atan2(-rd.z, rd.y))).toBeLessThanOrEqual(0.4 + 1e-5);
  });

  it('enforces asymmetric spherical pitch/yaw bounds, rotated frames, and deterministic evaluateAtTime scrubbing', () => {
    const pitchMin = -0.15, pitchMax = 0.55;
    const yawMin = -0.25, yawMax = 0.35;
    const sph = limitedSpring({
      limit: { spherical: { pitch: [pitchMin, pitchMax], yaw: [yawMin, yawMax] } },
      tipDir: [0, 1, 0],
      gravityDir: [1, -0.5, 1],
      gravityPower: 40,
    });
    for (let i = 0; i < 60; i++) sph.solver.step(1 / 60);
    const d = world(sph.tip).sub(world(sph.bone)).normalize();
    const pitch = Math.atan2(d.z, d.y);
    const yaw = Math.atan2(d.x, Math.hypot(d.y, d.z));
    expect(pitch).toBeGreaterThanOrEqual(pitchMin - 1e-5);
    expect(pitch).toBeLessThanOrEqual(pitchMax + 1e-5);
    expect(yaw).toBeGreaterThanOrEqual(yawMin - 1e-5);
    expect(yaw).toBeLessThanOrEqual(yawMax + 1e-5);

    // Opposite gravity hits the negative asymmetric bounds cleanly.
    const sphNeg = limitedSpring({
      limit: { spherical: { pitch: [pitchMin, pitchMax], yaw: [yawMin, yawMax] } },
      tipDir: [0, 1, 0],
      gravityDir: [-1, -0.2, -1],
      gravityPower: 40,
    });
    for (let i = 0; i < 60; i++) sphNeg.solver.step(1 / 60);
    const dn = world(sphNeg.tip).sub(world(sphNeg.bone)).normalize();
    expect(Math.atan2(dn.z, dn.y)).toBeGreaterThanOrEqual(pitchMin - 1e-5);
    expect(Math.atan2(dn.x, Math.hypot(dn.y, dn.z))).toBeGreaterThanOrEqual(yawMin - 1e-5);

    // Deterministic evaluateAtTime across rapid 180-deg turns with spherical limits.
    const pose = (t: number) => {
      sph.anchor.rotation.y = Math.sin(t * 9) * Math.PI;
      sph.anchor.position.x = Math.cos(t * 5) * 0.4;
    };
    const sample = (t: number) => {
      sph.solver.evaluateAtTime(t, pose);
      return [...sph.bone.quaternion.toArray(), ...world(sph.tip).toArray()];
    };
    const first = sample(0.613);
    sample(1.42);
    sample(0.08);
    expect(sample(0.613)).toEqual(first);

    // Strict validation of invalid VRMC_springBone_limit definitions.
    expect(() => limitedSpring({ limit: { cone: { angle: 4 } } })).toThrow(RangeError);
    expect(() => limitedSpring({ limit: { hinge: { angle: -0.1 } } })).toThrow(RangeError);
    expect(() => limitedSpring({ limit: { spherical: { pitch: [0.5, 0.2], yaw: [-0.2, 0.2] } } })).toThrow(RangeError);
    expect(() => limitedSpring({ limit: { cone: { angle: 0.3, rotation: [0, 0, 0, 0] } } })).toThrow(RangeError);
  });
});
