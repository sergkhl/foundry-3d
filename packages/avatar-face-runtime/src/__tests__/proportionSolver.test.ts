import { describe, expect, it, vi } from 'vitest';
import {
  Bone, BufferGeometry, Float32BufferAttribute, Group, Matrix4, Object3D, Quaternion, Skeleton, SkinnedMesh,
  Uint16BufferAttribute, Vector3,
} from 'three/webgpu';
import schema from '../../../../contracts/avatar-recipe.schema.json' with { type: 'json' };
import {
  BODY_BONE_BOUNDS, CANONICAL_AVATAR_ARCHETYPE, CANONICAL_HAIRSTYLE_IDS, CANONICAL_TRAIT_IDS,
  DEFAULT_AVATAR_RECIPE, DEFAULT_BODY_BONES, DEFAULT_PROPORTIONS, MODULAR_BODY_TRAIT_IDS,
  MODULAR_TRAIT_IDS, PROPORTION_BOUNDS, isCanonicalHairstyleId,
  parseAvatarRecipe, parseAvatarRecipeOrDefault, sanitizeBodyBones, sanitizeProportions,
  type AvatarRecipe,
} from '../avatarRecipe.ts';
import { createAvatarMaterial } from '../avatarMaterialTsl.ts';
import { AvatarHairMaterial } from '../hairMaterialTsl.ts';
import { AvatarProportionSolver } from '../proportionSolver.ts';
import {
  AvatarTraitApplier, CANONICAL_F3DT_SOCKETS, commitBakeTraits, parseTraitBasis, serializeTraitBasis,
  type AvatarTraitBasis, type AvatarTraitEntry,
} from '../traitBasis.ts';
import { VrmCoreSolver } from '../vrmCoreSolver.ts';

const sampleRecipe = {
  schemaVersion: '1.0.0' as const, baseArchetype: 'hero_tripo_p2' as const, heroAssetId: 'protagonist-human',
  displayName: 'Explorer', shaderMode: 'cel' as const, celStrength: 0.7,
  proportions: { cartoon01: 0.55, heightM: 1.74, gender: 0.5, age: 0.32, muscle: 0.45, weight: 0.45 },
  palette: {
    skinHex: '#e6be9e', hairHex: '#2f2926', irisHex: '#4e9eb9', irisRimHex: '#1C3B4A',
    suitPrimaryHex: '#24313f', suitAccentHex: '#e5c37a', metalTrimHex: '#9aa8b4',
  },
  wearables: { hair: 'hair_textured_crop' as const, undersuit: 'undersuit_dome_v1', boots: 'boots_plaza_v1', outerwear: null, headAccessory: 'visor' },
  bakedAsset: { glbUrl: 'avatars/hero.glb', recipeHash: '123', tier: 'mobile' as const },
};

describe('AvatarRecipe v1.0.0', () => {
  it('keeps every numeric default and bound in sync with the shared contract', () => {
    expect(DEFAULT_AVATAR_RECIPE.schemaVersion).toBe('1.0.0');
    expect(DEFAULT_AVATAR_RECIPE.heroAssetId).toBe('protagonist-human');
    expect(DEFAULT_AVATAR_RECIPE.baseArchetype).toBe(CANONICAL_AVATAR_ARCHETYPE);
    const { bodyBones, ...controls } = schema.properties.proportions.properties;
    for (const key of Object.keys(controls) as (keyof typeof controls)[]) {
      const field = controls[key];
      expect(PROPORTION_BOUNDS[key]).toEqual([field.minimum, field.maximum]);
      expect(DEFAULT_PROPORTIONS[key]).toBe(field.default);
      expect(sanitizeProportions({ [key]: -100 })[key]).toBe(field.minimum);
      expect(sanitizeProportions({ [key]: 100 })[key]).toBe(field.maximum);
    }
    for (const key of Object.keys(bodyBones.properties) as (keyof typeof BODY_BONE_BOUNDS)[]) {
      const field = bodyBones.properties[key];
      expect(BODY_BONE_BOUNDS[key]).toEqual([field.minimum, field.maximum]);
      expect(DEFAULT_BODY_BONES[key]).toBe(field.default);
      expect(sanitizeBodyBones({ [key]: -100 })[key]).toBe(field.minimum);
      expect(sanitizeBodyBones({ [key]: 100 })[key]).toBe(field.maximum);
    }
  });

  it('parses valid v1.0.0 recipes into detached clones and is idempotent', () => {
    const raw = structuredClone(sampleRecipe);
    const parsed: AvatarRecipe = parseAvatarRecipe(raw);
    expect(parsed).toEqual({
      ...sampleRecipe, schemaVersion: '1.0.0', proportions: { ...DEFAULT_PROPORTIONS, bodyBones: DEFAULT_BODY_BONES },
    });
    expect(parseAvatarRecipe(parsed)).toEqual(parsed);
    parsed.palette.skinHex = '#000000';
    parsed.wearables.hair = 'hair_bound_knot';
    parsed.bakedAsset!.tier = 'desktop';
    parsed.proportions.bodyBones.armLength = 1.12;
    expect(raw).toEqual(sampleRecipe);
    expect(sanitizeBodyBones().armLength).toBe(1);
  });

  it('preserves negative refinements, fills partial bones, clamps celStrength, and strictly rejects non-1.0.0 or legacy rows', () => {
    const parsed = parseAvatarRecipe({
      ...sampleRecipe, celStrength: 9,
      proportions: {
        jawWidth: -0.62, noseBridge: -2, browHeight: -0.23, age: NaN, muscle: '1', weight: Infinity,
        cartoon01: 0.11, heightM: 45, bodyBones: { shoulderWidth: 2, waistWidth: 0, legLength: 0.91, bad: 7 },
      },
    });
    expect(parsed.baseArchetype).toBe(CANONICAL_AVATAR_ARCHETYPE);
    expect(parsed.wearables.hair).toBe('hair_textured_crop');
    expect(parsed.celStrength).toBe(1);
    expect(parsed.proportions).toEqual({
      ...DEFAULT_PROPORTIONS, jawWidth: -0.62, noseBridge: -1, browHeight: -0.23, cartoon01: 0.11, heightM: 2,
      bodyBones: { ...DEFAULT_BODY_BONES, shoulderWidth: 1.22, waistWidth: 0.78, legLength: 0.91 },
    });
    expect(CANONICAL_HAIRSTYLE_IDS).toEqual([
      'hair_swept_part', 'hair_textured_crop', 'hair_feathered_layers', 'hair_bound_knot',
      'hair_curly_crown', 'hair_coily_locs',
    ]);
    for (const id of CANONICAL_HAIRSTYLE_IDS) expect(isCanonicalHairstyleId(id)).toBe(true);
    expect(isCanonicalHairstyleId('hair_explorer_crop')).toBe(false);
    expect(sanitizeProportions(null)).toEqual({ ...DEFAULT_PROPORTIONS, bodyBones: DEFAULT_BODY_BONES });
    expect(() => parseAvatarRecipe({ ...sampleRecipe, schemaVersion: '1.1.0' })).toThrow(/schemaVersion/);
    expect(() => parseAvatarRecipe({ ...sampleRecipe, schemaVersion: '2.0.0' })).toThrow(/schemaVersion/);
    expect(() => parseAvatarRecipe({ ...sampleRecipe, baseArchetype: 'legacy_rig' })).toThrow(/baseArchetype/);
    expect(() => parseAvatarRecipe({
      ...sampleRecipe, wearables: { ...sampleRecipe.wearables, hair: 'hair_explorer_crop' },
    })).toThrow(/hairstyle/);
    expect(() => parseAvatarRecipe({ ...sampleRecipe, palette: { ...sampleRecipe.palette, hairHex: 'blue' } })).toThrow(/color/);

    // Invalid/stale rows fall back cleanly to a detached clone of DEFAULT_AVATAR_RECIPE.
    const fallback = parseAvatarRecipeOrDefault({ ...sampleRecipe, schemaVersion: '1.1.0' });
    expect(fallback).toEqual(DEFAULT_AVATAR_RECIPE);
    expect(fallback).not.toBe(DEFAULT_AVATAR_RECIPE);
    expect(fallback.palette).not.toBe(DEFAULT_AVATAR_RECIPE.palette);
    expect(parseAvatarRecipeOrDefault(null)).toEqual(DEFAULT_AVATAR_RECIPE);
    expect(parseAvatarRecipeOrDefault(sampleRecipe).displayName).toBe('Explorer');
  });
});

const archetypes = ['hero_tripo_p2', 'alternate_proportions'] as const;
const world = (node: Object3D) => node.getWorldPosition(new Vector3());
const scale = (node: Object3D) => node.getWorldScale(new Vector3());

// Synthetic world-aligned T-poses with the different pelvis, shin and clavicle
// offsets of the two shipped rigs. Keep the palette out of hierarchy order.
function rig(archetype: typeof archetypes[number] = 'hero_tripo_p2') {
  const hero = archetype === 'hero_tripo_p2';
  const scene = new Group(), nodes: Bone[] = [];
  function add(name: string, parent: Object3D, x = 0, y = 0, z = 0) {
    const node = new Bone();
    node.name = name;
    node.position.set(x, y, z);
    parent.add(node);
    nodes.unshift(node);
    return node;
  }
  const root = add('root', scene);
  const hips = add('hips', root, 0, hero ? 0.966 : 0.918);
  const spine = add('spine', hips, 0, 0.086, -0.015);
  const chest = add('chest', spine, 0, hero ? 0.124 : 0.071, 0.011);
  const upperChest = add('upperChest', chest, 0, hero ? 0.11 : 0.065, -0.004);
  const neck = add('neck', upperChest, 0, hero ? 0.151 : 0.339, 0.01);
  const head = add('head', neck, 0, hero ? 0.11 : 0.101, 0.034);
  const forehead = new Group();
  forehead.name = 'Socket_Forehead';
  forehead.position.set(0, 0.113, 0.087);
  head.add(forehead);
  for (const side of ['left', 'right']) {
    const s = side === 'left' ? 1 : -1;
    add(side + 'Eye', head, s * 0.033, 0.04, 0.069);
    const shoulder = add(side + 'Shoulder', upperChest, s * 0.04, hero ? 0.138 : 0.266, -0.01);
    const arm = add(side + 'UpperArm', shoulder, s * (hero ? 0.11 : 0.162), 0.01);
    const elbow = add(side + 'LowerArm', arm, s * 0.26);
    const hand = add(side + 'Hand', elbow, s * 0.22);
    const twist = add(side + 'UpperArmTwist', arm, s * 0.13);
    twist.userData.source = arm;
    for (const digit of ['Thumb', 'Index', 'Middle', 'Ring', 'Little']) {
      let last = hand;
      for (const part of digit === 'Thumb' ? ['Metacarpal', 'Proximal', 'Distal'] : ['Proximal', 'Intermediate', 'Distal']) {
        last = add(side + digit + part, last, s * 0.02);
      }
    }
    const thigh = add(side + 'UpperLeg', hips, s * (hero ? 0.089 : 0.107), hero ? 0 : -0.004, -0.009);
    const knee = add(side + 'LowerLeg', thigh, s * (hero ? 0.034 : -0.003), hero ? -0.413 : -0.414, 0.038);
    const foot = add(side + 'Foot', knee, s * (hero ? 0.021 : -0.001), -0.426, -0.022);
    add(side + 'Toes', foot, 0, hero ? -0.083 : -0.064, 0.11);
  }
  scene.updateMatrixWorld(true);
  const humanBones: Record<string, { node: number }> = {};
  for (const [i, node] of nodes.entries()) {
    if (node.userData.source) {
      node.userData.gltfExtensions = { VRMC_node_constraint: { constraint: {
        roll: { source: nodes.indexOf(node.userData.source), rollAxis: 'X', weight: 0.5 },
      } } };
    } else if (node !== root) humanBones[node.name] = { node: i };
  }
  const vrm = new VrmCoreSolver({ scene, nodes, userData: { VRMC_vrm: { humanoid: { humanBones } } } });
  const skeleton = new Skeleton(nodes);
  const bone = (name: string) => skeleton.getBoneByName(name)!;
  return { scene, skeleton, vrm, nodes, bone, hips, head, forehead, root,
    baseHeightM: hero ? 1.76 : 1.74, offset: hero ? 0.044 : 0.01 };
}

function verifyUniform(node: Object3D, factor: number) {
  expect(scale(node).distanceTo(new Vector3().setScalar(factor))).toBeLessThan(1e-10);
  const x = new Vector3(), y = new Vector3(), z = new Vector3();
  node.matrixWorld.extractBasis(x, y, z);
  expect(Math.abs(x.dot(y)) + Math.abs(y.dot(z)) + Math.abs(z.dot(x))).toBeLessThan(1e-10);
}

describe.each(archetypes)('AvatarProportionSolver on %s', archetype => {
  it('limits cross-section jumps through the pelvis, rib cage and sleeves at opposing extremes', () => {
    const { skeleton, bone, baseHeightM } = rig(archetype);
    const solver = new AvatarProportionSolver(skeleton, { baseHeightM });
    const ratio = (a: number, b: number) => Math.max(a / b, b / a);
    for (const [shoulderWidth, waistWidth, hipWidth] of [
      [1.16, 0.82, 1.14], [1.22, 0.78, 1.25], [0.82, 1.25, 0.82], [1, 1, 1],
    ] as const) for (const limbThickness of [0.82, 1, 1.24]) {
      const params = { heightM: baseHeightM, muscle: 0.85, weight: 0.72,
        bodyBones: { shoulderWidth, waistWidth, hipWidth, limbThickness } };
      solver.apply(params);
      const chain = ['hips', 'spine', 'chest', 'upperChest'].map(name => scale(bone(name)));
      for (const axis of ['x', 'z'] as const) {
        const [hip, waist, chest, upper] = chain.map(s => s[axis]) as [number, number, number, number];
        expect(ratio(hip, waist)).toBeLessThanOrEqual(1.26);
        expect(ratio(waist, chest)).toBeLessThanOrEqual(1.18);
        expect(chest ** 2).toBeCloseTo(waist * upper, 9);
        if (shoulderWidth !== waistWidth) {
          expect(Math.sign(upper - waist)).toBe(Math.sign(shoulderWidth - waistWidth));
        }
      }
      for (const side of ['left', 'right']) {
        const [shoulder, arm, twist, forearm] = ['Shoulder', 'UpperArm', 'UpperArmTwist', 'LowerArm']
          .map(name => scale(bone(side + name)).x) as [number, number, number, number];
        const widths = [chain[3]!.x, shoulder, arm, twist, forearm];
        for (let i = 1; i < widths.length; i++) {
          expect(ratio(widths[i]!, widths[i - 1]!)).toBeLessThan(1.18);
          expect(widths[i]! / widths[i - 1]!).toBeCloseTo(arm / shoulder, 9);
        }
        expect(forearm).toBeCloseTo(limbThickness * (1 + 0.24 * 0.4 + 0.18 * 0.27), 9);
      }
    }
  });

  it('produces clearly visible ~+-16-22% torso/segment, muscle, weight and cartoon01 changes without over-clamping', () => {
    const { skeleton, bone, head, baseHeightM } = rig(archetype);
    const solver = new AvatarProportionSolver(skeleton, { baseHeightM });
    const span = (joint: string) => world(bone('left' + joint)).x - world(bone('right' + joint)).x;
    const baseShoulderSpan = span('UpperArm');

    solver.apply({ heightM: baseHeightM, bodyBones: { hipWidth: 1.25 } });
    expect(scale(bone('hips')).x).toBeGreaterThan(1.16);
    expect(scale(bone('hips')).x).toBeLessThan(1.25);

    solver.apply({ heightM: baseHeightM, bodyBones: { shoulderWidth: 1.22 } });
    expect(scale(bone('upperChest')).x).toBeGreaterThan(1.15);
    expect(span('UpperArm') / baseShoulderSpan).toBeGreaterThan(1.18);

    solver.apply({ heightM: baseHeightM, bodyBones: { waistWidth: 0.78 } });
    expect(scale(bone('spine')).x).toBeLessThan(0.84);

    solver.apply({ heightM: baseHeightM, muscle: 0 });
    const leanChest = scale(bone('upperChest')).x;
    const leanArm = scale(bone('leftLowerArm')).x;
    solver.apply({ heightM: baseHeightM, muscle: 1 });
    expect(scale(bone('upperChest')).x / leanChest).toBeGreaterThan(1.25);
    expect(scale(bone('leftLowerArm')).x / leanArm).toBeGreaterThan(1.22);

    solver.apply({ heightM: baseHeightM, weight: 0 });
    const lightWaist = scale(bone('spine')).x;
    solver.apply({ heightM: baseHeightM, weight: 1 });
    expect(scale(bone('spine')).x / lightWaist).toBeGreaterThan(1.32);

    solver.apply({ heightM: baseHeightM, cartoon01: 0.45 });
    const lowCartoonHead = scale(head).x;
    const lowCartoonWaist = scale(bone('spine')).x;
    solver.apply({ heightM: baseHeightM, cartoon01: 0.65 });
    expect(scale(head).x / lowCartoonHead).toBeGreaterThan(1.08);
    expect(scale(bone('spine')).x).toBeLessThan(lowCartoonWaist);
  });

  it('separates lateral socket spacing from arm length and the depth of the jacket hem', () => {
    const { skeleton, bone, baseHeightM } = rig(archetype);
    const solver = new AvatarProportionSolver(skeleton, { baseHeightM });
    const span = (joint: string) => world(bone('left' + joint)).x - world(bone('right' + joint)).x;
    const originalArms = span('UpperArm'), originalLegs = span('UpperLeg');
    const bodyBones = { shoulderWidth: 1.16, waistWidth: 0.82, hipWidth: 1.14 };
    solver.apply({ heightM: baseHeightM, bodyBones });
    const arms = span('UpperArm'), legs = span('UpperLeg');
    expect(arms / originalArms).toBeGreaterThan(1.10);
    expect(arms / originalArms).toBeLessThan(1.16);
    expect(legs / originalLegs).toBeGreaterThan(1.10);
    expect(legs / originalLegs).toBeLessThan(1.14);
    expect(Math.abs(scale(bone('hips')).z - scale(bone('spine')).z)).toBeLessThan(0.08);
    solver.apply({ heightM: baseHeightM, bodyBones: { ...bodyBones, armLength: 1.14, torsoLength: 0.88 } });
    expect(span('UpperArm')).toBeCloseTo(arms, 9);
    expect(span('UpperLeg')).toBeCloseTo(legs, 9);
    solver.reset();
    expect(span('UpperArm')).toBe(originalArms);
    expect(span('UpperLeg')).toBe(originalLegs);
  });

  it('keeps the inner thigh seam ordered without losing limb thickness or moving the knee', () => {
    const { skeleton, bone, baseHeightM } = rig(archetype);
    const solver = new AvatarProportionSolver(skeleton, { baseHeightM });
    const thigh = bone('leftUpperLeg'), knee = bone('leftLowerLeg');
    const index = skeleton.bones.indexOf(thigh);
    const pivot = world(thigh), kneeY = world(knee).y;
    // Two adjacent seam points straddle the center line. Both blend
    // influences from the two legs, as on the HM08 trousers.
    const seamY = pivot.y - pivot.x;
    const points = [new Vector3(0.006, seamY, 0), new Vector3(-0.006, seamY, 0)];
    const opposite = skeleton.bones.indexOf(bone('rightUpperLeg'));
    const geometry = new BufferGeometry();
    geometry.setAttribute('position', new Float32BufferAttribute(points.flatMap(p => p.toArray()), 3));
    geometry.setAttribute('skinIndex', new Uint16BufferAttribute([index, opposite, 0, 0, opposite, index, 0, 0], 4));
    geometry.setAttribute('skinWeight', new Float32BufferAttribute([0.75, 0.25, 0, 0, 0.75, 0.25, 0, 0], 4));
    const mesh = new SkinnedMesh(geometry);
    mesh.bind(skeleton, new Matrix4());
    for (const [hipWidth, limbThickness] of [[1, 1.2], [1.15, 0.85]] as const) {
      solver.apply({ heightM: baseHeightM, bodyBones: { hipWidth, limbThickness } });
      const a = mesh.getVertexPosition(0, new Vector3()), b = mesh.getVertexPosition(1, new Vector3());
      expect(a.x).toBeGreaterThan(b.x);
      expect(a.x - b.x).toBeCloseTo(0.012 * limbThickness, 6);
      const palette = new Matrix4().multiplyMatrices(thigh.matrixWorld, skeleton.boneInverses[index]!);
      const center = new Vector3(pivot.x, kneeY, pivot.z).applyMatrix4(palette);
      expect(center.x).toBeCloseTo(world(thigh).x, 7);
    }
    geometry.dispose();
  });

  it('keeps weighted cuffs on the correct side of the wrist and ankle after shortening', () => {
    const { skeleton, bone, baseHeightM } = rig(archetype);
    const original = skeleton.boneInverses, saved = original.map(m => m.clone());
    const solver = new AvatarProportionSolver(skeleton, { baseHeightM });
    const hand = world(bone('leftHand')), foot = world(bone('leftFoot'));
    const footLength = world(bone('leftToes')).distanceTo(foot);
    const geometry = new BufferGeometry();
    // Points along the two cuffs. The first point in each pair is farther
    // up the limb and gets more weight from the forearm or shin.
    const points = [hand.clone().add(new Vector3(-0.04, 0, 0)), hand.clone().add(new Vector3(-0.01, 0, 0)),
      foot.clone().add(new Vector3(0, 0.04, 0)), foot.clone().add(new Vector3(0, 0.01, 0))];
    const index = (name: string) => skeleton.bones.indexOf(bone('left' + name));
    const wrist = [index('LowerArm'), index('Hand'), 0, 0], ankle = [index('LowerLeg'), index('Foot'), 0, 0];
    const weights = [0.875, 0.125, 0, 0, 0.25, 0.75, 0, 0];
    geometry.setAttribute('position', new Float32BufferAttribute(points.flatMap(p => p.toArray()), 3));
    geometry.setAttribute('skinIndex', new Uint16BufferAttribute([...wrist, ...wrist, ...ankle, ...ankle], 4));
    geometry.setAttribute('skinWeight', new Float32BufferAttribute([...weights, ...weights], 4));
    const mesh = new SkinnedMesh(geometry);
    mesh.bind(skeleton, new Matrix4());
    const at = (i: number) => mesh.getVertexPosition(i, new Vector3());
    const params = { heightM: 1.54, muscle: 0.95, weight: 0.65, bodyBones: { legLength: 0.9, limbThickness: 1.2 } };
    solver.apply(params);
    const ratio = params.heightM / baseHeightM;
    expect(at(0).x).toBeLessThan(at(1).x);
    expect(at(1).x).toBeLessThan(world(bone('leftHand')).x);
    expect(at(2).y).toBeGreaterThan(at(3).y);
    expect(at(3).y).toBeGreaterThan(world(bone('leftFoot')).y);
    expect(world(bone('leftToes')).distanceTo(world(bone('leftFoot')))).toBeCloseTo(footLength * ratio, 8);
    const first = points.map((_, i) => at(i));
    solver.apply({ heightM: 1.92, bodyBones: { legLength: 1.12 } });
    solver.apply(params);
    expect(points.map((_, i) => at(i))).toEqual(first);
    expect(at(1).x - at(0).x).toBeCloseTo(0.03 * ratio, 6);
    solver.reset();
    expect(skeleton.boneInverses).toBe(original);
    expect(original).toEqual(saved);
    geometry.dispose();
  });

  it('grounds soles and measures both actual leg chains across the height and length limits', () => {
    const { skeleton, bone, hips, baseHeightM, offset } = rig(archetype);
    const solver = new AvatarProportionSolver(skeleton, { baseHeightM });
    const canonicalHips = world(hips).y;
    const length = () => ['left', 'right'].reduce((sum, side) => {
      const knee = world(bone(side + 'LowerLeg'));
      return sum + knee.distanceTo(world(bone(side + 'UpperLeg'))) + knee.distanceTo(world(bone(side + 'Foot')));
    }, 0);
    const canonicalLegs = length();
    let worstSole = 0, worstSpeed = 0;
    for (const heightM of [1.45, 1.54, 1.74, 1.87, 2]) {
      for (const legLength of [0.88, 1, 1.14]) for (const torsoLength of [0.88, 1, 1.14]) {
        for (const wide of [true, false]) {
          const result = solver.apply({
            heightM, headScale: 1, muscle: wide ? 1 : 0, weight: wide ? 1 : 0, bodyBones: {
              legLength, torsoLength, hipWidth: wide ? 1.25 : 0.82, limbThickness: wide ? 1.24 : 0.82,
              shoulderWidth: wide ? 1.22 : 0.82, waistWidth: wide ? 0.78 : 1.25,
            },
          });
          const ratio = heightM / baseHeightM;
          const y = Math.min(world(bone('leftToes')).y, world(bone('rightToes')).y) - offset * ratio;
          worstSole = Math.max(worstSole, result.soleDriftM, Math.abs(y));
          expect(result.hipsRestY).toBe(hips.position.y);
          expect(result.hipsHeightRatio).toBeCloseTo(world(hips).y / canonicalHips, 10);
          expect(result.strideLengthScale).toBeCloseTo(length() / canonicalLegs, 10);
          expect(result.strideLengthScale).toBeCloseTo(ratio * legLength, 10);
          if (legLength === 1 && torsoLength === 1) expect(result.effectiveHeightM).toBeCloseTo(heightM, 9);
          for (const speed of [2.1, 6.2]) {
            const timeScale = speed / (speed * result.strideLengthScale);
            worstSpeed = Math.max(worstSpeed, Math.abs(timeScale - 1 / (ratio * legLength)));
          }
        }
      }
    }
    expect(worstSole).toBeLessThan(0.002);
    expect(worstSpeed).toBeLessThan(0.02);
  });

  it('compensates before animated rotations, including bent elbows, knees, shoulders and fingers', () => {
    const { vrm, bone, head, forehead, baseHeightM } = rig(archetype);
    const solver = new AvatarProportionSolver(vrm, { baseHeightM });
    const ratio = 1.94 / baseHeightM;
    const oldFinger = bone('leftIndexDistal').position.x, oldArm = bone('leftLowerArm').position.x;
    const oldShoulder = bone('rightShoulder').position.x, oldHip = bone('leftUpperLeg').position.x;
    const socket = forehead.position.clone();
    solver.apply({ heightM: 1.94, muscle: 1, weight: 0.95, cartoon01: 0.65, headScale: 1.21, bodyBones: {
      shoulderWidth: 1.22, waistWidth: 0.78, hipWidth: 1.25, armLength: 1.14, legLength: 0.88, limbThickness: 1.24,
    } });
    expect(bone('leftLowerArm').position.x).toBeCloseTo(oldArm * ratio * 1.14);
    expect(bone('rightShoulder').position.x).toBeCloseTo(oldShoulder * scale(bone('upperChest')).x, 9);
    expect(bone('leftUpperLeg').position.x / oldHip).toBeGreaterThan(ratio);
    expect(bone('leftUpperLeg').position.x / oldHip).toBeLessThan(ratio * 1.32);
    expect(bone('leftIndexDistal').position.x).toBeCloseTo(oldFinger * (1 + (ratio - 1) / 2));
    expect(scale(bone('leftLowerLeg')).x).toBeGreaterThan(1.24);
    expect(scale(bone('upperChest')).x).toBeGreaterThan(scale(bone('spine')).x);
    for (const name of ['hips', 'spine', 'chest', 'upperChest', 'neck']) {
      bone(name).rotation.set(0.11, -0.07, 0.13);
      expect(bone(name).scale.y).toBe(1);
    }
    for (const side of ['left', 'right']) {
      for (const part of ['Shoulder', 'UpperArm', 'LowerArm', 'UpperLeg', 'LowerLeg']) {
        const n = bone(side + part);
        n.rotation.set(0.33, -0.78, 1.03);
        expect(n.scale.y).toBe(1);
        expect(scale(n).y).toBeCloseTo(1, 10);
      }
      for (const part of ['Hand', 'Foot', 'Toes', 'ThumbDistal']) {
        bone(side + part).rotation.set(-0.23, 0.54, 0.42);
        verifyUniform(bone(side + part), ratio);
      }
      expect(world(bone(side + 'LowerArm')).distanceTo(world(bone(side + 'UpperArm'))))
        .toBeCloseTo(oldArm * ratio * 1.14, 10);
    }
    head.rotation.set(-0.2, 0.61, 0);
    verifyUniform(head, ratio * 1.21 * 1.045);
    expect(forehead.position).toEqual(socket);
    expect(world(forehead).distanceTo(world(head))).toBeCloseTo(socket.length() * ratio * 1.21 * 1.045, 10);
  });

  it('solves from canonical local deltas without drift and restores the exact mixer baseline', () => {
    const { nodes, bone, vrm, baseHeightM } = rig(archetype);
    const snapshot = nodes.map(n => ({
      position: n.position.clone(), scale: n.scale.clone(), rotation: n.quaternion.clone(), update: n.updateMatrix,
    }));
    const solver = new AvatarProportionSolver(new Map(nodes.map(n => [n.name, n])), { baseHeightM });
    const deltas = new Map<string, [number, number, number]>([
      ['leftEye', [0.008, -0.003, 0.004]], ['leftLowerLeg', [0, -0.025, 0]], ['leftUpperArmTwist', [0.006, 0, 0]],
    ]);
    const options = { jointPositionDeltas: deltas, vrmSolver: vrm };
    const params = { heightM: 1.82, bodyBones: { shoulderWidth: 1.18, armLength: 1.08 } };
    const first = solver.apply(params, options);
    expect(first.strideLengthScale).toBeGreaterThan(1.82 / baseHeightM);
    const rest = solver.getBoneRestPosition('hips')!;
    const elbow = bone('leftLowerArm');
    elbow.rotation.x = 0.69;
    bone('hips').position.y = 4;
    expect(solver.getBoneRestPosition('hips')!.y).toBe(rest.y);
    rest.y = -5;
    for (let i = 0; i < 8; i++) {
      solver.apply({ heightM: 1.45, bodyBones: { legLength: 0.88 } });
      expect(solver.apply(params, options)).toEqual(first);
    }
    expect(solver.getBoneRestPosition('hips')!.y).toBe(first.hipsRestY);
    expect(solver.getBoneRestPosition('absent')).toBeUndefined();
    expect(bone('leftEye').position.x).toBeCloseTo(0.041);
    expect(bone('leftEye').position.y).toBeCloseTo(0.037);
    expect(bone('leftUpperArmTwist').position.x).toBeCloseTo(0.136 * 1.82 / baseHeightM * 1.08);
    expect(elbow.rotation.x).toBeCloseTo(0.69);
    solver.reset();
    for (const [i, n] of nodes.entries()) {
      expect(n.position).toEqual(snapshot[i]!.position);
      expect(n.scale).toEqual(snapshot[i]!.scale);
      expect(n.quaternion.toArray()).toEqual(snapshot[i]!.rotation.toArray());
      expect(n.updateMatrix).toBe(snapshot[i]!.update);
    }
  });
});

describe('skinned ground, hair and VRM synchronization', () => {
  it('retains an explicit sole offset and local rest height after the actor moves to a raised stage', () => {
    const { scene, bone, vrm, offset, baseHeightM } = rig();
    const solver = new AvatarProportionSolver(vrm.humanoidBones, { baseHeightM, soleOffsetY: offset });
    const params = { heightM: 2.4, bodyBones: { legLength: 1.12, torsoLength: 0.93 } };
    const before = solver.apply(params);
    scene.position.set(13, 3.75, -10);
    scene.rotation.y = 1.23;
    const after = solver.apply(params);
    expect(world(bone('leftToes')).y - offset * 2 / baseHeightM).toBeCloseTo(3.75, 9);
    expect(after.hipsRestY).toBeCloseTo(before.hipsRestY, 10);
    expect(after.hipsHeightRatio).toBeCloseTo(before.hipsHeightRatio, 10);
    expect(after.effectiveHeightM).toBeCloseTo(before.effectiveHeightM, 10);
    expect(after.strideLengthScale).toBeCloseTo(2 * 1.12 / baseHeightM, 10);
    expect(after.soleDriftM).toBeLessThan(0.002);
  });

  it('samples blended toe and heel skin weights when a live Body is available', () => {
    const { scene, skeleton, bone, baseHeightM } = rig();
    const foot = skeleton.bones.indexOf(bone('leftFoot')), toes = skeleton.bones.indexOf(bone('leftToes'));
    const geometry = new BufferGeometry();
    geometry.setAttribute('position', new Float32BufferAttribute([0.1, 0, 0.1, 0.1, 0.001, -0.05], 3));
    geometry.setAttribute('skinIndex', new Uint16BufferAttribute([foot, toes, 0, 0, foot, toes, 0, 0], 4));
    geometry.setAttribute('skinWeight', new Float32BufferAttribute([0.15, 0.85, 0, 0, 0.93, 0.07, 0, 0], 4));
    const body = new SkinnedMesh(geometry);
    body.name = 'Body';
    body.bind(skeleton, new Matrix4());
    scene.add(Object.assign(new Group(), { name: 'Body' }), body);
    const solver = new AvatarProportionSolver(scene, { baseHeightM });
    for (const heightM of [1.45, 2]) for (const legLength of [0.88, 1.14]) {
      const result = solver.apply({ heightM, bodyBones: { legLength } });
      const y = Math.min(...[0, 1].map(i => body.getVertexPosition(i, new Vector3()).y));
      expect(Math.abs(y)).toBeLessThan(0.002);
      expect(result.soleDriftM).toBeCloseTo(Math.abs(y), 7);
    }
    geometry.dispose();
  });

  it('retains calibrated bind-space hair optics across skull scaling and translated scene roots', () => {
    const { scene, vrm, skeleton } = rig();
    scene.position.set(11, 2, -3);
    scene.rotation.y = Math.PI * 0.25;
    const center = new Vector3(0, 1.639, -0.002), radii = new Vector3(0.098, 0.121, 0.11);
    const materials = [new AvatarHairMaterial(), new AvatarHairMaterial()];
    const solver = new AvatarProportionSolver(skeleton, { hairCenter: center, hairRadii: radii });
    const refresh = vi.spyOn(vrm, 'refreshRestPose');
    const options = { hairMaterials: materials, vrmSolver: vrm };
    solver.apply({ heightM: 2, headScale: 1.25 }, options);
    expect(refresh).toHaveBeenCalledOnce();
    expect(materials[0]!.uHairCenter.value).toEqual(center);
    const jointPositionDeltas = new Map<string, [number, number, number]>([
      ['head', [0.001, 0.012, 0.002]], ['neck', [0, -0.002, 0]], ['leftEye', [0.004, 0, 0]],
    ]);
    for (let i = 0; i < 4; i++) solver.apply({ heightM: 1.45 }, { ...options, jointPositionDeltas });
    for (const m of materials) {
      expect(m.uHairCenter.value).toEqual(center);
      expect(m.uHairRadii.value).toEqual(radii);
    }
    const alternate = new Vector3(0.12, 0.15, 0.13);
    solver.apply({}, { ...options, baseHairCenter: center, baseHairRadii: alternate });
    expect(materials[1]!.uHairRadii.value).toEqual(alternate);
    solver.reset();
    for (const m of materials) {
      expect(m.uHairCenter.value).toEqual(center);
      expect(m.uHairRadii.value).toEqual(radii);
      m.dispose();
    }
  });

  it('moves Tier 2 pivots once, preserves Tier 1 scale, and never modifies shared source inverses', () => {
    const { skeleton, bone, baseHeightM } = rig('alternate_proportions');
    const original = skeleton.boneInverses, cache = skeleton.clone();
    const saved = original.map(m => m.clone());
    const joint = bone('leftEye'), id = skeleton.bones.indexOf(joint);
    const newCenter = world(joint).add(new Vector3(0.005, 0.015, -0.011));
    const geometry = new BufferGeometry();
    geometry.setAttribute('position', new Float32BufferAttribute([
      ...newCenter.toArray(), ...newCenter.clone().add(new Vector3(0.01, 0, 0)).toArray(),
    ], 3));
    geometry.setAttribute('skinIndex', new Uint16BufferAttribute([id, 0, 0, 0, id, 0, 0, 0], 4));
    geometry.setAttribute('skinWeight', new Float32BufferAttribute([1, 0, 0, 0, 1, 0, 0, 0], 4));
    const eye = new SkinnedMesh(geometry);
    eye.bind(skeleton, new Matrix4());
    const solver = new AvatarProportionSolver(skeleton, { baseHeightM });
    const jointPositionDeltas = new Map<string, [number, number, number]>([
      ['spine', [0, 0.01, 0]], ['head', [0, 0.005, -0.011]], ['leftEye', [0.005, 0, 0]],
    ]);
    for (const headScale of [1, 1.2, 0.85, 1.2]) {
      solver.apply({ headScale }, { jointPositionDeltas });
      const pivot = eye.getVertexPosition(0, new Vector3());
      expect(pivot.distanceTo(world(joint))).toBeLessThan(1e-6);
      expect(pivot.distanceTo(eye.getVertexPosition(1, new Vector3()))).toBeCloseTo(0.01 * headScale, 6);
      expect(cache.boneInverses).toEqual(saved);
    }
    const previous = joint.position.clone();
    jointPositionDeltas.set('leftEye', [NaN, 0, 0]);
    expect(() => solver.apply({}, { jointPositionDeltas })).toThrow(/leftEye/);
    expect(joint.position).toEqual(previous);
    solver.reset();
    expect(skeleton.boneInverses).toBe(original);
    geometry.dispose();
  });

  it('refreshes the procedural roll frame and scrub snapshot after a deliberate rest rotation', () => {
    const { bone, vrm } = rig();
    const src = bone('leftUpperArm'), dst = bone('leftUpperArmTwist');
    src.rotation.x = 0.4;
    dst.rotation.x = 0.1;
    src.position.x += 0.06;
    const restX = src.position.x;
    vrm.refreshRestPose();
    src.rotation.x = 1;
    vrm.step(0);
    expect(dst.rotation.x).toBeCloseTo(0.4);
    src.position.x = 100;
    vrm.evaluateAtTime(0, () => {});
    expect(src.position.x).toBe(restX);
    expect(src.rotation.x).toBeCloseTo(0.4);
    expect(dst.rotation.x).toBeCloseTo(0.1);
  });

  it('refreshes four removable hair chains without capturing live inertia or stale tips', () => {
    const { vrm, head } = rig();
    const solver = new AvatarProportionSolver(vrm);
    const chains = Array.from({ length: 4 }, (_, i) => {
      const joint = new Bone(), tip = new Bone();
      head.add(joint);
      joint.add(tip);
      joint.position.set(i * 0.02, 0.12, 0.1);
      tip.position.set(0, -0.065, 0.01);
      return { joint, tip };
    });
    const source = {
      scene: head, nodes: [head, ...chains.flatMap(c => [c.joint, c.tip])],
      userData: { VRMC_springBone: { springs: chains.map((_, i) => ({
        center: 0, joints: [{ node: 1 + i * 2, gravityDir: [1, 0, 0], gravityPower: 0.2 }, { node: 2 + i * 2 }],
      })) } },
    };
    const remove = vrm.registerSpringChains(source);
    expect(() => vrm.registerSpringChains(source)).toThrow(/registered/);
    const identity = new Quaternion();
    for (let i = 0; i < 24; i++) {
      vrm.step(0.1);
      expect(chains[0]!.joint.quaternion.angleTo(identity)).toBeGreaterThan(0.01);
      for (const c of chains) c.tip.position.set(i % 2 ? 0.021 : -0.016, -0.073, 0.02);
      solver.apply({ heightM: i % 2 ? 2 : 1.45, headScale: i % 2 ? 1.25 : 0.85 });
      for (const { joint, tip } of chains) {
        expect(joint.quaternion.angleTo(identity)).toBeLessThan(1e-7);
        expect(world(tip).distanceTo(world(joint))).toBeCloseTo(tip.position.length() * scale(head).x, 8);
      }
      vrm.step(1 / 60);
      expect(chains[0]!.joint.quaternion.angleTo(identity)).toBeLessThan(0.1);
    }
    remove();
    remove();
    vrm.step(0.1);
    expect(chains[0]!.joint.quaternion.angleTo(identity)).toBeLessThan(1e-7);
  });

  it('refits a length-edited capsule without doubling its inherited radius or accumulating offset', () => {
    const scene = new Group(), leg = new Bone(), foot = new Bone(), coat = new Bone(), tip = new Bone();
    scene.add(leg, coat);
    leg.add(foot);
    coat.add(tip);
    foot.position.y = tip.position.y = -1;
    const capsule = { offset: [-0.1, -1, 0], tail: [0.1, -1, 0], radius: 0.12 };
    const solver = new VrmCoreSolver({ scene, nodes: [leg, foot, coat, tip], userData: {
      VRMC_vrm: { humanoid: { humanBones: { leftLowerLeg: { node: 0 }, leftFoot: { node: 1 } } } },
      VRMC_springBone: {
        colliders: [{ node: 0, shape: { capsule } }], colliderGroups: [{ colliders: [0] }],
        springs: [{ joints: [{ node: 2 }, { node: 3 }], colliderGroups: [0] }],
      },
    } });
    for (const length of [1.5, 0.8, 1.5, 1.5]) {
      leg.scale.set(2, 1, 2);
      foot.position.y = tip.position.y = -length;
      solver.refreshRestPose();
      solver.step(1 / 60);
      expect(world(tip).length()).toBeCloseTo(length, 8);
      expect(world(tip).distanceTo(world(foot))).toBeCloseTo(0.24, 8);
      expect(capsule.offset).toEqual([-0.1, -1, 0]);
    }
  });
});

function makeVolumeBasis(): AvatarTraitBasis {
  const traits: AvatarTraitEntry[] = CANONICAL_TRAIT_IDS.map((name, idx): AvatarTraitEntry => ({
    name,
    scope: idx < 6 ? 'body' : 'face',
    meshes: name === 'muscle' || name === 'weight'
      ? { Body: { count: 1, scale: 0.02, indices: new Uint32Array([0]), deltas: new Float32Array([0.015, 0, 0.01]) } }
      : name === 'jawWidth'
        ? { Head: { count: 1, scale: 0.015, indices: new Uint32Array([0]), deltas: new Float32Array([0.01, -0.004, 0.008]) } }
        : {},
    jointDeltas: name === 'browHeight'
      ? { leftEye: [0.004, 0.005, 0.002], rightEye: [-0.004, 0.005, 0.002] }
      : name === 'jawWidth'
        ? { jaw: [0, -0.006, 0.003] }
        : {},
    socketDeltas: name === 'browHeight'
      ? { Socket_Forehead: [0, 0.007, 0.003] }
      : name === 'muscle'
        ? { Socket_Chest: [0, 0.003, 0.008], Socket_Back: [0, 0.002, -0.006], Socket_Waist: [0, -0.002, 0.005] }
        : {},
  }));
  return parseTraitBasis(serializeTraitBasis({
    version: 1,
    assetId: 'protagonist-human',
    tier: 'desktop',
    quantization: 'float32',
    meshes: { Body: { vertexCount: 3 }, Head: { vertexCount: 3 } },
    traits,
  }));
}

function makeSimpleMesh(name: string, skeleton: Skeleton) {
  const geo = new BufferGeometry();
  geo.setAttribute('position', new Float32BufferAttribute([0, 0, 0, 0.1, 0, 0, 0, 0.1, 0], 3));
  geo.setAttribute('normal', new Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
  geo.setAttribute('skinIndex', new Uint16BufferAttribute(12, 4));
  geo.setAttribute('skinWeight', new Float32BufferAttribute([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], 4));
  const mesh = new SkinnedMesh(geo);
  mesh.name = name;
  mesh.bind(skeleton, new Matrix4());
  return mesh;
}

describe('F3DT body-volume separation and single-owner relocation state machine', () => {
  it('eliminates muscle/weight skeletal double-dipping when an F3DT trait basis is active while keeping heightM and bodyBones active', () => {
    const { skeleton, bone, baseHeightM } = rig();
    const basis = makeVolumeBasis();
    const solver = new AvatarProportionSolver(skeleton, { baseHeightM, traitBasis: basis });
    expect(solver.isTraitBasisActive).toBe(true);

    solver.apply({ heightM: baseHeightM, muscle: 0, weight: 0 });
    const zeroChestX = scale(bone('upperChest')).x;
    const zeroWaistX = scale(bone('spine')).x;
    const zeroArmX = scale(bone('leftLowerArm')).x;

    solver.apply({ heightM: baseHeightM, muscle: 1, weight: 1 });
    expect(scale(bone('upperChest')).x).toBeCloseTo(zeroChestX, 9);
    expect(scale(bone('spine')).x).toBeCloseTo(zeroWaistX, 9);
    expect(scale(bone('leftLowerArm')).x).toBeCloseTo(zeroArmX, 9);

    // Height and explicit skeletal bodyBones multipliers still scale cleanly.
    const tall = solver.apply({
      heightM: baseHeightM * 1.1,
      muscle: 1,
      weight: 1,
      bodyBones: { shoulderWidth: 1.15, legLength: 1.08 },
    });
    expect(tall.strideLengthScale).toBeCloseTo(1.1 * 1.08, 6);
    expect(scale(bone('upperChest')).x).toBeGreaterThan(zeroChestX * 1.15);

    // Without traitBasisActive, legacy skeletal-only muscle/weight still responds.
    solver.setTraitBasisActive(false);
    expect(solver.isTraitBasisActive).toBe(false);
    solver.apply({ heightM: baseHeightM, muscle: 0, weight: 0 });
    const legacyLow = scale(bone('spine')).x;
    solver.apply({ heightM: baseHeightM, muscle: 1, weight: 1 });
    expect(scale(bone('spine')).x).toBeGreaterThan(legacyLow * 1.3);
  });

  it('prevents double-relocation and reset-overwrite across preview -> commitBakeTraits -> apply -> reset', () => {
    const { scene, skeleton, bone, head, forehead, baseHeightM } = rig();
    const jaw = Object.assign(new Bone(), { name: 'jaw' });
    jaw.position.set(0, -0.025, 0.045);
    head.add(jaw);
    const socketChest = Object.assign(new Group(), { name: 'Socket_Chest' });
    socketChest.position.set(0, 0.085, 0.125);
    const socketBack = Object.assign(new Group(), { name: 'Socket_Back' });
    socketBack.position.set(0, 0.085, -0.102);
    const socketWaist = Object.assign(new Group(), { name: 'Socket_Waist' });
    socketWaist.position.set(0, 0.075, 0);
    bone('upperChest').add(socketChest, socketBack);
    bone('hips').add(socketWaist);
    scene.updateMatrixWorld(true);

    const fullSkeleton = new Skeleton([...skeleton.bones, jaw]);
    const originalInverses = fullSkeleton.boneInverses;
    const savedInverses = originalInverses.map(m => m.clone());
    const body = makeSimpleMesh('Body', fullSkeleton);
    const headMesh = makeSimpleMesh('Head', fullSkeleton);
    scene.add(body, headMesh);

    const baseFaceCenter = new Vector3(0, 1.61, 0.01);
    const baseFaceRadii = new Vector3(0.09, 0.12, 0.1);
    const headMat = createAvatarMaterial({ mode: 'cel', faceCenter: baseFaceCenter, faceRadii: baseFaceRadii });
    const basis = makeVolumeBasis();
    const solver = new AvatarProportionSolver(scene, {
      baseHeightM,
      skeleton: fullSkeleton,
      traitBasis: basis,
      headMaterials: [headMat],
      baseFaceCenter,
      baseFaceRadii,
    });
    const applier = new AvatarTraitApplier(basis, { Body: body, Head: headMesh });

    const leftEyeRest = bone('leftEye').position.clone();
    const rightEyeRest = bone('rightEye').position.clone();
    const jawRest = jaw.position.clone();
    const foreheadRest = forehead.position.clone();
    const chestRest = socketChest.position.clone();
    const backRest = socketBack.position.clone();
    const waistRest = socketWaist.position.clone();

    const weights = { muscle: 1, jawWidth: 1, browHeight: 1 };
    const props = { heightM: 1.86, muscle: 1, weight: 0.9, jawWidth: 1, browHeight: 1 };
    const preview = applier.applyPreview(weights);
    solver.apply(props, { traitResult: preview });

    const previewPos = {
      leftEye: world(bone('leftEye')),
      rightEye: world(bone('rightEye')),
      jaw: world(jaw),
      forehead: world(forehead),
      chest: world(socketChest),
      back: world(socketBack),
      waist: world(socketWaist),
      faceCenter: headMat.uFaceCenter.value.clone(),
      faceRadii: headMat.uFaceRadii.value.clone(),
      eyeInverse: fullSkeleton.boneInverses[fullSkeleton.bones.indexOf(bone('leftEye'))]!.clone(),
    };

    // Commit Bake must delegate to AvatarProportionSolver and produce exact 0-drift parity (NO double shift!).
    const committed = commitBakeTraits({ Body: body, Head: headMesh }, fullSkeleton, basis, weights);
    expect(solver.hasCommittedTraitRelocation).toBe(true);
    expect(committed.boneInverses).toBeDefined();
    expect(originalInverses).toEqual(savedInverses);

    expect(world(bone('leftEye')).distanceTo(previewPos.leftEye)).toBeLessThan(1e-5);
    expect(world(bone('rightEye')).distanceTo(previewPos.rightEye)).toBeLessThan(1e-5);
    expect(world(jaw).distanceTo(previewPos.jaw)).toBeLessThan(1e-5);
    expect(world(forehead).distanceTo(previewPos.forehead)).toBeLessThan(1e-5);
    expect(world(socketChest).distanceTo(previewPos.chest)).toBeLessThan(1e-5);
    expect(world(socketBack).distanceTo(previewPos.back)).toBeLessThan(1e-5);
    expect(world(socketWaist).distanceTo(previewPos.waist)).toBeLessThan(1e-5);
    expect(headMat.uFaceCenter.value.distanceTo(previewPos.faceCenter)).toBeLessThan(1e-5);
    expect(headMat.uFaceRadii.value.distanceTo(previewPos.faceRadii)).toBeLessThan(1e-5);
    expect(fullSkeleton.boneInverses[fullSkeleton.bones.indexOf(bone('leftEye'))]!.equals(previewPos.eyeInverse)).toBe(true);

    // Subsequent apply() calls (without passing trait deltas) must NEVER wipe out committed relocations.
    solver.apply(props);
    expect(world(bone('leftEye')).distanceTo(previewPos.leftEye)).toBeLessThan(1e-5);
    expect(world(jaw).distanceTo(previewPos.jaw)).toBeLessThan(1e-5);
    expect(world(forehead).distanceTo(previewPos.forehead)).toBeLessThan(1e-5);
    expect(headMat.uFaceCenter.value.distanceTo(previewPos.faceCenter)).toBeLessThan(1e-5);

    // reset() resets skeletal proportion overrides (heightM) while preserving committed trait relocations!
    solver.reset();
    expect(bone('leftEye').position.distanceTo(leftEyeRest.clone().add(new Vector3(0.004, 0.005, 0.002)))).toBeLessThan(1e-6);
    expect(bone('rightEye').position.distanceTo(rightEyeRest.clone().add(new Vector3(-0.004, 0.005, 0.002)))).toBeLessThan(1e-6);
    expect(jaw.position.distanceTo(jawRest.clone().add(new Vector3(0, -0.006, 0.003)))).toBeLessThan(1e-6);
    expect(forehead.position.distanceTo(foreheadRest.clone().add(new Vector3(0, 0.007, 0.003)))).toBeLessThan(1e-6);
    expect(socketChest.position.distanceTo(chestRest.clone().add(new Vector3(0, 0.003, 0.008)))).toBeLessThan(1e-6);
    expect(socketBack.position.distanceTo(backRest.clone().add(new Vector3(0, 0.002, -0.006)))).toBeLessThan(1e-6);
    expect(socketWaist.position.distanceTo(waistRest.clone().add(new Vector3(0, -0.002, 0.005)))).toBeLessThan(1e-6);
    expect(headMat.uFaceCenter.value.distanceTo(previewPos.faceCenter)).toBeLessThan(1e-5);
    expect(fullSkeleton.boneInverses).not.toBe(originalInverses);

    // Explicit clearCommittedTraits restores the exact original pre-commit neutral bind pose and inverses.
    solver.reset({ clearCommittedTraits: true });
    expect(solver.hasCommittedTraitRelocation).toBe(false);
    expect(bone('leftEye').position).toEqual(leftEyeRest);
    expect(jaw.position).toEqual(jawRest);
    expect(forehead.position).toEqual(foreheadRest);
    expect(headMat.uFaceCenter.value).toEqual(baseFaceCenter);
    expect(fullSkeleton.boneInverses).toBe(originalInverses);

    applier.dispose();
    body.geometry.dispose();
    headMesh.geometry.dispose();
    headMat.dispose();
  });

  it('adopts already-committed trait relocations without double-shifting if AvatarProportionSolver is created after commitBakeTraits', () => {
    const { scene, skeleton, bone, forehead, baseHeightM } = rig();
    const body = makeSimpleMesh('Body', skeleton);
    const headMesh = makeSimpleMesh('Head', skeleton);
    scene.add(body, headMesh);
    const basis = makeVolumeBasis();

    const eyeRest = bone('leftEye').position.clone();
    const foreheadRest = forehead.position.clone();
    commitBakeTraits({ Body: body, Head: headMesh }, skeleton, basis, { browHeight: 1 });

    // Construct solver AFTER commitBakeTraits: it must adopt committed deltas from rest, never double-shift!
    const solver = new AvatarProportionSolver(scene, { baseHeightM });
    expect(solver.hasCommittedTraitRelocation).toBe(true);
    solver.apply({ heightM: baseHeightM, headScale: 1, cartoon01: DEFAULT_PROPORTIONS.cartoon01 });
    expect(bone('leftEye').position.distanceTo(eyeRest.clone().add(new Vector3(0.004, 0.005, 0.002)))).toBeLessThan(1e-6);
    expect(forehead.position.distanceTo(foreheadRest.clone().add(new Vector3(0, 0.007, 0.003)))).toBeLessThan(1e-6);

    solver.reset();
    expect(bone('leftEye').position.distanceTo(eyeRest.clone().add(new Vector3(0.004, 0.005, 0.002)))).toBeLessThan(1e-6);
    body.geometry.dispose();
    headMesh.geometry.dispose();
  });

  it.each(['protagonist-masculine', 'protagonist-feminine'] as const)(
    'separates modular-19 build volume from skeletal scaling and preserves < 1e-5 preview vs post-commit parity across all 7 sockets, 3 facial joints, and Cel ellipsoid (%s)',
    assetId => {
      const { scene, skeleton, bone, head, forehead, baseHeightM } = rig();
      const jaw = Object.assign(new Bone(), { name: 'jaw' });
      jaw.position.set(0, -0.025, 0.045);
      head.add(jaw);

      const socketHead = Object.assign(new Group(), { name: 'Socket_Head' });
      socketHead.position.set(0, 0.01, 0);
      const socketHeadTop = Object.assign(new Group(), { name: 'Socket_HeadTop' });
      socketHeadTop.position.set(0, 0.21, 0);
      const socketEyeBridge = Object.assign(new Group(), { name: 'Socket_EyeBridge' });
      socketEyeBridge.position.set(0, 0.065, 0.089);
      head.add(socketHead, socketHeadTop, socketEyeBridge);

      const socketChest = Object.assign(new Group(), { name: 'Socket_Chest' });
      socketChest.position.set(0, 0.085, 0.125);
      const socketBack = Object.assign(new Group(), { name: 'Socket_Back' });
      socketBack.position.set(0, 0.085, -0.102);
      const socketWaist = Object.assign(new Group(), { name: 'Socket_Waist' });
      socketWaist.position.set(0, 0.075, 0);
      bone('upperChest').add(socketChest, socketBack);
      bone('hips').add(socketWaist);
      scene.updateMatrixWorld(true);

      const allSockets: Record<(typeof CANONICAL_F3DT_SOCKETS)[number], Object3D> = {
        Socket_Head: socketHead,
        Socket_HeadTop: socketHeadTop,
        Socket_Forehead: forehead,
        Socket_EyeBridge: socketEyeBridge,
        Socket_Chest: socketChest,
        Socket_Back: socketBack,
        Socket_Waist: socketWaist,
      };

      const fullSkeleton = new Skeleton([...skeleton.bones, jaw]);
      const originalInverses = fullSkeleton.boneInverses;
      const savedInverses = originalInverses.map(m => m.clone());
      const body = makeSimpleMesh('Body', fullSkeleton);
      const headMesh = makeSimpleMesh('Head', fullSkeleton);
      scene.add(body, headMesh);

      const modularTraits: AvatarTraitEntry[] = MODULAR_TRAIT_IDS.map((name, idx): AvatarTraitEntry => ({
        name,
        scope: idx < MODULAR_BODY_TRAIT_IDS.length ? 'body' : 'face',
        meshes: name === 'build'
          ? { Body: { count: 1, scale: 0.025, indices: new Uint32Array([0]), deltas: new Float32Array([0.016, 0, 0.012]) } }
          : name === 'faceArchetype_heroic'
            ? { Head: { count: 1, scale: 0.015, indices: new Uint32Array([0]), deltas: new Float32Array([0.008, -0.003, 0.006]) } }
            : {},
        jointDeltas: name === 'eyeBrow_defined'
          ? { leftEye: [0.003, 0.004, 0.002], rightEye: [-0.003, 0.004, 0.002] }
          : name === 'jawChin_strong'
            ? { jaw: [0, -0.005, 0.003] }
            : {},
        socketDeltas: name === 'build'
          ? { Socket_Chest: [0, 0.004, 0.01], Socket_Back: [0, 0.002, -0.008], Socket_Waist: [0, -0.002, 0.006] }
          : name === 'faceArchetype_heroic'
            ? {
              Socket_Head: [0, 0.003, 0.001],
              Socket_HeadTop: [0, 0.005, 0],
              Socket_Forehead: [0, 0.004, 0.003],
              Socket_EyeBridge: [0, 0.002, 0.002],
            }
            : {},
      }));
      const basis = parseTraitBasis(serializeTraitBasis({
        version: 1,
        assetId,
        tier: 'desktop',
        quantization: 'float32',
        meshes: { Body: { vertexCount: 3 }, Head: { vertexCount: 3 } },
        traits: modularTraits,
      }));
      expect(basis.basisKind).toBe('modular-19');

      const baseFaceCenter = new Vector3(0, 1.61, 0.01);
      const baseFaceRadii = new Vector3(0.09, 0.12, 0.1);
      const headMat = createAvatarMaterial({ mode: 'cel', faceCenter: baseFaceCenter, faceRadii: baseFaceRadii });
      const solver = new AvatarProportionSolver(scene, {
        baseHeightM,
        skeleton: fullSkeleton,
        traitBasis: basis,
        headMaterials: [headMat],
        baseFaceCenter,
        baseFaceRadii,
      });
      expect(solver.isTraitBasisActive).toBe(true);

      // Verify zero muscle/weight skeletal double-dipping on modular-19 bases.
      solver.apply({ heightM: baseHeightM, muscle: 0, weight: 0 });
      const lowChestX = scale(bone('upperChest')).x;
      solver.apply({ heightM: baseHeightM, muscle: 1, weight: 1 });
      expect(scale(bone('upperChest')).x).toBeCloseTo(lowChestX, 9);

      const recipe: AvatarRecipe = {
        ...DEFAULT_AVATAR_RECIPE,
        bodyType: assetId === 'protagonist-feminine' ? 'feminine' : 'masculine',
        heroAssetId: assetId,
        proportions: {
          ...DEFAULT_AVATAR_RECIPE.proportions,
          heightM: 1.85,
          build01: 0.9,
          age01: 0.5,
          muscle: 0.9,
          weight: 0.9,
        },
        faceFeatures: {
          faceArchetype: 'heroic',
          eyeBrowVariant: 'defined',
          noseVariant: 'broad',
          jawChinVariant: 'strong',
          lipVariant: 'full',
        },
      };

      const applier = new AvatarTraitApplier(basis, { Body: body, Head: headMesh });
      const preview = applier.applyPreview(recipe);
      solver.apply(recipe, { traitResult: preview });

      const previewWorld = {
        leftEye: world(bone('leftEye')),
        rightEye: world(bone('rightEye')),
        jaw: world(jaw),
        sockets: Object.fromEntries(CANONICAL_F3DT_SOCKETS.map(k => [k, world(allSockets[k])])),
        faceCenter: headMat.uFaceCenter.value.clone(),
        faceRadii: headMat.uFaceRadii.value.clone(),
        eyeInverse: fullSkeleton.boneInverses[fullSkeleton.bones.indexOf(bone('leftEye'))]!.clone(),
      };

      // Commit directly from the AvatarRecipe: must match preview with < 1e-5 parity and zero double-relocation!
      commitBakeTraits({ Body: body, Head: headMesh }, fullSkeleton, basis, recipe);
      expect(solver.hasCommittedTraitRelocation).toBe(true);
      expect(originalInverses).toEqual(savedInverses);

      expect(world(bone('leftEye')).distanceTo(previewWorld.leftEye)).toBeLessThan(1e-5);
      expect(world(bone('rightEye')).distanceTo(previewWorld.rightEye)).toBeLessThan(1e-5);
      expect(world(jaw).distanceTo(previewWorld.jaw)).toBeLessThan(1e-5);
      for (const sock of CANONICAL_F3DT_SOCKETS) {
        expect(world(allSockets[sock]).distanceTo(previewWorld.sockets[sock]!)).toBeLessThan(1e-5);
      }
      expect(headMat.uFaceCenter.value.distanceTo(previewWorld.faceCenter)).toBeLessThan(1e-5);
      expect(headMat.uFaceRadii.value.distanceTo(previewWorld.faceRadii)).toBeLessThan(1e-5);
      expect(fullSkeleton.boneInverses[fullSkeleton.bones.indexOf(bone('leftEye'))]!.equals(previewWorld.eyeInverse)).toBe(true);

      // Re-applying recipe after commit keeps identical < 1e-5 parity.
      solver.apply(recipe);
      for (const sock of CANONICAL_F3DT_SOCKETS) {
        expect(world(allSockets[sock]).distanceTo(previewWorld.sockets[sock]!)).toBeLessThan(1e-5);
      }

      // Full reset clears committed modular trait relocation cleanly.
      solver.reset({ clearCommittedTraits: true });
      expect(solver.hasCommittedTraitRelocation).toBe(false);
      expect(fullSkeleton.boneInverses).toBe(originalInverses);
      expect(headMat.uFaceCenter.value).toEqual(baseFaceCenter);

      applier.dispose();
      body.geometry.dispose();
      headMesh.geometry.dispose();
      headMat.dispose();
    },
  );
});
