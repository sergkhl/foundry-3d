import { readdirSync, readFileSync } from 'node:fs';
import { dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { assert, describe, expect, it, vi } from 'vitest';
import {
  AttachedBindMode, Bone, BoxGeometry, BufferGeometry, Color, CompressedTexture, DoubleSide,
  Float32BufferAttribute, Group, LinearSRGBColorSpace, Matrix4, Mesh, MeshStandardMaterial,
  PlaneGeometry, RGBA_ASTC_4x4_Format, Scene, Skeleton, SkinnedMesh, SphereGeometry,
  Uint16BufferAttribute, Uint8BufferAttribute, Vector3,
} from 'three/webgpu';
import * as mainExports from '../index.ts';
import * as clothExports from '../cloth/index.ts';
import * as clothConfigExports from '../cloth/declarativeClothConfig.ts';
import {
  ARKIT_NAMES, AvatarLiveRig, AvatarMaterial, CageProjector, DEFAULT_AVATAR_RECIPE,
  MODULAR_BODY_TRAIT_IDS, MODULAR_TRAIT_IDS, MODULAR_WEARABLE_SLOTS, bakeAvatar,
  createAvatarHairMaterial, createAvatarMaterial, createRigidSocketBatch,
  isSeparableClothPanelMesh, parseTraitBasis, resolveDeleteGroupRegionMask, serializeTraitBasis,
  type AvatarRecipe, type AvatarTraitEntry, type DeleteGroup,
} from '../index.ts';
import {
  DECLARATIVE_CLOTH_MAX_ACTIVE_PANELS, DECLARATIVE_CLOTH_MAX_VERTICES,
  DEFAULT_DECLARATIVE_CLOTH_PARAMS, DeclarativeClothController, createDeclarativeClothController,
  mountDeclarativeClothWearable, parseDeclarativeClothConfig,
  type BoneConvexHull, type BoneConvexHullSet, type DeclarativeClothSimConfig,
} from '../cloth/index.ts';

const THIS_DIR = dirname(fileURLToPath(import.meta.url));
const SRC_ROOT = resolve(THIS_DIR, '..');

function collectNonClothNonTestTsFiles(dir: string): string[] {
  const out: string[] = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === 'cloth' || entry.name === '__tests__') continue;
      out.push(...collectNonClothNonTestTsFiles(full));
    } else if (entry.name.endsWith('.ts') && !entry.name.endsWith('.test.ts') && !entry.name.endsWith('.d.ts')) {
      out.push(full);
    }
  }
  return out.sort();
}

function makeCloakBodyRig() {
  const root = new Group();
  root.position.set(0.15, 0, -0.2);
  const hips = Object.assign(new Bone(), { name: 'hips' });
  const chest = Object.assign(new Bone(), { name: 'chest' });
  const upperChest = Object.assign(new Bone(), { name: 'upperChest' });
  const leftLeg = Object.assign(new Bone(), { name: 'leftUpperLeg' });
  const rightLeg = Object.assign(new Bone(), { name: 'rightUpperLeg' });
  hips.position.y = 0.98;
  chest.position.y = 0.22;
  upperChest.position.y = 0.20;
  leftLeg.position.set(0.10, -0.08, 0);
  rightLeg.position.set(-0.10, -0.08, 0);
  hips.add(chest, leftLeg, rightLeg);
  chest.add(upperChest);

  const geometry = new BufferGeometry();
  const sphere = new SphereGeometry(1, 14, 8);
  const unit = sphere.getAttribute('position');
  const points: number[] = [];
  const joints: number[] = [];
  const weights: number[] = [];
  const addPart = (id: number, x: number, y: number, rx: number, ry: number, rz: number) => {
    for (let i = 0; i < unit.count; i++) {
      points.push(x + rx * unit.getX(i), y + ry * unit.getY(i), rz * unit.getZ(i));
      joints.push(id, 0, 0, 0);
      weights.push(1, 0, 0, 0);
    }
  };
  addPart(0, 0, 0.98, 0.17, 0.14, 0.11);
  addPart(1, 0, 1.20, 0.18, 0.16, 0.12);
  addPart(2, 0, 1.40, 0.20, 0.14, 0.12);
  addPart(3, 0.10, 0.68, 0.085, 0.28, 0.09);
  addPart(4, -0.10, 0.68, 0.085, 0.28, 0.09);
  geometry.setAttribute('position', new Float32BufferAttribute(points, 3));
  geometry.setAttribute('skinIndex', new Uint16BufferAttribute(joints, 4));
  geometry.setAttribute('skinWeight', new Float32BufferAttribute(weights, 4));

  const body = new SkinnedMesh(geometry, new MeshStandardMaterial());
  body.name = 'Body';
  body.add(hips);
  root.add(body);
  root.updateMatrixWorld(true);
  body.bind(new Skeleton([hips, chest, upperChest, leftLeg, rightLeg]));
  sphere.dispose();
  return { root, body, hips, chest, upperChest, leftLeg, rightLeg };
}

/**
 * Build a 256-vert (16x16 grid) sweeping open-front survey cloak panel draped behind
 * the avatar (-Z side, clearing the torso/legs with skinMarginM = 0.024 + particleRadiusM = 0.009)
 * paired with a Tier-0 skinned `Cloak_Yoke`.
 */
function makeSurveyCloakWearable(
  skeleton: Skeleton,
  bindMatrix: Matrix4,
  options: { segX?: number; segY?: number; withColor?: boolean; withUv?: boolean; panelName?: string } = {},
) {
  const segX = options.segX ?? 15;
  const segY = options.segY ?? 15;
  const wearableRoot = new Group();
  wearableRoot.name = 'explorer-survey-cloak';

  // Sweeping open-front back cloak panel curving around the back (-Z) clear of the 0.12m body depth + 0.033m margin.
  const panelGeo = new PlaneGeometry(0.56, 1.02, segX, segY);
  const pos = panelGeo.getAttribute('position');
  const uv = panelGeo.getAttribute('uv');
  const count = pos.count;
  const joints = new Uint16BufferAttribute(count * 4, 4);
  const weights = new Float32BufferAttribute(count * 4, 4);
  const colors = new Float32BufferAttribute(count * 4, 4);

  for (let i = 0; i < count; i++) {
    const u = uv.getX(i);
    const v = uv.getY(i);
    // Curve gently around the back (-Z) so the panel starts clear of upperChest/hips/legs.
    const angle = (u - 0.5) * 1.15;
    const radius = 0.195 + (1 - v) * 0.075;
    const x = Math.sin(angle) * radius * 1.35;
    const y = 0.44 + v * 1.02;
    const z = -Math.cos(angle) * radius - 0.035;
    pos.setXYZ(i, x, y, z);

    const upperW = Math.max(0, Math.min(1, (v - 0.55) / 0.45));
    const chestW = Math.max(0, Math.min(1, 1 - Math.abs(v - 0.55) / 0.45)) * (1 - upperW);
    const hipW = Math.max(0, 1 - upperW - chestW);
    joints.setXYZW(i, 2, 1, 0, 0);
    weights.setXYZW(i, upperW, chestW, hipW, 0);

    // COLOR_0.r freedom ramp: 0 at collar (v >= 0.93), smoothly ramping to 1 toward lower hem.
    const freedom = v >= 0.93 ? 0 : Math.min(1, Math.max(0, (0.93 - v) / 0.35));
    colors.setXYZW(i, freedom, 1, 1, 1);
  }
  panelGeo.computeVertexNormals();
  panelGeo.setAttribute('skinIndex', joints);
  panelGeo.setAttribute('skinWeight', weights);
  if (options.withColor !== false) panelGeo.setAttribute('color', colors);
  if (options.withUv === false) panelGeo.deleteAttribute('uv');

  const panelMesh = new SkinnedMesh(panelGeo, new MeshStandardMaterial({ side: DoubleSide }));
  panelMesh.name = options.panelName ?? 'Cloak_Panel';
  panelMesh.userData = { foundryClothPanel: true };
  panelMesh.bind(skeleton, bindMatrix);

  const yokeGeo = new PlaneGeometry(0.42, 0.18, 4, 2).translate(0, 1.46, -0.04);
  const yokeCount = yokeGeo.getAttribute('position').count;
  const yokeJoints = new Uint16BufferAttribute(yokeCount * 4, 4);
  const yokeWeights = new Float32BufferAttribute(yokeCount * 4, 4);
  for (let i = 0; i < yokeCount; i++) {
    yokeJoints.setXYZW(i, 2, 0, 0, 0);
    yokeWeights.setXYZW(i, 1, 0, 0, 0);
  }
  yokeGeo.setAttribute('skinIndex', yokeJoints);
  yokeGeo.setAttribute('skinWeight', yokeWeights);
  const yokeMesh = new SkinnedMesh(yokeGeo, new MeshStandardMaterial());
  yokeMesh.name = 'Cloak_Yoke';
  yokeMesh.bind(skeleton, bindMatrix);

  wearableRoot.add(yokeMesh, panelMesh);
  return { wearableRoot, panelMesh, yokeMesh, panelGeo, yokeGeo };
}

function surfaceDistance(p: Vector3, hulls: BoneConvexHullSet, local: Vector3): number {
  let clearance = Infinity;
  for (const hull of hulls.hulls) {
    local.copy(p).applyMatrix4(hull.matrixWorldInverse);
    let faceDistance = -Infinity;
    for (const face of hull.planes) faceDistance = Math.max(faceDistance, local.dot(face.normal) - face.distance);
    clearance = Math.min(clearance, faceDistance);
  }
  return clearance;
}

function createTriangleClipper() {
  const first = Array.from({ length: 3 + 32 }, () => new Vector3());
  const second = first.map(() => new Vector3());
  return (hull: BoneConvexHull, a: Vector3, b: Vector3, c: Vector3): boolean => {
    let polygon = first, out = second, count = 3;
    polygon[0]!.copy(a).applyMatrix4(hull.matrixWorldInverse);
    polygon[1]!.copy(b).applyMatrix4(hull.matrixWorldInverse);
    polygon[2]!.copy(c).applyMatrix4(hull.matrixWorldInverse);
    for (let k = 0; k < hull.planes.length; k++) {
      const plane = hull.planes[k]!;
      let prev = polygon[count - 1]!, d0 = plane.normal.dot(prev) - plane.distance;
      let written = 0;
      for (let j = 0; j < count; j++) {
        const next = polygon[j]!, d1 = plane.normal.dot(next) - plane.distance;
        if ((d0 < 0) !== (d1 < 0)) out[written++]!.lerpVectors(prev, next, d0 / (d0 - d1));
        if (d1 < 0) out[written++]!.copy(next);
        prev = next;
        d0 = d1;
      }
      if (written < 3) return false;
      count = written;
      polygon = out;
      out = polygon === first ? second : first;
    }
    return true;
  };
}

function makeSimpleSkeleton(...names: string[]) {
  const bones = names.map(name => Object.assign(new Bone(), { name }));
  for (const child of bones.slice(1)) bones[0]!.add(child);
  return new Skeleton(bones);
}

function makeSkinnedTriangles(skeleton: Skeleton, triangles = 1, options: {
  head?: boolean;
  name?: string;
  material?: MeshStandardMaterial | AvatarMaterial;
} = {}) {
  const g = new BufferGeometry();
  const n = triangles * 3;
  const p = new Float32BufferAttribute(n * 3, 3);
  const uv = new Float32BufferAttribute(n * 2, 2);
  const weights = new Float32BufferAttribute(n * 4, 4);
  for (let i = 0; i < n; i++) {
    const x = Number(i % 3 === 1);
    const y = Number(i % 3 === 2);
    p.setXYZ(i, Math.floor(i / 3) * 2 + x, y, 0);
    uv.setXY(i, x, y);
    weights.setXYZW(i, 1, 0, 0, 0);
  }
  g.setAttribute('position', p);
  g.setAttribute('uv', uv);
  g.setAttribute('skinWeight', weights);
  g.setAttribute('skinIndex', new Uint16BufferAttribute(n * 4, 4));
  g.setIndex(Array.from({ length: n }, (_, i) => i));
  if (options.head) {
    g.morphTargetsRelative = true;
    g.morphAttributes.position = ARKIT_NAMES.map(name => Object.assign(new Float32BufferAttribute(n * 3, 3), { name }));
  }
  const mesh = new SkinnedMesh(g, options.material ?? new MeshStandardMaterial());
  if (options.name) mesh.name = options.name;
  mesh.bind(skeleton, new Matrix4());
  return mesh;
}

function makeKtx(seed: number, size = 4, linear = false) {
  const tex = new CompressedTexture([{
    width: size, height: size, data: new Uint8Array(size * size).fill(seed),
  }], size, size, RGBA_ASTC_4x4_Format);
  if (linear) {
    tex.colorSpace = LinearSRGBColorSpace;
    tex.premultiplyAlpha = false;
  }
  return tex;
}

describe('Declarative cloth manifest parsing & >300-vert rejection', () => {
  it('parses metadata.clothSim, glTF extras, and direct configs with locked defaults', () => {
    expect(DECLARATIVE_CLOTH_MAX_VERTICES).toBe(300);
    expect(DECLARATIVE_CLOTH_MAX_ACTIVE_PANELS).toBe(1);

    const fromManifest = parseDeclarativeClothConfig({
      id: 'explorer-survey-cloak',
      metadata: {
        clothSim: {
          panelMesh: 'Cloak_Panel',
          yokeMesh: 'Cloak_Yoke',
          anchorBone: 'upperChest',
          vertexCount: 256,
          hullBones: ['hips', 'chest', 'upperChest', 'leftUpperLeg', 'rightUpperLeg', 'chest'],
        },
      },
    });
    expect(fromManifest).toEqual({
      panelMesh: 'Cloak_Panel',
      yokeMesh: 'Cloak_Yoke',
      anchorBone: 'upperChest',
      vertexCount: 256,
      ...DEFAULT_DECLARATIVE_CLOTH_PARAMS,
      hullBones: ['hips', 'chest', 'upperChest', 'leftUpperLeg', 'rightUpperLeg'],
    });

    // Supports glTF extras wrapper, userData wrapper, and direct config objects.
    expect(parseDeclarativeClothConfig({
      extras: { clothSim: { panelMesh: 'Cloak_Panel', anchorBone: 'upperChest', vertexCount: 300 } },
    })).toMatchObject({ panelMesh: 'Cloak_Panel', anchorBone: 'upperChest', vertexCount: 300 });

    expect(parseDeclarativeClothConfig({
      userData: { clothSim: { panelMesh: 'Cloak_Panel', anchorBone: 'upperChest', maxActivePanels: 4 } },
    })).toMatchObject({ panelMesh: 'Cloak_Panel', maxActivePanels: 1 });

    expect(parseDeclarativeClothConfig({
      panelMesh: 'Cloak_Panel',
      anchorBone: 'upperChest',
      pinUvVThreshold: 0.91,
      skinMarginM: 0.02,
      substeps: 3,
      iterations: 2,
    })).toMatchObject({
      panelMesh: 'Cloak_Panel',
      anchorBone: 'upperChest',
      pinUvVThreshold: 0.91,
      skinMarginM: 0.02,
      substeps: 3,
      iterations: 2,
    });
  });

  it('hard-rejects dense meshes (> 300 verts) and malformed or disabled configs', () => {
    const validBase = { panelMesh: 'Cloak_Panel', anchorBone: 'upperChest' };
    expect(parseDeclarativeClothConfig({ clothSim: { ...validBase, vertexCount: 301 } })).toBeNull();
    expect(parseDeclarativeClothConfig({ clothSim: { ...validBase, vertexCount: 1800 } })).toBeNull();
    expect(parseDeclarativeClothConfig({ clothSim: { ...validBase, vertexCount: 2 } })).toBeNull();
    expect(parseDeclarativeClothConfig({ clothSim: { ...validBase, vertexCount: 256.5 } })).toBeNull();
    expect(parseDeclarativeClothConfig({ clothSim: { ...validBase, vertexCount: Number.NaN } })).toBeNull();
    expect(parseDeclarativeClothConfig({ clothSim: { ...validBase, enabled: false } })).toBeNull();
    expect(parseDeclarativeClothConfig({ clothSim: { ...validBase, yokeMesh: 'Cloak_Panel' } })).toBeNull();
    expect(parseDeclarativeClothConfig({ clothSim: { ...validBase, fallback: 'custom' } })).toBeNull();
    expect(parseDeclarativeClothConfig({ clothSim: { ...validBase, maxActivePanels: 0 } })).toBeNull();
    expect(parseDeclarativeClothConfig({ clothSim: { ...validBase, damping: 1.5 } })).toBeNull();
    expect(parseDeclarativeClothConfig({ clothSim: { ...validBase, substeps: 0 } })).toBeNull();
    expect(parseDeclarativeClothConfig({ clothSim: { ...validBase, hullBones: ['hips', ''] } })).toBeNull();
    expect(parseDeclarativeClothConfig({ clothSim: { panelMesh: '', anchorBone: 'upperChest' } })).toBeNull();
    expect(parseDeclarativeClothConfig({ clothSim: { panelMesh: 'Cloak_Panel' } })).toBeNull();
    expect(parseDeclarativeClothConfig({ metadata: {} })).toBeNull();
    expect(parseDeclarativeClothConfig(null)).toBeNull();
    expect(parseDeclarativeClothConfig('invalid')).toBeNull();
  });
});

describe('Zero-byte cloth static import isolation guard', () => {
  it('guarantees index.ts, avatarCustomizerEngine.ts, and all non-cloth modules never statically import ./cloth/', () => {
    const nonClothFiles = collectNonClothNonTestTsFiles(SRC_ROOT);
    expect(nonClothFiles.length).toBeGreaterThan(15);

    const staticClothImportRe = /\b(?:import|export)\s+(?:type\s+)?[\s\S]*?\bfrom\s+['"](?:\.\.?\/cloth(?:\/[^'"]*)?|@foundry-3d\/avatar-face-runtime\/cloth)['"]/g;
    const violations: string[] = [];
    for (const absPath of nonClothFiles) {
      const content = readFileSync(absPath, 'utf8');
      if (staticClothImportRe.test(content)) {
        violations.push(relative(SRC_ROOT, absPath));
      }
      staticClothImportRe.lastIndex = 0;
    }
    expect(violations).toEqual([]);

    // Runtime surface check: cloth symbols exist ONLY on the /cloth subpath entrypoint.
    const clothOnlySymbols = [
      'OpenClothSim',
      'buildBoneConvexHulls',
      'shouldEnableOpenClothSim',
      'parseDeclarativeClothConfig',
      'parseDeclarativeClothSimConfig',
      'mountDeclarativeClothWearable',
      'DeclarativeClothController',
      'createDeclarativeClothController',
    ] as const;
    for (const symbol of clothOnlySymbols) {
      expect(symbol in mainExports).toBe(false);
      expect(symbol in clothExports).toBe(true);
    }

    // Zero-XPBD ./cloth-config subpath must have 0 imports of three or OpenClothSim.
    const configSource = readFileSync(resolve(SRC_ROOT, 'cloth/declarativeClothConfig.ts'), 'utf8');
    expect(configSource).not.toMatch(/\bfrom\s+['"](?:three|\.\.?\/openClothSim|\.\.?\/convexHullCollider)/);
    expect(clothConfigExports.parseDeclarativeClothConfig).toBe(parseDeclarativeClothConfig);
    expect(clothConfigExports.parseDeclarativeClothSimConfig).toBe(parseDeclarativeClothConfig);
    expect(clothConfigExports.DECLARATIVE_CLOTH_MAX_VERTICES).toBe(DECLARATIVE_CLOTH_MAX_VERTICES);
    expect(clothConfigExports.DECLARATIVE_CLOTH_MAX_ACTIVE_PANELS).toBe(DECLARATIVE_CLOTH_MAX_ACTIVE_PANELS);
    expect(clothConfigExports.DEFAULT_DECLARATIVE_CLOTH_PARAMS).toBe(DEFAULT_DECLARATIVE_CLOTH_PARAMS);
    expect('OpenClothSim' in clothConfigExports).toBe(false);
    expect('mountDeclarativeClothWearable' in clothConfigExports).toBe(false);
    const pkg = JSON.parse(readFileSync(resolve(SRC_ROOT, '../package.json'), 'utf8')) as {
      exports: Record<string, { types: string; default: string }>;
    };
    expect(pkg.exports['./cloth-config']).toEqual({
      types: './dist/cloth/declarativeClothConfig.d.ts',
      default: './dist/cloth/declarativeClothConfig.js',
    });
  });
});

describe('mountDeclarativeClothWearable & Desktop-Ultra 256-vert open-front cloak simulation', () => {
  const cloakConfig: DeclarativeClothSimConfig = {
    panelMesh: 'Cloak_Panel',
    yokeMesh: 'Cloak_Yoke',
    anchorBone: 'upperChest',
    vertexCount: 256,
    pinUvVThreshold: 0.93,
    maxDistanceM: 0.28,
    particleRadiusM: 0.009,
    damping: 0.036,
    poseDamping: 0.09,
    friction: 0.14,
    substeps: 4,
    iterations: 3,
    stretchCompliance: 1e-5,
    bendCompliance: 0.24,
    hullBones: ['hips', 'chest', 'upperChest', 'leftUpperLeg', 'rightUpperLeg'],
    skinMarginM: 0.024,
    fallback: 'VRMC_springBone',
    maxActivePanels: 1,
  };

  it('returns null on standard and mobile tiers (VRMC_springBone fallback) and rejects >300-vert meshes', () => {
    const rig = makeCloakBodyRig();
    const cloak = makeSurveyCloakWearable(rig.body.skeleton, rig.body.bindMatrix);
    rig.root.add(cloak.wearableRoot);

    for (const tier of ['standard', 'mobile'] as const) {
      expect(mountDeclarativeClothWearable({
        tier,
        wearableRoot: cloak.wearableRoot,
        bodyMesh: rig.body,
        config: cloakConfig,
      })).toBeNull();
      expect(cloak.panelMesh.geometry).toBe(cloak.panelGeo);
      expect(cloak.yokeMesh.geometry).toBe(cloak.yokeGeo);
    }

    // Explicit optIn=false also returns null on desktop-ultra.
    expect(mountDeclarativeClothWearable({
      tier: 'desktop-ultra',
      optIn: false,
      wearableRoot: cloak.wearableRoot,
      bodyMesh: rig.body,
      config: cloakConfig,
    })).toBeNull();

    // Dense 324-vert panel (> 300 hard cap) is rejected even when manifest omits vertexCount.
    const denseCloak = makeSurveyCloakWearable(rig.body.skeleton, rig.body.bindMatrix, { segX: 17, segY: 17 });
    expect(denseCloak.panelGeo.getAttribute('position').count).toBe(324);
    expect(mountDeclarativeClothWearable({
      tier: 'desktop-ultra',
      wearableRoot: denseCloak.wearableRoot,
      bodyMesh: rig.body,
      config: { panelMesh: 'Cloak_Panel', anchorBone: 'upperChest' },
    })).toBeNull();
    expect(denseCloak.panelMesh.geometry).toBe(denseCloak.panelGeo);
  });

  it('enforces hard <= 1 active XPBD cloth panel cap across swaps, bodyMesh reuse, and controller downgrades', () => {
    const rig = makeCloakBodyRig();
    const cloakA = makeSurveyCloakWearable(rig.body.skeleton, rig.body.bindMatrix, { segX: 7, segY: 7 });
    const cloakB = makeSurveyCloakWearable(rig.body.skeleton, rig.body.bindMatrix, { segX: 7, segY: 7 });
    rig.root.add(cloakA.wearableRoot, cloakB.wearableRoot);

    const controller = createDeclarativeClothController();
    expect(controller).toBeInstanceOf(DeclarativeClothController);
    expect(controller.activeCount).toBe(0);

    const handleA = controller.mount({
      tier: 'desktop-ultra',
      wearableRoot: cloakA.wearableRoot,
      bodyMesh: rig.body,
      metadata: { clothSim: { ...cloakConfig, vertexCount: 64 } },
    });
    expect(handleA).not.toBeNull();
    expect(controller.activeCount).toBe(1);
    expect(handleA!.inspect()).toMatchObject({
      enabled: true,
      disposed: false,
      activePanels: 1,
      panelMeshName: 'Cloak_Panel',
      yokeMeshName: 'Cloak_Yoke',
      anchorBone: 'upperChest',
      particleCount: 64,
    });
    expect(cloakA.panelMesh.geometry).not.toBe(cloakA.panelGeo);
    expect(cloakA.yokeMesh.geometry).toBe(cloakA.yokeGeo);

    // Mounting cloakB automatically disposes cloakA so <= 1 XPBD panel is ever active.
    const handleB = controller.mount({
      tier: 'desktop-ultra',
      wearableRoot: cloakB.wearableRoot,
      bodyMesh: rig.body,
      config: { ...cloakConfig, vertexCount: 64 },
    });
    expect(handleB).not.toBeNull();
    expect(handleA!.disposed).toBe(true);
    expect(handleA!.inspect().activePanels).toBe(0);
    expect(cloakA.panelMesh.geometry).toBe(cloakA.panelGeo);
    expect(controller.activeCount).toBe(1);
    expect(controller.activeHandle).toBe(handleB);

    // Direct functional call on the same bodyMesh (even without passing previousHandle) also enforces <= 1 cap.
    const handleA2 = mountDeclarativeClothWearable({
      tier: 'ultra',
      wearableRoot: cloakA.wearableRoot,
      bodyMesh: rig.body,
      config: { ...cloakConfig, vertexCount: 64 },
    });
    expect(handleA2).not.toBeNull();
    expect(handleB!.disposed).toBe(true);
    expect(cloakB.panelMesh.geometry).toBe(cloakB.panelGeo);

    // Downgrading to standard disposes the active handle cleanly and restores geometry.
    expect(mountDeclarativeClothWearable({
      tier: 'standard',
      wearableRoot: cloakA.wearableRoot,
      bodyMesh: rig.body,
      config: { ...cloakConfig, vertexCount: 64 },
      previousHandle: handleA2,
    })).toBeNull();
    expect(handleA2!.disposed).toBe(true);
    expect(cloakA.panelMesh.geometry).toBe(cloakA.panelGeo);
    expect(controller.activeCount).toBe(0);
    controller.dispose();
  });

  it('supports UV-only pinning and COLOR_0.r-only pinning cleanly', () => {
    const rig = makeCloakBodyRig();
    const uvOnly = makeSurveyCloakWearable(rig.body.skeleton, rig.body.bindMatrix, { segX: 5, segY: 5, withColor: false });
    const colorOnly = makeSurveyCloakWearable(rig.body.skeleton, rig.body.bindMatrix, { segX: 5, segY: 5, withUv: false });
    rig.root.add(uvOnly.wearableRoot, colorOnly.wearableRoot);

    const h1 = mountDeclarativeClothWearable({
      tier: 'desktop-ultra',
      wearableRoot: uvOnly.wearableRoot,
      bodyMesh: rig.body,
      config: { panelMesh: 'Cloak_Panel', anchorBone: 'upperChest', pinUvVThreshold: 0.93 },
    });
    expect(h1).not.toBeNull();
    h1!.step(1 / 60);
    expect(h1!.inspect().particleCount).toBe(36);
    h1!.dispose();

    const h2 = mountDeclarativeClothWearable({
      tier: 'desktop-ultra',
      wearableRoot: colorOnly.wearableRoot,
      bodyMesh: rig.body,
      config: { panelMesh: 'Cloak_Panel', anchorBone: 'upperChest', pinUvVThreshold: 0.93 },
    });
    expect(h2).not.toBeNull();
    h2!.step(1 / 60);
    expect(h2!.inspect().particleCount).toBe(36);
    h2!.dispose();
  });

  it('runs 300 animated steps on a 256-vert open-front cloak panel in <= 1.2 ms/step avg CPU with 0 hull penetrations and 0 NaN', () => {
    const rig = makeCloakBodyRig();
    const cloak = makeSurveyCloakWearable(rig.body.skeleton, rig.body.bindMatrix, { segX: 15, segY: 15 });
    rig.root.add(cloak.wearableRoot);

    const handle = mountDeclarativeClothWearable({
      tier: 'desktop-ultra',
      wearableRoot: cloak.wearableRoot,
      bodyMesh: rig.body,
      metadata: { clothSim: cloakConfig },
    });
    expect(handle).not.toBeNull();
    expect(handle!.yokeMesh).toBe(cloak.yokeMesh);
    expect(cloak.yokeMesh.geometry).toBe(cloak.yokeGeo);
    expect(handle!.inspect()).toMatchObject({
      enabled: true,
      particleCount: 256,
      hullCount: 5,
      activePanels: 1,
    });

    const animate = (frame: number) => {
      const t = frame / 60;
      rig.hips.rotation.set(0.08 * Math.sin(5 * t), 0.35 * Math.sin(3.5 * t), 0.06 * Math.sin(4.2 * t));
      rig.hips.position.y = 0.98 + 0.06 * Math.max(0, Math.sin(6 * t));
      rig.chest.rotation.set(0.08 * Math.sin(6.5 * t), 0.22 * Math.sin(4.8 * t), 0.05 * Math.sin(5.1 * t));
      rig.upperChest.rotation.set(0.05 * Math.sin(7 * t), 0.14 * Math.sin(5.3 * t), 0);
      rig.leftLeg.rotation.x = 0.48 * Math.sin(6 * t);
      rig.rightLeg.rotation.x = -rig.leftLeg.rotation.x;
      handle!.setWind(2.4 * Math.sin(3.1 * t), 0, -3.5 + 2.2 * Math.cos(2.7 * t));
      rig.root.updateMatrixWorld(true);
    };

    // Warm up JIT before measuring 300 animated steps (avoids cold bytecode bias under parallel workers).
    for (let i = 0; i < 120; i++) {
      animate(i);
      handle!.step(1 / 60);
    }
    handle!.resetToPose();

    const frames = 300;
    const bindPos = cloak.panelGeo.getAttribute('position');
    const bindUv = cloak.panelGeo.getAttribute('uv');
    const index = cloak.panelGeo.index!;
    const p = new Vector3();
    const anchor = new Vector3();
    const local = new Vector3();
    const world = Array.from({ length: bindPos.count }, () => new Vector3());
    const intersects = createTriangleClipper();

    const wallSamples: number[] = [];
    let totalWallMs = 0;
    let totalCpuUs = 0;
    let minClearanceM = Infinity;
    let maxPinErrorM = 0;
    let maxSwingM = 0;
    let penetrations = 0;
    let nanCount = 0;

    for (let frame = 0; frame < frames; frame++) {
      animate(frame);
      const cpuBefore = process.cpuUsage();
      const t0 = performance.now();
      handle!.step(1 / 60);
      const wallMs = performance.now() - t0;
      const cpuDelta = process.cpuUsage(cpuBefore);
      totalWallMs += wallMs;
      totalCpuUs += cpuDelta.user + cpuDelta.system;
      wallSamples.push(wallMs);

      const normals = cloak.panelMesh.geometry.getAttribute('normal');
      for (let i = 0; i < bindPos.count; i++) {
        cloak.panelMesh.getVertexPosition(i, p).applyMatrix4(cloak.panelMesh.matrixWorld);
        cloak.panelMesh.applyBoneTransform(i, anchor.fromBufferAttribute(bindPos, i)).applyMatrix4(cloak.panelMesh.matrixWorld);
        const nx = normals.getX(i), ny = normals.getY(i), nz = normals.getZ(i);
        if (!Number.isFinite(p.x + p.y + p.z + nx + ny + nz)) {
          nanCount++;
          continue;
        }
        world[i]!.copy(p);
        const clearance = surfaceDistance(p, handle!.hulls!, local);
        minClearanceM = Math.min(minClearanceM, clearance);
        if (clearance < 0) penetrations++;
        if (bindUv.getY(i) >= 0.93) {
          maxPinErrorM = Math.max(maxPinErrorM, p.distanceTo(anchor));
        } else {
          maxSwingM = Math.max(maxSwingM, p.distanceTo(anchor));
        }
      }

      for (let k = 0; k < index.count; k += 3) {
        const a = world[index.getX(k)]!;
        const b = world[index.getX(k + 1)]!;
        const c = world[index.getX(k + 2)]!;
        for (const hull of handle!.hulls!.hulls) {
          if (intersects(hull, a, b, c)) penetrations++;
        }
      }
    }

    const avgCpuStepMs = (totalCpuUs / 1000) / frames;
    const avgWallStepMs = totalWallMs / frames;
    const sortedWall = wallSamples.slice().sort((a, b) => a - b);
    const medianWallStepMs = sortedWall[Math.floor(sortedWall.length * 0.5)]!;
    console.log('declarativeCloth 256-vert cloak 300 steps', {
      avgCpuStepMs: Number(avgCpuStepMs.toFixed(4)),
      medianWallStepMs: Number(medianWallStepMs.toFixed(4)),
      avgWallStepMs: Number(avgWallStepMs.toFixed(4)),
      minClearanceM: Number(minClearanceM.toFixed(5)),
      maxPinErrorM,
      maxSwingM: Number(maxSwingM.toFixed(4)),
      penetrations,
      nanCount,
    });

    expect(nanCount).toBe(0);
    expect(penetrations).toBe(0);
    expect(minClearanceM).toBeGreaterThanOrEqual(0.024 + 0.009 - 1e-3);
    expect(maxPinErrorM).toBeLessThan(1e-6);
    expect(maxSwingM).toBeGreaterThan(0.03);
    expect(avgCpuStepMs).toBeLessThanOrEqual(process.env.CI ? 3.0 : 1.2);
    expect(medianWallStepMs).toBeLessThanOrEqual(process.env.CI ? 3.0 : 1.2);

    // Clean disposal restores original geometry and leaves Cloak_Yoke untouched.
    handle!.dispose();
    expect(handle!.disposed).toBe(true);
    expect(handle!.inspect().activePanels).toBe(0);
    expect(cloak.panelMesh.geometry).toBe(cloak.panelGeo);
    expect(cloak.yokeMesh.geometry).toBe(cloak.yokeGeo);
  });
});

describe('Full modular wardrobe slots, .delete.json union & separable Cloak_Panel Commit Bake', () => {
  it('supports all modular wearable slots, unions .delete.json masks, and keeps Cloak_Panel separable within draw budget', () => {
    for (const slot of [
      'tops', 'bottoms', 'suit', 'outerwear', 'boots', 'backAccessory',
      'headAccessory', 'faceAccessory', 'hair', 'undersuit',
    ] as const) {
      expect(MODULAR_WEARABLE_SLOTS).toContain(slot);
    }

    const root = new Group();
    const hips = Object.assign(new Bone(), { name: 'hips' });
    const chest = Object.assign(new Bone(), { name: 'chest' });
    const upperChest = Object.assign(new Bone(), { name: 'upperChest' });
    const headBone = Object.assign(new Bone(), { name: 'head' });
    const socketHead = Object.assign(new Group(), { name: 'Socket_Head' });
    hips.position.y = 0.96;
    chest.position.y = 0.24;
    upperChest.position.y = 0.18;
    headBone.position.y = 0.20;
    hips.add(chest);
    chest.add(upperChest);
    upperChest.add(headBone);
    headBone.add(socketHead);
    root.add(hips);
    root.updateMatrixWorld(true);

    const skeleton = new Skeleton([hips, chest, upperChest, headBone]);
    const body = makeSkinnedTriangles(skeleton, 5, { name: 'Body' });
    body.geometry.setAttribute('_region_id', new Uint8BufferAttribute([
      1, 1, 1, // tri 0: torso (tops)
      2, 2, 2, // tri 1: thighs (bottoms)
      3, 3, 3, // tri 2: calves/feet (boots)
      4, 4, 4, // tri 3: shoulders (yoke/outerwear)
      5, 5, 5, // tri 4: bare hands/neck (survives)
    ], 1));
    const head = makeSkinnedTriangles(skeleton, 1, { head: true, name: 'Head' });

    const tintMask = makeKtx(9, 4, true);
    const tshirtMat = createAvatarMaterial({ tintMaskMap: tintMask, tints: ['#24313f', '#f5f4f0', '#e5c37a', '#6c7176'] });
    const pantsMat = createAvatarMaterial({ tintMaskMap: tintMask, tints: ['#24313f', '#f5f4f0', '#e5c37a', '#6c7176'] });
    const bootsMat = createAvatarMaterial({ tintMaskMap: tintMask, tints: ['#24313f', '#f5f4f0', '#e5c37a', '#6c7176'] });
    const yokeMat = createAvatarMaterial({ tintMaskMap: tintMask, tints: ['#24313f', '#f5f4f0', '#e5c37a', '#6c7176'] });
    const panelMat = createAvatarMaterial({ tintMaskMap: tintMask, tints: ['#24313f', '#f5f4f0', '#e5c37a', '#6c7176'] });
    panelMat.side = DoubleSide;

    const tshirt = makeSkinnedTriangles(skeleton, 1, { name: 'Explorer_TShirt', material: tshirtMat });
    const pants = makeSkinnedTriangles(skeleton, 1, { name: 'Explorer_FieldPants', material: pantsMat });
    const boots = makeSkinnedTriangles(skeleton, 1, { name: 'Explorer_Boots', material: bootsMat });
    const cloakYoke = makeSkinnedTriangles(skeleton, 1, { name: 'Cloak_Yoke', material: yokeMat });

    // Cloak_Panel with VRMC_springBone chain parented under upperChest (validates Standard/Mobile spring-chain bind).
    const cloakSrcUpper = Object.assign(new Bone(), { name: 'upperChest' });
    const cloakSpring0 = Object.assign(new Bone(), { name: 'Cloak_Spring_0' });
    cloakSpring0.position.set(0, -0.25, -0.08);
    cloakSrcUpper.add(cloakSpring0);
    cloakSrcUpper.updateMatrixWorld(true);
    const cloakSrcSkeleton = new Skeleton([cloakSrcUpper, cloakSpring0]);
    const cloakPanel = makeSkinnedTriangles(cloakSrcSkeleton, 2, { name: 'Cloak_Panel', material: panelMat });
    const panelSkinIdx = cloakPanel.geometry.getAttribute('skinIndex');
    for (let i = 3; i < panelSkinIdx.count; i++) panelSkinIdx.setX(i, 1);
    cloakPanel.userData = { foundryClothPanel: true };
    expect(isSeparableClothPanelMesh(cloakPanel)).toBe(true);

    // Cage projectors for tshirt & pants to validate multi-wearable Commit Bake cage projection.
    const bodyPos = body.geometry.getAttribute('position').array as Float32Array;
    const bodyIdx = Array.from(body.geometry.index!.array);
    const makeTriCage = (triIdx: number, mesh: SkinnedMesh) => {
      const mPos = mesh.geometry.getAttribute('position').array as Float32Array;
      for (let v = 0; v < 3; v++) {
        const bVert = bodyIdx[triIdx * 3 + v]!;
        mPos[v * 3] = bodyPos[bVert * 3]!;
        mPos[v * 3 + 1] = bodyPos[bVert * 3 + 1]!;
        mPos[v * 3 + 2] = bodyPos[bVert * 3 + 2]!;
      }
      return new CageProjector({
        count: 3,
        triangleIndices: new Uint32Array([triIdx, triIdx, triIdx]),
        barycentric: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]),
        normalOffsets: new Float32Array([0, 0, 0]),
      }, bodyPos, bodyIdx, mPos);
    };
    const tshirtCage = makeTriCage(0, tshirt);
    const pantsCage = makeTriCage(1, pants);

    const tshirtDelete: DeleteGroup = {
      source_triangles: 5,
      triangle_indices: [0],
      hideRegionMask: 1 << 1,
    };
    const pantsDelete: DeleteGroup = {
      source_triangles: 5,
      triangle_indices: [1],
      hideRegionMask: 1 << 2,
    };
    const bootsDelete: DeleteGroup = {
      source_triangles: 5,
      triangle_indices: [2],
      hiddenRegions: [3],
    };
    expect(resolveDeleteGroupRegionMask(tshirtDelete)).toBe(1 << 1);
    expect(resolveDeleteGroupRegionMask(bootsDelete)).toBe(1 << 3);

    const hairMat = createAvatarHairMaterial({ alphaMode: 'mask', alphaCutoff: 0.4 });
    const hair = makeSkinnedTriangles(skeleton, 1, { name: 'Hair_Cards', material: hairMat });

    const rig = new AvatarLiveRig(skeleton, root);
    rig.mount('body', body);
    rig.mount('head', head);
    rig.mount('hair', hair);
    rig.mount('tops', tshirt, { deleteGroup: tshirtDelete, cage: tshirtCage });
    rig.mount('bottoms', pants, { deleteGroup: pantsDelete, cage: pantsCage });
    rig.mount('boots', boots, { deleteGroup: bootsDelete });
    rig.mount('backAccessory', cloakYoke);
    rig.mount('backAccessory_panel', cloakPanel);

    // VRMC_springBone cloak joint appended cleanly onto shared skeleton (within 96-joint cap).
    expect(skeleton.bones.map(b => b.name)).toContain('Cloak_Spring_0');
    expect(rig.activeClothPanel).toBe(cloakPanel);

    // Swap-Live mode unions all .delete.json region hide masks across tops + bottoms + boots!
    const expectedMask = (1 << 1) | (1 << 2) | (1 << 3);
    expect(rig.hideRegionMask).toBe(expectedMask);
    assert.instanceOf(body.material, AvatarMaterial);
    expect(body.material.uHideRegionMask.value).toBe(expectedMask);

    // Live applyRecipe updates palette across all mounted modular wearable slots + Cloak_Panel!
    rig.applyRecipe({
      shaderMode: 'cel',
      palette: {
        ...DEFAULT_AVATAR_RECIPE.palette,
        suitPrimaryHex: '#182a3a',
        suitSecondaryHex: '#f5f4f0',
        suitAccentHex: '#d8b464',
      },
    });
    for (const mat of [tshirtMat, pantsMat, bootsMat, yokeMat, panelMat]) {
      expect(mat.uTintR.value).toEqual(new Color('#182a3a'));
      expect(mat.uTintG.value).toEqual(new Color('#f5f4f0'));
      expect(mat.uCelStrength.value).toBe(1);
    }

    // Modular trait basis deforming triangles 0 and 1 (+0.03 Z) to confirm both cages project during Commit Bake.
    const modularTraits: AvatarTraitEntry[] = MODULAR_TRAIT_IDS.map((name, idx): AvatarTraitEntry => ({
      name,
      scope: idx < MODULAR_BODY_TRAIT_IDS.length ? 'body' : 'face',
      meshes: name === 'build'
        ? {
          Body: {
            count: 6,
            scale: 0.04,
            indices: new Uint32Array([0, 1, 2, 3, 4, 5]),
            deltas: new Float32Array([
              0, 0, 0.03, 0, 0, 0.03, 0, 0, 0.03,
              0, 0, 0.025, 0, 0, 0.025, 0, 0, 0.025,
            ]),
          },
        }
        : {},
      jointDeltas: {},
      socketDeltas: {},
    }));
    const basis = parseTraitBasis(serializeTraitBasis({
      version: 1,
      assetId: 'protagonist-masculine',
      tier: 'desktop',
      quantization: 'float32',
      meshes: {
        Body: { vertexCount: body.geometry.getAttribute('position').count },
        Head: { vertexCount: head.geometry.getAttribute('position').count },
      },
      traits: modularTraits,
    }));

    const recipe: AvatarRecipe = {
      ...DEFAULT_AVATAR_RECIPE,
      bodyType: 'masculine',
      proportions: { ...DEFAULT_AVATAR_RECIPE.proportions, build01: 1.0 },
    };

    const tintCloneSpy = vi.spyOn(tintMask, 'clone');
    const baked = rig.commit({ traitBasis: basis, recipe });

    // Draw budget: Body_Wearables (1) + Head (2) + Hair_Cards (3) + separable Cloak_Panel (4) + 1 BatchedMesh rigid.
    expect(baked.drawCalls).toBe(4);
    expect(baked.prunedTriangles).toBe(3); // union of tops [0] + bottoms [1] + boots [2]
    expect(baked.hairCards).toBeDefined();
    expect(baked.clothPanel).toBeDefined();
    expect(baked.clothPanel!.name).toBe('Cloak_Panel');
    expect(baked.clothPanel!.skeleton).toBe(skeleton);
    expect(baked.clothPanel!.bindMode).toBe(AttachedBindMode);
    expect(isSeparableClothPanelMesh(baked.clothPanel)).toBe(true);
    expect(rig.activeClothPanel).toBe(baked.clothPanel);
    expect(baked.group.children).toEqual([baked.bodyWearables, baked.head, baked.hairCards, baked.clothPanel]);

    // Body_Wearables merged 5 opaque layers: 0=Body(2 surviving tris), 1=tops, 2=bottoms, 3=boots, 4=Cloak_Yoke.
    // Cloak_Panel was NOT merged into Body_Wearables!
    const slotLayer = baked.bodyWearables.geometry.getAttribute('aSlotLayer');
    const mergedPos = baked.bodyWearables.geometry.getAttribute('position');
    const uniqueSlots = new Set(Array.from(slotLayer.array));
    expect([...uniqueSlots].sort()).toEqual([0, 1, 2, 3, 4]);
    expect(baked.bodyWearables.geometry.index!.count).toBe((2 + 1 + 1 + 1 + 1) * 3);

    // Verify both caged wearables (slot 1 tops -> +0.03 Z, slot 2 bottoms -> +0.025 Z) projected during Commit Bake.
    const firstVertOfSlot = (s: number) => Array.from(slotLayer.array).indexOf(s);
    expect(mergedPos.getZ(firstVertOfSlot(1))).toBeCloseTo(0.03, 5);
    expect(mergedPos.getZ(firstVertOfSlot(2))).toBeCloseTo(0.025, 5);

    // Committed clothPanel shares uCelStrength with bodyWearables and clones zero textures.
    assert.instanceOf(baked.clothPanel!.material, AvatarMaterial);
    expect(baked.clothPanel!.material.uCelStrength).toBe(baked.bodyWearables.material.uCelStrength);
    expect(tintCloneSpy).not.toHaveBeenCalled();

    // Rigid helmet socket stays in 1 BatchedMesh draw call outside skin.joints.
    const scene = new Scene();
    scene.add(root);
    const rigidBatch = createRigidSocketBatch({ maxInstances: 4, maxVertices: 256, maxIndices: 768 });
    scene.add(rigidBatch.mesh);
    const helmetGeo = new BoxGeometry(0.22, 0.22, 0.24);
    rigidBatch.addAttachment(socketHead, helmetGeo);
    rigidBatch.updateMatrices();
    expect(rigidBatch.drawCallCount).toBe(1);

    // Post-Commit Desktop-Ultra declarative cloth mounts seamlessly onto baked.group!
    const postCommitCloth = mountDeclarativeClothWearable({
      tier: 'desktop-ultra',
      wearableRoot: baked.group,
      config: { panelMesh: 'Cloak_Panel', anchorBone: 'upperChest', pinUvVThreshold: 0.95 },
    });
    expect(postCommitCloth).not.toBeNull();
    expect(postCommitCloth!.panelMesh).toBe(baked.clothPanel);
    postCommitCloth!.step(1 / 60);
    postCommitCloth!.dispose();

    // Unmounting cloakPanel detaches appended spring bone cleanly and updates masks when unmounting pants.
    rig.resumeEditing();
    rig.unmount('backAccessory_panel');
    expect(skeleton.bones.map(b => b.name)).not.toContain('Cloak_Spring_0');
    rig.unmount('bottoms');
    expect(rig.hideRegionMask).toBe((1 << 1) | (1 << 3));

    // Opaque suit outfit (explorer-ceramic-suit + opaque hair) stays strictly at 2 draws + 1 BatchedMesh.
    rig.unmount('tops');
    rig.unmount('boots');
    rig.unmount('backAccessory');
    const ceramicSuit = makeSkinnedTriangles(skeleton, 2, { name: 'Explorer_CeramicSuit' });
    const opaqueHair = makeSkinnedTriangles(skeleton, 1, {
      name: 'Hair_Opaque',
      material: createAvatarHairMaterial({ alphaMode: 'opaque', mode: 'cel' }),
    });
    rig.mount('suit', ceramicSuit, { deleteGroup: { source_triangles: 5, triangle_indices: [0, 1, 2, 3], hideRegionMask: 0b11110 } });
    rig.mount('hair', opaqueHair);
    expect(rig.hideRegionMask).toBe(0b11110);
    const bakedSuit = rig.commit();
    expect(bakedSuit.drawCalls).toBe(2);
    expect(bakedSuit.hairCards).toBeUndefined();
    expect(bakedSuit.clothPanel).toBeUndefined();
    expect(bakedSuit.prunedTriangles).toBe(4);

    // Rejects > 1 separable cloth panel in bakeAvatar (including extras.clothPanel marker).
    const panel1 = makeSkinnedTriangles(skeleton, 1, { name: 'Cloak_Panel_1' });
    panel1.userData = { extras: { clothPanel: true } };
    const panel2 = makeSkinnedTriangles(skeleton, 1, { name: 'Cloak_Panel_2' });
    panel2.userData = { clothPanel: true };
    expect(isSeparableClothPanelMesh(panel1)).toBe(true);
    expect(isSeparableClothPanelMesh(panel2)).toBe(true);
    expect(() => bakeAvatar({ body, head, wearables: [panel1, panel2] })).toThrow(/at most 1 active cloth panel/);

    // Single extras.clothPanel mesh stays separable at drawCalls = 3 (no card hair).
    const bakedPanelOnly = bakeAvatar({ body, head, wearables: [panel1] });
    expect(bakedPanelOnly.drawCalls).toBe(3);
    expect(bakedPanelOnly.clothPanel?.name).toBe('Cloak_Panel_1');
    bakedPanelOnly.dispose();

    rigidBatch.dispose();
    helmetGeo.dispose();
    rig.dispose();
  });
});
