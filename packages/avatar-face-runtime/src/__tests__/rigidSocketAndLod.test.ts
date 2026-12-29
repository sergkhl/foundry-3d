import { describe, expect, it } from 'vitest';
import {
  BoxGeometry, DirectionalLight, Group, Matrix4, Mesh, PerspectiveCamera, PlaneGeometry, Scene,
  ShadowNode, SphereGeometry, Uint32BufferAttribute, Vector3, WebGPURenderer, WGSLNodeBuilder,
  type Light, type Material,
} from 'three/webgpu';
import { lights } from 'three/tsl';
import {
  AvatarMaterial, RigidSocketBatch, createAvatarLod, createAvatarMaterial, createRigidSocketBatch,
  enableAvatarLodDither, getRigidSocketBatchTangentAttribute,
} from '../index.ts';

function compileWgsl(material: Material, sceneLights: Light[] = [new DirectionalLight()]) {
  const geo = new PlaneGeometry();
  geo.setAttribute('_region_id', new Uint32BufferAttribute([0, 1, 2, 3], 1));
  const renderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement });
  Object.assign(renderer, { hasFeature: () => false, _bindings: { getSharedBindGroup: (g: unknown) => g } });
  const builder = new WGSLNodeBuilder(new Mesh(geo, material), renderer) as WGSLNodeBuilder & {
    scene: Scene; lightsNode: ReturnType<typeof lights>; build(): void; vertexShader: string; fragmentShader: string;
  };
  builder.camera = new PerspectiveCamera();
  builder.scene = new Scene();
  builder.lightsNode = lights(sceneLights);
  builder.build();
  return { vertex: builder.vertexShader, fragment: builder.fragmentShader };
}

describe('RigidSocketBatch (Three.js r188 BatchedMesh)', () => {
  it('batches multiple rigid socket geometries into one draw call and preserves authored tangents', () => {
    const scene = new Scene();
    const head = new Group();
    const socketForehead = new Group();
    socketForehead.name = 'Socket_Forehead';
    socketForehead.position.set(0, 0.12, 0.08);
    const socketHead = new Group();
    socketHead.name = 'Socket_Head';
    socketHead.position.set(0, 0.05, 0);
    head.add(socketForehead, socketHead);
    scene.add(head);

    const gogglesGeo = new BoxGeometry(0.14, 0.05, 0.06);
    gogglesGeo.computeTangents();
    const authoredTangent0 = Array.from(gogglesGeo.getAttribute('tangent').array.slice(0, 4));

    const helmetGeo = new SphereGeometry(0.12, 8, 6);
    // Deliberately omit tangents on helmetGeo to verify automatic tangent normalization.
    expect(helmetGeo.hasAttribute('tangent')).toBe(false);

    const batch = createRigidSocketBatch({ maxInstances: 8, maxVertices: 2048, maxIndices: 6144 });
    expect(batch).toBeInstanceOf(RigidSocketBatch);
    expect(batch.drawCallCount).toBe(0);
    expect(batch.mesh.visible).toBe(false);
    scene.add(batch.mesh);

    const clearance = new Matrix4().makeTranslation(0, 0.015, 0.01);
    const gogglesId = batch.addAttachment(socketForehead, gogglesGeo, clearance);
    const helmetId = batch.addAttachment(socketHead, helmetGeo);
    // Mount a second crowd goggles instance sharing gogglesGeo (must deduplicate geometry).
    const crowdSocket = new Group();
    crowdSocket.position.set(2, 1.5, -1);
    scene.add(crowdSocket);
    const crowdGogglesId = batch.addAttachment(crowdSocket, gogglesGeo);

    expect(batch.attachmentCount).toBe(3);
    expect(batch.visibleCount).toBe(3);
    expect(batch.drawCallCount).toBe(1);
    expect(batch.mesh.visible).toBe(true);
    expect(batch.hasTangents).toBe(true);

    const tangentAttr = getRigidSocketBatchTangentAttribute(batch);
    expect(tangentAttr).toBeDefined();
    expect(Array.from(tangentAttr!.array.slice(0, 4))).toEqual(authoredTangent0);

    // Move the character's head and verify live socket matrix synchronization in batch-local space.
    batch.mesh.position.set(0.5, 0, 0);
    head.position.set(0.5, 1.6, 0);
    head.rotation.y = Math.PI / 2;
    batch.updateMatrices();

    const m = batch.getInstanceMatrix(gogglesId);
    const expectedWorld = socketForehead.matrixWorld.clone().multiply(clearance);
    const expectedInBatch = batch.mesh.matrixWorld.clone().invert().multiply(expectedWorld);
    for (let i = 0; i < 16; i++) {
      expect(m.elements[i]).toBeCloseTo(expectedInBatch.elements[i]!, 6);
    }

    // Visibility toggles and drawCallCount transitions.
    batch.setVisible(gogglesId, false);
    expect(batch.getVisible(gogglesId)).toBe(false);
    expect(batch.visibleCount).toBe(2);
    expect(batch.drawCallCount).toBe(1);

    batch.setVisible(helmetId, false);
    batch.setVisible(crowdGogglesId, false);
    expect(batch.visibleCount).toBe(0);
    expect(batch.drawCallCount).toBe(0);
    expect(batch.mesh.visible).toBe(false);

    batch.setVisible(helmetId, true);
    expect(batch.drawCallCount).toBe(1);

    expect(batch.removeAttachment(gogglesId)).toBe(true);
    expect(batch.removeAttachment(gogglesId)).toBe(false);
    expect(batch.removeAttachment(crowdGogglesId)).toBe(true);
    expect(batch.attachmentCount).toBe(1);

    batch.dispose();
    batch.dispose();
    expect(batch.isDisposed).toBe(true);
    expect(batch.drawCallCount).toBe(0);
    gogglesGeo.dispose();
    helmetGeo.dispose();
  });
});

describe('AvatarLOD and AvatarMaterial lodDither + maskShadowNode (Three.js r188)', () => {
  it('compiles WGSL for AvatarMaterial with lodDither on both beauty and shadow passes (with and without liveRegions)', () => {
    const committedMat = createAvatarMaterial({ liveRegions: false, lodDither: true });
    expect(committedMat.lodDitherEnabled).toBe(true);
    expect(committedMat.maskNode).not.toBeNull();
    expect(committedMat.maskShadowNode).not.toBeNull();

    const committedWgsl = compileWgsl(committedMat);
    expect(committedWgsl.fragment).toContain('lodTransition');
    expect(committedWgsl.fragment).toContain('discard');
    expect(committedWgsl.fragment).not.toContain('uHideRegionMask');

    // Shadow pass picks up maskShadowNode (PR #35956).
    const renderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement });
    const shadowMat = new ShadowNode(new DirectionalLight(), null).getShadowMaterial();
    const overrides = renderer as WebGPURenderer & {
      _getShadowNodes(source: Material): Pick<typeof shadowMat, 'colorNode'>;
    };
    shadowMat.colorNode = overrides._getShadowNodes(committedMat).colorNode;
    expect(shadowMat.colorNode).not.toBeNull();
    const shadowWgsl = compileWgsl(shadowMat);
    expect(shadowWgsl.fragment).toContain('lodTransition');
    expect(shadowWgsl.fragment).toContain('discard');

    // Combined with liveRegions: true -> fragment WGSL has BOTH region bitmask and lodTransition!
    const liveMat = createAvatarMaterial({ liveRegions: true, lodDither: true });
    const liveWgsl = compileWgsl(liveMat);
    expect(liveWgsl.fragment).toContain('uHideRegionMask');
    expect(liveWgsl.fragment).toContain('lodTransition');
    expect(liveWgsl.fragment).toContain('discard');

    committedMat.dispose();
    liveMat.dispose();
  });

  it('builds a Three.js r188 LOD with transition enabled, hysteresis bands, and idempotent lodDither wiring', () => {
    const matHigh = createAvatarMaterial({ liveRegions: false });
    const matLow = createAvatarMaterial({ liveRegions: false, lodDither: true });
    const high = new Mesh(new BoxGeometry(), matHigh);
    const low = new Mesh(new BoxGeometry(), matLow);

    // Deliberately pass unsorted distances to verify sorting and default hysteresis assignment.
    const lod = createAvatarLod([
      { object: low, distance: 10, hysteresis: 0.2 },
      { object: high, distance: 0 },
    ]);

    expect(lod.transition).toBe(true);
    expect(lod.levels).toHaveLength(2);
    expect(lod.levels[0]!.object).toBe(high);
    expect(lod.levels[0]!.distance).toBe(0);
    expect(lod.levels[0]!.hysteresis).toBe(0);
    expect(lod.levels[1]!.object).toBe(low);
    expect(lod.levels[1]!.distance).toBe(10);
    expect(lod.levels[1]!.hysteresis).toBe(0.2);

    // matHigh was automatically patched with lodDither + maskShadowNode, and re-calling is idempotent.
    expect(matHigh).toBeInstanceOf(AvatarMaterial);
    expect(matHigh.maskNode).not.toBeNull();
    expect(matHigh.maskShadowNode).not.toBeNull();
    const beforeMask = matHigh.maskNode;
    enableAvatarLodDither(matHigh);
    expect(matHigh.maskNode).toBe(beforeMask);
    expect(compileWgsl(matHigh).fragment).toContain('lodTransition');

    // Exercise r188 LOD.update(camera) across near, transition band (8..10 m), and far distances.
    const camera = new PerspectiveCamera();
    lod.updateMatrixWorld(true);

    camera.position.set(0, 0, 4);
    camera.updateMatrixWorld(true);
    lod.update(camera);
    expect(lod.getCurrentLevel()).toBe(0);
    expect(lod.getTransitionProgress()).toBe(0);
    expect(high.visible).toBe(true);
    expect(low.visible).toBe(false);

    camera.position.set(0, 0, 9);
    camera.updateMatrixWorld(true);
    lod.update(camera);
    expect(lod.getCurrentLevel()).toBe(0);
    expect(lod.getTransitionProgress()).toBeCloseTo(0.5, 6);
    expect(high.visible).toBe(true);
    expect(low.visible).toBe(true);

    camera.position.set(0, 0, 12);
    camera.updateMatrixWorld(true);
    lod.update(camera);
    expect(lod.getCurrentLevel()).toBe(1);
    expect(lod.getTransitionProgress()).toBe(0);
    expect(high.visible).toBe(false);
    expect(low.visible).toBe(true);

    high.geometry.dispose();
    low.geometry.dispose();
    matHigh.dispose();
    matLow.dispose();
  });
});
