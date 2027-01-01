import { describe, expect, it, vi } from 'vitest';
import {
  Bone, Color, DepthFormat, DepthTexture, DoubleSide, FloatType, Group, Matrix4, Mesh, MeshBasicMaterial,
  NearestFilter, NodeMaterial, OrthographicCamera, PlaneGeometry, RenderTarget, Scene, Skeleton, SkinnedMesh, Texture, Vector3,
  WebGPUCoordinateSystem, WebGPURenderer, WGSLNodeBuilder,
} from 'three/webgpu';
import { lights, mrt, output, velocity } from 'three/tsl';
import { createRimDepthTransmissionPass } from '../index.ts';

// Keep Three's real render target, MRT, clear and callback state. Only stub GPU submission.
function setup() {
  const renderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement });
  const scene = new Scene();
  const head = new Mesh(new PlaneGeometry(), new MeshBasicMaterial());
  head.name = 'Head';
  scene.add(head);
  const draw = vi.spyOn(renderer, 'renderObject').mockImplementation(() => {});
  const render = vi.spyOn(renderer, 'render').mockImplementation((root, camera) => {
    // Send even excluded meshes to verify the pass filter independently of culling.
    root.traverse(mesh => {
      if (!(mesh instanceof Mesh)) return;
      renderer.getRenderObjectFunction()?.(mesh, scene, camera, mesh.geometry, mesh.material,
        null, lights([]), null!);
    });
  });
  return { renderer, scene, head, render, draw };
}

describe('Desktop Ultra rim entry depth', () => {
  it('owns one 512 square depth32float texture, zero color targets and no MSAA or comparison sampler', () => {
    const pass = createRimDepthTransmissionPass();
    const target = pass.renderTarget;
    expect([target.width, target.height, target.samples]).toEqual([512, 512, 0]);
    expect(target.textures).toHaveLength(0);
    expect(target.depthBuffer).toBe(true);
    expect(target.stencilBuffer).toBe(false);
    const depth = pass.getShaderUniforms().rimDepthMap;
    expect(depth).toBeInstanceOf(DepthTexture);
    expect(target.depthTexture).toBe(depth);
    expect(depth.format).toBe(DepthFormat);
    expect(depth.type).toBe(FloatType);
    expect([depth.minFilter, depth.magFilter]).toEqual([NearestFilter, NearestFilter]);
    expect(depth.compareFunction).toBeNull();
    expect(depth.generateMipmaps).toBe(false);
    expect(depth.image).toMatchObject({ width: 512, height: 512 });
    expect(target.width * target.height * Float32Array.BYTES_PER_ELEMENT).toBe(1048576);
    pass.dispose();
  });

  it('fits the world-space head sphere in WebGPU clip depth and reconstructs metric path lengths', () => {
    const center = new Vector3(0.1, 1.5, -0.23), radius = 0.17;
    const rimLightPos = new Vector3(1, 1, -1);
    const rimLightColor = new Color(1.8, 1.5, 1.4);
    const pass = createRimDepthTransmissionPass({ center, radius, rimLightPos, rimLightColor });
    const uniforms = pass.getShaderUniforms();
    expect(pass.camera).toBeInstanceOf(OrthographicCamera);
    expect(pass.camera.coordinateSystem).toBe(WebGPUCoordinateSystem);
    expect(uniforms.isOrthographic).toBe(true);
    expect(uniforms.rimLightPos).toEqual(rimLightPos);
    expect(uniforms.rimLightColor.toArray()).toEqual([1.8, 1.5, 1.4]);
    const { rimLightViewProj: vp, rimDepthNearFar: range } = uniforms;
    const towardLight = rimLightPos.clone().sub(center).normalize();
    const project = (meters: number) => center.clone().addScaledVector(towardLight, meters).applyMatrix4(vp);
    expect(project(0).x).toBeCloseTo(0, 10);
    expect(project(0).y).toBeCloseTo(0, 10);
    expect(project(0).z).toBeCloseTo(0.5, 10);
    expect(project(radius).z).toBeCloseTo(0, 10);
    expect(project(-radius).z).toBeCloseTo(1, 10);
    expect((project(0).z - project(0.006).z) * (range.y - range.x)).toBeCloseTo(0.006, 10);
    expect(range.x).toBeCloseTo(center.distanceTo(rimLightPos) - radius);
    expect(range.y).toBeCloseTo(center.distanceTo(rimLightPos) + radius);
    pass.dispose();
  });

  it('rejects degenerate views and handles a light aligned with the up axis', () => {
    expect(() => createRimDepthTransmissionPass({ radius: -1 })).toThrow(RangeError);
    expect(() => createRimDepthTransmissionPass({ rimLightPos: new Vector3() })).toThrow(RangeError);
    const pass = createRimDepthTransmissionPass({ rimLightPos: new Vector3(0, 2, 0) });
    expect(new Vector3().applyMatrix4(pass.getShaderUniforms().rimLightViewProj).z).toBeCloseTo(0.5);
    pass.dispose();
  });

  it('skips non-Ultra, mobile and disabled draws even when forced', () => {
    const { scene, renderer, render } = setup();
    for (const options of [{ tier: 'standard' }, { tier: 'mobile' }, { tier: 'ultra', isMobile: true },
      { enabled: false }] as const) {
      const pass = createRimDepthTransmissionPass(options);
      expect(pass.enabled).toBe(false);
      expect(pass.render(renderer, scene, { force: true })).toBe(false);
      pass.dispose();
    }
    expect(render).not.toHaveBeenCalled();
  });

  it('compares numeric snapshots of light, head pose, morph hash and bounds, with a force escape hatch', () => {
    const { renderer, scene, render } = setup();
    const rimLightPos = new Vector3(-1, 0.4, -1), center = new Vector3();
    const pass = createRimDepthTransmissionPass({ tier: 'ultra', rimLightPos, center });
    const uniforms = pass.getShaderUniforms();
    const frame = { headMatrix: new Matrix4(), morphHash: 123 };
    const update = () => pass.render(renderer, scene, frame);
    expect(update()).toBe(true);
    expect(update()).toBe(false);
    expect(pass.render(renderer, scene, { ...frame, rimLightColor: new Vector3(4, 3, 2) })).toBe(false);
    expect(uniforms.rimLightColor.toArray()).toEqual([4, 3, 2]);
    frame.headMatrix.makeRotationY(0.32);
    expect(update()).toBe(true);
    expect(update()).toBe(false);
    frame.morphHash++;
    expect(update()).toBe(true);
    const old = uniforms.rimLightViewProj.clone();
    rimLightPos.x += 0.1;
    expect(update()).toBe(true);
    expect(uniforms.rimLightViewProj.equals(old)).toBe(false);
    expect(uniforms.rimLightPos).toEqual(rimLightPos);
    center.y += 0.2;
    expect(update()).toBe(true);
    expect(pass.render(renderer, scene, { ...frame, force: true })).toBe(true);
    expect(update()).toBe(false);
    expect(pass.getShaderUniforms()).toBe(uniforms);
    expect(render).toHaveBeenCalledTimes(6);
    pass.dispose();
  });

  it('detects changed mesh transforms, visibility and morph influences without external hashes', () => {
    const { scene, renderer, head } = setup();
    const pass = createRimDepthTransmissionPass();
    head.morphTargetInfluences = [0, 0.5, 0];
    const draw = () => pass.render(renderer, scene);
    expect(draw()).toBe(true);
    expect(draw()).toBe(false);
    head.morphTargetInfluences[1] = 0.2;
    expect(draw()).toBe(true);
    head.rotation.y += 0.12;
    expect(draw()).toBe(true);
    head.visible = false;
    expect(draw()).toBe(true);
    expect(draw()).toBe(false);
    pass.dispose();
  });

  it('redraws for a bone-only head turn and blocker changes while the mesh transform is stationary', () => {
    const { scene, renderer, head } = setup();
    const bone = new Bone();
    const skinned = new SkinnedMesh(head.geometry, new MeshBasicMaterial());
    skinned.add(bone);
    skinned.bind(new Skeleton([bone]));
    scene.add(skinned);
    const pass = createRimDepthTransmissionPass();
    const draw = () => pass.render(renderer, scene, { morphHash: 'held' });
    expect(draw()).toBe(true);
    expect(draw()).toBe(false);
    const before = skinned.matrixWorld.clone();
    bone.rotation.y = 0.3;
    expect(draw()).toBe(true);
    expect(skinned.matrixWorld).toEqual(before);
    expect(draw()).toBe(false);
    head.material.visible = false;
    expect(draw()).toBe(true);
    head.material.visible = true;
    head.material.map = new Texture();
    head.material.alphaTest = 0.38;
    expect(draw()).toBe(true);
    expect(draw()).toBe(false);
    head.material.map.needsUpdate = true;
    expect(draw()).toBe(true);
    pass.dispose();
  });

  it('updates live blocker coverage and releases replaced atlases even when versions match', () => {
    const { renderer, scene, head, draw } = setup();
    const source = head.material;
    source.map = new Texture();
    source.alphaMap = new Texture();
    source.alphaTest = 0.38;
    const version = source.version;
    const pass = createRimDepthTransmissionPass();
    const render = () => pass.render(renderer, scene);
    expect(render()).toBe(true);
    const first = draw.mock.calls[0]![4];
    const dispose = vi.spyOn(first, 'dispose');
    source.opacity = 0.65;
    source.alphaTest = 0.42;
    expect(render()).toBe(true);
    expect(draw.mock.calls[1]![4]).toBe(first);
    expect(first.opacity).toBe(0.65);
    expect(first.alphaTest).toBe(0.42);
    expect(render()).toBe(false);
    source.map = new Texture();
    expect(render()).toBe(true);
    expect(dispose).toHaveBeenCalledOnce();
    source.alphaMap = new Texture();
    expect(render()).toBe(true);
    expect(source.version).toBe(version);
    const release = vi.spyOn(draw.mock.calls[3]![4], 'dispose');
    scene.remove(head);
    expect(render()).toBe(true);
    expect(release).toHaveBeenCalledOnce();
    pass.dispose();
    expect(release).toHaveBeenCalledOnce();
  });

  it('keeps independent, reusable skin and blocker draws for meshes sharing a material', () => {
    const { renderer, scene, head, draw } = setup();
    const other = head.clone();
    scene.add(other);
    let skin = head;
    const pass = createRimDepthTransmissionPass({ isSkin: mesh => mesh === skin });
    expect(pass.render(renderer, scene)).toBe(true);
    const first = draw.mock.calls[0]![4], second = draw.mock.calls[1]![4];
    expect(first.name).toBe('RimSkinEntry');
    expect(second.name).toBe('RimBlocker');
    expect(pass.render(renderer, scene)).toBe(false);
    skin = other;
    expect(pass.render(renderer, scene)).toBe(true);
    expect(draw.mock.calls[2]![4]).toBe(second);
    expect(draw.mock.calls[3]![4]).toBe(first);
    // Bumping source.version without changing positionNode keeps RimSkinEntry warm (0 recompiles on Ultra toggles).
    const firstDispose = vi.spyOn(first, 'dispose');
    head.material.needsUpdate = true;
    expect(pass.render(renderer, scene, { force: true })).toBe(true);
    expect(draw.mock.calls[5]![4]).toBe(first);
    expect(firstDispose).not.toHaveBeenCalled();
    pass.dispose();
  });

  it('filters layers and hidden subtrees and builds tagged depth WGSL with single-sampled hair alpha', () => {
    const { renderer, scene, head, draw } = setup();
    const hairMap = new Texture();
    const hair = new Mesh(head.geometry, new MeshBasicMaterial({ side: DoubleSide, map: hairMap, alphaTest: 0.38 }));
    const hidden = new Group();
    hidden.visible = false;
    hidden.add(head.clone());
    const excluded = head.clone(), offLayer = head.clone();
    offLayer.layers.set(3);
    scene.add(hair, hidden, excluded, offLayer);
    const pass = createRimDepthTransmissionPass({
      layerMask: 1, filter: mesh => mesh !== excluded, isSkin: mesh => mesh === head,
    });
    pass.render(renderer, scene);
    expect(draw).toHaveBeenCalledTimes(2);
    const skinDepth = draw.mock.calls[0]![4] as NodeMaterial;
    const hairDepth = draw.mock.calls[1]![4] as NodeMaterial;
    expect(skinDepth.colorWrite).toBe(false);
    expect(skinDepth.depthWrite).toBe(true);
    expect(hairDepth.side).toBe(DoubleSide);
    expect(hairDepth.alphaTest).toBe(0.38);
    expect(hair.material.map).toBe(hairMap);
    const wgsl = (material: NodeMaterial) => {
      Object.assign(renderer, { hasFeature: () => false, _bindings: { getSharedBindGroup: (g: unknown) => g } });
      renderer.setRenderTarget(pass.renderTarget);
      const builder = new WGSLNodeBuilder(new Mesh(head.geometry, material), renderer) as WGSLNodeBuilder & {
        getUniformBufferLimit(): number; scene: Scene; lightsNode: ReturnType<typeof lights>;
        build(): void; fragmentShader: string;
      };
      builder.getUniformBufferLimit = () => 65536;
      builder.camera = pass.camera;
      builder.scene = scene;
      builder.lightsNode = lights([]);
      builder.build();
      return builder.fragmentShader;
    };
    const skinCode = wgsl(skinDepth), hairCode = wgsl(hairDepth);
    expect(skinCode).toContain('@builtin( frag_depth )');
    expect(skinCode).not.toMatch(/discard|textureSample/);
    expect(hairCode).toContain('discard');
    expect(hairCode.match(/textureSample\(/g)).toHaveLength(1);
    const scale = pass.getShaderUniforms().rimDepthMap.userData.rimDepthBlockerScale;
    expect(skinCode).toContain('* ' + scale + '.0 ) ) + 0.0');
    expect(hairCode).toContain('* ' + scale + '.0 ) ) + 0.5');
    renderer.setRenderTarget(null);
    pass.dispose();
  });

  it('isolates the rim draw from beauty MRT, previous callbacks and background even on failure', () => {
    const { renderer, scene, render } = setup();
    const target = new RenderTarget(16, 16);
    const beauty = mrt({ output, velocity });
    const previousDraw = vi.fn();
    const override = new MeshBasicMaterial();
    const background = new Color(0.1, 0.2, 0.3);
    scene.background = background;
    scene.overrideMaterial = override;
    renderer.setMRT(beauty);
    renderer.setRenderTarget(target, 2, 1);
    renderer.setRenderObjectFunction(previousDraw);
    renderer.setClearDepth(0.17);
    renderer.autoClear = renderer.autoClearDepth = false;
    const pass = createRimDepthTransmissionPass();
    render.mockImplementationOnce((root, camera) => {
      expect(root).toBe(scene);
      expect(camera).toBe(pass.camera);
      expect(renderer.getRenderTarget()).toBe(pass.renderTarget);
      expect(renderer.getMRT()).toBeNull();
      expect(scene.overrideMaterial).toBeNull();
      expect(scene.background).toBeNull();
      expect(renderer.autoClearDepth).toBe(true);
      expect(renderer.getClearDepth()).toBe(1);
      throw new Error('submission failed');
    });
    expect(() => pass.render(renderer, scene)).toThrow('submission failed');
    const restored = () => {
      expect(renderer.getRenderTarget()).toBe(target);
      expect(renderer.getActiveCubeFace()).toBe(2);
      expect(renderer.getActiveMipmapLevel()).toBe(1);
      expect(renderer.getMRT()).toBe(beauty);
      expect(renderer.getRenderObjectFunction()).toBe(previousDraw);
      expect(renderer.getClearDepth()).toBeCloseTo(0.17);
      expect(scene.matrixWorldAutoUpdate).toBe(true);
      expect(scene.overrideMaterial).toBe(override);
      expect(scene.background).toBe(background);
      expect(renderer.autoClear).toBe(false);
      expect(renderer.autoClearDepth).toBe(false);
    };
    restored();
    expect(pass.render(renderer, scene)).toBe(true);
    restored();
    expect(pass.render(renderer, scene)).toBe(false);
    pass.dispose();
    target.dispose();
    override.dispose();
  });

  it('disposes only owned targets, depth and cached materials exactly once', () => {
    const { renderer, scene, head, draw } = setup();
    const pass = createRimDepthTransmissionPass({ isSkin: () => true });
    const borrowed = vi.spyOn(head.material, 'dispose');
    const target = vi.spyOn(pass.renderTarget, 'dispose');
    const depth = vi.spyOn(pass.getShaderUniforms().rimDepthMap, 'dispose');
    pass.render(renderer, scene);
    const owned = vi.spyOn(draw.mock.calls[0]![4], 'dispose');
    pass.render(renderer, scene, { force: true });
    expect(draw.mock.calls[0]![4]).toBe(draw.mock.calls[1]![4]);
    pass.dispose();
    pass.dispose();
    expect(pass.disposed).toBe(true);
    expect(pass.render(renderer, scene, { force: true })).toBe(false);
    expect(target).toHaveBeenCalledOnce();
    expect(depth).toHaveBeenCalledOnce();
    expect(owned).toHaveBeenCalledOnce();
    expect(borrowed).not.toHaveBeenCalled();
  });

  it('grows the flat Float64Array snapshot buffer across large rigs and detects single-value mutations with fast clean frames', () => {
    const { renderer, scene, head, render } = setup();
    const bones = Array.from({ length: 64 }, () => new Bone());
    for (let i = 1; i < bones.length; i++) bones[i - 1]!.add(bones[i]!);
    const skinned = new SkinnedMesh(head.geometry, new MeshBasicMaterial());
    skinned.add(bones[0]!);
    skinned.bind(new Skeleton(bones));
    skinned.morphTargetInfluences = new Array<number>(52).fill(0);
    scene.add(skinned);

    const pass = createRimDepthTransmissionPass();
    // Initial draw exceeds initial 256-float capacity (64 bones * 16 + 52 morphs + matrices > 1,100 floats).
    expect(pass.render(renderer, scene)).toBe(true);
    expect(pass.render(renderer, scene)).toBe(false);
    const baselineDraws = render.mock.calls.length;

    // Single distal bone change triggers redraw, then settles clean.
    bones[63]!.rotation.z = 0.05;
    expect(pass.render(renderer, scene)).toBe(true);
    expect(pass.render(renderer, scene)).toBe(false);

    // Single morph weight change triggers redraw, then settles clean.
    skinned.morphTargetInfluences[51] = 0.001;
    expect(pass.render(renderer, scene)).toBe(true);
    expect(pass.render(renderer, scene)).toBe(false);

    // Material opacity mutation triggers redraw, then settles clean.
    skinned.material.opacity = 0.85;
    expect(pass.render(renderer, scene)).toBe(true);
    expect(pass.render(renderer, scene)).toBe(false);
    expect(render.mock.calls.length).toBe(baselineDraws + 3);

    // 1,000 steady-state clean frames perform zero redraws and stay fast.
    const start = performance.now();
    for (let i = 0; i < 1000; i++) {
      expect(pass.render(renderer, scene)).toBe(false);
    }
    const elapsedMs = performance.now() - start;
    expect(render.mock.calls.length).toBe(baselineDraws + 3);
    expect(elapsedMs).toBeLessThan(process.env.CI ? 500 : 150);

    pass.dispose();
  });
});
