import { Color, DepthTexture, FloatType, FrontSide, Matrix4, NoBlending, NodeMaterial, OrthographicCamera, RendererUtils, RenderTarget, Vector2, Vector3, WebGPUCoordinateSystem, } from 'three/webgpu';
import { clipSpace, materialOpacity, texture, vec4 } from 'three/tsl';
import { DEFAULT_HAIR_ALPHA_CUTOFF } from './hairQuality.js';
const SIZE = 512;
// A 20-bit depth grid leaves ample precision for a portrait (< 1 um at a
// one-meter depth range). A half step marks a blocker, preserving depth order
// even when a hair card is immediately in front of or behind an ear.
const DEPTH_SCALE = 2 ** 20;
function release(entry) {
    entry.skin?.dispose();
    entry.blocker?.dispose();
}
function entryMaterial(source, skin) {
    const original = source;
    const material = new NodeMaterial();
    material.name = skin ? 'RimSkinEntry' : 'RimBlocker';
    material.blending = NoBlending;
    material.colorWrite = false;
    material.fog = false;
    material.side = skin ? FrontSide : source.side;
    material.positionNode = original.castShadowPositionNode ?? original.positionNode ?? null;
    material.colorNode = vec4(1);
    // Orthographic clip.w is one. Use a fragment depth output so the winning
    // surface carries the tag in the same depth32float texel, with no color MRT.
    material.depthNode = clipSpace.z.mul(DEPTH_SCALE).floor().add(skin ? 0 : 0.5).div(DEPTH_SCALE);
    if (!skin) {
        material.maskNode = original.maskShadowNode ?? original.maskNode ?? null;
        if (!original.maskShadowNode && (source.alphaTest > 0 || source.alphaHash || source.transparent)) {
            // Respect a node material's own alpha exactly once, including card atlases.
            material.colorNode = original.colorNode ?? (original.map ? texture(original.map) : vec4(1));
            material.opacityNode = original.opacityNode ?? (original.alphaMap
                ? texture(original.alphaMap).g.mul(materialOpacity) : null);
            material.alphaHash = source.alphaHash;
        }
    }
    return material;
}
/** A single depth-only target. Three allocates GPU storage on the first enabled render. */
export function createRimDepthTransmissionPass(options = {}) {
    const enabled = (options.tier ?? 'ultra') === 'ultra' && !options.isMobile && options.enabled !== false;
    const rimDepthMap = new DepthTexture(SIZE, SIZE, FloatType);
    rimDepthMap.name = 'RimEntryDepth';
    rimDepthMap.userData.rimDepthBlockerScale = DEPTH_SCALE;
    const renderTarget = new RenderTarget(SIZE, SIZE, { count: 0, depthTexture: rimDepthMap });
    const camera = new OrthographicCamera();
    camera.coordinateSystem = WebGPUCoordinateSystem;
    camera.layers.mask = options.layerMask ?? 1;
    const uniforms = {
        rimDepthMap, rimLightViewProj: new Matrix4(), rimLightPos: new Vector3(),
        rimLightColor: new Vector3(1, 1, 1), rimDepthNearFar: new Vector2(), isOrthographic: true,
    };
    const origin = new Vector3(), defaultLight = new Vector3(0.6, 0.35, -1);
    const lastCenter = new Vector3();
    let lastRadius = NaN;
    function updateView(frame) {
        const center = frame.center ?? options.center ?? origin;
        const radius = frame.radius ?? options.radius ?? 0.18;
        const pos = frame.rimLightPos ?? options.rimLightPos ?? defaultLight;
        const color = frame.rimLightColor ?? options.rimLightColor;
        if (color instanceof Color)
            uniforms.rimLightColor.set(color.r, color.g, color.b);
        else if (color)
            uniforms.rimLightColor.copy(color);
        if (lastRadius === radius && center.equals(lastCenter) && pos.equals(uniforms.rimLightPos))
            return false;
        const distance = center.distanceTo(pos);
        if (!(radius > 0 && distance > 0 && Number.isFinite(radius + distance))) {
            throw new RangeError('Expected a finite positive radius and a distinct rim light position');
        }
        lastCenter.copy(center);
        lastRadius = radius;
        uniforms.rimLightPos.copy(pos);
        camera.position.copy(pos);
        camera.up.set(0, 1, 0);
        if (Math.abs(pos.y - center.y) > distance * 0.999)
            camera.up.set(0, 0, 1);
        camera.lookAt(center);
        camera.left = camera.bottom = -radius;
        camera.right = camera.top = radius;
        camera.near = Math.max(0, distance - radius);
        camera.far = distance + radius;
        camera.updateProjectionMatrix();
        camera.updateMatrixWorld();
        uniforms.rimDepthNearFar.set(camera.near, camera.far);
        // The renderer can flip camera.projectionMatrix for reversed depth on first draw.
        uniforms.rimLightViewProj.makeOrthographic(-radius, radius, radius, -radius, camera.near, camera.far, WebGPUCoordinateSystem).multiply(camera.matrixWorldInverse);
        return true;
    }
    updateView(options);
    const materials = new Map();
    let drawNumber = 0;
    const isSkin = (mesh, source) => options.isSkin?.(mesh, source) ?? source.isRealisticSkinMaterial === true;
    function depthFor(mesh, material) {
        const source = material;
        let entry = materials.get(source);
        if (!entry || entry.version !== source.version || entry.map !== source.map || entry.alphaMap !== source.alphaMap) {
            if (entry)
                release(entry);
            entry = { version: source.version, map: source.map, alphaMap: source.alphaMap, lastDraw: drawNumber };
            materials.set(source, entry);
        }
        entry.lastDraw = drawNumber;
        if (isSkin(mesh, source))
            return entry.skin ??= entryMaterial(source, true);
        const depth = entry.blocker ??= entryMaterial(source, false);
        // Both are live material uniforms. Changing opacity or a nonzero alpha
        // cutoff does not increment Three's material version.
        if (!source.maskShadowNode) {
            depth.opacity = source.opacity;
            depth.alphaTest = source.alphaTest || (source.transparent && !source.alphaHash ? DEFAULT_HAIR_ALPHA_CUTOFF : 0);
        }
        return depth;
    }
    const selected = new Set();
    const skeletons = new Set();
    const state = {};
    let pose = [], previous = [];
    let lastHash;
    let disposed = false, dirty = true;
    function recordMaterial(mesh, material) {
        const source = material;
        const skin = isSkin(mesh, source);
        pose.push(source.id, Number(source.visible), Number(skin));
        // Binding the output depth map changes the beauty skin's version only.
        if (!skin) {
            pose.push(source.version, source.alphaTest, source.opacity, source.map?.id ?? -1, source.map?.version ?? 0, source.alphaMap?.id ?? -1, source.alphaMap?.version ?? 0);
        }
    }
    return {
        camera, renderTarget, enabled,
        get disposed() { return disposed; },
        getShaderUniforms: () => uniforms,
        render(renderer, scene, frame = {}) {
            if (disposed || !enabled)
                return false;
            dirty = updateView(frame) || dirty || !!frame.force || lastHash !== frame.morphHash;
            selected.clear();
            skeletons.clear();
            pose.length = 0;
            if (frame.headMatrix)
                pose.push(...frame.headMatrix.elements);
            if (scene.matrixWorldAutoUpdate)
                scene.updateMatrixWorld();
            scene.traverseVisible(object => {
                const mesh = object;
                if (!mesh.isMesh || !camera.layers.test(mesh.layers) || (options.filter && !options.filter(mesh)))
                    return;
                selected.add(mesh);
                pose.push(mesh.id, mesh.geometry.id, ...mesh.matrixWorld.elements);
                if (Array.isArray(mesh.material)) {
                    for (const material of mesh.material)
                        recordMaterial(mesh, material);
                }
                else
                    recordMaterial(mesh, mesh.material);
                if (mesh.isSkinnedMesh)
                    skeletons.add(mesh.skeleton);
                if (frame.morphHash === undefined && mesh.morphTargetInfluences)
                    pose.push(...mesh.morphTargetInfluences);
            });
            // A bone-only head turn or swinging hair can leave mesh.matrixWorld unchanged.
            for (const skeleton of skeletons) {
                for (const bone of skeleton.bones)
                    pose.push(...bone.matrixWorld.elements);
            }
            if (!dirty && pose.length === previous.length && pose.every((n, i) => n === previous[i]))
                return false;
            dirty = true;
            drawNumber++;
            const clear = renderer.getClearDepth();
            const autoUpdate = scene.matrixWorldAutoUpdate;
            RendererUtils.resetRendererState(renderer, state);
            RendererUtils.resetSceneState(scene, state);
            try {
                scene.matrixWorldAutoUpdate = false; // already updated for the pose snapshot
                renderer.setClearDepth(1);
                renderer.setRenderTarget(renderTarget);
                renderer.setRenderObjectFunction((object, scene, view, geometry, source, group, lights, clipping, id) => {
                    const mesh = object;
                    if (!selected.has(mesh))
                        return;
                    renderer.renderObject(mesh, scene, view, geometry, depthFor(mesh, source), group, lights, clipping, id);
                });
                renderer.render(scene, camera);
            }
            finally {
                scene.matrixWorldAutoUpdate = autoUpdate;
                renderer.setClearDepth(renderer.reversedDepthBuffer ? 1 - clear : clear);
                RendererUtils.restoreSceneState(scene, state);
                RendererUtils.restoreRendererState(renderer, state);
            }
            for (const [source, entry] of materials) {
                if (entry.lastDraw === drawNumber)
                    continue;
                release(entry);
                materials.delete(source);
            }
            [previous, pose] = [pose, previous];
            lastHash = frame.morphHash;
            dirty = false;
            return true;
        },
        dispose() {
            if (disposed)
                return;
            disposed = true;
            selected.clear();
            skeletons.clear();
            for (const entry of materials.values())
                release(entry);
            materials.clear();
            renderTarget.dispose();
            rimDepthMap.dispose();
        },
    };
}
