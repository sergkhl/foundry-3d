import { Box3, Color, NoColorSpace, RepeatWrapping, Texture, Vector2, Vector3, } from 'three/webgpu';
import { attribute, float, mix, positionGeometry, smoothstep, uv, vec2, vertexStage } from 'three/tsl';
import { ARKIT_COUNT, ARKIT_NAMES, clamp01 } from '../arkitNames.js';
import { AvatarMaterial } from '../avatarMaterialTsl.js';
import { AvatarHairMaterial } from '../hairMaterialTsl.js';
import { RealisticEyeMaterial, createRealisticCaruncleMaterial, createRealisticConjunctivaMaterial, createRealisticCorneaMaterial, createRealisticTearLineMaterial, } from '../realisticEyeMaterialTsl.js';
import { RealisticSkinMaterial } from '../realisticSkinMaterialTsl.js';
import { VrmCoreSolver } from '../vrmCoreSolver.js';
import { applyMorphAwareVelocityFix } from './morphVelocityFix.js';
import { computeArkitWrinkleWeights, createDefaultArkitWrinkleTexture, createPoseCorrectNormalsUpdater, } from './poseCorrectNormals.js';
import { MicroStrandRibbons, parseMicroStrandBuffers, } from './microStrandRibbons.js';
import { RealisticOralMaterial, computeLipAperture, createRealisticOralMaterial, } from './oralMaterialsTsl.js';
export * from './morphVelocityFix.js';
export * from './poseCorrectNormals.js';
const DEFAULT_ORAL_LINING_UV_RECT = [0.866, 0.0, 1.0, 0.063];
/** Run before the first render, while r187 has yet to pack its morph texture. */
export function decoupleZeroDeltaMorphs(mesh, epsilon = 1e-6) {
    const geometry = mesh.geometry;
    const vertexCount = geometry.getAttribute('position')?.count ?? 0;
    const morphCount = geometry.morphAttributes.position?.length ?? 0;
    const keep = { reclaimed: false, vertexCount, morphCount, reclaimedBytes: 0 };
    if (!vertexCount || !morphCount || !Number.isFinite(epsilon) || epsilon < 0)
        return keep;
    // Keep the whole dictionary if any attribute deforms. Include custom
    // tangent targets and color morphs as well as the standard glTF channels.
    for (const [name, targets] of Object.entries(geometry.morphAttributes)) {
        if (!targets?.length)
            continue;
        const base = geometry.getAttribute(name);
        if (targets.length !== morphCount || (!geometry.morphTargetsRelative && !base))
            return keep;
        for (const target of targets) {
            if (target.count !== vertexCount)
                return keep;
            for (let i = 0; i < vertexCount; i++) {
                for (let c = 0; c < target.itemSize; c++) {
                    const delta = target.getComponent(i, c) - (geometry.morphTargetsRelative ? 0 : base.getComponent(i, c));
                    if (!(Math.abs(delta) <= epsilon))
                        return keep;
                }
            }
        }
    }
    geometry.morphAttributes = {};
    mesh.morphTargetInfluences = undefined;
    mesh.morphTargetDictionary = undefined;
    // One RGBA32F texel per position per morph on the portrait primitives.
    return { reclaimed: true, vertexCount, morphCount, reclaimedBytes: vertexCount * morphCount * 16 };
}
export function readPortraitBindingHints(gltf) {
    return gltf.parser?.json?.scenes?.[0]?.extras?.foundryTutorBust;
}
/** Resolve the extra GLB dependencies that no glTF material references.
 * The caller owns the returned textures, just like the raw scene textures. */
export async function loadPortraitEmbeddedAssets(gltf, { signal, loadMicroPores = true } = {}) {
    signal?.throwIfAborted();
    const hints = readPortraitBindingHints(gltf);
    const wrinkles = hints?.skin?.wrinkleTextureIndex;
    const pores = loadMicroPores ? hints?.skin?.microPoreTextureIndex : undefined;
    const strands = hints?.microStrands;
    if (wrinkles === undefined && pores === undefined && !strands)
        return {};
    const parser = gltf.parser;
    if (!parser?.getDependency)
        throw new Error('Missing portrait GLTF dependency loader.');
    const getDependency = parser.getDependency.bind(parser);
    function dependency(kind, index) {
        if (!Number.isSafeInteger(index) || index < 0)
            throw new Error('Invalid portrait ' + kind + ' index.');
        return getDependency(kind, index);
    }
    const assets = {};
    async function loadMap(key, index) {
        const map = await dependency('texture', index);
        if (!(map instanceof Texture))
            throw new Error('Missing portrait texture ' + index);
        // These KTX2 tiles contain four independent data channels, including A.
        map.colorSpace = NoColorSpace;
        map.premultiplyAlpha = false;
        if (key === 'microPoreMap')
            map.wrapS = map.wrapT = RepeatWrapping;
        map.needsUpdate = true;
        assets[key] = map;
    }
    async function buffer(index) {
        const view = await dependency('bufferView', index);
        if (!(view instanceof ArrayBuffer || view instanceof Uint8Array)) {
            throw new Error('Missing portrait buffer view ' + index);
        }
        return view;
    }
    async function loadStrands(layout) {
        const [attachments, points] = await Promise.all([
            buffer(layout.attachmentsBufferView), buffer(layout.pointsBufferView),
        ]);
        signal?.throwIfAborted();
        const data = parseMicroStrandBuffers(attachments, points);
        if (data.kinds.length !== layout.ultraCount || !Number.isInteger(layout.standardCount) ||
            layout.standardCount < 1 || layout.standardCount > layout.ultraCount ||
            data.pointCounts.some(n => n !== layout.pointCountPerStrand)) {
            throw new Error('Portrait micro-strand data does not match the declared layout.');
        }
        assets.microStrandData = data;
    }
    // KTX2 worker requests cannot be canceled. Drain sibling requests before
    // releasing their results on an abort or a failed decode.
    const results = await Promise.allSettled([
        wrinkles !== undefined && loadMap('wrinkleMap', wrinkles),
        pores !== undefined && loadMap('microPoreMap', pores),
        strands && loadStrands(strands),
    ]);
    const failed = results.find(r => r.status === 'rejected');
    if (signal?.aborted || failed) {
        assets.wrinkleMap?.dispose();
        assets.microPoreMap?.dispose();
        signal?.throwIfAborted();
        throw failed?.reason;
    }
    return assets;
}
/** Construct a calibrated `AvatarHairMaterial` for either a portrait scalp shell or hair cards. */
export function createPortraitHairMaterial(raw, config) {
    // HairScalp carries RGBA root coverage and the card atlas. Only the
    // stylized Scalp is an opaque shell with arbitrary UVs.
    const blonde = config.realistic || raw.name === 'HairScalp';
    const shell = raw.name === 'Scalp';
    const scalp = raw.name === 'HairScalp', baby = raw.name === 'HairBaby';
    const soft = blonde && config.alphaMode === 'alphaHash' && (scalp || baby || raw.name === 'HairFlyaways');
    const material = new AvatarHairMaterial({
        color: raw.color,
        roughness: raw.roughness,
        metalness: raw.metalness,
        map: raw.map,
        alphaMode: shell ? 'opaque' : soft ? 'blend' : config.alphaMode,
        alphaCutoff: scalp && !raw.alphaTest ? undefined : raw.alphaTest,
        // The combed atlas keeps a faint fringe even in filtered gutter texels.
        hashAlphaFloor: blonde ? 0.28 : 0,
        alphaToCoverage: !shell && config.alphaMode === 'mask' && Boolean(config.alphaToCoverage),
        hairCenter: blonde ? new Vector3(0, 1.607, 0.019) : new Vector3(0, 1.645, 0),
        hairRadii: blonde ? new Vector3(0.077, 0.096, 0.09) : new Vector3(0.097, 0.106, 0.108),
        normalTransfer: shell ? 0.36 : blonde ? 0.74 : 0.7,
        anisotropy: blonde ? 0.56 : 0.65,
        specSharpness: blonde ? 122 : 96,
        secondaryStrength: blonde ? 0.30 : 0.38,
        rootAO: soft && (scalp || baby) ? 0.08 : blonde ? 0.24 : 0.55,
        rimTransmission: blonde ? 0.48 : 0.65,
        fiberDetail: blonde ? 0.43 : 0.35,
        tintMaskMap: blonde ? null : raw.aoMap,
        ...(shell ? {
            normalMap: raw.normalMap,
            normalScale: raw.normalScale,
            ormMap: raw.roughnessMap,
            rootMode: 'height',
            tangentMode: 'cranial',
        } : {
            flowMap: raw.normalMap,
            depthMap: blonde ? raw.aoMap : raw.roughnessMap,
        }),
    });
    if (soft && scalp && raw.vertexColors) {
        // Three already multiplies in the interpolated RGBA fade. Ease just
        // the first half of the root ramp, where overlapping strips accumulate.
        const root = attribute('color', 'vec4').a;
        material.opacityNode = material.opacityNode.mul(mix(0.45, 1, smoothstep(0, 0.55, root)));
    }
    if (soft && baby)
        material.opacity = 0.62;
    if (blonde && material.alphaToCoverage && material.opacityNode) {
        // r187 smoothsteps alphaTest over another pixel, erasing the fine roots
        // in this prefiltered atlas. Keep the authored cutoff for shadows and
        // let MSAA resolve the fractional coverage of fine roots and flyaways.
        const coverage = material.opacityNode;
        material.maskShadowNode = coverage.greaterThan(material.alphaTest);
        material.maskNode = coverage.greaterThan(0.08);
        material.alphaTest = 0;
        if (raw.name === 'HairCombed' || raw.name === 'HairFlyaways') {
            material.opacityNode = coverage.mul(1.42).clamp();
        }
    }
    material.vertexColors = raw.vertexColors;
    material.side = raw.side;
    return material;
}
// The opaque combed cards have already populated depth. Composite the
// undercoat against skin first, then temple wisps and the outer flyaways.
function hairOrder(raw, material, original) {
    if (!material.transparent)
        return original;
    return raw.name === 'HairScalp' ? -3 : raw.name === 'HairBaby' ? -2 : -1;
}
// Shade the mucosal mouth lining strictly inside its dedicated UV island
// (leaving 100% of exterior face/chin skin untouched) with soft inner depth
// falloff modulated by live lip aperture, and attenuate deep tongue specular.
function shadeOralCavity(face, rect, tongue) {
    const skin = face.material;
    if (skin instanceof RealisticSkinMaterial && skin.colorNode) {
        const [u0, v0, u1, v1] = rect;
        const width = Math.max(1e-5, u1 - u0);
        const height = Math.max(1e-5, v1 - v0);
        const coord = uv();
        const inLining = coord.x.greaterThanEqual(u0)
            .and(coord.x.lessThanEqual(u1))
            .and(coord.y.greaterThanEqual(v0))
            .and(coord.y.lessThanEqual(v1))
            .select(float(1), float(0));
        // Match portrait_skin's elliptical mucosal island: outer wet rim (1) -> deep interior (0).
        const nu = coord.x.sub(u0).div(width);
        const nv = coord.y.sub(v0).div(height);
        const rim = smoothstep(0.66, 1.04, vec2(nu.sub(0.455).div(0.27), nv.sub(0.54).div(0.19)).length());
        const aperture = skin.uJawOpen.clamp();
        const deepShade = aperture.mul(0.18).add(0.03);
        const rimShade = aperture.mul(0.58).add(0.22);
        const cavityShade = mix(deepShade, rimShade, rim);
        skin.colorNode = skin.colorNode.mul(mix(float(1), cavityShade, inLining));
    }
    const oral = tongue?.material;
    if (!(tongue && oral instanceof RealisticOralMaterial))
        return;
    const position = tongue.geometry.getAttribute('position');
    if (!position)
        return;
    const bounds = new Box3(), point = new Vector3();
    // geometry.boundingBox also encloses every extreme morph target.
    for (let i = 0; i < position.count; i++)
        bounds.expandByPoint(point.fromBufferAttribute(position, i));
    const { z: depth } = bounds.getSize(new Vector3());
    if (!depth)
        return;
    const midDepth = 0.5 * (bounds.min.z + bounds.max.z);
    // Only the front of the tongue can see the studio softboxes. Keep its
    // moist highlight while suppressing the bright reflection on the root.
    const tip = vertexStage(smoothstep(midDepth, bounds.max.z, positionGeometry.z));
    const exposure = tip.mul(0.83).add(0.07);
    oral.specularIntensityNode = oral.specularIntensityNode.mul(exposure);
    oral.clearcoatNode = oral.clearcoatNode.mul(exposure);
    oral.roughnessNode = oral.roughnessNode.add(exposure.oneMinus().mul(0.08));
}
/**
 * Owns all loaded bust GPU resources, bound TSL portrait materials, VRM-Core solver,
 * and discovered ARKit morph targets for a talking-head portrait bust.
 */
export class PortraitBustBinding {
    root;
    hints;
    meshes = [];
    morphMeshes = [];
    faceMeshes = [];
    skinMeshes = [];
    eyeMeshes = [];
    skinMaterials = [];
    oralMaterials = [];
    hairCardMeshes = [];
    poseNormalUpdaters = [];
    morphVelocityTrackers = [];
    microStrandRibbons;
    reclaimedMorphBytes = 0;
    reclaimedMorphVertices = 0;
    reclaimedMorphMeshes = 0;
    targets;
    asymmetry = new Float32Array(4);
    wrinkles = computeArkitWrinkleWeights(undefined, undefined);
    resources = new Set();
    poreStrengths = new Map();
    cards = [];
    facialCards = [];
    hairMeshes = [];
    eyeEnvMaterials = [];
    reflection;
    leftEyeMaterial;
    rightEyeMaterial;
    leftCorneaMaterial;
    rightCorneaMaterial;
    caruncleMaterial;
    conjunctivaMaterial;
    onHairMaterial;
    _alphaMode = 'opaque';
    _alphaToCoverage = false;
    _primaryFaceMesh;
    _solver;
    constructor(gltf, hintsOverride) {
        this.root = gltf.scene;
        this.hints = hintsOverride ?? readPortraitBindingHints(gltf);
        this.targets = { meshes: this.morphMeshes };
        // Claim ownership of all loaded geometries, skeletons, raw materials and textures
        // before any validation or material adaptation can throw.
        gltf.scene.traverse(node => {
            const mesh = node;
            if (!mesh.isSkinnedMesh)
                return;
            this.meshes.push(mesh);
            this.resources.add(mesh.geometry).add(mesh.skeleton).add(mesh.material);
            for (const map of Object.values(mesh.material)) {
                if (map instanceof Texture) {
                    map.anisotropy = 8;
                    this.resources.add(map);
                }
            }
        });
    }
    get alphaMode() {
        return this._alphaMode;
    }
    get alphaToCoverage() {
        return this._alphaMode === 'mask' && this._alphaToCoverage;
    }
    get solver() {
        if (!this._solver)
            throw new Error('Portrait bust has not been bound.');
        return this._solver;
    }
    get primaryFaceMesh() {
        if (!this._primaryFaceMesh)
            throw new Error('Portrait bust has no bound face mesh.');
        return this._primaryFaceMesh;
    }
    get hairMaterials() {
        return this.hairMeshes.map(mesh => mesh.material);
    }
    get eyeMaterials() {
        return {
            left: this.leftEyeMaterial,
            right: this.rightEyeMaterial,
            leftCornea: this.leftCorneaMaterial,
            rightCornea: this.rightCorneaMaterial,
            caruncle: this.caruncleMaterial,
            conjunctiva: this.conjunctivaMaterial,
        };
    }
    /** Sync custom eye reflection envMaps (`Eye_Cornea`, `Eye_TearLine`, `Eye_Caruncle`) with studio orbit. */
    setEyeEnvMapRotationY(rad) {
        const yaw = Number.isFinite(rad) ? rad : 0;
        for (let i = 0; i < this.eyeEnvMaterials.length; i++) {
            this.eyeEnvMaterials[i].envMapRotation.y = yaw;
        }
    }
    /** @internal Called by `bindPortraitBust` inside an ownership-preserving try/catch. */
    bind(gltf, options) {
        options.signal?.throwIfAborted();
        const hints = this.hints;
        this.onHairMaterial = options.onHairMaterial;
        if (options.style === 'realistic') {
            if (hints?.id !== options.id)
                throw new Error('Missing realistic tutor bindings.');
            if (!options.createEyeReflection)
                throw new Error('Missing eye reflection factory.');
            this.reflection = options.createEyeReflection();
            this.resources.add(this.reflection);
        }
        if (options.prepareMesh) {
            for (const mesh of this.meshes) {
                options.prepareMesh(mesh, mesh.material);
            }
        }
        if (options.reclaimZeroDeltaMorphs !== false) {
            const reclaimed = new Set();
            for (const mesh of this.meshes) {
                if (reclaimed.has(mesh.geometry)) {
                    // GLTFLoader can share one geometry across multiple nodes.
                    mesh.morphTargetInfluences = undefined;
                    mesh.morphTargetDictionary = undefined;
                    this.reclaimedMorphMeshes++;
                    continue;
                }
                const result = decoupleZeroDeltaMorphs(mesh);
                if (!result.reclaimed)
                    continue;
                reclaimed.add(mesh.geometry);
                this.reclaimedMorphBytes += result.reclaimedBytes;
                this.reclaimedMorphVertices += result.vertexCount;
                this.reclaimedMorphMeshes++;
            }
        }
        for (const mesh of this.meshes) {
            if (mesh.morphTargetInfluences?.length)
                this.morphMeshes.push(mesh);
        }
        for (const mesh of this.morphMeshes) {
            if (mesh.morphTargetInfluences?.length === ARKIT_COUNT)
                this.faceMeshes.push(mesh);
        }
        const requireArkit = options.requireCanonicalArkit52 ?? true;
        if (requireArkit) {
            const valid = this.faceMeshes.length > 0 && this.faceMeshes.every(mesh => ARKIT_NAMES.every((name, i) => mesh.morphTargetDictionary?.[name] === i));
            if (!valid)
                throw new Error('Missing canonical tutor face channels.');
        }
        const mode = options.hairAlphaMode;
        this._alphaToCoverage = mode === 'mask' && Boolean(options.hairAlphaToCoverage);
        const caruncleName = hints?.eyes.caruncle ?? 'Eye_Caruncle';
        const liningName = hints?.eyes.lining ?? 'Eye_Conjunctiva';
        let defaultWrinkles;
        let tongue;
        for (const mesh of this.meshes) {
            const raw = mesh.material;
            const renderOrder = mesh.renderOrder;
            const { name, userData: meta, color, roughness, metalness, map, normalMap, normalScale } = raw;
            const pbr = { color, roughness, metalness };
            mesh.frustumCulled = false;
            mesh.receiveShadow = true;
            mesh.castShadow = !raw.transparent;
            let material = raw;
            let card = false;
            if (name === 'Avatar') {
                material = new AvatarMaterial({
                    ...pbr,
                    map,
                    normalMap,
                    normalScale,
                    ormMap: raw.roughnessMap,
                    mode: 'stylized-pbr',
                    liveRegions: false,
                    celStrength: 0,
                });
            }
            else if (hints && name === hints.skin.material) {
                // A body primitive may use the same skin material with a different UV chart.
                let wrinkleMap = mesh.morphTargetInfluences?.length ? options.wrinkleMap : null;
                if (wrinkleMap === undefined) {
                    const baked = raw.wrinkleMap ?? meta.wrinkleMap;
                    if (baked instanceof Texture) {
                        wrinkleMap = baked;
                    }
                    else {
                        if (!defaultWrinkles) {
                            defaultWrinkles = createDefaultArkitWrinkleTexture();
                            this.attachResource(defaultWrinkles);
                        }
                        wrinkleMap = defaultWrinkles;
                    }
                }
                const skinOptions = {
                    ...pbr,
                    map,
                    normalMap,
                    normalScale,
                    ormSssMap: raw.roughnessMap,
                    cavityStrength: raw.aoMapIntensity,
                    wrinkleMap,
                    rimTransmissionStrength: 1,
                    // Soft satin with a broad highlight across the natural lip creases.
                    lipWetStrength: 0.14,
                    lipWetRoughness: 0.36,
                    ...(options.microPoreMap ? { microPoreMap: options.microPoreMap } : {}),
                };
                const skin = new RealisticSkinMaterial(skinOptions);
                this.attachResource(skin);
                this.skinMeshes.push(mesh);
                this.skinMaterials.push(skin);
                options.onSkinMaterial?.(skin, raw, mesh);
                if (skin.microPoreMap)
                    this.poreStrengths.set(skin, skin.uMicroPoreStrength.value);
                material = skin;
            }
            else if (hints?.eyes.interior.includes(name)) {
                const { irisUvCenter, irisUvRadius, irisUvLinear } = hints.eyes;
                const eye = new RealisticEyeMaterial({
                    map,
                    irisUvCenter: new Vector2(irisUvCenter[0], irisUvCenter[1]),
                    irisUvRadius,
                    ...(irisUvLinear !== undefined ? { irisUvLinear } : {}),
                    eyeRoughness: roughness,
                });
                if (meta.gazeBone === 'leftEye') {
                    this.leftEyeMaterial = eye;
                    this.targets.leftEyeMaterial = eye;
                }
                else if (meta.gazeBone === 'rightEye') {
                    this.rightEyeMaterial = eye;
                    this.targets.rightEyeMaterial = eye;
                }
                mesh.castShadow = false;
                this.eyeMeshes.push(mesh);
                material = eye;
            }
            else if (hints && (hints.eyes.cornea.includes(name) || hints.eyes.tearLine === name)) {
                const tear = hints.eyes.tearLine === name;
                const { irisUvCenter, irisUvRadius } = hints.eyes;
                const surface = tear
                    ? createRealisticTearLineMaterial({
                        ...(typeof meta.ior === 'number' ? { ior: meta.ior } : {}),
                    })
                    : createRealisticCorneaMaterial({
                        irisUvCenter: new Vector2(irisUvCenter[0], irisUvCenter[1]),
                        irisUvRadius,
                        ...(typeof meta.ior === 'number' ? { ior: meta.ior } : {}),
                    });
                if (!tear) {
                    const cornea = surface;
                    if (meta.gazeBone === 'leftEye' || name === hints.eyes.cornea[0] || /_L$/i.test(name)) {
                        this.leftCorneaMaterial = cornea;
                    }
                    else if (meta.gazeBone === 'rightEye' || name === hints.eyes.cornea[1] || /_R$/i.test(name)) {
                        this.rightCorneaMaterial = cornea;
                    }
                }
                if (this.reflection) {
                    surface.envMap = this.reflection.texture;
                    surface.envMapIntensity = tear ? 1.15 : 1.0;
                    this.eyeEnvMaterials.push(surface);
                }
                mesh.castShadow = false;
                mesh.renderOrder = tear ? 2 : 1;
                this.eyeMeshes.push(mesh);
                material = surface;
            }
            else if (hints && name === caruncleName) {
                const caruncle = createRealisticCaruncleMaterial({
                    color,
                    roughness: Math.min(roughness || 0.24, 0.28),
                });
                if (this.reflection) {
                    caruncle.envMap = this.reflection.texture;
                    caruncle.envMapIntensity = 0.55;
                    this.eyeEnvMaterials.push(caruncle);
                }
                mesh.castShadow = false;
                mesh.receiveShadow = false;
                this.caruncleMaterial = caruncle;
                this.eyeMeshes.push(mesh);
                material = caruncle;
            }
            else if (hints && name === liningName) {
                // Match Eye_Interior's peripheral sclera reflectance (calibrated GLB baseColor * scleraTint)
                // and disable directional cast-shadow reception so Head shadow maps never black out eye corners.
                const scleraTint = new Color('#ebe0d6');
                const calibratedIvory = color ? color.clone().multiply(scleraTint) : undefined;
                const conjunctiva = createRealisticConjunctivaMaterial({
                    ...(calibratedIvory ? { ivoryColor: calibratedIvory } : {}),
                });
                mesh.castShadow = false;
                mesh.receiveShadow = false;
                this.conjunctivaMaterial = conjunctiva;
                this.eyeMeshes.push(mesh);
                material = conjunctiva;
            }
            else if (hints?.hair.materials.includes(name) || name === 'Cards' || name === 'HairScalp' || name === 'Scalp') {
                if (name !== 'Scalp') {
                    const proxy = mesh.geometry.getAttribute(hints?.hair.threeAttribute ?? '_proxy_normal');
                    if (proxy?.itemSize !== 3)
                        throw new Error('Missing hair proxy normal on ' + name);
                    mesh.geometry.setAttribute(hints?.hair.bindAs ?? 'proxyNormal', proxy);
                    card = true;
                    this.hairCardMeshes.push(mesh);
                    this._alphaMode = mode;
                }
                if (hints)
                    mesh.castShadow = hints.hair.shadowCasters.includes(name);
                if (name === 'HairScalp' && (!raw.vertexColors || mesh.geometry.getAttribute('color')?.itemSize !== 4)) {
                    throw new Error('Missing RGBA scalp coverage.');
                }
                const hair = createPortraitHairMaterial(raw, {
                    realistic: !!hints,
                    alphaMode: mode,
                    alphaToCoverage: this._alphaToCoverage,
                });
                this.attachResource(hair);
                this.hairMeshes.push(mesh);
                mesh.renderOrder = hairOrder(raw, hair, renderOrder);
                options.onHairMaterial?.(hair, raw, mesh);
                material = hair;
            }
            else if (hints && /^(Teeth|Tongue|Gum|Enamel|Oral)/i.test(name)) {
                const part = /tongue/i.test(name)
                    ? 'tongue'
                    : /enamel/i.test(name)
                        ? 'enamel'
                        : /^gum/i.test(name)
                            ? 'gum'
                            : 'teethGums';
                if (part === 'tongue')
                    tongue = mesh;
                const oral = createRealisticOralMaterial({
                    part, map, color,
                    upperArch: /upper/i.test(name),
                    ...(part === 'tongue' ? { oralBounceStrength: 0.26 }
                        : { oralBounceStrength: 0.40, oralBounceColor: 0xffdfcf }),
                });
                this.attachResource(oral);
                this.oralMaterials.push(oral);
                material = oral;
            }
            else if (/^(Eyelash|Eyebrow)/.test(name)) {
                mesh.renderOrder = 3;
                material.depthWrite = false;
                material.forceSinglePass = true;
                const brow = name.startsWith('Eyebrow');
                const kind = brow ? 2 : name.includes('Lower') ? 1 : 0;
                if (!brow) {
                    raw.color.set(kind === 0 ? '#1b120e' : '#32241d');
                    raw.roughness = 0.9;
                }
                if (options.microStrandData && mesh.visible) {
                    const firstStrand = options.microStrandData.kinds.indexOf(kind);
                    if (firstStrand >= 0) {
                        this.facialCards.push({ mesh, opacity: raw.opacity, firstStrand, kind });
                    }
                }
            }
            material.side = raw.side;
            this.resources.add(material);
            mesh.material = material;
            // Even rigid eye, body and hair primitives need identical held bone
            // blends on Metal. Only morphing meshes allocate a history texture.
            const velocity = applyMorphAwareVelocityFix(mesh, material);
            this.attachResource(velocity);
            if (mesh.geometry.morphAttributes.position?.length)
                this.morphVelocityTrackers.push(velocity);
            if (card)
                this.cards.push({ mesh, raw, velocity, renderOrder });
        }
        if (hints && (!this.targets.leftEyeMaterial || !this.targets.rightEyeMaterial)) {
            throw new Error('Incomplete tutor eye bindings.');
        }
        this._solver = new VrmCoreSolver(gltf, { fixedHz: options.solverFixedHz ?? 90 });
        const { head, neck, leftEye, rightEye } = this._solver.humanoidBones;
        Object.assign(this.targets, { head, neck, leftEye, rightEye });
        this._primaryFaceMesh = this.skinMeshes.find(m => m.morphTargetInfluences?.length === ARKIT_COUNT)
            ?? this.faceMeshes[0]
            ?? this.morphMeshes[0];
        if (this._primaryFaceMesh && this._primaryFaceMesh.material instanceof RealisticSkinMaterial) {
            shadeOralCavity(this._primaryFaceMesh, hints?.skin.oralLiningUvRect ?? DEFAULT_ORAL_LINING_UV_RECT, tongue);
        }
        for (const mesh of this.morphMeshes) {
            const geometry = mesh.geometry, morphs = geometry.morphAttributes;
            if (!morphs.position?.length)
                continue;
            if ((this.skinMeshes.includes(mesh) || mesh === this._primaryFaceMesh) &&
                geometry.hasAttribute('normal') && !morphs.normal?.length && !('tangent' in morphs)) {
                const updater = createPoseCorrectNormalsUpdater(mesh);
                this.poseNormalUpdaters.push(updater);
                this.attachResource(updater);
            }
        }
        this.setMicroPoreEnabled(options.microStrandTier === 'ultra');
        if (options.microStrandData && this._primaryFaceMesh) {
            const ribbons = new MicroStrandRibbons({
                source: this._primaryFaceMesh,
                data: options.microStrandData,
                tier: options.microStrandTier ?? 'standard',
            });
            this.microStrandRibbons = ribbons;
            this.attachResource(ribbons);
            this.setMicroStrandTier(options.microStrandTier ?? 'standard');
        }
    }
    /** Adjust the finish in place, preserving each skin's roughness when omitted. */
    setLipWetness(strength, roughness) {
        for (const skin of this.skinMaterials) {
            skin.uLipWetStrength.value = clamp01(strength);
            if (roughness !== undefined)
                skin.uLipWetRoughness.value = clamp01(roughness);
        }
    }
    /** Preserve each skin's calibrated strength across quality switches. */
    setMicroPoreEnabled(enabled) {
        for (const [skin, strength] of this.poreStrengths) {
            skin.uMicroPoreStrength.value = enabled ? strength : 0;
        }
    }
    /** The pass owns the depth texture. Refresh the copied light transforms after each render. */
    setRimDepthTransmission(uniforms) {
        for (const skin of this.skinMaterials) {
            if (uniforms)
                skin.setRimDepthTransmission(uniforms);
            else
                skin.clearRimDepthTransmission();
        }
    }
    setMicroStrandTier(tier) {
        const ribbons = this.microStrandRibbons;
        if (!ribbons)
            return;
        ribbons.setTier(tier);
        const missing = 1 - ribbons.activeStrands / ribbons.capacity;
        for (const { mesh, opacity, firstStrand, kind } of this.facialCards) {
            // Brows are painted into the skin. The lid needs its own continuous
            // line behind the individual curled lashes, including at full density.
            const backing = kind === 2 ? 0 : kind === 0 ? 0.70 + 0.30 * missing : 0.58 + 0.34 * missing;
            const coverage = firstStrand >= ribbons.activeStrands ? 1 : backing;
            mesh.visible = coverage > 0;
            mesh.material.opacity = opacity * coverage;
        }
    }
    /**
     * Call after TutorFaceDriver.applyToRig and before rendering. The returned
     * weights are reused. Velocity history is committed by the MRT after draw.
     */
    updateDynamicFace(options) {
        for (let i = 0; i < this.poseNormalUpdaters.length; i++) {
            this.poseNormalUpdaters[i].updateIfChanged(options?.epsilon);
        }
        const face = this._primaryFaceMesh;
        const influences = face?.morphTargetInfluences;
        const dict = face?.morphTargetDictionary;
        const w = computeArkitWrinkleWeights(influences, dict, this.wrinkles, this.asymmetry);
        const aperture = computeLipAperture(influences, dict);
        const pose = options?.pose;
        if (pose) {
            this.leftEyeMaterial?.setPupilScale(pose.pupilScale);
            this.rightEyeMaterial?.setPupilScale(pose.pupilScale);
        }
        for (let i = 0; i < this.skinMaterials.length; i++) {
            const skin = this.skinMaterials[i];
            skin.setWrinkleWeights?.(w.nasolabial, w.glabella, w.forehead, w.crowsFeet);
            skin.uWrinkleAsymmetry.value.fromArray(this.asymmetry);
            skin.setJawOpen?.(aperture);
        }
        for (let i = 0; i < this.oralMaterials.length; i++) {
            this.oralMaterials[i].setJawOpen(aperture);
        }
        if (influences && dict) {
            const read = (key) => {
                const idx = dict[key];
                return idx === undefined ? 0 : (influences[idx] ?? 0);
            };
            const leftLid = {
                blink: read('eyeBlinkLeft'),
                wide: read('eyeWideLeft'),
                squint: read('eyeSquintLeft'),
                gazePitch: pose?.leftEyePitchRad ?? -(this._solver?.humanoidBones.leftEye?.rotation.x ?? 0),
                gazeYaw: pose?.leftEyeYawRad ?? (this._solver?.humanoidBones.leftEye?.rotation.y ?? 0),
            };
            const rightLid = {
                blink: read('eyeBlinkRight'),
                wide: read('eyeWideRight'),
                squint: read('eyeSquintRight'),
                gazePitch: pose?.rightEyePitchRad ?? -(this._solver?.humanoidBones.rightEye?.rotation.x ?? 0),
                gazeYaw: pose?.rightEyeYawRad ?? (this._solver?.humanoidBones.rightEye?.rotation.y ?? 0),
            };
            this.leftEyeMaterial?.setLidState(leftLid);
            this.rightEyeMaterial?.setLidState(rightLid);
            this.leftCorneaMaterial?.setLidState(leftLid);
            this.rightCorneaMaterial?.setLidState(rightLid);
            this.conjunctivaMaterial?.setLidState(leftLid, rightLid);
            this.caruncleMaterial?.setLidState(leftLid, rightLid);
        }
        this.microStrandRibbons?.updateFromSourceMesh();
        // Only the velocity MRT knows the renderer frameId. Its object-update
        // hook prepares history once, even when the mesh is drawn repeatedly.
        return w;
    }
    setHairAlphaMode(mode, alphaToCoverage = this._alphaToCoverage) {
        alphaToCoverage = mode === 'mask' && alphaToCoverage;
        if (this._alphaMode === mode && this._alphaToCoverage === alphaToCoverage)
            return;
        if (!this.cards.length)
            return;
        this._alphaToCoverage = alphaToCoverage;
        for (const { mesh, raw, velocity, renderOrder } of this.cards) {
            const old = mesh.material;
            const next = createPortraitHairMaterial(raw, {
                realistic: !!this.hints,
                alphaMode: mode,
                alphaToCoverage,
            });
            this.attachResource(next);
            mesh.renderOrder = hairOrder(raw, next, renderOrder);
            this.onHairMaterial?.(next, raw, mesh);
            velocity.setMaterial(next);
            mesh.material = next;
            this.resources.delete(old);
            old.dispose();
        }
        this._alphaMode = mode;
    }
    /** Register an auxiliary GPU resource (e.g. pose-normal updater or micro-strand ribbons) for disposal with this bust. */
    attachResource(resource) {
        this.resources.add(resource);
    }
    dispose() {
        for (const resource of this.resources)
            resource.dispose();
        this.resources.clear();
        this.poreStrengths.clear();
        this.eyeEnvMaterials.length = 0;
        this.poseNormalUpdaters.length = this.morphVelocityTrackers.length = 0;
    }
}
/**
 * Bind a parsed portrait bust GLTF into calibrated TSL materials, VRM-Core rig,
 * and ARKit face targets. Releases all loaded GPU resources if binding fails or aborts.
 */
export function bindPortraitBust(gltf, options) {
    const binding = new PortraitBustBinding(gltf, options.hints);
    try {
        binding.bind(gltf, options);
        return binding;
    }
    catch (error) {
        binding.dispose();
        throw error;
    }
}
