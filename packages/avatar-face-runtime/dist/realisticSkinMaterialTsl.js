import { ClampToEdgeWrapping, Color, DataTexture, LinearFilter, LinearSRGBColorSpace, Matrix4, MeshStandardMaterial, MeshStandardNodeMaterial, PhysicalLightingModel, RGBAFormat, UnsignedByteType, Vector2, Vector3, Vector4, } from 'three/webgpu';
import { D_GGX, F_Schlick, Fn, V_GGX_SmithCorrelated, ambientOcclusion, cameraViewMatrix, diffuseContribution, dot, float, ivec2, materialNormal, mix, normalMap, normalView, normalViewGeometry, normalWorld, overrideNode, positionGeometry, positionView, positionViewDirection, positionWorld, roughness, smoothstep, specularColorBlended, specularF90, texture, textureLoad, textureSize, uniform, uv, vec2, vec3, vec4, } from 'three/tsl';
import { assertTextureFormat } from './avatarMaterialNodes.js';
function validateMaps(options) {
    // KTX2Loader exposes the transcoded GPU format. Reject HDR transcodes as
    // well as non-linear or premultiplied data in the independent mask channels.
    for (const role of ['map', 'normalMap', 'ormSssMap', 'skinLutMap', 'microPoreMap', 'microPoreMaskMap', 'wrinkleMap']) {
        const tex = options[role];
        if (!tex)
            continue;
        assertTextureFormat(tex, role, {
            ldr: true,
            linear: role !== 'map',
            unpremultiplied: role !== 'map',
            rgba: role === 'ormSssMap' || role === 'microPoreMap' || role === 'wrinkleMap',
        });
        if ((role === 'microPoreMap' || role === 'wrinkleMap') && tex.image) {
            const { width, height } = tex.image;
            if (width !== height || (width !== 128 && !(role === 'microPoreMap' && width === 256))) {
                throw new Error(role + ' requires a 128x128' + (role === 'microPoreMap' ? ' or 256x256' : '') + ' tile');
            }
        }
    }
}
const LUT_SIZE = 64;
const MIN_RADIUS_MM = 2.5;
const FULL_LIP_GLOSS = 0.42;
let sharedSkinLut;
// GPU Gems 3, ch. 14, skin diffusion fit. Each row is variance (mm^2) and RGB energy.
const profile = [
    [0.0064, 0.233, 0.455, 0.649],
    [0.0484, 0.100, 0.336, 0.344],
    [0.187, 0.118, 0.198, 0.000],
    [0.567, 0.113, 0.007, 0.007],
    [1.99, 0.358, 0.004, 0.000],
    [7.41, 0.078, 0.000, 0.000],
];
/** Penner / FaceWorks ring integral. Stores the full linear response, with no albedo baked in. */
export function createPreIntegratedSkinLutTexture() {
    // Pair opposite arc offsets. The Gaussian kernel is independent of both axes.
    const step = 0.08;
    const kernel = Array.from({ length: 128 }, (_, i) => {
        const mm = (i + 0.5) * step;
        let r = 0, g = 0, b = 0;
        for (const [variance, red, green, blue] of profile) {
            const mass = step * Math.exp(-0.5 * mm * mm / variance) / Math.sqrt(2 * Math.PI * variance);
            r += mass * red;
            g += mass * green;
            b += mass * blue;
        }
        return { mm, r, g, b, cos: 0, sin: 0 };
    });
    const bytes = new Uint8Array(LUT_SIZE * LUT_SIZE * 4);
    let offset = 0;
    for (let y = 0; y < LUT_SIZE; y++) {
        const curvature = y / (LUT_SIZE - 1) / MIN_RADIUS_MM;
        for (const tap of kernel) {
            const angle = tap.mm * curvature;
            tap.cos = angle > Math.PI ? 0 : Math.cos(angle);
            tap.sin = angle > Math.PI ? 0 : Math.sin(angle);
        }
        for (let x = 0; x < LUT_SIZE; x++) {
            const nl = 2 * x / (LUT_SIZE - 1) - 1;
            const tangent = Math.sqrt(1 - nl * nl);
            let r = 0, g = 0, b = 0;
            for (const tap of kernel) {
                const a = nl * tap.cos, h = tangent * tap.sin;
                const light = Math.max(0, a + h) + Math.max(0, a - h);
                r += light * tap.r;
                g += light * tap.g;
                b += light * tap.b;
            }
            bytes[offset++] = Math.round(r * 255);
            bytes[offset++] = Math.round(g * 255);
            bytes[offset++] = Math.round(b * 255);
            bytes[offset++] = 255;
        }
    }
    const lut = new DataTexture(bytes, LUT_SIZE, LUT_SIZE, RGBAFormat, UnsignedByteType);
    lut.name = 'PreIntegratedSkin';
    lut.magFilter = lut.minFilter = LinearFilter;
    lut.wrapS = lut.wrapT = ClampToEdgeWrapping;
    lut.colorSpace = LinearSRGBColorSpace;
    lut.generateMipmaps = false;
    lut.needsUpdate = true;
    return lut;
}
// Use r187's distribution and correlated Smith visibility for both lobes,
// sharing the same safely normalized half vector and dielectric Fresnel.
function ggx(r, dotNH, dotNL, dotNV) {
    const alpha = r.clamp(0.045, 1).pow2();
    // r187 declares the BSDF functions as untyped OperatorNode results.
    const distribution = D_GGX({ alpha, dotNH });
    const visibility = V_GGX_SmithCorrelated({ alpha, dotNL, dotNV });
    return distribution.mul(visibility);
}
// Reorient tangent-space detail by the shortest rotation from +Z to the base.
function reorient(base, detail) {
    const t = base.add(vec3(0, 0, 1));
    const u = detail.mul(vec3(-1, -1, 1));
    return t.mul(dot(t, u)).sub(u.mul(t.z)).normalize();
}
function dimensions(map) {
    // TextureSizeNode returns uvec2 for 2D textures, untyped in @types/three r187.
    return vec2(textureSize(map));
}
function lipMask(packed) {
    // High oil can also mean an eyelid. Require low roughness or a wet margin.
    const glossy = smoothstep(0.29, 0.33, packed.g).oneMinus();
    return smoothstep(0.68, 0.88, packed.a).mul(glossy.max(smoothstep(0.83, 0.97, packed.a)));
}
function detailNodes(skin, packed, lips) {
    const scale = uniform(skin.normalScale).mul(skin.uPoreNormalStrength.max(0));
    const baseMap = skin.normalMap && texture(skin.normalMap, uv());
    let ao = mix(float(1), packed.r, skin.uCavityStrength.clamp());
    let surfaceRoughness = packed.g.mul(uniform(skin.roughness).onObjectUpdate(() => skin.roughness));
    // The ORM already bakes in gloss. Lift its roughness floor on bare lips
    // without smoothing away the normal map's creases or wetting drier legacy maps.
    const lipRoughness = mix(surfaceRoughness.max(0.50), surfaceRoughness.min(0.28), skin.lipGlossScale);
    surfaceRoughness = mix(surfaceRoughness, lipRoughness, lips);
    if (!skin.microPoreMap && !skin.wrinkleMap) {
        return { ao, surfaceRoughness, normal: baseMap ? normalMap(baseMap, scale) : materialNormal };
    }
    const base = baseMap ? baseMap.rgb.mul(2).sub(1) : vec3(0, 0, 1);
    let tangent = vec3(base.xy.mul(scale), base.z.max(1e-4)).normalize();
    let creaseShade;
    if (skin.wrinkleMap) {
        // Character-left is +X in bind space. Blend through the nose bridge
        // to keep the central brow and forehead continuous on asymmetric poses.
        const side = smoothstep(-0.018, 0.018, positionGeometry.x).mul(2).sub(1);
        const bias = skin.uWrinkleAsymmetry;
        const weights = skin.uWrinkleWeights.sub(bias.abs()).add(bias.mul(side)).clamp();
        const mask = texture(skin.wrinkleMap, uv());
        const center = dot(mask, weights);
        const dx = dot(texture(skin.wrinkleMap, uv().add(vec2(1 / 128, 0))), weights).sub(center);
        const dy = dot(texture(skin.wrinkleMap, uv().add(vec2(0, 1 / 128))), weights).sub(center);
        // A high signal is a depression. Its positive gradient tilts the normal inward.
        const strength = skin.uWrinkleStrength.clamp();
        const crevice = center.clamp().mul(strength);
        tangent = reorient(tangent, vec3(vec2(dx, dy).mul(strength), 1).normalize());
        surfaceRoughness = surfaceRoughness.add(crevice.mul(0.12));
        ao = ao.mul(crevice.mul(0.36).oneMinus());
        // Indirect AO alone gets lost under the key. Keep the diffuse shadow
        // inside the crease, with a linear response to each live ARKit weight.
        creaseShade = dot(mask.pow2(), weights).clamp().mul(strength).mul(0.4).oneMinus();
    }
    if (skin.microPoreMap) {
        const tiled = uv().mul(skin.uMicroPoreTiling.max(0.01));
        // Use unwrapped gradients so mip selection remains continuous at tile seams
        // even with a clamp sampler. Never change a borrowed texture's sampler.
        const pores = texture(skin.microPoreMap, tiled.fract()).grad(tiled.dFdx(), tiled.dFdy());
        const footprint = tiled.fwidth().mul(dimensions(pores));
        const resolved = smoothstep(1, 7, footprint.x.max(footprint.y)).oneMinus();
        const eyelids = smoothstep(0.45, 0.72, packed.b).mul(smoothstep(0.24, 0.47, packed.a));
        const zone = skin.microPoreMaskMap ? texture(skin.microPoreMaskMap, uv()).r
            : smoothstep(0.2, 0.38, packed.g).mul(smoothstep(0.13, 0.46, packed.r))
                .mul(lips.oneMinus()).mul(eyelids.oneMinus());
        const amount = skin.uMicroPoreStrength.clamp().mul(zone).mul(resolved);
        const xy = pores.rg.mul(2).sub(1).mul(amount);
        const detail = vec3(xy, dot(xy, xy).oneMinus().max(1e-5).sqrt());
        tangent = reorient(tangent, detail);
        ao = ao.mul(mix(float(1), pores.b, amount.mul(skin.uCavityStrength.clamp())));
        surfaceRoughness = surfaceRoughness.add(pores.a.mul(amount).mul(0.10));
    }
    // Let r187 handle both authored tangents and the derivative TBN fallback.
    return { ao, surfaceRoughness, creaseShade, normal: normalMap(tangent.mul(0.5).add(0.5)) };
}
function rimTransmission(skin, map, thickness) {
    const m = skin.uRimLightViewProj;
    const clip = m.mul(vec4(positionWorld, 1));
    const w = clip.w.max(1e-6);
    const ndc = clip.xyz.div(w);
    // WebGPU has a top-left texture origin and a zero-to-one clip depth.
    const coord = ndc.xy.mul(vec2(0.5, -0.5)).add(0.5);
    const size = dimensions(map);
    const pixel = ivec2(coord.clamp().mul(size).min(size.sub(1)));
    const tagScale = map.value.userData.rimDepthBlockerScale;
    const rawDepth = textureLoad(map.value, pixel).r;
    // The kit always exposes a forward WebGPU projection, even when the
    // renderer stores reversed depth. Resolve this choice at shader build time.
    const entry = typeof tagScale === 'number'
        ? Fn(({ renderer }) => renderer.reversedDepthBuffer ? rawDepth.oneMinus() : rawDepth)() : rawDepth;
    let valid = clip.w.greaterThan(0).and(ndc.x.abs().max(ndc.y.abs()).lessThanEqual(1))
        .and(ndc.z.greaterThanEqual(0)).and(ndc.z.lessThanEqual(1)).and(entry.lessThan(1));
    // webgpu-kit reserves a fractional bit for non-skin hits. Raw depth
    // textures from other cameras still work without this optional tag.
    if (typeof tagScale === 'number')
        valid = valid.and(rawDepth.mul(tagScale).fract().lessThan(0.25));
    const near = skin.uRimDepthNearFar.x, far = skin.uRimDepthNearFar.y;
    const range = far.sub(near);
    const ray = skin.uRimLightPos.sub(positionWorld);
    const ortho = skin.uRimIsOrthographic;
    // For a perspective camera, clip.w is axial distance. Project the depth
    // difference onto the actual ray, including off-axis foreshortening.
    const entryZ = near.mul(far).div(far.sub(entry.mul(range)).max(1e-6));
    const distance = ortho.select(ndc.z.sub(entry).mul(range), w.sub(entryZ).mul(ray.length().div(w)));
    valid = valid.and(distance.greaterThan(0.0002)).and(distance.lessThanEqual(0.042));
    const axis = vec4(0, 0, -1, 0).mul(m).xyz;
    const lightView = ortho.select(axis, ray).transformDirection(cameraViewMatrix);
    // Widen the exit lobe at grazing angles on the nasal alae. Front-lit
    // surfaces still receive zero transmission.
    const alignment = dot(lightView.negate(), positionViewDirection).clamp()
        .mul(dot(lightView.negate(), normalViewGeometry).clamp().sqrt());
    const transmission = skin.uRimSigmaRgb.max(0).mul(distance.clamp(0, 0.042)).negate().exp();
    // Peak at 5-8 mm. Fade near the entry surface to avoid amplifying
    // quantization, then roll off to zero before a ray can cross the skull.
    const thin = smoothstep(0.0014, 0.004, distance).mul(smoothstep(0.008, 0.026, distance).oneMinus());
    // Vermilion already contributes strong red pigment. Limit the added warmth
    // there and keep thin ear/lid glow natural under warm studio rim lighting + AgX Medium-High.
    const warmth = vec3(2.35, 0.64, 0.16).mul(thin).mul(skin.lipZone.mul(0.65).oneMinus());
    const tint = vec3(1).add(warmth).mul(smoothstep(0.026, 0.042, distance).oneMinus());
    const scattered = transmission.mul(tint).mul(skin.uRimLightColor).mul(diffuseContribution)
        .mul(thickness).mul(alignment).mul(skin.uRimTransmissionStrength.clamp()).mul(1 / Math.PI);
    return { lightView, color: valid.select(scattered, vec3(0)) };
}
function skinSurface(skin, packed) {
    // Change in geometric normal per meter, independent of distance to camera.
    // Pore detail belongs to the specular normal, not the curvature estimate.
    const tint = skin.uSssTint.rgb.clamp();
    const wrap = skin.uSssWrap.clamp();
    const curvature = normalViewGeometry.fwidth().length().div(positionView.fwidth().length().max(1e-6))
        .mul(MIN_RADIUS_MM / 1000 / 0.42).mul(wrap).clamp();
    const weight = packed.b.mul(skin.uSssStrength.clamp());
    // Keep the original channels for lip detection and oral shading. As the
    // coating dries, attenuate only lip oil and merge its lobe into the base.
    const dryDown = skin.lipZone.mul(skin.lipGlossScale.oneMinus());
    const oil = packed.a.mul(skin.uSecondarySpecStrength.clamp()).mul(mix(1, 0.2, dryDown));
    const edge = smoothstep(0.32, 0.96, packed.r).oneMinus();
    const innerLip = skin.lipZone.mul(edge);
    const wet = skin.lipZone.mul(skin.uLipWetStrength.clamp()).mul(mix(0.35, 1, edge.max(packed.a)));
    const coated = mix(skin.uSecondaryRoughness, skin.uLipWetRoughness, wet.mul(3).min(1));
    const secondary = mix(coated, roughness, dryDown);
    const nv = dot(normalView, positionViewDirection).clamp();
    // Cavity AO in the indirect BRDF alone leaves a hard glint where the
    // raking light catches the underside of the nostril. Filter both GGX lobes.
    const cavity = smoothstep(0.95, 1, packed.r).oneMinus().mul(skin.uCavityStrength.clamp());
    const specVisibility = smoothstep(0.48, 0.86, nv).oneMinus().mul(cavity).mul(0.76).oneMinus();
    const velvet = skin.uPeachFuzzColor.rgb.mul(nv.oneMinus().pow(4))
        .mul(skin.uPeachFuzzStrength.clamp()).mul(ambientOcclusion).mul(skin.lipZone.oneMinus());
    const rim = skin.rimDepthNode && rimTransmission(skin, skin.rimDepthNode, packed.b);
    return { tint, wrap, curvature, weight, oil: mix(oil, float(1), wet), secondary, wet, innerLip, nv, specVisibility, velvet, rim };
}
export class RealisticSkinLightingModel extends PhysicalLightingModel {
    skin;
    surface;
    constructor(skin, packed) {
        super();
        this.skin = skin;
        this.surface = skinSurface(skin, packed);
    }
    direct(input, _builder) {
        const { skin, surface: s } = this;
        const light = input.lightColor;
        const l = input.lightDirection;
        const v = positionViewDirection;
        const half = l.add(v);
        // L == -V at a directly backlit rim. WGSL evaluates both sides of select.
        const h = half.div(dot(half, half).max(1e-12).sqrt());
        const nl = dot(skin.diffuseNormal, l).clamp(-1, 1);
        const dotNL = dot(normalView, l).clamp(), dotNH = dot(normalView, h).clamp();
        const fresnel = F_Schlick({
            f0: specularColorBlended, f90: specularF90, dotVH: dot(v, h).clamp(),
        });
        const lutUV = vec2(nl.mul(0.5).add(0.5), s.curvature);
        // The endpoint samples are at texel centers. This LUT has only level zero.
        const lut = texture(skin.skinLutMap, lutUV.mul((LUT_SIZE - 1) / LUT_SIZE).add(0.5 / LUT_SIZE), 0);
        const cosine = mix(vec3(nl.clamp()), lut.rgb, s.weight);
        let rim = nl.negate().clamp().mul(dot(l.negate(), v).clamp().pow(3));
        if (s.rim) {
            // The measured rim replaces the matching light's approximate backscatter, and
            // suppresses unoccluded analytic backscatter from high hair-rim kickers behind the groom.
            const aligned = smoothstep(0.96, 0.999, dot(l, s.rim.lightView));
            const highHairRim = smoothstep(0.20, 0.50, l.y).mul(smoothstep(-0.20, -0.50, l.z));
            const suppress = aligned.max(highHairRim);
            rim = rim.mul(suppress.mul(skin.uRimTransmissionStrength.greaterThan(0).select(1, 0)).oneMinus());
        }
        // Light through thin tissue crosses two dielectric boundaries. Using the
        // reflection half-vector here would extinguish an exactly opposing light.
        const back = s.tint.mul(rim).mul(s.weight).mul(skin.uSssBackScatter.clamp()).mul(0.96 * 0.96);
        const diffuse = diffuseContribution.mul(cosine.mul(fresnel.oneMinus()).add(back));
        const fuzz = s.velvet.mul(nl.add(s.wrap).div(s.wrap.add(1)).clamp());
        const directDiffuse = input.reflectedLight.directDiffuse;
        directDiffuse.addAssign(diffuse.add(fuzz).mul(light).mul(1 / Math.PI));
        // Partition the reflected energy between the two microfacet populations, applying
        // subtle sphere-area roughness broadening on dry/satin skin so directional studio
        // lights read like a soft ~30 deg octabox while wet lip meniscus stays crisp.
        // PhysicalLightingModel.start supplies r187's multi-scattering compensation.
        const dryMask = s.wet.oneMinus();
        const areaBroad = roughness.mul(roughness).add(dryMask.mul(0.010)).sqrt().min(1);
        const areaOil = s.secondary.mul(s.secondary).add(dryMask.mul(0.014)).sqrt().min(1);
        const broad = ggx(areaBroad, dotNH, dotNL, s.nv);
        const oil = ggx(areaOil, dotNH, dotNL, s.nv);
        const specular = fresnel.mul(mix(broad, oil, s.oil)).mul(this.multiScatteringCompensation);
        const directSpecular = input.reflectedLight.directSpecular;
        directSpecular.addAssign(specular.mul(light).mul(dotNL).mul(s.specVisibility));
    }
    indirect(builder) {
        const { ambientOcclusion: ao, reflectedLight } = builder.context;
        const { innerLip, rim } = this.surface;
        const aperture = this.skin.uJawOpen.clamp();
        // As the jaw opens more studio light reaches the occluded inner edge.
        ao.addAssign(ao.oneMinus().mul(innerLip).mul(aperture.mul(0.32).add(0.18)));
        super.indirect(builder);
        // Scale oral bounce by received light so it vanishes in an unlit scene.
        const bounce = reflectedLight.indirectDiffuse.add(reflectedLight.directDiffuse)
            .mul(vec3(0.12, 0.043, 0.029)).mul(innerLip).mul(aperture);
        reflectedLight.indirectDiffuse.addAssign(bounce);
        if (rim)
            reflectedLight.directDiffuse.addAssign(rim.color);
    }
}
function unit(v) {
    return Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : 0;
}
/** Opaque skin. All supplied textures and the shared default LUT are borrowed. */
export class RealisticSkinMaterial extends MeshStandardNodeMaterial {
    isRealisticSkinMaterial = true;
    uSssStrength = uniform(0.55).setName('uSssStrength');
    uSssWrap = uniform(0.42).setName('uSssWrap');
    uSssTint = uniform(new Color('#e85a3a')).setName('uSssTint');
    uSssBackScatter = uniform(0.28).setName('uSssBackScatter');
    uSecondarySpecStrength = uniform(0.24).setName('uSecondarySpecStrength');
    uSecondaryRoughness = uniform(0.22).setName('uSecondaryRoughness');
    uPeachFuzzStrength = uniform(0.16).setName('uPeachFuzzStrength');
    uPeachFuzzColor = uniform(new Color('#f7e4d8')).setName('uPeachFuzzColor');
    uCavityStrength = uniform(1).setName('uCavityStrength');
    uPoreNormalStrength = uniform(1).setName('uPoreNormalStrength');
    uDiffuseNormalBlend = uniform(0.35).setName('uDiffuseNormalBlend');
    uMicroPoreTiling = uniform(18).setName('uMicroPoreTiling');
    uMicroPoreStrength = uniform(0).setName('uMicroPoreStrength');
    uWrinkleWeights = uniform(new Vector4(0, 0, 0, 0)).setName('uWrinkleWeights');
    uWrinkleAsymmetry = uniform(new Vector4(0, 0, 0, 0)).setName('uWrinkleAsymmetry');
    uWrinkleStrength = uniform(0.62).setName('uWrinkleStrength');
    uLipWetStrength = uniform(FULL_LIP_GLOSS).setName('uLipWetStrength');
    uLipWetRoughness = uniform(0.14).setName('uLipWetRoughness');
    lipGlossScale = this.uLipWetStrength.div(FULL_LIP_GLOSS).clamp().toVar('lipGlossScale');
    uJawOpen = uniform(0).setName('uJawOpen');
    uRimLightViewProj = uniform(new Matrix4()).setName('uRimLightViewProj');
    uRimLightPos = uniform(new Vector3()).setName('uRimLightPos');
    uRimLightColor = uniform(new Vector3(1, 1, 1)).setName('uRimLightColor');
    uRimDepthNearFar = uniform(new Vector2(0.01, 1)).setName('uRimDepthNearFar');
    uRimIsOrthographic = uniform(true).setName('uRimIsOrthographic');
    uRimTransmissionStrength = uniform(0).setName('uRimTransmissionStrength');
    uRimSigmaRgb = uniform(new Vector3(18, 52, 88)).setName('uRimSigmaRgb');
    ormSssMap;
    skinLutMap;
    microPoreMap;
    microPoreMaskMap;
    wrinkleMap;
    diffuseNormal = mix(normalViewGeometry, normalView, this.uDiffuseNormalBlend.clamp())
        .normalize().toVar('skinDiffuseNormal');
    lipZone;
    rimDepthNode = null;
    rimStrength = 0.85;
    packed;
    constructor(options = {}) {
        super();
        validateMaps(options);
        this.name = 'RealisticSkin';
        this.map = options.map ?? null;
        this.normalMap = options.normalMap ?? null;
        this.ormSssMap = options.ormSssMap ?? null;
        this.skinLutMap = options.skinLutMap ?? (sharedSkinLut ??= createPreIntegratedSkinLutTexture());
        this.microPoreMap = options.microPoreMap ?? null;
        this.microPoreMaskMap = options.microPoreMaskMap ?? null;
        this.wrinkleMap = options.wrinkleMap ?? null;
        this.aoMap = this.roughnessMap = this.ormSssMap;
        this.color.set(options.color ?? 0xffffff);
        this.roughness = options.roughness ?? (this.ormSssMap ? 1 : 0.5);
        this.metalness = options.metalness ?? 0;
        if (options.normalScale)
            this.normalScale.copy(options.normalScale);
        this.uSssStrength.value = options.sssStrength ?? this.uSssStrength.value;
        this.uSssWrap.value = options.sssWrap ?? this.uSssWrap.value;
        if (options.sssTint !== undefined)
            this.uSssTint.value.set(options.sssTint);
        this.uSssBackScatter.value = options.sssBackScatter ?? this.uSssBackScatter.value;
        this.uSecondarySpecStrength.value = options.secondarySpecStrength ?? this.uSecondarySpecStrength.value;
        this.uSecondaryRoughness.value = options.secondaryRoughness ?? this.uSecondaryRoughness.value;
        this.uPeachFuzzStrength.value = options.peachFuzzStrength ?? this.uPeachFuzzStrength.value;
        if (options.peachFuzzColor !== undefined)
            this.uPeachFuzzColor.value.set(options.peachFuzzColor);
        this.uCavityStrength.value = options.cavityStrength ?? this.uCavityStrength.value;
        this.uPoreNormalStrength.value = options.poreNormalStrength ?? this.uPoreNormalStrength.value;
        this.uDiffuseNormalBlend.value = options.diffuseNormalBlend ?? this.uDiffuseNormalBlend.value;
        this.uMicroPoreTiling.value = options.microPoreTiling ?? this.uMicroPoreTiling.value;
        this.uMicroPoreStrength.value = this.microPoreMap ? options.microPoreStrength ?? 0.45 : 0;
        this.uWrinkleStrength.value = options.wrinkleStrength ?? this.uWrinkleStrength.value;
        if (options.wrinkleWeights)
            this.setWrinkleWeights(...options.wrinkleWeights.toArray());
        this.uLipWetStrength.value = options.lipWetStrength ?? this.uLipWetStrength.value;
        this.uLipWetRoughness.value = options.lipWetRoughness ?? this.uLipWetRoughness.value;
        this.setJawOpen(options.jawOpen ?? 0);
        this.rimStrength = options.rimTransmissionStrength ?? this.rimStrength;
        if (options.rimSigmaRgb)
            this.uRimSigmaRgb.value.copy(options.rimSigmaRgb);
        if (options.rimDepthMap) {
            this.setRimDepthTransmission({
                rimDepthMap: options.rimDepthMap,
                rimLightViewProj: options.rimLightViewProj ?? this.uRimLightViewProj.value,
                rimLightPos: options.rimLightPos ?? this.uRimLightPos.value,
                rimLightColor: options.rimLightColor ?? this.uRimLightColor.value,
                rimDepthNearFar: options.rimDepthNearFar ?? this.uRimDepthNearFar.value,
                isOrthographic: options.isOrthographic,
            });
        }
        this.setupSkinNodes();
    }
    setupSkinNodes() {
        const packed = this.packed = this.ormSssMap ? texture(this.ormSssMap, uv()).clamp() : vec4(1, 1, 0.32, 0.3);
        const albedo = uniform(this.color).rgb;
        const projected = this.map && texture(this.map, uv()).rgb;
        this.lipZone = lipMask(packed);
        const base = projected ? albedo.mul(projected) : albedo;
        const detail = detailNodes(this, packed, this.lipZone);
        const color = base.mul(mix(vec3(1), vec3(1.07, 1.01, 1.10), this.lipZone.mul(this.lipGlossScale)));
        this.colorNode = detail.creaseShade ? color.mul(detail.creaseShade) : color;
        this.normalNode = detail.normal;
        this.aoNode = detail.ao;
        this.roughnessNode = detail.surfaceRoughness.clamp();
        // r187 EnvironmentNode uses normalWorld for PMREM irradiance and normalView
        // for reflected radiance. This also smooths hemisphere and SH probe lighting.
        this.contextNode = overrideNode(normalWorld, this.diffuseNormal.transformNormalByInverseViewMatrix(cameraViewMatrix));
    }
    copy(source) {
        if (!(source instanceof RealisticSkinMaterial))
            return super.copy(source);
        // r187 NodeMaterial.copy calls Texture.copy on existing textures (including
        // the singleton) and aliases uniform nodes. Copy standard state and rewire.
        MeshStandardMaterial.prototype.copy.call(this, source);
        Object.assign(this, {
            ormSssMap: source.ormSssMap, skinLutMap: source.skinLutMap, microPoreMap: source.microPoreMap,
            microPoreMaskMap: source.microPoreMaskMap, wrinkleMap: source.wrinkleMap,
        });
        for (const name of [
            'uSssStrength', 'uSssWrap', 'uSssBackScatter', 'uSecondarySpecStrength', 'uSecondaryRoughness',
            'uPeachFuzzStrength', 'uCavityStrength', 'uPoreNormalStrength', 'uDiffuseNormalBlend', 'uMicroPoreTiling',
            'uMicroPoreStrength', 'uWrinkleStrength', 'uLipWetStrength', 'uLipWetRoughness', 'uJawOpen',
            'uRimTransmissionStrength', 'uRimIsOrthographic',
        ])
            this[name].value = source[name].value;
        this.uSssTint.value.copy(source.uSssTint.value);
        this.uPeachFuzzColor.value.copy(source.uPeachFuzzColor.value);
        this.uWrinkleWeights.value.copy(source.uWrinkleWeights.value);
        this.uWrinkleAsymmetry.value.copy(source.uWrinkleAsymmetry.value);
        this.uRimSigmaRgb.value.copy(source.uRimSigmaRgb.value);
        this.uRimLightPos.value.copy(source.uRimLightPos.value);
        this.uRimLightColor.value.copy(source.uRimLightColor.value);
        this.uRimDepthNearFar.value.copy(source.uRimDepthNearFar.value);
        this.uRimLightViewProj.value.copy(source.uRimLightViewProj.value);
        this.rimStrength = source.rimStrength;
        this.rimDepthNode = source.rimDepthMap && texture(source.rimDepthMap);
        this.setupSkinNodes();
        this.needsUpdate = true;
        return this;
    }
    setWrinkleWeights(nasolabial, glabella, forehead, crowsFeet) {
        this.uWrinkleAsymmetry.value.setScalar(0);
        this.uWrinkleWeights.value.set(unit(nasolabial), unit(glabella), unit(forehead), unit(crowsFeet));
    }
    setJawOpen(v) {
        this.uJawOpen.value = unit(v);
    }
    get rimDepthMap() {
        return this.rimDepthNode?.value ?? null;
    }
    /** Call after updating the pass. Pose and color changes update uniforms in place. */
    setRimDepthTransmission(config) {
        const { rimDepthMap, rimDepthNearFar: range, rimLightColor: color } = config;
        if (!(range.x >= 0 && range.y > range.x && Number.isFinite(range.y)) ||
            (config.isOrthographic === false && range.x === 0)) {
            throw new RangeError('Invalid rimDepthNearFar for the rim camera');
        }
        if (this.rimDepthMap !== rimDepthMap) {
            this.rimDepthNode = texture(rimDepthMap);
            this.uRimTransmissionStrength.value = this.rimStrength;
            this.needsUpdate = true;
        }
        this.uRimLightViewProj.value.copy(config.rimLightViewProj);
        this.uRimLightPos.value.copy(config.rimLightPos);
        if (color instanceof Color)
            this.uRimLightColor.value.set(color.r, color.g, color.b);
        else
            this.uRimLightColor.value.copy(color);
        this.uRimDepthNearFar.value.copy(range);
        this.uRimIsOrthographic.value = config.isOrthographic ?? true;
        if (config.rimSigmaRgb)
            this.uRimSigmaRgb.value.copy(config.rimSigmaRgb);
        if (config.rimTransmissionStrength !== undefined)
            this.uRimTransmissionStrength.value = config.rimTransmissionStrength;
    }
    clearRimDepthTransmission() {
        if (!this.rimDepthNode)
            return;
        this.rimDepthNode = null;
        this.uRimTransmissionStrength.value = 0;
        this.needsUpdate = true;
    }
    setupLightingModel() {
        return new RealisticSkinLightingModel(this, this.packed);
    }
}
export function createRealisticSkinMaterial(options = {}) {
    return new RealisticSkinMaterial(options);
}
