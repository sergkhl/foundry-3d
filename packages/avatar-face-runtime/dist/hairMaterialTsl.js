// Hair optics adapted from vibegameengine/mesh-2-hair (6_hairShaderMaterial.ts).
// Copyright (c) 2026 VibeGameEngine, MIT. See ../LICENSE.mesh-2-hair.
import { DoubleSide, FrontSide, RedFormat, RGFormat, Vector3, } from 'three/webgpu';
import { Fn, If, ambientOcclusion, atan, attribute, cross, diffuseContribution, dot, float, luminance, materialOpacity, mix, modelViewMatrix, normalLocal, normalView, normalViewGeometry, positionGeometry, positionView, positionViewDirection, reference, referenceBuffer, smoothstep, tangentGeometry, tangentLocal, texture, uint, uniform, uv, varying, vec3, vec4, } from 'three/tsl';
import { DEFAULT_HAIR_ALPHA_CUTOFF, resolveHairAlphaMode, } from '@foundry-3d/webgpu-kit';
import { clamp01 } from './arkitNames.js';
import { AvatarMaterial } from './avatarMaterialTsl.js';
import { AvatarLightingModel, assertTextureFormat, slotLayer } from './avatarMaterialNodes.js';
function depthChannels(map) {
    // The old 2048x128 portrait atlas has the same name, with unrelated G/B
    // packing. The new 1024x256 atlas keeps its aspect ratio across mips.
    if (map?.name !== 'hair_blonde_depth' || map.format === RedFormat || map.format === RGFormat)
        return 'r';
    return !map.width || map.width === 4 * map.height ? 'rgb' : 'r';
}
// WGSL select evaluates both branches, including at a pole or with L == -V.
function safeNormalize3(v, fallback) {
    const lengthSq = dot(v, v);
    const unit = v.div(lengthSq.max(1e-12).sqrt());
    return lengthSq.greaterThan(1e-10).select(unit, fallback);
}
function transferNormal(hair, weight, hasProxy) {
    const radii = hair.uHairRadii.abs().max(1e-5);
    const proxy = hasProxy ? attribute('proxyNormal', 'vec3') :
        positionGeometry.sub(hair.uHairCenter).div(radii.mul(radii));
    const original = safeNormalize3(normalLocal, vec3(0, 1, 0));
    const sculpt = safeNormalize3(proxy, original);
    const blended = mix(original, sculpt, hair.uNormalTransfer.clamp().mul(weight));
    normalLocal.assign(safeNormalize3(blended, original));
}
// Three skins tangentLocal only for authored tangents. A cranial axis is a
// direction (w = 0), so head roll must rotate it without applying translation.
function cranialAxis(mesh) {
    const down = vec4(0, -1, 0, 0);
    if (!mesh.isSkinnedMesh)
        return down;
    const joints = attribute('skinIndex', 'uvec4'), weights = attribute('skinWeight', 'vec4');
    // The r187 ReferenceNode declaration omits its buffer element accessor.
    const buffer = referenceBuffer('skeleton.boneMatrices', 'mat4', mesh.skeleton.bones.length, null);
    const bones = buffer;
    const axis = reference('bindMatrix', 'mat4', null).mul(down);
    const rotate = (i) => bones.element(i).mul(axis);
    const posed = rotate(joints.x).mul(weights.x).add(rotate(joints.y).mul(weights.y))
        .add(rotate(joints.z).mul(weights.z)).add(rotate(joints.w).mul(weights.w));
    return reference('bindMatrixInverse', 'mat4', null).mul(posed);
}
function strandTangent(builder, hair, hasTangent) {
    // All lighting vectors are in view space. The double cross projects the
    // crown-to-tip axis onto the deformed volume, independent of the UV seams.
    const n = normalViewGeometry;
    const cranial = !hair.flowMap && (hair.tangentMode === 'cranial' || !hasTangent);
    const axis = cranial ? cranialAxis(builder.object) : vec4(0, -1, 0, 0);
    const down = varying(modelViewMatrix.mul(axis).xyz, 'vHairDown');
    const pole = n.z.abs().lessThan(0.9).select(vec3(0, 0, 1), vec3(1, 0, 0));
    const crown = safeNormalize3(cross(n, cross(down, n)), safeNormalize3(cross(n, pole), vec3(1, 0, 0)));
    const flowMap = hair.flowMap;
    if (cranial)
        return crown;
    let axisU, axisV;
    if (hasTangent) {
        // tangentLocal has already passed through Three's skinning and instancing.
        const t = varying(modelViewMatrix.mul(vec4(tangentLocal, 0)).xyz, 'vHairTangent');
        axisU = safeNormalize3(t.sub(n.mul(dot(n, t))), crown);
        if (!flowMap)
            return axisU;
        axisV = safeNormalize3(cross(n, axisU).mul(tangentGeometry.w), crown);
    }
    else {
        if (!flowMap)
            return crown;
        // Reconstruct the signed UV frame for cards without a baked glTF tangent.
        // Remove the pixel footprint before testing the length in meters. Otherwise
        // a close-up of a small card can look like a degenerate UV chart.
        const s = uv(), dx = s.dFdx(), dy = s.dFdy();
        const u = positionView.dFdx().mul(dy.y).sub(positionView.dFdy().mul(dx.y));
        const v = positionView.dFdy().mul(dx.x).sub(positionView.dFdx().mul(dy.x));
        const det = dx.x.mul(dy.y).sub(dx.y.mul(dy.x));
        const scale = det.sign().div(det.abs().max(1e-12));
        axisU = safeNormalize3(u.mul(scale), cross(crown, n));
        axisV = safeNormalize3(v.mul(scale), crown);
    }
    const flow = texture(flowMap, uv()).rg.mul(2).sub(1);
    return safeNormalize3(axisU.mul(flow.x).add(axisV.mul(flow.y)), axisV);
}
/** Per-fragment terms shared by all directional, point and spot lights. */
function fiberSurface(material, hair, weight, source) {
    // Merging can synthesize tangents and pad UVs. Keep the source groom's frame.
    const hasUV = source?.hasAttribute('uv'), hasTangent = source?.hasAttribute('tangent');
    const useUV = (builder) => hair.rootMode === 'uv' && (hasUV ?? builder.geometry.hasAttribute('uv'));
    const tip = Fn(builder => {
        if (useUV(builder))
            return uv().y.clamp();
        const height = positionGeometry.y.sub(hair.uHairCenter.y).div(hair.uHairRadii.y.abs().max(1e-5));
        return height.oneMinus().mul(0.72).clamp();
    })();
    const depth = hair.depthMap ? texture(hair.depthMap, uv()) : null;
    const relief = depth ? depth.r.clamp() : float(1);
    const packed = hair.depthMapChannels === 'rgb' ? depth : null;
    const visibility = packed ? mix(float(1), packed.g.clamp(), float(0.24)) : float(1);
    const strand = packed ? packed.b.clamp().mul(2).sub(1).mul(hair.uStrandIdVariation.clamp()) : float(0);
    const root = smoothstep(0, 0.52, tip).oneMinus().mul(hair.uRootAO.clamp()).mul(0.72).oneMinus();
    const cavity = relief.oneMinus().mul(hair.uRootAO.clamp()).mul(0.55).oneMinus();
    const ao = root.mul(cavity).mul(visibility).clamp(0.14, 1);
    const mapAO = material.aoNode;
    material.aoNode = mix(float(1), ao, weight).mul(mapAO ?? 1);
    const grain = Fn(builder => {
        let phase;
        if (useUV(builder)) {
            phase = uv().x.mul(2 * Math.PI * 41).add(uv().y.mul(4).sin());
        }
        else {
            // Use azimuth around the bind-space volume for atlas or UV-free hair.
            // Vary the spacing so repeated grooves do not look like a comb.
            const p = positionGeometry.sub(hair.uHairCenter).div(hair.uHairRadii.abs().max(1e-5));
            const azimuth = atan(p.x, p.z.add(1e-6));
            phase = azimuth.mul(324).add(azimuth.mul(97).add(p.y.mul(3)).sin().mul(1.4));
        }
        // Fade out each harmonic as its projected frequency approaches Nyquist.
        const width = phase.fwidth();
        return phase.sin().mul(0.6).mul(smoothstep(1.2, Math.PI, width).oneMinus())
            .add(phase.mul(1.75).sin().mul(0.4).mul(smoothstep(0.7, Math.PI / 1.75, width).oneMinus()));
    })();
    const detail = grain.mul(hair.uFiberDetail.clamp());
    const albedo = material.colorNode;
    const value = detail.mul(0.16).add(strand.mul(0.42)).mul(weight).add(1);
    material.colorNode = vec4(albedo.rgb.mul(value), albedo.a);
    const groove = hair.depthMap ? relief.sub(0.5).mul(0.16).mul(hair.uFiberDetail.clamp()) : float(0);
    const tangent = Fn(builder => strandTangent(builder, hair, hasTangent ?? builder.geometry.hasAttribute('tangent')))();
    const shift = detail.mul(0.055).add(groove).add(strand.mul(0.19));
    const r = safeNormalize3(tangent.add(normalView.mul(hair.uPrimaryShift.add(shift))), tangent);
    const trt = safeNormalize3(tangent.add(normalView.mul(hair.uSecondaryShift.sub(shift.mul(1.2)))), tangent);
    // TT takes a shorter path through pigment. Lift linear luminance toward its
    // square root with one gain for all channels, preserving dye hue and black.
    const pigment = diffuseContribution.div(luminance(diffuseContribution).max(0.01).sqrt());
    const warmth = smoothstep(0, 0.15, pigment.r.sub(pigment.b));
    const tint = pigment.mul(mix(vec3(1), vec3(1.22, 0.88, 0.68), warmth));
    const fresnel = dot(normalView, positionViewDirection).abs().clamp().oneMinus().pow(4.2);
    const rim = tint.mul(fresnel).mul(tip.mul(0.65).add(0.35)).mul(hair.uRimTransmission.max(0));
    return {
        tangent,
        r,
        trt,
        rim,
        warmth,
        exposure: hair.depthMap ? smoothstep(0.12, 0.72, relief) : float(1),
    };
}
function strandSpecular(t, h, exponent) {
    const th = dot(t, h).clamp(-1, 1);
    const sinTH = th.mul(th).oneMinus().max(1e-4).sqrt();
    return smoothstep(-1, 0, th).mul(sinTH.pow(exponent));
}
class HairLightingModel extends AvatarLightingModel {
    hair;
    surface;
    cel;
    mask;
    constructor(hair, surface, cel, mask) {
        super(cel);
        this.hair = hair;
        this.surface = surface;
        this.cel = cel;
        this.mask = mask;
    }
    start(builder) {
        // Keep derivatives, flow sampling and both shifted tangents outside the
        // per-light branches. Each lighting model belongs to one shader build.
        if (this.mask) {
            const s = this.surface;
            this.surface = {
                tangent: s.tangent.toConst('hairTangent'), r: s.r.toConst('hairR'),
                trt: s.trt.toConst('hairTRT'), rim: s.rim.toConst('hairTT'),
                warmth: s.warmth.toConst('hairWarmth'), exposure: s.exposure,
            };
        }
        super.start(builder);
    }
    direct(input, builder) {
        const light = input.lightColor;
        const mask = this.mask;
        if (!mask) {
            this.directHair(input, light);
            return;
        }
        // Keep the accumulators outside conditional blocks so Three initializes
        // them once. Only a fractional mask needs both BRDFs for the same pixel.
        const directDiffuse = vec3(0).toVar(), directSpecular = vec3(0).toVar();
        const branch = { ...input, reflectedLight: { ...input.reflectedLight, directDiffuse, directSpecular } };
        const radiance = light.toConst();
        If(mask.lessThan(1), () => {
            super.direct({ ...branch, lightColor: radiance.mul(mask.oneMinus()) }, builder);
        });
        If(mask.greaterThan(0), () => {
            this.directHair(branch, radiance.mul(mask));
        });
        input.reflectedLight.directDiffuse.addAssign(directDiffuse);
        input.reflectedLight.directSpecular.addAssign(directSpecular);
    }
    directHair(input, lightColor) {
        const { hair, surface } = this;
        const n = normalView, v = positionViewDirection, l = input.lightDirection;
        const h = safeNormalize3(l.add(v), surface.tangent);
        const nl = dot(n, l);
        const cel = this.cel.clamp();
        const wrap = nl.add(0.32).div(1.32).clamp();
        const bands = smoothstep(0.29, 0.31, wrap).mul(0.54).add(smoothstep(0.68, 0.7, wrap).mul(0.46));
        const albedo = diffuseContribution;
        const diffuse = albedo.mul(mix(wrap, bands, cel)).mul(1 / Math.PI);
        // Scheuermann's two shifted Kajiya-Kay lobes. The broad TRT reflection
        // passes through pigment twice. The narrower surface reflection stays clean.
        const sharpness = hair.uSpecSharpness.max(4);
        const primary = strandSpecular(surface.r, h, sharpness);
        const secondary = strandSpecular(surface.trt, h, sharpness.mul(0.45));
        const ring = smoothstep(0.54, 0.66, primary);
        const sheen = mix(vec3(1, 0.97, 0.92), albedo, 0.18).mul(mix(primary, ring, cel)).mul(0.24);
        const glint = albedo.mul(2.8).add(vec3(0.14, 0.09, 0.05))
            .mul(secondary).mul(hair.uSecondaryStrength.max(0)).mul(cel.mul(0.65).oneMinus());
        const gate = nl.add(0.32).clamp().mul(surface.exposure);
        const specular = sheen.add(glint).mul(hair.uAnisotropy.max(0)).mul(gate);
        // Approximate Marschner TT forward scattering. Light color already includes
        // distance, spot falloff and shadows. Occlusion also suppresses buried fibers.
        const back = dot(l.negate(), v).clamp().pow(2);
        const light = lightColor.mul(ambientOcclusion);
        // Keep cool and silver dyes legible under warm backlights. Limit the
        // correction per channel so a saturated light cannot supply a missing hue.
        const neutral = vec3(luminance(light)).min(light.mul(3));
        const transmission = surface.rim.mul(back).mul(smoothstep(-0.45, 0.2, nl))
            .mul(mix(neutral, light, surface.warmth));
        const directDiffuse = input.reflectedLight.directDiffuse;
        const directSpecular = input.reflectedLight.directSpecular;
        directDiffuse.addAssign(diffuse.mul(light).add(transmission));
        directSpecular.addAssign(specular.mul(light));
    }
}
export class AvatarHairMaterial extends AvatarMaterial {
    uHairCenter = uniform(new Vector3()).setName('uHairCenter');
    uHairRadii = uniform(new Vector3(0.1, 0.13, 0.11)).setName('uHairRadii');
    uNormalTransfer = uniform(0.7).setName('uNormalTransfer');
    uAnisotropy = uniform(0.65).setName('uAnisotropy');
    uPrimaryShift = uniform(-0.14).setName('uPrimaryShift');
    uSpecSharpness = uniform(96).setName('uSpecSharpness');
    uSecondaryShift = uniform(0.22).setName('uSecondaryShift');
    uSecondaryStrength = uniform(0.38).setName('uSecondaryStrength');
    uRimTransmission = uniform(0.8).setName('uRimTransmission');
    uRootAO = uniform(0.55).setName('uRootAO');
    uFiberDetail = uniform(0.35).setName('uFiberDetail');
    uStrandIdVariation = uniform(0.14).setName('uStrandIdVariation');
    uShadowAlphaCutoff = uniform(0.35).setName('uShadowAlphaCutoff');
    alphaMode;
    flowMap;
    depthMap;
    depthMapChannels;
    tangentMode;
    rootMode;
    hairMask;
    surface;
    constructor(options = {}) {
        super({ ...options, liveRegions: false });
        this.name = 'AvatarHair';
        this.flowMap = options.flowMap ?? null;
        this.depthMap = options.depthMap ?? null;
        this.depthMapChannels = options.depthMapChannels ?? depthChannels(this.depthMap);
        assertTextureFormat(this.flowMap, 'flowMap', { linear: true, unpremultiplied: true });
        assertTextureFormat(this.depthMap, 'depthMap', { linear: true, unpremultiplied: true });
        this.alphaMode = options.alphaMode ?? 'opaque';
        if (this.alphaMode !== 'opaque') {
            this.side = DoubleSide;
            this.alphaHash = this.alphaMode === 'alphaHash';
            this.alphaTest = this.alphaMode === 'mask' ? clamp01(options.alphaCutoff ?? 0.38) : 0;
            if (this.alphaMode === 'blend') {
                // NodeMaterial premultiplies the lit output once, including specular.
                this.transparent = this.premultipliedAlpha = this.forceSinglePass = true;
                this.depthWrite = false;
            }
            else {
                this.alphaToCoverage = options.alphaToCoverage ?? false;
            }
        }
        this.tangentMode = options.tangentMode ?? 'auto';
        this.rootMode = options.rootMode ?? 'uv';
        this.hairMask = options.hairMask?.clamp() ?? null;
        if (options.hairCenter)
            this.uHairCenter.value.copy(options.hairCenter);
        if (options.hairRadii)
            this.uHairRadii.value.copy(options.hairRadii);
        this.uNormalTransfer.value = clamp01(options.normalTransfer ?? this.uNormalTransfer.value);
        this.uAnisotropy.value = options.anisotropy ?? this.uAnisotropy.value;
        this.uPrimaryShift.value = options.primaryShift ?? this.uPrimaryShift.value;
        this.uSpecSharpness.value = options.specSharpness ?? this.uSpecSharpness.value;
        this.uSecondaryShift.value = options.secondaryShift ?? this.uSecondaryShift.value;
        this.uSecondaryStrength.value = options.secondaryStrength ?? this.uSecondaryStrength.value;
        this.uRimTransmission.value = options.rimTransmission ?? this.uRimTransmission.value;
        this.uRootAO.value = clamp01(options.rootAO ?? this.uRootAO.value);
        this.uFiberDetail.value = clamp01(options.fiberDetail ?? this.uFiberDetail.value);
        this.uStrandIdVariation.value = clamp01(options.strandIdVariation ?? this.uStrandIdVariation.value);
        this.uShadowAlphaCutoff.value = clamp01(options.shadowAlphaCutoff ?? this.uShadowAlphaCutoff.value);
        this.surface = fiberSurface(this, this, this.hairMask ?? float(1));
        if (this.alphaMode !== 'opaque')
            this.setupCoverage(clamp01(options.hashAlphaFloor ?? 0));
    }
    setupCoverage(hashFloor) {
        // Renderer._getShadowNodes in r187 multiplies map.a * colorNode.a but
        // ignores opacityNode. Move the shared albedo alpha to opacityNode for
        // the beauty pass, leaving the renderer's single map factor in shadows.
        const albedo = this.colorNode;
        // Array textures stay on the layered path in AvatarMaterial. Sample
        // their coverage directly so shadow shaders never need the fiber BRDF.
        const map = this.sourceMaps.map;
        const alpha = !map ? float(1) : this.map ? texture(map, uv()).a : texture(map, uv()).depth(slotLayer).a;
        const shadowFactor = Fn(builder => {
            const opacity = reference('opacity', 'float', this);
            return this.vertexColors && builder.geometry.getAttribute('color')?.itemSize === 4
                ? opacity.mul(attribute('color', 'vec4').a) : opacity;
        })();
        this.colorNode = Fn(builder => {
            if ('isShadowPassMaterial' in builder.material) {
                return vec4(0, 0, 0, this.map ? shadowFactor : shadowFactor.mul(alpha));
            }
            return vec4(albedo.rgb, 1);
        })();
        // Keep hashing within the edge transition. Low nonzero mip texels
        // otherwise pop up at full brightness against the dark background.
        let coverage = albedo.a;
        if (this.alphaHash && hashFloor > 0) {
            const start = Math.min(hashFloor, 0.96);
            // Prefilter the coverage by just under one mip. Color and strand
            // relief still use the original footprint, as does shadow coverage.
            const matte = this.map ? texture(this.map, uv()).bias(float(0.8)).a : albedo.a;
            coverage = smoothstep(start, start + 0.04, matte);
        }
        this.opacityNode = materialOpacity.mul(coverage);
        if (this.alphaMode === 'blend') {
            // MRT velocity does not blend. Empty texels must leave the visible
            // surface's vector intact. Three applies COLOR_0.a to beauty separately.
            this.maskNode = albedo.a.mul(shadowFactor).greaterThan(1 / 255);
        }
        // The shadow override copies alphaTest, but neither alphaHash nor
        // alphaToCoverage. maskShadowNode discards depth without requiring
        // transmitted shadow maps, unlike castShadowNode.
        if (this.alphaHash || this.alphaMode === 'blend') {
            this.maskShadowNode = alpha.mul(shadowFactor).greaterThan(this.uShadowAlphaCutoff.clamp());
        }
    }
    setupBindNormal(builder) {
        transferNormal(this, this.hairMask ?? float(1), builder.geometry.hasAttribute('proxyNormal'));
    }
    tintAlbedo(base, rgba) {
        // Lift dark melanin while keeping painted strand contrast and texture alpha.
        const luma = base.rgb.dot(vec3(0.2126, 0.7152, 0.0722));
        const dyeValue = luma.max(0).sqrt().mul(0.7).add(0.3);
        const dyed = super.tintAlbedo(base, rgba, dyeValue);
        return this.hairMask ? mix(base, dyed, this.hairMask) : dyed;
    }
    setupLightingModel() {
        return new HairLightingModel(this, this.surface, this.uCelStrength, this.hairMask);
    }
    /**
     * Apply a `@foundry-3d/webgpu-kit` `HairAlphaResolution` to this material.
     * Sculpted solid hair meshes stay opaque; hybrid V-cambered hair cards toggle cleanly
     * between Standard/Mobile B1 `mask` (`alphaHash: false`, `alphaTest: cutoff`) and
     * opt-in Desktop Ultra B2 / 16spp film `alphaHash` (`alphaHash: true`, `alphaTest: 0`).
     * Returns true when any material state changed (and sets `needsUpdate = true`).
     */
    applyHairAlphaResolution(resolution) {
        const isCardSurface = this.userData?.hairGeometryStyle === 'cards'
            || this.alphaMode !== 'opaque'
            || this.alphaHash
            || this.alphaTest > 0;
        if (!isCardSurface) {
            const sculpted = resolveHairAlphaMode({
                tier: resolution.tier,
                geometryStyle: 'sculpted',
                enableTraa: resolution.useTraa,
            });
            const nextSide = sculpted.doubleSide ? DoubleSide : FrontSide;
            const changed = this.alphaHash !== sculpted.alphaHash
                || this.alphaTest !== sculpted.alphaCutoff
                || this.side !== nextSide
                || this.alphaMode !== sculpted.alphaMode;
            this.alphaHash = sculpted.alphaHash;
            this.alphaTest = sculpted.alphaCutoff;
            this.side = nextSide;
            this.alphaMode = sculpted.alphaMode;
            if (changed)
                this.needsUpdate = true;
            return changed;
        }
        const storedCutoff = typeof this.userData?.hairMaskCutoff === 'number'
            ? this.userData.hairMaskCutoff
            : (this.alphaTest > 0 ? this.alphaTest : DEFAULT_HAIR_ALPHA_CUTOFF);
        this.userData.hairGeometryStyle = 'cards';
        this.userData.hairMaskCutoff = storedCutoff;
        const resolved = resolveHairAlphaMode({
            tier: resolution.tier,
            geometryStyle: 'cards',
            enableTraa: resolution.useTraa,
            alphaCutoff: storedCutoff,
        });
        const nextSide = resolved.doubleSide ? DoubleSide : FrontSide;
        const changed = this.alphaHash !== resolved.alphaHash
            || this.alphaTest !== resolved.alphaCutoff
            || this.side !== nextSide
            || this.alphaMode !== resolved.alphaMode;
        this.alphaHash = resolved.alphaHash;
        this.alphaTest = resolved.alphaCutoff;
        this.side = nextSide;
        this.alphaMode = resolved.alphaMode;
        if (changed)
            this.needsUpdate = true;
        return changed;
    }
    /** Static convenience helper delegating to `material.applyHairAlphaResolution(resolution)`. */
    static applyHairAlphaResolution(material, resolution) {
        return material.applyHairAlphaResolution(resolution);
    }
    /** Retain this groom's optical controls and independent palette on a baked body. */
    forSlot(layer, options, source) {
        return new HairSlotMaterial(this, layer, options, source);
    }
}
class HairSlotMaterial extends AvatarMaterial {
    hair;
    slotWeight;
    weight;
    hasProxy;
    surface;
    // Three's Material.clone() constructs the destination without arguments.
    constructor(hair = new AvatarHairMaterial(), layer = 0, options = {}, source) {
        super({ ...options, liveRegions: false });
        this.hair = hair;
        // Suit and hair can both use a complete RGBA palette in the same draw.
        this.uTintR.setName('uSuitTintR');
        this.uTintG.setName('uSuitTintG');
        this.uTintB.setName('uSuitTintB');
        this.uTintA.setName('uSuitTintA');
        this.uTintStrength.setName('uSuitTintStrength');
        this.uUnmaskedTintColor.setName('uSuitUnmaskedTintColor');
        this.uUnmaskedTintReferenceColor.setName('uSuitUnmaskedTintReferenceColor');
        this.uUnmaskedTintStrength.setName('uSuitUnmaskedTintStrength');
        this.slotWeight = slotLayer.equal(uint(layer)).select(float(1), float(0));
        this.weight = hair.hairMask ? this.slotWeight.mul(hair.hairMask) : this.slotWeight;
        this.hasProxy = source?.hasAttribute('proxyNormal') ?? false;
        this.surface = fiberSurface(this, hair, this.weight, source);
    }
    setupBindNormal() {
        transferNormal(this.hair, this.weight, this.hasProxy);
    }
    tintAlbedo(base, rgba) {
        return mix(super.tintAlbedo(base, rgba), this.hair.tintAlbedo(base, rgba), this.slotWeight);
    }
    setupLightingModel() {
        return new HairLightingModel(this.hair, this.surface, this.uCelStrength, this.weight);
    }
}
export function createAvatarHairMaterial(options = {}) {
    return new AvatarHairMaterial(options);
}
