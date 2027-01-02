import { EnvironmentNode, LinearSRGBColorSpace, MeshPhysicalNodeMaterial, MeshStandardNodeMaterial, NoColorSpace, PhysicalLightingModel, RGB_BPTC_SIGNED_Format, RGB_BPTC_UNSIGNED_Format, RGBAFormat, RGBA_ASTC_4x4_Format, RGBA_BPTC_Format, RGBA_ETC2_EAC_Format, RGBA_S3TC_DXT5_Format, UnsignedByteType, } from 'three/webgpu';
import { EnvironmentBRDF, EnvironmentBRDF_MultiScattering, attribute, clearcoatNormalView, clearcoatRoughness, diffuseColor, diffuseContribution, float, metalness, mix, normalView, positionViewDirection, roughness, smoothstep, specularColorBlended, specularF90, varying, vec3, } from 'three/tsl';
import { computeSkinCurvature, samplePreIntegratedSkinLut } from './skinShadingNodes.js';
/** GPU texture formats carrying four independent RGBA channels (including UASTC transcodes). */
export const RGBA_TEXTURE_FORMATS = new Set([
    RGBAFormat,
    RGBA_ASTC_4x4_Format,
    RGBA_BPTC_Format,
    RGBA_ETC2_EAC_Format,
    RGBA_S3TC_DXT5_Format,
]);
export function isLinear(map) {
    return map.colorSpace === NoColorSpace || map.colorSpace === LinearSRGBColorSpace;
}
export function isLdrTexture(map) {
    return map.type === UnsignedByteType
        && map.format !== RGB_BPTC_SIGNED_Format
        && map.format !== RGB_BPTC_UNSIGNED_Format;
}
export function hasRgbaChannels(map) {
    return RGBA_TEXTURE_FORMATS.has(map.format);
}
/** Shared TSL map validator for LDR, linear, unpremultiplied, and four-channel RGBA data maps. */
export function assertTextureFormat(map, role, options = {}) {
    if (!map)
        return;
    if (options.ldr && !isLdrTexture(map)) {
        throw new Error(`${role} requires an LDR texture`);
    }
    if (options.linear && options.unpremultiplied) {
        if (!isLinear(map) || map.premultiplyAlpha) {
            throw new Error(`${role} requires unpremultiplied linear data`);
        }
    }
    else if (options.linear && !isLinear(map)) {
        throw new Error(`${role} requires linear data`);
    }
    else if (options.unpremultiplied && map.premultiplyAlpha) {
        throw new Error(`${role} requires unpremultiplied data`);
    }
    if (options.rgba && !hasRgbaChannels(map)) {
        throw new Error(`${role} requires four independent RGBA channels`);
    }
}
/** Reuse the diffuse PMREM sample for the broad multiple-scattering lobe.
 * Taking the difference at the environment node keeps fill lights and light
 * maps out of that lobe regardless of light order, with no extra texture fetch. */
class StudioEnvironmentNode extends EnvironmentNode {
    setup(builder) {
        const { irradiance, lightingModel } = builder.context;
        const before = irradiance.toConst();
        const result = super.setup(builder);
        lightingModel.diffuseEnvironment = irradiance.sub(before).mul(1 / Math.PI).toConst('diffuseEnvironment');
        return result;
    }
}
// NodeMaterial.copy calls destination.copy(value) for populated slots. Clear
// only the borrowed texture slots that it will overwrite so it assigns the
// source references without modifying or re-uploading the previous textures.
function detachBorrowedMaps(target, source) {
    for (const [key, value] of Object.entries(target)) {
        if (value?.isTexture && Reflect.get(source, key) !== undefined)
            Reflect.set(target, key, null);
    }
}
export class StudioStandardNodeMaterial extends MeshStandardNodeMaterial {
    copy(source) {
        if (source === this)
            return this;
        detachBorrowedMaps(this, source);
        return super.copy(source);
    }
    setupEnvironment(builder) {
        const env = super.setupEnvironment(builder);
        return env && new StudioEnvironmentNode(env.envNode);
    }
    setupLightingModel() {
        return new StudioLightingModel();
    }
}
export class StudioPhysicalNodeMaterial extends MeshPhysicalNodeMaterial {
    copy(source) {
        if (source === this)
            return this;
        detachBorrowedMaps(this, source);
        return super.copy(source);
    }
    setupEnvironment(builder) {
        const env = super.setupEnvironment(builder);
        return env && new StudioEnvironmentNode(env.envNode);
    }
    setupLightingModel() {
        return new StudioLightingModel(this.useClearcoat, this.useSheen, this.useIridescence, this.useAnisotropy, this.useTransmission, this.useDispersion, this.useRetroreflection, this.useDiffuseRoughness);
    }
}
/** Preserve the studio's calibrated response while using r188's unified irradiance. */
export class StudioLightingModel extends PhysicalLightingModel {
    diffuseEnvironment;
    indirectRadiance(_radianceAt, _builder) {
        // In r188 ambient and hemisphere lights have already added to irradiance
        // here. EnvironmentNode writes PMREM radiance independently of this hook.
    }
    indirect(builder) {
        const context = builder.context;
        // Delegate optional physical lobes and custom indirect coverage to Three.
        if (this.sheen || this.iridescence || this.diffuseRoughness || context.indirectDiffuse || context.indirectSpecular) {
            return super.indirect(builder);
        }
        const { irradiance, radiance, ambientOcclusion: ao, reflectedLight } = context;
        const dielectric = this.totalScatteringDielectric;
        // The portrait maps encode scalar visibility. Multi-bounce AO would lift
        // bright sclera, skin creases and dyed fibers a second time.
        const diffuse = irradiance.mul(diffuseContribution.mul(1 / Math.PI)).mul(dielectric.oneMinus());
        reflectedLight.indirectDiffuse.addAssign(diffuse.mul(ao));
        // The r187 studio used the rough reflection for single scattering and
        // the cosine-weighted environment for multiple scattering. Reuse r188's
        // split-sum LUT and energy compensation, including on metallic slots.
        const dfg = this.dfg;
        const single = specularColorBlended.rgb.mul(dfg.x).add(specularF90.mul(dfg.y));
        let specular = radiance.mul(single);
        if (this.diffuseEnvironment) {
            const metallic = EnvironmentBRDF_MultiScattering({ specularColor: diffuseColor.rgb, specularF90, dfg });
            const multiple = mix(dielectric, metallic, metalness).sub(single);
            specular = specular.add(this.diffuseEnvironment.mul(multiple));
        }
        const nv = normalView.dot(positionViewDirection).clamp();
        const exponent = roughness.mul(-16).sub(1).exp2();
        const visibility = ao.sub(nv.add(ao).pow(exponent).oneMinus()).clamp();
        reflectedLight.indirectSpecular.addAssign(specular.mul(visibility));
        if (this.clearcoat) {
            const coat = EnvironmentBRDF({
                dotNV: clearcoatNormalView.dot(positionViewDirection).clamp(),
                specularColor: vec3(0.04), specularF90: float(1), roughness: clearcoatRoughness,
            });
            const coatLight = this.clearcoatSpecularIndirect;
            coatLight.addAssign(this.clearcoatRadiance.mul(coat).mul(ao));
        }
    }
}
export class AvatarLightingModel extends StudioLightingModel {
    strength;
    skinSss;
    skinCurvature;
    constructor(strength, skinSss) {
        super();
        this.strength = strength;
        this.skinSss = skinSss;
        if (skinSss) {
            this.skinCurvature = computeSkinCurvature(skinSss.wrap ?? float(0.42));
        }
    }
    direct(input, builder) {
        // Isolate this light's diffuse lobe. The standard implementation still
        // contributes specular, shadowing, environment and occlusion normally.
        const pbr = vec3(0).toVar();
        super.direct({ ...input, reflectedLight: { ...input.reflectedLight, directDiffuse: pbr } }, builder);
        const nl = normalView.dot(input.lightDirection);
        const celAmount = this.strength.clamp();
        let pbrDiffuse = pbr;
        if (this.skinSss && this.skinCurvature) {
            const lutRgb = samplePreIntegratedSkinLut(this.skinSss.skinLutMap, nl.clamp(-1, 1), this.skinCurvature);
            const sssDiffuse = diffuseContribution.mul(lutRgb).mul(input.lightColor).mul(1 / Math.PI);
            const sssWeight = this.skinSss.strength.clamp()
                .mul(this.skinSss.skinMask.clamp())
                .mul(celAmount.oneMinus());
            pbrDiffuse = mix(pbr, sssDiffuse, sssWeight);
        }
        const wrap = nl.add(0.32).div(1.32).clamp();
        // Let the jaw turn through a wider shadow transition. Fixed widths also
        // work inside the hair mask branch, where derivatives can be non-uniform.
        const shadowBand = smoothstep(0.12, 0.30, wrap);
        const litBand = smoothstep(0.67, 0.77, wrap);
        // Sharpen into a crisp two-band stylized terminator with subtle cool shadow tint
        // and warm subsurface terminator lift without harsh floor() aliasing.
        const crispShadow = smoothstep(0.28, 0.52, shadowBand);
        const crispLit = smoothstep(0.34, 0.58, litBand);
        const celLevel = crispShadow.mul(0.38).add(crispLit.mul(0.72)).add(0.06);
        const shadowTint = mix(vec3(0.72, 0.78, 0.94), vec3(1.03, 1.0, 0.96), crispLit);
        const terminatorWarmth = crispShadow.mul(crispLit.oneMinus()).mul(vec3(0.14, 0.05, 0.01));
        const cel = vec3(celLevel).mul(shadowTint).add(terminatorWarmth)
            .mul(diffuseContribution).mul(input.lightColor).mul(1 / Math.PI);
        const direct = input.reflectedLight.directDiffuse;
        direct.addAssign(mix(pbrDiffuse, cel, celAmount));
    }
    indirect(builder) {
        super.indirect(builder);
        const { reflectedLight } = builder.context;
        // Moderate ambient/IBL fill when celStrength > 0 (0.60 at cel = 1.0) so key-light cel
        // bands read clearly in bright outdoor plaza lighting while keeping PBR (cel = 0) bit-identical.
        reflectedLight.indirectDiffuse.mulAssign(mix(float(1), float(0.60), this.strength.clamp()));
    }
}
/** Use a flat integer varying so adjacent atlas layers never interpolate. */
export const slotLayer = varying(attribute('aSlotLayer', 'uint'), 'vSlotLayer').setInterpolation('flat');
