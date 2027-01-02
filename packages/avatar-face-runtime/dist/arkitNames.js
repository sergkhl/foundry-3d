import { ARKIT52_INDEX, ARKIT52_NAMES, STYLIZED_EXTRA_NAMES, clamp01, } from '@foundry-3d/avatar-mocap-sdk';
export { ARKIT52_INDEX, ARKIT52_NAMES, STYLIZED_EXTRA_NAMES, clamp01 };
/** Wire order in arkit52.json, lam-int8 packets and the split-head morph dictionary. */
export const ARKIT_NAMES = ARKIT52_NAMES;
export const ARKIT_COUNT = ARKIT_NAMES.length;
export const ARKIT_INDEX = ARKIT52_INDEX;
export const SPEECH_MOUTH_CHANNELS = Object.freeze(ARKIT_NAMES.filter(name => name.startsWith('jaw') || name.startsWith('mouth') || name === 'tongueOut'));
export const STYLIZED_EXTRA_MORPHS = STYLIZED_EXTRA_NAMES;
export const ALL_AVATAR_MORPHS = Object.freeze([...ARKIT_NAMES, ...STYLIZED_EXTRA_MORPHS]);
export function createZeroArkitWeights() {
    const weights = {};
    for (const name of ARKIT_NAMES)
        weights[name] = 0;
    return weights;
}
/** Recognize partial legacy rigs as well as full rigs. Bake validation is stricter. */
export function hasArkitMorphSet(morphs) {
    if (!morphs)
        return false;
    const keys = new Set(Array.isArray(morphs) ? morphs : Object.keys(morphs));
    return keys.has('jawOpen') && (keys.has('eyeBlinkLeft') || keys.has('eyeBlinkRight')) &&
        ARKIT_NAMES.filter(name => keys.has(name)).length >= 10;
}
