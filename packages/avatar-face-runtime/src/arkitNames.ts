import {
  ARKIT52_INDEX, ARKIT52_NAMES, STYLIZED_EXTRA_NAMES, clamp01,
  type Arkit52Name, type StylizedExtraName,
} from '@foundry-3d/avatar-mocap-sdk';

export { ARKIT52_INDEX, ARKIT52_NAMES, STYLIZED_EXTRA_NAMES, clamp01 };
export type { Arkit52Name, StylizedExtraName };

/** Wire order in arkit52.json, lam-int8 packets and the split-head morph dictionary. */
export const ARKIT_NAMES = ARKIT52_NAMES;

export type ArkitName = Arkit52Name;
export type ArkitWeights = Record<ArkitName, number>;
export const ARKIT_COUNT = ARKIT_NAMES.length;
export const ARKIT_INDEX = ARKIT52_INDEX;
export const SPEECH_MOUTH_CHANNELS: readonly ArkitName[] = Object.freeze(ARKIT_NAMES.filter(
  name => name.startsWith('jaw') || name.startsWith('mouth') || name === 'tongueOut',
));
export const STYLIZED_EXTRA_MORPHS = STYLIZED_EXTRA_NAMES;
export const ALL_AVATAR_MORPHS = Object.freeze([...ARKIT_NAMES, ...STYLIZED_EXTRA_MORPHS] as const);
export type StylizedExtraMorphName = StylizedExtraName;
export type AvatarMorphName = typeof ALL_AVATAR_MORPHS[number];
export type AvatarMorphWeights = Record<AvatarMorphName, number>;
export type PartialMorphWeights = Partial<AvatarMorphWeights>;

export function createZeroArkitWeights(): ArkitWeights {
  const weights = {} as ArkitWeights;
  for (const name of ARKIT_NAMES) weights[name] = 0;
  return weights;
}

/** Recognize partial legacy rigs as well as full rigs. Bake validation is stricter. */
export function hasArkitMorphSet(
  morphs: Readonly<Record<string, number>> | readonly string[] | null | undefined,
): boolean {
  if (!morphs) return false;
  const keys = new Set(Array.isArray(morphs) ? morphs : Object.keys(morphs));
  return keys.has('jawOpen') && (keys.has('eyeBlinkLeft') || keys.has('eyeBlinkRight')) &&
    ARKIT_NAMES.filter(name => keys.has(name)).length >= 10;
}
