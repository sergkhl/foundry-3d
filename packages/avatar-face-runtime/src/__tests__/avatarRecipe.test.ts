import { describe, expect, it } from 'vitest';
import schema from '../../../../contracts/avatar-recipe.schema.json' with { type: 'json' };
import {
  CANONICAL_BODY_TYPES,
  CANONICAL_EYEBROW_VARIANTS,
  CANONICAL_FACE_ARCHETYPES,
  CANONICAL_FACIAL_MARKS,
  CANONICAL_HAIRSTYLE_IDS,
  CANONICAL_JAW_CHIN_VARIANTS,
  CANONICAL_LIP_VARIANTS,
  CANONICAL_NOSE_VARIANTS,
  CANONICAL_SKIN_UNDERTONES,
  cloneAvatarRecipe,
  DEFAULT_AVATAR_RECIPE,
  DEFAULT_BODY_TYPE,
  DEFAULT_FACE_FEATURES,
  DEFAULT_PROPORTIONS,
  DEFAULT_SKIN_DETAILS,
  isCanonicalBodyType,
  isCanonicalEyeBrowVariant,
  isCanonicalFaceArchetype,
  isCanonicalFacialMark,
  isCanonicalHairstyleId,
  isCanonicalJawChinVariant,
  isCanonicalLipVariant,
  isCanonicalNoseVariant,
  isCanonicalSkinUndertone,
  parseAvatarRecipe,
  PROPORTION_BOUNDS,
  sanitizeFaceFeatures,
  sanitizeProportions,
  sanitizeSkinDetails,
  type AvatarRecipe,
} from '../avatarRecipe.ts';

function buildFullRecipe(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    schemaVersion: '1.0.0',
    displayName: 'Surveyor Nova',
    bodyType: 'feminine',
    presetId: 'preset_explorer_01',
    baseArchetype: 'hero_tripo_p2',
    heroAssetId: 'protagonist-feminine',
    shaderMode: 'stylized-pbr',
    celStrength: 0.2,
    proportions: {
      cartoon01: 0.55,
      heightM: 1.72,
      gender: 0.2,
      age: 0.35,
      build01: 0.5,
      age01: 0.3,
      muscle: 0.45,
      weight: 0.45,
    },
    faceFeatures: {
      faceArchetype: 'sculpted',
      eyeBrowVariant: 'arched',
      noseVariant: 'aquiline',
      jawChinVariant: 'tapered',
      lipVariant: 'defined',
    },
    skinDetails: {
      undertone: 'warm',
      freckles: 0.35,
      lipTintHex: '#b85a62',
      lipTintStrength: 0.4,
      eyeAccentStrength: 0.25,
      blushStrength: 0.2,
      facialMark: 'cheek_scar',
    },
    palette: {
      skinHex: '#d9a482',
      hairHex: '#231b18',
      irisHex: '#3f7e5c',
      suitPrimaryHex: '#24313f',
      suitAccentHex: '#e5c37a',
    },
    wearables: {
      hair: 'hair_curly_crown',
      undersuit: 'undersuit_dome',
      tops: 'explorer-tshirt',
      bottoms: 'explorer-field-pants',
      suit: null,
      boots: 'explorer-boots',
      backAccessory: 'explorer-survey-cloak',
      visorOpacity: 0.45,
      hairMode: 'tuck',
    },
    ...overrides,
  };
}

describe('AvatarRecipe v1.0.0 extended schema, presets, faceFeatures, skinDetails, and wardrobe slots', () => {
  it('exposes all 6 canonical hairstyles and keeps all curated enums synchronized with avatar-recipe.schema.json', () => {
    expect(CANONICAL_HAIRSTYLE_IDS).toEqual([
      'hair_swept_part',
      'hair_textured_crop',
      'hair_feathered_layers',
      'hair_bound_knot',
      'hair_curly_crown',
      'hair_coily_locs',
    ]);
    expect(schema.properties.wearables.properties.hair.enum).toEqual([...CANONICAL_HAIRSTYLE_IDS]);
    for (const hair of CANONICAL_HAIRSTYLE_IDS) {
      expect(isCanonicalHairstyleId(hair)).toBe(true);
      const parsed = parseAvatarRecipe(
        buildFullRecipe({
          wearables: {
            ...(buildFullRecipe().wearables as Record<string, unknown>),
            hair,
          },
        }),
      );
      expect(parsed.wearables.hair).toBe(hair);
    }

    expect(DEFAULT_BODY_TYPE).toBe('masculine');
    expect(schema.properties.bodyType.enum).toEqual([...CANONICAL_BODY_TYPES]);
    expect(schema.properties.faceFeatures.properties.faceArchetype.enum).toEqual([
      ...CANONICAL_FACE_ARCHETYPES,
    ]);
    expect(schema.properties.faceFeatures.properties.eyeBrowVariant.enum).toEqual([
      ...CANONICAL_EYEBROW_VARIANTS,
    ]);
    expect(schema.properties.faceFeatures.properties.noseVariant.enum).toEqual([
      ...CANONICAL_NOSE_VARIANTS,
    ]);
    expect(schema.properties.faceFeatures.properties.jawChinVariant.enum).toEqual([
      ...CANONICAL_JAW_CHIN_VARIANTS,
    ]);
    expect(schema.properties.faceFeatures.properties.lipVariant.enum).toEqual([
      ...CANONICAL_LIP_VARIANTS,
    ]);
    expect(schema.properties.skinDetails.properties.undertone.enum).toEqual([
      ...CANONICAL_SKIN_UNDERTONES,
    ]);
    expect(schema.properties.skinDetails.properties.facialMark.enum).toEqual([
      ...CANONICAL_FACIAL_MARKS,
    ]);

    expect(DEFAULT_PROPORTIONS.build01).toBe(0.45);
    expect(DEFAULT_PROPORTIONS.age01).toBe(0.25);
    expect(PROPORTION_BOUNDS.build01).toEqual([0, 1]);
    expect(PROPORTION_BOUNDS.age01).toEqual([0, 1]);
    expect(schema.properties.proportions.properties.build01).toMatchObject({
      type: 'number',
      minimum: 0,
      maximum: 1,
      default: 0.45,
    });
    expect(schema.properties.proportions.properties.age01).toMatchObject({
      type: 'number',
      minimum: 0,
      maximum: 1,
      default: 0.25,
    });
  });

  it('validates type guards, sanitizers, and deep-cloning of faceFeatures and skinDetails', () => {
    expect(isCanonicalBodyType('masculine')).toBe(true);
    expect(isCanonicalBodyType('feminine')).toBe(true);
    expect(isCanonicalBodyType('android')).toBe(false);

    expect(isCanonicalFaceArchetype('heroic')).toBe(true);
    expect(isCanonicalFaceArchetype('delicate')).toBe(true);
    expect(isCanonicalFaceArchetype('monster')).toBe(false);

    expect(isCanonicalEyeBrowVariant('hooded')).toBe(true);
    expect(isCanonicalEyeBrowVariant('unibrow')).toBe(false);

    expect(isCanonicalNoseVariant('broad')).toBe(true);
    expect(isCanonicalNoseVariant('beak')).toBe(false);

    expect(isCanonicalJawChinVariant('strong')).toBe(true);
    expect(isCanonicalJawChinVariant('sharp')).toBe(false);

    expect(isCanonicalLipVariant('subtle')).toBe(true);
    expect(isCanonicalLipVariant('huge')).toBe(false);

    expect(isCanonicalSkinUndertone('cool')).toBe(true);
    expect(isCanonicalSkinUndertone('olive')).toBe(false);

    expect(isCanonicalFacialMark('nose_bridge_band')).toBe(true);
    expect(isCanonicalFacialMark('tattoo')).toBe(false);

    expect(sanitizeFaceFeatures()).toEqual(DEFAULT_FACE_FEATURES);
    expect(
      sanitizeFaceFeatures({
        faceArchetype: 'angular',
        eyeBrowVariant: 'invalid',
        noseVariant: 'button',
      }),
    ).toEqual({
      ...DEFAULT_FACE_FEATURES,
      faceArchetype: 'angular',
      noseVariant: 'button',
    });

    expect(sanitizeSkinDetails()).toEqual(DEFAULT_SKIN_DETAILS);
    expect(
      sanitizeSkinDetails({
        undertone: 'cool',
        freckles: 4.5,
        lipTintHex: '#aa4455',
        lipTintStrength: -1,
        eyeAccentStrength: 0.6,
        blushStrength: Number.NaN,
        facialMark: 'brow_scar',
      }),
    ).toEqual({
      undertone: 'cool',
      freckles: 1,
      lipTintHex: '#aa4455',
      lipTintStrength: 0,
      eyeAccentStrength: 0.6,
      blushStrength: 0,
      facialMark: 'brow_scar',
    });
    expect(sanitizeSkinDetails({ lipTintHex: 'not-a-hex' }).lipTintHex).toBeUndefined();

    expect(sanitizeProportions({ build01: 2, age01: -0.5 })).toMatchObject({
      build01: 1,
      age01: 0,
    });

    const parsed: AvatarRecipe = parseAvatarRecipe(buildFullRecipe());
    expect(parsed.bodyType).toBe('feminine');
    expect(parsed.presetId).toBe('preset_explorer_01');
    expect(parsed.proportions.build01).toBe(0.5);
    expect(parsed.proportions.age01).toBe(0.3);
    expect(parsed.wearables.tops).toBe('explorer-tshirt');
    expect(parsed.wearables.bottoms).toBe('explorer-field-pants');
    expect(parsed.wearables.suit).toBeNull();
    expect(parsed.faceFeatures?.faceArchetype).toBe('sculpted');
    expect(parsed.skinDetails?.facialMark).toBe('cheek_scar');

    // Deep-clone isolation for faceFeatures & skinDetails
    const cloned = cloneAvatarRecipe(parsed);
    expect(cloned).toEqual(parsed);
    expect(cloned.faceFeatures).not.toBe(parsed.faceFeatures);
    expect(cloned.skinDetails).not.toBe(parsed.skinDetails);
    cloned.faceFeatures!.faceArchetype = 'heroic';
    cloned.skinDetails!.freckles = 0.9;
    cloned.skinDetails!.facialMark = 'none';
    expect(parsed.faceFeatures?.faceArchetype).toBe('sculpted');
    expect(parsed.skinDetails?.freckles).toBe(0.35);
    expect(parsed.skinDetails?.facialMark).toBe('cheek_scar');

    // Backward-compatible minimal recipe without new optional fields parses cleanly
    expect(parseAvatarRecipe(DEFAULT_AVATAR_RECIPE)).toEqual(DEFAULT_AVATAR_RECIPE);
  });

  it('strictly rejects invalid bodyType, presetId, faceFeatures, skinDetails, wearable slots, and hairstyle IDs', () => {
    expect(() => parseAvatarRecipe(buildFullRecipe({ bodyType: 'neutral' }))).toThrow(/bodyType/);
    expect(() => parseAvatarRecipe(buildFullRecipe({ presetId: '' }))).toThrow(/presetId/);
    expect(() => parseAvatarRecipe(buildFullRecipe({ presetId: 'x'.repeat(65) }))).toThrow(/presetId/);
    expect(() => parseAvatarRecipe(buildFullRecipe({ presetId: 42 }))).toThrow(/presetId/);

    expect(() => parseAvatarRecipe(buildFullRecipe({ faceFeatures: 'bad' }))).toThrow(/faceFeatures/);
    expect(() =>
      parseAvatarRecipe(
        buildFullRecipe({ faceFeatures: { faceArchetype: 'balanced', extraField: true } }),
      ),
    ).toThrow(/Unexpected avatar faceFeatures/);
    expect(() =>
      parseAvatarRecipe(buildFullRecipe({ faceFeatures: { faceArchetype: 'giant' } })),
    ).toThrow(/faceArchetype/);
    expect(() =>
      parseAvatarRecipe(buildFullRecipe({ faceFeatures: { eyeBrowVariant: 'bushy' } })),
    ).toThrow(/eyeBrowVariant/);
    expect(() =>
      parseAvatarRecipe(buildFullRecipe({ faceFeatures: { noseVariant: 'hooked' } })),
    ).toThrow(/noseVariant/);
    expect(() =>
      parseAvatarRecipe(buildFullRecipe({ faceFeatures: { jawChinVariant: 'cleft' } })),
    ).toThrow(/jawChinVariant/);
    expect(() =>
      parseAvatarRecipe(buildFullRecipe({ faceFeatures: { lipVariant: 'wide' } })),
    ).toThrow(/lipVariant/);

    expect(() => parseAvatarRecipe(buildFullRecipe({ skinDetails: null }))).toThrow(/skinDetails/);
    expect(() =>
      parseAvatarRecipe(buildFullRecipe({ skinDetails: { undertone: 'warm', bogus: 1 } })),
    ).toThrow(/Unexpected avatar skinDetails/);
    expect(() =>
      parseAvatarRecipe(buildFullRecipe({ skinDetails: { undertone: 'tan' } })),
    ).toThrow(/undertone/);
    expect(() =>
      parseAvatarRecipe(buildFullRecipe({ skinDetails: { facialMark: 'eyepatch' } })),
    ).toThrow(/facialMark/);
    expect(() =>
      parseAvatarRecipe(buildFullRecipe({ skinDetails: { lipTintHex: 'red' } })),
    ).toThrow(/color/);
    expect(() =>
      parseAvatarRecipe(buildFullRecipe({ skinDetails: { freckles: 1.2 } })),
    ).toThrow(/out of range/);
    expect(() =>
      parseAvatarRecipe(buildFullRecipe({ skinDetails: { lipTintStrength: -0.1 } })),
    ).toThrow(/out of range/);
    expect(() =>
      parseAvatarRecipe(buildFullRecipe({ skinDetails: { eyeAccentStrength: Number.NaN } })),
    ).toThrow(/eyeAccentStrength/);
    expect(() =>
      parseAvatarRecipe(buildFullRecipe({ skinDetails: { blushStrength: 'high' } })),
    ).toThrow(/blushStrength/);

    const baseWearables = buildFullRecipe().wearables as Record<string, unknown>;
    expect(() =>
      parseAvatarRecipe(buildFullRecipe({ wearables: { ...baseWearables, hair: 'hair_unknown' } })),
    ).toThrow(/hairstyle/);
    expect(() =>
      parseAvatarRecipe(buildFullRecipe({ wearables: { ...baseWearables, tops: '' } })),
    ).toThrow(/tops/);
    expect(() =>
      parseAvatarRecipe(buildFullRecipe({ wearables: { ...baseWearables, bottoms: 123 } })),
    ).toThrow(/bottoms/);
    expect(() =>
      parseAvatarRecipe(buildFullRecipe({ wearables: { ...baseWearables, suit: '' } })),
    ).toThrow(/suit/);
  });
});
