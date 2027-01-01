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
  CANONICAL_MODULAR_BASE_ASSET_IDS,
  CANONICAL_NOSE_VARIANTS,
  CANONICAL_SKIN_UNDERTONES,
  CANONICAL_TRAIT_IDS,
  cloneAvatarRecipe,
  DEFAULT_AVATAR_RECIPE,
  DEFAULT_BODY_TYPE,
  DEFAULT_FACE_FEATURES,
  DEFAULT_LEGACY_BASE_ASSET_ID,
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
  isCanonicalTraitId,
  isModularTraitId,
  MODULAR_BODY_TRAIT_IDS,
  MODULAR_FACE_TRAIT_IDS,
  MODULAR_TRAIT_IDS,
  modularTraitWeightsFromRecipe,
  parseAvatarRecipe,
  PROPORTION_BOUNDS,
  resolveBaseAssetIdForRecipe,
  sanitizeFaceFeatures,
  sanitizeProportions,
  sanitizeSkinDetails,
  traitWeightsForBasis,
  type AvatarRecipe,
  type ModularAvatarTraitId,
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

  it('exposes the 19 modular trait IDs, resolves modular vs legacy base asset IDs, and maps build01/age01/curated face pickers cleanly', () => {
    expect(MODULAR_BODY_TRAIT_IDS).toEqual(['build', 'age']);
    expect(MODULAR_FACE_TRAIT_IDS).toEqual([
      'faceArchetype_angular',
      'faceArchetype_soft',
      'faceArchetype_sculpted',
      'faceArchetype_heroic',
      'faceArchetype_delicate',
      'eyeBrow_arched',
      'eyeBrow_hooded',
      'eyeBrow_defined',
      'nose_aquiline',
      'nose_button',
      'nose_broad',
      'jawChin_square',
      'jawChin_tapered',
      'jawChin_strong',
      'lip_full',
      'lip_defined',
      'lip_subtle',
    ]);
    expect(MODULAR_TRAIT_IDS).toHaveLength(19);
    expect(MODULAR_TRAIT_IDS).toEqual([...MODULAR_BODY_TRAIT_IDS, ...MODULAR_FACE_TRAIT_IDS]);

    for (const id of MODULAR_TRAIT_IDS) {
      expect(isModularTraitId(id)).toBe(true);
      expect(isCanonicalTraitId(id)).toBe(false);
    }
    for (const id of CANONICAL_TRAIT_IDS) {
      expect(isModularTraitId(id)).toBe(false);
    }
    expect(isModularTraitId('faceArchetype_balanced')).toBe(false);
    expect(isModularTraitId('nose_straight')).toBe(false);
    expect(isModularTraitId(null)).toBe(false);

    // Base asset ID resolution keeps DEFAULT_AVATAR_RECIPE.heroAssetId for saved recipe compat while defaulting to modular bases.
    expect(DEFAULT_LEGACY_BASE_ASSET_ID).toBe('protagonist-human');
    expect(DEFAULT_AVATAR_RECIPE.heroAssetId).toBe('protagonist-human');
    expect(CANONICAL_MODULAR_BASE_ASSET_IDS).toEqual({
      masculine: 'protagonist-masculine',
      feminine: 'protagonist-feminine',
    });
    expect(resolveBaseAssetIdForRecipe(DEFAULT_AVATAR_RECIPE)).toBe('protagonist-masculine');
    expect(resolveBaseAssetIdForRecipe({})).toBe('protagonist-masculine');
    expect(resolveBaseAssetIdForRecipe({ bodyType: 'feminine' })).toBe('protagonist-feminine');
    expect(resolveBaseAssetIdForRecipe({ bodyType: 'masculine' })).toBe('protagonist-masculine');
    expect(
      resolveBaseAssetIdForRecipe({ heroAssetId: 'protagonist-human', bodyType: 'feminine' }),
    ).toBe('protagonist-feminine');
    expect(
      resolveBaseAssetIdForRecipe({ heroAssetId: 'protagonist-human', bodyType: 'masculine' }),
    ).toBe('protagonist-masculine');
    expect(
      resolveBaseAssetIdForRecipe({ heroAssetId: 'custom-hero-rig', bodyType: 'feminine' }),
    ).toBe('custom-hero-rig');
    expect(
      resolveBaseAssetIdForRecipe({ heroAssetId: 'protagonist-feminine', bodyType: 'masculine' }),
    ).toBe('protagonist-feminine');
    expect(
      resolveBaseAssetIdForRecipe(DEFAULT_AVATAR_RECIPE, { preferModularBases: true }),
    ).toBe('protagonist-masculine');
    expect(
      resolveBaseAssetIdForRecipe(DEFAULT_AVATAR_RECIPE, { preferModularBases: false }),
    ).toBe('protagonist-human');
    expect(
      resolveBaseAssetIdForRecipe(
        { heroAssetId: 'protagonist-human', bodyType: 'feminine' },
        { preferModularBases: false },
      ),
    ).toBe('protagonist-human');

    // Neutral default recipe maps build=0, age=0.25, and all 17 curated face traits to 0.
    const defaultWeights = modularTraitWeightsFromRecipe(DEFAULT_AVATAR_RECIPE);
    expect(Object.keys(defaultWeights)).toEqual([...MODULAR_TRAIT_IDS]);
    expect(defaultWeights.build).toBe(0);
    expect(defaultWeights.age).toBeCloseTo(0.25, 8);
    for (const faceTrait of MODULAR_FACE_TRAIT_IDS) {
      expect(defaultWeights[faceTrait]).toBe(0);
    }

    // build01 piecewise-linear mapping centered at 0.45 and fallback to (muscle + weight) * 0.5
    expect(modularTraitWeightsFromRecipe({ proportions: { build01: 0 } }).build).toBeCloseTo(-1, 8);
    expect(modularTraitWeightsFromRecipe({ proportions: { build01: 0.225 } }).build).toBeCloseTo(-0.5, 8);
    expect(modularTraitWeightsFromRecipe({ proportions: { build01: 0.45 } }).build).toBe(0);
    expect(modularTraitWeightsFromRecipe({ proportions: { build01: 0.725 } }).build).toBeCloseTo(0.5, 8);
    expect(modularTraitWeightsFromRecipe({ proportions: { build01: 1 } }).build).toBeCloseTo(1, 8);
    expect(modularTraitWeightsFromRecipe({ proportions: { build01: -3 } }).build).toBeCloseTo(-1, 8);
    expect(modularTraitWeightsFromRecipe({ proportions: { build01: 4 } }).build).toBeCloseTo(1, 8);
    expect(modularTraitWeightsFromRecipe({ proportions: { muscle: 0, weight: 0 } }).build).toBeCloseTo(-1, 8);
    expect(modularTraitWeightsFromRecipe({ proportions: { muscle: 1, weight: 1 } }).build).toBeCloseTo(1, 8);
    expect(modularTraitWeightsFromRecipe({ proportions: { muscle: 0.65, weight: 0.8 } }).build).toBeCloseTo(0.5, 8);
    expect(modularTraitWeightsFromRecipe({ proportions: { build01: 0.45, muscle: 1, weight: 1 } }).build).toBe(0);

    // age01 mapping into [0, 1] and fallback to clamped (age - 0.15) / 0.70
    expect(modularTraitWeightsFromRecipe({ proportions: { age01: 0 } }).age).toBe(0);
    expect(modularTraitWeightsFromRecipe({ proportions: { age01: 0.6 } }).age).toBeCloseTo(0.6, 8);
    expect(modularTraitWeightsFromRecipe({ proportions: { age01: 1 } }).age).toBe(1);
    expect(modularTraitWeightsFromRecipe({ proportions: { age01: -2 } }).age).toBe(0);
    expect(modularTraitWeightsFromRecipe({ proportions: { age01: 5 } }).age).toBe(1);
    expect(modularTraitWeightsFromRecipe({ proportions: { age: 0.15 } }).age).toBe(0);
    expect(modularTraitWeightsFromRecipe({ proportions: { age: 0.5 } }).age).toBeCloseTo(0.5, 8);
    expect(modularTraitWeightsFromRecipe({ proportions: { age: 0.85 } }).age).toBeCloseTo(1, 8);
    expect(modularTraitWeightsFromRecipe({ proportions: { age: 0.05 } }).age).toBe(0);
    expect(modularTraitWeightsFromRecipe({ proportions: { age: 1.5 } }).age).toBe(1);
    expect(modularTraitWeightsFromRecipe({ proportions: { age01: 0.8, age: 0.15 } }).age).toBeCloseTo(0.8, 8);

    // Exhaustively test every curated face feature picker variant (one-hot 1 for non-default, all 0 for defaults).
    const pickerCases: Array<{
      patch: Partial<NonNullable<AvatarRecipe['faceFeatures']>>;
      activeKey: ModularAvatarTraitId | null;
    }> = [
      { patch: { faceArchetype: 'balanced' }, activeKey: null },
      { patch: { faceArchetype: 'angular' }, activeKey: 'faceArchetype_angular' },
      { patch: { faceArchetype: 'soft' }, activeKey: 'faceArchetype_soft' },
      { patch: { faceArchetype: 'sculpted' }, activeKey: 'faceArchetype_sculpted' },
      { patch: { faceArchetype: 'heroic' }, activeKey: 'faceArchetype_heroic' },
      { patch: { faceArchetype: 'delicate' }, activeKey: 'faceArchetype_delicate' },
      { patch: { eyeBrowVariant: 'neutral' }, activeKey: null },
      { patch: { eyeBrowVariant: 'arched' }, activeKey: 'eyeBrow_arched' },
      { patch: { eyeBrowVariant: 'hooded' }, activeKey: 'eyeBrow_hooded' },
      { patch: { eyeBrowVariant: 'defined' }, activeKey: 'eyeBrow_defined' },
      { patch: { noseVariant: 'straight' }, activeKey: null },
      { patch: { noseVariant: 'aquiline' }, activeKey: 'nose_aquiline' },
      { patch: { noseVariant: 'button' }, activeKey: 'nose_button' },
      { patch: { noseVariant: 'broad' }, activeKey: 'nose_broad' },
      { patch: { jawChinVariant: 'balanced' }, activeKey: null },
      { patch: { jawChinVariant: 'square' }, activeKey: 'jawChin_square' },
      { patch: { jawChinVariant: 'tapered' }, activeKey: 'jawChin_tapered' },
      { patch: { jawChinVariant: 'strong' }, activeKey: 'jawChin_strong' },
      { patch: { lipVariant: 'balanced' }, activeKey: null },
      { patch: { lipVariant: 'full' }, activeKey: 'lip_full' },
      { patch: { lipVariant: 'defined' }, activeKey: 'lip_defined' },
      { patch: { lipVariant: 'subtle' }, activeKey: 'lip_subtle' },
    ];
    for (const { patch, activeKey } of pickerCases) {
      const w = modularTraitWeightsFromRecipe({ faceFeatures: patch });
      for (const faceTrait of MODULAR_FACE_TRAIT_IDS) {
        expect(w[faceTrait]).toBe(faceTrait === activeKey ? 1 : 0);
      }
    }

    // Combined recipe with all 5 curated pickers active + traitWeightsForBasis automatic dispatch.
    const fullRecipe = parseAvatarRecipe(buildFullRecipe());
    const modularResolved = traitWeightsForBasis(fullRecipe, MODULAR_TRAIT_IDS);
    expect(modularResolved).toMatchObject({
      faceArchetype_sculpted: 1,
      eyeBrow_arched: 1,
      nose_aquiline: 1,
      jawChin_tapered: 1,
      lip_defined: 1,
      age: 0.3,
    });
    expect((modularResolved as Record<ModularAvatarTraitId, number>).build).toBeCloseTo(
      (0.5 - 0.45) / 0.55,
      8,
    );

    const legacyResolved = traitWeightsForBasis(
      { proportions: { muscle: 1, jawWidth: 0.6 }, faceFeatures: fullRecipe.faceFeatures },
      CANONICAL_TRAIT_IDS,
    );
    expect(legacyResolved).toMatchObject({ muscle: 1, jawWidth: 0.6 });
    expect('faceArchetype_sculpted' in legacyResolved).toBe(false);
  });
});
