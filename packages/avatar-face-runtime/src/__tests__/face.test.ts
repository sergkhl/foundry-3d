import { describe, expect, it } from 'vitest';
import {
  ARKIT52_INDEX, ARKIT52_NAMES, OPENXR63_COUNT, STYLIZED_EXTRA_NAMES,
} from '@foundry-3d/avatar-mocap-sdk';
import contract from '../../../../contracts/arkit52.json' with { type: 'json' };
import schema from '../../../../contracts/unified-face-frame.schema.json' with { type: 'json' };
import {
  ALL_AVATAR_MORPHS, ARKIT_COUNT, ARKIT_INDEX, ARKIT_NAMES, OPENXR_COUNT, SPEECH_MOUTH_CHANNELS,
  STYLIZED_EXTRA_MORPHS, clamp01, composeAvatarFaceFrame, createEmptyAudioFaceFrame,
  createZeroArkitWeights, hasArkitMorphSet, projectUnifiedFrameToArkit52,
  type ArkitName, type UnifiedFaceFrame,
} from '../index.js';

function neutral() {
  return {
    schemaVersion: '1.0.0', source: 'synthetic', timestampSec: 0, confidence: 1,
    openxr63: new Float32Array(OPENXR_COUNT),
    tongue: { out: 0, left: 0, right: 0, up: 0, down: 0 },
    gaze: { leftPitchRad: 0, leftYawRad: 0, rightPitchRad: 0, rightYawRad: 0 },
    head: { translationM: [0, 0, 0], rotationQuat: [0, 0, 0, 1] },
    extras: { earFlatten: 0.9 },
  } satisfies UnifiedFaceFrame;
}

describe('canonical morph names', () => {
  it('matches the complete wire order, speech ownership and extras', () => {
    expect(ARKIT_COUNT).toBe(52);
    expect(OPENXR_COUNT).toBe(OPENXR63_COUNT);
    expect(ARKIT_NAMES).toBe(ARKIT52_NAMES);
    expect(ARKIT_INDEX).toBe(ARKIT52_INDEX);
    expect(STYLIZED_EXTRA_MORPHS).toBe(STYLIZED_EXTRA_NAMES);
    expect(ARKIT_NAMES).toEqual(contract.channels);
    expect(SPEECH_MOUTH_CHANNELS).toEqual(contract.speechMouthChannels);
    expect(STYLIZED_EXTRA_MORPHS).toEqual(contract.stylizedExtraChannels);
    expect(new Set(ALL_AVATAR_MORPHS).size).toBe(57);
    ARKIT_NAMES.forEach((name, i) => expect(ARKIT_INDEX[name]).toBe(i));
    const a = createZeroArkitWeights();
    expect(Object.keys(a)).toEqual(ARKIT_NAMES);
    expect(Object.values(a).every(v => v === 0)).toBe(true);
    a.jawOpen = 1;
    expect(createZeroArkitWeights().jawOpen).toBe(0);
  });

  it('recognizes partial legacy dictionaries by unique jaw, lid and shape coverage', () => {
    expect(hasArkitMorphSet(ARKIT_INDEX)).toBe(true);
    expect(hasArkitMorphSet([...ARKIT_NAMES.slice(0, 9), 'jawOpen'])).toBe(true);
    expect(hasArkitMorphSet(ARKIT_NAMES.slice(0, 19))).toBe(false);
    expect(hasArkitMorphSet(['eyeBlinkRight', ...Array(20).fill('jawOpen')])).toBe(false);
    expect(hasArkitMorphSet(ARKIT_NAMES.slice(12))).toBe(false);
    expect(hasArkitMorphSet(null)).toBe(false);
    expect([NaN, Infinity, -1, 0.35, 2].map(clamp01)).toEqual([0, 0, 0, 0.35, 1]);
  });
});

// Independent named fixture, so a numeric index transposition cannot pass by round-tripping itself.
const region: Record<ArkitName, string> = {
  browDownLeft: 'BROW_LOWERER_L', browDownRight: 'BROW_LOWERER_R',
  browInnerUp: 'INNER_BROW_RAISER_L INNER_BROW_RAISER_R',
  browOuterUpLeft: 'OUTER_BROW_RAISER_L', browOuterUpRight: 'OUTER_BROW_RAISER_R',
  cheekPuff: 'CHEEK_PUFF_L CHEEK_PUFF_R', cheekSquintLeft: 'CHEEK_RAISER_L', cheekSquintRight: 'CHEEK_RAISER_R',
  eyeBlinkLeft: 'EYES_CLOSED_L', eyeBlinkRight: 'EYES_CLOSED_R',
  eyeLookDownLeft: 'EYES_LOOK_DOWN_L', eyeLookDownRight: 'EYES_LOOK_DOWN_R',
  eyeLookInLeft: 'EYES_LOOK_RIGHT_L', eyeLookInRight: 'EYES_LOOK_LEFT_R',
  eyeLookOutLeft: 'EYES_LOOK_LEFT_L', eyeLookOutRight: 'EYES_LOOK_RIGHT_R',
  eyeLookUpLeft: 'EYES_LOOK_UP_L', eyeLookUpRight: 'EYES_LOOK_UP_R',
  eyeSquintLeft: 'LID_TIGHTENER_L', eyeSquintRight: 'LID_TIGHTENER_R',
  eyeWideLeft: 'UPPER_LID_RAISER_L', eyeWideRight: 'UPPER_LID_RAISER_R',
  jawOpen: 'JAW_DROP', jawLeft: 'JAW_SIDEWAYS_LEFT', jawRight: 'JAW_SIDEWAYS_RIGHT', jawForward: 'JAW_THRUST',
  mouthClose: 'LIPS_TOWARD', mouthDimpleLeft: 'DIMPLER_L', mouthDimpleRight: 'DIMPLER_R',
  mouthFrownLeft: 'LIP_CORNER_DEPRESSOR_L', mouthFrownRight: 'LIP_CORNER_DEPRESSOR_R',
  mouthFunnel: 'LIP_FUNNELER_LB LIP_FUNNELER_LT LIP_FUNNELER_RB LIP_FUNNELER_RT',
  mouthLeft: 'MOUTH_LEFT', mouthRight: 'MOUTH_RIGHT',
  mouthLowerDownLeft: 'LOWER_LIP_DEPRESSOR_L', mouthLowerDownRight: 'LOWER_LIP_DEPRESSOR_R',
  mouthPressLeft: 'LIP_PRESSOR_L', mouthPressRight: 'LIP_PRESSOR_R',
  mouthPucker: 'LIP_PUCKER_L LIP_PUCKER_R', mouthRollLower: 'LIP_SUCK_LB LIP_SUCK_RB',
  mouthRollUpper: 'LIP_SUCK_LT LIP_SUCK_RT', mouthShrugLower: 'CHIN_RAISER_B', mouthShrugUpper: 'CHIN_RAISER_T',
  mouthSmileLeft: 'LIP_CORNER_PULLER_L', mouthSmileRight: 'LIP_CORNER_PULLER_R',
  mouthStretchLeft: 'LIP_STRETCHER_L', mouthStretchRight: 'LIP_STRETCHER_R',
  mouthUpperUpLeft: 'UPPER_LIP_RAISER_L', mouthUpperUpRight: 'UPPER_LIP_RAISER_R',
  noseSneerLeft: 'NOSE_WRINKLER_L', noseSneerRight: 'NOSE_WRINKLER_R', tongueOut: '',
};

describe('UnifiedFaceFrame projection', () => {
  it('round-trips distinct values on every ARKit channel exactly as float32', () => {
    const frame = neutral();
    const expected = Float32Array.from(ARKIT_NAMES, (_, i) => (i + 1) / 53);
    for (const key of ARKIT_NAMES) {
      const value = expected[ARKIT_INDEX[key]]!;
      if (key === 'tongueOut') frame.tongue.out = value;
      else for (const name of region[key].split(' ')) {
        const i = schema['x-openxr63-names'].indexOf(name);
        expect(i).toBeGreaterThanOrEqual(0);
        frame.openxr63[i] = value;
      }
    }
    frame.confidence = 0.1;
    const out = new Float32Array(52);
    expect(projectUnifiedFrameToArkit52(frame, out)).toBe(out);
    expect(out).toEqual(expected);
    expect(projectUnifiedFrameToArkit52({ ...frame, openxr63: [...frame.openxr63] })).toEqual(expected);
  });

  it('combines asymmetric regions, ignores unrelated actions and retains source data', () => {
    const f = neutral();
    for (const i of [2, 6, 23, 34, 41, 44, 47, 48]) f.openxr63[i] = 1;
    f.openxr63[24] = Infinity;
    f.tongue.out = 2;
    const snapshot = structuredClone(f);
    const w = projectUnifiedFrameToArkit52(f);
    expect(w[ARKIT_INDEX.mouthFunnel]).toBe(0.25);
    for (const key of ['cheekPuff', 'browInnerUp', 'mouthPucker', 'mouthRollLower', 'mouthRollUpper'] as const) {
      expect(w[ARKIT_INDEX[key]]).toBe(0.5);
    }
    expect(w[ARKIT_INDEX.tongueOut]).toBe(1);
    expect(w.filter(x => x !== 0)).toHaveLength(7);
    expect(() => projectUnifiedFrameToArkit52(f, f.openxr63.subarray(2))).toThrow(/overlaps/);
    expect(f).toEqual(snapshot);
    expect(() => projectUnifiedFrameToArkit52({ ...f, openxr63: [] })).toThrow(RangeError);
    expect(() => projectUnifiedFrameToArkit52(f, new Float32Array(51))).toThrow(RangeError);
  });

  it('projects changing frames below 0.005 ms each with a reused output', () => {
    const f = neutral();
    const out = new Float32Array(52);
    const run = (n: number) => {
      const t = performance.now();
      for (let i = 0; i < n; i++) {
        f.openxr63[24] = (i % 16) / 16;
        projectUnifiedFrameToArkit52(f, out);
      }
      return (performance.now() - t) / n;
    };
    run(5000);
    const ms = [run(25000), run(25000), run(25000)].sort((a, b) => a - b)[1]!;
    expect(out[ARKIT_INDEX.jawOpen]).toBe(7 / 16);
    expect(ms).toBeLessThan(0.005);
  });
});

describe('expression and speech', () => {
  it('seals each eye independently after additive gaze, expression and overrides', () => {
    const w = composeAvatarFaceFrame({
      frame: neutral(),
      expression: { eyeBlinkLeft: 1, eyeBlinkRight: 0.25, eyeLookDownLeft: 0.7, eyeLookDownRight: 0.8 },
      gazeX: 0.6, overrides: { eyeLookUpLeft: 1, eyeLookUpRight: 0.2 },
    });
    expect(w.eyeLookUpLeft).toBe(0);
    expect(w.eyeLookDownLeft).toBe(0);
    expect(w.eyeLookUpRight).toBeCloseTo(0.15);
    expect(w.eyeLookDownRight).toBeCloseTo(0.6);
    expect(w.eyeLookOutLeft).toBe(0.6);
    expect(w.eyeLookInRight).toBe(0.6);
    expect(w.earFlatten).toBe(0.9);
    expect(composeAvatarFaceFrame({ gazeY: -1, overrides: { eyeBlinkRight: 1 } }, w)).toBe(w);
    expect(w.eyeLookDownRight).toBe(0);
    expect(w.eyeLookDownLeft).toBe(1);
    expect(w.earFlatten).toBe(0);
  });

  it('fills independently tracked angular gaze only where the morph track has no signal', () => {
    const frame = neutral();
    frame.gaze = { leftPitchRad: 0.45, rightPitchRad: -0.225, leftYawRad: -0.55, rightYawRad: 0.275 };
    frame.openxr63[12] = 0.25;
    frame.openxr63[schema['x-openxr63-names'].indexOf(region.eyeLookOutLeft)] = 0.45;
    const scratch = new Float32Array(52);
    const w = composeAvatarFaceFrame({ frame, projectionScratch: scratch, expression: { eyeBlinkRight: 1 } });
    expect(scratch[ARKIT_INDEX.eyeBlinkLeft]).toBe(0.25);
    expect(w.eyeLookUpLeft).toBe(0.75);
    expect(w.eyeLookDownRight).toBe(0);
    expect(w.eyeLookInLeft).toBe(0);
    expect(w.eyeLookOutLeft).toBeCloseTo(0.45);
    expect(w.eyeLookInRight).toBe(0.5);
    expect(composeAvatarFaceFrame({ frame, gazeX: 0, gazeY: 0 }).eyeLookInRight).toBe(0);
    expect(composeAvatarFaceFrame({ frame, trackedArkit: new Float32Array(52) }).eyeLookUpLeft).toBe(0);
  });

  it('articulates through an asymmetric expression without overriding the eyes', () => {
    const speech = createEmptyAudioFaceFrame();
    speech.source = 'neural';
    speech.speaking = true;
    speech.prosody = 0.75;
    speech.weights[ARKIT_INDEX.jawOpen] = 0.5;
    speech.weights[ARKIT_INDEX.eyeBlinkRight] = 1;
    speech.weights[ARKIT_INDEX.mouthFunnel] = 0.8;
    const expression = { mouthSmileLeft: 0.9, mouthFrownRight: 0.55, cheekPuff: 1, mouthPucker: 1 };
    const w = composeAvatarFaceFrame({ speech, expression, gazeY: 0.3 });
    expect(w.jawOpen).toBe(0.5);
    expect(w.mouthFunnel).toBeCloseTo(0.8);
    expect(w.mouthSmileLeft).toBeCloseTo(0.9 * 0.825);
    expect(w.mouthSmileRight).toBe(0);
    expect(w.mouthFrownRight).toBeCloseTo(0.55 * 0.775);
    expect(w.cheekPuff).toBeCloseTo(0.3);
    expect(w.mouthPucker).toBe(0);
    expect(w.eyeLookUpRight).toBe(0.3);
    expect(w.browInnerUp).toBeGreaterThan(0);
    speech.source = 'none';
    expect(composeAvatarFaceFrame({ expression, speech }).mouthPucker).toBe(1);
  });
});
