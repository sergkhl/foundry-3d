import type { PartialMorphWeights } from './arkitNames.js';

interface ReactionPose {
  readonly weights: Readonly<PartialMorphWeights>;
  readonly headRollRad?: number;
  readonly headPitchRad?: number;
  readonly pawCurl?: number;
  readonly gazeOffset?: readonly [number, number];
}

interface ReactionSpec extends ReactionPose {
  readonly durationSec: number;
  readonly attackSec: number;
  readonly releaseSec: number;
  /** A complete replacement pose so exaggerated channels cannot leak into human faces. */
  readonly human?: ReactionPose;
}

const studyReactions = {
  cat_smile: {
    durationSec: 2.2, attackSec: 0.16, releaseSec: 0.55, headRollRad: 0.08, pawCurl: 0.35,
    weights: {
      mouthSmileLeft: 0.72, mouthSmileRight: 0.72, mouthDimpleLeft: 0.56, mouthDimpleRight: 0.56,
      mouthUpperUpLeft: 0.22, mouthUpperUpRight: 0.22, jawOpen: 0.12,
      cheekSquintLeft: 0.42, cheekSquintRight: 0.42, eyeSquintLeft: 0.35, eyeSquintRight: 0.35,
      earTwitchLeft: 0.48, tailWagLeft: 0.55,
    },
    human: {
      headRollRad: 0.04,
      weights: { mouthSmileLeft: 0.49, mouthSmileRight: 0.46, mouthDimpleLeft: 0.13,
        mouthDimpleRight: 0.11, cheekSquintLeft: 0.22, cheekSquintRight: 0.21 },
    },
  },
  purr_happy: {
    durationSec: 2.6, attackSec: 0.18, releaseSec: 0.65, headRollRad: 0.14, headPitchRad: -0.05, pawCurl: 0.65,
    weights: {
      eyeBlinkLeft: 1, eyeBlinkRight: 1, eyeSquintLeft: 0.25, eyeSquintRight: 0.25,
      cheekSquintLeft: 0.72, cheekSquintRight: 0.72, mouthSmileLeft: 0.9, mouthSmileRight: 0.9,
      mouthDimpleLeft: 0.58, mouthDimpleRight: 0.58, jawOpen: 0.2,
      earTwitchLeft: 0.35, earTwitchRight: 0.35, tailWagLeft: 0.85,
    },
    human: {
      headRollRad: 0.055, headPitchRad: -0.025,
      weights: { mouthSmileLeft: 0.68, mouthSmileRight: 0.65, mouthDimpleLeft: 0.18, mouthDimpleRight: 0.17,
        cheekSquintLeft: 0.44, cheekSquintRight: 0.42, eyeSquintLeft: 0.17, eyeSquintRight: 0.16 },
    },
  },
  wink_blep: {
    durationSec: 2, attackSec: 0.12, releaseSec: 0.45, headRollRad: -0.17, pawCurl: 0.72,
    weights: {
      eyeBlinkRight: 1, eyeSquintRight: 0.25, cheekSquintRight: 0.58, eyeWideLeft: 0.3, browOuterUpLeft: 0.55,
      mouthSmileLeft: 0.76, mouthSmileRight: 0.52, mouthDimpleLeft: 0.45, jawOpen: 0.48, tongueOut: 0.82,
      earTwitchRight: 0.85, tailWagRight: 0.75,
    },
    human: {
      headRollRad: -0.065,
      weights: { eyeBlinkRight: 1, cheekSquintRight: 0.32, cheekSquintLeft: 0.17, browOuterUpLeft: 0.23,
        mouthSmileLeft: 0.54, mouthSmileRight: 0.38, mouthDimpleLeft: 0.21 },
    },
  },
  curious_tilt: {
    durationSec: 2.4, attackSec: 0.2, releaseSec: 0.55, headRollRad: 0.2, headPitchRad: -0.04, pawCurl: 0.28,
    weights: { eyeWideLeft: 0.38, eyeWideRight: 0.38, browInnerUp: 0.32, browOuterUpLeft: 0.48,
      browOuterUpRight: 0.22, mouthSmileLeft: 0.34, mouthSmileRight: 0.34, mouthDimpleLeft: 0.3,
      mouthDimpleRight: 0.3, earTwitchLeft: 0.82, tailWagLeft: 0.35 },
    human: {
      headRollRad: 0.115, headPitchRad: -0.025,
      weights: { eyeWideLeft: 0.11, eyeWideRight: 0.1, browInnerUp: 0.17, browOuterUpLeft: 0.29,
        browOuterUpRight: 0.14, mouthSmileLeft: 0.23, mouthSmileRight: 0.2 },
    },
  },
  ear_perk: {
    durationSec: 1.5, attackSec: 0.1, releaseSec: 0.42, headRollRad: -0.09,
    weights: { eyeWideLeft: 0.28, eyeWideRight: 0.28, browOuterUpLeft: 0.36,
      browOuterUpRight: 0.36, earTwitchRight: 0.92, tailWagRight: 0.4 },
    human: { headRollRad: -0.042, weights: { browOuterUpLeft: 0.16, browOuterUpRight: 0.2,
      eyeWideLeft: 0.1, eyeWideRight: 0.1 } },
  },
  thinking: {
    durationSec: 3, attackSec: 0.24, releaseSec: 0.65, headRollRad: -0.12, headPitchRad: -0.08,
    gazeOffset: [0.42, 0.48],
    weights: { browInnerUp: 0.34, browDownRight: 0.3, browOuterUpLeft: 0.42, eyeSquintRight: 0.28,
      mouthPucker: 0.36, mouthLeft: 0.28, mouthShrugLower: 0.26, earTwitchLeft: 0.55 },
    human: {
      headRollRad: -0.055, headPitchRad: -0.03, gazeOffset: [0.25, 0.18],
      weights: { browInnerUp: 0.16, browDownRight: 0.22, browOuterUpLeft: 0.18,
        eyeSquintRight: 0.12, mouthPucker: 0.13, mouthLeft: 0.1 },
    },
  },
  pout_puff: {
    durationSec: 2.4, attackSec: 0.14, releaseSec: 0.6, headRollRad: -0.11, headPitchRad: 0.05,
    weights: { cheekPuff: 0.72, noseSneerLeft: 0.42, noseSneerRight: 0.42, browDownLeft: 0.58,
      browDownRight: 0.58, eyeSquintLeft: 0.32, eyeSquintRight: 0.32, mouthPucker: 0.56,
      mouthShrugLower: 0.52, mouthFrownLeft: 0.45, mouthFrownRight: 0.45, earFlatten: 0.58, tailWagRight: 0.65 },
    human: { headRollRad: -0.04, headPitchRad: 0.028, weights: {
      browDownLeft: 0.2, browDownRight: 0.26, browInnerUp: 0.12, mouthPucker: 0.21,
      mouthPressLeft: 0.12, mouthPressRight: 0.12, mouthShrugLower: 0.08,
    } },
  },
  startled_flinch: {
    durationSec: 1.8, attackSec: 0.08, releaseSec: 0.55, headRollRad: 0.07,
    headPitchRad: -0.09, gazeOffset: [0, 0.55],
    weights: { eyeWideLeft: 0.95, eyeWideRight: 0.95, browInnerUp: 0.85, browOuterUpLeft: 0.72,
      browOuterUpRight: 0.72, jawOpen: 0.52, mouthFunnel: 0.38, mouthFrownLeft: 0.32,
      mouthFrownRight: 0.32, earFlatten: 0.95 },
    human: { headPitchRad: -0.045, weights: { eyeWideLeft: 0.33, eyeWideRight: 0.33,
      browInnerUp: 0.42, browOuterUpLeft: 0.28, browOuterUpRight: 0.28 } },
  },
  alarmed_sky: {
    durationSec: 2.6, attackSec: 0.1, releaseSec: 0.65, headRollRad: -0.08, headPitchRad: -0.2,
    gazeOffset: [-0.15, 0.82],
    weights: { eyeWideLeft: 0.9, eyeWideRight: 0.9, browInnerUp: 0.95, browDownLeft: 0.28, browDownRight: 0.28,
      jawOpen: 0.46, mouthStretchLeft: 0.34, mouthStretchRight: 0.34,
      mouthFrownLeft: 0.55, mouthFrownRight: 0.55, earFlatten: 1 },
    human: { headPitchRad: -0.115, gazeOffset: [-0.1, 0.65], weights: {
      eyeWideLeft: 0.4, eyeWideRight: 0.4, browInnerUp: 0.5, mouthFrownLeft: 0.22, mouthFrownRight: 0.22,
    } },
  },
  attentive_concern: {
    durationSec: 2.2, attackSec: 0.21, releaseSec: 0.7, headPitchRad: 0.025,
    weights: { browInnerUp: 0.27, browDownLeft: 0.09, browDownRight: 0.11,
      mouthFrownLeft: 0.1, mouthFrownRight: 0.1 },
  },
  relieved_sigh: {
    durationSec: 2.2, attackSec: 0.2, releaseSec: 0.75, headRollRad: 0.06, headPitchRad: 0.04,
    weights: { eyeBlinkLeft: 0.62, eyeBlinkRight: 0.62, browInnerUp: 0.22, mouthSmileLeft: 0.55,
      mouthSmileRight: 0.55, mouthDimpleLeft: 0.35, mouthDimpleRight: 0.35, jawOpen: 0.16,
      mouthFunnel: 0.18, earTwitchLeft: 0.38, earTwitchRight: 0.28, tailWagLeft: 0.45 },
    human: { headPitchRad: 0.04, weights: { eyeSquintLeft: 0.12, eyeSquintRight: 0.12,
      browInnerUp: 0.12, mouthSmileLeft: 0.31, mouthSmileRight: 0.32, cheekSquintLeft: 0.17, cheekSquintRight: 0.17 } },
  },
  encourage: {
    durationSec: 2, attackSec: 0.18, releaseSec: 0.55, headRollRad: 0.11,
    weights: { browInnerUp: 0.36, eyeSquintLeft: 0.32, eyeSquintRight: 0.32, cheekSquintLeft: 0.35,
      cheekSquintRight: 0.35, mouthSmileLeft: 0.64, mouthSmileRight: 0.64, mouthDimpleLeft: 0.4,
      mouthDimpleRight: 0.4, earTwitchRight: 0.48, tailWagLeft: 0.42 },
    human: { headRollRad: 0.055, weights: { browInnerUp: 0.19, eyeSquintLeft: 0.09, eyeSquintRight: 0.09,
      cheekSquintLeft: 0.25, cheekSquintRight: 0.24, mouthSmileLeft: 0.43, mouthSmileRight: 0.44 } },
  },
} satisfies Record<string, ReactionSpec>;

const reactions = {
  ...studyReactions,
  warm_smile: studyReactions.cat_smile,
  celebrate: studyReactions.purr_happy,
  gentle_nudge: studyReactions.encourage,
};
export type TutorReactionId = keyof typeof reactions;
export const TUTOR_REACTIONS: Readonly<Record<TutorReactionId, ReactionSpec>> = Object.freeze(reactions);
export const TUTOR_REACTION_IDS = Object.freeze(Object.keys(reactions) as TutorReactionId[]);
