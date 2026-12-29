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
declare const reactions: {
    cat_smile: {
        durationSec: number;
        attackSec: number;
        releaseSec: number;
        headRollRad: number;
        pawCurl: number;
        weights: {
            mouthSmileLeft: number;
            mouthSmileRight: number;
            mouthDimpleLeft: number;
            mouthDimpleRight: number;
            mouthUpperUpLeft: number;
            mouthUpperUpRight: number;
            jawOpen: number;
            cheekSquintLeft: number;
            cheekSquintRight: number;
            eyeSquintLeft: number;
            eyeSquintRight: number;
            earTwitchLeft: number;
            tailWagLeft: number;
        };
        human: {
            headRollRad: number;
            weights: {
                mouthSmileLeft: number;
                mouthSmileRight: number;
                mouthDimpleLeft: number;
                mouthDimpleRight: number;
                cheekSquintLeft: number;
                cheekSquintRight: number;
            };
        };
    };
    purr_happy: {
        durationSec: number;
        attackSec: number;
        releaseSec: number;
        headRollRad: number;
        headPitchRad: number;
        pawCurl: number;
        weights: {
            eyeBlinkLeft: number;
            eyeBlinkRight: number;
            eyeSquintLeft: number;
            eyeSquintRight: number;
            cheekSquintLeft: number;
            cheekSquintRight: number;
            mouthSmileLeft: number;
            mouthSmileRight: number;
            mouthDimpleLeft: number;
            mouthDimpleRight: number;
            jawOpen: number;
            earTwitchLeft: number;
            earTwitchRight: number;
            tailWagLeft: number;
        };
        human: {
            headRollRad: number;
            headPitchRad: number;
            weights: {
                mouthSmileLeft: number;
                mouthSmileRight: number;
                mouthDimpleLeft: number;
                mouthDimpleRight: number;
                cheekSquintLeft: number;
                cheekSquintRight: number;
                eyeSquintLeft: number;
                eyeSquintRight: number;
            };
        };
    };
    wink_blep: {
        durationSec: number;
        attackSec: number;
        releaseSec: number;
        headRollRad: number;
        pawCurl: number;
        weights: {
            eyeBlinkRight: number;
            eyeSquintRight: number;
            cheekSquintRight: number;
            eyeWideLeft: number;
            browOuterUpLeft: number;
            mouthSmileLeft: number;
            mouthSmileRight: number;
            mouthDimpleLeft: number;
            jawOpen: number;
            tongueOut: number;
            earTwitchRight: number;
            tailWagRight: number;
        };
        human: {
            headRollRad: number;
            weights: {
                eyeBlinkRight: number;
                cheekSquintRight: number;
                cheekSquintLeft: number;
                browOuterUpLeft: number;
                mouthSmileLeft: number;
                mouthSmileRight: number;
                mouthDimpleLeft: number;
            };
        };
    };
    curious_tilt: {
        durationSec: number;
        attackSec: number;
        releaseSec: number;
        headRollRad: number;
        headPitchRad: number;
        pawCurl: number;
        weights: {
            eyeWideLeft: number;
            eyeWideRight: number;
            browInnerUp: number;
            browOuterUpLeft: number;
            browOuterUpRight: number;
            mouthSmileLeft: number;
            mouthSmileRight: number;
            mouthDimpleLeft: number;
            mouthDimpleRight: number;
            earTwitchLeft: number;
            tailWagLeft: number;
        };
        human: {
            headRollRad: number;
            headPitchRad: number;
            weights: {
                eyeWideLeft: number;
                eyeWideRight: number;
                browInnerUp: number;
                browOuterUpLeft: number;
                browOuterUpRight: number;
                mouthSmileLeft: number;
                mouthSmileRight: number;
            };
        };
    };
    ear_perk: {
        durationSec: number;
        attackSec: number;
        releaseSec: number;
        headRollRad: number;
        weights: {
            eyeWideLeft: number;
            eyeWideRight: number;
            browOuterUpLeft: number;
            browOuterUpRight: number;
            earTwitchRight: number;
            tailWagRight: number;
        };
        human: {
            headRollRad: number;
            weights: {
                browOuterUpLeft: number;
                browOuterUpRight: number;
                eyeWideLeft: number;
                eyeWideRight: number;
            };
        };
    };
    thinking: {
        durationSec: number;
        attackSec: number;
        releaseSec: number;
        headRollRad: number;
        headPitchRad: number;
        gazeOffset: [number, number];
        weights: {
            browInnerUp: number;
            browDownRight: number;
            browOuterUpLeft: number;
            eyeSquintRight: number;
            mouthPucker: number;
            mouthLeft: number;
            mouthShrugLower: number;
            earTwitchLeft: number;
        };
        human: {
            headRollRad: number;
            headPitchRad: number;
            gazeOffset: [number, number];
            weights: {
                browInnerUp: number;
                browDownRight: number;
                browOuterUpLeft: number;
                eyeSquintRight: number;
                mouthPucker: number;
                mouthLeft: number;
            };
        };
    };
    pout_puff: {
        durationSec: number;
        attackSec: number;
        releaseSec: number;
        headRollRad: number;
        headPitchRad: number;
        weights: {
            cheekPuff: number;
            noseSneerLeft: number;
            noseSneerRight: number;
            browDownLeft: number;
            browDownRight: number;
            eyeSquintLeft: number;
            eyeSquintRight: number;
            mouthPucker: number;
            mouthShrugLower: number;
            mouthFrownLeft: number;
            mouthFrownRight: number;
            earFlatten: number;
            tailWagRight: number;
        };
        human: {
            headRollRad: number;
            headPitchRad: number;
            weights: {
                browDownLeft: number;
                browDownRight: number;
                browInnerUp: number;
                mouthPucker: number;
                mouthPressLeft: number;
                mouthPressRight: number;
                mouthShrugLower: number;
            };
        };
    };
    startled_flinch: {
        durationSec: number;
        attackSec: number;
        releaseSec: number;
        headRollRad: number;
        headPitchRad: number;
        gazeOffset: [number, number];
        weights: {
            eyeWideLeft: number;
            eyeWideRight: number;
            browInnerUp: number;
            browOuterUpLeft: number;
            browOuterUpRight: number;
            jawOpen: number;
            mouthFunnel: number;
            mouthFrownLeft: number;
            mouthFrownRight: number;
            earFlatten: number;
        };
        human: {
            headPitchRad: number;
            weights: {
                eyeWideLeft: number;
                eyeWideRight: number;
                browInnerUp: number;
                browOuterUpLeft: number;
                browOuterUpRight: number;
            };
        };
    };
    alarmed_sky: {
        durationSec: number;
        attackSec: number;
        releaseSec: number;
        headRollRad: number;
        headPitchRad: number;
        gazeOffset: [number, number];
        weights: {
            eyeWideLeft: number;
            eyeWideRight: number;
            browInnerUp: number;
            browDownLeft: number;
            browDownRight: number;
            jawOpen: number;
            mouthStretchLeft: number;
            mouthStretchRight: number;
            mouthFrownLeft: number;
            mouthFrownRight: number;
            earFlatten: number;
        };
        human: {
            headPitchRad: number;
            gazeOffset: [number, number];
            weights: {
                eyeWideLeft: number;
                eyeWideRight: number;
                browInnerUp: number;
                mouthFrownLeft: number;
                mouthFrownRight: number;
            };
        };
    };
    attentive_concern: {
        durationSec: number;
        attackSec: number;
        releaseSec: number;
        headPitchRad: number;
        weights: {
            browInnerUp: number;
            browDownLeft: number;
            browDownRight: number;
            mouthFrownLeft: number;
            mouthFrownRight: number;
        };
    };
    relieved_sigh: {
        durationSec: number;
        attackSec: number;
        releaseSec: number;
        headRollRad: number;
        headPitchRad: number;
        weights: {
            eyeBlinkLeft: number;
            eyeBlinkRight: number;
            browInnerUp: number;
            mouthSmileLeft: number;
            mouthSmileRight: number;
            mouthDimpleLeft: number;
            mouthDimpleRight: number;
            jawOpen: number;
            mouthFunnel: number;
            earTwitchLeft: number;
            earTwitchRight: number;
            tailWagLeft: number;
        };
        human: {
            headPitchRad: number;
            weights: {
                eyeSquintLeft: number;
                eyeSquintRight: number;
                browInnerUp: number;
                mouthSmileLeft: number;
                mouthSmileRight: number;
                cheekSquintLeft: number;
                cheekSquintRight: number;
            };
        };
    };
    encourage: {
        durationSec: number;
        attackSec: number;
        releaseSec: number;
        headRollRad: number;
        weights: {
            browInnerUp: number;
            eyeSquintLeft: number;
            eyeSquintRight: number;
            cheekSquintLeft: number;
            cheekSquintRight: number;
            mouthSmileLeft: number;
            mouthSmileRight: number;
            mouthDimpleLeft: number;
            mouthDimpleRight: number;
            earTwitchRight: number;
            tailWagLeft: number;
        };
        human: {
            headRollRad: number;
            weights: {
                browInnerUp: number;
                eyeSquintLeft: number;
                eyeSquintRight: number;
                cheekSquintLeft: number;
                cheekSquintRight: number;
                mouthSmileLeft: number;
                mouthSmileRight: number;
            };
        };
    };
    warm_smile: {
        durationSec: number;
        attackSec: number;
        releaseSec: number;
        headRollRad: number;
        pawCurl: number;
        weights: {
            mouthSmileLeft: number;
            mouthSmileRight: number;
            mouthDimpleLeft: number;
            mouthDimpleRight: number;
            mouthUpperUpLeft: number;
            mouthUpperUpRight: number;
            jawOpen: number;
            cheekSquintLeft: number;
            cheekSquintRight: number;
            eyeSquintLeft: number;
            eyeSquintRight: number;
            earTwitchLeft: number;
            tailWagLeft: number;
        };
        human: {
            headRollRad: number;
            weights: {
                mouthSmileLeft: number;
                mouthSmileRight: number;
                mouthDimpleLeft: number;
                mouthDimpleRight: number;
                cheekSquintLeft: number;
                cheekSquintRight: number;
            };
        };
    };
    celebrate: {
        durationSec: number;
        attackSec: number;
        releaseSec: number;
        headRollRad: number;
        headPitchRad: number;
        pawCurl: number;
        weights: {
            eyeBlinkLeft: number;
            eyeBlinkRight: number;
            eyeSquintLeft: number;
            eyeSquintRight: number;
            cheekSquintLeft: number;
            cheekSquintRight: number;
            mouthSmileLeft: number;
            mouthSmileRight: number;
            mouthDimpleLeft: number;
            mouthDimpleRight: number;
            jawOpen: number;
            earTwitchLeft: number;
            earTwitchRight: number;
            tailWagLeft: number;
        };
        human: {
            headRollRad: number;
            headPitchRad: number;
            weights: {
                mouthSmileLeft: number;
                mouthSmileRight: number;
                mouthDimpleLeft: number;
                mouthDimpleRight: number;
                cheekSquintLeft: number;
                cheekSquintRight: number;
                eyeSquintLeft: number;
                eyeSquintRight: number;
            };
        };
    };
    gentle_nudge: {
        durationSec: number;
        attackSec: number;
        releaseSec: number;
        headRollRad: number;
        weights: {
            browInnerUp: number;
            eyeSquintLeft: number;
            eyeSquintRight: number;
            cheekSquintLeft: number;
            cheekSquintRight: number;
            mouthSmileLeft: number;
            mouthSmileRight: number;
            mouthDimpleLeft: number;
            mouthDimpleRight: number;
            earTwitchRight: number;
            tailWagLeft: number;
        };
        human: {
            headRollRad: number;
            weights: {
                browInnerUp: number;
                eyeSquintLeft: number;
                eyeSquintRight: number;
                cheekSquintLeft: number;
                cheekSquintRight: number;
                mouthSmileLeft: number;
                mouthSmileRight: number;
            };
        };
    };
};
export type TutorReactionId = keyof typeof reactions;
export declare const TUTOR_REACTIONS: Readonly<Record<TutorReactionId, ReactionSpec>>;
export declare const TUTOR_REACTION_IDS: readonly ("alarmed_sky" | "attentive_concern" | "cat_smile" | "celebrate" | "curious_tilt" | "ear_perk" | "encourage" | "gentle_nudge" | "pout_puff" | "purr_happy" | "relieved_sigh" | "startled_flinch" | "thinking" | "warm_smile" | "wink_blep")[];
export {};
