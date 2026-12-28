import { type Object3D } from 'three/webgpu';
import { type AvatarMorphWeights, type PartialMorphWeights } from './arkitNames.js';
import { type AudioFaceFrame } from './audioFaceDsp.js';
import { type UnifiedFaceFrame } from './unifiedFaceFrame.js';
export { ARKIT_COUNT, ARKIT_INDEX, ARKIT_NAMES, STYLIZED_EXTRA_MORPHS, clamp01, type ArkitName, type AvatarMorphName, type AvatarMorphWeights, type PartialMorphWeights, } from './arkitNames.js';
export { AudioFaceDsp, copyAudioFaceFrame, createEmptyAudioFaceFrame, type AudioFaceFrame, } from './audioFaceDsp.js';
export interface TutorFaceDriverOptions {
    /** Opt in only when passing unscaled lam-int8 packets to the fitted GNM portrait. */
    speechProfile?: 'realistic-female-v1/lam-int8';
    /** Enable the five optional ear/tail channels and the paw pose hint. */
    supportsCatExtras?: boolean;
    /** Dedicated portrait mode keeps study cues and omits world escalation. */
    suppressWorldBeats?: boolean;
    /** Stable per-tutor seed for blinks, ear flicks and small changes of fixation. */
    seed?: number;
}
export interface TutorFaceInput {
    /** Elapsed seconds. Use zero to sample a pose without easing. */
    dt: number;
    /** Optional absolute animation clock. Defaults to integrated dt. */
    timeSec?: number;
    activity?: string;
    stress?: number;
    catastrophe?: boolean;
    /** Pass null for silence. Omit for standalone animation or tracked lip motion. */
    speech?: Readonly<AudioFaceFrame> | null;
    /** Optional phoneme alignment. 1 seals /m/, /p/ or /b/. The stronger of this and neural contact wins. */
    bilabialContact?: number;
    muted?: boolean;
    trackedFrame?: Readonly<UnifiedFaceFrame> | null;
    /** Normalized target in [-1, 1]. Positive X is character-left, positive Y is up. */
    gazeX?: number;
    gazeY?: number;
    reducedMotion?: boolean;
    paused?: boolean;
}
export interface TutorFacePoseOutput {
    readonly weights: Readonly<AvatarMorphWeights>;
    /** Local YXZ bone offsets for a Y-up, +Z-forward rig. Negative pitch lifts the chin. */
    readonly headYawRad: number;
    readonly headPitchRad: number;
    readonly headRollRad: number;
    readonly neckYawRad: number;
    readonly neckPitchRad: number;
    /** UnifiedFaceFrame conventions. Positive eye pitch looks up, positive yaw looks left. */
    readonly leftEyeYawRad: number;
    readonly leftEyePitchRad: number;
    readonly rightEyeYawRad: number;
    readonly rightEyePitchRad: number;
    readonly eyeBlinkLeft: number;
    readonly eyeBlinkRight: number;
    readonly pawCurl: number;
    readonly activeReaction: TutorReactionId | null;
    readonly speechSource: AudioFaceFrame['source'];
    readonly neuralBlend: number;
    readonly stress: number;
    readonly catastrophe: boolean;
}
export interface TutorFaceInspection {
    readonly activeReaction: TutorReactionId | null;
    readonly speechSource: AudioFaceFrame['source'];
    readonly neuralBlend: number;
    readonly headYawRad: number;
    readonly headPitchRad: number;
    readonly headRollRad: number;
    readonly pawCurl: number;
    readonly activeWeights: Record<string, number>;
    readonly availableReactions: TutorReactionId[];
}
type Joint = Pick<Object3D, 'quaternion'>;
type EyeShadow = {
    uBlinkAmount: {
        value: number;
    };
};
type MorphMesh = {
    morphTargetDictionary?: Readonly<Record<string, number>>;
    morphTargetInfluences?: number[] | Float32Array;
};
export interface TutorFaceRigTargets {
    meshes?: readonly MorphMesh[];
    neck?: Joint | null;
    head?: Joint | null;
    leftEye?: Joint | null;
    rightEye?: Joint | null;
    leftEyeMaterial?: EyeShadow | null;
    rightEyeMaterial?: EyeShadow | null;
}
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
export declare const REALISTIC_FEMALE_LAM_GAINS: Readonly<{
    jawOpen: 3.42;
    lower: 0.38;
    upper: 0.89;
    mouthPucker: 5.35;
    mouthFunnel: 5.3;
    mouthClose: 1.2;
    mouthShrugUpper: 0.55;
}>;
/**
 * Stateful study reactions, procedural life and audio articulation for one tutor.
 * The pose and weights are reused. Copy them if retaining a frame for playback.
 */
export declare class TutorFaceDriver {
    readonly supportsCatExtras: boolean;
    readonly suppressWorldBeats: boolean;
    private readonly seed;
    private readonly portrait;
    private readonly bilabials;
    private readonly mixer;
    private readonly projection;
    private readonly expression;
    private readonly target;
    private readonly smoothed;
    private readonly weights;
    private readonly rotation;
    private readonly angles;
    private readonly rest;
    private time;
    private activity;
    private smileCycle;
    private reaction;
    private debug;
    private readonly pose;
    constructor(options?: TutorFaceDriverOptions);
    triggerReaction(id: TutorReactionId, intensity?: number): void;
    clearReaction(): void;
    setDebugOverride(weights: Readonly<PartialMorphWeights> | null): void;
    getDebugOverride(): Readonly<PartialMorphWeights> | null;
    onGesture(gesture: string): void;
    onCelebrate(tier: 'minor' | 'major'): void;
    onBluff(): void;
    private transitions;
    private ambientBlink;
    private saccade;
    private catMotion;
    private mood;
    private composeMorphs;
    update(input: TutorFaceInput): TutorFacePoseOutput;
    private pressLips;
    private publish;
    applyToMeshes(meshes: readonly MorphMesh[]): void;
    /** Optional explicit capture at bind time. Otherwise each joint is captured on first apply. */
    captureRestPose(targets: TutorFaceRigTargets): void;
    private rotate;
    applyToRig(targets: TutorFaceRigTargets): void;
    inspect(): TutorFaceInspection;
}
