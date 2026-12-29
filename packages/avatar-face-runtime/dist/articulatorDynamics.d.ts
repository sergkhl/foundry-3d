import { type AvatarMorphName } from './arkitNames.js';
export declare const ARTICULATOR_OMEGA: Readonly<{
    jaw: 18;
    lipsFast: 26;
    lipsSlow: 18;
    tongue: 24;
    eyelidClose: 56;
    eyelidOpen: 24;
    eyes: 110;
    upperFace: 15;
    headNeck: 10;
}>;
/** Per-group maximum slew rate (units/s for morphs, rad/s for joints).
 * Prevents any single render tick or 30 Hz quantization step from snapping the mouth. */
export declare const ARTICULATOR_MAX_SLEW: Readonly<{
    jaw: 7.2;
    lipsFast: 11;
    lipsSlow: 8.6;
    tongue: 11.5;
    eyelidClose: number;
    eyelidOpen: number;
    eyes: number;
    upperFace: 8;
    headNeck: 4.5;
}>;
export type ArticulatorChannel = AvatarMorphName | 'pawCurl' | 'headYawRad' | 'headPitchRad' | 'headRollRad' | 'neckYawRad' | 'neckPitchRad' | 'leftEyePitchRad' | 'rightEyePitchRad' | 'leftEyeYawRad' | 'rightEyeYawRad';
/** Stateful scalar bank for a single face. Call once per driven channel per
 * tick. Zero dt samples and resets that channel's pose and velocity exactly. */
export declare class ArticulatorDynamics {
    private channels;
    step(key: ArticulatorChannel, target: number, dt: number, timed?: boolean): number;
    value(key: ArticulatorChannel): number;
    reset(): void;
}
