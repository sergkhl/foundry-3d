/** Stateless integer hash. Sampling one feature never advances another's sequence. */
export declare function noise(seed: number, index: number): number;
/** Three octaves of smooth signed value noise in [-1, 1]. */
export declare function fbm1d(time: number, seed?: number): number;
export interface IdleLifeOptions {
    seed?: number;
    archetype?: 'realistic' | 'stylized';
}
export interface IdleLifeInput {
    activity?: string;
    stress?: number;
    speaking?: boolean;
    reaction?: number;
    reducedMotion?: boolean;
    paused?: boolean;
}
declare const neutralWeights: {
    eyeBlinkLeft: number;
    eyeBlinkRight: number;
    jawOpen: number;
    noseSneerLeft: number;
    noseSneerRight: number;
    browInnerUp: number;
    browOuterUpLeft: number;
    browOuterUpRight: number;
    browDownLeft: number;
    browDownRight: number;
    mouthDimpleLeft: number;
    mouthDimpleRight: number;
    mouthSmileLeft: number;
    mouthSmileRight: number;
    mouthPressLeft: number;
    mouthPressRight: number;
    cheekSquintLeft: number;
    cheekSquintRight: number;
};
export interface IdleLifePose {
    readonly weights: Readonly<typeof neutralWeights>;
    /** Total drift before distributing it between the head and neck. */
    readonly headYawRad: number;
    readonly headPitchRad: number;
    readonly headRollRad: number;
    /** Normalized fixation (including slow ocular micro-drift) and VOR-corrected eye offsets. */
    readonly fixationX: number;
    readonly fixationY: number;
    readonly gazeX: number;
    readonly gazeY: number;
    readonly pupilScale: number;
}
/** Schedules events in seconds, independently of render cadence. Procedural
 * offsets are additive, so disabling this layer never alters a tracked pose. */
export declare class IdleLifeEngine {
    private readonly seed;
    private readonly scale;
    private readonly pose;
    private lastTime;
    private speaking;
    private nextDart;
    private dartTime;
    private dartDuration;
    private dartCount;
    private fromX;
    private fromY;
    private toX;
    private toY;
    private nextBlink;
    private blinkTime;
    private blinkCount;
    private lag;
    private hold;
    private release;
    private peak;
    private doubleDelay;
    constructor(options?: IdleLifeOptions);
    private reset;
    private blink;
    private dart;
    sampleAt(timeSec: number, input?: IdleLifeInput): IdleLifePose;
}
export {};
