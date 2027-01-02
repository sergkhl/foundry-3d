import type { AudioFaceFrame } from './audioFaceFrame.ts';
/** Soft continuous bilabial closure envelope for raw LAM streams.
 * Emits a smooth [0, 1] ramp (32 ms attack, 46 ms release) instead of binary 0/1 snaps. */
export declare class NeuralBilabialDetector {
    private lastClose;
    private lastEnergy;
    private lastPucker;
    private peak;
    private trough;
    private ageSec;
    private level;
    sample(speech: Readonly<AudioFaceFrame> | null, dt: number): number;
    private detectCrest;
}
