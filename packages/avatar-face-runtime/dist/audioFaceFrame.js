import { ARKIT_COUNT, ARKIT_INDEX as I, clamp01 } from './arkitNames.js';
import { monotoneCubic } from './motionMath.js';
export function createEmptyAudioFaceFrame() {
    return {
        source: 'none',
        speaking: false,
        energy: 0,
        prosody: 0,
        weights: new Float32Array(ARKIT_COUNT),
    };
}
export function copyAudioFaceFrame(dst, src) {
    dst.source = src.source;
    dst.calibration = src.calibration;
    dst.bilabialContact = src.bilabialContact;
    dst.consonantWeight = src.consonantWeight;
    dst.neuralBlend = src.neuralBlend;
    dst.timed = src.timed;
    dst.speaking = src.speaking;
    dst.energy = src.energy;
    dst.prosody = src.prosody;
    dst.weights.set(src.weights);
    return dst;
}
/** A closed unvoiced stop still owns the lips. */
export function isArticulating(frame) {
    return !!frame && frame.source !== 'none'
        && (frame.speaking || frame.energy > 0.01 || frame.weights[I.mouthClose] >= 0.6);
}
export function interpolateWeights(out, prev, a, b, next, t) {
    for (let i = 0; i < ARKIT_COUNT; i++) {
        out[i] = clamp01(monotoneCubic(prev[i], a[i], b[i], next[i], t));
    }
}
