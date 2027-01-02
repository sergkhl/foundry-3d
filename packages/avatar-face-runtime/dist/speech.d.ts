/**
 * Three.js-free speech, DSP, neural Audio-to-Face, and viseme subpath entry.
 * Keeps host UI/audio bundles free of WebGPU/TSL shader modules when 3D stages are lazy-loaded.
 */
export * from './arkitNames.ts';
export * from './audioFaceFrame.ts';
export * from './audioFaceDsp.ts';
export * from './neuralFaceClient.ts';
export * from './neuralBilabialDetector.ts';
export * from './speechCalibration.ts';
export * from './visemeSolver.ts';
export * from './pcmFaceFallback.ts';
export * from './motionMath.ts';
export * from './tutorReactions.ts';
