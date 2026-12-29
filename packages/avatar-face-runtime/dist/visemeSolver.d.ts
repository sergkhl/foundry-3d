import { type ArkitWeights } from './arkitNames.js';
import { type AudioFaceFrame } from './audioFaceFrame.js';
import { type SpeechCalibrationProfile } from './speechCalibration.js';
export { englishG2P, type EnglishPhoneme } from './englishG2p.js';
export type TimedWord = {
    text: string;
    startSec: number;
    endSec: number;
};
export type VisemeId = 'sil' | 'PP' | 'FF' | 'TH' | 'DD' | 'kk' | 'CH' | 'SS' | 'nn' | 'RR' | 'aa' | 'E' | 'ih' | 'oh' | 'ou';
export type VisemeCue = {
    viseme: VisemeId;
    startSec: number;
    endSec: number;
    stress?: number;
};
/** Calm conversational ARKit poses tuned for realistic_female_v1 (26.2 mm/unit jaw):
 * stressed aa ~11.5 mm, mid vowels E/oh ~6-8 mm, closed vowels ih/ou ~3.5-4.5 mm. */
export declare const VISEME_TARGETS: Readonly<Record<VisemeId, Readonly<Partial<ArkitWeights>>>>;
export declare function wordToVisemes(text: string): VisemeId[];
export declare function wordsToVisemeCues(words: readonly TimedWord[]): VisemeCue[];
export declare function createVisemeFrame(id: VisemeId, out?: AudioFaceFrame): AudioFaceFrame;
/** Sample sorted non-overlapping cues with wide (76-88 ms) overlapping C1
 * coarticulation kernels, anticipatory stop pre-closure, stress attenuation
 * on vowels, and natural rapid-speech undershoot on brief (< 75 ms) phonemes. */
export declare function sampleVisemeCues(cues: readonly VisemeCue[], timeSec: number, out?: AudioFaceFrame): AudioFaceFrame;
/** Incremental turn-local timing with bounded replay and a reusable sample. */
export declare class VisemeTimeline {
    private id;
    private words;
    private track;
    private readonly frame;
    get cues(): readonly VisemeCue[];
    beginTurn(turnId: string): void;
    pushWords(turnId: string, words: readonly TimedWord[]): void;
    sampleAt(timeSec: number, out?: AudioFaceFrame): AudioFaceFrame;
    clearTurn(): void;
}
/** Phonemes specify the articulators. Audio supplies responsive energy and upper-face expression.
 * Omit audio for text-only animation. A measured energy hint takes priority
 * over inferred effort, including when the only other input is word timing. */
export declare function fuseVisemeWithSpeech(viseme: Readonly<AudioFaceFrame>, speech?: Readonly<AudioFaceFrame> | null, out?: AudioFaceFrame, profile?: SpeechCalibrationProfile, measuredEnergy?: number): AudioFaceFrame;
