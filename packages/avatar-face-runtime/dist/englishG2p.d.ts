/** ARPAbet phones. AX is the reduced vowel in unstressed syllables. */
export declare const PHONE_VISEMES: {
    readonly P: 'PP';
    readonly B: 'PP';
    readonly M: 'PP';
    readonly F: 'FF';
    readonly V: 'FF';
    readonly TH: 'TH';
    readonly DH: 'TH';
    readonly T: 'DD';
    readonly D: 'DD';
    readonly K: 'kk';
    readonly G: 'kk';
    readonly NG: 'kk';
    readonly HH: 'kk';
    readonly SH: 'CH';
    readonly CH: 'CH';
    readonly JH: 'CH';
    readonly ZH: 'CH';
    readonly S: 'SS';
    readonly Z: 'SS';
    readonly N: 'nn';
    readonly L: 'nn';
    readonly R: 'RR';
    readonly ER: 'RR';
    readonly Y: 'ih';
    readonly W: 'ou';
    readonly AA: 'aa';
    readonly AE: 'aa';
    readonly AH: 'aa';
    readonly EH: 'E';
    readonly AX: 'E';
    readonly IH: 'ih';
    readonly IY: 'ih';
    readonly AO: 'oh';
    readonly UH: 'ou';
    readonly UW: 'ou';
    readonly AW: readonly ['aa', 'ou'];
    readonly AY: readonly ['aa', 'ih'];
    readonly EY: readonly ['E', 'ih'];
    readonly OW: readonly ['oh', 'ou'];
    readonly OY: readonly ['oh', 'ih'];
};
export type EnglishPhoneme = keyof typeof PHONE_VISEMES;
/** Deterministic English spelling rules, with common exceptions. Punctuation
 * separates tokens. A timed token can contain multiple words or a cardinal. */
export declare function englishG2P(text: string): EnglishPhoneme[];
