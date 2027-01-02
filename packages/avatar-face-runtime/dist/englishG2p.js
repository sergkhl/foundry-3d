/** ARPAbet phones. AX is the reduced vowel in unstressed syllables. */
export const PHONE_VISEMES = {
    P: 'PP', B: 'PP', M: 'PP', F: 'FF', V: 'FF', TH: 'TH', DH: 'TH',
    T: 'DD', D: 'DD', K: 'kk', G: 'kk', NG: 'kk', HH: 'kk',
    SH: 'CH', CH: 'CH', JH: 'CH', ZH: 'CH', S: 'SS', Z: 'SS',
    N: 'nn', L: 'nn', R: 'RR', ER: 'RR', Y: 'ih', W: 'ou',
    AA: 'aa', AE: 'aa', AH: 'aa', EH: 'E', AX: 'E', IH: 'ih', IY: 'ih',
    AO: 'oh', UH: 'ou', UW: 'ou',
    AW: ['aa', 'ou'], AY: ['aa', 'ih'], EY: ['E', 'ih'], OW: ['oh', 'ou'], OY: ['oh', 'ih'],
};
const shortVowels = { a: 'AE', e: 'EH', i: 'IH', o: 'AA', u: 'AH', y: 'IH' };
const longVowels = { a: 'EY', e: 'IY', i: 'AY', o: 'OW', u: 'UW', y: 'AY' };
const singles = {
    b: 'B', c: 'K', d: 'D', f: 'F', g: 'G', h: 'HH', j: 'JH', k: 'K', l: 'L',
    m: 'M', n: 'N', p: 'P', q: 'K', r: 'R', s: 'S', t: 'T', v: 'V', w: 'W', z: 'Z',
};
const pairs = {
    th: 'TH', sh: 'SH', ch: 'CH', ph: 'F', wh: 'W', ng: 'NG', ck: 'K', wr: 'R', kn: 'N',
    ea: 'IY', ee: 'IY', oo: 'UW', ou: 'AW', ow: 'AW', ai: 'EY', ay: 'EY', ei: 'EY',
    oi: 'OY', oy: 'OY', ie: 'IY', oa: 'OW', ao: 'AO', au: 'AO', aw: 'AO', ew: 'UW', ue: 'UW',
    er: 'ER', ir: 'ER', ur: 'ER',
};
// Frequent irregular spellings. Regular inflections share the stem pronunciation.
const lexicon = {
    a: ['AX'], i: ['AY'], are: ['AA', 'R'], be: ['B', 'IY'], to: ['T', 'UW'], of: ['AH', 'V'],
    do: ['D', 'UW'], go: ['G', 'OW'], so: ['S', 'OW'], have: ['HH', 'AE', 'V'], give: ['G', 'IH', 'V'],
    the: ['DH', 'AX'], they: ['DH', 'EY'], their: ['DH', 'EH', 'R'], you: ['Y', 'UW'],
    there: ['DH', 'EH', 'R'], here: ['HH', 'IY', 'R'], where: ['W', 'EH', 'R'],
    "don't": ['D', 'OW', 'N', 'T'], "won't": ['W', 'OW', 'N', 'T'], "can't": ['K', 'AE', 'N', 'T'],
    yes: ['Y', 'EH', 'S'], hello: ['HH', 'AX', 'L', 'OW'], no: ['N', 'OW'],
    what: ['W', 'AH', 'T'], who: ['HH', 'UW'], could: ['K', 'UH', 'D'], would: ['W', 'UH', 'D'],
    should: ['SH', 'UH', 'D'], work: ['W', 'ER', 'K'], word: ['W', 'ER', 'D'],
    one: ['W', 'AH', 'N'], two: ['T', 'UW'], four: ['F', 'AO', 'R'], eight: ['EY', 'T'],
    zero: ['Z', 'IY', 'R', 'OW'], seven: ['S', 'EH', 'V', 'AX', 'N'], eleven: ['IH', 'L', 'EH', 'V', 'AX', 'N'],
    twelve: ['T', 'W', 'EH', 'L', 'V'], said: ['S', 'EH', 'D'], was: ['W', 'AH', 'Z'],
    is: ['IH', 'Z'], does: ['D', 'AH', 'Z'], done: ['D', 'AH', 'N'], come: ['K', 'AH', 'M'],
    some: ['S', 'AH', 'M'], love: ['L', 'AH', 'V'], move: ['M', 'UW', 'V'], my: ['M', 'AY'],
    head: ['HH', 'EH', 'D'], great: ['G', 'R', 'EY', 'T'], through: ['TH', 'R', 'UW'],
    though: ['DH', 'OW'], thought: ['TH', 'AO', 'T'], enough: ['IH', 'N', 'AH', 'F'],
};
const contractions = { m: 'M', ve: 'V', ll: 'L', d: 'D', re: 'R' };
const units = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(' ');
const tens = 'zero ten twenty thirty forty fifty sixty seventy eighty ninety'.split(' ');
function numberWords(n) {
    if (n < 20)
        return units[n];
    const base = n < 100 ? 10 : n < 1000 ? 100 : 1000;
    const count = Math.floor(n / base);
    const prefix = base === 10 ? tens[count] : numberWords(count) + (base === 100 ? ' hundred' : ' thousand');
    return n % base === 0 ? prefix : prefix + ' ' + numberWords(n % base);
}
function plural(stem) {
    const last = stem.at(-1);
    if (['S', 'Z', 'SH', 'ZH', 'CH', 'JH'].includes(last))
        return [...stem, 'IH', 'Z'];
    return [...stem, ['P', 'T', 'K', 'F', 'TH'].includes(last) ? 'S' : 'Z'];
}
/** A doubled consonant keeps the preceding vowel short. A single one
 * between a vowel and -ing/-ed often replaced a silent e (grade, chase). */
function inflectedStem(base) {
    const restore = /(?:^|[^aeiouy])[aeiou][bcdgkmnpstvz]$/.test(base) && !/^(visit|limit|open|offer|listen)$/.test(base);
    return pronounce(restore ? base + 'e' : base);
}
function pronounce(word) {
    if (!word)
        return [];
    if (Object.hasOwn(lexicon, word))
        return lexicon[word].slice();
    if (word.includes("'")) {
        if (word.endsWith("n't")) {
            const stem = pronounce(word.slice(0, -3));
            if (['Z', 'D', 'V', 'T'].includes(stem.at(-1)))
                stem.push('AX');
            return [...stem, 'N', 'T'];
        }
        const split = word.lastIndexOf("'"), suffix = word.slice(split + 1);
        const stem = pronounce(word.slice(0, split));
        if (suffix === 's')
            return plural(stem);
        return [...stem, ...(Object.hasOwn(contractions, suffix) ? [contractions[suffix]] : pronounce(suffix))];
    }
    if (word.startsWith('rewr'))
        return ['R', 'IY', ...pronounce(word.slice(2))];
    if (word.endsWith('work') && word.length > 4)
        return [...pronounce(word.slice(0, -4)), ...lexicon.work];
    if (word.endsWith('s') && word.length > 2 && !/(ss|us|is|as)$/.test(word)) {
        return plural(pronounce(word.slice(0, /(?:s|z|x|ch|sh)es$/.test(word) ? -2 : -1)));
    }
    if (/[aeiouy].*ing$/.test(word))
        return [...inflectedStem(word.slice(0, -3)), 'IH', 'NG'];
    if (/[aeiouy].*ed$/.test(word)) {
        const stem = inflectedStem(word.slice(0, -2));
        const last = stem.at(-1);
        if (last === 'T' || last === 'D')
            return [...stem, 'IH', 'D'];
        return [...stem, ['P', 'K', 'F', 'S', 'CH', 'SH', 'TH'].includes(last) ? 'T' : 'D'];
    }
    const result = [];
    for (let i = 0; i < word.length;) {
        const tail = word.slice(i), c = word[i], pair = tail.slice(0, 2);
        if (tail.startsWith('tion')) {
            result.push(word[i - 1] === 's' ? 'CH' : 'SH', 'AX', 'N');
            i += 4;
        }
        else if (tail.startsWith('igh') || tail.startsWith('tch') || tail.startsWith('dge')) {
            result.push(c === 'i' ? 'AY' : c === 't' ? 'CH' : 'JH');
            i += 3;
        }
        else if (tail.startsWith('iew')) {
            result.push('Y', 'UW');
            i += 3;
        }
        else if (pair === 'qu') {
            result.push('K', 'W');
            i += 2;
        }
        else if (pairs[pair] && !(pair === 'ew' && tail.startsWith('ewr'))) {
            let phone = pairs[pair];
            if (pair === 'th' && /^(th(is|at|en|ere|em|ese|ose)|.*ther)/.test(word))
                phone = 'DH';
            if (pair === 'ow' && /^(know|grow|show|slow|snow|blow|own|low|row|throw|yellow|window)/.test(word))
                phone = 'OW';
            if (pair === 'ie' && tail.length === 2 && i < 3)
                phone = 'AY';
            if (pair === 'oo' && /oo(k|d|t)$/.test(tail) && !/^(food|boot|root)/.test(word))
                phone = 'UH';
            result.push(phone);
            i += 2;
        }
        else if (c === 'y' && i === 0) {
            result.push('Y');
            i++;
        }
        else if (/[aeiouy]/.test(c)) {
            const vowel = c;
            if (tail === 'e' && i >= 2 && /[aeiouy]/.test(word.slice(0, i)))
                break;
            const long = (/^.[^aeiouy]e$/.test(tail) && !/tice$/.test(word))
                || /^i(nd|ld)$|^[ao]tion$|^e$/.test(tail);
            if (tail === 'en' && i > 1 && word[i - 1] === word[i - 2])
                result.push('AX');
            else
                result.push(c === 'y' && tail.length === 1 ? 'IY' : (long ? longVowels : shortVowels)[vowel]);
            i++;
        }
        else {
            if (c === 'x')
                result.push('K', 'S');
            else if (/^c[eiy]/.test(tail))
                result.push('S');
            else if (/^g[eiy]/.test(tail))
                result.push('JH');
            else if (c === 'b' && i > 0 && word[i - 1] === 'm' && tail.length === 1)
                break;
            else if (singles[c])
                result.push(singles[c]);
            i += c === word[i + 1] ? 2 : 1;
        }
    }
    return result;
}
/** Deterministic English spelling rules, with common exceptions. Punctuation
 * separates tokens. A timed token can contain multiple words or a cardinal. */
export function englishG2P(text) {
    const clean = text.toLowerCase().replace(/[\u2018\u2019]/g, "'").replace(/\d+/g, digits => digits.length > 6 || /^0\d/.test(digits) ? [...digits].map(d => units[+d]).join(' ') : numberWords(+digits));
    return (clean.match(/[a-z]+(?:'[a-z]+)*/g) ?? []).flatMap(pronounce);
}
