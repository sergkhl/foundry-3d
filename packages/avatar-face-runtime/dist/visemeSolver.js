import { ARKIT_COUNT, ARKIT_INDEX as I, ARKIT_NAMES, SPEECH_MOUTH_CHANNELS, clamp01, } from './arkitNames.js';
import { copyAudioFaceFrame, createEmptyAudioFaceFrame } from './audioFaceFrame.js';
import { englishG2P, PHONE_VISEMES } from './englishG2p.js';
import { lerp, smooth } from './motionMath.js';
import { calibrateSpeechFrame, compressSpeechAperture, constrainMouth, isRawLam, } from './speechCalibration.js';
export { englishG2P } from './englishG2p.js';
function symmetric(shape) {
    for (const key of Object.keys(shape)) {
        if (key.endsWith('Left'))
            shape[key.replace(/Left$/, 'Right')] = shape[key];
    }
    return Object.freeze(shape);
}
/** Calm conversational ARKit poses tuned for realistic_female_v1 (26.2 mm/unit jaw):
 * stressed aa ~11.5 mm, mid vowels E/oh ~6-8 mm, closed vowels ih/ou ~3.5-4.5 mm. */
export const VISEME_TARGETS = Object.freeze({
    sil: symmetric({}),
    PP: symmetric({ jawOpen: 0, mouthClose: 0.88, mouthPressLeft: 0.36 }),
    FF: symmetric({ jawOpen: 0.025, mouthRollLower: 0.88, mouthUpperUpLeft: 0.16 }),
    TH: symmetric({ jawOpen: 0.03, tongueOut: 0.82, mouthUpperUpLeft: 0.11, mouthLowerDownLeft: 0.04 }),
    DD: symmetric({ jawOpen: 0.09, mouthStretchLeft: 0.10, mouthLowerDownLeft: 0.06, mouthUpperUpLeft: 0.07 }),
    kk: symmetric({ jawOpen: 0.21, mouthLowerDownLeft: 0.09, mouthUpperUpLeft: 0.07 }),
    CH: symmetric({ jawOpen: 0.08, mouthFunnel: 0.28, mouthPucker: 0.16, mouthUpperUpLeft: 0.10 }),
    SS: symmetric({ jawOpen: 0.025, mouthStretchLeft: 0.22, mouthSmileLeft: 0.07, mouthUpperUpLeft: 0.16, mouthLowerDownLeft: 0.20 }),
    nn: symmetric({ jawOpen: 0.10, mouthStretchLeft: 0.08, mouthUpperUpLeft: 0.06, mouthLowerDownLeft: 0.05 }),
    RR: symmetric({ jawOpen: 0.11, mouthFunnel: 0.16, mouthPucker: 0.20, jawForward: 0.05 }),
    aa: symmetric({ jawOpen: 0.41, mouthUpperUpLeft: 0.16, mouthLowerDownLeft: 0.13, mouthSmileLeft: 0.04 }),
    E: symmetric({ jawOpen: 0.24, mouthStretchLeft: 0.17, mouthSmileLeft: 0.10, mouthUpperUpLeft: 0.14, mouthLowerDownLeft: 0.10 }),
    ih: symmetric({ jawOpen: 0.05, mouthSmileLeft: 0.38, mouthStretchLeft: 0.26, mouthUpperUpLeft: 0.14, mouthLowerDownLeft: 0.20 }),
    oh: symmetric({ jawOpen: 0.20, mouthFunnel: 0.36, mouthPucker: 0.24, mouthUpperUpLeft: 0.04 }),
    ou: symmetric({ jawOpen: 0.055, mouthPucker: 0.56, mouthFunnel: 0.22, mouthRollUpper: 0.08 }),
});
const targets = {};
for (const id of Object.keys(VISEME_TARGETS)) {
    targets[id] = Float32Array.from(ARKIT_NAMES, name => VISEME_TARGETS[id][name] ?? 0);
}
export function wordToVisemes(text) {
    return englishG2P(text).flatMap(phone => PHONE_VISEMES[phone]);
}
function appendWord(word, end, out) {
    const start = out.length;
    let total = 0, nuclei = 0;
    for (const phone of englishG2P(word.text)) {
        const shape = PHONE_VISEMES[phone];
        const vowel = /^[AEIOU]/.test(phone);
        const stress = !vowel ? 0.26 : phone === 'AX' ? 0.45 : nuclei++ === 0 ? 1 : 0.72;
        const weight = vowel ? 1.05 + 0.80 * stress : /^(P|B|M|F|V|S|Z|SH|TH|DH)$/.test(phone) ? 0.86 : 0.64;
        // Accumulate relative durations first, then scale to the exact word boundaries.
        const id = typeof shape === 'string' ? shape : shape[0];
        out.push({ viseme: id, startSec: total, endSec: total + weight, stress });
        total += weight;
        if (typeof shape !== 'string') {
            out.push({ viseme: shape[1], startSec: total, endSec: total + 1.1, stress: stress * 0.7 });
            total += 1.1;
        }
    }
    if (!total)
        return;
    const scale = (end - word.startSec) / total;
    for (let i = start; i < out.length; i++) {
        const cue = out[i];
        cue.startSec = word.startSec + cue.startSec * scale;
        cue.endSec = i === out.length - 1 ? end : word.startSec + cue.endSec * scale;
    }
}
function validWord(word) {
    return Number.isFinite(word.startSec) && Number.isFinite(word.endSec)
        && word.startSec >= 0 && word.endSec > word.startSec && !!word.text.trim();
}
/** Later corrections replace the same start time. Clip recognizer overlap
 * at the next word. Keep real pauses instead of stretching the last vowel. */
function orderedWords(words) {
    const byStart = new Map();
    for (const word of words)
        if (validWord(word))
            byStart.set(word.startSec, word);
    return [...byStart.values()].sort((a, b) => a.startSec - b.startSec);
}
function buildTrack(ordered) {
    const out = [];
    for (let i = 0; i < ordered.length; i++) {
        const word = ordered[i];
        appendWord(word, Math.min(word.endSec, ordered[i + 1]?.startSec ?? Infinity), out);
    }
    return out;
}
export function wordsToVisemeCues(words) {
    return buildTrack(orderedWords(words));
}
const quietConsonants = new Set(['PP', 'FF', 'TH', 'SS', 'CH']);
const stopVisemes = new Set(['PP', 'FF', 'TH']);
const rounding = new Set(['oh', 'ou', 'CH', 'RR']);
const neutral = new Set(['DD', 'kk', 'nn']);
const vowelVisemes = new Set(['aa', 'E', 'ih', 'oh', 'ou']);
const GAP_THRESHOLD = 0.040;
const BASE_HALF_WIDTH = 0.036; // 72 ms smooth coarticulation window
const STOP_HALF_WIDTH = 0.032; // 64 ms smooth stop window
const ROUND_LEAD = 0.064; // 64 ms early lip rounding across neutral consonants
const STOP_LEAD = 0.018; // 18 ms anticipatory pre-closure lead for PP/FF/TH
const STOP_DOMINANCE = 1.8;
function vowelStressScale(id, stress) {
    return vowelVisemes.has(id) ? 0.74 + 0.26 * clamp01(stress) : 1;
}
export function createVisemeFrame(id, out = createEmptyAudioFaceFrame()) {
    out.weights.set(targets[id]);
    const active = id !== 'sil';
    out.energy = active ? 1 : 0;
    out.speaking = active;
    out.source = active ? 'viseme' : 'none';
    out.calibration = 'full-scale';
    out.neuralBlend = undefined;
    out.timed = undefined;
    out.bilabialContact = id === 'PP' ? 1 : 0;
    out.consonantWeight = active && quietConsonants.has(id) ? 1 : 0;
    out.prosody = active ? 0.5 : 0;
    return out;
}
function cueBounds(cues, k, out) {
    const cue = cues[k];
    const isStop = stopVisemes.has(cue.viseme);
    let s, r, roundPre = false;
    if (k > 0) {
        const prev = cues[k - 1];
        const gap = cue.startSec - prev.endSec;
        if (gap > GAP_THRESHOLD) {
            const lead = isStop ? Math.min(0.016, gap * 0.35) : 0;
            s = cue.startSec - lead;
            const gapSpan = s - prev.endSec;
            r = Math.min(isStop ? STOP_HALF_WIDTH : BASE_HALF_WIDTH, gapSpan * 0.5);
        }
        else {
            const mid = (prev.endSec + cue.startSec) * 0.5;
            const prevStop = stopVisemes.has(prev.viseme);
            const lead = isStop && !prevStop ? Math.min(STOP_LEAD, (prev.endSec - prev.startSec) * 0.35) : 0;
            s = mid - lead;
            r = isStop || prevStop ? STOP_HALF_WIDTH : BASE_HALF_WIDTH;
            roundPre = rounding.has(cue.viseme) && neutral.has(prev.viseme);
        }
    }
    else {
        const lead = isStop ? Math.min(0.016, cue.startSec) : 0;
        s = cue.startSec - lead;
        r = isStop ? STOP_HALF_WIDTH : BASE_HALF_WIDTH;
    }
    let e, f;
    if (k + 1 < cues.length) {
        const next = cues[k + 1];
        const gap = next.startSec - cue.endSec;
        if (gap > GAP_THRESHOLD) {
            e = cue.endSec;
            const nextLead = stopVisemes.has(next.viseme) ? Math.min(0.016, gap * 0.35) : 0;
            const gapSpan = (next.startSec - nextLead) - cue.endSec;
            f = Math.min(isStop ? STOP_HALF_WIDTH : BASE_HALF_WIDTH, gapSpan * 0.5);
        }
        else {
            const mid = (cue.endSec + next.startSec) * 0.5;
            const nextStop = stopVisemes.has(next.viseme);
            const lead = nextStop && !isStop ? Math.min(STOP_LEAD, (cue.endSec - cue.startSec) * 0.35) : 0;
            e = mid - lead;
            f = isStop || nextStop ? STOP_HALF_WIDTH : BASE_HALF_WIDTH;
        }
    }
    else {
        e = cue.endSec;
        f = isStop ? STOP_HALF_WIDTH : BASE_HALF_WIDTH;
    }
    out.s = s;
    out.e = e;
    out.r = r;
    out.f = f;
    out.roundPre = roundPre;
    return out;
}
const boundsA = { s: 0, e: 0, r: 0, f: 0, roundPre: false };
const boundsB = { s: 0, e: 0, r: 0, f: 0, roundPre: false };
/** Sample sorted non-overlapping cues with wide (76-88 ms) overlapping C1
 * coarticulation kernels, anticipatory stop pre-closure, stress attenuation
 * on vowels, and natural rapid-speech undershoot on brief (< 75 ms) phonemes. */
export function sampleVisemeCues(cues, timeSec, out = createEmptyAudioFaceFrame()) {
    if (!cues.length || !Number.isFinite(timeSec) || timeSec < 0)
        return createVisemeFrame('sil', out);
    // Binary search first cue with endSec >= timeSec.
    let lo = 0, hi = cues.length;
    while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (cues[mid].endSec < timeSec)
            lo = mid + 1;
        else
            hi = mid;
    }
    let first = Math.min(lo, cues.length - 1);
    while (first > 0 && cues[first - 1].endSec + BASE_HALF_WIDTH + 0.01 >= timeSec)
        first--;
    let last = Math.min(lo, cues.length - 1);
    while (last + 1 < cues.length && cues[last + 1].startSec - ROUND_LEAD - STOP_LEAD - 0.01 <= timeSec)
        last++;
    const w = out.weights;
    w.fill(0);
    let totalDom = 0;
    let totalRoundDom = 0;
    let silDom = 0;
    let ppDom = 0;
    let consDom = 0;
    let prosodyDom = 0;
    let puckerSum = 0;
    let funnelSum = 0;
    // Pre-track silence interval (-inf, s_0] if within reach.
    if (first === 0) {
        const b0 = cueBounds(cues, 0, boundsA);
        const kPre = 1 - smooth((timeSec - (b0.s - b0.r)) / (2 * b0.r));
        if (kPre > 0) {
            silDom += kPre;
            totalDom += kPre;
            totalRoundDom += kPre;
        }
    }
    for (let k = first; k <= last; k++) {
        const cue = cues[k];
        const b = cueBounds(cues, k, boundsA);
        const rise = smooth((timeSec - (b.s - b.r)) / (2 * b.r));
        const fall = 1 - smooth((timeSec - (b.e - b.f)) / (2 * b.f));
        const dom = stopVisemes.has(cue.viseme) ? STOP_DOMINANCE : 1;
        const kBase = rise * fall * dom;
        const kRound = b.roundPre
            ? smooth((timeSec - (b.s - ROUND_LEAD)) / (ROUND_LEAD + b.r)) * fall * dom
            : kBase;
        if (cue.viseme === 'sil') {
            if (kBase > 0) {
                silDom += kBase;
                totalDom += kBase;
                totalRoundDom += kBase;
            }
        }
        else if (kBase > 0 || kRound > 0) {
            const stress = cue.stress ?? 1;
            const scale = vowelStressScale(cue.viseme, stress);
            const shape = targets[cue.viseme];
            if (kBase > 0) {
                totalDom += kBase;
                if (cue.viseme === 'PP')
                    ppDom += kBase;
                if (quietConsonants.has(cue.viseme))
                    consDom += kBase;
                prosodyDom += kBase * clamp01(stress);
                const factor = kBase * scale;
                for (let i = 0; i < ARKIT_COUNT; i++) {
                    if (i !== I.mouthPucker && i !== I.mouthFunnel && shape[i]) {
                        w[i] = w[i] + shape[i] * factor;
                    }
                }
            }
            if (kRound > 0) {
                totalRoundDom += kRound;
                const rFactor = kRound * scale;
                puckerSum += shape[I.mouthPucker] * rFactor;
                funnelSum += shape[I.mouthFunnel] * rFactor;
            }
        }
        // Inter-word silence gap after cue k if gap > GAP_THRESHOLD.
        if (k + 1 < cues.length) {
            const next = cues[k + 1];
            if (next.startSec - cue.endSec > GAP_THRESHOLD) {
                const bn = cueBounds(cues, k + 1, boundsB);
                const gRise = smooth((timeSec - (b.e - b.f)) / (2 * b.f));
                const gFall = 1 - smooth((timeSec - (bn.s - bn.r)) / (2 * bn.r));
                const kGap = gRise * gFall;
                if (kGap > 0) {
                    silDom += kGap;
                    totalDom += kGap;
                    totalRoundDom += kGap;
                }
            }
        }
        else {
            // Post-track silence interval [e_last, +inf).
            const kPost = smooth((timeSec - (b.e - b.f)) / (2 * b.f));
            if (kPost > 0) {
                silDom += kPost;
                totalDom += kPost;
                totalRoundDom += kPost;
            }
        }
    }
    if (totalDom <= 1e-9 || totalDom - silDom <= 1e-6) {
        return createVisemeFrame('sil', out);
    }
    const inv = 1 / totalDom;
    const invRound = totalRoundDom > 1e-9 ? 1 / totalRoundDom : inv;
    for (let i = 0; i < ARKIT_COUNT; i++) {
        if (i === I.mouthPucker)
            w[i] = puckerSum * invRound;
        else if (i === I.mouthFunnel)
            w[i] = funnelSum * invRound;
        else
            w[i] = w[i] * inv;
    }
    const energy = clamp01(1 - silDom * inv);
    out.energy = energy;
    out.speaking = energy > 1e-6;
    out.source = out.speaking ? 'viseme' : 'none';
    out.calibration = 'full-scale';
    out.neuralBlend = undefined;
    out.timed = true;
    out.bilabialContact = clamp01(ppDom * inv);
    out.consonantWeight = energy > 1e-6 ? clamp01((consDom * inv) / energy) : 0;
    out.prosody = clamp01(prosodyDom * inv);
    return out;
}
/** Incremental turn-local timing with bounded replay and a reusable sample. */
export class VisemeTimeline {
    id = null;
    words = [];
    track = [];
    frame = createEmptyAudioFaceFrame();
    get cues() { return this.track; }
    beginTurn(turnId) {
        if (!turnId)
            throw new TypeError('A turn ID is required');
        this.clearTurn();
        this.id = turnId;
    }
    pushWords(turnId, words) {
        if (this.id !== turnId || !words.length)
            return;
        let rebuild = false;
        for (const word of words) {
            if (!validWord(word))
                continue;
            if ((this.words.at(-1)?.endSec ?? 0) > word.startSec)
                rebuild = true;
            this.words.push({ ...word });
            if (!rebuild)
                appendWord(word, word.endSec, this.track);
        }
        if (rebuild) {
            this.words = orderedWords(this.words);
            this.track = buildTrack(this.words);
        }
        const cutoff = (this.words.at(-1)?.endSec ?? 0) - 120;
        if (this.words[0] && this.words[0].endSec < cutoff) {
            this.words = this.words.filter(word => word.endSec >= cutoff);
            this.track = this.track.filter(cue => cue.endSec >= cutoff);
        }
    }
    sampleAt(timeSec, out = this.frame) {
        return sampleVisemeCues(this.track, timeSec, out);
    }
    clearTurn() {
        this.id = null;
        this.words = [];
        this.track = [];
    }
}
const variation = [I.jawForward, I.jawLeft, I.jawRight, I.mouthLeft, I.mouthRight, I.mouthDimpleLeft, I.mouthDimpleRight];
const roles = ARKIT_NAMES.map((name, i) => {
    if (!SPEECH_MOUTH_CHANNELS.includes(name))
        return 'expression';
    if (variation.includes(i))
        return 'variation';
    if (name === 'mouthClose' || name.startsWith('mouthPress'))
        return 'seal';
    return 'speech';
});
function consonantWeight(viseme) {
    if (viseme.consonantWeight !== undefined)
        return clamp01(viseme.consonantWeight);
    // External timed frames may carry only weights. Distinguish SS from a
    // smiling vowel and CH from a rounded vowel with both lips parted.
    const v = viseme.weights;
    const ss = v[I.mouthStretchLeft] > 0.18 && v[I.mouthSmileLeft] < 0.1;
    const ch = v[I.mouthFunnel] > 0.2 && v[I.mouthUpperUpLeft] - v[I.mouthLowerDownLeft] > 0.07;
    return Number((viseme.bilabialContact ?? 0) > 0.1 || v[I.mouthRollLower] > 0.2 || v[I.tongueOut] > 0.2 || ss || ch);
}
/** Phonemes specify the articulators. Audio supplies responsive energy and upper-face expression.
 * Omit audio for text-only animation. A measured energy hint takes priority
 * over inferred effort, including when the only other input is word timing. */
export function fuseVisemeWithSpeech(viseme, speech, out = createEmptyAudioFaceFrame(), profile, measuredEnergy) {
    if (viseme.source === 'none')
        return createVisemeFrame('sil', out);
    if (!speech && measuredEnergy === undefined)
        return copyAudioFaceFrame(out, viseme);
    const energy = clamp01(measuredEnergy ?? (speech?.source === 'none' ? 0 : speech?.energy ?? 0));
    const v = viseme.weights, contact = clamp01(viseme.bilabialContact ?? 0);
    const voiceGate = smooth((energy - 0.01) / 0.035);
    let gate = voiceGate;
    if (gate < 0.85 && viseme.timed && (energy > 0.002 || speech?.speaking)) {
        gate = Math.max(gate, smooth((energy - 0.0015) / 0.014) * 0.85 * consonantWeight(viseme));
    }
    if (!gate)
        return createVisemeFrame('sil', out);
    const audio = speech && isRawLam(speech)
        ? calibrateSpeechFrame(out === viseme ? createEmptyAudioFaceFrame() : out, speech, profile) : speech;
    const a = audio?.weights, w = out.weights;
    // Responsive conversational effort range for vowels (0.64..1.0) without >1.0 jaw
    // amplification; keep unvoiced/quiet consonant articulations legible at low fricative RMS.
    const cons = consonantWeight(viseme);
    const vowelEffort = gate * (0.64 + 0.36 * energy);
    const effort = lerp(vowelEffort, gate * (0.80 + 0.20 * energy), cons);
    // A quiet consonant must not also revive a predicted vowel at a word edge.
    const coverage = clamp01(viseme.energy), uncovered = (1 - coverage) * voiceGate;
    const audioJaw = clamp01(a?.[I.jawOpen] ?? 0);
    const jaw = v[I.jawOpen] * vowelEffort + uncovered * audioJaw;
    const organic = 0.12 * coverage * gate * (1 - contact);
    // Each channel reads before writing, so either input can be reused as out.
    for (let i = 0; i < ARKIT_COUNT; i++) {
        const live = clamp01(a?.[i] ?? 0);
        switch (roles[i]) {
            case 'expression':
                w[i] = live * voiceGate;
                break;
            case 'variation':
                w[i] = clamp01(v[i] * effort + live * (organic + uncovered));
                break;
            case 'seal':
                w[i] = clamp01(v[i] * gate + live * uncovered);
                break;
            default: w[i] = clamp01(v[i] * effort + live * uncovered);
        }
    }
    w[I.jawOpen] = clamp01(jaw);
    compressSpeechAperture(w, profile);
    constrainMouth(w, true, profile);
    out.bilabialContact = clamp01(contact * gate + (audio?.bilabialContact ?? 0) * uncovered);
    out.consonantWeight = viseme.consonantWeight;
    out.calibration = 'full-scale';
    out.timed = viseme.timed ?? audio?.timed;
    out.neuralBlend = audio?.neuralBlend ?? Number(audio?.source === 'neural');
    out.prosody = clamp01(lerp(audio?.prosody ?? viseme.prosody, viseme.prosody, 0.2 * coverage)) * gate;
    out.energy = energy * gate;
    out.speaking = true;
    out.source = 'viseme';
    return out;
}
