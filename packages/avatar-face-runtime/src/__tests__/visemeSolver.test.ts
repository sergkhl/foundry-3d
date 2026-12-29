import { describe, expect, it } from 'vitest';
import {
  ARKIT_COUNT, ARKIT_INDEX as I, NeuralFaceClient, SPEECH_MOUTH_CHANNELS, TutorFaceDriver, VisemeTimeline,
  calibrateSpeechFrame, composeAvatarFaceFrame, copyAudioFaceFrame,
  createEmptyAudioFaceFrame, createVisemeFrame, effectiveMouthAperture, englishG2P, fuseVisemeWithSpeech,
  sampleVisemeCues, wordToVisemes, wordsToVisemeCues, type TimedWord, type VisemeCue, type VisemeId,
} from '../index.js';
import * as driverEntry from '../tutorFaceDriver.js';

const sentence = "Now, let's practice. An interviewer asks 12 teachers how frustrating they find grading homework. What makes this question leading, and how could it be rewritten?";
const words = sentence.split(' ').map((text, i) => ({ text, startSec: i / 2, endSec: (i + 1) / 2 }));
const cues = wordsToVisemeCues(words);
const midpoint = (cue: VisemeCue) => (cue.startSec + cue.endSec) * 0.5;

describe('English pronunciation and timing', () => {
  it('keeps every word of the study prompt aligned, including contractions, vowel glides and 12', () => {
    const expected = [
      'nn aa ou', 'nn E DD SS', 'PP RR aa kk DD ih SS', 'aa nn', 'ih nn DD RR FF ih ou RR',
      'aa SS kk SS', 'DD ou E nn FF', 'DD ih CH RR SS', 'kk aa ou', 'FF RR aa SS DD RR E ih DD ih kk',
      'TH E ih', 'FF aa ih nn DD', 'kk RR E ih DD ih kk', 'kk oh ou PP ou RR kk', 'ou aa DD',
      'PP E ih kk SS', 'TH ih SS', 'kk ou E SS CH E nn', 'nn ih DD ih kk', 'aa nn DD', 'kk aa ou',
      'kk ou DD', 'ih DD', 'PP ih', 'RR ih RR ih DD E nn',
    ];
    expect(words.map(word => wordToVisemes(word.text).join(' '))).toEqual(expected);
    expect(englishG2P('12')).toEqual(englishG2P('twelve'));
    expect(englishG2P("let's")).toEqual(['L', 'EH', 'T', 'S']);
    for (const word of words) {
      const part = cues.filter(c => c.startSec >= word.startSec && c.endSec <= word.endSec);
      expect(part[0]!.startSec).toBe(word.startSec);
      expect(part.at(-1)!.endSec).toBe(word.endSec);
      expect(part.map(cue => cue.viseme)).toEqual(wordToVisemes(word.text));
      expect(part.every(c => c.endSec > c.startSec)).toBe(true);
    }
    const [p, r, a, k] = wordsToVisemeCues([words[2]!]);
    expect(a!.stress).toBe(1);
    for (const stop of [p!, r!, k!]) {
      expect(a!.endSec - a!.startSec).toBeGreaterThan(1.6 * (stop.endSec - stop.startSec));
    }
  });

  it('generalizes digraphs, silent e, teams, suffixes and glides beyond the example sentence', () => {
    expect(englishG2P('thin ship chip phone when sing quick back')).toEqual([
      'TH', 'IH', 'N', 'SH', 'IH', 'P', 'CH', 'IH', 'P', 'F', 'OW', 'N', 'W', 'EH', 'N',
      'S', 'IH', 'NG', 'K', 'W', 'IH', 'K', 'B', 'AE', 'K',
    ]);
    expect(englishG2P('sea see moon out now rain day coin boy pie field')).toEqual([
      'S', 'IY', 'S', 'IY', 'M', 'UW', 'N', 'AW', 'T', 'N', 'AW', 'R', 'EY', 'N', 'D', 'EY',
      'K', 'OY', 'N', 'B', 'OY', 'P', 'AY', 'F', 'IY', 'L', 'D',
    ]);
    expect(wordToVisemes('like make home')).toEqual(['nn', 'aa', 'ih', 'kk', 'PP', 'E', 'ih', 'kk', 'kk', 'oh', 'ou', 'PP']);
    expect(englishG2P('running').slice(-2)).toEqual(['IH', 'NG']);
    expect(englishG2P('nation').slice(-3)).toEqual(['SH', 'AX', 'N']);
    expect(englishG2P('needed').slice(-2)).toEqual(['IH', 'D']);
    expect(englishG2P('packed').at(-1)).toBe('T');
    expect(englishG2P('waved').at(-1)).toBe('D');
    expect(englishG2P('boxes').slice(-2)).toEqual(['IH', 'Z']);
    expect(englishG2P('...')).toEqual([]);
  });

  it('preserves the stem across contractions, dropped e and doubled consonants', () => {
    expect(englishG2P("I'm she'll they'd we've we're")).toEqual([
      'AY', 'M', 'SH', 'IY', 'L', 'DH', 'EY', 'D', 'W', 'IY', 'V', 'W', 'IY', 'R',
    ]);
    expect(englishG2P("don't won\u2019t isn't")).toEqual([
      'D', 'OW', 'N', 'T', 'W', 'OW', 'N', 'T', 'IH', 'Z', 'AX', 'N', 'T',
    ]);
    for (const [base, past, ongoing] of [
      ['grade', 'graded', 'grading'], ['chase', 'chased', 'chasing'], ['practice', 'practiced', 'practicing'],
      ['hop', 'hopped', 'hopping'], ['hope', 'hoped', 'hoping'], ['cook', 'cooked', 'cooking'],
    ] as const) {
      const stem = englishG2P(base);
      expect(englishG2P(past).slice(0, stem.length)).toEqual(stem);
      expect(englishG2P(ongoing)).toEqual([...stem, 'IH', 'NG']);
    }
  });
});

describe('coarticulated viseme targets', () => {
  it.each([
    // shape, jaw, upper lip, lower lip, smile, stretch, minMm, maxMm (at 26.2 mm/unit)
    ['FF', 0.025, 0.16, 0, 0, 0, 1.5, 3.0],
    ['TH', 0.03, 0.11, 0.04, 0, 0, 1.5, 3.0],
    ['SS', 0.025, 0.16, 0.20, 0.07, 0.22, 3.0, 5.0],
    ['ih', 0.05, 0.14, 0.20, 0.38, 0.26, 3.0, 5.0],
    ['aa', 0.41, 0.16, 0.13, 0.04, 0, 12.0, 14.0],
    ['E', 0.24, 0.14, 0.10, 0.10, 0.17, 7.0, 9.5],
    ['oh', 0.20, 0.04, 0, 0, 0, 8.0, 10.5],
    ['ou', 0.055, 0, 0, 0, 0, 3.0, 5.0],
  ] as const)('preserves the calm conversational %s pose (~%i-%i mm) through both mouth constraints', (id, jaw, upper, lower, smile, stretch, minMm, maxMm) => {
    const target = createVisemeFrame(id);
    const speech = calibrateSpeechFrame(createEmptyAudioFaceFrame(), target);
    const pose = composeAvatarFaceFrame({ speech });
    expect(speech.weights).toEqual(target.weights);
    for (const key of SPEECH_MOUTH_CHANNELS) expect(pose[key]).toBe(target.weights[I[key]]);
    expect(pose.jawOpen).toBeCloseTo(jaw, 5);
    const mm = effectiveMouthAperture(pose, 'realistic-female-v1/lam-int8') * 26.2;
    expect(mm).toBeGreaterThanOrEqual(minMm);
    expect(mm).toBeLessThanOrEqual(maxMm);
    for (const side of ['Left', 'Right'] as const) {
      expect(pose[`mouthUpperUp${side}`]).toBeCloseTo(upper, 5);
      expect(pose[`mouthLowerDown${side}`]).toBeCloseTo(lower, 5);
      expect(pose[`mouthSmile${side}`]).toBeCloseTo(smile, 5);
      expect(pose[`mouthStretch${side}`]).toBeCloseTo(stretch, 5);
    }
  });

  it('attenuates unstressed vowels/schwas by syllable stress and allows natural rapid-speech undershoot on brief phonemes', () => {
    // Compare primary stressed vowel (stress=1.0) vs unstressed schwa (stress=0.45) on long cues.
    const stressed = sampleVisemeCues([{ viseme: 'E', startSec: 0, endSec: 0.20, stress: 1 }], 0.10);
    const schwa = sampleVisemeCues([{ viseme: 'E', startSec: 0, endSec: 0.20, stress: 0.45 }], 0.10);
    expect(schwa.weights[I.jawOpen]).toBeCloseTo(stressed.weights[I.jawOpen]! * (0.74 + 0.26 * 0.45), 5);

    // Brief 40 ms vowel sandwiched between consonants exhibits natural coarticulated undershoot (< 90% of static target).
    const brief = sampleVisemeCues([
      { viseme: 'DD', startSec: 0, endSec: 0.12 },
      { viseme: 'aa', startSec: 0.12, endSec: 0.16, stress: 1 },
      { viseme: 'DD', startSec: 0.16, endSec: 0.28 },
    ], 0.14);
    expect(brief.weights[I.jawOpen]).toBeLessThan(createVisemeFrame('aa').weights[I.jawOpen]! * 0.85);
    expect(brief.weights[I.jawOpen]).toBeGreaterThan(createVisemeFrame('DD').weights[I.jawOpen]! * 1.5);

    // Every viseme category appears across the sentence and stays inside natural bounds.
    const encountered = new Set<VisemeId>();
    for (const cue of cues) {
      const f = sampleVisemeCues(cues, midpoint(cue));
      encountered.add(cue.viseme);
      expect(f.source).toBe('viseme');
      expect(f.calibration).toBe('full-scale');
      expect(effectiveMouthAperture(f.weights, 'realistic-female-v1/lam-int8')).toBeLessThanOrEqual(0.55);
    }
    expect(encountered.size).toBe(14);
    for (const token of ['b', 'm', 'p']) expect(wordToVisemes(token)).toEqual(['PP']);
  });

  it('opens then rounds now/how and opens then spreads find/like', () => {
    for (const text of ['now', 'how', 'find', 'like']) {
      const track = wordsToVisemeCues([{ text, startSec: 0, endSec: 0.50 }]);
      const a = track.findIndex(c => c.viseme === 'aa');
      const open = sampleVisemeCues(track, midpoint(track[a]!)).weights;
      const glide = sampleVisemeCues(track, midpoint(track[a + 1]!)).weights;
      expect(open[I.jawOpen]).toBeGreaterThan(0.32);
      expect(open[I.jawOpen]).toBeLessThanOrEqual(0.42);
      expect(glide[I.jawOpen]).toBeLessThan(0.15);
      if (text.endsWith('ow')) expect(glide[I.mouthPucker]).toBeGreaterThan(0.45);
      else expect(glide[I.mouthStretchLeft]).toBeGreaterThan(0.20);
    }
  });

  it('smoothly coarticulates the whole prompt through slew-capped dynamics at 30 and 60 Hz without snapping', () => {
    let clock = 0;
    const track = wordsToVisemeCues(words.map(({ text }) => {
      const startSec = clock, endSec = startSec + 0.14 + 0.055 * text.replace(/\W/g, '').length;
      clock = endSec + (/[?.]/.test(text) ? 0.32 : 0);
      return { text, startSec, endSec };
    }));
    for (const hz of [30, 60]) {
      const driver = new TutorFaceDriver({ speechProfile: 'realistic-female-v1/lam-int8' });
      let prevJaw = 0, maxJawVel = 0, maxAperture = 0;
      const frames = Array.from({ length: Math.ceil(clock * hz) }, (_, i) => {
        const speech = sampleVisemeCues(track, i / hz);
        const { weights } = driver.update({ dt: 1 / hz, speech, reducedMotion: true });
        if (i > 0) maxJawVel = Math.max(maxJawVel, Math.abs(weights.jawOpen - prevJaw) * hz);
        prevJaw = weights.jawOpen;
        maxAperture = Math.max(maxAperture, effectiveMouthAperture(weights, 'realistic-female-v1/lam-int8'));
        return { target: speech.weights, pose: { ...weights } };
      });
      // Smooth articulation: jaw never teleports (<= 6.5 units/s) and never exceeds ~12-13 mm conversational peak.
      expect(maxJawVel).toBeLessThanOrEqual(6.51);
      expect(maxAperture).toBeLessThanOrEqual(0.50);
      // Every bilabial PP closes cleanly without snapping.
      const ppCues = track.filter(c => c.viseme === 'PP');
      for (const { startSec, endSec } of ppCues) {
        // Include slight spring phase tail (up to +50 ms) for natural smooth closure.
        const ticks = frames.slice(Math.floor(startSec * hz), Math.ceil((endSec + 0.05) * hz));
        const best = ticks.reduce((a, b) => b.pose.mouthClose > a.pose.mouthClose ? b : a);
        expect(best.pose.mouthClose).toBeGreaterThan(0.45);
        expect(best.pose.jawOpen).toBeLessThan(0.14);
      }
    }
  });

  it('pre-rounds across neutral consonants, pre-closes stops smoothly over ~76 ms, and avoids (1-u)^2 double attenuation', () => {
    const pair = (a: VisemeId, b: VisemeId, ms: number) => sampleVisemeCues([
      { viseme: a, startSec: 0, endSec: 0.16 }, { viseme: b, startSec: 0.16, endSec: 0.28 },
    ], 0.16 - ms / 1000);
    for (const b of ['ou', 'oh', 'CH', 'RR'] as const) {
      expect(pair('DD', b, 70).weights[I.mouthPucker]).toBe(0);
      expect(pair('DD', b, 55).weights[I.mouthPucker]).toBeGreaterThan(0);
      expect(pair('PP', b, 50).weights[I.mouthPucker]).toBe(0);
      expect(pair('ih', b, 55).weights[I.mouthStretchLeft]).toBeGreaterThan(0.24);
    }
    // Stop pre-closure lead (~18 ms) + 76 ms window: starts smoothly ~56 ms early and reaches high seal at onset.
    expect(pair('aa', 'PP', 60).bilabialContact).toBe(0);
    expect(pair('aa', 'PP', 35).bilabialContact).toBeGreaterThan(0.10);
    expect(pair('aa', 'PP', 0).bilabialContact).toBeGreaterThan(0.75);
    expect(pair('aa', 'FF', 35).weights[I.mouthRollLower]).toBeGreaterThan(0.10);
    expect(pair('aa', 'FF', 0).weights[I.jawOpen]).toBeLessThan(0.10);
    expect(pair('sil', 'ou', 50).weights.every(x => x === 0)).toBe(true);

    // No (1 - u)^2 double attenuation on aa -> PP through TutorFaceDriver!
    const midBlend = pair('aa', 'PP', 18); // near 50% blend (bilabialContact ~ 0.6)
    const driver = new TutorFaceDriver({ speechProfile: 'realistic-female-v1/lam-int8' });
    const pose = driver.update({ dt: 0, speech: midBlend, reducedMotion: true }).weights;
    expect(pose.jawOpen).toBeCloseTo(midBlend.weights[I.jawOpen]!, 5);
  });

  it.each(['they', 'this'])('anticipates the tongue tip smoothly at the onset of "%s"', text => {
    const track = wordsToVisemeCues([{ text, startSec: 0.1, endSec: 0.24 }]);
    expect(track[0]!.viseme).toBe('TH');
    expect(sampleVisemeCues(track, 0.1).weights[I.tongueOut]).toBeGreaterThan(0.60);
    expect(sampleVisemeCues(track, 0.11).weights[I.tongueOut]).toBeGreaterThan(0.68);
  });

  it('has matching one-sided velocities at cue centers, boundaries and Hermite window edges', () => {
    const h = 1e-5;
    const before = createEmptyAudioFaceFrame(), at = createEmptyAudioFaceFrame(), after = createEmptyAudioFaceFrame();
    let peakChange = 0;
    for (const cue of cues) {
      for (const t of [midpoint(cue), cue.endSec, cue.endSec - 0.068, cue.endSec - 0.044, cue.endSec - 0.038,
        cue.endSec + 0.018, cue.endSec + 0.044]) {
        if (t < h) continue;
        sampleVisemeCues(cues, t - h, before);
        sampleVisemeCues(cues, t, at);
        sampleVisemeCues(cues, t + h, after);
        for (let i = 0; i < ARKIT_COUNT; i++) {
          const change = Math.abs(after.weights[i]! - 2 * at.weights[i]! + before.weights[i]!) / h;
          peakChange = Math.max(peakChange, change);
        }
      }
    }
    expect(peakChange).toBeLessThan(0.2);
  });

  it('handles incremental arrival, corrections, real gaps, stale turns and bounded playback', () => {
    const timeline = new VisemeTimeline(), out = createEmptyAudioFaceFrame();
    timeline.beginTurn('a');
    timeline.pushWords('a', words.slice(5, 14));
    timeline.pushWords('a', words.slice(0, 6));
    timeline.pushWords('a', words.slice(14));
    expect(timeline.cues).toEqual(cues);
    timeline.pushWords('a', [{ text: 'bee', startSec: 0, endSec: 0.6 }]);
    expect(timeline.cues[0]?.viseme).toBe('PP');
    expect(timeline.cues[1]?.endSec).toBe(0.5);
    const isolated: TimedWord = { text: 'tea', startSec: 2, endSec: 2.5 };
    timeline.beginTurn('b');
    timeline.pushWords('a', words);
    timeline.pushWords('b', [words[0]!, isolated, { ...isolated, startSec: NaN }]);
    expect(timeline.sampleAt(1, out)).toBe(out);
    expect(out.source).toBe('none');
    expect(out.weights.every(v => v === 0)).toBe(true);
    expect(timeline.sampleAt(-1).source).toBe('none');
    timeline.pushWords('b', [{ text: 'why', startSec: 128, endSec: 129 }]);
    expect(timeline.sampleAt(2.4).source).toBe('none');
    timeline.clearTurn();
    timeline.pushWords('b', words);
    expect(timeline.cues).toHaveLength(0);
  });
});

describe('phonetic and acoustic fusion', () => {
  it('keeps the quiet /f/ in "frustrating" at 5.18 s while respecting measured silence', () => {
    const track = wordsToVisemeCues([{ text: 'frustrating', startSec: 5.16, endSec: 5.78 }]);
    const ff = sampleVisemeCues(track, 5.18);
    const speech = createVisemeFrame('aa');
    speech.source = 'dsp';
    const fuse = (rms: number) => fuseVisemeWithSpeech(ff, speech, undefined, undefined, rms);
    expect(fuse(0).source).toBe('none');
    expect(fuse(0).weights.every(x => x === 0)).toBe(true);
    const rolls = [0.005, 0.010, 0.015].map(rms => fuse(rms).weights[I.mouthRollLower]!);
    expect(rolls[0]).toBeGreaterThan(0.05);
    expect(rolls[1]).toBeGreaterThan(0.30);
    expect(rolls[2]).toBeGreaterThan(0.50);
    expect(rolls).toEqual([...rolls].sort((a, b) => a - b));
    const pose = new TutorFaceDriver({ speechProfile: 'realistic-female-v1/lam-int8' })
      .update({ dt: 0, speech: fuse(0.015) }).weights;
    expect(pose.mouthRollLower).toBeGreaterThan(0.50);
    expect(pose.jawOpen).toBeLessThan(0.05);
  });

  it('only gives timed consonants the quieter onset gate', () => {
    const timed = (viseme: VisemeId) => sampleVisemeCues([{ viseme, startSec: 0, endSec: 0.12 }], 0.06);
    const audio = { ...createEmptyAudioFaceFrame(), source: 'dsp' as const, energy: 0.01 };
    for (const [id, channel] of [
      ['FF', I.mouthRollLower], ['PP', I.mouthClose], ['TH', I.tongueOut], ['SS', I.mouthStretchLeft], ['CH', I.mouthFunnel],
    ] as const) {
      const cue = timed(id);
      const fused = fuseVisemeWithSpeech(cue, audio);
      expect(fused.weights[channel]).toBeGreaterThan(cue.weights[channel]! * 0.40);
      const external = { ...cue, consonantWeight: undefined };
      expect(fuseVisemeWithSpeech(external, audio).weights).toEqual(fused.weights);
      expect(fuseVisemeWithSpeech(createVisemeFrame(id), audio).source).toBe('none');
      expect(fuseVisemeWithSpeech(cue, { ...audio, energy: 0.002 }).source).toBe('none');
    }
    for (const id of ['aa', 'E', 'ih', 'oh', 'ou', 'RR', 'sil'] as const) {
      expect(fuseVisemeWithSpeech(timed(id), audio).source).toBe('none');
      expect(fuseVisemeWithSpeech({ ...timed(id), consonantWeight: undefined }, audio).source).toBe('none');
    }
  });

  it('keeps quiet vowel glides still and eases the consonant gate through mixed cues', () => {
    const audio = { ...createVisemeFrame('aa'), source: 'neural' as const, energy: 0.01 };
    const out = createEmptyAudioFaceFrame();
    const pair = (a: VisemeId, b: VisemeId, t: number) => sampleVisemeCues([
      { viseme: a, startSec: 0, endSec: 0.12 }, { viseme: b, startSec: 0.12, endSec: 0.24 },
    ], t, out);
    for (const id of ['aa', 'E', 'ih'] as const) {
      for (const t of [0.115, 0.12, 0.13]) expect(fuseVisemeWithSpeech(pair(id, 'oh', t), audio).source).toBe('none');
    }
    const edge = copyAudioFaceFrame(createEmptyAudioFaceFrame(), pair('FF', 'sil', 0.12));
    expect(edge.consonantWeight).toBeCloseTo(1, 5);
    expect(pair('FF', 'aa', 0.12).consonantWeight).toBeGreaterThan(0.5);
    expect(pair('FF', 'aa', 0.12).consonantWeight).toBeLessThan(0.7);
    const roll = fuseVisemeWithSpeech(pair('FF', 'sil', 0.07), audio).weights[I.mouthRollLower]!;
    const midway = fuseVisemeWithSpeech(edge, audio);
    expect(midway.weights[I.mouthRollLower]).toBeGreaterThan(roll * 0.45);
    expect(midway.weights[I.mouthRollLower]).toBeLessThan(roll * 0.75);
    expect(midway.weights[I.jawOpen]).toBeLessThan(0.02);
    expect(fuseVisemeWithSpeech(pair('FF', 'sil', 0.17), audio).source).toBe('none');
    copyAudioFaceFrame(edge, createEmptyAudioFaceFrame());
    expect(edge.consonantWeight).toBeUndefined();
  });

  it('supports either reusable input as the destination, including during raw calibration', () => {
    for (const id of ['RR', 'PP', 'ih'] as const) {
      const viseme = createVisemeFrame(id), audio = createVisemeFrame('aa');
      audio.source = 'neural';
      audio.calibration = 'raw-lam-int8';
      audio.energy = 0.23;
      audio.weights[I.mouthDimpleRight] = 0.41;
      const expected = fuseVisemeWithSpeech(viseme, audio);
      const v = structuredClone(viseme), a = structuredClone(audio);
      expect(fuseVisemeWithSpeech(v, audio, v)).toEqual(expected);
      expect(fuseVisemeWithSpeech(viseme, a, a)).toEqual(expected);
    }
  });

  it('treats an explicit zero energy hint as silence and scales jaw cleanly without >1.0 amplification', () => {
    const client = new NeuralFaceClient();
    client.injectWords('t', [{ text: 'a', startSec: 0, endSec: 0.3 }]);
    expect(client.sampleAt(3600)?.source).toBe('viseme');
    expect(client.sampleAt('t', 3600, 0)?.source).toBe('none');
    // Word "a" is schwa AX (viseme E, stress 0.45 -> scale 0.857); at energy=0.5, effort = 0.82 -> 0.24 * 0.857 * 0.82.
    expect(client.sampleAt('t', 3600, 0.5)?.weights[I.jawOpen]).toBeCloseTo(0.24 * (0.74 + 0.26 * 0.45) * (0.64 + 0.36 * 0.5), 3);

    // Loud LAM audioJaw must NOT amplify viseme jawOpen above its natural 1.0 effort target!
    const loudLam = createEmptyAudioFaceFrame();
    loudLam.source = 'neural';
    loudLam.calibration = 'full-scale';
    loudLam.energy = 1.0;
    loudLam.speaking = true;
    loudLam.weights[I.jawOpen] = 0.90;
    const fusedAa = fuseVisemeWithSpeech(createVisemeFrame('aa'), loudLam);
    expect(fusedAa.weights[I.jawOpen]).toBeLessThanOrEqual(createVisemeFrame('aa').weights[I.jawOpen]! + 1e-6);
  });

  it('returns smoothly to the acoustic track at the edges of partial word coverage', () => {
    const client = new NeuralFaceClient();
    client.injectWords('t', [{ text: 'a', startSec: 0.25, endSec: 0.5 }]);
    const dsp = createVisemeFrame('oh');
    dsp.source = 'dsp';
    const read = (cursor: number) => client.sampleAt(cursor, dsp).weights.slice();
    // Smooth 88 ms edge windows sit at 0.25 - 0.044 = 0.206 s (4944 samples) and 0.5 + 0.044 = 0.544 s (13056 samples).
    for (const cursor of [4944, 13056]) {
      const before = read(cursor - 1), after = read(cursor + 1);
      for (const key of [I.jawOpen, I.mouthFunnel, I.mouthPucker]) {
        expect(before[key]).toBeCloseTo(dsp.weights[key]!, 5);
        expect(after[key]).toBeCloseTo(dsp.weights[key]!, 5);
      }
    }
    expect(read(9000)[I.mouthFunnel]).toBe(0);
    expect(read(9000)[I.mouthStretchLeft]).toBeCloseTo(0.17 * (0.74 + 0.26 * 0.45), 3);
  });

  it('keeps one calibration scale across uncovered neural packets during aligned playback', () => {
    const client = new NeuralFaceClient();
    const data = new Float32Array(ARKIT_COUNT * 30);
    for (let i = 0; i < 30; i++) data[i * ARKIT_COUNT + I.jawOpen] = 0.17;
    client.injectFloatFrames('t', 0, data);
    client.injectWords('t', [{ text: 'a', startSec: 0.25, endSec: 0.5 }]);
    const read = (cursor: number) => {
      const f = client.sampleAt(cursor)!;
      expect(f.calibration).toBe('full-scale');
      return f.weights[I.jawOpen];
    };
    expect(read(4943)).toBeCloseTo(read(4945)!, 5);
    expect(read(13055)).toBeCloseTo(read(13057)!, 5);
    expect(read(0)).toBeCloseTo(read(18000)!, 6);
  });

  it('keeps a stale neural vowel quiet in word gaps even with a nonzero energy hint', () => {
    const client = new NeuralFaceClient(), dsp = createEmptyAudioFaceFrame();
    const data = new Float32Array(52 * 48);
    for (let i = 0; i < 48; i++) data[i * 52 + I.jawOpen] = 0.18;
    client.injectFloatFrames('t', 0, data);
    client.injectWords('t', [
      { text: 'like', startSec: 0, endSec: 0.5 }, { text: 'it', startSec: 1, endSec: 1.4 },
    ]);
    for (const t of [0, 0.4, 0.55, 0.74, 0.95, 1.1]) {
      const f = client.sampleAt(t * 24000, dsp);
      expect(f.source).toBe('none');
      expect(f.weights.every(v => v === 0)).toBe(true);
    }
    for (const energy of [0, 0.01, 0.0275, 0.045, 0.5]) {
      const f = client.sampleAt('t', 19200, energy)!;
      expect(f.source).toBe('none');
      expect(f.weights.every(v => v === 0)).toBe(true);
    }
    expect(client.sampleAt('t', 26400, 0.5)!.source).toBe('viseme');
  });

  it('keeps rounded, spread, dental, labiodental and bilabial shapes under conflicting acoustic weights', () => {
    const audio = createEmptyAudioFaceFrame();
    audio.source = 'neural';
    audio.calibration = 'raw-lam-int8';
    audio.energy = 0.74;
    audio.speaking = true;
    audio.prosody = 0.67;
    audio.weights.fill(0.17);
    const before = structuredClone(audio);
    const fuse = (id: VisemeId) => fuseVisemeWithSpeech(createVisemeFrame(id), audio);
    const seal = fuse('PP');
    expect(seal.bilabialContact).toBe(1);
    expect(seal.weights[I.jawOpen]).toBe(0);
    expect(seal.weights[I.mouthClose]).toBeCloseTo(0.88);
    expect(seal.weights[I.mouthPucker]).toBe(0);
    expect(fuse('TH').weights[I.tongueOut]).toBeGreaterThan(0.75);
    expect(fuse('FF').weights[I.mouthRollLower]).toBeGreaterThan(0.80);
    expect(fuse('SS').weights[I.mouthRollLower]).toBe(0);
    expect(fuse('ih').weights[I.mouthPucker]).toBe(0);
    expect(fuse('ou').weights[I.mouthSmileLeft]).toBe(0);
    expect(fuse('aa').weights[I.browInnerUp]).toBeCloseTo(0.17);
    expect(fuse('aa').weights[I.cheekSquintRight]).toBeCloseTo(0.17);
    expect(audio).toEqual(before);
    const loud = fuse('aa').weights[I.jawOpen]!;
    audio.energy = 0.15;
    audio.weights[I.jawOpen] = 0.05;
    expect(fuse('aa').weights[I.jawOpen]).toBeLessThan(loud * 0.80);
    const levels = [0, 0.01, 0.02, 0.03, 0.045].map(energy => {
      audio.energy = energy;
      return fuse('aa').weights[I.jawOpen]!;
    });
    expect(levels[0]).toBe(0);
    expect(levels[1]).toBeLessThan(0.08);
    expect(levels).toEqual([...levels].sort((a, b) => a - b));
    expect(fuseVisemeWithSpeech(createVisemeFrame('aa')).weights[I.jawOpen]).toBeCloseTo(0.41);
  });

  it('fuses streamed words against the playback cursor, using live silence even under an active prediction', () => {
    const client = new NeuralFaceClient(), driver = new TutorFaceDriver({ speechProfile: 'realistic-female-v1/lam-int8' });
    const word = { text: 'be', startSec: 0.4, endSec: 0.9 };
    const [b, ee] = wordsToVisemeCues([word]).map(c => Math.round(midpoint(c) * 24000));
    client.injectWords('t', [word]);
    expect(client.sampleAt(b!)?.bilabialContact).toBeGreaterThan(0.95);
    expect(client.sampleAt(ee!)?.weights[I.mouthStretchLeft]).toBeCloseTo(0.26, 2);
    const dsp = createVisemeFrame('oh');
    dsp.source = 'dsp';
    const packets = new Float32Array(52 * 30);
    for (let i = 0; i < 30; i++) packets[i * 52 + I.jawOpen] = 0.18;
    client.injectFloatFrames('t', 0, packets);
    client.sampleAt(0, dsp);
    const mixed = client.sampleAt(b!, dsp);
    expect(mixed).toMatchObject({ source: 'viseme', calibration: 'full-scale', neuralBlend: 1 });
    expect(mixed.bilabialContact).toBeGreaterThan(0.95);
    expect(driver.update({ dt: 1 / 30, speech: mixed }).weights.jawOpen).toBe(0);
    const spread = driver.update({ dt: 0, speech: client.sampleAt(ee!, dsp) });
    expect(spread.weights.mouthStretchRight).toBeGreaterThan(0.24);
    expect(spread.weights.mouthSmileRight).toBeGreaterThan(0.36);
    expect(spread.weights.mouthPucker).toBe(0);
    expect(client.sampleAt(ee!, createEmptyAudioFaceFrame()).source).toBe('none');
    client.clearTurn();
    client.injectWords('t', [word]);
    expect(client.sampleAt(b!)).toBeNull();
    expect(driverEntry.VisemeTimeline).toBe(VisemeTimeline);
    expect(driverEntry.fuseVisemeWithSpeech).toBe(fuseVisemeWithSpeech);
  });
});
