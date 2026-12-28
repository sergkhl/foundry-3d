import { AudioFaceDsp, type AudioFaceFrame } from './audioFaceDsp.js';

const RATE = 24_000;
const BLOCK = RATE / 100;

/**
 * Keep two minutes of 10 ms RMS values in playback order. A server can send
 * audio far ahead of the speaker, so never drive the jaw from packet arrival.
 */
export class PcmFaceFallback {
  private readonly rms = new Float32Array(120 * 100);
  private readonly dsp = new AudioFaceDsp();
  private pendingByte = -1;
  private samples = 0;
  private sum = 0;
  private lastCursor = -1;

  push(bytes: Uint8Array): void {
    let i = 0;
    if (this.pendingByte >= 0 && bytes.length) {
      this.append(this.pendingByte | (bytes[i++]! << 8));
      this.pendingByte = -1;
    }
    for (; i + 1 < bytes.length; i += 2) this.append(bytes[i]! | (bytes[i + 1]! << 8));
    if (i < bytes.length) this.pendingByte = bytes[i]!;
  }

  private append(sample: number): void {
    const value = ((sample << 16) >> 16) / 32768;
    this.sum += value * value;
    const n = ++this.samples;
    if (n % BLOCK === 0) {
      this.rms[(n / BLOCK - 1) % this.rms.length] = Math.sqrt(this.sum / BLOCK);
      this.sum = 0;
    }
  }

  sample(cursor: number): Readonly<AudioFaceFrame> | undefined {
    if (!this.samples || !Number.isFinite(cursor) || cursor < 0) return;
    const block = Math.floor(cursor / BLOCK);
    const complete = Math.floor(this.samples / BLOCK);
    let level = 0;
    if (cursor < this.samples && block >= complete - this.rms.length) {
      level = block === complete ? Math.sqrt(this.sum / (this.samples % BLOCK)) : this.rms[block % this.rms.length]!;
    }
    if (cursor < this.lastCursor) this.dsp.reset();
    const dt = this.lastCursor < 0 || cursor < this.lastCursor ? 1 / 60 : (cursor - this.lastCursor) / RATE;
    this.lastCursor = cursor;
    return this.dsp.sampleRmsFallback(level, cursor / RATE, dt);
  }
}
