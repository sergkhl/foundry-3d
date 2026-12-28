import { execFile, spawnSync } from 'node:child_process';
import { mkdir, mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { promisify } from 'node:util';
import { runInNewContext } from 'node:vm';
import sharp from 'sharp';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  assertValidVideoFile,
  captureCanvasFrames,
  encodeVideoFrames,
  probeVideoFile,
  type VideoCapturePage,
  type VideoFrameSequence,
} from '../index.ts';

const run = promisify(execFile);
const HAS_FFMPEG = (() => {
  const enc = spawnSync('ffmpeg', ['-hide_banner', '-encoders'], { encoding: 'utf8' });
  const probe = spawnSync('ffprobe', ['-version'], { stdio: 'ignore' });
  return enc.status === 0 && probe.status === 0 && (enc.stdout ?? '').includes('libx264');
})();
let root: string;

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), 'foundry-video-'));
});

afterEach(async () => {
  await rm(root, { recursive: true, force: true });
});

/** Evaluate the serialized browser function in isolation, just as Playwright does. */
function browser(webGpu = true) {
  const events: string[] = [];
  class Queue {
    submit(commands: unknown[]) {
      events.push(`submitted ${commands.length}`);
    }
    async onSubmittedWorkDone() {
      await Promise.resolve();
      events.push('done');
    }
  }
  const queue = new Queue();
  const other = new Queue();
  const submit = vi.spyOn(Queue.prototype, 'submit');
  const drawImage = vi.fn(() => events.push('snapshot'));
  const toDataURL = vi.fn(() => {
    events.push('png');
    return 'data:image/png;base64,' + Buffer.from('frame').toString('base64');
  });
  class Canvas {
    width = 320;
    height = 240;
    getContext(kind: string) { return kind === 'webgpu' && webGpu ? {} : null; }
    getBoundingClientRect() { return { left: 10, top: 5, width: 160, height: 120 }; }
  }
  const canvas = new Canvas();
  let ticks = 0;
  const scope = {
    window: { setTimeout, clearTimeout },
    GPUQueue: webGpu ? Queue : undefined,
    HTMLCanvasElement: Canvas,
    document: {
      querySelector: (selector: string) => selector === '#missing' ? null : canvas,
      createElement: () => ({ getContext: () => ({ drawImage }), toDataURL }),
    },
    requestAnimationFrame(callback: () => void) {
      return setImmediate(() => {
        // A capped renderer skips every other display tick and submits multiple passes.
        if (webGpu && ++ticks % 2 === 0) {
          queue.submit([1, 2]);
          queue.submit([3]);
          other.submit([4]);
        }
        callback();
      });
    },
    cancelAnimationFrame: clearImmediate,
  };
  const page: VideoCapturePage = {
    async evaluate(fn, arg) {
      return runInNewContext(`(${fn.toString()})(arg)`, { ...scope, arg });
    },
  };
  return { page, scope, queue, Queue, canvas, submit, drawImage, toDataURL, events };
}

describe('captureCanvasFrames', () => {
  it('waits for fresh work on all queues, preserves prior hooks and clips at native resolution', async () => {
    const { page, canvas, Queue, submit, drawImage, events } = browser();
    const beforeFrame = vi.fn();
    const result = await captureCanvasFrames(page, {
      directory: root, frameCount: 2, fps: 25, requireWebGpu: true, beforeFrame,
      clip: { x: 30, y: 15, width: 100, height: 80 },
    });
    expect(result).toEqual({
      directory: root, frameCount: 2, fps: 25, width: 200, height: 160, gpuSyncedFrames: 2,
    });
    expect(beforeFrame.mock.calls).toEqual([[0, 0], [1, 0.04]]);
    const frame = ['submitted 2', 'submitted 1', 'submitted 1', 'snapshot', 'done', 'done', 'png'];
    expect(events).toEqual([...frame, ...frame]);
    expect(Queue.prototype.submit).toBe(submit);
    expect(submit).toHaveBeenCalledTimes(6);
    expect(drawImage).toHaveBeenCalledWith(canvas, 40, 20, 200, 160, 0, 0, 200, 160);
    expect((await readdir(root)).sort()).toEqual(['frame-000000.png', 'frame-000001.png']);
    expect(await readFile(join(root, 'frame-000001.png'), 'utf8')).toBe('frame');
  });

  it('captures a non-WebGPU page at the next animation tick unless the caller requires WebGPU', async () => {
    const { page, events } = browser(false);
    const options = { directory: root, frameCount: 1, fps: 60 };
    const result = await captureCanvasFrames(page, options);
    expect(result).toMatchObject({ width: 320, height: 240, gpuSyncedFrames: 0 });
    expect(events).toEqual(['snapshot', 'png']);
    await expect(captureCanvasFrames(page, { ...options, requireWebGpu: true })).rejects.toThrow(/WebGPU/);
  });

  it('shares one hook across overlapping captures and restores the original after both finish', async () => {
    const { page, scope, queue, Queue, submit } = browser();
    const callbacks: Array<() => void> = [];
    scope.requestAnimationFrame = (callback) => {
      callbacks.push(callback);
      return setImmediate(() => {
        if (callbacks.length !== 2) return;
        queue.submit([1]);
        for (const ready of callbacks.splice(0)) ready();
      });
    };
    const results = await Promise.all(['a', 'b'].map((name) => captureCanvasFrames(page, {
      directory: join(root, name), frameCount: 1, fps: 30, timeoutMs: 500,
    })));
    expect(results.map((result) => result.gpuSyncedFrames)).toEqual([1, 1]);
    expect(submit).toHaveBeenCalledTimes(1);
    expect(Queue.prototype.submit).toBe(submit);
  });

  it.each(['reject', 'stall'] as const)('restores submit without writing a partial frame on a GPU %s', async (mode) => {
    const { page, queue, Queue, submit, toDataURL } = browser();
    let finishLate: (() => void) | undefined;
    queue.onSubmittedWorkDone = () => mode === 'stall'
      ? new Promise<void>((done) => { finishLate = done; })
      : Promise.reject(new Error('device lost'));
    await expect(captureCanvasFrames(page, {
      directory: root, frameCount: 1, fps: 30, timeoutMs: 100,
    })).rejects.toThrow(mode === 'stall' ? /timed out/ : /device lost/);
    expect(Queue.prototype.submit).toBe(submit);
    finishLate?.();
    await new Promise<void>((done) => setImmediate(done));
    expect(toDataURL).not.toHaveBeenCalled();
    expect(await readdir(root)).toEqual([]);
  });

  it('rejects bad clocks, missing canvases, out-of-bounds clips and mid-sequence resizes', async () => {
    const { page, canvas } = browser(false);
    const options = { directory: root, frameCount: 2, fps: 30 };
    for (const invalid of [{ fps: NaN }, { fps: 0 }, { frameCount: 0 }, { frameCount: 1.5 }, { timeoutMs: -1 }]) {
      await expect(captureCanvasFrames(page, { ...options, ...invalid })).rejects.toThrow(RangeError);
    }
    await expect(captureCanvasFrames(page, { ...options, selector: '#missing' })).rejects.toThrow(/not found/);
    await expect(captureCanvasFrames(page, {
      ...options, clip: { x: 100, y: 5, width: 100, height: 100 },
    })).rejects.toThrow(/rectangle/);
    await expect(captureCanvasFrames(page, {
      ...options, beforeFrame: (index) => { canvas.width += index; },
    })).rejects.toThrow(/dimensions changed at frame 1/);
  });
});

async function sequence(name: string, levels: number[], width = 192, height = 64): Promise<VideoFrameSequence> {
  const directory = join(root, name);
  await mkdir(directory);
  for (const [index, level] of levels.entries()) {
    await sharp({
      create: { width, height, channels: 3, background: { r: level, g: level, b: level } },
    }).png().toFile(join(directory, `frame-${String(index).padStart(6, '0')}.png`));
  }
  return { directory, frameCount: levels.length, fps: 4 };
}

describe.skipIf(!HAS_FFMPEG)('video encoding and verification', () => {
  it('encodes both speeds with labels, divider, fast start and the exact paired frame order', async () => {
    const levels = [48, 120, 200, 72];
    const left = await sequence('left frames', levels);
    const right = await sequence('right 100%', levels.map((level) => 255 - level));
    for (const speed of [1, 0.5] as const) {
      const path = join(root, 'videos', `comparison ${speed}x.mp4`);
      const result = await encodeVideoFrames(left, path, {
        speed, comparison: { right, labels: ['Standard B1', 'Desktop Ultra B2+TRAA & <RCAS>'] },
      });
      const expected = { width: 384, height: 104, fps: 4, frameCount: 4 / speed, durationSeconds: 1 / speed };
      expect(result).toMatchObject({ ...expected, path, codec: 'h264', pixelFormat: 'yuv420p' });
      expect(await probeVideoFile(path)).toEqual(result);
      expect(await assertValidVideoFile(path, expected)).toEqual(result);
      const file = await readFile(path);
      expect(result.sizeBytes).toBe(file.length);
      expect(file.indexOf('moov')).toBeGreaterThan(0);
      expect(file.indexOf('moov')).toBeLessThan(file.indexOf('mdat'));

      const { stdout: pixels } = await run('ffmpeg', [
        '-v', 'error', '-i', path, '-f', 'rawvideo', '-pix_fmt', 'gray', 'pipe:1',
      ], { encoding: 'buffer' });
      const { width, height, frameCount } = result;
      expect(pixels.length).toBe(width * height * frameCount);
      for (let i = 0; i < frameCount; i++) {
        const row = (i * height + 72) * width;
        const level = levels[Math.floor(i * speed)]!;
        expect(Math.abs(pixels[row + 96]! - level)).toBeLessThan(5);
        expect(Math.abs(pixels[row + 288]! - (255 - level))).toBeLessThan(5);
      }
      // Both header cells must contain light text. The divider stays two pixels wide.
      for (const start of [0, 192]) {
        let bright = 0;
        for (let y = 0; y < 40; y++) {
          for (let x = start + 4; x < start + 188; x++) {
            if (pixels[y * width + x]! > 120) bright++;
          }
        }
        expect(bright).toBeGreaterThan(30);
      }
      const row = 72 * width;
      expect(pixels[row + 191]!).toBeGreaterThan(pixels[row + 190]! + 20);
      expect(pixels[row + 191]!).toBeLessThan(150);
    }
    expect((await readdir(join(root, 'videos'))).sort()).toEqual(['comparison 0.5x.mp4', 'comparison 1x.mp4']);
  }, 15_000);

  it('pads odd sizes, supports fractional fps and rejects incorrect expected metadata', async () => {
    const frames = await sequence('single', [110], 65, 37);
    const path = join(root, 'single.mp4');
    const fps = 30_000 / 1001;
    const info = await encodeVideoFrames({ ...frames, fps }, path, { speed: 0.5 });
    expect(info).toMatchObject({ width: 66, height: 38, frameCount: 2 });
    expect(info.fps).toBeCloseTo(fps, 4);
    expect(info.durationSeconds).toBeCloseTo(2 / fps, 5);
    for (const key of ['width', 'height', 'fps', 'durationSeconds', 'frameCount'] as const) {
      await expect(assertValidVideoFile(path, { [key]: info[key] + 1 })).rejects.toThrow(key);
    }
  });

  it('rejects incomplete or misaligned pairs without replacing a good output or leaving intermediates', async () => {
    const left = await sequence('left', [80, 120]);
    const right = await sequence('right', [40]);
    const smaller = await sequence('small', [40, 80], 96);
    const path = join(root, 'existing.mp4');
    await writeFile(path, 'keep');
    const pair = (other: VideoFrameSequence) => encodeVideoFrames(left, path, {
      comparison: { right: other, labels: ['A', 'B'] },
    });
    await expect(pair(right)).rejects.toThrow(/frameCount/);
    await expect(pair({ ...left, fps: 8 })).rejects.toThrow(/fps/);
    await expect(pair(smaller)).rejects.toThrow(/dimensions/);
    await expect(pair({ ...right, frameCount: 2 })).rejects.toThrow(/frameCount/);
    await expect(encodeVideoFrames(left, path, { crf: 99 })).rejects.toThrow(/crf/);
    await expect(encodeVideoFrames(left, join(root, 'wrong.mov'))).rejects.toThrow(/mp4/);
    expect(await readFile(path, 'utf8')).toBe('keep');
    expect((await readdir(root)).sort()).toEqual(['existing.mp4', 'left', 'right', 'small']);
  });

  it('rejects empty files, non-video files, unexpected codecs and pixel formats', async () => {
    const path = join(root, 'bad.mp4');
    await writeFile(path, '');
    await expect(probeVideoFile(path)).rejects.toThrow(/non-empty/);
    await writeFile(path, 'not a video');
    await expect(probeVideoFile(path)).rejects.toThrow(/ffprobe/);
    for (const [codec, format] of [['mpeg4', 'yuv420p'], ['libx264', 'yuv444p']] as const) {
      await run('ffmpeg', [
        '-v', 'error', '-y', '-f', 'lavfi', '-i', 'color=black:size=32x32',
        '-frames:v', '1', '-c:v', codec, '-pix_fmt', format, path,
      ]);
      await expect(assertValidVideoFile(path)).rejects.toThrow(/h264\/yuv420p/);
    }
  });
});
