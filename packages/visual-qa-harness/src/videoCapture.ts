import { execFile } from 'node:child_process';
import { mkdir, mkdtemp, rename, rm, stat, writeFile } from 'node:fs/promises';
import { dirname, extname, join, resolve } from 'node:path';
import { promisify } from 'node:util';
import sharp from 'sharp';

const run = promisify(execFile);

/** The subset of Playwright Page used here. The caller owns the browser and page. */
export interface VideoCapturePage {
  evaluate<R, Arg>(fn: (arg: Arg) => R | Promise<R>, arg: Arg): Promise<R>;
}

/** Consecutive PNG files named frame-000000.png, frame-000001.png, ... */
export interface VideoFrameSequence {
  directory: string;
  frameCount: number;
  fps: number;
}

export interface CaptureCanvasFramesOptions extends VideoFrameSequence {
  /** CSS selector for the source canvas (default 'canvas'). */
  selector?: string;
  /** Viewport CSS pixels, converted to native canvas resolution. */
  clip?: { x: number; y: number; width: number; height: number };
  /** Fail instead of accepting a non-WebGPU canvas. */
  requireWebGpu?: boolean;
  /** Bound the wait for rendering and GPU completion per frame (default 10000 ms). */
  timeoutMs?: number;
  /** Set the pose for the next animation frame using a deterministic clock. */
  beforeFrame?: (index: number, timeSeconds: number) => void | Promise<void>;
}

export interface CapturedVideoFrames extends VideoFrameSequence {
  width: number;
  height: number;
  gpuSyncedFrames: number;
}

type ReadbackOptions = Pick<CaptureCanvasFramesOptions, 'selector' | 'clip' | 'requireWebGpu' | 'timeoutMs'>;

interface QueueHook {
  captures: Set<Set<GPUQueue>>;
  restore(): void;
}

// Playwright serializes this function. Keep all browser dependencies inside it.
async function readCanvasFrame({ selector = 'canvas', clip, requireWebGpu, timeoutMs = 10_000 }: ReadbackOptions) {
  const canvas = document.querySelector(selector);
  if (!(canvas instanceof HTMLCanvasElement)) throw new Error(`Canvas not found for ${selector}`);

  // Share a temporary submit hook across concurrent captures, chaining any
  // instrumentation the application already installed on the prototype.
  function watchSubmissions(): QueueHook {
    const prototype = GPUQueue.prototype;
    const key = Symbol.for('@foundry-3d/visual-qa-harness/submit');
    const submit = prototype.submit as GPUQueue['submit'] & { [key]?: QueueHook };
    if (typeof submit !== 'function' || typeof prototype.onSubmittedWorkDone !== 'function') {
      throw new Error('WebGPU queue synchronization unavailable');
    }
    if (submit[key]) return submit[key];
    const captures = new Set<Set<GPUQueue>>();
    function track(this: GPUQueue, commands: Iterable<GPUCommandBuffer>): void {
      submit.call(this, commands);
      for (const queues of captures) queues.add(this);
    }
    const hook = {
      captures,
      restore() {
        if (prototype.submit === track) prototype.submit = submit;
      },
    };
    Object.assign(track, { [key]: hook });
    if (!Reflect.set(prototype, 'submit', track)) throw new Error('Cannot track WebGPU queue submissions');
    return hook;
  }

  const hook = globalThis.GPUQueue && canvas.getContext('webgpu') ? watchSubmissions() : null;
  if (requireWebGpu && !hook) throw new Error('Expected a WebGPU canvas');
  const queues = new Set<GPUQueue>();
  hook?.captures.add(queues);

  let animationFrame = 0;
  let timer = 0;
  try {
    const timeout = new Promise<never>((_, reject) => {
      timer = window.setTimeout(() => reject(new Error(`Frame capture timed out after ${timeoutMs} ms`)), timeoutMs);
    });
    const rendered = new Promise<void>((done) => {
      // Skip capped/idle animation ticks until a fresh submission arrives.
      function checkFrame() {
        if (!hook || queues.size) done();
        else animationFrame = requestAnimationFrame(checkFrame);
      }
      animationFrame = requestAnimationFrame(checkFrame);
    });
    await Promise.race([rendered, timeout]);

    let x = 0, y = 0, width = canvas.width, height = canvas.height;
    if (clip) {
      const rect = canvas.getBoundingClientRect();
      const sx = canvas.width / rect.width;
      const sy = canvas.height / rect.height;
      x = Math.round((clip.x - rect.left) * sx);
      y = Math.round((clip.y - rect.top) * sy);
      width = Math.round(clip.width * sx);
      height = Math.round(clip.height * sy);
    }
    if (!(x >= 0 && y >= 0 && width > 0 && height > 0 &&
          x + width <= canvas.width && y + height <= canvas.height)) {
      throw new RangeError('Capture rectangle must fit inside a non-empty canvas');
    }

    // Freeze this swap-chain image before presentation can recycle it. Only
    // serialize the private snapshot after every submitting queue has drained.
    const snapshot = document.createElement('canvas');
    snapshot.width = width;
    snapshot.height = height;
    const context = snapshot.getContext('2d');
    if (!context) throw new Error('Canvas readback unavailable');
    context.drawImage(canvas, x, y, width, height, 0, 0, width, height);
    const fences = Array.from(queues, (queue) => queue.onSubmittedWorkDone());
    await Promise.race([Promise.all(fences), timeout]);
    const dataUrl = snapshot.toDataURL('image/png');
    const prefix = 'data:image/png;base64,';
    if (!dataUrl.startsWith(prefix)) throw new Error('Canvas PNG readback failed');
    return { png: dataUrl.slice(prefix.length), width, height, gpuSynced: fences.length > 0 };
  } finally {
    window.clearTimeout(timer);
    cancelAnimationFrame(animationFrame);
    hook?.captures.delete(queues);
    if (hook?.captures.size === 0) hook.restore();
  }
}

function validateSequence({ frameCount, fps }: VideoFrameSequence): void {
  if (!Number.isSafeInteger(frameCount) || frameCount < 1) throw new RangeError('Expected a positive integer frameCount');
  if (!Number.isFinite(fps) || fps <= 0) throw new RangeError('Expected a positive finite fps');
}

/** Capture one completed canvas render per sample. The caller owns the frame directory. */
export async function captureCanvasFrames(
  page: VideoCapturePage,
  options: CaptureCanvasFramesOptions,
): Promise<CapturedVideoFrames> {
  validateSequence(options);
  const { frameCount, fps, beforeFrame, selector, clip, requireWebGpu, timeoutMs } = options;
  if (timeoutMs !== undefined && (!Number.isFinite(timeoutMs) || timeoutMs <= 0)) {
    throw new RangeError('Expected a positive finite timeoutMs');
  }
  const directory = resolve(options.directory);
  await mkdir(directory, { recursive: true });
  let width = 0, height = 0, gpuSyncedFrames = 0;
  for (let index = 0; index < frameCount; index++) {
    await beforeFrame?.(index, index / fps);
    const frame = await page.evaluate(readCanvasFrame, { selector, clip, requireWebGpu, timeoutMs });
    if (index > 0 && (frame.width !== width || frame.height !== height)) {
      throw new Error(`Canvas dimensions changed at frame ${index}`);
    }
    width = frame.width;
    height = frame.height;
    if (frame.gpuSynced) gpuSyncedFrames++;
    const filename = `frame-${String(index).padStart(6, '0')}.png`;
    await writeFile(join(directory, filename), Buffer.from(frame.png, 'base64'));
  }
  return { directory, frameCount, fps, width, height, gpuSyncedFrames };
}

export interface VideoFileInfo {
  path: string;
  codec: string;
  pixelFormat: string;
  width: number;
  height: number;
  fps: number;
  frameCount: number;
  durationSeconds: number;
  sizeBytes: number;
}

export type VideoExpectations = Partial<Pick<VideoFileInfo, 'width' | 'height' | 'fps' | 'frameCount' | 'durationSeconds'>>;

interface ProbeStream {
  codec_name: string;
  pix_fmt: string;
  width: number;
  height: number;
  avg_frame_rate: string;
  nb_read_frames: string;
  duration: string;
}

/** Decode and count the actual frames in the first video stream. */
export async function probeVideoFile(file: string): Promise<VideoFileInfo> {
  const path = resolve(file);
  const info = await stat(path);
  if (!info.isFile() || !info.size) throw new Error(`Expected a non-empty video file at ${path}`);
  const { stdout, stderr } = await run('ffprobe', [
    '-v', 'error', '-select_streams', 'v:0', '-count_frames',
    '-show_entries', 'stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_read_frames,duration',
    '-of', 'json', path,
  ]);
  if (stderr.trim()) throw new Error(`Video decode failed for ${path}: ${stderr.trim()}`);
  const { streams } = JSON.parse(stdout) as { streams: ProbeStream[] };
  const stream = streams[0];
  if (!stream) throw new Error(`No video stream in ${path}`);
  const [numerator, denominator] = stream.avg_frame_rate.split('/');
  return {
    path,
    codec: stream.codec_name,
    pixelFormat: stream.pix_fmt,
    width: stream.width,
    height: stream.height,
    fps: Number(numerator) / Number(denominator),
    frameCount: Number(stream.nb_read_frames),
    durationSeconds: Number(stream.duration),
    sizeBytes: info.size,
  };
}

/** Verify a playable H.264 / yuv420p QA export, optionally against the source sequence. */
export async function assertValidVideoFile(file: string, expected: VideoExpectations = {}): Promise<VideoFileInfo> {
  const info = await probeVideoFile(file);
  if (info.codec !== 'h264' || info.pixelFormat !== 'yuv420p') {
    throw new Error(`Expected h264/yuv420p, got ${info.codec}/${info.pixelFormat} in ${info.path}`);
  }
  for (const key of ['width', 'height', 'frameCount', 'fps', 'durationSeconds'] as const) {
    const actual = info[key];
    const target = expected[key];
    // ffprobe reports rational frame rates and rounds stream durations to microseconds.
    const tolerance = key === 'durationSeconds' ? 0.001 : key === 'fps' ? 0.0001 : 0;
    if (!Number.isFinite(actual) || actual <= 0 ||
        (target !== undefined && !(Math.abs(actual - target) <= tolerance))) {
      throw new Error(`Invalid ${key} in ${info.path}: expected ${target ?? 'a positive number'}, got ${actual}`);
    }
  }
  return info;
}

export interface EncodeVideoFramesOptions {
  /** Keep the output fps fixed and repeat each source frame twice at half speed. */
  speed?: 1 | 0.5;
  /** Pair matching frame indices at native resolution, with a shared label strip. */
  comparison?: {
    right: VideoFrameSequence;
    labels: readonly [left: string, right: string];
  };
  /** libx264 constant rate factor, 0 to 51 (default 16). */
  crf?: number;
}

const LABEL_HEIGHT = 40;

// Render once per encode. The local ffmpeg build does not include drawtext.
async function writeLabels(path: string, width: number, labels: readonly [string, string]): Promise<void> {
  const fontSize = Math.min(18, ...labels.map((label) => (width * 0.9) / Math.max(1, label.length * 0.65)));
  const captions = labels.map((label, index) => {
    const text = label.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
    return `<text x="${(index + 0.5) * width}" y="${LABEL_HEIGHT / 2 + fontSize * 0.35}">${text}</text>`;
  });
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${2 * width}" height="${LABEL_HEIGHT}">
    <rect width="100%" height="100%" fill="#0d1015"/>
    <g font-family="Helvetica Neue, Arial, DejaVu Sans, sans-serif" font-size="${fontSize}"
       font-weight="500" text-anchor="middle" fill="#e0e6ef">${captions.join('')}</g>
  </svg>`;
  await sharp(Buffer.from(svg)).png().toFile(path);
}

/** Encode lossless source PNGs directly to a verified fast-start MP4 at 1x or 0.5x. */
export async function encodeVideoFrames(
  frames: VideoFrameSequence,
  outputPath: string,
  { speed = 1, comparison, crf = 16 }: EncodeVideoFramesOptions = {},
): Promise<VideoFileInfo> {
  validateSequence(frames);
  if (speed !== 1 && speed !== 0.5) throw new RangeError('Video speed must be 1 or 0.5');
  if (!Number.isInteger(crf) || crf < 0 || crf > 51) throw new RangeError('Expected integer crf between 0 and 51');
  if (extname(outputPath).toLowerCase() !== '.mp4') throw new Error('Expected an .mp4 output path');
  if (comparison && (comparison.right.frameCount !== frames.frameCount || comparison.right.fps !== frames.fps)) {
    throw new Error('Comparison sequences must have identical frameCount and fps');
  }

  const { fps } = frames;
  const frameCount = frames.frameCount / speed;
  const inputRate = String(fps * speed);
  const args = ['-nostdin', '-hide_banner', '-v', 'error', '-xerror'];
  const addFrames = async ({ directory }: VideoFrameSequence) => {
    const root = resolve(directory);
    args.push('-framerate', inputRate, '-start_number', '0', '-start_number_range', '1',
      '-i', join(root.replaceAll('%', '%%'), 'frame-%06d.png'));
    return sharp(join(root, 'frame-000000.png')).metadata();
  };
  let { width, height } = await addFrames(frames);
  const path = resolve(outputPath);
  await mkdir(dirname(path), { recursive: true });
  const temp = await mkdtemp(join(dirname(path), '.video-'));
  try {
    // Resample each numbered sequence before stacking. The stack filters can
    // discard the final frame's duration, which fps needs for its last sample.
    let graph = `[0:v]fps=${fps},`;
    if (comparison) {
      const right = await addFrames(comparison.right);
      if (width !== right.width || height !== right.height) {
        throw new Error('Comparison sequences must have identical dimensions');
      }
      const header = join(temp, 'labels.png');
      await writeLabels(header, width, comparison.labels);
      args.push('-f', 'image2', '-loop', '1', '-framerate', String(fps), '-pattern_type', 'none', '-i', header);
      graph = `[0:v]fps=${fps}[left];[1:v]fps=${fps}[right];` +
        '[left][right]hstack=shortest=1[pair];[2:v][pair]vstack=shortest=1,' +
        'drawbox=x=iw/2-1:y=0:w=2:h=ih:color=0xb8c5d6@0.45:t=fill,';
      width *= 2;
      height += LABEL_HEIGHT;
    }
    // Pad only the outside edge for 4:2:0 chroma. Never rescale the subject.
    width += width % 2;
    height += height % 2;
    const encoded = join(temp, 'video.mp4');
    await run('ffmpeg', [
      ...args, '-filter_complex', `${graph}pad=${width}:${height}[out]`, '-map', '[out]',
      '-frames:v', String(frameCount), '-an', '-c:v', 'libx264', '-crf', String(crf),
      '-pix_fmt', 'yuv420p', '-movflags', '+faststart', encoded,
    ]);
    const result = await assertValidVideoFile(encoded, {
      width, height, fps, frameCount, durationSeconds: frameCount / fps,
    });
    await rename(encoded, path);
    return { ...result, path };
  } finally {
    await rm(temp, { recursive: true, force: true });
  }
}
