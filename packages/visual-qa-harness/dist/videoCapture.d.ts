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
    clip?: {
        x: number;
        y: number;
        width: number;
        height: number;
    };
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
/** Capture one completed canvas render per sample. The caller owns the frame directory. */
export declare function captureCanvasFrames(page: VideoCapturePage, options: CaptureCanvasFramesOptions): Promise<CapturedVideoFrames>;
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
/** Decode and count the actual frames in the first video stream. */
export declare function probeVideoFile(file: string): Promise<VideoFileInfo>;
/** Verify a playable H.264 / yuv420p QA export, optionally against the source sequence. */
export declare function assertValidVideoFile(file: string, expected?: VideoExpectations): Promise<VideoFileInfo>;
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
/** Encode lossless source PNGs directly to a verified fast-start MP4 at 1x or 0.5x. */
export declare function encodeVideoFrames(frames: VideoFrameSequence, outputPath: string, { speed, comparison, crf }?: EncodeVideoFramesOptions): Promise<VideoFileInfo>;
