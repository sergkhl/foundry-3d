/**
 * WebSocket / JSON / binary client consuming local iPhone TrueDepth / Live Link Face frames
 * from iphone_udp_bridge.py or ComputeFabric into canonical UnifiedFaceFrame streams.
 */
import { type PrivacyZone, type UnifiedFaceFrame, type UnpackFrameMeta } from "./unifiedFaceFrame.js";
export declare const DEFAULT_IPHONE_WS_URL = "ws://127.0.0.1:8790/v1/mocap/iphone";
export declare const LIVELINK_ARKIT52_ORDER: readonly ["eyeBlinkLeft", "eyeLookDownLeft", "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft", "eyeSquintLeft", "eyeWideLeft", "eyeBlinkRight", "eyeLookDownRight", "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight", "eyeSquintRight", "eyeWideRight", "jawForward", "jawLeft", "jawRight", "jawOpen", "mouthClose", "mouthFunnel", "mouthPucker", "mouthLeft", "mouthRight", "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight", "mouthDimpleLeft", "mouthDimpleRight", "mouthStretchLeft", "mouthStretchRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthPressLeft", "mouthPressRight", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthUpperUpLeft", "mouthUpperUpRight", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "noseSneerLeft", "noseSneerRight", "tongueOut"];
export type IphoneClientState = "disconnected" | "connecting" | "connected" | "error";
export interface WebSocketMessageEventLike {
    readonly data: string | ArrayBuffer | ArrayBufferView;
}
export interface WebSocketLike {
    binaryType?: string;
    readonly readyState?: number;
    onopen: ((event: unknown) => void) | null;
    onclose: ((event: unknown) => void) | null;
    onerror: ((event: unknown) => void) | null;
    onmessage: ((event: WebSocketMessageEventLike) => void) | null;
    close(code?: number, reason?: string): void;
}
export interface IphoneUdpClientOptions {
    url?: string;
    privacyZone?: PrivacyZone;
    webSocketFactory?: (url: string) => WebSocketLike;
    onFrame?: (frame: UnifiedFaceFrame) => void;
    onStateChange?: (state: IphoneClientState) => void;
    onError?: (error: Error) => void;
}
export interface IphoneClientStats {
    state: IphoneClientState;
    url: string;
    privacyZone: PrivacyZone;
    messagesReceived: number;
    framesDecoded: number;
    messagesDropped: number;
}
export declare function assertLocalOnlyUrl(url: string, privacyZone: PrivacyZone): void;
/**
 * Decode a binary (304-byte compact frame) or JSON (UnifiedFaceFrame / VTS / Live Link / bridge)
 * payload from iphone_udp_bridge.py or ComputeFabric into a canonical UnifiedFaceFrame.
 */
export declare function decodeIphoneStreamMessage(payload: string | ArrayBuffer | ArrayBufferView | Record<string, unknown>, meta?: UnpackFrameMeta): UnifiedFaceFrame | null;
/** Local-only WebSocket / message stream client for iPhone TrueDepth / ComputeFabric mocap. */
export declare class IphoneUdpClient {
    private readonly url;
    private readonly privacyZone;
    private readonly webSocketFactory?;
    private readonly listeners;
    private readonly onStateChange?;
    private readonly onError?;
    private socket;
    private state;
    private latestFrame;
    private messagesReceived;
    private framesDecoded;
    private messagesDropped;
    constructor(options?: IphoneUdpClientOptions);
    private setState;
    connect(): void;
    disconnect(): void;
    subscribe(listener: (frame: UnifiedFaceFrame) => void): () => void;
    ingestMessage(payload: string | ArrayBuffer | ArrayBufferView | Record<string, unknown>, meta?: UnpackFrameMeta): UnifiedFaceFrame | null;
    getLatestFrame(): UnifiedFaceFrame | null;
    getStats(): IphoneClientStats;
}
