export declare const CAGE_RECORD_BYTES = 20;
export interface CageData {
    readonly count: number;
    readonly triangleIndices: Uint32Array;
    readonly barycentric: Float32Array;
    readonly normalOffsets: Float32Array;
}
/** Headerless P0-C <Iffff records in decoded, split garment POSITION order. */
export declare function readCageBin(input: ArrayBuffer | ArrayBufferView): CageData;
export type TriangleIndices = Uint32Array | Uint16Array | Uint8Array | readonly number[];
/** Bind-space projection onto the original, unpruned triangle list. No per-vertex allocations. */
export declare function reprojectCagePositions(cage: CageData, body: Float32Array, triangles: TriangleIndices, out?: Float32Array): Float32Array;
/** Cache residuals for anchors clamped to edges, which cannot encode a tangential offset in 20 bytes. */
export declare class CageProjector {
    private readonly cage;
    private readonly triangles;
    private readonly residual;
    private readonly bodyLength;
    constructor(cage: CageData, bindBody: Float32Array, triangles: TriangleIndices, bindGarment: Float32Array);
    get vertexCount(): number;
    project(body: Float32Array, out?: Float32Array): Float32Array;
}
