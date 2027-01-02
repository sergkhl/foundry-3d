import type { BufferAttribute, BufferGeometry, InterleavedBufferAttribute } from 'three/webgpu';
type Attribute = BufferAttribute | InterleavedBufferAttribute;
export declare function snapshot(attribute: Attribute, size: 3 | 4): Float32Array;
declare function sparseTarget(target: Attribute, rest: Float32Array, relative: boolean): {
    vertices: Uint16Array<ArrayBuffer> | Uint32Array<ArrayBuffer>;
    deltas: Float32Array<ArrayBuffer>;
};
/** Shared bind-space deltas for pose-correct frames and rendered positions. */
export declare class SparsePositions {
    readonly rest: Float32Array;
    readonly morphs: ReturnType<typeof sparseTarget>[];
    constructor(geometry: BufferGeometry);
    /** Match the vertex shader's Float32 accumulation order. The normal estimator's
     * double-precision positions may also lag a sub-epsilon expression change. */
    blend(weights: Float32Array, out: Float32Array): void;
}
export {};
