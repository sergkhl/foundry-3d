import { Color, InstancedBufferGeometry, Mesh, StorageBufferAttribute, Vector3, type MeshStandardNodeMaterial, type UniformNode } from 'three/webgpu';
export type MicroStrandTier = 'standard' | 'ultra';
/** Live GPU color palette for portrait micro-strand ribbons (lashes, brows, hairline, flyaways). */
export interface MicroStrandColorPalette {
    upperLashHex: string;
    lowerLashHex: string;
    browHex: string;
    hairlineHex: string;
    flyawayHex: string;
    /** Linear RGB forward-scattering transmission multiplier (TT lobe). */
    transmittedTint?: readonly [number, number, number];
}
/** Live GPU uniforms backing a `MicroStrandRibbons` material. */
export interface MicroStrandColorUniforms {
    readonly uUpperLashColor: UniformNode<'color', Color>;
    readonly uLowerLashColor: UniformNode<'color', Color>;
    readonly uBrowColor: UniformNode<'color', Color>;
    readonly uHairlineColor: UniformNode<'color', Color>;
    readonly uFlyawayColor: UniformNode<'color', Color>;
    readonly uTransmittedTint: UniformNode<'vec3', Vector3>;
}
/** Default blonde/neutral studio micro-strand palette preserving shipping bust parity. */
export declare const DEFAULT_MICRO_STRAND_COLORS: Readonly<Required<MicroStrandColorPalette>>;
/** Decoded curves_groom.EncodedStrands. Arrays are borrowed and immutable
 * for the lifetime of the ribbons. The ordering defines the tier prefixes. */
export interface MicroStrandData {
    /** Three final split Head vertex indices per strand, in winding order. */
    readonly corners: Uint16Array;
    /** Normalized B and C weights. A is 1 - B - C. */
    readonly weights: Float32Array;
    /** 0 upper lash, 1 lower lash, 2 brow, 3 hairline, 4 flyaway. */
    readonly kinds: Uint8Array;
    readonly pointCounts: Uint8Array;
    /** Point indices, in units of vec4. */
    readonly firstPoints: Uint32Array;
    /** Local frame x, y, z and physical radius, all in meters. */
    readonly points: Float32Array;
}
type Bytes = ArrayBuffer | Uint8Array;
/** Exact little-endian 16-byte attachment and 8-byte point records. */
export declare function parseMicroStrandBuffers(attachments: Bytes, points: Bytes): MicroStrandData;
/** Load the stored or DEFLATE-compressed micro_strands.npz sidecar. */
export declare function parseMicroStrandNpz(input: Bytes): MicroStrandData;
/** Deterministic, nine-point test curves on the triangle (0, 1, 2). */
export declare function createTestMicroStrandData(count?: number, seed?: number): MicroStrandData;
export interface MicroStrandRibbonOptions {
    /** The final split Head skin primitive in meters. Plain meshes also work for previews. */
    source: Mesh;
    data: MicroStrandData;
    tier?: MicroStrandTier;
    /** Hard allocation limit. Also the initial count if tier is omitted. */
    maxStrands?: number;
    /** Optional initial color palette overrides (defaults to `DEFAULT_MICRO_STRAND_COLORS`). */
    colors?: Partial<MicroStrandColorPalette>;
}
/** One draw, parented directly to the source. Call updateFromSourceMesh()
 * after applying the face driver. Skeleton-only motion needs no CPU work.
 * The source mesh, skeleton, morph targets and input data stay caller-owned. */
export declare class MicroStrandRibbons {
    readonly mesh: Mesh<InstancedBufferGeometry, MeshStandardNodeMaterial>;
    /** Two adjacent vec4s per point: Head-local xyz/radius and unit tangent/kind. */
    readonly controlBuffer: StorageBufferAttribute;
    readonly capacity: number;
    /** Live GPU uniforms for upper/lower lash, brow, hairline, flyaway and transmitted tint. */
    readonly colorUniforms: MicroStrandColorUniforms;
    private readonly ribbonMaterial;
    private readonly currentColors;
    private readonly source;
    private readonly data;
    private readonly indices;
    private readonly positions;
    private readonly corners;
    private readonly prefixVertices;
    private readonly pose;
    private readonly origin;
    private readonly x;
    private readonly y;
    private readonly z;
    private readonly tangent;
    private readonly basis;
    private readonly orientation;
    private readonly delta;
    private readonly missing;
    private previous?;
    private pending?;
    private previousCount;
    private motionFrame;
    private motionVersion;
    private moving;
    private disposed;
    constructor({ source, data, tier, maxStrands, colors }: MicroStrandRibbonOptions);
    get activeStrands(): number;
    /** Snapshot of the currently active micro-strand color palette. */
    get colors(): Readonly<Required<MicroStrandColorPalette>>;
    /** Update micro-strand fiber colors live on the GPU with zero shader recompile or texture cloning. */
    setColors(palette: Partial<MicroStrandColorPalette>): void;
    /** Reset all micro-strand fiber uniforms back to `DEFAULT_MICRO_STRAND_COLORS`. */
    resetColors(): void;
    setTier(tier: MicroStrandTier): void;
    /** Return true only if the CPU rewrote the active storage prefix. Force
     * after externally editing the source's bind-space vertex attributes. */
    updateFromSourceMesh(force?: boolean): boolean;
    private attachmentFrame;
    private stageMotion;
    private prepareMotion;
    private writeStrand;
    dispose(): void;
}
export {};
