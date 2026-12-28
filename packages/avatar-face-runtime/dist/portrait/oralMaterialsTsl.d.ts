import { Color, MeshPhysicalNodeMaterial, type ColorRepresentation, type Material, type Texture } from 'three/webgpu';
export type RealisticOralPart = 'enamel' | 'gum' | 'tongue' | 'teethGums';
export interface RealisticOralMaterialOptions {
    part: RealisticOralPart;
    /** Borrowed sRGB base color. The arch runs along U, gum to incisal edge along V. */
    map?: Texture | null;
    color?: ColorRepresentation;
    /** Only upper enamel receives the additional light through the lip aperture. */
    upperArch?: boolean;
    jawOpen?: number;
    oralBounceColor?: ColorRepresentation;
    oralBounceStrength?: number;
}
/** Shared, opaque oral shading. Moisture uses a narrow dielectric coat so
 * the incisal lift needs neither a second draw nor a transmission pass. */
export declare class RealisticOralMaterial extends MeshPhysicalNodeMaterial {
    readonly part: RealisticOralPart;
    readonly upperArch: boolean;
    readonly uJawOpen: import("three/webgpu").UniformNode<"float", number>;
    readonly uOralBounceColor: import("three/webgpu").UniformNode<"color", Color>;
    readonly uOralBounceStrength: import("three/webgpu").UniformNode<"float", number>;
    constructor(options?: RealisticOralMaterialOptions);
    setJawOpen(value: number): void;
    copy(source: Material): this;
    private setupOralNodes;
}
export declare function createRealisticOralMaterial(options: RealisticOralMaterialOptions): RealisticOralMaterial;
