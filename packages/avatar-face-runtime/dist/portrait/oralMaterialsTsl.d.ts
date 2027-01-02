import { Color, type ColorRepresentation, type Material, type Node, type NodeBuilder, type Texture } from 'three/webgpu';
import { StudioLightingModel, StudioPhysicalNodeMaterial } from '../avatarMaterialNodes.ts';
/** Visible oral aperture in rig units. The incisors and tongue receive light on
 * parted, rounded (OW/UW), and dental (TH) shapes, but never through a sealed lip seam. */
export declare function computeLipAperture(values: ArrayLike<number> | undefined, dictionary: Readonly<Record<string, number>> | undefined): number;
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
/** Light-responsive oral cavity bounce: scales warm interreflection by received studio light. */
export declare class RealisticOralLightingModel extends StudioLightingModel {
    private readonly oral;
    private readonly bounceFactor;
    constructor(oral: RealisticOralMaterial, bounceFactor: Node<'float'>);
    indirect(builder: NodeBuilder): void;
}
/** Shared, opaque oral shading. Moisture uses a narrow dielectric coat so
 * the incisal lift needs neither a second draw nor a transmission pass. */
export declare class RealisticOralMaterial extends StudioPhysicalNodeMaterial {
    readonly part: RealisticOralPart;
    readonly upperArch: boolean;
    readonly uJawOpen: import("three/webgpu").UniformNode<"float", number>;
    readonly uOralBounceColor: import("three/webgpu").UniformNode<"color", Color>;
    readonly uOralBounceStrength: import("three/webgpu").UniformNode<"float", number>;
    private bounceFactor;
    constructor(options?: RealisticOralMaterialOptions);
    /** Accepts effective lip aperture. A jaw-only value remains valid. */
    setJawOpen(value: number): void;
    copy(source: Material): this;
    private setupOralNodes;
    setupLightingModel(): RealisticOralLightingModel;
}
export declare function createRealisticOralMaterial(options: RealisticOralMaterialOptions): RealisticOralMaterial;
