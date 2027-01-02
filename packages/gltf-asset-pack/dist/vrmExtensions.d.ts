export declare const VRM_CORE_EXTENSIONS: readonly ['VRMC_vrm', 'VRMC_node_constraint', 'VRMC_springBone', 'VRMC_springBone_limit', 'KHR_character'];
export type VrmCoreExtensionName = (typeof VRM_CORE_EXTENSIONS)[number];
export interface NodeExtensionEntry {
    sourceIndex: number;
    nodeName: string | null;
    hierarchyPath: string;
    extensions: Record<string, unknown>;
}
export interface VrmExtensionSnapshot {
    sourceNodeCount: number;
    sourceNodeNames: Array<string | null>;
    sourceNodePaths: string[];
    rootExtensions: Record<string, unknown>;
    nodeExtensions: NodeExtensionEntry[];
    extensionsUsed: string[];
    extensionsRequired: string[];
}
export interface VrmExtensionInspection {
    hasVrmCore: boolean;
    hasKhrCharacter: boolean;
    rootExtensions: string[];
    extensionsUsed: string[];
    nodeConstraintCount: number;
    springBoneChainCount: number;
    springBoneColliderCount: number;
    springBoneLimitCount: number;
    humanoidBoneCount: number;
    humanoidBones: Record<string, number>;
    khrCharacterBoneCount: number;
    khrCharacterBones: Record<string, number>;
    khrCharacterSockets: Record<string, number>;
    invalidNodeReferences: string[];
}
/**
 * Extracts unregistered VRM 1.0 Core extensions (VRMC_vrm, VRMC_node_constraint,
 * VRMC_springBone, and any other VRMC_* keys) from the raw GLB JSON chunk BEFORE
 * @gltf-transform/core reads/strips them.
 */
export declare function extractVrmExtensions(glbBytes: Uint8Array): VrmExtensionSnapshot;
/**
 * Re-attaches extracted VRM-Core extensions into the processed GLB JSON chunk,
 * remapping every node index cleanly so VRMC_vrm, VRMC_node_constraint, and
 * VRMC_springBone survive @gltf-transform/core processing 100% losslessly.
 */
export declare function reattachVrmExtensions(glbBytes: Uint8Array, snapshot: VrmExtensionSnapshot): Uint8Array;
/**
 * Inspects and validates VRM-Core + KHR_character + VRMC_springBone_limit extensions directly from raw GLB bytes.
 */
export declare function inspectVrmExtensions(glbBytes: Uint8Array): VrmExtensionInspection;
