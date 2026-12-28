export type PackPresetName = 'game-etc1s-uastc' | 'studio-uastc-lossless' | 'demo-webp-exp';
export type TextureRole = 'color' | 'data';
export interface Ktx2SlotCodecConfig {
    codec: 'etc1s' | 'uastc';
    oetf: 'srgb' | 'linear';
    qlevel?: number;
    uastcQuality?: number;
    zcmp?: number;
}
export interface WebpSlotCodecConfig {
    quality: number;
    effort: number;
    lossless: boolean;
}
export interface PackPresetConfig {
    name: PackPresetName;
    description: string;
    textureFormat: 'ktx2' | 'webp';
    defaultMaxSize: number;
    colorKtx2?: Ktx2SlotCodecConfig;
    dataKtx2?: Ktx2SlotCodecConfig;
    colorWebp?: WebpSlotCodecConfig;
    dataWebp?: WebpSlotCodecConfig;
    requireMeshopt: boolean;
    defaultDropOrm: boolean;
    defaultPruneStaticAnim: boolean;
}
export declare const PACK_PRESETS: Record<PackPresetName, PackPresetConfig>;
export declare const PRESET_NAMES: PackPresetName[];
export declare function getPreset(name: string): PackPresetConfig;
