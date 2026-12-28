export type PackPresetName =
  | 'game-etc1s-uastc'
  | 'studio-uastc-lossless'
  | 'demo-webp-exp';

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

export const PACK_PRESETS: Record<PackPresetName, PackPresetConfig> = {
  'game-etc1s-uastc': {
    name: 'game-etc1s-uastc',
    description:
      'ETC1S sRGB (--qlevel 200) for BaseColor/Emissive, UASTC linear (--uastc_quality 2 --zcmp 18) for Normal/MetallicRoughness/Occlusion/TintMask, full mipmaps, EXT_meshopt_compression.',
    textureFormat: 'ktx2',
    defaultMaxSize: 1024,
    colorKtx2: {
      codec: 'etc1s',
      qlevel: 200,
      oetf: 'srgb',
    },
    dataKtx2: {
      codec: 'uastc',
      uastcQuality: 2,
      zcmp: 18,
      oetf: 'linear',
    },
    requireMeshopt: true,
    defaultDropOrm: false,
    defaultPruneStaticAnim: false,
  },
  'studio-uastc-lossless': {
    name: 'studio-uastc-lossless',
    description:
      'High-quality UASTC (--uastc_quality 3 --zcmp 18) for all maps (sRGB for color, linear for data), full mipmaps, EXT_meshopt_compression, 2048px default (up to 4096px).',
    textureFormat: 'ktx2',
    defaultMaxSize: 2048,
    colorKtx2: {
      codec: 'uastc',
      uastcQuality: 3,
      zcmp: 18,
      oetf: 'srgb',
    },
    dataKtx2: {
      codec: 'uastc',
      uastcQuality: 3,
      zcmp: 18,
      oetf: 'linear',
    },
    requireMeshopt: true,
    defaultDropOrm: false,
    defaultPruneStaticAnim: false,
  },
  'demo-webp-exp': {
    name: 'demo-webp-exp',
    description:
      'Compact WebP texture encoding via sharp + EXT_texture_webp + EXT_meshopt_compression for ultra-small web demo payloads.',
    textureFormat: 'webp',
    defaultMaxSize: 1024,
    colorWebp: {
      quality: 82,
      effort: 6,
      lossless: false,
    },
    dataWebp: {
      quality: 92,
      effort: 6,
      lossless: false,
    },
    requireMeshopt: true,
    defaultDropOrm: false,
    defaultPruneStaticAnim: false,
  },
};

export const PRESET_NAMES = Object.keys(PACK_PRESETS) as PackPresetName[];

export function getPreset(name: string): PackPresetConfig {
  if (name.toLowerCase().includes('hdr')) {
    throw new Error(
      `Preset "${name}" is rejected: UASTC_HDR is strictly forbidden in Foundry 3D.`,
    );
  }
  const preset = PACK_PRESETS[name as PackPresetName];
  if (!preset) {
    throw new Error(
      `Unknown preset "${name}". Valid presets: ${PRESET_NAMES.join(', ')}.`,
    );
  }
  return preset;
}
