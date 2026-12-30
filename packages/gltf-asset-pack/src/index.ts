export {
  CHUNK_TYPE_BIN,
  CHUNK_TYPE_JSON,
  GLB_MAGIC,
  GLB_VERSION,
  parseGlb,
  writeGlb,
  type ParsedGlb,
} from './glb.ts';

export {
  extractVrmExtensions,
  inspectVrmExtensions,
  reattachVrmExtensions,
  VRM_CORE_EXTENSIONS,
  type NodeExtensionEntry,
  type VrmCoreExtensionName,
  type VrmExtensionInspection,
  type VrmExtensionSnapshot,
} from './vrmExtensions.ts';

export {
  assertNotUastcHdr,
  DFD_MODEL_ETC1S,
  DFD_MODEL_UASTC,
  DFD_MODEL_UASTC_HDR_4X4,
  DFD_MODEL_UASTC_HDR_6X6,
  DFD_PRIMARIES_BT709,
  DFD_PRIMARIES_UNSPECIFIED,
  DFD_TRANSFER_LINEAR,
  DFD_TRANSFER_SRGB,
  encodeKtx2WithToktx,
  KTX2_MAGIC_HEX,
  parseAndValidateKtx2,
  readKtx2ColorPrimaries,
  VK_FORMAT_ASTC_4X4_SFLOAT_BLOCK_EXT,
  VK_FORMAT_UNDEFINED,
  type AllowedKtx2Codec,
  type Ktx2EncodeSpec,
  type Ktx2HeaderInfo,
  type Ktx2ValidateOptions,
} from './ktx2.ts';

export {
  getPreset,
  PACK_PRESETS,
  PRESET_NAMES,
  type Ktx2SlotCodecConfig,
  type PackPresetConfig,
  type PackPresetName,
  type TextureRole,
  type WebpSlotCodecConfig,
} from './presets.ts';

export {
  pruneStaticAnimationChannels,
  type AnimPruneOptions,
  type AnimPruneReport,
  type PerAnimationPruneStats,
} from './animPrune.ts';

export {
  collectTextureUsage,
  getNodeIO,
  inferFallbackTextureRole,
  splitSharedColorDataTextures,
  STANDARD_TEXTURE_SLOTS,
  type MaterialTextureSlot,
  type TextureSlotUsage,
} from './io.ts';

export {
  packGlb,
  type PackedTextureSummary,
  type PackOptions,
  type PackResult,
  type ScalarOrmFallback,
} from './pack.ts';

export {
  verifyGlbBytes,
  verifyGlbFile,
  type SplitHeadMetrics,
  type TextureVerifyReport,
  type VerifyBudgetOptions,
  type VerifyReport,
} from './verify.ts';

export { runCli, type CliResult } from './cli.ts';

export {
  assertPublicAssetEntry,
  assertPublicCatalog,
  computeFileSha256,
  computeFileSha256Sync,
  DEFAULT_PUBLIC_ROOT_ID,
  isPrivateAssetEntry,
  loadAssetCatalog,
  loadAssetRoots,
  loadLayeredCatalog,
  LOCAL_ASSETS_CONFIG_FILENAME,
  parseScopedAssetId,
  resolveAssetEntry,
  resolveAssetFile,
  resolveFoundryAssetsDir,
  resolveFoundryAssetsDirs,
  resolveScopedAssetEntry,
  validateCatalogShape,
  verifyCatalogChecksums,
  type AssetCategory,
  type AssetFileEntry,
  type AssetLibraryEntry,
  type AssetRootInput,
  type AssetTier,
  type AssetVisibility,
  type CatalogVerificationIssue,
  type CatalogVerificationIssueCode,
  type CatalogVerificationReport,
  type LayeredAssetCatalog,
  type LayeredAssetEntry,
  type LoadedAssetRoot,
  type LocalAssetsConfig,
  type ResolveAssetEntryOptions,
  type ResolveAssetOptions,
  type ResolvedAssetFile,
  type ResolveRootsOptions,
  type SharedAssetCatalog,
} from './assetLibrary.ts';
