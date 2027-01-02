export type AssetCategory = 'base' | 'wearable' | 'tutor';
export type AssetTier = 'source' | 'desktop' | 'mobile' | 'shared';
export type AssetVisibility = 'public' | 'private';
export declare const LOCAL_ASSETS_CONFIG_FILENAME = ".foundry-assets.local.json";
export declare const DEFAULT_PUBLIC_ROOT_ID = "foundry-public";
export interface AssetFileEntry {
    role: string;
    path: string;
    sha256: string;
    sizeBytes: number;
    tier?: AssetTier;
    optional?: boolean;
}
export interface AssetLibraryEntry {
    id: string;
    category: AssetCategory;
    version: string;
    license: string;
    description: string;
    source?: string;
    r2Prefix?: string;
    visibility?: AssetVisibility;
    rootId?: string;
    files: AssetFileEntry[];
    metadata?: Record<string, unknown>;
}
export interface SharedAssetCatalog {
    schemaVersion: '1.0.0';
    updatedAt: string;
    rootId?: string;
    visibility?: AssetVisibility;
    assets: Record<string, AssetLibraryEntry>;
}
export interface AssetRootInput {
    id?: string;
    path: string;
    visibility?: AssetVisibility;
}
export interface LocalAssetsConfig {
    roots?: AssetRootInput[];
    dirs?: string[];
    includeDefault?: boolean;
}
export interface ResolveRootsOptions {
    assetsDir?: string;
    assetsDirs?: readonly (string | AssetRootInput)[];
    env?: Record<string, string | undefined>;
    searchRoot?: string;
    includeDefault?: boolean;
    delimiter?: string;
}
export interface LoadedAssetRoot {
    rootId: string;
    assetsDir: string;
    catalogPath: string;
    visibility: AssetVisibility;
    catalog: SharedAssetCatalog;
}
export interface LayeredAssetEntry {
    assetId: string;
    scopedId: string;
    rootId: string;
    assetsDir: string;
    visibility: AssetVisibility;
    entry: AssetLibraryEntry;
}
export interface LayeredAssetCatalog {
    roots: LoadedAssetRoot[];
    assets: Record<string, LayeredAssetEntry>;
    scopedAssets: Record<string, LayeredAssetEntry>;
}
export interface ResolveAssetEntryOptions {
    assetsDir?: string;
    assetsDirs?: readonly (string | AssetRootInput)[];
    env?: Record<string, string | undefined>;
    searchRoot?: string;
    includeDefault?: boolean;
}
export interface ResolvedAssetFile {
    assetId: string;
    role: string;
    absolutePath: string;
    relativePath?: string;
    sha256?: string;
    sizeBytes?: number;
    tier?: AssetTier;
    verified: boolean;
    usedLegacyFallback: boolean;
    rootId?: string;
    scopedId?: string;
    visibility?: AssetVisibility;
    assetsDir?: string;
    entry?: AssetLibraryEntry;
    file?: AssetFileEntry;
}
export type CatalogVerificationIssueCode = 'missing_file' | 'size_mismatch' | 'sha256_mismatch' | 'invalid_path' | 'read_error';
export interface CatalogVerificationIssue {
    assetId: string;
    role: string;
    path: string;
    absolutePath: string;
    code: CatalogVerificationIssueCode;
    message: string;
    expectedSha256?: string;
    actualSha256?: string;
    expectedSizeBytes?: number;
    actualSizeBytes?: number;
}
export interface CatalogVerificationReport {
    ok: boolean;
    assetsDir: string;
    catalogPath: string;
    checkedFiles: number;
    skippedOptionalFiles: number;
    issues: CatalogVerificationIssue[];
}
export interface ResolveAssetOptions {
    assetsDir?: string;
    assetsDirs?: readonly (string | AssetRootInput)[];
    env?: Record<string, string | undefined>;
    searchRoot?: string;
    includeDefault?: boolean;
    tier?: AssetTier;
    verifyChecksum?: boolean;
    legacyFallbackPath?: string;
    onWarning?: (message: string) => void;
}
/**
 * Parses an optional `<rootId>:<assetId>` scoped asset reference.
 */
export declare function parseScopedAssetId(assetRef: string): {
    rootId?: string;
    assetId: string;
};
/**
 * Resolves the canonical shared asset library directory.
 * Precedence: explicitDir -> first of env.FOUNDRY_ASSETS_DIRS -> env.FOUNDRY_ASSETS_DIR -> <foundry-3d>/assets-library.
 */
export declare function resolveFoundryAssetsDir(explicitDir?: string, env?: Record<string, string | undefined>): string;
/**
 * Resolves the ordered stack of shared asset library directories.
 * Precedence: explicit assetsDirs/assetsDir -> env.FOUNDRY_ASSETS_DIRS -> env.FOUNDRY_ASSETS_DIR
 * -> optional .foundry-assets.local.json -> default <foundry-3d>/assets-library.
 */
export declare function resolveFoundryAssetsDirs(optionsOrDirs?: ResolveRootsOptions | readonly (string | AssetRootInput)[], env?: Record<string, string | undefined>): string[];
/**
 * Computes the lowercase hex SHA-256 digest of a file asynchronously via streaming.
 */
export declare function computeFileSha256(filePath: string): Promise<string>;
/**
 * Computes the lowercase hex SHA-256 digest of a file synchronously.
 */
export declare function computeFileSha256Sync(filePath: string): string;
/**
 * Validates raw parsed JSON against contracts/shared-asset-library.schema.json.
 */
export declare function validateCatalogShape(raw: unknown): SharedAssetCatalog;
/**
 * Loads and validates catalog.json from the resolved shared assets directory.
 */
export declare function loadAssetCatalog(assetsDir?: string, env?: Record<string, string | undefined>): SharedAssetCatalog;
/**
 * Loads and validates every configured asset catalog root in precedence order.
 */
export declare function loadAssetRoots(options?: ResolveRootsOptions): LoadedAssetRoot[];
/**
 * Loads all configured roots and builds an ordered layered asset registry.
 * Earlier roots take precedence over later roots for unscoped asset IDs;
 * every asset is also addressable via `<rootId>:<assetId>`.
 */
export declare function loadLayeredCatalog(options?: ResolveRootsOptions): LayeredAssetCatalog;
/**
 * Returns true if an asset entry is private due to either its root/catalog visibility,
 * its own visibility field, or any private tutor reference file path.
 */
export declare function isPrivateAssetEntry(entry: AssetLibraryEntry | LayeredAssetEntry, rootOrCatalog?: {
    visibility?: AssetVisibility;
    catalog?: {
        visibility?: AssetVisibility;
    };
}): boolean;
/**
 * Fail-closed privacy boundary check for a single asset entry.
 * Throws if the entry or its root/catalog is private or references `tutors/<id>/reference/`.
 */
export declare function assertPublicAssetEntry(entry: AssetLibraryEntry | LayeredAssetEntry, rootOrCatalog?: {
    visibility?: AssetVisibility;
    catalog?: {
        visibility?: AssetVisibility;
    };
}, context?: string): void;
/**
 * Fail-closed privacy boundary check for a single catalog, loaded root, or layered multi-root catalog.
 * Throws if any root or entry is private or references `tutors/<id>/reference/`.
 */
export declare function assertPublicCatalog(catalogOrLayered: SharedAssetCatalog | LoadedAssetRoot | LayeredAssetCatalog, context?: string): void;
/**
 * Resolves a canonical or `<rootId>:<assetId>` scoped asset entry with full root metadata.
 */
export declare function resolveScopedAssetEntry(assetId: string, options?: ResolveAssetEntryOptions): LayeredAssetEntry;
/**
 * Looks up a canonical or `<rootId>:<assetId>` asset entry from the configured catalog stack.
 */
export declare function resolveAssetEntry(assetId: string, options?: ResolveAssetEntryOptions): AssetLibraryEntry;
/**
 * Resolves a specific role file for an asset across one or more layered catalog roots,
 * supporting `<rootId>:<assetId>` scoped lookup and verifying file existence and SHA-256
 * checksum by default. Falls back to legacyFallbackPath (with an explicit deprecation
 * warning) only when the catalog, entry, role, or target file is missing.
 * Corrupted files and invalid catalogs always throw.
 */
export declare function resolveAssetFile(assetId: string, role: string, options?: ResolveAssetOptions): ResolvedAssetFile;
/**
 * Verifies that every file listed in catalog.json exists on disk and matches
 * its recorded sizeBytes and sha256 digest.
 */
export declare function verifyCatalogChecksums(assetsDir?: string, options?: {
    includeOptional?: boolean;
    env?: Record<string, string | undefined>;
}): CatalogVerificationReport;
