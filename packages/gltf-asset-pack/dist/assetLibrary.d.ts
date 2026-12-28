export type AssetCategory = 'base' | 'wearable' | 'tutor';
export type AssetTier = 'source' | 'desktop' | 'mobile' | 'shared';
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
    files: AssetFileEntry[];
    metadata?: Record<string, unknown>;
}
export interface SharedAssetCatalog {
    schemaVersion: '1.0.0';
    updatedAt: string;
    assets: Record<string, AssetLibraryEntry>;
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
    env?: Record<string, string | undefined>;
    tier?: AssetTier;
    verifyChecksum?: boolean;
    legacyFallbackPath?: string;
    onWarning?: (message: string) => void;
}
/**
 * Resolves the canonical shared asset library directory.
 * Precedence: explicitDir -> env.FOUNDRY_ASSETS_DIR -> <foundry-3d>/assets-library.
 */
export declare function resolveFoundryAssetsDir(explicitDir?: string, env?: Record<string, string | undefined>): string;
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
 * Looks up a canonical asset entry by ID from catalog.json.
 */
export declare function resolveAssetEntry(assetId: string, options?: {
    assetsDir?: string;
    env?: Record<string, string | undefined>;
}): AssetLibraryEntry;
/**
 * Resolves a specific role file for an asset, verifying file existence and SHA-256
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
