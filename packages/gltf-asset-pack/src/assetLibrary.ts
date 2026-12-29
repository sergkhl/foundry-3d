import { createHash } from 'node:crypto';
import { createReadStream, existsSync, readFileSync, statSync } from 'node:fs';
import { dirname, isAbsolute, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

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

export type CatalogVerificationIssueCode =
  | 'missing_file'
  | 'size_mismatch'
  | 'sha256_mismatch'
  | 'invalid_path'
  | 'read_error';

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

const ASSET_ID_RE = /^[a-z0-9][a-z0-9-]*$/;
const SEMVER_RE = /^[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$/;
const SHA256_RE = /^[0-9a-f]{64}$/;
const ISO_DATETIME_RE =
  /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$/;
// Matches Python's asset_library.py invariant: private tutor reference media is local-only.
const PRIVATE_TUTOR_REFERENCE_RE = /^tutors\/[^/]+\/reference(?:\/|$)/i;

const VALID_CATEGORIES: ReadonlySet<string> = new Set<AssetCategory>([
  'base',
  'wearable',
  'tutor',
]);
const VALID_TIERS: ReadonlySet<string> = new Set<AssetTier>([
  'source',
  'desktop',
  'mobile',
  'shared',
]);

const ROOT_ALLOWED_KEYS = new Set(['schemaVersion', 'updatedAt', 'assets']);
const ENTRY_ALLOWED_KEYS = new Set([
  'id',
  'category',
  'version',
  'license',
  'description',
  'source',
  'r2Prefix',
  'files',
  'metadata',
]);
const FILE_ALLOWED_KEYS = new Set([
  'role',
  'path',
  'sha256',
  'sizeBytes',
  'tier',
  'optional',
]);

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function assertAllowedKeys(
  obj: Record<string, unknown>,
  allowed: ReadonlySet<string>,
  context: string,
): void {
  for (const key of Object.keys(obj)) {
    if (!allowed.has(key)) {
      throw new Error(`Unexpected property "${key}" in ${context}`);
    }
  }
}

function assertRelativePosixPath(filePath: unknown, context: string): string {
  if (typeof filePath !== 'string' || filePath.length === 0) {
    throw new Error(`${context}.path must be a non-empty string`);
  }
  if (filePath.startsWith('/') || isAbsolute(filePath) || /^[A-Za-z]:/.test(filePath)) {
    throw new Error(`${context}.path must be a relative POSIX path, got "${filePath}"`);
  }
  if (filePath.includes('\\') || filePath.includes('\0') || /[\r\n]/.test(filePath)) {
    throw new Error(`${context}.path contains illegal path characters: "${filePath}"`);
  }
  const segments = filePath.split('/');
  for (const segment of segments) {
    if (segment.length === 0 || segment === '.' || segment === '..') {
      throw new Error(
        `${context}.path must not contain traversal or empty segments: "${filePath}"`,
      );
    }
  }
  if (PRIVATE_TUTOR_REFERENCE_RE.test(filePath)) {
    throw new Error(
      `${context}.path "${filePath}" points inside private tutor reference media (tutors/<id>/reference/) and cannot be cataloged`,
    );
  }
  return filePath;
}

function resolveSafeChildPath(baseDir: string, relativePosixPath: string): string {
  const normalizedBase = resolve(baseDir);
  const candidate = resolve(normalizedBase, relativePosixPath);
  const rel = relative(normalizedBase, candidate);
  if (rel.length === 0 || rel === '..' || rel.startsWith(`..${'/'.repeat(1)}`) || rel.startsWith('..\\') || isAbsolute(rel)) {
    throw new Error(
      `Resolved asset path "${relativePosixPath}" escapes assets directory "${normalizedBase}"`,
    );
  }
  const normalizedRel = rel.split('\\').join('/');
  if (PRIVATE_TUTOR_REFERENCE_RE.test(normalizedRel)) {
    throw new Error(
      `Resolved asset path "${relativePosixPath}" points inside private tutor reference media (tutors/<id>/reference/)`,
    );
  }
  return candidate;
}

/**
 * Resolves the canonical shared asset library directory.
 * Precedence: explicitDir -> env.FOUNDRY_ASSETS_DIR -> <foundry-3d>/assets-library.
 */
export function resolveFoundryAssetsDir(
  explicitDir?: string,
  env?: Record<string, string | undefined>,
): string {
  if (typeof explicitDir === 'string' && explicitDir.trim().length > 0) {
    return resolve(explicitDir.trim());
  }
  const effectiveEnv = env ?? process.env;
  const envDir = effectiveEnv.FOUNDRY_ASSETS_DIR;
  if (typeof envDir === 'string' && envDir.trim().length > 0) {
    return resolve(envDir.trim());
  }
  const moduleDir = dirname(fileURLToPath(import.meta.url));
  return resolve(moduleDir, '../../../assets-library');
}

/**
 * Computes the lowercase hex SHA-256 digest of a file asynchronously via streaming.
 */
export async function computeFileSha256(filePath: string): Promise<string> {
  return new Promise((resolvePromise, rejectPromise) => {
    const hash = createHash('sha256');
    const stream = createReadStream(filePath);
    stream.on('data', (chunk) => hash.update(chunk));
    stream.on('error', (err) => rejectPromise(err));
    stream.on('end', () => resolvePromise(hash.digest('hex')));
  });
}

/**
 * Computes the lowercase hex SHA-256 digest of a file synchronously.
 */
export function computeFileSha256Sync(filePath: string): string {
  const bytes = readFileSync(filePath);
  return createHash('sha256').update(bytes).digest('hex');
}

/**
 * Validates raw parsed JSON against contracts/shared-asset-library.schema.json.
 */
export function validateCatalogShape(raw: unknown): SharedAssetCatalog {
  if (!isPlainObject(raw)) {
    throw new Error('Asset catalog root must be a JSON object');
  }
  assertAllowedKeys(raw, ROOT_ALLOWED_KEYS, 'catalog root');

  if (raw.schemaVersion !== '1.0.0') {
    throw new Error(
      `Unsupported asset catalog schemaVersion "${String(raw.schemaVersion)}"; expected "1.0.0"`,
    );
  }

  if (
    typeof raw.updatedAt !== 'string' ||
    !ISO_DATETIME_RE.test(raw.updatedAt) ||
    Number.isNaN(Date.parse(raw.updatedAt))
  ) {
    throw new Error(
      `Invalid catalog updatedAt "${String(raw.updatedAt)}"; expected ISO 8601 date-time string`,
    );
  }

  if (!isPlainObject(raw.assets)) {
    throw new Error('Catalog "assets" field must be an object');
  }

  const validatedAssets: Record<string, AssetLibraryEntry> = {};

  for (const [assetKey, entryRaw] of Object.entries(raw.assets)) {
    if (!ASSET_ID_RE.test(assetKey)) {
      throw new Error(
        `Invalid asset key "${assetKey}"; must match ^[a-z0-9][a-z0-9-]*$`,
      );
    }
    const entryContext = `assets["${assetKey}"]`;
    if (!isPlainObject(entryRaw)) {
      throw new Error(`${entryContext} must be an object`);
    }
    assertAllowedKeys(entryRaw, ENTRY_ALLOWED_KEYS, entryContext);

    if (typeof entryRaw.id !== 'string' || !ASSET_ID_RE.test(entryRaw.id)) {
      throw new Error(`${entryContext}.id must match ^[a-z0-9][a-z0-9-]*$`);
    }
    if (entryRaw.id !== assetKey) {
      throw new Error(
        `${entryContext}.id "${entryRaw.id}" must match catalog key "${assetKey}"`,
      );
    }

    if (typeof entryRaw.category !== 'string' || !VALID_CATEGORIES.has(entryRaw.category)) {
      throw new Error(
        `${entryContext}.category must be one of "base", "wearable", "tutor"`,
      );
    }

    if (typeof entryRaw.version !== 'string' || !SEMVER_RE.test(entryRaw.version)) {
      throw new Error(`${entryContext}.version must be a valid semver string`);
    }

    if (typeof entryRaw.license !== 'string' || entryRaw.license.length === 0) {
      throw new Error(`${entryContext}.license must be a non-empty string`);
    }

    if (typeof entryRaw.description !== 'string' || entryRaw.description.length === 0) {
      throw new Error(`${entryContext}.description must be a non-empty string`);
    }

    if (entryRaw.source !== undefined && typeof entryRaw.source !== 'string') {
      throw new Error(`${entryContext}.source must be a string when present`);
    }

    if (entryRaw.r2Prefix !== undefined && typeof entryRaw.r2Prefix !== 'string') {
      throw new Error(`${entryContext}.r2Prefix must be a string when present`);
    }

    if (entryRaw.metadata !== undefined && !isPlainObject(entryRaw.metadata)) {
      throw new Error(`${entryContext}.metadata must be an object when present`);
    }

    if (!Array.isArray(entryRaw.files) || entryRaw.files.length === 0) {
      throw new Error(`${entryContext}.files must be a non-empty array`);
    }

    const validatedFiles: AssetFileEntry[] = [];
    for (let i = 0; i < entryRaw.files.length; i++) {
      const fileRaw = entryRaw.files[i];
      const fileContext = `${entryContext}.files[${i}]`;
      if (!isPlainObject(fileRaw)) {
        throw new Error(`${fileContext} must be an object`);
      }
      assertAllowedKeys(fileRaw, FILE_ALLOWED_KEYS, fileContext);

      if (typeof fileRaw.role !== 'string' || fileRaw.role.length === 0) {
        throw new Error(`${fileContext}.role must be a non-empty string`);
      }

      const relPath = assertRelativePosixPath(fileRaw.path, fileContext);

      if (typeof fileRaw.sha256 !== 'string' || !SHA256_RE.test(fileRaw.sha256)) {
        throw new Error(
          `${fileContext}.sha256 must be a 64-character lowercase hex digest`,
        );
      }

      if (
        typeof fileRaw.sizeBytes !== 'number' ||
        !Number.isInteger(fileRaw.sizeBytes) ||
        fileRaw.sizeBytes < 0
      ) {
        throw new Error(`${fileContext}.sizeBytes must be a non-negative integer`);
      }

      if (
        fileRaw.tier !== undefined &&
        (typeof fileRaw.tier !== 'string' || !VALID_TIERS.has(fileRaw.tier))
      ) {
        throw new Error(
          `${fileContext}.tier must be one of "source", "desktop", "mobile", "shared"`,
        );
      }

      if (fileRaw.optional !== undefined && typeof fileRaw.optional !== 'boolean') {
        throw new Error(`${fileContext}.optional must be a boolean when present`);
      }

      const fileEntry: AssetFileEntry = {
        role: fileRaw.role,
        path: relPath,
        sha256: fileRaw.sha256,
        sizeBytes: fileRaw.sizeBytes,
      };
      if (fileRaw.tier !== undefined) {
        fileEntry.tier = fileRaw.tier as AssetTier;
      }
      if (fileRaw.optional !== undefined) {
        fileEntry.optional = fileRaw.optional;
      }
      validatedFiles.push(fileEntry);
    }

    const entry: AssetLibraryEntry = {
      id: entryRaw.id,
      category: entryRaw.category as AssetCategory,
      version: entryRaw.version,
      license: entryRaw.license,
      description: entryRaw.description,
      files: validatedFiles,
    };
    if (entryRaw.source !== undefined) {
      entry.source = entryRaw.source;
    }
    if (entryRaw.r2Prefix !== undefined) {
      entry.r2Prefix = entryRaw.r2Prefix;
    }
    if (entryRaw.metadata !== undefined) {
      entry.metadata = entryRaw.metadata;
    }

    validatedAssets[assetKey] = entry;
  }

  return {
    schemaVersion: '1.0.0',
    updatedAt: raw.updatedAt,
    assets: validatedAssets,
  };
}

/**
 * Loads and validates catalog.json from the resolved shared assets directory.
 */
export function loadAssetCatalog(
  assetsDir?: string,
  env?: Record<string, string | undefined>,
): SharedAssetCatalog {
  const dir = resolveFoundryAssetsDir(assetsDir, env);
  const catalogPath = join(dir, 'catalog.json');
  if (!existsSync(catalogPath)) {
    throw new Error(`Shared asset catalog not found at "${catalogPath}"`);
  }
  const rawText = readFileSync(catalogPath, 'utf8');
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawText);
  } catch (err) {
    throw new Error(
      `Failed to parse JSON in "${catalogPath}": ${err instanceof Error ? err.message : String(err)}`,
    );
  }
  return validateCatalogShape(parsed);
}

/**
 * Looks up a canonical asset entry by ID from catalog.json.
 */
export function resolveAssetEntry(
  assetId: string,
  options?: { assetsDir?: string; env?: Record<string, string | undefined> },
): AssetLibraryEntry {
  const catalog = loadAssetCatalog(options?.assetsDir, options?.env);
  const entry = catalog.assets[assetId];
  if (!entry) {
    throw new Error(`Asset "${assetId}" not found in shared asset catalog`);
  }
  return entry;
}

function tryLegacyFallback(
  assetId: string,
  role: string,
  reason: string,
  options?: ResolveAssetOptions,
  entry?: AssetLibraryEntry,
  file?: AssetFileEntry,
): ResolvedAssetFile | null {
  const fallback = options?.legacyFallbackPath;
  if (!fallback) {
    return null;
  }
  const resolvedFallback = resolve(fallback);
  if (!existsSync(resolvedFallback)) {
    return null;
  }
  const warning =
    `[foundry-3d/assetLibrary] DEPRECATED legacy fallback used for "${assetId}" ` +
    `(role="${role}"): ${reason}. Falling back to "${resolvedFallback}". ` +
    `Run sync_shared_assets.py to populate assets-library/.`;
  if (options?.onWarning) {
    options.onWarning(warning);
  } else {
    console.warn(warning);
  }
  return {
    assetId,
    role,
    absolutePath: resolvedFallback,
    verified: false,
    usedLegacyFallback: true,
    entry,
    file,
  };
}

/**
 * Resolves a specific role file for an asset, verifying file existence and SHA-256
 * checksum by default. Falls back to legacyFallbackPath (with an explicit deprecation
 * warning) only when the catalog, entry, role, or target file is missing.
 * Corrupted files and invalid catalogs always throw.
 */
export function resolveAssetFile(
  assetId: string,
  role: string,
  options?: ResolveAssetOptions,
): ResolvedAssetFile {
  const dir = resolveFoundryAssetsDir(options?.assetsDir, options?.env);
  const catalogPath = join(dir, 'catalog.json');

  if (!existsSync(catalogPath)) {
    const fallbackResult = tryLegacyFallback(
      assetId,
      role,
      `catalog not found at "${catalogPath}"`,
      options,
    );
    if (fallbackResult) {
      return fallbackResult;
    }
    throw new Error(`Shared asset catalog not found at "${catalogPath}"`);
  }

  const catalog = loadAssetCatalog(dir, options?.env);
  const entry = catalog.assets[assetId];
  if (!entry) {
    const fallbackResult = tryLegacyFallback(
      assetId,
      role,
      `asset "${assetId}" not registered in "${catalogPath}"`,
      options,
    );
    if (fallbackResult) {
      return fallbackResult;
    }
    throw new Error(`Asset "${assetId}" not found in shared asset catalog`);
  }

  const matchedFile = entry.files.find(
    (f) => f.role === role && (options?.tier === undefined || f.tier === options.tier),
  );
  if (!matchedFile) {
    const tierDesc = options?.tier ? ` and tier="${options.tier}"` : '';
    const fallbackResult = tryLegacyFallback(
      assetId,
      role,
      `no file matching role="${role}"${tierDesc} for asset "${assetId}"`,
      options,
      entry,
    );
    if (fallbackResult) {
      return fallbackResult;
    }
    throw new Error(
      `No file matching role="${role}"${tierDesc} found for asset "${assetId}"`,
    );
  }

  const absolutePath = resolveSafeChildPath(dir, matchedFile.path);
  if (!existsSync(absolutePath)) {
    const fallbackResult = tryLegacyFallback(
      assetId,
      role,
      `file missing at "${absolutePath}"`,
      options,
      entry,
      matchedFile,
    );
    if (fallbackResult) {
      return fallbackResult;
    }
    throw new Error(
      `Asset file missing for "${assetId}" (role="${role}") at "${absolutePath}"`,
    );
  }

  const shouldVerify = options?.verifyChecksum !== false;
  if (shouldVerify) {
    const actualSize = statSync(absolutePath).size;
    if (actualSize !== matchedFile.sizeBytes) {
      throw new Error(
        `Size mismatch for "${assetId}" (role="${role}") at "${absolutePath}": ` +
          `expected ${matchedFile.sizeBytes} bytes, got ${actualSize} bytes`,
      );
    }
    const actualSha256 = computeFileSha256Sync(absolutePath);
    if (actualSha256 !== matchedFile.sha256) {
      throw new Error(
        `SHA-256 checksum mismatch for "${assetId}" (role="${role}") at "${absolutePath}": ` +
          `expected ${matchedFile.sha256}, got ${actualSha256}`,
      );
    }
  }

  return {
    assetId,
    role,
    absolutePath,
    relativePath: matchedFile.path,
    sha256: matchedFile.sha256,
    sizeBytes: matchedFile.sizeBytes,
    tier: matchedFile.tier,
    verified: shouldVerify,
    usedLegacyFallback: false,
    entry,
    file: matchedFile,
  };
}

/**
 * Verifies that every file listed in catalog.json exists on disk and matches
 * its recorded sizeBytes and sha256 digest.
 */
export function verifyCatalogChecksums(
  assetsDir?: string,
  options?: { includeOptional?: boolean; env?: Record<string, string | undefined> },
): CatalogVerificationReport {
  const dir = resolveFoundryAssetsDir(assetsDir, options?.env);
  const catalogPath = join(dir, 'catalog.json');
  const catalog = loadAssetCatalog(dir, options?.env);

  const includeOptional = options?.includeOptional === true;
  const issues: CatalogVerificationIssue[] = [];
  let checkedFiles = 0;
  let skippedOptionalFiles = 0;

  for (const [assetId, entry] of Object.entries(catalog.assets)) {
    for (const file of entry.files) {
      let absolutePath: string;
      try {
        absolutePath = resolveSafeChildPath(dir, file.path);
      } catch (err) {
        issues.push({
          assetId,
          role: file.role,
          path: file.path,
          absolutePath: resolve(dir, file.path),
          code: 'invalid_path',
          message: err instanceof Error ? err.message : String(err),
        });
        continue;
      }

      const exists = existsSync(absolutePath);
      if (!exists) {
        if (file.optional === true && !includeOptional) {
          skippedOptionalFiles += 1;
          continue;
        }
        issues.push({
          assetId,
          role: file.role,
          path: file.path,
          absolutePath,
          code: 'missing_file',
          message: `Missing file "${file.path}" for asset "${assetId}" (role="${file.role}")`,
          expectedSha256: file.sha256,
          expectedSizeBytes: file.sizeBytes,
        });
        checkedFiles += 1;
        continue;
      }

      checkedFiles += 1;
      try {
        const actualSize = statSync(absolutePath).size;
        if (actualSize !== file.sizeBytes) {
          issues.push({
            assetId,
            role: file.role,
            path: file.path,
            absolutePath,
            code: 'size_mismatch',
            message: `Size mismatch for "${file.path}": expected ${file.sizeBytes}, got ${actualSize}`,
            expectedSizeBytes: file.sizeBytes,
            actualSizeBytes: actualSize,
          });
        }
        const actualSha256 = computeFileSha256Sync(absolutePath);
        if (actualSha256 !== file.sha256) {
          issues.push({
            assetId,
            role: file.role,
            path: file.path,
            absolutePath,
            code: 'sha256_mismatch',
            message: `SHA-256 mismatch for "${file.path}": expected ${file.sha256}, got ${actualSha256}`,
            expectedSha256: file.sha256,
            actualSha256,
          });
        }
      } catch (err) {
        issues.push({
          assetId,
          role: file.role,
          path: file.path,
          absolutePath,
          code: 'read_error',
          message: err instanceof Error ? err.message : String(err),
        });
      }
    }
  }

  return {
    ok: issues.length === 0,
    assetsDir: dir,
    catalogPath,
    checkedFiles,
    skippedOptionalFiles,
    issues,
  };
}
