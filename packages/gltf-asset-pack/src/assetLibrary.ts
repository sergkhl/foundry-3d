import { createHash } from 'node:crypto';
import { createReadStream, existsSync, readFileSync, statSync } from 'node:fs';
import { basename, delimiter as PATH_DELIMITER, dirname, isAbsolute, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export type AssetCategory = 'base' | 'wearable' | 'tutor';
export type AssetTier = 'source' | 'desktop' | 'mobile' | 'shared';
export type AssetVisibility = 'public' | 'private';

export const LOCAL_ASSETS_CONFIG_FILENAME = '.foundry-assets.local.json';
export const DEFAULT_PUBLIC_ROOT_ID = 'foundry-public';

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
  assetsDirs?: readonly (string | AssetRootInput)[];
  env?: Record<string, string | undefined>;
  searchRoot?: string;
  includeDefault?: boolean;
  tier?: AssetTier;
  verifyChecksum?: boolean;
  legacyFallbackPath?: string;
  onWarning?: (message: string) => void;
}

interface ResolvedRootConfig {
  path: string;
  id?: string;
  visibility?: AssetVisibility;
  isDefaultWorkspace: boolean;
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
const VALID_VISIBILITIES: ReadonlySet<string> = new Set<AssetVisibility>([
  'public',
  'private',
]);

const ROOT_ALLOWED_KEYS = new Set([
  'schemaVersion',
  'updatedAt',
  'rootId',
  'visibility',
  'assets',
]);
const ENTRY_ALLOWED_KEYS = new Set([
  'id',
  'category',
  'version',
  'license',
  'description',
  'source',
  'r2Prefix',
  'visibility',
  'rootId',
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
const LOCAL_CONFIG_ALLOWED_KEYS = new Set(['roots', 'dirs', 'includeDefault']);
const LOCAL_ROOT_ALLOWED_KEYS = new Set(['id', 'path', 'visibility']);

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

function assertValidRootId(value: unknown, context: string): string {
  if (typeof value !== 'string' || !ASSET_ID_RE.test(value)) {
    throw new Error(`${context} must match ^[a-z0-9][a-z0-9-]*$`);
  }
  return value;
}

function assertValidVisibility(value: unknown, context: string): AssetVisibility {
  if (typeof value !== 'string' || !VALID_VISIBILITIES.has(value)) {
    throw new Error(`${context} must be "public" or "private"`);
  }
  return value as AssetVisibility;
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
  if (
    rel.length === 0 ||
    rel === '..' ||
    rel.startsWith('../') ||
    rel.startsWith('..\\') ||
    isAbsolute(rel)
  ) {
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

function defaultWorkspaceAssetsDir(): string {
  const moduleDir = dirname(fileURLToPath(import.meta.url));
  return resolve(moduleDir, '../../../assets-library');
}

function slugifyRootId(dirPath: string, fallbackIndex: number): string {
  const raw = basename(dirPath)
    .toLowerCase()
    .replace(/[^a-z0-9-]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .replace(/-{2,}/g, '-');
  if (raw.length > 0 && ASSET_ID_RE.test(raw)) {
    return raw;
  }
  return `root-${fallbackIndex}`;
}

function splitEnvDirs(raw: string, delimiter: string): string[] {
  return raw
    .split(delimiter)
    .map((part) => part.trim())
    .filter((part) => part.length > 0);
}

function parseLocalAssetsConfigFile(configPath: string): {
  configs: ResolvedRootConfig[];
  includeDefault: boolean;
} {
  const rawText = readFileSync(configPath, 'utf8');
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawText);
  } catch (err) {
    throw new Error(
      `Failed to parse JSON in "${configPath}": ${err instanceof Error ? err.message : String(err)}`,
    );
  }
  if (!isPlainObject(parsed)) {
    throw new Error(`Local assets config "${configPath}" must be a JSON object`);
  }
  assertAllowedKeys(parsed, LOCAL_CONFIG_ALLOWED_KEYS, configPath);

  const hasRoots = parsed.roots !== undefined;
  const hasDirs = parsed.dirs !== undefined;
  if (!hasRoots && !hasDirs) {
    throw new Error(`Local assets config "${configPath}" must define "roots" or "dirs"`);
  }
  if (hasRoots && hasDirs) {
    throw new Error(`Local assets config "${configPath}" must not define both "roots" and "dirs"`);
  }

  let includeDefault = false;
  if (parsed.includeDefault !== undefined) {
    if (typeof parsed.includeDefault !== 'boolean') {
      throw new Error(`${configPath}.includeDefault must be a boolean`);
    }
    includeDefault = parsed.includeDefault;
  }

  const baseDir = dirname(configPath);
  const defaultDir = defaultWorkspaceAssetsDir();
  const configs: ResolvedRootConfig[] = [];

  if (hasRoots) {
    if (!Array.isArray(parsed.roots) || parsed.roots.length === 0) {
      throw new Error(`${configPath}.roots must be a non-empty array`);
    }
    for (let i = 0; i < parsed.roots.length; i++) {
      const item = parsed.roots[i];
      const ctx = `${configPath}.roots[${i}]`;
      if (!isPlainObject(item)) {
        throw new Error(`${ctx} must be an object`);
      }
      assertAllowedKeys(item, LOCAL_ROOT_ALLOWED_KEYS, ctx);
      if (typeof item.path !== 'string' || item.path.trim().length === 0) {
        throw new Error(`${ctx}.path must be a non-empty string`);
      }
      const resolvedPath = resolve(baseDir, item.path.trim());
      const entry: ResolvedRootConfig = {
        path: resolvedPath,
        isDefaultWorkspace: resolvedPath === defaultDir,
      };
      if (item.id !== undefined) {
        entry.id = assertValidRootId(item.id, `${ctx}.id`);
      }
      if (item.visibility !== undefined) {
        entry.visibility = assertValidVisibility(item.visibility, `${ctx}.visibility`);
      }
      configs.push(entry);
    }
  } else {
    if (!Array.isArray(parsed.dirs) || parsed.dirs.length === 0) {
      throw new Error(`${configPath}.dirs must be a non-empty array`);
    }
    for (let i = 0; i < parsed.dirs.length; i++) {
      const item = parsed.dirs[i];
      if (typeof item !== 'string' || item.trim().length === 0) {
        throw new Error(`${configPath}.dirs[${i}] must be a non-empty string`);
      }
      const resolvedPath = resolve(baseDir, item.trim());
      configs.push({
        path: resolvedPath,
        isDefaultWorkspace: resolvedPath === defaultDir,
      });
    }
  }

  return { configs, includeDefault };
}

function deduplicateRootConfigs(configs: ResolvedRootConfig[]): ResolvedRootConfig[] {
  const byPath = new Map<string, ResolvedRootConfig>();
  const ordered: ResolvedRootConfig[] = [];
  for (const cfg of configs) {
    const existing = byPath.get(cfg.path);
    if (!existing) {
      const copy = { ...cfg };
      byPath.set(cfg.path, copy);
      ordered.push(copy);
    } else {
      // Fail-closed: if any reference marks the root private, keep it private.
      if (cfg.visibility === 'private') {
        existing.visibility = 'private';
      }
      if (existing.id === undefined && cfg.id !== undefined) {
        existing.id = cfg.id;
      }
    }
  }
  return ordered;
}

function normalizeRootInput(item: string | AssetRootInput, context: string): ResolvedRootConfig {
  const defaultDir = defaultWorkspaceAssetsDir();
  if (typeof item === 'string') {
    const trimmed = item.trim();
    if (!trimmed) {
      throw new Error(`${context} must be a non-empty path string`);
    }
    const resolvedPath = resolve(trimmed);
    return {
      path: resolvedPath,
      isDefaultWorkspace: resolvedPath === defaultDir,
    };
  }
  if (!isPlainObject(item)) {
    throw new Error(`${context} must be a path string or root config object`);
  }
  assertAllowedKeys(item as unknown as Record<string, unknown>, LOCAL_ROOT_ALLOWED_KEYS, context);
  if (typeof item.path !== 'string' || item.path.trim().length === 0) {
    throw new Error(`${context}.path must be a non-empty string`);
  }
  const resolvedPath = resolve(item.path.trim());
  const cfg: ResolvedRootConfig = {
    path: resolvedPath,
    isDefaultWorkspace: resolvedPath === defaultDir,
  };
  if (item.id !== undefined) {
    cfg.id = assertValidRootId(item.id, `${context}.id`);
  }
  if (item.visibility !== undefined) {
    cfg.visibility = assertValidVisibility(item.visibility, `${context}.visibility`);
  }
  return cfg;
}

function resolveAssetRootConfigs(options?: ResolveRootsOptions): ResolvedRootConfig[] {
  const defaultDir = defaultWorkspaceAssetsDir();
  const effectiveEnv = options?.env ?? process.env;
  const delimiter = options?.delimiter ?? PATH_DELIMITER;
  let includeDefault = options?.includeDefault === true;
  let configs: ResolvedRootConfig[] | null = null;

  if (options?.assetsDirs && options.assetsDirs.length > 0) {
    configs = options.assetsDirs.map((item, idx) =>
      normalizeRootInput(item, `assetsDirs[${idx}]`),
    );
  } else if (typeof options?.assetsDir === 'string' && options.assetsDir.trim().length > 0) {
    const resolvedPath = resolve(options.assetsDir.trim());
    configs = [
      {
        path: resolvedPath,
        isDefaultWorkspace: resolvedPath === defaultDir,
      },
    ];
  } else if (
    typeof effectiveEnv.FOUNDRY_ASSETS_DIRS === 'string' &&
    splitEnvDirs(effectiveEnv.FOUNDRY_ASSETS_DIRS, delimiter).length > 0
  ) {
    configs = splitEnvDirs(effectiveEnv.FOUNDRY_ASSETS_DIRS, delimiter).map((entry) => {
      const resolvedPath = resolve(entry);
      return {
        path: resolvedPath,
        isDefaultWorkspace: resolvedPath === defaultDir,
      };
    });
  } else if (
    typeof effectiveEnv.FOUNDRY_ASSETS_DIR === 'string' &&
    effectiveEnv.FOUNDRY_ASSETS_DIR.trim().length > 0
  ) {
    const resolvedPath = resolve(effectiveEnv.FOUNDRY_ASSETS_DIR.trim());
    configs = [
      {
        path: resolvedPath,
        isDefaultWorkspace: resolvedPath === defaultDir,
      },
    ];
  } else {
    const searchDir = resolve(options?.searchRoot ?? process.cwd());
    const localConfigPath = join(searchDir, LOCAL_ASSETS_CONFIG_FILENAME);
    if (existsSync(localConfigPath)) {
      const parsed = parseLocalAssetsConfigFile(localConfigPath);
      configs = parsed.configs;
      if (options?.includeDefault === undefined) {
        includeDefault = parsed.includeDefault;
      }
    }
  }

  if (!configs || configs.length === 0) {
    configs = [
      {
        path: defaultDir,
        id: DEFAULT_PUBLIC_ROOT_ID,
        visibility: 'public',
        isDefaultWorkspace: true,
      },
    ];
  } else if (includeDefault) {
    configs = [
      ...configs,
      {
        path: defaultDir,
        id: DEFAULT_PUBLIC_ROOT_ID,
        visibility: 'public',
        isDefaultWorkspace: true,
      },
    ];
  }

  return deduplicateRootConfigs(configs);
}

/**
 * Parses an optional `<rootId>:<assetId>` scoped asset reference.
 */
export function parseScopedAssetId(assetRef: string): { rootId?: string; assetId: string } {
  if (typeof assetRef !== 'string' || assetRef.length === 0) {
    throw new Error('Asset ID must be a non-empty string');
  }
  if (!assetRef.includes(':')) {
    return { assetId: assetRef };
  }
  const parts = assetRef.split(':');
  if (parts.length !== 2) {
    throw new Error(`Invalid scoped asset reference "${assetRef}"; expected "<rootId>:<assetId>"`);
  }
  const [rootId, assetId] = parts as [string, string];
  if (!ASSET_ID_RE.test(rootId) || !ASSET_ID_RE.test(assetId)) {
    throw new Error(
      `Invalid scoped asset reference "${assetRef}"; both rootId and assetId must match ^[a-z0-9][a-z0-9-]*$`,
    );
  }
  return { rootId, assetId };
}

/**
 * Resolves the canonical shared asset library directory.
 * Precedence: explicitDir -> first of env.FOUNDRY_ASSETS_DIRS -> env.FOUNDRY_ASSETS_DIR -> <foundry-3d>/assets-library.
 */
export function resolveFoundryAssetsDir(
  explicitDir?: string,
  env?: Record<string, string | undefined>,
): string {
  if (typeof explicitDir === 'string' && explicitDir.trim().length > 0) {
    return resolve(explicitDir.trim());
  }
  const effectiveEnv = env ?? process.env;
  if (typeof effectiveEnv.FOUNDRY_ASSETS_DIRS === 'string') {
    const dirs = splitEnvDirs(effectiveEnv.FOUNDRY_ASSETS_DIRS, PATH_DELIMITER);
    if (dirs.length > 0) {
      return resolve(dirs[0]!);
    }
  }
  const envDir = effectiveEnv.FOUNDRY_ASSETS_DIR;
  if (typeof envDir === 'string' && envDir.trim().length > 0) {
    return resolve(envDir.trim());
  }
  return defaultWorkspaceAssetsDir();
}

/**
 * Resolves the ordered stack of shared asset library directories.
 * Precedence: explicit assetsDirs/assetsDir -> env.FOUNDRY_ASSETS_DIRS -> env.FOUNDRY_ASSETS_DIR
 * -> optional .foundry-assets.local.json -> default <foundry-3d>/assets-library.
 */
export function resolveFoundryAssetsDirs(
  optionsOrDirs?: ResolveRootsOptions | readonly (string | AssetRootInput)[],
  env?: Record<string, string | undefined>,
): string[] {
  const options: ResolveRootsOptions = Array.isArray(optionsOrDirs)
    ? { assetsDirs: optionsOrDirs, env }
    : { ...(optionsOrDirs as ResolveRootsOptions | undefined), ...(env ? { env } : {}) };
  return resolveAssetRootConfigs(options).map((cfg) => cfg.path);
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

  let catalogRootId: string | undefined;
  if (raw.rootId !== undefined) {
    catalogRootId = assertValidRootId(raw.rootId, 'catalog.rootId');
  }

  let catalogVisibility: AssetVisibility | undefined;
  if (raw.visibility !== undefined) {
    catalogVisibility = assertValidVisibility(raw.visibility, 'catalog.visibility');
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

    let entryVisibility: AssetVisibility | undefined;
    if (entryRaw.visibility !== undefined) {
      entryVisibility = assertValidVisibility(entryRaw.visibility, `${entryContext}.visibility`);
    }

    let entryRootId: string | undefined;
    if (entryRaw.rootId !== undefined) {
      entryRootId = assertValidRootId(entryRaw.rootId, `${entryContext}.rootId`);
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
    if (entryVisibility !== undefined) {
      entry.visibility = entryVisibility;
    }
    if (entryRootId !== undefined) {
      entry.rootId = entryRootId;
    }
    if (entryRaw.metadata !== undefined) {
      entry.metadata = entryRaw.metadata;
    }

    validatedAssets[assetKey] = entry;
  }

  const catalog: SharedAssetCatalog = {
    schemaVersion: '1.0.0',
    updatedAt: raw.updatedAt,
    assets: validatedAssets,
  };
  if (catalogRootId !== undefined) {
    catalog.rootId = catalogRootId;
  }
  if (catalogVisibility !== undefined) {
    catalog.visibility = catalogVisibility;
  }
  return catalog;
}

function loadCatalogFromExactDir(dir: string): { catalogPath: string; catalog: SharedAssetCatalog } {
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
  return { catalogPath, catalog: validateCatalogShape(parsed) };
}

/**
 * Loads and validates catalog.json from the resolved shared assets directory.
 */
export function loadAssetCatalog(
  assetsDir?: string,
  env?: Record<string, string | undefined>,
): SharedAssetCatalog {
  const dir = resolveFoundryAssetsDir(assetsDir, env);
  return loadCatalogFromExactDir(dir).catalog;
}

/**
 * Loads and validates every configured asset catalog root in precedence order.
 */
export function loadAssetRoots(options?: ResolveRootsOptions): LoadedAssetRoot[] {
  const configs = resolveAssetRootConfigs(options);
  const usedRootIds = new Set<string>();
  const loaded: LoadedAssetRoot[] = [];

  for (let i = 0; i < configs.length; i++) {
    const cfg = configs[i]!;
    const { catalogPath, catalog } = loadCatalogFromExactDir(cfg.path);
    const explicitId = cfg.id ?? catalog.rootId;
    let rootId: string;
    if (explicitId !== undefined) {
      if (usedRootIds.has(explicitId)) {
        throw new Error(`Duplicate asset rootId "${explicitId}" across configured roots`);
      }
      rootId = explicitId;
    } else {
      const baseId = cfg.isDefaultWorkspace ? DEFAULT_PUBLIC_ROOT_ID : slugifyRootId(cfg.path, i);
      rootId = baseId;
      let suffix = 2;
      while (usedRootIds.has(rootId)) {
        rootId = `${baseId}-${suffix}`;
        suffix += 1;
      }
    }
    usedRootIds.add(rootId);

    const effectiveVisibility: AssetVisibility =
      cfg.visibility === 'private' || catalog.visibility === 'private' ? 'private' : 'public';

    loaded.push({
      rootId,
      assetsDir: cfg.path,
      catalogPath,
      visibility: effectiveVisibility,
      catalog,
    });
  }

  return loaded;
}

/**
 * Loads all configured roots and builds an ordered layered asset registry.
 * Earlier roots take precedence over later roots for unscoped asset IDs;
 * every asset is also addressable via `<rootId>:<assetId>`.
 */
export function loadLayeredCatalog(options?: ResolveRootsOptions): LayeredAssetCatalog {
  const roots = loadAssetRoots(options);
  const assets: Record<string, LayeredAssetEntry> = {};
  const scopedAssets: Record<string, LayeredAssetEntry> = {};

  for (const root of roots) {
    for (const [assetId, entry] of Object.entries(root.catalog.assets)) {
      const effectiveVisibility: AssetVisibility =
        root.visibility === 'private' || entry.visibility === 'private' ? 'private' : 'public';
      const scopedId = `${root.rootId}:${assetId}`;
      const layeredEntry: LayeredAssetEntry = {
        assetId,
        scopedId,
        rootId: root.rootId,
        assetsDir: root.assetsDir,
        visibility: effectiveVisibility,
        entry,
      };
      scopedAssets[scopedId] = layeredEntry;
      if (!(assetId in assets)) {
        assets[assetId] = layeredEntry;
      }
    }
  }

  return { roots, assets, scopedAssets };
}

function isLayeredAssetEntry(value: unknown): value is LayeredAssetEntry {
  return (
    isPlainObject(value) &&
    typeof value.assetId === 'string' &&
    typeof value.scopedId === 'string' &&
    isPlainObject(value.entry)
  );
}

function hasPrivateReferenceFile(files: readonly AssetFileEntry[] | undefined): string | null {
  if (!Array.isArray(files)) return null;
  for (const file of files) {
    if (typeof file?.path === 'string' && PRIVATE_TUTOR_REFERENCE_RE.test(file.path)) {
      return file.path;
    }
  }
  return null;
}

function extractRootVisibility(
  rootOrCatalog?: { visibility?: unknown; catalog?: { visibility?: unknown } },
): { isPrivate: boolean; invalidValue?: unknown } {
  if (!rootOrCatalog) return { isPrivate: false };
  const visCandidates: unknown[] = [];
  if ('visibility' in rootOrCatalog && rootOrCatalog.visibility !== undefined) {
    visCandidates.push(rootOrCatalog.visibility);
  }
  if (
    'catalog' in rootOrCatalog &&
    isPlainObject(rootOrCatalog.catalog) &&
    rootOrCatalog.catalog.visibility !== undefined
  ) {
    visCandidates.push(rootOrCatalog.catalog.visibility);
  }
  for (const vis of visCandidates) {
    if (vis === 'private') return { isPrivate: true };
    if (vis !== 'public') return { isPrivate: true, invalidValue: vis };
  }
  return { isPrivate: false };
}

/**
 * Returns true if an asset entry is private due to either its root/catalog visibility,
 * its own visibility field, or any private tutor reference file path.
 */
export function isPrivateAssetEntry(
  entry: AssetLibraryEntry | LayeredAssetEntry,
  rootOrCatalog?: { visibility?: AssetVisibility; catalog?: { visibility?: AssetVisibility } },
): boolean {
  const rootCheck = extractRootVisibility(rootOrCatalog);
  if (rootCheck.isPrivate) return true;

  if (isLayeredAssetEntry(entry)) {
    if (entry.visibility !== 'public') return true;
    if (entry.entry.visibility !== undefined && entry.entry.visibility !== 'public') return true;
    return hasPrivateReferenceFile(entry.entry.files) !== null;
  }

  if (entry.visibility !== undefined && entry.visibility !== 'public') return true;
  return hasPrivateReferenceFile(entry.files) !== null;
}

/**
 * Fail-closed privacy boundary check for a single asset entry.
 * Throws if the entry or its root/catalog is private or references `tutors/<id>/reference/`.
 */
export function assertPublicAssetEntry(
  entry: AssetLibraryEntry | LayeredAssetEntry,
  rootOrCatalog?: { visibility?: AssetVisibility; catalog?: { visibility?: AssetVisibility } },
  context?: string,
): void {
  const rawEntry = isLayeredAssetEntry(entry) ? entry.entry : entry;
  const label = context ?? (isLayeredAssetEntry(entry) ? entry.scopedId : rawEntry?.id ?? 'asset');

  if (!isPlainObject(rawEntry)) {
    throw new Error(`Privacy boundary violation (${label}): invalid asset entry object`);
  }

  const rootCheck = extractRootVisibility(rootOrCatalog);
  if (rootCheck.invalidValue !== undefined) {
    throw new Error(
      `Privacy boundary violation (${label}): invalid root/catalog visibility "${String(rootCheck.invalidValue)}"`,
    );
  }
  if (rootCheck.isPrivate) {
    throw new Error(
      `Privacy boundary violation (${label}): asset belongs to a private catalog root and cannot be published to a public library`,
    );
  }

  if (isLayeredAssetEntry(entry) && entry.visibility !== 'public') {
    throw new Error(
      `Privacy boundary violation (${label}): effective visibility is "${String(entry.visibility)}" and cannot be published to a public library`,
    );
  }

  if (rawEntry.visibility !== undefined && rawEntry.visibility !== 'public') {
    throw new Error(
      `Privacy boundary violation (${label}): entry visibility is "${String(rawEntry.visibility)}" and cannot be published to a public library`,
    );
  }

  const refPath = hasPrivateReferenceFile(rawEntry.files);
  if (refPath !== null) {
    throw new Error(
      `Privacy boundary violation (${label}): file "${refPath}" points inside private tutor reference media (tutors/<id>/reference/)`,
    );
  }
}

/**
 * Fail-closed privacy boundary check for a single catalog, loaded root, or layered multi-root catalog.
 * Throws if any root or entry is private or references `tutors/<id>/reference/`.
 */
export function assertPublicCatalog(
  catalogOrLayered: SharedAssetCatalog | LoadedAssetRoot | LayeredAssetCatalog,
  context = 'catalog',
): void {
  if (!isPlainObject(catalogOrLayered)) {
    throw new Error(`Privacy boundary violation (${context}): invalid catalog object`);
  }

  if (Array.isArray((catalogOrLayered as LayeredAssetCatalog).roots)) {
    const layered = catalogOrLayered as LayeredAssetCatalog;
    for (const root of layered.roots) {
      assertPublicCatalog(root, `${context}[${root.rootId}]`);
    }
    return;
  }

  if (
    'catalog' in catalogOrLayered &&
    isPlainObject((catalogOrLayered as LoadedAssetRoot).catalog)
  ) {
    const loadedRoot = catalogOrLayered as LoadedAssetRoot;
    const rootLabel = `${context}(${loadedRoot.rootId})`;
    if (loadedRoot.visibility !== 'public') {
      throw new Error(
        `Privacy boundary violation (${rootLabel}): root visibility is "${String(loadedRoot.visibility)}" and cannot be published to a public library`,
      );
    }
    assertPublicCatalog(loadedRoot.catalog, rootLabel);
    return;
  }

  const catalog = catalogOrLayered as SharedAssetCatalog;
  if (catalog.visibility !== undefined && catalog.visibility !== 'public') {
    throw new Error(
      `Privacy boundary violation (${context}): catalog visibility is "${String(catalog.visibility)}" and cannot be published to a public library`,
    );
  }
  if (!isPlainObject(catalog.assets)) {
    throw new Error(`Privacy boundary violation (${context}): catalog missing assets map`);
  }
  for (const [assetId, entry] of Object.entries(catalog.assets)) {
    assertPublicAssetEntry(entry, catalog, `${context}:${assetId}`);
  }
}

/**
 * Resolves a canonical or `<rootId>:<assetId>` scoped asset entry with full root metadata.
 */
export function resolveScopedAssetEntry(
  assetId: string,
  options?: ResolveAssetEntryOptions,
): LayeredAssetEntry {
  const { rootId, assetId: bareId } = parseScopedAssetId(assetId);
  const layered = loadLayeredCatalog(options);
  if (rootId !== undefined) {
    const matchedRoot = layered.roots.find((root) => root.rootId === rootId);
    if (!matchedRoot) {
      throw new Error(`Asset root "${rootId}" not found in configured shared asset roots`);
    }
    const scoped = layered.scopedAssets[`${rootId}:${bareId}`];
    if (!scoped) {
      throw new Error(`Asset "${bareId}" not found in shared asset root "${rootId}"`);
    }
    return scoped;
  }
  const entry = layered.assets[bareId];
  if (!entry) {
    throw new Error(`Asset "${bareId}" not found in shared asset catalog`);
  }
  return entry;
}

/**
 * Looks up a canonical or `<rootId>:<assetId>` asset entry from the configured catalog stack.
 */
export function resolveAssetEntry(
  assetId: string,
  options?: ResolveAssetEntryOptions,
): AssetLibraryEntry {
  return resolveScopedAssetEntry(assetId, options).entry;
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
 * Resolves a specific role file for an asset across one or more layered catalog roots,
 * supporting `<rootId>:<assetId>` scoped lookup and verifying file existence and SHA-256
 * checksum by default. Falls back to legacyFallbackPath (with an explicit deprecation
 * warning) only when the catalog, entry, role, or target file is missing.
 * Corrupted files and invalid catalogs always throw.
 */
export function resolveAssetFile(
  assetId: string,
  role: string,
  options?: ResolveAssetOptions,
): ResolvedAssetFile {
  const { rootId: requestedRootId, assetId: bareId } = parseScopedAssetId(assetId);
  const rootConfigs = resolveAssetRootConfigs(options);

  const missingCatalogPaths = rootConfigs
    .map((cfg) => join(cfg.path, 'catalog.json'))
    .filter((catalogPath) => !existsSync(catalogPath));

  if (missingCatalogPaths.length > 0) {
    const missingPath = missingCatalogPaths[0]!;
    const fallbackResult = tryLegacyFallback(
      assetId,
      role,
      `catalog not found at "${missingPath}"`,
      options,
    );
    if (fallbackResult) {
      return fallbackResult;
    }
    throw new Error(`Shared asset catalog not found at "${missingPath}"`);
  }

  const layered = loadLayeredCatalog(options);
  let matchedLayered: LayeredAssetEntry | undefined;

  if (requestedRootId !== undefined) {
    const matchedRoot = layered.roots.find((root) => root.rootId === requestedRootId);
    if (!matchedRoot) {
      const fallbackResult = tryLegacyFallback(
        assetId,
        role,
        `asset root "${requestedRootId}" not found`,
        options,
      );
      if (fallbackResult) {
        return fallbackResult;
      }
      throw new Error(`Asset root "${requestedRootId}" not found in configured shared asset roots`);
    }
    matchedLayered = layered.scopedAssets[`${requestedRootId}:${bareId}`];
  } else {
    matchedLayered = layered.assets[bareId];
  }

  if (!matchedLayered) {
    const fallbackResult = tryLegacyFallback(
      assetId,
      role,
      `asset "${assetId}" not registered in configured catalogs`,
      options,
    );
    if (fallbackResult) {
      return fallbackResult;
    }
    throw new Error(`Asset "${assetId}" not found in shared asset catalog`);
  }

  const { entry, assetsDir: rootDir, rootId, scopedId, visibility } = matchedLayered;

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

  const absolutePath = resolveSafeChildPath(rootDir, matchedFile.path);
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
    assetId: bareId,
    role,
    absolutePath,
    relativePath: matchedFile.path,
    sha256: matchedFile.sha256,
    sizeBytes: matchedFile.sizeBytes,
    tier: matchedFile.tier,
    verified: shouldVerify,
    usedLegacyFallback: false,
    rootId,
    scopedId,
    visibility,
    assetsDir: rootDir,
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
