import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { delimiter, dirname, join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { afterEach, describe, expect, it } from 'vitest';
import {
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
  type SharedAssetCatalog,
} from '../index.ts';

const REPO_ROOT = resolve(import.meta.dirname, '../../../..');

const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
  const dir = mkdtempSync(join(tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

function sha256Of(content: string | Buffer): string {
  return createHash('sha256').update(content).digest('hex');
}

function writeFixtureFile(rootDir: string, relPath: string, content: string | Buffer): {
  absPath: string;
  sha256: string;
  sizeBytes: number;
} {
  const absPath = join(rootDir, relPath);
  mkdirSync(dirname(absPath), { recursive: true });
  const buf = typeof content === 'string' ? Buffer.from(content, 'utf8') : content;
  writeFileSync(absPath, buf);
  return {
    absPath,
    sha256: sha256Of(buf),
    sizeBytes: buf.byteLength,
  };
}

function buildValidCatalog(fixtureRoot: string): {
  catalog: SharedAssetCatalog;
  rigFile: ReturnType<typeof writeFixtureFile>;
  mobileFile: ReturnType<typeof writeFixtureFile>;
} {
  const rigFile = writeFixtureFile(
    fixtureRoot,
    'bases/protagonist-human/rig.glb',
    'fake-glb-rig-payload-01',
  );
  const mobileFile = writeFixtureFile(
    fixtureRoot,
    'bases/protagonist-human/mobile.glb',
    'fake-mobile-glb-payload-01',
  );

  const catalog: SharedAssetCatalog = {
    schemaVersion: '1.0.0',
    updatedAt: '2026-12-26T09:00:00Z',
    assets: {
      'protagonist-human': {
        id: 'protagonist-human',
        category: 'base',
        version: '1.0.0',
        license: 'CC0-1.0',
        description: 'Canonical protagonist human base rig.',
        source: 'local-blender-bake',
        r2Prefix: 'assets-library/bases/protagonist-human',
        files: [
          {
            role: 'rig_glb',
            path: 'bases/protagonist-human/rig.glb',
            sha256: rigFile.sha256,
            sizeBytes: rigFile.sizeBytes,
            tier: 'source',
          },
          {
            role: 'mobile_glb',
            path: 'bases/protagonist-human/mobile.glb',
            sha256: mobileFile.sha256,
            sizeBytes: mobileFile.sizeBytes,
            tier: 'mobile',
          },
          {
            role: 'sculpt_bin',
            path: 'bases/protagonist-human/optional_sculpt.bin',
            sha256: sha256Of('not-downloaded-yet'),
            sizeBytes: 18,
            tier: 'shared',
            optional: true,
          },
        ],
        metadata: {
          rigStandard: 'humanoid-rig-v1',
        },
      },
    },
  };

  writeFileSync(join(fixtureRoot, 'catalog.json'), JSON.stringify(catalog, null, 2));
  return { catalog, rigFile, mobileFile };
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) {
      rmSync(dir, { recursive: true, force: true });
    }
  }
});

describe('assetLibrary directory resolution and hashing', () => {
  it('resolves explicitDir -> env.FOUNDRY_ASSETS_DIR -> default repo assets-library', () => {
    expect(
      resolveFoundryAssetsDir('/tmp/custom-assets', { FOUNDRY_ASSETS_DIR: '/tmp/env-assets' }),
    ).toBe(resolve('/tmp/custom-assets'));

    expect(
      resolveFoundryAssetsDir(undefined, { FOUNDRY_ASSETS_DIR: '/tmp/env-assets' }),
    ).toBe(resolve('/tmp/env-assets'));

    expect(resolveFoundryAssetsDir(undefined, {})).toBe(
      resolve(REPO_ROOT, 'assets-library'),
    );
  });

  it('computes identical sync and async SHA-256 digests', async () => {
    const dir = makeTempDir('foundry-hash-');
    const file = writeFixtureFile(dir, 'sample.bin', Buffer.from([1, 2, 3, 4, 5, 255]));
    expect(computeFileSha256Sync(file.absPath)).toBe(file.sha256);
    await expect(computeFileSha256(file.absPath)).resolves.toBe(file.sha256);
  });
});

describe('validateCatalogShape', () => {
  it('accepts a valid catalog shape matching shared-asset-library.schema.json', () => {
    const dir = makeTempDir('foundry-valid-');
    const { catalog } = buildValidCatalog(dir);
    const validated = validateCatalogShape(catalog);
    expect(validated.schemaVersion).toBe('1.0.0');
    expect(Object.keys(validated.assets)).toEqual(['protagonist-human']);
  });

  it('rejects path traversal (".."), absolute paths, and backslashes', () => {
    const badPaths = [
      '../etc/passwd',
      'bases/../../secret.glb',
      '/abs/path/rig.glb',
      'bases\\protagonist-human\\rig.glb',
      'bases/./rig.glb',
      'bases//rig.glb',
      'bases/rig/',
    ];

    for (const badPath of badPaths) {
      expect(() =>
        validateCatalogShape({
          schemaVersion: '1.0.0',
          updatedAt: '2026-12-26T09:00:00Z',
          assets: {
            'test-asset': {
              id: 'test-asset',
              category: 'base',
              version: '1.0.0',
              license: 'MIT',
              description: 'Test asset',
              files: [
                {
                  role: 'rig_glb',
                  path: badPath,
                  sha256: 'a'.repeat(64),
                  sizeBytes: 10,
                },
              ],
            },
          },
        }),
      ).toThrow();
    }
  });

  it('rejects private tutor reference media paths (tutors/<id>/reference/...)', () => {
    const forbiddenPaths = [
      'tutors/realistic-female/reference/foo.jpg',
      'tutors/realistic-female/reference/nested/front.png',
      'tutors/realistic-female/reference',
      'Tutors/realistic-female/Reference/foo.jpg',
    ];

    for (const badPath of forbiddenPaths) {
      expect(() =>
        validateCatalogShape({
          schemaVersion: '1.0.0',
          updatedAt: '2026-12-26T09:00:00Z',
          assets: {
            'realistic-female': {
              id: 'realistic-female',
              category: 'tutor',
              version: '1.0.0',
              license: 'Proprietary',
              description: 'Tutor bust',
              files: [
                {
                  role: 'reference_image',
                  path: badPath,
                  sha256: 'a'.repeat(64),
                  sizeBytes: 128,
                },
              ],
            },
          },
        }),
      ).toThrow(/reference/i);
    }

    // Non-reference tutor assets remain valid.
    const valid = validateCatalogShape({
      schemaVersion: '1.0.0',
      updatedAt: '2026-12-26T09:00:00Z',
      assets: {
        'realistic-female': {
          id: 'realistic-female',
          category: 'tutor',
          version: '1.0.0',
          license: 'MIT',
          description: 'Tutor bust',
          files: [
            {
              role: 'bust_glb',
              path: 'tutors/realistic-female/realistic_female.glb',
              sha256: 'b'.repeat(64),
              sizeBytes: 512,
            },
            {
              role: 'notes',
              path: 'tutors/realistic-female/reference-notes.json',
              sha256: 'c'.repeat(64),
              sizeBytes: 64,
            },
          ],
        },
      },
    });
    expect(valid.assets['realistic-female']?.files).toHaveLength(2);
  });

  it('rejects invalid sha256, mismatched asset id, unknown fields, and empty files', () => {
    const baseAsset = {
      id: 'test-asset',
      category: 'wearable',
      version: '1.0.0',
      license: 'MIT',
      description: 'Test wearable',
      files: [
        {
          role: 'desktop_glb',
          path: 'wearables/test-asset/desktop.glb',
          sha256: '0'.repeat(64),
          sizeBytes: 128,
        },
      ],
    };

    expect(() =>
      validateCatalogShape({
        schemaVersion: '2.0.0',
        updatedAt: '2026-12-26T09:00:00Z',
        assets: { 'test-asset': baseAsset },
      }),
    ).toThrow(/schemaVersion/);

    expect(() =>
      validateCatalogShape({
        schemaVersion: '1.0.0',
        updatedAt: '2026-12-26T09:00:00Z',
        assets: {
          'test-asset': {
            ...baseAsset,
            files: [{ ...baseAsset.files[0], sha256: 'NOT-HEX' }],
          },
        },
      }),
    ).toThrow(/sha256/);

    expect(() =>
      validateCatalogShape({
        schemaVersion: '1.0.0',
        updatedAt: '2026-12-26T09:00:00Z',
        assets: {
          'different-key': baseAsset,
        },
      }),
    ).toThrow(/match catalog key/);

    expect(() =>
      validateCatalogShape({
        schemaVersion: '1.0.0',
        updatedAt: '2026-12-26T09:00:00Z',
        extraRootKey: true,
        assets: { 'test-asset': baseAsset },
      }),
    ).toThrow(/Unexpected property/);

    expect(() =>
      validateCatalogShape({
        schemaVersion: '1.0.0',
        updatedAt: '2026-12-26T09:00:00Z',
        assets: {
          'test-asset': { ...baseAsset, files: [] },
        },
      }),
    ).toThrow(/non-empty array/);
  });
});

describe('catalog loading, resolution, checksum verification, and legacy fallback', () => {
  it('loads catalog, resolves asset entry and files with SHA-256 verification and tier filtering', () => {
    const dir = makeTempDir('foundry-resolve-');
    const { rigFile, mobileFile } = buildValidCatalog(dir);

    const catalog = loadAssetCatalog(dir);
    expect(catalog.assets['protagonist-human']?.category).toBe('base');

    const entry = resolveAssetEntry('protagonist-human', { assetsDir: dir });
    expect(entry.version).toBe('1.0.0');

    const resolvedRig = resolveAssetFile('protagonist-human', 'rig_glb', {
      assetsDir: dir,
      tier: 'source',
    });
    expect(resolvedRig.absolutePath).toBe(rigFile.absPath);
    expect(resolvedRig.verified).toBe(true);
    expect(resolvedRig.usedLegacyFallback).toBe(false);
    expect(resolvedRig.sha256).toBe(rigFile.sha256);

    const resolvedMobile = resolveAssetFile('protagonist-human', 'mobile_glb', {
      assetsDir: dir,
      tier: 'mobile',
    });
    expect(resolvedMobile.absolutePath).toBe(mobileFile.absPath);
    expect(resolvedMobile.tier).toBe('mobile');

    expect(() =>
      resolveAssetFile('protagonist-human', 'mobile_glb', {
        assetsDir: dir,
        tier: 'desktop',
      }),
    ).toThrow(/tier="desktop"/);
  });

  it('rejects corrupted files when checksum verification is enabled', () => {
    const dir = makeTempDir('foundry-corrupt-');
    const { rigFile } = buildValidCatalog(dir);
    const legacyDir = makeTempDir('foundry-legacy-corrupt-');
    const legacyFile = writeFixtureFile(legacyDir, 'legacy.glb', 'legacy-bytes');

    // Same length as original ('fake-glb-rig-payload-01' = 23 bytes) to specifically test SHA-256 mismatch
    writeFileSync(rigFile.absPath, 'fake-glb-rig-payload-XX', 'utf8');

    const warnings: string[] = [];
    expect(() =>
      resolveAssetFile('protagonist-human', 'rig_glb', {
        assetsDir: dir,
        legacyFallbackPath: legacyFile.absPath,
        onWarning: (msg) => warnings.push(msg),
      }),
    ).toThrow(/SHA-256 checksum mismatch/);
    expect(warnings).toHaveLength(0);

    // Explicitly disabling checksum verification succeeds without checking digest
    const unverified = resolveAssetFile('protagonist-human', 'rig_glb', {
      assetsDir: dir,
      verifyChecksum: false,
    });
    expect(unverified.verified).toBe(false);
  });

  it('emits an explicit deprecation warning when using legacyFallbackPath for a missing file or catalog', () => {
    const dir = makeTempDir('foundry-fallback-');
    buildValidCatalog(dir);
    const legacyDir = makeTempDir('foundry-legacy-');
    const legacyFile = writeFixtureFile(legacyDir, 'sculpt.bin', 'legacy-sculpt-data');

    const warnings: string[] = [];
    const resolved = resolveAssetFile('protagonist-human', 'sculpt_bin', {
      assetsDir: dir,
      legacyFallbackPath: legacyFile.absPath,
      onWarning: (msg) => warnings.push(msg),
    });

    expect(resolved.usedLegacyFallback).toBe(true);
    expect(resolved.verified).toBe(false);
    expect(resolved.absolutePath).toBe(legacyFile.absPath);
    expect(warnings).toHaveLength(1);
    expect(warnings[0]).toContain('DEPRECATED');
    expect(warnings[0]).toContain('protagonist-human');
    expect(warnings[0]).toContain('sculpt_bin');

    // Missing catalog entirely also falls back with warning
    const emptyDir = makeTempDir('foundry-empty-');
    const catalogWarnings: string[] = [];
    const fromMissingCatalog = resolveAssetFile('neko-scholar', 'rig_glb', {
      assetsDir: emptyDir,
      legacyFallbackPath: legacyFile.absPath,
      onWarning: (msg) => catalogWarnings.push(msg),
    });
    expect(fromMissingCatalog.usedLegacyFallback).toBe(true);
    expect(catalogWarnings).toHaveLength(1);
    expect(catalogWarnings[0]).toContain('DEPRECATED');
  });

  it('verifies catalog checksums, skips missing optional files by default, and flags issues', () => {
    const dir = makeTempDir('foundry-verify-');
    const { rigFile } = buildValidCatalog(dir);

    const okReport = verifyCatalogChecksums(dir);
    expect(okReport.ok).toBe(true);
    expect(okReport.checkedFiles).toBe(2);
    expect(okReport.skippedOptionalFiles).toBe(1);
    expect(okReport.issues).toHaveLength(0);

    const strictReport = verifyCatalogChecksums(dir, { includeOptional: true });
    expect(strictReport.ok).toBe(false);
    expect(strictReport.checkedFiles).toBe(3);
    expect(strictReport.skippedOptionalFiles).toBe(0);
    expect(strictReport.issues).toHaveLength(1);
    expect(strictReport.issues[0]?.code).toBe('missing_file');

    // Corrupt rig file (different length and different hash)
    writeFileSync(rigFile.absPath, 'corrupted', 'utf8');
    const corruptReport = verifyCatalogChecksums(dir);
    expect(corruptReport.ok).toBe(false);
    const codes = corruptReport.issues.map((i) => i.code);
    expect(codes).toContain('size_mismatch');
    expect(codes).toContain('sha256_mismatch');
  });
});

describe('contract schema sanity checks', () => {
  it('avatar-recipe.schema.json enforces single-version 1.0.0, canonical archetype/hairstyles, preserves all 11 proportions, and defines bounded bodyBones', () => {
    const schema = JSON.parse(
      readFileSync(resolve(REPO_ROOT, 'contracts/avatar-recipe.schema.json'), 'utf8'),
    );

    expect(schema.properties.schemaVersion).toEqual({
      type: 'string',
      const: '1.0.0',
    });
    expect(schema.properties.baseArchetype.const).toBe('hero_tripo_p2');
    expect(schema.properties.wearables.properties.hair.enum).toEqual([
      'hair_swept_part',
      'hair_textured_crop',
      'hair_feathered_layers',
      'hair_bound_knot',
      'hair_curly_crown',
      'hair_coily_locs',
    ]);
    expect(schema.properties.bodyType).toMatchObject({
      type: 'string',
      enum: ['masculine', 'feminine'],
      default: 'masculine',
    });
    expect(schema.properties.wearables.properties.tops).toMatchObject({
      type: ['string', 'null'],
      default: null,
    });
    expect(schema.properties.wearables.properties.bottoms).toMatchObject({
      type: ['string', 'null'],
      default: null,
    });
    expect(schema.properties.wearables.properties.suit).toMatchObject({
      type: ['string', 'null'],
      default: null,
    });
    expect(schema.properties.wearables.properties.visorOpacity).toMatchObject({
      type: 'number',
      minimum: 0.15,
      maximum: 0.95,
      default: 0.25,
    });
    expect(schema.properties.wearables.properties.hairMode).toMatchObject({
      type: 'string',
      enum: ['tuck', 'hide'],
      default: 'tuck',
    });

    const propKeys = Object.keys(schema.properties.proportions.properties);
    for (const existingKey of [
      'cartoon01',
      'heightM',
      'gender',
      'age',
      'muscle',
      'weight',
      'headScale',
      'eyeScale',
      'jawWidth',
      'noseBridge',
      'browHeight',
    ]) {
      expect(propKeys).toContain(existingKey);
    }

    const bodyBones = schema.properties.proportions.properties.bodyBones;
    expect(bodyBones.type).toBe('object');
    expect(bodyBones.additionalProperties).toBe(false);
    expect(bodyBones.properties).toEqual({
      shoulderWidth: { type: 'number', minimum: 0.82, maximum: 1.22, default: 1.0 },
      waistWidth: { type: 'number', minimum: 0.78, maximum: 1.25, default: 1.0 },
      hipWidth: { type: 'number', minimum: 0.82, maximum: 1.25, default: 1.0 },
      torsoLength: { type: 'number', minimum: 0.88, maximum: 1.14, default: 1.0 },
      legLength: { type: 'number', minimum: 0.88, maximum: 1.14, default: 1.0 },
      armLength: { type: 'number', minimum: 0.88, maximum: 1.14, default: 1.0 },
      limbThickness: { type: 'number', minimum: 0.82, maximum: 1.24, default: 1.0 },
    });
  });

  it('shared-asset-library.schema.json enforces draft 2020-12 and catalog structure', () => {
    const schema = JSON.parse(
      readFileSync(resolve(REPO_ROOT, 'contracts/shared-asset-library.schema.json'), 'utf8'),
    );
    expect(schema.$schema).toBe('https://json-schema.org/draft/2020-12/schema');
    expect(schema.additionalProperties).toBe(false);
    expect(schema.required).toEqual(['schemaVersion', 'updatedAt', 'assets']);
    expect(schema.properties.schemaVersion.const).toBe('1.0.0');
    expect(schema.properties.rootId.pattern).toBe('^[a-z0-9][a-z0-9-]*$');
    expect(schema.properties.visibility).toMatchObject({
      type: 'string',
      enum: ['public', 'private'],
      default: 'public',
    });
    expect(schema.$defs.AssetEntry.properties.rootId.pattern).toBe('^[a-z0-9][a-z0-9-]*$');
    expect(schema.$defs.AssetEntry.properties.visibility).toMatchObject({
      type: 'string',
      enum: ['public', 'private'],
      default: 'public',
    });
    expect(schema.$defs.AssetEntry.properties.category.enum).toEqual([
      'base',
      'wearable',
      'tutor',
    ]);
    expect(schema.$defs.AssetFileEntry.properties.tier.enum).toEqual([
      'source',
      'desktop',
      'mobile',
      'shared',
    ]);
    expect(schema.$defs.AssetFileEntry.properties.sha256.pattern).toBe('^[0-9a-f]{64}$');

    const pathRegex = new RegExp(schema.$defs.AssetFileEntry.properties.path.pattern);
    expect(pathRegex.test('bases/protagonist-human/rig.glb')).toBe(true);
    expect(pathRegex.test('tutors/realistic-female/realistic_female.glb')).toBe(true);
    expect(pathRegex.test('/abs/path.glb')).toBe(false);
    expect(pathRegex.test('../escape.glb')).toBe(false);
    expect(pathRegex.test('bases/../escape.glb')).toBe(false);
    expect(pathRegex.test('bases\\windows.glb')).toBe(false);
  });

  it('tutor-bust.schema.json enforces Split-Head 52-morph and VRAM budget invariants', () => {
    const schema = JSON.parse(
      readFileSync(resolve(REPO_ROOT, 'contracts/tutor-bust.schema.json'), 'utf8'),
    );
    expect(schema.$schema).toBe('https://json-schema.org/draft/2020-12/schema');
    expect(schema.additionalProperties).toBe(false);
    expect(schema.properties.schemaVersion.const).toBe('1.0.0');
    expect(schema.properties.style.enum).toEqual(['stylized', 'realistic']);

    const geom = schema.properties.geometry.properties;
    expect(geom.headVertices.maximum).toBe(7000);
    expect(geom.morphTargetCount.const).toBe(52);
    expect(geom.morphVramMiB.maximum).toBe(5.8);
    expect(geom.glbSizeMB.maximum).toBe(6.0);
    expect(geom.sceneVramBudgetMB.maximum).toBe(22.0);
    expect(geom.bodyBustMorphs.const).toBe(0);

    expect(schema.properties.rig.properties.standard.const).toBe('humanoid-rig-v1-bust');
    expect(schema.properties.rig.properties.bones.minItems).toBe(4);
    expect(schema.properties.materials.properties.skinShader.enum).toEqual([
      'avatar',
      'realistic-skin',
      'pbr',
    ]);
    expect(schema.properties.privacyZone.enum).toEqual(['local_only', 'public_asset']);
  });

  it('contracts/check-contracts.mjs Wave 2 validators verify visorOpacity/hairMode, 1-GLB goggles, explorer-helmet, and hatTuck hair fixtures', async () => {
    interface CheckContractsModule {
      validateWave2RecipeSchema: (schema: unknown, label?: string) => void;
      validateForeheadGogglesEntry: (entry: unknown, label?: string) => { wave2: boolean; glbCount: number };
      validateExplorerHelmetEntry: (entry: unknown, label?: string) => { glbCount: number };
      validateWave2WearableGlb: (kind: string, gltf: unknown, label?: string) => Record<string, unknown>;
    }
    const modUrl = pathToFileURL(resolve(REPO_ROOT, 'contracts/check-contracts.mjs')).href;
    const mod = (await import(modUrl)) as CheckContractsModule;

    // 1. Recipe schema Wave 2 fields
    const recipeSchema = JSON.parse(
      readFileSync(resolve(REPO_ROOT, 'contracts/avatar-recipe.schema.json'), 'utf8'),
    ) as Record<string, unknown>;
    expect(() => mod.validateWave2RecipeSchema(recipeSchema)).not.toThrow();

    const badRecipeSchema = structuredClone(recipeSchema) as {
      properties: { wearables: { properties: { visorOpacity: { minimum: number }; hairMode: { enum: string[] } } } };
    };
    badRecipeSchema.properties.wearables.properties.visorOpacity.minimum = 0.0;
    expect(() => mod.validateWave2RecipeSchema(badRecipeSchema)).toThrow(/visorOpacity/);

    const badHairModeSchema = structuredClone(recipeSchema) as {
      properties: { wearables: { properties: { hairMode: { enum: string[] } } } };
    };
    badHairModeSchema.properties.wearables.properties.hairMode.enum = ['tuck'];
    expect(() => mod.validateWave2RecipeSchema(badHairModeSchema)).toThrow(/hairMode/);

    // 2. Forehead goggles Wave 1 pass-through vs Wave 2 1-GLB checks
    const wave1Goggles = {
      id: 'forehead-goggles',
      metadata: { mount: 'rigid', socket: 'Socket_Head' },
      files: [
        { role: 'goggles_glb', path: 'wearables/forehead-goggles/forehead_goggles_desktop.glb', tier: 'desktop' },
        { role: 'fit_swept_part_glb', path: 'wearables/forehead-goggles/fits/swept_part/forehead_goggles_desktop.glb', tier: 'desktop' },
      ],
    };
    expect(mod.validateForeheadGogglesEntry(wave1Goggles)).toEqual({ wave2: false, glbCount: 0 });

    const wave2Goggles = {
      id: 'forehead-goggles',
      metadata: { mount: 'rigid', socket: 'Socket_Head', positioning: 'socket_plus_hair_clearance' },
      files: [
        { role: 'goggles_glb', path: 'wearables/forehead-goggles/forehead_goggles_desktop.glb', tier: 'desktop' },
        { role: 'goggles_glb', path: 'wearables/forehead-goggles/forehead_goggles_mobile.glb', tier: 'mobile' },
      ],
    };
    expect(mod.validateForeheadGogglesEntry(wave2Goggles)).toEqual({ wave2: true, glbCount: 2 });

    const wave2GogglesWithFits = {
      ...wave2Goggles,
      files: [
        ...wave2Goggles.files,
        { role: 'fit_swept_part_glb', path: 'wearables/forehead-goggles/fits/swept_part/forehead_goggles_desktop.glb', tier: 'desktop' },
      ],
    };
    expect(() => mod.validateForeheadGogglesEntry(wave2GogglesWithFits)).toThrow(/fits\/\*/);

    const wave2GogglesTooMany = {
      ...wave2Goggles,
      files: [
        ...wave2Goggles.files,
        { role: 'goggles_glb', path: 'wearables/forehead-goggles/forehead_goggles_extra.glb', tier: 'desktop' },
      ],
    };
    expect(() => mod.validateForeheadGogglesEntry(wave2GogglesTooMany)).toThrow(/at most 2/);

    // 3. Explorer helmet metadata & GLB checks
    const validHelmetEntry = {
      id: 'explorer-helmet',
      metadata: {
        mount: 'rigid',
        socket: 'Socket_Head',
        hairModes: ['tuck', 'hide'],
        visor: { minOpacity: 0.15, maxOpacity: 0.95 },
      },
      files: [
        { role: 'helmet_glb', path: 'wearables/explorer-helmet/explorer_helmet_desktop.glb', tier: 'desktop' },
        { role: 'helmet_glb', path: 'wearables/explorer-helmet/explorer_helmet_mobile.glb', tier: 'mobile' },
      ],
    };
    expect(mod.validateExplorerHelmetEntry(validHelmetEntry)).toEqual({ glbCount: 2 });
    expect(() =>
      mod.validateExplorerHelmetEntry({
        ...validHelmetEntry,
        metadata: { ...validHelmetEntry.metadata, visor: { minOpacity: 0.2, maxOpacity: 0.95 } },
      }),
    ).toThrow(/minOpacity/);

    const validHelmetTwoMeshGltf = {
      nodes: [
        { name: 'Explorer_Helmet', children: [1, 2], extras: { mount: 'rigid', socket: 'Socket_Head' } },
        { name: 'Helmet_Shell', mesh: 0 },
        { name: 'Helmet_Visor', mesh: 1 },
      ],
      meshes: [
        { name: 'Helmet_Shell', primitives: [{ attributes: { POSITION: 0 } }] },
        { name: 'Helmet_Visor', primitives: [{ attributes: { POSITION: 1 } }] },
      ],
    };
    expect(mod.validateWave2WearableGlb('explorer-helmet', validHelmetTwoMeshGltf)).toMatchObject({
      socket: 'Socket_Head',
      shellPrimitives: 1,
      visorPrimitives: 1,
    });

    const validHelmetTwoPrimGltf = {
      nodes: [{ name: 'Explorer_Helmet', mesh: 0, extras: { mount: 'rigid', socket: 'Socket_Head' } }],
      materials: [{ name: 'Helmet_Shell' }, { name: 'Helmet_Visor' }],
      meshes: [
        {
          name: 'Explorer_Helmet',
          primitives: [
            { attributes: { POSITION: 0 }, material: 0 },
            { attributes: { POSITION: 1 }, material: 1 },
          ],
        },
      ],
    };
    expect(mod.validateWave2WearableGlb('explorer-helmet', validHelmetTwoPrimGltf)).toMatchObject({
      socket: 'Socket_Head',
      shellPrimitives: 1,
      visorPrimitives: 1,
    });

    const singlePrimCheatHelmet = {
      nodes: [{ name: 'Explorer_Helmet', mesh: 0, extras: { mount: 'rigid', socket: 'Socket_Head' } }],
      materials: [{ name: 'Helmet_Visor' }],
      meshes: [{ name: 'Helmet_Shell', primitives: [{ attributes: { POSITION: 0 }, material: 0 }] }],
    };
    expect(() => mod.validateWave2WearableGlb('explorer-helmet', singlePrimCheatHelmet)).toThrow(/distinct/);

    const skinnedHelmet = { ...validHelmetTwoMeshGltf, skins: [{ joints: [0] }] };
    expect(() => mod.validateWave2WearableGlb('explorer-helmet', skinnedHelmet)).toThrow(/0 skins/);

    const wrongSocketHelmet = {
      ...validHelmetTwoMeshGltf,
      nodes: [
        { name: 'Explorer_Helmet', children: [1, 2], extras: { mount: 'rigid', socket: 'Socket_Forehead' } },
        { name: 'Helmet_Shell', mesh: 0 },
        { name: 'Helmet_Visor', mesh: 1 },
      ],
    };
    expect(() => mod.validateWave2WearableGlb('explorer-helmet', wrongSocketHelmet)).toThrow(/Socket_Head/);

    // 4. Wave 2 Geometry Nodes hair GLB checks
    const validWave2HairGltf = {
      scenes: [{ name: 'SweptPart', nodes: [0, 2] }],
      nodes: [
        { name: 'head', children: [1] },
        { name: 'Hair_Back_01' },
        { name: 'Body_Hair', mesh: 0, skin: 0 },
      ],
      skins: [{ joints: [0, 1] }],
      meshes: [
        {
          name: 'Body_Hair',
          extras: { targetNames: ['hatTuck'], clearance: { foreheadOffsetM: [0, 0.012, 0.018] } },
          primitives: [
            {
              attributes: { POSITION: 0, NORMAL: 1, _PROXY_NORMAL: 2 },
              targets: [{ POSITION: 3 }],
            },
          ],
        },
      ],
      extensionsUsed: ['VRMC_springBone', 'VRMC_springBone_limit'],
      extensions: {
        VRMC_springBone: {
          specVersion: '1.0',
          springs: [
            {
              name: 'Hair_Back',
              joints: [
                {
                  node: 1,
                  extensions: {
                    VRMC_springBone_limit: {
                      specVersion: '1.0',
                      limit: { cone: { angle: 0.4, rotation: [0, 0, 0, 1] } },
                    },
                  },
                },
              ],
            },
          ],
        },
      },
    };
    expect(mod.validateWave2WearableGlb('protagonist-hair', validWave2HairGltf)).toMatchObject({
      springBoneLimitCount: 1,
      totalSkinJoints: 2,
      foreheadOffsetM: [0, 0.012, 0.018],
    });

    // Clearance on scene.extras.foundryHair also passes
    const sceneClearanceHair = structuredClone(validWave2HairGltf) as Record<string, unknown>;
    ((sceneClearanceHair.meshes as Array<{ extras: Record<string, unknown> }>)[0]!.extras) = {
      targetNames: ['hatTuck'],
    };
    ((sceneClearanceHair.scenes as Array<Record<string, unknown>>)[0]!.extras) = {
      foundryHair: { foreheadOffsetM: [0, 0.01, 0.02] },
    };
    expect(mod.validateWave2WearableGlb('protagonist-hair', sceneClearanceHair)).toMatchObject({
      foreheadOffsetM: [0, 0.01, 0.02],
    });

    // Reject non-POSITION-only hatTuck morph
    const nonPosHair = structuredClone(validWave2HairGltf) as {
      meshes: Array<{ primitives: Array<{ targets: Array<Record<string, number>> }> }>;
    };
    nonPosHair.meshes[0]!.primitives[0]!.targets[0] = { POSITION: 3, NORMAL: 4 };
    expect(() => mod.validateWave2WearableGlb('protagonist-hair', nonPosHair)).toThrow(/POSITION-only/);

    // Reject > 30 skin joints
    const tooManyJointsHair = structuredClone(validWave2HairGltf) as {
      skins: Array<{ joints: number[] }>;
    };
    tooManyJointsHair.skins[0]!.joints = Array.from({ length: 31 }, (_, i) => i);
    expect(() => mod.validateWave2WearableGlb('protagonist-hair', tooManyJointsHair)).toThrow(/31 exceeds limit 30/);

    // Reject missing clearance.foreheadOffsetM
    const noClearanceHair = structuredClone(validWave2HairGltf) as {
      meshes: Array<{ extras: Record<string, unknown> }>;
    };
    noClearanceHair.meshes[0]!.extras = { targetNames: ['hatTuck'] };
    expect(() => mod.validateWave2WearableGlb('protagonist-hair', noClearanceHair)).toThrow(/foreheadOffsetM/);
  });

  it('contracts/check-contracts.mjs validates public privacy boundary and base landmarks/GLB/F3DT vertex-count parity', async () => {
    interface CheckContractsParityModule {
      validatePublicCatalogBoundary: (catalog: unknown, label?: string) => void;
      validateBaseVertexCountParity: (input: {
        landmarks?: Record<string, unknown> | null;
        glbByTier?: Record<string, unknown>;
        f3dtByTier?: Record<string, unknown>;
        scalpCapGlb?: unknown;
        label?: string;
      }) => Record<string, unknown>;
    }
    const modUrl = pathToFileURL(resolve(REPO_ROOT, 'contracts/check-contracts.mjs')).href;
    const mod = (await import(modUrl)) as CheckContractsParityModule;

    expect(() =>
      mod.validatePublicCatalogBoundary({
        schemaVersion: '1.0.0',
        visibility: 'private',
        assets: {},
      }),
    ).toThrow(/visibility "private"/);

    expect(() =>
      mod.validatePublicCatalogBoundary({
        schemaVersion: '1.0.0',
        assets: {
          'secret-asset': {
            id: 'secret-asset',
            visibility: 'private',
            files: [],
          },
        },
      }),
    ).toThrow(/visibility "private"/);

    expect(() =>
      mod.validatePublicCatalogBoundary({
        schemaVersion: '1.0.0',
        assets: {
          'demo-tutor': {
            id: 'demo-tutor',
            files: [{ path: 'tutors/demo-tutor/reference/raw.png' }],
          },
        },
      }),
    ).toThrow(/private path/);

    const makeGlb = (headVerts: number, bodyVerts: number) => ({
      accessors: [{ count: headVerts }, { count: bodyVerts }],
      meshes: [
        { name: 'Head', primitives: [{ attributes: { POSITION: 0 } }] },
        { name: 'Body', primitives: [{ attributes: { POSITION: 1 } }] },
      ],
    });
    const makeScalp = (verts: number) => ({
      accessors: [{ count: verts }],
      meshes: [{ name: 'Scalp_Cap', primitives: [{ attributes: { POSITION: 0 } }] }],
    });
    const makeF3dt = (headVerts: number, bodyVerts: number) => ({
      meshes: { Head: { vertexCount: headVerts }, Body: { vertexCount: bodyVerts } },
    });

    const matchingLandmarks = {
      headVertexCount: 5426,
      bodyVertexCount: 13061,
      scalpVertexCount: 3249,
      vertexCountsByTier: {
        desktop: { Head: 5426, Body: 13061 },
        mobile: { Head: 5426, Body: 6535 },
      },
    };
    expect(() =>
      mod.validateBaseVertexCountParity({
        landmarks: matchingLandmarks,
        glbByTier: {
          desktop: makeGlb(5426, 13061),
          mobile: makeGlb(5426, 6535),
        },
        f3dtByTier: {
          desktop: makeF3dt(5426, 13061),
          mobile: makeF3dt(5426, 6535),
        },
        scalpCapGlb: makeScalp(3249),
        label: 'protagonist-human',
      }),
    ).not.toThrow();

    // Catch mobile 8445 vs 6535 landmarks drift
    const driftedLandmarks = structuredClone(matchingLandmarks);
    driftedLandmarks.vertexCountsByTier.mobile.Body = 8445;
    expect(() =>
      mod.validateBaseVertexCountParity({
        landmarks: driftedLandmarks,
        glbByTier: {
          desktop: makeGlb(5426, 13061),
          mobile: makeGlb(5426, 6535),
        },
        f3dtByTier: {
          desktop: makeF3dt(5426, 13061),
          mobile: makeF3dt(5426, 6535),
        },
        scalpCapGlb: makeScalp(3249),
        label: 'protagonist-human',
      }),
    ).toThrow(/8445.*6535/);

    // Catch F3DT vs GLB vertex-count mismatch
    expect(() =>
      mod.validateBaseVertexCountParity({
        landmarks: matchingLandmarks,
        glbByTier: { mobile: makeGlb(5426, 6535) },
        f3dtByTier: { mobile: makeF3dt(5426, 8445) },
        label: 'protagonist-human',
      }),
    ).toThrow(/GLB \(6535\) and F3DT \(8445\)/);
  });
});

function buildRootCatalog(
  rootDir: string,
  options: {
    rootId?: string;
    visibility?: 'public' | 'private';
    assets: Array<{
      id: string;
      payload: string;
      visibility?: 'public' | 'private';
      entryRootId?: string;
    }>;
  },
): SharedAssetCatalog {
  const assets: SharedAssetCatalog['assets'] = {};
  for (const spec of options.assets) {
    const file = writeFixtureFile(rootDir, `bases/${spec.id}/rig.glb`, spec.payload);
    assets[spec.id] = {
      id: spec.id,
      category: 'base',
      version: '1.0.0',
      license: 'CC-BY-4.0',
      description: `Fixture asset ${spec.id}`,
      ...(spec.visibility ? { visibility: spec.visibility } : {}),
      ...(spec.entryRootId ? { rootId: spec.entryRootId } : {}),
      files: [
        {
          role: 'rig_glb',
          path: `bases/${spec.id}/rig.glb`,
          sha256: file.sha256,
          sizeBytes: file.sizeBytes,
          tier: 'desktop',
        },
      ],
    };
  }
  const catalog: SharedAssetCatalog = {
    schemaVersion: '1.0.0',
    updatedAt: '2026-12-30T00:00:00Z',
    ...(options.rootId ? { rootId: options.rootId } : {}),
    ...(options.visibility ? { visibility: options.visibility } : {}),
    assets,
  };
  writeFileSync(join(rootDir, 'catalog.json'), JSON.stringify(catalog, null, 2));
  return catalog;
}

describe('multi-root layered asset registry and fail-closed privacy boundary', () => {
  it('resolves ordered roots via explicit assetsDirs, FOUNDRY_ASSETS_DIRS, FOUNDRY_ASSETS_DIR, and .foundry-assets.local.json', () => {
    const dirA = makeTempDir('foundry-root-a-');
    const dirB = makeTempDir('foundry-root-b-');
    const workspace = makeTempDir('foundry-workspace-');

    expect(
      resolveFoundryAssetsDirs({
        assetsDirs: [dirA, dirB],
        env: { FOUNDRY_ASSETS_DIRS: '/ignored/x:/ignored/y' },
      }),
    ).toEqual([resolve(dirA), resolve(dirB)]);

    expect(
      resolveFoundryAssetsDirs({
        env: { FOUNDRY_ASSETS_DIRS: `${dirA}${delimiter}${dirB}${delimiter}` },
      }),
    ).toEqual([resolve(dirA), resolve(dirB)]);

    expect(
      resolveFoundryAssetsDirs({
        env: { FOUNDRY_ASSETS_DIRS: `${dirA};${dirB}` },
        delimiter: ';',
      }),
    ).toEqual([resolve(dirA), resolve(dirB)]);

    expect(
      resolveFoundryAssetsDirs({
        env: { FOUNDRY_ASSETS_DIR: dirB },
      }),
    ).toEqual([resolve(dirB)]);

    // .foundry-assets.local.json supports both { roots } and { dirs } formats
    writeFileSync(
      join(workspace, LOCAL_ASSETS_CONFIG_FILENAME),
      JSON.stringify({
        roots: [
          { id: 'private-vault', path: dirA, visibility: 'private' },
          { id: 'public-mirror', path: dirB, visibility: 'public' },
        ],
      }),
    );
    expect(resolveFoundryAssetsDirs({ env: {}, searchRoot: workspace })).toEqual([
      resolve(dirA),
      resolve(dirB),
    ]);

    writeFileSync(
      join(workspace, LOCAL_ASSETS_CONFIG_FILENAME),
      JSON.stringify({ dirs: [dirB, dirA], includeDefault: true }),
    );
    expect(resolveFoundryAssetsDirs({ env: {}, searchRoot: workspace })).toEqual([
      resolve(dirB),
      resolve(dirA),
      resolve(REPO_ROOT, 'assets-library'),
    ]);

    // Default fallback when no env or local config exists
    const cleanWorkspace = makeTempDir('foundry-clean-ws-');
    expect(resolveFoundryAssetsDirs({ env: {}, searchRoot: cleanWorkspace })).toEqual([
      resolve(REPO_ROOT, 'assets-library'),
    ]);
  });

  it('supports layered precedence, <rootId>:<assetId> scoped lookup, and multi-root file resolution', () => {
    const privateDir = makeTempDir('foundry-priv-');
    const publicDir = makeTempDir('foundry-pub-');
    const workspace = makeTempDir('foundry-ws-');

    buildRootCatalog(privateDir, {
      rootId: 'studio-vault',
      visibility: 'private',
      assets: [
        { id: 'shared-hero', payload: 'private-override-payload' },
        { id: 'vault-only', payload: 'vault-only-payload' },
      ],
    });
    buildRootCatalog(publicDir, {
      rootId: 'foundry-mirror',
      visibility: 'public',
      assets: [
        { id: 'shared-hero', payload: 'public-base-payload' },
        { id: 'public-only', payload: 'public-only-payload' },
      ],
    });

    writeFileSync(
      join(workspace, LOCAL_ASSETS_CONFIG_FILENAME),
      JSON.stringify({
        roots: [
          { id: 'studio-vault', path: privateDir, visibility: 'private' },
          { id: 'foundry-mirror', path: publicDir, visibility: 'public' },
        ],
      }),
    );

    const roots = loadAssetRoots({ env: {}, searchRoot: workspace });
    expect(roots.map((r) => [r.rootId, r.visibility])).toEqual([
      ['studio-vault', 'private'],
      ['foundry-mirror', 'public'],
    ]);

    const layered = loadLayeredCatalog({ env: {}, searchRoot: workspace });
    // Earlier root shadows later root for unscoped assetId
    expect(layered.assets['shared-hero']?.rootId).toBe('studio-vault');
    expect(layered.assets['shared-hero']?.visibility).toBe('private');
    expect(layered.assets['public-only']?.rootId).toBe('foundry-mirror');
    expect(layered.assets['public-only']?.visibility).toBe('public');
    expect(layered.scopedAssets['foundry-mirror:shared-hero']?.visibility).toBe('public');

    // Scoped vs unscoped resolution
    const unscoped = resolveScopedAssetEntry('shared-hero', { env: {}, searchRoot: workspace });
    expect(unscoped.scopedId).toBe('studio-vault:shared-hero');
    const scopedPublic = resolveScopedAssetEntry('foundry-mirror:shared-hero', {
      env: {},
      searchRoot: workspace,
    });
    expect(scopedPublic.scopedId).toBe('foundry-mirror:shared-hero');
    expect(resolveAssetEntry('foundry-mirror:shared-hero', { assetsDirs: [privateDir, publicDir] }).id).toBe(
      'shared-hero',
    );

    // Multi-root resolveAssetFile with SHA-256 verification
    const privateResolved = resolveAssetFile('shared-hero', 'rig_glb', {
      assetsDirs: [privateDir, publicDir],
    });
    expect(readFileSync(privateResolved.absolutePath, 'utf8')).toBe('private-override-payload');
    expect(privateResolved.rootId).toBe('studio-vault');
    expect(privateResolved.visibility).toBe('private');

    const publicResolved = resolveAssetFile('foundry-mirror:shared-hero', 'rig_glb', {
      assetsDirs: [privateDir, publicDir],
    });
    expect(readFileSync(publicResolved.absolutePath, 'utf8')).toBe('public-base-payload');
    expect(publicResolved.rootId).toBe('foundry-mirror');
    expect(publicResolved.visibility).toBe('public');

    expect(parseScopedAssetId('foundry-mirror:shared-hero')).toEqual({
      rootId: 'foundry-mirror',
      assetId: 'shared-hero',
    });
    expect(() => parseScopedAssetId('bad:too:many')).toThrow(/Invalid scoped asset reference/);
    expect(() => parseScopedAssetId('BAD_ROOT:hero')).toThrow(/Invalid scoped asset reference/);

    // Default workspace root carries foundry-public rootId and public visibility
    const cleanWs = makeTempDir('foundry-default-ws-');
    const defaultRoots = loadAssetRoots({ env: {}, searchRoot: cleanWs });
    expect(defaultRoots).toHaveLength(1);
    expect(defaultRoots[0]?.rootId).toBe(DEFAULT_PUBLIC_ROOT_ID);
    expect(defaultRoots[0]?.visibility).toBe('public');
  });

  it('enforces fail-closed privacy boundary across private roots, private entries, and reference paths', () => {
    const privateCatalogDir = makeTempDir('foundry-priv-cat-');
    const configPrivateDir = makeTempDir('foundry-cfg-priv-');
    const publicDir = makeTempDir('foundry-pub-cat-');
    const mixedPublicDir = makeTempDir('foundry-mixed-pub-');

    buildRootCatalog(privateCatalogDir, {
      rootId: 'private-cat',
      visibility: 'private',
      assets: [{ id: 'secret-rig', payload: 'secret', visibility: 'public' }],
    });
    buildRootCatalog(configPrivateDir, {
      rootId: 'config-private',
      // Catalog itself omits visibility, but mount config marks it private
      assets: [{ id: 'mounted-secret', payload: 'mounted-secret' }],
    });
    buildRootCatalog(publicDir, {
      rootId: 'clean-public',
      visibility: 'public',
      assets: [{ id: 'open-rig', payload: 'open' }],
    });
    buildRootCatalog(mixedPublicDir, {
      rootId: 'mixed-public',
      visibility: 'public',
      assets: [
        { id: 'open-rig', payload: 'open', visibility: 'public' },
        { id: 'private-entry', payload: 'hidden', visibility: 'private' },
      ],
    });

    // Clean public catalog passes
    const publicLayered = loadLayeredCatalog({ assetsDirs: [publicDir] });
    expect(() => assertPublicCatalog(publicLayered)).not.toThrow();
    expect(isPrivateAssetEntry(publicLayered.assets['open-rig']!)).toBe(false);
    expect(() => assertPublicAssetEntry(publicLayered.assets['open-rig']!)).not.toThrow();

    // Private catalog fails closed even if entry says visibility: "public"
    const privateCatLayered = loadLayeredCatalog({ assetsDirs: [privateCatalogDir] });
    expect(isPrivateAssetEntry(privateCatLayered.assets['secret-rig']!)).toBe(true);
    expect(() => assertPublicAssetEntry(privateCatLayered.assets['secret-rig']!)).toThrow(/private/i);
    expect(() => assertPublicCatalog(privateCatLayered)).toThrow(/private/i);

    // Mount config marking a root private fails closed even when catalog omits visibility
    const mountPrivateLayered = loadLayeredCatalog({
      assetsDirs: [{ id: 'config-private', path: configPrivateDir, visibility: 'private' }],
    });
    expect(mountPrivateLayered.roots[0]?.visibility).toBe('private');
    expect(isPrivateAssetEntry(mountPrivateLayered.assets['mounted-secret']!)).toBe(true);
    expect(() => assertPublicCatalog(mountPrivateLayered)).toThrow(/private/i);

    // Public catalog containing a single visibility: "private" entry fails closed
    const mixedLayered = loadLayeredCatalog({ assetsDirs: [mixedPublicDir] });
    expect(isPrivateAssetEntry(mixedLayered.assets['open-rig']!)).toBe(false);
    expect(isPrivateAssetEntry(mixedLayered.assets['private-entry']!)).toBe(true);
    expect(() => assertPublicAssetEntry(mixedLayered.assets['private-entry']!)).toThrow(/private/i);
    expect(() => assertPublicCatalog(mixedLayered)).toThrow(/private/i);

    // Mixed multi-root layered catalog (public + private) fails closed
    const combined = loadLayeredCatalog({ assetsDirs: [publicDir, privateCatalogDir] });
    expect(() => assertPublicCatalog(combined)).toThrow(/private/i);

    // Unvalidated entry referencing tutors/<id>/reference/ fails closed
    const refEntry = {
      id: 'leak-tutor',
      category: 'tutor' as const,
      version: '1.0.0',
      license: 'CC-BY-4.0',
      description: 'Leaked reference test',
      files: [
        {
          role: 'ref_img',
          path: 'tutors/leak-tutor/reference/photo.jpg',
          sha256: 'a'.repeat(64),
          sizeBytes: 12,
        },
      ],
    };
    expect(isPrivateAssetEntry(refEntry)).toBe(true);
    expect(() => assertPublicAssetEntry(refEntry)).toThrow(/reference/i);
  });
});
