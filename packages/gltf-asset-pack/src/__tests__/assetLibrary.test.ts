import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  computeFileSha256,
  computeFileSha256Sync,
  loadAssetCatalog,
  resolveAssetEntry,
  resolveAssetFile,
  resolveFoundryAssetsDir,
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
    ]);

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
});
