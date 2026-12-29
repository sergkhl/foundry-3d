import { createHash } from 'node:crypto';
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { dirname, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import Ajv2020 from 'ajv/dist/2020.js';
import addFormats from 'ajv-formats';

const CONTRACTS_DIR = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(CONTRACTS_DIR, '..');
const ASSETS_DIR = resolve(REPO_ROOT, 'assets-library');

const SPLIT_HEAD_MAX_VERTS = 7000;
const SPLIT_HEAD_MORPH_COUNT = 52;
const SPLIT_HEAD_MAX_MORPH_VRAM_MIB = 5.8;
const TUTOR_MAX_SCENE_VRAM_MB = 22.0;

function assert(condition, message) {
  if (!condition) {
    throw new Error(message);
  }
}

function readJson(path) {
  return JSON.parse(readFileSync(path, 'utf8'));
}

function sha256File(path) {
  return createHash('sha256').update(readFileSync(path)).digest('hex');
}

function formatAjvErrors(errors) {
  if (!errors || errors.length === 0) return 'Unknown schema validation error';
  return errors
    .map((err) => `${err.instancePath || '$'} ${err.message} (${JSON.stringify(err.params)})`)
    .join('; ');
}

function findManifests(dir, results = []) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    if (entry.name.startsWith('.') || entry.name === 'reference') continue;
    const full = resolve(dir, entry.name);
    if (entry.isDirectory()) {
      findManifests(full, results);
    } else if (entry.isFile() && entry.name === 'manifest.json') {
      results.push(full);
    }
  }
  return results.sort();
}

const ajv = new Ajv2020({
  allErrors: true,
  strict: true,
  allowUnionTypes: true,
});
addFormats(ajv);
ajv.addKeyword('x-canonical-bones');
ajv.addKeyword('x-openxr63-names');

// 1. Validate contracts/arkit52.json
const arkit = readJson(resolve(CONTRACTS_DIR, 'arkit52.json'));
assert(
  typeof arkit.$schema === 'string' &&
    arkit.version === '1.0.0' &&
    arkit.count === SPLIT_HEAD_MORPH_COUNT &&
    Array.isArray(arkit.channels) &&
    arkit.channels.length === SPLIT_HEAD_MORPH_COUNT,
  'Invalid contracts/arkit52.json',
);
assert(
  new Set(arkit.channels).size === SPLIT_HEAD_MORPH_COUNT &&
    arkit.channels.every((name) => typeof name === 'string' && name.trim().length > 0),
  'contracts/arkit52.json channels must contain 52 unique non-empty strings',
);
const sortedChannels = [...arkit.channels].sort();
assert(
  arkit.channels.every((name, idx) => name === sortedChannels[idx]),
  'contracts/arkit52.json channels must be in alphabetical order',
);
assert(
  Array.isArray(arkit.speechMouthChannels) &&
    arkit.speechMouthChannels.length > 0 &&
    arkit.speechMouthChannels.every((name) => arkit.channels.includes(name)),
  'contracts/arkit52.json speechMouthChannels must be a non-empty subset of channels',
);
console.log('OK contracts/arkit52.json');

// 2. Compile and verify all Draft 2020-12 contract schemas
const schemaFiles = [
  'unified-face-frame.schema.json',
  'humanoid-rig-v1.schema.json',
  'avatar-recipe.schema.json',
  'shared-asset-library.schema.json',
  'tutor-bust.schema.json',
];

const schemas = {};
const validators = {};
for (const filename of schemaFiles) {
  const doc = readJson(resolve(CONTRACTS_DIR, filename));
  const label = `contracts/${filename}`;
  for (const key of ['$schema', '$id', 'title', 'type', 'required', 'properties']) {
    assert(doc[key] !== undefined, `Missing required top-level key ${key} in ${label}`);
  }
  assert(
    doc.$schema === 'https://json-schema.org/draft/2020-12/schema',
    `Expected Draft 2020-12 $schema in ${label}`,
  );
  assert(doc.type === 'object', `Expected type=object in ${label}`);
  assert(Array.isArray(doc.required) && doc.required.length > 0, `Expected non-empty required array in ${label}`);
  assert(
    doc.properties && typeof doc.properties === 'object' && !Array.isArray(doc.properties),
    `Expected properties object in ${label}`,
  );
  assert(
    doc.properties.schemaVersion?.type === 'string' && doc.properties.schemaVersion?.const === '1.0.0',
    `Expected strict single-version schemaVersion.const === "1.0.0" in ${label}`,
  );
  validators[filename] = ajv.compile(doc);
  schemas[filename] = doc;
  console.log('OK', label);
}

// 3. Cross-check key invariants in individual schemas
const rigSchema = schemas['humanoid-rig-v1.schema.json'];
const core54 = rigSchema['x-canonical-bones']?.core54;
assert(
  Array.isArray(core54) && core54.length === 54 && new Set(core54).size === 54,
  'Expected 54 unique canonical bones in contracts/humanoid-rig-v1.schema.json x-canonical-bones.core54',
);

const faceFrameSchema = schemas['unified-face-frame.schema.json'];
const openxr63 = faceFrameSchema['x-openxr63-names'];
assert(
  Array.isArray(openxr63) && openxr63.length === 63 && new Set(openxr63).size === 63,
  'Expected 63 unique OpenXR names in contracts/unified-face-frame.schema.json x-openxr63-names',
);

const recipeSchema = schemas['avatar-recipe.schema.json'];
assert(
  recipeSchema.properties?.baseArchetype?.const === 'hero_tripo_p2',
  'Expected strict baseArchetype.const === "hero_tripo_p2" in contracts/avatar-recipe.schema.json',
);

const tutorBustSchema = schemas['tutor-bust.schema.json'];
assert(
  tutorBustSchema.properties?.framing?.properties?.crownHeightM?.type === 'number',
  'Expected optional numeric framing.crownHeightM in contracts/tutor-bust.schema.json',
);
assert(
  tutorBustSchema.properties?.geometry?.properties?.morphVramMiB?.maximum <= SPLIT_HEAD_MAX_MORPH_VRAM_MIB,
  `Expected geometry.morphVramMiB.maximum <= ${SPLIT_HEAD_MAX_MORPH_VRAM_MIB} in contracts/tutor-bust.schema.json`,
);

// 4. Validate assets-library/catalog.json against shared-asset-library.schema.json
const catalogPath = resolve(ASSETS_DIR, 'catalog.json');
const catalog = readJson(catalogPath);
const validateCatalog = validators['shared-asset-library.schema.json'];
assert(
  validateCatalog(catalog),
  `assets-library/catalog.json failed schema validation: ${formatAjvErrors(validateCatalog.errors)}`,
);

const catalogAssets = catalog.assets;
const catalogIds = Object.keys(catalogAssets);
assert(catalogIds.length > 0, 'assets-library/catalog.json must declare at least one asset');

for (const [key, entry] of Object.entries(catalogAssets)) {
  assert(key === entry.id, `Catalog key "${key}" does not match entry.id "${entry.id}"`);
  assert(!key.endsWith('-v1'), `Catalog asset ID "${key}" must not have a legacy "-v1" suffix`);
  const expectedPrefix = `${entry.category}s/${key}/`;
  for (const file of entry.files) {
    assert(
      file.path.startsWith(expectedPrefix),
      `Catalog asset "${key}" file path "${file.path}" must start with "${expectedPrefix}"`,
    );
    assert(
      !/(^|\/)reference(\/|$)/i.test(file.path),
      `Catalog asset "${key}" must never reference private reference/ path "${file.path}"`,
    );
    const absPath = resolve(ASSETS_DIR, file.path);
    const isTrackedText = file.path.endsWith('.json') || file.path.endsWith('.toml');
    if (isTrackedText) {
      assert(existsSync(absPath), `Tracked catalog file missing on disk: assets-library/${file.path}`);
    }
    if (existsSync(absPath)) {
      const actualSize = statSync(absPath).size;
      assert(
        actualSize === file.sizeBytes,
        `Size mismatch for assets-library/${file.path}: catalog has ${file.sizeBytes}, disk has ${actualSize}`,
      );
      const actualHash = sha256File(absPath);
      assert(
        actualHash === file.sha256,
        `SHA-256 mismatch for assets-library/${file.path}: catalog has ${file.sha256}, disk has ${actualHash}`,
      );
    }
  }
}
console.log(`OK assets-library/catalog.json (${catalogIds.length} assets)`);

// 5. Validate every assets-library/**/manifest.json
const validateTutorBust = validators['tutor-bust.schema.json'];
const validateAssetEntry = ajv.compile({
  $schema: 'https://json-schema.org/draft/2020-12/schema',
  $ref: `${schemas['shared-asset-library.schema.json'].$id}#/$defs/AssetEntry`,
});

const manifestPaths = findManifests(ASSETS_DIR);
assert(manifestPaths.length > 0, 'Expected at least one manifest.json under assets-library/');

const seenManifestIds = new Set();
for (const manifestPath of manifestPaths) {
  const relPath = relative(REPO_ROOT, manifestPath).replaceAll('\\', '/');
  const relFromAssets = relative(ASSETS_DIR, manifestPath).replaceAll('\\', '/');
  const parts = relFromAssets.split('/');
  assert(parts.length === 3, `Unexpected manifest location: ${relPath}`);
  const [categoryDir, folderName] = parts;
  const manifest = readJson(manifestPath);

  assert(
    manifest.id === folderName,
    `${relPath}: manifest.id "${manifest.id}" must match folder "${folderName}"`,
  );
  assert(!manifest.id.endsWith('-v1'), `${relPath}: manifest.id "${manifest.id}" must not end with "-v1"`);
  assert(
    catalogAssets[manifest.id] !== undefined,
    `${relPath}: asset "${manifest.id}" is missing from assets-library/catalog.json`,
  );
  seenManifestIds.add(manifest.id);

  if (categoryDir === 'tutors') {
    assert(
      validateTutorBust(manifest),
      `${relPath} failed tutor-bust.schema.json: ${formatAjvErrors(validateTutorBust.errors)}`,
    );
    const geo = manifest.geometry;
    assert(
      geo.headVertices <= SPLIT_HEAD_MAX_VERTS,
      `${relPath}: headVertices ${geo.headVertices} exceeds ${SPLIT_HEAD_MAX_VERTS}`,
    );
    assert(
      geo.morphTargetCount === SPLIT_HEAD_MORPH_COUNT,
      `${relPath}: morphTargetCount ${geo.morphTargetCount} !== ${SPLIT_HEAD_MORPH_COUNT}`,
    );
    assert(
      geo.morphVramMiB <= SPLIT_HEAD_MAX_MORPH_VRAM_MIB,
      `${relPath}: morphVramMiB ${geo.morphVramMiB} exceeds ${SPLIT_HEAD_MAX_MORPH_VRAM_MIB}`,
    );
    assert(
      geo.sceneVramBudgetMB <= TUTOR_MAX_SCENE_VRAM_MB,
      `${relPath}: sceneVramBudgetMB ${geo.sceneVramBudgetMB} exceeds ${TUTOR_MAX_SCENE_VRAM_MB}`,
    );
    assert(geo.bodyBustMorphs === 0, `${relPath}: bodyBustMorphs must be 0`);
    const catalogEntry = catalogAssets[manifest.id];
    const bustGlbEntry = catalogEntry.files.find((f) => f.role === 'bust_glb');
    assert(bustGlbEntry, `${relPath}: missing bust_glb entry in catalog.json`);
    assert(
      bustGlbEntry.path === `tutors/${manifest.id}/${manifest.glbUrl}`,
      `${relPath}: catalog bust_glb path "${bustGlbEntry.path}" does not match glbUrl "${manifest.glbUrl}"`,
    );
    assert(
      bustGlbEntry.sha256 === manifest.sha256,
      `${relPath}: manifest sha256 does not match catalog bust_glb sha256`,
    );
    const glbPath = resolve(dirname(manifestPath), manifest.glbUrl);
    if (existsSync(glbPath)) {
      const actualHash = sha256File(glbPath);
      assert(actualHash === manifest.sha256, `${relPath}: GLB sha256 mismatch on disk`);
    }
  } else {
    assert(
      validateAssetEntry(manifest),
      `${relPath} failed shared-asset-library AssetEntry schema: ${formatAjvErrors(validateAssetEntry.errors)}`,
    );
    assert(
      JSON.stringify(manifest) === JSON.stringify(catalogAssets[manifest.id]),
      `${relPath} does not match its entry in assets-library/catalog.json`,
    );
  }
  console.log('OK', relPath);
}

for (const id of catalogIds) {
  assert(seenManifestIds.has(id), `Catalog asset "${id}" has no corresponding manifest.json`);
}
