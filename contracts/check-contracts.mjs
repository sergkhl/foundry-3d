import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const CONTRACTS_DIR = dirname(fileURLToPath(import.meta.url));

function assert(condition, message) {
  if (!condition) {
    throw new Error(message);
  }
}

function readJson(filename) {
  return JSON.parse(readFileSync(resolve(CONTRACTS_DIR, filename), 'utf8'));
}

function isNonEmptyStringArray(value) {
  return Array.isArray(value) && value.length > 0 && value.every((item) => typeof item === 'string' && item.trim().length > 0);
}

const arkit = readJson('arkit52.json');
assert(
  typeof arkit.$schema === 'string' && arkit.count === 52 && Array.isArray(arkit.channels) && arkit.channels.length === 52,
  'Invalid contracts/arkit52.json',
);
console.log('OK contracts/arkit52.json');

const schemas = [
  'unified-face-frame.schema.json',
  'humanoid-rig-v1.schema.json',
  'avatar-recipe.schema.json',
  'shared-asset-library.schema.json',
  'tutor-bust.schema.json',
];

for (const filename of schemas) {
  const doc = readJson(filename);
  const label = `contracts/${filename}`;
  for (const key of ['$schema', '$id', 'title', 'type', 'required', 'properties']) {
    assert(doc[key] !== undefined, `Missing required top-level key ${key} in ${label}`);
  }
  assert(doc.type === 'object', `Expected type=object in ${label}`);
  assert(Array.isArray(doc.required) && doc.required.length > 0, `Expected non-empty required array in ${label}`);
  assert(doc.properties && typeof doc.properties === 'object' && !Array.isArray(doc.properties), `Expected properties object in ${label}`);
  console.log('OK', label);
}

const tutorBust = readJson('tutor-bust.schema.json');
assert(
  tutorBust.properties?.framing?.properties?.crownHeightM?.type === 'number',
  'Expected optional numeric framing.crownHeightM in contracts/tutor-bust.schema.json',
);
