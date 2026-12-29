import { createHash } from 'node:crypto';
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { dirname, relative, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

import Ajv2020 from 'ajv/dist/2020.js';
import addFormats from 'ajv-formats';

const CONTRACTS_DIR = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(CONTRACTS_DIR, '..');
const ASSETS_DIR = resolve(REPO_ROOT, 'assets-library');

const SPLIT_HEAD_MAX_VERTS = 7000;
const SPLIT_HEAD_MORPH_COUNT = 52;
const SPLIT_HEAD_MAX_MORPH_VRAM_MIB = 5.8;
const TUTOR_MAX_SCENE_VRAM_MB = 22.0;

export const CANONICAL_STATIC_BODY_TRAITS = [
  'muscle',
  'weight',
  'shoulderVolume',
  'hipVolume',
  'chestBuild',
  'agePosture',
];

export const CANONICAL_STATIC_FACE_TRAITS = [
  'jawWidth',
  'chinLength',
  'cheekFullness',
  'noseBridge',
  'noseWidth',
  'browHeight',
  'eyeTilt',
  'lipFullness',
];

export const CANONICAL_STATIC_TRAITS = [
  ...CANONICAL_STATIC_BODY_TRAITS,
  ...CANONICAL_STATIC_FACE_TRAITS,
];

const REQUIRED_LANDMARK_SOCKETS = [
  'Socket_Head',
  'Socket_HeadTop',
  'Socket_Forehead',
  'Socket_EyeBridge',
];

const REQUIRED_LANDMARK_JOINTS = ['head', 'leftEye', 'rightEye', 'jaw'];

function assert(condition, message) {
  if (!condition) {
    throw new Error(message);
  }
}

function isRecord(value) {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isFiniteNumber(value) {
  return typeof value === 'number' && Number.isFinite(value);
}

function isVec3(value) {
  return Array.isArray(value) && value.length === 3 && value.every(isFiniteNumber);
}

function isLandmarkEntry(entry) {
  if (isVec3(entry)) return true;
  if (!isRecord(entry)) return false;
  for (const key of ['position', 'world', 'worldPosition', 'local', 'localPosition', 'offset', 'translation']) {
    if (isVec3(entry[key])) return true;
  }
  return false;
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

export function validateLandmarksDoc(doc, label = 'landmarks.json') {
  assert(isRecord(doc), `${label}: expected JSON object`);
  assert(doc.schemaVersion === '1.0.0', `${label}: expected schemaVersion === "1.0.0"`);
  assert(
    doc.coordinateSystem === 'gltf_yup_plusz_forward',
    `${label}: expected coordinateSystem === "gltf_yup_plusz_forward"`,
  );
  assert(isRecord(doc.sockets), `${label}: expected sockets object`);
  for (const socketName of REQUIRED_LANDMARK_SOCKETS) {
    assert(
      socketName in doc.sockets && isLandmarkEntry(doc.sockets[socketName]),
      `${label}: sockets must include valid landmark "${socketName}"`,
    );
  }
  assert(isRecord(doc.joints), `${label}: expected joints object`);
  for (const jointName of REQUIRED_LANDMARK_JOINTS) {
    assert(
      jointName in doc.joints && isLandmarkEntry(doc.joints[jointName]),
      `${label}: joints must include valid landmark "${jointName}"`,
    );
  }
  assert(isRecord(doc.scalpCap), `${label}: expected scalpCap object`);
  assert(isVec3(doc.scalpCap.boundsMin), `${label}: scalpCap.boundsMin must be a finite [x, y, z] vector`);
  assert(isVec3(doc.scalpCap.boundsMax), `${label}: scalpCap.boundsMax must be a finite [x, y, z] vector`);
  for (let axis = 0; axis < 3; axis++) {
    assert(
      doc.scalpCap.boundsMin[axis] <= doc.scalpCap.boundsMax[axis],
      `${label}: scalpCap.boundsMin[${axis}] must be <= boundsMax[${axis}]`,
    );
  }
}

function collectTraitNamesFromHeader(header) {
  const names = new Set();
  const addTraitList = (list) => {
    if (Array.isArray(list)) {
      for (const item of list) {
        if (typeof item === 'string' && item.length > 0) {
          names.add(item);
        } else if (isRecord(item)) {
          const id = item.name ?? item.id ?? item.trait;
          if (typeof id === 'string' && id.length > 0) {
            names.add(id);
          }
        }
      }
    } else if (isRecord(list)) {
      for (const key of Object.keys(list)) {
        if (key.length > 0) names.add(key);
      }
    }
  };

  addTraitList(header.traits);
  addTraitList(header.traitNames);
  if (Array.isArray(header.meshes)) {
    for (const mesh of header.meshes) {
      if (isRecord(mesh)) addTraitList(mesh.traits);
    }
  } else if (isRecord(header.meshes)) {
    for (const mesh of Object.values(header.meshes)) {
      if (isRecord(mesh)) addTraitList(mesh.traits);
    }
  }
  return names;
}

const BYTE_OFFSET_LENGTH_PAIRS = [
  ['byteOffset', 'byteLength'],
  ['offset', 'byteLength'],
  ['indicesByteOffset', 'indicesByteLength'],
  ['indexByteOffset', 'indexByteLength'],
  ['indicesOffset', 'indicesByteLength'],
  ['indexOffset', 'indexByteLength'],
  ['indicesOffsetBytes', 'indicesByteLength'],
  ['indexOffsetBytes', 'indexByteLength'],
  ['deltasByteOffset', 'deltasByteLength'],
  ['deltaByteOffset', 'deltaByteLength'],
  ['deltasOffset', 'deltasByteLength'],
  ['deltaOffset', 'deltaByteLength'],
  ['deltasOffsetBytes', 'deltasByteLength'],
  ['deltaOffsetBytes', 'deltaByteLength'],
  ['dataOffset', 'dataByteLength'],
  ['payloadOffset', 'payloadByteLength'],
];

const STANDALONE_BYTE_OFFSET_KEYS = new Set(BYTE_OFFSET_LENGTH_PAIRS.map(([offsetKey]) => offsetKey));

function collectHeaderByteRanges(node, path, ranges, label) {
  if (Array.isArray(node)) {
    for (let i = 0; i < node.length; i++) {
      collectHeaderByteRanges(node[i], `${path}[${i}]`, ranges, label);
    }
    return;
  }
  if (!isRecord(node)) return;

  const handledOffsets = new Set();
  for (const [offsetKey, lengthKey] of BYTE_OFFSET_LENGTH_PAIRS) {
    if (offsetKey in node) {
      const offsetVal = node[offsetKey];
      assert(
        typeof offsetVal === 'number' && Number.isInteger(offsetVal) && offsetVal >= 0,
        `${label}: ${path}.${offsetKey} must be a non-negative integer`,
      );
      let byteLength = 0;
      if (lengthKey in node) {
        const lenVal = node[lengthKey];
        assert(
          typeof lenVal === 'number' && Number.isInteger(lenVal) && lenVal >= 0,
          `${label}: ${path}.${lengthKey} must be a non-negative integer`,
        );
        byteLength = lenVal;
      } else {
        const elemCount = node.count ?? node.sparseCount ?? node.deltaCount ?? node.vertexCount;
        if (typeof elemCount === 'number' && Number.isInteger(elemCount) && elemCount >= 0) {
          // Conservative lower bound when only element count is declared alongside an offset.
          if (/delta/i.test(offsetKey)) {
            byteLength = elemCount * 6;
          } else if (/ind(ex|ices)/i.test(offsetKey)) {
            byteLength = elemCount * 4;
          }
        }
      }
      ranges.push({ path: `${path}.${offsetKey}`, offset: offsetVal, byteLength });
      handledOffsets.add(offsetKey);
    }
  }

  for (const [key, value] of Object.entries(node)) {
    if (!handledOffsets.has(key) && STANDALONE_BYTE_OFFSET_KEYS.has(key)) {
      assert(
        typeof value === 'number' && Number.isInteger(value) && value >= 0,
        `${label}: ${path}.${key} must be a non-negative integer`,
      );
      ranges.push({ path: `${path}.${key}`, offset: value, byteLength: 0 });
    }
    if (isRecord(value) || Array.isArray(value)) {
      collectHeaderByteRanges(value, `${path}.${key}`, ranges, label);
    }
  }
}

export function validateTraitBasisBuffer(buf, label = 'trait_basis.bin') {
  assert(Buffer.isBuffer(buf) || buf instanceof Uint8Array, `${label}: expected binary buffer`);
  const bytes = Buffer.isBuffer(buf) ? buf : Buffer.from(buf.buffer, buf.byteOffset, buf.byteLength);
  assert(bytes.byteLength >= 16, `${label}: F3DT file too short (${bytes.byteLength} bytes)`);
  const magic = bytes.subarray(0, 4).toString('ascii');
  assert(magic === 'F3DT', `${label}: expected F3DT magic, got "${magic}"`);
  const version = bytes.readUInt32LE(4);
  assert(version === 1, `${label}: expected F3DT version 1, got ${version}`);
  const headerLength = bytes.readUInt32LE(8);
  const reserved = bytes.readUInt32LE(12);
  assert(reserved === 0, `${label}: expected F3DT reserved uint32 === 0, got ${reserved}`);
  assert(
    headerLength > 0 && headerLength % 4 === 0 && 16 + headerLength <= bytes.byteLength,
    `${label}: invalid 4-byte aligned F3DT JSON header length ${headerLength} (file size ${bytes.byteLength})`,
  );

  const dataStart = 16 + headerLength;
  const headerRaw = bytes.subarray(16, dataStart).toString('utf8').replace(/\0+$/, '').trim();
  let header;
  try {
    header = JSON.parse(headerRaw);
  } catch (err) {
    throw new Error(`${label}: invalid F3DT JSON header: ${err instanceof Error ? err.message : String(err)}`);
  }
  assert(isRecord(header), `${label}: F3DT JSON header must be an object`);

  const traitNames = collectTraitNamesFromHeader(header);
  const missingTraits = CANONICAL_STATIC_TRAITS.filter((name) => !traitNames.has(name));
  assert(
    missingTraits.length === 0,
    `${label}: F3DT header missing canonical static traits: ${missingTraits.join(', ')}`,
  );

  const ranges = [];
  collectHeaderByteRanges(header, '$', ranges, label);
  assert(ranges.length > 0, `${label}: F3DT header must declare byte offsets for binary payload`);

  const payloadLength = bytes.byteLength - dataStart;
  const usesPayloadRelativeOffsets = ranges.some((r) => r.offset < dataStart);
  for (const range of ranges) {
    if (usesPayloadRelativeOffsets) {
      assert(
        range.offset + range.byteLength <= payloadLength,
        `${label}: payload-relative range ${range.path} (${range.offset} + ${range.byteLength}) exceeds payload length ${payloadLength}`,
      );
    } else {
      assert(
        range.offset >= dataStart && range.offset + range.byteLength <= bytes.byteLength,
        `${label}: file range ${range.path} (${range.offset} + ${range.byteLength}) outside [${dataStart}, ${bytes.byteLength}]`,
      );
    }
  }
  return header;
}

export function readGlbJsonChunk(filePath) {
  const buf = readFileSync(filePath);
  return parseGlbJsonChunk(buf, filePath);
}

export function parseGlbJsonChunk(buf, label = 'model.glb') {
  const bytes = Buffer.isBuffer(buf) ? buf : Buffer.from(buf.buffer, buf.byteOffset, buf.byteLength);
  assert(bytes.byteLength >= 20, `${label}: GLB file too short`);
  const magic = bytes.subarray(0, 4).toString('ascii');
  assert(magic === 'glTF', `${label}: invalid GLB magic "${magic}"`);
  const version = bytes.readUInt32LE(4);
  const totalLength = bytes.readUInt32LE(8);
  assert(
    version === 2 && totalLength === bytes.byteLength,
    `${label}: invalid GLB v2 header (version=${version}, declared=${totalLength}, actual=${bytes.byteLength})`,
  );
  const chunkLength = bytes.readUInt32LE(12);
  const chunkType = bytes.subarray(16, 20).toString('ascii');
  assert(chunkType === 'JSON', `${label}: first GLB chunk must be JSON, got "${chunkType}"`);
  assert(
    chunkLength > 0 && chunkLength % 4 === 0 && 20 + chunkLength <= bytes.byteLength,
    `${label}: invalid GLB JSON chunk length ${chunkLength}`,
  );
  return JSON.parse(bytes.subarray(20, 20 + chunkLength).toString('utf8'));
}

function validateRotationQuaternion(rot, context) {
  assert(
    Array.isArray(rot) && rot.length === 4 && rot.every(isFiniteNumber),
    `${context}: rotation must be 4 finite numbers`,
  );
  const norm = Math.hypot(rot[0], rot[1], rot[2], rot[3]);
  assert(Math.abs(norm - 1.0) <= 1e-3, `${context}: rotation must be a unit quaternion (norm=${norm})`);
}

function validateSpringBoneLimitObject(limitExt, context) {
  assert(isRecord(limitExt), `${context}: VRMC_springBone_limit must be an object`);
  assert(
    limitExt.specVersion === '1.0',
    `${context}: expected VRMC_springBone_limit specVersion === "1.0"`,
  );
  assert(isRecord(limitExt.limit), `${context}: VRMC_springBone_limit.limit must be an object`);
  const limitKeys = Object.keys(limitExt.limit);
  assert(
    limitKeys.length === 1 && ['cone', 'hinge', 'spherical'].includes(limitKeys[0]),
    `${context}: VRMC_springBone_limit.limit must specify exactly one of cone, hinge, or spherical`,
  );
  const kind = limitKeys[0];
  const cfg = limitExt.limit[kind];
  assert(isRecord(cfg), `${context}.${kind}: must be an object`);
  if ('rotation' in cfg) {
    validateRotationQuaternion(cfg.rotation, `${context}.${kind}`);
  }
  if (kind === 'cone' || kind === 'hinge') {
    assert(
      isFiniteNumber(cfg.angle) && cfg.angle >= 0 && cfg.angle <= Math.PI,
      `${context}.${kind}.angle: must be a finite number in [0, PI], got ${String(cfg.angle)}`,
    );
  } else {
    for (const axis of ['pitch', 'yaw']) {
      const pair = cfg[axis];
      assert(
        Array.isArray(pair) && pair.length === 2 && pair.every(isFiniteNumber),
        `${context}.spherical.${axis}: expected [min, max] finite numbers`,
      );
      const [lo, hi] = pair;
      assert(
        lo <= hi && lo >= -Math.PI && hi <= Math.PI,
        `${context}.spherical.${axis}: expected -PI <= min <= max <= PI, got [${lo}, ${hi}]`,
      );
    }
  }
}

export function validateGltfKhrCharacterAndLimits(gltf, label = 'model.glb') {
  assert(isRecord(gltf), `${label}: glTF JSON must be an object`);
  const nodes = Array.isArray(gltf.nodes) ? gltf.nodes : [];
  const extensions = isRecord(gltf.extensions) ? gltf.extensions : {};
  const extensionsUsed = Array.isArray(gltf.extensionsUsed) ? gltf.extensionsUsed : [];
  const extensionsRequired = Array.isArray(gltf.extensionsRequired) ? gltf.extensionsRequired : [];

  // 1. Validate KHR_character if declared in extensions or extensionsUsed
  const hasKhrExt = 'KHR_character' in extensions;
  const hasKhrUsed = extensionsUsed.includes('KHR_character');
  if (hasKhrExt || hasKhrUsed) {
    assert(hasKhrExt, `${label}: KHR_character listed in extensionsUsed but missing from extensions`);
    assert(hasKhrUsed, `${label}: KHR_character present in extensions but missing from extensionsUsed`);
    assert(
      !extensionsRequired.includes('KHR_character'),
      `${label}: KHR_character is additive metadata and must not be in extensionsRequired`,
    );
    const khr = extensions.KHR_character;
    assert(isRecord(khr), `${label}: extensions.KHR_character must be an object`);
    assert(khr.specVersion === '1.0', `${label}: KHR_character.specVersion must be "1.0"`);
    assert(isRecord(khr.skeleton), `${label}: KHR_character.skeleton must be an object`);
    const { root, humanoid } = khr.skeleton;
    assert(
      typeof root === 'number' && Number.isInteger(root) && root >= 0 && root < nodes.length,
      `${label}: KHR_character.skeleton.root (${String(root)}) is not a valid node index`,
    );
    assert(
      isRecord(humanoid) && Object.keys(humanoid).length > 0,
      `${label}: KHR_character.skeleton.humanoid must be a non-empty bone map`,
    );
    for (const [boneName, nodeIdx] of Object.entries(humanoid)) {
      assert(
        typeof nodeIdx === 'number' && Number.isInteger(nodeIdx) && nodeIdx >= 0 && nodeIdx < nodes.length,
        `${label}: KHR_character.skeleton.humanoid.${boneName} (${String(nodeIdx)}) is not a valid node index`,
      );
    }

    const vrmBones = extensions.VRMC_vrm?.humanoid?.humanBones;
    if (isRecord(vrmBones)) {
      const vrmKeys = Object.keys(vrmBones).sort();
      const khrKeys = Object.keys(humanoid).sort();
      assert(
        vrmKeys.length === khrKeys.length && vrmKeys.every((k, i) => k === khrKeys[i]),
        `${label}: KHR_character.skeleton.humanoid keys do not match VRMC_vrm.humanoid.humanBones`,
      );
      for (const boneName of vrmKeys) {
        const expectedNode = vrmBones[boneName]?.node;
        assert(
          humanoid[boneName] === expectedNode,
          `${label}: KHR_character bone "${boneName}" node ${humanoid[boneName]} !== VRMC_vrm node ${expectedNode}`,
        );
      }
    }

    if ('sockets' in khr) {
      assert(isRecord(khr.sockets), `${label}: KHR_character.sockets must be an object`);
      for (const [sockName, nodeIdx] of Object.entries(khr.sockets)) {
        assert(
          typeof nodeIdx === 'number' && Number.isInteger(nodeIdx) && nodeIdx >= 0 && nodeIdx < nodes.length,
          `${label}: KHR_character.sockets.${sockName} (${String(nodeIdx)}) is not a valid node index`,
        );
        assert(
          nodes[nodeIdx]?.name === sockName,
          `${label}: KHR_character.sockets.${sockName} node ${nodeIdx} has name "${nodes[nodeIdx]?.name}"`,
        );
      }
    }
  }

  // 2. Validate VRMC_springBone_limit if present on any spring joint or listed in extensionsUsed
  const springBone = isRecord(extensions.VRMC_springBone) ? extensions.VRMC_springBone : null;
  const springs = Array.isArray(springBone?.springs) ? springBone.springs : [];
  let limitCount = 0;
  for (let si = 0; si < springs.length; si++) {
    const spring = springs[si];
    if (!isRecord(spring) || !Array.isArray(spring.joints)) continue;
    for (let ji = 0; ji < spring.joints.length; ji++) {
      const joint = spring.joints[ji];
      if (!isRecord(joint) || !isRecord(joint.extensions)) continue;
      if ('VRMC_springBone_limit' in joint.extensions) {
        limitCount += 1;
        validateSpringBoneLimitObject(
          joint.extensions.VRMC_springBone_limit,
          `${label}: springs[${si}].joints[${ji}]`,
        );
      }
    }
  }
  if (limitCount > 0) {
    assert(
      extensionsUsed.includes('VRMC_springBone_limit'),
      `${label}: VRMC_springBone_limit used on ${limitCount} spring joint(s) but missing from extensionsUsed`,
    );
  }
  return { hasKhrCharacter: hasKhrExt, springBoneLimitCount: limitCount };
}

export function runContractsCheck() {
  const ajv = new Ajv2020({
    allErrors: true,
    strict: true,
    allowUnionTypes: true,
  });
  addFormats(ajv);
  ajv.addKeyword('x-canonical-bones');
  ajv.addKeyword('x-openxr63-names');
  ajv.addKeyword('x-static-traits');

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
  const standardSockets = rigSchema['x-canonical-bones']?.standardSockets;
  assert(
    Array.isArray(standardSockets) &&
      standardSockets.length >= 9 &&
      new Set(standardSockets).size === standardSockets.length &&
      standardSockets.includes('Socket_Head') &&
      standardSockets.includes('Socket_HeadTop') &&
      standardSockets.indexOf('Socket_Head') < standardSockets.indexOf('Socket_HeadTop'),
    'Expected contracts/humanoid-rig-v1.schema.json x-canonical-bones.standardSockets to include Socket_Head before Socket_HeadTop',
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
  const staticTraitsMeta = recipeSchema['x-static-traits'];
  assert(
    isRecord(staticTraitsMeta) &&
      Array.isArray(staticTraitsMeta.body) &&
      Array.isArray(staticTraitsMeta.face) &&
      staticTraitsMeta.body.length === CANONICAL_STATIC_BODY_TRAITS.length &&
      staticTraitsMeta.face.length === CANONICAL_STATIC_FACE_TRAITS.length &&
      staticTraitsMeta.body.every((t, i) => t === CANONICAL_STATIC_BODY_TRAITS[i]) &&
      staticTraitsMeta.face.every((t, i) => t === CANONICAL_STATIC_FACE_TRAITS[i]),
    'Expected x-static-traits with 6 canonical body traits and 8 canonical face traits in contracts/avatar-recipe.schema.json',
  );
  const proportionProps = recipeSchema.properties?.proportions?.properties;
  assert(isRecord(proportionProps), 'Missing proportions.properties in contracts/avatar-recipe.schema.json');
  for (const trait of CANONICAL_STATIC_TRAITS) {
    const def = proportionProps[trait];
    assert(
      isRecord(def) &&
        def.type === 'number' &&
        isFiniteNumber(def.minimum) &&
        isFiniteNumber(def.maximum) &&
        def.minimum < def.maximum &&
        isFiniteNumber(def.default) &&
        def.default >= def.minimum &&
        def.default <= def.maximum,
      `Static trait "${trait}" missing or has invalid numeric bounds in contracts/avatar-recipe.schema.json`,
    );
    if (trait === 'muscle' || trait === 'weight') {
      assert(
        def.minimum === 0 && def.maximum === 1,
        `Static trait "${trait}" must preserve [0, 1] bounds in contracts/avatar-recipe.schema.json`,
      );
    } else {
      assert(
        def.minimum === -1 && def.maximum === 1 && def.default === 0,
        `Static trait "${trait}" must define minimum=-1, maximum=1, default=0 in contracts/avatar-recipe.schema.json`,
      );
    }
  }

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

        const relLabel = `assets-library/${file.path}`;
        if (file.role === 'landmarks_json') {
          validateLandmarksDoc(readJson(absPath), relLabel);
          console.log('OK', relLabel, '(landmarks_json)');
        } else if (file.role === 'trait_basis_bin') {
          validateTraitBasisBuffer(readFileSync(absPath), relLabel);
          console.log('OK', relLabel, '(trait_basis_bin F3DT)');
        } else if (entry.category === 'base' && file.role === 'runtime_glb') {
          const gltf = readGlbJsonChunk(absPath);
          const { hasKhrCharacter, springBoneLimitCount } = validateGltfKhrCharacterAndLimits(gltf, relLabel);
          if (hasKhrCharacter || springBoneLimitCount > 0) {
            console.log(
              'OK',
              relLabel,
              `(KHR_character=${hasKhrCharacter}, springBoneLimits=${springBoneLimitCount})`,
            );
          }
        }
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
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  runContractsCheck();
}
