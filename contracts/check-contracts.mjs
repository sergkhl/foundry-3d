import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { dirname, relative, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

import Ajv2020 from 'ajv/dist/2020.js';
import addFormats from 'ajv-formats';
import { MeshoptDecoder } from 'meshoptimizer';

await MeshoptDecoder.ready;

const CONTRACTS_DIR = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(CONTRACTS_DIR, '..');
const ASSETS_DIR = resolve(REPO_ROOT, 'assets-library');

const SPLIT_HEAD_MAX_VERTS = 7000;
const SPLIT_HEAD_MORPH_COUNT = 52;
const SPLIT_HEAD_MAX_MORPH_VRAM_MIB = 5.8;
const TUTOR_MAX_SCENE_VRAM_MB = 22.0;

const RIGID_SOCKET_NAME_RE = /^Socket_[A-Za-z0-9_]+$/;
const WAVE2_HAIR_MAX_SKIN_JOINTS = 30;
const WAVE2_VISOR_MIN_OPACITY = 0.15;
const WAVE2_VISOR_MAX_OPACITY = 0.95;
const WAVE2_VISOR_DEFAULT_OPACITY = 0.25;
const WAVE2_HAIR_MODES = ['tuck', 'hide'];
const CANONICAL_HAIRSTYLES = [
  'hair_swept_part',
  'hair_textured_crop',
  'hair_feathered_layers',
  'hair_bound_knot',
  'hair_curly_crown',
  'hair_coily_locs',
];
const PRIVATE_TUTOR_REFERENCE_RE = /^tutors\/[^/]+\/reference(?:\/|$)/i;
const LOCAL_ASSETS_CONFIG_FILENAME = '.foundry-assets.local.json';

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

export const MODULAR_BODY_TRAITS = ['build', 'age'];

export const MODULAR_FACE_TRAITS = [
  'faceArchetype_angular',
  'faceArchetype_soft',
  'faceArchetype_sculpted',
  'faceArchetype_heroic',
  'faceArchetype_delicate',
  'eyeBrow_arched',
  'eyeBrow_hooded',
  'eyeBrow_defined',
  'nose_aquiline',
  'nose_button',
  'nose_broad',
  'jawChin_square',
  'jawChin_tapered',
  'jawChin_strong',
  'lip_full',
  'lip_defined',
  'lip_subtle',
];

export const MODULAR_STATIC_TRAITS = [
  ...MODULAR_BODY_TRAITS,
  ...MODULAR_FACE_TRAITS,
];

export const MODULAR_BASE_ASSET_IDS = [
  'protagonist-masculine',
  'protagonist-feminine',
];

const MODULAR_BASE_MAX_SKIN_JOINTS = 64;
const CANONICAL_F3DT_ASSET_ID_RE = /^[a-z0-9][a-z0-9-]*$/;
const HEAD_NORMAL_MIN_STD_255 = 6;
const HEAD_NORMAL_MIN_STD_01 = HEAD_NORMAL_MIN_STD_255 / 255;

const REQUIRED_LANDMARK_SOCKETS = [
  'Socket_Head',
  'Socket_HeadTop',
  'Socket_Forehead',
  'Socket_EyeBridge',
];

const REQUIRED_MODULAR_LANDMARK_SOCKETS = [
  ...REQUIRED_LANDMARK_SOCKETS,
  'Socket_Chest',
  'Socket_Back',
  'Socket_Waist',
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

export function validateLandmarksDoc(doc, label = 'landmarks.json', options = {}) {
  assert(isRecord(doc), `${label}: expected JSON object`);
  assert(doc.schemaVersion === '1.0.0', `${label}: expected schemaVersion === "1.0.0"`);
  assert(
    doc.coordinateSystem === 'gltf_yup_plusz_forward',
    `${label}: expected coordinateSystem === "gltf_yup_plusz_forward"`,
  );
  if (options.expectedAssetId && doc.assetId !== undefined) {
    assert(
      doc.assetId === options.expectedAssetId,
      `${label}: assetId "${String(doc.assetId)}" must match "${options.expectedAssetId}"`,
    );
  }
  const requireTorsoSockets = Boolean(
    options.requireTorsoSockets ||
      (typeof doc.assetId === 'string' && MODULAR_BASE_ASSET_IDS.includes(doc.assetId)),
  );
  const requiredSockets = requireTorsoSockets
    ? REQUIRED_MODULAR_LANDMARK_SOCKETS
    : REQUIRED_LANDMARK_SOCKETS;
  assert(isRecord(doc.sockets), `${label}: expected sockets object`);
  for (const socketName of requiredSockets) {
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

export function detectTraitBasisKind(header, label = 'trait_basis.bin') {
  assert(isRecord(header), `${label}: F3DT JSON header must be an object`);
  const traitNames = collectTraitNamesFromHeader(header);
  const hasLegacy = CANONICAL_STATIC_TRAITS.some((name) => traitNames.has(name));
  const hasModular = MODULAR_STATIC_TRAITS.some((name) => traitNames.has(name));
  assert(
    !(hasLegacy && hasModular),
    `${label}: F3DT header cannot mix legacy 14-trait and modular 19-trait sets`,
  );

  const expected = hasModular ? MODULAR_STATIC_TRAITS : CANONICAL_STATIC_TRAITS;
  const expectedSet = new Set(expected);
  const basisKind = hasModular ? 'modular-19' : 'legacy-14';
  const missingTraits = expected.filter((name) => !traitNames.has(name));
  assert(
    missingTraits.length === 0,
    `${label}: F3DT header missing ${basisKind} traits: ${missingTraits.join(', ')}`,
  );
  const unknownTraits = [...traitNames].filter((name) => !expectedSet.has(name));
  assert(
    unknownTraits.length === 0,
    `${label}: F3DT header contains unknown ${basisKind} traits: ${unknownTraits.join(', ')}`,
  );
  if (header.basisKind !== undefined) {
    assert(
      header.basisKind === basisKind,
      `${label}: F3DT header basisKind "${String(header.basisKind)}" conflicts with detected "${basisKind}"`,
    );
  }
  return basisKind;
}

export function validateTraitBasisBuffer(buf, label = 'trait_basis.bin', options = {}) {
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

  if (header.assetId !== undefined) {
    assert(
      typeof header.assetId === 'string' && CANONICAL_F3DT_ASSET_ID_RE.test(header.assetId),
      `${label}: invalid F3DT header assetId "${String(header.assetId)}"`,
    );
    if (options.expectedAssetId) {
      assert(
        header.assetId === options.expectedAssetId,
        `${label}: F3DT header assetId "${header.assetId}" must match "${options.expectedAssetId}"`,
      );
    }
  } else if (options.expectedAssetId) {
    throw new Error(`${label}: F3DT header missing required assetId "${options.expectedAssetId}"`);
  }

  const basisKind = detectTraitBasisKind(header, label);
  if (options.expectedBasisKind) {
    assert(
      basisKind === options.expectedBasisKind,
      `${label}: expected ${options.expectedBasisKind} F3DT basis, got ${basisKind}`,
    );
  }

  if (Array.isArray(header.traits)) {
    for (const trait of header.traits) {
      if (!isRecord(trait)) continue;
      for (const mapKey of ['jointDeltas', 'socketDeltas']) {
        if (trait[mapKey] === undefined) continue;
        assert(
          isRecord(trait[mapKey]),
          `${label}: trait "${String(trait.name)}".${mapKey} must be an object`,
        );
        for (const [k, v] of Object.entries(trait[mapKey])) {
          assert(
            isVec3(v),
            `${label}: trait "${String(trait.name)}".${mapKey}.${k} must be a finite [x, y, z] vector`,
          );
        }
      }
    }
  }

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

const canonicalBones = readJson(resolve(CONTRACTS_DIR, 'humanoid-rig-v1.schema.json'))['x-canonical-bones'];
const twistByName = new Map(
  [...canonicalBones.defaultTwist4, ...canonicalBones.optionalTwist4].map(cfg => [cfg.name, cfg]),
);
const legTwistNames = new Set(canonicalBones.optionalTwist4.map(cfg => cfg.name));

export function validateGltfTwistConstraintsAndTracks(gltf, label = 'model.glb', options = {}) {
  assert(isRecord(gltf), `${label}: glTF JSON must be an object`);
  const nodes = gltf.nodes ?? [];
  const springs = gltf.extensions?.VRMC_springBone?.springs ?? [];
  const springJoints = new Set(springs.flatMap(spring => (spring.joints ?? []).map(joint => joint.node)));
  for (const [ai, anim] of (gltf.animations ?? []).entries()) {
    for (const [ci, channel] of (anim.channels ?? []).entries()) {
      const target = channel.target?.node;
      if (!Number.isInteger(target)) continue;
      const name = nodes[target]?.name;
      const context = `${label}: animations[${ai}].channels[${ci}]`;
      assert(!twistByName.has(name), `${context}: Twists must not be keyframed: ${name}`);
      assert(!springJoints.has(target), `${context}: Spring joints must not be keyframed: ${name ?? target}`);
    }
  }

  const joints = new Set((gltf.skins ?? []).flatMap(skin => skin.joints ?? []));
  const twists = [...joints].filter(i => twistByName.has(nodes[i]?.name));
  // A namesake outside the skin must not stand in for a joint in the palette.
  function boneIndex(name) {
    const matches = nodes.flatMap((node, i) => node.name === name ? [i] : []);
    const skinned = matches.filter(i => joints.has(i));
    const candidates = skinned.length ? skinned : matches;
    return candidates.length === 1 ? candidates[0] : undefined;
  }

  // Older bases have no leg drivers. A partially wired set is always invalid.
  const requireLegTwists = options.requireOptionalLegTwistConstraints !== false || twists.some(i =>
    legTwistNames.has(nodes[i].name) && Object.hasOwn(nodes[i].extensions ?? {}, 'VRMC_node_constraint'),
  );
  for (const i of twists) {
    const cfg = twistByName.get(nodes[i].name);
    if (!requireLegTwists && legTwistNames.has(cfg.name)) continue;
    const context = `${label}: ${cfg.name}`;
    const parents = nodes.filter(node => node.children?.includes(i));
    assert(
      parents.length === 1 && parents[0] === nodes[boneIndex(cfg.parent)],
      `${context}: expected parent ${cfg.parent}`,
    );
    assert(
      Array.isArray(gltf.extensionsUsed) && gltf.extensionsUsed.includes('VRMC_node_constraint'),
      `${context}: missing VRMC_node_constraint in extensionsUsed`,
    );
    const ext = nodes[i].extensions?.VRMC_node_constraint;
    assert(ext?.specVersion === '1.0', `${context}: expected VRMC_node_constraint specVersion "1.0"`);
    const roll = ext.constraint?.roll;
    assert(
      isRecord(ext.constraint) && Object.keys(ext.constraint).length === 1 &&
        isRecord(roll) && Object.keys(roll).length === 3,
      `${context}: expected a single roll constraint with source, rollAxis and weight`,
    );
    assert(
      Number.isInteger(roll.source) && roll.source === boneIndex(cfg.source),
      `${context}: expected roll source ${cfg.source}`,
    );
    assert(roll.rollAxis === cfg.rollAxis, `${context}: expected rollAxis "${cfg.rollAxis}"`);
    assert(roll.weight === cfg.weight, `${context}: expected roll weight ${cfg.weight}`);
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

export function validatePublicCatalogBoundary(catalog, label = 'assets-library/catalog.json') {
  assert(isRecord(catalog), `${label}: expected catalog object`);
  if (catalog.visibility !== undefined) {
    assert(
      catalog.visibility === 'public',
      `${label}: public catalog must not have visibility "${String(catalog.visibility)}"`,
    );
  }
  assert(isRecord(catalog.assets), `${label}: expected assets map`);
  for (const [key, entry] of Object.entries(catalog.assets)) {
    assert(isRecord(entry), `${label}: asset "${key}" must be an object`);
    if (entry.visibility !== undefined) {
      assert(
        entry.visibility === 'public',
        `${label}: public catalog asset "${key}" must not have visibility "${String(entry.visibility)}"`,
      );
    }
    if (Array.isArray(entry.files)) {
      for (const file of entry.files) {
        if (typeof file?.path === 'string') {
          assert(
            !PRIVATE_TUTOR_REFERENCE_RE.test(file.path) && !/(^|\/)reference(\/|$)/i.test(file.path),
            `${label}: asset "${key}" must never reference private path "${file.path}"`,
          );
        }
      }
    }
  }
}

export function assertNoTrackedLocalAssetsConfig(repoRoot = REPO_ROOT) {
  if (!existsSync(resolve(repoRoot, '.git'))) {
    return;
  }
  const trackedRaw = execFileSync('git', ['ls-files'], {
    cwd: repoRoot,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  const violations = trackedRaw
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(
      (line) =>
        line === LOCAL_ASSETS_CONFIG_FILENAME || line.endsWith(`/${LOCAL_ASSETS_CONFIG_FILENAME}`),
    );
  assert(
    violations.length === 0,
    `Local multi-root asset config must never be tracked in git (found: ${violations.join(', ')})`,
  );
}

export function extractGlbMeshVertexCounts(gltf, label = 'model.glb') {
  assert(isRecord(gltf), `${label}: glTF JSON must be an object`);
  const meshes = Array.isArray(gltf.meshes) ? gltf.meshes : [];
  const accessors = Array.isArray(gltf.accessors) ? gltf.accessors : [];
  const counts = {};
  for (let mi = 0; mi < meshes.length; mi++) {
    const mesh = meshes[mi];
    if (!isRecord(mesh) || typeof mesh.name !== 'string' || mesh.name.length === 0) continue;
    const prims = Array.isArray(mesh.primitives) ? mesh.primitives : [];
    let total = 0;
    for (let pi = 0; pi < prims.length; pi++) {
      const posIdx = prims[pi]?.attributes?.POSITION;
      assert(
        typeof posIdx === 'number' &&
          Number.isInteger(posIdx) &&
          posIdx >= 0 &&
          posIdx < accessors.length &&
          typeof accessors[posIdx]?.count === 'number',
        `${label}: mesh "${mesh.name}".primitives[${pi}] has invalid POSITION accessor ${String(posIdx)}`,
      );
      total += accessors[posIdx].count;
    }
    counts[mesh.name] = (counts[mesh.name] ?? 0) + total;
  }
  return counts;
}

function validateHeadNormalStdMetrics(sources, label) {
  for (const src of sources) {
    if (!isRecord(src)) continue;
    if (src.headNormalStd255 !== undefined) {
      assert(
        isFiniteNumber(src.headNormalStd255) && src.headNormalStd255 >= HEAD_NORMAL_MIN_STD_255,
        `${label}: headNormalStd255 (${String(src.headNormalStd255)}) must be >= ${HEAD_NORMAL_MIN_STD_255} (non-flat head_nrm detail)`,
      );
    }
    if (src.headNormalStd01 !== undefined) {
      assert(
        isFiniteNumber(src.headNormalStd01) && src.headNormalStd01 >= HEAD_NORMAL_MIN_STD_01,
        `${label}: headNormalStd01 (${String(src.headNormalStd01)}) must be >= ${HEAD_NORMAL_MIN_STD_01.toFixed(5)} (6/255 non-flat head_nrm detail)`,
      );
    }
    for (const key of ['headNormalStd', 'head_nrm_std']) {
      if (src[key] !== undefined) {
        assert(
          isFiniteNumber(src[key]) && src[key] >= HEAD_NORMAL_MIN_STD_01,
          `${label}: ${key} (${String(src[key])}) must be >= ${HEAD_NORMAL_MIN_STD_01.toFixed(5)} (non-flat head_nrm detail)`,
        );
      }
    }
  }
}

export function validateModularBaseGlb(gltf, label = 'base.glb', options = {}) {
  assert(isRecord(gltf), `${label}: glTF JSON must be an object`);
  const { hasKhrCharacter, springBoneLimitCount } = validateGltfKhrCharacterAndLimits(gltf, label);
  assert(hasKhrCharacter, `${label}: modular base GLB must declare KHR_character extension`);

  const nodes = Array.isArray(gltf.nodes) ? gltf.nodes : [];
  const skins = Array.isArray(gltf.skins) ? gltf.skins : [];
  assert(skins.length > 0, `${label}: modular base GLB must declare at least one skin`);
  const uniqueJoints = new Set();
  for (let si = 0; si < skins.length; si++) {
    const joints = Array.isArray(skins[si]?.joints) ? skins[si].joints : [];
    assert(joints.length > 0, `${label}: skin[${si}] must declare non-empty joints`);
    assert(
      joints.length <= MODULAR_BASE_MAX_SKIN_JOINTS,
      `${label}: skin[${si}] joint count ${joints.length} exceeds modular base limit ${MODULAR_BASE_MAX_SKIN_JOINTS}`,
    );
    for (const jIdx of joints) {
      assert(
        typeof jIdx === 'number' && Number.isInteger(jIdx) && jIdx >= 0 && jIdx < nodes.length,
        `${label}: skin[${si}] contains out-of-range joint node index ${String(jIdx)}`,
      );
      uniqueJoints.add(jIdx);
    }
  }
  assert(
    uniqueJoints.size <= MODULAR_BASE_MAX_SKIN_JOINTS,
    `${label}: total unique base skin joints ${uniqueJoints.size} exceeds modular base limit ${MODULAR_BASE_MAX_SKIN_JOINTS}`,
  );
  validateGltfTwistConstraintsAndTracks(gltf, label, options);

  const meshes = Array.isArray(gltf.meshes) ? gltf.meshes : [];
  const materials = Array.isArray(gltf.materials) ? gltf.materials : [];
  const textures = Array.isArray(gltf.textures) ? gltf.textures : [];
  const images = Array.isArray(gltf.images) ? gltf.images : [];
  const bufferViews = Array.isArray(gltf.bufferViews) ? gltf.bufferViews : null;

  const counts = extractGlbMeshVertexCounts(gltf, label);
  const headMesh = meshes.find((m) => isRecord(m) && m.name === 'Head');
  assert(headMesh, `${label}: modular base GLB is missing required "Head" mesh`);
  const bodyMesh = meshes.find((m) => isRecord(m) && m.name === 'Body');
  assert(bodyMesh, `${label}: modular base GLB is missing required "Body" mesh`);

  const headVertices = counts.Head ?? 0;
  const bodyVertices = counts.Body ?? 0;
  assert(
    headVertices > 0 && headVertices <= SPLIT_HEAD_MAX_VERTS,
    `${label}: Head vertex count ${headVertices} must be in [1, ${SPLIT_HEAD_MAX_VERTS}]`,
  );

  const headPrims = Array.isArray(headMesh.primitives) ? headMesh.primitives : [];
  assert(headPrims.length > 0, `${label}: Head mesh must have at least one primitive`);
  const requireHeadNormal = options.requireHeadNormal ?? options.tier !== 'mobile';
  let hasHeadNormalMap = false;

  for (let pi = 0; pi < headPrims.length; pi++) {
    const prim = headPrims[pi];
    const targets = Array.isArray(prim?.targets) ? prim.targets : [];
    assert(
      targets.length === SPLIT_HEAD_MORPH_COUNT,
      `${label}: Head.primitives[${pi}] must declare ${SPLIT_HEAD_MORPH_COUNT} ARKit morph targets, found ${targets.length}`,
    );
    for (let ti = 0; ti < targets.length; ti++) {
      const attrs = isRecord(targets[ti]) ? Object.keys(targets[ti]) : [];
      assert(
        attrs.length === 1 && attrs[0] === 'POSITION',
        `${label}: Head.primitives[${pi}].targets[${ti}] must be POSITION-only, found [${attrs.join(', ')}]`,
      );
    }

    const matIdx = prim?.material;
    const headMat =
      typeof matIdx === 'number' && Number.isInteger(matIdx) && matIdx >= 0 && matIdx < materials.length
        ? materials[matIdx]
        : null;
    if (requireHeadNormal || isRecord(headMat?.normalTexture)) {
      assert(
        isRecord(headMat) && isRecord(headMat.normalTexture),
        `${label}: Head.primitives[${pi}] material is missing required head_nrm normalTexture`,
      );
      const texIdx = headMat.normalTexture.index;
      assert(
        typeof texIdx === 'number' && Number.isInteger(texIdx) && texIdx >= 0 && texIdx < textures.length,
        `${label}: Head.primitives[${pi}] normalTexture.index (${String(texIdx)}) is invalid`,
      );
      if (headMat.normalTexture.scale !== undefined) {
        assert(
          isFiniteNumber(headMat.normalTexture.scale) && headMat.normalTexture.scale > 0,
          `${label}: Head.primitives[${pi}] normalTexture.scale must be > 0`,
        );
      }
      const tex = textures[texIdx];
      const imgIdx =
        typeof tex?.source === 'number'
          ? tex.source
          : typeof tex?.extensions?.KHR_texture_basisu?.source === 'number'
            ? tex.extensions.KHR_texture_basisu.source
            : -1;
      assert(
        Number.isInteger(imgIdx) && imgIdx >= 0 && imgIdx < images.length,
        `${label}: Head.primitives[${pi}] head_nrm texture[${texIdx}] does not reference a valid image`,
      );
      const img = images[imgIdx];
      if (bufferViews && img?.bufferView !== undefined) {
        const bv = bufferViews[img.bufferView];
        assert(
          isRecord(bv) && isFiniteNumber(bv.byteLength) && bv.byteLength > 0,
          `${label}: Head.primitives[${pi}] head_nrm image bufferView[${String(img.bufferView)}] must be non-empty`,
        );
      }
      validateHeadNormalStdMetrics([headMat.extras, img?.extras], label);
      hasHeadNormalMap = true;
    }
  }

  const bodyPrims = Array.isArray(bodyMesh.primitives) ? bodyMesh.primitives : [];
  assert(bodyPrims.length > 0, `${label}: Body mesh must have at least one primitive`);
  for (let pi = 0; pi < bodyPrims.length; pi++) {
    const prim = bodyPrims[pi];
    const targets = Array.isArray(prim?.targets) ? prim.targets : [];
    assert(
      targets.length === 0,
      `${label}: Body.primitives[${pi}] must have 0 morph targets, found ${targets.length}`,
    );
    assert(
      isRecord(prim?.attributes) && typeof prim.attributes._REGION_ID === 'number',
      `${label}: Body.primitives[${pi}] is missing required "_REGION_ID" 32-region bitmask attribute`,
    );
  }

  validateHeadNormalStdMetrics([gltf.extras, options.metadata], label);

  return {
    hasKhrCharacter,
    springBoneLimitCount,
    uniqueSkinJoints: uniqueJoints.size,
    headVertices,
    bodyVertices,
    hasHeadNormalMap,
  };
}

export function extractF3dtMeshVertexCounts(header, label = 'trait_basis.bin') {
  assert(isRecord(header), `${label}: F3DT header must be an object`);
  const counts = {};
  if (isRecord(header.meshes)) {
    for (const [meshName, info] of Object.entries(header.meshes)) {
      if (isRecord(info) && typeof info.vertexCount === 'number' && Number.isInteger(info.vertexCount)) {
        assert(info.vertexCount > 0, `${label}: F3DT mesh "${meshName}" vertexCount must be positive`);
        counts[meshName] = info.vertexCount;
      }
    }
  } else if (Array.isArray(header.meshes)) {
    for (const info of header.meshes) {
      if (
        isRecord(info) &&
        typeof info.name === 'string' &&
        typeof info.vertexCount === 'number' &&
        Number.isInteger(info.vertexCount)
      ) {
        assert(info.vertexCount > 0, `${label}: F3DT mesh "${info.name}" vertexCount must be positive`);
        counts[info.name] = info.vertexCount;
      }
    }
  }
  return counts;
}

export function validateBaseVertexCountParity({
  landmarks,
  glbByTier = {},
  f3dtByTier = {},
  scalpCapGlb = null,
  label = 'base',
  expectedAssetId = undefined,
  expectedBasisKind = undefined,
}) {
  const glbCountsByTier = {};
  for (const [tier, gltf] of Object.entries(glbByTier)) {
    if (gltf) {
      glbCountsByTier[tier] = extractGlbMeshVertexCounts(gltf, `${label} (${tier} GLB)`);
    }
  }
  const f3dtCountsByTier = {};
  for (const [tier, header] of Object.entries(f3dtByTier)) {
    if (header) {
      if (expectedAssetId && typeof header.assetId === 'string') {
        assert(
          header.assetId === expectedAssetId,
          `${label} (${tier} F3DT): assetId "${header.assetId}" !== expected "${expectedAssetId}"`,
        );
      }
      if (expectedBasisKind && header.traits !== undefined) {
        const detectedKind = detectTraitBasisKind(header, `${label} (${tier} F3DT)`);
        assert(
          detectedKind === expectedBasisKind,
          `${label} (${tier} F3DT): expected ${expectedBasisKind}, got ${detectedKind}`,
        );
      }
      f3dtCountsByTier[tier] = extractF3dtMeshVertexCounts(header, `${label} (${tier} F3DT)`);
    }
  }

  if (isRecord(landmarks)) {
    if (expectedAssetId && typeof landmarks.assetId === 'string') {
      assert(
        landmarks.assetId === expectedAssetId,
        `${label}: landmarks.assetId "${landmarks.assetId}" !== expected "${expectedAssetId}"`,
      );
    }
    if (typeof landmarks.assetId === 'string') {
      for (const [tier, header] of Object.entries(f3dtByTier)) {
        if (isRecord(header) && typeof header.assetId === 'string') {
          assert(
            header.assetId === landmarks.assetId,
            `${label}: ${tier} F3DT assetId "${header.assetId}" !== landmarks.assetId "${landmarks.assetId}"`,
          );
        }
      }
    }
  }

  // 1. Every F3DT tier binary must match its corresponding tier GLB mesh vertex counts.
  for (const [tier, f3dtCounts] of Object.entries(f3dtCountsByTier)) {
    const glbCounts = glbCountsByTier[tier];
    if (!glbCounts) continue;
    for (const [meshName, f3dtCount] of Object.entries(f3dtCounts)) {
      assert(
        meshName in glbCounts,
        `${label}: ${tier} F3DT references mesh "${meshName}" (${f3dtCount} verts) missing from ${tier} GLB`,
      );
      assert(
        glbCounts[meshName] === f3dtCount,
        `${label}: ${tier} mesh "${meshName}" vertex count mismatch between GLB (${glbCounts[meshName]}) and F3DT (${f3dtCount})`,
      );
    }
  }

  if (!isRecord(landmarks)) {
    return { glbCountsByTier, f3dtCountsByTier };
  }

  // 2. Top-level landmarks headVertexCount / bodyVertexCount vs desktop (or primary) GLB.
  const primaryTier = glbCountsByTier.desktop
    ? 'desktop'
    : Object.keys(glbCountsByTier)[0];
  if (primaryTier) {
    const primaryCounts = glbCountsByTier[primaryTier];
    if (isFiniteNumber(landmarks.headVertexCount) && 'Head' in primaryCounts) {
      assert(
        landmarks.headVertexCount === primaryCounts.Head,
        `${label}: landmarks.headVertexCount (${landmarks.headVertexCount}) !== ${primaryTier} GLB Head (${primaryCounts.Head})`,
      );
    }
    if (isFiniteNumber(landmarks.bodyVertexCount) && 'Body' in primaryCounts) {
      assert(
        landmarks.bodyVertexCount === primaryCounts.Body,
        `${label}: landmarks.bodyVertexCount (${landmarks.bodyVertexCount}) !== ${primaryTier} GLB Body (${primaryCounts.Body})`,
      );
    }
  }

  // 3. Top-level landmarks scalpVertexCount vs scalp_cap_glb.
  if (isFiniteNumber(landmarks.scalpVertexCount) && scalpCapGlb) {
    const scalpCounts = extractGlbMeshVertexCounts(scalpCapGlb, `${label} (scalp_cap_glb)`);
    const actualScalp =
      'Scalp_Cap' in scalpCounts
        ? scalpCounts.Scalp_Cap
        : Object.values(scalpCounts).reduce((acc, n) => acc + n, 0);
    assert(
      landmarks.scalpVertexCount === actualScalp,
      `${label}: landmarks.scalpVertexCount (${landmarks.scalpVertexCount}) !== scalp_cap_glb (${actualScalp})`,
    );
  }

  // 4. Tiered landmarks.vertexCountsByTier vs each tier's GLB and F3DT binary.
  if (landmarks.vertexCountsByTier !== undefined) {
    assert(
      isRecord(landmarks.vertexCountsByTier),
      `${label}: landmarks.vertexCountsByTier must be an object`,
    );
    for (const [tier, tierCounts] of Object.entries(landmarks.vertexCountsByTier)) {
      assert(
        isRecord(tierCounts),
        `${label}: landmarks.vertexCountsByTier.${tier} must be an object`,
      );
      const glbCounts = glbCountsByTier[tier];
      if (glbCounts) {
        for (const [meshName, expectedCount] of Object.entries(tierCounts)) {
          assert(
            typeof expectedCount === 'number' && Number.isInteger(expectedCount) && expectedCount >= 0,
            `${label}: landmarks.vertexCountsByTier.${tier}.${meshName} must be a non-negative integer`,
          );
          assert(
            meshName in glbCounts,
            `${label}: landmarks.vertexCountsByTier.${tier} declares "${meshName}" (${expectedCount}) missing from ${tier} GLB`,
          );
          assert(
            glbCounts[meshName] === expectedCount,
            `${label}: landmarks.vertexCountsByTier.${tier}.${meshName} (${expectedCount}) !== ${tier} GLB (${glbCounts[meshName]})`,
          );
        }
      }
      const f3dtCounts = f3dtCountsByTier[tier];
      if (f3dtCounts) {
        for (const [meshName, f3dtCount] of Object.entries(f3dtCounts)) {
          if (meshName in tierCounts) {
            assert(
              tierCounts[meshName] === f3dtCount,
              `${label}: landmarks.vertexCountsByTier.${tier}.${meshName} (${tierCounts[meshName]}) !== ${tier} F3DT (${f3dtCount})`,
            );
          }
        }
      }
    }
  }

  return { glbCountsByTier, f3dtCountsByTier };
}

export function validateWave2RecipeSchema(recipeSchema, label = 'contracts/avatar-recipe.schema.json') {
  assert(isRecord(recipeSchema), `${label}: expected schema object`);
  const wearableProps = recipeSchema.properties?.wearables?.properties;
  assert(isRecord(wearableProps), `Missing wearables.properties in ${label}`);

  const hair = wearableProps.hair;
  assert(
    isRecord(hair) &&
      hair.type === 'string' &&
      Array.isArray(hair.enum) &&
      hair.enum.length === CANONICAL_HAIRSTYLES.length &&
      CANONICAL_HAIRSTYLES.every((style) => hair.enum.includes(style)),
    `wearables.properties.hair must define all ${CANONICAL_HAIRSTYLES.length} canonical hairstyles in ${label}`,
  );

  for (const slot of ['tops', 'bottoms', 'suit']) {
    const slotDef = wearableProps[slot];
    assert(
      isRecord(slotDef) &&
        Array.isArray(slotDef.type) &&
        slotDef.type.includes('string') &&
        slotDef.type.includes('null'),
      `wearables.properties.${slot} must allow ["string", "null"] in ${label}`,
    );
  }

  const visorOpacity = wearableProps.visorOpacity;
  assert(
    isRecord(visorOpacity) &&
      visorOpacity.type === 'number' &&
      visorOpacity.minimum === WAVE2_VISOR_MIN_OPACITY &&
      visorOpacity.maximum === WAVE2_VISOR_MAX_OPACITY &&
      visorOpacity.default === WAVE2_VISOR_DEFAULT_OPACITY,
    `wearables.properties.visorOpacity must define number bounds [${WAVE2_VISOR_MIN_OPACITY}, ${WAVE2_VISOR_MAX_OPACITY}] with default ${WAVE2_VISOR_DEFAULT_OPACITY} in ${label}`,
  );

  const hairMode = wearableProps.hairMode;
  assert(
    isRecord(hairMode) &&
      hairMode.type === 'string' &&
      Array.isArray(hairMode.enum) &&
      hairMode.enum.length === WAVE2_HAIR_MODES.length &&
      WAVE2_HAIR_MODES.every((mode) => hairMode.enum.includes(mode)) &&
      hairMode.default === 'tuck',
    `wearables.properties.hairMode must define string enum ["tuck", "hide"] with default "tuck" in ${label}`,
  );

  const bodyType = recipeSchema.properties?.bodyType;
  assert(
    isRecord(bodyType) &&
      bodyType.type === 'string' &&
      Array.isArray(bodyType.enum) &&
      bodyType.enum.includes('masculine') &&
      bodyType.enum.includes('feminine') &&
      bodyType.default === 'masculine',
    `properties.bodyType must define ["masculine", "feminine"] with default "masculine" in ${label}`,
  );

  assert(
    isRecord(recipeSchema.properties?.faceFeatures?.properties) &&
      isRecord(recipeSchema.properties?.skinDetails?.properties),
    `Expected faceFeatures and skinDetails subschemas in ${label}`,
  );
}

export function validateRigidSocketGlb(gltf, options = {}, label = 'model.glb') {
  assert(isRecord(gltf), `${label}: glTF JSON must be an object`);
  const skins = Array.isArray(gltf.skins) ? gltf.skins : [];
  assert(skins.length === 0, `${label}: rigid socket GLB must have 0 skins, found ${skins.length}`);

  const nodes = Array.isArray(gltf.nodes) ? gltf.nodes : [];
  for (let i = 0; i < nodes.length; i++) {
    assert(
      nodes[i]?.skin === undefined,
      `${label}: rigid socket node[${i}] ("${nodes[i]?.name ?? ''}") must not reference a skin`,
    );
  }

  const meshes = Array.isArray(gltf.meshes) ? gltf.meshes : [];
  for (let mi = 0; mi < meshes.length; mi++) {
    const prims = Array.isArray(meshes[mi]?.primitives) ? meshes[mi].primitives : [];
    for (let pi = 0; pi < prims.length; pi++) {
      const attrs = isRecord(prims[pi]?.attributes) ? prims[pi].attributes : {};
      for (const sem of Object.keys(attrs)) {
        assert(
          !/^JOINTS_\d+$/.test(sem),
          `${label}: rigid socket mesh[${mi}].primitives[${pi}] must not contain skinning attribute ${sem}`,
        );
      }
    }
  }

  const expectedSocket = options.expectedSocket;
  const scenes = Array.isArray(gltf.scenes) ? gltf.scenes : [];
  const extraSources = [];
  if (isRecord(gltf.extras)) {
    extraSources.push({ ctx: 'root', extras: gltf.extras });
  }
  for (let si = 0; si < scenes.length; si++) {
    if (isRecord(scenes[si]?.extras)) {
      extraSources.push({ ctx: `scenes[${si}]`, extras: scenes[si].extras });
    }
  }
  for (let ni = 0; ni < nodes.length; ni++) {
    if (isRecord(nodes[ni]?.extras)) {
      extraSources.push({ ctx: `nodes[${ni}](${nodes[ni]?.name ?? ''})`, extras: nodes[ni].extras });
    }
  }

  let matchedSocket = null;
  for (const src of extraSources) {
    const { mount, socket } = src.extras;
    if (mount !== undefined) {
      assert(
        mount === 'rigid',
        `${label}: ${src.ctx}.extras.mount must be "rigid", got ${JSON.stringify(mount)}`,
      );
    }
    if (socket !== undefined) {
      assert(
        typeof socket === 'string' && RIGID_SOCKET_NAME_RE.test(socket),
        `${label}: ${src.ctx}.extras.socket must match ^Socket_[A-Za-z0-9_]+$, got ${JSON.stringify(socket)}`,
      );
      if (expectedSocket !== undefined) {
        assert(
          socket === expectedSocket,
          `${label}: ${src.ctx}.extras.socket must be "${expectedSocket}", got "${socket}"`,
        );
      }
    }
    if (mount === 'rigid' && typeof socket === 'string' && RIGID_SOCKET_NAME_RE.test(socket)) {
      if (expectedSocket === undefined || socket === expectedSocket) {
        matchedSocket = socket;
      }
    }
  }

  assert(
    matchedSocket !== null,
    expectedSocket
      ? `${label}: expected root/node extras with mount="rigid" and socket="${expectedSocket}"`
      : `${label}: expected root/node extras with mount="rigid" and socket matching ^Socket_[A-Za-z0-9_]+$`,
  );

  return { socket: matchedSocket };
}

export function validateForeheadGogglesEntry(entry, label = 'forehead-goggles') {
  assert(isRecord(entry), `${label}: expected asset entry object`);
  if (!isRecord(entry.metadata) || entry.metadata.positioning !== 'socket_plus_hair_clearance') {
    return { wave2: false, glbCount: 0 };
  }
  assert(Array.isArray(entry.files), `${label}: expected files array`);

  const fitFiles = entry.files.filter(
    (f) => typeof f?.path === 'string' && /(^|\/)fits(\/|$)/.test(f.path),
  );
  assert(
    fitFiles.length === 0,
    `${label}: Wave 2 forehead-goggles (positioning="socket_plus_hair_clearance") must not contain fits/* duplicate paths (found: ${fitFiles.map((f) => f.path).join(', ')})`,
  );

  const glbFiles = entry.files.filter(
    (f) => typeof f?.path === 'string' && f.path.toLowerCase().endsWith('.glb'),
  );
  assert(
    glbFiles.length >= 1 && glbFiles.length <= 2,
    `${label}: Wave 2 forehead-goggles must declare at most 2 tier GLBs (desktop + mobile), found ${glbFiles.length}`,
  );

  const seenTiers = new Set();
  for (const glb of glbFiles) {
    if (glb.tier !== undefined) {
      assert(
        glb.tier === 'desktop' || glb.tier === 'mobile',
        `${label}: Wave 2 forehead-goggles GLB "${glb.path}" tier must be "desktop" or "mobile", got "${glb.tier}"`,
      );
      assert(
        !seenTiers.has(glb.tier),
        `${label}: Wave 2 forehead-goggles has duplicate "${glb.tier}" GLB entries`,
      );
      seenTiers.add(glb.tier);
    }
  }

  return { wave2: true, glbCount: glbFiles.length };
}

export function validateExplorerHelmetEntry(entry, label = 'explorer-helmet') {
  assert(isRecord(entry), `${label}: expected asset entry object`);
  const meta = entry.metadata;
  assert(isRecord(meta), `${label}: expected metadata object`);
  assert(meta.mount === 'rigid', `${label}: metadata.mount must be "rigid", got ${JSON.stringify(meta.mount)}`);
  assert(
    meta.socket === 'Socket_Head',
    `${label}: metadata.socket must be "Socket_Head", got ${JSON.stringify(meta.socket)}`,
  );
  assert(
    Array.isArray(meta.hairModes) &&
      meta.hairModes.includes('tuck') &&
      meta.hairModes.includes('hide'),
    `${label}: metadata.hairModes must include both "tuck" and "hide"`,
  );
  assert(isRecord(meta.visor), `${label}: expected metadata.visor object`);
  assert(
    meta.visor.minOpacity === WAVE2_VISOR_MIN_OPACITY,
    `${label}: metadata.visor.minOpacity must be ${WAVE2_VISOR_MIN_OPACITY}, got ${JSON.stringify(meta.visor.minOpacity)}`,
  );
  assert(
    meta.visor.maxOpacity === WAVE2_VISOR_MAX_OPACITY,
    `${label}: metadata.visor.maxOpacity must be ${WAVE2_VISOR_MAX_OPACITY}, got ${JSON.stringify(meta.visor.maxOpacity)}`,
  );

  const helmetGlbs = (Array.isArray(entry.files) ? entry.files : []).filter(
    (f) => typeof f?.path === 'string' && /(^|\/)explorer_helmet_[^/]+\.glb$/i.test(f.path),
  );
  assert(
    helmetGlbs.length >= 1,
    `${label}: expected at least one explorer_helmet_*.glb file entry`,
  );

  return { glbCount: helmetGlbs.length };
}

export function validateExplorerHelmetGlb(gltf, label = 'explorer_helmet.glb') {
  validateRigidSocketGlb(gltf, { expectedSocket: 'Socket_Head' }, label);

  const meshes = Array.isArray(gltf.meshes) ? gltf.meshes : [];
  const nodes = Array.isArray(gltf.nodes) ? gltf.nodes : [];
  const materials = Array.isArray(gltf.materials) ? gltf.materials : [];

  const nodeNamesByMesh = new Map();
  for (const node of nodes) {
    if (typeof node?.mesh === 'number' && typeof node?.name === 'string') {
      const list = nodeNamesByMesh.get(node.mesh) ?? [];
      list.push(node.name);
      nodeNamesByMesh.set(node.mesh, list);
    }
  }

  const shellPrims = [];
  const visorPrims = [];
  for (let mi = 0; mi < meshes.length; mi++) {
    const mesh = meshes[mi];
    if (!isRecord(mesh)) continue;
    const prims = Array.isArray(mesh.primitives) ? mesh.primitives : [];
    const meshNames = [
      ...(typeof mesh.name === 'string' ? [mesh.name] : []),
      ...(nodeNamesByMesh.get(mi) ?? []),
    ];
    for (let pi = 0; pi < prims.length; pi++) {
      const prim = prims[pi];
      if (!isRecord(prim)) continue;
      const matName =
        typeof prim.material === 'number' && isRecord(materials[prim.material])
          ? materials[prim.material].name
          : undefined;
      const primNames = [
        ...meshNames,
        ...(typeof prim.name === 'string' ? [prim.name] : []),
        ...(typeof prim.extras?.name === 'string' ? [prim.extras.name] : []),
        ...(typeof prim.extras?.part === 'string' ? [prim.extras.part] : []),
        ...(typeof matName === 'string' ? [matName] : []),
      ];
      const primKey = `${mi}:${pi}`;
      if (primNames.includes('Helmet_Shell')) shellPrims.push(primKey);
      if (primNames.includes('Helmet_Visor')) visorPrims.push(primKey);
    }
  }

  assert(
    shellPrims.length > 0,
    `${label}: explorer-helmet GLB is missing required "Helmet_Shell" mesh or primitive`,
  );
  assert(
    visorPrims.length > 0,
    `${label}: explorer-helmet GLB is missing required "Helmet_Visor" mesh or primitive`,
  );
  assert(
    shellPrims.some((s) => visorPrims.some((v) => v !== s)),
    `${label}: "Helmet_Shell" and "Helmet_Visor" must be distinct meshes or primitives`,
  );

  return {
    socket: 'Socket_Head',
    shellPrimitives: shellPrims.length,
    visorPrimitives: visorPrims.length,
  };
}

const FACE_MAPS = {
  cosmetic_decal_ktx2: [512, 512, 1],
  micro_pore_ktx2: [128, 128, 0],
  wrinkle_ktx2: [128, 128, 0],
};

const MARK_BOXES = {
  brow_scar: [0.55, 0.22, 0.72, 0.36],
  cheek_scar: [0.24, 0.43, 0.42, 0.56],
  nose_bridge_band: [0.42, 0.36, 0.58, 0.44],
};

function validateLdrTexture(path, width, height, { color = false, rgba = false, standalone = false, etc1s = false, bytes = readFileSync(path) } = {}) {
  assert(bytes.length >= 104 && bytes.subarray(0, 12).toString('hex') === 'ab4b5458203230bb0d0a1a0a',
    `${path}: expected a KTX2 texture`);
  const levels = Math.floor(Math.log2(Math.max(width, height))) + 1;
  const header = [0, 1, width, height, 0, 0, 1, levels, etc1s ? 1 : 2];
  assert(header.every((value, i) => bytes.readUInt32LE(12 + i * 4) === value),
    `${path}: expected ${width}x${height} with a complete LDR mip chain`);
  const dfd = bytes.readUInt32LE(48);
  assert(dfd >= 80 + 24 * levels && dfd + 44 <= bytes.length && bytes.readUInt32LE(52) === 44,
    `${path}: bad DFD range`);
  const format = etc1s ? [163, 1, 2, 0, 3, 3, 0, 0, 8] : [166, color || standalone ? 1 : 0, color ? 2 : 1, 0, 3, 3, 0, 0, 16];
  assert(format.every((v, i) => bytes[dfd + 12 + i] === v) && bytes[dfd + 31] === (rgba ? 3 : 0),
    `${path}: invalid LDR channel or color space descriptor`);
  let limit = bytes.length;
  for (let i = 0; i < levels; i++) {
    const [offset, length, raw] = [0, 8, 16].map(k => Number(bytes.readBigUInt64LE(80 + 24 * i + k)));
    const blocks = size => Math.ceil(Math.max(1, size >> i) / 4);
    const validEncoding = etc1s ? (raw === 0 && length > 0) :
      (raw === 16 * blocks(width) * blocks(height) && length >= 4 && bytes.readUInt32LE(offset) === 0xfd2fb528);
    assert(validEncoding && offset >= dfd + 44 && offset + length <= limit,
    `${path}: bad KTX2 level ${i}`);
    limit = offset;
  }
}

const WARDROBE = {
  'explorer-tshirt': ['tops', 'Explorer_Tshirt', 2200],
  'explorer-field-pants': ['bottoms', 'Explorer_Field_Pants', 2600],
  'explorer-boots': ['boots', 'Explorer_Boots', 1800],
  'explorer-tech-jacket': ['outerwear', 'Explorer_Tech_Jacket'],
  'explorer-ceramic-suit': ['suit', 'Explorer_Ceramic_Suit'],
  'explorer-survey-cloak': ['backAccessory', 'Cloak_Yoke'],
  'forehead-goggles': ['headAccessory', 'Forehead_Goggles'],
  'explorer-helmet': ['headAccessory', 'Helmet_Shell'],
};
const GARMENT_DYES = { R: 'suitPrimaryHex', G: 'suitSecondaryHex', B: 'suitAccentHex', A: 'metalTrimHex' };
const BROADCAST_WHITE = ['#24313f', '#f5f4f0', '#e5c37a', '#6c7176'];
const SURVEY_CLOTH = {
  panelMesh: 'Cloak_Panel', yokeMesh: 'Cloak_Yoke', anchorBone: 'upperChest', vertexCount: 256,
  pinUvVThreshold: 0.93, maxDistanceM: 0.034, particleRadiusM: 0.009, damping: 0.036,
  poseDamping: 0.168, friction: 0.14, substeps: 1, iterations: 2, stretchCompliance: 1e-5,
  bendCompliance: 1.18, hullBones: ['hips', 'spine', 'chest', 'upperChest', 'leftUpperLeg',
    'rightUpperLeg', 'leftLowerLeg', 'rightLowerLeg', 'leftUpperArm', 'rightUpperArm'],
  skinMarginM: 0.024, fallback: 'VRMC_springBone', maxActivePanels: 1,
};

export function validateSurveyCloth(config, label = 'explorer-survey-cloak') {
  for (const [key, expected] of Object.entries(SURVEY_CLOTH)) {
    assert(JSON.stringify(config?.[key]) === JSON.stringify(expected), label + ': invalid clothSim.' + key);
  }
}

export function validateWardrobeEntry(entry) {
  const id = entry?.id;
  assert(Object.hasOwn(WARDROBE, id) && entry.category === 'wearable', 'Invalid wardrobe identity');
  const [slot, mesh] = WARDROBE[id], meta = entry.metadata;
  const rigid = slot === 'headAccessory';
  assert(meta?.slot === slot && isRecord(meta.fits), id + ': incorrect slot or missing fits');
  const bases = [...MODULAR_BASE_ASSET_IDS];
  for (const base of bases) {
    const alias = base.slice('protagonist-'.length);
    assert(meta.fits[alias] === base, id + ': missing fit for ' + base);
    if (rigid) {
      const fit = meta.headFits?.[base];
      assert(meta.socket === 'Socket_Head' && meta.mount === 'rigid' && meta.parentBone === 'head' &&
        isVec3(fit?.scale) && fit.scale.every(x => x > 0) && isVec3(fit.offsetM), id + ': invalid head fit');
    } else {
      assert(meta.cageMesh === mesh && meta.cageRecordBytes === 20 && meta.regionCount === 32 &&
        isRecord(meta.fitFiles?.[base]), id + ': invalid caged fit for ' + base);
    }
  }
  if (id !== 'forehead-goggles') {
    assert(meta.tintMode === 'garment-rgba' && meta.tintMaskRole === 'tint_ktx2' &&
      Object.entries(GARMENT_DYES).every(([k, v]) => meta.tintChannels?.[k] === v),
    id + ': expected independent linear RGBA dyes');
  }
  if (id === 'explorer-ceramic-suit' || id === 'explorer-helmet') {
    const calibration = meta.broadcastWhite;
    assert(calibration?.ceramicChannel === 'G' && calibration.neutralAlbedo === 240 &&
      Object.values(GARMENT_DYES).every((k, i) => calibration.palette?.[k] === BROADCAST_WHITE[i] &&
        meta.defaultTints?.[k] === BROADCAST_WHITE[i]), id + ': invalid Broadcast White calibration');
  }
  if (id === 'explorer-survey-cloak') validateSurveyCloth(meta.clothSim);
  const files = entry.files;
  assert(new Set(files.map(f => f.path)).size === files.length &&
    new Set(files.map(f => f.role + '/' + f.tier)).size === files.length, id + ': duplicate delivery');
  for (const tier of ['desktop', 'mobile']) {
    const lookup = role => files.find(f => f.role === role && f.tier === tier);
    const tint = lookup('tint_ktx2');
    if (id !== 'forehead-goggles') assert(tint?.path.endsWith('.ktx2'), id + ': missing ' + tier + ' tint');
    if (rigid) {
      assert(lookup(id === 'forehead-goggles' ? 'goggles_glb' : 'helmet_glb')?.path.endsWith('.glb'),
        id + ': missing shared rigid ' + tier + ' GLB');
      continue;
    }
    for (const base of bases) {
      const prefix = base.slice('protagonist-'.length) + '_';
      const fit = meta.fitFiles[base][tier];
      assert(fit?.glb?.endsWith('.glb') && fit.glb === lookup(prefix + 'glb')?.path &&
        fit.cage === lookup(prefix + 'cage_bin')?.path && fit.cage === fit.glb.replace(/\.glb$/, '.cage.bin') &&
        fit.deleteGroup === lookup(prefix + 'delete_json')?.path &&
        fit.deleteGroup === fit.glb.replace(/\.glb$/, '.delete.json') && fit.tintMask === tint.path &&
        Number.isInteger(fit.triangles) && fit.triangles > 0,
      id + ': incomplete or mismatched sidecars for ' + base + '/' + tier);
      const limit = WARDROBE[id][2];
      if (tier === 'mobile' && limit) assert(fit.triangles <= limit, id + ': mobile triangle budget exceeded');
    }
  }
  return { bases, rigid };
}

function packedWardrobeMesh(file) {
  const bytes = readFileSync(resolve(ASSETS_DIR, file));
  const gltf = parseGlbJsonChunk(bytes, file);
  const offset = 28 + bytes.readUInt32LE(12);
  function payload(start, length) {
    const i = offset + (start ?? 0);
    assert(i >= offset && length > 0 && i + length <= bytes.length, file + ': truncated BIN view');
    return bytes.subarray(i, i + length);
  }
  function stream(index, width, Type = Float32Array) {
    const a = gltf.accessors[index];
    const v = gltf.bufferViews[a.bufferView];
    const ext = v.extensions?.EXT_meshopt_compression;
    const components = { 5121: Uint8Array, 5123: Uint16Array, 5126: Float32Array };
    const stride = width * Type.BYTES_PER_ELEMENT, start = a.byteOffset ?? 0;
    assert(components[a.componentType] === Type && a.type === (width === 1 ? 'SCALAR' : 'VEC' + width) &&
      ext?.buffer === 0 && ext.mode === (width === 1 && stride === 2 ? 'TRIANGLES' : 'ATTRIBUTES') &&
      start >= 0 && start % ext.byteStride === 0 && start + a.count * ext.byteStride <= v.byteLength &&
      ext.byteStride === Math.max(stride, ext.mode === 'ATTRIBUTES' ? 4 : 2) &&
      v.byteLength === ext.count * ext.byteStride,
    file + ': bad Meshopt stream ' + index);
    const decoded = new Uint8Array(v.byteLength);
    MeshoptDecoder.decodeGltfBuffer(decoded, ext.count, ext.byteStride,
      payload(ext.byteOffset, ext.byteLength), ext.mode, ext.filter);
    if (stride === 1) return Uint8Array.from({length: a.count}, (_,i) => decoded[start + ext.byteStride*i]);
    const values = new Type(decoded.buffer, start, a.count * width);
    assert(values.every(Number.isFinite), file + ': non-finite data in accessor ' + index);
    return values;
  }
  function primitive(name) {
    const objects = gltf.meshes.filter(m => m.name === name);
    assert(objects.length === 1 && objects[0].primitives.length === 1,
      file + ': expected one ' + name + ' primitive');
    const p = objects[0].primitives[0];
    assert((p.mode ?? 4) === 4 && gltf.accessors[p.indices]?.count % 3 === 0, file + ': expected triangles');
    return p;
  }
  function image(texture) {
    const img = gltf.images[gltf.textures[texture.index].extensions.KHR_texture_basisu.source];
    const v = gltf.bufferViews[img.bufferView];
    assert(v.buffer === 0 && img.mimeType === 'image/ktx2', file + ': expected embedded KTX2');
    return payload(v.byteOffset, v.byteLength);
  }
  return { gltf, stream, primitive, image, file };
}

export function validateWardrobeDelete(cut, base, tier, body) {
  const label = base + '/' + tier;
  assert(cut.asset === base && cut.tier === tier && cut.primitive === 'Body' && cut.index_space === 'packed',
    label + ': wrong deletion target');
  for (const [key, plural] of [['triangle', 'triangles'], ['vertex', 'vertices']]) {
    const count = cut['source_' + plural], ids = cut[key + '_indices'];
    assert(Number.isSafeInteger(count) && count > 0 && Array.isArray(ids) &&
      ids.length === cut[plural + '_pruned'] && count - ids.length === cut[plural + '_after_bake'] &&
      ids.every((i, j) => Number.isInteger(i) && i >= 0 && i < count && (!j || i > ids[j - 1])),
    label + ': invalid packed ' + key + ' indices');
  }
  assert(Array.isArray(cut.hiddenRegions) && cut.hiddenRegions.every((i, j, a) =>
    Number.isInteger(i) && i >= 1 && i < 32 && (!j || i > a[j - 1])) &&
    cut.hideRegionMask === cut.hiddenRegions.reduce((v, i) => v + 2 ** i, 0), label + ': bad region mask');
  if (body) {
    const { regions, indices } = body;
    assert(cut.source_vertices === regions.length && cut.source_triangles * 3 === indices.length,
      label + ': stale Body topology');
    const visible = new Uint8Array(regions.length);
    const deleted = new Set(cut.triangle_indices);
    const whole = new Set(regions);
    for (let i = 0; i < indices.length; i += 3) {
      if (deleted.has(i / 3)) continue;
      whole.delete(regions[indices[i]]);
      visible[indices[i]] = visible[indices[i+1]] = visible[indices[i+2]] = 1;
    }
    assert(cut.vertex_indices.every(i => !visible[i]) && visible.reduce((a,b) => a+b, 0) === cut.vertices_after_bake &&
      whole.size === cut.hiddenRegions.length && cut.hiddenRegions.every(i => whole.has(i)),
    label + ': delete group does not match the remaining region triangles');
  }
}

function validateCage(bytes, count, sourceCount, label) {
  assert(bytes.length === 20 * count, label + ': expected one cage record per packed vertex');
  for (let i = 0; i < bytes.length; i += 20) {
    const a = bytes.readFloatLE(i + 4), b = bytes.readFloatLE(i + 8), c = bytes.readFloatLE(i + 12);
    assert(bytes.readUInt32LE(i) < sourceCount && Math.min(a, b, c) >= 0 && Math.max(a, b, c) <= 1 &&
      Math.abs(a + b + c - 1) <= 5e-7 && Number.isFinite(bytes.readFloatLE(i + 16)),
    label + ': invalid cage record ' + i/20);
  }
}

function validateWardrobeSkin(model, name) {
  const { gltf, stream, primitive, file } = model;
  const p = primitive(name), a = p.attributes;
  const n = gltf.accessors[a.POSITION].count;
  const nodes = gltf.nodes.filter(node => gltf.meshes[node.mesh]?.name === name);
  assert(nodes.length === 1 && nodes[0].skin === 0 && gltf.skins.length === 1 &&
    gltf.skins[0].joints.length <= 96 && a.JOINTS_1 === undefined && a.WEIGHTS_1 === undefined,
  file + ': invalid skin palette or influence count');
  const joints = stream(a.JOINTS_0, 4, Uint16Array), weights = stream(a.WEIGHTS_0, 4);
  const indices = stream(p.indices, 1, Uint16Array);
  const positions = stream(a.POSITION, 3);
  const uv = stream(a.TEXCOORD_0, 2);
  assert(indices.every(i => i < n) && joints.length === n*4 && weights.length === n*4 && uv.length === n*2 &&
    stream(a.NORMAL, 3).length === n*3 && stream(a.TANGENT, 4).length === n*4 &&
    joints.every(i => i < gltf.skins[0].joints.length) && weights.every(w => w >= 0 && w <= 1),
  file + ': invalid skin or shading stream');
  for (let k = 0; k < weights.length; k += 4) {
    assert(Math.abs(weights[k] + weights[k+1] + weights[k+2] + weights[k+3] - 1) <= 1e-5,
      file + ': unnormalized skin weights');
  }
  return { p, n, uv, indices, positions, weights, joints, extras: nodes[0].extras };
}

function validateDrape(model, yoke) {
  const { gltf, stream, file } = model;
  const panel = validateWardrobeSkin(model, 'Cloak_Panel');
  validateSurveyCloth(gltf.scenes[gltf.scene ?? 0].extras?.clothSim, file);
  const spring = gltf.extensions?.VRMC_springBone;
  const used = gltf.extensionsUsed;
  const names = gltf.skins[0].joints.map(i => gltf.nodes[i].name);
  assert(used.includes('VRMC_springBone') && used.includes('VRMC_springBone_limit') &&
    spring?.specVersion === '1.0' && spring.springs.length >= 4 && spring.springs.length <= 6 &&
    gltf.meshes.length === 2 && panel.n === SURVEY_CLOTH.vertexCount && panel.n >= 240 && panel.n <= 280 &&
    panel.extras?.clothPanel === true && !panel.extras.cage && !panel.extras.deleteGroup &&
    gltf.nodes.filter(node => node.extras?.clothPanel).length === 1 &&
    names.length > 64 && names.length <= 82, file + ': invalid survey drape');
  const colliders = new Set();
  for (const { node, shape } of spring.colliders) {
    const body = gltf.nodes[node]?.name, geom = shape.capsule ?? shape.sphere;
    assert(names.slice(0,64).includes(body) && isVec3(geom?.offset) && geom.radius > 0 &&
      (!shape.capsule || isVec3(geom.tail)), file + ': malformed spring collider');
    colliders.add(body);
  }
  for (const name of ['hips','upperChest','leftUpperLeg','rightUpperLeg','leftLowerLeg','rightLowerLeg',
    'leftFoot', 'rightFoot']) {
    assert(colliders.has(name), file + ': missing collider for ' + name);
  }
  const springNodes = new Set();
  for (const chain of spring.springs) {
    assert(chain.joints.length >= 3 && chain.joints.length <= 4 &&
      gltf.nodes[gltf.skins[0].joints[names.indexOf('upperChest')]].children.includes(chain.joints[0].node),
    file + ': drape chain must hang from upperChest');
    const active = new Set(chain.colliderGroups.flatMap(i => spring.colliderGroups[i].colliders));
    assert(spring.colliders.every((_,i) => active.has(i)), file + ': disconnected drape collider');
    for (const [j,joint] of chain.joints.entries()) {
      const limit = joint.extensions?.VRMC_springBone_limit;
      const swing = limit?.limit?.spherical;
      const pitch = j === 0 ? [-.065,.641] : [-.049,.405];
      assert(!springNodes.has(joint.node) && gltf.nodes[joint.node] &&
        (j === 0 || gltf.nodes[chain.joints[j-1].node].children.includes(joint.node)) &&
        limit?.specVersion === '1.0' && JSON.stringify(swing?.pitch) === JSON.stringify(pitch) &&
        JSON.stringify(swing.yaw) === '[-0.017,0.017]' && joint.gravityPower > 0 &&
        JSON.stringify(joint.gravityDir) === '[0,-1,0]',
      file + ': invalid spring joint or missing VRMC_springBone_limit');
      springNodes.add(joint.node);
    }
  }
  assert(springNodes.size <= 18 && gltf.skins[0].joints.slice(64).every(i => springNodes.has(i)),
    file + ': spring budget exceeded or disconnected joints');
  const color = stream(panel.p.attributes.COLOR_0, 3);
  const vertices = new Set(), levels = new Map();
  const activeBones = new Set();
  const seam = new Set();
  for (let i = 0; i < yoke.n; i++) {
    if (names[yoke.joints[4*i]] === 'upperChest' && yoke.weights[4*i] === 1) {
      seam.add(yoke.positions.subarray(3*i,3*i+3).join(','));
    }
  }
  for (let i = 0; i < panel.n; i++) {
    const v = panel.uv[2*i+1], w = color[3*i];
    const fixed = v >= SURVEY_CLOTH.pinUvVThreshold;
    assert(v >= 0 && v <= 1 && w >= 0 && w <= 1 && (w === 0) === fixed &&
      (!fixed || (names[panel.joints[4*i]] === 'upperChest' && panel.weights[4*i] === 1)) &&
      (v !== 0 || w === 1), file + ': invalid collar, free edge or pin ramp');
    for (let k = 4*i; k < 4*i+4; k++) if (panel.weights[k] > 0) activeBones.add(panel.joints[k]);
    const point = panel.positions.subarray(3*i,3*i+3).join(',');
    vertices.add(point);
    if (v === 1) assert(seam.has(point), file + ': open yoke seam');
    if (v === 0 && Math.abs(panel.positions[3*i]) < .11) {
      const [,height,z] = panel.positions.subarray(3*i,3*i+3);
      assert(height >= .14 && height < .26 && z > -.255 && z < -.14,
        file + ': expected a vertical ankle-length bind drape');
    }
    const u = panel.uv[2*i];
    if (!levels.has(u)) levels.set(u, []);
    levels.get(u).push([v,w]);
  }
  assert(vertices.size === panel.n && panel.indices.length === 450 * 3 && levels.size === 16 &&
    names.slice(64).every((_,i) => activeBones.has(64+i)), file + ': split mesh or idle drape chains');
  for (const strip of levels.values()) {
    strip.sort(([a],[b]) => b-a);
    assert(strip.length === 16 && strip[0][0] === 1 && strip[1][1] === 0 && strip.at(-1)[0] === 0 &&
      strip.every(([v,w],i) => !i || (v < strip[i-1][0] && w >= strip[i-1][1])),
    file + ': non-monotone drape');
  }
  return panel.indices.length / 3;
}

function decodeRgba(data, size) {
  const pixels = execFileSync('ktx', ['extract','--transcode','rgba8','--raw','-','-'],
    { input: data, maxBuffer: size * size * 4 + 65536 });
  assert(pixels.length === size * size * 4, 'Expected a complete RGBA8 texture');
  return pixels;
}

export function validateCeramicCalibration(mask, rgb, label = 'Broadcast White') {
  assert(mask.length && mask.length === rgb.length && mask.length % 4 === 0, label + ': mismatched atlases');
  let count = 0, gold = 0, maxDrift = 0, sum = 0;
  for (let i = 0; i < mask.length; i += 4) {
    if (mask[i+2] > 224) gold++;
    if (mask[i] !== 0 || mask[i+1] !== 255 || mask[i+2] !== 0 || mask[i+3] !== 0) continue;
    const lo = Math.min(rgb[i], rgb[i+1], rgb[i+2]), hi = Math.max(rgb[i],rgb[i+1],rgb[i+2]);
    assert(lo >= 224 && hi <= 243 && hi - lo <= 4, label + ': non-neutral Channel G ceramic');
    maxDrift = Math.max(maxDrift, Math.abs(rgb[i] - rgb[i+2]));
    sum += rgb[i+1];
    count++;
  }
  assert(count > mask.length / 40 && gold > 0 && gold < count / 4, label + ': missing G plates or excessive B');
  return { count, maxDrift, grey: sum / count };
}

function plateCoverage(model, p, tint, size) {
  const { stream, file } = model;
  const uv = stream(p.attributes.TEXCOORD_0, 2), positions = stream(p.attributes.POSITION, 3);
  const indices = stream(p.indices, 1, Uint16Array);
  let area = 0, plate = 0, accent = 0;
  // Weight actual triangle-centroid samples by surface area. Unused islands
  // or a large green patch in a gutter cannot stand in for white plates.
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i], b = indices[i+1], c = indices[i+2];
    const at = k => Math.floor(size * (uv[a*2+k] + uv[b*2+k] + uv[c*2+k]) / 3);
    const texel = 4 * (at(1)*size + at(0));
    const x = positions[3*b]-positions[3*a], y = positions[3*b+1]-positions[3*a+1], z = positions[3*b+2]-positions[3*a+2];
    const u = positions[3*c]-positions[3*a], v = positions[3*c+1]-positions[3*a+1], w = positions[3*c+2]-positions[3*a+2];
    const weight = Math.hypot(y*w-z*v, z*u-x*w, x*v-y*u);
    area += weight;
    plate += weight * tint[texel+1] / 255;
    accent += weight * tint[texel+2] / 255;
  }
  assert(plate > .20 * area && accent > 0 && accent < .05 * area,
    file + ': ceramic plates must use G and narrow accents B');
}

function checkWardrobeMaps(model, p, id, tint, size, decoded) {
  const material = model.gltf.materials[p.material];
  const color = model.image(material.pbrMetallicRoughness.baseColorTexture);
  validateLdrTexture(model.file + ' albedo', size, size, { color: true, etc1s: id === 'explorer-helmet' || id === 'explorer-field-pants', bytes: color });
  for (const map of [material.normalTexture, material.pbrMetallicRoughness.metallicRoughnessTexture]) {
    validateLdrTexture(model.file + ' PBR',size,size,{ bytes: model.image(map) });
  }
  if (id === 'explorer-ceramic-suit' || id === 'explorer-helmet') {
    const key = createHash('sha256').update(color).digest('hex');
    if (!decoded.has(key)) decoded.set(key, decodeRgba(color, size));
    validateCeramicCalibration(tint, decoded.get(key), model.file);
    plateCoverage(model, p, tint, size);
  }
}

function wardrobeBase(assets, base, tier) {
  const file = assets[base].files.find(f => f.role === 'runtime_glb' && f.tier === tier).path;
  const model = packedWardrobeMesh(file), p = model.primitive('Body');
  const indices = model.stream(p.indices, 1, Uint16Array), regions = model.stream(p.attributes._REGION_ID, 1, Uint8Array);
  const head = model.gltf.accessors[model.primitive('Head').indices].count / 3;
  const names = model.gltf.skins[0].joints.map(i => model.gltf.nodes[i].name);
  return { indices, regions, head, names };
}

export function validateWardrobeCatalog(assets) {
  const inventory = new Map();
  const decoded = new Map(), bodies = new Map();
  const synced = Object.keys(WARDROBE).some(key => assets[key]?.files.some(f =>
    !f.path.endsWith('.json') && existsSync(resolve(ASSETS_DIR, f.path))));
  for (const [id, [, mesh]] of Object.entries(WARDROBE)) {
    const entry = assets[id];
    const { bases, rigid } = validateWardrobeEntry(entry);
    if (synced) {
      for (const f of entry.files) assert(existsSync(resolve(ASSETS_DIR, f.path)), 'Missing wardrobe payload ' + f.path);
    }
    for (const tier of ['desktop','mobile']) {
      const size = tier === 'mobile' ? 512 : 1024;
      let tint;
      if (synced && id !== 'forehead-goggles') {
        const mask = resolve(ASSETS_DIR, entry.files.find(f => f.tier === tier && f.role === 'tint_ktx2').path);
        validateLdrTexture(mask,size,size,{ rgba: true, standalone: true });
        tint = decodeRgba(readFileSync(mask),size);
        const active = new Set();
        for (let i = 0; i < tint.length && active.size < 4; i++) if (tint[i] === 255) active.add(i % 4);
        assert(active.size === 4, id + ': inactive dye channel');
      }
      if (rigid) {
        if (synced && id === 'explorer-helmet') {
          const model = packedWardrobeMesh(entry.files.find(f => f.tier === tier && f.role === 'helmet_glb').path);
          checkWardrobeMaps(model,model.primitive(mesh),id,tint,size,decoded);
          const visor = model.gltf.materials[model.primitive('Helmet_Visor').material];
          assert(visor.alphaMode === 'BLEND' && visor.emissiveTexture && visor.extras?.visorMaterial &&
            visor.extras.minOpacity === .15 && visor.extras.maxOpacity === .95 &&
            visor.extras.defaultOpacity === .25, 'Lost electrochromic visor');
        }
        continue;
      }
      for (const base of bases) {
        const key = base + '/' + tier;
        const fit = entry.metadata.fitFiles[base][tier], cut = readJson(resolve(ASSETS_DIR, fit.deleteGroup));
        if (synced && !bodies.has(key)) bodies.set(key,wardrobeBase(assets,base,tier));
        const body = bodies.get(key);
        validateWardrobeDelete(cut,base,tier,body);
        assert((id === 'explorer-survey-cloak') === (cut.triangles_pruned === 0), id + ': unexpected deletion');
        inventory.set(id + '/' + key,{ cut, triangles: fit.triangles });
        if (!synced) continue;
        const model = packedWardrobeMesh(fit.glb);
        const main = validateWardrobeSkin(model,mesh);
        const skin = model.gltf.skins[0];
        assert(body.names.length === 64 && body.names.every((n,i) => model.gltf.nodes[skin.joints[i]].name === n),
          fit.glb + ': stale base skeleton');
        for (const [field, path] of [['cage',fit.cage],['deleteGroup',fit.deleteGroup],['tintMask',fit.tintMask]]) {
          assert(main.extras?.[field] === path.split('/').at(-1), fit.glb + ': wrong ' + field + ' reference');
        }
        validateCage(readFileSync(resolve(ASSETS_DIR,fit.cage)),main.n,cut.source_triangles,fit.glb);
        let triangles = main.indices.length / 3;
        if (id === 'explorer-survey-cloak') triangles += validateDrape(model, main);
        else assert(model.gltf.meshes.length === 1 && skin.joints.length === 64, fit.glb + ': unexpected mesh or rig');
        assert(triangles === fit.triangles, fit.glb + ': triangle mismatch');
        checkWardrobeMaps(model,main.p,id,tint,size,decoded);
      }
    }
  }
  const totals = {};
  for (const base of MODULAR_BASE_ASSET_IDS) {
    const body = bodies.get(base + '/mobile');
    for (const top of ['tshirt','tech-jacket','ceramic-suit']) {
      const outfit = top === 'ceramic-suit' ? [top] : [top,'field-pants','boots'];
      for (const cloak of [false,true]) {
        const pieces = (cloak ? [...outfit,'survey-cloak'] : outfit)
          .map(name => inventory.get('explorer-' + name + '/' + base + '/mobile'));
        const hidden = new Set(pieces.flatMap(item => item.cut.triangle_indices));
        const count = (body?.head ?? 7456) + pieces[0].cut.source_triangles - hidden.size +
          pieces.reduce((n,item) => n+item.triangles,0);
        const label = base + '/' + top + (cloak ? '+cloak' : '');
        assert(count <= 15000, label + ': dressed mobile budget exceeded (' + count + ')');
        totals[label] = count;
      }
    }
  }
  return totals;
}

function validateSharedFaceMaps(assets) {
  const paths = new Set();
  let residentBytes = 0;
  for (const key of ['shared', ...MODULAR_BASE_ASSET_IDS]) {
    const detail = assets[key]?.metadata?.skinDetails;
    assert(JSON.stringify(detail?.markUVOffset) === JSON.stringify([0, 44 / 512]) &&
      JSON.stringify(detail.wrinkleChannels) === '["forehead","glabella","crowsFeet","nasolabial"]',
    `${key}: incorrect mark alignment or crease channels`);
    for (const [id, box] of Object.entries(MARK_BOXES)) {
      assert(JSON.stringify(detail.markBoxes?.[id]) === JSON.stringify(box), `${key}: invalid ${id} UVs`);
    }
  }
  for (const [role, [width, height, firstMip]] of Object.entries(FACE_MAPS)) {
    for (let level = firstMip; level <= Math.log2(Math.max(width, height)); level++) {
      const blocks = size => Math.ceil(Math.max(1, size >> level) / 4);
      residentBytes += 16 * blocks(width) * blocks(height);
    }
    const path = `bases/shared/head_${role.slice(0, -5)}.ktx2`;
    const canonical = assets['shared']?.files.find(file => file.role === role);
    for (const key of ['shared', ...MODULAR_BASE_ASSET_IDS]) {
      const entry = assets[key];
      const files = entry?.files.filter(file => file.role === role);
      const file = files?.[0];
      assert(canonical && files?.length === 1 && file.path === path && file.tier === 'shared' && !file.optional &&
        file.sha256 === canonical.sha256 && file.sizeBytes === canonical.sizeBytes && file.sizeBytes > 0 &&
        entry.metadata?.skinDetails?.firstResidentMip?.[role] === firstMip,
      `${key}: missing or inconsistent shared face map ${role}`);
      if (role === 'cosmetic_decal_ktx2') {
        assert(file.sizeBytes < 100 * 1024, `${key}: decal must be smaller than 100 KiB`);
      }
    }
    paths.add(path);
    const absolute = resolve(ASSETS_DIR, path);
    if (existsSync(absolute)) validateLdrTexture(absolute, width, height, { rgba: true, standalone: true });
  }
  assert(residentBytes < 150 * 1024, 'Face map residency exceeds the 150 KiB budget');
  return paths;
}

const HAIR_TUCKS = ['hatTuck', 'goggleTuck'];
const HAIR_ATLAS = {
  hair_albedo: [1152, 384],
  hair_flow: [768, 256],
  hair_depth: [768, 256],
};

function validateHairCatalog(entry) {
  const meta = entry?.metadata;
  assert(meta?.geometryStyle === 'cards' && meta.proxyNormal === '_PROXY_NORMAL' &&
    meta.styles?.length === CANONICAL_HAIRSTYLES.length &&
    CANONICAL_HAIRSTYLES.every(name => meta.styles.includes(name)) &&
    JSON.stringify(meta.morphTargets) === JSON.stringify(HAIR_TUCKS) && meta.atlas?.lanes === 6,
  'protagonist-hair needs six canonical styles, both tucks and the six-lane atlas');
  const files = entry.files;
  const requireFile = (role, tier, name) => {
    const matches = files.filter(f => f.role === role && f.tier === tier);
    assert(matches.length === 1 && matches[0].path === `wearables/protagonist-hair/${name}` &&
      matches[0].sizeBytes > 0 && !matches[0].optional, `Missing or ambiguous hair asset ${name}`);
    return resolve(ASSETS_DIR, matches[0].path);
  };
  for (const style of CANONICAL_HAIRSTYLES) {
    const settings = meta.stylesClearance?.[style];
    assert(settings?.helmetSafeTuck === 1 && isVec3(settings.sourceHeadM) && isVec3(settings.foreheadOffsetM),
      `${style}: missing clearance`);
    for (const base of MODULAR_BASE_ASSET_IDS) {
      const fit = settings.headFits?.[base];
      assert(isVec3(fit?.scale) && fit.scale.every(s => s > 0) && isVec3(fit?.offsetM),
        `${style}: missing head bind for ${base}`);
    }
    for (const [tier, max] of [['desktop', 12000], ['mobile', 6000]]) {
      const n = meta.triangleCounts?.[style]?.[tier];
      assert(Number.isInteger(n) && n > 0 && n <= max, `${style} ${tier}: invalid triangle count`);
      requireFile(`${style}_glb`, tier, `${style}_${tier}.glb`);
    }
  }
  for (const [name, [w, h]] of Object.entries(HAIR_ATLAS)) {
    const path = requireFile(name, 'shared', name + '.ktx2');
    const color = name === 'hair_albedo';
    if (existsSync(path)) validateLdrTexture(path, w, h, { color, rgba: color });
  }
  assert(files.length === 15 && files.filter(f => f.path.endsWith('.ktx2')).length === 3,
    'Expected 12 hair meshes and exactly three shared atlas payloads');
}

function validateHairStreams(gltf, bytes, label) {
  const { accessors, bufferViews } = gltf;
  const mesh = gltf.meshes[0], prim = mesh.primitives[0];
  const base = 28 + bytes.readUInt32LE(12);
  function unpack(index, width) {
    const a = accessors[index];
    const view = bufferViews[a.bufferView];
    const e = view.extensions?.EXT_meshopt_compression;
    assert(e?.mode === 'ATTRIBUTES' && e.buffer === 0 && e.count === a.count &&
      e.byteStride === width * 4 && !a.byteOffset && view.byteLength === a.count * width * 4,
    `${label}: invalid Meshopt stream ${index}`);
    const start = base + (e.byteOffset ?? 0);
    assert(start >= base && start + e.byteLength <= bytes.length, `${label}: truncated attribute`);
    const values = new Float32Array(a.count * width);
    MeshoptDecoder.decodeGltfBuffer(new Uint8Array(values.buffer), e.count, e.byteStride,
      bytes.subarray(start, start + e.byteLength), e.mode, e.filter);
    assert(values.every(Number.isFinite), `${label}: nonfinite accessor ${index}`);
    return values;
  }
  const a = prim.attributes;
  const p = unpack(a.POSITION, 3), uv = unpack(a.TEXCOORD_0, 2), color = unpack(a.COLOR_0, 4);
  const proxy = unpack(a._PROXY_NORMAL, 3), n = unpack(a.NORMAL, 3);
  const t = unpack(a.TANGENT, 4), weights = unpack(a.WEIGHTS_0, 4);
  const [hat, goggles] = prim.targets.map(target => unpack(target.POSITION, 3));
  const { layout, clearance } = mesh.extras;
  assert(isVec3(layout?.cranialCenterM) && isVec3(clearance?.sourceHeadM), `${label}: invalid cranial origin`);
  const center = layout.cranialCenterM.map((x, i) => x + clearance.sourceHeadM[i]);
  const lanes = new Set();
  let roots = 0, tips = 0, fade = 0;
  for (let i = 0; i < p.length / 3; i++) {
    const j = i * 3, k = i * 4;
    const alpha = color[4 * i + 3], u = uv[2 * i], v = uv[2 * i + 1];
    assert(alpha >= 0 && alpha <= 1 && u > 0 && u < 1 && v > 0 && v < 1, `${label}: color or UV range`);
    assert(Math.abs(Math.hypot(n[j], n[j + 1], n[j + 2]) - 1) < 1e-4 &&
      Math.abs(Math.hypot(t[k], t[k + 1], t[k + 2]) - 1) < 1e-4 && Math.abs(t[k + 3]) === 1 &&
      Math.abs(n[j] * t[k] + n[j + 1] * t[k + 1] + n[j + 2] * t[k + 2]) < 1e-4,
    `${label}: invalid shading frame`);
    assert(Math.min(weights[k], weights[k + 1], weights[k + 2], weights[k + 3]) >= 0 &&
      Math.abs(weights[k] + weights[k + 1] + weights[k + 2] + weights[k + 3] - 1) < 1e-5,
    `${label}: invalid skin weights`);
    if (i < layout.capVertexCount || v < 0.008) {
      assert(weights[k] === 1 && Math.hypot(hat[j], hat[j + 1], hat[j + 2],
        goggles[j], goggles[j + 1], goggles[j + 2]) < 1e-7, `${label}: unpinned cap or root`);
    }
    lanes.add(Math.floor(u * 6));
    const x = proxy[j], y = proxy[j + 1], z = proxy[j + 2];
    assert(Math.abs(x * x + y * y + z * z - 1) < 1e-4, `${label}: _PROXY_NORMAL must be unit length`);
    if (v < 0.008) {
      const dx = p[j] - center[0], dy = p[j + 1] - center[1], dz = p[j + 2] - center[2];
      assert(alpha < 0.25 && x * dx + y * dy + z * dz > 0.999 * Math.hypot(dx, dy, dz),
        `${label}: unseated color fade or non-cranial root normal`);
      roots++;
    } else if (v > 0.992) {
      assert(x * n[j] + y * n[j + 1] + z * n[j + 2] > 0.999, `${label}: invalid tip normal`);
      tips++;
    }
    if (i < layout.capVertexCount && alpha > 0 && alpha < 1) fade++;
  }
  assert(lanes.size === 6 && roots === tips && roots > 300 && fade > 8, `${label}: missing cards or fade`);
  assert(hat.some(v => Math.abs(v) > 0.002) && goggles.some(v => Math.abs(v) > 0.002) &&
    goggles.some((v, i) => v !== hat[i]), `${label}: empty or duplicate tucks`);
}

export function validateWave2HairGlb(gltf, label = 'hair.glb') {
  const stats = validateHairMetadata(gltf, label, HAIR_TUCKS);
  const mesh = gltf.meshes[0], prim = mesh.primitives[0], accessors = gltf.accessors;
  assert(gltf.meshes.length === 1 && mesh.primitives.length === 1 && Array.isArray(accessors) &&
    mesh.weights?.length === 2 && mesh.weights.every(w => w === 0), `${label}: expected one untucked draw`);
  const count = accessors[prim.attributes.POSITION]?.count;
  for (const [name, type] of Object.entries({
    POSITION: 'VEC3', NORMAL: 'VEC3', TANGENT: 'VEC4', TEXCOORD_0: 'VEC2',
    COLOR_0: 'VEC4', _PROXY_NORMAL: 'VEC3', JOINTS_0: 'VEC4', WEIGHTS_0: 'VEC4',
  })) {
    const a = accessors[prim.attributes[name]];
    assert(a?.type === type && a.count === count && count > 0 &&
      (name === 'JOINTS_0' ? [5121, 5123].includes(a.componentType) : a.componentType === 5126),
    `${label}: invalid ${name} stream`);
  }
  for (const target of prim.targets) {
    const delta = accessors[target.POSITION];
    assert(delta?.type === 'VEC3' && delta.componentType === 5126 && delta.count === count,
      `${label}: invalid tuck delta`);
  }
  const triangles = accessors[prim.indices]?.count / 3;
  assert(Number.isInteger(triangles) && triangles > 0 && triangles <= (label.endsWith('_mobile.glb') ? 6000 : 12000),
    `${label}: triangle budget exceeded`);
  assert(stats.totalSkinJoints > 1 && gltf.skins.length === 1 && stats.springBoneLimitCount === stats.totalSkinJoints - 1,
    `${label}: missing skin or joint limits`);
  const material = gltf.materials?.[prim.material];
  assert(material?.alphaMode === 'MASK' && material.alphaCutoff === 0.25 && material.doubleSided &&
    material.extras?.depthMapChannels === 'rgb' && material.extras?.depthPacking?.[2] === 'strandId',
  `${label}: invalid alpha or strand material`);
  const slots = [material.pbrMetallicRoughness?.baseColorTexture, material.normalTexture, material.occlusionTexture];
  assert(gltf.images?.length === 3 && gltf.textures?.length === 3, `${label}: expected one shared atlas`);
  for (const [index, name] of Object.keys(HAIR_ATLAS).entries()) {
    const texture = gltf.textures[slots[index]?.index];
    const image = gltf.images[texture?.extensions?.KHR_texture_basisu?.source];
    assert(texture?.name === name && image?.uri === name + '.ktx2' && image.mimeType === 'image/ktx2' &&
      image.bufferView === undefined, `${label}: invalid shared ${name}`);
  }
  return { ...stats, triangles };
}

function validateHairMetadata(gltf, label, expectedTucks) {
  assert(isRecord(gltf), `${label}: glTF JSON must be an object`);
  const meshes = Array.isArray(gltf.meshes) ? gltf.meshes : [];
  const nodes = Array.isArray(gltf.nodes) ? gltf.nodes : [];
  const accessors = Array.isArray(gltf.accessors) ? gltf.accessors : null;

  // 1. Mesh named Body_Hair with _PROXY_NORMAL attribute
  const hairMesh = meshes.find((m) => isRecord(m) && m.name === 'Body_Hair');
  assert(hairMesh, `${label}: Wave 2 hair GLB is missing required mesh named "Body_Hair"`);
  const prims = Array.isArray(hairMesh.primitives) ? hairMesh.primitives : [];
  assert(prims.length > 0, `${label}: mesh "Body_Hair" must have at least one primitive`);

  for (let pi = 0; pi < prims.length; pi++) {
    const prim = prims[pi];
    assert(
      isRecord(prim) && isRecord(prim.attributes),
      `${label}: Body_Hair.primitives[${pi}] missing attributes`,
    );
    const proxyIdx = prim.attributes._PROXY_NORMAL;
    assert(
      typeof proxyIdx === 'number' &&
        Number.isInteger(proxyIdx) &&
        proxyIdx >= 0 &&
        (accessors === null || proxyIdx < accessors.length),
      `${label}: Body_Hair.primitives[${pi}] is missing valid "_PROXY_NORMAL" vertex attribute`,
    );
  }

  const names = hairMesh.extras?.targetNames;
  assert(Array.isArray(names) && names.length === expectedTucks.length &&
    expectedTucks.every((name, i) => names[i] === name),
  `${label}: Body_Hair requires ${expectedTucks.join(' and ')}`);
  for (const prim of prims) {
    assert(prim.targets?.length === names.length, `${label}: wrong number of hair targets`);
    for (const [i, target] of prim.targets.entries()) {
      assert(isRecord(target) && Object.keys(target).length === 1 && Number.isInteger(target.POSITION) &&
        target.POSITION >= 0 && (!accessors || target.POSITION < accessors.length),
      `${label}: ${names[i]} must be POSITION-only`);
    }
  }

  // 3. VRMC_springBone + VRMC_springBone_limit valid (via validateGltfKhrCharacterAndLimits) & total skin joints <= 30
  const extensions = isRecord(gltf.extensions) ? gltf.extensions : {};
  const extensionsUsed = Array.isArray(gltf.extensionsUsed) ? gltf.extensionsUsed : [];
  assert(
    extensionsUsed.includes('VRMC_springBone') && isRecord(extensions.VRMC_springBone),
    `${label}: Wave 2 hair GLB must declare VRMC_springBone in extensions and extensionsUsed`,
  );
  const springBone = extensions.VRMC_springBone;
  if (Array.isArray(springBone.colliders)) {
    for (let ci = 0; ci < springBone.colliders.length; ci++) {
      const nodeIdx = springBone.colliders[ci]?.node;
      assert(
        typeof nodeIdx === 'number' && Number.isInteger(nodeIdx) && nodeIdx >= 0 && nodeIdx < nodes.length,
        `${label}: VRMC_springBone.colliders[${ci}].node (${String(nodeIdx)}) is out of range`,
      );
    }
  }
  const springs = Array.isArray(springBone.springs) ? springBone.springs : [];
  assert(springs.length > 0, `${label}: Wave 2 hair GLB VRMC_springBone.springs must be non-empty`);
  for (let si = 0; si < springs.length; si++) {
    const spring = springs[si];
    assert(
      isRecord(spring) && Array.isArray(spring.joints) && spring.joints.length > 0,
      `${label}: VRMC_springBone.springs[${si}] must define a non-empty joints array`,
    );
    for (let ji = 0; ji < spring.joints.length; ji++) {
      const nodeIdx = spring.joints[ji]?.node;
      assert(
        typeof nodeIdx === 'number' && Number.isInteger(nodeIdx) && nodeIdx >= 0 && nodeIdx < nodes.length,
        `${label}: VRMC_springBone.springs[${si}].joints[${ji}].node (${String(nodeIdx)}) is out of range`,
      );
    }
  }

  const { springBoneLimitCount } = validateGltfKhrCharacterAndLimits(gltf, label);
  assert(
    springBoneLimitCount > 0,
    `${label}: Wave 2 hair GLB must define at least one VRMC_springBone_limit constraint on spring joints`,
  );

  const skins = Array.isArray(gltf.skins) ? gltf.skins : [];
  let totalSkinJoints = 0;
  for (let si = 0; si < skins.length; si++) {
    const joints = Array.isArray(skins[si]?.joints) ? skins[si].joints : [];
    totalSkinJoints += joints.length;
  }
  assert(
    totalSkinJoints <= WAVE2_HAIR_MAX_SKIN_JOINTS,
    `${label}: Wave 2 hair GLB total skin joints ${totalSkinJoints} exceeds limit ${WAVE2_HAIR_MAX_SKIN_JOINTS}`,
  );

  // 4. clearance metadata (foreheadOffsetM length 3 finite numbers) on mesh.extras.clearance or scene.extras.foundryHair
  const scenes = Array.isArray(gltf.scenes) ? gltf.scenes : [];
  const clearanceCandidates = [];
  if (isRecord(hairMesh.extras?.clearance)) {
    clearanceCandidates.push({ ctx: 'Body_Hair.extras.clearance', clearance: hairMesh.extras.clearance });
  }
  for (let si = 0; si < scenes.length; si++) {
    const fh = scenes[si]?.extras?.foundryHair;
    if (isRecord(fh)) {
      if (isRecord(fh.clearance)) {
        clearanceCandidates.push({ ctx: `scenes[${si}].extras.foundryHair.clearance`, clearance: fh.clearance });
      } else {
        clearanceCandidates.push({ ctx: `scenes[${si}].extras.foundryHair`, clearance: fh });
      }
    }
  }

  let validOffset = null;
  for (const cand of clearanceCandidates) {
    if ('foreheadOffsetM' in cand.clearance) {
      assert(
        isVec3(cand.clearance.foreheadOffsetM),
        `${label}: ${cand.ctx}.foreheadOffsetM must be a finite [x, y, z] vector`,
      );
      validOffset = cand.clearance.foreheadOffsetM;
    }
  }
  assert(
    validOffset !== null,
    `${label}: Wave 2 hair GLB missing clearance.foreheadOffsetM ([x, y, z] finite numbers) on Body_Hair.extras.clearance or scene.extras.foundryHair`,
  );

  return {
    springBoneLimitCount,
    totalSkinJoints,
    foreheadOffsetM: validOffset,
  };
}

export function validateWave2WearableGlb(kind, gltf, label = 'wearable.glb') {
  if (kind === 'forehead-goggles') {
    return validateRigidSocketGlb(gltf, {}, label);
  }
  if (kind === 'explorer-helmet') {
    return validateExplorerHelmetGlb(gltf, label);
  }
  if (kind === 'protagonist-hair') {
    // Legacy authoring tools can pass a skeleton descriptor before any
    // geometry exists. All actual GLB deliveries use the strict path.
    if (isRecord(gltf) && !gltf.asset && !gltf.accessors && !gltf.buffers) {
      const names = gltf.meshes?.[0]?.extras?.targetNames;
      return validateHairMetadata(gltf, label, names?.length === 1 ? ['hatTuck'] : HAIR_TUCKS);
    }
    return validateWave2HairGlb(gltf, label);
  }
  throw new Error(`${label}: unknown Wave 2 wearable kind "${String(kind)}"`);
}

function stripTomlComment(line) {
  let inString = false;
  let escaped = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (inString) {
      if (escaped) {
        escaped = false;
      } else if (ch === '\\') {
        escaped = true;
      } else if (ch === '"') {
        inString = false;
      }
    } else if (ch === '"') {
      inString = true;
    } else if (ch === '#') {
      return line.slice(0, i);
    }
  }
  return line;
}

function countUnquotedBrackets(text) {
  let depth = 0;
  let inString = false;
  let escaped = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inString) {
      if (escaped) {
        escaped = false;
      } else if (ch === '\\') {
        escaped = true;
      } else if (ch === '"') {
        inString = false;
      }
    } else if (ch === '"') {
      inString = true;
    } else if (ch === '[') {
      depth += 1;
    } else if (ch === ']') {
      depth -= 1;
    }
  }
  return depth;
}

function parseTomlValue(raw, label) {
  const s = raw.trim();
  if (s === 'true') return true;
  if (s === 'false') return false;
  if (s.startsWith('"') && s.endsWith('"')) {
    return JSON.parse(s);
  }
  if (s.startsWith('[')) {
    assert(s.endsWith(']'), `${label}: unterminated TOML array`);
    const inner = s.slice(1, -1).trim();
    if (!inner) return [];
    const items = [];
    let current = '';
    let depth = 0;
    let inString = false;
    let escaped = false;
    for (let i = 0; i < inner.length; i++) {
      const ch = inner[i];
      if (inString) {
        current += ch;
        if (escaped) {
          escaped = false;
        } else if (ch === '\\') {
          escaped = true;
        } else if (ch === '"') {
          inString = false;
        }
      } else if (ch === '"') {
        inString = true;
        current += ch;
      } else if (ch === '[') {
        depth += 1;
        current += ch;
      } else if (ch === ']') {
        depth -= 1;
        current += ch;
      } else if (ch === ',' && depth === 0) {
        if (current.trim().length > 0) {
          items.push(parseTomlValue(current, label));
        }
        current = '';
      } else {
        current += ch;
      }
    }
    if (current.trim().length > 0) {
      items.push(parseTomlValue(current, label));
    }
    return items;
  }
  if (/^[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$/.test(s)) {
    const num = Number(s);
    assert(Number.isFinite(num), `${label}: non-finite number ${s}`);
    return num;
  }
  throw new Error(`${label}: unsupported TOML value "${s}"`);
}

export function parseSubjectToml(rawText, label = 'subject.toml') {
  const root = {};
  let currentTable = root;
  const lines = rawText.split(/\r?\n/);

  for (let i = 0; i < lines.length; i++) {
    const cleaned = stripTomlComment(lines[i]).trim();
    if (!cleaned) continue;

    if (cleaned.startsWith('[[') && cleaned.endsWith(']]')) {
      const parts = cleaned.slice(2, -2).trim().split('.');
      let node = root;
      for (let p = 0; p < parts.length - 1; p++) {
        const part = parts[p].trim();
        if (!isRecord(node[part])) node[part] = {};
        node = node[part];
      }
      const last = parts[parts.length - 1].trim();
      if (!Array.isArray(node[last])) node[last] = [];
      const item = {};
      node[last].push(item);
      currentTable = item;
      continue;
    }

    if (cleaned.startsWith('[') && cleaned.endsWith(']')) {
      const parts = cleaned.slice(1, -1).trim().split('.');
      let node = root;
      for (const rawPart of parts) {
        const part = rawPart.trim();
        if (!isRecord(node[part])) node[part] = {};
        node = node[part];
      }
      currentTable = node;
      continue;
    }

    const eq = cleaned.indexOf('=');
    assert(eq > 0, `${label}: expected key = value at line ${i + 1}`);
    const key = cleaned.slice(0, eq).trim();
    let valueStr = cleaned.slice(eq + 1).trim();
    let balance = countUnquotedBrackets(valueStr);
    while (balance > 0 && i + 1 < lines.length) {
      i += 1;
      const nextLine = stripTomlComment(lines[i]).trim();
      if (nextLine) {
        valueStr += ' ' + nextLine;
        balance += countUnquotedBrackets(nextLine);
      }
    }
    assert(balance === 0, `${label}: unbalanced array brackets for key "${key}"`);
    currentTable[key] = parseTomlValue(valueStr, `${label}.${key}`);
  }
  return root;
}

export function validateSubjectToml(rawText, validateAppearance, options = {}, label = 'subject.toml') {
  assert(!rawText.includes('/Users/'), `${label}: local /Users/ path is forbidden`);
  assert(!/[A-Za-z]:\\/.test(rawText), `${label}: Windows absolute path is forbidden`);
  assert(/^[\x09\x0a\x0d\x20-\x7e]*$/.test(rawText), `${label}: must use plain ASCII characters only`);

  const doc = parseSubjectToml(rawText, label);
  assert(doc.schema_version === '1.0.0', `${label}: expected schema_version === "1.0.0"`);
  assert(isRecord(doc.subject), `${label}: missing [subject] table`);
  assert(
    typeof doc.subject.id === 'string' &&
      /^[a-z0-9][a-z0-9-]*$/.test(doc.subject.id) &&
      !doc.subject.id.endsWith('-v1'),
    `${label}: invalid subject.id "${String(doc.subject.id)}"`,
  );
  if (options.expectedId) {
    assert(
      doc.subject.id === options.expectedId,
      `${label}: subject.id "${doc.subject.id}" must match folder "${options.expectedId}"`,
    );
  }
  assert(
    doc.subject.style === 'realistic' || doc.subject.style === 'stylized',
    `${label}: subject.style must be "realistic" or "stylized"`,
  );
  assert(
    typeof doc.subject.glb_filename === 'string' &&
      doc.subject.glb_filename.endsWith('.glb') &&
      !doc.subject.glb_filename.includes('/') &&
      !doc.subject.glb_filename.includes('..'),
    `${label}: subject.glb_filename must be a plain relative .glb filename`,
  );
  assert(isVec3(doc.subject.eye_anchor), `${label}: subject.eye_anchor must be a finite [x, y, z] vector`);

  assert(isRecord(doc.reference), `${label}: missing [reference] table`);
  assert(
    doc.reference.privacy_zone === 'local_only',
    `${label}: reference.privacy_zone must be "local_only"`,
  );
  for (const field of ['front_side_filename', 'hair_style_filename']) {
    const val = doc.reference[field];
    assert(
      typeof val === 'string' && val.length > 0 && !val.includes('/') && !val.includes('..') && !val.includes('\\'),
      `${label}: reference.${field} must be a plain relative filename`,
    );
  }

  for (const section of [
    'photo_rois',
    'registration',
    'landmarks',
    'oral_uv',
    'lip_seal',
    'eye_calibration',
    'hair_sampling',
    'hair_groom',
    'skin_projection',
    'face_geometry',
    'framing',
    'materials',
    'appearance',
  ]) {
    assert(isRecord(doc[section]), `${label}: missing required [${section}] table`);
  }

  assert(
    validateAppearance(doc.appearance),
    `${label} [appearance] failed tutor-bust.schema.json appearance validation: ${formatAjvErrors(validateAppearance.errors)}`,
  );
  return doc;
}

export function runContractsCheck(options = {}) {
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
  for (const [key, limb, tip, axis] of [
    ['defaultTwist4', 'Arm', 'Hand', 'X'],
    ['optionalTwist4', 'Leg', 'Foot', 'Y'],
  ]) {
    const twists = rigSchema['x-canonical-bones'][key];
    const context = `contracts/humanoid-rig-v1.schema.json x-canonical-bones.${key}`;
    assert(Array.isArray(twists) && twists.length === 4, `${context}: expected four twists`);
    for (const [i, part] of ['leftUpper', 'rightUpper', 'leftLower', 'rightLower'].entries()) {
      const parent = part + limb;
      const source = part.endsWith('Upper') ? parent : part.replace('Lower', tip);
      const cfg = twists[i];
      assert(
        cfg?.name === parent + 'Twist' && cfg.parent === parent && cfg.source === source &&
          cfg.rollAxis === axis && cfg.weight === 0.5,
        `${context}[${i}]: expected ${parent}Twist under ${parent}, source ${source}, rollAxis ${axis}, weight 0.5`,
      );
    }
  }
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
  validateWave2RecipeSchema(recipeSchema, 'contracts/avatar-recipe.schema.json');

  const tutorBustSchema = schemas['tutor-bust.schema.json'];
  assert(
    tutorBustSchema.properties?.framing?.properties?.crownHeightM?.type === 'number',
    'Expected optional numeric framing.crownHeightM in contracts/tutor-bust.schema.json',
  );
  assert(
    tutorBustSchema.properties?.geometry?.properties?.morphVramMiB?.maximum <= SPLIT_HEAD_MAX_MORPH_VRAM_MIB,
    `Expected geometry.morphVramMiB.maximum <= ${SPLIT_HEAD_MAX_MORPH_VRAM_MIB} in contracts/tutor-bust.schema.json`,
  );
  const appearanceSchema = tutorBustSchema.properties?.appearance;
  assert(
    isRecord(appearanceSchema) &&
      isRecord(appearanceSchema.properties?.microStrandColors) &&
      isRecord(appearanceSchema.properties?.eyePalette) &&
      isRecord(appearanceSchema.properties?.speechCalibration) &&
      isRecord(appearanceSchema.properties?.subjectConfigPath),
    'Expected optional appearance subschema (microStrandColors, eyePalette, speechCalibration, subjectConfigPath) in contracts/tutor-bust.schema.json',
  );
  const validateAppearance = ajv.compile({
    $schema: 'https://json-schema.org/draft/2020-12/schema',
    ...appearanceSchema,
  });

  // 4. Validate assets-library/catalog.json against shared-asset-library.schema.json
  //    and enforce public-only privacy boundaries.
  assertNoTrackedLocalAssetsConfig(REPO_ROOT);
  const sharedAssetSchema = schemas['shared-asset-library.schema.json'];
  assert(
    isRecord(sharedAssetSchema.properties?.rootId) &&
      isRecord(sharedAssetSchema.properties?.visibility) &&
      isRecord(sharedAssetSchema.$defs?.AssetEntry?.properties?.rootId) &&
      isRecord(sharedAssetSchema.$defs?.AssetEntry?.properties?.visibility),
    'Expected optional rootId and visibility properties in contracts/shared-asset-library.schema.json',
  );

  const catalogPath = resolve(ASSETS_DIR, 'catalog.json');
  const catalog = readJson(catalogPath);
  const validateCatalog = validators['shared-asset-library.schema.json'];
  assert(
    validateCatalog(catalog),
    `assets-library/catalog.json failed schema validation: ${formatAjvErrors(validateCatalog.errors)}`,
  );
  validatePublicCatalogBoundary(catalog, 'assets-library/catalog.json');
  console.log('OK assets-library/catalog.json (public-only privacy boundary)');

  const catalogAssets = catalog.assets;
  const catalogIds = Object.keys(catalogAssets);
  assert(catalogIds.length > 0, 'assets-library/catalog.json must declare at least one asset');

  const baseParityContexts = new Map();
  const baseTwistOptions = {
    requireOptionalLegTwistConstraints: options.requireOptionalLegTwistConstraints ?? true,
  };
  const sharedFacePaths = validateSharedFaceMaps(catalogAssets);
  validateHairCatalog(catalogAssets['protagonist-hair']);
  const wardrobeTotals = validateWardrobeCatalog(catalogAssets);
  console.log('OK Wave 3 wardrobe (dressed mobile triangles)', wardrobeTotals);
  // A metadata-only checkout has no binary deliveries. Once present,
  // validate the release atomically, including all shared dependencies.
  const release = [...sharedFacePaths, ...catalogAssets['protagonist-hair'].files.map(f => f.path)];
  if (release.some(path => existsSync(resolve(ASSETS_DIR, path)))) {
    for (const path of release) {
      assert(existsSync(resolve(ASSETS_DIR, path)), `Missing Wave 2 delivery: ${path}`);
    }
  }

  for (const [key, entry] of Object.entries(catalogAssets)) {
    assert(key === entry.id, `Catalog key "${key}" does not match entry.id "${entry.id}"`);
    assert(!key.endsWith('-v1'), `Catalog asset ID "${key}" must not have a legacy "-v1" suffix`);

    const isModularBase = entry.category === 'base' && MODULAR_BASE_ASSET_IDS.includes(key);
    if (entry.category === 'base') {
      baseParityContexts.set(key, {
        landmarks: null,
        glbByTier: {},
        f3dtByTier: {},
        scalpCapGlb: null,
        isModularBase,
      });
      if (isModularBase && isRecord(entry.metadata) && entry.metadata.skinJoints !== undefined) {
        assert(
          typeof entry.metadata.skinJoints === 'number' &&
            Number.isInteger(entry.metadata.skinJoints) &&
            entry.metadata.skinJoints > 0 &&
            entry.metadata.skinJoints <= MODULAR_BASE_MAX_SKIN_JOINTS,
          `assets-library/catalog.json (${key}): metadata.skinJoints (${String(entry.metadata.skinJoints)}) must be <= ${MODULAR_BASE_MAX_SKIN_JOINTS}`,
        );
      }
    }

    if (key === 'forehead-goggles') {
      const gogglesCheck = validateForeheadGogglesEntry(entry, 'assets-library/catalog.json (forehead-goggles)');
      if (gogglesCheck.wave2) {
        console.log(
          `OK assets-library/catalog.json (forehead-goggles Wave 2 single-GLB: ${gogglesCheck.glbCount} tier GLB(s))`,
        );
      }
    } else if (key === 'explorer-helmet') {
      const helmetCheck = validateExplorerHelmetEntry(entry, 'assets-library/catalog.json (explorer-helmet)');
      console.log(
        `OK assets-library/catalog.json (explorer-helmet metadata: ${helmetCheck.glbCount} tier GLB(s))`,
      );
    }

    const expectedPrefix = `${entry.category}s/${key}/`;
    for (const file of entry.files) {
      assert(
        file.path.startsWith(expectedPrefix) ||
          (isModularBase && Object.hasOwn(FACE_MAPS, file.role) && sharedFacePaths.has(file.path)),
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
        const baseParity = baseParityContexts.get(key);
        if (file.role === 'landmarks_json' || file.path.endsWith('/landmarks.json')) {
          const landmarksDoc = readJson(absPath);
          validateLandmarksDoc(landmarksDoc, relLabel, {
            requireTorsoSockets: isModularBase,
            expectedAssetId: isModularBase ? key : undefined,
          });
          if (baseParity) baseParity.landmarks = landmarksDoc;
          console.log('OK', relLabel, isModularBase ? '(landmarks_json, 7 sockets)' : '(landmarks_json)');
        } else if (file.role === 'trait_basis_bin') {
          const f3dtHeader = validateTraitBasisBuffer(readFileSync(absPath), relLabel, {
            expectedAssetId: key,
            ...(isModularBase ? { expectedBasisKind: 'modular-19' } : {}),
          });
          const basisKind = detectTraitBasisKind(f3dtHeader, relLabel);
          if (baseParity) {
            const tier = file.tier ?? f3dtHeader.tier ?? 'shared';
            baseParity.f3dtByTier[tier] = f3dtHeader;
          }
          console.log('OK', relLabel, `(trait_basis_bin F3DT ${basisKind})`);
        } else if (entry.category === 'base' && file.role === 'scalp_cap_glb') {
          const gltf = readGlbJsonChunk(absPath);
          validateGltfTwistConstraintsAndTracks(gltf, relLabel, baseTwistOptions);
          if (baseParity) baseParity.scalpCapGlb = gltf;
        } else if (entry.category === 'base' && file.role === 'runtime_glb') {
          const gltf = readGlbJsonChunk(absPath);
          if (baseParity) {
            const tier = file.tier ?? 'shared';
            baseParity.glbByTier[tier] = gltf;
          }
          if (isModularBase) {
            const modularStats = validateModularBaseGlb(gltf, relLabel, {
              ...baseTwistOptions,
              tier: file.tier ?? 'desktop',
              metadata: entry.metadata,
            });
            console.log(
              'OK',
              relLabel,
              `(modular base: KHR_character=${modularStats.hasKhrCharacter}, joints=${modularStats.uniqueSkinJoints}, head_nrm=${modularStats.hasHeadNormalMap})`,
            );
          } else {
            validateGltfTwistConstraintsAndTracks(gltf, relLabel, baseTwistOptions);
            const { hasKhrCharacter, springBoneLimitCount } = validateGltfKhrCharacterAndLimits(gltf, relLabel);
            if (hasKhrCharacter || springBoneLimitCount > 0) {
              console.log(
                'OK',
                relLabel,
                `(KHR_character=${hasKhrCharacter}, springBoneLimits=${springBoneLimitCount})`,
              );
            }
          }
        } else if (
          key === 'forehead-goggles' &&
          entry.metadata?.positioning === 'socket_plus_hair_clearance' &&
          file.path.toLowerCase().endsWith('.glb')
        ) {
          const gltf = readGlbJsonChunk(absPath);
          const { socket } = validateWave2WearableGlb('forehead-goggles', gltf, relLabel);
          console.log('OK', relLabel, `(Wave 2 rigid socket=${socket})`);
        } else if (
          key === 'explorer-helmet' &&
          /(^|\/)explorer_helmet_[^/]+\.glb$/i.test(file.path)
        ) {
          const gltf = readGlbJsonChunk(absPath);
          validateWave2WearableGlb('explorer-helmet', gltf, relLabel);
          console.log('OK', relLabel, '(Wave 2 explorer-helmet Socket_Head)');
        } else if (
          key === 'protagonist-hair' &&
          entry.metadata?.geometryStyle === 'cards' &&
          /(^|\/)hair_[^/]+_(desktop|mobile)\.glb$/i.test(file.path)
        ) {
          const bytes = readFileSync(absPath);
          const gltf = parseGlbJsonChunk(bytes, relLabel);
          const { springBoneLimitCount, totalSkinJoints, triangles } = validateWave2HairGlb(gltf, relLabel);
          const style = file.role.slice(0, -4);
          assert(triangles === entry.metadata.triangleCounts[style][file.tier] &&
            JSON.stringify(gltf.meshes[0].extras.clearance) === JSON.stringify(entry.metadata.stylesClearance[style]),
          `${relLabel}: hair metadata disagrees with the delivery`);
          validateHairStreams(gltf, bytes, relLabel);
          console.log(
            'OK',
            relLabel,
            `(Wave 2 hair cards: hatTuck + goggleTuck, joints=${totalSkinJoints}, springBoneLimits=${springBoneLimitCount})`,
          );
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
      if (isRecord(manifest.appearance) && typeof manifest.appearance.subjectConfigPath === 'string') {
        const cfgPath = resolve(dirname(manifestPath), manifest.appearance.subjectConfigPath);
        assert(existsSync(cfgPath), `${relPath}: appearance.subjectConfigPath missing on disk: ${manifest.appearance.subjectConfigPath}`);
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

  // 6. Validate declarative tutor subject.toml manifests (including realistic-female/subject.toml)
  const tutorsDir = resolve(ASSETS_DIR, 'tutors');
  const realisticSubjectToml = resolve(tutorsDir, 'realistic-female', 'subject.toml');
  assert(
    existsSync(realisticSubjectToml),
    'Missing required declarative subject manifest: assets-library/tutors/realistic-female/subject.toml',
  );
  for (const entry of readdirSync(tutorsDir, { withFileTypes: true })) {
    if (!entry.isDirectory() || entry.name.startsWith('.')) continue;
    const tomlPath = resolve(tutorsDir, entry.name, 'subject.toml');
    if (!existsSync(tomlPath)) continue;
    const relPath = relative(REPO_ROOT, tomlPath).replaceAll('\\', '/');
    validateSubjectToml(
      readFileSync(tomlPath, 'utf8'),
      validateAppearance,
      { expectedId: entry.name },
      relPath,
    );
    console.log('OK', relPath);
  }

  // 7. Validate landmarks.json, desktop/mobile GLB, and F3DT binary vertex-count parity for every base asset
  for (const [baseId, ctx] of baseParityContexts.entries()) {
    const hasGlb = Object.keys(ctx.glbByTier).length > 0;
    const hasF3dt = Object.keys(ctx.f3dtByTier).length > 0;
    if (!ctx.landmarks && !hasF3dt) continue;
    if (!hasGlb && !hasF3dt) continue;
    validateBaseVertexCountParity({
      ...ctx,
      label: `assets-library/bases/${baseId}`,
      expectedAssetId: baseId,
      expectedBasisKind: ctx.isModularBase ? 'modular-19' : undefined,
    });
    console.log(
      `OK assets-library/bases/${baseId} (landmarks/GLB/F3DT vertex-count parity${ctx.isModularBase ? ', modular-19' : ''})`,
    );
  }
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  runContractsCheck();
}
