import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { Document } from '@gltf-transform/core';
import { KHRTextureBasisu } from '@gltf-transform/extensions';
import sharp from 'sharp';
import { beforeAll, describe, expect, it } from 'vitest';
import {
  assertNotUastcHdr,
  DFD_MODEL_ETC1S,
  DFD_MODEL_UASTC,
  DFD_MODEL_UASTC_HDR_4X4,
  DFD_MODEL_UASTC_HDR_6X6,
  DFD_PRIMARIES_BT709,
  DFD_PRIMARIES_UNSPECIFIED,
  DFD_TRANSFER_LINEAR,
  DFD_TRANSFER_SRGB,
  encodeKtx2WithToktx,
  extractVrmExtensions,
  getNodeIO,
  getPreset,
  inspectVrmExtensions,
  KTX2_MAGIC_HEX,
  packGlb,
  parseAndValidateKtx2,
  parseGlb,
  pruneStaticAnimationChannels,
  readKtx2ColorPrimaries,
  reattachVrmExtensions,
  runCli,
  verifyGlbBytes,
  verifyGlbFile,
  VK_FORMAT_ASTC_4X4_SFLOAT_BLOCK_EXT,
  writeGlb,
} from '../index.ts';

const HAS_TOKTX = spawnSync('toktx', ['--version'], { stdio: 'ignore' }).status === 0;
const OPTIONAL_TEST_GLB = process.env.FOUNDRY_TEST_GLB ?? '';

function hashArray(arr: ArrayBufferView): string {
  return createHash('sha256')
    .update(Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength))
    .digest('hex');
}

/**
 * Builds a minimal valid-layout KTX2 binary buffer for unit-testing header/DFD validation
 * (including synthetic UASTC_HDR injection).
 */
function buildSyntheticKtx2(opts: {
  vkFormat?: number;
  width?: number;
  height?: number;
  colorModel: number;
  transferFunction?: number;
  sampleDataType?: number;
}): Uint8Array {
  const width = opts.width ?? 4;
  const height = opts.height ?? 4;
  const levels = Math.floor(Math.log2(Math.max(width, height))) + 1;
  const levelTableEnd = 80 + levels * 24;
  const dfdOffset = levelTableEnd;
  const dfdLength = 44; // 4-byte totalSize + 24-byte header + 16-byte sample
  const dataOffset = dfdOffset + dfdLength;
  const mipBytes = 16;
  const totalBytes = dataOffset + levels * mipBytes;

  const buf = Buffer.alloc(totalBytes);
  Buffer.from(KTX2_MAGIC_HEX, 'hex').copy(buf, 0);
  buf.writeUInt32LE(opts.vkFormat ?? 0, 12);
  buf.writeUInt32LE(1, 16); // typeSize
  buf.writeUInt32LE(width, 20);
  buf.writeUInt32LE(height, 24);
  buf.writeUInt32LE(0, 28); // depth
  buf.writeUInt32LE(0, 32); // layers (0 -> 1)
  buf.writeUInt32LE(1, 36); // faces
  buf.writeUInt32LE(levels, 40);
  buf.writeUInt32LE(0, 44); // supercompression
  buf.writeUInt32LE(dfdOffset, 48);
  buf.writeUInt32LE(dfdLength, 52);

  for (let i = 0; i < levels; i++) {
    const entry = 80 + i * 24;
    buf.writeBigUInt64LE(BigInt(dataOffset + i * mipBytes), entry);
    buf.writeBigUInt64LE(BigInt(mipBytes), entry + 8);
    buf.writeBigUInt64LE(BigInt(mipBytes), entry + 16);
  }

  buf.writeUInt32LE(dfdLength, dfdOffset);
  buf.writeUInt32LE(0, dfdOffset + 4);
  buf.writeUInt32LE((40 << 16) | 2, dfdOffset + 8);
  buf[dfdOffset + 12] = opts.colorModel;
  buf[dfdOffset + 13] = 1; // BT.709 primaries
  buf[dfdOffset + 14] = opts.transferFunction ?? DFD_TRANSFER_LINEAR;
  buf[dfdOffset + 15] = 0;
  if (opts.sampleDataType !== undefined) {
    buf[dfdOffset + 31] = opts.sampleDataType;
  }

  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
}

async function makeTestPng(width: number, height: number, r: number, g: number, b: number): Promise<Uint8Array> {
  const buf = await sharp({
    create: { width, height, channels: 4, background: { r, g, b, alpha: 1 } },
  })
    .png()
    .toBuffer();
  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
}

async function buildSyntheticTexturedVrmGlb(): Promise<Uint8Array> {
  const io = await getNodeIO();
  const doc = new Document();
  const buffer = doc.createBuffer();
  const scene = doc.createScene('Scene');

  const rootNode = doc.createNode('root');
  const hipsNode = doc.createNode('hips').setTranslation([0, 1, 0]);
  const upperArm = doc.createNode('leftUpperArm').setTranslation([0.2, 0.3, 0]);
  const upperArmTwist = doc.createNode('leftUpperArmTwist').setTranslation([0.1, 0, 0]);
  const hairNode = doc.createNode('hairTip').setTranslation([0, 0.4, -0.1]);

  rootNode.addChild(hipsNode);
  hipsNode.addChild(upperArm);
  upperArm.addChild(upperArmTwist);
  hipsNode.addChild(hairNode);
  scene.addChild(rootNode);

  // Single triangle mesh with custom _INK attribute.
  const positions = doc
    .createAccessor('pos')
    .setType('VEC3')
    .setArray(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]))
    .setBuffer(buffer);
  const normals = doc
    .createAccessor('nrm')
    .setType('VEC3')
    .setArray(new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]))
    .setBuffer(buffer);
  const uvs = doc
    .createAccessor('uv')
    .setType('VEC2')
    .setArray(new Float32Array([0, 0, 1, 0, 0, 1]))
    .setBuffer(buffer);
  const ink = doc
    .createAccessor('ink')
    .setType('SCALAR')
    .setArray(new Float32Array([1.0, 0.5, 0.0]))
    .setBuffer(buffer);
  const indices = doc
    .createAccessor('idx')
    .setType('SCALAR')
    .setArray(new Uint16Array([0, 1, 2]))
    .setBuffer(buffer);

  // Intentionally share ONE PNG texture across BaseColor (color) AND MetallicRoughness (data)
  // to verify automatic shared texture splitting!
  const pngBytes = await makeTestPng(64, 64, 180, 120, 90);
  const sharedTex = doc.createTexture('SharedAlbedoOrm').setImage(pngBytes).setMimeType('image/png');
  const mat = doc
    .createMaterial('SharedMat')
    .setBaseColorTexture(sharedTex)
    .setMetallicRoughnessTexture(sharedTex);

  const prim = doc
    .createPrimitive()
    .setAttribute('POSITION', positions)
    .setAttribute('NORMAL', normals)
    .setAttribute('TEXCOORD_0', uvs)
    .setAttribute('_INK', ink)
    .setIndices(indices)
    .setMaterial(mat);
  const mesh = doc.createMesh('Head').addPrimitive(prim);
  hipsNode.setMesh(mesh);

  const rawGlb = await io.writeBinary(doc);

  // Inject VRMC_vrm, VRMC_node_constraint, and VRMC_springBone into the GLB JSON chunk.
  const { json, bin } = parseGlb(rawGlb);
  const nodes = json.nodes as Array<Record<string, unknown>>;
  const findIdx = (name: string): number => nodes.findIndex((n) => n.name === name);
  const hipsIdx = findIdx('hips');
  const armIdx = findIdx('leftUpperArm');
  const twistIdx = findIdx('leftUpperArmTwist');
  const hairIdx = findIdx('hairTip');

  json.extensionsUsed = ['VRMC_vrm', 'VRMC_node_constraint', 'VRMC_springBone'];
  json.extensions = {
    VRMC_vrm: {
      specVersion: '1.0',
      meta: { name: 'SyntheticVrm', version: '1.0', authors: ['Test'], licenseUrl: 'https://vrm.dev/licenses/1.0/' },
      humanoid: {
        humanBones: {
          hips: { node: hipsIdx },
          leftUpperArm: { node: armIdx },
        },
      },
    },
    VRMC_springBone: {
      specVersion: '1.0',
      colliders: [{ node: hipsIdx, shape: { sphere: { offset: [0, 0, 0], radius: 0.15 } } }],
      springs: [{ name: 'Hair', center: hipsIdx, joints: [{ node: hairIdx, stiffness: 1.0, dragForce: 0.4 }] }],
    },
  };
  const twistNode = nodes[twistIdx];
  if (twistNode) {
    twistNode.extensions = {
      VRMC_node_constraint: {
        specVersion: '1.0',
        constraint: { roll: { rollAxis: 'X', weight: 0.5, source: armIdx } },
      },
    };
  }

  return writeGlb(json, bin);
}

describe('Unit: Static Animation Channel Pruner', () => {
  it('prunes constant rest rotation/scale/translation tracks while preserving animated tracks, posed constant tracks, root, hips, and pinned bones bit-exact', () => {
    const doc = new Document();
    const buf = doc.createBuffer();
    const scene = doc.createScene('Scene');

    const rootNode = doc.createNode('root');
    const hipsNode = doc.createNode('rig:hips').setTranslation([0, 0.95, 0]);
    const spineNode = doc.createNode('spine').setTranslation([0, 0.15, 0]);
    const armNode = doc.createNode('leftUpperArm');
    const thumbNode = doc.createNode('leftThumbProximal');
    const pinnedBone = doc.createNode('specialTailBone');

    rootNode.addChild(hipsNode);
    hipsNode.addChild(spineNode);
    spineNode.addChild(armNode);
    armNode.addChild(thumbNode);
    hipsNode.addChild(pinnedBone);
    scene.addChild(rootNode);

    const anim = doc.createAnimation('idle');
    const sharedTimes = doc
      .createAccessor('times')
      .setType('SCALAR')
      .setArray(new Float32Array([0, 0.5, 1.0]))
      .setBuffer(bufferOr(buf));

    const addTrack = (
      node: ReturnType<Document['createNode']>,
      path: 'rotation' | 'scale' | 'translation',
      values: Float32Array,
      useOwnTime = false,
    ) => {
      const inp = useOwnTime
        ? doc.createAccessor().setType('SCALAR').setArray(new Float32Array([0, 0.5, 1.0])).setBuffer(buf)
        : sharedTimes;
      const out = doc
        .createAccessor()
        .setType(path === 'rotation' ? 'VEC4' : 'VEC3')
        .setArray(values)
        .setBuffer(buf);
      const sampler = doc.createAnimationSampler().setInput(inp).setOutput(out).setInterpolation('LINEAR');
      const ch = doc.createAnimationChannel().setTargetNode(node).setTargetPath(path).setSampler(sampler);
      anim.addSampler(sampler).addChannel(ch);
      return out;
    };

    // 1. Pinned bones (root & rig:hips & caller-pinned) with completely static tracks -> MUST KEEP!
    addTrack(rootNode, 'rotation', new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]));
    addTrack(rootNode, 'scale', new Float32Array([1, 1, 1, 1, 1, 1, 1, 1, 1]));
    addTrack(hipsNode, 'translation', new Float32Array([0, 0.95, 0, 0, 0.95, 0, 0, 0.95, 0]));
    addTrack(hipsNode, 'rotation', new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]));
    addTrack(pinnedBone, 'rotation', new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]));

    // 2. Non-pinned static tracks matching rest -> MUST PRUNE!
    addTrack(spineNode, 'rotation', new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]), true);
    addTrack(spineNode, 'scale', new Float32Array([1, 1, 1, 1, 1, 1, 1, 1, 1]));
    addTrack(spineNode, 'translation', new Float32Array([0, 0.15, 0, 0, 0.15, 0, 0, 0.15, 0]));
    // Antipodal identity quaternion [0,0,0,-1] is mathematically identical to [0,0,0,1] -> MUST PRUNE!
    addTrack(armNode, 'rotation', new Float32Array([0, 0, 0, 1, 0, 0, 0, -1, 0, 0, 0, 1]));
    addTrack(armNode, 'scale', new Float32Array([1, 1, 1, 1, 1, 1, 1, 1, 1]));

    // 3. Animated rotation track -> MUST KEEP BIT-EXACT!
    const animatedValues = new Float32Array([
      0, 0, 0, 1,
      0, Math.sin(0.25), 0, Math.cos(0.25),
      0, 0, 0, 1,
    ]);
    const animatedAcc = addTrack(armNode, 'translation', new Float32Array([0, 0, 0, 0.05, 0, 0, 0, 0, 0]));
    const animatedRotAcc = addTrack(thumbNode, 'rotation', animatedValues);

    // 4. Constant NON-rest posed rotation (thumb curled at 30 deg, rest is identity) -> MUST KEEP!
    const halfAngle = (30 * Math.PI) / 360;
    const posedVals = new Float32Array([
      Math.sin(halfAngle), 0, 0, Math.cos(halfAngle),
      Math.sin(halfAngle), 0, 0, Math.cos(halfAngle),
      Math.sin(halfAngle), 0, 0, Math.cos(halfAngle),
    ]);
    const posedNode = doc.createNode('leftIndexProximal');
    armNode.addChild(posedNode);
    const posedRotAcc = addTrack(posedNode, 'rotation', posedVals);

    const animatedRotHashBefore = hashArray(animatedRotAcc.getArray()!);
    const animatedTransHashBefore = hashArray(animatedAcc.getArray()!);
    const posedRotHashBefore = hashArray(posedRotAcc.getArray()!);

    const report = pruneStaticAnimationChannels(doc, { pinnedBoneNames: ['specialTailBone'] });

    expect(report.totalChannelsBefore).toBe(13);
    expect(report.prunedChannels).toBe(5);
    expect(report.retainedChannels).toBe(8);
    expect(report.prunedByPath).toEqual({ rotation: 2, scale: 2, translation: 1 });
    expect(report.disposedSamplers).toBe(5);
    expect(report.disposedAccessors).toBe(6); // 5 output accessors + 1 dedicated input accessor
    expect(report.rawBytesSaved).toBeGreaterThan(0);

    // Verify retained channels and bit-exact payloads.
    const remainingKeys = anim
      .listChannels()
      .map((c) => `${c.getTargetNode()?.getName()}:${c.getTargetPath()}`)
      .sort();
    expect(remainingKeys).toEqual([
      'leftIndexProximal:rotation',
      'leftThumbProximal:rotation',
      'leftUpperArm:translation',
      'rig:hips:rotation',
      'rig:hips:translation',
      'root:rotation',
      'root:scale',
      'specialTailBone:rotation',
    ]);

    expect(sharedTimes.isDisposed()).toBe(false);
    expect(hashArray(animatedRotAcc.getArray()!)).toBe(animatedRotHashBefore);
    expect(hashArray(animatedAcc.getArray()!)).toBe(animatedTransHashBefore);
    expect(hashArray(posedRotAcc.getArray()!)).toBe(posedRotHashBefore);
  });

  it('handles CUBICSPLINE channels safely (prunes zero-tangent rest tracks, retains non-zero-tangent tracks)', () => {
    const doc = new Document();
    const buf = doc.createBuffer();
    const scene = doc.createScene('Scene');
    const a = doc.createNode('boneA');
    const b = doc.createNode('boneB');
    scene.addChild(a).addChild(b);

    const anim = doc.createAnimation('cubic');
    const times = doc.createAccessor().setType('SCALAR').setArray(new Float32Array([0, 1])).setBuffer(buf);

    // boneA: rest scale [1,1,1] with 0 tangents -> prune
    const flatCubic = doc
      .createAccessor()
      .setType('VEC3')
      .setArray(new Float32Array([0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0]))
      .setBuffer(buf);
    const sA = doc.createAnimationSampler().setInput(times).setOutput(flatCubic).setInterpolation('CUBICSPLINE');
    anim.addSampler(sA).addChannel(doc.createAnimationChannel().setTargetNode(a).setTargetPath('scale').setSampler(sA));

    // boneB: rest scale [1,1,1] at endpoints, but non-zero out-tangent -> curve bulges, MUST KEEP!
    const curvedCubic = doc
      .createAccessor()
      .setType('VEC3')
      .setArray(new Float32Array([0, 0, 0, 1, 1, 1, 0.5, 0.5, 0.5, -0.5, -0.5, -0.5, 1, 1, 1, 0, 0, 0]))
      .setBuffer(buf);
    const sB = doc.createAnimationSampler().setInput(times).setOutput(curvedCubic).setInterpolation('CUBICSPLINE');
    anim.addSampler(sB).addChannel(doc.createAnimationChannel().setTargetNode(b).setTargetPath('scale').setSampler(sB));

    const report = pruneStaticAnimationChannels(doc);
    expect(report.prunedChannels).toBe(1);
    expect(report.retainedChannels).toBe(1);
    expect(anim.listChannels()[0]?.getTargetNode()?.getName()).toBe('boneB');
  });
});

function bufferOr<T>(v: T): T {
  return v;
}

describe('Unit: UASTC_HDR Hard Rejection', () => {
  it('hard-rejects UASTC_HDR_4x4 (167), UASTC_HDR_6x6 (168), ASTC_4x4_SFLOAT vkFormat, and float-sample UASTC', () => {
    const hdr4x4 = buildSyntheticKtx2({ colorModel: DFD_MODEL_UASTC_HDR_4X4 });
    const hdr6x6 = buildSyntheticKtx2({ colorModel: DFD_MODEL_UASTC_HDR_6X6 });
    const astcSfloat = buildSyntheticKtx2({
      vkFormat: VK_FORMAT_ASTC_4X4_SFLOAT_BLOCK_EXT,
      colorModel: DFD_MODEL_UASTC_HDR_4X4,
    });
    const floatUastc = buildSyntheticKtx2({
      colorModel: DFD_MODEL_UASTC,
      sampleDataType: 0x80,
    });

    expect(() => assertNotUastcHdr(hdr4x4, 'hdr4x4')).toThrow(/UASTC_HDR/);
    expect(() => parseAndValidateKtx2(hdr4x4, { label: 'hdr4x4' })).toThrow(/UASTC_HDR/);
    expect(() => parseAndValidateKtx2(hdr6x6, { label: 'hdr6x6' })).toThrow(/UASTC_HDR/);
    expect(() => parseAndValidateKtx2(astcSfloat, { label: 'astcSfloat' })).toThrow(/UASTC_HDR/);
    expect(() => parseAndValidateKtx2(floatUastc, { label: 'floatUastc' })).toThrow(/UASTC_HDR/);
    expect(() => getPreset('uastc_hdr')).toThrow(/UASTC_HDR/);

    // Sanity check: valid ETC1S and LDR UASTC pass cleanly.
    const validEtc1s = buildSyntheticKtx2({ colorModel: DFD_MODEL_ETC1S, transferFunction: DFD_TRANSFER_SRGB });
    const validUastc = buildSyntheticKtx2({ colorModel: DFD_MODEL_UASTC, transferFunction: DFD_TRANSFER_LINEAR });
    expect(parseAndValidateKtx2(validEtc1s).codec).toBe('ETC1S');
    expect(parseAndValidateKtx2(validUastc).codec).toBe('UASTC');
  });

  it('rejects a GLB containing a UASTC_HDR KTX2 texture in both verifyGlbBytes and packGlb', async () => {
    const io = await getNodeIO();
    const doc = new Document();
    const buf = doc.createBuffer();
    const scene = doc.createScene('Scene');
    const hdrKtx2 = buildSyntheticKtx2({ colorModel: DFD_MODEL_UASTC_HDR_4X4 });
    const tex = doc.createTexture('BadHdrTex').setImage(hdrKtx2).setMimeType('image/ktx2');
    doc.createExtension(KHRTextureBasisu).setRequired(true);

    const mat = doc.createMaterial('BadMat').setBaseColorTexture(tex);
    const pos = doc.createAccessor().setType('VEC3').setArray(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0])).setBuffer(buf);
    const prim = doc.createPrimitive().setAttribute('POSITION', pos).setMaterial(mat);
    scene.addChild(doc.createNode('MeshNode').setMesh(doc.createMesh('M').addPrimitive(prim)));

    const badGlb = await io.writeBinary(doc);

    const verifyReport = await verifyGlbBytes(badGlb);
    expect(verifyReport.ok).toBe(false);
    expect(verifyReport.errors.some((e) => e.includes('UASTC_HDR'))).toBe(true);

    await expect(
      packGlb({ input: badGlb, preset: 'game-etc1s-uastc' }),
    ).rejects.toThrow(/UASTC_HDR/);
  });

  it.skipIf(!HAS_TOKTX)('assigns unspecified (none) color primaries for linear maps and BT.709 primaries for sRGB maps', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'foundry-ktx2-primaries-'));
    try {
      const pngPath = join(dir, 'sample.png');
      const pngBytes = await makeTestPng(16, 16, 128, 128, 255);
      await writeFile(pngPath, pngBytes);

      const linearRes = await encodeKtx2WithToktx(
        pngPath,
        join(dir, 'linear.ktx2'),
        { codec: 'uastc', oetf: 'linear', uastcQuality: 2, zcmp: 18 },
        'linear-normal',
      );
      expect(linearRes.header.codec).toBe('UASTC');
      expect(linearRes.header.transferFunction).toBe(DFD_TRANSFER_LINEAR);
      expect(linearRes.header.transferName).toBe('linear');
      expect(readKtx2ColorPrimaries(linearRes.bytes)).toBe(DFD_PRIMARIES_UNSPECIFIED);

      const srgbRes = await encodeKtx2WithToktx(
        pngPath,
        join(dir, 'srgb.ktx2'),
        { codec: 'etc1s', oetf: 'srgb', qlevel: 160 },
        'srgb-albedo',
      );
      expect(srgbRes.header.codec).toBe('ETC1S');
      expect(srgbRes.header.transferFunction).toBe(DFD_TRANSFER_SRGB);
      expect(srgbRes.header.transferName).toBe('srgb');
      expect(readKtx2ColorPrimaries(srgbRes.bytes)).toBe(DFD_PRIMARIES_BT709);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });
});

describe('Unit: VRM-Core Passthrough, Shared Texture Splitting & Demo WebP Preset', () => {
  it.skipIf(!HAS_TOKTX)('splits shared color/data texture and preserves VRMC_vrm + VRMC_node_constraint + VRMC_springBone + _INK losslessly', async () => {
    const srcGlb = await buildSyntheticTexturedVrmGlb();
    const packed = await packGlb({
      input: srcGlb,
      preset: 'game-etc1s-uastc',
      maxSize: 64,
    });

    expect(packed.splitSharedTextures).toBe(1);
    expect(packed.textures).toHaveLength(2);
    expect(packed.textures.find((t) => t.role === 'color')?.codec).toBe('ETC1S');
    expect(packed.textures.find((t) => t.role === 'color')?.oetf).toBe('srgb');
    expect(packed.textures.find((t) => t.role === 'data')?.codec).toBe('UASTC');
    expect(packed.textures.find((t) => t.role === 'data')?.oetf).toBe('linear');

    const vrm = inspectVrmExtensions(packed.bytes);
    expect(vrm.hasVrmCore).toBe(true);
    expect(vrm.rootExtensions).toEqual(expect.arrayContaining(['VRMC_vrm', 'VRMC_springBone']));
    expect(vrm.extensionsUsed).toEqual(
      expect.arrayContaining(['VRMC_vrm', 'VRMC_node_constraint', 'VRMC_springBone']),
    );
    expect(vrm.humanoidBoneCount).toBe(2);
    expect(vrm.nodeConstraintCount).toBe(1);
    expect(vrm.springBoneChainCount).toBe(1);
    expect(vrm.springBoneColliderCount).toBe(1);
    expect(vrm.invalidNodeReferences).toEqual([]);

    expect(packed.verification.ok).toBe(true);
    expect(packed.verification.hasMeshopt).toBe(true);
    expect(packed.verification.hasBasisu).toBe(true);
    expect(packed.verification.geometry.hasInkAttribute).toBe(true);
  });

  it('packs with demo-webp-exp preset emitting EXT_texture_webp + EXT_meshopt_compression', async () => {
    const srcGlb = await buildSyntheticTexturedVrmGlb();
    const packed = await packGlb({
      input: srcGlb,
      preset: 'demo-webp-exp',
      maxSize: 64,
    });

    expect(packed.verification.ok).toBe(true);
    expect(packed.verification.hasWebP).toBe(true);
    expect(packed.verification.hasMeshopt).toBe(true);
    expect(packed.verification.hasBasisu).toBe(false);
    expect(packed.textures.every((t) => t.mimeType === 'image/webp')).toBe(true);
    expect(packed.verification.vrm.hasVrmCore).toBe(true);
  });

  it('remaps VRMC_vrm, VRMC_node_constraint, and VRMC_springBone indices cleanly when node indices shift', async () => {
    const srcGlb = await buildSyntheticTexturedVrmGlb();
    const snapshot = extractVrmExtensions(srcGlb);

    // Reverse the nodes array (and update parent children arrays) to simulate shifted indices.
    const { json, bin } = parseGlb(srcGlb);
    const oldNodes = json.nodes as Array<Record<string, unknown>>;
    const n = oldNodes.length;
    const rev = (idx: number): number => n - 1 - idx;
    const newNodes = oldNodes
      .slice()
      .reverse()
      .map((node) => {
        const copy: Record<string, unknown> = { ...node };
        delete copy.extensions;
        if (Array.isArray(copy.children)) {
          copy.children = copy.children.map((c) => rev(c as number));
        }
        return copy;
      });
    json.nodes = newNodes;
    if (Array.isArray(json.scenes)) {
      for (const sc of json.scenes as Array<Record<string, unknown>>) {
        if (Array.isArray(sc.nodes)) sc.nodes = sc.nodes.map((idx) => rev(idx as number));
      }
    }
    delete json.extensions;
    delete json.extensionsUsed;

    const shiftedGlb = writeGlb(json, bin);
    const reattached = reattachVrmExtensions(shiftedGlb, snapshot);
    const inspected = inspectVrmExtensions(reattached);
    const { json: outJson } = parseGlb(reattached);
    const outNodes = outJson.nodes as Array<Record<string, unknown>>;

    expect(inspected.hasVrmCore).toBe(true);
    expect(inspected.invalidNodeReferences).toEqual([]);
    expect(outNodes[inspected.humanoidBones.hips!]?.name).toBe('hips');
    expect(outNodes[inspected.humanoidBones.leftUpperArm!]?.name).toBe('leftUpperArm');
    expect(inspected.nodeConstraintCount).toBe(1);
    expect(inspected.springBoneChainCount).toBe(1);

    const twistIdx = outNodes.findIndex((nd) => nd.name === 'leftUpperArmTwist');
    const twistExt = (outNodes[twistIdx]?.extensions as Record<string, any>)?.VRMC_node_constraint;
    expect(outNodes[twistExt.constraint.roll.source]?.name).toBe('leftUpperArm');
  });

  it('enforces verifier transfer-function, ETC1S-on-Normal rejection, and budget caps', async () => {
    const io = await getNodeIO();
    const doc = new Document();
    const buf = doc.createBuffer();
    const scene = doc.createScene('Scene');

    // Wrong transfer & wrong codec: ETC1S sRGB placed on Normal map!
    const badNormal = buildSyntheticKtx2({
      width: 64,
      height: 64,
      colorModel: DFD_MODEL_ETC1S,
      transferFunction: DFD_TRANSFER_SRGB,
    });
    const tex = doc.createTexture('BadNormal').setImage(badNormal).setMimeType('image/ktx2');
    doc.createExtension(KHRTextureBasisu).setRequired(true);

    const mat = doc.createMaterial('M').setNormalTexture(tex);
    const pos = doc.createAccessor().setType('VEC3').setArray(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0])).setBuffer(buf);
    const prim = doc.createPrimitive().setAttribute('POSITION', pos).setMaterial(mat);
    scene.addChild(doc.createNode('N').setMesh(doc.createMesh('Mesh').addPrimitive(prim)));

    const badGlb = await io.writeBinary(doc);
    const report = await verifyGlbBytes(badGlb, {
      maxBytes: 10,
      maxRgba8VramBytes: 100,
      maxTriangles: 0,
      requireVrmCore: true,
      requireMeshopt: true,
    });

    expect(report.ok).toBe(false);
    expect(report.errors.some((e) => e.includes('expected linear'))).toBe(true);
    expect(report.errors.some((e) => e.includes('must use UASTC'))).toBe(true);
    expect(report.errors.some((e) => e.includes('maxBytes'))).toBe(true);
    expect(report.errors.some((e) => e.includes('maxRgba8VramBytes'))).toBe(true);
    expect(report.errors.some((e) => e.includes('maxTriangles'))).toBe(true);
    expect(report.errors.some((e) => e.includes('requireVrmCore'))).toBe(true);
    expect(report.errors.some((e) => e.includes('requireMeshopt'))).toBe(true);
  });

  it('preserves, remaps, and validates dual VRMC_vrm + KHR_character + VRMC_springBone_limit and catches parity/limit errors', async () => {
    const baseGlb = await buildSyntheticTexturedVrmGlb();
    const { json, bin } = parseGlb(baseGlb);
    const nodes = json.nodes as Array<Record<string, unknown>>;
    const rootIdx = nodes.findIndex((n) => n.name === 'root');
    const hipsIdx = nodes.findIndex((n) => n.name === 'hips');
    const armIdx = nodes.findIndex((n) => n.name === 'leftUpperArm');
    const hairIdx = nodes.findIndex((n) => n.name === 'hairTip');

    // Add a Socket_Head node under hips.
    const socketIdx = nodes.length;
    nodes.push({ name: 'Socket_Head', translation: [0, 0.5, 0] });
    const hipsNode = nodes[hipsIdx]!;
    hipsNode.children = [...(Array.isArray(hipsNode.children) ? hipsNode.children : []), socketIdx];

    const exts = json.extensions as Record<string, any>;
    exts.KHR_character = {
      specVersion: '1.0',
      skeleton: {
        root: rootIdx,
        humanoid: {
          hips: hipsIdx,
          leftUpperArm: armIdx,
        },
      },
      sockets: {
        Socket_Head: socketIdx,
      },
    };
    exts.VRMC_springBone.springs[0].joints[0].extensions = {
      VRMC_springBone_limit: {
        specVersion: '1.0',
        limit: {
          cone: { angle: 0.5, rotation: [0, 0, 0, 1] },
        },
      },
    };
    exts.VRMC_springBone.springs.push({
      name: 'Tail',
      center: hipsIdx,
      joints: [
        {
          node: hairIdx,
          stiffness: 0.8,
          extensions: {
            VRMC_springBone_limit: {
              specVersion: '1.0',
              limit: { spherical: { pitch: [-0.2, 0.4], yaw: [-0.3, 0.3] } },
            },
          },
        },
      ],
    });
    json.extensionsUsed = ['VRMC_vrm', 'VRMC_node_constraint', 'VRMC_springBone', 'VRMC_springBone_limit', 'KHR_character'];

    const dualGlb = writeGlb(json, bin);

    // 1. Roundtrip pack + verify with requireKhrCharacter=true.
    const packed = await packGlb({ input: dualGlb, preset: 'demo-webp-exp', maxSize: 64 });
    expect(packed.vrmExtensionsPreserved).toEqual(
      expect.arrayContaining(['VRMC_vrm', 'VRMC_springBone', 'VRMC_springBone_limit', 'KHR_character']),
    );
    const verified = await verifyGlbBytes(packed.bytes, {
      requireVrmCore: true,
      requireKhrCharacter: true,
      requireMeshopt: true,
    });
    expect(verified.ok).toBe(true);
    expect(verified.vrm.hasVrmCore).toBe(true);
    expect(verified.vrm.hasKhrCharacter).toBe(true);
    expect(verified.vrm.khrCharacterBoneCount).toBe(2);
    expect(verified.vrm.springBoneLimitCount).toBe(2);
    expect(verified.vrm.invalidNodeReferences).toEqual([]);

    // 2. Remapping under reversed node indices keeps KHR_character + VRMC_springBone_limit intact.
    const snapshot = extractVrmExtensions(dualGlb);
    const { json: shiftedJson, bin: shiftedBin } = parseGlb(dualGlb);
    const origNodes = shiftedJson.nodes as Array<Record<string, unknown>>;
    const count = origNodes.length;
    const rev = (idx: number): number => count - 1 - idx;
    shiftedJson.nodes = origNodes
      .slice()
      .reverse()
      .map((node) => {
        const copy: Record<string, unknown> = { ...node };
        delete copy.extensions;
        if (Array.isArray(copy.children)) copy.children = copy.children.map((c) => rev(c as number));
        return copy;
      });
    if (Array.isArray(shiftedJson.scenes)) {
      for (const sc of shiftedJson.scenes as Array<Record<string, unknown>>) {
        if (Array.isArray(sc.nodes)) sc.nodes = sc.nodes.map((idx) => rev(idx as number));
      }
    }
    delete shiftedJson.extensions;
    delete shiftedJson.extensionsUsed;

    const reattached = reattachVrmExtensions(writeGlb(shiftedJson, shiftedBin), snapshot);
    const inspected = inspectVrmExtensions(reattached);
    const { json: outJson } = parseGlb(reattached);
    const outNodes = outJson.nodes as Array<Record<string, unknown>>;
    expect(inspected.hasVrmCore).toBe(true);
    expect(inspected.hasKhrCharacter).toBe(true);
    expect(inspected.springBoneLimitCount).toBe(2);
    expect(inspected.invalidNodeReferences).toEqual([]);
    expect(outNodes[inspected.khrCharacterBones.hips!]?.name).toBe('hips');
    expect(outNodes[inspected.khrCharacterBones.leftUpperArm!]?.name).toBe('leftUpperArm');
    expect(outNodes[inspected.khrCharacterSockets.Socket_Head!]?.name).toBe('Socket_Head');
    expect(outNodes[(outJson.extensions as Record<string, any>).KHR_character.skeleton.root]?.name).toBe('root');

    // 3. Parity mismatch + invalid VRMC_springBone_limit are flagged cleanly.
    const { json: brokenJson, bin: brokenBin } = parseGlb(dualGlb);
    const brokenExts = brokenJson.extensions as Record<string, any>;
    brokenExts.KHR_character.skeleton.humanoid.leftUpperArm = hipsIdx; // mismatch vs VRMC_vrm
    brokenExts.VRMC_springBone.springs[0].joints[0].extensions.VRMC_springBone_limit.limit.cone.angle = 5.0; // > PI
    const brokenReport = await verifyGlbBytes(writeGlb(brokenJson, brokenBin), { requireKhrCharacter: true });
    expect(brokenReport.ok).toBe(false);
    expect(brokenReport.vrm.invalidNodeReferences.some((e) => e.includes('parity mismatch'))).toBe(true);
    expect(brokenReport.vrm.invalidNodeReferences.some((e) => e.includes('cone.angle'))).toBe(true);

    // 4. Missing KHR_character fails requireKhrCharacter=true.
    const missingReport = await verifyGlbBytes(baseGlb, { requireKhrCharacter: true });
    expect(missingReport.ok).toBe(false);
    expect(missingReport.errors.some((e) => e.includes('requireKhrCharacter'))).toBe(true);
  });
});

describe('Optional Real-GLB Integration Tests (FOUNDRY_TEST_GLB)', () => {
  it.skipIf(!HAS_TOKTX || !OPTIONAL_TEST_GLB || !existsSync(OPTIONAL_TEST_GLB))(
    'verifies and round-trip packs a user-supplied GLB via FOUNDRY_TEST_GLB',
    async () => {
      const dir = await mkdtemp(join(tmpdir(), 'foundry-pack-it-'));
      try {
        const outPath = join(dir, 'packed.glb');
        const packed = await packGlb({
          input: OPTIONAL_TEST_GLB,
          output: outPath,
          preset: 'game-etc1s-uastc',
          maxSize: 1024,
          pruneStaticAnim: true,
        });
        expect(packed.verification.ok).toBe(true);
        expect(packed.verification.hasMeshopt).toBe(true);

        const cli = await runCli(['--verify-only', outPath, '--require-meshopt', '--json']);
        expect(cli.exitCode).toBe(0);
        expect((JSON.parse(cli.stdout) as { ok: boolean }).ok).toBe(true);
      } finally {
        await rm(dir, { recursive: true, force: true });
      }
    },
    60_000,
  );
});
