import { readFile } from 'node:fs/promises';
import sharp from 'sharp';
import { parseGlb } from './glb.ts';
import { collectTextureUsage, getNodeIO } from './io.ts';
import {
  DFD_TRANSFER_LINEAR,
  DFD_TRANSFER_SRGB,
  parseAndValidateKtx2,
  type Ktx2HeaderInfo,
} from './ktx2.ts';
import { getPreset, type PackPresetName, type TextureRole } from './presets.ts';
import { inspectVrmExtensions, type VrmExtensionInspection } from './vrmExtensions.ts';

export interface VerifyBudgetOptions {
  maxBytes?: number;
  maxRgba8VramBytes?: number;
  maxTriangles?: number;
  maxSplitHeadVertices?: number;
  maxSplitHeadMorphVramMiB?: number;
  requireVrmCore?: boolean;
  requireKhrCharacter?: boolean;
  requireMeshopt?: boolean;
  expectedTextureFormat?: 'ktx2' | 'webp' | 'any';
  expectedPreset?: PackPresetName;
  expectedMaxTextureSize?: number;
}

export interface TextureVerifyReport {
  index: number;
  name: string;
  mimeType: string;
  byteLength: number;
  slots: string[];
  roles: TextureRole[];
  width: number;
  height: number;
  rgba8VramBytes: number;
  block4bppBytes: number;
  block8bppBytes: number;
  ktx2?: Ktx2HeaderInfo;
}

export interface SplitHeadMetrics {
  meshName: string;
  vertices: number;
  triangles: number;
  morphTargetCount: number;
  sparseMorphTargetCount: number;
  morphAttributes: string[];
  morphVramBytes: number;
  morphVramMiB: number;
}

export interface VerifyReport {
  ok: boolean;
  file?: string;
  bytes: number;
  errors: string[];
  warnings: string[];
  extensionsUsed: string[];
  extensionsRequired: string[];
  hasMeshopt: boolean;
  hasBasisu: boolean;
  hasWebP: boolean;
  vrm: VrmExtensionInspection;
  geometry: {
    meshCount: number;
    primitiveCount: number;
    nodeCount: number;
    vertexCount: number;
    triangleCount: number;
    skinCount: number;
    jointCounts: number[];
    maxSkinJoints: number;
    maxWeightsPerVertex: number;
    customAttributes: string[];
    hasInkAttribute: boolean;
    totalMorphTargets: number;
    sparseMorphTargets: number;
    splitHead: SplitHeadMetrics | null;
  };
  animations: {
    count: number;
    totalChannels: number;
    totalSamplers: number;
    names: string[];
  };
  textures: TextureVerifyReport[];
  vram: {
    rgba8VramBytes: number;
    block4bppBytes: number;
    block8bppBytes: number;
  };
}

function toBytes(input: Uint8Array | Buffer): Uint8Array {
  return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
}

/**
 * Verifies raw GLB bytes against KTX2/DFD invariants (hard fail on UASTC_HDR),
 * transfer/codec slot rules, VRM-Core index integrity, animation sanity,
 * and optional geometry/VRAM/payload budgets.
 */
export async function verifyGlbBytes(
  rawBytes: Uint8Array,
  options: VerifyBudgetOptions = {},
  fileLabel?: string,
): Promise<VerifyReport> {
  const bytes = toBytes(rawBytes);
  const errors: string[] = [];
  const warnings: string[] = [];

  // 1. Validate raw GLB container and JSON metadata.
  const { json } = parseGlb(bytes);
  const extensionsUsed = Array.isArray(json.extensionsUsed)
    ? json.extensionsUsed.filter((x): x is string => typeof x === 'string')
    : [];
  const extensionsRequired = Array.isArray(json.extensionsRequired)
    ? json.extensionsRequired.filter((x): x is string => typeof x === 'string')
    : [];

  const hasMeshopt =
    extensionsUsed.includes('EXT_meshopt_compression') ||
    extensionsUsed.includes('KHR_meshopt_compression');
  const hasBasisu = extensionsUsed.includes('KHR_texture_basisu');
  const hasWebP = extensionsUsed.includes('EXT_texture_webp');

  // 2. Inspect VRM-Core extensions from raw JSON before @gltf-transform strips them.
  const vrm = inspectVrmExtensions(bytes);
  for (const invalidRef of vrm.invalidNodeReferences) {
    errors.push(`Invalid VRM node reference: ${invalidRef}`);
  }

  // 3. Decode with @gltf-transform/core + MeshoptDecoder.
  const io = await getNodeIO();
  const doc = await io.readBinary(bytes);
  const root = doc.getRoot();

  // 4. Geometry, skins, custom attributes, morph targets, and split-head metrics.
  let primitiveCount = 0;
  let vertexCount = 0;
  let triangleCount = 0;
  let maxWeightsPerVertex = 0;
  let totalMorphTargets = 0;
  let sparseMorphTargets = 0;
  const customAttributeSet = new Set<string>();
  const morphMeshes: SplitHeadMetrics[] = [];

  for (const mesh of root.listMeshes()) {
    let meshVerts = 0;
    let meshTris = 0;
    let meshMorphCount = 0;
    let meshSparseMorphCount = 0;
    const meshMorphAttrSet = new Set<string>();

    for (const prim of mesh.listPrimitives()) {
      primitiveCount++;
      const pos = prim.getAttribute('POSITION');
      const primVerts = pos?.getCount() ?? 0;
      vertexCount += primVerts;
      meshVerts += primVerts;

      const indices = prim.getIndices();
      const primTris =
        prim.getMode() === 4
          ? (indices ? indices.getCount() : primVerts) / 3
          : 0;
      triangleCount += primTris;
      meshTris += primTris;

      let weightSets = 0;
      for (const semantic of prim.listSemantics()) {
        if (/^WEIGHTS_\d+$/.test(semantic)) {
          weightSets++;
        }
        if (semantic.startsWith('_')) {
          customAttributeSet.add(semantic);
        }
      }
      if (weightSets * 4 > maxWeightsPerVertex) {
        maxWeightsPerVertex = weightSets * 4;
      }

      const targets = prim.listTargets();
      if (targets.length > 0) {
        totalMorphTargets += targets.length;
        meshMorphCount = Math.max(meshMorphCount, targets.length);
        for (let tIdx = 0; tIdx < targets.length; tIdx++) {
          const target = targets[tIdx];
          if (!target) continue;
          for (const sem of target.listSemantics()) {
            meshMorphAttrSet.add(sem);
          }
          const tPos = target.getAttribute('POSITION');
          if (tPos) {
            if (tPos.getSparse()) {
              sparseMorphTargets++;
              meshSparseMorphCount++;
            }
            const arr = tPos.getArray();
            if (arr) {
              for (let k = 0; k < arr.length; k++) {
                const v = arr[k];
                if (v !== undefined && !Number.isFinite(v)) {
                  errors.push(
                    `Mesh "${mesh.getName()}" morph target ${tIdx} contains non-finite POSITION delta.`,
                  );
                  break;
                }
              }
            }
          }
        }
      }
    }

    if (meshMorphCount > 0) {
      const morphAttributes = [...meshMorphAttrSet].sort();
      const attrSlots = Math.max(1, morphAttributes.length);
      // Three.js stores morph target textures as RGBA32F (16 bytes per vertex per morph attribute per target).
      const morphVramBytes = meshVerts * meshMorphCount * attrSlots * 16;
      morphMeshes.push({
        meshName: mesh.getName() || 'unnamed_morph_mesh',
        vertices: meshVerts,
        triangles: meshTris,
        morphTargetCount: meshMorphCount,
        sparseMorphTargetCount: meshSparseMorphCount,
        morphAttributes,
        morphVramBytes,
        morphVramMiB: morphVramBytes / (1024 * 1024),
      });
    }
  }

  const splitHead =
    morphMeshes.find((m) => /head/i.test(m.meshName)) ??
    (morphMeshes.length === 1 ? (morphMeshes[0] ?? null) : null);

  const skins = root.listSkins();
  const jointCounts = skins.map((s) => s.listJoints().length);
  const maxSkinJoints = jointCounts.length > 0 ? Math.max(...jointCounts) : 0;

  // 5. Animations validation.
  const anims = root.listAnimations();
  let totalChannels = 0;
  let totalSamplers = 0;
  const animNames: string[] = [];

  for (const anim of anims) {
    animNames.push(anim.getName());
    totalChannels += anim.listChannels().length;
    totalSamplers += anim.listSamplers().length;

    for (let sIdx = 0; sIdx < anim.listSamplers().length; sIdx++) {
      const sampler = anim.listSamplers()[sIdx];
      if (!sampler) continue;
      const inp = sampler.getInput();
      const out = sampler.getOutput();
      const times = inp?.getArray();
      const values = out?.getArray();
      if (!times || times.length === 0 || !values || values.length === 0) {
        errors.push(`Animation "${anim.getName()}" sampler[${sIdx}] has empty input/output accessor.`);
        continue;
      }
      for (let i = 0; i < times.length; i++) {
        const t = times[i];
        if (t === undefined || !Number.isFinite(t)) {
          errors.push(`Animation "${anim.getName()}" sampler[${sIdx}] has non-finite timestamp.`);
          break;
        }
        if (i > 0) {
          const prev = times[i - 1];
          if (prev !== undefined && t <= prev) {
            errors.push(
              `Animation "${anim.getName()}" sampler[${sIdx}] has non-increasing timestamps (${prev} -> ${t}).`,
            );
            break;
          }
        }
      }
      for (let i = 0; i < values.length; i++) {
        const v = values[i];
        if (v === undefined || !Number.isFinite(v)) {
          errors.push(`Animation "${anim.getName()}" sampler[${sIdx}] has non-finite output value.`);
          break;
        }
      }
    }
  }

  // 6. Textures, KTX2/DFD/UASTC_HDR checks, transfer function checks, and VRAM estimation.
  const usage = collectTextureUsage(doc);
  const textureReports: TextureVerifyReport[] = [];
  let totalRgba8VramBytes = 0;
  let totalBlock4bppBytes = 0;
  let totalBlock8bppBytes = 0;

  const expectedPresetCfg = options.expectedPreset ? getPreset(options.expectedPreset) : null;
  const textures = root.listTextures();

  for (let i = 0; i < textures.length; i++) {
    const tex = textures[i];
    if (!tex) continue;
    const name = tex.getName() || `texture_${i}`;
    const mimeType = tex.getMimeType() || 'application/octet-stream';
    const image = tex.getImage();
    const texUsage = usage.get(tex);
    const slots = texUsage?.slots ?? [];
    const roles = texUsage ? [...texUsage.roles] : (['color'] as TextureRole[]);

    if (roles.includes('color') && roles.includes('data')) {
      errors.push(
        `Texture "${name}" is shared across conflicting color and linear data slots (${slots.join(', ')}). Split shared textures before encoding.`,
      );
    }

    if (!image || image.byteLength === 0) {
      errors.push(`Texture "${name}" has empty image buffer.`);
      continue;
    }

    if (options.expectedTextureFormat === 'ktx2' && mimeType !== 'image/ktx2') {
      errors.push(`Texture "${name}" has mimeType "${mimeType}", expected "image/ktx2".`);
    } else if (options.expectedTextureFormat === 'webp' && mimeType !== 'image/webp') {
      errors.push(`Texture "${name}" has mimeType "${mimeType}", expected "image/webp".`);
    }

    if (mimeType === 'image/ktx2') {
      try {
        const header = parseAndValidateKtx2(image, {
          expectedSize: options.expectedMaxTextureSize,
          label: name,
        });

        const isColor = roles.includes('color');
        const isData = roles.includes('data');

        if (isColor && !isData) {
          if (header.transferFunction !== DFD_TRANSFER_SRGB) {
            errors.push(
              `Color texture "${name}" (${slots.join(', ') || 'color'}) has transferFunction=${header.transferFunction} (${header.transferName}), expected sRGB (${DFD_TRANSFER_SRGB}).`,
            );
          }
          if (expectedPresetCfg?.colorKtx2) {
            const wantCodec = expectedPresetCfg.colorKtx2.codec === 'etc1s' ? 'ETC1S' : 'UASTC';
            if (header.codec !== wantCodec) {
              errors.push(
                `Color texture "${name}" has codec ${header.codec}, preset "${expectedPresetCfg.name}" requires ${wantCodec}.`,
              );
            }
          }
        } else if (isData && !isColor) {
          if (header.transferFunction !== DFD_TRANSFER_LINEAR) {
            errors.push(
              `Linear data texture "${name}" (${slots.join(', ') || 'data'}) has transferFunction=${header.transferFunction} (${header.transferName}), expected linear (${DFD_TRANSFER_LINEAR}).`,
            );
          }
          if (header.codec !== 'UASTC') {
            errors.push(
              `Linear data texture "${name}" (${slots.join(', ') || 'data'}) uses ${header.codec}; linear Normal/ORM/TintMask maps must use UASTC (never ETC1S).`,
            );
          }
        }

        totalRgba8VramBytes += header.rgba8VramBytes;
        totalBlock4bppBytes += header.block4bppBytes;
        totalBlock8bppBytes += header.block8bppBytes;

        textureReports.push({
          index: i,
          name,
          mimeType,
          byteLength: image.byteLength,
          slots,
          roles,
          width: header.width,
          height: header.height,
          rgba8VramBytes: header.rgba8VramBytes,
          block4bppBytes: header.block4bppBytes,
          block8bppBytes: header.block8bppBytes,
          ktx2: header,
        });
      } catch (err) {
        errors.push(err instanceof Error ? err.message : String(err));
      }
    } else {
      // PNG / JPEG / WebP image dimensions & conservative mipmapped RGBA8 VRAM estimate.
      try {
        const meta = await sharp(Buffer.from(image.buffer, image.byteOffset, image.byteLength)).metadata();
        const width = meta.width ?? 0;
        const height = meta.height ?? 0;
        if (width <= 0 || height <= 0) {
          errors.push(`Texture "${name}" (${mimeType}) has invalid image dimensions ${width}x${height}.`);
        }
        if (
          options.expectedMaxTextureSize !== undefined &&
          (width > options.expectedMaxTextureSize || height > options.expectedMaxTextureSize)
        ) {
          errors.push(
            `Texture "${name}" dimensions ${width}x${height} exceed expected max size ${options.expectedMaxTextureSize}px.`,
          );
        }
        const levels = width > 0 && height > 0 ? Math.floor(Math.log2(Math.max(width, height))) + 1 : 0;
        let rgba8 = 0;
        for (let lv = 0; lv < levels; lv++) {
          rgba8 += Math.max(1, width >> lv) * Math.max(1, height >> lv) * 4;
        }
        totalRgba8VramBytes += rgba8;
        textureReports.push({
          index: i,
          name,
          mimeType,
          byteLength: image.byteLength,
          slots,
          roles,
          width,
          height,
          rgba8VramBytes: rgba8,
          block4bppBytes: 0,
          block8bppBytes: 0,
        });
      } catch (err) {
        errors.push(
          `Failed to inspect texture "${name}" (${mimeType}): ${err instanceof Error ? err.message : String(err)}`,
        );
      }
    }
  }

  // 7. Optional budget assertions.
  if (options.maxBytes !== undefined && bytes.byteLength > options.maxBytes) {
    errors.push(`Payload size ${bytes.byteLength} bytes exceeds maxBytes ${options.maxBytes}.`);
  }
  if (options.maxRgba8VramBytes !== undefined && totalRgba8VramBytes > options.maxRgba8VramBytes) {
    errors.push(
      `Conservative RGBA8 VRAM ${totalRgba8VramBytes} bytes exceeds maxRgba8VramBytes ${options.maxRgba8VramBytes}.`,
    );
  }
  if (options.maxTriangles !== undefined && triangleCount > options.maxTriangles) {
    errors.push(`Triangle count ${triangleCount} exceeds maxTriangles ${options.maxTriangles}.`);
  }
  if (options.maxSplitHeadVertices !== undefined) {
    if (!splitHead) {
      errors.push('Budget requires maxSplitHeadVertices check, but no morph-bearing Split Head mesh was found.');
    } else if (splitHead.vertices > options.maxSplitHeadVertices) {
      errors.push(
        `Split Head mesh "${splitHead.meshName}" has ${splitHead.vertices} vertices, exceeding maxSplitHeadVertices ${options.maxSplitHeadVertices}.`,
      );
    }
  }
  if (options.maxSplitHeadMorphVramMiB !== undefined) {
    if (!splitHead) {
      errors.push('Budget requires maxSplitHeadMorphVramMiB check, but no morph-bearing Split Head mesh was found.');
    } else if (splitHead.morphVramMiB > options.maxSplitHeadMorphVramMiB) {
      errors.push(
        `Split Head mesh "${splitHead.meshName}" morph VRAM ${splitHead.morphVramMiB.toFixed(3)} MiB exceeds maxSplitHeadMorphVramMiB ${options.maxSplitHeadMorphVramMiB} MiB.`,
      );
    }
  }
  if (options.requireVrmCore && !vrm.hasVrmCore) {
    errors.push('GLB is missing required VRMC_vrm humanoid extension (requireVrmCore=true).');
  }
  if (options.requireKhrCharacter && !vrm.hasKhrCharacter) {
    errors.push('GLB is missing required KHR_character extension (requireKhrCharacter=true).');
  }
  if (options.requireMeshopt && !hasMeshopt) {
    errors.push('GLB is missing required EXT_meshopt_compression extension (requireMeshopt=true).');
  }

  const customAttributes = [...customAttributeSet].sort();

  return {
    ok: errors.length === 0,
    ...(fileLabel !== undefined ? { file: fileLabel } : {}),
    bytes: bytes.byteLength,
    errors,
    warnings,
    extensionsUsed,
    extensionsRequired,
    hasMeshopt,
    hasBasisu,
    hasWebP,
    vrm,
    geometry: {
      meshCount: root.listMeshes().length,
      primitiveCount,
      nodeCount: root.listNodes().length,
      vertexCount,
      triangleCount,
      skinCount: skins.length,
      jointCounts,
      maxSkinJoints,
      maxWeightsPerVertex,
      customAttributes,
      hasInkAttribute: customAttributeSet.has('_INK'),
      totalMorphTargets,
      sparseMorphTargets,
      splitHead,
    },
    animations: {
      count: anims.length,
      totalChannels,
      totalSamplers,
      names: animNames,
    },
    textures: textureReports,
    vram: {
      rgba8VramBytes: totalRgba8VramBytes,
      block4bppBytes: totalBlock4bppBytes,
      block8bppBytes: totalBlock8bppBytes,
    },
  };
}

/**
 * Reads a GLB file from disk and runs full deterministic verification.
 */
export async function verifyGlbFile(
  filePath: string,
  options: VerifyBudgetOptions = {},
): Promise<VerifyReport> {
  const buf = await readFile(filePath);
  return verifyGlbBytes(toBytes(buf), options, filePath);
}
