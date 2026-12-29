import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { basename, dirname, join } from 'node:path';
import type { Document } from '@gltf-transform/core';
import {
  EXTMeshoptCompression,
  EXTTextureWebP,
  KHRTextureBasisu,
} from '@gltf-transform/extensions';
import sharp, { type Sharp } from 'sharp';
import {
  pruneStaticAnimationChannels,
  type AnimPruneOptions,
  type AnimPruneReport,
} from './animPrune.ts';
import {
  getNodeIO,
  splitSharedColorDataTextures,
  STANDARD_TEXTURE_SLOTS,
} from './io.ts';
import {
  assertNotUastcHdr,
  DFD_TRANSFER_LINEAR,
  DFD_TRANSFER_SRGB,
  encodeKtx2WithToktx,
  parseAndValidateKtx2,
} from './ktx2.ts';
import { getPreset, type PackPresetName, type TextureRole } from './presets.ts';
import { verifyGlbBytes, type VerifyReport } from './verify.ts';
import {
  extractVrmExtensions,
  reattachVrmExtensions,
  type VrmExtensionSnapshot,
} from './vrmExtensions.ts';

export interface ScalarOrmFallback {
  roughness: number;
  metallic: number;
}

export interface PackOptions {
  /** Input GLB file path or raw GLB bytes. */
  input: string | Uint8Array;
  /** Optional output GLB file path. Parent directories are created automatically. */
  output?: string;
  /** Canonical packing preset. */
  preset: PackPresetName;
  /** Max texture dimension (px) along width/height. Defaults to preset defaultMaxSize. */
  maxSize?: number;
  /** Enable static animation channel pruning (keeping root/hips & pinned bones). */
  pruneStaticAnim?: boolean;
  /** Fine-grained static animation pruner options. */
  animPruneOptions?: AnimPruneOptions;
  /** Drop MetallicRoughness and Occlusion textures for lightweight mobile tier. */
  dropOrm?: boolean;
  /** Optional scalar roughness/metallic values applied when dropOrm=true. */
  scalarOrm?: ScalarOrmFallback;
  /** Emit external .ktx2 files alongside output GLB and remove embedded textures. */
  splitTextures?: boolean;
  /** Preserve VRMC_vrm, VRMC_node_constraint, VRMC_springBone losslessly. Default: true. */
  preserveVrmExtensions?: boolean;
  /** Optional scratch directory for temporary PNG/KTX2 files during toktx encoding. */
  tempDir?: string;
}

export interface PackedTextureSummary {
  name: string;
  role: TextureRole;
  mimeType: string;
  codec: 'ETC1S' | 'UASTC' | 'WEBP';
  oetf: 'srgb' | 'linear';
  width: number;
  height: number;
  byteLength: number;
  externalPath?: string;
}

export interface PackResult {
  preset: PackPresetName;
  maxSize: number;
  inputBytes: number;
  outputBytes: number;
  bytesSaved: number;
  splitSharedTextures: number;
  droppedOrmTextures: number;
  textures: PackedTextureSummary[];
  externalTexturePaths: string[];
  animPrune: AnimPruneReport | null;
  vrmExtensionsPreserved: string[];
  verification: VerifyReport;
  bytes: Uint8Array;
  outputPath?: string;
}

function dropOrmFromDocument(doc: Document, scalarOrm?: ScalarOrmFallback): number {
  for (const material of doc.getRoot().listMaterials()) {
    material.setMetallicRoughnessTexture(null);
    material.setOcclusionTexture(null);
    if (scalarOrm) {
      material.setRoughnessFactor(scalarOrm.roughness);
      material.setMetallicFactor(scalarOrm.metallic);
    }
  }
  const referenced = new Set<unknown>();
  for (const material of doc.getRoot().listMaterials()) {
    for (const slot of STANDARD_TEXTURE_SLOTS) {
      const tex = slot.get(material);
      if (tex) referenced.add(tex);
    }
  }
  let dropped = 0;
  for (const tex of [...doc.getRoot().listTextures()]) {
    if (!referenced.has(tex)) {
      tex.dispose();
      dropped++;
    }
  }
  return dropped;
}

function removeUnusedImageExtension(doc: Document, extName: string): void {
  for (const ext of doc.getRoot().listExtensionsUsed()) {
    if (ext.extensionName === extName) {
      ext.dispose();
    }
  }
}

async function prepareSharpPipeline(imageBytes: Uint8Array, maxSize: number): Promise<Sharp> {
  const buf = Buffer.from(imageBytes.buffer, imageBytes.byteOffset, imageBytes.byteLength);
  const meta = await sharp(buf).metadata();
  let pipeline = sharp(buf);
  // Expand 1- or 2-channel grayscale images to 3-channel RGB (exact byte expansion, no gamma shift)
  // so toktx encodes standard RGB/RGBA blocks without luminance sRGB warnings.
  if (meta.channels !== undefined && meta.channels < 3) {
    pipeline = pipeline.toColourspace('srgb');
  }
  return pipeline.resize({
    width: maxSize,
    height: maxSize,
    fit: 'inside',
    withoutEnlargement: true,
  });
}

/**
 * Packs a GLB according to one of the 3 canonical Foundry 3D presets:
 * - `game-etc1s-uastc`: ETC1S sRGB color + UASTC linear data + full mips + Meshopt (+ optional dropOrm)
 * - `studio-uastc-lossless`: UASTC quality 3 for all maps + full mips + Meshopt
 * - `demo-webp-exp`: WebP via sharp + EXT_texture_webp + Meshopt
 *
 * Guarantees:
 * - Hard rejection of UASTC_HDR on both input and output
 * - Automatic splitting of textures shared across color & linear data slots
 * - 100% lossless preservation of VRMC_vrm, VRMC_node_constraint, VRMC_springBone, _INK, and sparse morphs
 * - No destructive flatten/join/resample/quantize transforms
 */
export async function packGlb(options: PackOptions): Promise<PackResult> {
  const preset = getPreset(options.preset);
  const maxSize = options.maxSize ?? preset.defaultMaxSize;
  if (!Number.isInteger(maxSize) || maxSize <= 0) {
    throw new Error(`Invalid maxSize ${maxSize}: must be a positive integer.`);
  }
  if (options.splitTextures && !options.output) {
    throw new Error('splitTextures=true requires an explicit output path.');
  }

  const rawInput =
    typeof options.input === 'string' ? await readFile(options.input) : options.input;
  const inputBytes = new Uint8Array(rawInput.buffer, rawInput.byteOffset, rawInput.byteLength);

  // 1. Extract unregistered VRM-Core extensions before @gltf-transform strips them.
  const preserveVrm = options.preserveVrmExtensions ?? true;
  const vrmSnapshot: VrmExtensionSnapshot | null = preserveVrm
    ? extractVrmExtensions(inputBytes)
    : null;

  // 2. Decode document with Meshopt support.
  const io = await getNodeIO();
  const doc = await io.readBinary(inputBytes);

  // 3. Immediately reject any UASTC_HDR input textures before touching anything.
  for (let i = 0; i < doc.getRoot().listTextures().length; i++) {
    const tex = doc.getRoot().listTextures()[i];
    if (!tex) continue;
    const img = tex.getImage();
    if (img && tex.getMimeType() === 'image/ktx2') {
      assertNotUastcHdr(img, tex.getName() || `input_texture_${i}`);
    }
  }

  // 4. Optional ORM drop for mobile tier.
  const dropOrm = options.dropOrm ?? preset.defaultDropOrm;
  const droppedOrmTextures = dropOrm ? dropOrmFromDocument(doc, options.scalarOrm) : 0;

  // 5. Optional static animation channel pruning.
  const pruneAnim = options.pruneStaticAnim ?? preset.defaultPruneStaticAnim;
  const animPrune = pruneAnim
    ? pruneStaticAnimationChannels(doc, options.animPruneOptions)
    : null;

  // 6. Split textures shared across conflicting color & linear data slots.
  const { roleByTexture, slugByTexture, splitCount: splitSharedTextures } =
    splitSharedColorDataTextures(doc);

  // 7. Encode textures according to preset.
  const ownedTempDir = options.tempDir === undefined;
  const workDir = options.tempDir ?? (await mkdtemp(join(tmpdir(), 'foundry-gltf-pack-')));
  const textureSummaries: PackedTextureSummary[] = [];
  const externalTexturePaths: string[] = [];

  try {
    if (options.tempDir !== undefined) {
      await mkdir(workDir, { recursive: true });
    }

    const stem = options.output ? basename(options.output, '.glb') : 'asset';
    const outDir = options.output ? dirname(options.output) : workDir;
    if (options.splitTextures && options.output) {
      await mkdir(outDir, { recursive: true });
    }

    const textures = [...doc.getRoot().listTextures()];
    let embeddedKtx2Count = 0;
    let embeddedWebpCount = 0;

    for (let idx = 0; idx < textures.length; idx++) {
      const tex = textures[idx];
      if (!tex) continue;
      const role: TextureRole = roleByTexture.get(tex) ?? 'color';
      const slug = slugByTexture.get(tex) ?? `tex_${idx}`;
      const name = tex.getName() || `${stem}_${slug}_${idx}`;
      const img = tex.getImage();
      if (!img || img.byteLength === 0) {
        throw new Error(`Texture "${name}" has no image payload.`);
      }

      if (preset.textureFormat === 'ktx2') {
        const slotSpec = role === 'color' ? preset.colorKtx2 : preset.dataKtx2;
        if (!slotSpec) {
          throw new Error(`Preset "${preset.name}" is missing KTX2 config for role "${role}".`);
        }

        let ktxBytes: Uint8Array;
        let width: number;
        let height: number;
        let codec: 'ETC1S' | 'UASTC';

        if (tex.getMimeType() === 'image/ktx2') {
          // Validate existing KTX2 (including UASTC_HDR rejection and slot compatibility).
          const header = parseAndValidateKtx2(img, { expectedSize: maxSize, label: name });
          const wantCodec = slotSpec.codec === 'etc1s' ? 'ETC1S' : 'UASTC';
          const wantTransfer =
            slotSpec.oetf === 'srgb' ? DFD_TRANSFER_SRGB : DFD_TRANSFER_LINEAR;
          if (header.codec !== wantCodec) {
            throw new Error(
              `Pre-encoded KTX2 texture "${name}" has codec ${header.codec}, but preset "${preset.name}" requires ${wantCodec} for role "${role}". Provide PNG/JPEG/WebP source textures to re-encode.`,
            );
          }
          if (header.transferFunction !== wantTransfer) {
            throw new Error(
              `Pre-encoded KTX2 texture "${name}" has transferFunction=${header.transferFunction}, expected ${wantTransfer} (${slotSpec.oetf}).`,
            );
          }
          ktxBytes = img;
          width = header.width;
          height = header.height;
          codec = header.codec;
        } else {
          const pngPath = join(workDir, `${stem}_t${idx}.png`);
          const ktxPath = join(workDir, `${stem}_t${idx}.ktx2`);
          const pipeline = await prepareSharpPipeline(img, maxSize);
          await pipeline.png().toFile(pngPath);

          const encoded = await encodeKtx2WithToktx(pngPath, ktxPath, slotSpec, name);
          ktxBytes = encoded.bytes;
          width = encoded.header.width;
          height = encoded.header.height;
          codec = encoded.header.codec;
        }

        if (options.splitTextures) {
          const extPath = join(outDir, `${stem}_${slug}${idx > 0 && externalTexturePaths.includes(join(outDir, `${stem}_${slug}.ktx2`)) ? `_${idx}` : ''}.ktx2`);
          await writeFile(extPath, ktxBytes);
          externalTexturePaths.push(extPath);
          for (const material of doc.getRoot().listMaterials()) {
            for (const slot of STANDARD_TEXTURE_SLOTS) {
              if (slot.get(material) === tex) {
                slot.set(material, null);
              }
            }
          }
          tex.dispose();
          textureSummaries.push({
            name,
            role,
            mimeType: 'image/ktx2',
            codec,
            oetf: slotSpec.oetf,
            width,
            height,
            byteLength: ktxBytes.byteLength,
            externalPath: extPath,
          });
        } else {
          tex.setImage(ktxBytes).setMimeType('image/ktx2').setURI('');
          embeddedKtx2Count++;
          textureSummaries.push({
            name,
            role,
            mimeType: 'image/ktx2',
            codec,
            oetf: slotSpec.oetf,
            width,
            height,
            byteLength: ktxBytes.byteLength,
          });
        }
      } else {
        // demo-webp-exp preset
        if (tex.getMimeType() === 'image/ktx2') {
          throw new Error(
            `Texture "${name}" is already KTX2; preset "demo-webp-exp" requires PNG/JPEG/WebP source textures.`,
          );
        }
        const webpCfg = role === 'color' ? preset.colorWebp : preset.dataWebp;
        if (!webpCfg) {
          throw new Error(`Preset "${preset.name}" is missing WebP config for role "${role}".`);
        }
        const pipeline = await prepareSharpPipeline(img, maxSize);
        const { data, info } = await pipeline
          .webp({
            quality: webpCfg.quality,
            effort: webpCfg.effort,
            lossless: webpCfg.lossless,
          })
          .toBuffer({ resolveWithObject: true });

        const webpBytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        tex.setImage(webpBytes).setMimeType('image/webp').setURI('');
        embeddedWebpCount++;
        textureSummaries.push({
          name,
          role,
          mimeType: 'image/webp',
          codec: 'WEBP',
          oetf: role === 'color' ? 'srgb' : 'linear',
          width: info.width,
          height: info.height,
          byteLength: webpBytes.byteLength,
        });
      }
    }

    // Update texture container extensions cleanly.
    if (embeddedKtx2Count > 0) {
      doc.createExtension(KHRTextureBasisu).setRequired(true);
    } else {
      removeUnusedImageExtension(doc, 'KHR_texture_basisu');
    }

    if (embeddedWebpCount > 0) {
      doc.createExtension(EXTTextureWebP).setRequired(true);
    } else {
      removeUnusedImageExtension(doc, 'EXT_texture_webp');
    }

    // Direct EXT_meshopt_compression without flatten/join/quantize preserves every node index,
    // custom vertex attribute (_INK), sparse morph target, and retained animation keyframe losslessly.
    if (preset.requireMeshopt) {
      doc.createExtension(EXTMeshoptCompression).setRequired(true);
    }

    // 8. Serialize GLB and re-attach VRM-Core extensions losslessly.
    let outBytes: Uint8Array = await io.writeBinary(doc);
    const vrmExtensionsPreserved: string[] = [];
    if (vrmSnapshot !== null && vrmSnapshot.extensionsUsed.length > 0) {
      outBytes = reattachVrmExtensions(outBytes, vrmSnapshot);
      vrmExtensionsPreserved.push(...vrmSnapshot.extensionsUsed);
    }

    // 9. Post-pack deterministic verification.
    const verification = await verifyGlbBytes(
      outBytes,
      {
        requireMeshopt: preset.requireMeshopt,
        expectedTextureFormat:
          textureSummaries.length > 0 && !options.splitTextures ? preset.textureFormat : 'any',
        expectedPreset: !options.splitTextures && textureSummaries.length > 0 ? preset.name : undefined,
        expectedMaxTextureSize: maxSize,
      },
      options.output,
    );

    if (!verification.ok) {
      throw new Error(
        `Post-pack verification failed:\n  - ${verification.errors.join('\n  - ')}`,
      );
    }

    if (options.output) {
      await mkdir(dirname(options.output), { recursive: true });
      await writeFile(options.output, outBytes);
    }

    return {
      preset: preset.name,
      maxSize,
      inputBytes: inputBytes.byteLength,
      outputBytes: outBytes.byteLength,
      bytesSaved: inputBytes.byteLength - outBytes.byteLength,
      splitSharedTextures,
      droppedOrmTextures,
      textures: textureSummaries,
      externalTexturePaths,
      animPrune,
      vrmExtensionsPreserved,
      verification,
      bytes: outBytes,
      ...(options.output !== undefined ? { outputPath: options.output } : {}),
    };
  } finally {
    if (ownedTempDir) {
      await rm(workDir, { recursive: true, force: true });
    }
  }
}
