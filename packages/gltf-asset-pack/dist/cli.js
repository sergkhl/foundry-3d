#!/usr/bin/env node
import { realpathSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { packGlb } from './pack.js';
import { getPreset, PRESET_NAMES } from './presets.js';
import { verifyGlbFile } from './verify.js';
const USAGE = `Usage:
  gltf-asset-pack pack --input <in.glb> --output <out.glb> --preset <preset> [options]
  gltf-asset-pack --verify-only <file.glb> [budget options] [--json]
  gltf-asset-pack verify <file.glb> [budget options] [--json]

Presets:
  ${PRESET_NAMES.join(', ')}

Pack options:
  --input <path>             Source GLB file path
  --output <path>            Output GLB file path
  --preset <name>            Canonical preset (${PRESET_NAMES.join(' | ')})
  --max-size <px>            Max texture width/height in pixels
  --prune-static-anim        Prune constant static animation channels (keeps root & hips)
  --pin-bone <name>          Additional bone name to pin during animation pruning (repeatable)
  --drop-orm                 Drop MetallicRoughness & Occlusion textures (mobile tier)
  --split-textures           Write external .ktx2 textures alongside GLB
  --json                     Print machine-readable JSON summary

Verify options:
  --verify-only <path>       Verify a GLB without modifying it
  --preset <name>            Assert textures, default max size, and meshopt match preset
  --max-size <px>            Assert max texture dimension <= px (overrides preset defaultMaxSize)
  --max-bytes <n>            Assert file payload <= n bytes
  --max-vram-bytes <n>       Assert conservative RGBA8 VRAM <= n bytes
  --max-triangles <n>        Assert total triangles <= n
  --max-split-head-verts <n> Assert Split Head vertices <= n
  --max-split-head-morph-mib <n> Assert Split Head morph VRAM <= n MiB
  --require-vrm-core         Assert VRMC_vrm humanoid extension is present
  --require-khr-character    Assert KHR_character extension is present
  --require-meshopt          Assert EXT_meshopt_compression is present
  --require-rigid-socket     Assert 0 skins, no JOINTS_0, and rigid Socket_* extras
  --require-hat-tuck-morph   Assert Body_Hair has _PROXY_NORMAL and POSITION-only hatTuck (and goggleTuck if present) morph
  --require-goggle-tuck-morph Assert Body_Hair has _PROXY_NORMAL and POSITION-only goggleTuck morph
  --json                     Print machine-readable JSON report
`;
function nextValue(argv, index, flag) {
    const val = argv[index + 1];
    if (val === undefined || val.startsWith('--')) {
        throw new Error(`Missing value for ${flag}.`);
    }
    return val;
}
function parsePositiveNumber(raw, flag) {
    const n = Number(raw);
    if (!Number.isFinite(n) || n <= 0) {
        throw new Error(`Invalid numeric value for ${flag}: "${raw}".`);
    }
    return n;
}
function parsePositiveInt(raw, flag) {
    const n = parsePositiveNumber(raw, flag);
    if (!Number.isInteger(n)) {
        throw new Error(`Expected integer for ${flag}: "${raw}".`);
    }
    return n;
}
function formatBytes(bytes) {
    if (bytes >= 1_000_000)
        return `${(bytes / 1_000_000).toFixed(2)} MB (${bytes} B)`;
    if (bytes >= 1_000)
        return `${(bytes / 1_000).toFixed(1)} KB (${bytes} B)`;
    return `${bytes} B`;
}
export async function runCli(argv) {
    if (argv.length === 0 || argv.includes('--help') || argv.includes('-h')) {
        return { exitCode: 0, stdout: USAGE, stderr: '' };
    }
    try {
        const asJson = argv.includes('--json');
        // Verify mode: `--verify-only <file.glb>` or `verify <file.glb>`
        const verifyOnlyIdx = argv.indexOf('--verify-only');
        const isVerifySubcommand = argv[0] === 'verify';
        if (verifyOnlyIdx >= 0 || isVerifySubcommand) {
            let targetPath;
            let verifyPreset;
            let explicitMaxSize;
            const budget = {};
            for (let i = isVerifySubcommand ? 1 : 0; i < argv.length; i++) {
                const arg = argv[i];
                if (arg === undefined)
                    continue;
                if (arg === '--verify-only') {
                    targetPath = nextValue(argv, i, arg);
                    i++;
                }
                else if (arg === '--json') {
                    // handled
                }
                else if (arg === '--require-vrm-core') {
                    budget.requireVrmCore = true;
                }
                else if (arg === '--require-khr-character') {
                    budget.requireKhrCharacter = true;
                }
                else if (arg === '--require-meshopt') {
                    budget.requireMeshopt = true;
                }
                else if (arg === '--require-rigid-socket') {
                    budget.requireRigidSocket = true;
                }
                else if (arg === '--require-hat-tuck-morph') {
                    budget.requireHatTuckMorph = true;
                }
                else if (arg === '--require-goggle-tuck-morph') {
                    budget.requireGoggleTuckMorph = true;
                }
                else if (arg === '--max-bytes') {
                    budget.maxBytes = parsePositiveInt(nextValue(argv, i, arg), arg);
                    i++;
                }
                else if (arg === '--max-vram-bytes') {
                    budget.maxRgba8VramBytes = parsePositiveInt(nextValue(argv, i, arg), arg);
                    i++;
                }
                else if (arg === '--max-triangles') {
                    budget.maxTriangles = parsePositiveInt(nextValue(argv, i, arg), arg);
                    i++;
                }
                else if (arg === '--max-split-head-verts') {
                    budget.maxSplitHeadVertices = parsePositiveInt(nextValue(argv, i, arg), arg);
                    i++;
                }
                else if (arg === '--max-split-head-morph-mib') {
                    budget.maxSplitHeadMorphVramMiB = parsePositiveNumber(nextValue(argv, i, arg), arg);
                    i++;
                }
                else if (arg === '--max-size') {
                    explicitMaxSize = parsePositiveInt(nextValue(argv, i, arg), arg);
                    i++;
                }
                else if (arg === '--preset') {
                    verifyPreset = getPreset(nextValue(argv, i, arg));
                    i++;
                }
                else if (!arg.startsWith('--') && targetPath === undefined) {
                    targetPath = arg;
                }
                else {
                    throw new Error(`Unknown verify option: ${arg}`);
                }
            }
            if (verifyPreset) {
                budget.expectedPreset = verifyPreset.name;
                budget.expectedTextureFormat = verifyPreset.textureFormat;
                budget.expectedMaxTextureSize = explicitMaxSize ?? verifyPreset.defaultMaxSize;
                if (verifyPreset.requireMeshopt) {
                    budget.requireMeshopt = true;
                }
            }
            else if (explicitMaxSize !== undefined) {
                budget.expectedMaxTextureSize = explicitMaxSize;
            }
            if (!targetPath) {
                throw new Error('Missing GLB file path for --verify-only.');
            }
            const report = await verifyGlbFile(resolve(targetPath), budget);
            const stdout = asJson
                ? JSON.stringify(report, null, 2) + '\n'
                : [
                    `VERIFY ${report.ok ? 'PASS' : 'FAIL'}: ${targetPath}`,
                    `  size: ${formatBytes(report.bytes)} | tris: ${report.geometry.triangleCount} | verts: ${report.geometry.vertexCount}`,
                    `  skins: ${report.geometry.skinCount} (maxJoints=${report.geometry.maxSkinJoints}, maxWeights=${report.geometry.maxWeightsPerVertex})`,
                    `  vrm: ${report.vrm.hasVrmCore ? `VRMC_vrm (${report.vrm.humanoidBoneCount} bones, ${report.vrm.nodeConstraintCount} constraints, ${report.vrm.springBoneChainCount} springs, ${report.vrm.springBoneLimitCount} limits)` : 'none'}${report.vrm.hasKhrCharacter ? ` | KHR_character (${report.vrm.khrCharacterBoneCount} bones)` : ''}`,
                    `  textures: ${report.textures.length} | rgba8VRAM: ${formatBytes(report.vram.rgba8VramBytes)}`,
                    `  animations: ${report.animations.count} (${report.animations.totalChannels} channels)`,
                    ...report.errors.map((e) => `  ERROR: ${e}`),
                ].join('\n') + '\n';
            return { exitCode: report.ok ? 0 : 1, stdout, stderr: '' };
        }
        // Pack mode: `pack --input <in.glb> --output <out.glb> --preset <preset> ...`
        const startIdx = argv[0] === 'pack' ? 1 : 0;
        let inputPath;
        let outputPath;
        let presetName;
        let maxSize;
        let pruneStaticAnim = false;
        let dropOrm = false;
        let splitTextures = false;
        const pinnedBoneNames = [];
        for (let i = startIdx; i < argv.length; i++) {
            const arg = argv[i];
            if (arg === undefined)
                continue;
            if (arg === '--input' || arg === '-i') {
                inputPath = nextValue(argv, i, arg);
                i++;
            }
            else if (arg === '--output' || arg === '-o') {
                outputPath = nextValue(argv, i, arg);
                i++;
            }
            else if (arg === '--preset' || arg === '-p') {
                presetName = getPreset(nextValue(argv, i, arg)).name;
                i++;
            }
            else if (arg === '--max-size') {
                maxSize = parsePositiveInt(nextValue(argv, i, arg), arg);
                i++;
            }
            else if (arg === '--prune-static-anim') {
                pruneStaticAnim = true;
            }
            else if (arg === '--pin-bone') {
                pinnedBoneNames.push(nextValue(argv, i, arg));
                i++;
            }
            else if (arg === '--drop-orm') {
                dropOrm = true;
            }
            else if (arg === '--split-textures') {
                splitTextures = true;
            }
            else if (arg === '--json') {
                // handled
            }
            else {
                throw new Error(`Unknown pack option: ${arg}`);
            }
        }
        if (!inputPath || !outputPath || !presetName) {
            throw new Error('Pack mode requires --input <in.glb>, --output <out.glb>, and --preset <preset>.');
        }
        const result = await packGlb({
            input: resolve(inputPath),
            output: resolve(outputPath),
            preset: presetName,
            maxSize,
            pruneStaticAnim,
            animPruneOptions: pinnedBoneNames.length > 0 ? { pinnedBoneNames } : undefined,
            dropOrm,
            splitTextures,
        });
        const summaryObj = {
            preset: result.preset,
            maxSize: result.maxSize,
            input: inputPath,
            output: outputPath,
            inputBytes: result.inputBytes,
            outputBytes: result.outputBytes,
            bytesSaved: result.bytesSaved,
            splitSharedTextures: result.splitSharedTextures,
            droppedOrmTextures: result.droppedOrmTextures,
            textures: result.textures,
            externalTexturePaths: result.externalTexturePaths,
            animPrune: result.animPrune,
            vrmExtensionsPreserved: result.vrmExtensionsPreserved,
            verification: result.verification,
        };
        const stdout = asJson
            ? JSON.stringify(summaryObj, null, 2) + '\n'
            : [
                `PACK OK [${result.preset}]: ${inputPath} -> ${outputPath}`,
                `  size: ${formatBytes(result.inputBytes)} -> ${formatBytes(result.outputBytes)} (saved ${formatBytes(result.bytesSaved)})`,
                `  textures: ${result.textures.length} (splitShared=${result.splitSharedTextures}, droppedOrm=${result.droppedOrmTextures})`,
                ...(result.animPrune
                    ? [
                        `  animPrune: pruned=${result.animPrune.prunedChannels}, retained=${result.animPrune.retainedChannels}, rawSaved=${formatBytes(result.animPrune.rawBytesSaved)}`,
                    ]
                    : []),
                ...(result.vrmExtensionsPreserved.length > 0
                    ? [`  vrmPreserved: ${result.vrmExtensionsPreserved.join(', ')}`]
                    : []),
            ].join('\n') + '\n';
        return { exitCode: 0, stdout, stderr: '' };
    }
    catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        return { exitCode: 1, stdout: '', stderr: `Error: ${msg}\n` };
    }
}
function isDirectExecution() {
    const entry = process.argv[1];
    if (!entry)
        return false;
    try {
        return realpathSync(entry) === realpathSync(fileURLToPath(import.meta.url));
    }
    catch {
        return false;
    }
}
if (isDirectExecution()) {
    const result = await runCli(process.argv.slice(2));
    if (result.stdout)
        process.stdout.write(result.stdout);
    if (result.stderr)
        process.stderr.write(result.stderr);
    process.exitCode = result.exitCode;
}
