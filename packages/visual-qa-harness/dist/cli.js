#!/usr/bin/env node
import { realpathSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { composeComparisonPlate, composeContactSheet, composeRowContactSheet, } from './contactSheet.js';
import { assertNotSandboxedForBrowser, findCachedChromiumExecutable, } from './environment.js';
import { allocateWorktreePort, DEFAULT_WORKTREE_PORT_MAX, DEFAULT_WORKTREE_PORT_MIN, hashWorktreePort, } from './ports.js';
const USAGE = `Usage:
  visual-qa-harness contact-sheet <layout.json> <out.png> [options]
  visual-qa-harness contact-sheet --output <out.png> --tile <img.png>[:label] [--tile ...] [options]
  visual-qa-harness contact-sheet --spec <spec.json> --output <out.png> [options]
  visual-qa-harness port [worktreePath] [--min ${DEFAULT_WORKTREE_PORT_MIN}] [--max ${DEFAULT_WORKTREE_PORT_MAX}] [--allocate] [--json]
  visual-qa-harness check-env [--cache-dir <dir>] [--json]

Contact-sheet options:
  --layout <path>            Row layout JSON file
  --spec <path>              JSON spec containing rows, pairs (before/after), or tiles
  --output <path>            Output PNG path
  --tile <path[:label]>      Add a tile image (repeatable; optional ":label" suffix)
  --columns <n>              Grid columns for tile mode
  --tile-width <px>          Target tile width in px
  --tile-height <px>         Target tile height in px
  --title <text>             Sheet title
  --subtitle <text>          Sheet subtitle
  --bg <color>               Canvas background CSS color (default: #0d1015)
  --blind                    Enable blind-label mode (Candidate 1..N)
  --seed <text>              Deterministic blind shuffle seed
  --prefix <text>            Blind label prefix (default: Candidate)
  --mapping-out <path>       Write deterministic blind mapping JSON to path
  --json                     Print full JSON result
`;
function nextValue(argv, index, flag) {
    const value = argv[index + 1];
    if (value === undefined || value.startsWith('--')) {
        throw new Error(`Missing value for ${flag}.`);
    }
    return value;
}
function parsePositiveInt(raw, flag) {
    const n = Number(raw);
    if (!Number.isInteger(n) || n <= 0) {
        throw new Error(`Expected positive integer for ${flag}; received "${raw}".`);
    }
    return n;
}
function parseTileArg(raw) {
    const colonIdx = raw.lastIndexOf(':');
    if (colonIdx > 1) {
        const suffix = raw.slice(colonIdx + 1);
        if (!suffix.includes('/') && !suffix.includes('\\')) {
            return {
                src: raw.slice(0, colonIdx),
                label: suffix,
            };
        }
    }
    return { src: raw };
}
async function handleContactSheet(argv) {
    let layoutPath;
    let specPath;
    let outputPath;
    let title;
    let subtitle;
    let bg;
    let columns;
    let tileWidth;
    let tileHeight;
    let blindEnabled = false;
    let blindSeed;
    let blindPrefix;
    let mappingOutputPath;
    const cliTiles = [];
    const positionals = [];
    for (let i = 0; i < argv.length; i++) {
        const arg = argv[i];
        if (arg === undefined)
            continue;
        if (arg === '--layout') {
            layoutPath = nextValue(argv, i, arg);
            i++;
        }
        else if (arg === '--spec') {
            specPath = nextValue(argv, i, arg);
            i++;
        }
        else if (arg === '--output' || arg === '-o') {
            outputPath = nextValue(argv, i, arg);
            i++;
        }
        else if (arg === '--tile') {
            cliTiles.push(parseTileArg(nextValue(argv, i, arg)));
            i++;
        }
        else if (arg === '--columns') {
            columns = parsePositiveInt(nextValue(argv, i, arg), arg);
            i++;
        }
        else if (arg === '--tile-width') {
            tileWidth = parsePositiveInt(nextValue(argv, i, arg), arg);
            i++;
        }
        else if (arg === '--tile-height') {
            tileHeight = parsePositiveInt(nextValue(argv, i, arg), arg);
            i++;
        }
        else if (arg === '--title') {
            title = nextValue(argv, i, arg);
            i++;
        }
        else if (arg === '--subtitle') {
            subtitle = nextValue(argv, i, arg);
            i++;
        }
        else if (arg === '--bg') {
            bg = nextValue(argv, i, arg);
            i++;
        }
        else if (arg === '--blind') {
            blindEnabled = true;
        }
        else if (arg === '--seed') {
            blindSeed = nextValue(argv, i, arg);
            i++;
        }
        else if (arg === '--prefix') {
            blindPrefix = nextValue(argv, i, arg);
            i++;
        }
        else if (arg === '--mapping-out') {
            mappingOutputPath = nextValue(argv, i, arg);
            i++;
        }
        else if (arg === '--json') {
            // JSON is emitted by default for contact-sheet output.
        }
        else if (arg.startsWith('-')) {
            throw new Error(`Unknown contact-sheet flag: ${arg}`);
        }
        else {
            positionals.push(arg);
        }
    }
    // Direct row-layout invocation: `contact-sheet <layout.json> <out.png>`
    if (!layoutPath && !specPath && cliTiles.length === 0 && positionals.length >= 2) {
        specPath = positionals[0];
        outputPath = outputPath ?? positionals[1];
    }
    else if ((layoutPath || specPath) && !outputPath && positionals.length >= 1) {
        outputPath = positionals[0];
    }
    if (!outputPath) {
        throw new Error('Missing output PNG path. Pass <layout.json> <out.png> or --output <out.png>.');
    }
    const blind = blindEnabled
        ? {
            enabled: true,
            seed: blindSeed,
            prefix: blindPrefix,
            mappingOutputPath,
        }
        : undefined;
    const jsonPath = layoutPath ?? specPath;
    if (jsonPath) {
        const resolvedSpecPath = resolve(jsonPath);
        const specDir = dirname(resolvedSpecPath);
        const parsed = JSON.parse(await readFile(resolvedSpecPath, 'utf8'));
        let result;
        if (parsed.rows && Array.isArray(parsed.rows)) {
            result = await composeRowContactSheet({
                title: title ?? parsed.title,
                bg: bg ?? parsed.bg,
                rows: parsed.rows,
            }, outputPath, {
                baseDir: specDir,
                bg: bg ?? parsed.bg,
                blind: blind ?? parsed.options?.blind,
            });
        }
        else if (parsed.pairs && Array.isArray(parsed.pairs)) {
            result = await composeComparisonPlate(parsed.pairs, outputPath, {
                ...parsed.options,
                baseDir: specDir,
                title: title ?? parsed.title ?? parsed.options?.title,
                subtitle: subtitle ?? parsed.subtitle ?? parsed.options?.subtitle,
                bg: bg ?? parsed.bg ?? parsed.options?.bg,
                columns: columns ?? parsed.columns ?? parsed.options?.columns,
                tileWidth: tileWidth ?? parsed.tileWidth ?? parsed.options?.tileWidth,
                tileHeight: tileHeight ?? parsed.tileHeight ?? parsed.options?.tileHeight,
                blind: blind ?? parsed.options?.blind,
            });
        }
        else if (parsed.tiles && Array.isArray(parsed.tiles)) {
            result = await composeContactSheet(parsed.tiles, outputPath, {
                ...parsed.options,
                baseDir: specDir,
                title: title ?? parsed.title ?? parsed.options?.title,
                subtitle: subtitle ?? parsed.subtitle ?? parsed.options?.subtitle,
                bg: bg ?? parsed.bg ?? parsed.options?.bg,
                columns: columns ?? parsed.columns ?? parsed.options?.columns,
                tileWidth: tileWidth ?? parsed.tileWidth ?? parsed.options?.tileWidth,
                tileHeight: tileHeight ?? parsed.tileHeight ?? parsed.options?.tileHeight,
                blind: blind ?? parsed.options?.blind,
            });
        }
        else {
            throw new Error(`Contact-sheet JSON "${jsonPath}" must contain "rows", "pairs", or "tiles".`);
        }
        const payload = {
            wrote: result.outputPath,
            width: result.width,
            height: result.height,
            tileCount: result.tileCount,
            ...(result.blindMapping ? { blindMapping: result.blindMapping } : {}),
        };
        return { exitCode: 0, stdout: `${JSON.stringify(payload)}\n`, stderr: '' };
    }
    if (cliTiles.length === 0) {
        throw new Error('Provide either <layout.json> <out.png>, --spec <spec.json>, or --tile <img.png>.');
    }
    const result = await composeContactSheet(cliTiles, outputPath, {
        title,
        subtitle,
        bg,
        columns,
        tileWidth,
        tileHeight,
        blind,
    });
    const payload = {
        wrote: result.outputPath,
        width: result.width,
        height: result.height,
        tileCount: result.tileCount,
        ...(result.blindMapping ? { blindMapping: result.blindMapping } : {}),
    };
    return { exitCode: 0, stdout: `${JSON.stringify(payload)}\n`, stderr: '' };
}
async function handlePort(argv) {
    let worktreePath = process.cwd();
    let min = DEFAULT_WORKTREE_PORT_MIN;
    let max = DEFAULT_WORKTREE_PORT_MAX;
    let allocate = false;
    let asJson = false;
    let sawPath = false;
    for (let i = 0; i < argv.length; i++) {
        const arg = argv[i];
        if (arg === undefined)
            continue;
        if (arg === '--min') {
            min = parsePositiveInt(nextValue(argv, i, arg), arg);
            i++;
        }
        else if (arg === '--max') {
            max = parsePositiveInt(nextValue(argv, i, arg), arg);
            i++;
        }
        else if (arg === '--allocate') {
            allocate = true;
        }
        else if (arg === '--json') {
            asJson = true;
        }
        else if (arg.startsWith('-')) {
            throw new Error(`Unknown port flag: ${arg}`);
        }
        else if (!sawPath) {
            worktreePath = arg;
            sawPath = true;
        }
        else {
            throw new Error(`Unexpected argument: ${arg}`);
        }
    }
    const port = allocate
        ? await allocateWorktreePort(worktreePath, { min, max })
        : hashWorktreePort(worktreePath, { min, max });
    const stdout = asJson
        ? `${JSON.stringify({ worktreePath: resolve(worktreePath), port, min, max, allocated: allocate })}\n`
        : `${port}\n`;
    return { exitCode: 0, stdout, stderr: '' };
}
async function handleCheckEnv(argv) {
    let cacheDir;
    let asJson = false;
    for (let i = 0; i < argv.length; i++) {
        const arg = argv[i];
        if (arg === undefined)
            continue;
        if (arg === '--cache-dir') {
            cacheDir = nextValue(argv, i, arg);
            i++;
        }
        else if (arg === '--json') {
            asJson = true;
        }
        else {
            throw new Error(`Unknown check-env flag: ${arg}`);
        }
    }
    assertNotSandboxedForBrowser();
    const chromiumExecutable = await findCachedChromiumExecutable(cacheDir);
    const stdout = asJson
        ? `${JSON.stringify({ ok: true, sandboxed: false, chromiumExecutable })}\n`
        : `OK chromium=${chromiumExecutable}\n`;
    return { exitCode: 0, stdout, stderr: '' };
}
export async function runCli(argv) {
    if (argv.length === 0 || argv[0] === '--help' || argv[0] === '-h' || argv[0] === 'help') {
        return { exitCode: 0, stdout: USAGE, stderr: '' };
    }
    const [command, ...rest] = argv;
    try {
        if (command === 'contact-sheet') {
            return await handleContactSheet(rest);
        }
        if (command === 'port') {
            return await handlePort(rest);
        }
        if (command === 'check-env') {
            return await handleCheckEnv(rest);
        }
        return {
            exitCode: 1,
            stdout: '',
            stderr: `Unknown command "${command ?? ''}".\n\n${USAGE}`,
        };
    }
    catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        return {
            exitCode: 1,
            stdout: '',
            stderr: `Error: ${message}\n`,
        };
    }
}
function isDirectEntry() {
    const argv1 = process.argv[1];
    if (!argv1)
        return false;
    try {
        return realpathSync(argv1) === realpathSync(fileURLToPath(import.meta.url));
    }
    catch {
        return resolve(argv1) === resolve(fileURLToPath(import.meta.url));
    }
}
if (isDirectEntry()) {
    const result = await runCli(process.argv.slice(2));
    if (result.stdout)
        process.stdout.write(result.stdout);
    if (result.stderr)
        process.stderr.write(result.stderr);
    process.exitCode = result.exitCode;
}
