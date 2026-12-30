import { readdirSync, readFileSync } from 'node:fs';
import { dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import * as avatarRuntime from '../index.ts';

const THIS_DIR = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(THIS_DIR, '../../../..');
const PACKAGES_DIR = join(REPO_ROOT, 'packages');

function collectNonTestTsFiles(rootDir: string): string[] {
  const results: string[] = [];
  for (const pkg of readdirSync(rootDir, { withFileTypes: true })) {
    if (!pkg.isDirectory()) continue;
    const srcDir = join(rootDir, pkg.name, 'src');
    const walk = (dir: string) => {
      let entries;
      try {
        entries = readdirSync(dir, { withFileTypes: true });
      } catch {
        return;
      }
      for (const entry of entries) {
        const full = join(dir, entry.name);
        if (entry.isDirectory()) {
          if (entry.name === '__tests__') continue;
          walk(full);
        } else if (entry.name.endsWith('.ts') && !entry.name.endsWith('.test.ts') && !entry.name.endsWith('.d.ts')) {
          results.push(full);
        }
      }
    };
    walk(srcDir);
  }
  return results.sort();
}

/** Strip line and block comments while preserving string literals and line numbers. */
function stripComments(source: string): string {
  let out = '';
  let i = 0;
  let inSingle = false;
  let inDouble = false;
  let inTemplate = false;

  while (i < source.length) {
    const ch = source[i]!;
    const next = source[i + 1];

    if (inSingle) {
      out += ch;
      if (ch === '\\' && next !== undefined) {
        out += next;
        i += 2;
        continue;
      }
      if (ch === "'") inSingle = false;
      i++;
      continue;
    }
    if (inDouble) {
      out += ch;
      if (ch === '\\' && next !== undefined) {
        out += next;
        i += 2;
        continue;
      }
      if (ch === '"') inDouble = false;
      i++;
      continue;
    }
    if (inTemplate) {
      out += ch;
      if (ch === '\\' && next !== undefined) {
        out += next;
        i += 2;
        continue;
      }
      if (ch === '`') inTemplate = false;
      i++;
      continue;
    }

    if (ch === '/' && next === '/') {
      while (i < source.length && source[i] !== '\n') i++;
      continue;
    }
    if (ch === '/' && next === '*') {
      i += 2;
      while (i < source.length && !(source[i] === '*' && source[i + 1] === '/')) {
        if (source[i] === '\n') out += '\n';
        i++;
      }
      i += 2;
      continue;
    }

    if (ch === "'") inSingle = true;
    else if (ch === '"') inDouble = true;
    else if (ch === '`') inTemplate = true;
    out += ch;
    i++;
  }
  return out;
}

/** Find any TSL `storage(a, b, c)` call with 3 or more top-level arguments (deprecated in r188 PR #35310). */
function findThreeArgStorageCalls(code: string): string[] {
  const hits: string[] = [];
  const re = /\bstorage\s*\(/g;
  let match: RegExpExecArray | null;
  while ((match = re.exec(code)) !== null) {
    const start = match.index;
    // Ignore property accesses like `obj.storage(...)`.
    const prev = code.slice(0, start).trimEnd().at(-1);
    if (prev === '.') continue;

    let depth = 0;
    let argCount = 0;
    let hasContent = false;
    let pos = match.index + match[0].length;
    while (pos < code.length) {
      const ch = code[pos]!;
      if (ch === '(' || ch === '[' || ch === '{') {
        depth++;
        hasContent = true;
      } else if (ch === ')' || ch === ']' || ch === '}') {
        if (depth === 0) {
          if (hasContent) argCount++;
          break;
        }
        depth--;
      } else if (ch === ',' && depth === 0) {
        argCount++;
        hasContent = false;
      } else if (!/\s/.test(ch)) {
        hasContent = true;
      }
      pos++;
    }
    if (argCount >= 3) {
      const line = code.slice(0, start).split('\n').length;
      hits.push(`line ${line}: ${code.slice(start, Math.min(pos + 1, start + 120))}`);
    }
  }
  return hits;
}

const SOURCE_FILES = collectNonTestTsFiles(PACKAGES_DIR).map((absPath) => {
  const raw = readFileSync(absPath, 'utf8');
  return {
    relPath: relative(REPO_ROOT, absPath),
    raw,
    code: stripComments(raw),
    usesThree: /from\s+['"]three(?:\/[^'"]*)?['"]/.test(raw),
  };
});

describe('Three.js r188 & single-version hygiene static source guards', () => {
  it('scans non-test TypeScript source files across all workspace packages', () => {
    expect(SOURCE_FILES.length).toBeGreaterThan(20);
  });

  it('forbids Three.js texture.clone() calls (Issue #36127 GPU VRAM duplication)', () => {
    const violations: string[] = [];
    const textureCloneRe = /\b(?:\w*(?:Texture|Tex|Map)|texture|tex|map)\.clone\s*\(/g;
    for (const file of SOURCE_FILES) {
      if (!file.usesThree) continue;
      for (const m of file.code.matchAll(textureCloneRe)) {
        const line = file.code.slice(0, m.index ?? 0).split('\n').length;
        violations.push(`${file.relPath}:${line}: ${m[0]}`);
      }
    }
    expect(violations).toEqual([]);
  });

  it('forbids deprecated 3-argument TSL storage(attr, type, count) calls (PR #35310)', () => {
    const violations: string[] = [];
    for (const file of SOURCE_FILES) {
      for (const hit of findThreeArgStorageCalls(file.code)) {
        violations.push(`${file.relPath}: ${hit}`);
      }
    }
    expect(violations).toEqual([]);
  });

  it('forbids removed iblIrradiance references (PR #35570)', () => {
    const violations: string[] = [];
    for (const file of SOURCE_FILES) {
      if (/\biblIrradiance\b/.test(file.code)) {
        violations.push(file.relPath);
      }
    }
    expect(violations).toEqual([]);
  });

  it('forbids private WebGPU timestampQueryPool and trackTimestamp accesses (PR #35412)', () => {
    const violations: string[] = [];
    for (const file of SOURCE_FILES) {
      if (/\b(?:timestampQueryPool|trackTimestamp)\b/.test(file.code)) {
        violations.push(file.relPath);
      }
    }
    expect(violations).toEqual([]);
  });

  it('forbids deleted legacy migration, alias, and Mixamo symbols (MIXAMO_TO_VRM_CORE, migrateAvatarRecipe, mpfb2_anny_hm08, bakeAvatarToTwoDrawCalls)', () => {
    const violations: string[] = [];
    for (const file of SOURCE_FILES) {
      const match = file.code.match(/\b(?:MIXAMO_TO_VRM_CORE|migrateAvatarRecipe|mpfb2_anny_hm08|bakeAvatarToTwoDrawCalls)\b/);
      if (match) {
        violations.push(`${file.relPath}: ${match[0]}`);
      }
    }
    expect(violations).toEqual([]);
    expect('bakeAvatarToTwoDrawCalls' in avatarRuntime).toBe(false);
    expect(typeof avatarRuntime.bakeAvatar).toBe('function');
  });
});
