#!/usr/bin/env node
// Build and tag a foundry-3d release with committed packages/<pkg>/dist artifacts on
// a detached tag-only commit, keeping `main` clean without tracked `dist/` files.
//
// Usage:
//   node scripts/release-tag.mjs v0.2.0 [--dry-run] [--run-checks]
import { execFileSync } from 'node:child_process';
import { existsSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  assertNoTrackedLocalAssetsConfig,
  validatePublicCatalogBoundary,
} from '../contracts/check-contracts.mjs';

const SCRIPT_DIR = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(SCRIPT_DIR, '..');

const SEMVER_TAG_RE = /^v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-[0-9A-Za-z.-]+)?$/;
const IMMUTABLE_TAGS = new Set(['v0.1.0', 'v0.1.1', 'v0.1.2']);
const DIST_PACKAGES = [
  'packages/webgpu-kit/dist',
  'packages/visual-qa-harness/dist',
  'packages/gltf-asset-pack/dist',
  'packages/avatar-mocap-sdk/dist',
  'packages/avatar-face-runtime/dist',
];

function git(args, { stdio = 'pipe' } = {}) {
  const out = execFileSync('git', args, {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    stdio,
  });
  return typeof out === 'string' ? out.trim() : '';
}

function runCommand(cmd, args) {
  console.log(`$ ${cmd} ${args.join(' ')}`);
  execFileSync(cmd, args, {
    cwd: REPO_ROOT,
    stdio: 'inherit',
  });
}

function parseArgs(argv) {
  let tag = '';
  let dryRun = false;
  let runChecks = false;

  for (const arg of argv) {
    if (arg === '--dry-run') {
      dryRun = true;
    } else if (arg === '--run-checks') {
      runChecks = true;
    } else if (arg === '-h' || arg === '--help') {
      console.log('Usage: node scripts/release-tag.mjs <vX.Y.Z> [--dry-run] [--run-checks]');
      process.exit(0);
    } else if (arg.startsWith('-')) {
      throw new Error(`Unknown option: ${arg}`);
    } else if (!tag) {
      tag = arg;
    } else {
      throw new Error(`Unexpected extra argument: ${arg}`);
    }
  }

  if (!tag) {
    throw new Error('Missing required semver tag argument (e.g. v0.2.0).');
  }
  if (!SEMVER_TAG_RE.test(tag)) {
    throw new Error(`Invalid semver tag "${tag}". Expected format like v0.2.0 or v0.2.0-rc.1.`);
  }
  if (IMMUTABLE_TAGS.has(tag)) {
    throw new Error(`Refusing to overwrite immutable historical tag "${tag}".`);
  }
  return { tag, dryRun, runChecks };
}

function tagExists(tag) {
  try {
    git(['rev-parse', '-q', '--verify', `refs/tags/${tag}`]);
    return true;
  } catch {
    return false;
  }
}

function verifyBuiltDistDirs() {
  for (const relDir of DIST_PACKAGES) {
    const absDir = resolve(REPO_ROOT, relDir);
    if (!existsSync(absDir)) {
      throw new Error(`Expected built dist directory missing: ${relDir}`);
    }
    const entries = readdirSync(absDir);
    if (entries.length === 0) {
      throw new Error(`Built dist directory is empty: ${relDir}`);
    }
  }
}

function verifyPublicPrivacyBoundary() {
  assertNoTrackedLocalAssetsConfig(REPO_ROOT);
  const catalogPath = resolve(REPO_ROOT, 'assets-library/catalog.json');
  if (!existsSync(catalogPath)) {
    throw new Error('Missing required public catalog: assets-library/catalog.json');
  }
  const catalog = JSON.parse(readFileSync(catalogPath, 'utf8'));
  validatePublicCatalogBoundary(catalog, 'assets-library/catalog.json');
}

function main() {
  const { tag, dryRun, runChecks } = parseArgs(process.argv.slice(2));

  verifyPublicPrivacyBoundary();

  if (tagExists(tag)) {
    throw new Error(`Refusing to move or overwrite existing git tag "${tag}".`);
  }

  const branch = git(['symbolic-ref', '--short', 'HEAD']);
  const status = git(['status', '--porcelain']);
  const mainSha = git(['rev-parse', 'HEAD']);

  if (dryRun) {
    console.log(`[dry-run] Release tag: ${tag}`);
    console.log(`[dry-run] Current branch: ${branch} (${mainSha.slice(0, 12)})`);
    if (branch !== 'main') {
      console.log('[dry-run] NOTE: Current branch is not "main" (real run requires "main").');
    }
    if (status.length > 0) {
      console.log('[dry-run] NOTE: Working tree has uncommitted changes (real run requires a clean tree).');
    } else {
      console.log('[dry-run] Working tree is clean.');
    }
    if (runChecks) {
      runCommand('pnpm', ['contracts:check']);
      runCommand('pnpm', ['-r', 'run', 'typecheck']);
      runCommand('pnpm', ['-r', 'run', 'test']);
      runCommand('pnpm', ['-r', 'run', 'build']);
      verifyBuiltDistDirs();
    } else {
      console.log('[dry-run] Planned verification & build steps:');
      console.log('  1. pnpm contracts:check');
      console.log('  2. pnpm -r run typecheck');
      console.log('  3. pnpm -r run test');
      console.log('  4. pnpm -r run build');
    }
    console.log('[dry-run] Planned detached tag-only release commit steps:');
    console.log(`  5. git checkout --detach ${mainSha}`);
    console.log(`  6. git add -f ${DIST_PACKAGES.join(' ')}`);
    console.log(`  7. git commit -m "chore(release): build dist artifacts for ${tag}"`);
    console.log(`  8. git tag -a ${tag} -m "Release ${tag}"`);
    console.log('  9. git checkout main');
    console.log('[dry-run] No git refs or commits were mutated.');
    return;
  }

  if (branch !== 'main') {
    throw new Error(`Releases must be cut from branch "main"; currently on "${branch}".`);
  }
  if (status.length > 0) {
    throw new Error('Git working tree must be clean before creating a release tag.');
  }

  runCommand('pnpm', ['contracts:check']);
  runCommand('pnpm', ['-r', 'run', 'typecheck']);
  runCommand('pnpm', ['-r', 'run', 'test']);
  for (const relDir of DIST_PACKAGES) {
    rmSync(resolve(REPO_ROOT, relDir), { recursive: true, force: true });
  }
  runCommand('pnpm', ['-r', 'run', 'build']);
  verifyBuiltDistDirs();

  let detached = false;
  try {
    git(['checkout', '--detach', mainSha], { stdio: 'inherit' });
    detached = true;

    git(['add', '-f', ...DIST_PACKAGES], { stdio: 'inherit' });
    const staged = git(['diff', '--cached', '--name-only']);
    if (!staged) {
      throw new Error('No packages/*/dist artifacts were staged for the release commit.');
    }

    git(['commit', '-m', `chore(release): build dist artifacts for ${tag}`], { stdio: 'inherit' });
    const releaseSha = git(['rev-parse', 'HEAD']);
    git(['tag', '-a', tag, '-m', `Release ${tag}`], { stdio: 'inherit' });

    console.log(`Created release tag ${tag} at detached commit ${releaseSha.slice(0, 12)} (parent main ${mainSha.slice(0, 12)}).`);
    console.log(`Next step: git push origin ${tag}`);
  } finally {
    if (detached) {
      try {
        git(['reset', '--hard', 'HEAD'], { stdio: 'ignore' });
      } catch {
        // Ignore cleanup errors and ensure we return to main.
      }
      git(['checkout', 'main'], { stdio: 'inherit' });
    }
  }
}

try {
  main();
} catch (err) {
  console.error(err instanceof Error ? err.message : String(err));
  process.exit(1);
}
