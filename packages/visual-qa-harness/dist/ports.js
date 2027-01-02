import { createHash } from 'node:crypto';
import { statSync } from 'node:fs';
import { createServer } from 'node:net';
import { join, resolve } from 'node:path';
export const DEFAULT_WORKTREE_PORT_MIN = 5300;
export const DEFAULT_WORKTREE_PORT_MAX = 5899;
export const DEFAULT_PRIMARY_CHECKOUT_PORT = 5273;
function assertValidPortNumber(port, name) {
    if (!Number.isInteger(port) || port < 1 || port > 65535) {
        throw new RangeError(`${name} must be an integer between 1 and 65535; received ${String(port)}.`);
    }
}
function validatePortRange(options) {
    const min = options?.min ?? DEFAULT_WORKTREE_PORT_MIN;
    const max = options?.max ?? DEFAULT_WORKTREE_PORT_MAX;
    assertValidPortNumber(min, 'min');
    assertValidPortNumber(max, 'max');
    if (min > max) {
        throw new RangeError(`Port range min (${min}) must be <= max (${max}).`);
    }
    return { min, max, span: max - min + 1 };
}
/**
 * Deterministically hashes a worktree path into an inclusive port range
 * (default 5300..5899, span 600) using a deterministic SHA-1 worktree formula.
 */
export function hashWorktreePort(worktreePath, options) {
    if (typeof worktreePath !== 'string' || worktreePath.trim().length === 0) {
        throw new Error('worktreePath must be a non-empty path string.');
    }
    const { min, span } = validatePortRange(options);
    const normalized = resolve(worktreePath);
    const digestHex = createHash('sha1').update(normalized).digest('hex').slice(0, 8);
    const offset = parseInt(digestHex, 16) % span;
    return min + offset;
}
/**
 * Returns true when `cwd` is a git worktree (its `.git` entry is a file rather than a directory).
 */
export function isGitWorktree(cwd = process.cwd()) {
    const gitPath = join(resolve(cwd), '.git');
    return statSync(gitPath, { throwIfNoEntry: false })?.isFile() === true;
}
/**
 * Resolves the Playwright dev-server port for a checkout:
 * - uses `overridePort` when supplied
 * - uses `hashWorktreePort(cwd, options)` when `cwd` is a git worktree
 * - otherwise falls back to `primaryPort` (default 5273)
 */
export function resolvePlaywrightPort(cwd = process.cwd(), options) {
    if (options?.overridePort !== undefined && String(options.overridePort).trim() !== '') {
        const parsed = typeof options.overridePort === 'number'
            ? options.overridePort
            : Number(options.overridePort);
        assertValidPortNumber(parsed, 'overridePort');
        return parsed;
    }
    if (isGitWorktree(cwd)) {
        return hashWorktreePort(cwd, options);
    }
    const primaryPort = options?.primaryPort ?? DEFAULT_PRIMARY_CHECKOUT_PORT;
    assertValidPortNumber(primaryPort, 'primaryPort');
    return primaryPort;
}
/**
 * Deterministically assigns collision-free ports for a list of worktree paths
 * within `[min..max]` using linear probing from each path's SHA-1 hash port.
 */
export function resolveUniqueWorktreePorts(worktreePaths, options) {
    const { min, max, span } = validatePortRange(options);
    const used = new Set(options?.reservedPorts ?? []);
    const assigned = new Map();
    for (const worktreePath of worktreePaths) {
        const startPort = hashWorktreePort(worktreePath, { min, max });
        let picked;
        for (let step = 0; step < span; step++) {
            const candidate = min + ((startPort - min + step) % span);
            if (!used.has(candidate)) {
                picked = candidate;
                break;
            }
        }
        if (picked === undefined) {
            throw new Error(`No unreserved port left in range ${min}..${max} for worktree "${worktreePath}".`);
        }
        used.add(picked);
        assigned.set(worktreePath, picked);
    }
    return assigned;
}
/**
 * Probes whether a TCP port can currently be bound exclusively on `host`.
 */
export function isPortAvailable(port, host = '127.0.0.1') {
    assertValidPortNumber(port, 'port');
    return new Promise((resolvePromise) => {
        const server = createServer();
        server.once('error', () => {
            resolvePromise(false);
        });
        server.listen({ port, host, exclusive: true }, () => {
            server.close(() => {
                resolvePromise(true);
            });
        });
    });
}
/**
 * Allocates a collision-free available TCP port for `worktreePath`, starting at
 * `hashWorktreePort(worktreePath, options)` and linearly probing `[min..max]`
 * while skipping reserved or currently occupied ports.
 */
export async function allocateWorktreePort(worktreePath, options) {
    const { min, max, span } = validatePortRange(options);
    const host = options?.host ?? '127.0.0.1';
    const reserved = new Set(options?.reservedPorts ?? []);
    const startPort = hashWorktreePort(worktreePath, { min, max });
    for (let step = 0; step < span; step++) {
        const candidate = min + ((startPort - min + step) % span);
        if (reserved.has(candidate))
            continue;
        if (await isPortAvailable(candidate, host)) {
            return candidate;
        }
    }
    throw new Error(`No available TCP port found in range ${min}..${max} on ${host} for worktree "${worktreePath}".`);
}
