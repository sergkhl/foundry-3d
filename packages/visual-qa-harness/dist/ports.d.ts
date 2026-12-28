export declare const DEFAULT_WORKTREE_PORT_MIN = 5300;
export declare const DEFAULT_WORKTREE_PORT_MAX = 5899;
export declare const DEFAULT_PRIMARY_CHECKOUT_PORT = 5273;
export interface WorktreePortRangeOptions {
    /** Inclusive lower bound of the port range (default: 5300). */
    min?: number;
    /** Inclusive upper bound of the port range (default: 5899). */
    max?: number;
}
export interface ResolvePlaywrightPortOptions extends WorktreePortRangeOptions {
    /** Port used for a primary git checkout where .git is a directory (default: 5273). */
    primaryPort?: number;
    /** Optional explicit port override (for example from process.env.PORT). */
    overridePort?: number | string;
}
export interface AllocateWorktreePortOptions extends WorktreePortRangeOptions {
    /** Loopback/bind host to probe when checking port availability (default: '127.0.0.1'). */
    host?: string;
    /** Ports already reserved in-process that must be skipped during probing. */
    reservedPorts?: Iterable<number>;
}
/**
 * Deterministically hashes a worktree path into an inclusive port range
 * (default 5300..5899, span 600) using a deterministic SHA-1 worktree formula.
 */
export declare function hashWorktreePort(worktreePath: string, options?: WorktreePortRangeOptions): number;
/**
 * Returns true when `cwd` is a git worktree (its `.git` entry is a file rather than a directory).
 */
export declare function isGitWorktree(cwd?: string): boolean;
/**
 * Resolves the Playwright dev-server port for a checkout:
 * - uses `overridePort` when supplied
 * - uses `hashWorktreePort(cwd, options)` when `cwd` is a git worktree
 * - otherwise falls back to `primaryPort` (default 5273)
 */
export declare function resolvePlaywrightPort(cwd?: string, options?: ResolvePlaywrightPortOptions): number;
/**
 * Deterministically assigns collision-free ports for a list of worktree paths
 * within `[min..max]` using linear probing from each path's SHA-1 hash port.
 */
export declare function resolveUniqueWorktreePorts(worktreePaths: readonly string[], options?: WorktreePortRangeOptions & {
    reservedPorts?: Iterable<number>;
}): Map<string, number>;
/**
 * Probes whether a TCP port can currently be bound exclusively on `host`.
 */
export declare function isPortAvailable(port: number, host?: string): Promise<boolean>;
/**
 * Allocates a collision-free available TCP port for `worktreePath`, starting at
 * `hashWorktreePort(worktreePath, options)` and linearly probing `[min..max]`
 * while skipping reserved or currently occupied ports.
 */
export declare function allocateWorktreePort(worktreePath: string, options?: AllocateWorktreePortOptions): Promise<number>;
