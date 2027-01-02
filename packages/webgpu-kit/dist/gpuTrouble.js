/**
 * Canonical pattern matching WebGPU, Dawn, WGSL, THREE.TSL, NodeMaterial, validation,
 * pipeline, depth-stencil, and device-lost console errors and warnings.
 */
export const GPU_TROUBLE_PATTERN = /WebGPU|\bDawn\b|\bWGSL\b|THREE\.TSL|\bTSL\b|NodeMaterial|NodeBuilder|GPU(?:ValidationError|OutOfMemoryError|InternalError|PipelineError|UncapturedError|DeviceLost\w*|Device|Adapter|Queue|Buffer|Texture|ShaderModule|BindGroup\w*|CommandEncoder|CommandBuffer|RenderPass\w*|ComputePass\w*|RenderPipeline|ComputePipeline)|\b(?:render|compute)\s?pipeline\b|depth-?stencil|\[Invalid\s|validation\s+error|uncaptured\s+(?:gpu\s+)?error|device\s*(?:was\s*)?lost|device-lost|shader\s+module/i;
export class GpuTroubleAssertionError extends Error {
    entries;
    constructor(message, entries) {
        super(message);
        this.name = 'GpuTroubleAssertionError';
        this.entries = entries;
    }
}
function testRegexSafe(regex, text) {
    if (regex.global || regex.sticky) {
        regex.lastIndex = 0;
    }
    return regex.test(text);
}
/**
 * Tests whether a console or error string matches the canonical GPU trouble pattern.
 */
export function isGpuTroubleText(text, pattern = GPU_TROUBLE_PATTERN) {
    return testRegexSafe(pattern, text);
}
function extractMessage(value) {
    if (typeof value === 'string')
        return value;
    if (value instanceof Error)
        return value.message || value.name;
    if (typeof value === 'object' && value !== null) {
        const obj = value;
        if (obj.error !== undefined && obj.error !== value) {
            return extractMessage(obj.error);
        }
        const reason = typeof obj.reason === 'string' && obj.reason.trim() ? obj.reason.trim() : '';
        const message = typeof obj.message === 'string' && obj.message.trim() ? obj.message.trim() : '';
        if (reason && message && !message.includes(reason)) {
            return `${reason}: ${message}`;
        }
        if (message)
            return message;
        if (reason)
            return reason;
    }
    return String(value);
}
function normalizeConsoleLevel(level) {
    const lower = level.toLowerCase();
    if (lower === 'error')
        return 'error';
    if (lower === 'warning' || lower === 'warn')
        return 'warning';
    return null;
}
/**
 * Creates a structured tracker for WebGPU / Dawn / WGSL / TSL / NodeMaterial console errors,
 * page errors, renderer errors, and device-lost events, with `assertNoGpuTrouble()` verification.
 */
export function createGpuTroubleTracker(options = {}) {
    const pattern = options.pattern ?? GPU_TROUBLE_PATTERN;
    const ignorePatterns = options.ignorePatterns ?? [];
    const captureAllConsoleErrors = options.captureAllConsoleErrors ?? false;
    const now = options.now ?? (() => Date.now());
    const collected = [];
    const isIgnored = (message) => ignorePatterns.some((re) => testRegexSafe(re, message));
    const pushEntry = (kind, level, message, matchedPattern, label) => {
        if (isIgnored(message)) {
            return false;
        }
        collected.push({
            kind,
            level,
            message,
            ...(label !== undefined ? { label } : {}),
            timestampMs: now(),
            matchedPattern,
        });
        return true;
    };
    const recordConsole = (level, message, label) => {
        const normalized = normalizeConsoleLevel(level);
        if (!normalized)
            return false;
        const matched = testRegexSafe(pattern, message);
        if (!matched && !(captureAllConsoleErrors && normalized === 'error')) {
            return false;
        }
        return pushEntry('console', normalized, message, matched, label);
    };
    const recordPageError = (error, label) => {
        const message = extractMessage(error);
        return pushEntry('pageerror', 'error', message, testRegexSafe(pattern, message), label);
    };
    const recordGpuError = (error, label) => {
        const message = extractMessage(error);
        return pushEntry('gpu-error', 'error', message, testRegexSafe(pattern, message), label);
    };
    const recordDeviceLost = (info, label) => {
        const raw = extractMessage(info);
        const message = /device/i.test(raw) ? raw : `WebGPU device lost: ${raw}`;
        return pushEntry('device-lost', 'error', message, testRegexSafe(pattern, message), label);
    };
    const attachPage = (page, label) => {
        const onConsole = (msg) => {
            recordConsole(msg.type(), msg.text(), label);
        };
        const onPageError = (err) => {
            recordPageError(err, label);
        };
        page.on('console', onConsole);
        page.on('pageerror', onPageError);
        return () => {
            page.off?.('console', onConsole);
            page.off?.('pageerror', onPageError);
        };
    };
    const attachRenderer = (renderer, label) => {
        const prevOnDeviceLost = renderer.onDeviceLost;
        const prevOnError = renderer.onError;
        const wrappedOnDeviceLost = (info) => {
            recordDeviceLost(info, label);
            prevOnDeviceLost?.(info);
        };
        const wrappedOnError = (err) => {
            recordGpuError(err, label);
            prevOnError?.(err);
        };
        renderer.onDeviceLost = wrappedOnDeviceLost;
        renderer.onError = wrappedOnError;
        const backend = renderer.backend;
        const device = backend?.device;
        const onUncapturedError = (event) => {
            recordGpuError(event, label);
        };
        device?.addEventListener?.('uncapturederror', onUncapturedError);
        return () => {
            if (renderer.onDeviceLost === wrappedOnDeviceLost) {
                renderer.onDeviceLost = prevOnDeviceLost;
            }
            if (renderer.onError === wrappedOnError) {
                renderer.onError = prevOnError;
            }
            device?.removeEventListener?.('uncapturederror', onUncapturedError);
        };
    };
    const formatReport = (context) => {
        const header = context
            ? `GPU trouble detected in ${context} (${collected.length} issue${collected.length === 1 ? '' : 's'}):`
            : `GPU trouble detected (${collected.length} issue${collected.length === 1 ? '' : 's'}):`;
        if (collected.length === 0) {
            return context ? `No GPU trouble detected in ${context}.` : 'No GPU trouble detected.';
        }
        const lines = collected.map((entry, idx) => {
            const tag = entry.label ? `[${entry.kind}/${entry.level} @ ${entry.label}]` : `[${entry.kind}/${entry.level}]`;
            return `  ${idx + 1}. ${tag} ${entry.message}`;
        });
        return `${header}\n${lines.join('\n')}`;
    };
    const assertNoGpuTrouble = (context) => {
        if (collected.length > 0) {
            throw new GpuTroubleAssertionError(formatReport(context), [...collected]);
        }
    };
    return {
        entries: () => [...collected],
        get count() {
            return collected.length;
        },
        hasTrouble: () => collected.length > 0,
        recordConsole,
        recordPageError,
        recordGpuError,
        recordDeviceLost,
        attachPage,
        attachRenderer,
        clear: () => collected.splice(0),
        formatReport,
        assertNoGpuTrouble,
    };
}
