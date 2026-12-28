function isPinnedBoneName(nodeName, extraPinnedLower) {
    const lower = nodeName.trim().toLowerCase();
    if (lower.length === 0)
        return false;
    if (lower === 'root' ||
        lower === 'hips' ||
        lower.endsWith(':root') ||
        lower.endsWith(':hips') ||
        lower.endsWith('/root') ||
        lower.endsWith('/hips') ||
        lower.endsWith('.root') ||
        lower.endsWith('.hips')) {
        return true;
    }
    return extraPinnedLower.has(lower);
}
function normalizeQuat(x, y, z, w) {
    const len = Math.hypot(x, y, z, w);
    if (len <= 1e-12)
        return [0, 0, 0, 1];
    return [x / len, y / len, z / len, w / len];
}
function quatAngleRad(a, b) {
    const dot = Math.min(1, Math.abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]));
    return 2 * Math.acos(dot);
}
function isStaticRotationTrack(arr, keyframeCount, interpolation, restRot, tolRad) {
    if (keyframeCount <= 0)
        return true;
    const isCubic = interpolation === 'CUBICSPLINE';
    const stride = isCubic ? 12 : 4;
    const valOffset = isCubic ? 4 : 0;
    if (arr.length < keyframeCount * stride)
        return false;
    const rest = normalizeQuat(restRot[0], restRot[1], restRot[2], restRot[3]);
    const first = normalizeQuat(arr[valOffset] ?? 0, arr[valOffset + 1] ?? 0, arr[valOffset + 2] ?? 0, arr[valOffset + 3] ?? 1);
    // Must match node rest rotation (which is identity [0,0,0,1] on zero-roll rigs).
    if (quatAngleRad(first, rest) >= tolRad)
        return false;
    let maxDelta = 0;
    for (let i = 0; i < keyframeCount; i++) {
        const base = i * stride;
        if (isCubic) {
            // Ensure cubic in/out tangents are effectively zero.
            for (let t = 0; t < 4; t++) {
                if (Math.abs(arr[base + t] ?? 0) >= tolRad)
                    return false;
                if (Math.abs(arr[base + 8 + t] ?? 0) >= tolRad)
                    return false;
            }
        }
        const q = normalizeQuat(arr[base + valOffset] ?? 0, arr[base + valOffset + 1] ?? 0, arr[base + valOffset + 2] ?? 0, arr[base + valOffset + 3] ?? 1);
        const delta = quatAngleRad(q, first);
        if (delta > maxDelta)
            maxDelta = delta;
        if (maxDelta >= tolRad)
            return false;
    }
    return maxDelta < tolRad;
}
function isStaticVec3Track(arr, keyframeCount, interpolation, restVec, tol, mode) {
    if (keyframeCount <= 0)
        return true;
    const isCubic = interpolation === 'CUBICSPLINE';
    const stride = isCubic ? 9 : 3;
    const valOffset = isCubic ? 3 : 0;
    if (arr.length < keyframeCount * stride)
        return false;
    for (let i = 0; i < keyframeCount; i++) {
        const base = i * stride;
        if (isCubic) {
            for (let t = 0; t < 3; t++) {
                if (Math.abs(arr[base + t] ?? 0) >= tol)
                    return false;
                if (Math.abs(arr[base + 6 + t] ?? 0) >= tol)
                    return false;
            }
        }
        const x = arr[base + valOffset] ?? 0;
        const y = arr[base + valOffset + 1] ?? 0;
        const z = arr[base + valOffset + 2] ?? 0;
        if (mode === 'component') {
            if (Math.abs(x - restVec[0]) >= tol ||
                Math.abs(y - restVec[1]) >= tol ||
                Math.abs(z - restVec[2]) >= tol) {
                return false;
            }
        }
        else {
            if (Math.hypot(x - restVec[0], y - restVec[1], z - restVec[2]) >= tol) {
                return false;
            }
        }
    }
    return true;
}
function shouldPruneChannel(channel, opts, extraPinnedLower) {
    const node = channel.getTargetNode();
    const sampler = channel.getSampler();
    if (!node || !sampler)
        return null;
    const nodeName = node.getName();
    if (isPinnedBoneName(nodeName, extraPinnedLower)) {
        return null;
    }
    const input = sampler.getInput();
    const output = sampler.getOutput();
    if (!input || !output)
        return null;
    const outArray = output.getArray();
    if (!outArray)
        return null;
    const keyframeCount = input.getCount();
    const interpolation = sampler.getInterpolation();
    const targetPath = channel.getTargetPath();
    if (targetPath === 'rotation' && opts.pruneRotations) {
        const rest = node.getRotation();
        if (isStaticRotationTrack(outArray, keyframeCount, interpolation, rest, opts.angleToleranceRad)) {
            return 'rotation';
        }
    }
    else if (targetPath === 'scale' && opts.pruneScales) {
        const rest = node.getScale();
        if (isStaticVec3Track(outArray, keyframeCount, interpolation, rest, opts.scaleTolerance, 'component')) {
            return 'scale';
        }
    }
    else if (targetPath === 'translation' && opts.pruneTranslations) {
        const rest = node.getTranslation();
        if (isStaticVec3Track(outArray, keyframeCount, interpolation, rest, opts.translationTolerance, 'euclidean')) {
            return 'translation';
        }
    }
    return null;
}
/**
 * Prunes constant/static animation channels from a @gltf-transform Document in place,
 * disposing orphaned samplers and unreferenced accessors while ALWAYS keeping
 * `root`, `hips`, and any caller-pinned bones intact.
 */
export function pruneStaticAnimationChannels(doc, options = {}) {
    const opts = {
        angleToleranceRad: options.angleToleranceRad ?? 1e-4,
        scaleTolerance: options.scaleTolerance ?? 1e-4,
        translationTolerance: options.translationTolerance ?? 1e-4,
        pruneRotations: options.pruneRotations ?? true,
        pruneScales: options.pruneScales ?? true,
        pruneTranslations: options.pruneTranslations ?? true,
    };
    const extraPinnedLower = new Set((options.pinnedBoneNames ?? []).map((n) => n.trim().toLowerCase()).filter((n) => n.length > 0));
    let totalChannelsBefore = 0;
    let prunedChannels = 0;
    let retainedChannels = 0;
    const prunedByPath = { rotation: 0, scale: 0, translation: 0 };
    let disposedSamplers = 0;
    let disposedAccessors = 0;
    let rawBytesSaved = 0;
    const perAnimation = [];
    const candidateAccessors = new Set();
    for (const animation of doc.getRoot().listAnimations()) {
        let animPruned = 0;
        let animRetained = 0;
        const channels = [...animation.listChannels()];
        totalChannelsBefore += channels.length;
        for (const channel of channels) {
            const prunedKind = shouldPruneChannel(channel, opts, extraPinnedLower);
            if (prunedKind !== null) {
                channel.dispose();
                prunedChannels++;
                animPruned++;
                prunedByPath[prunedKind]++;
            }
            else {
                retainedChannels++;
                animRetained++;
            }
        }
        const usedSamplers = new Set();
        for (const channel of animation.listChannels()) {
            const sampler = channel.getSampler();
            if (sampler)
                usedSamplers.add(sampler);
        }
        for (const sampler of [...animation.listSamplers()]) {
            if (!usedSamplers.has(sampler)) {
                const inp = sampler.getInput();
                const out = sampler.getOutput();
                if (inp)
                    candidateAccessors.add(inp);
                if (out)
                    candidateAccessors.add(out);
                sampler.dispose();
                disposedSamplers++;
            }
        }
        perAnimation.push({
            name: animation.getName(),
            pruned: animPruned,
            retained: animRetained,
        });
    }
    for (const accessor of candidateAccessors) {
        // Only Root remains as parent when no sampler/primitive/skin references this accessor.
        if (!accessor.isDisposed() && accessor.listParents().length <= 1) {
            const arr = accessor.getArray();
            if (arr) {
                rawBytesSaved += arr.byteLength;
            }
            accessor.dispose();
            disposedAccessors++;
        }
    }
    return {
        totalChannelsBefore,
        prunedChannels,
        retainedChannels,
        prunedByPath,
        disposedSamplers,
        disposedAccessors,
        rawBytesSaved,
        perAnimation,
    };
}
