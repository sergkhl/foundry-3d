import { parseGlb, writeGlb } from './glb.js';
export const VRM_CORE_EXTENSIONS = [
    'VRMC_vrm',
    'VRMC_node_constraint',
    'VRMC_springBone',
    'VRMC_springBone_limit',
    'KHR_character',
];
function isVrmExtensionKey(key) {
    return key.startsWith('VRMC_') || key === 'KHR_character' || VRM_CORE_EXTENSIONS.includes(key);
}
function isRecord(val) {
    return typeof val === 'object' && val !== null && !Array.isArray(val);
}
function cloneJson(value) {
    return JSON.parse(JSON.stringify(value));
}
function getRawNodes(json) {
    const raw = json.nodes;
    if (!Array.isArray(raw))
        return [];
    return raw.filter(isRecord);
}
function buildHierarchyPaths(nodes) {
    const parentOf = new Map();
    const childPosOf = new Map();
    for (let i = 0; i < nodes.length; i++) {
        const node = nodes[i];
        const children = node?.children;
        if (!Array.isArray(children))
            continue;
        for (let cIdx = 0; cIdx < children.length; cIdx++) {
            const child = children[cIdx];
            if (typeof child === 'number') {
                parentOf.set(child, i);
                childPosOf.set(child, cIdx);
            }
        }
    }
    const paths = new Array(nodes.length);
    const visited = new Set();
    const compute = (index) => {
        const cached = paths[index];
        if (cached !== undefined)
            return cached;
        if (visited.has(index))
            return `#cycle_${index}`;
        visited.add(index);
        const node = nodes[index];
        const label = typeof node?.name === 'string' && node.name.length > 0
            ? node.name
            : `#unnamed_${childPosOf.get(index) ?? index}`;
        const parent = parentOf.get(index);
        const path = parent !== undefined ? `${compute(parent)}/${label}` : `/${label}`;
        paths[index] = path;
        return path;
    };
    for (let i = 0; i < nodes.length; i++) {
        compute(i);
    }
    return paths;
}
/**
 * Extracts unregistered VRM 1.0 Core extensions (VRMC_vrm, VRMC_node_constraint,
 * VRMC_springBone, and any other VRMC_* keys) from the raw GLB JSON chunk BEFORE
 * @gltf-transform/core reads/strips them.
 */
export function extractVrmExtensions(glbBytes) {
    const { json } = parseGlb(glbBytes);
    const nodes = getRawNodes(json);
    const paths = buildHierarchyPaths(nodes);
    const sourceNodeNames = nodes.map((n) => (typeof n.name === 'string' ? n.name : null));
    const rootExtensions = {};
    if (isRecord(json.extensions)) {
        for (const [key, value] of Object.entries(json.extensions)) {
            if (isVrmExtensionKey(key)) {
                rootExtensions[key] = cloneJson(value);
            }
        }
    }
    const nodeExtensions = [];
    for (let i = 0; i < nodes.length; i++) {
        const node = nodes[i];
        if (!node || !isRecord(node.extensions))
            continue;
        const kept = {};
        let count = 0;
        for (const [key, value] of Object.entries(node.extensions)) {
            if (isVrmExtensionKey(key)) {
                kept[key] = cloneJson(value);
                count++;
            }
        }
        if (count > 0) {
            nodeExtensions.push({
                sourceIndex: i,
                nodeName: typeof node.name === 'string' ? node.name : null,
                hierarchyPath: paths[i] ?? `/${i}`,
                extensions: kept,
            });
        }
    }
    const rawUsed = Array.isArray(json.extensionsUsed) ? json.extensionsUsed : [];
    const rawRequired = Array.isArray(json.extensionsRequired) ? json.extensionsRequired : [];
    const extensionsUsed = rawUsed.filter((k) => typeof k === 'string' && isVrmExtensionKey(k));
    const extensionsRequired = rawRequired.filter((k) => typeof k === 'string' && isVrmExtensionKey(k));
    // Ensure any extracted extension key (including nested VRMC_springBone_limit) is recorded in extensionsUsed.
    const usedSet = new Set(extensionsUsed);
    for (const key of Object.keys(rootExtensions))
        usedSet.add(key);
    for (const entry of nodeExtensions) {
        for (const key of Object.keys(entry.extensions))
            usedSet.add(key);
    }
    const springExt = rootExtensions.VRMC_springBone;
    if (isRecord(springExt) && Array.isArray(springExt.springs)) {
        for (const spring of springExt.springs) {
            if (!isRecord(spring) || !Array.isArray(spring.joints))
                continue;
            for (const joint of spring.joints) {
                if (isRecord(joint) && isRecord(joint.extensions)) {
                    for (const key of Object.keys(joint.extensions)) {
                        if (isVrmExtensionKey(key))
                            usedSet.add(key);
                    }
                }
            }
        }
    }
    return {
        sourceNodeCount: nodes.length,
        sourceNodeNames,
        sourceNodePaths: paths,
        rootExtensions,
        nodeExtensions,
        extensionsUsed: [...usedSet],
        extensionsRequired,
    };
}
function buildNodeIndexRemap(snapshot, outNodes) {
    const remap = new Map();
    // Fast path: identical node count and exact matching names (guaranteed under no-flatten/no-join).
    const exactOrder = outNodes.length === snapshot.sourceNodeCount &&
        snapshot.sourceNodeNames.every((name, idx) => {
            const outName = typeof outNodes[idx]?.name === 'string' ? outNodes[idx]?.name : null;
            return outName === name;
        });
    if (exactOrder) {
        for (let i = 0; i < snapshot.sourceNodeCount; i++) {
            remap.set(i, i);
        }
        return remap;
    }
    // Fallback path: match by hierarchy path first, then unique node name.
    const outPaths = buildHierarchyPaths(outNodes);
    const pathToIndices = new Map();
    const nameToIndices = new Map();
    for (let i = 0; i < outNodes.length; i++) {
        const path = outPaths[i];
        if (path !== undefined) {
            const list = pathToIndices.get(path) ?? [];
            list.push(i);
            pathToIndices.set(path, list);
        }
        const name = outNodes[i]?.name;
        if (typeof name === 'string' && name.length > 0) {
            const list = nameToIndices.get(name) ?? [];
            list.push(i);
            nameToIndices.set(name, list);
        }
    }
    const claimed = new Set();
    for (let oldIdx = 0; oldIdx < snapshot.sourceNodeCount; oldIdx++) {
        const oldPath = snapshot.sourceNodePaths[oldIdx];
        const pathCandidates = oldPath !== undefined ? pathToIndices.get(oldPath) : undefined;
        const pathMatch = pathCandidates?.find((idx) => !claimed.has(idx));
        if (pathMatch !== undefined) {
            remap.set(oldIdx, pathMatch);
            claimed.add(pathMatch);
            continue;
        }
        const oldName = snapshot.sourceNodeNames[oldIdx];
        const nameCandidates = oldName !== null && oldName !== undefined ? nameToIndices.get(oldName) : undefined;
        const nameMatch = nameCandidates?.find((idx) => !claimed.has(idx));
        if (nameMatch !== undefined) {
            remap.set(oldIdx, nameMatch);
            claimed.add(nameMatch);
        }
    }
    return remap;
}
function remapNodeIndex(oldIndex, remap, context) {
    if (typeof oldIndex !== 'number' || !Number.isInteger(oldIndex)) {
        throw new Error(`Invalid node index in ${context}: ${String(oldIndex)}`);
    }
    const mapped = remap.get(oldIndex);
    if (mapped === undefined) {
        throw new Error(`Failed to remap VRM node index ${oldIndex} in ${context}: target node missing after processing.`);
    }
    return mapped;
}
function remapVrmRootExtension(key, extValue, remap) {
    const cloned = cloneJson(extValue);
    if (!isRecord(cloned))
        return cloned;
    if (key === 'VRMC_vrm') {
        const humanoid = cloned.humanoid;
        if (isRecord(humanoid) && isRecord(humanoid.humanBones)) {
            for (const [boneName, boneObj] of Object.entries(humanoid.humanBones)) {
                if (isRecord(boneObj) && typeof boneObj.node === 'number') {
                    boneObj.node = remapNodeIndex(boneObj.node, remap, `VRMC_vrm.humanoid.humanBones.${boneName}`);
                }
            }
        }
        const expressions = cloned.expressions;
        if (isRecord(expressions)) {
            for (const bucketKey of ['preset', 'custom']) {
                const bucket = expressions[bucketKey];
                if (!isRecord(bucket))
                    continue;
                for (const [exprName, exprObj] of Object.entries(bucket)) {
                    if (!isRecord(exprObj) || !Array.isArray(exprObj.morphTargetBinds))
                        continue;
                    for (let i = 0; i < exprObj.morphTargetBinds.length; i++) {
                        const bind = exprObj.morphTargetBinds[i];
                        if (isRecord(bind) && typeof bind.node === 'number') {
                            bind.node = remapNodeIndex(bind.node, remap, `VRMC_vrm.expressions.${bucketKey}.${exprName}.morphTargetBinds[${i}]`);
                        }
                    }
                }
            }
        }
    }
    else if (key === 'VRMC_springBone') {
        if (Array.isArray(cloned.colliders)) {
            for (let i = 0; i < cloned.colliders.length; i++) {
                const col = cloned.colliders[i];
                if (isRecord(col) && typeof col.node === 'number') {
                    col.node = remapNodeIndex(col.node, remap, `VRMC_springBone.colliders[${i}]`);
                }
            }
        }
        if (Array.isArray(cloned.springs)) {
            for (let i = 0; i < cloned.springs.length; i++) {
                const spring = cloned.springs[i];
                if (!isRecord(spring))
                    continue;
                if (typeof spring.center === 'number') {
                    spring.center = remapNodeIndex(spring.center, remap, `VRMC_springBone.springs[${i}].center`);
                }
                if (Array.isArray(spring.joints)) {
                    for (let j = 0; j < spring.joints.length; j++) {
                        const joint = spring.joints[j];
                        if (isRecord(joint) && typeof joint.node === 'number') {
                            joint.node = remapNodeIndex(joint.node, remap, `VRMC_springBone.springs[${i}].joints[${j}]`);
                        }
                    }
                }
            }
        }
    }
    else if (key === 'KHR_character') {
        const skeleton = cloned.skeleton;
        if (isRecord(skeleton)) {
            if (typeof skeleton.root === 'number') {
                skeleton.root = remapNodeIndex(skeleton.root, remap, 'KHR_character.skeleton.root');
            }
            if (isRecord(skeleton.humanoid)) {
                for (const [boneName, boneIdx] of Object.entries(skeleton.humanoid)) {
                    if (typeof boneIdx === 'number') {
                        skeleton.humanoid[boneName] = remapNodeIndex(boneIdx, remap, `KHR_character.skeleton.humanoid.${boneName}`);
                    }
                }
            }
        }
        const sockets = cloned.sockets;
        if (isRecord(sockets)) {
            const remappedSockets = {};
            for (const [socketName, socketIdx] of Object.entries(sockets)) {
                if (typeof socketIdx === 'number' && Number.isInteger(socketIdx)) {
                    const mapped = remap.get(socketIdx);
                    if (mapped !== undefined) {
                        remappedSockets[socketName] = mapped;
                    }
                }
            }
            if (Object.keys(remappedSockets).length > 0) {
                cloned.sockets = remappedSockets;
            }
            else {
                delete cloned.sockets;
            }
        }
    }
    return cloned;
}
function remapNodeConstraintExtension(extValue, remap, nodeLabel) {
    const cloned = cloneJson(extValue);
    if (!isRecord(cloned))
        return cloned;
    const constraint = cloned.constraint;
    if (isRecord(constraint)) {
        for (const kind of ['roll', 'aim', 'rotation']) {
            const sub = constraint[kind];
            if (isRecord(sub) && typeof sub.source === 'number') {
                sub.source = remapNodeIndex(sub.source, remap, `${nodeLabel}.VRMC_node_constraint.constraint.${kind}.source`);
            }
        }
    }
    return cloned;
}
/**
 * Re-attaches extracted VRM-Core extensions into the processed GLB JSON chunk,
 * remapping every node index cleanly so VRMC_vrm, VRMC_node_constraint, and
 * VRMC_springBone survive @gltf-transform/core processing 100% losslessly.
 */
export function reattachVrmExtensions(glbBytes, snapshot) {
    if (Object.keys(snapshot.rootExtensions).length === 0 &&
        snapshot.nodeExtensions.length === 0 &&
        snapshot.extensionsUsed.length === 0) {
        return glbBytes;
    }
    const { json, bin } = parseGlb(glbBytes);
    const outNodes = getRawNodes(json);
    const remap = buildNodeIndexRemap(snapshot, outNodes);
    // Re-attach root extensions.
    if (Object.keys(snapshot.rootExtensions).length > 0) {
        const existingRoot = isRecord(json.extensions) ? { ...json.extensions } : {};
        for (const [key, value] of Object.entries(snapshot.rootExtensions)) {
            existingRoot[key] = remapVrmRootExtension(key, value, remap);
        }
        json.extensions = existingRoot;
    }
    // Re-attach per-node extensions.
    if (snapshot.nodeExtensions.length > 0) {
        const rawNodesArr = Array.isArray(json.nodes) ? json.nodes : [];
        for (const entry of snapshot.nodeExtensions) {
            const targetIndex = remapNodeIndex(entry.sourceIndex, remap, `node[${entry.sourceIndex}] (${entry.nodeName ?? entry.hierarchyPath})`);
            const rawNode = rawNodesArr[targetIndex];
            if (!isRecord(rawNode)) {
                throw new Error(`Target node ${targetIndex} is missing in output GLB.`);
            }
            const existingNodeExt = isRecord(rawNode.extensions) ? { ...rawNode.extensions } : {};
            for (const [key, value] of Object.entries(entry.extensions)) {
                if (key === 'VRMC_node_constraint') {
                    existingNodeExt[key] = remapNodeConstraintExtension(value, remap, `node[${targetIndex}](${entry.nodeName ?? ''})`);
                }
                else {
                    existingNodeExt[key] = cloneJson(value);
                }
            }
            rawNode.extensions = existingNodeExt;
        }
    }
    // Merge extensionsUsed and extensionsRequired.
    if (snapshot.extensionsUsed.length > 0) {
        const used = Array.isArray(json.extensionsUsed)
            ? json.extensionsUsed.filter((k) => typeof k === 'string')
            : [];
        const seen = new Set(used);
        for (const key of snapshot.extensionsUsed) {
            if (!seen.has(key)) {
                used.push(key);
                seen.add(key);
            }
        }
        json.extensionsUsed = used;
    }
    if (snapshot.extensionsRequired.length > 0) {
        const required = Array.isArray(json.extensionsRequired)
            ? json.extensionsRequired.filter((k) => typeof k === 'string')
            : [];
        const seen = new Set(required);
        for (const key of snapshot.extensionsRequired) {
            if (!seen.has(key)) {
                required.push(key);
                seen.add(key);
            }
        }
        json.extensionsRequired = required;
    }
    return writeGlb(json, bin);
}
function validateLimitRotation(rotation, ctx, errors) {
    if (rotation === undefined)
        return;
    if (!Array.isArray(rotation) || rotation.length !== 4 ||
        rotation.some((v) => typeof v !== 'number' || !Number.isFinite(v))) {
        errors.push(`${ctx}.rotation: expected 4 finite numbers`);
        return;
    }
    const lenSq = rotation[0] ** 2 + rotation[1] ** 2 +
        rotation[2] ** 2 + rotation[3] ** 2;
    if (lenSq < 1e-12) {
        errors.push(`${ctx}.rotation: quaternion must be non-zero`);
    }
}
function validateSpringBoneLimit(limitExt, ctx, errors) {
    if (!isRecord(limitExt) || !isRecord(limitExt.limit)) {
        errors.push(`${ctx}: expected VRMC_springBone_limit.limit object`);
        return;
    }
    const limit = limitExt.limit;
    let shapeCount = 0;
    if (limit.cone !== undefined) {
        shapeCount++;
        if (!isRecord(limit.cone)) {
            errors.push(`${ctx}.cone: expected object`);
        }
        else {
            const angle = limit.cone.angle;
            if (typeof angle !== 'number' || !Number.isFinite(angle) || angle < 0 || angle > Math.PI) {
                errors.push(`${ctx}.cone.angle: expected finite angle in [0, PI], got ${String(angle)}`);
            }
            validateLimitRotation(limit.cone.rotation, `${ctx}.cone`, errors);
        }
    }
    if (limit.hinge !== undefined) {
        shapeCount++;
        if (!isRecord(limit.hinge)) {
            errors.push(`${ctx}.hinge: expected object`);
        }
        else {
            const angle = limit.hinge.angle;
            if (typeof angle !== 'number' || !Number.isFinite(angle) || angle < 0 || angle > Math.PI) {
                errors.push(`${ctx}.hinge.angle: expected finite angle in [0, PI], got ${String(angle)}`);
            }
            validateLimitRotation(limit.hinge.rotation, `${ctx}.hinge`, errors);
        }
    }
    if (limit.spherical !== undefined) {
        shapeCount++;
        if (!isRecord(limit.spherical)) {
            errors.push(`${ctx}.spherical: expected object`);
        }
        else {
            for (const axis of ['pitch', 'yaw']) {
                const pair = limit.spherical[axis];
                if (!Array.isArray(pair) || pair.length !== 2 ||
                    typeof pair[0] !== 'number' || typeof pair[1] !== 'number' ||
                    !Number.isFinite(pair[0]) || !Number.isFinite(pair[1]) ||
                    pair[0] < -Math.PI || pair[1] > Math.PI || pair[0] > pair[1]) {
                    errors.push(`${ctx}.spherical.${axis}: expected [min, max] in [-PI, PI] with min <= max`);
                }
            }
            validateLimitRotation(limit.spherical.rotation, `${ctx}.spherical`, errors);
        }
    }
    if (shapeCount === 0) {
        errors.push(`${ctx}: limit must define cone, hinge, or spherical`);
    }
}
/**
 * Inspects and validates VRM-Core + KHR_character + VRMC_springBone_limit extensions directly from raw GLB bytes.
 */
export function inspectVrmExtensions(glbBytes) {
    const { json } = parseGlb(glbBytes);
    const nodes = getRawNodes(json);
    const nodeCount = nodes.length;
    const invalidNodeReferences = [];
    const checkIdx = (val, ctx) => {
        if (typeof val !== 'number' || !Number.isInteger(val) || val < 0 || val >= nodeCount) {
            invalidNodeReferences.push(`${ctx}: node index ${String(val)} out of range [0..${nodeCount - 1}]`);
        }
    };
    const rootExtsObj = isRecord(json.extensions) ? json.extensions : {};
    const rootExtensions = Object.keys(rootExtsObj).filter(isVrmExtensionKey);
    const rawUsed = Array.isArray(json.extensionsUsed) ? json.extensionsUsed : [];
    const extensionsUsed = rawUsed.filter((k) => typeof k === 'string' && isVrmExtensionKey(k));
    const humanoidBones = {};
    const vrm = rootExtsObj.VRMC_vrm;
    if (isRecord(vrm)) {
        const humanoid = vrm.humanoid;
        if (isRecord(humanoid) && isRecord(humanoid.humanBones)) {
            for (const [boneName, boneObj] of Object.entries(humanoid.humanBones)) {
                if (isRecord(boneObj)) {
                    checkIdx(boneObj.node, `VRMC_vrm.humanoid.humanBones.${boneName}`);
                    if (typeof boneObj.node === 'number') {
                        humanoidBones[boneName] = boneObj.node;
                    }
                }
            }
        }
    }
    const khrCharacterBones = {};
    const khrCharacterSockets = {};
    const khrChar = rootExtsObj.KHR_character;
    if (isRecord(khrChar)) {
        const skeleton = khrChar.skeleton;
        if (isRecord(skeleton)) {
            if (skeleton.root !== undefined) {
                checkIdx(skeleton.root, 'KHR_character.skeleton.root');
            }
            if (isRecord(skeleton.humanoid)) {
                for (const [boneName, nodeIdx] of Object.entries(skeleton.humanoid)) {
                    checkIdx(nodeIdx, `KHR_character.skeleton.humanoid.${boneName}`);
                    if (typeof nodeIdx === 'number') {
                        khrCharacterBones[boneName] = nodeIdx;
                    }
                }
            }
        }
        const sockets = khrChar.sockets;
        if (isRecord(sockets)) {
            for (const [socketName, nodeIdx] of Object.entries(sockets)) {
                checkIdx(nodeIdx, `KHR_character.sockets.${socketName}`);
                if (typeof nodeIdx === 'number') {
                    khrCharacterSockets[socketName] = nodeIdx;
                }
            }
        }
    }
    // Parity check between VRMC_vrm.humanoid.humanBones and KHR_character.skeleton.humanoid when both exist.
    const vrmBoneNames = Object.keys(humanoidBones);
    const khrBoneNames = Object.keys(khrCharacterBones);
    if (vrmBoneNames.length > 0 && khrBoneNames.length > 0) {
        for (const boneName of vrmBoneNames) {
            if (!(boneName in khrCharacterBones)) {
                invalidNodeReferences.push(`KHR_character parity mismatch: bone "${boneName}" present in VRMC_vrm (node ${humanoidBones[boneName]}) but missing in KHR_character.skeleton.humanoid`);
            }
            else if (khrCharacterBones[boneName] !== humanoidBones[boneName]) {
                invalidNodeReferences.push(`KHR_character parity mismatch: bone "${boneName}" maps to node ${humanoidBones[boneName]} in VRMC_vrm vs node ${khrCharacterBones[boneName]} in KHR_character.skeleton.humanoid`);
            }
        }
        for (const boneName of khrBoneNames) {
            if (!(boneName in humanoidBones)) {
                invalidNodeReferences.push(`KHR_character parity mismatch: bone "${boneName}" present in KHR_character.skeleton.humanoid (node ${khrCharacterBones[boneName]}) but missing in VRMC_vrm.humanoid.humanBones`);
            }
        }
    }
    let springBoneChainCount = 0;
    let springBoneColliderCount = 0;
    let springBoneLimitCount = 0;
    const springBone = rootExtsObj.VRMC_springBone;
    if (isRecord(springBone)) {
        if (Array.isArray(springBone.colliders)) {
            springBoneColliderCount = springBone.colliders.length;
            for (let i = 0; i < springBone.colliders.length; i++) {
                const col = springBone.colliders[i];
                if (isRecord(col))
                    checkIdx(col.node, `VRMC_springBone.colliders[${i}]`);
            }
        }
        if (Array.isArray(springBone.springs)) {
            springBoneChainCount = springBone.springs.length;
            for (let i = 0; i < springBone.springs.length; i++) {
                const spring = springBone.springs[i];
                if (!isRecord(spring))
                    continue;
                if (spring.center !== undefined)
                    checkIdx(spring.center, `VRMC_springBone.springs[${i}].center`);
                if (Array.isArray(spring.joints)) {
                    for (let j = 0; j < spring.joints.length; j++) {
                        const joint = spring.joints[j];
                        if (!isRecord(joint))
                            continue;
                        checkIdx(joint.node, `VRMC_springBone.springs[${i}].joints[${j}]`);
                        if (isRecord(joint.extensions) && joint.extensions.VRMC_springBone_limit !== undefined) {
                            springBoneLimitCount++;
                            validateSpringBoneLimit(joint.extensions.VRMC_springBone_limit, `VRMC_springBone.springs[${i}].joints[${j}].extensions.VRMC_springBone_limit`, invalidNodeReferences);
                        }
                    }
                }
            }
        }
    }
    let nodeConstraintCount = 0;
    for (let i = 0; i < nodes.length; i++) {
        const node = nodes[i];
        if (!node || !isRecord(node.extensions))
            continue;
        const nc = node.extensions.VRMC_node_constraint;
        if (isRecord(nc)) {
            nodeConstraintCount++;
            const constraint = nc.constraint;
            if (isRecord(constraint)) {
                for (const kind of ['roll', 'aim', 'rotation']) {
                    const sub = constraint[kind];
                    if (isRecord(sub) && sub.source !== undefined) {
                        checkIdx(sub.source, `node[${i}](${node.name ?? ''}).VRMC_node_constraint.${kind}.source`);
                    }
                }
            }
        }
    }
    const hasVrmCore = rootExtensions.includes('VRMC_vrm') &&
        extensionsUsed.includes('VRMC_vrm') &&
        vrmBoneNames.length > 0;
    const hasKhrCharacter = rootExtensions.includes('KHR_character') &&
        extensionsUsed.includes('KHR_character') &&
        khrBoneNames.length > 0;
    return {
        hasVrmCore,
        hasKhrCharacter,
        rootExtensions,
        extensionsUsed,
        nodeConstraintCount,
        springBoneChainCount,
        springBoneColliderCount,
        springBoneLimitCount,
        humanoidBoneCount: vrmBoneNames.length,
        humanoidBones,
        khrCharacterBoneCount: khrBoneNames.length,
        khrCharacterBones,
        khrCharacterSockets,
        invalidNodeReferences,
    };
}
