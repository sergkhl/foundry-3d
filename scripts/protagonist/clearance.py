"""Test the packed, quantized F3DT and ARKit surfaces together.

Enumerate the product of the five feature simplices, age endpoints and
midpoint. The signed legacy basis uses all sign corners and neutral.
Build has no Head stream. It cannot affect any of these separations.

Swept AABBs and linear separating planes reject only provably disjoint
pairs. The remaining pairs use the same triangle SAT as trait_basis.
All coordinates are glTF bind-space metres.
"""

from itertools import combinations, product

import numpy as np
from anatomy import load
from avatar_rig_kit._tooling import read_glb, read_primitive
from avatar_rig_kit._wearable_geometry import TriangleIndex
from avatar_rig_kit.trait_basis import (
    FACE_TRAITS,
    MODULAR_FACE_TRAITS,
    _intersecting,
    canonical_face_selections,
    dental_clearance,
    expression_extremes,
    read_trait_basis,
    sphere_clearance,
)
from geometry import MIN_ALTITUDE_RATIO, edge_quality
from portrait import SMILE
from sculpts import source_map


def expressions(morphs):
    poses = expression_extremes(morphs)
    poses["studioSmile"] = sum(morphs[key] * gain for key, gain in SMILE.items())
    for weight in (0.5, 1.0):
        poses[f"studioSmile+eyeBlink*{weight}"] = poses["studioSmile"] + weight * poses["eyeBlink"]
    keys = ("eyeBlink", "mouthSmile", "jawOpen")
    for n in range(1, len(keys) + 1):
        for choice in combinations(keys, n):
            poses["mouthPucker+" + "+".join(choice)] = poses["mouthPucker"] + sum(poses[k] for k in choice)
    grid = (*keys, "mouthPucker")
    for weights in product((0.0, 0.5, 1.0), repeat=len(grid)):
        if 0.5 in weights:
            poses["+".join(f"{k}*{w}" for k, w in zip(grid, weights, strict=True) if w)] = sum(
                poses[k] * w for k, w in zip(grid, weights, strict=True) if w
            )
    # The runtime attenuates vertical gaze during a blink. Horizontal
    # gaze stays active even at closure. Check the diagonal combinations
    # too, since the two linear eye targets add on the corneal surface.
    for yaw, pitch, blink in product((-1, 0, 1), (-1, 0, 1), (0.0, 0.25, 0.5, 0.75, 1.0)):
        if (yaw == pitch == 0) or (blink == 1 and pitch):
            continue
        horizontal = ("OutLeft", "InRight") if yaw > 0 else ("InLeft", "OutRight")
        vertical = "Up" if pitch > 0 else "Down"
        gaze = blink * poses["eyeBlink"]
        if yaw:
            gaze += sum(morphs["eyeLook" + direction] for direction in horizontal)
        if pitch:
            gaze += (1 - blink) * sum(morphs["eyeLook" + vertical + side] for side in ("Left", "Right"))
        label = f"gaze({yaw},{pitch})+eyeBlink*{blink}"
        poses[label] = gaze
        poses["studioSmile+" + label] = poses["studioSmile"] + gaze
    return poses


class Controls:
    def __init__(self, basis):
        parts = {key: t for key, t in basis.traits.items() if "Head" in t.meshes}
        self.keys = list(parts)
        self.parts = parts
        self.d = np.stack([t.meshes["Head"] for t in parts.values()]).astype(float)
        self.legacy = set(parts) == set(FACE_TRAITS)
        if any(
            "Head" not in t.meshes and any(np.any(p) for p in t.joint_deltas.values())
            for t in basis.traits.values()
        ):
            raise ValueError("Body-only trait moves a facial joint")
        if self.legacy:
            self.weights = np.array([*product((-1.0, 1.0), repeat=len(parts)), (0.0,) * len(parts)])
            self.groups = []
        else:
            if set(parts) != {"age", *MODULAR_FACE_TRAITS}:
                raise ValueError("Unexpected Head streams")
            self.groups = [
                np.array([i for i, k in enumerate(parts) if k.startswith(prefix)])
                for prefix in ("age", "faceArchetype_", "eyeBrow_", "nose_", "jawChin_", "lip_")
            ]
            if [len(g) for g in self.groups] != [1, 5, 3, 3, 3, 3]:
                raise ValueError("Invalid feature group")
            picks = list(product((0.0, 0.5, 1.0), *[[-1, *g] for g in self.groups[1:]]))
            self.weights = np.zeros((len(picks), len(parts)))
            for row, (age, *choice) in zip(self.weights, picks, strict=True):
                row[self.keys.index("age")] = age
                row[[i for i in choice if i >= 0]] = 1
        self.cache = {}

    def bounds(self, values):
        """Exact scalar range on the product of feature simplices."""
        if self.legacy:
            total = np.abs(values).sum(0)
            return -total, total
        lo = np.zeros(values.shape[1:])
        hi = np.zeros_like(lo)
        for group in self.groups:
            part = values[group]
            lo += np.minimum(0.0, part.min(0))
            hi += np.maximum(0.0, part.max(0))
        return lo, hi

    def active(self, mask):
        """Represent identical displacements once for a given local support."""
        key = mask.tobytes()
        if key not in self.cache:
            if np.any(mask):
                _, idx = np.unique(self.weights[:, mask], axis=0, return_index=True)
            else:
                idx = np.array([0])
            self.cache[key] = self.weights[idx]
        return self.cache[key]

    def describe(self, weights):
        return {k: float(x) for k, x in zip(self.keys, weights, strict=True) if x}


def eye_gaps(controls, v, f, poses, eyes):
    """Exact worst globe SDF. Cover every Head triangle outside each globe."""
    answer = {}
    for name, eye in eyes.items():
        c = np.array(eye.center)
        d = controls.d - np.array([t.joint_deltas[name] for t in controls.parts.values()])[:, None]
        if np.any(d[:, eye.globe]):
            raise ValueError("Quantized eye anchor drift")
        # A point on a moving triangle moves no further than its most
        # displaced corner. SDF to a sphere is 1-Lipschitz.
        faces = f[~np.isin(f, eye.globe).any(1)]
        move = controls.bounds(np.linalg.norm(d, axis=2))[1][faces].max(1)
        best = np.inf
        for label, exp in poses.items():
            p = v + exp
            radius = np.linalg.norm(p[eye.globe] - c, axis=1).max()
            gaps = sphere_clearance(p[faces], c, radius)
            still = move == 0
            best = min(best, gaps[still].min(initial=np.inf))
            uncertain = (~still) & (gaps - move <= best + 1e-12)
            ids = faces[uncertain]
            if not len(ids):
                continue
            data = d[:, ids]
            choices = controls.active(np.any(data != 0, axis=(1, 2, 3)))
            step = max(1, 32000 // len(ids))
            for start in range(0, len(choices), step):
                weights = choices[start : start + step]
                shift = (weights @ data.reshape(len(d), -1)).reshape(len(weights), len(ids), 3, 3)
                t = p[ids][None] + shift
                margin = sphere_clearance(t.reshape(-1, 3, 3), c, radius)
                best = min(best, margin.min())
                if margin.min() <= 0:
                    choice = weights[margin.argmin() // len(ids)]
                    raise ValueError(f"{name} / {label} / {controls.describe(choice)} / {best}")
        if best <= 0 or not np.isfinite(best):
            raise ValueError(f"Invalid eye clearance {name} / {best}")
        answer[name] = float(best * 1000)
    return answer


def closure_gaps(controls, v, poses, groups, weld):
    """Measure closed edges on the packed morphs under every trait selection.

    Lip and eyelid seams are paired in anatomical order. Common corners
    touch by construction. The other vertices must stay in order with a
    positive separation small enough to hide the edges at full closure.
    """
    report = {}
    for region in ("LidLeft", "LidRight", "Contact"):

        def arc(side, region=region):
            ids = np.unique(weld[groups[side + region]])
            return ids[np.argsort(v[ids, 0])]

        top, bottom = arc("Upper"), arc("Lower")
        if len(top) != len(bottom) or not np.array_equal(top[[0, -1]], bottom[[0, -1]]):
            raise ValueError(f"Invalid contact pairing on {region}")
        shift = controls.d[:, top] - controls.d[:, bottom]
        offsets = (controls.weights @ shift.reshape(len(shift), -1)).reshape(-1, len(top), 3)
        keys = ("neutral", "mouthClose") if region == "Contact" else ("eyeBlink", "studioSmile+eyeBlink*1.0")
        for key in keys:
            rest = v + poses[key]
            gaps = rest[top] - rest[bottom] + offsets
            maximum = np.linalg.norm(gaps, axis=2).max() * 1000
            if gaps[:, 1:-1, 1].min() <= 0 or maximum > 0.001:
                raise ValueError(f"Crossed or separated edges in {region} / {key} / {maximum} mm")
            report[f"{region}_{key}"] = float(maximum)
    return report


def dental_gaps(controls, v, f, poses, selections):
    """Vectorized dental_clearance, removing common arch translations."""
    teeth = selections["teeth"]
    lips = f[selections["lip_faces"]]
    midline = selections["midline"]
    d = controls.d.copy()
    # The arch and its pivot translate together. Its z cancels. Do
    # not cancel an x offset against the fixed sagittal plane.
    d[:, :, 2] -= d[:, teeth[:1], 2]
    if np.any(d[:, teeth][:, :, (0, 2)]):
        raise ValueError("Arch changed shape or moved off the midline")
    data = d[:, lips][:, :, :, (0, 2)]
    choices = controls.active(np.any(data != 0, axis=(1, 2, 3)))
    k = 28.0
    best = np.inf
    seen = set()
    for label, exp in poses.items():
        token = (exp[teeth].tobytes(), exp[lips].tobytes())
        if token in seen:
            continue
        seen.add(token)
        p = v + exp
        tx = p[teeth, 0] - midline
        tooth = (p[teeth, 2] + k * tx**2).max()
        x0, z0 = p[lips, 0] - midline, p[lips, 2]
        step = max(1, 42000 // len(lips))
        for start in range(0, len(choices), step):
            weights = choices[start : start + step]
            shift = (weights @ data.reshape(len(d), -1)).reshape(len(weights), len(lips), 3, 2)
            x, z = x0 + shift[..., 0], z0 + shift[..., 1]
            dx, dz = np.roll(x, -1, 2) - x, np.roll(z, -1, 2) - z
            den = 2 * k * dx * dx
            u = np.clip(np.divide(-dz - 2 * k * x * dx, den, out=np.zeros_like(den), where=den > 0), 0, 1)
            lip = np.minimum(z + k * x * x, z + dz * u + k * (x + dx * u) ** 2).min(axis=(1, 2))
            gradient = 2 * k * np.maximum(abs(x).max((1, 2)), abs(tx).max())
            gap = (lip - tooth) / np.hypot(1, gradient)
            if start == 0:
                sample = p + np.einsum("i,ijk->jk", weights[0], controls.d)
                check = dental_clearance(sample[lips], sample[teeth], midline, k).min()
                np.testing.assert_allclose(gap[0], check, atol=1e-13)
            if gap.min() <= 0:
                raise ValueError(f"Dental overlap / {label} / {controls.describe(weights[gap.argmin()])}")
            best = min(best, gap.min())
    if not np.isfinite(best):
        raise ValueError("Missing dental clearance")
    return float(best * 1000)


def check(folder, tier, glb=None, binary=None, *, include_sat=True):
    rig = load(folder / "rig.npz")
    mesh = load(folder / ("ReducedHead.npz" if tier == "desktop" else "MobileHead.npz"))
    doc = read_glb(glb if glb else folder / (tier + ".glb"))
    attrs, f, morphs = read_primitive(doc, "Head")
    v = attrs["POSITION"].astype(float)
    body = read_primitive(doc, "Body")[0]["POSITION"]
    basis = read_trait_basis(
        binary if binary else folder / ("traits_" + tier + ".bin"),
        expected_counts={"Body": len(body), "Head": len(v)},
    )
    choices = Controls(basis)
    ids = source_map(mesh, v)
    groups = {k[2:]: np.flatnonzero(mesh[k][ids] > 0) for k in mesh if k.startswith("g_")}
    landmarks = {"joints": dict(zip(rig["names"], rig["positions"], strict=True))}
    selections = canonical_face_selections(v, f, landmarks, groups)
    poses = expressions(morphs)
    weld = selections["weld"]
    cap = load(folder / "Cap.npz")["source_vertex_indices"]
    if np.any(choices.d[:, np.isin(mesh["source"][ids], cap)]):
        raise ValueError("F3DT moves a scalp anchor")
    for a in [v, *choices.d, *poses.values()]:
        if not np.array_equal(a[weld], a) or not np.isfinite(a).all():
            raise ValueError("Divergent or non-finite primitive split")
    f = weld[f]
    lo, hi = choices.bounds(choices.d)
    bound = np.linalg.norm(np.maximum(abs(lo), abs(hi)), axis=1).max()
    if bound > 0.032:
        raise ValueError(f"Coupled head displacement exceeds 32 mm: {bound * 1000}")
    report = {
        "coupledHeadBoundMm": float(bound * 1000),
        "expressions": len(poses),
        "headSelections": len(choices.weights),
        "expressionSelections": len(choices.weights) * len(poses),
        "minGlobeClearanceMm": eye_gaps(choices, v, f, poses, selections["eyes"]),
        "minDentalClearanceMm": dental_gaps(choices, v, f, poses, selections),
    }
    if not choices.legacy:
        report["maxClosureMm"] = closure_gaps(choices, v, poses, groups, weld)
    if include_sat:
        report.update(check_bvh(choices, v, f, poses))
    return report


def pairs(f, lo, hi):
    """BVH over closed boxes swept by all expressions and all controls."""
    index = TriangleIndex(np.stack((lo, hi, lo), axis=1))
    for a, b in index.pairs(lo, hi):
        valid = (a < b) & ~(f[a, :, None] == f[b, None, :]).any(axis=(1, 2))
        if valid.any():
            yield np.column_stack((a[valid], b[valid]))


def separate_poses(c, v, f, exp, candidates, codes):
    """Remove pairs separated in world axes for a whole control domain.

    Subtract one common displacement per pair before bounding to keep
    the boxes tight even when an entire region translates rigidly.
    """
    ix = f[candidates].reshape(-1, 6)
    shift = c.d[:, ix]
    shift -= shift.mean(axis=2, keepdims=True)
    lo, hi = c.bounds(shift)
    lo += v[ix]
    hi += v[ix]
    active = np.ones((len(ix), len(exp)), bool)
    # Each corner is in [lo, hi] plus its expression displacement.
    for axis in (2, 1, 0):
        pos = exp[:, :, axis].T[ix]
        low = lo[:, :, axis, None] + pos
        high = hi[:, :, axis, None] + pos
        active &= low[:, :3].min(1) <= high[:, 3:].max(1) + 1e-10
        active &= low[:, 3:].min(1) <= high[:, :3].max(1) + 1e-10
    idx, pose = np.nonzero(active)
    if not len(idx):
        return idx, pose
    # Each vertex encodes its distinct expression displacements in
    # eight bits. The tuple, including the pair index, is collision-free.
    key = idx.astype(np.uint64)
    for corner in ix.T:
        key = (key << 8) | codes[corner[idx], pose]
    select = np.unique(key, return_index=True)[1]
    return idx[select], pose[select]


def separate_planes(c, pos, shift):
    """Certify separation on fixed axes for the entire simplex product."""
    keep = np.arange(len(pos))
    ea = pos[:, [1, 2, 0]] - pos[:, :3]
    eb = pos[:, [4, 5, 3]] - pos[:, 3:]
    na, nb = np.cross(ea[:, 0], ea[:, 1]), np.cross(eb[:, 0], eb[:, 1])
    axes = [na, nb, pos[:, :3].mean(1) - pos[:, 3:].mean(1)]
    for j in range(3):
        axes.extend((np.cross(na, ea[:, j]), np.cross(nb, eb[:, j])))
        axes.extend(np.cross(ea[:, j], eb[:, k]) for k in range(3))
    for direction in axes:
        if not len(keep):
            break
        n = direction[keep]
        proj = np.einsum("ijk,ik->ij", pos[keep], n)
        delta = np.einsum("aijk,ik->aij", shift[:, keep], n)
        delta -= delta.mean(2, keepdims=True)
        lo, hi = c.bounds(delta)
        lo += proj
        hi += proj
        eps = 1e-10 * np.linalg.norm(n, axis=1)
        overlap = (lo[:, :3].min(1) <= hi[:, 3:].max(1) + eps) & (lo[:, 3:].min(1) <= hi[:, :3].max(1) + eps)
        keep = keep[overlap]
    return keep


def exact_pairs(c, pos, shift, ids, labels):
    """Run full SAT on the residual pairs for each distinct local variant."""
    shift = shift - shift[:, :, :1]
    masks = np.any(shift != 0, axis=(2, 3)).T
    unique, inverse = np.unique(masks, axis=0, return_inverse=True)
    tested = 0
    for k, mask in enumerate(unique):
        group = np.flatnonzero(inverse.ravel() == k)
        weights = c.active(mask)
        step = max(1, 24576 // len(weights))
        for i in range(0, len(group), step):
            g = group[i : i + step]
            x = (weights @ shift[:, g].reshape(len(shift), -1)).reshape(len(weights), len(g), 6, 3)
            x += pos[g]
            flat = x.reshape(-1, 6, 3)
            hit = _intersecting(flat[:, :3], flat[:, 3:])
            tested += len(flat)
            if np.any(hit):
                weight, j = divmod(np.flatnonzero(hit)[0], len(g))
                fail = g[j]
                raise ValueError(
                    f"Head intersection / {ids[fail]} / {labels[fail]} / {c.describe(weights[weight])}"
                )
    return tested


def check_triangles(c, v, f, exp, labels, codes):
    """Check every distinct triangle shape in the expression/trait product."""
    # Pack the face index and the three local displacement codes. A
    # repeated key denotes the same triangle in a different expression.
    key = np.repeat(np.arange(len(f), dtype=np.uint64)[:, None], len(exp), axis=1)
    for corner in f.T:
        key = (key << 8) | codes[corner]
    tri, pose = np.divmod(np.unique(key, return_index=True)[1], len(exp))
    points = v[f[tri]] + exp[pose[:, None], f[tri]]
    edges = points[:, 1:] - points[:, :1]
    # Cancel the common translation before grouping by active traits.
    change = c.d[:, f[:, 1:]] - c.d[:, f[:, :1]]
    active = np.any(change != 0, axis=(2, 3)).T
    masks, groups = np.unique(active, axis=0, return_inverse=True)
    group = groups.ravel()[tri]
    count, minimum = 0, np.inf
    for i, mask in enumerate(masks):
        weights = c.active(mask)
        ids = np.flatnonzero(group == i)
        step = max(1, 65536 // len(weights))
        for start in range(0, len(ids), step):
            ix = ids[start : start + step]
            shift = weights @ change[:, tri[ix]].reshape(len(c.d), -1)
            moved = edges[ix] + shift.reshape(len(weights), len(ix), 2, 3)
            ratio = edge_quality(moved[:, :, 0], moved[:, :, 1])
            if not np.isfinite(ratio).all() or ratio.min() < MIN_ALTITUDE_RATIO:
                row, col = np.unravel_index(ratio.argmin(), ratio.shape)
                j = ix[col]
                raise ValueError(f"Head sliver / {tri[j]} / {labels[pose[j]]} / {c.describe(weights[row])}")
            count += ratio.size
            minimum = min(minimum, ratio.min())
    return {"distinctTriangleChecks": count, "minAltitudeRatio": float(minimum), "slivers": 0}


def check_bvh(c, v, f, poses):
    """No random sampling. Reduce only by rigid motion or guaranteed bounds."""
    exp = np.stack(list(poses.values())).astype(float)
    labels = np.asarray(list(poses))
    if len(exp) > 256:
        raise ValueError("Increase expression code width")
    codes = np.array(
        [np.unique(a, axis=0, return_inverse=True)[1].ravel() for a in exp.transpose(1, 0, 2)],
        dtype=np.uint64,
    )
    quality = check_triangles(c, v, f, exp, labels, codes)
    d_lo, d_hi = c.bounds(c.d)
    lo = (v + exp.min(0) + d_lo)[f].min(1) - 1e-10
    hi = (v + exp.max(0) + d_hi)[f].max(1) + 1e-10
    broad = np.concatenate(list(pairs(f, lo, hi)), axis=0)
    tested, distinct = 0, 0
    for start in range(0, len(broad), 4096):
        chunk = broad[start : start + 4096]
        q, e = separate_poses(c, v, f, exp, chunk, codes)
        distinct += len(q)
        for i in range(0, len(q), 8192):
            group = chunk[q[i : i + 8192]]
            ix = f[group].reshape(-1, 6)
            pose = e[i : i + 8192]
            pos = v[ix] + exp[pose[:, None], ix]
            shift = c.d[:, ix]
            keep = separate_planes(c, pos, shift)
            if len(keep):
                tested += exact_pairs(c, pos[keep], shift[:, keep], group[keep], labels[pose[keep]])
    return {
        **quality,
        "sweptPairs": len(broad),
        "distinctPosePairs": distinct,
        "residualSATPairs": tested,
        "headSelfIntersections": 0,
    }
