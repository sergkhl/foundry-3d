"""Offline Pose-Interpolation Smoothness (PIS) for linear blend skinning.

The midpoint residual is from Yin et al., arXiv:2612.10443. Here the pose
pairs are deterministic rest-to-extreme arcs. Their local SO(3) midpoints
are taken *before* forward kinematics. We cache the small per-vertex Gram
matrices and solve on a restricted simplex, without autograd. A bind prior,
one-ring smoothing and a rotation-variance penalty protect motion and radius.
The only runtime output is a standard four-influence skin.

All arrays use glTF axes (+Y up, +Z forward), metres and column transforms.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._gltf import ARRAY_BUFFER, hierarchy

MAX_JOINTS = 96
MAX_INFLUENCES = 4


@dataclass(frozen=True, eq=False)
class Skeleton:
    """Joint palette, parent indices (-1 for roots), world bind transforms."""

    names: tuple[str, ...]
    parents: np.ndarray
    rest: np.ndarray

    def __post_init__(self):
        n = len(self.names)
        p, r = np.asarray(self.parents), np.asarray(self.rest, float)
        if not 1 <= n <= MAX_JOINTS or len(set(self.names)) != n:
            raise ValueError("Expected 1 to 96 unique joint names")
        if p.shape != (n,) or p.dtype.kind not in "iu" or p.min() < -1 or p.max() >= n:
            raise ValueError("Invalid parent indices")
        if r.shape != (n, 4, 4) or not np.isfinite(r).all() or not np.allclose(r[:, 3], [0, 0, 0, 1]):
            raise ValueError("Invalid rest transforms")
        if np.any(np.abs(np.linalg.det(r[:, :3, :3])) < 1e-10):
            raise ValueError("Singular rest transform")
        order = []
        for i in range(n):
            chain = []
            while i >= 0 and i not in order:
                if i in chain:
                    raise ValueError("Cyclic joint hierarchy")
                chain.append(i)
                i = int(p[i])
            order.extend(reversed(chain))
        object.__setattr__(self, "names", tuple(self.names))
        object.__setattr__(self, "parents", p.astype(np.intp))
        object.__setattr__(self, "rest", r.copy())
        object.__setattr__(self, "_order", order)

    def transforms(self, rotations):
        """Turn local joint rotations into world-space LBS matrices."""
        local = np.asarray(rotations, float)
        if local.shape != (len(self.names), 3, 3) or not np.isfinite(local).all():
            raise ValueError("Expected one finite 3x3 rotation per joint")
        inv = np.linalg.inv(self.rest)
        delta = np.broadcast_to(np.eye(4), self.rest.shape).copy()
        delta[:, :3, :3] = local
        m = self.rest @ delta @ inv
        for i in self._order:
            if self.parents[i] >= 0:
                m[i] = m[self.parents[i]] @ m[i]
        return m

    @classmethod
    def from_gltf(cls, document, skin=0):
        """Resolve through any unskinned ancestors of the palette nodes."""
        nodes = document.data["nodes"]
        ids = document.data["skins"][skin]["joints"]
        parent, world = hierarchy(nodes)
        indices = {node: i for i, node in enumerate(ids)}
        parents = []
        for node in ids:
            p = parent.get(node)
            while p is not None and p not in indices:
                p = parent.get(p)
            parents.append(indices.get(p, -1))
        return cls(tuple(nodes[i]["name"] for i in ids), np.array(parents), world[ids])


def _rotation(axis, degrees):
    a = np.eye(3)["XYZ".index(axis)]
    cross = np.cross(np.eye(3), a)
    t = np.deg2rad(degrees)
    return np.eye(3) + np.sin(t) * cross + (1 - np.cos(t)) * (cross @ cross)


def anatomical_poses(skeleton: Skeleton, *, wrist_degrees=110.0):
    """Return named (midpoint, endpoint) matrix pairs, including VRM roll helpers.

    Each joint describes a single-axis shortest arc from rest, so halving its
    signed angle gives exactly the geodesic midpoint, even on nested bones.
    """
    if not 0 < wrist_degrees < 180:
        raise ValueError("Wrist angle must be between zero and 180 degrees")
    ids = {name: i for i, name in enumerate(skeleton.names)}
    poses = {}

    def pose(label, *channels):
        valid = [(name, axis, angle) for name, axis, angle in channels if name in ids]
        if not valid:
            return
        pair = []
        for fraction in (0.5, 1.0):
            local = np.broadcast_to(np.eye(3), (len(ids), 3, 3)).copy()
            for name, axis, angle in valid:
                local[ids[name]] = _rotation(axis, angle * fraction)
            pair.append(skeleton.transforms(local))
        poses[label] = tuple(pair)

    for side, sign in (("left", 1), ("right", -1)):
        upper, lower = side + "UpperArm", side + "LowerArm"
        thigh = side + "UpperLeg"
        pose(side + "ShoulderAbduction", (upper, "Z", -85 * sign))
        pose(side + "ShoulderElevation", (side + "Shoulder", "Z", 18 * sign), (upper, "Z", 65 * sign))
        pose(side + "ElbowFlexion", (lower, "Y", -135 * sign))
        pose(side + "HipFlexion", (thigh, "X", -108))
        pose(side + "HipAbduction", (thigh, "Z", 55 * sign))
        pose(side + "KneeFlexion", (side + "LowerLeg", "X", 125))
        for label, joint, helper, axis, limit in (
            ("ShoulderTwist", upper, upper, "X", 78),
            ("WristTwist", side + "Hand", lower, "X", wrist_degrees),
            ("HipTwist", thigh, thigh, "Y", 50),
            ("AnkleTwist", side + "Foot", side + "LowerLeg", "Y", 40),
        ):
            for suffix, angle in (("+", limit), ("-", -limit)):
                pose(side + label + suffix, (joint, axis, angle), (helper + "Twist", axis, angle / 2))
    for name, axis, limit in (("Yaw", "Y", 78), ("Pitch", "X", 55), ("Roll", "Z", 42)):
        for suffix, angle in (("+", limit), ("-", -limit)):
            pose("head" + name + suffix, ("neck", axis, angle * 0.35), ("head", axis, angle * 0.65))
    return poses


def _check_weights(weights):
    w = np.asarray(weights, float)
    if w.ndim != 2 or not len(w) or not 1 <= w.shape[1] <= MAX_JOINTS or not np.isfinite(w).all():
        raise ValueError("Invalid weight matrix")
    if w.min() < 0 or np.any(np.count_nonzero(w, axis=1) > MAX_INFLUENCES):
        raise ValueError("Expected at most four nonnegative influences")
    if not np.allclose(w.sum(axis=1), 1, rtol=0, atol=2e-6):
        raise ValueError("Weights must sum to one")
    return w


def unpack_weights(joints, weights, joint_count):
    """Expand glTF VEC4 streams. Repeated indices, including padding, are additive."""
    ids, values = np.asarray(joints), np.asarray(weights, float)
    if not 1 <= joint_count <= MAX_JOINTS or ids.ndim != 2 or not len(ids) or ids.shape[1] != 4:
        raise ValueError("Invalid skin palette or joint stream")
    if ids.shape != values.shape or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= joint_count:
        raise ValueError("Invalid joint indices")
    _check_weights(values)
    result = np.zeros((len(ids), joint_count))
    np.add.at(result, (np.arange(len(ids))[:, None], ids), values)
    return result


def pack_weights(weights):
    w = _check_weights(weights)
    ids = np.argsort(-w, axis=1, kind="stable")[:, :4]
    values = np.take_along_axis(w, ids, axis=1)
    pad = ((0, 0), (0, 4 - ids.shape[1]))
    return np.pad(np.where(values > 0, ids, 0), pad).astype(np.uint8), np.pad(values, pad).astype(np.float32)


def skin_vertices(vertices, weights, transforms):
    """Evaluate the same affine blend used by glTF runtimes."""
    w = _check_weights(weights)
    m = np.asarray(transforms, float)
    v = np.asarray(vertices, float)
    if (
        m.shape != (w.shape[1], 4, 4)
        or v.shape != (len(w), 3)
        or not np.isfinite(m).all()
        or not np.isfinite(v).all()
    ):
        raise ValueError("Incompatible vertices, weights and transforms")
    blended = (w @ m[:, :3].reshape(len(m), 12)).reshape(-1, 3, 4)
    return np.einsum("nij,nj->ni", blended[:, :, :3], v) + blended[:, :, 3]


def section_retention(rest, posed, rings):
    """Measure ordered closed contours, including the volume between them.

    Equivalent radius uses the magnitude of the polygon area vector. For
    corresponding rings integrate the capped surface by the divergence
    theorem. Average both side diagonals to avoid a bias towards one twist
    direction. Centreline length alone overestimates volume on a bent joint.
    """
    rings = [np.asarray(r) for r in rings]
    if not rings or any(r.ndim != 1 or len(r) < 3 or r.dtype.kind not in "iu" for r in rings):
        raise ValueError("Expected ordered rings of at least three indices")
    if len({len(r) for r in rings}) != 1:
        raise ValueError("Use corresponding vertices on every section ring")
    ix = np.stack(rings)
    if (
        np.ndim(rest) != 2
        or np.shape(rest)[1] != 3
        or np.shape(rest) != np.shape(posed)
        or ix.min() < 0
        or ix.max() >= len(rest)
    ):
        raise ValueError("Section rings must address matching meshes")

    def measure(vertices):
        q = np.asarray(vertices, float)[ix]
        q = q - q.mean(axis=(0, 1))
        edges = np.roll(q, -1, axis=1)
        vectors = 0.5 * np.cross(q, edges).sum(axis=1)
        area = np.linalg.norm(vectors, axis=1)
        # Each cap consists of a fan about the contour centroid.
        caps = vectors[[0, -1]] * q[[0, -1]].mean(axis=1)
        a, b, c, d = q[:-1], edges[:-1], edges[1:], q[1:]
        sides = np.cross(a, b) * (c + d) + np.cross(c, d) * (a + b)
        volume = (caps[1] - caps[0]).sum() / 3 + sides.sum() / 12
        return area, abs(float(volume))

    before, v0 = measure(rest)
    after, v1 = measure(posed)
    if not np.isfinite([*before, *after, v0, v1]).all() or np.any(before < 1e-14):
        raise ValueError("Invalid or degenerate rest section")
    ratio = after / before
    result = {"area": float(ratio.mean()), "radius": float(np.sqrt(ratio).mean())}
    if v0 > 1e-14:
        result["volume"] = v1 / v0
    return result


def retention_report(vertices, skeleton, initial, refined, sections, *, wrist_degrees=105.0):
    """Compare two skins on the same closed contours and rest-to-pose arcs.

    Map anatomical_poses names to consecutive rings in *unsplit* vertex
    order. Ratios use rest as 1.0. Values above one indicate expansion.
    Keep both signs of a twist in the report to catch asymmetric results.
    """
    poses = anatomical_poses(skeleton, wrist_degrees=wrist_degrees)
    report = {}
    for name, rings in sections.items():
        rings = list(rings)
        end = poses[name][1]
        report[name] = {
            "before": section_retention(vertices, skin_vertices(vertices, initial, end), rings),
            "after": section_retention(vertices, skin_vertices(vertices, refined, end), rings),
            "count": len(rings),
        }
    return report


def _topology(vertices, faces, pin_boundary, pins):
    n = len(vertices)
    edges = []
    for face in faces:
        f = np.asarray(face)
        if f.ndim != 1 or len(f) < 3 or f.dtype.kind not in "iu" or f.min() < 0 or f.max() >= n:
            raise ValueError("Invalid face")
        edges.extend(zip(f, [*f[1:], f[0]]))
    if not edges:
        raise ValueError("Expected nonempty polygon topology")
    edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    fixed = np.zeros(n, bool)
    if pins is not None:
        p = np.asarray(pins)
        if p.dtype.kind == "b" and p.shape == (n,):
            fixed |= p
        elif p.ndim == 1 and (not p.size or (p.dtype.kind in "iu" and p.min() >= 0 and p.max() < n)):
            fixed[p.astype(np.intp)] = True
        else:
            raise ValueError("Invalid pins")
    if pin_boundary:
        fixed[edges[counts != 2]] = True
        # UV splits can be separate closed islands. Lock their existing seam.
        _, inverse, count = np.unique(vertices, axis=0, return_inverse=True, return_counts=True)
        fixed |= count[inverse.reshape(-1)] > 1
    # A loose point has neither an anatomical contour nor a one-ring prior.
    fixed |= np.bincount(edges.ravel(), minlength=n) == 0
    return np.concatenate((edges, edges[:, ::-1])).T, fixed


def _twist_prior(vertices, w, skeleton):
    """Redistribute the segment's own mass only, tapering at bend hinges."""
    names, pivots = skeleton.names, skeleton.rest[:, :3, 3]
    prior = w.copy()
    # Where the two thighs meet, hips + two thighs + two rolls would
    # exceed the palette limit. Deferring both rolls there prevents the
    # largest-four truncation from favouring one side of the midline.
    shared = np.ones(len(vertices), bool)
    for limb in ("leftUpperLeg", "rightUpperLeg"):
        columns = [i for i, name in enumerate(names) if name in (limb, limb + "Twist")]
        shared &= w[:, columns].sum(axis=1) > 0
    for side in ("left", "right"):
        for part, end in (
            ("UpperArm", "LowerArm"),
            ("LowerArm", "Hand"),
            ("UpperLeg", "LowerLeg"),
            ("LowerLeg", "Foot"),
        ):
            names3 = (side + part, side + part + "Twist", side + end)
            if not all(name in names for name in names3):
                continue
            i, j, k = map(names.index, names3)
            axis = pivots[k] - pivots[i]
            if axis @ axis < 1e-14:
                continue
            t = np.clip((vertices - pivots[i]) @ axis / (axis @ axis), 0, 1)
            mass = w[:, i] + w[:, j]
            # Upper helpers inherit the source roll, then add half again.
            # Lower helpers interpolate between the forearm/shin and hand/foot.
            if part.startswith("Upper"):
                fraction = 0.16 * np.sin(np.pi * t) ** 2
                if part == "UpperLeg":
                    fraction[shared] = 0
            else:
                u = np.clip((t - 0.10) / 0.66, 0, 1)
                fraction = u * u * (3 - 2 * u)
            prior[:, j] = mass * fraction
            prior[:, i] = mass - prior[:, j]
    return prior


def _gram(vertices, ids, pairs):
    """Cache the PIS quadratic and the squared Frobenius rotation distances."""
    shape = (*ids.shape, ids.shape[1])
    gram, spread = np.zeros(shape), np.zeros(shape)
    for middle, end in pairs:
        defect = middle - 0.5 * (np.eye(4) + end)
        active = np.any(np.abs(defect[:, :3]) > 1e-12, axis=(1, 2))[ids].any(axis=1)
        if not active.any():
            continue
        selected = ids[active]
        m = defect[selected, :3]
        d = np.einsum("nkij,nj->nki", m[..., :3], vertices[active]) + m[..., 3]
        gram[active] += d @ d.transpose(0, 2, 1)
        r = end[selected, :3, :3].reshape(*selected.shape, 9)
        spread[active] += 3 - r @ r.transpose(0, 2, 1)
    return gram, spread


def _simplex(values, support):
    """Euclidean projection onto the active face of the probability simplex."""
    v = np.where(support, values, -1e10)
    sorted_v = np.sort(v, axis=1)[:, ::-1]
    offset = (np.cumsum(sorted_v, axis=1) - 1) / np.arange(1, v.shape[1] + 1)
    return np.maximum(v - offset.max(axis=1, keepdims=True), 0)


def _ramp(start, end, value):
    t = np.clip((value - start) / (end - start), 0, 1)
    return t * t * (3 - 2 * t)


def _sparse(weights):
    """Reduce a blended prior back to the four largest influences."""
    remove = np.argsort(-weights, axis=1, kind="stable")[:, MAX_INFLUENCES:]
    np.put_along_axis(weights, remove, 0, axis=1)
    return weights / weights.sum(axis=1, keepdims=True)


def _pelvis(weights, names, x, y):
    """Blend both thighs into the common inner crease. Distances are in mm.

    The two sides move in opposite directions in a stride. Give the pelvis
    some of the motion there, interpolating the left/right fraction instead
    of smoothing across the entire leg. Delay twist until the two limbs
    separate so both hips can share the crease without a fifth influence.
    """
    left, right = "leftUpperLeg", "rightUpperLeg"
    thighs = [names.index(left), names.index(right)]
    twists = [names.index(left + "Twist"), names.index(right + "Twist")]
    hip = names.index("hips")
    a = np.abs(x)
    inner = _ramp(965, 885, y) * _ramp(730, 803, y) * _ramp(36, 13.32, a)
    mass = weights[:, thighs] + weights[:, twists]
    fraction = np.divide(weights[:, twists], mass, out=np.zeros_like(mass), where=mass > 0)
    total = mass.sum(axis=1)
    share = 0.5 + 0.5 * np.sign(x) * _ramp(0, 36, a)
    mass += (0.70 * inner)[:, None] * (total[:, None] * np.column_stack([share, 1 - share]) - mass)
    goal = total + 0.24 * inner * (0.57 - total)
    mass *= np.divide(goal, total, out=np.zeros_like(total), where=total > 0)[:, None]
    weights[:, hip] = np.maximum(0, weights[:, hip] + total - mass.sum(axis=1))
    fade = 1 - _ramp(58, 36, a) * _ramp(981, 965, y) * _ramp(707, 730, y)
    weights[:, twists] = mass * fraction * (fade * _ramp(874, 713, y))[:, None]
    weights[:, thighs] = mass - weights[:, twists]


def _canonical_body(v, skeleton, initial, solved):
    """Apply the section fit for the 1.76 m protagonist in its T-pose.

    Proximal coefficients were fitted to the shoulder and hip contours
    across both tiers. They modify the log odds of the limb group relative
    to the trunk. All distances in the fit are in millimetres. The same
    continuous fields apply on either side and at either resolution.
    """
    names = skeleton.names
    old = _sparse(_twist_prior(v, initial, skeleton))
    new = _sparse(_twist_prior(v, solved, skeleton))
    x, y, z = (1000 * v).T
    for part in ("UpperArm", "UpperLeg"):
        ids = [names.index(side + part + suffix) for side in ("left", "right") for suffix in ("", "Twist")]
        if part == "UpperArm":
            u = np.abs(x + 0.45)
            mask = _ramp(36, 106, u) * _ramp(352, 237, u) * _ramp(1180, 1275, y)
            a, b, c = (u - 162) / 90, (y - 1394) / 93, (z + 44) / 83
            fit = [2.51, 2.22, 0.68, 0.09, -0.78, 0.28, 0.16]
        else:
            mask = _ramp(1065, 965, y) * _ramp(716, 830, y)
            a, b, c = (np.abs(x + 1.17) - 85) / 94, (y - 902) / 75, z / 103
            fit = [1.77, -0.66, -0.80, -0.92, 0.81, 0.49, 1.64]
        features = np.stack((np.ones_like(a), a, b, c, a * b, b * b, c * c))
        bias = mask * np.einsum("i,ij->j", fit, features)
        new += 0.45 * mask[:, None] * (old - new)
        new[:, ids] *= np.exp(np.clip(bias, -4, 4))[:, None]
        new /= new.sum(axis=1, keepdims=True)
        new = _sparse(_twist_prior(v, new, skeleton))

    # At a hinge preserve the solved bend. Along a shaft, project the
    # roll onto a smooth arc. Otherwise independent simplex solutions can
    # briefly reverse the direction of twist between adjacent contours.
    result = solved.copy()
    proximal = ((y > 1130) & (abs(x) < 415)) | ((y > 614) & (y <= 1130))
    result[proximal] = new[proximal]
    _pelvis(result, names, x + 1.17, y)
    for side in ("left", "right"):
        for part, tip in (("LowerArm", "Hand"), ("LowerLeg", "Foot")):
            i, j, k = (names.index(side + label) for label in (part, part + "Twist", tip))
            root, end = skeleton.rest[[i, k], :3, 3]
            axis = end - root
            if axis @ axis < 1e-14:
                raise ValueError(f"Zero-length {side}{part}")
            t = (v - root) @ axis / (axis @ axis)
            mass = result[:, i] + result[:, j]
            if part == "LowerArm":
                # Keep fingers and elbow blends outside the wrist envelope.
                prior = initial[:, i] + initial[:, j]
                hand = initial[:, k]
                wrist = (hand > 1e-5) & (prior > 1e-5) & (hand + prior > 0.925)
                goal = _ramp(0.765, 0.98, t) * (mass + result[:, k])
                shift = np.where(wrist, 0.9 * (goal - result[:, k]), 0)
                result[:, k] += shift
                mass -= shift
                roll = _ramp(0.195, 0.565, t)
            else:
                roll = _ramp(0.16, 0.74, t)
            result[:, i] = mass * (1 - roll)
            result[:, j] = mass * roll
    return _sparse(np.maximum(result, 0))


def refine_weights(
    vertices,
    faces,
    skeleton: Skeleton,
    weights,
    *,
    pins=None,
    pin_boundary=True,
    iterations=28,
    poses=None,
    smoothness=0.16,
    retention=0.56,
    distribute_twist=True,
    canonical_body=False,
):
    """Refine dense N x J weights without changing topology or the skeleton.

    Pass custom named (midpoint, endpoint) skin matrices in 'poses' for a
    non-humanoid. A pin is a boolean mask or vertex index list. Refine before
    UV/region splits when possible, then duplicate the resulting weights.
    Use canonical_body=True only for the protagonist Body with its eight
    roll helpers. Other assets use the general pose solve by default.
    """
    v, w = np.asarray(vertices, float), _check_weights(weights)
    if v.shape != (len(w), 3) or not np.isfinite(v).all() or w.shape[1] != len(skeleton.names):
        raise ValueError("Invalid vertex data or skeleton size")
    if (
        not isinstance(iterations, int)
        or iterations < 1
        or not (0 <= smoothness <= 1 and 0 <= retention <= 1)
    ):
        raise ValueError("Invalid optimization parameters")
    (src, dst), fixed = _topology(v, faces, pin_boundary, pins)
    if canonical_body:
        if not distribute_twist:
            raise ValueError("The canonical body fit requires twist distribution")
        if "hips" not in skeleton.names:
            raise ValueError("Missing canonical joint hips")
        limbs = ("UpperArm", "LowerArm", "UpperLeg", "LowerLeg")
        required = (*limbs, *(part + "Twist" for part in limbs), "Hand", "Foot")
        for side in ("left", "right"):
            for name in required:
                if side + name not in skeleton.names:
                    raise ValueError(f"Missing canonical joint {side}{name}")
    prior = _twist_prior(v, w, skeleton) if distribute_twist else w.copy()
    prior[fixed] = w[fixed]
    ids = np.argsort(-prior, axis=1, kind="stable")[:, :4]
    target = np.take_along_axis(prior, ids, axis=1)
    support = target > 1e-10
    target /= target.sum(axis=1, keepdims=True)
    movable = ~fixed & (support.sum(axis=1) > 1)
    result = np.zeros_like(w)
    np.put_along_axis(result, ids, target, axis=1)
    result[fixed] = w[fixed]
    if not movable.any():
        return result
    if poses is None:
        poses = anatomical_poses(skeleton)
    if not poses:
        raise ValueError("No applicable anatomical poses. Supply explicit pose pairs")
    for pair in poses.values():
        if np.shape(pair) != (2, len(skeleton.names), 4, 4) or not np.isfinite(pair).all():
            raise ValueError("Invalid pose pair")
    idx = ids[movable]
    target, support = target[movable], support[movable]
    gram, spread = _gram(v[movable], idx, poses.values())
    # Normalise on supported entries so units, inactive slots and the
    # number of samples do not alter the strength of the bind prior.
    valid = support[:, :, None] & support[:, None, :]
    for mat in (gram, spread):
        mat[~valid] = 0
        mat /= np.maximum(np.abs(mat).max(axis=(1, 2), keepdims=True), 1e-15)
    energy = 0.34 * gram + retention * spread
    rows = np.flatnonzero(movable)
    keep = movable[src]
    row = np.searchsorted(rows, src[keep])
    neighbors = dst[keep]
    degree = np.bincount(row, minlength=len(rows)).clip(min=1)[:, None]
    current = target.copy()
    for _ in range(iterations):
        neighbor_sum = np.zeros_like(current)
        np.add.at(neighbor_sum, row, result[neighbors[:, None], idx[row]])
        grad = current - target + smoothness * (current - neighbor_sum / degree)
        grad += np.einsum("nij,nj->ni", energy, current)
        updated = _simplex(current - 0.28 * grad, support)
        result[rows[:, None], idx] = updated
        if np.max(np.abs(updated - current)) < 1e-8:
            break
        current = updated
    if canonical_body:
        result = _canonical_body(v, skeleton, w, result)
        result[fixed] = w[fixed]
    return _check_weights(result)


def refine_gltf(document, mesh, *, primitive=0, skin=0, **options):
    """Update a decoded _gltf.Document in place, keeping its vertex order.

    Like the normalizer, this expects positions in the world bind frame.
    """
    skel = Skeleton.from_gltf(document, skin)
    p = document.data["meshes"][mesh]["primitives"][primitive]
    attrs = p["attributes"]
    if p.get("mode", 4) != 4 or "JOINTS_1" in attrs or "WEIGHTS_1" in attrs:
        raise ValueError("Expected triangles and a single VEC4 skin")
    v = document.array(attrs["POSITION"])
    f = document.array(p["indices"]) if "indices" in p else np.arange(len(v))
    src = unpack_weights(
        document.array(attrs["JOINTS_0"]), document.array(attrs["WEIGHTS_0"]), len(skel.names)
    )
    weights = refine_weights(v, f.reshape(-1, 3), skel, src, **options)
    joints, values = pack_weights(weights)
    attrs["JOINTS_0"] = document.add(joints, "VEC4", 5121, target=ARRAY_BUFFER)
    attrs["WEIGHTS_0"] = document.add(values, "VEC4", target=ARRAY_BUFFER)
    return weights


def refine_blender(obj, skeleton: Skeleton, **options):
    """Refine a Blender mesh against a glTF-space palette, leaving face tags intact."""
    world = np.asarray(obj.matrix_world)
    v = np.array([point.co[:] for point in obj.data.vertices]) @ world[:3, :3].T + world[:3, 3]
    v = v[:, [0, 2, 1]] * [1, 1, -1]
    mapping = {g.index: skeleton.names.index(g.name) for g in obj.vertex_groups if g.name in skeleton.names}
    w = np.zeros((len(v), len(skeleton.names)))
    for point in obj.data.vertices:
        for g in point.groups:
            if g.group in mapping:
                w[point.index, mapping[g.group]] = g.weight
    weights = refine_weights(v, (f.vertices[:] for f in obj.data.polygons), skeleton, w, **options)
    for i, name in enumerate(skeleton.names):
        group = obj.vertex_groups.get(name)
        if group is not None:
            group.remove(np.flatnonzero(w[:, i]).tolist())
        if np.any(weights[:, i]):
            group = group or obj.vertex_groups.new(name=name)
            for j in np.flatnonzero(weights[:, i]):
                group.add([int(j)], float(weights[j, i]), "REPLACE")
    return weights
