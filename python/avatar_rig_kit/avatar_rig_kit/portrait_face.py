"""Portrait geometry, face articulation and secondary materials.

Builders use in-memory positions in meters, a fitted bind frame, and the
neutral model's named vertex groups. Topology-specific landmark loops are
kept together here. Lighting, asset paths and file formats live outside.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from avatar_rig_kit._face3d import ARKIT_NAMES as CHANNELS
from avatar_rig_kit._portrait import (
    OrthographicCamera,
    Part,
    anchors,
    bary,
    blur,
    boundaries,
    grid_faces,
    mix,
    normals,
    polar,
    require,
    smooth,
    split_uv,
    tangents,
    unit,
    use_winding,
)

__all__ = [
    "CREPE_NORMAL_SCALE",
    "CREPE_ROUGHNESS",
    "FIBER_ROUGHNESS",
    "FIBER_SRGB",
    "IRIS_UV_CENTER",
    "IRIS_UV_RADIUS",
    "OralMaterial",
    "articulate_lips",
    "build_bust",
    "build_head",
    "caruncles",
    "concha_fit",
    "crepe_maps",
    "deform",
    "dental_arch",
    "eye_map",
    "eye_parts",
    "feature_loops",
    "fiber_masks",
    "fiber_parts",
    "floor_tongue",
    "gaze_rotation",
    "jaw_silhouette_constraints",
    "lip_faces",
    "lip_margin",
    "mouth_maps",
    "neutral_surface",
    "nostril_pockets",
    "oral_material",
    "solve_oral_clearance",
    "spring_colliders",
    "surface_clearance",
    "tear_line",
    "triangle_distance_squared",
]


def simplify(points, faces, uv, lock, importance, count, *, edge_limit_mm=None):
    """Constrained quadric edge collapses with exact GNM vertex survivors.

    A survivor keeps its own UV, all 52 deltas and bone weights. A near-flat
    triangle should still resist long edges and stretched texture coordinates.
    Boundary edges, UV seams and all landmark loops in lock remain untouched.
    Reject pinches (link condition), UV flips and steep normal changes. Batched
    independent stars give repeatable results without a mutable priority queue.
    """
    faces = faces.astype(np.int32)
    p = points * 1000
    if edge_limit_mm is None:
        edge_limit_mm = np.full(len(p), np.inf)
    lock = lock.copy()
    edges, counts = np.unique(
        np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0, return_counts=True
    )
    lock[edges[counts == 1].ravel()] = True
    a, b, c = p[faces].transpose(1, 0, 2)
    n = unit(np.cross(b - a, c - a))
    plane = np.column_stack((n, -(n * a).sum(1)))
    quad = np.zeros((len(p), 4, 4))
    for ids in faces.T:
        np.add.at(quad, ids, plane[:, None] * plane[:, :, None])
    pts = np.column_stack((p, np.ones(len(p))))
    remaining = len(np.unique(faces))
    while remaining > count:
        edges = np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)])
        src, dst = edges[~lock[edges[:, 0]]].T
        err = np.einsum("ni,nij,nj->n", pts[dst], quad[src], pts[dst])
        dist = np.sum((p[src] - p[dst]) ** 2, axis=1)
        tex_dist = np.sum((uv[src] - uv[dst]) ** 2, axis=1)
        score = (np.maximum(0, err) + 0.026 * dist + 420 * tex_dist) * importance[src] ** 2
        adj = [set() for _ in p]
        for i, j in edges.tolist():
            adj[i].add(j)
            adj[j].add(i)
        star = [[] for _ in p]
        for i, (j, k, l) in enumerate(faces.tolist()):
            star[j].append((k, l))
            star[k].append((l, j))
            star[l].append((j, k))
        remap = np.arange(len(p))
        busy = np.zeros(len(p), dtype=bool)
        selected = []
        for index in np.argsort(score, kind="stable"):
            i, j = src[index], dst[index]
            if busy[i] or busy[j] or len(adj[i] & adj[j]) != 2:
                continue
            if len(adj[i] | adj[j]) > 16:
                continue
            # A low quadric error on the broad masseter can hide an extremely
            # long diagonal. Bound the new edges of the entire surviving fan.
            near = np.fromiter(adj[i] - {j}, dtype=int)
            cap = np.minimum(edge_limit_mm[j], edge_limit_mm[near])
            if np.any(np.sum((p[near] - p[j]) ** 2, axis=1) > cap**2):
                continue
            # Verify every surviving incident face before accepting the edit.
            neighbors = [(k, l) for k, l in star[i] if j != k and j != l]
            if not neighbors:
                continue
            k, l = np.asarray(neighbors).T
            e = p[l] - p[k]
            old = np.cross(e, p[i] - p[k])
            new = np.cross(e, p[j] - p[k])
            area = (new * new).sum(1)
            prev = (old * old).sum(1)
            if ((old * new).sum(1) < 0.36 * np.sqrt(area * prev)).any() or (area < 0.003 * prev).any():
                continue
            u, v = (uv[l] - uv[k]).T
            s, t = (uv[i] - uv[k]).T
            r, w = (uv[j] - uv[k]).T
            before, after = u * t - v * s, u * w - v * r
            if (before * after < 0.015 * before**2).any():
                continue
            selected.append((i, j))
            remap[i] = j
            busy[list(adj[i] | adj[j])] = True
            if remaining - len(selected) <= count:
                break
        if not selected:
            raise ValueError(f"Cannot reduce {remaining} vertices to {count} with protected loops intact")
        a, b = np.asarray(selected).T
        quad[b] += quad[a]
        faces = remap[faces]
        faces = faces[(faces != np.roll(faces, -1, axis=1)).all(1)]
        remaining -= len(selected)
    ids, inv = np.unique(faces, return_inverse=True)
    if len(ids) != remaining:
        raise ValueError("Unexpected orphan after edge collapse")
    return ids, inv.reshape(-1, 3)


def loop_pair(loop, start):
    ring = np.roll(loop, -int(np.flatnonzero(loop == start)[0]))
    return np.vstack((ring[: len(ring) // 2 + 1], np.r_[ring[0], ring[: len(ring) // 2 - 1 : -1]]))


def feature_loops(h):
    # Work at the wet/dry margin. The next ring out seats lash roots.
    eye = boundaries(h.faces[h.g["eye_sockets"][h.faces].all(1)])[0]
    eye = loop_pair(eye, 552)
    if h.xyz[eye[0, 10], 1] < h.xyz[eye[1, 10], 1]:
        eye = eye[::-1]
    quads = h.model["quads"]
    crest = {}
    for q in quads[h.g["eye_sockets"][quads].sum(1) == 2]:
        for a, b in zip(q, np.roll(q, 1), strict=True):
            if h.g["eye_sockets"][a] != h.g["eye_sockets"][b]:
                inside, outside = (a, b) if h.g["eye_sockets"][a] else (b, a)
                crest[inside] = outside
    margin = np.vectorize(crest.__getitem__)(eye)
    lips = boundaries(h.faces[h.g["skin_exterior"][h.faces].all(1)])[1]
    lip = loop_pair(lips, 4567)[::-1]
    return eye, margin, lip


def lash_loops(h):
    # March along quad columns from the wet/dry margin. The first outer
    # ring still faces the globe. Both fans emerge on the third ridge,
    # where they can turn clear of the lid.
    inner, crest, _ = feature_loops(h)
    quads = h.model["quads"]
    adj, shared = {}, {}
    for q in quads:
        for a, b in zip(q, np.roll(q, -1), strict=True):
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
            shared.setdefault((a, b), set()).update(q)
            shared.setdefault((b, a), set()).update(q)

    def next_row(a, b):
        options = adj[b] - shared.get((a, b), set())
        return next(iter(options)) if len(options) == 1 else b

    second = np.vectorize(next_row)(inner, crest)
    third = np.vectorize(next_row)(crest, second)
    return second, third


def seat_lids(shell, center, side):
    """A convex clearance envelope for the actual rotating corneal mesh, in mm.

    The supporting planes rotate about the eye joint. Intersect each
    vertical sightline with the front half of the envelope, allowing for
    the thickness of each row of the lid. No assumption of a circular
    cornea, interpupillary distance, or pose-specific cap offsets.
    """
    from scipy.spatial import ConvexHull

    planes = ConvexHull(shell - center).equations
    index = ("Left", "Right").index(side)

    def lift(points, clearance, action=None, weight=1.0):
        normal = planes[:, :3]
        if action:
            weights = action if isinstance(action, dict) else {action + side: weight}
            rotation = gaze_rotation(np.eye(3), index, weights)
            normal = normal @ rotation.T
        front = normal[:, 2] > 1.0e-4
        n = normal[front]
        xy = (points - center)[..., :2]
        depth = np.asarray(clearance)[..., None] - planes[front, 3] - xy @ n[:, :2].T
        gap = (depth / n[:, 2]).min(axis=-1) + center[2] - points[..., 2]
        return 0.5 * (gap + np.hypot(gap, 0.12))

    return lift


def skin_weights(h, ids):
    # The lower neck follows the chest. Both sides of the split evaluate
    # this function on exactly the same source vertices.
    head = h.model["skinning_weights"][1, ids].astype(float) * smooth(0.164, 0.208, h.xyz[ids, 1])
    chest = (1 - head) * smooth(0.196, 0.119, h.xyz[ids, 1])
    return {"head": head, "neck": 1 - head - chest, "upperChest": chest}


def skin_mask(h):
    # Retain the deep palate and oral floor behind the teeth. The front
    # strip of the GNM mouth sock overlaps the gumline on this identity
    # and can bridge across the cheek under a one-sided smile. Rebuild
    # that strip from the fitted wet edges and the moving vestibule.
    exterior = ~h.g["mouth_sock"][h.faces].any(1) & ~h.g["eye_sockets"][h.faces].all(1)
    palate = (h.g["mouth_sock"] & (h.xyz[:, 2] < 0.106))[h.faces].all(1)
    return h.skin & (exterior | palate) & (h.xyz[h.faces, 1] > 0.165).all(1)


def concha_weight(x, y, z):
    """A soft bowl mask in template millimeters, leaving the outer helix intact."""
    radius = ((y - 271.5) / 18.3) ** 2 + ((z - 22.5) / 14.0) ** 2
    return smooth(1.44, 0.36, radius) * smooth(81.2, 77, abs(x)) * smooth(63, 68, abs(x))


def concha_fit(h, p):
    """Relax only the inner concha, keeping the landmarks and pinna silhouette fixed."""
    w = concha_weight(*(h.xyz * 1000).T) * h.g["ears"]
    w[h.landmarks] = 0
    tri = h.faces[h.skin]
    src, dest = np.vstack([tri[:, [k, (k + 1) % 3]] for k in range(3)]).T
    degree = np.bincount(src, minlength=len(p)).clip(1)
    for _ in range(4):
        total = np.zeros_like(p)
        np.add.at(total, src, p[dest])
        p = mix(p, total / degree[:, None], 0.43 * w[:, None])
    return p


def nostril_pockets(h):
    """GNM v4 labels the two nasal returns as skin outside the exterior mask.

    Work in template millimeters so the same vertices stay inside through
    fitting and expression. The adjacent exterior loop bounds each opening.
    """
    x, y, z = h.xyz.T * 1000
    inside = h.g["skin"] & ~h.g["skin_exterior"]
    inside &= (abs(x) > 3) & (abs(x) < 13) & (y > 256) & (y < 266) & (z > 126) & (z < 140)
    neighbors = np.unique(h.faces[h.skin & inside[h.faces].any(1)])
    rim = neighbors[h.g["skin_exterior"][neighbors]]
    for side in (-1, 1):
        require(np.any(side * x[rim] > 0) and np.any(side * x[inside] > 0), "Missing GNM nostril or rim")
    return inside, rim


def _recess_nostrils(h, p, frame):
    """Lift the pocket roof and set back the floor, fixing the entire rim."""
    inside, rim = nostril_pockets(h)
    inside[h.landmarks] = False
    gap = h.xyz[inside, None] - h.xyz[rim]
    distance_mm = np.linalg.norm(gap, axis=2).min(1) * 1000
    offset = 0.00060 * frame.rotation[1] - 0.00044 * frame.rotation[2]
    p = p.copy()
    p[inside] += smooth(0, 3.25, distance_mm)[:, None] * offset
    return p


def _neutral_surfaces(h, xyz, frame):
    """Fit the concha, recess the nostrils and roll the vermilion toward its closed seam.

    Use the depth at the same position along the mouth, so the center is
    treated independently of the receding corners. Move both opposing
    contact loops together. The same sculpt feeds the normal
    transfer, projection, oral clearance solver and split geometry.
    """
    p = _recess_nostrils(h, concha_fit(h, xyz), frame)
    local = frame.local(p) * 1000
    lip = feature_loops(h)[2]
    seam = local[lip].mean(0)
    seam = seam[np.argsort(seam[:, 0])]
    x, y, z = local.T
    height = y - np.interp(x, seam[:, 0], seam[:, 1])
    roll = np.maximum(0, z - np.interp(x, seam[:, 0], seam[:, 2]) - 1.8)
    # Quadric reduction ranks edges globally. Use the established smooth
    # roll for that ranking alone so a local sculpt cannot renumber scalp
    # attachments or trade away vertices at the eye, jaw or nostril.
    base = smooth(19.2, 11, abs(x)) * smooth(-20, -12, height) * smooth(17, 8, height)
    base *= h.g["skin_exterior"] * smooth(0, 2.7, roll)
    base[lip] = 0

    def offset(dy, dz):
        return p + 0.001 * (dy[:, None] * frame.rotation[1] + dz[:, None] * frame.rotation[2])

    reduction = offset(-0.102 * height * base, -0.175 * roll * base)
    # Keep the peaks fitted by the profile camera. A uniform setback
    # flattens both peaks, yet leaves the lateral lip too tall. Taper
    # the wings toward the seam and fall off before the corner folds.
    wing = smooth(2.0, 15.0, abs(x))
    support = smooth(22, 15, abs(x)) * smooth(16, 9, height)
    support *= mix(smooth(-17, -13, height), smooth(-14.5, -7, height), wing)
    support *= h.g["skin_exterior"] * smooth(0, 1.8, roll)
    support[lip] = 0
    # Compress the lower turn under the roll, retaining the central arc
    # above the labiomental fold. All distances here are millimeters.
    turn = smooth(-7, -13, height)
    squeeze = 0.06 * smooth(0, 5, height) + 0.105 * turn
    dy = -height * mix(squeeze, 0.145, wing) * support
    recess = -0.84 * smooth(5, 1, abs(height))
    profile = recess + 0.39 * smooth(4, 8, abs(height)) + 1.52 * turn
    dz = mix(profile, -0.19 * roll, wing) * support
    # The fitted parting sits just above the photographed shadow. Lower
    # the paired edges equally and distribute the lower return over the
    # arc to the apex instead of stacking two rings at the seam.
    parting = smooth(20, 8, abs(x)) * smooth(6, 1, abs(height))
    parting *= h.g["skin_exterior"] & (h.g["upper_lip"] | h.g["lower_lip"])
    lower = smooth(13, 5, abs(x)) * smooth(0, 2.5, roll) * smooth(-10, -2, height)
    lower *= h.g["skin_exterior"] & h.g["lower_lip"]
    dy -= 0.72 * parting + 1.73 * lower
    # A short return supports a rounded side silhouette. Keep the paired
    # seal in front of the incisors without pushing out either visible tip.
    inset = smooth(14, 6, abs(x)) * smooth(3.5, 0, roll)
    dz += 1.60 * parting * inset + 1.53 * lower * smooth(-8, -4, height)
    fold = smooth(10, 2, abs(x)) * smooth(-17, -15, height) * smooth(-14, -15.5, height)
    fold *= h.g["skin_exterior"] * smooth(34, 38, z)
    dy += 0.50 * fold
    dz -= 0.32 * fold
    return offset(dy, dz), reduction


_OPENING_ACTIONS = ("jawOpen", "mouthLowerDown", "mouthUpperUp", "mouthFunnel", "tongueOut")


def _lip_rings(h):
    """Trace the four concentric GNM quad strips outside the wet edge."""
    lip = h.g["upper_lip"] | h.g["lower_lip"]
    quads = h.model["quads"]
    quads = quads[lip[quads].all(1)]
    sides = np.stack((quads, np.roll(quads, 1, axis=1)), axis=2).reshape(-1, 2)
    edges = np.unique(np.sort(sides, axis=1), axis=0)
    rings = [feature_loops(h)[2]]
    outside = lip.copy()
    for _ in range(4):
        outside[rings[-1]] = False
        a, b = edges[np.logical_xor(*outside[edges].T)].T
        inner, outer = np.where(outside[a], b, a), np.where(outside[a], a, b)
        require(len(np.unique(inner)) == len(np.unique(outer)) == 58, "Broken vermilion strip")
        neighbor = np.full(len(lip), -1)
        neighbor[inner] = outer
        rings.append(neighbor[rings[-1]])
        require((rings[-1] >= 0).all(), "Missing vermilion column")
    return np.array(rings)


def _fit_lip_returns(h, fitted, frame, skin=None):
    """Keep the opposing folds ordered behind the visible vermilion.

    Work in eye-relative millimeters. Apply the same constraints to rest
    and to every unit action, using the reduced adjacency for motion. The
    closed edge may coincide. The next four strips must turn away from it.
    """
    from scipy.sparse import csr_matrix

    rings = _lip_rings(h)
    if skin is None:
        src, faces = np.arange(len(fitted)), h.faces
    else:
        src, faces, rings = skin.source, skin.faces, anchors(skin, rings)
    exterior = h.g["skin_exterior"][src]
    x, y, z = (h.xyz[src] * 1000).T
    x = abs(x)
    # Diffuse the pull at the corners along the mesh only. Euclidean
    # neighbors would couple the two independent sides of the mouth.
    support = smooth(10, 20, x) * smooth(33, 27, x) * smooth(222, 228, y)
    support *= smooth(241, 234, y) * smooth(105, 114, z)
    corner = np.flatnonzero((support > 0) & exterior)
    faces = faces[exterior[faces].all(1)]
    edges = np.vstack([faces[:, [k, (k + 1) % 3]] for k in range(3)])
    i, j = np.unique(np.vstack((edges, edges[:, ::-1])), axis=0).T
    graph = csr_matrix((np.ones(len(i)), (i, j)), shape=(len(src), len(src)))[corner]
    average = graph.multiply(1 / np.asarray(graph.sum(1)).clip(1))

    def relax(points, weight, steps):
        rows = points.reshape(len(src), -1)
        for _ in range(steps):
            rows[corner] += weight[corner, None] * (average @ rows - rows[corner])

    rest = frame.local(fitted[src]) * 1000
    poses = rest[:, None].copy()
    if skin is not None:
        motion = (skin.morph.transpose(1, 0, 2) @ frame.rotation.T * 1000).copy()
        relax(motion, 0.70 * support, 8)
        poses = np.concatenate((poses, poses + motion), axis=1)
    # Merge a closed column before smoothing so even the small tangential
    # motion of a funnel cannot push an edge through its opposite fold.
    v = poses[rings]
    gap = v[0, 0, :, :, 1] - v[0, 1, :, :, 1]
    if skin is not None:
        closed = [i + 1 for i, name in enumerate(CHANNELS) if not name.startswith(_OPENING_ACTIONS)]
        gap[:, closed] = 0
    v[0] = mix(v[0], v[0].mean(0), smooth(0.70, 0.12, gap)[None, :, :, None])
    column = np.arange(v.shape[2])
    end = np.minimum(column, column[::-1])
    taper = smooth(6, 0, end)
    v[4, :, :, :, 0] -= (0.35 * np.sign(column.mean() - column) * taper)[None, :, None]
    weight = (0.65 * taper * (end > 0))[None, :, None, None]
    # Two extra passes on the seal remove corner kinks without rounding
    # away the photographed contour on the outer strips.
    for strip in (v[0], v[0], v):
        adjacent = 0.5 * (np.roll(strip, 1, axis=-3) + np.roll(strip, -1, axis=-3))
        strip += weight * (adjacent - strip)
    poses[rings] = v
    fold = smooth(18, 24, x) * smooth(30, 26, x) * smooth(224, 229, y) * smooth(238, 232, y)
    fold *= smooth(109, 116, z)
    fold[rings[:4]] = 0
    relax(poses, 0.35 * fold, 3)
    v = poses[rings]
    # Ease the pinched ends into the skin and keep a thin wedge of air
    # outside the seal. The taper reaches zero at both shared vertices.
    side = np.array([1, -1])[:, None, None]
    seam = v[0, :, :, :, 1]
    for k, separation in enumerate((0.28, 0.67, 1.10, 1.55), start=1):
        v[k] = mix(v[k], mix(v[0], v[4], k / 4), smooth(6, 1, end)[None, :, None, None])
        limit = separation * np.minimum(1, end / (3.8 + k * 0.4))
        height = v[k, :, :, :, 1]
        height[:] = seam + side * np.maximum(side * (height - seam), limit[None, :, None])
    poses[rings] = v
    if skin is None:
        return fitted + (poses[:, 0] - rest) * 0.001 @ frame.rotation
    # Store differences only where adjusted, retaining the original
    # precision and sparse supports of all unrelated expressions.
    changed = np.union1d(corner, rings)
    shift = poses[changed, 1:] - poses[changed, :1]
    skin.morph[:, changed] = shift.transpose(1, 0, 2) * 0.001 @ frame.rotation


def neutral_surface(h, xyz, frame):
    """Return the detailed sculpt used for projection and articulation."""
    return _fit_lip_returns(h, _neutral_surfaces(h, xyz, frame)[0], frame)


def face_normals(h, p):
    """Use one smooth normal field for the sculpt, projection and UV splits."""
    from scipy.spatial import cKDTree

    n = normals(p, h.faces[h.skin])
    # The template's unseen socket is not part of the rendered eyelid.
    # Use the exposed triangles along the return, and let the lid tangent
    # roll into the lash-bearing row rather than shading a cut edge.
    rim, crest, _ = feature_loops(h)
    strips = np.stack((rim, crest, *lash_loops(h)), axis=2)
    exterior = normals(p, h.faces[skin_mask(h)])
    for rows in (strips, h.mirror[strips]):
        along = exterior[rows]
        # A short return beside the duct can have a normal opposed to
        # both neighbors. Continue the tangent across that isolated fold.
        adjacent = unit(along[:, :-2] + along[:, 2:])
        middle = along[:, 1:-1]
        flipped = (middle * adjacent).sum(-1) < 0
        middle[flipped] = adjacent[flipped]
        arc = unit(along[:, :, 2:].sum(2, keepdims=True))
        blend = np.array([0.47, 0.39, 0.18, 0.11])[:, None]
        n[rows] = unit(mix(along, arc, blend))
    x, y, z = (h.xyz * 1000).T
    center = smooth(12, 2, abs(x)) * smooth(300, 314, y) * smooth(72, 92, z)
    bowl = concha_weight(x, y, z) * h.g["ears"]
    # Blend across the long triangles below the roll without rounding
    # the red border or moving the chin.
    fold = smooth(21, 14, abs(x)) * smooth(212, 217, y) * smooth(224, 220, y) * smooth(116, 124, z)
    for w, sigma in (
        (center, [4.2, 2.35, 3.8]),
        (bowl, [2.4, 2.4, 2.4]),
        (0.72 * fold, [4.0, 2.6, 3.6]),
    ):
        support = np.flatnonzero(w > 0)
        pts = p * 1000 / sigma
        region = np.flatnonzero(h.g["skin_exterior"])
        dist, idx = cKDTree(pts[region]).query(pts[support], k=24)
        near = n[region[idx]]
        weight = np.exp(-0.5 * dist**2) * (near * n[support, None]).sum(2).clip(0)
        avg = unit((weight[..., None] * near).sum(1))
        n[support] = unit(mix(n[support], avg, w[support, None]))
    # The calibrated profile contains a narrow ridge at the fitted midline.
    # Continue the curvature of the surrounding frontal bone across it,
    # without changing the measured profile positions.
    vault = smooth(32, 10, abs(x)) * smooth(298, 317, y) * smooth(75, 105, z)
    n[:, 0] = mix(n[:, 0], x * n[:, 2] / 75, vault)
    # Only the wet return needs glint control. The outer upper lip must
    # retain its downward normals and the soft shadow over the parting.
    margin = feature_loops(h)[2].ravel()
    span = cKDTree(h.xyz[margin] * 1000).query(h.xyz * 1000)[0]
    wet = smooth(2.5, 0.65, span) * h.g["skin_exterior"]
    outward = unit(np.column_stack((x * 0.032, np.zeros(len(x)), np.ones(len(x)))))
    # At the pinched commissure, a medial-facing sliver can catch the
    # key from the opposite cheek. Only soften those reversed tangents.
    corner = smooth(19, 23, abs(x)) * smooth(2.5, 1.8, span) * h.g["skin_exterior"]
    corner *= smooth(0, 0.55, -np.sign(x) * n[:, 0])
    n = unit(mix(n, outward, np.maximum(0.32 * wet, 0.54 * corner)[:, None]))
    mirror = n[h.mirror] * [-1, 1, 1]
    return unit(mix(n, mirror, center[:, None] * 0.5))


def jaw_silhouette_constraints(template_xyz, exterior):
    """Return locked vertices and simplification priorities on the GNM template.

    Measure in the undeformed template's meter frame. Apply the same vertex
    selection to the fitted neutral and every expression so jaw opening cannot
    introduce a long diagonal from the lip fold to the tip of the chin.
    A priority of zero leaves the existing simplification weight unchanged.
    """
    template = np.asarray(template_xyz)
    exterior = np.asarray(exterior, dtype=bool)
    if template.ndim != 2 or template.shape[1] != 3 or exterior.shape != (len(template),):
        raise ValueError("Expected template XYZ and one exterior flag per vertex")
    x, y, z = template.T
    chin = (y > 0.185) & (y < 0.2175) & (z > 0.115) & exterior
    locked = chin & (abs(x) < 0.010)
    priority = np.zeros(len(template))
    priority[chin & (abs(x) < 0.022)] = 3.6
    # Jaw opening changes normals fastest along the submental crease.
    crease = (y < 0.19) & (y > 0.172) & (abs(x) < 0.034) & (z > 0.068) & (z < 0.092) & exterior
    priority[crease] = 1.7
    # The mandibular body climbs from the chin to the angle below the
    # pinna. Leave the cheek, molars and the posterior neck independent.
    ramp = np.interp(abs(x), [0.016, 0.040, 0.056, 0.068], [0.194, 0.199, 0.213, 0.235])
    jaw = exterior & (abs(x) < 0.071) & (z > 0.050) & (z < 0.142)
    jaw &= (y > ramp - 0.014) & (y < ramp + 0.018)
    jaw &= z < 0.146 - 0.63 * abs(x)
    priority[jaw] = np.maximum(priority[jaw], 2.7)
    return locked, priority


def _condition_lid_motion(xyz, faces, fixed, motion):
    """Keep the altitude of thin orbital triangles through compound lid motion.

    A long diagonal from reduction can put three mobile samples almost on
    a line. Project their displacements onto a linear field along the long
    edge, with minimum change to the free samples. Leave all four attached
    lid strips and the neutral surface alone.
    """
    p = xyz[faces]
    edge = np.roll(p, -1, axis=1) - p
    length2 = (edge * edge).sum(2)
    area2 = np.linalg.norm(np.cross(edge[:, 0], edge[:, 1]), axis=1)
    thin = area2 < length2.max(1) / 20
    channels = [i for i, name in enumerate(CHANNELS) if name.startswith(("eye", "cheekSquint"))]
    for face, k in zip(faces[thin], length2[thin].argmax(1), strict=True):
        ids = np.roll(face, -k)
        a, b, c = xyz[ids]
        t = np.dot(c - a, b - a) / np.dot(b - a, b - a)
        weights = np.array([1 - t, t, -1.0])
        free = weights * ~fixed[ids]
        if free @ free < 1e-6:
            continue
        selection = np.ix_(channels, ids)
        error = weights @ motion[selection]
        motion[selection] -= (free / (free @ free))[None, :, None] * error[:, None, :]


def skin_part(h, p, delta, count=None, *, reduction=None):
    src, uv, f = split_uv(h, skin_mask(h))
    g = h.g
    eye, crest, lip = feature_loops(h)
    x, y, z = h.xyz.T
    lock = g["upper_lip"] | g["lower_lip"] | g["ears"] | (g["nose_region"] & (y < 0.270))
    pocket, rim = nostril_pockets(h)
    lock[rim] = True
    glr = h.landmarks
    lock[glr[(g["hockey_mask"] | pocket)[glr]]] = True
    lids = np.zeros(len(p), bool)
    for loop in (eye, crest, *lash_loops(h)):
        lids[loop] = lids[h.mirror[loop]] = True
    lock |= lids
    # The medial canthal fold turns back just nasal to the wet edge. Keep
    # its pivot or a decimated diagonal bridges the fold on a deep blink.
    canthus = h.xyz[eye[0, 0]] + [-0.002, 0, 0.001]
    pivot = np.linalg.norm(h.xyz - canthus, axis=1).argmin()
    lock[pivot] = lock[h.mirror[pivot]] = True
    lock[lip] = True
    # Keep the short turns into the philtrum and chin on either side of
    # the midline. A chord across these rows hardens the profile and makes
    # the lower lip cast a straight shadow at high magnification.
    lock |= (y > 0.241) & (y < 0.245) & (abs(x) < 0.0055) & (z > 0.125) & g["skin_exterior"]
    # Preserve the entire first skin ring below the vermilion. The
    # central and lateral bands travel differently during an open vowel.
    adjacent = h.faces[g["lower_lip"][h.faces].any(1)].ravel()
    below = (y < 0.227) & (z > 0.112) & g["skin_exterior"]
    lock[adjacent[below[adjacent]]] = True
    # Retain the visible nasolabial arc and lid folds. The posterior cranium
    # is almost completely covered, and the mouth sock is never lit directly.
    importance = np.ones(len(p))
    importance[g["hockey_mask"]] = 3
    importance[(z < 0.085) & ~g["hockey_mask"]] = 0.6
    importance[(y > 0.355) | (z < 0)] = 0.25
    importance[g["mouth_sock"]] = 0.32
    orbit = g["left_orbital_region"] | g["right_orbital_region"]
    importance[orbit] = 7
    importance[g["nose_region"]] = 5
    jaw_lock, jaw_priority = jaw_silhouette_constraints(h.xyz, g["skin_exterior"])
    lock |= jaw_lock
    # Retain the tiny turning triangles where the two lip margins meet.
    # A low quadric cost here permits a long sliver across the commissure,
    # leaving a dark notch even in an otherwise well-separated smile.
    lock |= (abs(x) > 0.019) & (abs(x) < 0.033) & (y > 0.225) & (y < 0.239) & (z > 0.113) & g["skin_exterior"]
    importance = np.maximum(jaw_priority, importance)
    crease = np.abs(abs(x) - (0.017 + (0.262 - y) * 0.43))
    importance[(crease < 0.005) & (y > 0.226) & (y < 0.264) & (z > 0.109)] = 8
    if count is not None:
        edge_limit = np.where(jaw_priority[src] > 0, 11.0, np.inf)
        # nose_region stops at the rim. Long diagonals across the unlocked
        # return otherwise replace its concavity with a front-lit shelf.
        edge_limit[pocket[src]] = 4.0
        basis = p if reduction is None else reduction
        keep, f = simplify(basis[src], f, uv, lock[src], importance[src], count, edge_limit_mm=edge_limit)
        src, uv = src[keep], uv[keep]
    # Average over incident triangles before UV duplication, including the
    # triangles transferred to Body_Bust. Duplicates share identical normals.
    full = face_normals(h, p)
    reduced = normals(p, src[f])
    if reduction is not None:
        # A moving lid shares some incident faces with the fixed brow.
        # Use the registered tangent there to retain the groom's rest arc.
        brow = g["left_brow_region"] | g["right_brow_region"]
        full[brow] = face_normals(h, reduction)[brow]
        reduced[brow] = normals(reduction, src[f])[brow]
    mid = smooth(0.026, 0.009, abs(x)) * smooth(0.300, 0.314, y) * smooth(0.072, 0.092, z)
    trust = 1 - np.maximum(mid, concha_weight(*(h.xyz * 1000).T) * g["ears"])
    trust[g["upper_lip"] | g["lower_lip"]] = 0
    n = unit(mix(full[src], reduced[src], 0.18 * trust[src, None]))
    n[h.xyz[src, 1] < 0.184] = full[src[h.xyz[src, 1] < 0.184]]
    motion = delta[:, src]
    if count is not None:
        mobile = orbit & ~(g["left_brow_region"] | g["right_brow_region"] | g["nose_region"])
        _condition_lid_motion(p[src], f[mobile[src[f]].all(1)], lids[src], motion)
    return Part("Head", "Skin", p[src], f, uv, n, skin_weights(h, src), motion, source=src)


def eye_parts(h, p, frame):
    for side, initial in (("left", "L"), ("right", "R")):
        for k, label in (("eye_interiors", "Interior"), ("eye_exteriors", "Cornea")):
            # Preserve the entire iris and sclera. Omit only the posterior
            # cap of the transparent shell, buried behind the orbit.
            keep = h.g[k] & h.g[side + "_eye"]
            if label == "Cornea":
                keep &= h.xyz[:, 2] > 0.095
            src, uv, f = split_uv(h, keep[h.faces].all(1))
            name = "Eye_" + label + "_" + initial
            n = normals(p, src[f])[src]
            if label == "Interior":
                # The pupil looks straight ahead despite the cant of the
                # limbus. Ease its optical tangent toward the visual axis
                # without rotating the globe or sliding the limbal UVs.
                r = np.linalg.norm(uv - IRIS_UV_CENTER, axis=1) / IRIS_UV_RADIUS
                slope = n[r.argmin()] @ frame.rotation[0]
                n = unit(n - 0.62 * slope * smooth(0.88, 0.32, r[:, None]) * frame.rotation[0])
            yield Part(name, name, p[src], f, uv, n, {side + "Eye": 1.0}, source=src)


def articulate_lips(h, skin, frame):
    """Calibrate oral action units in the frontal bind frame, in millimeters."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    lip = anchors(skin, feature_loops(h)[2])
    p = frame.local(skin.xyz) * 1000
    d = skin.morph.astype(float) @ frame.rotation.T * 1000
    # Keep the two boundaries independent even though they share their
    # location at rest. Distances through the air would collapse the aperture.
    edges = np.vstack([skin.faces[:, [k, (k + 1) % 3]] for k in range(3)])
    i, j = np.unique(np.sort(edges, axis=1), axis=0).T
    graph = csr_matrix((np.linalg.norm(p[i] - p[j], axis=1), (i, j)), shape=(len(p),) * 2)
    distance = dijkstra(graph, directed=False, indices=lip.ravel(), limit=28)
    near = distance.min(0)
    zone = np.flatnonzero(near < 27)
    dist = distance[:, zone]
    influence = np.exp(-0.5 * (dist / 4.7) ** 2) / dist.clip(0.15)
    influence /= influence.sum(0).clip(1e-20)
    influence *= smooth(27, 2, near[zone])
    x = p[lip[0], 0] - p[lip[0, 14:16], 0].mean()
    # Leave the commissures together. The full jaw aperture includes a
    # little upper lip lift so that the incisors show on open vowels.
    jaw = CHANNELS.index("jawOpen")
    funnel = CHANNELS.index("mouthFunnel")
    pucker = CHANNELS.index("mouthPucker")
    d[jaw] *= 0.825
    for side in ("Left", "Right"):
        d[CHANNELS.index("mouthSmile" + side)] *= 0.82
    target = d[:, lip].copy()
    target[jaw, 0, :, 1] += 2.78 * smooth(22.4, 4, abs(x))
    for i, strength, narrow in ((funnel, 0.80, 0.177), (pucker, 0.79, 0.115)):
        target[i, :, :, 0] -= narrow * x
        target[i, :, :, 2] *= strength
        target[i, :, :, 1] *= 0.73
    # Pressors, a held smile, lip rolling and prosody must never pry the
    # wet edges apart when the audio requests a full labial closure.
    for i, name in enumerate(CHANNELS):
        if not name.startswith(_OPENING_ACTIONS):
            target[i] = target[i].mean(0)
        else:
            # Resolve negative apertures at the commissures of asymmetric shapes.
            crossed = (target[i, 1, :, 1] - target[i, 0, :, 1]).clip(0) / 2
            target[i, 0, :, 1] += crossed
            target[i, 1, :, 1] -= crossed
    delta = (target - d[:, lip]).reshape(len(CHANNELS), -1, 3)
    d[:, zone] += np.einsum("nz,cnk->czk", influence, delta)
    d[:, lip] = target
    skin.morph = d * 0.001 @ frame.rotation


def mandible_motion(xyz, *, lining=False):
    """Common hinge for the lower incisors, gingiva and floor, in fitted millimeters."""
    d = np.zeros((len(CHANNELS), len(xyz), 3))
    pivot = np.array([0, -56.0, -78.0])
    for name, angle, shift in (
        # Incisors travel about 18 mm at full gape. The additional
        # aperture comes from the lips lifting and depressing.
        ("jawOpen", 0.180, [0, 0, -4.21 if lining else -3.41]),
        ("tongueOut", 0.177, [0, -0.45, -1.50]),
        ("jawForward", 0.033, [0, -0.2, 3.25]),
        ("jawLeft", 0.042, [3.1, -0.55, -1.25]),
        ("jawRight", 0.042, [-3.1, -0.55, -1.25]),
    ):
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        d[CHANNELS.index(name)] = (xyz - pivot) @ (rotation - np.eye(3)).T + shift
    return d


def dental_arch(h, p, upper, frame):
    """Loft a continuous scalloped gum, crown and incisal return in the fitted arch.

    Reducing each tooth independently used to leave triangular gaps at the
    incisal edges. Shared interproximal columns retain a rounded embrasure
    and give both rows a stable silhouette at speech distance.
    """
    side = "Upper" if upper else "Lower"
    sign = 1 if upper else -1
    lip = frame.local(p[feature_loops(h)[2]]) * 1000
    center = lip[:, 14:16].mean((0, 1))
    source = frame.local(p[h.g[side.lower() + "_teeth_and_gums"]]) * 1000
    front = source[:, 2].max() - (1.65 if upper else 2.20)
    # Tooth widths follow angular arc length. The lower incisors are
    # narrower, the upper lateral incisors slightly shorter than the centrals.
    knots = [0, 0.366, 0.674, 0.933, 1.151, 1.36] if upper else [0, 0.268, 0.55, 0.851, 1.11, 1.365]
    # Spend the extra crown columns on the visible incisors and canines.
    u = np.array(
        [
            j + t
            for j in range(10)
            for t in ([0, 0.2, 0.8] if j in (0, 1, 8, 9) else [0, 0.105, 0.33, 0.67, 0.895])
        ]
        + [10.0]
    )
    a = np.sign(u - 5) * np.interp(abs(u - 5), np.arange(6), knots)
    arch = (20.75, 29.25) if upper else (19.65, 26.05)
    x = arch[0] * np.sin(a)
    z = front - arch[1] * (1 - np.cos(a))
    outward = unit(np.column_stack((np.sin(a) / arch[0], np.cos(a) / arch[1])))
    edge = np.abs(2 * (u % 1) - 1)
    groove = edge**5
    height = np.interp(abs(u - 5), np.arange(5) + 0.5, [0, 0.72, 0.22, 1.15, 1.85])
    lateral = abs(u - 5)
    if upper:
        cut = center[1] - 1.56 + height + 0.12 * np.sin(u * 2.65)
        cut += (0.67 + 0.16 * smooth(1, 3, lateral)) * edge**3
        gum = cut
    else:
        # Keep the gingival attachment fixed. In three-quarter views the
        # rear premolar otherwise peeks over the near corner as a separate
        # bright point even with ample physical clearance. A continuous
        # incisal curve with shallow notches rolls back into buccal shadow.
        gum = center[1] - 3.05 - 0.47 * height - 1.04 * smooth(1, 3.35, lateral)
        gum += 0.12 * np.sin(u * 2.65) - (0.32 + 0.16 * smooth(1, 3, lateral)) * edge**3
        cut = center[1] - 3.17 - 0.23 * height - 1.20 * smooth(0.52, 3.45, lateral)
        cut += 0.034 * np.sin(u * 2.65) - 0.11 * edge**3 - 2.5 * smooth(2.5, 5, lateral)
    # From the root through the cervical ridge to a softly beveled edge
    # and then back up the lingual side. The gum line has its own UV band.
    rows = []
    bands = [0.01, 0.19, 0.36, 0.6, 0.78, 0.88, 0.99]
    profile = (
        (14.0, 2.35, 0.00),
        (9.3, 0.72, 0.08),
        (7.0, 0.24, 0.34),
        (3.3, 0.00, 0.68),
        (0.65, 0.16, 0.75),
        (0.00, 0.76, 0.69),
        (1.65, 2.52, 0.34),
    )
    for v, (rise, recess, flute) in zip(bands, profile, strict=True):
        depth = recess + flute * groove
        crest = mix(gum, cut, smooth(0.23, 0.725, v))
        y = crest + sign * (rise - smooth(5, 10, rise) * (0.94 * edge**2 + 0.55 * height))
        crown = np.stack((center[0] + x - depth * outward[:, 0], y, z - depth * outward[:, 1]), 1)
        if not upper and rise >= 9:
            # Return the root under the gum, above the moving floor.
            crown[:, 1:] += [4.5, -0.6] if rise == 14 else [1.52, -0.3]
        rows.append(crown)
    xyz = np.stack(rows).reshape(-1, 3)
    forward = np.tile(np.c_[outward[:, 0], np.zeros(len(a)), outward[:, 1]], (len(rows), 1))
    f = use_winding(xyz, grid_faces(len(rows), len(a)), forward)
    n = normals(xyz, f)
    uv = np.stack(np.meshgrid(0.01 + u * 0.098, bands), -1)
    d = np.zeros((len(CHANNELS), len(xyz), 3)) if upper else mandible_motion(xyz)
    return frame.original_part(
        Part(
            "Teeth_Gums_" + side,
            "Oral_Enamel",
            xyz * 0.001,
            f,
            uv.reshape(-1, 2),
            n,
            {"head": 1.0},
            (d * 0.001) @ frame.rotation,
        )
    )


def bind_mouth_floor(h, skin, frame):
    """Fit the floor below the gum returns and bind it to the common hinge."""
    sock = h.g["mouth_sock"][skin.source]
    (ring,) = boundaries(skin.faces[sock[skin.faces].all(1)])
    # The retained posterior palate has no labial action. In particular
    # the template funnel otherwise translates the pharyngeal wall by
    # more than 4 mm into the rear of the blade at full jaw excursion.
    for i, name in enumerate(CHANNELS):
        if not name.startswith("jaw") and name != "tongueOut":
            skin.morph[i, sock] = 0
    # Follow the pinned GNM boundary past the two sides of the palate UV cut.
    require(
        len(ring) == 68
        and skin.source[ring[0]] == 5726
        and np.array_equal(skin.source[ring[17:21]], skin.source[ring[25:21:-1]]),
        "Unexpected palate seam or orientation",
    )
    rear = ring[np.r_[0:18, 26:68]]
    floor = rear[37:58]
    p = frame.local(skin.xyz[floor]) * 1000
    w = smooth(32, 22, abs(p[:, 0]))
    p[:, 1] = mix(p[:, 1], -87.5 + 0.6 * (p[:, 0] / 22) ** 2, w)
    skin.xyz[floor] = frame.original(p * 0.001)
    motion = mandible_motion(p, lining=True)
    # Blend the common hinge into the remaining posterior deformation.
    skin.morph[:, floor] = mix(skin.morph[:, floor], motion @ frame.rotation * 0.001, w[:, None])
    return rear


def stitch_rings(a, b, landmarks):
    """Join unequal loops, matching the two commissures and the sagittal plane."""
    u, v = np.asarray(landmarks).T
    phase = np.interp(np.arange(len(b) + 1), v, u)
    i = j = 0
    tri = []
    while i < len(a) or j < len(b):
        front, back = a[i % len(a)], b[j % len(b)]
        if j >= len(b) or (i < len(a) and i + 1 <= phase[j + 1]):
            i += 1
            tri.append((front, a[i % len(a)], back))
        else:
            j += 1
            tri.append((front, b[j % len(b)], back))
    return tri


def line_mouth(h, skin, rear, frame, p, bindings):
    """Loft a continuous mucosal wall from the wet edge around both dental arches."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    lip = anchors(skin, feature_loops(h)[2])
    edge = np.r_[lip[0, :-1], lip[1, :0:-1]]
    require(len(edge) == 58 and len(np.unique(edge)) == 58, "Unexpected mouth perimeter")
    i = np.arange(len(edge))
    k = np.minimum(i % 29, 29 - i % 29)
    side = np.where((i < 15) | (i >= 44), 1.0, -1.0)
    # Section from each corner to the center, fitted in millimeters just
    # beyond the gingival ridge. A soft fold carries the moving lower lip.
    x = np.interp(
        k, np.arange(15), [26.6, 26.4, 26.0, 25.1, 24.0, 22.7, 21, 19.1, 17.2, 15.2, 13, 10.2, 7.5, 4.6, 1.6]
    )
    y = np.where(
        i < 29,
        np.interp(k, np.arange(8), [-69.9, -66.1, -62.8, -59.7, -57.2, -55.6, -54.1, -53.5]),
        np.interp(k, np.arange(8), [-70, -73.5, -76.5, -79.2, -81.5, -83.3, -85, -86.7]),
    )
    z = np.where(i < 29, 33.88 - 0.033 * x**2, 30.8 - 0.034 * x**2)
    z = np.where(k < 4, np.interp(k, np.arange(4), [12, 11, 11, 11.6]), z)
    ring = np.stack((side * x, y, z), -1)
    lower = smooth(-58, -78, y)[:, None]
    motion = mandible_motion(ring, lining=True) * lower
    # At the canines the edge of the vestibule follows the lower arch
    # more closely than the flexible pocket beneath the lower incisors.
    canine = smooth(-66, -84, y) * smooth(25, 19, x) * smooth(7, 14, x)
    maxilla = smooth(-60, -55, y) * smooth(7, 14, x) * smooth(23, 19, x)
    for key in ("jawOpen", "tongueOut"):
        motion[CHANNELS.index(key)] += lower * [0, 0.7, -2.1]
        motion[CHANNELS.index(key), :, 2] += 1.72 * canine - 0.37 * maxilla
    ring[:, 2] -= 0.90 * smooth(7, 25, x)
    ring[:, 0] *= 1 - 0.040 * smooth(18, 26, x)
    # Follow the retraction of the commissure at the outer buccal fold.
    fold = smooth(17, 25, abs(ring[:, 0])) * smooth(-90, -65, y)
    for suffix, sign in (("Left", 1), ("Right", -1)):
        motion[CHANNELS.index("mouthSmile" + suffix)] = (3.1 * (side == sign) * fold)[:, None] * [
            0.25 * sign,
            -0.25,
            -1.0,
        ]
    wet = i + len(skin.xyz)
    inner = wet + len(i)
    seams = [
        (0, 0),
        (5, 7),
        (6, 9),
        (14.5, 17),
        (23, 25),
        (24, 27),
        (29, 34),
        (34, 37),
        (43.5, 47),
        (53, 57),
        (58, 60),
    ]
    faces = stitch_rings(wet, inner, [(0, 0), (58, 58)]) + stitch_rings(inner, rear, seams)
    # Use a dedicated interior chart and copy the exact rest and animated
    # coordinates at its join. No filtering of skin pigment into the throat.
    phase = i * (2 * np.pi / len(i))
    uv = np.c_[np.cos(phase), np.sin(phase)]
    uv = [0.927, 0.034] + np.vstack((uv * [0.036, 0.012], uv * [0.021, 0.007]))
    xyz = frame.original(ring * 0.001)
    # Transfer distinct source labels from the replaced strip. The new
    # ring has its own normals, unlike actual coincident UV duplicates.
    removed = np.setdiff1d(np.flatnonzero(h.g["mouth_sock"]), skin.source)
    idx, match = linear_sum_assignment(cdist(xyz, p[removed]))
    require(np.array_equal(idx, i), "Incomplete mucosal correspondence")
    skin.xyz = np.vstack((skin.xyz, skin.xyz[edge], xyz))
    skin.morph = np.concatenate((skin.morph, skin.morph[:, edge], motion @ frame.rotation * 0.001), 1)
    skin.uv = np.vstack((skin.uv, uv))
    skin.faces = np.vstack((skin.faces, faces))
    skin.source = np.r_[skin.source, skin.source[edge], removed[match]]
    for bone, weights in skin.weights.items():
        skin.weights[bone] = np.r_[weights, weights[edge], np.full(len(i), float(bone == "head"))]
    n = normals(skin.xyz, skin.faces)[inner]
    # Soft, recessed tissue. Keep the wet seam smooth on the exterior and
    # suppress grazing highlights from sharp changes in the back wall.
    skin.normal = np.vstack((skin.normal, skin.normal[edge], n))
    inside = h.g["mouth_sock"][skin.source]
    # A small residual GNM neck weight on the floor would open the
    # lingual attachment during a nod even with perfectly equal deltas.
    for bone, weights in skin.weights.items():
        weights[inside] = float(bone == "head")
    front = np.array([0, -0.20, 1.0]) @ frame.rotation
    skin.normal[inside] = unit(mix(skin.normal[inside], front, 0.78))
    bindings["Mucosa"] = {"lip": edge, "wet": wet, "inner": inner, "rear": rear, "faces": np.asarray(faces)}


def floor_tongue(h, skin, frame, bindings):
    """Bind the whole lingual root to the moving oral floor, not a rigid pivot."""
    floor = h.g["mouth_sock"][skin.source]
    ring = boundaries(skin.faces[floor[skin.faces].all(1)])[0]
    q = frame.local(skin.xyz[ring]) * 1000
    root = ring[(abs(q[:, 0]) < 17) & (q[:, 1] < -78) & (q[:, 2] > -3)]
    require(len(root) == 7, "Unexpected lingual attachment arc")
    ids = np.column_stack((root[:-1], root[1:])).repeat(2, axis=0)
    ids = np.vstack((ids, ids[-1]))
    w = np.tile([[1.0, 0.0], [0.5, 0.5]], (6, 1))
    w = np.vstack((w, [0.0, 1.0]))
    origin = bary(skin.xyz[ids], w)
    support = bary(skin.morph[:, ids], w)
    floor_mm = frame.local(origin) * 1000
    # The sagittal section folds over the blade and down to the frenulum.
    # Give the dorsum a central furrow and smoothly taper the lateral edges.
    section = np.array(
        [
            # y, z, half width, forward extension, vertical travel during tongueOut
            [-82, 3, 16, 0, 0],
            [-79, 2, 15.5, 1, -9],
            [-76, -5, 15.2, 3, -9],
            [-71, -10, 15, 7, -8],
            [-66, -9, 14.9, 11, -8],
            [-64.5, -5, 14.6, 14, -9],
            [-65, 0, 14.2, 18, -10],
            [-66.2, 5, 13.6, 22, -11],
            [-67.9, 9, 12.3, 27, -11],
            [-69.2, 12.6, 10.7, 31, -11],
            [-70.6, 14.8, 9.1, 32, -11],
            [-72.4, 15.2, 8.2, 32, -11],
            [-74.3, 13.3, 8.2, 29, -11],
            [-76.4, 10.5, 9.4, 23, -11],
            [-80.0, 6, 12, 9, -10],
        ]
    )
    y, z, width, extension, dy = section[:, :, None].transpose(1, 0, 2)
    u = np.linspace(-1, 1, len(origin))[None]
    t = np.linspace(0, 1, len(section))[:, None]
    top = smooth(0.17, 0.38, t) * smooth(0.91, 0.6, t)
    blade = smooth(0.36, 0.7, t)
    x = width * u
    y = y - top * (2.0 * u**2 + 2.2 * u**6 + 0.61 * np.exp(-((u / 0.135) ** 2)))
    z = z - (1.8 + 3.6 * blade) * u**2
    pos = np.stack((x, y, z), -1)
    pos[0] = floor_mm
    tip = pos.copy()
    tip[..., 0] *= 1 - 0.20 * blade
    tip[..., 1] += dy + 1.0 * blade
    tip[..., 2] += extension
    follow = smooth(0, 0.38, t)[..., None]
    d = np.broadcast_to(support[:, None], (52, *pos.shape)).copy()
    for key, target in (
        ("jawOpen", np.stack((0 * x, -14.6 - 4.2 * blade + 0 * x, -8.7 + 0 * x), -1)),
        ("tongueOut", tip - pos),
    ):
        i = CHANNELS.index(key)
        d[i] = mix(d[i], target * 0.001 @ frame.rotation, follow)
    # Stitch two blade intervals to each floor edge without a T-junction.
    keep = np.r_[0:13:2, 13 : pos.shape[0] * 13]
    xyz = pos.reshape(-1, 3)[keep]
    j = np.arange(6)
    first = 7 + 2 * j
    f = np.vstack(
        (
            np.column_stack((j, first + 1, first)),
            np.column_stack((j, j + 1, first + 1)),
            np.column_stack((j + 1, first + 2, first + 1)),
            grid_faces(len(section) - 1, len(origin)) + 7,
        )
    )
    # Orient using the dorsum. The floor turns through more than 180
    # degrees and the larger return faces would flip a whole-mesh vote.
    dorsal = np.zeros_like(xyz)
    dorsal[7 + 3 * len(origin) : 7 + 9 * len(origin), 1] = 1
    f = use_winding(xyz, f, dorsal)
    uv = np.stack(np.broadcast_arrays(0.5 + 0.485 * u, 0.01 + 0.98 * t), -1)
    bindings["Tongue"] = {"idx": root}
    return frame.original_part(
        Part(
            "Tongue",
            "Oral_Tongue",
            xyz * 0.001,
            f,
            uv.reshape(-1, 2)[keep],
            normals(xyz, f),
            {"head": 1.0},
            d.reshape(52, -1, 3)[:, keep],
        )
    )


def solve_oral_clearance(h, skin, arches, tongue, frame):
    """Reserve a support plane outside the moving dentition for every lip face.

    For each triangle choose a separating direction with positive forward
    component. Translation along the outward lip radius then improves all
    its constraints. The sum of the inward excursions bounds every linear
    mix inside the speech envelope, including poses between sampled frames.
    Never move neutral landmarks or change the vertical aperture.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    p = frame.local(skin.xyz) * 1000
    d = skin.morph @ frame.rotation.T * 1000
    lip = anchors(skin, feature_loops(h)[2])
    faces = lip_faces(h, skin)
    ids, local = np.unique(faces, return_inverse=True)
    local = local.reshape(faces.shape)
    radial = unit(np.column_stack((p[:, 0] * 0.045, np.zeros(len(p)), np.ones(len(p)))))
    az, el = np.meshgrid(np.arange(-76, 77, 4), np.arange(-68, 69, 4))
    planes = polar(az.ravel(), el.ravel())
    planes = planes[planes[:, 2] > 0.32]
    slope = radial[ids] @ planes.T
    correction = np.zeros(d.shape[:2])
    reserve = 1.16
    # Jaw, opposing smiles, lip elevation and depression can all coexist.
    # Round and press controls compete for the same lip tissue. Also solve
    # every isolated action at its entire unit excursion.
    limits = np.array(
        [
            1.0
            if k.startswith(("jawOpen", "mouthSmile", "mouthLowerDown", "mouthUpperUp"))
            else 0.85
            if k in ("mouthFunnel", "mouthPucker")
            else 0.0
            if k.startswith("jaw") or k == "tongueOut"
            else 0.08
            for k in CHANNELS
        ]
    )
    for actor in (*arches, tongue):
        q = frame.local(actor.xyz) * 1000
        move = actor.morph @ frame.rotation.T * 1000
        support = (q @ planes.T).max(0)
        room = p[ids] @ planes.T - support - reserve

        # For a linearly moving triangle the support along any fixed axis
        # is convex, hence bounded above by the chord between endpoints.
        def inward(i, q=q, move=move, support=support):
            change = (q + move[i]) @ planes.T if move[i].any() else None
            drift = change.max(0) - support if change is not None else 0.0
            return np.maximum(0, drift - d[i, ids] @ planes.T)

        single, joint = np.zeros_like(room), np.zeros_like(room)
        for i, key in enumerate(CHANNELS):
            # The extended blade travels through the open aperture. It is
            # checked against the complete rolled rim in the tongue sweep.
            if key == "tongueOut" and actor is tongue:
                continue
            loss = inward(i)
            single = np.maximum(single, loss)
            joint += loss * limits[i]
        loss = np.maximum(single, joint)
        deficit = np.where((room >= 0) & (slope > 0.25), (loss - room) / slope.clip(0.25), np.inf)
        cost = deficit[local].max(1)
        axis = cost.argmin(1)
        require(np.isfinite(cost.min(1)).all(), "Cannot separate the resting lips from " + actor.name)
        pair = local, axis[:, None]
        share = np.maximum(0, 1 - room[pair] / loss[pair].clip(1e-12)) / slope[pair]
        for i, key in enumerate(CHANNELS):
            if key == "tongueOut" and actor is tongue:
                continue
            np.maximum.at(correction[i], faces, inward(i)[pair] * share)

    # Extend the correction a short geodesic distance into each fold. The
    # upper and lower margins remain separate, with matched press targets.
    edges = np.vstack([skin.faces[:, [k, (k + 1) % 3]] for k in range(3)])
    i, j = np.unique(np.sort(edges, axis=1), axis=0).T
    graph = csr_matrix((np.linalg.norm(p[i] - p[j], axis=1), (i, j)), shape=(len(p),) * 2)
    distances = dijkstra(graph, directed=False, indices=ids, limit=16)
    region = np.flatnonzero(distances.min(0) < 16)
    for i, key in enumerate(CHANNELS):
        if not correction[i].any():
            continue
        shift = correction[i]
        paired = not key.startswith(_OPENING_ACTIONS)
        if paired:
            # The shared edge must be part of the support field before
            # dilation. Copying the larger shift only at the end can turn
            # an adjacent 0.8 mm fold inside out during a broad smile.
            shift[lip] = shift[lip].max(0)
        span = distances[:, region]
        fade = 0.12 * span + 0.26 * np.maximum(0, span - 3.0)
        shift[region] = np.maximum(0, (shift[ids, None] - fade).max(0))
        if paired:
            shift[lip] = shift[lip].max(0)
    extra = correction[..., None] * radial[None]
    # Preserve tissue thickness over the labiomental fold. The generic
    # jaw plus smile retracts the mentum through the fitted oral floor.
    # Keep the wet edge and the entire resting surface fixed.
    x, y, z = p.T
    face = ~h.g["mouth_sock"][skin.source]
    face[lip] = False
    chin = smooth(-71, -86, y) * smooth(-126, -104, y) * smooth(32, 14, abs(x)) * smooth(4, 29, z) * face
    extra[CHANNELS.index("jawOpen"), :, 2] += 3.0 * chin
    extra[CHANNELS.index("tongueOut"), :, 2] += 2.45 * chin
    fold = smooth(-68, -78, y) * smooth(-119, -92, y) * smooth(36, 16, abs(x)) * smooth(3, 26, z) * face
    for suffix, sign in (("Left", 1), ("Right", -1)):
        w = 1.9 * fold * smooth(-14, 14, x * sign)
        extra[CHANNELS.index("mouthSmile" + suffix)] += np.c_[0.015 * x * w, -0.2 * w, w]
    cheek = smooth(20, 30, abs(x)) * smooth(56, 39, abs(x)) * smooth(1, 12, z)
    cheek *= smooth(-98, -76, y) * smooth(-37, -68, y) * face
    # The moving commissure narrows by over 14 mm with a simultaneous
    # full funnel and pucker. Maintain buccal thickness over the vestibule
    # in that combination without altering the deliberately closed rim.
    for name in ("mouthFunnel", "mouthPucker"):
        extra[CHANNELS.index(name)] += 1.42 * np.c_[cheek * np.sign(x), np.zeros_like(x), 0.24 * cheek]
    skin.morph += extra @ frame.rotation * 0.001
    print("Oral support planes", len(faces), "max correction (mm)", correction.max())


def bound_to_surface(part, where, cam):
    """Find barycentric hit on the visible triangular surface at each pixel."""
    coords = cam.project(part.xyz)[part.faces]
    z = cam.camera(part.xyz)[:, 2]
    a, b, c = coords.transpose(1, 0, 2)
    inv = np.linalg.pinv(np.stack((b - a, c - a), axis=2))
    indices, weights = [], []
    for sample_xy in where:
        ab = np.einsum("nij,nj->ni", inv, sample_xy - a)
        w = np.column_stack((1 - ab.sum(1), ab))
        valid = (w >= -1e-6).all(1)
        if not valid.any():
            raise ValueError("Brow anchor outside head")
        ray = w if isinstance(cam, OrthographicCamera) else w / z[part.faces]
        i = np.argmin(np.where(valid, cam.depths(z[part.faces], w), np.inf))
        indices.append(part.faces[i])
        weights.append(ray[i] / ray[i].sum())
    return np.asarray(indices), np.asarray(weights)


def tear_line(h, skin, bindings):
    ring, crest, _ = feature_loops(h)
    strips, tris, maps, ns, ds = [], [], [], [], []
    supports = []
    for side in range(2):
        ids = np.column_stack((ring[1], crest[1]))
        ids = anchors(skin, h.mirror[ids] if side else ids)
        supports.append(ids)
        weights = np.array([0.78, 0.22])
        root = bary(skin.xyz[ids], weights)
        follow = bary(skin.morph[:, ids], weights)
        n = unit(bary(skin.normal[ids], weights) + [0, 0.2, 0.95])
        u = np.linspace(0, 1, len(root))
        pole = 0.00036 * smooth(0, 0.30, u) * smooth(1, 0.88, u)
        # A curved fluid bridge rises from the moving lid toward the globe.
        # Three samples of a circular section with analytical normals preserve
        # a fine highlight which tapers into the medial tear lake.
        along = unit(np.gradient(root, axis=0))
        up = np.broadcast_to([0.0, 1.0, -0.34], root.shape)
        up = unit(up - along * (up * along).sum(1, keepdims=True))
        front = unit(np.cross(along, up))
        front *= np.where(front[:, 2:] < 0, -1, 1)
        angle = np.linspace(-0.79, 0.79, 3)[None, :, None]
        radius = np.maximum(pole, 0.00006)[:, None, None] / (2 * np.sin(0.79))
        offset = radius * (
            (np.sin(angle) + np.sin(0.79)) * up[:, None] + (np.cos(0.79) - np.cos(angle)) * front[:, None]
        )
        pos = (root[:, None] + 0.00012 * n[:, None] + offset).reshape(-1, 3)
        normal = (np.cos(angle) * front[:, None] - np.sin(angle) * up[:, None]).reshape(-1, 3)
        faces = use_winding(pos, grid_faces(len(root), 3), normal)
        tris.append(faces + sum(map(len, strips)))
        strips.append(pos)
        ns.append(normal)
        displacements = np.repeat(follow, 3, axis=1)
        blink = CHANNELS.index("eyeBlinkLeft" if not side else "eyeBlinkRight")
        displacements[blink] -= offset.reshape(-1, 3)
        ds.append(displacements)
        # The shared eye material adds a UV-dependent slope designed for
        # a flat strip. The physical meniscus already has a 90 degree arc.
        # Reserve the middle fifth of V for a residual of at most 7.1
        # degrees per edge while retaining the subpixel roughness filter.
        maps.append(np.column_stack((np.repeat(u, 3), np.tile([0.4, 0.5, 0.6], len(u)))))
    bindings["Eye_TearLine"] = {
        "idx": np.repeat(np.vstack(supports), 3, axis=0),
        "weights": np.tile([0.78, 0.22], (sum(map(len, strips)), 1)),
    }
    return Part(
        "Eye_TearLine",
        "Eye_TearLine",
        np.vstack(strips),
        np.vstack(tris),
        np.vstack(maps),
        np.vstack(ns),
        {"head": 1.0},
        np.concatenate(ds, axis=1),
    )


def brow_positions(cam, side, count):
    from scipy.interpolate import CubicSpline

    # The faint undertone remains on the skin. Trace the natural rise, arch
    # and narrow tail from the lower edge of the reference brows in pixels.
    knots = np.array(
        [[434, 396], [454, 389], [478, 377], [506, 368], [531, 363], [551, 364], [570, 370], [588, 381]],
        float,
    )
    if side == "R":
        knots[:, 0] = 760 - knots[:, 0]
        knots[:, 1] += [1, -1, -2, 0, 1, 1, 0, 1]
    t = np.linspace(0, 1, count)
    u = np.linspace(0, 1, len(knots))
    return CubicSpline(u, knots, bc_type="natural")(t)


def fiber_parts(h, skin, cams, bindings):
    """Two lower lash rows, curled upper fans and feathered brow follicles.

    Each root edge is independently projected onto its support. Deltas use
    the same barycentric coordinates, including asymmetric winks and brow
    motion. The free end of the upper lashes also pitches down during blink.
    """
    _, third = lash_loops(h)
    rng = np.random.default_rng(79021)
    for side, sign in (("L", 1), ("R", -1)):
        for name, count, rows in (("Eyelash_Upper", 16, 7), ("Eyelash_Lower", 12, 4), ("Eyebrow", 15, 4)):
            upper, brow = name.endswith("Upper"), name == "Eyebrow"
            u = np.linspace(0, 1, count)
            if brow:
                xy = brow_positions(cams[0], side, count)
                idx, weights = brow_support(skin, xy, side, cams[0])
            else:
                row = third[0] if upper else third[1]
                row = anchors(skin, row if sign == 1 else h.mirror[row])
                # The nasal third of the lower lid is almost bare. Divide
                # the wider central intervals instead of extending the fan
                # all the way to the tear duct.
                j = np.arange(5, 19) if upper else np.arange(7, 19)
                weights = np.tile([[1.0, 0.0], [0.0, 1.0]], (count, 1))
                for k in (5, 8) if upper else ():
                    j = np.insert(j, k, j[k])
                    weights[2 * k + 1 : 2 * k + 3] = 0.5
                idx = np.repeat(np.column_stack((row[j], row[j + 1])), 2, axis=0)
            root = bary(skin.xyz[idx], weights).reshape(count, 2, 3)
            dn = bary(skin.morph[:, idx], weights).reshape(52, count, 2, 3)
            norm = unit(bary(skin.normal[idx], weights)).reshape(count, 2, 3)
            t = np.linspace(0, 1, rows)[None, :, None]
            a = u[:, None, None]
            spread = (0.7 + 0.3 * np.sin(np.pi * u))[:, None, None]
            variation = rng.uniform(0.87, 1.12, (count, 1, 1))
            if brow:
                # Shorten the first interval to clear the moving glabella
                # while keeping the whole root edge glued to one triangle.
                t = np.array([0, 0.13, 0.53, 1])[None, :, None]
                tail = smooth(0.64, 1, a)
                along = 0.0017 + 0.0041 * smooth(0.0, 0.74, a) - 0.00125 * tail
                up = 0.0046 * (1 - 0.78 * a) - 0.0028 * tail
                # The outer ridge turns away steeply. Measure the sweep
                # along the skin so a 5 mm arc stays 5 mm at the temples.
                foreshorten = np.clip(norm.mean(1) @ -cams[0].R[2], 0.24, 1)
                x = sign * along * t**1.16 * variation * foreshorten[:, None, None]
                y = t * up * variation + 0.00030 * np.sin(np.pi * t)
                z = np.zeros_like(x)
            else:
                length = (0.00825 if upper else 0.00425) * spread * variation
                if upper:
                    length *= 0.37 + 0.63 * smooth(0, 0.40, a)
                else:
                    length *= (0.40 + 0.60 * smooth(0, 0.39, a)) * (1 - 0.26 * smooth(0.81, 1, a))
                sweep = a - 0.29 + rng.uniform(-0.085, 0.085, a.shape)
                x = sign * length * (1.03 if upper else 0.94) * sweep * t**1.17
                if upper:
                    # Leave the lid forward, then curl up and slightly back.
                    wing = smooth(0.55, 1.0, a)
                    pitch = 0.24 + 0.74 * smooth(0.48, 0.04, a) - 0.26 * wing
                    y = length * (pitch * t * (1 - t) ** 2 + (1.0 - 0.36 * wing) * t**2 - 0.235 * t**3)
                    z = length * (1.38 * t - 0.65 * t**2 - 0.105 * t**3)
                    # The short medial fans lie under the projecting inner
                    # brow. Pitch their curl forward through inward gaze.
                    z += length * 0.23 * t**2 * smooth(0.50, 0.11, a)
                else:
                    y = -length * (0.44 * t + 0.37 * t**2)
                    z = length * (1.14 * t - 0.45 * t**2)
                    z += 0.00085 * (1 - smooth(0, 0.35, a)) * t
            offset = np.concatenate([x, y, z], axis=2)
            base = root[:, None] + offset[:, :, None, :]
            if brow:
                # Sample every row directly on the fitted ridge. A single
                # tangent plane at the follicle bridges over the convex arch.
                xy = cams[0].project(base[:, 1:].reshape(-1, 3))
                support, coeff = bound_to_surface(skin, xy, cams[0])
                ridge = bary(skin.xyz[support], coeff).reshape(count, rows - 1, 2, 3)
                # Keep the projection on its support when the ridge flexes.
                lift = 0.00073 * (1 - (1 - t[:, 1:]) ** 13) + 0.00012 * np.sin(np.pi * t[:, 1:])
                outward = unit(bary(skin.normal[support], coeff)).reshape(ridge.shape)
                base[:, 1:] = ridge + unit(outward - 0.4 * cams[0].R[2]) * lift[:, :, None]
            morph = np.repeat(dn[:, :, None], rows, axis=2)
            if brow:
                morph[:, :, 1:] = bary(skin.morph[:, support], coeff).reshape(52, *ridge.shape)
            if upper:
                blink = CHANNELS.index("eyeBlink" + ("Left" if side == "L" else "Right"))
                # Lash root stays on the rim, the distal arc follows lid roll.
                drape = 0.64 + 0.075 * np.sin(5 * np.pi * a)
                morph[blink, :, :, :, 1] -= y + length * (drape * t - 0.20 * t**2)
                morph[blink, :, :, :, 2] += length * 0.135 * t
                suffix = "Left" if side == "L" else "Right"
                # The brow rolls down over the orbital margin. Fold the
                # distal fan out of its way without translating the roots.
                for shape, angle in (
                    ("browDown", 0.65),
                    ("eyeWide", 0.32),
                    ("eyeLookUp", 0.18),
                    ("eyeLookDown", 0.16),
                ):
                    i = CHANNELS.index(shape + suffix)
                    morph[i, :, :, :, 1] -= length * angle * t
                    morph[i, :, :, :, 2] += length * 0.15 * t
            if not upper and not brow:
                look = CHANNELS.index("eyeLookDownLeft" if side == "L" else "eyeLookDownRight")
                morph[look, :, :, :, 1] += length * 0.19 * t
                morph[look, :, :, :, 2] += length * 0.17 * t
            lanes = (np.arange(count) * 5 + int(sign < 0)) % 8
            su = (lanes[:, None] + np.array([0.018, 0.982])) / 8
            uv = np.stack(
                (
                    np.broadcast_to(su[:, None], base.shape[:-1]),
                    np.broadcast_to(0.006 + t * 0.988, base.shape[:-1]),
                ),
                axis=-1,
            )
            n = np.broadcast_to(norm[:, None], base.shape)
            if not brow:
                base, morph, n, idx, weights, uv = curved_clusters(base, morph, norm, idx, weights, sign)
            groups, rows, columns, _ = base.shape
            n = unit(n.reshape(-1, 3) + [0, 0, 1.4])
            f = np.vstack([grid_faces(rows, columns) + k * rows * columns for k in range(groups)])
            pos = base.reshape(-1, 3)
            d = morph.reshape(52, -1, 3)
            label = name + "_" + side
            part = Part(label, name, pos, use_winding(pos, f, n), uv.reshape(-1, 2), n, {"head": 1.0}, d)
            bindings[label] = {
                "idx": idx,
                "weights": weights,
                "grid": [groups, rows, columns],
                "roots": np.arange(len(idx)) // columns * rows * columns + np.arange(len(idx)) % columns,
            }
            yield part


def brow_support(skin, center, side, cam):
    tangent = unit(np.gradient(center, axis=0))
    tilt = np.linspace(0.03, 1.0, len(center))[:, None]
    # Rotate across the strand at the brow tail. Restrict both ends to one
    # visible triangle so the whole root edge has a barycentric attachment.
    target = unit(mix(tangent, np.array([0.0, 1.0]), smooth(0.0, 0.72, tilt)))
    face, weights = bound_to_surface(skin, center, cam)
    verts = cam.project(skin.xyz)[face]
    a, b, c = verts.transpose(1, 0, 2)
    width = 3.4 * (1 - 0.69 * smooth(0.65, 1, tilt))
    direction = np.linalg.solve(np.stack((b - a, c - a), axis=2), (target * width)[..., None])[..., 0]
    dw = np.column_stack((-direction.sum(1), direction))
    scaled = weights / np.maximum(abs(dw), 1.0e-8)
    lo = np.clip(np.where(dw > 0, scaled, 1).min(1), 0, 1)
    hi = np.clip(np.where(dw < 0, scaled, 1).min(1), 0, 1)
    sides = np.stack([weights - lo[:, None] * dw * 0.72, weights + hi[:, None] * dw * 0.72], axis=1)
    return np.repeat(face, 2, axis=0), sides.reshape(-1, 3)


def caruncles(h, skin):
    """Bind a tapered tear lake to each pair of medial lid margins."""
    from scipy.spatial import Delaunay

    ring, _, _ = feature_loops(h)
    # In lid coordinates each sample has a station and an aperture fraction.
    # Spend more of the existing vertices on the rounded free edge, fewer
    # at the narrow duct. Triangulate the common chart before either fit.
    widths = (2, 3, 3, 12)
    u = np.repeat(np.linspace(0, 1, len(widths)), widths)[:, None]
    t = np.concatenate([np.linspace(0.04, 0.96, n) for n in widths])[:, None]
    chart = np.hstack((t, u))
    triangles = Delaunay(chart).simplices
    station = 3.0 * u[:, 0]
    station[: widths[0]] = 0.18
    theta = np.deg2rad(np.linspace(-120, 48, widths[-1]))
    station[-widths[-1] :] = 2.65 + 0.8 * np.cos(theta)
    i = station.astype(int)
    fraction = (station - i)[:, None]
    across = np.hstack((1 - t, t))
    blend = np.hstack(((1 - fraction) * across, fraction * across))
    cross = np.sin(np.pi * t)
    dome = 0.00020 * cross * np.sin(0.95 * np.pi * u**1.58)
    pp, mm, uv, normals_, faces = [], [], [], [], []
    for j, suffix in enumerate(("Left", "Right")):
        ids = anchors(skin, h.mirror[ring] if j else ring)
        span = np.hstack((ids.T[i], ids.T[i + 1]))
        p = bary(skin.xyz[span], blend)
        d = bary(skin.morph[:, span], blend)
        # Round the papilla into the deeper, curved conjunctival fold.
        offset = dome * np.array([0.12 if not j else -0.12, -0.16, 1.0])
        offset[:, 2:] -= 0.00025 * u**4 * cross**0.62
        q = p + offset
        blink = CHANNELS.index("eyeBlink" + suffix)
        # Retract the free edge behind the seam into the tear lake.
        # Preserve a small, finite surface at the end of the closure.
        duct = ids[0, 2]
        shut = skin.xyz[duct] + skin.morph[blink, duct] + [0, 0.00120, -0.00052]
        d[blink] = shut + 0.10 * (q - q.mean(0)) - q
        # A smooth meniscus wraps the free edge, even across the few
        # triangles available for the papilla.
        slope = (0.63 - u**2) * (1.23 if j else -1.23)
        n = np.hstack((slope, 1.18 - 1.67 * t, np.ones_like(t)))
        f = use_winding(q, triangles, n)
        faces.append(f + j * len(q))
        pp.append(q)
        mm.append(d)
        uv.append(chart)
        normals_.append(unit(n + 0.72 * normals(q, f)))
    return Part(
        "Eye_Caruncle",
        "Eye_Caruncle",
        np.vstack(pp),
        np.vstack(faces),
        np.vstack(uv),
        np.vstack(normals_),
        {"head": 1.0},
        np.concatenate(mm, axis=1),
    )


def curved_clusters(base, morph, norm, idx, weights, sign):
    """Four adjacent fans share five columns, freeing rows for a smoother arc."""
    count, rows = base.shape[:2]
    groups = count // 4
    root_columns = np.arange(count * 2).reshape(groups, 8)[:, [0, 2, 4, 6, 7]]
    idx, weights = (x[root_columns].reshape(-1, 2) for x in (idx, weights))

    def join(x):
        # An individual root's position and all 52 weights are identical
        # on internal boundaries. Average only neighboring growth arcs.
        p = x.reshape(-1, groups, 4, rows, 2, 3)
        middle = 0.5 * (p[:, :, 1:, :, 0] + p[:, :, :-1, :, 1])
        grid = np.concatenate((p[:, :, :1, :, 0], middle, p[:, :, -1:, :, 1]), axis=2)
        return grid.transpose(0, 1, 3, 2, 4)

    n = join(np.broadcast_to(norm[:, None], base.shape))[0]
    base, morph = join(base)[0], join(morph)
    first = (np.arange(groups) * 3 + int(sign < 0)) % 5
    uv = np.empty((groups, rows, 5, 2))
    uv[..., 0] = (first[:, None, None] + np.linspace(0.012, 3.988, 5)) / 8
    uv[..., 1] = np.linspace(0.004, 0.996, rows)[:, None]
    return base, morph, n, idx, weights, uv


def socket_lining(h, head, centers, frame, eyes):
    """Close each oblique sightline between the mobile globe and the lid.

    Use the 40 actual marginal vertices per eye. The recessed return is
    independent of ocular rotation. The first row follows the lid exactly.
    """
    rim = feature_loops(h)[0]
    rim = np.r_[rim[0], rim[1, -2:0:-1]]
    verts, faces, ns, ds, maps = [], [], [], [], []
    for i, s in enumerate((1, -1)):
        ids = anchors(head, rim if i == 0 else h.mirror[rim])
        center = centers[i]
        eye = h.g["left_eye" if not i else "right_eye"]
        axis = unit(eyes[eye & h.g["pupils"]].mean(0) - center)
        side = unit(np.cross(frame.rotation[1], axis))
        basis = np.stack((side, np.cross(axis, side), axis))
        radius = 1000 * np.median(np.linalg.norm(eyes[eye & h.g["eye_exteriors"]] - center, axis=1))
        t = np.arange(20) * np.pi / 10
        u, v = np.sin(t), -s * np.cos(t)
        # Sweep an elliptical return in the fitted optical frame. The short
        # intermediate hoop stays between the wet shell and the mobile skin.
        x, y = (radius + 0.65) * v, radius * 0.67 * u
        z = np.sqrt((radius + 1.62) ** 2 - x * x - y * y)
        z += 0.22 * u.clip(0)
        # Recess both commissures so the two short spans into the
        # tear duct cannot fold back on each other in diagonal gaze.
        z -= 0.82 * smooth(0.32, 1, abs(v))
        z -= 1.58 * smooth(0.32, 1, s * v) * smooth(0.45, -0.24, u)
        x -= 0.66 * s * smooth(0.906, 1, s * v)
        inner = np.column_stack((x, y, z))
        back = np.column_stack((radius * 1.23 * v, radius * 1.62 * u, -8.0 * np.ones_like(t)))
        interior = np.vstack((inner, back, [0.0, 0.0, -24.0])) @ basis
        xyz = np.vstack((head.xyz[ids], center + interior * 0.001))
        d = np.zeros((52, len(xyz), 3), np.float32)
        d[:, :40] = head.morph[:, ids]
        blink = CHANNELS.index("eyeBlinkLeft" if i == 0 else "eyeBlinkRight")
        up = u.clip(0)[:, None]
        d[blink, 40:60] += 0.00135 * up * axis
        suffix = "Left" if i == 0 else "Right"
        d[CHANNELS.index("eyeLookDown" + suffix), 40:60] += (
            0.00100 * up + 0.00071 * (-u).clip(0)[:, None] ** 4
        ) * axis
        d[CHANNELS.index("eyeLookUp" + suffix), 40:60] += 0.00115 * up**2 * axis
        # As the cheek rises the lower return must recede. Use the signed
        # latitude so both halves tilt together around the canthal axis.
        d[CHANNELS.index("eyeSquint" + suffix), 40:60] += 0.00032 * u[:, None] * axis
        # Three triangles per pair of rim segments. The cap beyond the
        # equator never passes between the visible sclera and the camera.
        f = []
        for j in range(20):
            a, b, c = j * 2, j * 2 + 1, (j * 2 + 2) % 40
            e, k = 40 + j, 40 + (j + 1) % 20
            f.extend(
                ((a, b, e), (b, k, e), (b, c, k), (e, k, k + 20), (e, k + 20, e + 20), (e + 20, k + 20, 80))
            )
        n = unit(center - xyz)
        f = use_winding(xyz, np.array(f), n)
        uv = 0.5 + (xyz[:, :2] - center[:2]) * [20, -20]
        verts.append(xyz)
        ds.append(d)
        ns.append(n)
        faces.append(f + i * len(xyz))
        maps.append(uv)
    return Part(
        "Eye_Conjunctiva",
        "Eye_Conjunctiva",
        np.vstack(verts),
        np.vstack(faces),
        np.vstack(maps),
        np.vstack(ns),
        {"head": 1.0},
        np.concatenate(ds, axis=1),
    )


def gaze_rotation(basis, i, weights):
    """TutorFaceDriver YXZ joint rotation after its blink attenuation."""
    side = ("Left", "Right")[i]

    def look(direction):
        return weights.get("eyeLook" + direction + side, 0.0)

    yaw = (0.55 if not i else -0.55) * (look("Out") - look("In"))
    tilt = 0.45 * (look("Down") - look("Up"))
    cy, sy = math.cos(yaw), math.sin(yaw)
    cx, sx = math.cos(tilt), math.sin(tilt)
    rot = np.array([[cy, sy * sx, sy * cx], [0.0, cx, -sx], [-sy, cy * sx, cy * cx]])
    return basis.T @ rot @ basis


def deform(part, weights):
    p = part.xyz.astype(float).copy()
    if part.morph is not None:
        for name, amount in weights.items():
            p += part.morph[CHANNELS.index(name)] * amount
    return p


def triangle_distance_squared(a, b):
    """Squared distances for paired triangles, including edge/face piercings.

    Use millimeters and float64. The closest points of disjoint triangles
    are either vertex/face or edge/edge. Coplanar crossings, parallel edges
    and degenerate triangles also need the endpoint/edge cases.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)

    def dot(x, y):
        return np.einsum("...i,...i->...", x, y)

    def point_edges(p, edges):
        origin, e = edges
        v = p[:, :, None] - origin[:, None]
        t = (dot(v, e[:, None]) / dot(e, e)[:, None].clip(1e-24)).clip(0, 1)
        d = v - e[:, None] * t[..., None]
        return dot(d, d).min((1, 2))

    def face(edges, tri, te):
        p, e = edges
        n = np.cross(te[:, 0], te[:, 1])
        nn = dot(n, n)
        axes = np.cross(n[:, None], te)

        def contains(points):
            sides = dot(axes[:, None], points[:, :, None] - tri[:, None])
            return (sides >= -1e-11).all(2) & (nn[:, None] > 1e-22)

        # Edge endpoints projected orthogonally into the opposite face.
        height = dot(p - tri[:, :1], n[:, None])
        distance = np.where(contains(p), height**2 / nn[:, None].clip(1e-24), np.inf)
        # An edge can pass through the middle of a face with none of its
        # endpoints, or the other triangle's edges, anywhere near contact.
        slope = dot(e, n[:, None])
        t = np.divide(-height, slope, out=np.full_like(height, np.inf), where=slope != 0)
        cut = (t >= 0) & (t <= 1) & contains(p + e * t.clip(0, 1)[..., None])
        return np.where(cut, 0.0, distance).min(1)

    u, v = np.roll(a, -1, axis=1) - a, np.roll(b, -1, axis=1) - b
    d2 = np.minimum(point_edges(a, (b, v)), point_edges(b, (a, u)))
    d2 = np.minimum(d2, np.minimum(face((a, u), b, v), face((b, v), a, u)))
    # Interior/interior minimum for all nine finite segment pairs.
    r = b[:, None] - a[:, :, None]
    u, v = u[:, :, None], v[:, None]
    axis = np.cross(u, v)
    den = dot(axis, axis)
    s = dot(np.cross(r, v), axis)
    t = dot(np.cross(r, u), axis)
    inside = (den > 1e-24) & (s >= 0) & (s <= den) & (t >= 0) & (t <= den)
    line = dot(axis, r) ** 2 / den.clip(1e-24)
    return np.minimum(d2, np.where(inside, line, np.inf).min((1, 2)))


def surface_clearance(a, b):
    """Exact surface minimum in mm and number of touching triangle pairs.

    A vertex pair gives an upper bound. Discard only boxes that cannot
    improve it. All remaining pairs get the full bidirectional test.
    """
    from scipy.spatial import cKDTree

    a, b = np.asarray(a, float), np.asarray(b, float)
    require(len(a) and len(b) and np.isfinite(a).all() and np.isfinite(b).all(), "Invalid surface")
    bound = cKDTree(a.reshape(-1, 3)).query(b.reshape(-1, 3))[0].min() + 1e-7
    lo, hi = a.min(1), a.max(1)
    low, high = b.min(1), b.max(1)
    overlap = (hi[:, None, 2] + bound >= low[None, :, 2]) & (lo[:, None, 2] - bound <= high[None, :, 2])
    for dim in (0, 1):
        overlap &= hi[:, None, dim] + bound >= low[None, :, dim]
        overlap &= lo[:, None, dim] - bound <= high[None, :, dim]
    i, j = np.nonzero(overlap)
    gap = np.maximum(np.maximum(lo[i] - high[j], low[j] - hi[i]), 0)
    keep = np.sum(gap**2, axis=1) <= bound**2
    d2 = triangle_distance_squared(a[i[keep]], b[j[keep]])
    return float(np.sqrt(d2.min())), int((d2 <= 1e-12).sum())


def lip_faces(h, head):
    """Include both complete vermilion patches, wet margins and the adjacent skin ring."""
    lip = h.g["upper_lip"] | h.g["lower_lip"]
    lip[feature_loops(h)[2]] = True
    return head.faces[lip[head.source[head.faces]].any(1)]


def aperture_mask(loop, shape):
    """Signed winding avoids false exposure where a distant rim folds over in projection."""
    y, x = np.ogrid[: shape[0], : shape[1]]
    winding = np.zeros(shape, dtype=np.int16)
    for (a, b), (c, d) in zip(loop, np.roll(loop, -1, axis=0), strict=True):
        side = (c - a) * (y - b) - (x - a) * (d - b)
        winding += ((b <= y) & (y < d) & (side > 0)).astype(np.int16)
        winding -= ((d <= y) & (y < b) & (side < 0)).astype(np.int16)
    return winding != 0


def _close_lids(h, skin, frame):
    """Fold the simplified canthal skin and weld each blink before binding accessories."""
    # In meters at eye height, float32 rest coordinates round differently
    # on the two opposing lid edges. Bake both offsets against the *stored*
    # rest values and one common contact point before binding accessories.
    world = frame.world(skin.xyz).astype(np.float32)
    skin.morph = skin.morph.astype(float)
    ring = feature_loops(h)[0]
    for suffix, src in (("Left", ring), ("Right", h.mirror[ring])):
        ids = anchors(skin, src)
        target = skin.morph[CHANNELS.index("eyeBlink" + suffix)]
        # The nasal margin turns in toward the first lash-bearing span.
        # Fold the return and the backing skin about one line with half
        # the slope to that span. Keep both puncta in depth order.
        shut = frame.local(skin.xyz + target)
        tip = shut[ids[0, 0]]
        dx, dy, dz = (shut - tip).T
        along = shut[ids[0, 6]] - tip
        offset = dy - 0.5 * along[1] * (1 + dx / along[0])
        radius = abs(along[0])
        distance = np.sqrt(dx**2 + offset**2 + (0.5 * dz) ** 2)
        press = smooth(radius, 0.5 * radius, distance)
        # Leave the cheek below the return free to rise on squint.
        height = (skin.xyz - skin.xyz[ids[0, 0]]) @ frame.rotation[1]
        press *= smooth(-0.2 * radius, -0.1 * radius, height)
        target -= (0.95 * offset * press)[:, None] * frame.rotation[1]
        closed = frame.world(skin.xyz[ids] + target[ids]).mean(axis=0).astype(np.float32)
        target[ids] = (closed - world[ids]).astype(float) @ frame.rotation


def build_head(h, data, frame, cams, *, skin_vertices=3824):
    """Return the skinned head parts and the surface attachments used by QA."""
    from avatar_rig_kit._face3d_split import split_budget

    bindings = {}
    fitted, reduction = _neutral_surfaces(h, data["xyz"], frame)
    if "reduction" in data:
        reduction = _neutral_surfaces(h, data["reduction"], frame)[1]
    p = _fit_lip_returns(h, fitted, frame)
    # Keep the calibrated face topology independent of the accessory budgets.
    skin = skin_part(h, p, data["deltas"], skin_vertices, reduction=reduction)
    articulate_lips(h, skin, frame)
    arches = [dental_arch(h, p, upper, frame) for upper in (True, False)]
    rear = bind_mouth_floor(h, skin, frame)
    tongue = floor_tongue(h, skin, frame, bindings)
    solve_oral_clearance(h, skin, arches, tongue, frame)
    _fit_lip_returns(h, fitted, frame, skin)
    line_mouth(h, skin, rear, frame, p, bindings)
    parts = [*eye_parts(h, p, frame), *arches, tongue]
    _close_lids(h, skin, frame)
    parts = [
        skin,
        *parts,
        tear_line(h, skin, bindings),
        caruncles(h, skin),
        socket_lining(h, skin, data["joints"][2:], frame, p),
        *fiber_parts(h, skin, cams, bindings),
    ]
    count = sum(len(a.xyz) for a in parts)
    budget = split_budget(count, len(CHANNELS), 0)
    if not budget["passed"] or budget["head_morph_vram_mib"] > 5.8:
        raise ValueError(budget)
    return parts, bindings


IRIS_UV_CENTER = [0.5, 0.5]
IRIS_UV_RADIUS = 0.19120844410828378


def eye_map(h, front, side, mesh, glr):
    """Photograph -> pupil-centered disk in the GNM nonuniform polar chart."""
    import cv2

    ids = mesh.source
    uv = mesh.uv
    r = np.linalg.norm(uv - IRIS_UV_CENTER, axis=1)
    if abs(r[h.g["scleras"][ids]].min() - IRIS_UV_RADIUS) > 1e-5:
        raise ValueError("Unexpected iris/sclera UV transition")
    cy, cx = np.mgrid[:512, :512].astype(np.float32) + 0.5
    x = (cx / 512 - 0.5) / IRIS_UV_RADIUS
    y = (cy / 512 - 0.5) / IRIS_UV_RADIUS
    radius = np.hypot(x, y)
    angle = np.arctan2(y, x)
    # The topology has closely spaced rings toward the limbus. Uniform
    # scaling in UV space would produce an oversized pupil.
    ref = h.xyz[ids]
    center = ref[r.argmin()]
    rr = np.linalg.norm(ref[:, :2] - center[:2], axis=1)
    radial = np.unique(np.round(r, 4))
    physical = np.array([np.median(rr[r.round(4) == a]) for a in radial])
    radial = radial[:9]
    lookup = np.interp(radius * IRIS_UV_RADIUS, radial, physical[: len(radial)])
    l = lookup / np.interp(IRIS_UV_RADIUS, radial, physical[: len(radial)])
    eye = h.g[("left" if side == "L" else "right") + "_eye"]
    rim = glr["points"][0, eye[glr["ids"]]]
    origin = rim.mean(0)
    pixel_r = np.linalg.norm(rim - origin, axis=1).mean()
    # Inpaint small blown reflectors in both pupil and stroma. Recover the
    # lid-occluded cap from the lower hemisphere of the same iris.
    dy, dx = np.mgrid[:1024, :768] - origin[::-1, None, None]
    local = np.hypot(dx, dy) / pixel_r
    glint = (local < 1) & ((front.max(2) > 168) | ((local < 0.36) & (front.max(2) > 100)))
    mask = cv2.dilate(glint.astype(np.uint8), np.ones((3, 3), np.uint8))
    clean = cv2.inpaint(front, mask, 3.0, cv2.INPAINT_NS).astype(np.float32)
    # Continue the stroma behind a movable pupil. The photographed
    # pupil itself is partly clipped by a reflector and is not concentric
    # with the GLR disk to subpixel precision.
    # Keep a 3% guard inside the observed limbus. Sampling the dark
    # transition twice (photo and procedural ring) shrinks the stroma.
    sample_r = pixel_r * np.maximum(0.97 * l, 0.405)
    px = (origin[0] + sample_r * np.cos(angle)).astype(np.float32)
    py = (origin[1] + sample_r * np.sin(angle)).astype(np.float32)
    below = cv2.remap(clean, px, np.maximum(py, 2 * origin[1] - py).astype(np.float32), cv2.INTER_CUBIC)
    observed = cv2.remap(clean, px, py, cv2.INTER_CUBIC)
    pigment = mix(observed, below, smooth(-0.04, -0.47, y)[..., None])
    # Restore attenuated stroma under the brow and interpolate small radial
    # fiber detail between the source camera samples.
    fine = (
        np.sin(angle * 135 + np.cos(angle * 17) * 2 + l * 6)
        + 0.75 * np.sin(angle * 201 + l * 7)
        + 0.65 * np.cos(angle * 87 - l * 5)
    )
    pigment *= np.array([1.08, 1.13, 1.195])
    pigment += (7.9 * fine + 3.8)[..., None]
    gold = np.exp(-(((l - 0.45 - 0.035 * fine) / 0.119) ** 2))
    pigment = mix(pigment, np.array([155.0, 136.0, 97.0]) + 10 * fine[..., None], 0.45 * gold[..., None])
    # The GLR ring is the iris boundary. Preserve a soft, optically
    # wider transition through the translucent peripheral cornea.
    edge = radius + 0.0018 * fine
    limbus = 0.38 * smooth(0.82, 0.95, l) + 0.62 * smooth(0.980, 1.063, edge)
    pigment = mix(pigment, np.array([78.0, 86.0, 89.0]) + 3.4 * fine[..., None], limbus[..., None])
    pigment = mix(np.array([7.0, 11.0, 15.0]), pigment, smooth(0.225, 0.31, l)[..., None])
    pigment = np.minimum(pigment, [184, 196, 209])
    tint = smooth(1.19, 2.28, abs(x))
    lid = smooth(-0.25, -1.15, y)
    # Break up fine capillaries toward both corners of the globe.
    phase = 17 * angle + 1.7 * np.sin(x * 7 + 0.65 * np.sin(y * 12))
    phase += 0.42 * np.sin(19 * x + 8 * y + (0.7 if side == "L" else 2.3))
    vascular = np.exp(-(((np.sin(phase) + 0.3) * 10) ** 2)) * tint
    sclera = (
        np.array([207.0, 210.0, 213.0])
        - np.array([18.0, 37.0, 40.0]) * tint[..., None]
        # RealisticEyeMaterial restores these exact sRGB values before
        # applying lid occlusion at the current gaze and blink.
        - np.array([26.0, 28.0, 24.0]) * lid[..., None]
        + np.array([6.0, -20.0, -11.0]) * vascular[..., None]
    )
    # The tear lake is attached to the lid. A nasal blotch painted on the
    # rotating sclera would track the pupil through a horizontal gaze.
    result = mix(pigment, sclera, smooth(1.053, 1.19, edge)[..., None])
    return result


def lip_margin(size, h, skin):
    """Trace both wet edges on the actual lip UV chart."""
    import cv2

    ids = anchors(skin, feature_loops(h)[2])
    uv = np.rint(skin.uv[ids] * size - 0.5).astype(np.int32)
    outside = np.ones((size, size), np.uint8)
    cv2.polylines(outside, list(uv), False, 0, 1)
    distance = cv2.distanceTransform(outside, cv2.DIST_L2, 5) * (2048 / size)
    return smooth(17.4, 2.3, distance)


@dataclass(frozen=True, slots=True)
class OralMaterial:
    """Shared oral texture and highlights for the GLB and Cycles preview."""

    texture: str
    udim: int
    roughness: float
    specular: float
    cycles_specular: float
    brightness: float = 1.0


def oral_material(role: str, *, upper: bool = False) -> OralMaterial:
    """Account for occlusion of the lower arch inside the mouth aperture."""
    if role == "Oral_Enamel":
        return OralMaterial("teeth_gums", 1006, 0.235, 0.59, 0.285, 0.88 if upper else 0.47)
    if role == "Oral_Tongue":
        return OralMaterial("tongue", 1007, 0.345, 0.24, 0.115)
    raise ValueError(f"Unknown oral material {role!r}")


def mouth_maps():
    # The gum/crown chart is continuous along the arch. Darken the embrasures
    # gently in color instead of cutting black gaps through the enamel.
    y, x = (np.mgrid[:256, :512] + 0.5) / np.array([256, 512])[:, None, None]
    u = ((x - 0.01) / 0.098).clip(0, 10 - 1e-8)
    edge = np.abs(2 * (u % 1) - 1)
    rng = np.random.default_rng(435)
    stipple = blur(rng.standard_normal(x.shape, dtype=np.float32), 0.74)
    enamel = smooth(0.255, 0.31, y - 0.092 * edge**3)
    gum = np.array([151.0, 72.0, 72.0]) + (17 * smooth(0.02, 0.24, y) + 6 * stipple)[..., None]
    gum += np.array([6, 2, 1]) * np.cos(2 * np.pi * u)[..., None]
    tooth = rng.normal([0, 0, 0], [1.5, 1.65, 2.4], (10, 3))
    pearl = np.array([236.0, 228.0, 212.0]) + tooth[u.astype(int)]
    pearl += (3 * stipple - 39 * edge**5 + 1.5 * np.cos(12 * u))[..., None]
    # Cervical dentin is warmer. The thinner incisal band transmits cool light.
    pearl -= smooth(0.60, 0.29, y)[..., None] * [6, 12, 19]
    pearl -= smooth(0.83, 0.99, y)[..., None] * [31, 24, 13]
    shade = 1 - 0.48 * smooth(1.15, 5.0, abs(u - 5))
    teeth = mix(gum, pearl, enamel[..., None]) * shade[..., None]
    y, x = (np.mgrid[:256, :256] + 0.5) / 256
    papilla = blur(rng.standard_normal(x.shape, dtype=np.float32), 0.6)
    light = smooth(0.12, 0.74, y) * smooth(1.0, 0.73, y)
    light *= 1 - 0.88 * smooth(0.22, 0.48, abs(x - 0.5))
    hue = mix(np.array([61.0, 32.0, 33.0]), np.array([146.0, 76.0, 78.0]), light[..., None])
    groove = np.exp(-(((x - 0.5 + 0.004 * np.sin(19 * y)) / 0.029) ** 2))
    hue += ((7 + 8 * light) * papilla - 11 * groove * light)[..., None]
    return {"teeth_gums": teeth, "tongue": hue}


FIBER_SRGB = {"Eyelash_Upper": (20, 14, 12), "Eyelash_Lower": (36, 26, 23), "Eyebrow": (102, 86, 72)}
FIBER_ROUGHNESS = {"Eyelash_Upper": 0.79, "Eyelash_Lower": 0.76, "Eyebrow": 0.71}
CREPE_ROUGHNESS = 0.52
CREPE_NORMAL_SCALE = 0.57


def fiber_masks():
    """Independent tapered fibers with clear side gutters, eight UV variants."""
    import cv2

    rng = np.random.default_rng(9764)
    for name, strands in (("Eyelash_Upper", 12), ("Eyelash_Lower", 6), ("Eyebrow", 11)):
        high = np.zeros((1024, 2048), np.uint8)
        upper = name == "Eyelash_Upper"
        for j in range(8):
            for k in range(strands):
                root = (k + rng.uniform(0.03, 0.97)) / strands
                bend = rng.uniform(-0.20, 0.20)
                length = rng.uniform(0.52, 0.995) * (0.90 if name == "Eyebrow" else 1)
                thickness = (
                    rng.uniform(13.0, 27.0)
                    * {
                        "Eyelash_Upper": 1.25,
                        "Eyelash_Lower": 0.73,
                        "Eyebrow": 0.74,
                    }[name]
                )
                t = np.linspace(0, 1, 38)
                if name != "Eyebrow":
                    # Pair the short shafts with longer tapered leaders.
                    # Their bulbs overlap while the tips curl apart.
                    bend = 0.46 * bend + 0.16 * np.sin(13 * root + 2 * j)
                    length = np.clip(length + 0.075 * np.sin(5 * root + j) + 0.07, 0.51, 0.997)
                    if k % 3 == 1:
                        length *= 0.58 if upper else 0.65
                xx = 0.035 + root * 0.93 + bend * t**1.4 * np.sin(np.pi * root)
                if name != "Eyebrow":
                    bundle = (k // 3 + 0.5) * 3 / strands
                    gather = (0.54 if upper else 0.31) * smooth(0.04, 0.44, t)
                    xx += (bundle - root) * gather
                xx = xx.clip(0.036, 0.964)
                points = np.column_stack(((j + xx) * 256, (t * length) * 1024)).astype(np.int32)
                for i, (a, b) in enumerate(itertools.pairwise(points)):
                    alpha = 242 + 12 * np.sin(4.3 * k + 0.6 * j)
                    if name == "Eyebrow":
                        # Preserve the shaft through ETC1S filtering. Feather
                        # the free end without washing out the entire card.
                        alpha = 151 * smooth(0, 0.21, t[i]) * (1 - 0.45 * smooth(0.40, 0.94, t[i]))
                    fade = 0.58 if name == "Eyebrow" else 0.72
                    alpha = int(alpha * (1 - smooth(fade, 1.0, t[i])))
                    taper = (1 - t[i]) ** (0.84 if name == "Eyebrow" else 0.73)
                    if name != "Eyebrow":
                        taper *= 1 - 0.51 * smooth(0.12, 0.48, t[i])
                        alpha = int(alpha * (0.95 if upper else 0.90))
                    cv2.line(high, a, b, alpha, max(1, int(thickness * taper)), cv2.LINE_AA)
        width = 384 if name == "Eyebrow" else 512
        alpha = cv2.resize(high, (width, 128), interpolation=cv2.INTER_AREA)
        rgba = np.empty((128, width, 4), np.uint8)
        rgba[..., :3] = FIBER_SRGB[name]
        rgba[..., 3] = alpha
        yield name, rgba


def crepe_maps():
    """Periodic cross-woven silk crepe, with loosely twisted weft."""
    rng = np.random.default_rng(902074)
    v, u = (np.mgrid[:256, :256].astype(np.float32) + 0.5) / 256
    warp = np.sin(2 * np.pi * (41 * u + 0.08 * np.sin(4 * np.pi * v)))
    weft = np.cos(2 * np.pi * (46 * v + 0.092 * warp + 0.15 * np.sin(6 * np.pi * u)))
    # Alternate the twist of adjacent yarns. Both diagonals wrap on the
    # chart so the raking studio key picks up a fine, broken reflection.
    twist = np.cos(2 * np.pi * (u * 63 + v * 34)) + 0.61 * np.sin(2 * np.pi * (u * 39 - v * 52))
    fuzz = rng.standard_normal(u.shape, dtype=np.float32)
    h = 0.49 * warp + 0.43 * weft + 0.33 * warp * weft + 0.19 * twist + 0.13 * fuzz
    dy, dx = ((np.roll(h, -1, axis=k) - np.roll(h, 1, axis=k)) * 0.145 for k in (0, 1))
    n = unit(np.dstack((-dx, -dy, np.ones_like(h))))
    slub = 0.42 * np.sin(2 * np.pi * (u * 6 + 0.3 * np.sin(4 * np.pi * v)))
    albedo = np.array([202.0, 194.0, 184.0]) + (3.65 * h + slub + 1.4 * fuzz)[..., None]
    return {"studio_crepe": albedo, "studio_crepe_normal": 127.5 + 127.5 * n}


def shirt_skin(p):
    x, y, _z = p.T
    first = smooth(0.137, 0.208, abs(x)) * (0.88 - 0.16 * smooth(-0.25, -0.36, y))
    shoulder = (1 - first) * smooth(0.041, 0.13, abs(x)) * smooth(-0.303, -0.176, y) * 0.8
    trunk = 1 - first - shoulder
    chest = smooth(-0.187, -0.337, y) * trunk
    neck = smooth(-0.179, -0.096, y) * 0.89 * trunk
    return {
        "upperChest": trunk - chest - neck,
        "neck": neck,
        "chest": chest,
        "leftShoulder": shoulder * (x > 0),
        "rightShoulder": shoulder * (x < 0),
        "leftUpperArm": first * (x > 0),
        "rightUpperArm": first * (x < 0),
    }


def _neckline(a):
    # Dimensions are in eye-relative millimeters until the final skinned join.
    s, c = np.sin(a), np.cos(a)
    front = c.clip(0, 1)
    x = 100 * s
    y = -155 - 4 * c - 24.5 * front**2 - 1.5 * front**4
    z = -91 + 73 * c + 7 * c**2
    return np.column_stack((x, y, z))


def _clavicles(head, frame):
    """Extend the real split neck to the top's shared turned edge."""
    from scipy.ndimage import gaussian_filter1d

    ring = boundaries(head.source[head.faces])[0]
    idx = anchors(head, ring)
    cut = int(np.flatnonzero(np.diff(head.uv[idx, 0]) < -0.5)[0]) + 1
    ring = np.roll(ring, -cut)
    idx = np.r_[anchors(head, ring), np.flatnonzero(head.source == ring[0])[-1]]
    p = frame.local(head.xyz[idx]) * 1000
    n = head.normal[idx] @ frame.rotation.T
    uv = head.uv[idx]
    # At the six staircase corners, close one triangle before lofting.
    # Each step must attach to both original directed boundary edges.
    step = np.flatnonzero(np.diff(uv[:, 0]) < 0)
    high = step + (p[step, 1] < p[step + 1, 1])
    cap = np.column_stack((high - 1, high + 1, high))
    keep = np.delete(np.arange(len(idx)), high)
    start, normal = p[keep], n[keep]
    cols = len(keep)
    a = np.linspace(-np.pi, np.pi, cols)
    end = _neckline(a)
    # A Bezier loft starts tangent to the original neck and fans out over
    # the trapezius. The narrowest cross section sits above the clavicles.
    r = unit(normal[:, ::2])
    drop = start[:, 1] - end[:, 1]
    lead = start.copy()
    lead[:, 1] -= 0.29 * drop
    lead[:, ::2] += r * (0.29 * drop * normal[:, 1] / np.linalg.norm(normal[:, ::2], axis=1))[:, None]
    s, c = np.sin(a), np.cos(a)
    # Return inside the turned hem at the nape. A tangent parallel to
    # the inside of the binding lets the last skin row graze the cloth
    # during a nod. Keep the shared endpoint and its influences fixed.
    rear = -92 + 68 * c + 6 * smooth(-0.65, -1.0, c)
    shoulder = np.column_stack((56 * s, end[:, 1] + 4 + 9 * np.maximum(c, 0), rear))
    t = np.array([0.065, 0.135, 0.22, 0.32, 0.425, 0.53, 0.625, 0.70, 0.77, 0.835, 0.895, 0.95, 1])
    v = t[:, None, None]
    surface = (1 - v) ** 3 * start + 3 * v * (1 - v) ** 2 * lead
    surface += 3 * v**2 * (1 - v) * shoulder + v**3 * end
    # The step-shaped cut in the GNM triangulation must not extend into
    # the throat as longitudinal creases. Fair only the new sections.
    fair = gaussian_filter1d(surface[:, :-1], 2.25, axis=1, mode="wrap")
    surface[:, :-1] = mix(surface[:, :-1], fair, smooth(0, 0.21, v) * smooth(1, 0.78, v))
    x, y, z = surface.transpose(2, 0, 1)
    front = smooth(-88, -44, z) * smooth(0, 0.25, t[:, None]) * smooth(1, 0.86, t[:, None])
    # Paired sternocleidomastoid insertions, suprasternal hollow and a soft
    # raised S along each clavicle. Displace in depth, never in UV space.
    ridge = y + 162.5 - 0.10 * abs(x) - 1.15 * np.sin(abs(x) * 0.097)
    collar = 4.24 * np.exp(-((ridge / 4.8) ** 2)) * smooth(5, 22, abs(x))
    collar -= 2.02 * np.exp(-(((ridge - 6.3) / 4.4) ** 2)) * smooth(7, 28, abs(x))
    hollow = 4.6 * np.exp(-((x / 10.2) ** 2) - ((y + 163) / 8.2) ** 2)
    sinew = 2.15 * np.exp(-(((abs(x) - 10 - 0.53 * (y + 162)) / 6.5) ** 2))
    z += front * (collar + sinew - hollow)
    surface[-1] = end
    # Copy after the final row too. sin(-pi) and sin(pi) differ by two
    # roundoff residuals, which would split the center-back UV seam.
    surface[:, -1] = surface[:, 0]
    q = np.vstack((p, surface.reshape(-1, 3))) * 0.001
    grid = np.r_[keep, np.arange(len(idx), len(q))]
    faces = np.vstack((cap, grid[grid_faces(len(t) + 1, cols)[:, ::-1]]))
    weld = np.arange(len(q))
    weld[len(idx) - 1 :: cols] -= cols - 1
    weld[len(idx) - 1] = 0
    n = normals(q, weld[faces])[weld]
    loft = n[len(idx) :].reshape(-1, cols, 3)
    loft[:, :-1] = unit(gaussian_filter1d(loft[:, :-1], 0.94, axis=1, mode="wrap"))
    loft[:, -1] = loft[:, 0]
    # Conform gradually from the measured chart into the unoccupied lower band.
    bottom_uv = np.column_stack((np.linspace(uv[0, 0], uv[-1, 0], cols), np.full(cols, 1922 / 2048)))
    chart = np.vstack((uv, mix(uv[keep], bottom_uv, v).reshape(-1, 2)))
    src = np.r_[head.source[idx], np.full(len(q) - len(idx), -1)]
    weights = shirt_skin(q)
    follow = smooth(0.02, 0.95, t).repeat(cols)
    for k in sorted(set(head.weights) | set(weights)):
        original = head.weights.get(k, np.zeros(len(head.xyz)))[idx]
        base = np.tile(original[keep], len(t))
        new = weights.get(k, np.zeros(len(q)))[len(idx) :]
        blended = mix(base, new, follow)
        blended[-cols:] = new[-cols:]  # Preserve the exact fabric weights before UNORM8 packing.
        weights[k] = np.r_[original, blended]
    neck = frame.original_part(Part("Neck", "Skin", q, faces, chart, n, weights, source=src))
    neck.xyz[: len(idx)] = head.xyz[idx]
    neck.normal[: len(idx)] = head.normal[idx]
    neck.tangent = tangents(neck)
    neck.tangent[: len(idx)] = tangents(head)[idx]
    return neck, a


def _boat_neck(a, frame):
    """Continuous turned edge, shoulder yoke, soft shell and recessed base."""
    s, c = np.sin(a), np.cos(a)
    cols = len(a)
    start = _neckline(a)
    # The inside of the folded binding ends exactly at the skin. The outer
    # fold follows the scooped opening with a tight lower stitch return.
    rows = [start]
    for outward, rise in ((0.64, 1.35), (1.69, 1.57), (3.03, 0.24), (3.65, -1.84), (3.24, -2.72)):
        rows.append(start + np.column_stack((outward * s, np.full(cols, rise), outward * c)))
    hem = len(rows)
    # Curved shoulder heads above the sleeve break. Ease the side at the
    # acromion while the center front falls naturally over the upper chest.
    for width, side, front, back, depth, rear in (
        (109, -158.0, -191, -157, -6.0, -162),
        (121, -160.5, -197, -163, -3.0, -165),
        (133, -163.5, -203, -170, 0.8, -167),
        (145, -167.2, -209, -178, 4.3, -169),
        (156, -171.6, -216, -187, 8.4, -171),
        (166, -178.4, -224, -197, 13, -173),
        (174, -187.5, -232, -207, 17, -175),
        (180, -199.3, -240, -218, 21, -176),
        (185, -215, -250, -232, 26, -177),
        (188, -234, -263, -248, 31, -178),
        (191, -254, -278, -265, 36, -178),
        (194, -276, -295, -283, 41, -178),
        (196, -300, -314, -303, 46, -177),
        (197, -325, -333, -326, 49, -176),
        (198, -345, -348, -345, 50, -174),
        (197, -361, -361, -361, 50, -173),
        (195, -367, -367, -367, 48, -171),
        (190, -370, -370, -370, 45, -168),
        (178, -370, -370, -370, 37, -160),
        (175, -368, -368, -368, 35, -158),
    ):
        y = side + (np.where(c > 0, front, back) - side) * c**2
        # Keep the sleeves by the shoulder instead of pushing them forward
        # along with the chest at the lower end of the bust.
        depth_mid = -91 + 10 * smooth(-166, -277, y)
        z = depth_mid + 0.5 * (depth - rear) * c + (0.5 * (depth + rear) - depth_mid) * c**2
        rows.append(np.column_stack((width * s, y, z)))
    p = np.stack(rows)
    x, y, z = p.transpose(2, 0, 1)
    fall = smooth(-154, -304, y)
    join = abs(s) - (0.889 - 0.154 * fall)
    crease = -6.5 * np.exp(-((join / 0.032) ** 2)) + 3.4 * np.exp(-(((abs(join) - 0.075) / 0.055) ** 2))
    crease *= smooth(-163, -215, y)
    pull = np.sin(0.123 * x + 0.050 * y + 1.2 * s)
    pull += 0.5 * np.sin(0.192 * x - 0.038 * y + 4.5 * s)
    fold = crease + pull * (0.82 + 1.8 * s**2) + 1.5 * fall * np.sin(0.082 * y + 4.8 * s)
    # Shallow folds fan down from the ends of the binding, losing tension
    # over the chest. Stagger the two sides to avoid synchronized pleats.
    drape = smooth(0.05, 0.72, c) * smooth(-286, -192, y)
    bias = abs(x) + 0.38 * (y + 183) + 5 * s
    pull = np.sin(0.105 * bias + 0.42 * np.sin(0.063 * x)) + 0.47 * np.sin(0.169 * bias + 2.8)
    fold += (1.28 + 2.47 * smooth(8, 72, abs(x))) * pull * drape
    # Cut the sleeve at a gentle crown. Keep the cloth ripples on the
    # front near the sleeve head without kinking the outside shoulder.
    fold *= 1 - 0.79 * smooth(0.84, 1.0, abs(s))
    fold *= smooth(-364, -340, y) * smooth(-155, -184, y)
    sleeve = 3.4 * smooth(0.69, 1.0, abs(s)) * smooth(-157, -210, y) * smooth(-326, -238, y)
    # Pin every row of the turned binding, including its skin contact.
    # A small displacement here opens the seam on the clavicle in profile.
    y[hem:] -= sleeve[hem:]
    fold[:hem] = 0
    x += s * fold
    z += c * fold
    y += 0.5 * fold * smooth(-245, -168, y)
    p[:, -1] = p[:, 0]
    p *= 0.001
    flat = p.reshape(-1, 3)
    f = grid_faces(len(p), cols)[:, ::-1]
    weld = np.arange(len(flat)).reshape(-1, cols)
    weld[:, -1] = weld[:, 0]
    normal = normals(flat, weld.ravel()[f])[weld.ravel()].reshape(p.shape)
    distance = np.cumsum(np.linalg.norm(np.diff(p, axis=0, prepend=p[:1]), axis=2), axis=0)
    uv = np.stack((np.broadcast_to(np.linspace(0, 23, cols), distance.shape), distance * 29), axis=2)
    for name, mat, region in (
        ("Collar", "StudioHem", slice(None, hem)),
        ("Body_Bust", "StudioCrepe", slice(hem - 1, None)),
    ):
        q = p[region].reshape(-1, 3)
        n = normal[region].reshape(-1, 3)
        tex = uv[region].reshape(-1, 2)
        f = grid_faces(len(p[region]), cols)[:, ::-1]
        if name == "Body_Bust":
            # Split the flat base to keep its normals and UVs independent.
            ids = np.arange(len(q) - cols, len(q) - 1)
            q = np.vstack([q, q[ids], q[ids].mean(0)])
            n = np.vstack([n, np.tile([0.0, -1.0, 0.0], (cols, 1))])
            tex = np.vstack([tex, q[-cols:, ::2] * 29])
            ring = np.arange(len(q) - cols, len(q) - 1)
            cap = np.column_stack([ring, np.roll(ring, 1), np.full_like(ring, len(q) - 1)])
            f = np.vstack([f, use_winding(q, cap, n)])
        yield frame.original_part(Part(name, mat, q, f, tex, n, shirt_skin(q)))


def build_bust(head, frame):
    """All three regions meet at shared bind positions and skin weights."""
    neck, angles = _clavicles(head, frame)
    return [neck, *_boat_neck(angles, frame)]


def spring_colliders():
    """Named VRMC_springBone shapes in meters, relative to each bind joint."""

    def capsule(node, start, end, radius):
        return {"node": node, "shape": {"capsule": {"offset": start, "tail": end, "radius": radius}}}

    return [
        {"node": "head", "shape": {"sphere": {"offset": [0.0, 0.058, 0.004], "radius": 0.066}}},
        capsule("neck", [0.0, -0.018, 0.0], [0.0, 0.091, 0.014], 0.039),
        capsule("upperChest", [-0.088, -0.033, 0.0], [0.088, -0.033, 0.0], 0.085),
        *[
            capsule(side + "Shoulder", [0.0, -0.019, 0.0], [sign * 0.127, -0.051, 0.0], 0.047)
            for side, sign in (("left", 1), ("right", -1))
        ],
    ]
