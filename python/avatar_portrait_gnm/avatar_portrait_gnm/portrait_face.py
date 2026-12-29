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
    require,
    smooth,
    split_uv,
    tangents,
    unit,
    use_winding,
)

from avatar_portrait_gnm._gnm_eyes import (
    APEX_MM,
    IRIS_UV_CENTER,
    IRIS_UV_RADIUS,
    globe_geometry,
    iris_texture,
    ocular_frame,
)
from avatar_portrait_gnm._gnm_lips import (
    _SEAL_SLOPE,
    ORAL_CENTER,
    WET_RADII,
    _fit_lip_returns,
    _lip_rings,
    _stations,
    articulate_lips,
    condition_cheeks,
    lip_contact_rows,
    lip_faces,
    lip_loops,
    triangulate_corners,
)
from avatar_portrait_gnm.subject_config import default_subject_config

_SUBJECT = default_subject_config()
_FACE_CFG = _SUBJECT.face_geometry
_LANDMARKS = _SUBJECT.landmarks

__all__ = [
    "CONJUNCTIVA_COLOR",
    "CONJUNCTIVA_ROUGHNESS",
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
    "lip_contact_rows",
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
    eye = loop_pair(eye, _LANDMARKS.eye_socket_start_vertex)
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
    return eye, margin, lip_loops(h)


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


def seat_lids(shell, center):
    """Support the lid against every rotation of the dome, including delayed gaze.

    Continue the sphere by its tangent near the temporal corner. Lifting
    against a vertical wall at the equator would introduce a sharp fold.
    The clearance is measured perpendicular to the sphere, in mm.
    """
    outer = np.linalg.norm(shell - center, axis=1).max()

    def lift(points, clearance):
        v = points - center
        r = outer + np.asarray(clearance)
        span = np.linalg.norm(v[..., :2], axis=-1)
        x = np.minimum(span, 0.975 * r)
        z = np.sqrt(r**2 - x**2)
        gap = z - (span - x) * x / z - v[..., 2]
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
    loops = lip_loops(h)
    lip = loops.perimeter()
    seam = local[loops.lower]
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
    faces = h.faces[skin_mask(h)]
    mouth = _lip_rings(h)
    triangulate_corners(mouth, faces)
    exterior = normals(p, faces)
    # The old pharynx is cut away at this boundary. Its incident
    # triangles must not contribute to the visible wet-edge tangent.
    margin = mouth.row(0).perimeter()
    # Both sides of the new corner diagonal need the same face fan.
    contact = mouth.perimeter()[:2]
    n[contact] = exterior[contact]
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
    span = cKDTree(h.xyz[margin] * 1000).query(h.xyz * 1000)[0]
    wet = smooth(2.5, 0.65, span) * h.g["skin_exterior"]
    outward = unit(np.column_stack((x * 0.032, np.zeros(len(x)), np.ones(len(x)))))
    # Ease the tangent continuously through the shared end columns.
    # A hard normal change here splits a highlight across the two lips.
    corner = smooth(18, 23, abs(x)) * smooth(3.0, 1.0, span) * h.g["skin_exterior"]
    n = unit(mix(n, outward, np.maximum(0.32 * wet, 0.62 * corner)[:, None]))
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
    lock[lip.perimeter()] = True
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
        cheek = g["skin_exterior"] & ~(g["upper_lip"] | g["lower_lip"])
        cheek[lip.perimeter()] = False
        condition_cheeks(p[src], f, uv, cheek[src], p[lip.upper[[0, -1]]])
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
    # At the labiomental fold the reduced and template fans diverge.
    # Follow the actual moving surface here, easing back into the chin.
    fold = smooth(0.204, 0.213, y) * smooth(0.225, 0.218, y)
    fold *= smooth(0.020, 0.011, abs(x)) * smooth(0.110, 0.123, z)
    fold *= g["skin_exterior"] & ~(g["upper_lip"] | g["lower_lip"])
    n = unit(mix(n, reduced[src], (0.62 * fold[src])[:, None]))
    n[h.xyz[src, 1] < 0.184] = full[src[h.xyz[src, 1] < 0.184]]
    motion = delta[:, src]
    if count is not None:
        mobile = orbit & ~(g["left_brow_region"] | g["right_brow_region"] | g["nose_region"])
        _condition_lid_motion(p[src], f[mobile[src[f]].all(1)], lids[src], motion)
    skin = Part("Head", "Skin", p[src], f, uv, n, skin_weights(h, src), motion, source=src)
    triangulate_corners(_lip_rings(h).anchored(skin), skin.faces)
    return skin


def eye_parts(h, p, frame):
    for side, initial in (("left", "L"), ("right", "R")):
        for label, ids, surface in globe_geometry(h, side):
            # Omit only the posterior cap of the transparent shell.
            keep = np.zeros(len(p), bool)
            keep[ids] = True
            if label == "Cornea":
                keep &= h.xyz[:, 2] > 0.095
            src, uv, f = split_uv(h, keep[h.faces].all(1))
            name = "Eye_" + label + "_" + initial
            n, chart = ocular_frame(surface, label)
            lookup = np.searchsorted(ids, src)
            if chart is not None:
                uv = chart[lookup]
            yield Part(name, name, p[src], f, uv, n[lookup] @ frame.rotation, {side + "Eye": 1.0}, source=src)


def mandible_motion(xyz, *, lining=False):
    """Common hinge for the lower incisors, gingiva and floor, in fitted millimeters."""
    d = np.zeros((len(CHANNELS), len(xyz), 3))
    pivot = np.array([0, -56.0, -78.0])
    for name, angle, shift in (
        # Incisors travel about 18 mm at full gape. The additional
        # aperture comes from the lips lifting and depressing.
        ("jawOpen", 0.180, [0, 0, -4.21 if lining else -3.41]),
        # Only the incisors need the last half millimeter of tip
        # clearance. Pulling the vestibule with them pinches the rear fold.
        ("tongueOut", 0.059, [0, -0.14 if lining else -0.69, -0.52]),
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
    lower = lip_loops(h).lower
    center = frame.local(p[lower[len(lower) // 2]]) * 1000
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
        # Narrow the visible incisal gap in sibilants without raising the molars.
        cut += 1.35 * smooth(3.85, 1.4, lateral)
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
        and skin.source[ring[0]] == _LANDMARKS.palate_seam_start_vertex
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

    lip = lip_loops(h).anchored(skin)
    edge = lip.perimeter()
    i = np.arange(len(edge))
    top = slice(0, len(lip.upper))
    bottom = slice(len(lip.upper), None)
    tip = len(lip.upper) - 1
    upper = i <= tip
    seam = frame.local(skin.xyz[edge]) * 1000
    su, sl = _stations(seam[top]), _stations(frame.local(skin.xyz[lip.lower]))
    s = np.r_[su, sl[-2:0:-1]]
    span = np.minimum(s, 1 - s)
    side = np.sign(0.5 - s)
    # Follow the arc around the arch rather than reusing the upper tooth
    # stations on the less densely sampled lower half.
    k = np.interp(span, [0, 0.05, 0.105, 0.152, 0.32, 0.5], [0, 3, 5, 6, 10, 14.5])
    x = np.interp(
        k,
        np.r_[0:14, 14.5],
        [26.6, 26.4, 26.0, 25.1, 24.0, 22.7, 21, 19.1, 17.2, 15.2, 13, 10.2, 7.5, 4.6, 0],
    )
    y = np.where(
        upper,
        np.interp(k, np.arange(8), [-69.9, -66.1, -62.8, -59.7, -57.2, -55.6, -54.1, -53.5]),
        np.interp(k, np.arange(8), [-70, -73.5, -76.5, -79.2, -81.5, -83.3, -85, -86.7]),
    )
    z = np.where(upper, 33.88 - 0.033 * x**2, 30.8 - 0.034 * x**2)
    z = np.where(k < 4, np.interp(k, np.arange(4), [12, 11, 11, 11.6]), z)
    ring = np.stack((side * x, y, z), -1)
    lower = smooth(-58, -78, y)[:, None]
    motion = mandible_motion(ring, lining=True) * lower
    canine = smooth(-66, -84, y) * smooth(25, 19, x) * smooth(7, 14, x)
    maxilla = smooth(-60, -55, y) * smooth(7, 14, x) * smooth(23, 19, x)
    for key, weight in (("jawOpen", 1.0), ("tongueOut", 0.33)):
        motion[CHANNELS.index(key)] += weight * lower * [0, 0.7, -2.1]
        motion[CHANNELS.index(key), :, 2] += weight * (1.72 * canine - 0.37 * maxilla)
    ring[:, 2] -= 0.90 * smooth(7, 25, x)
    ring[:, 0] *= 1 - 0.040 * smooth(18, 26, x)
    jaw, close = (CHANNELS.index(name) for name in ("jawOpen", "mouthClose"))
    rim = skin.morph[:, edge] @ frame.rotation.T * 1000
    # The upper wall is parallel to the sliding wet return. It clears
    # the entire travel of the opposing lip, including partial presses.
    weight = smooth(0.0, 0.015, span[top])
    height = np.minimum(15.0, ring[top, 1] - seam[top, 1])

    def wall(dy):
        return seam[top] + np.c_[np.zeros_like(dy), dy, 0.34 - _SEAL_SLOPE * dy]

    ring[top] = mix(ring[top], wall(height), weight[:, None])
    ring[[0, tip]] = seam[[0, tip]] + np.array([[0.42, 0.62, -0.40], [-0.42, 0.62, -0.40]])
    lower_jaw = skin.morph[jaw, lip.lower] @ frame.rotation.T * 1000
    gap = rim[jaw, top, 1] - np.interp(su, sl, lower_jaw[:, 1])
    travel = np.maximum(height, gap + 1.15)
    motion[close, top] = weight[:, None] * (wall(travel) + rim[close, top] - ring[top])
    # Carry the central wall back with the opening jaw. Otherwise the
    # forward pull of both rounding actions can push the mucosa through
    # the philtrum halfway between a pressed seal and an open vowel.
    setback = 0.35 + 0.55 * smooth(0.22, 0.36, span[top])
    motion[jaw, top, 2] += weight * setback * rim[jaw, top, 2]
    motion[close, bottom, 2] = 1.70 * smooth(6, 11, k[bottom])
    # Give both halves one continuous buccal fold. At the commissure
    # its movement is the actual rim trajectory, including vertical lift.
    corner = smooth(0.28, 0.035, span)
    for channel, name in enumerate(CHANNELS):
        if not name.startswith(("mouth", "jaw", "cheekPuff", "tongueOut")) or name in (
            "mouthClose",
            "mouthRollLower",
        ):
            continue
        if name in ("mouthPucker", "mouthFunnel"):
            gain = 0.95 if name == "mouthPucker" else 0.675
            motion[channel, top] = rim[channel, top] * [gain, gain * 0.5, gain]
        elif not name.startswith(("mouthLowerDown", "mouthUpperUp", "jawOpen", "tongueOut")):
            motion[channel, top] = rim[channel, top]
        if name.startswith(
            (
                "mouthSmile",
                "mouthFunnel",
                "mouthPucker",
                "mouthStretch",
                "mouthLeft",
                "mouthRight",
                "mouthDimple",
                "mouthFrown",
                "jaw",
                "tongueOut",
            )
        ):
            follow = rim[channel].copy()
            if name.startswith("mouthSmile"):
                follow[~upper] *= [0.62, 0.84, 0.58]
            motion[channel] = mix(motion[channel], follow, corner[:, None])
    wet = i + len(skin.xyz)
    inner = wet + len(i)
    # Join the lower vestibule at the two posterior palate cuts. Sending
    # a long diagonal from the canine to either cut folds the lining back
    # through itself as the mandibular floor descends.
    upper_mid, lower_mid = tip // 2, tip + (len(lip.lower) - 1) // 2
    seams = [
        (0, 0),
        (5, 7),
        (6, 9),
        (upper_mid, 17),
        (tip - 6, 25),
        (tip - 5, 27),
        (tip, 34),
        (tip + 1, 37),
        (lower_mid, 47),
        (len(edge) - 1, 57),
        (len(edge), 60),
    ]
    # Mirror the diagonals as well as the curves. Both lower returns
    # must leave their tip on the posterior side of the closing plane.
    faces = []
    for a, b in zip(i, np.roll(i, -1), strict=True):
        u, v, j, k = wet[a], wet[b], inner[a], inner[b]
        if upper_mid <= a < lower_mid:
            faces.extend(((u, v, k), (u, k, j)))
        else:
            faces.extend(((u, v, j), (v, k, j)))
    faces += stitch_rings(inner, rear, seams)
    # Use a dedicated interior chart and copy the exact rest and animated
    # coordinates at its join. No filtering of skin pigment into the throat.
    phase = np.pi * np.where(upper, s, 2 - s)
    uv = np.c_[np.cos(phase), np.sin(phase)]
    uv = ORAL_CENTER + np.vstack((uv * WET_RADII, uv * [0.021, 0.007]))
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
    skin.normal[wet] = skin.normal[edge]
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
            [-79, 2, 15.5, 1, -4],
            [-76, -5, 15.2, 3, -4],
            [-71, -10, 15, 6, -3.5],
            [-66, -9, 14.9, 9, -4],
            [-64.5, -5, 14.6, 12, -5],
            [-65, 0, 14.2, 15, -5],
            [-66.2, 5, 13.6, 18.5, -5.7],
            [-68.8, 9, 13.3, 20.5, -4.55],
            [-71.1, 12.6, 12.5, 20.15, -2.1],
            [-72.95, 14.8, 12.0, 21.65, 0.95],
            [-74.13, 15.2, 11.8, 22.35, 1.18],
            [-74.88, 13.3, 11.5, 22.8, -0.95],
            [-76.4, 10.5, 11.9, 20.8, 0.65],
            [-80.0, 6, 12, 9, -3.2],
        ]
    )
    y, z, width, extension, dy = section[:, :, None].transpose(1, 0, 2)
    u = np.linspace(-1, 1, len(origin))[None]
    t = np.linspace(0, 1, len(section))[:, None]
    top = smooth(0.17, 0.38, t) * smooth(0.91, 0.6, t)
    blade = smooth(0.36, 0.7, t)
    x = width * u
    sides = top * (2.0 * u**2 + 2.2 * u**6)
    center = top * 0.61 * np.exp(-((u / 0.135) ** 2))
    rest_y = y - center - sides * (1 - 0.80 * smooth(0.50, 0.74, t))
    rest_z = z - (1.8 + 3.6 * blade - 1.6 * smooth(0.85, 1, t)) * u**2
    pos = np.stack((x, rest_y, rest_z), -1)
    pos[0] = floor_mm
    tip = pos.copy()
    # Curl the anterior blade over the lower incisors, flattening the
    # central furrow and keeping the lateral margins behind the tip.
    crown = smooth(0.57, 0.64, t) * smooth(0.86, 0.79, t)
    tip[..., 1] = y + dy - center - sides + (3.6 * top * blade - 0.68 * crown) * u**2
    tip[..., 1] += 0.12 * blade * np.exp(-((u / 0.12) ** 2))
    tip[..., 2] = (
        z + extension - (1.8 + 5.05 * blade + 2.7 * smooth(0.48, 0.78, t) * smooth(1, 0.87, t)) * u**2
    )
    turn = smooth(0.56, 0.84, t) * smooth(0.98, 0.86, t)
    follow = smooth(0, 0.38, t)[..., None]
    d = np.broadcast_to(support[:, None], (52, *pos.shape)).copy()
    for key, target in (
        ("jawOpen", np.stack((0 * x, -13.4 - 4.2 * blade - 1.25 * turn + 0 * x, -8.7 + 0 * x), -1)),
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
    # Close both lateral margins with the existing section vertices.
    # Slightly bow the UV borders so these side triangles have area.
    side = np.array(
        [
            [1, 2, 5],
            [2, 3, 5],
            [3, 4, 5],
            [1, 5, 6],
            [1, 6, 7],
            [1, 7, 14],
            [7, 8, 14],
            [8, 13, 14],
            [8, 9, 13],
            [9, 12, 13],
            [9, 10, 12],
            [10, 11, 12],
        ]
    )
    edge = 7 + np.arange(len(section) - 1) * len(origin)
    border = edge[side - 1]
    f = np.vstack((f, border[:, ::-1], border + len(origin) - 1))
    uv = np.stack(np.broadcast_arrays(0.5 + (0.485 - 0.11 * t * (1 - t)) * u, 0.01 + 0.98 * t), -1)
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


def solve_oral_clearance(h, skin, arches, tongue, frame, fitted=None):
    """Validate final articulation, including both sides of the vestibule.

    The former support-plane solve modified already authored keys. Here
    the completed mesh is read-only. The decoded-asset audit additionally
    checks in-between frames, combined expressions and transported normals.
    """
    faces = lip_faces(h, skin)
    exterior = faces[(skin.uv[faces, 1] > 0.10).all(1)]
    rest = frame.local(skin.xyz) * 1000
    a, b, c = rest[exterior].transpose(1, 0, 2)
    bind = np.cross(b - a, c - a)
    minimum = np.inf
    for key in (None, *CHANNELS):
        pose = {} if key is None else {key: 1.0}
        xyz = frame.local(deform(skin, pose)) * 1000
        a, b, c = xyz[exterior].transpose(1, 0, 2)
        cross = np.cross(b - a, c - a)
        require((cross[:, 2] > 0).all() and ((cross * bind).sum(1) > 0).all(), f"Lip reversal at {key}")
        for actor in (*arches, tongue):
            other = frame.local(deform(actor, pose)) * 1000
            gap, contacts = surface_clearance(xyz[faces], other[actor.faces])
            require(not contacts and gap >= 1.0, f"{actor.name} at {key} clears lip by {gap:.4f} mm")
            minimum = min(gap, minimum)
    print(f"Oral surface clearance {minimum:.3f} mm over {len(faces)} final triangles")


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
        maps.append(np.column_stack((np.repeat(u, 3), np.tile([0.0, 0.5, 1.0], len(u)))))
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


def brow_positions(cam, side, count, *, subject=None):
    from scipy.interpolate import CubicSpline

    cfg = _FACE_CFG if subject is None else subject.face_geometry
    # The faint undertone remains on the skin. Trace the natural rise, arch
    # and narrow tail from the lower edge of the reference brows in pixels.
    knots = np.array(cfg.brow_left_knots_px, float)
    if side == "R":
        knots[:, 0] = cfg.brow_right_mirror_x - knots[:, 0]
        knots[:, 1] += cfg.brow_right_dy_px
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
                # End the lower follicles before the rolling temporal fold.
                # Split the widest central span to keep the density even.
                j = np.arange(5, 19) if upper else np.arange(7, 18)
                weights = np.tile([[1.0, 0.0], [0.0, 1.0]], (count, 1))
                for k in (5, 8) if upper else (3,):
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
                length = (0.00825 if upper else 0.00385) * spread * variation
                if upper:
                    length *= 0.37 + 0.63 * smooth(0, 0.40, a)
                else:
                    length *= (0.20 + 0.80 * smooth(0, 0.44, a)) * (1 - 0.29 * smooth(0.79, 1, a))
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
                # Distal samples can pick up a cheek triangle below the
                # arch. Both fallback cards follow only the brow and lids.
                morph[[not k.startswith(("brow", "eye")) for k in CHANNELS]] = 0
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
    station[-widths[-1] :] = 2.85 + 0.63 * np.cos(theta)
    i = station.astype(int)
    fraction = (station - i)[:, None]
    across = np.hstack((1 - t, t))
    blend = np.hstack(((1 - fraction) * across, fraction * across))
    cross = np.sin(np.pi * t)
    dome = 0.00014 * cross * np.sin(0.95 * np.pi * u**1.58)
    pp, mm, uv, normals_, faces = [], [], [], [], []
    for j, suffix in enumerate(("Left", "Right")):
        ids = anchors(skin, h.mirror[ring] if j else ring)
        span = np.hstack((ids.T[i], ids.T[i + 1]))
        p = bary(skin.xyz[span], blend)
        d = bary(skin.morph[:, span], blend)
        # Lift the extending plica clear of the fold, then curl its free
        # edge back into the tear lake. Keep the narrow duct anchored.
        offset = dome * np.array([0.12 if not j else -0.12, -0.16, 1.0])
        offset[:, 2:] += 0.00016 * u**2 - 0.00032 * u**4 * cross**0.62
        q = p + offset
        blink = CHANNELS.index("eyeBlink" + suffix)
        # Retract the free edge behind the seam into the tear lake.
        # Preserve a small, finite surface at the end of the closure.
        duct = ids[0, 3]
        shut = skin.xyz[duct] + skin.morph[blink, duct] + [0, 0.00039, -0.00035]
        d[blink] = shut + 0.08 * (q - q.mean(0)) - q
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


# Match the mean linear color of the decoded sclera at its visible return.
CONJUNCTIVA_COLOR = _FACE_CFG.conjunctiva_color
CONJUNCTIVA_ROUGHNESS = _FACE_CFG.conjunctiva_roughness


def _socket_hoops(sign):
    """Bulbar fold and fornix, in mm relative to the eye pivot.

    The front lip overlaps the pigment disk in projection. Its depth
    keeps the chords outside the swept cornea, even on a side glance.
    """
    t = np.arange(20) * np.pi / 10
    u = np.sin(t)
    x, y = -13.2 * np.cos(t), 10.1 * u - 0.52
    r = APEX_MM + 0.61 + 0.50 * abs(u)
    front = np.c_[x, y, np.sqrt(r**2 - x**2 - y**2)]
    front[[18, 19, 0, 1, 2]] = [
        [-10.40, -6.12, 6.68],
        [-10.18, -4.98, 7.22],
        [-10.69, -3.15, 7.25],
        [-11.08, -0.72, 7.50],
        [-10.75, 1.92, 8.20],
    ]
    front[8:14] = [
        [10.82, 2.28, 7.74],
        [12.50, 1.15, 4.12],
        [11.10, -1.05, 7.40],
        [12.66, -2.85, 3.20],
        [10.13, -4.61, 7.48],
        [7.78, -8.93, 7.52],
    ]
    # Spend fewer samples above and below the aperture. The six saved
    # vertices support the temporal lid fan and both posterior returns.
    fornix = [
        [-14.29, -1.95, -0.40],
        [-14.39, 6.65, -0.95],
        [-14, 19, -5.75],
        [0, 23, -6],
        [13, 20, -5.75],
        [14.48, 10.68, -5.48],
        [14, 2.10, -3.48],
        [13.21, -1.00, 0.40],
        [13.55, -3.85, -3.50],
        [13.70, -11, -6.40],
        [11.76, -16.99, -9],
        [0, -23, -6],
        [-14, -19, -5.75],
        [-12.60, -8.40, -1.20],
    ]
    canthus = [12.07, -1.05, 6.20]
    # Turn back inside the projected silhouette before joining the pole.
    y = np.array([-5.75, -1.05, 3.65])
    medial = np.c_[-np.sqrt(11.12**2 - y**2), y, np.full(3, -7.70)]
    temporal = [[10.96, 2.65, -7.86], [10.00, -5.10, -7.86]]
    return np.vstack((front, fornix, canthus, medial, temporal, [0, 0, -24])) * [sign, 1, 1]


def _socket_triangles():
    """Join the 40 lid samples to the bulbar fold, fornix and rear cap."""
    faces = []

    def stitch(loop, tips, stops):
        # Each tip fans over the loop up to its stop. A repeated stop
        # advances along the inner contour without consuming a rim edge.
        edges = iter(loop)
        a = next(edges)
        for j, (tip, stop) in enumerate(zip(tips, stops, strict=True)):
            faces.append((a, tip, tips[j - 1]))
            while a != stop:
                b = next(edges)
                faces.append((a, b, tip))
                a = b

    # The temporal rim (15..25) meets the canthus at 74. Split off
    # this fan so that 50 can follow the globe independently on blink.
    stitch(
        [37, 38, 39, *range(38)],
        [*range(40, 49), 50, 74, 50, *range(52, 60)],
        [1, 3, 5, 7, 9, 11, 13, 14, 15, 15, 25, 25, 26, 27, 29, 31, 33, 35, 37, 37],
    )
    faces.extend(((48, 50, 49), (49, 50, 51), (50, 52, 51)))
    stitch(
        [*range(40, 50), *range(51, 60), 40],
        range(60, 74),
        [41, 43, 44, 46, 47, 49, 49, 51, 51, 53, 54, 56, 57, 40],
    )
    # Shield the pole with the two returns. A direct fan from the
    # equator exposes the rear cap through the corners at oblique yaw.
    faces.extend(((73, 60, 75), (60, 76, 75), (60, 61, 76), (61, 77, 76)))
    faces.extend(((65, 66, 78), (66, 67, 68), (66, 68, 78), (68, 79, 78), (68, 69, 79)))
    rear = [75, 76, 77, *range(61, 66), 78, 79, *range(69, 74), 75]
    faces.extend((a, b, 80) for a, b in itertools.pairwise(rear))
    return np.array(faces)


def _socket_uv(rel, sign, inward):
    """Unroll the canthal folds in the orbital chart (0.02 UV per mm)."""
    x, y = rel[:, :2].T.copy()
    x *= sign
    # A planar projection doubles back at the equator. Give each turn
    # its own U station, from the lid rim through the posterior return.
    x[1:3] = [-14.30, -13.60]
    x[3:11] = x[30:37] = -12.60
    # The lower medial rim dips at 37. Keep U increasing on the narrow
    # triangle from 36 to 58 that becomes visible near profile.
    x[37] = -12.40
    x[11:16] = x[25:30] = 11.75
    x[40:46] = x[55:60] = -11.30
    x[46:55] = 11.30
    x[[49, 51]] = 11.20
    x[60:63] = x[72:74] = -11.10
    x[64:71] = 11.10
    x[67] = 11.15
    x[74] = 12.05
    x[75:78], x[78:80] = -10.95, 10.95
    # Follow the upper lid at its steepest inward glance. Route the
    # top and bottom of the rim outside the fold, and the rear cap
    # inside it, so even the triangles exposed in profile stay ordered.
    y[:16] += inward[:16, 1]
    y[10:12], y[29:31] = 11.0, -12.0
    y[31:37] -= 0.50
    y[62:65], y[65] = 8.50, 7.50
    y[69], y[70:73] = -8.50, -9.40
    return 0.5 + np.c_[x * sign, y] * [0.02, -0.02]


def socket_lining(h, head, pivots, frame):
    """Close the socket with an annulus sharing the exact skinned lid rim."""
    margin = feature_loops(h)[0]
    rim = np.r_[margin[0], margin[1, -2:0:-1]]
    verts, faces, ns, ds, maps = [], [], [], [], []
    for i, sign in enumerate((1, -1)):
        ids = anchors(head, rim if not i else h.mirror[rim])
        center = pivots[i]
        interior = _socket_hoops(sign)
        xyz = np.vstack((head.xyz[ids], center + interior @ frame.rotation * 0.001))
        d = np.zeros((len(CHANNELS), len(xyz), 3), float)
        d[:, :40] = head.morph[:, ids]
        suffix = ("Left", "Right")[i]
        u = np.sin(np.arange(20) * np.pi / 10)
        for name, gain in (
            ("eyeBlink", 1.7),
            ("eyeLookDown", 0.82),
            ("eyeLookUp", -0.46),
            ("browDown", -0.85),
        ):
            d[CHANNELS.index(name + suffix), 40:60] = gain * 0.001 * u.clip(0)[:, None] * frame.rotation[2]
        d[CHANNELS.index("eyeSquint" + suffix), 40:60] = 0.0013 * u.clip(max=0)[:, None] * frame.rotation[2]
        # The temporal fold retreats behind the narrowing aperture,
        # keeping its free edge inside the paired lid trajectories.
        blink = CHANNELS.index("eyeBlink" + suffix)
        d[blink, 45] -= 0.00042 * frame.rotation[2]
        d[CHANNELS.index("eyeLookDown" + suffix), 48:50] = 0
        d[CHANNELS.index("eyeSquint" + suffix), 53] -= 0.00022 * frame.rotation[2]
        look_in = CHANNELS.index("eyeLookIn" + suffix)
        inward = np.array([[-0.07, 0, 0.02], [-0.045, -0.10, 0.08], [-0.087, 0, 0.055], [-0.08, -0.10, 0.04]])
        d[look_in, [49, 50, 51, 74]] = (inward * [sign, 1, 1]) @ frame.rotation * 0.001
        # Roll the leading lip a few degrees with the globe. This clears
        # the oblique limbus without pulling a slit open in the front view.
        for channel, edge, angles in (
            (look_in, [40, 41], [-0.023, -0.020]),
            (CHANNELS.index("eyeLookOut" + suffix), [48, 50, 52], [0.045, 0.027, 0.015]),
        ):
            rest = interior[np.array(edge) - 40]
            x, y, z = rest.T
            yaw = sign * np.array(angles)
            c, s = np.cos(yaw), np.sin(yaw)
            turned = np.c_[x * c + z * s, y, z * c - x * s]
            d[channel, edge] = (turned - rest) @ frame.rotation * 0.001
        fold = np.array([48, 49, 50, 51, 52, 74])
        closed = np.array(
            [
                [11.67, 2.46, 7.38],
                [12.52, 1.45, 4.05],
                [12.10, -1.98, 5.97],
                [12.63, -3.20, 3.30],
                [11.47, -5.00, 6.15],
                [13.18, -1.52, 1.20],
            ]
        )
        d[blink, fold] = (closed * [sign, 1, 1] - interior[fold - 40]) @ frame.rotation * 0.001
        f = use_winding(xyz, _socket_triangles(), unit(center - xyz))
        rel = (xyz - center) @ frame.rotation.T * 1000
        # Continue the scleral equator normal through the entire fold.
        # Using the wall's depth here would turn the return away from light.
        radius = np.linalg.norm(rel[:, :2], axis=1).clip(min=1.0)
        n = unit(np.c_[rel[:, :2], 1.32 * radius]) @ frame.rotation
        uv = _socket_uv(rel, sign, d[look_in, :40] @ frame.rotation.T * 1000)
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


def _clearance_pairs(a, b):
    # Direct evaluation is cheaper than constructing a spatial index for
    # a handful of faces, and keeps the seam test usable with NumPy alone.
    if len(a) * len(b) <= 256:
        return np.indices((len(a), len(b))).reshape(2, -1)

    from scipy.spatial import cKDTree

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
    return i[keep], j[keep]


def surface_clearance(a, b, *, topology=None):
    """Exact surface minimum in mm and number of touching triangle pairs.

    A vertex pair gives an upper bound. Discard only boxes that cannot
    improve it. All remaining pairs get the full bidirectional test.
    Optional welded indices exempt touches at a shared seam from the
    contact count. The minimum still includes the shared boundary.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    require(len(a) and len(b) and np.isfinite(a).all() and np.isfinite(b).all(), "Invalid surface")
    i, j = _clearance_pairs(a, b)
    d2 = triangle_distance_squared(a[i], b[j])
    touches = d2 <= 1e-12
    if topology is not None and touches.any():
        left, right = topology
        first = left[i[touches]]
        second = right[j[touches]]
        touches[touches] = ~(first[:, :, None] == second[:, None, :]).any((1, 2))
    return float(np.sqrt(d2.min())), int(touches.sum())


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


def build_head(h, data, frame, cams, *, skin_vertices=_FACE_CFG.skin_vertices):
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
    line_mouth(h, skin, rear, frame, p, bindings)
    parts = [*eye_parts(h, p, frame), *arches, tongue]
    _close_lids(h, skin, frame)
    solve_oral_clearance(h, skin, arches, tongue, frame)
    parts = [
        skin,
        *parts,
        tear_line(h, skin, bindings),
        caruncles(h, skin),
        socket_lining(h, skin, data["joints"][2:], frame),
        *fiber_parts(h, skin, cams, bindings),
    ]
    count = sum(len(a.xyz) for a in parts)
    budget = split_budget(count, len(CHANNELS), 0)
    if not budget["passed"] or budget["head_morph_vram_mib"] > 5.8:
        raise ValueError(budget)
    return parts, bindings


def eye_map(h, front, side, mesh, glr):
    """Extract reference color in the frontal camera and synthesize a complete iris disk."""
    sclera = h.g["scleras"][mesh.source]
    radius = np.linalg.norm(mesh.uv - IRIS_UV_CENTER, axis=1)
    require(abs(radius[sclera].min() - IRIS_UV_RADIUS) < 1e-5, "Unexpected iris/sclera UV transition")
    eye = h.g[("left" if side == "L" else "right") + "_eye"]
    return iris_texture(front, glr["points"][0, eye[glr["ids"]]], side)


def lip_margin(size, h, skin):
    """Trace both wet edges on the actual lip UV chart."""
    import cv2

    ids = lip_loops(h).anchored(skin)
    uv = [np.rint(skin.uv[row] * size - 0.5).astype(np.int32) for row in ids]
    outside = np.ones((size, size), np.uint8)
    cv2.polylines(outside, uv, False, 0, 1)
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
    light = smooth(0.12, 0.69, y) * smooth(1.0, 0.84, y)
    light *= 1 - 0.85 * smooth(0.26, 0.49, abs(x - 0.5))
    hue = mix(np.array([65.0, 33.0, 34.0]), np.array([195.0, 115.0, 112.0]), light[..., None])
    groove = np.exp(-(((x - 0.5 + 0.004 * np.sin(19 * y)) / 0.029) ** 2))
    hue += ((7 + 8 * light) * papilla - 11 * groove * light)[..., None]
    return {"teeth_gums": teeth, "tongue": hue}


FIBER_SRGB = dict(_FACE_CFG.fiber_srgb)
FIBER_ROUGHNESS = dict(_FACE_CFG.fiber_roughness)
CREPE_ROUGHNESS = _FACE_CFG.crepe_roughness
CREPE_NORMAL_SCALE = _FACE_CFG.crepe_normal_scale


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


def crepe_maps(*, subject=None):
    """Periodic cross-woven silk crepe, with loosely twisted weft."""
    cfg = _FACE_CFG if subject is None else subject.face_geometry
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
    albedo = np.array(cfg.crepe_base_srgb, dtype=float) + (3.65 * h + slub + 1.4 * fuzz)[..., None]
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
