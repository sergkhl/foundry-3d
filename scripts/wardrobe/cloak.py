"""Continuous open survey cape, folded hood and four-chain cloth fallback."""

from itertools import pairwise

import numpy as np
from avatar_rig_kit._tooling import smooth, unit
from avatar_rig_kit.armpit_qa import load_npz_clip_transforms
from cloak_fit import (
    FEMININE,
    FEMININE_BRAID,
    FEMININE_COLLAR,
    FEMININE_FOLD,
    FEMININE_LINING,
    FEMININE_SIDE,
    FEMININE_TURN,
    HOOD_SECTION,
    MASCULINE,
    MASCULINE_BRAID,
    MASCULINE_COLLAR,
    MASCULINE_FOLD,
    MASCULINE_LINING,
    MASCULINE_SIDE,
    MASCULINE_TURN,
)
from patterns import Pattern, base_dir, theta
from surface import Surface

CLOTH = {
    "panelMesh": "Cloak_Panel",
    "yokeMesh": "Cloak_Yoke",
    "anchorBone": "upperChest",
    "vertexCount": 256,
    "pinUvVThreshold": 0.93,
    "maxDistanceM": 0.034,
    "particleRadiusM": 0.009,
    "damping": 0.036,
    "poseDamping": 0.168,
    "friction": 0.14,
    "substeps": 1,
    "iterations": 2,
    "stretchCompliance": 1e-5,
    "bendCompliance": 1.18,
    "hullBones": [
        "hips",
        "spine",
        "chest",
        "upperChest",
        "leftUpperLeg",
        "rightUpperLeg",
        "leftLowerLeg",
        "rightLowerLeg",
        "leftUpperArm",
        "rightUpperArm",
    ],
    "skinMarginM": 0.024,
    "fallback": "VRMC_springBone",
    "maxActivePanels": 1,
}


def fitted(b, xyz):
    p = np.array(xyz, float, copy=True)
    p[..., 0] *= b.pick(1.0, 0.855)
    p[..., 1] = (p[..., 1] - 1390) * b.pick(1, 0.89) + b.ay
    p[..., 2] *= np.where(p[..., 2] < 0, b.pick(1, 0.90), 1.0)
    return p


def relaxed_frame(b):
    """The yoke is cut in bind, with collar edges and insignia laid on Idle 00."""
    _, matrix = load_npz_clip_transforms(base_dir(b.base) / "clips/idle.npz", b.sk, max_frames=1)[0]
    matrix = np.linalg.inv(matrix[b.j["upperChest"]]) @ matrix
    matrix[:, :3, 3] *= 1000
    return matrix


def bind_points(laid, weights, transforms):
    """Recover bind coordinates using the same skin blend used at playback."""
    blended = np.einsum("vk,kij->vij", weights, transforms[:, :3])
    return np.linalg.solve(blended[:, :, :3], (laid - blended[:, :, 3])[:, :, None])[:, :, 0]


def mantle(p, b, panel, matrix):
    """Cut from the lowered shoulder out to a single free front edge.

    The back course uses the actual cloth vertices. There is no return
    beneath the arm. Only the cloth past this line continues to the ankle.
    """
    sides = {}
    for sign, side in ((-1, "right"), (1, "left")):
        pins = np.asarray(panel.points)[8:16] if sign > 0 else np.asarray(panel.points)[7::-1]
        grid = np.array(FEMININE if b.fem else MASCULINE, dtype=float)
        laid = grid[:, :, :3].reshape(-1, 3) * [sign, 1, 1] + [0, b.ay, 0]
        support = grid[:, :, 3:].reshape(-1, 2)
        weights = np.c_[1 - support.sum(1), support]
        bones = ["upperChest", side + "Shoulder", side + "UpperArm"]
        transforms = matrix[[b.j[n] for n in bones]]
        bind = bind_points(laid, weights, transforms)
        points = np.vstack([pins, bind])
        weights = np.vstack([np.tile([1, 0, 0], (len(pins), 1)), weights])
        idle = np.vstack([pins, laid])
        ids = p.add(points, "mantle")
        p.guides.setdefault("binding", []).append((ids, bones, weights))
        sides[sign] = ids.reshape(9, 8)
        cut_half(p, b, sign, ids, idle, weights, bones, transforms)
    bridge = np.column_stack((sides[-1][:3, 0], sides[1][:3, 0]))
    for a, c in pairwise(bridge):
        p.join(a, c, "gusset", 0, 1, wrap=False, flip=True)
    return sides


def cut_half(p, b, sign, ids, idle, weight, bones, transforms):
    """Inset a stitched facing around the entire free edge of the mantle.

    Measure the snaps on the relaxed edge. Fit the embroidery in a tangent
    plane on the deltoid and ease the piping around it, outside the medal.
    """
    grid = np.arange(72).reshape(9, 8)
    edge = np.r_[grid[-1], grid[7::-1, -1]]
    chord = np.diff(idle[edge], axis=0)
    arc = np.r_[0, np.cumsum(np.linalg.norm(chord, axis=1))]
    # Turn the outer seam. The first point is already on the sewn boundary.
    course = np.array(FEMININE_SIDE if b.fem else MASCULINE_SIDE, dtype=float)
    turn = course[:, :3] * [sign, 1, 1] + [0, b.ay, 0]
    w = np.c_[1 - course[:, 3:].sum(1), course[:, 3:]]
    bind = bind_points(turn, w, transforms)
    added = p.add(bind, "mantle")
    p.guides["binding"].append((added, bones, w))
    ids = np.r_[ids, added]
    idle = np.vstack([idle, turn])
    inset = np.r_[grid[0, 6], grid.size : len(ids)]
    chart = np.zeros((len(ids), 2))
    chart[edge, 0] = arc / 840
    # The inside course runs parallel to the edge. Ease the two corners
    # below the throat and where the cloth rolls over the shoulder.
    inside = np.r_[grid[7, :7], inset[::-1]]
    stations = np.r_[:7, 8:16]
    chart[inside, 0] = arc[stations] / 840
    width = np.linalg.norm(idle[inside] - idle[edge[stations]], axis=1)
    chart[inside, 1] = np.minimum(width / 190, 0.98)
    chart[inside[:7], 0] = np.interp([0, 0.54, 1.54, 2.57, 3.79, 5.15, 6.7], np.arange(len(arc)), arc) / 840
    chart[inside[:7], 1] = np.array([65, 114, 117, 115, 123, 122, 89]) * b.pick(1, 0.9) / 190

    # Project the relaxed fabric and shape the seam outside the embroidery.
    centre = idle[grid[5:7, 5:7]].mean((0, 1))
    around = idle[grid[4:8, 5:7].ravel()] - centre
    axis = np.linalg.svd(around, full_matrices=False)[2][-1]
    if sign * axis[0] < 0:
        axis = -axis
    across = unit(np.cross(axis, [0, 1, 0]))
    local = (idle - centre) @ np.array([-sign * across, np.cross(axis, across)]).T / b.pick(0.94, 0.84)
    # Leave the medal in the tangent plane. Ease the surrounding braid
    # over the shoulder crease into the facing, with the same guides at
    # both levels of detail. Each half has its own reflected local frame.
    guide = np.r_[grid[2:4, 3:7].ravel(), grid[4, 3:5], grid[5:7, 3], grid[7, 3:5], inset[2:5]]
    local[guide] = b.pick(MASCULINE_BRAID, FEMININE_BRAID)
    badge = (local + [160, 190]) / 376

    def patch(vertices, uv, tile):
        subset = np.asarray(vertices)
        if len(subset) == 3:
            p.face(ids[subset], uv, tile, flip=sign < 0)
            return
        # Choose the better diagonal on the draped, weight-bearing surface.
        q = idle[subset]
        e = np.roll(q, 1, axis=0) - q
        f = np.roll(q, -1, axis=0) - q
        n = np.cross(e, f)
        quality = np.linalg.norm(n, axis=1) / np.maximum.reduce([np.sum(x * x, 1) for x in (e, f, e - f)])
        quality[(n * n.mean(0)).sum(1) < 0] *= -1
        alternate = quality[::2].min() > quality[1::2].min()
        # Keep the diagonal on the back of the sleeve through a full swing.
        if vertices == [grid[1, 5], grid[1, 6], grid[0, 6], grid[0, 5]]:
            alternate = True
        for start in (1, 3) if alternate else (0, 2):
            tri = np.arange(start, start + 3) % 4
            p.face(ids[subset[tri]], np.asarray(uv)[tri], tile, flip=sign < 0)

    def facing(vertices):
        patch(vertices, chart[vertices], "facing")

    # The two stitched borders turn a single corner. They share the same
    # fabric vertices and stop exactly at the panel seam.
    for k, (a, c) in enumerate(pairwise(grid)):
        for j in range(7):
            quad = [c[j], c[j + 1], a[j + 1], a[j]]
            if k == 7:
                if j == 6:
                    for i in (-1, 0, 1):
                        facing([quad[i], quad[i + 1], inset[-1]])
                else:
                    facing(quad)
                continue
            if j == 6:
                facing([inset[k + 1], c[j + 1], a[j + 1], inset[k]])
                quad = [c[j], inset[k + 1], inset[k]]
                if k > 0:
                    quad.append(a[j])
            if k >= 2 and j >= 3:
                patch(quad, badge[quad], "badge" if sign < 0 else "shoulder")
            else:
                uv = [(i % 8 / 7, i // 8 / 8) if i < 72 else (0.934, (i - 71) / 8) for i in quad]
                patch(quad, uv, "mantle")


def curved(path, u):
    """Cubic Hermite spline through the laid-out tailoring stations."""
    a = np.asarray(path, float)
    t = abs(u) * (len(a) - 1)
    i = np.minimum(np.floor(t).astype(int), len(a) - 2)
    v = (t - i)[:, None]
    m = np.gradient(a, axis=0)
    p = (
        (1 - 3 * v**2 + 2 * v**3) * a[i]
        + v * (1 - v) ** 2 * m[i]
        + (3 * v**2 - 2 * v**3) * a[i + 1]
        + v**2 * (v - 1) * m[i + 1]
    )
    p[:, 0] *= np.sign(u)
    return p


def cap_hood(p, lip, flip):
    """Close a turned hem in its vertical section with well-shaped ears."""
    v = np.asarray(p.points)[lip]
    xy = np.c_[np.linalg.norm(v[:, ::2], axis=1), v[:, 1]]
    uv = (xy - xy.min(0)) / np.ptp(xy, axis=0) * 0.94 + 0.03
    factor = -1
    indices = list(range(len(lip)))
    while len(indices) >= 3:
        current = np.array(indices)
        ears = np.c_[np.roll(current, 1), current, np.roll(current, -1)]
        pts = xy[ears]
        d = np.roll(pts, -1, axis=1) - pts
        q = xy[current, None, None] - pts
        side = factor * (d[..., 0] * q[..., 1] - d[..., 1] * q[..., 0])
        area = factor * (d[:, 0, 0] * d[:, 1, 1] - d[:, 0, 1] * d[:, 1, 0])
        score = area / np.linalg.norm(d, axis=2).max(axis=1) ** 2
        occupied = (side > 1e-5).all(axis=-1).any(axis=0)
        score[occupied] = 0
        best = int(np.argmax(score))
        if score[best] < 0.01:
            raise ValueError(f"Collapsed hood cap {indices} {score[best]}")
        tri = ears[best]
        p.face(np.array(lip)[tri], uv[tri], "lining", flip=flip)
        indices.pop(best)


def hood(p, b, sides, matrix):
    """Sew a turned hood into the neckline, laying the bag on the back.

    Use radial sections so the two sides of the narrow roll stay apart
    through the turn. Most of the fullness is behind the nape.
    """
    neckline = np.r_[sides[-1][7:1:-1, 0], sides[1][2:8, 0]]
    count = b.lod(4, 2)
    # Extra stations on the two tight turns from shoulder to throat.
    # Keep the original gauge across the back of the hood.
    spans = np.full(11, count)
    ends = b.lod(2, 1)
    spans[:ends] *= 2
    spans[-ends:] *= 2
    stops = np.r_[0, np.cumsum(spans)]
    u = np.interp(np.arange(stops[-1] + 1), stops, np.linspace(-1, 1, 12))
    a = abs(u)
    # Stations on the actual neck edge. Fit the crown to the nape,
    # acromion and upper chest separately.
    knots = np.r_[0, np.arange(1, 12, 2) / 11]

    def curve(values):
        t = np.minimum(np.searchsorted(knots[1:], a), len(knots) - 2)
        h = knots[t + 1] - knots[t]
        s = (a - knots[t]) / h
        f = np.asarray(values, float)
        slope = np.gradient(f, knots)
        slope[0] = 0
        return (
            (1 - 3 * s * s + 2 * s**3) * f[t]
            + s * (1 - s) ** 2 * h * slope[t]
            + (3 * s * s - 2 * s**3) * f[t + 1]
            - s * s * (1 - s) * h * slope[t + 1]
        )

    alpha = np.interp(a, knots, (0, 0.154, 0.536, 1.201, 1.789, 2.304, 2.755)) * np.sign(u)
    pole = curve([1490, 1499, 1523, 1545, 1541, 1513, 1455])
    radius = curve([162, 162, 163, 162, 160, 157, 154])
    # Open the inside of the cowl behind the temples. The ease tapers to
    # zero inside the return, leaving the outline of the outer roll fixed.
    room = b.pick(0, 5) * smooth(0.30, 0.48, a) * (1 - smooth(0.69, 0.82, a))
    # The longer front locks pass the turn of the lip on a head tilt.
    room += b.pick(4, 0) * smooth(0.49, 0.67, a) * (1 - smooth(0.78, 0.92, a))
    drop = curve([215, 194, 95, 18, 17, 18, 23])
    spread = curve([91, 97, 95, 45, 19, 23, 28])
    back = 1 - smooth(0.17, 0.47, a)
    fold = 1 - smooth(0.18, 0.445, a)
    ids = []
    # lip, first shallow crease, second bias fold, point and hem turn
    roll = [
        (0, 0, 0, 0),
        (-0.5, -5, 0, 0),
        (3, -9, 0, 0),
        (9, -8, 0, 0),
        (12, -4, 0.025, 0.023),
        (12, 0, 0.110, 0.135),
        (8, 1, 0.169, 0.208),
        (17, 1, 0.507, 0.354),
        (17, 1, 0.562, 0.482),
        (10, 1, 0.608, 0.591),
        (9, 1, 0.648, 0.739),
        (17, 0, 0.969, 0.890),
        (10, 0, 1, 1),
        (6, -1, 0.966, 0.999),
    ]
    idx = np.arange(len(roll)) if not b.mobile else np.array([0, 2, 4, 6, 8, 9, 10, 12, 13])
    for k in idx:
        lip, dy, x, y = roll[k]
        wave = np.sin(10 * u + 0.26 * k) + 0.55 * np.cos(19 * u - 0.16 * k)
        height = pole - dy - y * drop + wave * (1 - a) * (2.5 + 6 * y) * (1 - 0.91 * smooth(0.24, 0.426, a))
        r = radius + lip + x * spread + fold * (2.3 + 5.0 * y) * np.sin(25 * u + 0.4 * k)
        # A supple bias fold, gathering more at one side of the crown.
        r += back * (1.4 + 4 * y) * np.sin(13 * u - 0.21 * k)
        warp = smooth(0.19, 0.49, a) * (1 - smooth(0.68, 0.99, a))
        height += (1 - smooth(0.08, 0.31, a)) * y
        r += 1.15 * np.sin(4 * np.pi * y + 0.53) * (0.97 - 0.72 * warp)
        r += 2.5 * smooth(0.34, 0.75, a) * np.sin(8 * u + 1.3 * y)
        # Soft diagonal creases are most pronounced in the unsupported
        # cloth below the turned edge, with a small bias at the nape.
        drape = smooth(0.11, 0.58, y) * back
        height += (5.8 * np.sin(16 * u + 4 * y) + 2.7 * np.sin(33 * u + 9 * y)) * drape
        r += 4.1 * np.sin(15 * u - 10 * y) * drape
        # The crown folds towards the nape. Let each crease fade out
        # where the cloth turns over the shoulder or meets the lining.
        g = (1 - smooth(0.15, 0.39, a)) * smooth(0.09, 0.34, y) * (1 - smooth(0.9, 1, y))
        turn = 12.15 * (y - 0.85 * a - 0.42 * u * a) + 0.33 * np.sin(23 * u)
        r += g * (12.5 * np.sin(turn) - 2 * np.cos(2 * turn + 1.2) + 3.1)
        height += g * (4.5 * np.sin(turn + 0.5))
        side = smooth(0.31, 0.54, a) * (1 - smooth(0.76, 0.955, a))
        front = smooth(0.29, 0.77, a) * (1 - smooth(0.818, 1, a))
        height -= 5.2 * front + 3.4 * side + 4.6 * front * y
        r -= 4.65 * side * (1 - y)
        nape = 1 - smooth(0.133, 0.331, a)
        fluting = np.sin(13 * u + 1.52) * 0.14
        r += nape * (1 + fluting) * (0, 0, 0, 0, 0, 0, 11, 35, 49, 29, 5, 16, 0, 0)[k]
        height -= 0.43 * nape * (0, 0, 0, 0, 0, 0, 12, 23, 25, 12, -7, 0, 0, 0)[k]
        # Turn one edge under at the shoulder.
        r += side * (2.8 * np.sin(10.5 * y + 1.64 * u) + 2.8) * smooth(0.17, 0.56, y) * np.sin(np.pi * y)
        height += side * (1.4 * np.sin(16 * u - 2.3 * y) + 7.4)
        height += 10.1 * np.exp(-(((a - 0.72) / 0.11) ** 2)) * y
        r += room * (1 - smooth(3, 9, k))
        strip = np.c_[r * np.sin(alpha), height, -r * np.cos(alpha)]
        cut = fitted(b, strip)
        cut[:, 2] -= b.pick(0, 19) * back * smooth(1470, 1370, height)
        ids.append(p.add(cut, "hood"))
    # Return the underside of the bag into the back of the fitted collar.
    # The eased edge follows the central seam across both shoulder blades.
    under = []
    for h, dist in (
        (10, [24, 21, 14, 4, 5, 6, 9]),
        (33, [33, 35, 28, 7, 9, 11, 14]),
    ):
        lift = -1.6 + (h + 1.6) * (1 - smooth(0.075, 0.221, a))
        rr = r - curve(dist)
        bottom = fitted(b, np.c_[rr * np.sin(alpha), height + lift, -rr * np.cos(alpha)])
        bottom[:, 2] -= b.pick(0, 19) * back * smooth(1470, 1370, height + lift)
        under.append(p.add(bottom, "hood"))
    # Ease the lining against the back of the neck.
    q = np.asarray(p.points)[under[-1]]
    outer = np.asarray(p.points)[ids[0]]
    portion = 0.49 * (1 - smooth(0.242, 0.467, a)) + 0.17 * smooth(0.242, 0.467, a)
    inner = q + (outer - q) * portion[:, None]
    inner[:, 2] -= 9 * (1 - smooth(0.16, 0.32, a))
    # Turn the lining in at the nape, just outside the seam allowances.
    stations = np.array(
        [
            [0, 1388, -197],
            [29, 1392, -196],
            [60, 1394, -190],
            [95, 1442, -179],
            [119, 1467, -164],
            [145, 1482, -140],
        ]
    )
    turn = fitted(b, curved(stations, np.clip(u * 11 / 5, -1, 1)))
    turn[:, 2] -= b.pick(0, 4.8 + 2.6 * (1 - smooth(0.04, 0.255, a)))
    turn[:, 2] += b.pick(2.14, 0.83) * (1 - smooth(0.11, 0.34, a))
    inner += (turn - inner) * (1 - smooth(0.212, 0.39, a))[:, None]
    under.append(p.add(inner, "hood"))
    collar_weight = settle(p, b, ids, under, idx, u, curve)
    chain = [ids[-1], *under]
    for start, end in pairwise(chain):
        p.join(start, end, "lining", 0, 1, flip=True, wrap=False)
    arc = [*ids, *under]
    # Cap the roll at the throat. These are cut sections, across
    # the thickness of the folded hem, attached to the lining.
    for j in (0, -1):
        lip = [int(course[j]) for course in arc]
        cap_hood(p, lip, j == 0)
        throat = sides[-1 if j == 0 else 1]
        p.face([throat[7, 0], lip[0], throat[8, 0]], [(1, 0), (0, 0), (0, 1)], "gusset", flip=j == 0)
        p.face([throat[8, 0], lip[0], lip[-1]], [(0, 1), (0, 0), (1, 0.42)], "gusset", flip=j == 0)
    us = (u + 1) * 0.5
    # The lining has finer longitudinal pleats than the shoulder seam.
    rim = neck_facing(p, b, matrix, ids[0], collar_weight[0], u, us)

    for i, (a, c) in enumerate(pairwise(neckline)):
        lo, count = stops[i], spans[i]
        r = rim[lo : lo + count + 1]
        for j in range(count):
            point = a if j < count // 2 else c
            t = lo if j < count // 2 else lo + count
            p.face([point, r[j], r[j + 1]], [(us[t], 0), (us[lo + j], 1), (us[lo + j + 1], 1)], "lining")
        p.face([c, a, r[count // 2]], [(us[lo + count], 0), (us[lo], 0), (us[lo + count // 2], 1)], "lining")
    for k, (a, c) in enumerate(pairwise(ids)):
        p.join(a, c, "hood", idx[k] / 13, idx[k + 1] / 13, flip=True, wrap=False)

    for row, (neck, shoulder) in zip(arc, collar_weight, strict=True):
        bind_fold(p, b, matrix, row, neck, shoulder)


def neck_facing(p, b, matrix, lip, collar_weight, u, us):
    """Sew a short return between the inner hood lip and the nape seam."""
    rim = lip.copy()
    at = abs(u) * 11
    active = np.flatnonzero(at < 6.95)
    r0 = np.array(p.points)[rim]
    sx = np.sign(u)

    def course(a):
        return np.interp(at, np.arange(len(a)), a)

    # Shoulder corner draws a shallower curve than the outer hood fold.
    dx = course([0, 0, 2, 3, 1, -1, -2, 0])
    dz = course(b.pick([11, 11, 11, 8, 5, 3, 1, 0], [6, 4, 4, 5, 4, 3, 1, 0]))
    dy = course(b.pick([11, 13, 13, 8, 5, 4, 3, 0], [12, 12, 13, 13, 10, 6, 4, 0]))
    # Shorten the inner return on the finer nape curve under the hair.
    dy -= b.lod(3.4, 0) * np.exp(-(((at - 3.55) / 0.55) ** 2))
    dz += b.lod(b.pick(2.5, 0), 0) * np.exp(-(((at - 3.5) / 0.29) ** 2))
    for scale, gravity in [(0.48, 0.18), (1.0, 0.62), (0.95, 1.0)] if not b.mobile else [(1.0, 0.70)]:
        path = r0 + np.c_[dx * sx * scale, -dy * gravity, dz * scale]
        out = rim.copy()
        out[active] = p.add(path[active], "hood")
        for j in range(active[0] - 1, active[-1] + 1):
            if rim[j] != out[j]:
                p.face([out[j], rim[j], rim[j + 1]], [(us[j], 0), (us[j], 1), (us[j + 1], 1)], "lining")
            if rim[j + 1] != out[j + 1]:
                p.face(
                    [out[j], rim[j + 1], out[j + 1]], [(us[j], 0), (us[j + 1], 1), (us[j + 1], 0)], "lining"
                )
        neck, shoulder = collar_weight
        bind_fold(p, b, matrix, out[active], neck[active], shoulder[active])
        rim = out
    return rim


def settle(p, b, ids, under, idx, u, curve):
    """Press the fine rolled edge onto the clavicles in the lowered pose."""
    amount = smooth(0.235, 0.452, abs(u))
    # Shoulder and front drawn in the relaxed gauge. Arc turns towards
    # the clasp in front of the clavicle, dropping the outer fold.
    x = curve(b.pick([0, 25, 83, 149, 160, 138, 56], [0, 22, 75, 135, 144, 120, 50])) * np.sign(u)
    y = curve(b.pick([1490, 1499, 1523, 1502, 1506, 1498, 1452], [1418, 1426, 1448, 1429, 1437, 1426, 1389]))
    z = curve(b.pick([-162, -160, -140, -70, -12, 66, 126], [-146, -145, -128, -70, -12, 65, 121]))
    mid = smooth(0.285, 0.494, abs(u)) * (1 - smooth(0.59, 0.75, abs(u)))
    y -= mid * b.pick(4.5, 3)
    x -= np.sign(u) * mid * b.pick(3, 1.2)
    fall = curve([0, 0, 0.34, 0.29, 0.11, 0.16, 0.46])
    span = curve([1, 1, 2.45, 0.98, 0.76, 0.81, 1.1])
    phi = np.arctan2(x, -z)
    turn = smooth(0.548, 1.0, abs(u))
    side = 1.0 - 0.21 * smooth(0.33, 0.54, abs(u)) * (1 - smooth(0.69, 0.93, abs(u)))
    # Adjust only the rear seven half-courses above the shoulder seam.
    at = abs(u) * 11
    gauge = np.arange(8)
    drop = np.interp(at, gauge, [16, 14, 17, 19, 14, 1, 0, 0])
    inset = np.interp(at, gauge, [0, 1.5, 2, 4, 7, 9, 5, 0])
    forward = np.interp(at, gauge, [2, 2, 4, 4, 6, 5, 3, 0])
    stations = np.array(b.pick(MASCULINE_COLLAR, FEMININE_COLLAR))
    side_shift, rest, bias, return_lift = (
        np.interp(at, np.arange(len(stations)), column) for column in stations.T
    )
    # Cross the shoulder on a doubled strip of cloth. The rear bag
    # keeps its deep pleats, narrowing to a flat turnover at the side.
    inner, outer, normal, support = fold_guides(b, u)
    use = smooth(4, 5, at)
    weights = []
    for index, row in zip([*idx, 14, 15, 16], [*ids, *under], strict=True):
        r, h, spread, thickness = HOOD_SECTION[index]
        f = r / 21
        # Loosen the diagonal grain towards the clavicle with a
        # slight, asymmetric crease. Fall along the rounded shoulder.
        dist = r * span * side
        lift = h + 1.9 * np.sin(10 * u + 3 * f) + 1.45 * np.sin(16 * u - 1.1 * f)
        height = y + lift - dist * fall + 4.0 * np.exp(-(((abs(u) - 0.73) / 0.089) ** 2))
        angle = phi + 0.14 * turn * np.sign(u)
        relaxed = np.c_[x + dist * np.sin(angle), height, z - dist * np.cos(angle)]
        old = np.array(p.points)[row]
        q = old + (relaxed - old) * amount[:, None]

        # Ease the upper edge towards the nape. Stop above the back
        # pleats so the low point of the collapsed hood stays put.
        ease = smooth(1410, 1490, (q[:, 1] - b.ay) / b.pick(1, 0.89) + 1390.0)
        slope = 1 - 0.62 * smooth(145, 184, -q[:, 2] / b.pick(1.0, 0.9))
        q[:, 1] -= drop * slope * ease
        q[:, 0] -= np.sign(u) * inset * ease
        q[:, 2] += forward * ease
        taper = np.exp(-(((at - 8.37) / 1.21) ** 2))
        q[:, 0] += np.sign(u) * 2.45 * taper
        q[:, 1] += 1.3 * taper
        falloff = 1 - (1 - smooth(0.1, 0.43, abs(u))) * smooth(3, 13, index)
        q[:, 0] += np.sign(u) * side_shift * falloff
        q[:, 1] += (rest + f * return_lift) * falloff
        q[:, 2] += bias * falloff
        pad = np.exp(-(((2 * at - 6.88) / 1.72) ** 2))
        tuck = smooth(115, 220, -q[:, 2] / b.pick(1, 0.90))
        q[:, 1] -= (
            pad
            * tuck
            * np.interp(
                index, [0, 3, 6, 7, 9, 10, 11, 12, 13, 15, 16], [0, 0, 3, 11, 10, 12, 31, 29, 29, 20, 8]
            )
        )
        q[:, 0] -= pad * tuck * (9 * smooth(5, 11, index)) * np.sign(u)

        # The two shallow creases share a centre surface across the
        # underside and face. Keep the throat end planar for its facing.
        gather = (1 - smooth(9.5, 11, at)) * np.sin(np.pi * spread)
        crease = 1.8 * np.sin(8.2 * spread + u * 3.6) + 0.8 * np.sin(13 * u)
        laid = inner + spread * (outer - inner) + normal * (thickness + gather * crease)[:, None]
        q += use[:, None] * (laid - q)
        # Soften the turn at the back of the clavicle.
        q[:, 1] += 3.0 * np.exp(-(((at - 4.12) / 0.68) ** 2))
        q[:, 1] += 1.0 * np.exp(-(((at - 3.64) / 0.84) ** 2)) * (1 - smooth(5, 12, index))
        # Ease the shoulder corner over two half stations on each side.
        ease = smooth(2.5, 3.8, at) * (1 - smooth(5, 6, at))
        ease *= (1 - smooth(4, 7, index)) * b.lod(0.7, 0.27)
        edge = q[:, 1]
        edge += ease * (0.5 * (np.roll(edge, 1) + np.roll(edge, -1)) - edge)
        # The lip responds to the neck, the outer fold to the clavicle.
        neck = (0.015 + 0.28 * smooth(4.0, 10.0, at)) * (1 - 0.71 * spread)
        neck *= 1 - (1 - smooth(2.8, 5, at)) * smooth(2, 8, index)
        shoulder = support * use * (0.32 + 0.68 * spread)
        weights.append((neck, shoulder))
        for i, point in zip(row, q, strict=True):
            p.points[i] = point
    # Ease the hidden lining over the shoulder blades. Leave the
    # triangular bag, its terminal fold and the crown untouched.
    lining = np.asarray(b.pick(MASCULINE_LINING, FEMININE_LINING))
    stations = np.linspace(-3.5, 3.5, len(lining))
    offsets = np.stack([np.interp(11 * u, stations, c) for c in lining.T], axis=1)
    for a, btm, shift in zip(under[-2], under[-1], offsets, strict=True):
        p.points[a] += shift[:3]
        p.points[btm][2] += shift[3]
    return weights


def fold_guides(b, u):
    """Follow the inner seam and free edge from the shoulder to the clasp."""
    stations = np.asarray(b.pick(MASCULINE_FOLD, FEMININE_FOLD))
    at = abs(u) * 11
    t = np.clip(2 * (at - 4), 0, len(stations) - 1)
    i = np.minimum(t.astype(int), len(stations) - 2)
    v = (t - i)[:, None]
    slopes = np.gradient(stations, axis=0)
    rails = (
        (1 - 3 * v**2 + 2 * v**3) * stations[i]
        + v * (1 - v) ** 2 * slopes[i]
        + (3 * v**2 - 2 * v**3) * stations[i + 1]
        + v**2 * (v - 1) * slopes[i + 1]
    )
    rails[:, [0, 3]] *= np.sign(u)[:, None]
    rails[:, [1, 4]] += b.ay
    inner, outer = rails[:, :3], rails[:, 3:6]
    if b.mobile:
        # On the coarse arc, a straight chord shortcuts the curved lip
        # beside the split gorget. Compensate at its two end stations.
        lip = smooth(8.75, 9.5, at) * (1 - smooth(10, 11, at))
        inner[:, 2] += b.pick(0.9, 2.45) * lip
    # Normal of the bias cut. The turn rolls from lateral at the
    # shoulder to anterior at the chest, without a vertical inside wall.
    turn = smooth(6.5, 11, at) * np.pi / 2
    normal = unit(np.c_[np.cos(turn) * np.sign(u), 1.55 - 0.62 * smooth(9, 11, at), np.sin(turn)])
    return inner, outer, normal, rails[:, 6]


def bind_fold(p, b, matrix, row, neck, shoulder):
    """Skin both faces of the thin fold with the same smoothly varying blend."""
    ids = np.asarray(row)
    points = np.array([p.points[i] for i in ids])
    left = points[:, 0] > 0
    bones = ["upperChest", "neck", "leftShoulder", "rightShoulder"]
    weights = np.c_[1 - neck - shoulder, neck, shoulder * left, shoulder * ~left]
    bind = bind_points(points, weights, matrix[[b.j[n] for n in bones]])
    for i, point in zip(ids, bind, strict=True):
        p.points[i] = point
    p.guides["binding"].append((ids, bones, weights))


# Let the seam turn from the back to the outer arm. The last column
# on each side is a free edge all the way down to the ankle binding.
TRAIN_U = np.r_[0, np.linspace(0.142, 0.858, 14), 1]


def train(b):
    """A single open sheet with a sewn shoulder line and a free vertical hem.

    One half course runs from the middle back to the leading edge. The
    longer centre pleats follow gravity. The side folds turn forward past
    the elbows, leaving the space in front of both hands entirely open.
    All distances are in millimetres in the relaxed upper chest frame.
    """
    p = Pattern("survey-cloak", "Cloak_Panel")
    # Cross sections from the centre of the back around one flank.
    # Each station gives X, height and depth across eight pleats.
    cuts = {
        0: (
            [24, 73, 134, 194, 249, 330, 361, 389],
            [1351.8472, 1348.8588, 1354, 1358, 1358, 1308, 1270, 1203],
            [-200, -194, -181, -177, -182, -213, -230, -186],
        ),
        1: (
            [26, 77, 146, 201, 258, 348, 374, 400],
            [1288, 1285, 1290, 1299, 1307, 1247, 1181, 1121],
            [-207, -195, -190, -207, -229, -242, -243, -173],
        ),
        2: (
            [27, 84, 158, 211, 273, 348, 390, 416],
            [1222, 1221, 1225, 1233, 1232, 1186, 1101, 1041],
            [-222, -208, -198, -235, -270, -259, -243, -143],
        ),
        3: (
            [29, 88, 167, 221, 283, 347, 399, 421],
            [1153, 1152, 1153, 1156, 1151, 1112, 1025, 971],
            [-236, -217, -198, -239, -262, -255, -225, -99],
        ),
        4: (
            [31, 90, 174, 227, 286, 352, 409, 420],
            [1080, 1078, 1078, 1073, 1064, 1043, 950, 902],
            [-245, -226, -214, -236, -244, -239, -195, -49],
        ),
        6: (
            [32, 94, 182, 233, 294, 357, 414, 410],
            [926, 924, 923, 916, 904, 882, 800, 776],
            [-256, -226, -219, -232, -233, -199, -122, 54],
        ),
        8: (
            [33, 94, 184, 238, 298, 362, 418, 400],
            [766, 765, 762, 755, 743, 742, 650, 617],
            [-250, -222, -205, -218, -215, -173, -84, 100],
        ),
        10: (
            [33, 95, 194, 245, 305, 368, 425, 393],
            [599, 597, 594, 588, 578, 589, 571, 536],
            [-232, -197, -182, -196, -192, -145, -53, 113],
        ),
        13: (
            [35, 97, 205, 255, 313, 380, 433, 386],
            [355, 352, 350, 345, 338, 335, 334, 341],
            [-215, -185, -162, -171, -174, -118, -30, 117],
        ),
        15: (
            [36, 99, 213, 262, 318, 389, 439, 381],
            [202, 199, 196, 193, 188, 186, 190, 188],
            [-207, -179, -157, -162, -158, -104, -19, 127],
        ),
    }
    data = np.asarray(list(cuts.values()))
    keys = np.array(list(cuts))
    fit_x = b.pick(1, [0.91, 0.91, 0.893, 0.876, 0.86, 0.856, 0.855, 0.855])
    # Round the hem on a continuous arc. The corner chords match
    # the other gores and both corners carry an inward diagonal.
    hemline = np.array(
        [
            [33, 99, 165, 231, 297, 362, 420, 461],
            [202, 200, 199, 196, 194, 196, 210, 243],
            [-194, -191, -185, -174, -154, -127, -101, -65],
        ],
        dtype=float,
    ).T
    hemline[:, 0] *= b.pick(1, 0.855)
    hemline[:, 2] *= b.pick(1, 0.986)
    rows = []
    for k in range(16):
        i = np.searchsorted(keys, k)
        j = max(0, i - 1)
        mix = (k - keys[j]) / max(1, keys[i] - keys[j])
        x, y, z = data[j] * (1 - mix) + data[i] * mix
        # The relaxed bias eases into opposite creases toward the hem.
        gather = smooth(1, 6, k) * 0.78
        sweep = smooth(7, 15, k) * 0.84
        x += gather * np.array([-2, 1, 2, -6, 6, -3, 2, 2]) + sweep * np.array([0, 0, 1, 3, 5, 4, -3, 0])
        z += gather * np.array([-3, 6, 7, -12, 9, -6, 2, -2])
        z[:2] += smooth(10, 15, k) * np.array([17, -15.7])
        x *= fit_x
        if b.fem:
            z *= np.interp(k, [0, 2, 7, 15], [0, 0.08, 0.68, 1]) * np.array(
                [0, 0, 0.02, 0.07, 0.1, 0.1, 0.1, 0.15]
            ) + np.array([0.99, 0.99, 0.97, 0.92, 0.89, 0.88, 0.88, 0.85])
        halves = []
        for sign in (-1, 1):
            u = np.array([1, 3, 5, 7, 9, 11, 13, 15]) * sign / 15
            pos = np.c_[x * sign, y, z]
            pos[:, 0] += 3.8 * np.sin(12 * u + 2.6 * k / 15) * smooth(1, 14, k)
            pos[:, 2] += 3.2 * np.sin(14 * u + 3.6 * k / 15) * smooth(1, 9, k)
            # Fan out the long gores before turning the hem. The leading
            # corner sits on the same arc as its neighbours, so the sweep
            # of the lower stay does not pull a full extra pleat under it.
            hem = hemline.copy()
            hem[:, 0] *= sign
            hem[:, 1] += (15 - k) * 78.5 + 3 * np.cos(6 * u + 0.32)
            pos += (hem - pos) * smooth(6, 15, k)
            pos[:, 1] *= b.pick(1, 0.956)
            halves.append(pos[::sign])
        rows.append(np.vstack(halves))
    # Ease both open edges back into the trailing hem. The forward turn
    # at the hip can swing below the binding on the return stroke even
    # when the two bottom corners stay level.
    sweep = np.array([0, 0, 0, 2, 10, 24, 43, 62, 72, 67, 52, 36, 20, 8, 2, 0])
    lift = np.array([0, 0, 0, 0, 0, 2, 6, 10, 12, 10, 7, 4, 1, 0, 0, 0])
    for row, back, up in zip(rows, sweep * b.pick(0.89, 1.02), lift * b.h, strict=True):
        row[[0, -1], 2] -= back
        row[[0, -1], 1] += up
    # Bias the V spacing where the recessed snaps cross the longer gores.
    # The pinned pair must stay on the upper side of the runtime threshold.
    along = [
        1,
        0.971,
        0.834,
        0.799,
        0.667,
        0.631,
        0.60,
        0.461,
        0.433,
        0.402,
        0.261,
        0.229,
        0.202,
        0.066,
        0.035,
        0,
    ]
    p.loft(rows, "train", "cloth", wrap=False, us=TRAIN_U, vs=along)
    return p


# Two raised pairs hold the throat. Below them the metal is recessed
# into the flexible binding so the rim can follow the deltoid.
TOGGLES = (
    (0.037, 0.078),
    (0.110, 0.078),
    (0.039, 0.222),
    (0.112, 0.222),
    (0.219, 0.078),
    (0.350, 0.078),
    (0.497, 0.070),
    (0.680, 0.066),
)


def hardware(p, b):
    """Set paired shank buttons on the same triangles as the buttonholes."""
    fabric = Surface(p)
    for sign in (-1, 1):
        buttons = fabric.sample(TOGGLES[:4], "facing", sign)
        for number, (point, face, w) in enumerate(
            zip(buttons.position, buttons.face, buttons.weights, strict=True)
        ):
            start = len(p.points)
            a, c, d = fabric.v[face]
            axis = unit(np.cross(c - a, d - a))
            across = unit(np.cross((0, 1, 0.14), axis))
            up = np.cross(axis, across)
            t = theta(b.lod(12, 8))
            arc = np.sin(t)[:, None] * across - np.cos(t)[:, None] * up
            radius = b.pick(8.1, 7.5) * (1 if number < 2 else 0.76)
            if b.mobile:
                ring = p.add(point + axis * 5.4 + radius * 1.05 * arc, "clasp")
                p.cap(ring, "metal", flip=True, inset=-2.9)
                p.cap(ring, "clasp", inset=1.6)
            else:
                rows = [
                    point + axis * 1.8 + 1.9 * arc,
                    point + axis * 4.0 + radius * 0.87 * arc,
                    point + axis * 5.9 + radius * arc,
                    point + axis * 7.6 + radius * 0.83 * arc,
                ]
                rings = p.loft(rows, "clasp", "metal")
                p.cap(rings[0], "metal", flip=True)
                p.cap(rings[-1], "clasp", inset=0.72)
            p.guides.setdefault("stays", []).append((np.arange(start, len(p.points)), face, w))


def idle_surface(p, b, matrix):
    """Press the yoke in its relaxed drape.

    Weight the curved shoulder by the angle of each stitch.
    Back out the weighted skin matrix before writing bind-pose normals.
    """
    vertices = np.array(p.points)
    linear = np.zeros((len(vertices), 3, 3))
    xyz = np.empty_like(vertices)
    for idx, joints, weights in p.guides["binding"]:
        transform = np.einsum("ni,ijk->njk", weights, matrix[[b.j[name] for name in joints], :3])
        linear[idx] = transform[:, :, :3]
        xyz[idx] = np.einsum("nij,nj->ni", transform, np.c_[vertices[idx], np.ones(len(idx))])
    triangles = p.triangles()[0]
    points = xyz[triangles]
    a = np.roll(points, -1, axis=1) - points
    c = np.roll(points, 1, axis=1) - points
    normal = np.cross(a, c)
    area = np.linalg.norm(normal, axis=-1)
    angles = np.arctan2(area, (a * c).sum(2))
    n = np.zeros_like(xyz)
    np.add.at(n, triangles, normal * (angles / area.clip(1e-9))[:, :, None])
    n = unit(n)
    # Blend neighbouring directions over the bias cut on the upper arm.
    adjacent = np.zeros_like(n)
    np.add.at(adjacent, triangles, np.roll(n[triangles], 1, axis=1) + np.roll(n[triangles], -1, axis=1))
    n = unit(n * 0.67 + unit(adjacent) * 0.33)
    return xyz, n, linear


def shoulder(p, b, matrix):
    """Round the shoulder turn without cutting any extra cloth pins.

    Phong interpolation in the lowered pose keeps the curvature continuous
    between sparse crease controls. Use exactly one midpoint on both sides
    of a UV cut and transform it back with its own blended skin matrix.
    """
    vertices = np.array(p.points)
    positions, normal, _ = idle_surface(p, b, matrix)
    support = np.zeros((len(vertices), 3))
    for group, _, weights in p.guides["binding"]:
        support[group] = weights
    net = np.arange(72).reshape(9, 8)
    crown = np.r_[net[2:, 4:].ravel(), net[8, :4], 73:79]
    # Avoid a midpoint across the front dart where the shoulder rolls
    # forward over the chest in the high reach.
    crown = np.setdiff1d(crown, [net[7, 4]])
    if b.mobile:
        crown = np.r_[net[8, :], net[1:8, 7], net[4:8, 5:7].ravel()]
    # Refine the free edge up to its last pin on both tiers.
    crown = np.r_[crown, net[:2, 7]]
    chosen = set(crown) | set(crown + len(vertices) // 2)
    edges = {}

    # The free edge turns from the moving arm onto the pinned back.
    # Cut the half stations on that arc explicitly. Averaging its skin
    # at the back of the arm would pinch the binding as it swings.
    hem = np.asarray(b.pick(MASCULINE_TURN, FEMININE_TURN))
    turn = {}
    for sign, offset in ((-1, 0), (1, len(vertices) // 2)):
        border = net[: len(hem) + 1, -1] + offset
        for pair, station in zip(pairwise(border), hem, strict=True):
            x, y, z, clavicle, arm = station
            turn[pair] = (
                np.array([sign * x, b.ay + y, z]),
                np.array([1 - clavicle - arm, clavicle, arm]),
            )

    def midpoint(i, j):
        key = tuple(sorted((i, j)))
        if key not in edges:
            side = "left" if vertices[i, 0] > 0 else "right"
            bones = ["upperChest", side + "Shoulder", side + "UpperArm"]
            if key in turn:
                q, weights = turn[key]
            else:
                weights = (support[i] + support[j]) * 0.5
                q = (positions[i] + positions[j]) * 0.5
                correction = ((positions[[i, j]] - q) * normal[[i, j]]).sum(1)
                along = (normal[[i, j]] * correction[:, None]).mean(0)
                q += along * min(0.61, 2.1 / max(1e-6, np.linalg.norm(along)))
            m = np.einsum("j,jik->ik", weights, matrix[[b.j[g] for g in bones]])
            point = np.linalg.solve(m[:3, :3], q - m[:3, 3])
            v = p.add(point, "mantle").item()
            p.guides["binding"].append(([v], bones, weights[None]))
            edges[key] = v
        return edges[key]

    faces, tiles, charts = p.faces, p.tiles, p.charts
    p.faces, p.tiles, p.charts = [], [], []

    def add(face, uv, tile):
        p.faces.append(tuple(face))
        p.charts.append(uv)
        p.tiles.append(tile)

    for face, tile, uv in zip(faces, tiles, charts, strict=True):
        count = len(chosen.intersection(face))
        if count < 2:
            add(face, uv, tile)
            continue
        if count == 2:
            k = next(i for i, j in enumerate(face) if j not in chosen)
            c, a, d = face[k:] + face[:k]
            w, u, v = uv[k:] + uv[:k]
            mid = midpoint(a, d)
            q = (np.asarray(u) + v) * 0.5
            add([a, mid, c], [u, q, w], tile)
            add([mid, d, c], [q, v, w], tile)
        else:
            mids = [midpoint(face[i], face[(i + 1) % 3]) for i in range(3)]
            miduv = (np.asarray(uv) + np.roll(uv, -1, axis=0)) * 0.5
            for i in range(3):
                add([mids[i - 1], face[i], mids[i]], [miduv[i - 1], uv[i], miduv[i]], tile)
            add(mids, miduv, tile)


def lower_nape(p, b, start=0):
    """Seat the upper back and its hood together, tapering above the pleats."""
    points = np.asarray(p.points[start:])
    x, y, z = points.T
    width = np.abs(x) / b.pick(1, 0.855)
    back = smooth(42, 110, -z / b.pick(1, 0.90)) * (1 - smooth(112, 175, width))
    back *= smooth(24, 103, (y - b.ay) / b.pick(1, 0.89))
    y -= back * b.pick(20, 15) * (0.62 + 0.38 * smooth(7, 78, np.abs(x)))
    z -= back * b.pick(7, 2) * (1 - smooth(34, 86, np.abs(x)))
    if start:
        # Keep the rear ridge below the turned edge as the chest leans.
        # Lower all layers together so the pleats retain their separation.
        depth = -z / b.pick(1, 0.90)
        ridge = smooth(56, 107, width) * smooth(147, 197, depth)
        turn = smooth(114, 134, width) * smooth(94, 170, depth)
        ridge += 0.56 * turn * (1 - ridge)
        ridge *= smooth(-39, 48, (y - b.ay) / b.pick(1, 0.89))
        y -= b.pick(19, 17) * ridge
    p.points[start:] = list(points)


def drape(p, b):
    panel = train(b)
    matrix = relaxed_frame(b)
    sides = mantle(p, b, panel, matrix)
    shoulder(p, b, matrix)
    lower_nape(p, b)
    _, relaxed, linear = idle_surface(p, b, matrix)
    normal = unit(np.linalg.solve(linear, relaxed[:, :, None])[:, :, 0])
    press = (np.arange(len(normal)), normal)
    first = len(p.points)
    hood(p, b, sides, matrix)
    lower_nape(p, b, first)
    hardware(p, b)
    # Continue the normal field over the sewn edge. Runtime simulation
    # rebuilds these normals from the welded triangles of the train.
    vertices = np.asarray(panel.points)
    f, _, _ = panel.triangles()
    a, c, d = vertices[f].transpose(1, 0, 2)
    normals = np.zeros_like(vertices)
    area = np.cross(c - a, d - a)
    for index in f.T:
        np.add.at(normals, index, area)
    seam = {tuple(pos): i for i, pos in enumerate(p.points)}
    pins = np.array([seam[tuple(point)] for point in vertices[:16]])
    # Both sides of the seam must shade like the same panel, including
    # when the live solver recalculates normals. Each fitting pass retains
    # 8 percent of its input. Limit the residual on the sewn row to less
    # than 0.001 degrees without disturbing the surrounding fabric.
    cloth = unit(normals)
    shared = cloth[:16]
    passes = 5
    p.guides["polish"] = [press] + [(pins, shared)] * passes
    panel.guides["polish"] = [(np.arange(len(vertices)), cloth)] + [(np.arange(16), shared)] * (passes - 1)
    return [p, panel]


def spring_rig(b, train_v):
    """Four two-segment chains plus four terminal handles on the chest.

    Each stay transmits the swept contact of the lower leg through a
    band of columns. Only eight weighted joints enter the skin palette.
    """
    if np.shape(train_v) != (CLOTH["vertexCount"], 3):
        raise ValueError("Drape weights require the original welded 16 by 16 cut")
    columns = (0, 5, 10, 15)
    chains = np.zeros((4, 3, 3))
    # The outside stays pivot farther forward over the flanks. Their
    # delayed response keeps the hem level as the two centre stays
    # transmit the heel strike up the back pleats.
    inner = 0.035 * b.pick(1, 0.90)
    outer = 0.088 * b.pick(1, 0.90) + 0.040
    for i, x in enumerate((-outer, -inner, inner, outer)):
        side = i in (0, 3)
        chains[i, :, 0] = x
        chains[i, :, 1] = np.array([1.318 if side else 1.288, 0.454, 0.144]) * b.pick(1, 0.956)
        # Put the outer stays behind the knee's swept centreline even on
        # the shorter fit. A stay on the leg side of that line can escape
        # forwards and snap back across the knee at the next contact.
        # The inner terminal is a contact handle. Keep it behind the
        # cloth so the idle calf collider does not lift the rolled edge.
        depth = [0.004, -0.165, -0.210] if side else [-0.176, -0.221, -0.288]
        chains[i, :, 2] = np.array(depth) * b.pick(1, 0.981)
    weights = np.zeros((256, 72))
    row, col = np.indices((16, 16)).reshape(2, -1)
    # Ramp across more courses near the free edge to avoid a hard
    # hinge between the pinned rows and the moving cloth.
    rim = smooth(1.5, 7.5, abs(col - 7.5))
    t = np.clip((row - 1) / (3.2 + 7.3 * rim), 0, 1)
    t = t + 0.28 * (t * t * (3 - 2 * t) - t)
    weights[:, b.j["upperChest"]] = 1 - t
    tips = smooth(9, 15, row)
    for i, c in enumerate(columns):
        alpha = np.clip(1 - abs(col - c) / 5, 0, 1)
        ease = alpha * alpha * (3 - 2 * alpha)
        alpha = (alpha + (ease - alpha) * 0.75 * tips) * t
        weights[:, 64 + 2 * i] = alpha * (1 - tips)
        weights[:, 65 + 2 * i] = alpha * tips
    fall = np.clip((row - 1) / 14, 0, 1)
    edge = smooth(0.18, 0.88, abs(col - 7.5) / 7.5)
    freedom = fall ** (1.38 - 0.45 * edge * (1 - smooth(6, 13, row)))
    color = np.repeat(freedom[:, None], 3, axis=1)
    return chains, weights, color


def add_drape_rig(b, nodes, chains):
    """Return the VRM extension in node index space, with local colliders."""
    root = b.j["upperChest"]
    springs = []
    for i, chain in enumerate(chains):
        joints = []
        for k, pos in enumerate(chain):
            parent = root if k == 0 else 64 + 2 * i + k - 1
            idx = int(64 + 2 * i + k if k < 2 else 72 + i)
            offset = pos - (chain[k - 1] if k else b.pivots[root])
            nodes[parent].setdefault("children", []).append(idx)
            nodes[idx] = {"name": f"survey_drape_{i}_{k}", "translation": offset.tolist()}
            limit = {
                "spherical": {"pitch": [-0.065, 0.641] if k == 0 else [-0.049, 0.405], "yaw": [-0.017, 0.017]}
            }
            joints.append(
                {
                    "node": idx,
                    "hitRadius": 0.009,
                    "stiffness": (5.022, 2.635, 1.86)[k],
                    "gravityPower": (4.123, 1.023, 0.899)[k],
                    "gravityDir": [0, -1, 0],
                    "dragForce": 0.75,
                    "extensions": {"VRMC_springBone_limit": {"specVersion": "1.0", "limit": limit}},
                }
            )
        springs.append({"name": f"Drape_{i}", "center": root, "joints": joints, "colliderGroups": [0, 1]})

    colliders = []

    def capsule(name, offset, target, radius):
        shape = {"offset": offset, "tail": target, "radius": radius}
        colliders.append({"node": b.j[name], "shape": {"capsule": shape}})

    capsule("upperChest", [-0.076, -0.015, -0.003], [0.076, -0.015, -0.003], b.pick(0.135, 0.117))
    capsule("spine", [0, 0.135, 0], [0, -0.1, 0], b.pick(0.123, 0.103))
    colliders.append(
        {"node": b.j["hips"], "shape": {"sphere": {"offset": [0, -0.046, -0.005], "radius": 0.145}}}
    )
    for side in ("left", "right"):
        for joint, end, radius in (("UpperLeg", "LowerLeg", 0.115), ("LowerLeg", "Foot", 0.089)):
            name = side + joint
            target = (b.pivots[b.j[side + end]] - b.pivots[b.j[name]]).tolist()
            capsule(name, [0, 0, 0], target, radius * b.pick(1, 0.95))
    # Transverse capsule sections trace the sweep from the knee to the
    # heel. Keep neighbouring gores on the same side of a passing foot.
    for side in ("left", "right"):
        for y in (0.044, 0.106, 0.175, 0.244, 0.313, 0.382, 0.426):
            h = -y * b.pick(1, 0.953)
            capsule(
                side + "LowerLeg",
                [-0.32, h, 0.036],
                [0.32, h, 0.036],
                (0.216 + 0.078 * y + 0.102 * np.exp(-(((y - 0.224) / 0.123) ** 2))) * b.pick(1, 0.965),
            )
        capsule(side + "Foot", [-0.32, 0.035, 0.105], [0.32, 0.035, 0.105], b.pick(0.350, 0.335))
        capsule(side + "Foot", [-0.32, -0.083, -0.063], [0.32, -0.083, -0.063], b.pick(0.221, 0.215))
    groups = [
        {"name": "Torso", "colliders": [0, 1, 2]},
        {"name": "Legs", "colliders": list(range(3, len(colliders)))},
    ]
    return {"specVersion": "1.0", "springs": springs, "colliders": colliders, "colliderGroups": groups}
