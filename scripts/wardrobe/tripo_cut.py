"""Source-driven retopology in Y-up millimetres.

The reconstructed rings remove the non-manifold input seams. Each point
keeps its native surface position and projection axis for reprojection to
the original PBR maps. Only the UV cuts split vertices in the packed mesh.
"""

from __future__ import annotations

import itertools

import numpy as np
from avatar_rig_kit._tooling import smooth, unit
from patterns import GARMENTS, Pattern, spow, theta

# Design units are texels on desktop. All offsets include mip gutters.
RECTS = {
    "upper": (6, 6, 808, 1018),
    "sole": (820, 6, 1018, 513),
    "tread": (820, 526, 1018, 580),
    "binding": (820, 595, 1018, 630),
    "leg": (6, 6, 703, 698),
    "seat": (6, 710, 703, 944),
    "band": (6, 956, 1018, 1018),
    "sling": (715, 6, 769, 944),
    "dial": (781, 6, 1018, 243),
    "case": (781, 255, 1018, 515),
    "gusset": (781, 527, 1018, 626),
    "vial": (781, 638, 945, 788),
    "lid": (957, 638, 1018, 699),
    "side": (957, 711, 1018, 788),
    "stabilizer": (781, 800, 808, 944),
    "strap-edge": (820, 800, 1018, 825),
    "hanger": (820, 837, 899, 944),
    "bracket": (911, 837, 1018, 944),
}


class Cut(Pattern):
    def __init__(self, item):
        super().__init__(item, GARMENTS[item][1])
        self.native = []
        self.axis = []

    def place(self, points, part, source=None, axes=None):
        ids = super().add(points, part)
        self.native.extend(
            np.broadcast_to(points if source is None else source, np.shape(points)).reshape(-1, 3)
        )
        self.axis.extend(
            np.broadcast_to([0, 0, 1] if axes is None else axes, np.shape(points)).reshape(-1, 3)
        )
        return ids

    def face(self, ids, uv, tile, flip=False):
        if flip:
            ids, uv = ids[::-1], uv[::-1]
        a, b = np.reshape(RECTS[tile], (2, 2))
        self.faces.append(tuple(int(i) for i in ids))
        self.charts.append((a + (b - a) * np.asarray(uv)) / 1024)
        self.tiles.append(tile)

    def bridge(self, first, last, tile, low, high, *, flip=False, wrap=True, rotate=False, us=None):
        count = len(first) if wrap else len(first) - 1
        u = np.linspace(0, 1, count + 1) if us is None else us
        for i in range(count):
            j = (i + 1) % len(first)
            coords = np.array([(u[i], low), (u[i + 1], low), (u[i + 1], high), (u[i], high)])
            if rotate:
                coords = coords[:, ::-1]
            self.face([first[i], first[j], last[j], last[i]], coords, tile, flip)


class Surface:
    def __init__(self, folder, key):
        from mathutils.bvhtree import BVHTree

        with np.load(folder / (key + ".npz")) as mesh:
            self.v = mesh["v"]
            self.f = mesh["f"]
        self.tree = BVHTree.FromPolygons(self.v.tolist(), self.f.tolist(), all_triangles=True)

    def sample(self, guide, axis, distance=68, *, limit=55):
        """Take the outward surface, ignoring the opposite wall near the slit."""
        points = np.asarray(guide).reshape(-1, 3)
        axes = unit(np.broadcast_to(axis, np.shape(guide)).reshape(-1, 3))
        result = points.copy()
        for i, (p, n) in enumerate(zip(points.tolist(), axes.tolist(), strict=True)):
            start = [p[j] + distance * n[j] for j in range(3)]
            loc, norm, _, dist = self.tree.ray_cast(start, [-q for q in n], distance + limit)
            if loc is not None and np.dot(norm, n) > 0.03 and abs(distance - dist) < limit:
                result[i] = loc
            else:
                near = self.tree.find_nearest(p, limit)[0]
                if near is not None:
                    result[i] = near
        return result.reshape(np.shape(guide))


def curve(x, table):
    """Evaluate station controls without changing their corner values."""
    a = np.asarray(table)
    return [np.interp(x, a[:, 0], col) for col in a[:, 1:].T]


def foot_courses(a, src):
    # Position the toe cap with an angled fan, then transition to the
    # eccentric shaft. Sample both mitred edges beside each calf strap.
    sn, cs = np.sin(a), np.cos(a)
    # Shaft/heel height, centre X, half width, rear, front, height at toe.
    controls = np.array(
        [
            [53, 21, 164, -409, 412, 86],
            [83, 21, 162, -407, 422, 117],
            [106, 21, 158, -400, 404, 141],
            [133, 21, 148, -394, 365, 182],
            [158, 21, 142, -394, 259, 197],
            [183, 21, 139, -392, 154, 232],
            [222, 21, 137, -389, 69, 290],
            [269, 22, 131, -382, 21, 350],
            [340, 24, 129, -365, -14, 401],
            [435, 23, 128, -357, -34, 449],
            [511, 24, 133, -368, -31, 511],
            [533, 23, 144, -376, -25, 533],
            [579, 23, 144, -381, -23, 579],
            [600, 23, 138, -380, -30, 600],
            [675, 21, 149, -394, -24, 675],
            [702, 20, 161, -406, -12, 702],
            [750, 20, 163, -413, -10, 750],
            [778, 21, 157, -407, -17, 778],
            [832, 19, 163, -418, -10, 832],
            [876, 16, 173, -424, 1, 911],
        ],
        float,
    )
    rows = []
    for i, (y, cx, rx, back, front, toe) in enumerate(controls):
        power = np.interp(i, [0, 4, 9], [0.76, 0.82, 1.0])
        z = (back + front) / 2 + (front - back) / 2 * spow(cs, power)
        h = y + (toe - y) * np.maximum(cs, 0) ** 1.55
        x = cx + rx * spow(sn, power)
        if i == len(controls) - 1:
            # Follow the source rim, including the split on the outside.
            band = src.v[src.v[:, 1] > 840]
            angle = np.arctan2((band[:, 0] - 17) / 172, (band[:, 2] + 211) / 212)
            delta = np.angle(np.exp(1j * (a[:, None] - angle)))
            h = np.maximum(867, (band[None, :, 1] - 570 * delta**2).max(1) - 5.0)
            h -= 12 * np.exp(-(((a + 0.19) / 0.115) ** 2))
            x -= 12 * (h - 861) / 115
        rows.append(np.c_[x, h, z])
    guide = np.asarray(rows)
    axis = unit(np.cross(np.roll(guide, -1, axis=1) - np.roll(guide, 1, axis=1), np.gradient(guide, axis=0)))
    axis[-1] = unit(np.c_[sn, np.zeros_like(a), cs])
    # Low courses define the support polygon. Their projection must never
    # pick a recessed tread or the horizontal top of the welt.
    axis[:3, :, 1] = 0
    sample = src.sample(guide, axis, distance=85, limit=63)
    # Keep the single instep course continuous across its overlapping tab.
    native = sample * 0.83 + guide * 0.17
    native[-1, :, 1] = guide[-1, :, 1]
    return native, unit(axis)


def boot_fit(b, native):
    x, y, z = native.T
    # Fit the shaft around the moving tibia. The toe has a slight toe-out.
    cx, cz, sx, sz, h = curve(
        y,
        [
            [0, 159, 0, 0.365, 0.346, 0],
            [53, 159, 0, 0.365, 0.346, 8],
            [110, 158, 0, 0.365, 0.346, 27],
            [200, 157, 0, 0.367, 0.346, 59],
            [300, 155, -155, 0.415, 0.351, 99],
            [445, 153, -198, 0.445, 0.366, 170],
            [550, 149, -203, 0.452, 0.389, 224],
            [680, 143, -208, 0.439, 0.405, 294],
            [740, 140, -211, 0.445, 0.410, 327],
            [835, 135, -211, 0.457, 0.415, 381],
            [900, 131, -211, 0.448, 0.411, 414],
            [985, 127, -211, 0.434, 0.395, 454],
        ],
    )
    # The last column above is height. Keep the toe spring at the welt,
    # flatten the load-bearing portions independently of the upper.
    h -= smooth(75, 406, z) * (1 - smooth(130, 259, y)) * 9
    h = np.maximum(6.6, h)
    h = np.interp(h, [0, 102, 456], [0, b.joint["leftFoot"][1], b.knee - 60])
    t = smooth(219, 460, y)
    center = np.interp(y, [0, 200, 300, 445, 740, 900], [12, 9, -46, -46, -38, -20])
    depth = (1 - t) * (z * 0.346 + 11) + t * ((z - cz) * sz + center)
    xworld = -(cx + np.maximum(depth, 0) * 0.05) * b.pick(1, 0.971)
    xworld += (x - 21) * sx * b.pick(1, 0.895)
    depth *= b.pick(1, 0.921)
    xworld -= (2 + 3 * b.mobile) * smooth(350, 399, h) * smooth(-0.1, 0.8, (0.021 - x / 1000) / 0.17)
    depth -= (2 + 2 * b.mobile) * smooth(337, 399, h) * smooth(-219, -412, z)
    if b.mobile:
        rear = smooth(-245, -357, z) * smooth(220, 337, h)
        xworld += rear * b.pick(13.0, 5.4) * np.clip((x - 21) / 137, -1, 1)
        depth -= rear * b.pick(11.2, 5.7)
        outer = rear * smooth(-15, -93, x) * b.pick(1, 0)
        xworld -= 6.2 * outer
        depth -= 7.6 * outer
    # Close the rolled lip around the cloth without disturbing the
    # outer peak. The long rear facets need a separate mobile allowance.
    lip = smooth(349, 401, h)
    front = smooth(-210, -68, z)
    back = smooth(-220, -390, z)
    if b.mobile and b.fem:
        # Leave room for the exposed rear calf below the knee while
        # drawing in the much longer front segment of the same rim.
        lip *= 1 - smooth(-218, -305, z) * smooth(24, -43, x)
    xworld -= lip * b.lod(2.0, 3.7) * np.clip((x - 21) / 161, -1, 1)
    depth -= lip * (b.lod(7.0, 8.1) * front - b.lod(2.4, b.pick(9, 6)) * back)
    return np.c_[xworld, h, depth]


def footwear(b, src):
    p = Cut("boots")
    n = b.lod(24, 14)
    a = theta(n)
    samples, axis = foot_courses(a, src)
    steps = list(range(len(samples))) if not b.mobile else [0, 1, 3, 4, 5, 6, 8, 9, 11, 12, 13, 15, 16, 19]
    surface = np.stack([boot_fit(b, s) for s in samples])
    # Lift the four tips and the buckle uprights. Their exposed profiles
    # survive in silhouette, even on the 14-station shaft.
    phase = (a + np.pi) / (2 * np.pi)
    tail = np.exp(-(((phase - 0.16) / 0.057) ** 2))
    frame = np.exp(-(((phase - 0.268) / 0.048) ** 2))
    for i in (11, 12, 15, 16):
        lift = b.pick(1, 0.90) * (tail * 8.5 + frame * 5.4)
        surface[i] += lift[:, None] * np.c_[np.sin(a), a * 0, np.cos(a)]
    # Shift the low ring to a level outsole. The upper lip turns inward.
    surface[0, :, 1] = 7.1
    surface[1, :, 1] = 17.3 + 2 * np.cos(a).clip(0, 1) ** 4
    surface[2, :, 1] = 25.9 + 3 * np.cos(a).clip(0, 1) ** 4
    use = np.array(steps)
    # Linear UV density along the curved vamp as well as the greave.
    levels = np.array(
        [0, 33, 64, 112, 187, 264, 347, 409, 487, 560, 633, 654, 702, 726, 800, 829, 877, 907, 962, 1034]
    )
    vs = 1 - levels / levels[-1]
    for flip in (False, True):
        mirror = np.array([-1 if flip else 1, 1, 1])
        ids = p.place(surface[use] * mirror, "leather", samples[use], axis[use])
        for i, (low, high) in enumerate(itertools.pairwise(use)):
            p.bridge(ids[i], ids[i + 1], "upper", vs[low], vs[high], flip=flip)
        rim = surface[-1].copy()
        rim[:, [0, 2]] -= axis[-1, :, [0, 2]].T * 3.8
        rim[:, 1] -= 1.3
        inner = p.place(rim * mirror, "binding", samples[-1], axis[-1])
        p.bridge(ids[-1], inner, "binding", 0, 1, flip=flip)
        tread(p, b, ids[0], surface[0], mirror, flip)
    return p


def tread(p, b, rim, base, mirror, flip):
    """Cut the lugs directly into one sole, including the recess beneath the arch."""
    n = len(rim) // 2
    z0, z1 = base[[0, n], 2]
    spans = b.lod(
        [
            (0.05, 0.113),
            (0.138, 0.204),
            (0.229, 0.29),
            (0.39, 0.455),
            (0.478, 0.545),
            (0.57, 0.642),
            (0.665, 0.737),
            (0.76, 0.83),
            (0.85, 0.923),
        ],
        [(0.062, 0.166), (0.196, 0.298), (0.408, 0.556), (0.598, 0.744), (0.778, 0.905)],
    )
    sides = (np.arange(n + 1), -np.arange(n + 1))
    margin = b.lod(4.3, 5.25)
    inside = []
    uv = {}

    def chart(ids, xyz):
        for i, (x, _, z) in zip(ids, xyz, strict=True):
            uv[i] = ((x - base[:, 0].min()) / np.ptp(base[:, 0]), 1 - (z - z0) / (z1 - z0))

    chart(rim, base)
    for low, high in spans:
        zz = z0 + np.array([low, high]) * (z1 - z0)
        limits = [np.interp(zz, base[s, 2], base[s, 0]) for s in sides]
        top = np.stack(
            [np.c_[x + sg * margin, [7.1, 7.1], zz] for x, sg in zip(limits, (1, -1), strict=True)], axis=1
        )
        bottom = top.copy()
        bottom[:, :, 0] += [1.7, -1.7]
        bottom[:, :, 1] = 0.55
        bottom[:, :, 2] += np.array([[1.45], [-1.45]])
        ids = p.place(top * mirror, "outsole")
        blocks = p.place(bottom * mirror, "lug")
        chart(ids.ravel(), top.reshape(-1, 3))
        chart(blocks.ravel(), bottom.reshape(-1, 3))
        inside.extend(ids)
        # The perimeter is wound for a downward facing cap.
        ring = [0, 1, 3, 2]
        p.bridge(blocks.ravel()[ring], ids.ravel()[ring], "tread", 1, 0, flip=not flip)
        q = blocks.ravel()[ring]
        p.face(q, [uv[j] for j in q], "sole", flip)

    def floor(face):
        p.face(face, [uv[j] for j in face], "sole", flip)

    floor([rim[0], inside[0][1], inside[0][0]])
    floor([inside[-1][0], inside[-1][1], rim[n]])
    for a, c in zip(inside[1:-1:2], inside[2::2], strict=True):
        floor([a[0], a[1], c[1], c[0]])
    # Join unequal fore-aft strip counts by the shorter next diagonal.
    for k, s in enumerate(sides):
        outer = rim[s]
        inner = np.asarray(inside)[:, k]
        i = j = 0
        while i < len(outer) - 1 or j < len(inner) - 1:

            def length(a, b):
                return np.linalg.norm(np.subtract(p.points[a], p.points[b]))

            advance = j == len(inner) - 1 or (
                i < len(outer) - 1 and length(outer[i + 1], inner[j]) < length(outer[i], inner[j + 1])
            )
            if advance:
                q = [outer[i], inner[j], outer[i + 1]]
                i += 1
            else:
                q = [outer[i], inner[j], inner[j + 1]]
                j += 1
            floor(q[::-1] if k else q)


# Native trouser cross sections: height, centre X, width radius, centre Z
# and depth radius. These are ray origins, not fitted body dimensions.
LEG = [
    [10, 188, 67, -30, 76],
    [100, 180, 75, -28, 81],
    [180, 175, 80, -24, 87],
    [260, 169, 82, -16, 90],
    [300, 167, 85, -2, 101],
    [342, 158, 90, -1, 105],
    [382, 151, 89, 10, 99],
    [450, 148, 102, 5, 110],
    [500, 142, 107, 9, 110],
    [565, 133, 111, 4, 121],
    [620, 124, 116, 6, 124],
    [650, 120, 120, 3, 130],
]


def leg_map(b, h):
    # Per-base finished measurements (before local wrinkle displacement).
    y, x, r, z, d = curve(
        h,
        [
            [10, 149, 152, 44.5, -45, 49],
            [95, 229, 149, 47.5, -44, 55],
            [159, 310, 142, 55, -40, 60],
            [216, 375, 136, 58, -32, 63],
            [248, 407, 132, 56, -24, 62],
            [270, 433, 130, 57, -18, 63],
            [285, 453, 128, 64, -11, 72],
            [306, 479, 126, 69, -4, 76],
            [344, 516, 122, 73, 3, 78],
            [378, 552, 120, 80, 4, 83],
            [417, 590, 117, 86, 5, 90],
            [482, 649, 113, 94, 5, 98],
            [547, 701, 110, 96, 1, 106],
            [610, 755, 107, 96, -2, 110],
            [640, 788, 104, 96, -6, 113],
        ],
    )
    if b.fem:
        x *= np.interp(y, [149, 500, 730, 788], [0.97, 0.962, 0.968, 0.962])
        r *= np.interp(y, [149, 465, 650, 788], [0.877, 0.89, 0.934, 0.902])
        d *= np.interp(y, [149, 476, 635, 788], [0.895, 0.90, 0.963, 0.987])
    y = np.interp(y, [0, 516, 966], [0, b.knee, b.hip])
    return y, x, r, z, d


def seat(b, src, cut):
    n = b.lod(40, 24)
    a = theta(n)
    sn, cs = np.sin(a), np.cos(a)
    aa = np.abs(sn)
    axis = np.c_[sn, np.zeros(n), cs]
    # The upper two courses form the return under the waistband. Preserve
    # the source yoke and welt relief below it, tapering into the shirt.
    courses = [
        (687, -119, 198, 183, 112, 141, 108, 143),
        (727, -89, 193, 179, 113, 138, 107, 143),
        (767, -62, 189, 172, 114, 135, 106, 142),
        (815, -35, 183, 164, 113, 131, 104, 139),
        (858, -12, 179, 160, 113, 126, 102, 133),
        (904, 12, 177, 161, 114, 124, 103, 128),
        (935, 37, 168, 152, 110, 116, 98, 116),
        (949, 35, 174, 160, 115, 120, 102, 122),
    ]
    last = first = None
    prior = 0.0
    us = 1 - np.abs(np.arange(n + 1) * 2 / n - 1)
    for i in b.lod([0, 1, 2, 3, 4, 5, 7], [0, 2, 4, 5, 7]):
        h, height, mx, fx, mf, mb, ff, fb = courses[i]
        rx, f, r = b.pick(mx, fx), b.pick(mf, ff), b.pick(mb, fb)
        x0, z0, radius = curve(
            h,
            [
                [687, 237, -3, 136],
                [740, 231, 0, 149],
                [790, 224, 0, 155],
                [860, 208, 3, 149],
                [912, 197, 8, 141],
                [950, 197, 9, 139],
            ],
        )
        rise = 20 * cs**2 if i == 0 else 0
        sy = h + rise - smooth(800, 950, h) * cs * 17
        guide = np.c_[spow(sn, 0.9) * x0, sy, z0 + spow(cs, 0.91) * radius]
        native = src.sample(guide, axis, distance=78, limit=49)
        delta = native - guide
        power = np.interp(height, [-119, -12, 54], [0.84, 0.935, 1.0])
        x = rx * spow(sn, power)
        if b.mobile:
            x += b.pick(1.8, 3.1) * sn * smooth(-12, 25, height)
        elif b.fem:
            x += 1.85 * sn**5 * smooth(-12, 25, height)
        z = (f - r) / 2 + (f + r) / 2 * spow(cs, power)
        # Suppress excess displacement on the inner turn of the leg.
        strength = 0.36 * (1 - smooth(-106, -42, height)) * smooth(0.12, 0.5, aa)
        relief = np.sum(delta * axis, axis=1) * strength
        y = b.hip + height * b.pick(1, 0.932) + rise + 4 * cs - 5 * sn
        points = np.c_[x, y, z] + axis * relief[:, None]
        ids = cut.place(points, "seat", native, axis)
        vv = (949 - h) / (949 - 687)
        if last is None:
            first = ids
        else:
            cut.bridge(last, ids, "seat", prior, vv, us=us)
        last, prior = ids, vv
    return first


def trousers(b, src):
    cut = Cut("field-pants")
    opening = seat(b, src, cut)
    count, middle = len(opening) // 2, b.lod(6, 4)
    t = np.arange(1, middle) / middle
    s = 2 * t - 1
    seam = np.c_[0 * s, b.hip - b.pick(162, 150) + 34 * s**2, b.pick(104, 100) - b.pick(240, 238) * t]
    native = np.c_[0 * s, 645 + 34 * s**2, 127 - 253 * t]
    axes = unit(np.c_[0 * s, -1 + s**2, -s])
    bridge = cut.place(seam, "inseam", native, axes)
    a = (np.arange(count + middle) - count / 2) * 2 * np.pi / (count + middle)
    lateral, fore = np.cos(a), np.sin(a)
    normal = np.c_[lateral, np.zeros_like(a), fore]
    levels = b.lod(
        [
            636,
            617,
            590,
            563,
            535,
            508,
            480,
            454,
            428,
            402,
            382,
            366,
            351,
            334,
            318,
            302,
            288,
            275,
            260,
            241,
            203,
            111,
            10,
        ],
        [636, 597, 537, 479, 424, 380, 351, 320, 298, 276, 250, 192, 111, 10],
    )
    for sign in (1, -1):
        mirror = np.array([sign, 1, 1])
        rim = np.r_[opening[-sign * np.arange(count + 1) % len(opening)], bridge]
        v0 = 0
        for h in levels:
            crotch = smooth(586, 638, h)
            sy = h + crotch * (16 * fore**2 - 15 * np.minimum(0, lateral) ** 2)
            cx, rx, cz, rz = curve(sy, LEG)
            guide = np.c_[cx + rx * lateral, sy, cz + rz * fore]
            # Trace toward the correct leg even when the thighs nearly meet.
            distance = np.minimum(65, np.maximum(1, guide[:, 0] - 2))
            sample = np.asarray(
                [
                    src.tree.ray_cast(q + d * l, -d, l + 52)[0] or q
                    for q, d, l in zip(guide, normal, distance, strict=True)
                ]
            )
            y, x, r, z, d = leg_map(b, sy)
            rel = (sample[:, [0, 2]] - guide[:, [0, 2]]) / np.c_[rx, rz]
            relief = (0.34 + 0.67 * smooth(234, 306, h)) * (1 - 0.56 * smooth(460, 593, h))
            relief *= 0.91 - 0.54 * smooth(-0.25, -0.96, lateral) * smooth(390, 600, h)
            xx = x + r * (spow(lateral, 0.965) + np.clip(rel[:, 0], -0.235, 0.235) * relief)
            zz = z + d * (spow(fore, 0.965) + np.clip(rel[:, 1], -0.245, 0.245) * relief)
            # Keep a continuous saddle and form a shallow blouse at the knee.
            xx += 14.2 * smooth(-0.36, -0.96, lateral) * smooth(298, 431, h) * (1 - smooth(530, 635, h))
            xx = np.maximum(xx, (9 + (636 - h) * 0.078) * smooth(492, 620, h))
            # Fold the relaxed knee over the tucked lower leg. Keep the
            # same shaped cut along the front darts on the two tiers.
            ease = smooth(279, 303, h) * (1 - smooth(354, 425, h))
            fold = np.cos((h - 302) * 0.146 + 1.9 * lateral + 0.46 * fore)
            blouse = ease * (6.3 + 3.65 * fold) + 3.3 * smooth(211, 260, h) * (1 - smooth(275, 316, h))
            xx += lateral * blouse
            zz += fore * blouse * 0.78
            y += 5.8 * np.sin(2 * a + 0.02 * h) * np.exp(-(((h - 342) / 76) ** 2))
            points = np.c_[xx, y, zz]
            ids = cut.place(points * mirror, "leg", sample, normal)
            v1 = (680 - h) / 670
            cut.bridge(ids, rim, "leg", v1, v0, flip=sign > 0)
            rim, v0 = ids, v1
    return cut
