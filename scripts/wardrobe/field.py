"""Bifurcated trousers, field equipment and last-based explorer boots."""

import numpy as np
from avatar_rig_kit._tooling import smooth
from patterns import ring, spow, theta


def height(b, y):
    return np.interp(
        y, [0, 101, 516, 966, 1100], [0, b.joint["leftFoot"][1], b.knee, b.hip, b.pick(1100, 1050)]
    )


def lower(p, b):
    armour = p.item == "ceramic-suit"
    if p.item != "boots":
        trousers(p, b, armour)
    if p.item != "field-pants":
        for sign in (-1, 1):
            shoe(p, b, sign, armour)


def trousers(p, b, armour):
    mm = b.pick
    n = b.lod(40, 20)
    a = theta(n)
    # Shared saddle. The two half loops close over a single crotch seam.
    hip = height(b, 852) + np.cos(a) ** 2 * 22
    rise = 4 * np.cos(a) - 5 * np.sin(a)
    rings = [
        ring(a, hip, mm(199, 185), mm(113, 108), mm(141, 143), exponent=0.81),
        ring(a, height(b, 915) + rise, mm(190, 184), mm(116, 106), mm(134, 144), exponent=0.87),
        ring(a, height(b, 951) + rise, mm(183, 181), mm(117, 104), mm(130, 137), exponent=0.92),
        ring(a, height(b, 996) + rise, mm(176, 174), mm(116, 101), mm(121, 119), exponent=0.96),
        ring(a, height(b, 1024) + rise, mm(165, 163), mm(113, 99), mm(113, 112)),
    ]
    if armour:
        rings = rings[:3]
        rings[1] = ring(a, height(b, 915) + rise, mm(184, 175), mm(112, 102), mm(125, 125), exponent=0.9)
        rings[-1] = ring(a, height(b, 976) + rise, mm(165, 153), mm(105, 92), mm(114, 107))
        if b.fem:
            for i, level in enumerate(rings):
                level[:, 0] -= np.sin(a) ** 7 * [8, 10, 0][i]
    if b.fem and not armour:
        for i, level in enumerate(rings):
            level[:, 0] -= np.sin(a) ** 7 * np.array([13, 17, 17, 10, 1])[i]
    pelvic = p.loft(rings, "seat", "seat" if armour else "body")
    count = n // 2
    middle = b.lod(8, 4)
    seam = np.linspace(0, 1, middle + 1)[1:-1]
    crotch = p.add(
        np.stack(
            (seam * 0, height(b, 806) + 37 * (2 * seam - 1) ** 2, mm(107, 102) - seam * mm(243, 241)), 1
        ),
        "saddle",
    )
    for sign in (-1, 1):
        path = pelvic[0][np.arange(count + 1) * (-sign) % n]
        rim = np.r_[path, crotch]
        # The first leg ring turns inward on the inseam. Both sides keep
        # their own parity through the split, including the centre bridge.
        total = len(rim)
        ang = (np.arange(total) - count / 2) * 2 * np.pi / total
        outside = np.cos(ang)
        fore = np.sin(ang)
        # Height, centre, medial/lateral radii, front/back extremes.
        # End the trouser leg above the bare ankle, inside the boot shaft.
        levels = [
            (797, 107, 98, 101, 111, 123),
            (743, 108, 94, 106, 110, 112),
            (677, 110, 85, 102, 109, 101),
            (610, 115, 77, 93, 102, 91),
            (570, 118, 73, 86, 94, 85),
            (552, 119, 74, 85, 89, 83),
            (533, 120, 70, 77, 82, 78),
            (515, 121, 68, 76, 81, 76),
            (483, 124, 65, 70, 75, 78),
            (452, 127, 62, 68, 61, 87),
            (410, 130, 63, 68, 51, 103),
            (347, 139, 70, 71, 37, 114),
            (275, 146, 60, 62, 19, 109),
            (204, 150, 51, 51, 9, 98),
            (149, 151, 45, 46, 6, 94),
        ]
        if armour:
            levels = [
                (802, 106, 98, 101, 112, 124),
                (751, 108, 92, 106, 116, 119),
                (738, 108, 93, 112, 124, 119),
                (664, 111, 86, 107, 118, 105),
                (592, 116, 76, 96, 108, 88),
                (576, 117, 74, 85, 91, 79),
                (550, 119, 70, 79, 80, 75),
                (542, 119, 72, 85, 99, 77),
                (495, 122, 69, 81, 95, 83),
                (467, 125, 66, 74, 78, 85),
                (455, 126, 61, 68, 62, 87),
                (414, 129, 60, 65, 50, 99),
            ]
        if not b.mobile:
            d = np.asarray(levels)
            levels = np.vstack([d, (d[:-1] + d[1:]) / 2])
            levels = levels[np.argsort(-levels[:, 0])]
        v0 = 0
        for i, (y, cx, inner, outer, front, back) in enumerate(levels):
            t = (852 - y) / (852 - levels[-1][0])
            dx = mm(1, np.interp(y, [150, 510, 742, 852], [0.977, 0.955, 0.983, 1]))
            reduction = mm(1, np.interp(y, [150, 500, 750, 852], [0.913, 0.91, 0.946, 0.92]))
            depth = mm(1, np.interp(y, [150, 490, 680, 852], [0.94, 0.906, 0.983, 1.01]))
            x = cx * dx + spow(outside, 0.94) * np.where(outside < 0, inner, outer) * reduction
            x -= mm(0, 6) * smooth(570, 755, y) * smooth(0.6, 0.98, outside)
            if b.fem and not armour:
                x -= 12 * smooth(720, 791, y) * smooth(0.38, 0.97, outside)
            z = ((front - back) + (front + back) * spow(fore, 0.95)) * 0.5 * depth
            if i == 0:
                sy = height(b, y) + 22 * fore**2 - 17 * np.maximum(0, -outside) ** 2
            else:
                sy = height(b, y) + np.sin(2 * ang) * 3
                sy -= np.maximum(0, -outside) ** 2 * 17 * smooth(743, 797, y)
                sy += np.maximum(0, abs(fore)) ** 2 * 22 * smooth(743, 797, y)
            bend = np.exp(-(((y - 563) / 65) ** 2))
            if not armour:
                waves = 2 * np.sin(5 * ang + t * 9) + 2 * np.sin(8 * ang - 3 * t)
                ease = (1 - smooth(0.445, 0.61, t)) * smooth(-0.92, -0.32, outside)
                bias = 9 * np.sin(ang * 2 + sign * 1.1 + 10 * t) + 6 * np.cos(ang + 11 * t)
                sy += bias * bend * (0.6 + 0.4 * fore)
                z += ease * fore * (waves + 4 * np.cos(2 * ang + 21 * t) * bend)
                x += ease * outside * waves
            else:
                sy += 6 * np.abs(fore) - 5 * outside
                z += 3 * np.maximum(fore, 0) ** 5
            xyz = np.c_[sign * x, sy, z]
            ids = p.add(xyz, "trouser")
            p.join(ids, rim, "leg", t, v0, flip=sign > 0)
            v0, rim = t, ids
    if not armour:
        equipment(p, b)


def equipment(p, b):
    mm = b.pick
    n = b.lod(40, 20)
    a = theta(n)
    rise = 6 * np.cos(a) - 9 * np.sin(a)
    belt = height(b, 963) + rise
    rows = [
        ring(a, belt - 23, mm(190, 177), mm(126, 119), mm(138, 152), exponent=0.92),
        ring(a, belt + 20, mm(182, 174), mm(123, 112), mm(131, 140), exponent=0.94),
    ]
    if not b.mobile:
        rows = [rows[0] * [0.983, 1, 0.983] - [0, 3, 0], *rows, rows[1] * [0.983, 1, 0.983] + [0, 3, 0]]
    p.loft(rows, "waistband", "band")
    # Off-axis sling passes below the buckle to the left thigh pouch.
    a = np.linspace(-1.15, 1.08, b.lod(32, 16))
    phase = (a - a[0]) / (a[-1] - a[0])
    h = height(b, 958) - 130 * phase - 5 * np.sin(np.pi * phase)
    rows = []
    for r in (-1, 1):
        rows.append(
            ring(
                a,
                h + r * 13,
                np.interp(phase, [0, 0.1, 0.8, 1], mm([181, 198, 213, 206], [161, 179, 190, 176])),
                mm(132, 122),
                140,
                exponent=0.81,
            )
        )
    p.loft(rows, "sling", "welt", wrap=False)

    # Pivoted strap adjuster with a darker inset and metal keeper.
    for i in (7, 9):
        t = i / 15
        j = round(t * (len(a) - 1))
        tang = rows[0][j + 1] - rows[0][j - 1]
        at = (rows[0][j] + rows[1][j]) * 0.5 + [0, 0, 3]
        p.box(at, tang, [0.285, 1, 0], (9, 31, 7), "sling", "metal", bevel=not b.mobile)
    if not b.mobile:
        for j in (12, 16, 21, 23):
            at = (rows[0][j] + rows[1][j]) * 0.5
            normal = np.array([np.sin(a[j]) * 0.5, 0, np.cos(a[j])])
            p.disk(at + normal * 3, normal, 3.2, 4, "sling", "metal", 8, rim="metal")

    center = np.array([-21, height(b, 971), mm(131, 121)])
    p.disk(center, [0, 0, 1], 28, 10, "buckle", "clasp", b.lod(24, 10), rim="metal", bevel=0.92)
    if not b.mobile:
        p.disk(center + [0, 0, 2], [0, 0, 1], 13, 1.5, "buckle", "badge", 16, rim="gold")
    for x in (-82, 50):
        ang = np.arcsin(x / 187)
        p.box(
            np.array([x, height(b, 969) - x * 0.045, mm(129, 119) * np.cos(ang)]),
            [np.cos(ang), -0.055, -np.sin(ang) * 0.72],
            [0, 1, 0],
            (13, 49, 9),
            "keeper",
            "metal",
            bevel=not b.mobile,
        )
    # An enclosed leather pannier and two detachable sample canisters.
    vec = np.array([0.524, 0, 0.852])
    side = np.array([vec[2], 0, -vec[0]])
    pivot = np.array([mm(165, 149), height(b, 817), mm(96, 97)])
    p.box(pivot, side, [0, 1, 0], (76, 119, 36), "case", "pouch", bevel=not b.mobile, face="pouch")
    p.box(
        pivot + vec * 24 + [0, 32, 0],
        side,
        [0, 1, 0],
        (80, 50, 14),
        "case",
        "band",
        bevel=not b.mobile,
        face="pouch",
    )
    if not b.mobile:
        p.box(pivot + vec * 32 + [0, 0, 0], side, [0, 1, 0], (19, 42, 5), "case", "metal", face="clasp")
    for i in range(2):
        pos = np.array([-115 - i * 36, height(b, 901) - i * 6, mm(120, 111) - i * 18])
        a = theta(b.lod(14, 7))
        profile = [(-42, 15), (-35, 18), (22, 18), (25, 15), (38, 15)]
        if b.mobile:
            profile = [(-42, 16), (22, 18), (36, 15)]
        rows = [pos + ring(a, y, r, r, r) for y, r in profile]
        tiles = ["metal", "metal", "gold", "metal"] if not b.mobile else ["metal", "metal"]
        p.loft(rows, "vial", tiles, caps=True)
        if not b.mobile:
            p.loft([pos + ring(a, y, 18.8, 18.8, 18.8) for y in (-21, -8)], "vial", "band")


def shoe(p, b, sign, armour):
    """Articulate the vamp and heel around the supplied ankle and toe pivots."""
    n = b.lod(28, 12 if armour else 14)
    # Include the toe and heel extrema in both tiers.
    a = theta(n)
    mm = b.pick
    yh = b.joint["leftFoot"][1] / 101

    def last(y, rx, front, back, power=0.91):
        sy = np.broadcast_to(np.asarray(y) * yh, a.shape)
        cx = np.interp(sy, [0, 90, 235, 342, 450], [159, 155, 148, 139, 127]) * mm(1, 0.969)
        f = front * mm(1, 0.91)
        h = back * mm(1, 0.932) + 8 * smooth(275, 325, sy)
        q = ring(a, sy, rx * mm(1, 0.908), f, h, x=cx, exponent=power)
        q[:, 0] += np.maximum(0, q[:, 2]) * 0.047
        # Slightly oval inner shins leave clearance at crossing strides.
        q[:, 0] += mm(10, 4) * smooth(280, 360, sy) * smooth(0.45, 1, -np.sin(a))
        q[:, 0] *= sign
        return q

    # A continuous tread shell with a raised toe spring at the very tip.
    front = np.maximum(0, np.cos(a))
    sole = 0.65 + 2.2 * front**8
    levels = [
        last(sole, 61, 158, 130, 0.66),
        last(14, 63, 162, 131, 0.66),
        last(24, 62, 160, 130, 0.67),
        last(28, 59, 156, 127, 0.67),
        last(44 + 5 * front, 58, 151, 121, 0.71),
        last(60 + 7 * front, 55, 128, 113, 0.75),
        last(74 + 9 * front, 53, 78, 108, 0.86),
        last(99 + 14 * front, 50, 31, 104),
        last(132, 48, 12, 101),
        last(164, 52, 18 if not armour else 12, 103),
        last(234, 59, 24 if not armour else 20, 111),
        last(315, 76, 41, 126),
        last(360, 82, 56, 126),
        last(411, 77, 68, 116),
        last(434 + 13 * front, 76, 73, 109),
    ]
    if not b.mobile:
        levels.insert(6, last(66 + 9 * front, 54, 102, 111, 0.8))
        levels.insert(2, last(17, 61, 159, 128, 0.66))
    if armour:
        levels[-3:] = [last(360, 82, 66, 126), last(418, 77, 83, 118), last(442 + 14 * front, 75, 86, 112)]
    # The shaft comes to a higher point above the instep, below the patella.
    cuts = [0, 0.055, 0.115, 0.146, 0.22, 0.29, 0.36, 0.445, 0.51, 0.56, 0.67, 0.765, 0.85, 0.934, 1]
    if not b.mobile:
        cuts.insert(6, 0.325)
        cuts.insert(2, 0.084)
    if armour and b.mobile:
        # A single course spans the straight lower shin beneath the greave.
        del levels[9], cuts[9]
    foot = p.loft(levels, "shoe", "boot" if armour else "sleeve", flip=sign < 0, vs=cuts)
    p.cap(foot[0], "sole", flip=sign > 0)
    if armour:
        return
    a = theta(b.lod(24, 12))
    for idx, (y, rx, f, back, width) in enumerate(
        [
            (148, 54, 25 if not armour else 19, 109, 22),
            (297, 79, 49, 134, 24),
            (372, 86, 78 if armour else 65, 134, 26),
        ]
    ):
        rows = [last(y - width / 2, rx, f, back), last(y + width / 2, rx + 1, f + 3, back)]
        p.loft(rows, "ankle" if idx == 0 else "strap", "band" if idx else "welt", flip=sign < 0)
        ang = 0.91
        cx = mm(1, 0.969) * np.interp(y, [100, 235, 342, 450], [155, 148, 139, 127])
        z = (f - back) / 2 + (f + back) / 2 * np.cos(ang)
        box = np.array([sign * (cx + mm(1, 0.915) * rx * 0.84), y * yh, z * mm(1, 0.9) + 4])
        p.box(
            box,
            [np.cos(ang), 0, -sign * np.sin(ang)],
            [0, 1, 0],
            (32, width + 7, 12),
            "ankle" if idx == 0 else "strap",
            "metal",
            face="clasp",
            bevel=not b.mobile,
        )
    p.loft(
        [
            last(408, 82, 93 if armour else 76, 123),
            last(435 + 13 * np.cos(a).clip(0, 1), 81, 96 if armour else 81, 116),
        ],
        "shaft",
        "cuff",
        flip=sign < 0,
    )
    # Moulded tread blocks run across the sole and wrap the welt.
    for z in np.linspace(-94, 121, b.lod(9, 4)):
        width = np.interp(z, [-100, -40, 80, 130], [96, 104, 115, 87])
        p.box(
            np.array([sign * (159 + max(z, 0) * 0.047) * mm(1, 0.969), 4, z * mm(1, 0.914)]),
            [1, 0, 0],
            [0, 1, 0],
            (width * mm(1, 0.915), 7, mm(16, 15)),
            "tread",
            "sole",
            bevel=False,
        )
