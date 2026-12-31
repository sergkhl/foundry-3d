"""Continuous armholes for the crew, layered jacket and pressure armour."""

import numpy as np
from avatar_rig_kit._tooling import smooth
from patterns import ring, theta


def bodice(p, b):
    tee, armour = p.item == "tshirt", p.item == "ceramic-suit"
    coat = p.item == "tech-jacket"
    n = b.lod(48, 24)
    cut, h = n // 12, b.lod(8, 4)
    a = theta(n)
    sn, cs = np.sin(a), np.cos(a)
    side, front = abs(sn), cs.clip(0, 1)
    q = n // 4
    excluded = [i % n for k in (q, 3 * q) for i in range(k - cut, k + cut)]
    mm = b.pick
    # Waist to ventral axillary fold. The crew hangs off the pectoral shelf
    # and rolls unevenly over the belt, with a small tuck above the pouch.
    hem = mm(966, 923) if tee else mm(970, 927)
    if armour:
        hem = mm(951, 912)
    under = b.ay - mm(95, 83)
    depth = 0 if tee else (3 if armour else 12)
    # The bottom course lies outside the hardware envelope. Carry that
    # ease up the shirt rather than pulling the last rows into the body.
    profile = [
        (hem, mm(199, 186), mm(145, 134), mm(142, 154)),
        (hem + 11, mm(198, 185), mm(145, 134), mm(142, 153)),
        (mm(1025, 981), mm(190, 173), mm(144, 130), mm(141, 139)),
        (mm(1080, 1030), mm(184, 162), mm(143, 129), mm(140, 126)),
        (mm(1117, 1069), mm(180, 155), mm(145, 131), mm(138, 122)),
        (mm(1173, 1122), mm(181, 156), mm(148, 138), mm(141, 123)),
        (mm(1219, 1167), mm(183, 155), mm(151, 148), mm(144, 124)),
        (mm(1267, 1213), mm(184, 150), mm(153, 154), mm(146, 124)),
        (under, mm(183, 148), mm(150, 153), mm(146, 122)),
    ]
    if not tee:
        profile = [
            (hem, mm(199, 185), mm(136, 125), mm(138, 147)),
            (hem + 8, mm(201, 187), mm(137, 126), mm(140, 148)),
            (hem + 32, mm(199, 184), mm(136, 125), mm(137, 142)),
            (hem + 38, mm(196, 181), mm(133, 122), mm(134, 139)),
            (mm(1060, 1012), mm(185, 168), mm(131, 118), mm(126, 119)),
            (mm(1117, 1069), mm(177, 155), mm(133, 117), mm(123, 110)),
            (mm(1173, 1122), mm(175, 153), mm(135, 125), mm(130, 112)),
            (mm(1219, 1167), mm(180, 153), mm(142, 139), mm(137, 116)),
            (mm(1267, 1213), mm(182, 149), mm(150, 152), mm(145, 121)),
            (under, mm(183, 148), mm(150, 153), mm(146, 122)),
        ]
    rows = np.array(profile, float)
    if not b.mobile:
        rows = np.vstack([rows, (rows[1:-1] + rows[2:]) / 2])
        rows = rows[rows[:, 0].argsort()]
    if armour:
        # Lapped cuirass, articulated abdominal ledges and waist belt.
        profile = [
            (hem, mm(184, 168), mm(121, 109), mm(129, 127)),
            (hem + 38, mm(181, 166), mm(122, 109), mm(125, 124)),
            (hem + 44, mm(170, 163), mm(115, 101), mm(115, 116)),
            (mm(1078, 1030), mm(156, 139), mm(116, 96), mm(108, 95)),
            (mm(1097, 1049), mm(155, 138), mm(115, 95), mm(107, 94)),
            (mm(1160, 1108), mm(165, 141), mm(121, 101), mm(119, 100)),
            (mm(1172, 1118), mm(164, 139), mm(116, 99), mm(117, 99)),
            (mm(1186, 1131), mm(174, 147), mm(137, 116), mm(126, 108)),
            (mm(1228, 1179), mm(183, 149), mm(149, 142), mm(139, 119)),
            (mm(1268, 1214), mm(184, 148), mm(157, 159), mm(146, 125)),
            (under, mm(183, 148), mm(156, 160), mm(147, 126)),
        ]
        if b.mobile:
            # Simplify the liner under the abdomen and breastplate to
            # retain the raised shoulder and bicep shells on mobile.
            profile = [row for row in profile if row[0] not in (mm(1097, 1049), mm(1228, 1179))]
        rows = np.array(profile, float)
    prev = None
    centre = slice(2 * q - 1, 2 * q + 2)
    p.guides["front"] = []
    v0 = 1.0
    # The chart's v coordinate follows height, even when the LOD changes.
    for y, x, f, back in rows:
        t = (y - hem) / (under - hem)
        if tee:
            # A broad, off-centre lift over the buckle and a quieter back drop.
            # Diagonal tension fades out before the armhole and at the hem edge.
            ease = 1 - smooth(0.08, 0.82, t)
            rise = (1 + 5 * cs - 8 * sn + 3 * np.cos(3 * a + 1.2) + 1.6 * np.sin(6 * a + 0.4)) * ease
            tuck = np.exp(-7 * (sn + 0.20) ** 2) * front
            # Keep the raised front edge over the narrower mobile waistband.
            rise += 13 * tuck * (1 - smooth(0.06, 0.50, t))
            fold = 3.6 * np.sin(7 * a + 2.1 * t) + 2.4 * np.sin(11 * a - 4 * t + 0.65)
            diagonal = t - 0.29 * (sn + 0.22) + 0.026 * np.cos(5 * a)
            fold += 10 * np.sin(24 * diagonal) * np.exp(-12 * (diagonal - 0.09) ** 2) * front
            fold += (5 * np.sin(7.5 * sn + 3 * t) + 3 * np.sin(15 * sn - 4 * t)) * cs**2
            fold *= (1 - 0.86 * smooth(0.55, 1, t)) * (0.25 + 0.99 * smooth(0.03, 0.26, t))
            fold *= 1 - 0.75 * side**5
        elif armour:
            rise = (-11 * front**5 + 3 * cs**2) * (1 - t)
            fold = np.zeros(n)
        else:
            rise = (6 * cs + 1.7 * np.cos(3 * a) - 7 * sn) * (1 - t)
            pleat = t + 0.17 * sn + 0.026 * np.cos(4 * a)
            fold = 3 * np.sin(8 * a - 2.4 * t) + 2 * np.cos(11 * a + 3 * t)
            fold += 4.5 * cs**2 * np.sin(24 * pleat + 4) * np.exp(-10 * (t - 0.29) ** 2)
            fold *= smooth(0.11, 0.21, t) * (1 - smooth(0.54, 0.99, t))
        xyz = ring(
            a,
            y + rise,
            x + fold,
            f + depth + fold,
            back + depth + fold,
            exponent=0.94 - 0.1 * smooth(0.56, 1, t),
        )
        if armour:
            xyz[:, 2] += (2 + np.abs(np.sin(2 * a)) * 3) * front
        if tee:
            pinch = np.interp(
                y,
                [hem, mm(1090, 1030), mm(1160, 1110), mm(1205, 1150), mm(1240, 1185), under],
                mm([0, 12, 24, 25, 17, 4], [7, 14, 24, 24, 12, 2]),
            )
            xyz[:, 0] -= pinch * sn**7
            if b.fem:
                arc = np.interp(y, [hem, hem + 11, 981, 1030, 1069], [179.8, 178.8, 166.5, 156.5, 155])
                xyz[:, 0] -= sn**7 * (x - pinch - arc) * (1 - smooth(981, 1030, y))
        elif not armour:
            clearance = np.interp(
                t, [0, 0.10, 0.24, 0.43, 0.71, 0.93, 1], mm([0, 0, 3, 12, 17, 2, 0], [0, 0, 8, 12, 9, 0, 0])
            )
            xyz[:, 0] -= clearance * sn**7
            if b.fem:
                arc = np.interp(
                    y, [hem, hem + 8, hem + 32, hem + 38, 1012], [179.7, 180, 171.5, 170.5, 161.5]
                )
                xyz[:, 0] -= sn**7 * (x - clearance - arc) * (1 - smooth(1012, 1040, y))

        ids = p.add(xyz, "trunk")
        if coat:
            p.guides["front"].append(ids[centre])
        v = 1 - t * 0.68
        if prev is not None:
            tile = "welt" if tee and t < 0.05 else "body"
            p.join(prev, ids, tile, *([1, 0] if tile == "welt" else [v0, v]))
        prev, v0 = ids, v

    # Unroll the front and back around a common opening. The lower and
    # upper arcs remain part of the main panels, with no overlapping caps.
    gates = {k: [prev[k - cut : k + cut + 1]] for k in (q, 3 * q)}
    for step in range(1, h + 1):
        t = step / h
        sx = np.interp(t, [0, 0.35, 0.65, 1], mm([183, 174, 178, 180], [148, 142, 145, 145]))
        y = np.interp(
            t,
            [0, 0.25, 0.5, 0.75, 1],
            [under, b.ay - mm(51, 45), b.ay - 6, b.ay + mm(38, 30), b.ay + mm(77, 64)],
        )
        f = np.interp(t, [0, 0.25, 0.50, 0.75, 1], mm([150, 135, 117, 104, 94], [153, 140, 106, 93, 81]))
        back = np.interp(t, [0, 0.25, 0.50, 0.75, 1], mm([150, 151, 148, 139, 112], [125, 125, 122, 115, 97]))
        xyz = ring(a, y, sx, f + depth, back + depth, exponent=0.84)
        # The plateau follows the clavicle, sloping off towards the sleeve.
        xyz[:, 1] -= np.maximum(0, t - 0.55) * 21 * side**4
        xyz[:, 1] -= t**2 * front**2 * mm(60, 54)
        if armour:
            xyz[:, 2] += (9 * (1 - t) + np.abs(np.sin(2 * a)) * 3) * front
        if coat:
            # Built-up satin inserts over a softer, eased yoke. The
            # centre fold stays low enough for the zip tape to turn.
            insert = smooth(0.09, 0.32, t) * (1 - smooth(0.78, 1, side))
            xyz[:, 2] += 6 * insert * cs * smooth(0.03, 0.25, side)
            xyz[:, 1] += 7 * smooth(0.32, 0.93, t) * side**2
        # The garment seam widens across the ribs and draws back over
        # the clavicle, where it hands the shoulder roll to the gusset.
        xyz[:, 0] *= 1 - 0.15 * smooth(0.49, 1, t)
        if not armour:
            # Bring the shirt and jacket seam inboard over the clavicle.
            # The cap keeps its volume as the shoulder drops on landing.
            xyz[:, 0] *= 1 - 0.071 * smooth(0.25, 0.66, t) * side**3
        if step < h:
            use = np.array([i for i in range(n) if i not in excluded or (i - 1) not in excluded])
            ids = np.full(n, -1)
            ids[use] = p.add(xyz[use], "trunk")
        else:
            # Shape the overarm bridge into a rounded shoulder rather than
            # collapsing the last arc to a point.
            for k in gates:
                delta = np.linspace(-1, 1, 2 * cut + 1)
                xyz[k - cut : k + cut + 1, 1] += mm(5, 4) * (1 - delta**2)
            ids = p.add(xyz, "trunk")
        v = 0.32 - t * 0.255
        p.join(prev, ids, "body", v0, v, skip=excluded)
        if coat:
            p.guides["front"].append(ids[centre])
        for k, opening in gates.items():
            opening.append(ids[k - cut : k + cut + 1])
        prev, v0 = ids, v

    # Collar radii and scoop are fitted to the actual cervical seam.
    if tee:
        collar = [
            (mm(114, 96), mm(86, 74), mm(100, 90), mm(1485, 1417), mm(66, 57), "body"),
            (mm(104, 87), mm(77, 66), mm(94, 85), mm(1488, 1420), mm(62, 52), "cuff"),
            (mm(102, 85), mm(75, 64), mm(92, 83), mm(1484, 1416), mm(61, 51), "edge"),
        ]
    else:
        collar = [
            (mm(117, 99), mm(86, 76), mm(105, 94), mm(1483, 1415), mm(48, 39), "body"),
            (mm(114, 96), mm(82, 71), mm(103, 92), mm(1488, 1420), mm(46, 37), "edge"),
            (mm(110, 93), mm(78, 67), mm(100, 89), mm(1518, 1449), mm(29, 23), "band"),
            (mm(107, 91), mm(76, 65), mm(98, 87), mm(1522, 1453), mm(28, 22), "edge"),
            (mm(94, 80), mm(65, 55), mm(86, 78), mm(1522, 1453), mm(28, 22), "edge"),
            (mm(93, 79), mm(64, 54), mm(85, 77), mm(1504, 1436), mm(28, 22), "cuff"),
        ]
        if armour:
            from armour import pressure_seal

            # The pressure liner rises above the ceramic at the rear.
            # Its front edge dips below the swept envelope of the jaw.
            collar = [
                (mm(109, 94), mm(77, 66), mm(105, 93), mm(1481, 1415), mm(50, 42), "body"),
                (mm(94, 80), mm(70, 60), mm(99, 88), mm(1498, 1430), mm(39, 33), "throat"),
                (mm(90, 77), mm(66, 57), mm(96, 85), mm(1529, 1461), mm(27, 23), "throat"),
                (mm(90, 77), mm(66, 57), mm(96, 85), mm(1545, 1477), mm(22, 19), "throat"),
                (mm(87, 75), mm(64, 55), mm(94, 83), mm(1548, 1480), mm(22, 19), "metal"),
                (mm(84, 72), mm(61, 52), mm(91, 80), mm(1548, 1480), mm(22, 19), "edge"),
                (mm(84, 72), mm(60, 51), mm(91, 80), mm(1511, 1441), mm(22, 19), "edge"),
            ]
        if b.base == "human":
            collar = [(x, f, bk, 1480 + (y - 1480) * 0.47, dy, chart) for x, f, bk, y, dy, chart in collar]
    for k, (x, f, back, y, scoop, tile) in enumerate(collar):
        z = ring(a, y - scoop * front**2, x, f, back)
        if armour:
            z = pressure_seal(b, z, k)
        ids = p.add(z, "collar")
        if coat:
            p.guides["front"].append(ids[centre])
        if armour and k in (1, 2, 3):
            cs = [1, 0.64, 0.41, 0]
            p.join(prev, ids, "throat", cs[k - 1], cs[k])
        else:
            p.join(prev, ids, tile, *([0.065, 0] if not k else [1, 0]))
        prev = ids
    if coat:
        from jacket import placket

        placket(p, b)
    for k, gate in gates.items():
        # From lower centre toward posterior, over the top, back to the pit.
        loop = np.r_[gate[0][:-1], [r[-1] for r in gate[:-1]], gate[-1][:0:-1], [r[0] for r in gate[:0:-1]]]
        sign = 1 if k == 3 * q else -1
        loop = np.roll(loop, -cut)
        if sign == -1:
            loop = np.roll(loop[::-1], 1)
        p.guides[f"armhole{sign}"] = loop
        sleeve(p, b, loop, sign)


def sleeve(p, b, loop, sign):
    tee, armour = p.item == "tshirt", p.item == "ceramic-suit"
    mm = b.pick
    n = len(loop)
    angle = np.arange(n) * 2 * np.pi / n
    ca, sa = np.cos(angle), np.sin(angle)
    down = ca.clip(0, 1)
    # x, lower cut, shoulder height, front/back breadth. The measured
    # twist centre, elbow and wrist set the pitch of the long sleeves.
    if tee:
        levels = [
            (0.01, 85, 81, 88),
            (0.15, 83, 79, 87),
            (0.34, 79, 74, 84),
            (0.51, 77, 73, 80),
            (0.70, 76, 74, 79),
            (0.744, 76, 74, 79),
            (0.75, 74.8, 72.8, 77.8),
        ]
    elif armour:
        levels = [
            (0, 76, 79, 78),
            (0.065, 78, 80, 79),
            (0.136, 77, 93, 87),
            (0.22, 76, 93, 87),
            (0.31, 75, 86, 83),
            (0.38, 73, 72, 72),
            (0.53, 68, 65, 66),
            (0.62, 66, 64, 64),
            (0.82, 59, 56, 57),
            (1, 55, 55, 53),
            (1.15, 56, 57, 55),
            (1.19, 61, 65, 63),
            (1.32, 58, 65, 61),
            (1.62, 50, 52, 51),
            (1.83, 43, 44, 44),
            (1.87, 38, 38, 38),
            (1.97, 38, 37, 38),
        ]
    else:
        levels = [
            (0, 86, 90, 94),
            (0.16, 82, 93, 93),
            (0.32, 78, 89, 90),
            (0.52, 73, 82, 82),
            (0.79, 68, 74, 78),
            (0.97, 62, 70, 70),
            (1.1, 62, 73, 72),
            (1.34, 63, 73, 70),
            (1.7, 52, 61, 56),
            (1.83, 48, 47, 48),
            (1.89, 44, 42, 43),
            (1.98, 43, 42, 43),
        ]
    if armour and b.mobile:
        levels = [level for level in levels if level[0] not in (0.53, 1.32)]
    if not b.mobile:
        rr = np.array(levels)
        levels = np.vstack([rr, (rr[:-1] + rr[1:]) / 2])
        levels = levels[levels[:, 0].argsort()]
    # Cut the first gusset out of the vacant armhole in the torso chart.
    # Move the UV split away from the axillary fold so that its complete
    # one-ring contributes to both the normals and the tangent frame.
    atlas = {
        idx: uv
        for face, uvs, tile in zip(p.faces, p.charts, p.tiles, strict=True)
        if tile == "body"
        for idx, uv in zip(face, uvs, strict=True)
    }
    outer = np.asarray([atlas[i] for i in loop])
    center = (outer.max(0) + outer.min(0)) * 0.5
    inner = center + (outer - center) * 0.50
    last = loop
    pv = 0
    for i, (t, low, high, depth) in enumerate(levels):
        x = np.interp(t, [0, 1, 2], [b.sh, b.elbow, b.wrist])
        size = mm(1.0, np.interp(t, [0, 0.42, 1, 2], [0.84, 0.79, 0.80, 0.84]))
        fold = (1.9 * np.sin(5 * angle + 5 * t) + 1.4 * np.sin(3 * angle - 4 * t)) if not armour else 0
        # Ease the inner sleeve to a rounded gusset. Avoid projecting a
        # long straight edge through the elbow on deep flexion.
        low -= mm(3, 9) * (1 - smooth(0.24, 0.50, t)) * smooth(0.14, 0.92, down)
        depth -= 7 * smooth(0.60, 0.95, t) * (1 - smooth(1.06, 1.4, t))
        if tee:
            low -= mm(9, 11) * smooth(0.21, 0.57, t) * smooth(0.34, 0.91, down)
            cuff = smooth(0.35, 0.72, t)
            extra = cuff * (8.5 - 5 * down + 2.8 * np.sin(5 * angle + 4 * t))
            depth += extra
            high += extra * 0.84
            fold += 2.6 * cuff * np.sin(7 * angle + 2 * t)
        elif not armour:
            if b.fem:
                depth -= 6 * (1 - smooth(0.10, 0.4, t))
                low -= 6 * smooth(0.14, 0.45, t) * (1 - smooth(0.9, 1.4, t))
            # The elbow gathers diagonally across the sleeve, with a
            # second, shallower crease where the forearm meets the cuff.
            compression = np.exp(-14 * (t - 1) ** 2) + 0.64 * np.exp(-64 * (t - 1.69) ** 2)
            wrinkle = 3.7 * np.cos(t * 33 + 3.6 * sa - 1.5 * ca) * compression
            fold += wrinkle * (1 - down**2)
            high += 1.8 * np.sin(t * 24 + 2 * sa) * compression
        y = b.ay + (-ca * np.where(ca > 0, low, high) + fold) * size
        z = b.az + (-sa * (depth + fold) + 1.6 * np.sin(t * 3)) * size
        # Draft the shoulder with a high outer roll. Keep ease below the
        # arm, then taper it out ahead of the range of elbow flexion.
        x = x + (4 * down - 3 * np.sin(angle)) * (1 - smooth(0.2, 0.7, t))
        if tee:
            x = x + smooth(0.50, 0.70, t) * (4 * np.sin(2 * angle + 0.2) - 4 * ca)
        if armour and 0.136 <= t <= 0.31:
            y -= down**2 * (-(9 if t < 0.32 else 5))
        ids = p.add(np.c_[sign * x, y, z], "sleeve")
        u0 = np.arange(n + 1) / n
        v = (t + 0.1) / (0.85 if tee else 2.1)
        if tee and i >= len(levels) - (4 if not b.mobile else 2):
            tile = "welt" if i != len(levels) - 1 else "edge"
        else:
            tile = "sleeve"
        if i == 0:
            for k in range(n):
                j = (k + 1) % n
                face = [last[k], last[j], ids[j], ids[k]]
                chart = [outer[k], outer[j], inner[j], inner[k]]
                p.faces.append(tuple(int(i) for i in (face if sign > 0 else face[::-1])))
                p.charts.append(chart if sign > 0 else chart[::-1])
                p.tiles.append("body")
        else:
            p.join(last, ids, tile, *([pv, v] if tile == "sleeve" else [0, 1]), flip=sign < 0, us=u0)
        last, pv = ids, v
    p.guides[f"cuff{sign}"] = last
