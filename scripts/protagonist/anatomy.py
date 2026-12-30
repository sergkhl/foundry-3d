"""Fitted sections of the canonical quad source, in +Z forward glTF space.

Dimensions in the sculpt tables are millimetres at 176 cm. Scale the whole
bind once after sculpting. Skinning uses loop coordinates and joint-relative
distances so the two statures share the solve.
"""

from dataclasses import dataclass

import numpy as np
from avatar_rig_kit.pis_weights import Skeleton


def ramp(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def bell(x, center, radius):
    return np.exp(-(((x - center) / radius) ** 2))


def power(x, exponent):
    return np.sign(x) * np.abs(x) ** exponent


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def axes(source):
    return source["loops"][source["triangles"]]


def relax(v, mesh, amount, iterations, *, rest=None):
    """Local curvature flow on the quad edges with inverse chord lengths."""
    if rest is None:
        rest = v
    corner, size = mesh["loops"], mesh["sizes"]
    nxt = np.arange(len(corner)) + 1
    nxt[np.cumsum(size) - 1] -= size
    i, j = corner, corner[nxt]
    use = amount[i] > 1e-6
    i, j = i[use], j[use]
    weight = 1 / np.maximum(np.linalg.norm(rest[i] - rest[j], axis=1), 1.0e-8)
    weight /= np.bincount(i, weights=weight, minlength=len(v))[i]
    for _ in range(iterations):
        d = np.zeros_like(v)
        np.add.at(d, i, (v[j] - v[i]) * weight[:, None])
        v += d * amount[:, None]


def skeleton(rig):
    names = tuple(str(n) for n in rig["names"])
    rest = np.tile(np.eye(4), (len(names), 1, 1))
    rest[:, :3, 3] = rig["positions"]
    return Skeleton(names, np.array([names.index(p) if p else -1 for p in rig["parents"]]), rest)


# The 64-sector rib cage loses seven sectors per side at the arm sockets.
def trunk():
    i = 64
    for row in range(1, 41):
        cols = np.arange(64)
        if 25 < row < 33:
            cols = cols[np.abs(cols % 32 - 16) >= 4]
        yield row, np.arange(i, i + len(cols)), cols
        i += len(cols)
    assert i == 2526


# Starting vertex of each 32-sided arm and 40-sided leg, in source order.
SIDES = (("left", 1, 2526, 5885), ("right", -1, 4202, 8486))


@dataclass(frozen=True)
class Figure:
    kind: str

    @property
    def female(self):
        return self.kind == "feminine"

    @property
    def legacy(self):
        return self.kind == "human"

    @property
    def scale(self):
        return (1670 / 1760 if self.female else 1.0) * 0.001

    @property
    def eye_scale(self):
        """Scale the globe, lids and socket lining about the same pivot."""
        return 1.0 if self.legacy else (1.081 if self.female else 1.070)

    @property
    def shoulder(self):
        return np.array((177.0, 1401.0, -16) if self.female else (207.0, 1390.0, -18))

    @property
    def wrist(self):
        return self.shoulder[0] + (471 if self.female else 505)

    @property
    def elbow(self):
        return self.shoulder[0] + (252 if self.female else 274)

    @property
    def grip(self):
        return np.array((0.863, 0.90, 0.824) if self.female else (0.937, 1.063, 0.949))

    def hand(self, p, sign):
        q = (p - [sign * 677.55, 1419.7, -45]) * self.grip
        # A cupped palm, with the little finger settling towards the ring
        # finger. Carry the phalanges and their bind points together.
        t = abs(q[..., 0])
        q[..., 2] += (2.5 + 0.08 * np.maximum(-q[..., 2], 0)) * ramp(60, 165, t)
        q[..., 1] -= (1.4 + 0.045 * np.maximum(-q[..., 2], 0)) * ramp(74, 143, t)
        return q + [sign * self.wrist, *self.shoulder[1:]]

    def arm_ring(self, ring, angle):
        """Brachialis, triceps, elbow epicondyles and tapering wrist."""
        # Centreline station, vertical and sagittal radii, depth and height.
        sections = np.array(
            [
                (108, 55.3, 53, -1, 0),
                (128, 54, 52, -1, 0),
                (147, 52.5, 51, -1, 0),
                (166, 51.6, 50, -2, -1),
                (185, 50.2, 48.6, -2, -1.5),
                (203, 48.2, 46.5, -2, -1.6),
                (220, 46, 44.3, -2, -1.5),
                (236, 43.9, 42.2, -2, -1.4),
                (249, 42, 41, -2, -1.3),
                (260, 40.7, 40.7, -2, -1),
                (268, 40.1, 40.9, -2, -1),
                (274, 39.9, 41.1, -2, -1),
                (282, 40.1, 41.9, -1, -1),
                (293, 41.4, 43.1, 0, -0.4),
                (306, 43.1, 44.7, 0.7, 0.2),
                (322, 44.8, 45.4, 1.2, 0.9),
                (340, 45.1, 44.9, 2, 1.5),
                (359, 44, 43.2, 2, 2),
                (380, 41.5, 41, 2, 2),
                (400, 38, 38, 2, 2),
                (420, 34, 35, 1, 1),
                (438, 31, 34, 0, 0),
                (454, 29, 33, 0, 0),
                (467, 27, 32, 0, 0),
                (478, 26, 31, 0, 0),
                (487, 26, 31, 0, 0),
                (494, 26, 30, 0, 0),
                (501, 25, 29, 0, 0),
                (506, 25, 28, 0, 0),
                (510, 24, 27, 0, 0),
            ]
        )
        sta, ry, rz, dz, dy = sections[ring - 9]
        s, c = -np.sin(angle), np.cos(angle)
        mass = 0.836 - 0.045 * bell(sta, 171, 91) - 0.022 * bell(sta, 327, 69) if self.female else 1.0
        lateral = 1 + 0.039 * np.sin(3 * angle + 0.6) * bell(sta, 168, 80)
        # The long extensor group turns towards the thumb.
        extensor = bell(sta, 342, 74) * (0.050 * np.cos(3 * angle + sta / 69))
        brachialis = 0.04 * bell(sta, 169, 76) * ramp(-0.15, 0.85, c)
        ulna = 0.032 * bell(sta, 267, 29) * ramp(-0.2, -0.86, c)
        radius = mass * (lateral + extensor + ulna + brachialis)
        sta = np.interp(sta, [0, 274, 510], [0, self.elbow - self.shoulder[0], self.wrist - self.shoulder[0]])
        y = ry * radius * s + dy
        z = rz * radius * c + dz - 1.74 * bell(sta, 274, 17) * ramp(0.15, -0.99, c)
        if ring >= 34:
            y = y * (1 - ramp(34, 38, ring)) + 23 * self.grip[1] * s * ramp(34, 38, ring)
            z = z * (1 - ramp(34, 38, ring)) + 26.7 * self.grip[2] * c * ramp(34, 38, ring)
        return self.shoulder + np.column_stack((sta + 0 * y, y, z))

    def torso(self, v):
        # Pelvis, overlocked tank hem, waist, ribs, pectorals, clavicles,
        # trapezius and neck. The bust changes both its depth and its falloff.
        # Heights, half-widths, front and back extents.
        f = self.female
        y = [
            0,
            912,
            929,
            941,
            948,
            952,
            959,
            973,
            995,
            1014,
            1034,
            1050,
            1070,
            1087,
            1105,
            1123,
            1144,
            1164,
            1177,
            1190,
            1202,
            1215,
            1228,
            1241,
            1255,
            1271,
            1291,
            1311,
            1333,
            1354,
            1375,
            1394,
            1410,
            1422,
            1433,
            1442,
            1450,
            1457,
            1464,
            1471,
            1477,
        ]
        if f:
            y = np.interp(
                y, [0, 912, 952, 1123, 1218, 1302, 1432, 1477], [0, 916, 973, 1127, 1228, 1315, 1437, 1484]
            )
            curves = [
                (1, 187, 97, 130),
                (2, 183, 96, 127),
                (3, 179, 95, 123),
                (4, 176, 95, 120),
                (5, 179, 99, 123),
                (6, 178, 98, 122),
                (8, 168, 94, 112),
                (11, 151, 89, 95),
                (15, 126, 85, 87),
                (17, 127, 84, 89),
                (19, 134, 85, 90),
                (20, 138, 89, 93),
                (21, 142, 96, 96),
                (22, 146, 110, 99),
                (23, 150, 121, 102),
                (24, 152, 130, 105),
                (25, 154, 135, 109),
                (26, 155, 134, 111),
                (27, 157, 124, 113),
                (28, 158, 111, 112),
                (29, 158, 98, 104),
                (30, 157, 87, 102),
                (31, 153, 77, 100),
                (32, 147, 69, 97),
                (33, 138, 63, 94),
                (34, 118, 58, 90),
                (35, 99, 54, 86),
                (36, 81, 51, 81),
                (37, 66, 48, 78),
                (38, 56, 46, 74),
                (39, 50, 44, 71),
                (40, 48, 43, 70),
            ]
        else:
            curves = [
                (1, 171, 96, 117),
                (2, 171, 98, 114),
                (3, 170, 100, 112),
                (4, 169, 101, 111),
                (5, 173, 104, 115),
                (6, 172, 104, 115),
                (8, 168, 105, 110),
                (11, 157, 104, 99),
                (15, 149, 104, 99),
                (17, 154, 103, 106),
                (19, 165, 103, 112),
                (20, 170, 104, 117),
                (21, 175, 107, 121),
                (22, 179, 112, 124),
                (23, 182, 119, 126),
                (24, 183, 124, 128),
                (25, 184, 127, 130),
                (26, 185, 126, 132),
                (27, 186, 121, 132),
                (28, 185, 113, 131),
                (29, 183, 103, 127),
                (30, 180, 93, 122),
                (31, 174, 86, 115),
                (32, 166, 75, 111),
                (33, 155, 69, 107),
                (34, 137, 64, 102),
                (35, 120, 60, 98),
                (36, 101, 55, 93),
                (37, 85, 50, 88),
                (38, 73, 47, 83),
                (39, 66, 45, 79),
                (40, 61, 44, 76),
            ]
        a, *sections = np.array(curves).T
        for row, ids, cols in trunk():
            width, front, back = (np.interp(row, a, q) for q in sections)
            if not f and not self.legacy:
                # Sweep the external obliques inward before the lower ribs
                # flare. Preserve the attachment of the anterior axillary fold.
                width -= 10.4 * bell(row, 13.5, 5.9) - 3.9 * bell(row, 21, 2.2)
                front -= 3.1 * bell(row, 14, 4.2)
            theta = (cols - 32) * (np.pi / 32)
            s, c = np.sin(theta), np.cos(theta)
            chest = bell(row, 25, 4.6)
            x = width * power(s, 0.96)
            z = (front - back + (front + back) * power(c, 0.96 - 0.065 * chest)) * 0.5
            lateral = np.abs(x) / width
            # Pectoral bellies under tension, shallow sternum, scapular planes.
            z += (
                ramp(0.1, 0.8, c)
                * chest
                * ((15 if f else 9) * bell(lateral, 0.49, 0.30) - (2 if f else 3) * bell(lateral, 0, 0.14))
            )
            z += ramp(-0.2, -0.95, c) * (6 * bell(lateral, 0, 0.14) - 4 * chest * bell(lateral, 0.54, 0.27))
            z -= 5 * ramp(-0.4, -0.99, c) * bell(row, 1, 2.8) * bell(lateral, 0.52, 0.29)
            # The iliac and hem loops dip towards the abdomen.
            height = y[row] + (-10 * bell(row, 1, 1.2) + 5 * bell(row, 5, 3)) * c**2 * (-1 if row >= 3 else 1)
            height += (48.00 if f else 49.00) * lateral**2 * bell(row, 25, 4.4)
            height += (23.0 if f else 25.0) * lateral**2 * bell(row, 33.75, 4.2)
            # Gentle hollow above and ledge below the clavicles.
            shelf = bell(row - 1.85 * lateral, 31.3, 1.06) * ramp(0.15, 0.8, c)
            z += 4.6 * shelf - 5 * bell(lateral, 0, 0.14) * shelf
            # Give the lateral rib cage a stable, nearly vertical axillary wall.
            wall = ramp(0.64, 0.98, lateral) * bell(row, 24, 4.2)
            x *= 1 - 0.087 * wall
            x += (5.5 if f else 7) * power(s, 3) * bell(row, 20, 3.9) * ramp(24.6, 21.8, row)
            v[ids] = np.column_stack((x, height, z))
        # Blend the last four trapezius loops into the exact 64-point neck.
        for row, ids, cols in trunk():
            if row == 35:
                trapezius = v[ids, 1].copy()
            if row >= 36:
                t = ramp(36, 41, row)
                v[np.ix_(ids, [0, 2])] = (1 - t) * v[np.ix_(ids, [0, 2])] + t * v[np.ix_(cols, [0, 2])] * (
                    1 + 0.028 * (41 - row)
                )
                # Carry the upper trapezius monotonically up to the
                # sternocleidomastoid, avoiding a shelf at the UV cut.
                blend = (row - 35) / 6
                v[ids, 1] = trapezius + (v[cols, 1] - trapezius) * blend

    def arms(self, v, source):
        # Work outwards from the seam. A sloping first ring carries the
        # front of the deltoid onto the pec and the underside onto the lat.
        f = self.female
        edge = {}
        for face in np.split(source["loops"], np.cumsum(source["sizes"])[:-1]):
            for a, b in zip(face, np.roll(face, 1), strict=True):
                a, b = sorted((int(a), int(b)))
                if a < 2526 <= b < 5878:
                    edge[b] = a
        angle = np.arange(32) * np.pi / 16
        t, u = -np.sin(angle), np.cos(angle)
        for _, sign, arm, _ in SIDES:
            mirror = [sign, 1, 1]
            # Match adjacent sectors by the cross-ring quad edges.
            border = np.array([edge[i] for i in range(arm, arm + 32)])
            p = v[border] * mirror
            # Ease corner curvature into the surrounding chest.
            cap = np.array(
                [
                    [52, 66],
                    [60, 69],
                    [64, 71],
                    [65, 71],
                    [65, 69],
                    [64, 66],
                    [62, 62],
                    [59, 59],
                    [57, 55],
                ]
            )
            mass = 0.82 if f else 1
            for ring in range(39):
                if ring < len(cap):
                    ry, rz = cap[ring] * mass
                    x = p[:, 0] + (ring + 1) / 9 * (self.shoulder[0] + 96 * mass - p[:, 0])
                    down = np.maximum(0, -t)
                    ry -= mass * 16 * down * bell(ring, 2, 3)
                    rz -= mass * 8 * bell(ring, 1, 3)
                    # Extend the axillary fold inward under the arm.
                    y0 = (-4 + ring * 0.45) * mass
                    q = (
                        np.column_stack(
                            (
                                x - self.shoulder[0],
                                y0 + t * (ry + 4 * bell(ring, 4, 2.9)),
                                rz * u + 2.0 * t,
                            )
                        )
                        + self.shoulder
                    )
                    blend = (0.67, 0.37, 0.16, 0.065, 0.01, 0, 0, 0, 0)[ring]
                    q = (1 - blend) * q + blend * p
                    q[:, 0] = x
                    q[:, 1:] += np.column_stack((np.maximum(0, t) * 6, -4 * np.ones_like(t))) * bell(
                        ring, 0, 2
                    )
                    q[:, 1] += (4.0 if f else 7.0) * down * bell(ring, 0, 2.35)
                else:
                    q = self.arm_ring(ring, angle)
                crest = bell(ring, 5.7, 4.4) * ramp(-0.03, 0.95, t)
                q[:, 1] -= (11.8 if f else 8.5) * mass * crest
                q[:, 1] += 3.12 * mass * bell(ring, 18.85, 4.02) * t
                q[:, 1] += 2.22 * mass * bell(ring, 20.2, 2.88) * ramp(-0.24, 0.94, t)
                q[:, 1] -= (2.1 if f else 0.0) * bell(ring, 8.3, 3.8) * t
                q[:, 2] += 0.45 * mass * bell(ring, 5.6, 3.9) * u
                q[:, 1] -= 1.0 * mass * bell(ring, 10.5, 3.65) * ramp(0, -0.8, t)
                v[arm + ring * 32 : arm + ring * 32 + 32] = q * mirror
            hand = slice(arm + 39 * 32, arm + 1676)
            v[hand] = self.hand(v[hand], sign)

    def legs(self, v):
        # Elliptic cross sections through quad, adductors, patella, calf
        # heads and ankle bones. Each section is one anatomical station.
        f = self.female
        leg = np.array(
            [
                # ring, height, centre x/z, half width and sagittal radius
                (0, 894, 92, -7, 88, 102),
                (3, 837, 95, -4, 88, 103),
                (6, 774, 102, -1, 87, 99),
                (9, 703, 107, 4, 83, 92),
                (12, 637, 112, 7, 78, 85),
                (15, 588, 116, 7, 71, 76),
                (17, 561, 118, 5, 65, 69),
                (19, 534, 120, 3, 60, 64),
                (21, 509, 121, 0, 60, 63),
                (23, 480, 123, -4, 56, 60),
                (25, 446, 128, -16, 54, 63),
                (27, 405, 134, -29, 58, 67),
                (29, 362, 141, -39, 63, 70),
                (31, 319, 145, -44, 60, 65),
                (33, 278, 148, -46, 53, 55),
                (35, 238, 150, -46, 46, 48),
                (37, 205, 151, -46, 41, 43),
                (40, 165, 152, -46, 35, 39),
                (42, 139, 152, -45, 34, 40),
                (44, 116, 153, -44, 36, 46),
                (46, 97, 153, -41, 38, 57),
                (48, 84, 154, -39, 38, 68),
            ],
            float,
        )
        if f:
            leg[:, 2] += np.interp(leg[:, 0], [0, 8, 20, 32, 48], [7, 7, 2, 2, 4])
            leg[:, 4:] *= np.interp(
                leg[:, 0],
                [0, 5, 10, 15, 20, 25, 31, 42],
                [1.06, 1.052, 0.975, 0.938, 0.93, 0.945, 0.94, 0.91],
            )[:, None]
            leg[:, 1] += np.interp(leg[:, 0], [0, 5, 20, 48], [4, 7, 15, 0])
        angle = (np.arange(40) - 6) * np.pi / 20
        s, c = np.sin(angle), np.cos(angle)
        # Keep the central gusset intact.
        v[5878:5885, 0] = 0
        v[5878:5885, 1] += 4 if f else 0
        v[5878:5885, 2] *= 1.055 if f else 1.02
        for _, sign, _, start in SIDES:
            for ring in range(49):
                ix = np.arange(start + ring * 40, start + (ring + 1) * 40)
                y, cx, cz, rx, rz = (np.interp(ring, leg[:, 0], field) for field in leg[:, 1:].T)
                # Vastus medialis teardrop, patella and outer condyle.
                r = (
                    1
                    + 0.105 * bell(ring, 16.5, 2.75) * bell(s, -0.68, 0.38) * ramp(0, 0.75, c)
                    + 0.058 * bell(ring, 20, 2.15) * bell(s, 0, 0.46) * ramp(0, 1, c)
                    + 0.058 * bell(ring, 22, 2) * bell(s, 0.94, 0.26)
                    - 0.059 * bell(ring, 18.4, 1.7) * bell(s, 0.61, 0.29) * ramp(0, 0.9, c)
                )
                # Asymmetric gastrocnemius and a narrow front tibial ridge.
                r += (
                    0.07
                    * bell(ring, 28.5 + 1.8 * s, 4.4)
                    * ramp(0, -0.7, c)
                    * np.cos(3.6 * (angle - np.pi) - 2.9)
                )
                r += 0.048 * bell(ring, 28.5 - 2.2 * s, 4.2) * bell(s, 0.81, 0.38)
                r += 0.073 * bell(ring, 43 + 0.6 * s, 1.5) * bell(abs(s), 1, 0.19)
                x = cx + rx * r * s
                z = cz + rz * r * c + 2.6 * bell(ring, 31, 8) * ramp(0.82, 1, c)
                z -= 3.1 * bell(ring, 29, 5.8) * bell(s, -0.48, 0.28) * ramp(0, 0.7, c)
                h = y - 3.9 * s * bell(ring, 9, 3)
                h -= (1 - 0.86 * c) * (9.7 if f else 5.2) * bell(ring, 44, 2.6)
                # Preserve topology at the crotch and metatarsals. Use a
                # soft transition between the saddle and the thigh sections.
                src = v[ix].copy()
                src[:, 0] = (sign * src[:, 0] + sign * 1.17) * (1.094 if f else 1.012)
                src[:, 1] += (11 if f else 8) * ramp(1, 38, src[:, 0])
                src[:, 2] *= 1.13 if f else 1.08
                blend = ramp(0, 5, ring)
                p = (1 - blend) * src + blend * np.column_stack((x, h, z))
                v[ix] = p * [sign, 1, 1]
            # Sock follows the ankle and flattens beneath the heel, ball
            # and toes. Leave the contact patch exactly on the ground.
            foot = v[start + 49 * 40 : start + 2601]
            x, y, z = foot.T.copy()
            width = 0.84 if f else 0.92
            turn = np.maximum(0, z + 36) * 0.045
            foot[:, 0] = sign * (154 + 4 * f + (sign * (x + 1.17) - 147 - turn) * width + turn)
            foot[:, 1] = y * 0.91
            foot[:, 2] = -44 + (z + 50) * (0.89 if f else 0.95)
            # Roll the heel into the plantar surface and round the toe box.
            heel = ramp(-53, -124, z)
            toe = ramp(63, 141, z)
            foot[:, 2] += heel * (6.4 * ramp(40, 0, y) + 1.4 * bell(y, 83, 13))
            foot[:, 2] -= toe * (2.6 * ramp(18, 0, y) + 2.5 * ramp(24, 43, y))
            foot[:, 0] += sign * (151 - sign * x) * (0.085 * ramp(23, 0, y) + 0.095 * heel)
            self.ankle(v[start + 38 * 40 : start + 2601], sign)

    def ankle(self, points, sign):
        """Achilles, malleoli, longitudinal arch and low metatarsal dome."""
        x, y, z = points.T.copy()
        f = self.female
        a = sign * x - (158 if f else 154) - 0.064 * np.maximum(0, z + 43)
        front = ramp(-54, 65, z)
        taper = ramp(157, 77, y)
        arch = bell(z, -4, 41) * ramp(30, -27, a)
        # Lower the vamp and roll the upper surface of the toe box into
        # the sole. Preserve the loaded ball and calcaneal contact pads.
        instep = (0.119 + 0.129 * front + 0.026 * f) * taper * ramp(1.2, 26, y)
        points[:, 1] *= 1 - instep
        points[:, 1] += (3.0 + 8.1 * arch) * bell(z, -6, 38) * ramp(44, 0, y)
        points[:, 0] -= sign * a * (0.073 * taper + 0.081 * arch + 0.055 * bell(y, 116, 23))
        # The calcaneal bulge sits below a gently hollowed Achilles tendon.
        back = ramp(-53, -100, z)
        points[:, 2] += back * (5.7 * bell(y, 80, 25) + 5.1 * ramp(23, 0, y))
        points[:, 2] -= back * 1.69 * bell(y, 42, 24)
        points[:, 2] += ramp(66, 129, z) * (3.1 * bell(y, 21, 18) - 0.60 * ramp(15, 0, y))

    def finish(self, v, b):
        """Round the gluteal and palmar transitions across chart boundaries."""
        f = self.female
        x, y, z = v.T.copy()
        a = abs(x)
        pelvis = bell(y, 890, 71)
        glute = bell(a, 75, 58) * ramp(-13, -89, z)
        v[:, 2] -= (20 if f else 14) * pelvis * glute
        v[:, 2] += (8 if f else 6) * bell(a, 0, 21) * ramp(-52, -105, z) * pelvis
        v[:, 1] -= (13 if f else 48) * bell(y, 852, 78) * bell(a, 0, 57)
        # Carry the quad mass down past the hem without changing the saddle.
        v[:, 0] += (
            np.sign(x) * (1.6 if f else 5.6) * power((a - 102) / 98, 1.2) * bell(y, 712, 92) * ramp(1, 22, a)
        )
        wrist = bell(a, self.wrist, 29) * ramp(self.shoulder[1] - 65, self.shoulder[1] - 40, y)
        join = bell(y, 895, 29) * ramp(2, 37, a)
        relax(v, b, 0.48 * join + 0.42 * wrist, 6)
        # Round the rear of the sock and the tip of the toe without
        # moving the two ground-contact patches or the ankle joint.
        heel = ramp(-58, -91, z) * ramp(98, 66, y)
        toe = ramp(80, 133, z) * ramp(57, 25, y)
        relax(v, b, 0.42 * (heel + toe) * ramp(3, 14, y), 4)

    def head_fit(self, p, *, bind=None):
        """Bilateral skeletal and soft tissue proportions, preserving eye volume."""
        if self.legacy:
            return p.copy()
        if bind is None:
            bind = p
        f = self.female
        x, y, z = p.T.copy()
        x += 1.569798
        a = abs(x)
        side = np.sign(x)
        # Lay out the zygoma, ramus, temple and cervical columns as one
        # continuous contour. The jaw stays broad on the angular face,
        # with the soft mass of the cheek higher on the oval face.
        neck = ramp(1530, 1482, y) * ramp(78, 40, z)
        jaw = bell(y, 1540, 24) * ramp(-46, 21, z) * ramp(18, 53, a)
        cheek = bell(y, 1594 if f else 1587, 23) * ramp(14, 53, a) * ramp(-5, 49, z)
        buccal = bell(y, 1565, 26) * ramp(19, 48, a) * ramp(-26, 27, z)
        jawline = bell(y, 1524, 18) * ramp(17, 39, a) * ramp(-25, 49, z)
        chin = bell(y, 1521, 18) * ramp(54, 23, a) * ramp(33, 67, z)
        plane = ramp(42, 64, a)
        # Ease the neck into trapezius, then the nape into the occiput.
        trap = ramp(1509, 1473, y)
        base = (0.024 if f else 0.173) + (0.143 if f else 0.117) * trap
        width = (0.058 if f else 0.154) + (0.057 if f else 0.042) * bell(y, 1607, 46)
        width = width + (base - width) * ramp(1551, 1510, y)
        width *= ramp(95, 75, a)
        x += x * width * (0.45 + 0.55 * np.maximum(plane, ramp(1538, 1505, y)))
        collar = ramp(1516, 1472, y) * ramp(47, 1, abs(z + 12)) * ramp(17, 45, a)
        x += side * (2.2 if f else 6.1) * collar
        x += (1.5 if f else 2.3) * side * cheek + (-1.6 if f else 6.1) * side * jaw
        x += (4.55 if f else 1.4) * side * buccal
        x += (-1.9 if f else 2.45) * side * jawline
        x += (-0.095 if f else 0.121) * chin * x
        # The mouth and its lining share a horizontal scale and lift at
        # the corners. Use the same field through the pucker and smile.
        lips = ramp(24, 13, a) * ramp(76, 90, z) * bell(y, 1553, 11)
        oral = ramp(39, 18, a) * ramp(46, 77, z) * bell(y, 1553, 19)
        x += (0.16 if f else 0.14) * x * oral
        corner = ramp(3, 21, a) * oral
        # Broaden the alae whilst retaining a fine bridge. Keep the base
        # of the columella in front of the philtral pillars.
        bulb = ramp(78, 99, z) * bell(a, 0, 15) * bell(y, 1582, 10)
        wing = bell(a, 11, 7) * bell(y, 1579, 9) * ramp(76, 95, z)
        nose = ramp(75, 93, z) * ramp(23, 10, a) * ramp(1568, 1582, y) * ramp(1624, 1602, y)
        x += (0.056 if f else 0.156) * x * nose + (1.25 if f else 1.93) * side * wing
        forward = ramp(1480, 1556, y)
        occiput = ramp(20, -78, z)
        vault = ramp(1720, 1665, y)
        z += (11.2 if f else 14.2) * forward * (1.0 - 0.98 * occiput) * vault
        z -= (6 if f else 12) * occiput * ramp(1518, 1630, y) * vault
        z += (6.6 if f else 7.5) * neck * (1 - 2.2 * occiput)
        z += (3.1 if f else 2.4) * cheek - 1.3 * jawline
        z += (4.52 if f else 1.92) * buccal * ramp(75, 56, a)
        z += (-3.6 if f else 2.25) * nose + (1.1 if f else 1.5) * bulb + 1.7 * wing
        z += (2.85 if f else 0.83) * lips + (-0.36 if f else 3.1) * chin
        z += (0.62 if f else 1.92) * bell(y, 1636, 10) * ramp(10, 24, a) * ramp(62, 40, a) * ramp(30, 70, z)
        y += np.interp(
            y,
            [1482, 1510, 1540, 1567, 1595, 1630, 1660, 1729.91],
            [9, 12, 13, 13, 17, 17, 20, 30.09] if f else [0, -4, 1, 2, 12, 13, 17, 30.09],
        )
        y += (2.35 if f else -0.6) * cheek + 2.14 * corner
        y += (1.88 if f else 0.28) * chin + (1.6 if f else 0.53) * oral
        y += (1.7 if f else -0.48) * bulb
        y += (8.7 if f else 15.5) * collar
        # A rounded vault, blended below the parietal eminence. Use the
        # radial parameterisation through the pole so meridians stay in
        # order and the last fan meets the crown with a level tangent.
        c = np.array([0, 1664 if f else 1661, -5])
        p = np.column_stack((x, y, z))
        q = p - c
        radius = (81.1 if f else 86.0, 1760 - c[1], 101.0 if f else 106.4)
        lateral, superior, sagittal = (q / radius).T
        level = (np.hypot(lateral, sagittal) ** 2.17 + abs(superior) ** 2.17) ** (1 / 2.17)
        dome = ramp(1645, 1714, y)
        p += q * (dome * (1 / np.maximum(level, 0.1) - 1))[:, None]
        # Keep the surveyed stature. Lift the facial block into the vault
        # and shorten the meridians above the supraorbital ridge. Use bind
        # heights at the throat so the mandible retains its full travel.
        rise = 20.8 if f else 20.4
        head = ramp(1482, 1510, bind[:, 1])
        superior = np.maximum(0.0, p[:, 1] - (1656 if f else 1651))
        p[:, 1] += rise * head - rise * superior / (104 if f else 109)
        # Flatten the frontal table above the brow and tuck the occiput
        # into the shorter posterior arc, leaving the mastoid free.
        p[:, 2] -= 3.4 * ramp(1646, 1701, y) * ramp(29, 90, z)
        p[:, 2] += 4.1 * ramp(1560, 1650, y) * ramp(-46, -100, z)
        return p

    def joints(self, source):
        rig = load(source / "rig.npz")
        p = dict(zip(rig["names"], rig["positions"] * 1000, strict=True))
        f = self.female
        p.update(
            root=[0, 0, 0],
            hips=[0, 972 if f else 966, 0],
            spine=[0, 1075, -5],
            chest=[0, 1185, -14],
            upperChest=[0, 1292, -18],
            neck=[0, 1472, -22],
        )
        for name in ("head", "leftEye", "rightEye", "jaw"):
            p[name] = self.head_fit(p[name][None])[0]
        if not self.legacy:
            for name, sign in (("leftEye", 1), ("rightEye", -1)):
                p[name] += [sign * (1.49 if f else 1.25), 0.0, -2.4 if f else -2.85]
        for side, sign, _, _ in SIDES:
            mirror = np.array([sign, 1, 1])
            p[side + "Shoulder"] = [sign * (86 if f else 99), self.shoulder[1] - 22.0, -9]
            p[side + "UpperArm"] = self.shoulder * mirror
            p[side + "LowerArm"] = np.array([self.elbow, *self.shoulder[1:]]) * mirror
            p[side + "Hand"] = np.array([self.wrist, *self.shoulder[1:]]) * mirror
            for name in rig["names"]:
                if str(name).startswith(
                    tuple(side + f for f in ("Thumb", "Index", "Middle", "Ring", "Little"))
                ):
                    p[name] = self.hand(p[name], sign)
            p[side + "UpperLeg"] = [sign * (96 if f else 89), p["hips"][1], 0]
            p[side + "LowerLeg"] = [sign * (123 if f else 121), 531 if f else 516, -13]
            p[side + "Foot"] = [sign * (157 if f else 153), 101, -49]
            p[side + "Toes"] = [sign * (165 if f else 161), 36, 78]
            for joint, tip in (
                ("UpperArm", "LowerArm"),
                ("LowerArm", "Hand"),
                ("UpperLeg", "LowerLeg"),
                ("LowerLeg", "Foot"),
            ):
                p[side + joint + "Twist"] = (np.asarray(p[side + joint]) + p[side + tip]) * 0.5
        rig["positions"] = np.array([p[n] for n in rig["names"]]) * self.scale
        return rig

    def body(self, source, rig):
        b = load(source / "Body.npz")
        v = b["v"] * 1000
        v[:64] = self.head_fit(v[:64])
        self.torso(v)
        self.arms(v, b)
        self.legs(v)
        self.finish(v, b)
        b["v"] = v * self.scale
        b["w"] = self.weights(b, rig)
        return b

    def weights(self, b, rig):
        """One shoulder fan per socket, with chest-locked axillary roots."""
        v = b["v"]
        w = np.zeros((len(v), 64))
        col = {name: i for i, name in enumerate(rig["names"])}
        w[:64, col["neck"]] = ramp(36, 44, 41)
        w[:64, col["upperChest"]] = 1 - ramp(36, 44, 41)
        for row, ids, cols in trunk():
            a = np.abs(cols % 32 - 16)
            spine = ramp(4, 13, row)
            chest = ramp(10, 16, row)
            rib = ramp(14, 18, row)
            neck = ramp(36, 44, row)
            lift = ramp(22.5, 26, row) * ramp(8, 3.9, a) * ramp(38.5, 33.25, row)
            lift = lift * (0.27 + 0.73 * ramp(0.26, 0.68, np.abs(v[ids, 0]) / self.shoulder[0] / self.scale))
            lift *= 0.73 + (1 - 0.73) * ramp(25, 28.5, row)
            lift *= 1 - 0.15 * ramp(4, 7, a) * ramp(23, 27, row)
            w[ids, col["hips"]] = 1 - spine
            w[ids, col["spine"]] = spine * (1 - chest)
            w[ids, col["chest"]] = spine * chest * (1 - rib)
            w[ids, col["upperChest"]] = spine * chest * rib * (1 - neck) * (1 - lift)
            w[ids, col["neck"]] = neck
            for side, sign, _, _ in SIDES:
                w[ids, col[side + "Shoulder"]] = lift * (1 - neck) * (v[ids, 0] * sign > 0)
        w[5878:5885, col["hips"]] = 1
        for side, sign, arm, leg in SIDES:

            def set_w(ids, side=side, **parts):
                for joint, val in parts.items():
                    w[ids, col[side + joint]] = val

            ix = np.arange(arm, arm + 39 * 32)
            ring = (ix - arm) // 32
            top = 0.5 * (1 - np.sin((ix - arm) * np.pi / 16))
            station = (abs(v[ix, 0]) / self.scale - self.shoulder[0]) / (self.elbow - self.shoulder[0])
            arm_w = ramp(-0.245, 0.613, station) * ramp(-1.8 - 3 * top, 2.2 - 4.3 * top, ring)
            axillary = ramp(0.69, 0.02, top) * ramp(0, 4.5, ring) * ramp(12, 5, ring)
            arm_w += 0.112 * axillary
            clav = (1 - arm_w) * ramp(-5.0 - 4.0 * top, 0.39 - 4.0 * top, ring)
            # Dense contour loops at a hinge are a poor measure of distance.
            # Give the compressed side a longer arc to absorb flexion. Keep
            # the olecranon and patella relatively rigid on the other side.
            elbow = rig["positions"][col[side + "LowerArm"]]
            length = abs(elbow[0] - rig["positions"][col[side + "UpperArm"], 0])
            along, high, front = ((v[ix] - elbow) / length).T
            reach = 0.203 + 0.189 * ramp(-0.10, 0.13, front - 0.28 * high)
            flex = ramp(-reach, reach, along * sign)
            palm = ramp(32, 38, ring)
            twist = 0.69 * ramp(7, 14, ring) * (1 - ramp(14, 20, ring))
            roll = 0.88 * ramp(22, 33, ring)
            ua = arm_w * (1 - flex)
            la = flex * (1 - palm)
            w[ix, col["upperChest"]] = 1 - arm_w - clav
            set_w(
                ix,
                Shoulder=clav,
                UpperArm=ua * (1 - twist),
                UpperArmTwist=ua * twist,
                LowerArm=la * (1 - roll),
                LowerArmTwist=la * roll,
                Hand=palm,
            )
            # Transfer the palm and individual phalanges from the canonical bind.
            hand = slice(arm + 39 * 32, arm + 1676)
            for name in rig["names"]:
                if "g_" + name in b:
                    w[hand, col[name]] = b["g_" + name][hand]
            ix = np.arange(leg, leg + 2601)
            ring = (ix - leg) // 40
            hip = rig["positions"][col[side + "UpperLeg"]]
            pivot = rig["positions"][col[side + "LowerLeg"]]
            length = hip[1] - pivot[1]
            lateral, high, front = ((v[ix] - pivot) / length).T
            reach = 0.17 + 0.335 * ramp(-0.1, 0.095, -front - 0.35 * sign * lateral)
            knee = ramp(-reach, reach, -high)
            # The medial gusset stays with the pelvis for longer. The
            # outer quadriceps carry the leg rotation up to the hip crease.
            medial = ramp(0.195, 0.012, sign * v[ix, 0] / length)
            thigh = ramp(0.096 + 0.214 * medial, 0.615 + 0.09 * medial, 1 - high)
            foot = ramp(40, 48, ring)
            toe = foot * ramp(0.37, 0.87, v[ix, 2] / rig["positions"][col[side + "Toes"], 2])
            w[ix, col["hips"]] = (1 - thigh) * (1 - knee)
            twist = 0.42 * ramp(5, 13, ring) * (1 - ramp(13, 18, ring))
            shin = 0.65 * ramp(22, 38, ring)
            set_w(
                ix,
                UpperLeg=thigh * (1 - knee) * (1 - twist),
                UpperLegTwist=thigh * (1 - knee) * twist,
                LowerLeg=knee * (1 - foot) * (1 - shin),
                LowerLegTwist=knee * (1 - foot) * shin,
                Foot=foot - toe,
                Toes=toe,
            )
        w[w < 1e-7] = 0
        if (np.count_nonzero(w, axis=1) > 4).any() or w.sum(1).min() < 0.98:
            raise ValueError("Unbound vertex or excessive joint count")
        return w / w.sum(1, keepdims=True)


def balance_shoulders(body, rig, clips):
    """Limit inward displacement of the rib cage under the authored actions.

    For each chest vertex, projection onto the rest normal is linear in
    clavicle weight in upper-chest space. The worst pose therefore gives a
    direct simplex bound. Transfer the residual back to upperChest. The
    outer clavicle at the acromion retains its supporting role. No absolute
    offsets or per-avatar coordinate tests enter the weight calculation.
    """
    from avatar_rig_kit.armpit_qa import (
        _vertex_normals,
        build_standard_pose_transforms,
        load_npz_clip_transforms,
    )

    sk = skeleton(rig)
    poses = list(build_standard_pose_transforms(sk).values())
    for clip in clips:
        poses.extend(m for _, m in load_npz_clip_transforms(clip, sk, max_frames=1000))
    upper = sk.names.index("upperChest")
    transforms = np.stack(poses)
    relative = np.linalg.inv(transforms[:, upper : upper + 1]) @ transforms
    v, weights = body["v"], body["w"]
    normals = _vertex_normals(v, axes(body))
    torso_ids = np.concatenate([ids for _, ids, _ in trunk()])
    for side, *_ in SIDES:
        clavicle = sk.names.index(side + "Shoulder")
        ids = torso_ids[weights[torso_ids, clavicle] > 0]
        baseline = weights[ids, clavicle]
        poses = relative[:, clavicle]
        disp = poses[:, :3, :3] @ v[ids].T + poses[:, :3, 3:4] - v[ids].T
        inward = -np.einsum("pdi,id->pi", disp, normals[ids]).min(0)
        limit = 0.00248 * np.ptp(v[:, 1])
        capped = np.minimum(baseline, limit / np.maximum(inward, 1e-8))
        # Share the attachment with the thorax. A rigid attachment here
        # would produce a visible hinge on a raised shoulder.
        capped[baseline > 0.945] = 0.84
        weights[ids, upper] += baseline - capped
        weights[ids, clavicle] = capped


def settle_surface(body, rig, clips, variants=()):
    """Re-evaluate the chest load at the final chart cuts and LOD.

    Surface normals limit load on the infraclavicular hollow and the
    anterior/posterior axillary folds. The same vertex can border two
    differently oriented sides of a sleeve, so take the tighter bound.
    """
    from avatar_rig_kit.armpit_qa import (
        _vertex_normals,
        build_standard_pose_transforms,
        load_npz_clip_transforms,
    )
    from geometry import split_corners

    sk = skeleton(rig)
    poses = list(build_standard_pose_transforms(sk).values())
    for clip in clips:
        poses.extend(m for _, m in load_npz_clip_transforms(clip, sk, max_frames=1000))
    upper = sk.names.index("upperChest")
    transforms = np.stack(poses)
    relative = np.linalg.inv(transforms[:, upper : upper + 1]) @ transforms
    v, weights = body["v"], body["w"]
    origin, _, _, faces = split_corners(body)
    vi = np.r_[origin, np.arange(len(v))]
    views = []
    for points in (v, *variants):
        normals = np.vstack((_vertex_normals(points[origin], faces), _vertex_normals(points, axes(body))))
        # Leave headroom for quantization and for the small change of
        # tangent caused by the region splits at the reduced resolution.
        views.append((points, normals, 0.00262 * np.ptp(v[:, 1]) if points is v else 0.00469))
    for side, *_ in SIDES:
        clavicle = sk.names.index(side + "Shoulder")
        corner = np.flatnonzero((weights[vi, clavicle] > 0) & (body["source"][vi] < 2526))
        ids = vi[corner]
        baseline = weights[:, clavicle].copy()
        poses = relative[:, clavicle]
        capped = baseline.copy()
        for points, normals, limit in views:
            disp = poses[:, :3, :3] @ points[ids].T + poses[:, :3, 3:4] - points[ids].T
            inward = -np.einsum("pdi,id->pi", disp, normals[corner]).min(0)
            target = limit / np.maximum(inward, 1e-8)
            if points is not v:
                # Preserve the shared axillary fan. Blend in the additional
                # clavicle constraint over the upper pectoral insertion.
                y = sk.rest[sk.names.index(side + "UpperArm"), 1, 3]
                blend = ramp(0.903 * y, 0.964 * y, v[ids, 1])
                target = capped[ids] + blend * np.minimum(0, target - capped[ids])
            np.minimum.at(capped, ids, target)
        capped[baseline >= 0.835] = baseline[baseline >= 0.835]
        weights[:, upper] += baseline - capped
        weights[:, clavicle] = capped
