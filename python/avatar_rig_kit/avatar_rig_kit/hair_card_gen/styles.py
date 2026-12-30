"""Seeded silhouettes for the six modular cuts.

The tables use head-local millimetres and azimuth/elevation in degrees.
Every path, including the loops of the knot, starts on the registered
scalp. Free ends are unconstrained until the final surface contact pass.
"""

from __future__ import annotations

import numpy as np

from ._geometry import HairGuide, hairline_elevation, smooth, unit
from .curves_groom import Lock

STYLES = (
    "hair_swept_part",
    "hair_textured_crop",
    "hair_feathered_layers",
    "hair_bound_knot",
    "hair_curly_crown",
    "hair_coily_locs",
)
CHAINS = dict(zip(STYLES, (4, 4, 6, 5, 6, 8), strict=True))


# Names are carried into the Blender curves and packed layout for both
# tiers. Every card in these regions is kept, including fine edge fibres.
BOUNDARIES = frozenset(
    {
        "hairline",
        "baby",
        "inner",
        "earline",
        "ear",
        "brush",
        "temple",
        "nape",
        "occipital",
        "part",
        "seam",
        "frame",
        "front_loc",
        "fringe",
        "underfringe",
        "feather",
    }
)


class _Comb:
    def __init__(self, scalp, style, seed):
        self.scalp = scalp
        self.cut = STYLES.index(style)
        self.long = self.cut in (2, 5)
        self.rng = np.random.default_rng(seed + 41 * self.cut)
        self.locks = []

    def trace(self, a, e, lift=0):
        p, n = self.scalp.trace(a, e)
        return p * 1000 + n * np.asarray(lift)[..., None]

    def add(self, region, path, width, chain, layers=1, lane=1, *, bank=0, profile="v", frame_origin=None):
        p = np.asarray(path, float) * 0.001
        p[0] = self.scalp.project(p[0])[0]
        guide = HairGuide(p, width * 0.001, layers, region)
        self.locks.append(Lock(guide, lane, chain, profile, bank, frame_origin, region in BOUNDARIES))

    def _growth_line(self, a):
        if not self.long:
            return hairline_elevation(a)
        # The part ends high at the midline. The exposed follicles
        # continue down the brow on either side before the sideburns.
        angle = abs(a - 1.7)
        edge = 24.3 - 0.17 * angle - 0.0069 * angle**2
        return edge + smooth(29, 53, angle) * (hairline_elevation(a) - edge)

    def hairline(self):
        """Ease short, overlapping follicles into the sweep of each cut."""
        rng = self.rng
        part = (14, -12, 2, 0, 1, 5)[self.cut]
        t = np.linspace(0, 1, 13)
        for i, a in enumerate(np.linspace(-62, 62, 31)):
            a += rng.uniform(-0.8, 0.8)
            side = 1 if a > part else -1
            hand = int(side > 0)
            e = self._growth_line(a) + rng.uniform(-1.9, 0.1)
            lateral = np.tanh((a - part) / 22)
            sweep = (23, 9, 20, 13, 13, 23)[self.cut] * lateral
            rise = (39 - 13 * smooth(29, 60, abs(a))) * rng.uniform(0.84, 1.09)
            arc = sweep * t + rng.uniform(-2.3, 2.3) * np.sin(4.8 * t)
            lift = (8 if self.cut == 3 else 10) * rng.uniform(0.75, 1.1)
            if self.long:
                lift *= 0.44
                arc += 10 * side * smooth(0, 0.76, t)
            offset = 1.35 + lift * smooth(0.20, 0.98, t)
            path = self.trace(a + arc, e + rise * t, offset)
            lane = (1, 2, 1, 3)[i % 4] if self.cut == 3 else i % 2
            self.add("hairline", path, rng.uniform(15, 19), hand, lane=lane, bank=side * 0.045)
            # Down-swept baby hairs and a few longer, returning wisps.
            # Stagger both ends to avoid a comb of equidistant dark teeth.
            b = a + rng.uniform(-2, 2)
            flick = rng.uniform(4, 10) * side
            yaw = b + flick * t + side * np.sin(t * np.pi) * rng.uniform(-1.7, 1.7)
            pitch = self._growth_line(b) + rng.uniform(3.5, 8.5) - rng.uniform(7, 12) * t
            pitch += rng.uniform(-2.3, 0.3) * np.sin(t * np.pi)
            path = self.trace(yaw, pitch, 1.6 + 1.6 * np.sin(t * 2.8))
            self.add("baby", path, rng.uniform(4.0, 8.5), hand, lane=4 + int(i % 3 == 0))
        # Cross the center at the roots before diverging. These inner
        # cards fill in under the part without lifting a shelf off the brow.
        for i, a in enumerate(np.linspace(-36, 36, 15)):
            e = self._growth_line(a) + rng.uniform(0.3, 2.4)
            arc = (3.9 + np.sin(2.4 * i)) * np.sin(3.4 * t)
            lift = (6.3 if self.cut == 3 else 12.0) + 2 * np.sin(2.1 * i)
            if self.cut in (0, 2, 5):
                arc += np.tanh((a - part) / 9) * 32 * smooth(0, 0.82, t)
                lift = 4.8 + 1.3 * np.sin(2.1 * i)
            path = self.trace(a + arc, e + (72 - e) * t, 1.45 + lift * smooth(0.13, 0.72, t))
            self.add("inner", path, 22, int(a > part), lane=int(self.cut == 3))

    def earline(self, side, hand):
        """Comb around the helix, filling the valley behind each ear."""
        # Trace backwards over the ear, then turn down into the nape.
        # Use overlapping, differently pitched layers. The shorter fibres
        # lie under the swept side locks and the dedicated webbing strip.
        t = np.linspace(0, 1, 25)
        for j in range(3):
            a = 51 + j * 1.8 + (89 + j * 2) * t
            e = np.interp(
                a,
                [50, 61, 72, 84, 96, 105, 113, 122, 134, 150],
                [14, 5.5, 5.1, 7.2, 8.2, 6.3, -1, -12, -24, -32],
            )
            e += j * 5.7 + 0.9 * np.sin(t * 6 + j)
            lift = 3.1 + j * 0.65 + 0.65 * np.sin(5 * t)
            if self.cut == 3:
                lift -= 0.45 + 0.96 * j
            path = self.trace(side * a, e, lift)
            self.add("earline", path, 22.5 + j, 2 + hand, lane=0)
        # Overlap behind the helix and turn across the occiput. Protect
        # this low layer even on styles with widely spaced hanging ropes.
        for j in range(3):
            a = 111 + j + 91 * t
            e = -20 + 8.4 * j - 3.7 * np.sin(3.2 * t + 0.23 * j) + 7.4 * smooth(0.36, 0, t)
            path = self.trace(side * a, e, 4.2 + 0.8 * np.sin(5 * t + j))
            self.add("occipital", path, 23.0, 2 + hand, lane=0)
        path = self.trace(side * (68 + 4 * np.sin(2.5 * t)), 24 - 43 * t, 3.3 + 2.1 * np.sin(t * 3))
        self.add("ear", path, 16.5, 2 + hand, lane=0)
        # Overlap the underlayer in the actual growth direction. Keep
        # the last centimetre behind the helix or on the sideburn.
        for i, a in enumerate((62, 68, 74, 79, 85, 91, 97, 103, 109, 114, 119, 124, 130)):
            end = np.interp(
                a, [62, 70, 79, 90, 102, 108, 114, 119, 130], [-19, -16, 0.9, 1.8, 1, -4, -21, -30, -38]
            )
            end += self.rng.uniform(-0.65, 0.65)
            rise = 32 + 6 * np.sin(i * 1.9) + 0.25 * (a - 62)
            depth = 3.3 + 1.15 * np.sin(i * 2.2)
            if self.cut == 3:
                # Roots grow back towards the tie on this cut.
                yaw = a + (23 if a < 113 else 10) * t**1.4
                pitch = end + (rise - end) * t
                lift = 1.5 + (depth + 3.4) * np.sin(1.8 * t)
            else:
                yaw = a + (1 - t) * (4.5 * np.sin(2.1 * i) - 2)
                pitch = rise + (end - rise) * t
                lift = 2.2 + (depth + 1.8) * np.sin(2.85 * t)
            path = self.trace(side * yaw, pitch, lift)
            lane = 2 if self.cut == 3 and i < 2 else i % 2
            self.add("ear", path, 16.2 + 1.9 * np.sin(i * 3.7), 2 + hand, lane=lane)

    def lower(self):
        """Overlapping temple, postauricular and graduated nape locks."""
        volume = (13, 9.5, 15, 7.5, 17, 14)[self.cut]
        for side in (-1, 1):
            hand = int(side > 0)
            # Brushed underneath the free locks, above the ear and curling
            # down to the occiput. These long, fine sections can lie flush
            # against the inside webbing when the goggles are fitted.
            a = np.linspace(40, 189, 19)
            e = 28 - (a - 40) * 0.236 + 4.2 * np.sin(np.deg2rad(4.3 * a))
            path = self.trace(side * a, e, 3.7 + 1.2 * np.sin(np.deg2rad(a * 3)))
            self.add("brush", path, 13, 2 + hand, 1, 0)
            self.earline(side, hand)
            count = (15, 15, 10, 12, 11, 9)[self.cut]
            for i, a in enumerate(np.linspace(47, 177, count)):
                u = (a - 47) / 130
                end = np.interp(
                    a,
                    [47, 64, 71, 81, 94, 104, 116, 130, 145, 177],
                    [0, -18, -22, 3, 5.5, 2, -27, -45, -51, -56],
                )
                end += self.rng.uniform(-2.2, 2.2)
                if self.cut == 1:
                    end += 6 * smooth(102, 160, a)
                start = 36 + 20 * u + self.rng.uniform(-4, 4)
                dist = self.rng.uniform(-1.7, 2.4)
                phase = self.rng.uniform(-1, 1)
                t = np.array([0, 0.2, 0.43, 0.63, 0.81, 1.0])
                angles = a + np.interp(a, [47, 71, 92, 119, 162], [13, 3, 0, 2, 0]) * t
                angles += phase * 3.9 * np.sin(t * 4.7) - 4.8 * (1 - t)
                e = start + t * (end - start)
                depth = (volume + dist) * np.array([0, 0.61, 0.93, 1.0, 0.74, 0.24])
                if self.cut == 3:
                    # Combed upward, from behind the ear to the gathering.
                    if a < 80:
                        continue
                    e = np.linspace(max(end + 8, -39), 36, len(t))
                    angles += 36 * np.sin(1.36 * t) * (1 - u)
                    depth = (volume + dist) * np.array([0, 0.41, 0.77, 1, 0.89, 0.56])
                path = self.trace(side * angles, e, depth)
                if a < 74:
                    # Never brush across the helix on a sideburn.
                    path[:, 2] = np.maximum(path[:, 2], 24 + 6 * (1 - t))
                self.add(
                    "temple" if a < 104 else "nape",
                    path,
                    26 + 5 * u,
                    2 + hand,
                    1,
                    0,
                    bank=side * -0.12,
                )

            for i in range(5):
                r = i / 4
                path = self.trace(
                    side * np.array([46 + 13 * r, 53 + 12 * r, 60 + 11 * r, 66 + 8 * r]),
                    [27 + 6 * r, 18 + 3 * r, 7 - 2 * r, -6 - 15 * r],
                    [0, 5, 6, 3.2],
                )
                self.add("temple", path, 12 + 2 * r, hand, 1, 3 if self.cut == 3 else 2)
            for i in range(5):
                a = 117 + i * 11.4
                e = -32 - i * 5.5 + self.rng.uniform(-4, 4)
                path = self.trace(
                    side * np.array([a - 8, a - 3, a, a + 4]), [15, 2, e * 0.53, e], [0, 8, 9, 3.8]
                )
                self.add("nape", path, 12.5 if self.cut == 3 else 17.5, 2 + hand, 1, 3)

    def crown(self):
        """Radial overlap behind the whorl, with a directional kick."""
        for i, a in enumerate(np.linspace(65, 295, 19)):
            b = 1 if a > 180 else -1
            e = self.rng.uniform(71, 86)
            tip = np.interp(abs(a - 180), [0, 58, 95, 115], [-11, -1, 14, 13])
            height = (18, 11, 11, 12, 24, 14)[self.cut] + self.rng.uniform(-2.1, 1.8)
            path = self.trace(
                a + b * np.array([11, 6, 4, -2, -6, -7]),
                np.linspace(e, tip, 6),
                height * np.array([0, 0.68, 1, 0.97, 0.82, 0.57]),
            )
            self.add("base", path, 34, 2 + int(b < 0), 2 if i % 3 == 0 else 1, 0)

    def _part(self, x, pitch, lift=0):
        """Backwards along the sagittal curve, x in local millimetres."""
        x, theta = np.broadcast_arrays(x, np.deg2rad(pitch))
        r = np.sqrt(1 - (x / 80) ** 2)
        offset = np.stack((x, 96 * r * np.sin(theta), 103 * r * np.cos(theta)), axis=-1)
        p, n = self.scalp.project(self.scalp.center + offset * 0.001)
        return p * 1000 + n * np.asarray(lift)[..., None]

    def _crest(self):
        """Run two narrow, overlapping ribbons back underneath the lateral falls."""
        for side in (-1, 1):
            f = np.linspace(0, 1, 55)
            x = side * (16.7 + 3.1 * np.sin(4.6 * f))
            pitch = 24 + 129 * f
            a = np.deg2rad(pitch)
            crest = np.column_stack(
                (
                    x,
                    97 + (99.62 + 1.35 * side) * np.sin(a),
                    (125.5 + 1.6 * side * smooth(90, 39, pitch)) * np.cos(a) - 12,
                )
            )
            lead = smooth(0, 0.059, f)
            base = self._part(x, 22 + 136 * f, 1.6)
            path = base + (crest - base) * lead[:, None]
            self.add("seam", path, 9.5, int(side > 0), lane=0, bank=side * 0.45)

    def parting(self):
        """Cover the part with overlapping arcs, then split into the two banks."""
        rng = self.rng
        locs = self.cut == 5
        long = self.long
        part = 18 if not long else 5 if locs else 2
        # Follow the part just under the two banks. Keep the low seam
        # covered even where one side rolls over the other.
        t = np.linspace(0, 1, 27)
        for j in range(-3, 4):
            x = part * (1 - 0.82 * t) + 5.0 * j + 3.6 * np.sin(7.8 * t + 1.5 * j)
            height = 6.8 + 0.24 * j**2 + 0.8 * np.sin(5 * t + j)
            lift = 1.35 + height * smooth(0.04, 0.31, t) * smooth(1.14, 0.80, t)
            if long:
                start = (23.2 if locs else 26.0) - 1.2 * abs(j) + 0.56 * np.sin(3.9 * j)
                path = self._part(x, start + (141 - start + j) * t, 0.68 * lift)
            else:
                path = self._part(x, 17.5 + 1.1 * j + (124 + j) * t, lift)
            self.add("seam", path, 19, int(j > 0), lane=0)
        if self.cut == 2:
            self._crest()
        for side in (-1, 1):
            hand = int(side > 0)
            count = 12 if locs else 18 if long else 19
            for i in range(count):
                u = i / (count - 1)
                phi = (17.7 if locs else 19.1) + (126 if long else 109) * u
                phi += rng.uniform(-1.1, 1.1)
                x = part * (1 - 0.77 * u) + side * rng.uniform(-1.4, 2.9)
                # Stagger the roots across the part so the two rolls
                # overlap as they leave the head, including on the locs.
                x -= side * ((5.4 if locs else 6.3) + 2.1 * np.sin(3.2 * i))
                phi += side * (1.5 if locs else 1.0)
                a = (43 + 129 * u) if long else (49 + 89 * u)
                a += rng.uniform(-1.45, 1.45)
                phase = rng.uniform(-np.pi, np.pi)
                width = rng.uniform(18.2, 21.6) if locs else rng.uniform(22, 29) + 5 * np.sin(np.pi * u)
                angle = np.deg2rad(a)
                sx, cz = side * np.sin(angle), np.cos(angle)
                if long:
                    self._length(x, phi, width, phase, sx, cz, side, i, u)
                    continue
                # Leave the part tangentially. Carry the radial direction
                # over the temple on a continuous arc before releasing it.
                v = np.linspace(0, 1, 23)
                start = self._part(x, phi)
                center = self.scalp.center * 1000
                tangent = np.array(
                    [
                        side * 0.60,
                        0.68 * np.cos(np.deg2rad(phi)),
                        -0.33 * np.sin(np.deg2rad(phi)),
                    ]
                )
                aim = np.array([80 * sx, 33, 101 * cz])
                w = v[:, None]
                radial = (start - center) * (1 - w**2) + 99 * tangent * w * (1 - w) + aim * w**2
                p, n = self.scalp.project(self.scalp.center + radial * 0.001)
                front = smooth(0.37, 0.0, u)
                # The offset part is highest at the forelock.
                volume = 20.3 + side * (1.4 - 4.8 * smooth(0.48, 0.02, u))
                volume += rng.uniform(-1.8, 2.1) + 1.7 * np.sin(7.9 * v + phase)
                lift = 1.4 + volume * smooth(0.10, 0.36, v)
                top = p * 1000 + n * lift[:, None]
                roll = np.sin(v * np.pi) ** 2 * front
                top[:, 1] += roll * (13 if side < 0 else 5)
                top[:, 2] += roll * 8
                top[:, 1] += np.sin(np.pi * v) * (5.1 + side) * np.sin(np.pi * u)
                top[:, 2] += np.sin(2.7 * v) * (3.5 * np.sin(phase) + 11 * np.sin(np.pi * u))
                self._sweep(top, width, phase, side, hand, i, u)
            if long:
                self._face_fibres(side, hand, locs)
            else:
                self._forelocks(side, hand, part)

    def _sweep(self, top, width, phase, side, hand, i, u):
        """Continue the roll backwards over the ear with a soft kick."""
        v = np.linspace(0, 1, 10)
        a = 51 + u * 84 + 4.8 * np.sin(phase)
        arc = (42 - 22 * u + 4 * np.cos(phase)) * (v + 0.15 * np.sin(v * 3.3))
        end = 6 - 37 * smooth(0.37, 0.99, u) + 6.2 * np.sin(phase)
        e = 25 + (end - 25) * v + 2.5 * np.sin(5 * v + phase)
        tip = self.trace(side * (a + arc), e, 17.5 - 14 * smooth(0.12, 1.0, v))
        if i < 3:
            tip = [
                [side * (73 + 88 * u), 115 + 10 * u, 70 - 143 * u],
                [side * (71 + 140 * u), 94 + 2.7 * i, 61 - 155 * u],
            ]
        path = np.vstack((top[:19], tip))
        self.add("part", path, width, hand, lane=(1, 0, 2, 1)[i % 4], bank=-side * 0.12)
        if i % 2 == 1:
            away = np.sin(np.linspace(0, np.pi * 0.83, len(path))) ** 2
            path = path + np.outer(away, [side * 4.5, 4.4, 4.2 - 8.2 * u])
            self.add("sweep", path, width * 0.64, hand, 2, 2 if i % 4 == 1 else 3, bank=-side * 0.18)

    def _forelocks(self, side, hand, part):
        """Slip separated tips off the first wave at both temples."""
        for j in range(6):
            r = j / 5
            x = part + side * (2 + 2 * r)
            root = self._part(x, 17.1 + 4.2 * r)
            path = [
                root,
                self._part(x + side * 10, 19 + 5 * r, 1.7),
                [x + side * 25, 144 + 6 * r, 99 - 3 * r],
                [side * (45 + 5 * r), 137 + 9 * r, 101 - 4 * r],
                [side * (62 + 8 * r), 119, 95 - 10 * r],
                [side * (69 + 5 * r), 90 - 6 * r, 81 - 8 * r],
            ]
            if side < 0:
                path[2:] = [
                    [x - 21, 153 + 6 * r, 110 - 3 * r],
                    [-24 - 11 * r, 143 + 7 * r, 118 - 2 * r],
                    [-31 - 17 * r, 119, 117 - 9 * r],
                    [-20 - 35 * r, 89 + 13 * r, 109 - 18 * r],
                ]
            self.add("fringe", path, 8.3 + 5 * r, hand, 1, (4, 3, 5, 2, 4, 5)[j], bank=side * 0.1)

    def _face_fibres(self, side, hand, locs):
        """Loose, staggered fibres just inside the mass of the first lock."""
        t = np.linspace(0, 1, 19)
        for j in range(10):
            phase = 2.37 * j + 0.9 * side
            a = 1.7 + side * (1.4 + 2.71 * j + np.sin(phase))
            yaw = a + side * (13 + 5 * np.cos(phase)) * t
            pitch = self._growth_line(yaw) + 3.3 - (7.8 + 2.3 * np.sin(phase)) * t
            pitch -= (3.65 + 1.6 * np.sin(phase)) * np.sin(np.pi * t)
            lift = 1.4 + (4.9 + 2.1 * np.cos(phase)) * np.sin(2.6 * t)
            path = self.trace(yaw, pitch, lift)
            self.add("baby", path, 6.2 + 2.1 * np.sin(phase), hand, lane=4 + j % 2)
        for j in range(6 if locs else 8):
            phase = 2.4 * j + 0.9 * side
            x = 1.4 + 2.9 * j
            root = self._part(side * x, 27.7 - 0.18 * x)
            drop = 3.4 * np.sin(phase) - (5.5 if locs else 1.8)
            end = 54 + 2.05 * j + side * 2.2
            path = [
                root,
                [side * (x + 8), root[1] - 6, root[2] + 2],
                [side * (26 + 3 * j), 120 - 1.2 * j + drop, 103 - 0.85 * j],
                [side * (42 + 2.85 * j), 103 - 1.5 * j + drop, 107 - 1.5 * j],
                [side * end, 80 + drop, 101 - j],
                [side * (end - 1 + drop), 48 - j, 100 - 1.45 * j],
                [side * (end + 6), 28 - 7 * j, 90 - j],
            ]
            if locs or j % 3 == 2:
                path = path[: 4 + j % 2]
            if locs:
                path[2][1] -= 1.8 * np.sin(phase)
                path[2][2] -= 4.5 + 1.2 * j
                # Wrap two fibres over the first rope as it leaves the skin.
                if j in (2, 3):
                    path[2][2] += 10.5
                    path[3][2] += 2.8
                    path[2][1] += 4.2
            elif j in (1, 2, 5):
                # Slip a few tips inside the diagonal edge of the main layer.
                path[1][1] -= 3.4 + 1.1 * np.cos(phase)
                path[2][1] -= 6.7 + 2.2 * np.cos(phase)
                path[3][0] -= side * (4.8 + 1.2 * np.sin(phase))
            self.add("fringe", path, 6.9 + 1.1 * np.cos(phase), hand, lane=4 + j % 2, bank=side * 0.13)

    def _long_arc(self, root_x, phi, width, phase, sx, cz, side, i, u):
        """Leave the parted roots on a quarter ellipse, vertical at the temple."""
        locs = self.cut == 5
        rise = self.rng.uniform(-1.8, 2.1)
        # The first loc of each bank starts lower on the brow arc.
        # The next rows spiral back across the part in staggered pairs.
        if locs:
            if i == 0:
                root_x = 1.7 + side * (14.4 + 1.4 * side)
                phi = 21.2 + 0.28 * side
                width *= 0.79
            else:
                root_x += side * (0.4 + 3.4 * np.sin(2.4 * i + side))
                phi += (-1.1 + 1.4 * np.cos(1.7 * i + side)) * (1 - u)
                if i <= 3:
                    phi += (2.1, -0.1, 0.3)[i - 1]
                if i == 1:
                    root_x -= side * 2
        else:
            root_x -= side * (2.4 + 1.2 * np.cos(phase))
            phi += 11.1 * (1 - u)
            width *= 1 - 0.425 * smooth(0.18, 0, u)
        start = self._part(root_x, phi)
        v = np.linspace(0, 1, 29)
        theta = 0.5 * np.pi * v
        s, c = np.sin(theta), np.cos(theta)
        front = smooth(0.30, 0, u)
        join = 88 - 13 * front
        end = np.array([103 * sx, join, 119 * cz - 2])
        end += front * np.array([side * ((-1.4 if locs else 1.6) + 2.1 * side), 0, 6.2 - side])
        end += [1.9 * np.cos(phase), 0, 1.4 * np.sin(phase)]
        if locs:
            end[0] += side * 7 * np.exp(-((end[2] / 36) ** 2))
        x = root_x + (end[0] - root_x) * s
        y = join + (start[1] - join) * c
        if locs:
            sweep = smooth(0.485, 0.099, u)
            roll = (smooth(0.10, 0.32, v) if i < 3 else smooth(0.02, 0.23, v)) * c
            y -= (8.3 if i == 0 else 15 + 2.9 * np.sin(phase)) * sweep * s * c**2
            y += (15.8 + 0.4 * rise) * roll * (1 - sweep)
            if i == 3:
                y -= 3.9 * np.sin(np.pi * v)
        else:
            roll = smooth(0.0, 0.109, v) * c
            y -= (8.4 + 0.8 * side) * front * s * c**2
            y += (20.4 + 0.4 * rise) * roll * (1 - front)
        z = start[2] + (end[2] - start[2]) * smooth(0, 1, v)
        z += ((13.2 if locs else 14.4) * front + (0.165 if locs else 0.22) * start[2] * (1 - front)) * roll
        return np.column_stack((x, y, z)), end, width, phi

    def _free_lengths(self, top, end, phase, sx, cz, side, u):
        """Blend the vertical tangent into a loose wave below the temple."""
        locs = self.cut == 5
        lower = self.rng.uniform(-98, -54) if locs else self.rng.uniform(-103, -78)
        lower += 49 * smooth(0.30, 0, u) - 16 * smooth(0.62, 0.9, u)
        v = np.linspace(0, 1, 26)
        y = 105 + (lower - 105) * v
        turn = np.sin(6.1 * v + phase)
        twist = np.sin(15 * v + phase)
        wave = 4.4 * turn + (2.15 if locs else 1.05) * twist
        shoulder = smooth(0.57, 1, v)
        z = (117 + 6 * v + wave) * cz - 2 + 4 * shoulder + 2 * turn
        x = (98 + 7 * v + wave + 1.8 * np.sin(u * 21)) * sx
        x += side * (6 if locs else 9) * shoulder
        x += side * 13 * np.exp(-(((y - 66) / 46) ** 2) - (z / 48) ** 2)
        face = smooth(0.26, 0, u)
        x -= side * (6.6 if locs else 9.1) * np.sin(v * 3.7) * face
        z += 7.8 * np.sin(v * 3.2) * face
        if locs:
            lateral = 2.8 * np.cos(15 * v + phase) + 2.9 * turn
            x += side * cz * lateral + 1.8 * sx * shoulder
            z -= side * sx * lateral - 6.6 * cz * shoulder
        curtain = np.column_stack((x, y, z))
        join = end[1]
        tail = curtain[curtain[:, 1] < join - 2]
        fade = smooth(join, join - 55, tail[:, 1])
        tail[:, [0, 2]] = end[[0, 2]] + (tail[:, [0, 2]] - end[[0, 2]]) * fade[:, None]
        return np.vstack((top, tail))

    def _loc_roots(self, top, phi, phase, side, hand, i):
        """Interleave the short underside fibres with the next row across the part."""
        base = top[:17].copy()
        t = np.linspace(0, 1, len(base))
        base[:, 0] -= side * (20 if i == 0 else 2) * (1 - t) ** 2
        base[:, 1] += (13 - 12 * t if i == 0 else 1) + 1.7 * np.sin(4.1 * t + phase)
        base[:, 2] += (5.6 + 1.4 * np.sin(phase)) * np.sin(2.7 * t)
        if i in (3, 4):
            base[:, 1] += 2.4 * np.sin(2.9 * t)
            base[:, 2] += 1.1 * np.sin(3.4 * t)
        self.add("fringe", base, 14.5, hand, lane=1 if i else 3, bank=side * 0.11)
        if i in (1, 2, 3):
            # Close the scallop under the next coiled root.
            a = 3 + side * np.linspace(-10, 56, 17)
            e = phi + 9.8 - (12.7 + 3.4 * np.cos(phase)) * t**1.27
            root = self._part(a, e, 1.6 + (8.9 + side) * np.sin(2.9 * t))
            self.add("fringe", root, 18.5, hand, lane=2, bank=side * 0.09)

    def _length(self, root_x, phi, width, phase, sx, cz, side, i, u):
        """Continue each parting row into a coiled rope or layers of feathered tips."""
        locs = self.cut == 5
        hand = int(side > 0)
        top, end, width, phi = self._long_arc(root_x, phi, width, phase, sx, cz, side, i, u)
        path = self._free_lengths(top, end, phase, sx, cz, side, u)
        if locs and i < 8:
            self._loc_roots(top, phi, phase, side, hand, i)
        chain = 2 + hand + 2 * (u > 0.45)
        if locs:
            chain += 2 * (u > 0.73)
            region = "front_loc" if i < 3 else "loc"
            self.add(region, path, width, chain, lane=i % 2, profile="tube", bank=phase)
            if i >= 3 and i % 2 == 0:
                # Fine fibres wind around the denser core and stop just
                # short of the rounded end. Leave the seated rows alone.
                short = path[:-2].copy()
                t = np.linspace(0, 1, len(short))
                short += np.outer(smooth(0.16, 0.5, t), [sx * 6, 0, cz * 6])
                short[:, 0] += 2.1 * np.sin(23 * t + phase) * smooth(0.17, 0.36, t)
                self.add("loc", short, width * 0.72, chain, lane=2, profile="cross", bank=phase + 0.37)
            return
        self.add(
            "frame" if i < 3 else "part",
            path,
            width * 1.17,
            chain,
            lane=2 if i == 0 else i % 2,
            bank=side * 0.05,
        )
        # Feather a second, shorter layer out of the same flowing arc.
        stop = len(path) - 11 + i % 6
        short = path[:stop].copy()
        t = np.linspace(0, 1, len(short))
        short += np.outer(smooth(0.12, 0.63, t), [sx * 6, 3.7, cz * 6])
        short += np.outer(smooth(0.77, 1, t), [side * (9 + 3 * np.sin(phase)), 0, 8.0 * cz])
        self.add(
            "drape",
            short,
            width * 0.68,
            chain,
            2 if i % 4 == 2 else 1,
            3 if i == 0 else 1 + i % 3,
            bank=-side * 0.13,
        )
        if i % 2 == 0 or i < 3:
            wisp = path.copy()
            t = np.linspace(0, 1, len(wisp))
            wisp += np.outer(smooth(0.08, 0.47, t), [sx * 12, 4, cz * 12])
            wisp += np.outer(smooth(0.72, 1, t), [side * 10, -13, 8 * np.sin(phase)])
            self.add("feather", wisp, width * 0.46, chain, lane=4 + int(i % 4 == 2), bank=side * 0.15)

    def crop(self):
        """Short, forward-combed planes over a softer taper at the sides."""
        # Graduated under-fringe. Keep each tip close to the forehead
        # and follow the overlying locks' oblique comb direction.
        for i, a in enumerate(np.linspace(-53, 59, 23)):
            t = np.linspace(0, 1, 11)
            b = a - 9 + 2.9 * np.sin(4.5 * t + i)
            e = hairline_elevation(b) - 2.5 + 2.1 * np.sin(1.9 * i)
            yaw = a + (b - a) * t
            lift = 1.8 + (6 + np.cos(i)) * np.sin(2.97 * t)
            path = self.trace(yaw, e + (30 + np.cos(i * 3)) * (1 - t), lift)
            self.add("underfringe", path, 16 + 3 * np.sin(i), int(a > 0), lane=i % 3)
            if i % 2:
                path[1:, 2] += 3.1 * np.sin(t[1:] * 2.5)
                self.add("underfringe", path, 10, int(a > 0), lane=4 + int(i % 4 == 3))
        for row, angle in enumerate((48, 68, 89, 112)):
            for j, u in enumerate(np.linspace(-1, 1, 14)):
                a = angle + self.rng.uniform(-5, 9)
                e = self.rng.uniform(6.6, 14.4) + 18.3 * row + 3.1 * np.sin(6 * u + row)
                t = np.linspace(0, 1, 12)
                # End the projected section above the brow so the last
                # ray cannot hit the back of a socket. Drop the tips free.
                along = np.deg2rad(a + (max(e, 15) - a) * t)
                x = u * (1 + 0.19 * t) - 0.32 * t + 0.095 * np.sin(t * 4.8 + 2 * u)
                axis = np.column_stack((x, np.sin(along), np.cos(along)))
                p, normal = self.scalp.project(self.scalp.center + axis * self.scalp.radii)
                depth = 14.5 + 2.5 * np.sin(2.45 * j + row) + self.rng.uniform(-1.9, 1.9)
                height = depth * np.sin(2.44 * t)
                path = p * 1000 + normal * height[:, None]
                path[:, 1] -= max(15 - e, 0) * 1.55 * t**3
                path[:, 2] += max(15 - e, 0) * 0.86 * t**3
                path[:, 0] += self.rng.uniform(-7, 6) * t**2
                self.add(
                    "fringe" if row == 0 else "crop",
                    path,
                    self.rng.uniform(18, 25),
                    int(u > 0),
                    4 if (row + j) % 8 == 0 else 2 if j % 3 == 0 else 1,
                    (row + j) % 3,
                    bank=self.rng.uniform(-0.18, 0.23),
                )

    def tied(self):
        """Draw low temple and nape roots up to a coiled occipital knot."""
        for side in (-1, 1):
            t = np.linspace(0, 1, 14)
            # Turn a narrow foundation up into the tie at the front
            # of the helix. This crosses the horizontal ear followers.
            path = self.trace(side * (63 + 11 * t), -13 + 53 * t, 1.55 + 2.6 * np.sin(2.8 * t))
            self.add("ear", path, 17.5, 2 + int(side > 0), lane=0)
            # Fine upward strokes alternate with the down-swept baby
            # hairs. Continue the broken edge into the sideburn.
            for j, a in enumerate(np.linspace(1.5, 69, 18)):
                e = hairline_elevation(a) - 4.3 - 2.1 * np.sin(3.8 * j)
                e -= 13 * smooth(55, 69, a)
                yaw = a + (4 + 12 * smooth(0, 63, a)) * t + 1.8 * np.sin(4 * t + j)
                pitch = e + (19 + 3.3 * np.cos(j)) * t
                path = self.trace(side * yaw, pitch, 1.6 + 3.2 * np.sin(2.6 * t))
                self.add("baby", path, 8 + 1.4 * np.cos(2 * j), int(side > 0), lane=4 + int(j % 4 == 1))
            for j in range(11):
                a = 46 + 2.9 * j
                e = hairline_elevation(a) + 2.1 * np.sin(j * 3.9) + 0.5
                path = self.trace(
                    side * (a + (29 + 0.9 * j) * t),
                    e + 30 * t + 1.9 * np.sin(5.2 * t + j),
                    1.6 + (7.8 + 2 * np.cos(j)) * np.sin(1.95 * t),
                )
                self.add("temple", path, 9.3 + 2.0 * np.sin(j * 4.2), int(side > 0), lane=(2, 4, 3, 5)[j % 4])
        for i, a in enumerate(np.linspace(-178, 178, 45)):
            side = 1 if a >= 0 else -1
            edge = np.interp(
                abs(a), [0, 28, 42, 53, 67, 87, 106, 125, 145, 178], [21, 25, 21, 16, 6, 12, 7, -16, -33, -42]
            )
            if abs(a) < 60:
                edge = hairline_elevation(a) + 1.7
            start = self.trace(a, edge + self.rng.uniform(-1.5, 2.1))
            target = np.array([side * 10, 164, -81])
            t = np.linspace(0, 1, 17)
            aim = np.array([side * 39 * np.sin(np.deg2rad(abs(a))), 19 + 86 * smooth(145, 0, abs(a)), -8])
            path = start + (target - start) * t[:, None] + aim * np.sin(t * np.pi)[:, None]
            p, n = self.scalp.project(path * 0.001)
            height = (10.6 + 3.2 * np.sin(i * 3.7)) * smooth(0.04, 0.53, t) + 3 * t
            path = p * 1000 + n * height[:, None]
            path[:, 0] += side * (2.8 + 1.6 * np.cos(4.1 * i)) * np.sin(2 * np.pi * t)
            self.add("base", path, 21, int(side > 0), 3 if i % 8 == 3 else 2 if i % 3 == 0 else 1, i % 3)
        # Strands wind in a common direction. Their free ends return
        # into the knot, concealing the join at the outer pole.
        for i, az in enumerate(np.linspace(0, 2 * np.pi, 25, endpoint=False)):
            t = np.linspace(0, 1, 23)
            theta = az + 2.24 * t + 0.13 * np.sin(5 * t + az)
            arc = t * (3.27 + self.rng.uniform(-0.09, 0.17)) + 0.13
            r = (37 + 2.4 * np.sin(5 * az)) * np.sin(arc)
            h = -32 * np.cos(arc) - 17 * smooth(0.86, 1, t)
            p = np.column_stack((r * np.cos(theta), r * np.sin(theta), h))
            p = np.column_stack((p[:, 0], p[:, 1] * 0.83 + p[:, 2] * 0.55, p[:, 1] * 0.55 - p[:, 2] * 0.83))
            center = np.array([0, 180, -100])
            p += center
            self.add(
                "knot",
                p,
                self.rng.uniform(20, 25),
                4,
                2 if i % 5 == 0 else 1,
                i % 2,
                bank=0.05,
                frame_origin=center * 0.001,
            )

    def ringlets(self):
        """Oblique coils around tangents to the head, staggered down to the nape."""
        # A lower layer of broad scalloped locks closes the gaps beneath
        # the independent corkscrews. Every one grows from the crown.
        for i, a in enumerate(np.linspace(-73, 73, 17)):
            t = np.linspace(0, 1, 21)
            phase = self.rng.uniform(0, 2 * np.pi)
            pitch = 84 - (64 + 4 * np.cos(phase)) * t + 4.7 * np.sin(7 * t + phase)
            yaw = a + 7.8 * np.sin(9 * t + phase)
            lift = (30 + 3.4 * np.cos(11 * t + phase)) * np.sin(t * 2.48)
            path = self.trace(yaw, pitch, lift)
            self.add("under", path, self.rng.uniform(25, 32), int(a > 0), 1, i % 2)
        for row, (e, count) in enumerate(((11, 17), (27, 22), (45, 19), (63, 15), (81, 8))):
            for i in range(count):
                a = ((i + 0.43 * row) * 360 / count + self.rng.uniform(-3, 3)) % 360
                phi = min(a, 360 - a)
                front = smooth(78, 36, phi)
                back = smooth(103, 144, phi)
                incline = (16 * front - 13 * back) * smooth(63, 11, e)
                elevation = e + incline + self.rng.uniform(-3, 4)
                origin = self.trace(a, elevation)
                axis = unit(origin - self.scalp.center * 1000)
                side = unit(np.cross([0, 1, 0], axis))
                down = np.cross(side, axis)
                handed = self.rng.choice((-1, 1))
                flow = unit(down + side * self.rng.uniform(-0.84, 0.83))
                across = np.cross(axis, flow)
                t = np.linspace(0, 1, 27)
                # The axis follows the cranium, pitching forwards at the
                # fringe. The oval section changes with each ringlet.
                length = self.rng.uniform(0.43, 0.63) - front * (0.15 if row == 0 else 0.03)
                radial = unit(axis + flow * (length * t[:, None]))
                turn = self.rng.uniform(-np.pi, np.pi) + handed * self.rng.uniform(5.7, 8.8) * t
                scale = self.rng.uniform(8, 11.5) * smooth(0, 0.31, t)
                curl = np.cos(turn)[:, None] * across + (0.69 * np.sin(turn))[:, None] * radial
                height = self.rng.uniform(23.5, 30) + smooth(11, 54, e) * 9
                lift = height * np.sin(self.rng.uniform(1.91, 2.38) * t)
                radius = np.linalg.norm(origin - self.scalp.center * 1000)
                path = self.scalp.center * 1000 + radial * (radius + lift)[:, None] + curl * scale[:, None]
                path[:, 1] -= self.rng.uniform(1, 6) * t**3
                chain = int(a < 180) + (0 if front > 0.5 else 2 if row < 2 else 4)
                tube = (i + row) % 2 == 0
                self.add(
                    "curl",
                    path,
                    self.rng.uniform(17, 22) if tube else self.rng.uniform(21, 27),
                    chain,
                    2 if i % 4 == 1 else 1,
                    (i + 2 * row) % 3,
                    bank=0.25 * handed,
                    profile="tube" if tube else "v",
                )
                if (i + 3 * row) % 5 == 2:
                    path += radial * (6.4 * smooth(0, 0.5, t))[:, None]
                    self.add("curl", path, 12, chain, 1, 3, bank=-0.35 * handed)

    def breakup(self):
        for side in (-1, 1):
            for i in range(12):
                a = self.rng.uniform(55, 166)
                e = self.rng.uniform(26, 72)
                volume = (21, 16, 17, 13, 39, 22)[self.cut]
                t = np.linspace(0, 1, 9)
                p = self.trace(
                    side * (a + 19 * t), e - self.rng.uniform(19, 47) * t, (volume + 6.5) * np.sin(t * 2.1)
                )
                if self.cut == 3:
                    p = self.trace(side * (a + 35 * t), e + 18 * t, 19 * np.sin(t * 2.1))
                self.add("fly", p, self.rng.uniform(7.1, 12.4), 2 + int(side > 0), 1, 4 + i % 2)
            for j in range(3):
                a = side * (62 + 3.3 * j)
                p = self.trace(a, [18, 5, -6, -22], [0, 11, 10, 7.5])
                p[-1] += [side * 3, -14 * j, -2 + 4 * j]
                self.add("temple", p, 8.4, int(side > 0), 1, 4 + j % 2)


def guide_locks(scalp, style, *, seed=31603):
    if style not in STYLES:
        raise ValueError(f"Unknown hairstyle {style!r}")
    comb = _Comb(scalp, style, seed)
    comb.lower()
    comb.hairline()
    if comb.cut != 3:
        comb.crown()
    if comb.cut in (0, 2, 5):
        comb.parting()
    if comb.cut == 1:
        comb.crop()
    if comb.cut == 3:
        comb.tied()
    if comb.cut == 4:
        comb.ringlets()
    comb.breakup()
    return comb.locks
