"""Fit and construct the removable belt, instrument carrier and sample satchel."""

from __future__ import annotations

import numpy as np
from avatar_rig_kit._tooling import read_glb, read_primitive, unit
from belt_geometry import Frame, Part, Rail, X, Y, Z, plane, rectangle_loop, rounded, spline, strap
from mathutils import Vector
from patterns import GARMENTS, LIB, stem
from sweep import topology, tree, trousers

MAIN = "01 Waist"
CLASP = "02 Compass buckle"
SLING = "03 Cross-hip strap"
SAMPLES = "04 Left sample carrier"
POUCH = "05 Right satchel"


def silhouette(b):
    """Use the current garment only as a fit gauge. Exclude all its hardware."""
    directory = LIB / "wearables/explorer-field-pants"
    doc = read_glb(directory / (stem("field-pants", b.base, b.tier) + ".glb"))
    a, f, _ = read_primitive(doc, GARMENTS["field-pants"][1])
    v = a["POSITION"].astype(float)
    first, group, _ = topology(v, f)
    (_, faces), _ = trousers(first, group, v)
    return 1000 * v[first], faces


def waist_rail(b):
    """Sample the actual top and bottom of the belt line. The slight
    taper follows each waist and avoids a cylindrical air gap at the seat.
    """
    support = tree(*silhouette(b))
    body = tree(b.v * 1000.0, b.f)
    angle = np.linspace(-np.pi, np.pi, 184, endpoint=False)
    radial = unit(np.c_[183 * np.sin(angle), np.zeros_like(angle), 126 * np.cos(angle)])
    line = b.hip - 2 + 5 * np.cos(angle) - 8.2 * np.sin(angle)

    def sample(dy):
        result = []
        for d, h in zip(radial, line + dy, strict=True):
            hit, _, _, dist = support.ray_cast(Vector(d * 350 + Y * h), Vector(-d), 350)
            if hit is None:
                raise ValueError("Open waist on the reference trousers")
            body_hit, _, _, bd = body.ray_cast(Vector(d * 350 + Y * h), Vector(-d), 350)
            result.append(max(350 - dist, 350 - bd if body_hit is not None else 0.0))
        r = np.asarray(result)
        for _ in range(5):
            r = (np.roll(r, 1) + np.roll(r, -1) + 2 * r) / 4
        return r

    low, mid, high = (sample(y) for y in (-27, 0, 27))
    taper = (high - low) / 54
    radius = np.maximum((low + high) * 0.5, mid) + 4.7
    center = radial * radius[:, None] + line[:, None] * Y
    tangent = unit(np.roll(center, -1, axis=0) - np.roll(center, 1, axis=0))
    n = unit(np.cross(tangent, Y + radial * taper[:, None]))
    path = Rail(center, n, closed=True)
    path.zero = path.s[len(angle) // 2]
    return path


def loop(part, frame, width, height, span, depth, finish, radius):
    """Leather keeper bent around a rounded rectangular mandrel in YZ."""
    yz = rounded(height, span, radius, 10)
    surface = unit(np.roll(yz, -1, axis=0) - np.roll(yz, 1, axis=0))
    n = np.c_[surface[:, 1], -surface[:, 0]]
    section = rounded(width, depth, 0.32 * depth, 4)
    p = (
        section[None, :, 0, None] * X
        + yz[:, None, 0, None] * Y
        + yz[:, None, 1, None] * Z
        + (n[:, None, 0, None] * Y + n[:, None, 1, None] * Z) * section[None, :, 1, None]
    )
    part.wrap(frame(p), finish, closed=True)


def rivet(part, frame, radius=3, *, finish="Brass", socket="Blackened"):
    part.stud(frame, radius, 1.02, socket)
    part.stud(frame.shift(z=0.83), radius * 0.742, 1.5, finish)


def edge_track(
    part, frame, width, height, corner, groove, finish, *, inset=3.6, at=0.1, curve=None, stitches=True
):
    """A turned, topstitched perimeter, optionally warped onto a flap."""
    lines = (1.9, inset + 1.42)
    for offset, r, color in zip(lines, (1.14, 0.76), (groove, finish), strict=True):
        if not stitches and offset == lines[-1]:
            break
        p = rounded(width - 2 * offset, height - 2 * offset, corner - offset, 10)
        local = np.c_[p, np.full(len(p), at)]
        if curve:
            local = curve(local)
        rail = Rail(frame(local), frame.axes[2], closed=True)
        part.pipe(rail, rail.s[:-1], r, color, closed=True)
        if offset == lines[-1]:
            part.stitch(rail, 2.3, rail.length - 2.3, 0, 0.68, pitch=5.8, r=0.43)


def compass_pointer(part, frame, length, width, finish, profile):
    """Loft the milled compass hands. The ends taper independently."""
    rows = []
    for t, w, z in profile:
        section = rounded(width * w, 2.8, 0.48, 4)
        rows.append(frame(np.c_[section[:, 0], np.full(len(section), length * t), section[:, 1] + z]))
    part.wrap(rows, finish)


class Harness:
    def __init__(self, b):
        self.form = b
        self.waist = waist_rail(b)
        self.mirror_scale = b.pick(1.0, 0.932)
        self.height = b.pick(1.0, 0.962)
        self.parts = []
        self.center = self.waist.zero - b.pick(26, 23)
        self.belt()
        self.medallion()
        self.sling()
        self.vials()
        self.satchel()

    def part(self, group, name):
        part = Part(group, name)
        self.parts.append(part)
        return part

    def station(self, s):
        return self.waist.frame(self.waist.zero + s * self.mirror_scale)

    def belt(self):
        a = self.waist
        main = self.part(MAIN, "Saddle | turned edge and stitch channels")
        # Height across the leather, depth from its flesh side.
        half = np.array(
            [
                (-21.0, 0),
                (-22.8, 0.37),
                (-23.92, 1.54),
                (-24.2, 3.65),
                (-23.94, 5.9),
                (-23.28, 7),
                (-22.16, 7.87),
                (-21.05, 8.13),
                (-20.3, 7.51),
                (-19.94, 7.04),
                (-19.51, 7.59),
                (-18.9, 7.93),
                (-18.18, 7.72),
                (-17.67, 7.05),
                (-16.42, 7.04),
                (-15.74, 7.72),
                (-14.24, 8.03),
                (-8.2, 8.22),
            ]
        )
        yz = np.vstack([half, [0.0, 8.34], half[::-1] * [-1.0, 1.0]])
        rows = a(a.s[:-1, None], yz[:, 0], yz[:, 1])
        finishes = np.repeat("Saddle", len(yz)).astype("<U12")
        for j in range(len(yz) - 1):
            k = min(j, len(yz) - 2 - j)
            if k < 5 or k in (8, 9, 12, 13, 14):
                finishes[j] = "Burnish"
            elif k in (5, 6, 10, 11):
                finishes[j] = "Russet"
        finishes[-1] = "Lining"
        main.wrap(rows, finishes, closed=True)
        stitching = self.part(MAIN, "Recessed double saddle stitch")
        for y in (-17.04, 17.04):
            stitching.stitch(a, 2.8, a.length - 2.8, y, 7.53, pitch=5.42, r=0.52)
        for i, s in enumerate((-387, -201, -114, 62, 196, 302, 436)):
            keeper = self.part(MAIN, f"Turned keeper {i + 1:02}")
            frame = self.station(s)
            loop(keeper, frame.shift(z=5.84), 15.2, 53, 12.6, 3.72, "Oiled", 4.8)
            for x in (-5.6, 5.6):
                keeper.box(frame.shift(x, 0, 14.0), (1.3, 45, 0.8), 0.56, 0.28, "Burnish")
            if i in (1, 2, 3, 4, 5):
                rivet(keeper, frame.shift(y=-13, z=13.88), 2.32, finish="Alloy")
        # Rear closure tab, including the brass snap.
        s = self.waist.zero + self.waist.length * 0.5
        path = Rail(
            self.waist(s + np.linspace(-38, 38, 17), 0, 10.05),
            self.waist.axes(s + np.linspace(-38, 38, 17))[1][:, 2],
        )
        tab = self.part(MAIN, "Rear join and backstay")
        strap(tab, path, np.linspace(0, path.length, 18), 36, 4.9, "Oiled")
        for x in (8, path.length - 8):
            for y in (-9, 9):
                rivet(tab, path.frame(x, y, 2.24), 2.2, finish="Brass")
        frame = path.frame(path.length / 2, z=3.0)
        tab.box(frame, (25, 18, 2.9), 3, 0.58, "Iron")
        for x in (-6, 0, 6):
            tab.box(frame.shift(x, 0, 1.46, -0.34), (2.7, 9, 0.82), 1.0, 0.29, "Brass")

    def medallion(self):
        base = self.part(CLASP, "Cut leather shield and four rivets")
        a = self.waist
        s = self.center + np.linspace(-60, 60, 31)
        tab = Rail(a(s, 0, 10.5), a.axes(s)[1][:, 2])
        strap(base, tab, np.linspace(0, tab.length, 29), 42, 5.5, "Russet", thread=False)
        for sign in [-1, 1]:
            x = tab.length * 0.5 + sign * 49
            for y in (-12.0, 12.0):
                rivet(base, tab.frame(x, y, 2.45), 3.68)
        f = a.frame(self.center)
        body = self.part(CLASP, "Circular lock | bezel and deep well")
        body.lathe(
            f,
            [(35.0, 8.0), (39.8, 11.0), (42.0, 15.0), (42.5, 19.0), (42.5, 21.5), (41.8, 23.0), (40.6, 24.0)],
            "Blackened",
            48,
        )
        body.lathe(
            f,
            [
                (40.8, 20.2),
                (41.4, 22.8),
                (40.6, 25.0),
                (38.8, 26.7),
                (37.65, 27.3),
                (30.2, 27.3),
                (28.25, 25.6),
                (27.8, 23.0),
                (28.4, 20.2),
            ],
            "Silver",
            64,
            ring=True,
        )
        body.lathe(
            f,
            [(39.3, 26.0), (39.0, 26.95), (38.6, 27.24), (38.2, 26.91), (38.4, 26.0)],
            "Alloy",
            64,
            ring=True,
        )
        body.lathe(
            f,
            [(29.1, 22.0), (29.45, 24.0), (28.35, 25.65), (27.15, 25.7), (26.85, 24.88), (26.85, 22.0)],
            "Rim",
            56,
            ring=True,
        )
        body.lathe(f, [(26.5, 23.35), (26.7, 24.05), (26.48, 24.58), (25.95, 24.8)], "Enamel", 48)
        # Scale marks stop at the asymmetric split in the explorer emblem.
        dial = self.part(CLASP, "Index marks and brass compass needle")
        for i in range(24):
            if i in (1, 2, 10, 11, 13, 14, 21, 22):
                continue
            t = i * np.pi / 12
            mark = f.shift(angle=t).shift(y=23.04, z=24.99)
            dial.box(
                mark,
                (1.78 if i % 6 == 0 else 0.93, 4.28 if i % 6 == 0 else 2.32, 0.64),
                0.4,
                0.15,
                "Gilt" if i % 6 == 0 else "Alloy",
                n=2,
            )
        compass_pointer(
            dial,
            f.shift(z=26.16, angle=-0.282),
            46,
            6.55,
            "Gilt",
            [(-0.50, 0.13, 0), (-0.35, 0.67, 0.07), (-0.09, 1.02, 0.41), (0.14, 0.72, 0.2), (0.5, 0.16, 0)],
        )
        cross = self.part(CLASP, "Diagonal slash and recessed hub")
        compass_pointer(
            cross,
            f.shift(z=29.05, angle=0.518),
            84,
            6.8,
            "Brass",
            [
                (-0.5, 0.13, 0),
                (-0.37, 0.78, 0.2),
                (-0.068, 1.0, 0.42),
                (0.245, 0.85, 0.32),
                (0.35, 1.4, 0.21),
                (0.50, 0.1, 0),
            ],
        )
        compass_pointer(
            cross,
            f.shift(-4, -3, 30.0, angle=1.74),
            31,
            4.8,
            "Gilt",
            [(-0.39, 0.20, 0), (-0.18, 0.93, 0.18), (0.29, 0.93, 0.21), (0.56, 0.18, 0)],
        )
        rivet(cross, f.shift(-1, -1.8, 31.48), 4.28, finish="Silver")

    def sling(self):
        """An open, reinforced diagonal with two anchors on the right belt."""
        b = self.form
        wf = self.mirror_scale
        anchor = self.station(-165)
        rear = self.station(-334)
        # There is no seam through the crotch. The diagonal leaves the
        # right hip, follows the left thigh, and rises again on the back.
        pts = np.array(
            [
                [-112, -54, 126],
                [-55, -80, 139],
                [23, -116, 137],
                [91, -148, 135],
                [152, -174, 121],
                [199, -194, 87],
                [222, -202, 36],
                [228, -202, -18],
                [214, -190, -71],
                [178, -168, -116],
                [116, -143, -145],
                [34, -108, -165],
                [-53, -75, -165],
                [-110, -53, -150],
            ],
            float,
        )
        pts[:, 0] *= wf
        pts[:, 1] = pts[:, 1] * self.height + b.hip
        if b.fem:
            pts[:, 2] += np.array([-6, -7, -3, -1, 0, 0, 0, -1, -1, -3, -5, -6, -7, -9])
        pts = np.vstack([anchor((2, -19, 17.5)), pts, rear((-1, -19, 17.5))])
        controls = np.array(
            [
                -0.99,
                -0.55,
                -0.2,
                -0.025,
                0.04,
                0.46,
                0.97,
                1.29,
                1.67,
                2.10,
                2.53,
                2.89,
                3.10,
                3.28,
                3.62,
                4.18,
            ]
        )
        p = spline(pts, 10)
        t = spline(controls[:, None], 10).ravel()
        outward = np.c_[np.sin(t), np.zeros(len(t)), np.cos(t)]
        rail = Rail(p, outward)
        # Follow the convex envelope of the seat and thigh. Seat the
        # strap on the full width of both the trousers and the body.
        # Leave ease for the rivets, adjuster and hanger at each end.
        refs = tree(*silhouette(b)), tree(b.v * 1000.0, b.f)

        def pull_in(s, depth):
            samples = rail(s, np.array([-15.0, 0.0, 15.0]), -3.2)
            return min(ref.find_nearest(Vector(q))[3] for ref in refs for q in samples) - depth

        stations = np.arange(len(p))
        ease = np.interp(
            stations,
            [0, 9, 14, 21, 26, 38, 45, 51, 62, 76, 94, 119, 132, 146, 150],
            [18, 8, 6, 10, 9, 6, 4.7, 6.5, 4.5, 3.95, 4.4, 5.8, 6.2, 14, 18],
        )
        offsets = np.array([pull_in(s, d) for s, d in zip(rail.s, ease, strict=True)])
        offsets[0] = offsets[-1] = 0.0
        offsets = np.maximum(offsets, 0.0)
        limits = offsets + 1.25
        for _ in range(38):
            offsets[1:-1] = (offsets[2:] + 2 * offsets[1:-1] + offsets[:-2]) * 0.25
            offsets = np.minimum(offsets, limits)
        p -= rail.samples[:, 3] * offsets[:, None]
        rail = Rail(p, outward)
        self.diagonal = rail
        a = rail.s[20] + 18.0
        # Six holes including the engaged one and five adjustments.
        holes = (a + 17.4, *np.arange(a + 46, a + 171, 26.6))
        part = self.part(SLING, "Cross strap | six rolled through-eyelets")
        strap(
            part,
            rail,
            np.linspace(0.5, rail.length - 0.5, 149),
            31.2,
            6.4,
            "Harness",
            holes=holes,
            accent="Rim",
        )
        # Stitched leather tabs fold back through the hangers.
        for k, side in enumerate((anchor, rear)):
            part = self.part(SLING, "Front hanger" if not k else "Rear hanger")
            d = 1 if not k else -1
            clip = side.shift(0, -6, 12.17, d * 0.114)
            part.box(clip, (24, 52, 6.2), 5.2, 1.6, "Oiled")
            rivet(part, clip.shift(y=11, z=3), 3.66)
            clip = rail.frame(26 if not k else rail.length - 26, z=4.25, angle=0.04 * d)
            rectangle_loop(part, clip, 23.8, 37.2, 4.55, 4.5, 4.9, "Iron")
            tab = rail.frame(13 if not k else rail.length - 13, z=6.35)
            part.box(tab, (36, 22.8, 4.8), 6, 1.24, "Oiled")
            rivet(part, tab.shift(z=2.1), 3.85, finish="Alloy")
        part = self.part(SLING, "Three-bar buckle | steel frame")
        middle = rail.frame(a, z=4.25)
        rectangle_loop(part, middle, 51, 38.8, 4.9, 5.4, 5.25, "Alloy", bevel=1.35)
        part.box(middle.shift(-18.4, 0, -0.24), (4.6, 36, 4.84), 2.1, 1.35, "Iron")
        for y in (-18.9, 18.9):
            part.box(middle.shift(0, y, 2.68), (31.4, 1.15, 0.92), 0.52, 0.24, "Silver", n=2)
        tongue = self.part(SLING, "Latch | joint, prong and captive leather tail")
        hinge = middle.shift(-17.5, 0, 3.4)
        tongue.lathe(
            hinge.turn(plane(X, -Z, Y)), [(2.8, -6.8), (3.88, -5.6), (3.88, 5.6), (2.8, 6.8)], "Rim", 16
        )
        tip = rail(holes[0], 0, -1.05)
        hinge_tip = hinge([0, 0, 0.64])
        normal = rail.frame(holes[0]).axes[2]
        # Keep the elbow radius above the wire radius, then enter the
        # centre of the punched hole along the strap normal.
        end = tip + 4.8 * normal
        t = np.linspace(0, 1, 18)[:, None]
        c1 = hinge_tip + middle.axes[0] * 17.8 + middle.axes[2] * 1.75
        c2 = end + normal * 5.25
        points = np.vstack(
            ((1 - t) ** 3 * hinge_tip + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t**2 * c2 + t**3 * end, tip)
        )
        tongue.wire(points, 1.97, "Silver", front=middle.axes[1], n=12)
        hold = self.part(SLING, "Buckled keeper and wear strip")
        f = rail.frame(a - 41)
        loop(hold, f, 12.9, 35.2, 10.8, 3.2, "Oiled", 4.15)
        for x in (-4.35, 4.35):
            hold.box(f.shift(x, 0, 7.0), (1.1, 28, 0.88), 0.51, 0.29, "Russet", n=2)
        rivet(hold, f.shift(z=6.8), 2.6)
        # A secondary stay connects the sample carrier to the lower sling.
        anchor = self.station(171)
        attach = rail.frame(rail.s[50] - 3.7)
        a0 = anchor((0, -18, 11.5))
        a1 = attach((0, 4, -4.2))
        carrier = spline([a0, anchor((12, -51, 18)), a1 + np.array([14, 43, -5]), a1], 9)
        support = Rail(carrier, unit(np.linspace(anchor.axes[2], attach.axes[2], len(carrier))))
        keeper = self.part(SLING, "Left stabilizer strap")
        strap(keeper, support, support.s, 18, 4.68, "Oiled")
        f = support.frame(support.length * 0.31, z=2.43)
        rectangle_loop(keeper, f, 20, 21, 3.3, 3.65, 3.86, "Iron")
        keeper.box(f, (4.2, 20.5, 3.8), 1.7, 0.91, "Alloy")
        rivet(keeper, attach.shift(z=2.96), 3.83)
        rivet(keeper, support.frame(6.0, z=2.27), 3.4)

    def vials(self):
        carrier = self.part(SAMPLES, "Two-place sample rack")
        f = self.station(117)
        panel = f.shift(y=-6, z=11.66)
        carrier.box(panel, (90, 67, 9.4), 9, 2.15, "Burnish")
        carrier.box(panel.shift(z=4.45), (87, 60, 5.1), 7, 1.95, "Iron")
        for x in (-38, 38):
            for y in (-24, 24):
                rivet(carrier, panel.shift(x, y, 7), 2.45, finish="Silver")
        # Vaulted cylinders, machined caps, a gasket and two luminous
        # sample windows. Axes are vertical along the local belt plane.
        for k, side in enumerate((-1, 1)):
            offset = side * 18.94
            base = panel.shift(offset, 0, 26.68)
            frame = base.turn(plane(X, -Z, Y))
            name = f"Vial {k + 1:02} | "
            flask = self.part(SAMPLES, name + "anodized shell")
            flask.lathe(frame, [(14.6, -39), (16.2, -37.7), (16.27, 37.7), (14.6, 39)], "Blackened", 32)
            flask.lathe(
                frame,
                [(16.05, -14.8), (16.75, -14.2), (16.9, -12.8), (16.9, 12.8), (16.75, 14.2), (16.05, 14.8)],
                "Glass",
                32,
            )
            cap = self.part(SAMPLES, name + "knurled alloy caps")
            window = self.part(SAMPLES, name + "cyan glass and gold bezels")
            for direction in (-1, 1):
                end = frame if direction > 0 else frame.turn(plane(-X, Y, -Z))
                cap.lathe(
                    end,
                    [
                        (16.08, 22.78),
                        (17.4, 23.4),
                        (17.83, 24.28),
                        (17.83, 38.2),
                        (17.65, 40.1),
                        (16.22, 42.6),
                        (14.65, 43.51),
                    ],
                    "Alloy",
                    36,
                )
                cap.lathe(
                    end,
                    [(14.2, 43.3), (13.9, 44.08), (11.83, 44.26), (11.68, 43.81), (11.7, 43.3)],
                    "Silver",
                    32,
                    ring=True,
                )
                cap.lathe(end, [(11.28, 43.4), (10.0, 43.94)], "Iron", 20)
                cap.lathe(end, [(17.6, 26.51), (18.23, 27.12), (18.23, 28.81), (17.5, 29.27)], "Iron", 32)
                for j in range(20):
                    place = end.shift(angle=2 * np.pi * j / 20).shift(y=17.78, z=34.55)
                    cap.box(place, (1.4, 0.57, 6.5), 0.25, 0.21, "Silver", n=2)
                window.lathe(
                    end,
                    [
                        (16.0, 15.87),
                        (16.64, 16.38),
                        (16.86, 17.06),
                        (16.86, 20.18),
                        (16.7, 20.71),
                        (16.0, 21.05),
                    ],
                    "Window",
                    40,
                )
                for h in (14.36, 21.52):
                    window.lathe(
                        end,
                        [
                            (15.5, h - 0.72),
                            (17.05, h - 0.58),
                            (17.78, h - 0.21),
                            (17.78, h + 0.85),
                            (17.16, h + 1.33),
                            (15.5, h + 1.33),
                        ],
                        "Gilt",
                        32,
                    )
            band = self.part(SAMPLES, name + "longitudinal retention strap")
            loop(band, base.shift(side * 7.27, 0, 0.46), 7.92, 93.0, 34.3, 2.48, "Oiled", 6.04)
            baseplate = base.shift(side * 6.83, 0, 18.16)
            band.box(baseplate, (10.0, 15.0, 2.62), 2.5, 0.76, "Oiled")
            rivet(band, baseplate.shift(z=1.13), 2.86, finish="Brass")
            for j in range(4):
                mark = base.shift(-side * 5.2, j * 4.2 - 6.4, 16.21)
                band.box(mark, (3.6 if j % 2 else 5.94, 0.67, 0.59), 0.3, 0.12, "Alloy", n=2)
        latch = self.part(SAMPLES, "Central rack latch")
        latch.box(panel.shift(z=36.0), (6.28, 40, 7.5), 2.42, 1.59, "Iron")
        latch.box(panel.shift(z=39.43), (10.2, 14.43, 4.8), 2.4, 1.41, "Blackened")
        rivet(latch, panel.shift(z=41.47), 3.31, finish="Gilt")

    def satchel(self):
        # The back of this case curves in plan, with a separate saddle
        # fixing. Its front is domed over an inset accordion gusset.
        mount = self.station(-248)
        b = self.form
        f = Frame(
            np.array([-b.pick(209.0, 189.0), b.hip - 90.0, 13.0]),
            plane([0.16, 0, 0.987117], [0, 1, 0], [-0.987117, 0, 0.16]),
        )
        straps = self.part(POUCH, "Pair of rear suspension tabs")
        for sign in (-1, 1):
            a = mount((sign * 31, 14, 14.5))
            d = f([sign * 32, 21, 1])
            c = f([sign * 32, 51, -3])
            path = spline([a, a - Y * 18, c, d], 8)
            track = Rail(path, f.axes[2])
            strap(straps, track, track.s, 18, 5.8, "Oiled")
            rivet(straps, track.frame(9, z=2.8), 3.47)
        width = 109
        height = 130
        case = self.part(POUCH, "Moulded satchel and gusset folds")

        def form(points):
            v = np.array(points, copy=True)
            v[..., 2] -= 0.0028 * v[..., 0] ** 2
            v[..., 2] += 0.0012 * v[..., 1] ** 2
            return v

        def wrap(part, course, finish):
            rows = []
            for z, shrink, raise_y in course:
                edge = rounded(width - 2 * shrink, height - 2 * shrink, 17.5 - shrink, 10)
                edge[:, 1] += raise_y
                rows.append(f(form(np.c_[edge, np.full(len(edge), z)])))
            part.wrap(rows, finish)

        wrap(
            case,
            [
                (0, 9, 0),
                (1, 4, 0),
                (3, 1, 0),
                (6, 0, 0),
                (9, 1, 0),
                (12, 4, 0),
                (15, 5, 0),
                (18, 2, 0),
                (21, 1, 0),
                (26, 2, 0),
                (30, 6, 0),
                (34, 2, 1),
                (37, 0, 1),
                (42, 0.5, 1),
                (46, 3, 1),
                (50, 8, 1),
            ],
            "Oiled",
        )
        wrap(case, [(6.0, 1, 0), (7.3, -0.5, 0), (8.0, -0.74, 0), (9.5, -0.5, 0), (10.34, 1.0, 0)], "Burnish")
        wrap(case, [(35.0, 1, 1), (36.0, -0.7, 1), (37.0, -1, 1), (38.0, -0.7, 1), (39.5, 1.0, 1)], "Burnish")
        wrap(
            case,
            [
                (43.0, 3.7, 1),
                (46.0, 1.27, 1),
                (49.0, 1.75, 1),
                (52.0, 3.2, 1),
                (54.0, 6.0, 1),
                (55.0, 12.0, 1),
            ],
            "Saddle",
        )
        seam = self.part(POUCH, "Box stitch and perimeter welt")
        edge_track(seam, f, width - 9, height - 9, 14.62, "Burnish", "Oiled", at=54.0, curve=form)
        flap = self.part(POUCH, "Rolled lid and shaped flap")

        def flap_form(points):
            v = form(points)
            x = v[..., 0]
            y = v[..., 1]
            v[..., 0] *= 1.0 + 0.00092 * y
            v[..., 1] += 3.4 * (x / 52) ** 2 - 11.26 * (1 - (x / 59) ** 2) ** 2 * np.clip((18 - y) / 43, 0, 1)
            return v

        # The short curved bridge rolls over the top before the flap
        # tapers to the central brass snap.
        lid = f.shift(y=63, z=27.0)
        flap.box(lid, (104, 13.0, 61.0), 6.4, 4.68, "Saddle", n=8)
        top = f.shift(y=33.45, z=59.44)
        rows = []
        for z, a in ((-5.9, 4.0), (-5.0, 0.92), (-3.6, 0), (2.6, 0), (4.0, 1.25), (4.52, 2.98)):
            rect = rounded(112 - 2 * a, 62 - 2 * a, 10.4 - a, 10)
            rows.append(top(flap_form(np.c_[rect, np.full(len(rect), z)])))
        flap.wrap(rows, "Russet")
        edge_track(seam, top, 110.0, 60.0, 10.25, "Burnish", "Oiled", at=4.51, curve=flap_form)
        buckle = self.part(POUCH, "Tongue | clasp and hardware")
        latch = f.shift(0, -6.0, 65.12)
        buckle.box(latch, (24.0, 62.0, 5.65), 8.0, 1.8, "Oiled", n=6)
        buckle.box(latch.shift(y=-4, z=3), (19.0, 31.0, 1.27), 5.12, 0.54, "Burnish")
        rectangle_loop(buckle, latch.shift(y=-5, z=5.2), 19.2, 28.74, 5.67, 3.62, 3.86, "Brass")
        rivet(buckle, latch.shift(y=-5, z=3.4), 6.38, finish="Silver")
        rivet(buckle, latch.shift(y=18, z=2.51), 3.32, finish="Gilt")
        rivet(buckle, latch.shift(y=-23, z=2.59), 2.81, finish="Alloy")
