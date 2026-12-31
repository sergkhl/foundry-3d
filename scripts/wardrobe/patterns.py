"""Sewing patterns in millimetres, Y up and +Z forward.

Keep positions welded through darts, UV splits and material changes. Split
only the runtime attributes, after the Blender transfer and seam adjustments.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from avatar_rig_kit._tooling import read_glb, read_primitive, unit
from avatar_rig_kit.pis_weights import Skeleton, unpack_weights

ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / "assets-library"
SOURCE = ROOT / "assets-sources/wearables"
BASES = ("masculine", "feminine", "human")
TIERS = ("desktop", "mobile")
GARMENTS = {
    "tshirt": ("tops", "Explorer_Tshirt"),
    "field-pants": ("bottoms", "Explorer_Field_Pants"),
    "boots": ("boots", "Explorer_Boots"),
    "tech-jacket": ("outerwear", "Explorer_Tech_Jacket"),
    "ceramic-suit": ("suit", "Explorer_Ceramic_Suit"),
    "survey-cloak": ("backAccessory", "Cloak_Yoke"),
}
CHANNELS = dict(zip("RGBA", ("suitPrimaryHex", "suitSecondaryHex", "suitAccentHex", "metalTrimHex")))
PALETTE = ("24313f", "f5f4f0", "e5c37a", "6c7176")

# UV rectangles, 1024px design units. Each tile is surrounded by its own gutter.
# The cloth tile uses the full height to expose the physical UV pin convention.
TILES = {
    "body": (0, 0, 608, 512),
    "sleeve": (608, 0, 1024, 512),
    "leg": (0, 512, 336, 1024),
    "welt": (336, 512, 672, 624),
    "band": (336, 624, 672, 720),
    "edge": (336, 720, 672, 800),
    "cuff": (336, 800, 672, 912),
    "sole": (336, 912, 672, 1024),
    "metal": (672, 512, 816, 640),
    "gold": (672, 640, 816, 768),
    "plate": (672, 768, 816, 1024),
    "clasp": (816, 512, 1024, 640),
    "badge": (816, 640, 1024, 848),
    "pouch": (816, 848, 1024, 1024),
}
JACKET_TILES = {("zip" if k == "leg" else k): v for k, v in TILES.items()}
ARMOUR_TILES = {
    "body": (0, 0, 536, 384),
    "sleeve": (536, 0, 800, 384),
    "greave": (800, 0, 1024, 384),
    "leg": (0, 384, 304, 712),
    "boot": (304, 384, 552, 712),
    "welt": (552, 384, 832, 624),
    "shield": (832, 384, 1024, 624),
    "cuff": (552, 624, 832, 792),
    "thigh": (832, 624, 1024, 792),
    "seat": (0, 712, 304, 888),
    "throat": (304, 712, 552, 888),
    "pelvis": (0, 888, 252, 1024),
    "claw": (252, 888, 466, 1024),
    "gold": (466, 888, 552, 1024),
    "gorget": (552, 792, 810, 922),
    "truss": (810, 792, 1024, 922),
    "sole": (552, 922, 610, 1024),
    "band": (610, 922, 668, 1024),
    "edge": (668, 922, 725, 1024),
    "plate": (725, 922, 779, 1024),
    "metal": (779, 922, 833, 1024),
    "spine": (833, 922, 1024, 1024),
}
CLOAK_TILES = {
    "cloth": (0, 0, 496, 1024),
    "mantle": (496, 0, 752, 368),
    "badge": (752, 0, 1024, 272),
    "metal": (752, 272, 838, 368),
    "clasp": (838, 272, 934, 368),
    "lining": (934, 272, 1024, 368),
    "hood": (496, 368, 1024, 624),
    "shoulder": (752, 624, 1024, 896),
    "lapel": (496, 624, 752, 752),
    "gusset": (496, 752, 752, 896),
    "facing": (496, 896, 1024, 1024),
}
GUTTER = 9


def stem(item, base, tier):
    variant = "" if base == "human" else "_" + base
    return "explorer_" + item.replace("-", "_") + variant + "_" + tier


def base_dir(base):
    return LIB / "bases" / ("protagonist-" + base)


def base_path(base, tier, *, traits=False):
    prefix = "protagonist_" + ("hero" if base == "human" else base)
    if traits:
        prefix = "protagonist" if base == "human" else prefix
        return base_dir(base) / f"{prefix}_traits_{tier}.bin"
    return base_dir(base) / f"{prefix}_{tier}.glb"


class Form:
    def __init__(self, base, tier):
        self.base, self.tier = base, tier
        self.fem = base == "feminine"
        self.mobile = tier == "mobile"
        self.asset = "protagonist-" + base
        self.doc = read_glb(base_path(base, tier))
        self.sk = Skeleton.from_gltf(self.doc)
        self.j = {n: i for i, n in enumerate(self.sk.names)}
        self.pivots = self.sk.rest[:, :3, 3]
        self.joint = dict(zip(self.sk.names, self.pivots * 1000, strict=True))
        self.sh, self.ay, self.az = self.joint["leftUpperArm"]
        self.elbow = self.joint["leftLowerArm"][0]
        self.wrist = self.joint["leftHand"][0]
        self.hip = self.joint["hips"][1]
        self.top = self.joint["head"][1]
        self.knee = self.joint["leftLowerLeg"][1]
        self.s = self.sh / 207
        self.h = self.ay / 1390
        attr, self.f, _ = read_primitive(self.doc, "Body")
        self.f = self.f.astype(np.int32)
        self.v = attr["POSITION"].astype(float)
        self.n = attr["NORMAL"].astype(float)
        self.r = attr["_REGION_ID"].reshape(-1).astype(int)
        self.w = unpack_weights(attr["JOINTS_0"], attr["WEIGHTS_0"], 64)
        self.reg = self.r[self.f[:, 0]]
        if len(self.j) != 64 or not np.array_equal(np.unique(self.reg), np.arange(1, 32)):
            raise ValueError(f"Unexpected bind or region topology {self.asset}")

    def pick(self, m, f):
        return f if self.fem else m

    def lod(self, high, low):
        return low if self.mobile else high


def theta(n):
    """Uniform circumference from the centre back around the right flank."""
    return np.arange(n) * (2 * np.pi / n) - np.pi


def spow(x, exp):
    return np.copysign(np.abs(x) ** exp, x)


def ring(a, y, rx, front, back, *, x=0, z=None, exponent=1.0):
    sn, cs = spow(np.sin(a), exponent), spow(np.cos(a), exponent)
    if z is None:
        z = (front - back) / 2
        front = back = (front + back) / 2
    return np.stack(np.broadcast_arrays(x + rx * sn, y, z + cs * np.where(cs > 0, front, back)), axis=-1)


def layout(item):
    if item == "tech-jacket":
        return JACKET_TILES
    if item == "survey-cloak":
        return CLOAK_TILES
    if item == "ceramic-suit":
        return ARMOUR_TILES
    return TILES


def uv_rect(tile, point, item):
    l, top, r, end = layout(item)[tile]
    dy = 0 if tile == "cloth" else GUTTER
    return (
        (l + GUTTER + (r - l - 2 * GUTTER) * point[0]) / 1024,
        (top + dy + (end - top - 2 * dy) * point[1]) / 1024,
    )


@dataclass
class Pattern:
    item: str
    name: str
    points: list = field(default_factory=list)
    faces: list = field(default_factory=list)
    charts: list = field(default_factory=list)
    parts: list = field(default_factory=list)
    tiles: list = field(default_factory=list)
    guides: dict = field(default_factory=dict)
    sharp: set = field(default_factory=set)

    def add(self, xyz, part):
        start = len(self.points)
        p = np.array(xyz, dtype=float)
        self.points.extend(p.reshape(-1, 3))
        self.parts.extend([part] * (len(self.points) - start))
        return np.arange(start, len(self.points)).reshape(p.shape[:-1])

    def face(self, ids, uv, tile, flip=False):
        if flip:
            ids, uv = ids[::-1], uv[::-1]
        self.faces.append(tuple(int(i) for i in ids))
        self.charts.append([uv_rect(tile, uvp, self.item) for uvp in uv])
        self.tiles.append(tile)

    def join(self, row0, row1, tile, v0, v1, *, wrap=True, flip=False, skip=(), us=None):
        n = len(row0)
        steps = n if wrap else n - 1
        if us is None:
            us = np.arange(steps + 1) / steps
        for i in range(steps):
            if i in skip:
                continue
            j = (i + 1) % n
            self.face(
                (row0[i], row0[j], row1[j], row1[i]),
                [(us[i], v0), (us[i + 1], v0), (us[i + 1], v1), (us[i], v1)],
                tile,
                flip,
            )

    def cap(self, row, tile, *, flip=False, inset=0, part=None):
        """End a loft with a planar radial UV fan, optionally set proud."""
        pts = np.asarray([self.points[i] for i in row])
        axis = unit(np.cross(pts[1] - pts[0], pts[-1] - pts[0]))
        center = self.add(pts.mean(0) + axis * inset, part or self.parts[row[0]]).item()
        a = theta(len(row))
        uv = np.c_[0.5 + 0.495 * np.sin(a), 0.5 - 0.495 * np.cos(a)]
        for i, j in enumerate(np.roll(row, -1)):
            self.face((center, row[i], j), [(0.5, 0.5), uv[i], uv[(i + 1) % len(row)]], tile, flip)

    def loft(self, rows, part, tile, *, flip=False, wrap=True, vs=None, caps=False, us=None):
        ids = self.add(np.asarray(rows), part)
        vs = np.linspace(1, 0, len(ids)) if vs is None else vs
        for k, (a, b) in enumerate(itertools.pairwise(ids)):
            chart = tile if isinstance(tile, str) else tile[k]
            v0, v1 = vs[k : k + 2] if isinstance(tile, str) else (1, 0)
            self.join(a, b, chart, v0, v1, wrap=wrap, flip=flip, us=us)
        if caps:
            end = (tile, tile) if isinstance(tile, str) else (tile[0], tile[-1])
            self.cap(ids[0], end[0], flip=not flip)
            self.cap(ids[-1], end[1], flip=flip)
        return ids

    def disk(self, center, axis, radius, depth, part, tile, sides, *, rim="metal", bevel=0.85, up=(0, 1, 0)):
        """Shallow conical button or raised insignia with an oriented face."""
        n = unit(axis)
        right = unit(np.cross(up, n))
        vertical = np.cross(n, right)
        a = theta(sides)
        radial = np.sin(a)[:, None] * right - np.cos(a)[:, None] * vertical
        base = center - n * depth
        shaped = self.loft([base + radius * radial, center + radius * bevel * radial], part, rim)
        self.cap(shaped[-1], tile)
        self.cap(shaped[0], rim, flip=True)
        return shaped

    def box(self, center, side, up, size, part, tile, *, chamfer=0.14, bevel=True, face=None):
        """Chamfered luggage, keepers and clasps, with a full front UV."""
        x, y = unit(side), unit(up)
        z = unit(np.cross(x, y))
        a, b, c = np.asarray(size) * 0.5
        r = min(a, b) * chamfer
        outline = np.array(
            [
                (a - r, -b),
                (a, -b + r),
                (a, b - r),
                (a - r, b),
                (-a + r, b),
                (-a, b - r),
                (-a, -b + r),
                (-a + r, -b),
            ]
        )
        if not bevel:
            outline = np.array([(a, -b), (a, b), (-a, b), (-a, -b)])
        ring = x * outline[:, 0:1] + y * outline[:, 1:2]
        rows = [center - c * z + ring, center + c * z + (0.96 if bevel else 1.0) * ring]
        q = self.loft(rows, part, tile)
        uv = outline / [2 * a, -2 * b] + 0.5
        if bevel:
            self.cap(q[0], tile, flip=True)
            m = self.add(center + z * c, part).item()
            for i in range(len(q[1])):
                self.face([m, q[1, i - 1], q[1, i]], [[0.5, 0.5], uv[i - 1], uv[i]], face or tile)
        else:
            self.face(q[0], uv, tile, flip=True)
            self.face(q[1], uv, face or tile)
        self.sharp.update(q.ravel().tolist())
        return q

    def triangles(self):
        """Choose the quad diagonal with the better worst altitude ratio."""
        fs, uv, charts = [], [], []
        points = np.asarray(self.points)
        quads = [f for f in self.faces if len(f) == 4]
        if quads:
            q = points[np.array(quads)]
            a = np.roll(q, 1, axis=1) - q
            b = np.roll(q, -1, axis=1) - q
            cross = np.cross(a, b)
            quality = np.linalg.norm(cross, axis=2) / np.maximum.reduce(
                [(e * e).sum(2) for e in (a, b, a - b)]
            ).clip(1e-10)
            quality[(cross * cross.mean(1, keepdims=True)).sum(2) < 0] *= -1
            flip = iter(quality[:, ::2].min(1) > quality[:, 1::2].min(1))
        for f, t, name in zip(self.faces, self.charts, self.tiles, strict=True):
            if len(f) == 3:
                fs.append(f)
                uv.append(t)
                charts.append(name)
                continue
            k = int(next(flip))
            for i in (k, k + 2):
                tri = [i % 4, (i + 1) % 4, (i + 2) % 4]
                fs.append([f[j] for j in tri])
                uv.append([t[j] for j in tri])
                charts.append(name)
        return np.asarray(fs, dtype=np.int32), np.asarray(uv, dtype=np.float32), np.asarray(charts)


GEAR = ("forehead-goggles", "explorer-helmet")
DYES = {
    "tshirt": ("ede8d8", "d5cdbb", "b98c4d", "49545b"),
    "field-pants": ("383b41", "845337", "d7b470", "879096"),
    "boots": ("242731", "463c38", "c59b51", "969997"),
    "tech-jacket": ("263647", "e2e9e9", "e1b86f", "7d858f"),
    "survey-cloak": ("888981", "272928", "d9b468", "4d5151"),
    "ceramic-suit": PALETTE,
    "explorer-helmet": PALETTE,
}


def fits(item):
    # Keep the legacy, unqualified jacket path as the first role lookup.
    if item in (*GEAR, "tech-jacket"):
        return ("human", "masculine", "feminine")
    return BASES[:2]


def tint_name(item, tier):
    name = "explorer_" + item.replace("-", "_") + "_tint"
    return name + ("_mobile" if tier == "mobile" else "") + ".ktx2"


def mount(b, key, vertices, meta):
    fit = meta["headFits"][b.asset]
    origin = b.pivots[b.j["head"]] + np.array(fit["offsetM"])
    local = np.array(meta["foreheadOffsetM"]) if key == "forehead-goggles" else 0
    return origin + (vertices + local) * fit["scale"]
