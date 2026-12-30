"""Procedural painting and tangent-space detail in the canonical UV charts.

The face and garment patterns are drawn in a 1024-unit design space.
Sample at double density and differentiate the signed relief, including a
one-pixel apron between tiles. No lighting or shadow is baked into the tint.
"""

from pathlib import Path

import numpy as np
from anatomy import bell, ramp
from PIL import Image

SKIN = (230, 190, 158)
TANK = (61, 63, 68)
SHORTS = (55, 57, 62)
SOCK = (47, 49, 53)


def saturate(x):
    return np.clip(x, 0.0, 1.0)


def u8(x):
    return np.clip(np.rint(x), 0.0, 255.0).astype(np.uint8)


def mix(dst, rgb, coverage):
    dst += saturate(coverage)[..., None] * (np.asarray(rgb, dtype=np.float32) - dst)


def ink(dist, width=0.62):
    return ramp(-width, width, dist)


def grain(x, y):
    """Small, deterministic triangular-distributed surface variation."""
    # Interpolate two scales of staggered pores. Sample in absolute atlas
    # space to retain exactly the same signal along tile boundaries.
    field = np.random.default_rng(117).standard_normal((257, 257), dtype=np.float32)
    result = np.zeros_like(x)
    for period, gain in ((1.73, 0.54), (4.21, 0.25), (8.11, 0.14)):
        u, v = (x + 0.32 * y) / period, (y - 0.19 * x) / period
        i, j = np.floor(u).astype(np.int32), np.floor(v).astype(np.int32)
        a, b = ramp(0, 1, u - i), ramp(0, 1, v - j)
        i, j = i % 256, j % 256
        result += gain * (
            (field[j, i] * (1 - a) + field[j, i + 1] * a) * (1 - b)
            + (field[j + 1, i] * (1 - a) + field[j + 1, i + 1] * a) * b
        )
    return result


class Tile:
    def __init__(self, x, y, step):
        self.x = x
        self.y = y
        self.step = step
        size = x.shape
        self.albedo = np.empty((*size, 3), np.float32)
        self.albedo[:] = SKIN
        self.mask = np.zeros((*size, 4), np.float32)
        self.height = np.zeros(size, np.float32)
        self.ao = np.full(size, 255.0, np.float32)
        self.roughness = np.full(size, 144.0, np.float32)

    def finish(self):
        dy, dx = np.gradient(self.height, self.step)
        # In the Blender tangent frame green points towards increasing V.
        # Image rows and glTF V increase from top to bottom.
        n = np.dstack((-dx, dy, np.ones_like(dx)))
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        orm = np.dstack((self.ao, self.roughness, np.zeros_like(dx)))
        return (u8(self.albedo), u8(127.5 + 127.5 * n), u8(orm), u8(self.mask * 255))


def brow_limits(feminine):
    return (45, 218) if feminine else (36, 226)


def brow_curve(x, feminine):
    """Centre line and thickness of the eyebrow on the orbital rim."""
    root, tip = brow_limits(feminine)
    t = saturate((x - root) / (tip - root))
    y = (204 if feminine else 209) - (12.4 if feminine else 7.1) * bell(t, 0.61, 0.41)
    y += (10.4 if feminine else 8.2) * ramp(0.64, 1.02, t)
    radius = (
        ((5.42 if feminine else 7.42) + 1.16 * np.sin(np.pi * t))
        * (0.38 + 0.62 * ramp(-0.03, 0.21, t))
        * (1 - 0.89 * ramp(0.51, 1.0, t))
    )
    return y, radius


def brow_hairs(tile, feminine):
    """Curved, tapering strokes following the hair flow on each arch."""
    result = np.zeros_like(tile.x)
    if tile.y.min() > 250 or tile.y.max() < 161:
        return result
    rng = np.random.default_rng(301)
    root, tip = brow_limits(feminine)
    for side in (-1, 1):
        for _ in range(265 if feminine else 410):
            x0 = rng.uniform(root - 6, tip - 13)
            t = (x0 - root) / (tip - root)
            stem = min(1, max(0, t * 3.35))
            x1 = x0 + rng.uniform(3.0, 10.6) + 13.1 * stem
            y0, h0 = brow_curve(x0, feminine)
            y1, h1 = brow_curve(x1, feminine)
            origin = rng.uniform(-0.75, 1.15)
            y0 += h0 * origin + rng.normal(0, 1.41) + (1 - stem) * 2.1
            y1 += h1 * (origin * 0.71 + rng.uniform(-0.61, 0.44)) - (1 - stem) * 6.24
            y1 += rng.normal(0, 0.97)
            arc = rng.uniform(0.89, 2.97)
            opacity = rng.uniform(0.44, 0.96) * (0.23 + 0.77 * ramp(-0.039, 0.16, t))
            thickness = rng.uniform(0.52, 0.94)
            start = min(512 + side * x0, 512 + side * x1)
            stop = max(512 + side * x0, 512 + side * x1)
            lo, hi = np.searchsorted(tile.x[0], [start - 1, stop + 1])
            top, bot = np.searchsorted(tile.y[:, 0], [min(y0, y1) - 5, max(y0, y1) + 2])
            if top == bot:
                continue
            region = np.s_[top:bot, lo:hi]
            u = (side * (tile.x[region] - 512) - x0) / (x1 - x0)
            y = y0 + u * (y1 - y0) - 4 * u * (1 - u) * arc
            band = bell(tile.y[region], y, thickness * (1.1 - 0.5 * u))
            a = opacity * band * ramp(0, 0.17, u) * ramp(1, 0.68, u)
            a *= ramp(tip + 2, tip - 32, x0 + (x1 - x0) * u)
            result[region] += (1 - result[region]) * a
    return result


def lid_aperture(a):
    # Spline through the upper and lower lid contact vertices in UV.
    return np.interp(
        a,
        [0, 11.35, 22.4, 32.55, 41.6, 49.4, 55.7, 60.1, 62.46, 67],
        [19.46, 19, 17.63, 15.42, 12.6, 9.4, 6.06, 2.9, 0.0, -6],
    ).astype(np.float32)


def eyelids(tile, feminine):
    u, y = tile.x, tile.y
    x = abs(u - 512) - 138.75
    a = abs(x)
    cut = ramp(78, 59, a)
    inner = lid_aperture(a)
    top, bottom = 267.78 - inner, 267.78 + inner
    arch = 231.7 + 0.00128 * x**2 + 0.00000028 * x**4
    c = 1.7 * feminine
    rim = ramp(66.0, 60.0, a)
    fold = bell(y, arch - c, 2.58) * cut
    water = bell(y, bottom + 0.82, 1.86) * rim
    ridge = bell(y, top - 1.0, 1.6) * rim
    # The socket lining sits inside the opening on the atlas.
    recess = ink(inner - abs(y - 267.78)) * rim
    upper = (270 - y).clip(0, 1)
    upper_bag = bell(y, (arch + top) * 0.5, 8.4) * cut
    lower_bag = bell(y, bottom + 5, 4.6) * cut
    orbital = bell(x, 0, 74) * bell(y, 246, 57)
    trough = bell(y, 298 - 0.16 * x - 0.0019 * x * x, 3.7) * bell(x, -25, 45)
    if feminine:
        trough *= 0.66
    socket = bell(x, -5, 66) * bell(y, arch - 2, 16)
    mix(tile.albedo, (145, 82, 66), 0.27 * orbital + 0.36 * fold + 0.12 * trough + 0.19 * socket)
    mix(tile.albedo, (244, 178, 146), 0.36 * upper_bag + 0.30 * lower_bag)
    mix(tile.albedo, (193, 118, 106), 0.79 * recess)
    mix(tile.albedo, (140, 79, 63), 0.75 * upper * recess)
    # Lash roots form a narrow tapered dark band following the tear line.
    strand = 0.37 * np.sin(1.84 * x + 0.65 * y + 0.62 * np.sin(x))
    lashes = bell(y, top - 1.27 + strand, 1.48 + 0.64 * feminine) * ramp(-54, -26, x) * rim
    tail = bell(y, 266 - (x - 62) * 0.52, 1.69) * ramp(54, 63, x) * ramp(73 + 5 * feminine, 62, x)
    lashes = saturate(lashes * (0.67 + 0.27 * ramp(-28, 49, x)) + 0.56 * tail)
    if feminine:
        lashes *= 0.88
    mix(tile.albedo, (79, 49, 40), lashes)
    mix(tile.albedo, (222, 147, 130), 0.84 * water)
    inner_canthus = bell(x, -61, 7.2) * bell(y, 268.7, 4.7)
    mix(tile.albedo, (205, 120, 111), 0.95 * inner_canthus)
    mix(tile.albedo, (249, 201, 178), 0.76 * bell(x, -60, 1.9) * bell(y, 267, 1.31))
    mix(tile.mask, (0, 0, 1, 0), saturate(recess + lashes + 0.56 * water))
    tile.roughness -= 53 * water + 20 * upper_bag + 39 * inner_canthus
    tile.ao -= 23 * fold + 29 * recess + 11 * trough + 17 * socket
    tile.height += (
        2.72 * upper_bag
        + 1.41 * lower_bag
        + 0.43 * water
        + 0.61 * ridge
        - 1.22 * fold
        - 0.52 * trough
        + 0.89 * inner_canthus
        - 3.2 * orbital
    )
    # Orbital ridge, tapered brows, short overlapping fine hair strokes.
    bx = abs(u - 512)
    bx0, tip = brow_limits(feminine)
    arch, thickness = brow_curve(bx, feminine)
    length = ramp(bx0 - 1, bx0 + 41, bx) * ramp(tip, tip - 31, bx)
    stroke = ink(thickness - abs(y - arch), 5.14) * length
    hair = brow_hairs(tile, feminine)
    mass = bell(y, arch - 3, 18) * bell(x, -6, 97)
    mix(tile.albedo, (162, 101, 72), 0.29 * mass + 0.14 * bell(y, arch + 9, 7) * length)
    mix(tile.albedo, (101, 66, 52), 0.74 * stroke)
    mix(tile.albedo, (68, 45, 35), hair)
    mix(tile.mask, (0, 0, 1, 0), stroke + (1 - stroke) * hair)
    tile.height += (
        (2.8 if feminine else 4.8) * mass
        + 0.52 * stroke
        + 0.32 * hair
        - 0.81 * bell(y, arch + 13, 4.1) * length
    )
    tile.roughness += 28 * stroke


def nose_and_cheeks(tile, feminine):
    x, y = abs(tile.x - 512), tile.y
    # Nasion, bridge, bulb, alae, columella and recessed slant of the nares.
    bridge = bell(x, 0, 30 if feminine else 33) * bell(y, 302, 86)
    slope = bell(x, 33 + 0.071 * (y - 320), 10.7) * bell(y, 316, 72)
    bulb = bell(x, 0, 23.5) * bell(y, 388, 17.3)
    ala = bell(x, 41, 19) * bell(y, 396, 14)
    wing = bell(x, 57 - 0.029 * (y - 399) ** 2, 4.67) * bell(y, 397, 13)
    nostril = bell(x, 36.8, 12.2) * bell(y, 405.7 - 0.27 * (x - 35) + 0.012 * (x - 34) ** 2, 5.42)
    septum = bell(x, 0, 8) * bell(y, 409, 15)
    base = bell(y, 414.3 - 0.24 * x, 5) * bell(x, 34, 31)
    blush = bell(x, 146, 90) * bell(y, 373, 57)
    philtrum = bell(y, 447, 24)
    ridge = bell(x, 11.5 + 0.12 * (y - 441), 5.3)
    hollow = bell(x, 0, 6.5)
    # Nasolabial arc, soft cheek plane and a separate fold at the commissure.
    d = x - (63 + 0.86 * (y - 413) - 0.0021 * (y - 413) ** 2)
    smile = bell(d, 0, 7.4) * bell(y, 444, 32)
    cheek = bell(x, 163, 97) * bell(y, 360, 59)
    jowl = bell(x, 190, 62) * bell(y, 469, 54)
    tile.height += (
        (4.9 if feminine else 6.4) * bridge
        - 1.06 * slope
        + 6.56 * bulb
        + 3.35 * ala
        - 1.28 * wing
        - 2.37 * nostril
        + 2.2 * septum
        - 1.52 * base
        + (0.93 * ridge - 0.72 * hollow) * philtrum
        - (0.47 if feminine else 0.83) * smile
        + 1.25 * bell(d, 16, 16) * bell(y, 441, 40)
        + (4.55 if feminine else 5.25) * cheek
        - (1.32 if feminine else 3.34) * jowl
    )
    tile.ao -= 41 * nostril + 26 * wing + 11 * smile + 12 * base
    mix(tile.albedo, (184, 118, 97), 0.23 * slope + 0.42 * wing + 0.24 * base + 0.14 * smile)
    mix(tile.albedo, (220, 119, 108), (0.39 if feminine else 0.27) * blush + 0.275 * bulb + 0.25 * ala)
    mix(tile.albedo, (249, 204, 172), 0.29 * bridge + 0.28 * bulb + 0.27 * cheek)
    mix(tile.albedo, (115, 63, 51), 0.97 * ramp(0.014, 0.97, nostril))
    mix(tile.mask, (0, 0, 1, 0), ramp(0.12, 0.89, nostril))
    tile.roughness -= 17 * bridge + 26 * bulb + 13 * ala + 7 * cheek
    # Mandibular plane and mental eminence.
    jaw = y - (615 + 0.00029 * x * x)
    jawline = bell(jaw, 0, 18) * ramp(333, 277, x)
    under = bell(jaw, 35, 24) * ramp(343, 262, x)
    chin = bell(y, 587, 28) * bell(x, 0, 74)
    hollow_lip = bell(y, 551 - 0.0012 * x * x, 7.1) * bell(x, 0, 58)
    tile.height += (2.25 if feminine else 4.31) * jawline + 3.97 * chin - 1.23 * hollow_lip - 2.72 * under
    tile.ao -= 18.4 * hollow_lip + 39 * under
    mix(tile.albedo, (166, 106, 83), 0.2 * hollow_lip + (0.091 if feminine else 0.18) * jowl + 0.36 * under)
    if not feminine:
        beard = bell(y, 544, 76) * ramp(274, 174, x) * ramp(97, 123, x + 0.67 * abs(y - 489))
        mix(tile.albedo, (119, 104, 97), 0.185 * beard)


def lip_bounds(x, feminine, legacy=False):
    # Vermilion bows interpolate between the five concentric lip loops,
    # curving gently to a point just beyond the shared contact vertices.
    size = 99 if legacy else (94 if feminine else 93)
    t = saturate(x / size)
    center = 500.77 - 1.5 * t * t
    width = np.sqrt(saturate(1 - t * t))
    cupids = (5.25 if feminine else 4.32) * bell(x, 25, 19)
    top = 31.7 if legacy else (34 if feminine else 33.5)
    du = center - (top + cupids) * width * (1 - 0.23 * t)
    dl = center + (40.2 if feminine else 37.1) * width * (1 - 0.22 * t)
    return size, center, width, du, dl


def mouth(tile, figure):
    x, y = abs(tile.x - 512), tile.y
    feminine = figure.female
    size, center, width, du, dl = lip_bounds(x, feminine, figure.legacy)
    mask = ramp(size + 1, size - 10, x) * ink(y - du, 6.47) * ink(dl - y, 7.52)
    coat = bell(y, center - 13, 15) * mask
    moist = bell(y, center + 17, 6) * mask
    seal = bell(y, center, 0.85 + 7.9 * width) * ramp(88, 65, x)
    corners = bell(x, 82, 12) * bell(y, 500, 5.7)
    if not figure.legacy:
        # The wet line is already recessed in the sculpt. Ease off the
        # stamped groove and fade the pigment into the commissure pad.
        seal *= 0.48 * ramp(79, 59, x)
        corners *= 0.22
    # Groove spacing decreases near the corner, with a slight radial splay.
    furrow = (
        1 - np.cos(x * (0.81 + 0.0035 * (y - 500)) + 0.94 * np.sin(0.63 * x) + 0.19 * np.sin(0.6 * y))
    ) ** 3 * 0.125
    um = bell(y, du + 0.5, 2.7) * width
    lm = bell(y, dl, 2.7) * width
    tile.height += (
        0.77 * um
        + 0.51 * lm
        + 2.72 * bell(y, du + 11, 9) * mask
        + 3.02 * bell(y, dl - 12, 10) * mask
        - 1.29 * seal
        - 1.19 * corners
        - 0.16 * furrow * mask
    )
    mix(tile.albedo, (208, 126, 120) if feminine else (202, 141, 124), 0.91 * mask)
    mix(tile.albedo, (158, 75, 76) if feminine else (165, 91, 77), 0.25 * coat + 0.075 * furrow * mask)
    mix(tile.albedo, (247, 173, 156), 0.36 * moist + 0.20 * um)
    mix(tile.albedo, (138, 69, 62), 0.39 * seal + 0.26 * corners)
    mix(tile.mask, (0, 0, 1, 0), saturate(mask + seal + 0.31 * corners))
    tile.ao -= 38 * seal + 19 * corners
    tile.roughness -= mask * (29 + 30 * moist)


def auricle(tile, figure):
    x, y = abs(tile.x - 512) - 345.44, tile.y
    if not figure.legacy:
        # Follow the ovals fitted inside the ear chart in portrait.pinna.
        # The fork curves over the concha. Fade the rolled edge and
        # its occlusion before the lobe returns to the cheek.
        u = x / 22
        v = (y - 330.6) / np.where(y < 330.6, 92, 81)
        r = np.hypot(u, v)
        fade = ramp(0.95, 0.81, r) * ramp(0.62, 0.25, v)
        edge = ramp(-0.63, -0.21, u - 0.79 * v)
        helix = bell(r, 0.736, 0.154) * edge * fade
        channel = bell(r, 0.556, 0.118) * edge * fade
        bowl = bell(u, -0.115, 0.292) * bell(v, 0.116 + 0.09 * u, 0.219)
        branch = -0.155 + 0.355 * u + 0.51 * u**2
        fork = bell(v, branch, 0.078) * bell(u, -0.052, 0.345)
        hollow = bell(v, branch + 0.106, 0.106) * bell(u, -0.018, 0.258)
        roll = bell(r, 0.373, 0.14) * ramp(-0.06, 0.24, u) * ramp(0.54, 0.3, v)
        tragus = bell(u, -0.416, 0.107) * bell(v, 0.176, 0.153)
        meatus = bell(u, -0.274, 0.111) * bell(v, 0.157, 0.151)
        tile.height += 1.48 * helix + 1.39 * roll + 2.12 * fork + 1.04 * tragus
        tile.height -= 1.29 * channel + 1.63 * bowl + 1.42 * hollow + 0.75 * meatus
        tile.ao -= 37 * bowl + 26 * channel + 24 * hollow + 44 * meatus
        mix(tile.albedo, (189, 102, 82), 0.29 * bell(r, 0, 0.63) + 0.49 * bowl + 0.4 * channel)
        mix(tile.albedo, (138, 65, 51), 0.32 * hollow + 0.31 * meatus)
        mix(tile.albedo, (249, 199, 164), 0.23 * roll + 0.52 * helix + 0.28 * tragus + 0.39 * fork)
        return
    arch = ((x + 1.4 - 0.028 * (y - 315)) / 17.6) ** 2 + ((y - 320) / 69) ** 2
    helix = bell(arch, 0.81, 0.26)
    scapha = bell(arch, 0.54, 0.18)
    lobule = bell(x, 0, 11.4) * bell(y, 378, 15)
    fossa = bell(x, -2.7, 6.6) * bell(y, 326, 27)
    tragus = bell(x, -10, 3.4) * bell(y, 338, 13.7)
    fork = bell(x, 3 + 0.19 * (y - 316), 3.1) * bell(y, 311, 31)
    antihelix = bell(x, 3 - 0.08 * (y - 328), 3.0) * bell(y, 328, 38)
    tile.height += (
        3.05 * helix
        - 1.2 * scapha
        + 2.65 * lobule
        - 3.86 * fossa
        + 2.18 * tragus
        + 1.29 * fork
        + 1.54 * antihelix
    )
    mix(tile.albedo, (207, 118, 100), 0.52 * scapha + 0.80 * fossa + 0.31 * lobule)
    mix(tile.albedo, (252, 200, 165), 0.34 * helix + 0.42 * tragus)
    tile.ao -= 32 * fossa + 12 * scapha


def globes(tile):
    """Corneal highlights use common world orientation on mirrored charts."""
    x, y = tile.x, tile.y
    for center, sign in ((94.21, 1), (273.41, -1)):
        sx, sy = x - center, y - 881.66
        r = np.hypot(sx, sy)
        region = ((abs(sx) < 89.6) & (y > 769)).astype(np.float32)
        tile.mask[region > 0] = 0
        mix(tile.albedo, (243, 236, 227), region)
        corner = ramp(36, 68, r)
        mix(tile.albedo, (212, 155, 148), corner * 0.49 * region)
        caruncle = bell(sx, -52.1, 6.4) * bell(sy, 6.0, 9.4)
        mix(tile.albedo, (204, 117, 106), 0.78 * caruncle)
        tile.roughness += (49 - tile.roughness) * region
        # A small, symmetric near fixation. U increases temporally on
        # both corneas. Leave the canthus and lid shadow on the globe.
        sx = sx + 2.12
        r = np.hypot(sx, sy)
        # Fine radial fibers, dark crypts and a warm ring around the pupil.
        a = np.arctan2(sy, sx)
        fibers = (
            0.39 * np.sin(89 * a + 0.165 * r + 0.68 * np.sin(16 * a))
            + 0.39 * np.sin(54 * a + 0.57 * np.sin(r * 0.42 + a))
            + 0.22 * np.sin(143 * a + 0.81 * np.sin(13 * a) - 0.18 * r)
        )
        iris = ink(30.2 - r, 1.06)
        striae = np.sin(19 * a + 0.223 * r) * 6.2 + 4.8 * np.cos(13 * a - 0.47 * r)
        collarette = bell(r, 18.4 + 1.43 * np.cos(21 * a) + 0.65 * fibers, 2.89)
        caustic = bell(r, 23.5, 5.9) * ramp(0, 20, sy)
        lum = 33 * fibers + striae + 14 * sy / 28 + 31 * caustic
        col = np.dstack((103 + lum + 33 * collarette, 79 + 0.86 * lum + 13 * collarette, 54 + 0.65 * lum))
        mix(tile.albedo, col, iris)
        limbus = ramp(25.1, 29.45, r - fibers) * iris
        pupil = ink(14.6 - r + 0.28 * fibers, 1.17)
        mix(tile.albedo, (48, 40, 37), limbus)
        mix(tile.albedo, (22, 18, 21), pupil)
        mix(tile.mask, (0, 1, 0, 0), iris * (1 - pupil))
        tile.height += (0.075 * fibers - 0.28 * collarette + 0.48 * bell(r, 0, 17)) * iris * (1 - pupil)
        # Penumbra follows the upper lid, including its temporal upsweep.
        upper = -19.8 + 0.0074 * (x - center) ** 2 - 0.066 * (x - center)
        shade = ramp(19, -5, sy - upper) * region
        tile.albedo *= (1.0 - 0.325 * shade - 0.045 * region * corner)[..., None]
        tile.ao -= 51 * shade + 9 * corner * region
        glint = bell(sx * sign, -9.66, 3.76) * bell(sy, -10.2, 4.31)
        fill = bell(sx * sign, 12.6, 1.88) * bell(sy, 7.4, 1.68)
        catch = saturate(glint * 1.67 + fill * 0.73)
        mix(tile.albedo, (255, 254, 248), catch)
        mix(tile.mask, (0, 0, 0, 0), catch)
        tile.roughness -= 14 * iris
    rear = (x >= 838) & (y > 771) & (y <= 860)
    tile.mask[rear] = 0
    tile.albedo[rear] = (232, 219, 214)


def oral_interior(tile):
    """Unmasked enamel, gingiva, buccal mucosa and tongue UV islands."""
    x, y = tile.x, tile.y
    cavity = (x >= 364) & (x < 600) & (y > 771)
    arch = (x >= 600) & (x < 838) & (y > 771)
    tongue = (x >= 838) & (y > 860) & ((x < 932) | (y < 933))
    tile.mask[cavity | arch | tongue] = 0
    # At each end of the annular cavity chart the first return from
    # contact is still a moist part of the lip. Fade to the dark palate.
    center = np.hypot((x - 484.35) * 0.97, y - 885.76)
    tile.albedo[cavity] = (114, 46, 49)
    throat = bell(center, 0, 44) * cavity
    cheek = ramp(44, 91, center) * cavity
    mix(tile.albedo, (87, 33, 36), throat)
    mix(tile.albedo, (146, 67, 62), cheek)
    mix(tile.albedo, (180, 91, 82), ramp(89, 100, center) * cavity)
    tile.ao[cavity] = 223
    tile.ao -= 39 * throat
    tile.roughness[cavity] = 109
    # Exactly 22 spans across each dental arch. The first two spans
    # either side of the midline belong to a central incisor.
    u = (x - np.where(x < 721, 663.04, 778.752)) / 4.79418
    dist = abs((u + 2) % 4 - 2)
    part = ramp(946, 929, y) * arch
    scallop = 3.76 * np.cos(np.pi * 0.5 * dist)
    gum = ink(y - 831.5 + scallop, 3.9) * ink(877.3 - scallop - y, 4.8) * part
    grooves = bell(dist, 0, 0.254) * part * (1 - gum)
    glaze = bell(dist, 2, 1.28) * bell(y, 806, 19) * part
    edge = bell(y, 785, 6.1) * part + bell(y, 925, 6.1) * part
    tile.albedo[arch] = (230, 223, 214)
    mix(tile.albedo, (149, 105, 88), 0.62 * grooves)
    mix(tile.albedo, (252, 248, 237), 0.29 * glaze)
    mix(tile.albedo, (224, 217, 215), 0.74 * edge)
    mix(tile.albedo, (179, 103, 100), gum)
    tile.height += 0.27 * glaze + 0.52 * gum - 0.35 * grooves
    tile.roughness[arch] = 64
    tile.roughness += 31 * gum + 8 * grooves
    tile.ao -= 19 * grooves + 9 * gum
    tile.albedo[tongue] = (156, 83, 82)
    channel = bell(x, 865.02, 2.13) * bell(y, 940, 35) * tongue
    papillae = np.cos(x * 3.3 + y) * np.sin(2.24 * y - x * 0.57) * tongue
    mix(tile.albedo, (198, 107, 100), 0.49 * ramp(923, 975, y) * tongue + 0.18 * papillae)
    mix(tile.albedo, (126, 62, 58), 0.68 * channel)
    tile.height += 0.099 * papillae - 0.55 * channel
    tile.roughness[tongue] = 78


def paint_head(tile, figure):
    y = tile.y
    tile.mask[:, :, 0] = 1.0
    if y.min() < 740:
        eyelids(tile, figure.female)
        nose_and_cheeks(tile, figure.female)
        mouth(tile, figure)
        auricle(tile, figure)
        skin = ramp(721, 624, y) * ramp(6, 63, y) * tile.mask[:, :, 0]
        fine = grain(tile.x, y) * skin
        tile.albedo += (2.15 * fine)[..., None]
        tile.height += 0.069 * fine
        tile.roughness += 4 * fine
        # The throat and the matching band on the body must be identical.
        a = abs(tile.x - 512)
        # Zygomatic arch and the temporal transition to the plane of the
        # forehead. Fade the planes to zero at the neck and crown seams.
        zygoma = bell(y, 374 - 0.34 * a, 19) * bell(a, 182, 77)
        temple = bell(a, 258 - 0.12 * (y - 253), 40) * bell(y, 241, 92)
        frontal = bell(a, 93, 87) * bell(y, 145, 61)
        mental = bell(a, 22, 25) * bell(y, 578, 14)
        tile.height += 5.64 * zygoma - 6.25 * temple + 4.35 * frontal + 2.26 * mental
        temporal_skin = bell(a, 305, 91) * bell(y, 316, 198)
        mix(tile.albedo, (197, 137, 111), 0.215 * temporal_skin * skin)
        tile.height *= 1.64 * ramp(732, 680, y) * ramp(32, 98, y)
    if y.max() > 765:
        globes(tile)
        oral_interior(tile)


def bake(folder, name, painter, figure, size=2048, finish=None):
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    step = 1024 / size
    centers = (np.arange(size, dtype=np.float32) + 0.5) * step
    channels = {"Albedo": 3, "Normal": 3, "ORM": 3, "Tint": 4}
    atlas = {k: np.empty((size, size, ch), np.uint8) for k, ch in channels.items()}
    for start in range(0, size, 192):
        end = min(size, start + 192)
        rows = (np.arange(start - 1, end + 1, dtype=np.float32) + 0.5) * step
        x, y = np.meshgrid(centers, rows)
        tile = Tile(x, y, step)
        painter(tile, figure)
        for a, value in zip(atlas.values(), tile.finish(), strict=True):
            a[start:end] = value[1:-1]
    if finish:
        finish(figure, out.parent, atlas)
    for channel, data in atlas.items():
        Image.fromarray(data).save(out / f"{name}_{channel}.png", compress_level=4)
    return atlas
