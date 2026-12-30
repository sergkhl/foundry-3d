"""Tank, compressive shorts, ankle socks and exposed anatomical planes."""

import numpy as np
from anatomy import axes, bell, load, ramp, skeleton
from avatar_rig_kit.armpit_qa import build_standard_pose_transforms, skin_vertices
from hands import fragments
from paint import SHORTS, SOCK, TANK, grain, ink, mix

# The chest chart wraps from centre back over both shoulders in one
# piece. Give the sloping crest roughly one design unit per millimetre.
# Borrow those rows from the plain torso, keeping the neck, arm charts,
# waist and all cut edges in place.
SOURCE_V = (12.288, 68.608, 154.624, 284.672, 319.488, 405.504, 417)
SOURCE_ROWS = (41, 33, 25, 13, 9, 1, 0)
DRAPED_V = (12.288, 36.5, 48, 65, 85, 105, 119, 131, 141, 183, 284.672, 319.488, 405.504, 417)
DRAPED_ROWS = (41, 37, 36, 35, 34, 33, 32, 31, 30, 25, 13, 9, 1, 0)


def shoulder_uv(mesh):
    """Reallocate texels before LOD so all tiers use the same chart."""
    u, v = mesh["uv"].T
    use = (u < 655 / 1024) & (v < 284.672 / 1024)
    row = np.interp(v[use] * 1024, SOURCE_V, SOURCE_ROWS)
    v[use] = np.interp(row, DRAPED_ROWS[::-1], DRAPED_V[::-1]) / 1024


def strap_field(folder, figure, size):
    """Drape the binding in millimetres, then sample on the final chest UVs.

    At the shoulder the same UV interval spans very different lengths on
    successive rings. Work on the relaxed shoulder surface, so a sloping
    edge across the clavicle stays continuous as it turns onto the back.
    """
    sk = skeleton(load(folder / "rig.npz"))
    mesh = load(folder / "Reduced.npz")
    pose = build_standard_pose_transforms(sk, ("lowered_arm_idle",))["lowered_arm_idle"]
    mesh["v"] = skin_vertices(mesh["v"], mesh["w"], pose) / figure.scale
    torso = mesh["source"][axes(mesh)].max(1) < 2526
    top = mesh["uv"][mesh["triangles"], 1].max(1) < 0.246
    (tx, ty), points = fragments(mesh, torso & top, size)
    x, y, z = points.T
    a = abs(x)
    back = ramp(-26, -81, z)
    neck_width = (85 if figure.female else 105) - 4 * back
    depth = (94 if figure.female else 91) - 55 * back
    drop = np.maximum(0, 1443 + 32 * back - y)
    # Rounded scoop with vertical tangents at the strap roots.
    neckline = ((a / neck_width) ** 2.3 + (drop / depth) ** 2.3) ** (1 / 2.3) - 1
    neckline *= 0.65 * np.hypot(a, drop).clip(40, 115)
    shoulder = (119 if figure.female else 146) - 3.8 * bell(y, 1402, 38) - 2.0 * back
    # At the axilla the surface normal turns from forward to lateral.
    # Measure along the diagonal between these planes. The two returns
    # meet below the sleeve with a shared horizontal tangent.
    axis = 9 if figure.female else -3
    side = 0.8 * a - 0.6 * abs(z - axis)
    center = 111 if figure.female else 134
    width = (63 + 5.6 * back) if figure.female else (64 + 3.8 * back)
    fall = np.maximum(0, (1353 if figure.female else 1340) - y)
    length = 61.5 if figure.female else 63.5
    curve = np.hypot(np.maximum(0, center - side) / width, fall / length)
    lower = (curve - 1) * width * 0.68
    t = ramp(1352, 1394, y)
    armhole = t * 0.75 * (shoulder - a) + (1 - t) * lower
    if not figure.legacy:
        # The same lateral distance on both sides of the crest gives
        # the binding a constant physical width. Release it gradually
        # into the scoop where its tangent starts turning inwards.
        crest = ramp(1414, 1443, y - 32 * back)
        neckline += crest * (0.75 * (a - neck_width) - neckline)
    field = np.full((size // 4, size), -32.0, np.float32)
    field[ty, tx] = np.minimum(armhole, neckline)
    # Extend the centre-back cut, leaving the sleeve holes bare.
    lo, hi = tx.min(), tx.max()
    field[:, :lo] = field[:, lo : lo + 1]
    field[:, hi + 1 :] = field[:, hi : hi + 1]
    return field


def seam(tile, domain, coverage, dist, along, *, roll=4.0, thread=True, crest=0.0):
    """Bound fabric tape, a pressed channel and a pair of flatlock seams."""
    band = ink(roll - dist, 0.62 + 0.97 * crest) * coverage * domain
    outer = bell(dist, 0.95, 0.88 + 0.46 * crest) * domain
    groove = bell(dist, roll + 0.7, 0.77 + 0.56 * crest) * domain
    relief = 1 - 0.78 * crest
    tile.height += (1.09 * band + 0.43 * outer - 0.34 * groove) * relief
    tile.ao -= (42 * groove + 16 * outer) * relief
    mix(tile.albedo, (35, 37, 42), 0.73 * band)
    mix(tile.mask, (0, 0, 1, 0), band)
    if thread:
        stitch = bell(dist, 2.5, 0.74) + 0.66 * bell(dist, roll + 2.4, 0.74)
        stitch *= (0.65 + 0.35 * ramp(-0.6, 0.4, np.sin(along * 1.53))) * coverage * domain
        stitch *= relief
        mix(tile.albedo, (68, 70, 73), 0.67 * stitch)
        mix(tile.mask, (0, 0, 0, 1), stitch)
        tile.height += 0.25 * stitch


def paint_torso(tile, figure, binding):
    x, y = tile.x, tile.y
    female = figure.female
    domain = ((x < 655) & (y < 416)).astype(np.float32)
    # Each chart maps a full 64-sector loop from the centre back.
    sector = np.clip((x - 12.288) / 9.888, 0, 64)
    back = abs(sector - 32) > 16
    front = ~back
    side = abs(abs(sector - 32) - 16)
    mid = 16.0 - side
    chart = (SOURCE_V, SOURCE_ROWS) if figure.legacy else (DRAPED_V, DRAPED_ROWS)
    row = np.interp(y, *chart).astype(np.float32)
    # Continue over the whole thorax before antialiasing and taking the
    # derivatives of the raised binding. Fade below the bottom of the U.
    shoulder = binding[np.clip((y[:, 0] / tile.step).astype(int), 0, len(binding) - 1)]
    blend = ramp(19.5, 21.7, row)
    hem = (row - 5) * 10.76
    edge = np.minimum(32 * (1 - blend) + shoulder * blend, hem)
    # Filter in physical distance. At the shoulder crest the same texel
    # spans more surface than at the chest. Estimate its local footprint
    # from the draped curve before downsampling the colour and masks.
    dv, du = np.gradient(edge)
    half_width = np.hypot(0.49, 0.86 * np.hypot(du, dv)).clip(0.66, 1.54)
    # Filter the tape and its raised channel together. A one-texel
    # height step otherwise casts a staircase at grazing incidence.
    binding_crest = 0.0 if figure.legacy else ramp(29.7, 33.2, row)
    half_width = np.hypot(half_width, 0.97 * binding_crest)
    tank = ink(edge, half_width)
    shorts = ink(-hem)
    mix(tile.albedo, SHORTS, domain * shorts)
    mix(tile.albedo, TANK, domain * tank)
    mix(tile.mask, (0, 1, 0, 0), domain * shorts)
    mix(tile.mask, (1, 0, 0, 0), domain * tank)
    tile.roughness += domain * (tank * 47 + shorts * 43)
    tile.height += 0.75 * tank * domain * (1 - 0.72 * binding_crest)
    seam(tile, domain, tank, edge, x + y, roll=4.1, crest=binding_crest)
    tile.ao -= domain * bell(hem, -1.0, 1.6) * 51
    # Darts, folds near the hip, presternal line and pectoral tension.
    chest = bell(row, 24.75, 3.65)
    side_join = bell(side, 0.53 + 0.23 * bell(row, 17, 4.5), 0.09) * ramp(22, 19, row)
    soft_rib = bell(mid, 4.3, 3.75) * chest
    lower_edge = bell(row, 22.27 + 0.14 * mid + 0.51 * bell(mid, 1, 2), 0.79) * bell(mid, 5, 5.6)
    sternum = bell(mid, 0, 0.74) * bell(row, 24, 4.0)
    abs_relief = 0.0
    for k in range(3):
        r = 19.4 - 3.12 * k + 0.17 * mid
        abs_relief += 1.94 * bell(mid, 2.5, 2.51) * bell(row, r, 1.33)
    flank = bell(mid, 8.5 - 0.33 * (row - 18), 0.56) * bell(row, 17.2, 4.6)
    back_fold = bell(mid, 0, 0.92) * bell(row, 21, 8)
    scapula = bell(mid, 5.65 + 0.24 * (row - 25), 3.4) * bell(row, 27.3, 3.5)
    wrinkles = np.zeros_like(x)
    for index, (anchor, slope) in enumerate(((6.9, 0.17), (8.45, 0.11), (10.45, -0.12), (13.65, -0.19))):
        distance = row - anchor - (mid - 10) * slope - 0.22 * np.sin(mid * 0.56 + 0.81 * index)
        crease = bell(distance, 0, 0.27) - 0.56 * bell(distance, 0.41, 0.22)
        wrinkles += crease * bell(mid, 11.5 - (index % 2) * 3, 4.1)
    fitted = (
        front
        * (
            (5.7 if female else 7.55) * soft_rib
            - (1.12 if female else 1.44) * lower_edge
            - (0.61 if female else 1.48) * sternum
            + (0.51 if female else 1.0) * abs_relief
            - 0.65 * flank
        )
        + back * (-1.06 * back_fold + 2.22 * scapula)
        - 0.54 * side_join
        + 0.69 * wrinkles
    )
    fade = domain * ramp(0, 8, edge) * ramp(32, 30, row)
    tile.height += fitted * fade
    tile.albedo += (fade * (1.18 * fitted - 0.55 * wrinkles))[..., None]
    tile.ao -= fade * (6 * lower_edge * front + 7 * side_join + 3 * abs(wrinkles))
    # Clavicular heads, paired SCM tendons and shallow sternal notch.
    # In this chart the deltoid insertions sit under the strap.
    collar = 31.85 + 0.33 * mid + 0.33 * np.sin(0.78 * mid)
    crest = bell(row, collar, 0.55) * ramp(0.16, 1.8, mid) * ramp(11.6, 7, mid)
    hollow = bell(row, collar + 0.84, 0.7) * ramp(0, 2, mid) * ramp(9, 6, mid)
    scm = bell(mid, 1.09 + 0.56 * (row - 32), 0.56) * bell(row, 36, 4.9)
    notch = bell(mid, 0, 0.98) * bell(row, 32, 1.31)
    throat = bell(mid, 0, 1.12) * bell(row, 36.52, 1.35)
    skin = domain * (1 - tank) * front * ramp(39.6, 37, row)
    tile.height += skin * (3.54 * crest - 1.48 * hollow + 2.8 * scm - 2.36 * notch + 1.4 * throat)
    mix(tile.albedo, (179, 108, 86), skin * (0.23 * hollow + 0.32 * notch))
    mix(tile.albedo, (246, 206, 171), skin * (0.42 * crest + 0.26 * scm))


def paint_legs(tile, figure):
    x, y = tile.x, tile.y
    female = figure.female
    domain = ((x < 489) & (y >= 416)).astype(np.float32)
    # Left and right strips both start behind the adductor. The back of
    # the knee and the shirt hem have their own clean transverse ring.
    u = np.where(x < 246, x - 12.288, x - 254.976)
    a = (np.clip(u, 0, 225.28) / 225.28 - 0.15) * np.pi * 2
    s, c = np.sin(a), np.cos(a)
    short_dist = (506.54 if female else 541.03) - y
    # Roll away under the malleoli. The front comes up over the instep
    # and the shorter heel tab cups the Achilles.
    cuff = (886 if female else 874) - (12 if female else 10) * c * c - 4 * c
    if not figure.legacy:
        # Flatten the two peaks while preserving the low side cut.
        cuff += (3.4 if female else 2.7) * c**4
    sock_dist = y - cuff
    shorts = ink(short_dist)
    sock = ink(sock_dist)
    mix(tile.albedo, SHORTS, domain * shorts)
    mix(tile.albedo, SOCK, domain * sock)
    mix(tile.mask, (0, 1, 0, 0), domain * shorts)
    mix(tile.mask, (0, 0, 1, 0), domain * sock)
    tile.roughness += domain * (shorts * 43 + sock * 57)
    tile.height += domain * (shorts * 0.87 + sock * 0.69)
    seam(tile, domain, shorts, short_dist, u, roll=4.1)
    seam(tile, domain, sock, sock_dist, u, roll=2.8, thread=False)
    # Side flatlock, adductor pull and tension at the hem.
    dart = bell(c, 0, 0.033) * ramp(0.45, 1, s)
    line = y - (453 - 20 * s + 0.16 * (y - 474))
    stretch = bell(line, 0, 4.1) * bell(s, -0.51, 0.39) * ramp(0.21, 0.99, c)
    taped = domain * ramp(438, 468, y) * ramp(0.0, 9.0, short_dist)
    tile.height += taped * (0.76 * stretch - 0.34 * dart)
    mix(tile.albedo, (23, 26, 29), taped * (0.22 * dart + 0.12 * stretch))
    mix(tile.mask, (0, 0, 0, 1), taped * 0.6 * dart)
    # Kneecap, patellar tendon, medial teardrop, tibia, asymmetrical
    # gastrocnemius and Achilles tendon above the sock.
    front = ramp(0.13, 0.85, c)
    back = ramp(-0.32, -0.98, c)
    patella = bell(y, 606.5, 12.7) * bell(s, -0.07, 0.52) * front
    tendon = bell(y, 629, 10.3) * bell(s, 0, 0.23) * front
    notch = bell(y, 619 - 3 * s * s, 4.8) * bell(s, -0.04, 0.48) * front
    condyle = bell(y, 610, 13) * bell(abs(s), 0.78, 0.24) * ramp(-0.2, 0.74, c)
    teardrop = bell(y, 578 - 7 * s, 17.0) * bell(s, -0.55, 0.37) * front
    quad = bell(y, 552, 31) * bell(s, 0.52, 0.36) * front
    hollow = bell(y, 618 + 4 * s, 5.1) * back
    calf = bell(y, 697 - 21 * s, 44) * bell(abs(s), 0.44, 0.37) * back
    tendon_back = bell(y, 787, 47) * bell(s, 0, 0.31) * back
    shin = bell(y, 692, 72) * bell(s, 0.11 + 0.00085 * (y - 679), 0.19) * front
    skin = domain * ramp(0, -11, short_dist) * ramp(0, -7, sock_dist)
    ankle = bell(y, 856 + 4 * s, 8) * bell(abs(s), 1, 0.18)
    field = (
        2.32 * patella
        + 1.61 * tendon
        - 0.23 * notch
        + 1.05 * condyle
        + 2.56 * teardrop
        + 1.74 * quad
        - 1.33 * hollow
        + 3.88 * calf
        + 2.42 * tendon_back
        + 1.49 * shin
        + 1.12 * ankle
    )
    tile.height += 1.46 * skin * field
    knee = bell(y, 613, 19) * front
    outer = bell(s, 0.82, 0.21) * bell(y, 598, 36) * front
    mix(tile.albedo, (194, 110, 88), skin * (0.11 * knee + 0.19 * outer + 0.21 * hollow + 0.07 * notch))
    mix(tile.albedo, (247, 205, 169), skin * (0.21 * shin + 0.13 * quad + 0.22 * calf))
    tile.roughness -= skin * (9 * shin + 11 * patella)
    # The plantar chart is on the right below the two arm strips.
    plantar = ((x >= 489) & (y > 850)).astype(np.float32)
    mix(tile.albedo, SOCK, plantar)
    mix(tile.mask, (0, 0, 1, 0), plantar)
    tile.roughness += 57 * plantar
    tile.height += 0.69 * plantar


def paint_arms(tile, female):
    x, y = tile.x, tile.y
    arm = (x >= 489) & (y >= 416) & (y <= 850)
    u = np.where(x < 709.0, x - 498.688, x - 717.824)
    a = np.clip(u, 0, 201.728) * (2 * np.pi / 201.728)
    s, c = -np.sin(a), np.cos(a)
    front = ramp(0.0, 0.85, c)
    back = ramp(0.0, -0.86, c)
    skin = ramp(426, 462, y) * ramp(834, 807, y) * arm
    lateral = bell(s, 0.49, 0.56)
    deltoid = bell(y, 476 + 28 * s, 35) * ramp(-0.63, 0.68, s)
    split = bell(y, 506 + 32 * s, 9.72) * ramp(-0.52, 0.56, s)
    biceps = bell(y, 575 - 12 * s, 46) * bell(s, -0.14, 0.58) * front
    separation = bell(y, 573, 47) * bell(s, 0.57 - 0.0024 * (y - 573), 0.19) * front
    cable = bell(y, 630, 32) * bell(s, 0.1, 0.23) * front
    long_head = bell(y, 571 + 5 * s, 55) * lateral * back
    medial = bell(y, 596, 39) * bell(s, -0.48, 0.37) * back
    triceps = long_head + medial
    elbow = bell(y, 671, 9) * bell(s, 0, 0.54) * back
    crease = bell(y, 669 + 6 * s, 5.1) * front * bell(s, -0.17, 0.58)
    brachio = bell(y, 716, 45) * bell(s, 0.52 - 0.0039 * (y - 711), 0.45)
    extensor = bell(y, 747, 56) * bell(s, 0.11 - 0.006 * (y - 768), 0.34) * back
    styloid = bell(y, 806, 7) * bell(s, 0.84, 0.43)
    tile.height += (
        skin
        * (1.32 if female else 1.71)
        * (
            4.05 * deltoid
            - 0.46 * split
            + 3.76 * biceps
            - 0.97 * separation
            + 1.75 * cable
            + 3.26 * triceps
            + 1.92 * elbow
            - 0.46 * crease
            + 2.48 * brachio
            + 2.35 * extensor
            + 1.51 * styloid
        )
    )
    reddish = bell(y, 668, 21) + 0.57 * bell(y, 459, 41) * ramp(-0.21, 0.69, s)
    mix(
        tile.albedo,
        (193, 112, 90),
        skin * (0.065 * crease + 0.15 * elbow + 0.07 * split + 0.14 * reddish + 0.12 * separation),
    )
    mix(tile.albedo, (252, 207, 169), skin * (0.14 * brachio + 0.23 * biceps + 0.18 * deltoid))
    tile.roughness -= skin * (10 * deltoid + 8 * biceps)


def paint_body(tile, figure, *, binding):
    if tile.y.min() < 416:
        paint_torso(tile, figure, binding)
    if tile.y.max() >= 416:
        paint_legs(tile, figure)
    if tile.y.min() < 851 and tile.y.max() > 415:
        paint_arms(tile, figure.female)
    cloth = tile.mask.sum(2)
    # Subtle loop knit and irregular natural grain, away from the neck.
    w = np.sin(tile.x * 2.27) * np.cos(tile.y * 2.82 + 0.48 * np.sin(tile.x * 1.13))
    fine = grain(tile.x, tile.y) * ramp(35, 74, tile.y)
    tile.albedo += (0.87 * fine + 1.22 * cloth * w)[..., None]
    tile.height += 0.04 * fine + 0.080 * w * cloth
    tile.roughness += 3.5 * fine
