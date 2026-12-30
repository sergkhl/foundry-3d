"""Anatomical sections on the two modular heads.

Distances are authoring millimetres. All rest corrections are transported to
every shape key before the expression-specific motion is applied. A change
to the chin or nose therefore cannot silently revert during an expression.
"""

import numpy as np
from anatomy import bell, ramp, relax

SMILE = {"mouthSmileLeft": 1, "mouthSmileRight": 1, "cheekSquintLeft": 0.42, "cheekSquintRight": 0.42}
# Keep paired edges distinct by four to six float32 steps at head height.
HALF_SEAL_MM = 0.00031


def eye_center(rig, figure, side):
    return rig["positions"][list(rig["names"]).index(side.lower() + "Eye")] / figure.scale


def mandible(p, h, female, eye_y):
    """Continuous jaw edge from the pogonion to each masseter insertion."""
    rows = np.arange(12 * 64).reshape(12, 64)
    # The front meridian goes under the jaw before turning onto the chin.
    # Give the submental plane a distinct rising tangent towards the throat.
    depth = (
        [36, 35, 35, 37, 45, 59, 74, 85, 93, 98, 100, 99]
        if female
        else [36, 36, 36, 39, 48, 63, 78, 90, 99, 104, 105, 103]
    )
    below_eye = (
        [0, 143, 124, 109, 100, 100, 105, 107, 104, 99, 93, 86]
        if female
        else [0, 152, 134, 115, 106, 106, 111, 114, 111, 105, 98, 91]
    )
    # Rows 5 and 6 turn onto the side of the face. Their radii differ
    # more than the following rows so the gonial break casts a shadow.
    width = (
        [0, -1, -3, -4.4, -4.5, -3.1, -0.6, 1.1, 1.2, 0.5, -0.2, -0.3]
        if female
        else [0, -1, -3.5, -5.4, -5.8, -4.2, -0.3, 2.6, 3.6, 3.8, 3.2, 2.1]
    )
    theta = np.arange(64) * (np.pi / 32)
    face = -np.cos(theta)
    side = -np.sin(theta)
    front = ramp(-0.44, 0.82, face)
    for i, ids in enumerate(rows[1:], 1):
        x, y, z = p[ids].T.copy()
        pad = ramp(-0.41, 0.06, face)
        cone = ramp(0.95, 0.13, abs(side))
        # Preserve the upsweep at the angle. The anterior edge is lower
        # and squarer on the masculine jaw, softer on the tapered one.
        p[ids, 1] += (eye_y - below_eye[i] - y[32]) * front
        p[ids, 1] += (2.1 if female else 1.2) * pad * side**2 * bell(i, 7.5, 2.35)
        p[ids, 2] += (depth[i] - z[32]) * front * (0.52 + 0.48 * cone)
        p[ids, 0] += width[i] * side * pad
        p[ids, 0] += (0.018 if female else 0.082) * x * cone * front * bell(i, 8.35, 2.2)
    # Turn the lower border upwards behind the chin. Continue up the
    # ramus and into the neck to keep the shelf from ending in a ledge.
    x, y, z = p.T.copy()
    a = abs(x)
    t = eye_y - y
    skin = (h["g_SkinShell"] > 0) & (h["g_Vermilion"] == 0) & (h["g_NeckSeam"] == 0)
    cheek = ramp(14, 46, a) * ramp(-53, -8, z) * skin * ramp(30, 62, t)
    bend = bell(t, 96 if female else 102, 35) * ramp(149, 124, t)
    slope = ramp(98, 9, z) * (10.7 if female else 13.1) + bell(z, 79, 25) * (5 if female else 4)
    p[:, 1] += slope * cheek * bend
    p[:, 0] -= np.sign(x) * (2.36 if female else 3.27) * cheek * bell(t, 100, 13)
    p[:, 2] -= bell(t, 105, 12) * bell(a, 37, 15) * ramp(48, 85, z) * skin * 3.1
    # Resolve the angle over several adjacent contour loops, leaving
    # the anterior mental pad and the lip insertions alone.
    fair = ramp(15, 49, a) * bell(t, 99, 29) * ramp(-38, 1, z) * skin * ramp(37, 57, t)
    relax(p, h, 0.48 * fair, 4)


def pinna(p, h, female, eye_y, side, sign):
    """Roll the helix around a forward-facing bowl and a soft attached lobe."""
    ids = np.flatnonzero(h["g_Pinnea" + side])
    rings = ids[:-1].reshape(6, 30)
    # The temporal opening ends above the lobule. Lower the adjacent
    # mastoid surface gradually so the return to the cheek never folds
    # back up under the ear. Keep the gonial angle and scalp untouched.
    x, y, z = p.T.copy()
    shell = (h["g_SkinShell"] > 0) & (h["g_Pinnea" + side] == 0)
    below = eye_y - y
    pad = shell * ramp(47, 64, sign * x) * bell(z, 4.0, 22.5)
    pad *= ramp(9, 29, below) * ramp(73, 36, below)
    p[:, 1] -= (11.8 if female else 12.6) * pad
    p[:, 0] -= sign * 1.72 * pad
    # Obtain the actual matching edges across the rectangular cut in the
    # cheek. The ear has 30 sectors, with fewer samples under the lobe.
    loop = h["loops"]
    nxt = np.arange(len(loop)) + 1
    nxt[np.cumsum(h["sizes"]) - 1] -= h["sizes"]
    radial = np.isin(loop, rings[0]) & ~np.isin(loop[nxt], ids)
    border = loop[nxt[radial]][np.argsort(loop[radial])]
    a = np.arange(30)
    phi = (a - 0.07) * np.pi / 15
    down, front = np.sin(phi), np.cos(phi)
    # The original rectangular grid turns a round fold into a sharp
    # corner. Fit concentric ovals inside the fixed perimeter.
    layers = np.array([0.84, 0.69, 0.54, 0.37, 0.185])[:, None]
    oval = np.column_stack((-sign * 22 * front, np.where(down < 0, 92, 81) * down))
    local = np.zeros((len(p), 2))
    local[rings[1:]] = layers[..., None] * oval
    inside = np.isin(loop, rings[1:])
    center = h["uv"][loop == ids[-1]][0]
    h["uv"][inside] = center + local[loop[inside]] / 1024

    lobe = bell(a, 7.3, 3.55)
    upper = np.maximum(0, -down)
    back = (1 - front) * 0.5
    root = bell(np.minimum(abs(a - 0.85), 30 - abs(a - 0.85)), 0.0, 1.46)
    height = 30.5 if female else 32.2
    radius = 19.15 if female else 20.5
    y0, z0 = eye_y - (11.3 if female else 12.6), -2.3
    base = 75.5 if female else 81.3
    # More breadth above the cymba, less below the intertragic notch.
    rim_y = -height * down + 0.82 * back - 0.91 * lobe
    rim_y += 1.88 * bell(a, 19.9, 1.81) + 0.36 * bell(a, 23.3, 2.4) - 1.02 * bell(a, 26, 1.74)
    rim_z = radius * (front * (1 + 0.17 * upper**2 - 0.26 * lobe) + 0.19 * down)
    rim_z += 2.75 * lobe - 1.4 * root
    rim_y -= 2.14 * bell(a, 7.2, 1.83)
    flare = 0.85 * bell(a, 10.1, 2.73) + 0.81 * bell(a, 19.55, 2.16)
    for i in range(1, 6):
        gain = (0, 1, 0.865, 0.722, 0.535, 0.28)[i]
        dz = rim_z * gain
        dy = rim_y * gain
        # The antihelix is a short arc above and behind the concha. Let
        # it run out before the tragus, leaving an uninterrupted floor.
        cartilage = (0, 0.94, 4.26, -1.49, 3.85, -2.06)[i]
        plane = 6.07 - 0.39 * dz - 1.54 * down * gain
        dx = plane + cartilage * ramp(0.98, -0.16, front)
        dx += (0, 1.71, 5.44, 5.36, 0.54, -1.56)[i] * root
        dz -= (0, 0, 0.21, 1.25, 0.72, 0.0)[i] * root
        dx += (0, 3.02, 5.43, 1.44, 1.45, 0.0)[i] * bell(a, 25.3, 2.75)
        dz += (0, 0, 0, 0.3, 1.72, 0.77)[i] * bell(a, 14.5, 3.4)
        bulb = (0, 2.74, 5.95, 6.68, 5.41, 4.26)[i] - 0.23 * (dz - 3)
        dx += (bulb - dx) * lobe
        dx += flare * gain
        p[rings[i]] = np.column_stack((sign * (base + dx), y0 + dy, z0 + dz))
    p[ids[-1]] = (sign * (base + 1.42), y0 - 2.4, z0 + 1.22)
    # Round off the superior anterior corner of the temporal cut. Its
    # original long diagonal would cut through the new, broader helix.
    superior = ramp(20, 22, a)
    p[border, 1] += 3.6 * superior * bell(a, 22.6, 1.95)
    p[border, 2] -= 6.0 * superior * bell(a, 23.7, 1.8)
    # Ease the lower attachment down the last two millimetres.
    p[border, 1] -= 2.27 * bell(a, 7.04, 1.22)
    # Blend the first return with the surrounding skin and tuck the
    # back under the rolled edge. Keep the conchal relief separate.
    blend = (0.57 - 0.22 * back)[:, None]
    p[rings[0]] = p[border] + blend * (p[rings[1]] - p[border])
    p[rings[0], 1] -= 3.72 * bell(a, 20.2, 2.45)
    attachment = np.zeros(len(p))
    attachment[border] = 0.66 * lobe
    attachment[rings[0]] = 0.43 + 0.32 * lobe
    attachment[rings[1]] = 0.17 + 0.34 * lobe + 0.12 * upper
    attachment[rings[2]] = 0.1 + 0.21 * lobe + 0.12 * upper
    attachment[rings[3]] = 0.052 + 0.11 * upper
    attachment[rings[4]] = 0.075 + 0.11 * upper
    attachment[rings[5]] = 0.21
    relax(p, h, attachment, 3)


def periorbital(p, h, rig, figure, side, sign):
    """Differentiate the lid plate, crease, lower roll and canthus."""
    center = eye_center(rig, figure, side)
    start = np.flatnonzero(h["g_Lash" + side])[0]
    ids = start + np.arange(192).reshape(6, 32)
    angle = np.arange(32) * np.pi / 16
    up = np.maximum(-np.sin(angle), 0.0)
    down = np.maximum(np.sin(angle), 0.0)
    opening = (0.60 if figure.female else 0.18) * up * (1 + 0.28 * np.cos(angle))
    opening = np.array([1, 1, 0.96, 0.8, 0.42, 0.08])[:, None] * opening
    p[ids, 1] += opening
    for ring, ix in enumerate(ids):
        # Rims move away from the sphere, with no change in the depth of
        # the closure itself. Recede rapidly into the supratarsal sulcus.
        thickness = (0, 0.68, 1.1, -1.9, -0.2, 1.68)[ring]
        p[ix, 2] += thickness * up + (0, 0.72, 0.9, 0.53, 0.8, 0.95)[ring] * down
        p[ix, 1] += (0, 0.24, 0.47, 0.80, 0.58, 0.05)[ring] * up
        p[ix, 1] -= (0, 0.12, 0.33, 0.58, 0.77, 0.64)[ring] * down
        # The pink medial pad is a soft volume continuous with both rims.
        pad = bell(np.minimum(np.arange(32), 32 - np.arange(32)), 0.0, 1.56)
        p[ix, 2] += pad * (0.04, 0.65, 0.31, -0.3, -0.2, 0.0)[ring]
    # Relaxed closure follows a descending arc, without moving the
    # commissures. Continue into the crease with progressively less pull.
    key = h["k_eyeBlink" + side]
    q = key[ids] / figure.scale - center
    x = sign * q[0, :, 0]
    t = (x - x[0]) / (x[16] - x[0])
    boundary = q[0, 0, 1] * (1 - t) + q[0, 16, 1] * t - 2.65 * (4 * t * (1 - t))
    dy = boundary - (q[0, :, 1] + q[0, (-np.arange(32)) % 32, 1]) * 0.5
    blend = np.array([1, 0.98, 0.9, 0.72, 0.38, 0.08])[:, None]
    key[ids, 1] += (dy * blend - opening) * figure.scale
    # The extra clearance also covers linear interpolation at half blink.
    key[ids, 2] += (0.12 * blend * (up + down)) * figure.scale
    # Lift the tear line with the cheek. Both contact arcs get the
    # same lift, allowing the lids to close fully during a smile.
    squint = h["k_cheekSquint" + side]
    outer = 0.5 * (1 - np.cos(angle))
    arc = (up + down) * (0.79 + 0.48 * outer)
    squint[ids, 1] += (2.62 * arc + 1.1 * outer**2) * blend * figure.scale
    squint[ids, 2] += (1.02 * arc + 0.57 * outer**2) * blend * figure.scale


def facial_planes(p, h, female, eye_y):
    """Malar shelf, superciliary arch, bridge, nasal wings and philtrum."""
    x, y, z = p.T.copy()
    a, sign, ey = abs(x), np.sign(x), y - eye_y
    lip_y = y[h["g_UpperContact"] > 0].mean()
    me = y - lip_y
    face = (h["g_SkinShell"] > 0) & (h["g_Vermilion"] == 0)
    for side in ("Left", "Right"):
        start = np.flatnonzero(h["g_Lash" + side])[0]
        face[start : start + 96] = False
    front = ramp(16, 76, z) * face
    high = bell(ey, -19 + 0.25 * (a - 44), 11) * bell(a, 51, 22) * front
    cheek = bell(ey, -29, 17) * bell(a, 46, 19) * front
    hollow = bell(me, 8 + 0.51 * (a - 44), 17) * bell(a, 51, 17) * front
    ridge = bell(ey, 19.1 + 1.37 * bell(a, 39, 11), 7.6) * bell(a, 33, 28) * front
    temple = ramp(24, 63, a) * bell(ey, 13, 19) * ramp(-3, 41, z) * face
    p[:, 0] += sign * ((1.26 if female else 2.05) * high - 1.63 * temple - 1.3 * hollow)
    p[:, 2] += (1.07 if female else 1.72) * high + 1.43 * cheek - (1.12 if female else 2.54) * hollow
    p[:, 2] += (1.32 if female else 2.65) * ridge - 1.56 * temple
    p[:, 1] += 1.85 * ridge
    p[:, 1] += (2.0 if female else 2.49) * bell(ey, 20, 12) * front * ramp(69, 43, a)
    # Widen the bony dorsum with parallel side planes, roll the alar
    # cartilage and keep the nostril rim ahead of its recessed floor.
    bridge = front * bell(ey, -15, 20.5) * ramp(17.6, 6.2, a)
    ala = bell(a, 15.5, 4.7) * bell(me, 29.0, 7.1) * front
    wing = bell(a, 20, 3.9) * bell(me, 29.5, 9.2) * front
    p[:, 0] += 0.205 * x * bridge + sign * (1.18 * ala + 0.75 * wing)
    p[:, 2] += (1.75 * bell(a, 6.1, 3.7) - 1.0) * bridge + 1.3 * ala - 1.03 * wing
    p[:, 2] -= 1.1 * bell(me, 27.75, 3.0) * bell(a, 10.4, 2.8) * front
    pillars = bell(a, 4.6 + 0.065 * (19 - me), 2.5) * bell(me, 17, 6.2)
    p[:, 2] += (1.17 * pillars - 0.83 * bell(a, 0, 3.8) * bell(me, 17, 5.6)) * front


def oral_loops(h):
    """Five cutaneous bands and the eight buccal returns in source order."""
    first = np.flatnonzero(h["g_Vermilion"])[0]
    return first + np.arange(13 * 44).reshape(13, 44)


def lip_contour(h, p, female):
    ids = oral_loops(h)
    x, y, z = p.T.copy()
    center = np.mean(y[ids[0, [11, 33]]])
    me = y - center
    a = abs(x)
    skin = (h["g_SkinShell"] + h["g_MouthCavity"]) > 0
    # Carry the corners, buccal lining and cheek together. Keep the seal
    # just inside the pupil line with a soft pad at each end.
    pad = ramp(63, 26, a) * ramp(28, 8, abs(me)) * ramp(47, 76, z) * skin
    p[:, 0] += (0.089 if female else 0.086) * x * pad
    p[:, 1] += 1.72 * ramp(14, 28, a) * pad
    dimple = bell(a, 25.0, 4.8) * bell(me, 0, 4.8)
    p[:, 2] += 0.68 * dimple * pad
    # Specify the common contact arc once. This keeps the two lips touching
    # when the Cupid's bow is proud and the corners rise above the center.
    ang = np.arange(44) * np.pi / 22
    upper = np.sin(ang) < 0
    envelope = abs(np.sin(ang)) ** 1.16
    t = np.abs(np.cos(ang))
    corner = ramp(0.78, 0.99, t)
    paired = (-np.arange(44)) % 44
    bow = bell((a[ids[0]] + a[ids[0, paired]]) * 0.5, 6.25, 4.4)
    seam = center - 0.49 * (1 - t) + 0.58 * bow - 0.41 * bell(t, 0.64, 0.25) + 0.68 * t**4
    seal = p[ids[0], 1]
    mid = (seal + seal[paired]) * 0.5
    shift = seam - mid
    # Lip thickness along a section from the wet line over the tubercles
    # to the white roll. The lower vermilion turns under at the labial fold.
    top = (0, 1.48, 4.97, 7.96, 11.5) if female else (0, 1.44, 4.63, 7.68, 11.7)
    bottom = (0, 1.8, 5.9, 9.33, 13.3) if female else (0, 1.68, 5.21, 8.44, 13.0)
    for i, ring in enumerate(ids[:5]):
        lift = (0, 0.13, 0.81, 1.32, 0.61)[i] * bow
        uy = top[i] + lift + 0.61 * bell(t, 0.51, 0.24)
        ly = bottom[i] + 0.56 * bell(t, 0.345, 0.23)
        target = np.where(upper, uy, -ly) * envelope
        if i == 0:
            # Pair the wet edges on a common arc, leaving several
            # float32 steps in height between the two distinct surfaces.
            p[ring] = (p[ring] + p[ring[paired]]) * 0.5
            p[ring, 1] = seam
            p[ring[1:22], 1] -= HALF_SEAL_MM
            p[ring[23:], 1] += HALF_SEAL_MM
        else:
            # Keep the lip corners connected to the cheek without
            # compressing the last two loops under the corners.
            fraction = ramp(0.0, 0.47, envelope) * (1 if i < 4 else 0.42)
            p[ring, 1] += (seam + target - p[ring, 1]) * fraction + (1 - fraction) * shift * (1 - i / 5)
            # Round the last few sections onto the shared commissure.
            # Both banks of the first roll have to straddle the contact
            # tangent even as the jaw translates laterally.
            end = seam + np.where(upper, uy, -ly) * abs(np.sin(ang)) ** 0.93
            p[ring, 1] += (end - p[ring, 1]) * corner * (0, 0.96, 0.76, 0.38, 0.1)[i]
        bulge = (0, 0.64, 1.05, 0.72, 0.12)[i]
        roll = np.where(upper, 0.75 + 0.88 * bow, 2.35 + 0.54 * bell(t, 0.39, 0.27))
        p[ring, 2] += bulge * roll * envelope * (1.12 if female else 1)
        if not female:
            central = bell(t, 0, 0.41) * upper
            p[ring, 1] += (0, 0.06, 0.38, 0.56, 0.24)[i] * central
            p[ring, 2] += (0, 0.16, 0.63, 0.57, 0.13)[i] * central
    # Bring the wet line forward between the two rolls. A deep V here
    # casts a black shadow even when the opposing edges touch. Blend
    # the return back into the mouth without changing either dental arch.
    contact = 0.78 + 3 * (1 - t**3) + 0.22 * bow + 0.36 * bell(t, 0.73, 0.18)
    for i, gain in ((0, 1), (1, 0.29 + 0.67 * corner), (2, 0.44 * corner), (5, 0.65), (6, 0.16)):
        p[ids[i], 2] += gain * contact
    p[ids[0], 2] += 0.59 * bell(t, 0.884, 0.124)
    for ring, gain in zip(ids[5:8], (0.93, 0.47, 0.12), strict=True):
        p[ring, 1] += gain * shift
    # Recess the labiomental crease between the lip and the chin boss.
    p[ids[4, :23], 2] += (1.56 if female else 0.24) * envelope[:23]
    # Fair the transition from the enlarged modiolus into the mobile
    # buccinator, retaining enough cheek surface for lateral mouth travel.
    fade = bell(a, 33, 8.0) * bell(me, 0, 8.4) * ramp(62, 81, z)
    fade *= h["g_SkinShell"] > 0
    fade[ids[:3]] = 0
    relax(p, h, 0.42 * fade, 3)


def dentition(h, p, female):
    """Continuous parabolic enamel arches with rounded incisal scallops."""
    for name, upper in (("MaxillaryArch", True), ("MandibularArch", False)):
        ix = np.flatnonzero(h["g_" + name])
        rows = ix[:184].reshape(8, 23)
        # The shell has eight radial stations plus two end caps. Keep it
        # watertight while rounding the front of each incisor individually.
        t = (np.arange(23) - 11) / 11
        target = (91.4 if female else 94.22) - (0 if upper else 3.62)
        width = (19.7 if upper else 18.04) * (0.98 if female else 1)
        xx = t * width
        gaps = np.minimum.reduce([abs(t * 11 - i) for i in (-8, -4, 0, 4, 8)])
        groove = bell(gaps, 0, 0.59)
        contour = 0.51 * groove + 1.35 * t**2 + 0.47 * bell(abs(t), 0.55, 0.17)
        # An overbite leaves the opposing arch clear at rest, and
        # exposes the high points of the central pair on slight parting.
        edge = p[rows[0, 11], 1] + (-0.9 if upper else -0.57)
        for row, dy, dz, weight in zip(
            rows,
            [0, 1.14, 4.95, 7.35, 8.36, 6.79, 1.23, 0.15],
            [1.0, 0.21, 0, 0.68, 2.39, 4.17, 3.69, 2.47],
            [1.0, 0.95, 0.69, 0.4, 0.22, 0.23, 0.65, 0.95],
            strict=True,
        ):
            p[row, 0] = xx
            p[row, 1] = edge + (dy + contour * weight) * (1 if upper else -1)
            p[row, 2] = target - 0.028 * xx**2 - dz - 0.65 * weight * groove
        for cap in ix[-2:]:
            p[cap] = p[rows[:, 0 if p[cap, 0] < 0 else -1]].mean(0)


def finish_planes(h, figure, rig):
    if figure.legacy:
        return
    original = h["v"] / figure.scale
    p = original.copy()
    eye_y = eye_center(rig, figure, "Left")[1]
    x, y, z = original.T
    # Fair only the occiput, neck and jaw transitions. Rest corrections
    # below preserve the exact 64 points shared by the two primitives.
    shell = (h["g_SkinShell"] > 0) & (h["g_NeckSeam"] == 0) & (h["g_Vermilion"] == 0)
    jaw = ramp(13, 51, abs(x)) * bell(y, eye_y - 85, 24) * ramp(-51, 17, z)
    relax(p, h, shell * (0.28 * jaw + 0.16 * ramp(-12, -55, z) * bell(y, eye_y - 37, 37)), 4)
    mandible(p, h, figure.female, eye_y)
    facial_planes(p, h, figure.female, eye_y)
    for side, sign in (("Left", 1), ("Right", -1)):
        pinna(p, h, figure.female, eye_y, side, sign)
        periorbital(p, h, rig, figure, side, sign)
    # The shorter vault needs a correspondingly narrower parietal arc.
    # Carry the whole ear with the temple so the root cannot detach.
    x, y, z = p.T.copy()
    temple = ramp(59, 82, abs(x)) * ramp(eye_y - 76, eye_y - 33, y)
    p[:, 0] -= np.sign(x) * (3.18 if figure.female else 5.63) * temple
    lip_contour(h, p, figure.female)
    dentition(h, p, figure.female)
    shift = (p - original) * figure.scale
    shift[h["g_NeckSeam"] > 0] = 0
    for key in h:
        if key == "v" or key.startswith("k_"):
            h[key] += shift


def expressions(h, figure):
    """Open the oral window, and continue a smile into the malar pads."""
    scale = figure.scale
    v = h["v"] / scale
    x, y, z = v.T
    a = abs(x)
    ids = oral_loops(h)
    me = y - np.mean(y[ids[0, [11, 33]]])
    # The upper lip lifts separately. Never slide the maxillary arch to
    # meet it. Increase the opening by rotating the lower lip, lining,
    # mandible and mental pad together. Keep the nose and temples still.
    jaw = (h["k_jawOpen"] - h["v"]) / scale
    jaw[:, 1] *= np.where(jaw[:, 1] > 0, 2.34, 1.25)
    jaw[:, 2] *= 1.12
    # The mentalis pulls the lower lip past the incisal edge. Use the
    # rigid mandibular drop for the arch, leaving a narrow line of enamel.
    jaw[h["g_MandibularArch"] > 0, 1] *= 0.84
    # The floor of the mouth hangs from the hyoid. Its central section
    # travels less than the incisors in combined jaw and pucker poses.
    floor = bell(z, 48, 16) * ramp(-4, -14, me) * (h["g_MouthCavity"] > 0)
    jaw[:, 1] += 4.6 * floor
    h["k_tongueOut"][:, 1] += 2.86 * scale * floor
    tongue = h["g_Tongue"] > 0
    # The tongue rests behind the mandibular incisors. Its dorsum rises
    # slightly towards the tip as the lower arch descends during speech.
    tip = ramp(30, 71, z[tongue])
    jaw[tongue, 0] += x[tongue] * 0.13 * tip
    jaw[tongue, 2] += (12.47 if figure.female else 13.18) * tip
    jaw[tongue, 1] += (4.1 + 1.51 * bell(z[tongue], 62, 8) - 1.34 * bell(x[tongue], 0, 3.2)) * tip
    # The soft palate arches above the tongue root. The lateral folds
    # turn towards the incisors as the mandibular arch descends.
    palate = ramp(-8, 2, me) * ramp(55, 29, z) * (h["g_MouthCavity"] > 0)
    jaw[:, 2] += (4.27 + 4.53 * bell(a, 16, 7)) * palate
    h["k_jawOpen"] = h["v"] + jaw * scale
    # Translate the commissure and cheek as a soft, broad insertion.
    # Carry the two wet edges apart by a few millimetres at the center,
    # allowing the front incisors to appear in a bilateral smile.
    front = ramp(38, 80, z) * ramp(53, 28, me) * ramp(-34, -10, me)
    front *= (h["g_SkinShell"] + h["g_MouthCavity"]) > 0
    angle = np.arange(44) * np.pi / 22
    part = np.maximum(0, np.abs(np.sin(angle)) - 0.21) ** 1.26
    reveal = part * np.where(np.sin(angle) < 0, 4.94, -1.38)
    for side, sign in (("Left", 1), ("Right", -1)):
        key = "k_mouthSmile" + side
        d = (h[key] - h["v"]) / scale
        sector = ramp(-13, 13, sign * x)
        cheek = bell(a, 39, 18.5) * bell(me, 15, 18) * front * sector
        corner = bell(a, 29, 10) * bell(me, 2.7, 10) * front * sector
        groove = bell(a, 32 - 0.47 * me, 3.8) * bell(me, 15, 11) * front * sector
        d[:, 1] *= np.where(d[:, 1] < 0, 0.19, 0.75)
        d[:, 0] *= 0.88
        d[:, 1] += 4.72 * cheek + 1.15 * corner
        d[:, 0] += sign * (0.82 * cheek + 0.18 * corner)
        d[:, 2] += 3.47 * cheek - 1.48 * groove - 2.11 * corner
        for ring, gain in zip(ids[:8], (1, 1.01, 0.97, 0.76, 0.39, 0.95, 0.58, 0.22), strict=True):
            d[ring, 1] += gain * reveal * sector[ring]
        h[key] = h["v"] + d * scale
    # Transport paired contacts together when the source key keeps the
    # mouth sealed. The facial fit can otherwise turn tiny differences
    # in the original contact coordinates into a crossed lip on close.
    # Preserve the independent depth of the two rolls.
    top, bottom = ids[0, 23:][::-1], ids[0, 1:22]
    for name, key in h.items():
        if not name.startswith("k_"):
            continue
        delta = (key[top] - h["v"][top]) - (key[bottom] - h["v"][bottom])
        closed = np.abs(delta).max(0) < 0.02 * scale
        correction = 0.5 * delta * closed
        key[top] -= correction
        key[bottom] += correction
