"""Proportion and facial sculpt families in the canonical bind frame.

Displacements are authored once on the editable cage. The runtime tiers
sample the surviving source vertices and duplicate precisely at UV splits.
"""

import numpy as np
from anatomy import axes, bell, ramp, relax
from avatar_rig_kit.trait_basis import (
    ALL_SOCKETS,
    MODULAR_TRAIT_NAMES,
    SOCKETS,
    TRAIT_NAMES,
    Trait,
    TraitBasis,
    assert_welded_seam,
    encode_trait_basis,
    read_trait_basis,
)
from landmarks import anchor_ids


def body_fields(figure, body):
    x, y, z = (body["v"] / figure.scale).T
    a, sign = abs(x), np.sign(x)
    f = figure.female
    # Local coordinates in the arm, trunk and leg. Blend over the
    # insertions, preserving the root of each fold and the inner thigh.
    sh = figure.shoulder
    small = 0.86 if f else 1.0
    root = sh[0]
    wrist = figure.wrist
    station = (a - root) / (wrist - root)
    collar = 1 - ramp(1403, 1475, y) * ramp(152, 56, a)
    collar *= ramp(1481 if not f else 1490, 1469, y) + ramp(115, 185, a) * ramp(
        1469, 1481 if not f else 1490, y
    )
    axilla = ramp(root - 54, root + 41, a) * ramp(1170, 1290, y)
    chest = bell(y, 1266, 147) * ramp(root + 110, root - 21, a)
    arm = axilla * ramp(0.98, 0.74, station)
    side = ramp(0, root * 0.77, a)
    bicep = bell(station, 0.31, 0.184)
    strength = 0.104 + 0.070 * bicep + 0.052 * bell(station, 0.71, 0.136)
    # Bring the centre of the growing biceps outward when the arm hangs.
    # A symmetric offset alone would use up the clearance to the lat.
    arm_y = (y - sh[1] + 70 * ramp(0.06, 0.24, station) * ramp(0.72, 0.43, station)) * strength * arm
    if not figure.legacy:
        # The shoulder fan already compresses the proximal arm in idle.
        # Ease the centre shift in under the deltoid, then limit the
        # radial change in both directions without closing the axilla.
        upper = ramp(0.0, 0.12, station) * ramp(0.52, 0.28, station)
        arm_y += 2.75 * bell(station, 0.115, 0.078) * upper * arm
        reduction = upper * (strength - (0.045 if f else 0.066))
        arm_y -= (y - sh[1]) * reduction * arm
        strength -= reduction
    arm_z = (z - sh[2]) * strength * arm * (0.54 + 0.46 * ramp(0.13, 0.34, station))
    width = 0.86 * bell(y, 1379, 161) + 0.26 * bell(y, 1095, 113)
    broad = (18.0 if f else 21.0) * side * width * ramp(0.53, 0.09, station)
    thorax = z * (0.103 * chest + 0.043 * bell(y, 1095, 114))
    front = ramp(0, 79, z)
    stomach = bell(y, 1112, 164) * ramp(202, 139, a)
    pec = (8 if f else 12) * front * chest * bell(a, 75, 72)
    shoulder = ramp(1230, 1415, y) * ramp(0.39, 0.01, station) * ramp(24, 135, a)
    # Volume follows the changing centre of each leg. Keep the sole
    # and metatarsals, all finger joints, and the seam invariant.
    leg_x = np.interp(y, [150, 322, 523, 746, 902], [153, 141, 121, 105, 92])
    if f:
        leg_x += np.interp(y, [150, 530, 884], [4, 2, 7])
    leg_z = np.interp(y, [150, 319, 525, 785, 906], [-48, -37, 6, 0, -7])
    thigh = bell(y, 750, 129)
    calf = bell(y, 340, 122)
    hip = bell(y, 928, 122)
    fullness = (0.105 * thigh + 0.116 * calf + 0.025 * bell(y, 554, 104)) * ramp(205, 267, y)
    leg_width = (a - leg_x) * fullness * ramp(2, 55, a)
    leg_depth = (z - leg_z) * fullness
    hip_pad = hip * ramp(4, 163, a)
    buttock = hip * ramp(15, -98, z)
    neck = body["g_NeckSeam"].astype(bool)
    stop = (y < 173) | (a > wrist - 30) | neck
    out = {}

    def add(key, dx, dy, dz):
        delta = np.column_stack((sign * dx, dy, dz)) * collar[:, None]
        delta[stop | (np.linalg.norm(delta, axis=1) < 0.012)] = 0.0
        out[key] = {"Body": delta * figure.scale}

    posture = bell(y, 1328, 203) * ramp(980, 1250, y) * ramp(0.78, 0.02, station)
    bend = -(2.8 + 0.8 * front) * posture
    sway = 7.9 * posture - 4.2 * bell(y, 997, 134)
    if figure.legacy:
        add("muscle", leg_width + 0.31 * broad, arm_y + 1.74 * shoulder, arm_z + leg_depth + 0.48 * pec)
        add(
            "weight",
            7.5 * side * stomach + 3.94 * hip_pad,
            0.18 * arm_y,
            13.3 * front * stomach + 0.25 * arm_z - 4.75 * buttock,
        )
        add("shoulderVolume", 0.46 * broad, 4.8 * shoulder, 0.22 * arm_z)
        add("hipVolume", 12 * hip_pad, -1.3 * buttock, 0.085 * hip * z)
        add("chestBuild", 0.16 * broad, 0.97 * shoulder, 0.72 * thorax + 0.65 * pec)
        add("agePosture", -1.3 * shoulder, bend, sway)
    else:
        add(
            "build",
            broad + 9.6 * hip_pad + leg_width,
            arm_y + 5.3 * shoulder * small,
            thorax + arm_z + leg_depth - 9.45 * buttock + 0.46 * pec,
        )
        add("age", -1.7 * shoulder, bend - 0.82 * leg_width * thigh, sway + 2.8 * stomach * front)
        # At the acromion most of the volume change belongs below the
        # bony shelf. Ease the surface displacement into the clavicle
        # before the narrower neck rings, retaining the deltoid mass.
        apex = ramp(1290, 1450, y) * ramp(root + 34, root - 42, a)
        out["build"]["Body"] *= (1 - 0.83 * apex)[:, None]
        out["age"]["Body"] *= (1 - 0.78 * apex)[:, None]
    return out


def face_fields(figure, rig, head):
    """Shape planes around rigid orbit, occlusion and skull constraints."""
    scale = figure.scale
    v = head["v"] / scale
    joints = {name: q / scale for name, q in zip(rig["names"], rig["positions"], strict=True)}
    x = v[:, 0] - joints["head"][0]
    a, sign = abs(x), np.sign(x)
    y, z = v[:, 1], v[:, 2]

    eye_y = joints["leftEye"][1]
    contact = (head["g_UpperContact"] + head["g_LowerContact"]) > 0
    mouth_y = y[contact & (a < 0.1)].mean()
    me = y - mouth_y
    ey = y - eye_y
    front = ramp(-27, 53, z)
    bone = ramp(-65, -13, z)
    lower = ramp(-12, -43, me) * ramp(-75, -31, me)
    cheek = bell(a, 43, 18) * bell(me, 30, 20) * ramp(17, 36, a) * front
    hollow = bell(a, 49, 14) * bell(me, 9, 17) * ramp(19, 42, a) * front
    jaw = ramp(-7, -29, me) * ramp(-56, -32, me) * ramp(16, 43, a) * bone
    chin = ramp(-12, -37, me) * ramp(44, 23, a) * ramp(37, 75, z)
    lip = bell(me + 2.5 * (np.minimum(1, a / 21) ** 2), 0, 10) * ramp(28, 15, a) * ramp(67, 86, z)
    wing = bell(a, 14, 8) * bell(me, 28, 8) * ramp(79, 94, z)
    dorsum = ramp(83, 99, z) * ramp(21, 7, a) * ramp(17, 36, me) * ramp(10, -11, ey)
    nose_tip = bell(me, 34, 10) * bell(a, 0, 11) * ramp(86, 102, z)
    bridge = ramp(27, 10, a) * ramp(78, 93, z) * bell(ey, -12, 24)
    brow = ramp(6, 20, a) * ramp(64, 47, a) * ramp(27, 69, z) * bell(ey, 20, 11)
    brow_arch = bell(a, 38.5, 14) * brow
    canthus = bell(a, 50, 10) * bell(ey, 3, 14) * front
    temple = bell(a, 64, 13) * bell(ey, -6, 32) * ramp(-25, 30, z)
    outer_eye = ramp(12, 31, a) * ramp(61, 43, a) * bell(ey, 13, 6) * front
    # Rigid translations are continued through the canthi and cavity
    # returns, then released over the bony rim. The blink shape remains
    # independent of IPD and orbit depth.
    left, right = joints["leftEye"], joints["rightEye"]
    orbits = []
    for key, center in (("Left", left), ("Right", right)):
        eye = np.linalg.norm((v - center) * [1.0, 1.12, 1.0], axis=1)
        shell = ramp(33, 21.65, eye / figure.eye_scale)
        # The first two concentric eyelid rings follow the globe.
        fixed = (head["g_Globe" + key] + head["g_Lash" + key] + head["g_Orbit" + key]) > 0
        shell[fixed] = 1
        orbits.append(shell)
    lining = (head["g_MouthCavity"] + head["g_Tongue"] + head["g__face_teeth"]) > 0
    contact_ring = contact
    vermilion = head["g_Vermilion"] > 0
    seam = head["g_NeckSeam"] > 0
    if "g_ScalpAnchor" in head:
        seam |= head["g_ScalpAnchor"] > 0
    skin = (head["g_SkinShell"] > 0) & (head["g_PinneaLeft"] + head["g_PinneaRight"] == 0)
    temporal = ramp(-13, 28, z)
    anchor = temporal + ramp(31, -14, ey) * (1 - temporal)
    if not figure.legacy:
        # Keep the pinna and its insertion together as the temple changes.
        tris = axes(head)
        ear = (head["g_PinneaLeft"] + head["g_PinneaRight"]) > 0
        seam[tris[ear[tris].any(1)]] = True
        insertion = ramp(47, 21, z) * ramp(-80, -42, ey) * ramp(33, 64, a)
        anchor *= 1 - insertion
        side_plane = ramp(20, 48, a) * ramp(28, -3, ey) * ramp(-60, 1, z)
        angle = ramp(-4, -31, me) * ramp(0, 29, a) * ramp(110, 64, z)
        soften = 0.68 * np.maximum(side_plane, angle) * skin
        # Redistribute the residual stretch between the stationary
        # insertion of the ear, the moving cheek and the oral seal.
        # Stop short of the lids, the chin pad and the lip loops.
        mobile = skin & ~seam & ~vermilion & ~lining
        cheek_band = ramp(29, 47, a) * ramp(-31, 16, z) * ramp(-5, -31, ey)
        buccal = 0.72 * cheek_band * ramp(-44, -14, me) * mobile
        cheek_pad = bell(a, 43, 16.4) * bell(me, 12, 15.5) * front * ramp(24, 39, a) * mobile
    oral_follow = ramp(46, 25, a) * ramp(26, 9, abs(me)) * ramp(44, 71, z)
    if not figure.legacy:
        # Keep the whole corner insertion and cheek lining together.
        # Release over the buccal surface before reaching the masseter.
        oral_follow = ramp(64, 39, a) * ramp(29, 12, abs(me)) * ramp(32, 64, z)
    oral_follow[vermilion | lining] = 1
    crest = ramp(55, 23, ey)
    floor = ramp(4, 33, y - y.min())
    out = {}

    def add(key, dx=0, dy=0, dz=0, orbit=(0, 0, 0), dental=(0, 0), lip_shape=False, fullness=0):
        d = np.column_stack((dx * sign + 0 * x, dy + 0 * x, dz + 0 * x))
        d *= (floor * crest)[:, None]
        if not figure.legacy and (key == "age" or key.startswith("faceArchetype_")):
            # Interpolate the displacement along the cheek and jaw,
            # without smoothing the sculpted planes of the rest surface.
            relax(d, head, soften, 7, rest=v)
        if lip_shape:
            # Displace both sides of the lip seal as one curved ribbon.
            # Continue the displacement into the first two inner loops.
            if not figure.legacy:
                lip_ids = np.flatnonzero(contact_ring)
                other = lip_ids[(-np.arange(44)) % 44]
                d[lip_ids] = 0.5 * (d[lip_ids] + d[other])
            seal = d[contact_ring]
            d[lining] = 0.0
            ids = np.flatnonzero(lining & (head["g_MouthCavity"] > 0))
            for i, gain in enumerate((0.93, 0.54, 0.12)):
                d[ids[i * 44 : (i + 1) * 44]] = seal * gain
            d[ids[132:]] = 0
        else:
            oral = np.array([0, *dental])
            d += (oral - d) * oral_follow[:, None]
            if fullness:
                # Sculpt the red lip, leaving the adjacent dental envelope
                # and the common sealed contact curve intact.
                loops = np.flatnonzero(vermilion).reshape(5, 44)
                t = -np.sin(np.arange(44) * np.pi / 22)
                swell = fullness * np.array([0.0, 0.35, 0.79, 1.0, 0.22])[:, None]
                d[loops, 1] += 1.64 * t * swell
                d[loops, 2] += 1.56 * abs(t) * swell
        if key == "age" and not figure.legacy:
            # Carry a narrow nasolabial fold past the broader cheek pad.
            # The fold terminates above the lip insertion. Its lateral
            # bank turns forward into the descended malar fat pad.
            arc = a - (37.7 - 0.53 * me)
            fold = bell(me, 19.3, 13.8) * ramp(3, 14, me) * front
            banks = 1.71 * bell(arc, 7.8, 5.5) - 2.84 * bell(arc, 0, 3.73)
            trough = bell(ey, -17.5 + 0.15 * (a - 33), 4.0) * bell(a, 36.5, 21)
            glabella = bell(ey, 24, 10.3) * bell(a, 6.1, 3.14)
            d[:, 2] += (banks * fold - (1.32 * trough + 1.54 * glabella) * front) * skin * ~vermilion
        for side, zone in zip((1, -1), orbits, strict=True):
            shift = np.array(orbit) * [side, 1, 1]
            d += (shift - d) * zone[:, None]
        if not figure.legacy:
            # Taper edits across the temporal and nuchal scalp boundary.
            d[skin] *= anchor[skin, None]
            # Fair the displacement after applying the rigid constraints.
            # This preserves the neutral planes even on the broadest face.
            if key == "faceArchetype_soft":
                d[:, 2] += 2.47 * cheek_pad
            if key in ("faceArchetype_soft", "faceArchetype_heroic", "faceArchetype_delicate"):
                relax(d, head, buccal, 12, rest=v)
        d[seam | (np.linalg.norm(d, axis=1) < 0.010)] = 0.0
        out[key] = {"Head": scale * d}

    # Keep the corners of the mouth quiet. Sculpt along the arc through
    # the commissures and cupid's bow instead of scaling the lower face.
    arc = me + 2.42 * np.minimum(1.0, (a / 20.2) ** 2)
    u = lip * ramp(16.4, 9.3, a)
    open_lip = arc * u * ramp(0.46, 3, abs(arc))
    if figure.legacy:
        add("jawWidth", 6.5 * jaw + 2.7 * chin * ramp(4, 24, a), dz=1.25 * lower * front)
        add("chinLength", dy=-6.42 * chin, dz=1.39 * chin, dental=(-0.52, 0.0))
        add("cheekFullness", 4.3 * cheek, -0.68 * hollow, 5.2 * cheek)
        add("noseBridge", dz=5.35 * dorsum + 1.04 * bridge)
        add("noseWidth", 0.235 * a * dorsum + 1.43 * wing)
        add("browHeight", dy=4.52 * brow, dz=-0.67 * brow)
        add("eyeTilt", dy=2.19 * canthus + 1.25 * brow_arch, dz=-0.34 * temple, orbit=(0.23, 0.65, 0))
        add("lipFullness", dy=0.19 * open_lip, dz=2.17 * u, lip_shape=True)
        return out
    # The silhouette is carried by the ascending ramus, the malar arch
    # and the mandibular border. Keep their centers independent so a
    # broad square face and a high diamond face cannot collapse to one
    # appearance when the same jaw slider is added to both.
    # Chin length changes should stop in front of the hyoid. Leave
    # clearance for the floor of the mouth in tongueOut and jawOpen.
    chin *= ramp(43, 80, z)
    ramus = bell(me, 6, 30) * ramp(19, 53, a) * ramp(-41, 0, z)
    bone_edge = ramp(10, 42, a) * bell(me, -17 + 0.56 * (a - 40), 23) * ramp(-29, 4, z)
    masseter = 0.53 * ramus + 0.52 * bone_edge
    malar = bell(a, 57, 23) * bell(ey, -22 + 0.24 * (a - 49), 16) * ramp(1, 38, z)
    pad = bell(a, 50, 26) * bell(me, 19, 26) * front * ramp(19, 42, a)
    sidewall = ramp(41, 67, a) * bell(ey, -26, 41) * ramp(-19, 24, z)
    cheek_cut = bell(me, 12 + 0.46 * (a - 47), 19.5) * ramp(20, 42, a) * ramp(-8, 37, z)
    notch = bell(ey, 16.8, 9.6) * bell(a, 31, 25) * ramp(38, 70, z)
    head_width = ramp(0.0, 30, a) * chin
    mature_line = bell(a, 34.7 - 0.53 * me, 4.2) * bell(me, 18.6, 12.0) * front
    jowl = bell(me, -10, 12) * bell(a, 40, 14) * front
    dorsum_width = bridge * a / 9.0
    wrinkle = bell(a, 7.0, 4.7) * bell(ey, 23, 9) * front
    arch = bell(ey, 27.0 - 0.003 * (a - 32) ** 2, 4.4) * bell(a, 31, 21) * front
    aged = 3.86 * notch - 1.38 * wrinkle - 1.67 * arch
    add(
        "age",
        4.37 * masseter - 4.05 * cheek_cut - 2.31 * sidewall + 2.32 * jowl + 1.95 * wing,
        -6.22 * jowl - 5.82 * pad - 3.97 * chin - 4.53 * brow_arch - 2.61 * nose_tip,
        aged - 2.37 * mature_line - 6.54 * cheek_cut + 3.78 * malar + 3.36 * chin + 2.45 * bridge,
        orbit=(-0.93, -1.42, -2.62),
        dental=(-2.13, -0.32),
        fullness=-0.81,
    )
    add(
        "faceArchetype_angular",
        3.42 * bone_edge - 5.13 * cheek_cut - 4.21 * sidewall + 2.76 * malar - 1.1 * dorsum_width,
        3.12 * malar - 7.54 * chin + 1.92 * bone_edge - 2.41 * brow + 1.62 * canthus,
        5.31 * chin - 5.47 * cheek_cut + 2.73 * notch + 3.21 * bridge + 2.12 * nose_tip,
        orbit=(-1.93, 1.36, -1.77),
        dental=(-2.51, 0.55),
        fullness=-0.67,
    )
    add(
        "faceArchetype_soft",
        5.45 * pad + 4.21 * sidewall + 2.12 * cheek_cut + 0.82 * masseter - 1.47 * dorsum_width,
        7.88 * chin + 1.83 * masseter - 3.01 * pad + 3.86 * brow - 1.2 * canthus + 3.33 * nose_tip,
        4.97 * pad + 1.89 * hollow - 2.42 * chin - 2.46 * notch - 3.18 * bridge,
        orbit=(2.08, -2.29, 1.47),
        dental=(2.23, 1.26),
        fullness=1.13,
    )
    add(
        "faceArchetype_sculpted",
        10.43 * malar - 6.28 * masseter - 2.82 * cheek_cut - 2.47 * temple + 1.79 * dorsum_width,
        3.79 * malar + 4.83 * brow_arch + 1.97 * canthus - 2.22 * chin + 0.9 * wing,
        5.88 * malar - 4.37 * cheek_cut + 3.34 * brow + 1.39 * bridge + 3.43 * chin,
        orbit=(3.22, 2.16, -1.79),
        dental=(0.86, 1.53),
        fullness=0.63,
    )
    add(
        "faceArchetype_heroic",
        9.42 * masseter + 6.86 * sidewall + 6.11 * head_width + 2.14 * dorsum_width + 1.58 * wing,
        -4.22 * chin - 2.53 * bone_edge - 2.42 * brow - 1.12 * nose_tip,
        6.03 * chin + 4.69 * notch + 2.56 * bridge + 3.2 * wing + 2.52 * pad,
        orbit=(2.61, -0.94, -1.25),
        dental=(-0.97, 1.48),
        fullness=0.12,
    )
    add(
        "faceArchetype_delicate",
        -8.86 * masseter
        - 4.34 * sidewall
        - 1.34 * pad
        - 3.24 * head_width
        - 1.69 * wing
        - 1.35 * dorsum_width,
        5.17 * chin + 4.37 * masseter + 2.25 * pad + 3.82 * brow_arch + 3.43 * nose_tip,
        -2.57 * chin - 2.23 * notch - 3.27 * dorsum + 1.2 * nose_tip + 1.52 * cheek,
        orbit=(-2.41, 1.02, 1.73),
        dental=(1.39, 0.17),
        fullness=0.46,
    )
    add(
        "eyeBrow_arched",
        dy=4.62 * brow_arch + 1.22 * brow + 0.67 * canthus,
        dz=0.84 * brow,
        orbit=(0.0, 0.55, 0.23),
    )
    add(
        "eyeBrow_hooded",
        dy=-2.78 * brow - 1.28 * outer_eye,
        dz=2.84 * brow + 1.83 * outer_eye,
        orbit=(0.0, -0.38, -0.62),
    )
    add(
        "eyeBrow_defined",
        -0.4 * brow,
        1.62 * canthus - 0.96 * brow,
        3.39 * brow + 0.83 * temple,
        orbit=(0.21, 0.0, -0.26),
    )
    add("nose_aquiline", -0.62 * wing, -1.55 * nose_tip, 4.63 * bridge + 2.04 * dorsum + 0.85 * nose_tip)
    add(
        "nose_button",
        -1.11 * wing - 0.083 * a * dorsum,
        2.84 * nose_tip,
        -2.67 * bridge - 3.46 * dorsum + 2.15 * nose_tip,
    )
    add("nose_broad", 0.187 * a * dorsum + 2.32 * wing, -0.36 * nose_tip, -1.68 * bridge + 0.98 * wing)
    add("jawChin_square", 4.75 * jaw + 0.148 * a * chin, -0.81 * jaw, 0.83 * chin, dental=(-0.35, 0.13))
    add("jawChin_tapered", -3.52 * jaw - 0.168 * a * chin, -1.36 * chin, 0.67 * chin, dental=(-0.32, -0.24))
    add(
        "jawChin_strong",
        1.83 * jaw + 0.084 * a * chin,
        -2.44 * chin,
        4.52 * chin + 1.38 * jaw,
        dental=(-0.39, 1.14),
    )
    add("lip_full", 0.60 * u * ramp(1, 12, a), 0.28 * open_lip, 2.57 * u, lip_shape=True)
    bow = bell(a, 6.5, 3.5) * ramp(1, 6, arc)
    edge = ramp(2.1, 5.41, abs(arc))
    add(
        "lip_defined",
        0.38 * u * ramp(1, 12, a),
        0.13 * open_lip + 1.27 * bow * u,
        (0.35 + 1.41 * edge + 0.95 * bow) * u,
        lip_shape=True,
    )
    add("lip_subtle", -0.52 * u * ramp(1, 12, a), -0.19 * open_lip, -1.52 * u, lip_shape=True)
    return out


def source_map(mesh, points):
    """Match packed vertices exactly, including every region and UV split."""
    v = mesh["v"].astype(np.float32)
    table = {p.tobytes(): i for i, p in enumerate(v)}
    if len(table) != len(v):
        raise ValueError("Coincident vertices within a primitive")
    order = np.array([table[p.tobytes()] for p in np.asarray(points, np.float32)])
    np.testing.assert_array_equal(np.unique(order), np.arange(len(v)))
    return order


def register(basis, source, head, head_index, legacy):
    """Derive pivots from the same quantized displacement the player sees."""
    for item in basis.traits.values():

        def sample(mode, ids, item=item):
            points = item.meshes.get(mode)
            if points is None:
                return np.zeros(3)
            offset = []
            for i in ids:
                ring = points[source[mode] == i]
                if not len(ring) or np.any(ring != ring[0]):
                    raise ValueError("Missing or split socket anchor")
                offset.append(ring[0])
            return np.mean(offset, axis=0, dtype=np.float64)

        mapped = {name: np.zeros(3) for name in (SOCKETS if legacy else ALL_SOCKETS)}
        for key, (mesh, ids) in anchor_ids().items():
            if key in mapped:
                mapped[key] = sample(mesh, ids)
        item.socket_deltas = mapped
        for name, group in (("leftEye", "GlobeLeft"), ("rightEye", "GlobeRight"), ("jaw", "MandibularArch")):
            d = np.zeros(3)
            if "Head" in item.meshes:
                sel = head["g_" + group][head_index] > 0
                part = item.meshes["Head"][sel]
                if np.any(part != part[0]):
                    raise ValueError(f"Nonrigid registration on {group}")
                d = part[0]
            item.joint_deltas[name] = d


def sculpt_library(figure, rig, body, head):
    fields = body_fields(figure, body)
    for name, value in face_fields(figure, rig, head).items():
        fields.setdefault(name, {}).update(value)
    order = TRAIT_NAMES if figure.legacy else MODULAR_TRAIT_NAMES
    if set(fields) != set(order):
        raise ValueError("Incomplete sculpt family")
    return fields


def compile_basis(figure, tier, fields, meshes, points, output):
    counts = {key: len(pos) for key, pos in points.items()}
    order = {key: source_map(meshes[key], pos) for key, pos in points.items()}
    source = {key: meshes[key]["source"][ix] for key, ix in order.items()}
    traits = {
        name: Trait({m: d[source[m]] for m, d in displacements.items()})
        for name, displacements in fields.items()
    }
    basis = TraitBasis(tier, traits, asset_id="protagonist-" + figure.kind)
    decoded = read_trait_basis(encode_trait_basis(basis), expected_counts=counts)
    register(decoded, source, meshes["Head"], order["Head"], figure.legacy)
    for name, t in traits.items():
        t.joint_deltas = decoded.traits[name].joint_deltas
        t.socket_deltas = decoded.traits[name].socket_deltas
    output.write_bytes(encode_trait_basis(basis))
    result = read_trait_basis(output, expected_counts=counts)
    for name, t in result.traits.items():
        for m, d in t.meshes.items():
            np.testing.assert_array_equal(d, decoded.traits[name].meshes[m])
        for group in ("joint_deltas", "socket_deltas"):
            original = getattr(traits[name], group)
            wire = getattr(t, group)
            if set(wire) != set(original):
                raise ValueError(f"Missing {group} on {name}")
            for key in original:
                np.testing.assert_array_equal(original[key], wire[key])
    pairs = []
    for i in np.flatnonzero(meshes["Head"]["g_NeckSeam"]):
        matches = [np.flatnonzero(source[m] == i) for m in ("Body", "Head")]
        pairs.extend((j, k) for j in matches[0] for k in matches[1])
    assert_welded_seam(result, points["Body"], points["Head"], pairs)
    return result
