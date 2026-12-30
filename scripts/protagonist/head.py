"""Shape the canonical 52-key head and finish the inside of both eye sockets."""

import numpy as np
from anatomy import bell, load, ramp
from avatar_rig_kit._tooling import unit
from geometry import new_faces, polygons, prune
from portrait import HALF_SEAL_MM, expressions, finish_planes

RIM_SIZE = 32
CROWN = 2127
POLE = 2767


def crown(mesh, polys, uvs):
    # Concentrate vertex density at the face. Above the last animated brow
    # loop, halve the azimuth sample count. Keep all meridional samples.
    uv = np.zeros((len(mesh["v"]), 2))
    uv[mesh["loops"]] = mesh["uv"]
    keep = np.ones(len(mesh["sizes"]), bool)
    for i, poly in enumerate(polygons(mesh)):
        if np.any((CROWN + 64 <= poly) & (poly <= POLE)):
            keep[i] = False

    def add(face, polar=False):
        st = uv[face].copy()
        if polar:
            p = mesh["v"][face] - mesh["v"][POLE]
            st = np.array([0.95, 0.949]) + p[:, [0, 2]] * [2.33, 2.26]
        elif np.ptp(st[:, 0]) > 0.5:
            st[st[:, 0] > 0.95, 0] = 1 - uv[CROWN, 0]
        polys.append(face)
        uvs.append(st)

    for i in range(0, 64, 2):
        a, b, c = CROWN + i, CROWN + i + 1, CROWN + (i + 2) % 64
        add([a, b, a + 64])
        add([b, c + 64, a + 64])
        add([b, c, c + 64])
        for j in range(1, 9):
            x, z = a + 64 * j, c + 64 * j
            if j == 8:
                # The top ring has both an equirectangular and a polar UV.
                st = uv[[x, z, z, x]].copy()
                st[2:, 1] = 0.011
                if np.ptp(st[:, 0]) > 0.5:
                    st[st[:, 0] > 0.95, 0] = 1 - uv[CROWN, 0]
                polys.append([x, z, z + 64, x + 64])
                uvs.append(st)
            else:
                add([x, z, z + 64, x + 64])
        add([a + 576, c + 576, POLE], polar=True)
    return keep


def lining(rim, center, sign, scale, inset):
    """Concentric return from the tear line into a closed retrobulbar cup."""
    a = np.arange(RIM_SIZE) * np.pi / 16
    ray = unit(rim - center)
    equator = np.column_stack((-sign * np.cos(a), -np.sin(a), np.zeros_like(a)))
    angle = np.arccos(np.clip((ray * equator).sum(1), -1, 1))[:, None]
    # At half blink each return sweeps a chord across the eye. Two
    # additive gaze axes can also increase the globe's bounding radius.
    # Give the superior return more room while retaining the thickness
    # at the canthi and the inferior tear line.
    allowance = inset * (0.52 + 1.48 * np.maximum(0, -np.sin(a))[:, None] ** 2)
    allowance += 0.26 * np.maximum(0, np.sin(a))[:, None] ** 2
    radii = [19.77 + allowance, 20.12 + 0.81 * allowance, 20.44 + 0.38 * allowance, 20.70, 21.01]
    rings = []
    for i, radius in enumerate(radii):
        t = i / (len(radii) - 1)
        q = unit(np.sin((1 - t) * angle) * ray + np.sin(t * angle) * equator)
        if i == 0:
            q[:, 1] -= 0.08 * np.sin(a)
            q = unit(q)
        rings.append(center + q * radius * scale)
    for angle, radius in ((0.53, 21.95), (1.065, 22.35)):
        q = np.cos(angle) * equator
        q[:, 2] = -np.sin(angle)
        rings.append(center + q * radius * scale)
    rings.append((center - np.array([0, 0, 22.5]) * scale)[None])
    return np.vstack(rings)


def orbital_socket(head, rig, side, sign, figure, polys, uvs):
    scale = figure.scale * figure.eye_scale
    inset = 0.18 if figure.legacy else 0.304
    center = rig["positions"][list(rig["names"]).index(side.lower() + "Eye")]
    ids = np.union1d(*(np.flatnonzero(head["g_" + name + side]) for name in ("LowerLid", "UpperLid")))
    assert len(ids) == RIM_SIZE and np.all(np.diff(ids) == 1)
    uv = np.zeros((len(head["v"]), 2))
    uv[head["loops"]] = head["uv"]
    original = len(head["v"])
    result = lining(head["v"][ids], center, sign, scale, inset)
    for name in list(head):
        if name == "v" or name.startswith("k_"):
            extra = result if name == "v" else lining(head[name][ids], center, sign, scale, inset)
            head[name] = np.vstack((head[name], extra))
        elif name.startswith("g_") or name == "_INK":
            head[name] = np.r_[head[name], np.full(len(result), float(name in ("g_head", "g__face_no_ink")))]
    group = np.zeros(original + len(result))
    group[original:] = 1
    head["g_Orbit" + side] = group
    pole = original + len(result) - 1
    center_uv = uv[ids].mean(0)
    current = ids
    current_uv = uv[ids]
    order = [0, 1, 2, 3] if sign == 1 else [0, 3, 2, 1]
    for j in range((len(result) - 1) // RIM_SIZE):
        new = original + np.arange(RIM_SIZE) + j * RIM_SIZE
        next_uv = center_uv + (uv[ids] - center_uv) * (1 - (j + 1) / 8)
        for i in range(RIM_SIZE):
            k = (i + 1) % RIM_SIZE
            polys.append(np.array([current[i], current[k], new[k], new[i]])[order])
            uvs.append(np.array([current_uv[i], current_uv[k], next_uv[k], next_uv[i]])[order])
        current, current_uv = new, next_uv
    for i in range(RIM_SIZE):
        k = (i + 1) % RIM_SIZE
        polys.append([current[i], current[k], pole][::sign])
        uvs.append([current_uv[i], current_uv[k], center_uv][::sign])


def commissure(h):
    """Keep the narrow contact loop from twisting at the lip corners."""
    first = np.flatnonzero(h["g_Vermilion"])[0]
    ids = first + np.arange(44 * 8).reshape(8, 44)
    v = h["v"][ids]
    # The first turn into the oral cavity lies within a few tenths
    # of a millimetre of the seal. Carry the mouth corner as one pad,
    # then release into the cheek and buccinator over the next bands.
    corner = np.round(np.arange(44) / 22).astype(int) % 2 * 22
    angle = np.arange(44) * np.pi / 22
    s = np.sin(angle)
    f = ramp(0.82, 0.15, abs(s))
    taper = np.array([1.0, 0.98, 0.69, 0.25, 0.0, 0.93, 0.41, 0.08])[:, None]
    relaxation = (taper * f)[..., None]
    for name, key in h.items():
        if not name.startswith("k_mouth"):
            continue
        d = key[ids] - v
        blend = relaxation.copy()
        # Compression into the corner must carry the first return with
        # it. Stopping at the wet line makes a sliver on mouthClose.
        if name.startswith(("k_mouthPress", "k_mouthFrown", "k_mouthRoll", "k_mouthClose")):
            blend[5:] = np.array([1.0, 0.85, 0.35])[:, None, None] * f[None, :, None]
        shift = d[0, corner]
        key[ids] = v + d + blend * (shift - d)
    # Follow the forward roll through two more loops under the lips.
    # This keeps the lining untwisted even with smile and jaw at one.
    pucker = h["k_mouthPucker"] - h["v"]
    for j, alpha in ((6, 0.52), (7, 0.26)):
        pucker[ids[j]] += alpha * (pucker[ids[j - 1]] - pucker[ids[j]])
    # Carry the transverse component through the inner lip wall as
    # well. Otherwise the corner can fold back at intermediate smiles.
    lateral = ramp(0.27, 0.82, abs(np.cos(angle)))[:, None]
    for j, influence in enumerate((0.55, 0.89, 0.56, 0.15), start=5):
        ring = first + j * 44 + np.arange(44)
        pucker[ring, :2] += 0.40 * influence * lateral * (pucker[ids[0], :2] - pucker[ring, :2])
    h["k_mouthPucker"] = h["v"] + pucker


def smile(h, scale):
    """Distribute the lift from the mouth corners into the malar pads."""
    x, y, z = (h["v"] / scale).T
    centre = np.mean(y[h["g_UpperContact"] > 0])
    front = ramp(48, 80, z) * ramp(centre + 43, centre + 25, y)
    front *= (h["g_SkinShell"] + h["g_MouthCavity"]) > 0
    for side, sign in (("Left", 1), ("Right", -1)):
        key = h["k_mouthSmile" + side]
        d = key - h["v"]
        # Ease down the sharp crest at each commissure. Lift a much
        # wider arc under the cheek, leaving the globe and lining fixed.
        lift = bell(x * sign, 33, 19) * bell(y, centre + 12, 18) * front
        d[:, 1] *= np.where(d[:, 1] < 0, 0.23, 0.62)
        d[:, 1] += 1.25 * scale * lift
        d[:, 2] += 0.92 * scale * lift
        key[:] = h["v"] + d


def sculpt(figure, rig, source):
    h = load(source / "Head.npz")
    polys, uv = [], []
    keep = crown(h, polys, uv)
    # Preserve the exact radius of the globes and contact edges by carrying
    # them with the socket centre. Blend away to the orbital ridge.
    reference = h["v"].copy()
    joints = load(source / "rig.npz")
    for name in ("v", *(k for k in h if k.startswith("k_"))):
        p = h[name]
        q = figure.head_fit(p * 1000, bind=reference * 1000) * figure.scale
        if not figure.legacy:
            # Widen the vermilion, retaining the canonical arch curvature.
            # Translate the jaw padding in its bind frame. Applying the
            # facial profile a second time as it drops would retract the
            # lower lip towards the teeth in jawOpen and tongueOut.
            teeth = h["g__face_teeth"] > 0
            q[teeth, 0] = (p[teeth, 0] * 1000 + 1.569798) * figure.scale
            muzzle = ramp(0.006, 0.060, reference[:, 2]) * ramp(0.055, 0.027, abs(reference[:, 0]))
            delta = ramp(1.480, 1.556, reference[:, 1]) - ramp(1.480, 1.556, p[:, 1])
            q[:, 2] += figure.scale * (11.2 if figure.female else 14.2) * muzzle * delta
        for side in ("left", "right"):
            j = list(rig["names"]).index(side + "Eye")
            offset = reference - joints["positions"][j]
            d = np.linalg.norm(offset * [1, 1.14, 1], axis=1)
            fade = ramp(0.036, 0.022, d)[:, None]
            fixed = (p - joints["positions"][j]) * (figure.scale * 1000 * figure.eye_scale)
            fixed += rig["positions"][j]
            q = q * (1 - fade) + fixed * fade
            if name == "k_eyeBlink" + side.title():
                # Keep the tear line sealed to within 0.03 mm at full closure.
                upper, lower = [
                    np.flatnonzero(h["g_" + part + "Lid" + side.title()]) for part in ("Upper", "Lower")
                ]
                upper, lower = [ix[np.argsort(abs(reference[ix, 0] + 0.001569798))] for ix in (upper, lower)]
                center = 0.5 * (q[upper] + q[lower])
                if figure.legacy:
                    q[upper] = center + 0.23 * (q[upper] - center)
                    q[lower] = center + 0.23 * (q[lower] - center)
                else:
                    # Leave several float32 steps between the arcs. The
                    # shared canthi stay fixed at the ends of the curve.
                    q[upper] = center
                    q[lower] = center
                    q[upper[1:-1], 1] += HALF_SEAL_MM * figure.scale
                    q[lower[1:-1], 1] -= HALF_SEAL_MM * figure.scale
        h[name] = q
    finish_planes(h, figure, rig)
    for side, sign in (("Left", 1), ("Right", -1)):
        orbital_socket(h, rig, side, sign, figure, polys, uv)
    new_faces(h, keep, polys, uv)
    commissure(h)
    if figure.legacy:
        smile(h, figure.scale)
    else:
        expressions(h, figure)
    prune(h, np.unique(h["loops"]))
    if not np.array_equal(np.flatnonzero(h["g_NeckSeam"]), np.arange(64)):
        raise ValueError("Unexpected topology at the neck")
    h["w"] = np.zeros((len(h["v"]), len(rig["names"])))
    names = list(rig["names"])
    # Continue the cervical band above the split. Drive the moving face
    # from head, with no second jaw rotation on top of jawOpen.
    for name in ("head", "neck", "leftEye", "rightEye"):
        h["w"][:, names.index(name)] = h["g_" + name]
    for i in range(5):
        ix = slice(i * 64, (i + 1) * 64)
        skull = ramp(0, 5, i)
        neck = ramp(36, 44, 41 + i) * (1 - skull)
        h["w"][ix, names.index("upperChest")] = 1 - skull - neck
        h["w"][ix, names.index("neck")] = neck
        h["w"][ix, names.index("head")] = skull
    h["w"] /= h["w"].sum(axis=1, keepdims=True)
    return h
