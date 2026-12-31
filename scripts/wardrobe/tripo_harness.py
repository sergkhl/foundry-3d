"""Low polygon surfaces over the two sculpted field harness assemblies.

The waist and sling use the extracted local frames in the mount guide.
An equipment point stores both its fitted position and its location over
the original sculpt. The latter is the origin for the high to low bake.
"""

import itertools
import json

import numpy as np
from avatar_rig_kit._tooling import smooth, unit
from belt_geometry import Frame, Rail, Y, Z, plane, rounded
from patterns import theta
from sweep import tree

FABRIC = ("leg", "inseam", "seat")


def guide(track):
    frames = np.array([row[1:] for row in track["stations"]])
    path = Rail(frames[:-1, 0] if track["closed"] else frames[:, 0], closed=track["closed"])
    path.samples = frames
    path.s = np.array([row[0] for row in track["stations"]])
    path.length = path.s[-1]
    return path


def frame(data, label):
    station = data["waistMounts"][label]
    return Frame(np.array(station["position"]), np.array(station["axes"]))


def normal_frame(p, outward):
    tangent = unit(np.cross(Y, outward))
    return Frame(np.asarray(p), plane(tangent, Y, unit(outward)))


def cap(cut, row, uv, tile, flip=False, *, rise=0.0):
    # Use a fan to preserve the curved end profile without skinny ears.
    v = np.asarray(cut.points)[row]
    native = np.asarray(cut.native)[row]
    normal = unit(np.mean(np.asarray(cut.axis)[row], 0))
    center = cut.place(v.mean(0) + normal * rise, cut.parts[row[0]], native.mean(0), normal).item()
    for i, j in enumerate(np.roll(row, -1)):
        cut.face([center, row[i], j], [[0.5, 0.5], uv[i], uv[(i + 1) % len(row)]], tile, flip)


def solid(cut, part, f, native, outline, courses, scale, tile, side="side"):
    # Local X is the long horizontal edge. +Z is the outward face.
    rows = []
    uv = (outline - np.min(outline, 0)) / np.ptp(outline, 0)
    uv[:, 1] = 1 - uv[:, 1]
    for z, width in courses:
        points = np.c_[outline * width, np.full(len(uv), z)]
        rows.append(cut.place(f(points * scale), part, native(points), native.axes[2]))
    for i, (prior, row) in enumerate(itertools.pairwise(rows)):
        cut.bridge(prior, row, side, i / (len(rows) - 1), (i + 1) / (len(rows) - 1))
    cap(cut, rows[-1], uv, tile)
    cap(cut, rows[0], uv, side, True)


def waist(cut, b, rail, cloth):
    n = b.lod(40, 24)
    s = np.arange(n) * rail.length / n
    positions, axes = rail.axes(s)
    directions = unit(positions * [1, 0, 1])
    y = positions[:, 1] * 0.68
    rows = []
    sections = b.lod(
        [(-24, 1, -37, 3.7), (-21.9, 7, -34, 9.4), (21.9, 7, 19, 8.3), (24, 1, 21, 3.6)],
        [(-23, 5, -36, 8.8), (23, 6, 21, 7.3)],
    )
    # Match the upper edge of the waist to the rolled hem at front.
    for offset, depth, height, ease in sections:
        h = y + height + 5 * directions[:, 2].clip(0, 1) ** 2
        points = []
        for d, at in zip(directions, h, strict=True):
            loc = cloth.ray_cast(d * 300 + Y * at, -d, 300)[0]
            if loc is None:
                raise ValueError("No support under the belt")
            points.append(np.asarray(loc) + d * ease)
        native = rail(s, offset, depth)
        rows.append(cut.place(np.asarray(points) + b.hip * Y, "waist", native, axes[:, 2]))
    for i, (r, q) in enumerate(itertools.pairwise(rows)):
        v = [1, 0.958, 0.042, 0] if len(rows) == 4 else [1, 0]
        cut.bridge(r, q, "band", v[i], v[i + 1])


def anchor(band, position, normal, ease):
    """Seat a stud or hanger in the actual curved surface of the waist."""
    normal = unit(normal)
    hit = band.ray_cast(np.array(position) + normal * 30, -normal, 85)[0]
    if hit is None:
        raise ValueError("Missing waist mount")
    return np.asarray(hit) + ease * normal


def instrument(cut, b, data):
    source = frame(data, "compass")
    target = normal_frame([-24, b.hip - 29, b.pick(119.0, 108.4)], [-0.076, 0, 1])
    angle = np.linspace(0, 2 * np.pi, b.lod(24, 14), endpoint=False)
    circle = np.c_[np.cos(angle), np.sin(angle)]
    shape = circle * 42.35
    courses = b.lod([(0, 0.94), (3, 1), (12, 1), (17, 0.943), (18, 0.77)], [(0, 0.96), (13, 1), (17, 0.905)])
    rows = []
    for depth, r in courses:
        xyz = np.c_[shape * r, np.full(len(shape), depth)]
        rows.append(
            cut.place(target(xyz * [0.747, 0.747, 0.83]), "compass", source(xyz + [0, 0, 10]), source.axes[2])
        )
    for i, (low, high) in enumerate(itertools.pairwise(rows)):
        if i < len(rows) - 2:
            cut.bridge(low, high, "side", 1, 0)
        else:
            uv = circle * [0.494, -0.494]
            for k in range(len(uv)):
                j = (k + 1) % len(uv)
                cut.face(
                    [low[k], low[j], high[j], high[k]],
                    0.5 + np.array([uv[k], uv[j], uv[j] * r, uv[k] * r]),
                    "dial",
                )
    cap(cut, rows[-1], 0.5 + circle * [0.494, -0.494] * r, "dial")
    cap(cut, rows[0], 0.5 + circle * [0.49, -0.49], "side", True)


def canisters(cut, b, data, band):
    original = frame(data, "vials")
    f = normal_frame([b.pick(103, 94), b.hip - 39, b.pick(106, 99)], [0.495, 0, 0.869])
    # Build the back plate and two independent bevelled reservoirs.
    first = len(cut.points)
    solid(
        cut,
        "rack",
        f.shift(z=2.0),
        original.shift(y=-6, z=9),
        rounded(88, 64, 8, b.lod(2, 1)),
        [(0, 0.97), (14, 1)],
        [0.89, 0.88, 0.71],
        "bracket",
    )
    # Recess only the rear of the plate, leaving both cylinders on the
    # same plane. The heel needs clearance from the thigh on the upswing.
    count = b.lod(8, 4)
    for i in range(first, first + count):
        local = cut.points[i] - b.hip * Y
        if local[1] > -32:
            local = anchor(band, local, f.axes[2], -1.9)
        else:
            local -= 1.8 * f.axes[2]
        cut.points[i] = local + b.hip * Y
    cut.points[first + 2 * count + 1] = np.mean(cut.points[first : first + count], 0)
    a = theta(b.lod(12, 7))
    circle = np.c_[np.sin(a), np.zeros_like(a), np.cos(a)]
    for index, sign in enumerate((-1, 1)):
        origin = original.shift(x=sign * 18.94, y=-6, z=38.34)
        at = f.shift(x=sign * 16.35, y=1.8, z=25.1)
        rows = []
        profile = b.lod(
            [(-44, 14), (-39, 18), (-23, 17.9), (-21, 16.8), (21, 16.8), (23, 17.9), (39, 18), (44, 14)],
            [(-44, 14), (-37, 18), (37, 18), (44, 14)],
        )
        for h, r in profile:
            points = circle * r + h * Y
            rows.append(
                cut.place(
                    at(points * [0.849, 0.685, 0.849]),
                    f"sample_{index + 1}",
                    origin(points),
                    circle @ origin.axes,
                )
            )
        for i, (low, high) in enumerate(itertools.pairwise(rows)):
            cut.bridge(
                low,
                high,
                "vial",
                0.5 - profile[i][0] / 88,
                0.5 - profile[i + 1][0] / 88,
                us=np.linspace(0, 1, len(a) + 1) if index == 0 else np.linspace(1, 0, len(a) + 1),
            )
        uv = 0.5 + circle[:, [0, 2]] * [0.485, -0.485]
        cap(cut, rows[0], uv, "lid", True)
        cap(cut, rows[-1], uv, "lid")


def pouch(cut, b, data, band):
    # Use the satchel's own moulding frame. It is yawed relative to its
    # two tabs, which leave the cast at the waist mounting station.
    original = Frame(
        np.array([-b.pick(209, 189), -90, 13]), plane([0.16, 0, 0.987117], Y, [-0.987117, 0, 0.16])
    )
    f = normal_frame([-b.pick(165, 146), b.hip - 89, -b.pick(103, 108)], [-0.68, 0, -0.734])
    outline = rounded(109, 130, 17.5, b.lod(3, 2))
    rows = []
    sections = b.lod(
        [(0, 0.876), (6, 1), (12, 0.947), (21, 0.994), (29, 0.939), (37, 1), (46, 0.992), (50, 0.91)],
        [(0, 0.91), (8, 1), (39, 1), (50, 0.91)],
    )
    for z, scale in sections:
        local = np.c_[outline * scale, np.full(len(outline), z)]
        local[:, 2] += 0.0012 * local[:, 1] ** 2 - 0.0028 * local[:, 0] ** 2
        rows.append(
            cut.place(
                f(local * [b.pick(0.737, 0.588), 0.738, b.pick(0.55, 0.397)]),
                "pouch",
                original(local),
                original.axes[2],
            )
        )
    for i, (low, high) in enumerate(itertools.pairwise(rows)):
        cut.bridge(low, high, "gusset", sections[i][0] / 50, sections[i + 1][0] / 50)
    coords = 0.5 + outline / [110, -131]
    cap(cut, rows[-1], coords, "case")
    cap(cut, rows[0], coords, "gusset", True)
    suspension = frame(data, "pouch")
    for sign in (-1, 1):
        src = suspension.shift(x=sign * 31, y=-17, z=14.5)
        a = f([sign * 24, 80, -14])
        c = f([sign * 24, 35, 4])
        long = unit(a - c)
        right = unit(np.cross(long, f.axes[2]))
        tab = Frame((a + c) * 0.5, plane(right, long, np.cross(right, long)))
        first = len(cut.points)
        solid(
            cut,
            "suspension",
            tab,
            src,
            rounded(16, np.linalg.norm(a - c) + 15, 3, 1),
            [(-2, 1), (2, 1)],
            [1, 1, 1],
            "hanger",
            side="strap-edge",
        )
        for i in range(8):
            q = cut.points[first + i] - b.hip * Y
            if q[1] > -15:
                at = anchor(band, q, tab.axes[2], -1.8 if i < 4 else 2.4)
                cut.points[first + i] = at + b.hip * Y
        for i, j in [(0, 9), (4, 8)]:
            cut.points[first + j] = np.mean(cut.points[first + i : first + i + 4], 0)


def diagonal(cut, b, path, cloth, band):
    # Guide angles follow the saddle around the left thigh. Offset both
    # ends below the rolled band and keep the adjuster clear of the dial.
    n = b.lod(42, 25)
    s = np.linspace(0, path.length, n)
    t = s / path.length
    points, axes = path.axes(s)
    positions = points.copy()
    positions[:, 1] -= np.interp(t, [0, 0.135, 0.27, 0.49, 0.8, 1], [15, 15, 6, 0, 8, 15])
    outward = axes[:, 2]
    positions += (
        np.interp(t, [0, 0.10, 0.21, 0.34, 0.52, 0.67, 0.83, 1], [1, 6, 12, 17, 4, 10, 9, 1])[:, None]
        * outward
    )
    # Enforce clearance across the complete strap width, including near
    # the leg that rotates away from the pelvis in the running stride.
    for i in range(n):
        for offset in (-14, 0, 14):
            p = positions[i] + axes[i, 1] * offset
            start = p + outward[i] * 45
            hit = cloth.ray_cast(start, -outward[i], 95)[0]
            if hit is not None:
                positions[i] += outward[i] * max(
                    0, np.dot(np.asarray(hit) - p, outward[i]) + (6 if b.fem and 0.43 < t[i] < 0.604 else 9)
                )
    positions[:, 0] -= b.pick(0, 4.0) * smooth(0.36, 0.48, t) * (1 - smooth(0.54, 0.63, t))
    for _ in range(2):
        positions[1:-1] = (positions[:-2] + 2 * positions[1:-1] + positions[2:]) * 0.25
    # The two anchor pads sit in the band. The return strap rises
    # beside the satchel tabs and clears the moulding.
    front = anchor(band, positions[0], outward[0], 1.0)
    positions += np.exp(-t[:, None] / 0.041) * (front - positions[0])
    first = np.searchsorted(t, 0.725)
    stop = anchor(band, [-b.pick(94, 83), -15, -138], Z * -1, 1.0)
    corner = positions[first].copy()
    step = np.linspace(0, 1, n - first)
    # Ease the returning leather into the buckle, holding the slope of
    # the previous cross section so the rear seam has no sharp corner.
    cf = corner + (positions[first] - positions[first - 1]) * (n - first - 1) / 3
    cb = stop + [32, -36, -23]
    u = step[:, None]
    curve = (1 - u) ** 3 * corner + 3 * (1 - u) * u * ((1 - u) * cf + u * cb) + u**3 * stop
    positions[first:] = curve
    outward[first:] = unit(np.c_[-0.34 * step, step * 0, step * 0 - 1])
    swing = np.exp(-(((t - 0.284) / 0.091) ** 2))
    positions[:, 1] -= 10.8 * swing
    positions[:, 2] += b.pick(2.8, 6.3) * swing
    positions[:, 2] += b.pick(1.8, 6.4) * np.exp(-(((t - 0.107) / 0.043) ** 2))
    # Draw the outer loop back to the thigh. Allow extra depth through
    # the adjuster as the opposite leg swings under the fixed buckle.
    take_in = np.interp(
        t,
        [0.15, 0.20, 0.245, 0.292, 0.35, 0.41, 0.49, 0.56, 0.636, 0.72, 0.85, 0.96],
        [0, 8, b.pick(13, 9), 16, 13, 10, b.pick(12, 6), b.pick(11, 6), 8, 4, 5, 0],
    )
    take_in[0] = take_in[-1] = 0
    take_in *= b.lod(1.0, 0.73)
    # A long mobile diagonal spans the forward thigh between stations.
    take_in -= b.pick(b.lod(0, 5.6), 0) * np.exp(-(((t - 0.34) / 0.058) ** 2))
    positions -= outward * take_in[:, None]
    fitted = Rail(positions, outward)
    axes = fitted.samples[:, 1:]
    outward = axes[:, 2]
    # Front, top edge, inside, bottom edge. The low LOD preserves the
    # front and turned edges. Rolled eyelets and the clasp are reprojected.
    profile = [(-15.4, 3), (15.4, 3), (15.4, -3), (-15.4, -3)]
    rows = []
    for h, d in profile:
        # Give the steel three-bar adjuster a visible projecting rim.
        clasp = smooth(0.082, 0.114, t) * (1 - smooth(0.172, 0.201, t))
        xyz = (
            positions
            + axes[:, 1] * (h * (1 + 0.29 * clasp))[:, None]
            + outward * (d + 3.4 * clasp)[:, None]
            + b.hip * Y
        )
        rows.append(cut.place(xyz, "sling", path(s, h, d), outward))
    for j in range(len(rows)):
        end = (j + 1) % len(rows)
        if j == 0:
            cut.bridge(rows[j], rows[end], "sling", 1, 0, rotate=True, wrap=False)
        else:
            cut.bridge(rows[j], rows[end], "strap-edge", 1, 0, wrap=False)
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])[: len(profile)]
    cut.face([r[0] for r in rows], uv, "strap-edge")
    cut.face([r[-1] for r in rows], uv, "strap-edge", True)
    # The narrow keeper prevents a visibly unsupported lateral loop.
    station = round((n - 1) * 0.352)
    start = np.array([b.pick(163, 146), -31, b.pick(68, 66)])
    start = anchor(band, start, unit([0.69, 0, 0.72]), -1.6)
    end = positions[station] - outward[station] * 1.6 + axes[station, 1] * 7.0
    top = path.frame(0.352 * path.length)
    long = unit(start - end)
    across = unit(np.cross(long, unit([0.69, 0, 0.72])))
    face = np.cross(across, long)
    rows = []
    bow = np.array([b.pick(b.lod(25, 29), 24), 0, b.pick(b.lod(4, 10), 2)])
    for k in np.linspace(0, 1, b.lod(4, 3)):
        pos = (1 - k) * start + k * end + bow * np.sin(k * np.pi)
        # Skive the keeper and turn it parallel to the sling where it
        # enters the top seam. Both end corners stay behind the grain.
        turn = smooth(0.48, 1, k)
        normal = unit(face * (1 - turn) + outward[station] * turn)
        edge = unit(across * (1 - turn) + axes[station, 0] * turn)
        thickness = 2 - 0.65 * turn
        coords = np.array([-9, 9, 9, -9])[:, None] * edge
        coords += np.array([1, 1, -1, -1])[:, None] * normal * thickness
        rows.append(cut.place(pos + b.hip * Y + coords, "stay", top.at + coords + Y * (1 - k) * 145, normal))
    for i, (low, high) in enumerate(itertools.pairwise(rows)):
        for edge in range(4):
            pair = [edge, (edge + 1) % 4]
            tile = "stabilizer" if edge == 0 else "strap-edge"
            cut.bridge(
                low[pair],
                high[pair],
                tile,
                i / (len(rows) - 1),
                (i + 1) / (len(rows) - 1),
                wrap=False,
                flip=True,
            )
    cut.face(rows[0], uv, "strap-edge")
    cut.face(rows[-1], uv, "strap-edge", True)


def equip(b, cut, folder):
    data = json.loads((folder / "mounts.json").read_text())["fits"][b.base]
    np.testing.assert_allclose(data["hipsWorldYUpMm"], b.joint["hips"], atol=0.001)
    surface = tree(np.asarray(cut.points) - b.hip * Y, cut.triangles()[0])
    waist(cut, b, guide(data["waist"]), surface)
    faces = cut.triangles()[0]
    faces = faces[np.array(cut.parts)[faces[:, 0]] == "waist"]
    band = tree(np.asarray(cut.points) - b.hip * Y, faces)
    instrument(cut, b, data)
    canisters(cut, b, data, band)
    pouch(cut, b, data, band)
    diagonal(cut, b, guide(data["sling"]), surface, band)
