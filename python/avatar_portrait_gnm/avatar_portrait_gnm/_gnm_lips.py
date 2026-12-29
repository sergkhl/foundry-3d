"""The GNM wet margin and its four continuous vermilion strips.

All fits and action curves use eye-frame millimetres. The two arches share
their endpoints, but have different sampling densities. Closed poses lie
on one polyline, including the extra upper samples between lower knots.
"""

from __future__ import annotations

import itertools
from typing import NamedTuple

import numpy as np
from avatar_rig_kit._face3d import ARKIT_NAMES as CHANNELS
from avatar_rig_kit._portrait import anchors, boundaries, mix, require, smooth, unit

from avatar_portrait_gnm.subject_config import default_subject_config

_SUBJECT = default_subject_config()
ORAL_LINING_RECT = _SUBJECT.oral_uv.lining_rect
ORAL_CENTER = _SUBJECT.oral_uv.center
WET_RADII = _SUBJECT.oral_uv.wet_radii
CORNER_RADIUS_M = _SUBJECT.oral_uv.corner_radius_m
_PRESSED_ROW = _SUBJECT.landmarks.lip_pressed_row
LIP_CONTROLS = (
    "jawOpen",
    "mouthClose",
    "mouthFunnel",
    "mouthPucker",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
)


class LipLoops(NamedTuple):
    upper: np.ndarray
    lower: np.ndarray

    def perimeter(self):
        """One copy of each corner, starting on the subject's left."""
        return np.concatenate((self.upper[..., :-1], self.lower[..., :0:-1]), axis=-1)

    def anchored(self, skin):
        return LipLoops(*(anchors(skin, ids) for ids in self))

    def row(self, index):
        return LipLoops(self.upper[index], self.lower[index])


def lip_loops(h, *, subject=None):
    lm = _SUBJECT.landmarks if subject is None else subject.landmarks
    rim = boundaries(h.faces[h.g["skin_exterior"][h.faces].all(1)])[1]
    rim = np.roll(rim, -np.flatnonzero(rim == lm.lip_start_vertex).item())
    end = np.flatnonzero(rim == lm.lip_end_vertex).item()
    loops = LipLoops(np.r_[rim[0], rim[: end - 1 : -1]], rim[: end + 1])
    require(tuple(map(len, loops)) == (31, 29), "Unexpected GNM mouth boundary")
    require(all(np.array_equal(h.mirror[row], row[::-1]) for row in loops), "Asymmetric commissures")
    return loops


def _lip_rings(h):
    """Trace concentric quad strips once per physical vertex, including both corners."""
    lip = h.g["upper_lip"] | h.g["lower_lip"]
    quads = h.model["quads"]
    quads = quads[lip[quads].all(1)]
    sides = np.stack((quads, np.roll(quads, 1, axis=1)), axis=2).reshape(-1, 2)
    edges = np.unique(np.sort(sides, axis=1), axis=0)
    rings = [lip_loops(h)]
    outside = lip.copy()
    for _ in range(4):
        outside[rings[-1].perimeter()] = False
        a, b = edges[np.logical_xor(*outside[edges].T)].T
        inner, outer = np.where(outside[a], b, a), np.where(outside[a], a, b)
        require(len(np.unique(inner)) == len(np.unique(outer)) == 58, "Broken vermilion strip")
        neighbor = np.full(len(lip), -1)
        neighbor[inner] = outer
        rings.append(LipLoops(*(neighbor[row] for row in rings[-1])))
        require((rings[-1].perimeter() >= 0).all(), "Missing vermilion column")
    return LipLoops(*(np.stack(rows) for rows in zip(*rings, strict=True)))


def _arc(points):
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(lengths)]
    return s / s[-1]


def _sample(s, domain, xyz):
    return np.column_stack([np.interp(s, domain, axis) for axis in xyz.T])


# The extra upper samples subdivide the two segments at the greatest
# difference in sampling density. A midpoint stays on the same segment
# under *every* additive combination of closed poses.
_EXTRA = _SUBJECT.landmarks.lip_extra_upper_indices
_KNOTS = np.delete(np.arange(31), _EXTRA)


def _upper_samples(lower):
    points = np.empty((*lower.shape[:-2], 31, lower.shape[-1]), dtype=lower.dtype)
    points[..., _KNOTS, :] = lower
    i = np.asarray(_EXTRA)
    points[..., i, :] = 0.5 * (points[..., i - 1, :] + points[..., i + 1, :])
    return points


def fitted_seam(lips, points):
    """Resample the two observed arches by normalized arc length before fitting."""
    upper, lower = (points[ids] for ids in lips)
    su, sl = _arc(upper), _arc(lower)
    s = (su[_KNOTS] + sl) * 0.5
    s = (s + 1 - s[::-1]) * 0.5
    # Keep the first segments long enough to resolve the tangent at the
    # corner. The center retains the natural density of the fitted lip.
    s = mix(s, np.linspace(0, 1, len(s)), 0.19)
    seam = 0.5 * (_sample(s, su, upper) + _sample(s, sl, lower))
    return np.vstack((_upper_samples(seam)[:-1], seam[:0:-1]))


def lip_contact_rows(h, skin):
    """Return both complete arches at rest and at the end of the sliding seal."""
    strips = _lip_rings(h).anchored(skin)
    rim = strips.row(0)
    pressed = rim.lower.copy()
    pressed[1:-1] = strips.lower[_PRESSED_ROW, 1:-1]
    return rim, LipLoops(rim.upper, pressed)


def contact_points(xyz, rows):
    """Measure the entire pair of polylines at the union of their knots."""
    return np.stack((xyz[rows.upper], _upper_samples(xyz[rows.lower])))


def contact_pairs(rows):
    return rows.upper[_KNOTS], rows.lower


def contact_segments(rows):
    """Subdivisions that a closing rim can share with its opposing edge."""
    for mid in _EXTRA:
        first = np.searchsorted(_KNOTS, mid)
        yield rows.upper[mid], rows.lower[first - 1], rows.lower[first]


def _stations(seam):
    s = _arc(seam)
    return (s + 1 - s[::-1]) * 0.5


def triangulate_corners(strips, triangles):
    """Run the end diagonals from the true tip to the last sliding row.

    Each contact curve must meet the tip along an actual edge. A diagonal
    across the crease can instead put three vertices on a closed seam.
    The two fans reuse the original vertices, UVs and boundary edges.
    """
    for rows, depth in zip(strips, (1, _PRESSED_ROW), strict=True):
        for sign in (1, -1):
            tip, inset = rows[: depth + 1, ::sign][:, :2].T
            mask = np.isin(triangles, np.r_[tip, inset]).all(1)
            patch = triangles[mask]
            require(len(patch) == 2 * depth, "Missing commissure quad")
            forward = ((patch == tip[0]) & (np.roll(patch, -1, axis=1) == inset[0])).any()
            faces = np.array(
                [[tip[0], inset[k], inset[k + 1]] for k in range(depth)]
                + [[tip[k], inset[-1], tip[k + 1]] for k in range(depth)]
            )
            triangles[mask] = faces if forward else faces[:, ::-1]


def condition_cheeks(xyz, faces, uv, allowed, corners):
    """Replace long slivers left by reduction just outside the lip loops.

    Only change a diagonal shared by two triangles on the same skin
    chart. Both replacements must improve the worse triangle by 25%
    or more. Preserve UV orientation and leave the ordered loops intact.
    """

    def quality(tri):
        # Normalized area, one for an equilateral triangle and zero for a line.
        points = xyz[tri]
        a, b, c = points.transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(a - c, b - c), axis=1)
        length2 = ((points - np.roll(points, 1, axis=1)) ** 2).sum((1, 2))
        return np.sqrt(12) * area / length2.clip(1e-20)

    def winding(tri):
        a, b, c = uv[tri].transpose(1, 0, 2)
        u, v = b - a, c - a
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

    near = np.linalg.norm(xyz[:, None] - corners, axis=2).min(1) < CORNER_RADIUS_M
    chosen = np.flatnonzero(allowed[faces].all(1) & near[faces].any(1))
    patch = faces[chosen]
    scores = quality(patch)
    changed = set()
    for i in np.argsort(scores):
        if scores[i] >= 0.32:
            break
        if i in changed:
            continue
        f = patch[i]
        longest = np.linalg.norm(xyz[f] - np.roll(xyz[f], -1, axis=0), axis=1).argmax()
        a, b, c = np.roll(f, -int(longest))
        other = np.flatnonzero(((patch == b) & (np.roll(patch, -1, axis=1) == a)).any(1))
        if len(other) != 1 or other[0] in changed:
            continue
        j = other[0]
        (d,) = patch[j][(patch[j] != a) & (patch[j] != b)]
        if c == d or ((faces == c).any(1) & (faces == d).any(1)).any():
            continue
        pair = np.array([[c, a, d], [c, d, b]])
        if quality(pair).min() < 1.25 * scores[i] or (winding(pair) * winding(patch[[i, j]]) <= 0).any():
            continue
        faces[chosen[[i, j]]] = pair
        changed.update((i, j))


_GAPE_MM = _SUBJECT.lip_seal.gape_mm
_SEAL_SLOPE = _SUBJECT.lip_seal.seal_slope


def _lower_pad(span):
    """Width of the paired lower lip pads in the common arc coordinate."""
    return smooth(0.21, 0.45, span)


def _lower_profile(v, rim, span, tangent):
    """Fit the profile between the sliding edge and labiomental fold in mm.

    The almost vertical inner edge stays behind the upper lip during a
    press. The next two strips share the roll of the vermilion. Spreading
    the forward projection across them avoids a pointed dry border.
    """
    pad = _lower_pad(span)
    height = 0.88 + 7.82 * np.sin(np.pi * span) ** 1.54 - 1.29 * pad
    # The seam already recedes around the dental arch. Carry the roll
    # farther toward the canines than the pad that shortens the folds,
    # so the two depth gradients do not peak at the same station.
    roll = smooth(0.12, 0.34, span)
    shortening = pad**1.4
    # Cumulative height, shortening over the pads, tangent, forward offset.
    profile = (
        (0.314, 0.00, 0.100, 0.00),
        (0.605, 0.30, 0.103, 1.50 * pad),
        (1.000, 0.58, 0.153, 2.67 * roll),
    )
    for k, (fraction, lift, slope, projection) in enumerate(profile, 1):
        drop = height * fraction - lift * shortening
        depth = slope * drop + projection
        if k == _PRESSED_ROW:
            # Give the wider shoulder room to slide under the upper rim.
            drop += 1.20 * roll * (1 - shortening)
        v[k] = rim + np.c_[np.zeros_like(span), -drop, depth]
        v[k, [0, -1]] = (rim + k * tangent)[[0, -1]]
    v[4, :, 1] += 1.45 * pad
    v[4, :, 2] += 2.72 * roll - 1.35 * smooth(0.39, 0.50, span)
    canine = smooth(0.12, 0.21, span) * smooth(0.425, 0.30, span)
    v[4, :, 0] = mix(v[4, :, 0], rim[:, 0], 0.27 * canine)


def _fit_lip_returns(h, fitted, frame):
    """One rest surface shared by the projection, reduction and posed solver."""
    from scipy.ndimage import gaussian_filter1d

    strips = _lip_rings(h)
    xyz = frame.local(fitted) * 1000
    seam = xyz[strips.lower[0]].copy()
    center = xyz[strips.upper[-1, [0, -1]], 0].mean()
    tip = xyz[strips.upper[0, [0, -1]]]
    radius = np.linalg.norm(xyz[:, None] - tip, axis=-1).min(1)
    # Remove the small roll of the fit locally, including the skin into
    # which the two shared columns are inset.
    patch = smooth(18, 6, radius) * h.g["skin_exterior"]
    mirror = xyz[h.mirror].copy()
    mirror[:, 0] = 2 * center - mirror[:, 0]
    xyz = mix(xyz, mirror, 0.5 * patch[:, None])
    # Constrain only the margin to bilateral symmetry. Retain the
    # photographed asymmetry of the bow, chin and outer lip.
    seam[:, 0] = center + 0.5 * (seam[:, 0] - seam[::-1, 0])
    seam[:, 1:] = 0.5 * (seam[:, 1:] + seam[::-1, 1:])
    seam[1:-1] = gaussian_filter1d(seam, 0.62, axis=0, mode="nearest")[1:-1]
    # The two tiny segments at either end should leave the tip inward,
    # without a folded-back hook. Fit their *length* along the local arc.
    for v in (seam, seam[::-1]):
        v[:4] = mix(v[:4], np.linspace(v[0], v[4], 5)[:4], np.array([0, 0.90, 0.70, 0.38])[:, None])

    # Preserve the central tubercle and keep the contact line close to
    # the surface seen by the calibrated right camera.
    width = abs(seam[:, 0] - center)
    seam[:, 2] += 0.82 * smooth(15, 4, width) + 1.025 * smooth(7, 0, width)
    for side, (rows, rim) in enumerate(zip(strips, (_upper_samples(seam), seam), strict=True)):
        s = _stations(rim)
        span = np.minimum(s, 1 - s)
        tip = smooth(0.16, 0.025, span)
        axis = np.sign(0.5 - s)
        # The outer border follows the fitted roll, easing into the skin
        # over a short arc at each commissure.
        v = xyz[rows].copy()
        v[0] = rim
        tangent = np.column_stack(
            (
                0.34 * axis,
                -0.061 + (1 - 2 * side) * (0.47 * span / (span + 0.017) + 3.0 * span),
                0.12 + 1.3 * span,
            )
        )
        for k in (3, 4):
            v[k] = mix(v[k], gaussian_filter1d(v[k], 0.86, axis=0), (0.75 * tip)[:, None])
            v[k] = mix(v[k], rim + k * tangent, tip[:, None])
        if side:
            _lower_profile(v, rim, span, tangent)
        else:
            v[4, :, 2] += (
                0.51 * smooth(0.19, 0.423, span)
                + 0.22 * smooth(0.21, 0.408, span)
                - 0.68 * smooth(0.403, 0.50, span)
            )
            for k, amount in ((1, 0.29), (2, 0.59)):
                v[k] = mix(rim, v[3], amount)
                v[k, :, 1] = mix(v[k, :, 1], rim[:, 1] + (1.10 if k == 1 else 2.37), smooth(0.10, 0.38, span))
                v[k, :, 2] += (0.06 if k == 1 else 0.16) * smooth(0.0, 0.21, span)
                v[k] = mix(v[k], rim + k * tangent, tip[:, None])
        xyz[rows] = v
    # Use positive graph weights at the short turn into the cheek.
    # Spatial nearest neighbors would couple the opposing lip surfaces.
    weight = smooth(9, 3, radius) * h.g["skin_exterior"]
    weight[strips.perimeter()[:3]] = 0
    weight[strips.lower[_PRESSED_ROW]] = 0
    weight[strips.upper[3:, [0, -1]]] = 0
    weight[strips.perimeter()[3:]] *= 0.5
    faces = h.faces[h.g["skin_exterior"][h.faces].all(1)]
    i, j = np.vstack([faces[:, [k, (k + 1) % 3]] for k in range(3)]).T
    degree = np.bincount(i, minlength=len(xyz)).clip(1)
    for _ in range(4):
        total = np.zeros_like(xyz)
        np.add.at(total, i, xyz[j])
        xyz = mix(xyz, total / degree[:, None], 0.51 * weight[:, None])
    # Blend the skin immediately below the dry roll into the chin.
    x, y, z = xyz.T
    pad = smooth(13, 3, abs(x - center)) * smooth(-82, -84, y) * smooth(-87, -85, y)
    pad *= smooth(28, 35, z) * h.g["skin_exterior"]
    pad[strips.perimeter()] = 0
    xyz += pad[:, None] * [0, 0.72, 1.67]
    ids = np.union1d(strips.perimeter(), np.flatnonzero(patch + pad))
    p = fitted.copy()
    p[ids] = frame.original(xyz[ids] * 0.001)
    return p


def lip_faces(h, head):
    """Include the entire vermilion, wet margins and both cheek transitions."""
    lip = h.g["upper_lip"] | h.g["lower_lip"]
    rim = lip_loops(h)
    lip[rim.perimeter()] = True
    tips = head.xyz[anchors(head, rim.upper[[0, -1]])]
    near = np.linalg.norm(head.xyz[:, None] - tips, axis=2).min(1) < CORNER_RADIUS_M
    patch = lip[head.source] | (near & h.g["skin_exterior"][head.source])
    faces = head.faces
    selected = patch[faces].any(1)
    skin = (h.g["skin_exterior"][head.source] & (head.uv[:, 1] > 0.1))[faces].all(1)
    # Include the first complete transition into the philtrum and chin.
    support = np.isin(faces, faces[selected & skin]).any(1)
    return faces[selected | (support & skin)]


def _support(p, d, exterior):
    """Preserve mandibular and mental pad volume under the moving lower lip."""
    x, y, z = p.T
    jaw, close = (d[CHANNELS.index(name)] for name in ("jawOpen", "mouthClose"))
    jaw *= 0.825
    support = smooth(29, 10, abs(x)) * smooth(2, 28, z) * exterior
    pad = support * smooth(-72, -84, y) * smooth(-125, -101, y)
    jaw += pad[:, None] * [0, 3.65, 4.4]
    close[:] = pad[:, None] * [0, 1.95, 2.45]
    chin = smooth(-71, -86, y) * smooth(-126, -104, y) * smooth(32, 14, abs(x)) * smooth(4, 29, z)
    jaw[:, 2] += 3 * chin
    d[CHANNELS.index("tongueOut"), :, 2] += 0.75 * chin
    fold = smooth(-68, -78, y) * smooth(-119, -92, y) * smooth(36, 16, abs(x)) * smooth(3, 26, z)
    for suffix, sign in (("Left", 1), ("Right", -1)):
        w = 1.9 * fold * smooth(-14, 14, x * sign)
        smile = d[CHANNELS.index("mouthSmile" + suffix)]
        smile *= 0.78
        smile += np.c_[0.015 * x * w, -0.2 * w, w]
        d[CHANNELS.index("mouthFrown" + suffix)] *= 0.68
    for name in ("mouthFunnel", "mouthPucker"):
        d[CHANNELS.index(name)] *= [0.67, 0.73, 0.66]
    d[CHANNELS.index("mouthShrugLower")] = (support * smooth(-106, -85, y) * smooth(-45, -77, y))[:, None] * [
        0,
        6.1,
        0.86,
    ]
    d[CHANNELS.index("mouthRollLower")].fill(0)


def _lower_returns(rows, jaw, press, aperture, arc, span):
    """Slide the exposed fold without turning the wet margin inside out.

    The rim cancels exactly at matching weights. Under a stronger press
    the first two folds slide behind the upper lip until the third lands
    on the seam. A small, graded setback keeps the moving folds between
    the buccal lining and the upper margin during that handoff.
    """
    opening, closure = jaw + aperture, press - aperture
    yield opening, closure
    pad = _lower_pad(span)
    tuck = smooth(0.184, 0.408, span)
    roll = smooth(0.182, 0.43, span)
    # Travel decreases towards the dry edge. Set back the widest part
    # of the roll before it reaches the upper wall, including on the
    # diagonal edges between stations. The third travel is exactly zero.
    fractions = (0.675 - 0.062 * pad, 0.312 - 0.070 * pad, 0.0)
    compression = smooth(0.07, 0.36, span)
    relief = smooth(0.19, 0.405, span)
    lifts = (0.57, 0.57 - 0.085 * relief, 0.57 - 0.18 * relief + 0.145 * smooth(0.315, 0.48, span))
    # Setback per mm, extra setback over the pads and eversion in mm.
    # The second fold follows the wider roll at the canines. Tie more
    # of its setback to travel so the pad stays clear of the lining.
    profile = ((0.164, 1.12, 0.48), (0.380, 2.40, 1.00), (0.0, 0.0, 1.25))
    for k, (fraction, lift, shape) in enumerate(zip(fractions, lifts, profile, strict=True), 1):
        slope, setback, bulge = shape
        height = rows[0, :, 1] - rows[k, :, 1]
        depth = rows[k, :, 2] - rows[0, :, 2]
        travel = _GAPE_MM * arc * fraction
        closure = press + np.c_[0 * arc, travel + height, -slope * travel - depth - setback * tuck]
        closure[[0, -1]] = 0
        rise = height * lift * compression
        forward = bulge * roll - 0.131 * rise - 0.026 * arc
        yield opening + np.c_[0 * arc, rise, forward], closure
    # Keep the visible lower lip supported when the jaw is closed.
    rise = 0.938 * (rows[0, :, 1] - rows[_PRESSED_ROW, :, 1])
    closure = press + np.c_[0 * arc, rise, -0.38 * (arc + pad)]
    closure[[0, -1]] = 0
    yield opening + (arc**4)[:, None] * [0, 4.58, 0], closure


def _arch_motion(p, d, strips):
    """Solve in one common arc coordinate, then evaluate each strip at its physical abscissae."""
    from scipy.ndimage import gaussian_filter1d

    rim = strips.row(0)
    seam = p[rim.lower]
    s = _stations(seam)
    x = seam[:, 0] - seam[len(s) // 2, 0]
    width = abs(x)
    span = np.minimum(s, 1 - s)
    # Ease the first millimetres without narrowing the working aperture
    # at the canines. Every interior station opens immediately.
    arc = np.sin(np.pi * span) ** (1.25 - 0.19 * smooth(0, 0.18, span))
    center = smooth(23, 4, width)
    mouth = 0.5 * (d[:, rim.upper[_KNOTS]] + d[:, rim.lower])
    motion = gaussian_filter1d(mouth, 1.05, axis=1, mode="nearest")
    for key in (
        "mouthLeft",
        "mouthRight",
        "jawLeft",
        "jawRight",
        "mouthRollUpper",
        "mouthStretchLeft",
        "mouthStretchRight",
    ):
        motion[CHANNELS.index(key), :, 2] *= 0.66
    for suffix in ("Left", "Right"):
        motion[CHANNELS.index("mouthSmile" + suffix), :, 2] *= 0.61
    for suffix, sign in (("Left", 1), ("Right", -1)):
        # Follow the convex arch instead of sweeping the far corner
        # across the canines during a lateral shift.
        shift = motion[CHANNELS.index("mouth" + suffix)]
        far = smooth(2, 20, -sign * x)
        shift[:, 0] = shift[:, 0] * (1 - 0.34 * far) + sign * 1.6 * (1 - far)
        shift[:, 2] += 3.6 * far
    for suffix, sign in (("Left", 1), ("Right", -1)):
        motion[CHANNELS.index("jaw" + suffix), :, 2] += 2.30 * smooth(0, 20, -sign * x)
    motion[CHANNELS.index("mouthPucker")] = np.c_[-0.235 * x, -1.85 * center, 7.0 + center]
    motion[CHANNELS.index("mouthShrugLower")] = center[:, None] * [0, 6.1, 0.86]
    elevations = np.sin(np.pi * span) ** 1.65
    blade = smooth(0.0, 0.34, span)
    funnel = (1 - (width / 17.4) ** 2).clip(0) ** 1.65
    jaw = np.c_[0 * x, -5.25 + 6.00 * arc, -1.6 - 1.4 * center]
    aperture = (_GAPE_MM * arc)[:, None] * [0, -1, _SEAL_SLOPE]
    press = arc[:, None] * [0, -2.15, 1.35]
    press[:, 2] += 1.95 * smooth(0.135, 0.39, span) - 1.04 * smooth(7, 0, width)
    lower = _lower_returns(p[strips.lower], jaw, press, aperture, arc, span)
    for half, travel in enumerate(([(jaw, press)] * 5, lower)):
        sign = 1 - 2 * half
        rows = []
        for k, (opened, closed) in enumerate(travel):
            row = motion.copy()
            row[CHANNELS.index("jawOpen")] = opened
            row[CHANNELS.index("mouthClose")] = closed
            row[CHANNELS.index("tongueOut")] = blade[:, None] * ([0, -5.35, 0.65] if half else [0, 0.60, 0])
            row[CHANNELS.index("mouthFunnel")] = np.c_[
                -0.168 * x, -0.73 * center + sign * 5.25 * funnel, 5.8 + 0.6 * center
            ]
            lift = ([0.20, 0.32, 0.76, 1.44, 1.25] if half else [1.35, 1.32, 1.28, 0.92, 0.32])[k]
            tuck = [5.15, 5.0, 4.8, 4.0, 2.2][k] if half else 0
            row[CHANNELS.index("mouthRollLower")] = smooth(19, 3, width)[:, None] * [0, lift, -tuck]
            for suffix, side in (("Left", 1), ("Right", -1)):
                pull = (elevations * smooth(-7, 7, side * x))[:, None]
                row[CHANNELS.index("mouthUpperUp" + suffix)] = (1 - half) * pull * [0, 8.9, 0.80]
                row[CHANNELS.index("mouthLowerDown" + suffix)] = half * pull * [0, -9.25, 0.35]
            # Let open vowels evert the margin while the dry edge retains
            # support from the muzzle and the mental pad.
            weight = ((0, 0, 0.026, 0.071, 0.17) if half else (0, 0, 0.035, 0.15, 0.32))[k]
            for name in ("mouthPucker", "mouthFunnel"):
                row[CHANNELS.index(name), :, 0] *= 1 - weight * smooth(0.14, 0.30, span)
                row[CHANNELS.index(name), :, 1] *= 1 - weight * smooth(0.16, 0.35, span)
                row[CHANNELS.index(name), :, 2] *= 1 - weight * smooth(0.14, 0.4, span)
            rows.append(row)
        yield np.stack(rows, axis=1)


def _strip_motion(p, d, strips, boundary):
    rim = strips.row(0)
    seam = p[rim.lower, 0]
    target = np.empty_like(d)
    for half, (ids, samples) in enumerate(zip(strips, _arch_motion(p, d, strips), strict=True)):
        target[:, ids[0]] = samples[:, 0] if half else _upper_samples(samples[:, 0])
        # A displacement defined on the initial curve is evaluated on the
        # actual lip surface. Offset columns must not displace short edges
        # across each other when the opening is steep at the commissure.
        # Carry the same field through the first ring of skin. This also
        # supports the short outward-facing triangles beside each tip.
        extra = boundary[(p[boundary, 1] < p[rim.lower[0], 1]) == bool(half)]
        for k, band in enumerate([*ids[1:], extra]):
            x = p[band, 0].clip(seam[-1], seam[0])
            j = np.searchsorted(-seam, -x).clip(1, len(seam) - 1)
            t = (x - seam[j - 1]) / (seam[j] - seam[j - 1])
            row = samples[:, min(k + 1, 4)]
            target[:, band] = mix(row[:, j - 1], row[:, j], t[:, None])
    return target


def _outer_support(p, d, strips, adjacent):
    """Distribute the outer roll into the mental pad and the philtrum.

    At the short edges just beyond the lip a nearest-neighbour falloff
    alone can spend the entire excursion of several controls in one face.
    Interpolate the dry border at the actual abscissa, then spread its
    vertical travel over the height of the underlying soft tissue.
    """
    idx = np.union1d(adjacent, strips.lower[2:])
    x, y, z = p[idx].T
    support = smooth(28, 17, abs(x)) * smooth(-79, -84, y) * smooth(-108, -92, y) * smooth(8, 26, z)
    lower = strips.lower[-1]
    for name in (
        "mouthLowerDownLeft",
        "mouthLowerDownRight",
        "mouthFunnel",
        "mouthStretchLeft",
        "mouthStretchRight",
    ):
        dy = d[CHANNELS.index(name), :, 1]
        descent = np.interp(-x, -p[lower, 0], dy[lower]) * (0.27 + 0.73 * smooth(-104, -81, y))
        dy[idx] = mix(dy[idx], descent, support)

    idx = np.union1d(adjacent, strips.upper[1:])
    x, y, z = p[idx].T
    support = smooth(25, 11, abs(x)) * smooth(-44, -49, y) * smooth(-70, -64, y) * smooth(10, 27, z)
    upper = strips.upper[-1]
    for name in ("mouthUpperUpLeft", "mouthUpperUpRight"):
        dy, dz = d[CHANNELS.index(name), :, 1:].T
        lift = np.interp(-x, -p[upper, 0], dy[upper]) * ((-y - 40) / 30).clip(0, 1)
        dy[idx] = mix(dy[idx], lift, support)
        dz[idx] = mix(dz[idx], 0.09 * lift, 0.72 * support)
    for name in ("mouthFunnel", "mouthPucker"):
        dz = d[CHANNELS.index(name), :, 2]
        forward = np.interp(-x, -p[upper, 0], dz[upper]) * ((-y - 44) / 13.5).clip(0, 1)
        dz[idx] = mix(dz[idx], forward, support)


def lip_support(h, skin, p, lip):
    """All triangles shading the lip, plus the surrounding mobile skin in mm."""
    x, y, z = p.T
    outside = h.g["skin_exterior"][skin.source] & (skin.uv[:, 1] > 0.1)
    # Keep the far edge of the falloff in the solve. Otherwise the last
    # vertex under the nose can simply move a fold into its next neighbor.
    mobile = outside & (abs(x) < 47) & (y < -39) & (y > -114) & (z > 6)
    incident = np.isin(skin.faces, lip).any(1)
    selected = incident | mobile[skin.faces].all(1)
    return skin.faces[selected], incident[selected]


def _fit_support(p, motion, region, frontal, fixed):
    """Constrain the falloff into the philtrum and chin, keeping the vermilion fixed.

    Several simultaneous pulls can exhaust the space on a short cheek
    edge. Project only the deficits onto the signed area gradient, shared
    among the active controls. Both forward and rest-oriented projections
    matter on the slopes of the labiomental fold.
    """
    free = ~np.isin(np.arange(len(p)), fixed)
    movable = free[region].any(1)
    active_faces = movable
    flags = np.array(list(itertools.product((0.0, 1.0), repeat=len(motion))))
    for _ in range(32):
        faces = region[active_faces]
        a, b, c = p[faces].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        axis = np.stack((np.broadcast_to([0, 0, 1], normal.shape), unit(normal)), axis=1)
        # The nose and underside of the jaw turn away from the camera
        # naturally. Preserve their own orientation in both projections.
        outer = ~frontal[active_faces]
        axis[outer, 0] = axis[outer, 1]
        # Double areas in mm^2. Aim for a fifth of each rest projection,
        # up to one square mm. Reserve the maximum quadratic excursion
        # between corners of the control box, as in the decoded audit.
        required = np.minimum(2.0, 0.20 * (normal[:, None] * axis).sum(-1))
        x, y, z = motion[:, faces].transpose(2, 0, 1, 3)
        u, v = y - x, z - x
        diagonal = np.einsum("ifd,fkd->ifk", np.cross(u, v), axis)
        required += np.maximum(diagonal, 0).sum(0) * 0.25
        left = b - a + np.einsum("wi,ifd->wfd", flags, u, optimize=True)
        right = c - a + np.einsum("wi,ifd->wfd", flags, v, optimize=True)
        areas = np.einsum("wfd,fkd->wfk", np.cross(left, right), axis)
        worst = areas.argmin(0)
        loss = required - areas.min(0)
        active = np.argwhere(loss > 0.002)
        if not len(active):
            break
        for face, side in active[np.argsort(-loss[tuple(active.T)])]:
            ids = faces[face]
            weight = flags[worst[face, side]]
            n = axis[face, side]
            q = p[ids] + np.einsum("i,ijd->jd", weight, motion[:, ids])
            gap = required[face, side] - np.dot(np.cross(q[1] - q[0], q[2] - q[0]), n)
            if gap <= 0:
                continue
            gradient = np.cross(q[[1, 2, 0]] - q[[2, 0, 1]], n) * free[ids, None]
            step = weight[:, None, None] * gradient
            require(np.sum(step**2) > 0, "Singular lip support")
            motion[:, ids] += 1.10 * gap * step / np.sum(step**2)
        # Only adjacent faces can acquire a new deficit.
        active_faces = movable & np.isin(region, faces[active[:, 0]]).any(1)


def _lip_falloff(h, skin, p, d, strips, border, target, exterior):
    """Extend the outermost displacement correction on the connected skin."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    patch = np.union1d(strips.perimeter(), border)
    faces = skin.faces[exterior[skin.faces].all(1)]
    edges = np.vstack([faces[:, [k, (k + 1) % 3]] for k in range(3)])
    i, j = np.unique(np.sort(edges, axis=1), axis=0).T
    graph = csr_matrix((np.linalg.norm(p[i] - p[j], axis=1), (i, j)), shape=(len(p),) * 2)
    distances = dijkstra(graph, directed=False, indices=border, limit=23)
    near = distances.min(0)
    zone = np.flatnonzero((near < 22) & ~np.isin(np.arange(len(p)), patch))
    dist = distances[:, zone]
    influence = np.exp(-0.5 * ((dist - near[zone]) / 3.6) ** 2) / dist.clip(0.15) ** 2
    influence /= influence.sum(0).clip(1e-20)
    influence *= smooth(22, 1.5, near[zone]) * smooth(-46, -62, p[zone, 1])
    # The roll terminates at the labiomental fold. It must not pull
    # the chin backwards as the vermilion rotates behind the teeth.
    roll = CHANNELS.index("mouthRollLower")
    target[roll, patch] *= smooth(-89.5, -81.5, p[patch, 1])[:, None]
    delta = target[:, border] - d[:, border]
    d[:, zone] += np.einsum("nz,cnk->czk", influence, delta)
    d[roll, zone] *= smooth(-89.5, -81.5, p[zone, 1])[:, None]
    # At full opening the buccal fold needs to follow the mandible,
    # particularly when the two pursing muscles narrow the aperture.
    x, y, z = p[zone].T
    cheek = smooth(32, 18, abs(x)) * smooth(4, 18, z)
    cheek *= smooth(22, 9, near[zone]) * smooth(-76, -89, y)
    d[CHANNELS.index("jawOpen"), zone, 1] -= 3.20 * cheek
    for name in ("mouthPucker", "mouthFunnel"):
        d[CHANNELS.index(name), zone, 1] -= 1.25 * cheek
    # Terminate protrusion at the nasal floor. The neutral setback of
    # the arch already supplies the offset there. Blending in the old
    # forward curl a second time can turn the philtrum inside out.
    falloff = smooth(-46, -61, p[patch, 1])
    for name in ("mouthPucker", "mouthFunnel"):
        d[CHANNELS.index(name), patch, 2] = 0.0
    d[:, patch] = mix(d[:, patch], target[:, patch], falloff[:, None])
    _outer_support(p, d, strips, np.r_[border, zone])
    # The reduction is not mirror symmetric. Ease residual gradients on
    # each actual cheek graph while holding all contact and border knots.
    tip = p[strips.upper[0, [0, -1]]]
    distance = np.linalg.norm(p[zone, None] - tip, axis=2).min(1)
    cheek = zone[distance < 15]
    weights = (graph + graph.T).tocsr()[cheek]
    weights.data = 1 / (weights.data**2).clip(0.1)
    weights = weights.multiply(1 / weights.sum(axis=1).A.clip(1e-12))
    avg = weights @ d.transpose(1, 0, 2).reshape(len(p), -1)
    fade = 0.8 * smooth(15, 7, distance[distance < 15])
    d[:, cheek] = mix(d[:, cheek], avg.reshape(len(cheek), len(d), 3).transpose(1, 0, 2), fade[:, None])

    # Account for every triangle contributing to a transition normal.
    region, frontal = lip_support(h, skin, p, lip_faces(h, skin))
    controls = [CHANNELS.index(name) for name in LIP_CONTROLS]
    support = d[controls]
    _fit_support(p, support, region, frontal, strips.perimeter())
    d[controls] = support


def _lower_normals(skin, lower, p, frame):
    """Round the shading frame of the lower lip across the sliding folds.

    Smooth the lateral turn independently of the pitch through the roll.
    Mirrored columns share an arc station even on the asymmetric dry edge.
    Fade back to the fitted tangent before the two lips meet at each tip.
    """
    from scipy.ndimage import gaussian_filter1d

    s = _stations(p[lower[0]])
    span = np.minimum(s, 1 - s)
    lateral = smooth(0.09, 0.22, span)
    vertical = smooth(0.08, 0.34, span)
    for row, angle in zip(lower, np.deg2rad([39, 33, 21, 10, -12]), strict=True):
        x, y, z = (skin.normal[row] @ frame.rotation.T).T
        yaw = np.arctan2(x, z)
        paired = 0.5 * (yaw - yaw[::-1])
        yaw = mix(yaw, gaussian_filter1d(paired, 4.6, mode="nearest"), lateral)
        pitch = mix(np.arctan2(y, np.hypot(x, z)), angle, vertical)
        horizontal = np.cos(pitch)
        normal = np.c_[horizontal * np.sin(yaw), np.sin(pitch), horizontal * np.cos(yaw)]
        skin.normal[row] = normal @ frame.rotation


def articulate_lips(h, skin, frame):
    """Construct the final supported motion field and the exact float32 seal."""
    strips = _lip_rings(h).anchored(skin)
    p = frame.local(skin.xyz) * 1000
    d = skin.morph.astype(float) @ frame.rotation.T * 1000
    exterior = h.g["skin_exterior"][skin.source]
    _lower_normals(skin, strips.lower, p, frame)
    _support(p, d, exterior)
    ids = strips.perimeter()
    border = np.setdiff1d(skin.faces[np.isin(skin.faces, ids).any(1)], ids)
    target = _strip_motion(p, d, strips, border)
    _lip_falloff(h, skin, p, d, strips, border, target, exterior)
    # Quantize the contact ONCE in exported coordinates. Independent
    # float32 rounding on either side would straddle the opposing fold.
    upper, lower = contact_pairs(strips.row(0))
    press, jaw = (d[CHANNELS.index(name)] for name in ("mouthClose", "jawOpen"))
    rest = frame.world(skin.xyz).astype(np.float32)
    paired = np.stack((upper[1:-1], strips.lower[_PRESSED_ROW, 1:-1]))
    goal = (rest[paired[0]] + press[paired[0]] * 0.001).astype(np.float32)
    press[paired] = (goal - rest[paired]).astype(float) * 1000
    step = float(np.spacing(np.float32(_GAPE_MM * 0.001))) * 1000
    jaw[upper] = np.rint(jaw[upper] / step) * step
    jaw[lower] = np.rint(jaw[lower] / step) * step
    press[lower] = press[upper] + jaw[upper] - jaw[lower]
    skin.morph = skin.morph.astype(float)
    skin.morph[:, exterior] = d[:, exterior] * 0.001 @ frame.rotation
