"""Rotating ocular surfaces in the forward-facing, eye-relative fit frame.

Lengths are millimetres. The iris is a shallow pigment layer behind the
wet shell. Its UVs describe physical radii, independent of mesh density.
"""

from __future__ import annotations

import numpy as np
from avatar_rig_kit._portrait import mix, require, smooth, split_uv, unit

from avatar_portrait_gnm.subject_config import default_subject_config

_EYE_CFG = default_subject_config().eye_calibration
IRIS_UV_CENTER = list(_EYE_CFG.iris_uv_center)
IRIS_UV_RADIUS = _EYE_CFG.iris_uv_radius
IRIS_MM = _EYE_CFG.iris_mm
GLOBE_MM = _EYE_CFG.globe_mm
CORNEA_MM = _EYE_CFG.cornea_mm
DOME_MM = _EYE_CFG.dome_mm
APEX_MM = _EYE_CFG.apex_mm
PIGMENT_MM = _EYE_CFG.pigment_mm
IRIS_APEX_MM = np.sqrt(PIGMENT_MM**2 - IRIS_MM**2) + _EYE_CFG.iris_apex_offset_mm


def _cornea(h, ids, joint):
    # Preserve the GNM meridians and pole, expressed in an orthonormal
    # frame. In particular, neither the profile camera's roll nor the
    # temporal canthus offset describes a rotation of the globe.
    rays = unit(h.xyz[ids] - h.model["template_joint_positions"][joint])
    axis = rays[rays[:, 2].argmax()]
    right = unit(np.cross([0, 1, 0], axis))
    rays = rays @ np.stack((right, np.cross(axis, right), axis)).T
    # Reuse the existing 24-point peripheral rings for the temporal
    # return. At full inward gaze the outer canthus sees past 130 degrees
    # in the joint frame. Keep the dome sampling unchanged.
    theta = np.arccos(rays[:, 2].clip(-1, 1))
    sweep = np.interp(np.rad2deg(theta), [32, 51, 75, 101, 180], [32, 62, 99, 139, 180])
    phi = np.deg2rad(np.where(theta <= np.deg2rad(32), np.rad2deg(theta), sweep))
    shell = GLOBE_MM * np.column_stack((unit(rays[:, :2]) * np.sin(phi[:, None]), np.cos(phi)))
    shell[np.argmin(theta)] = [0, 0, GLOBE_MM]
    # Use the exposed envelope of two intersecting spheres. The smaller
    # sphere ends at the limbus. A single narrow blend in the *normals*
    # softens that curvature change without flattening the apex.
    r2 = np.sum(shell[:, :2] ** 2, axis=1)
    cap = APEX_MM - CORNEA_MM + np.sqrt(np.maximum(0, CORNEA_MM**2 - r2))
    front = (shell[:, 2] > 0) & (r2 < CORNEA_MM**2)
    shell[front, 2] = np.maximum(shell[front, 2], cap[front])
    return shell


def _interior(uv):
    # Use the original chart only for angular order and ring membership.
    # Redistribute the tightly clustered GNM stroma loops over the disk.
    xy = uv - IRIS_UV_CENTER
    radii, row = np.unique(np.linalg.norm(xy, axis=1).round(4), return_inverse=True)
    require(len(radii) == 18, "Unexpected GNM iris rings")
    iris = np.array([0, 1.43, 1.68, 2.55, 3.49, 4.36, 4.94, 5.29, IRIS_MM])
    # Continue the sclera monotonically around the equator. Using projected
    # XY there would double back and paint the iris on the back of the eye.
    theta = np.r_[np.arcsin(iris / PIGMENT_MM), np.deg2rad([33, 40, 48, 57, 67, 78, 89, 101, 113])]
    rho = PIGMENT_MM * np.sin(theta[row])
    z = PIGMENT_MM * np.cos(theta[row])
    disk = row < len(iris)
    z[disk] = IRIS_APEX_MM - 0.47 * (rho[disk] / IRIS_MM) ** 2
    return np.column_stack((unit(xy) * rho[:, None] * [1, -1], z))


def globe_geometry(h, side):
    """Yield the same two layers for fitting and for the exported shading frames."""
    mask = h.g[side + "_eye"]
    for key, layer in (("eye_interiors", "Interior"), ("eye_exteriors", "Cornea")):
        selected = mask & h.g[key]
        if layer == "Interior":
            src, uv, _ = split_uv(h, selected[h.faces].all(1))
            require(len(src) == selected.sum() == len(np.unique(src)), "Split iris meridian")
            surface = _interior(uv)
        else:
            src = np.flatnonzero(selected)
            surface = _cornea(h, src, 2 + int(side == "right"))
        yield layer, src, surface


def ocular_frame(surface, layer):
    """Return analytical normals and a seam-free polar chart for the iris."""
    xy, z = surface[:, :2], surface[:, 2]
    r = np.linalg.norm(xy, axis=1)
    if layer == "Cornea":
        cap = unit(surface - [0, 0, APEX_MM - CORNEA_MM])
        weight = smooth(6.25, 5.52, r) * (z > 0)
        return unit(mix(unit(surface), cap, weight[:, None])), None
    # Retain the same number of texels per mm through the entire iris.
    # Outside it, use a logarithmic shoulder to reserve space for vessels
    # near the limbus without clipping the posterior cap at the atlas edge.
    angle = np.arctan2(r, z)
    offset = np.maximum(0, angle - np.arcsin(IRIS_MM / PIGMENT_MM))
    outer = IRIS_UV_RADIUS + (0.493 - IRIS_UV_RADIUS) * np.log1p(12 * offset) / np.log1p(12 * 1.47)
    disk = (r <= IRIS_MM + 1e-6) & (z > 0)
    rho = np.where(disk, r * IRIS_UV_RADIUS / IRIS_MM, outer)
    uv = IRIS_UV_CENTER + unit(xy) * rho[:, None] * [1, -1]
    pupil = z.argmax()
    uv[pupil] = IRIS_UV_CENTER
    iris = unit(np.column_stack((xy * (0.94 / IRIS_MM**2), np.ones(len(r)))))
    # Match the peripheral sclera to the wet conjunctiva. A raw sphere
    # normal goes edge-on and creates a vertical band at each canthus.
    sclera = unit(surface) + smooth(0.55, 1.48, angle)[:, None] * [0, 0, 1.32]
    return unit(mix(iris, unit(sclera), smooth(0.40, 0.62, angle)[:, None])), uv


def _polar_field(rng, turns, radius, columns, rows):
    """Cubic interpolation of independent knots around a closed circle."""
    import cv2

    field = rng.standard_normal((rows + 6, columns), dtype=np.float32)
    return cv2.remap(
        field,
        (turns * columns).astype("f"),
        (2 + radius * rows).astype("f"),
        cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_WRAP,
    )


def _stroma(rng, r, a, observed, *, eye_cfg=None):
    cfg = _EYE_CFG if eye_cfg is None else eye_cfg
    # Wind each bundle separately. Local shear and splitting are strongest
    # near the collarette, where the two radial fiber systems meet.
    def field(cols, rows, shift=0.0):
        return _polar_field(rng, a + shift, r, cols, rows)

    cloud = field(27, 6)
    fleck = field(127, 31)
    lace = field(52, 11)
    warp = 0.0057 * field(19, 4) + 0.0019 * field(57, 8) + 0.00047 * fleck
    split = 0.0015 * field(99, 8)
    fibers = field(239, 7, warp) + 0.68 * field(461, 12, warp + split)
    bundles = field(88, 6, 0.67 * warp)
    tint = field(35, 5, warp)
    # Fuchs' crypts interrupt the fibers with dark irregular openings.
    # Light picks up the frayed edge, leaving the lumen translucent.
    band = 0.415 + 0.038 * field(28, 2) + 0.024 * lace + 0.012 * fibers
    distance = r - band
    holes = 0.65 * bundles + 0.61 * lace + 0.23 * fleck + 0.21 * fibers
    crypts = smooth(0.78, 1.54, holes) * (0.42 + 0.58 * np.exp(-(((distance - 0.10) / 0.18) ** 2)))
    fringe = np.exp(-(((holes - 0.69) / 0.25) ** 2))
    relief = 10 * cloud + 8 * bundles + 9 * fibers + 4 * fleck - 36 * crypts + 8 * fringe
    slate = np.array(cfg.stroma_slate_rgb) + 0.45 * (observed - 124)
    blue = slate + relief[..., None] + tint[..., None] * [6.0, 2.0, -3.0]
    gold = np.array(cfg.stroma_gold_rgb) + (0.81 * relief + 5 * lace)[..., None]
    feather = (0.57 + 0.08 * bundles + 0.05 * lace).clip(0.30, 0.77)
    warmth = feather * smooth(0.065, -0.092, distance) + 0.10 * smooth(0.36, 0.03, distance)
    pigment = mix(blue, gold, warmth[..., None])
    pigment += (16 * np.exp(-((distance / 0.021) ** 2)) - 12 * np.exp(-(((distance - 0.044) / 0.026) ** 2)))[
        ..., None
    ]
    # A translucent limbus. Avoid a separate hard outline on either side
    # of the chart boundary, including after ETC1S mip generation.
    edge = r + 0.005 * tint + 0.0035 * bundles
    border = np.array(cfg.limbus_border_rgb) + (5 * cloud + 3 * fibers)[..., None]
    pigment = mix(pigment, border, smooth(0.80, 0.991, edge)[..., None])
    pupil = smooth(0.253, 0.274, r + 0.0015 * fleck)
    pigment = mix(np.array(cfg.pupil_rgb), pigment.clip(38, 208), pupil[..., None])
    return pigment, edge


def _vessels(rng, size):
    """Fine, tapering episcleral branches growing inward from the periphery."""
    import cv2

    scale = 3
    canvas = np.zeros((size * scale, size * scale), np.uint8)
    origin = size * scale * np.asarray(IRIS_UV_CENTER)

    def branch(start, angle, length, strength, fork):
        pos = start.copy()
        heading = angle
        for j in range(length):
            heading += 0.14 * (angle - heading) + rng.normal(0, 0.22)
            new = pos + np.array([np.cos(heading), np.sin(heading)]) * (1.75 * scale)
            opacity = strength * (1 - j / length) ** 0.65
            cv2.line(
                canvas,
                tuple(pos.round().astype(int)),
                tuple(new.round().astype(int)),
                round(opacity * 255),
                2 if fork else 1,
                cv2.LINE_AA,
            )
            if fork and j == length // 3:
                branch(pos, heading + rng.choice([-0.55, 0.55]), length // 2, 0.65 * opacity, False)
            pos = new

    for angle in rng.uniform(-np.pi, np.pi, 56):
        root = origin + np.array([np.cos(angle), np.sin(angle)]) * (size * scale * 0.497)
        branch(root, angle + np.pi + rng.normal(0, 0.20), rng.integers(23, 47), rng.uniform(0.32, 0.96), True)
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def iris_texture(front, rim, side, size=512, *, subject=None):
    """Delit, independent irises with a pigment palette from the lower stroma."""
    eye_cfg = _EYE_CFG if subject is None else subject.eye_calibration
    center = rim.mean(0)
    radius = np.linalg.norm(rim - center, axis=1).mean()
    y, x = np.ogrid[: front.shape[0], : front.shape[1]]
    radial = np.hypot(x - center[0], y - center[1]) / radius
    lit = (y > center[1]) & (radial > 0.52) & (radial < 0.80)
    observed = np.median(front[lit], axis=0)
    rng = np.random.default_rng({"L": eye_cfg.left_seed, "R": eye_cfg.right_seed}[side])
    v = (np.arange(size, dtype=np.float32) + 0.5) / size
    u = np.asarray(eye_cfg.iris_uv_center)
    x, y = np.meshgrid((v - u[0]) / eye_cfg.iris_uv_radius, (v - u[1]) / eye_cfg.iris_uv_radius)
    r, turns = np.hypot(x, y), np.arctan2(y, x) / (2 * np.pi)
    pigment, edge = _stroma(rng, r, turns, observed, eye_cfg=eye_cfg)
    # No illumination is attached to the moving globe. The vessels thin
    # toward the limbus and neither the tear duct nor a glint is painted on.
    flush = smooth(1.065, 1.36, r)
    wash = _polar_field(rng, turns, r, 39, 11) + 0.45 * _polar_field(rng, turns, r, 123, 37)
    ivory = np.array(eye_cfg.sclera_ivory_rgb) + flush[..., None] * [-8, -16, -14]
    ivory += (2.15 * wash)[..., None] * [0.54, 0.88, 1.0]
    ivory += (_vessels(rng, size) * smooth(1.055, 1.17, r))[..., None] * [8, -40, -32]
    return mix(pigment, ivory, smooth(0.942, 1.102, edge)[..., None])
