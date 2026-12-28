"""Fit the portrait hairline and author guide paths in eye-relative meters."""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from avatar_rig_kit._gnm_io import (
    EYE_ANCHOR,
    WORK,
    Frame,
    Head,
    cache,
    check_reference,
    check_style,
    crops,
    dump,
    read_part,
    save,
    style_path,
)
from avatar_rig_kit._portrait import Part, angles, mix, polar, sample, smooth, unit
from avatar_rig_kit.hair_card_gen import HairGuide


def hair_samples(photos):
    """Inboard swatches in the two calibrated 768 px views, away from the ear and backdrop."""
    import cv2

    regions = {
        "front": [
            [158, 157],
            [226, 76],
            [289, 43],
            [365, 25],
            [463, 36],
            [539, 73],
            [605, 163],
            [538, 138],
            [474, 110],
            [302, 109],
            [219, 141],
        ],
        "right": [
            [36, 327],
            [87, 213],
            [168, 133],
            [286, 74],
            [390, 34],
            [478, 50],
            [550, 103],
            [519, 130],
            [416, 157],
            [347, 236],
            [297, 347],
            [175, 369],
            [46, 425],
        ],
    }
    result = {}
    for (view, polygon), photo in zip(regions.items(), photos, strict=True):
        mask = np.zeros(photo.shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.array(polygon, np.int32)], 1)
        color = photo[mask > 0, :3]
        samples = np.quantile(color, [0.15, 0.50, 0.85], axis=0)
        result[view] = {"polygonPx": polygon, "sampleCount": len(color), "rgb": samples.tolist()}
    return result


def hair_palette(reference_image=None, style_image=None):
    from PIL import Image

    photos = crops(reference_image)
    views = hair_samples(photos)
    resolved_style = style_path(style_image)
    style_digest = check_style(resolved_style)
    # Use clean inboard patches. Sample both sides of the key, lifting the
    # darker image values to reflectance before the studio relights the hair.
    boxes = [
        [463, 124, 669, 214],
        [140, 660, 256, 945],
        [903, 555, 956, 928],
        [148, 1105, 310, 1390],
        [853, 1046, 978, 1147],
    ]
    with Image.open(resolved_style) as style:
        samples = np.array(
            [np.quantile(np.array(style.crop(box)), [0.15, 0.50, 0.85], axis=(0, 1)) for box in boxes]
        )
    root = 0.72 * samples[0, 1] + 0.28 * np.mean([v["rgb"][1] for v in views.values()], 0)
    length = samples[1:3, 1].mean(0)
    tips = samples[3:, 2].mean(0)
    ramp = np.array([root, length, tips]) * [[1.12, 1.12, 1.10], [1.28, 1.29, 1.29], [1.33, 1.36, 1.42]]
    dump(
        WORK / "palette.json",
        {
            "referenceSha256": check_reference(reference_image),
            "styleSha256": style_digest,
            "styleSamples": [
                {"boundsPx": box, "rgb": rgb.tolist()} for box, rgb in zip(boxes, samples, strict=True)
            ],
            "quantiles": [0.15, 0.50, 0.85],
            "views": views,
            "ashBlondeRgb": ramp.tolist(),
        },
    )


def skull_field():
    """A smooth radial field of the individual cranium, excluding protruding ears."""
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import ConvexHull

    h, frame = Head(), Frame()
    p = frame.local(cache("neutral")["xyz"])
    center = np.array([0.0, 0.009, -0.062])
    # Exclude the bridge of the nose, orbits, and lower neck. This convex
    # envelope is used for dressing only. It never replaces the skin surface.
    keep = h.g["skin_exterior"] & ~h.g["ears"] & (p[:, 1] > -0.100)
    keep &= (p[:, 1] > 0.022) | (p[:, 2] < -0.012)
    planes = ConvexHull(p[keep] - center).equations
    e, a = np.mgrid[-90:91, -180:180]
    rays = polar(a, e).reshape(-1, 3)
    dual = planes[:, :3] / -planes[:, 3:]
    radius = np.concatenate([1.0 / (x @ dual.T).max(1) for x in np.array_split(rays, 90)])
    radius = gaussian_filter(radius.reshape(e.shape), (2.1, 2.45), mode=("nearest", "wrap"))
    # Below the occiput the nape is concave. Transfer the measured neck
    # indentation back into the field, unwrapping the posterior meridian.
    from scipy.interpolate import griddata

    neck = h.g["skin_exterior"] & ~h.g["ears"] & (p[:, 1] > -0.125) & (p[:, 2] < -0.046)
    neck = p[neck] - center
    az, el = angles(neck)
    measured = griddata((az % 360, el), np.linalg.norm(neck, axis=1), (a % 360, np.maximum(-51, e)))
    inset = np.nan_to_num(radius - measured).clip(0, 0.016)
    inset *= smooth(-11, -48, e) * smooth(104, 130, abs(a))
    radius -= gaussian_filter(inset, (2.0, 2.5), mode=("nearest", "wrap"))
    # The convex hull bridges the depression in front of the helix. Sample
    # the actual reduced skin along the follicle rays. Interpolate the
    # ear exclusion in radial space so the hair flows *behind* its rim.
    import trimesh

    head = read_part("Head")
    valid = ~h.g["ears"][head.source][head.faces].any(1)
    shell = trimesh.Trimesh(frame.local(head.xyz), head.faces[valid], process=False)
    band = (abs(a) < 141) & (e > -33) & (e < 68)
    dirs = polar(a[band], e[band])
    surface = np.full(len(dirs), -np.inf)
    for group in np.array_split(np.arange(len(dirs)), 100):
        origin = np.broadcast_to(center, (len(group), 3))
        hits, ids, _ = shell.ray.intersects_location(origin, dirs[group])
        np.maximum.at(surface, group[ids], np.linalg.norm(hits - center, axis=1))
    diff = np.full(a.shape, np.nan)
    diff[band] = surface - radius[band]
    known = np.isfinite(diff) & (abs(diff) < 0.005)
    diff[~known] = griddata((a[known], e[known]), diff[known], (a[~known], e[~known]), fill_value=0)
    weight = smooth(136, 113, abs(a)) * smooth(-30, -12, e) * smooth(62, 49, e)
    radius += weight * gaussian_filter(diff, (1.15, 1.2))
    save("scalp", center=center, radius=np.pad(radius, ((0, 0), (3, 3)), mode="wrap"))


def fitted_scalp():
    from avatar_rig_kit.hair_card_gen import Scalp

    data = cache("scalp")
    center, radius = data["center"], data["radius"]

    def surface(rays):
        a, e = angles(rays)
        r = sample(radius, np.column_stack((a + 183, e + 90)))
        return center + r[..., None] * rays

    def sample_skull(rays):
        p = surface(rays)
        # Two orthogonal secants avoid polar singularities.
        x = unit(np.cross(rays, np.eye(3)[np.argmin(abs(rays), axis=-1)]))
        y = np.cross(rays, x)

        def secant(a):
            return surface(unit(rays + 0.04 * a)) - surface(unit(rays - 0.04 * a))

        return p, unit(np.cross(secant(x), secant(y)))

    return Scalp(center, sampler=sample_skull)


# Perimeter of the follicle bed, in azimuth and elevation on the fitted skull.
HAIRLINE = np.array(
    [
        [0, 36.7],
        [11, 36.6],
        [20, 37.2],
        [27, 37.4],
        [35, 36.4],
        [41, 34.8],
        [47, 32.8],
        [51, 30.7],
        [54, 28.1],
        [58, 24.2],
        [62, 20],
        [66, 14.5],
        [69, 9.3],
        [72, 1.5],
        [75, -8.3],
        [78, -11.1],
        [83, -9.6],
        [93, -4.9],
        [101, -0.9],
        [108, 0.1],
        [115, -11.5],
        [120, -22],
        [124, -30],
        [137, -43],
        [155, -49],
        [174, -51.3],
        [180, -51.6],
    ]
)


class Sweep:
    """Center part and hairline on the individual scalp, in eye-relative space."""

    def __init__(self, scalp=None):
        self.scalp = fitted_scalp() if scalp is None else scalp

    def part(self, u, side):
        # Keep the seam close to center, with a small swept division at
        # the forehead. Follow the sagittal arc over the vertex of the skull.
        root, _ = self.scalp.trace(0, 36.8 + 74 * u)
        root[0] = 0.001 * (3.2 * (1 - u) + 0.83 * np.sin(14 * u) + side * 0.43)
        surface, normal = self.scalp.project(root)
        return 1000 * surface + normal * 0.65, normal

    def perimeter(self, az):
        el = np.interp(abs(az), *HAIRLINE.T) + 0.23 * np.sin(az * 0.62)
        p, n = self.scalp.trace(az, el)
        return p * 1000 + n * 0.62, n


# Cross sections of the wave front from part to ear and occiput. Positions
# are in millimeters. The parameter follows the part from forehead to rear.
_SECTIONS = np.array(
    [
        #       crest           outer crown       temple          above the ear
        [0.00, 26, 84, 27, 45, 75, 21, 54, 54, 18, 56, 25, 18],
        [0.10, 28, 94, 20, 50, 79, 15, 64, 54, 8, 69, 24, 6],
        [0.22, 30, 103, 7, 56, 85, -1, 75, 56, -15, 84, 25, -23],
        [0.34, 30, 111, -13, 59, 92, -24, 83, 60, -43, 93, 25, -53],
        [0.46, 28, 117, -32, 62, 95, -51, 85, 64, -71, 98, 25, -82],
        [0.60, 26, 121, -54, 61, 97, -80, 82, 66, -102, 91, 26, -115],
        [0.75, 24, 123, -77, 55, 98, -109, 69, 67, -138, 71, 25, -147],
        [0.88, 15, 123, -94, 39, 98, -132, 43, 64, -153, 42, 24, -167],
        [1.00, 0, 119, -113, 0, 90, -145, 0, 60, -167, 0, 24, -177],
    ],
    dtype=float,
)


def _crown_roll(sweep, u, side, layer, crown):
    """Roll out of a shallow frontal part into a shared transverse crown arc.

    Coordinates are millimeters in the bank's outward (+X) frame. The roots
    stay on the fitted scalp. Toward the vertex, the first few centimeters
    of each bank start underneath the other one, so the crest is tangent
    across the midline even when only the dense cards are visible.
    """
    root, _ = sweep.part(u, side)
    root[0] *= side
    cross = smooth(0.035, 0.46, u) * smooth(1.02, 0.82, u)
    offset = (19.5 + 3.8 * layer + 1.25 * np.sin(33 * u + side)) * cross
    root[0] -= offset
    skin, normal = sweep.scalp.project(root * [side * 0.001, 0.001, 0.001])
    root = (1000 * skin + 0.65 * normal) * [side, 1, 1]
    n = normal * [side, 1, 1]

    # One height field over the whorl. Turn the highest fibers down at
    # both temples instead of lifting a second crest on each side.
    def dome(x, z):
        return 133.4 - 0.0067 * x**2 - 0.0052 * (z + 63) ** 2 + 14.0 * (layer - 1.05)

    x, y, z = crown[0]
    crown[0, 1] = mix(y, dome(x, z), 0.92 * smooth(0.05, 0.40, u) * smooth(1, 0.85, u))
    # Preserve the short lift at the forehead. Ease into a reverse root
    # bend underneath the cross-over before following the dome tangentially.
    front = mix(root, crown[0], 0.42) + n * (2.0 + 3.4 * layer)
    front[0] -= 1.9 * smooth(0.97, 0.76, u)
    pivot = np.array([np.sin(36 * u + side), 0.0, mix(root[2], z, 0.53)])
    pivot[1] = dome(pivot[0], pivot[2]) + 0.5 * np.sin(22 * u + side)
    rise = mix(root, pivot, 0.41)
    rise[1] = mix(root[1], pivot[1], 0.76)
    rise[0] -= 2.0
    return np.vstack((root, mix(front, rise, cross), mix(mix(front, crown[0], 0.47), pivot, cross)))


def _part_wave(sweep, rng, u, side, layer, *, fly=False):
    """Loft one continuous wavy lock from a parted root to its feathered tip."""
    crown = np.array([np.interp(u, _SECTIONS[:, 0], row) for row in _SECTIONS.T[1:]]).reshape(4, 3)
    # The left bank turns back over the helix. The right bank sweeps
    # forward of the temple and frames the cheek before falling forward.
    tuck = (side > 0) * smooth(0.52, 0.0, u)
    crown += np.array([[3, 1, -1], [4, -1, -5], [6, -3, -14], [17, -2, -28]]) * tuck
    if side > 0:
        # Carry the temple across the top of the pinna. On the fitted
        # left ear the helix ends at z = -103 mm, y = 14 mm at the apex.
        # Sweep around it in depth, leaving an actual opening in profile.
        crown[2, 2] -= 11.5 * smooth(0.50, 0, u)
        crown[3, 2] = min(crown[3, 2], -59 - 42 * u + 7 * np.cos(11 * u))
        crown[3, 0] -= 8 * smooth(0.56, 0.1, u)
        crown[3, 1] += 4.6 * smooth(0.5, 0, u)
    # Return the final guides gently down the back of the skull.
    crown[0, 1] -= 2.8 * smooth(0.87, 1, u)
    outward = unit(crown - [0, 4, -61])
    crown += outward * ((layer - 0.51) * 16 + (0.5 if fly else 0))
    crown[:, 0] += np.array([2, 6, 8, 3]) * smooth(0.25, 0, u) * (side < 0)
    crown[:, 0] -= np.array([1, 5, 11, 15]) * smooth(0.87, 1, u)
    crown += rng.normal(0, [0.73, 0.8, 0.80], crown.shape)
    roll = _crown_roll(sweep, u, side, layer, crown)
    # The banks divide ahead of or behind the acromion. No ribbon takes
    # a shortcut through the shoulder to get to its final depth.
    split = 0.155 if side > 0 else 0.318
    front = u < split
    f = u / split if front else (u - split) / (1 - split)
    h = np.array([0, -30, -60, -90, -119, -146, -172, -204, -237, -269, -299, -328, -355], float)
    phase = 1.27 * np.sin(19 * u + 0.8 * side) + 2.45 * (layer - 0.54) + rng.normal(0, 0.28)
    theta = -h * (0.037 + 0.005 * np.cos(19 * u + side)) + phase
    magnitude = (8.5 + 5.3 * layer) * smooth(38, -48, h)
    if front:
        # The neighboring layers turn together as they cross the clavicle.
        # Give the outer edge a little lag and vary the depth through the
        # bend, keeping a broad ribbon of light through the loose S.
        wave = -0.036 * h + (0.95 if side < 0 else 1.67) - 1.19 * f + 0.44 * phase
        theta = mix(theta, wave, smooth(14, -123, h))
        magnitude *= 1 + 0.14 * smooth(-28, -128, h)
    swing = np.sin(theta) * magnitude
    curl = np.cos(theta + 0.38) * magnitude
    depth = layer - 0.5
    if front:
        # Long cheek wave returning inward toward the clavicle. On +X,
        # leave a loose window in front of the lobe, wider below the temple.
        x = 63 + 28 * f + 7 * depth + swing
        x += (side > 0) * (24 - 8 * f) * smooth(-90, -22, h)
        x += 5 * smooth(-91, -184, h)
        x += (side > 0) * 11 * smooth(-75, -143, h)
        z = 20 - 65 * f + 13 * depth + 0.84 * curl - 25 * tuck
        z = mix(z, 16 - 37 * f + 21 * depth + 0.8 * curl, smooth(-39, -131, h))
        z += 49 * smooth(-115, -305, h)
        # The outside of the lock rests against the upper shoulder. Ease
        # from the ear around its front contour, avoiding a triangular gap.
        edge = smooth(0.35, 1, f)
        z -= 53 * edge * smooth(5, -72, h) * smooth(-187, -88, h)
        x += 11 * edge * smooth(0, -74, h) * smooth(-238, -133, h)
        if side > 0:
            # Return from behind the left ear towards the shoulder along
            # the side of the neck, before following the front of the top.
            z -= (31 - 11 * edge) * smooth(-48, -111, h)
        else:
            # Keep the curled leading edge ahead of the temple layers.
            x += (9.2 * np.exp(-(((h + 33) / 35) ** 2)) - 4.3 * np.exp(-(((h + 83) / 29) ** 2))) * (
                1 - 0.53 * edge
            )
            x -= 4.6 * np.exp(-(((h + 3) / 22) ** 2)) * smooth(0.21, 0.0, f)
            front_light = (smooth(0.43, 0.64, layer) - 0.43) * smooth(0.54, 0.1, f)
            z += 11 * front_light * smooth(38, -6, h) * smooth(-277, -202, h)
            z -= (18 - 7 * edge) * smooth(-151, -271, h)
        stop = rng.uniform(279, 352) if side < 0 else rng.uniform(277, 327)
    else:
        # A broad curved curtain behind both shoulders with alternating
        # depth and lateral S waves that continue onto the upper back.
        angle = f * np.pi / 2
        x = 96 * np.cos(angle) + 12 * depth * np.cos(angle) + 0.96 * swing
        z = (-57 if side < 0 else -36) - (119 if side < 0 else 140) * np.sin(angle)
        z += 0.60 * curl - depth * 21
        z = mix(
            z,
            -164 - 18 * np.sin(angle) - 21 * depth + 0.85 * curl,
            smooth(-21 + 19 * np.sin(angle) + 22 * depth, -177, h),
        )
        z -= smooth(-131, -222, h) * (18 - 12 * np.cos(angle))
        x *= 1 + 0.076 * smooth(-64, -137, h) - 0.225 * smooth(-193, -353, h)
        x -= 13 * smooth(0.8, 1.0, f)
        z -= smooth(0.35, 0.87, layer) * (6 + 4 * np.sin(17 * u)) * smooth(25, -64, h)
        stop = 265 + 79 * np.sin(angle) + rng.uniform(-45, 16) - depth * 17
    x += rng.normal(0, 1.7) + 3.2 * np.sin(4 * u + theta * 0.5)
    if side < 0 and front:
        # Clear the nose and lip in profile. The curling front of the
        # right bank follows the cheek and turns at the jaw, then floats
        # down to the front of the clavicle with the shoulder drape.
        face = smooth(0.78, 0.02, f)
        z -= (6 + 11 * face) * smooth(-213, -145, h)
        z -= (1 + 4 * face) * smooth(-115, -26, h)
        crown[1:, 2] -= np.array([2, 7, 15]) * face
        x -= (1 + 3.1 * smooth(-27, 4, h)) * face * smooth(-130, -80, h)
        # Bend both layers around one cheek arc. Preserve their radial
        # order through the turn, bringing the back edge forward below the
        # chin. Independent phases here expose rectangular ends in profile.
        turn = smooth(20, -35, h) * smooth(-221, -145, h)
        drape = smooth(-88, -186, h)
        crest = 69 - 11.8 * np.cos(0.048 * (h + 101 - 8 * f + 3.6 * phase))
        lift = 7.5 * (smooth(0.46, 0.60, layer) - 0.46) + 6 * depth
        x = mix(x, crest + (35 - 17 * drape) * f + lift + 1.8 * np.sin(57 * u), turn)
        edge_z = -1 - 7.0 * np.cos(0.036 * (h + 58)) + 20.5 * smooth(-70, -183, h)
        z = mix(z, edge_z - (87 - 70 * drape) * f + 0.76 * lift + 0.14 * curl, turn)
        if fly:
            z -= 9 * smooth(5, -55, h) * smooth(-225, -144, h)
    if side > 0:
        behind = smooth(-130 + 11 * np.sin(34 * u), -24, h) * smooth(0.66, 0.34, u)
        sweep_back = -92 - 47 * u + 0.26 * h - 5 * layer + 3 * np.sin(29 * u)
        z = mix(z, np.minimum(z, sweep_back), behind)
        x = mix(x, 83 + 14 * layer + 9 * np.sin(u * 7) + 0.5 * swing, behind)
    if front:
        # Carry a common S across the two layers on each shoulder. Let the
        # farther ribbons follow the near ones a little later, without the
        # hard bend where the leading guide leaves the collar.
        fall = smooth(-115, -191, h) if side > 0 else smooth(-133, -204, h)
        lag = 17 * f + 3.8 * phase
        crest = 166 if side > 0 else 177
        wave = np.cos(0.042 * (h + crest + lag))
        if side > 0:
            x = mix(x, 82 + 23 * f + 10.7 * wave + 5 * depth, 0.76 * fall)
            z = mix(z, -19 + 59 * smooth(-141, -278, h) + 8 * depth - 8 * f, 0.65 * fall)
        else:
            # Establish the front drape outside the chest envelope before
            # dressing it against the individual folds. Otherwise neighboring
            # surface normals can kick a deep lock in opposite directions.
            x = mix(x, 71 + 28 * f + 12.5 * wave + 6 * depth, 0.88 * fall)
            chest = np.interp(-h, [146, 172, 204, 237, 269, 299, 328, 355], [21, 24, 26, 37, 50, 57, 62, 64])
            chest -= (18 - 10 * smooth(-154, -232, h)) * f
            z = mix(z, chest + 9 * depth + 1.8 * np.sin(20 * u - 0.05 * h), fall)
    if not front:
        # Soft lower bound on the envelope behind the trapezius, before
        # the per-triangle clearance pass. This prevents the final contact
        # correction from forcing a tight S-bend at the collar.
        back = -153 - 25 * smooth(-80, -161, h) - 12 * smooth(-163, -230, h)
        back += 10 * smooth(26, 101, x)
        blend = smooth(-22, -137, h) * (0.70 + 0.30 * smooth(0, 0.46, f))
        z -= 4 * np.logaddexp(0, (z - back) / 4) * blend
        # An outer lock rides the back of its own layer over the shoulder.
        # Vary the release along the curtain to avoid the rows of different
        # ribbons cutting abruptly across one another at the same height.
        outer = smooth(0.41, 0.71, layer)
        contour = -189 - 14 * smooth(-128, -221, h) + 21 * (x / 104) ** 2
        contour += 4.7 * np.sin(-0.039 * h + 11 * u + side) + 0.32 * curl
        contour -= 16 * depth + 2.0 * np.sin(91 * u + 2.2 * layer)
        z = mix(z, contour, 0.85 * outer * smooth(-45 + 27 * np.sin(17 * u), -134, h))
        # Give the rear highlights an underlayer through the hollow at
        # the nape. A gap here reads as a detached lock in side view.
        nape = smooth(0.64, 0.42, layer) * smooth(0.55, 0.85, f)
        nape *= smooth(25, -42, h) * smooth(-175, -94, h)
        bed = -197 + 8 * (x / 65) ** 2 + 2 * np.sin(12 * u) - 1.5 * np.cos(0.044 * (h + 72))
        z = mix(z, bed, 0.86 * nape)
        if side < 0:
            # The deep layer crossing behind the ear must stay inside the
            # cheek wave until the two banks separate above the collar.
            inner = smooth(0.65, 0.43, layer) * smooth(0.26, 0.04, f)
            x -= 13 * inner * smooth(-15, -70, h) * smooth(-161, -110, h)
    y = h + rng.normal(0, 1.26, len(h))
    if fly:
        x += 7.3 * np.cos(3 * u) * np.sin(1.4 * theta)
        z += 8.4 * np.cos(1.32 * theta + phase)
    free = np.column_stack((x, y, z))
    # Keep the first falling section tangent to the volume above the ears.
    free[0] = mix(free[0], crown[-1] + [4, -25, -2], 0.44 if side < 0 else 0.17)
    free[1] = mix(free[1], 0.5 * (free[0] + free[2]), 0.27)
    cut = np.searchsorted(-h, stop - 12)
    end = np.array([np.interp(stop, -h, c) for c in free.T])
    end[1] = -stop
    end[[0, 2]] += rng.normal(0, 3.2 if front else 5, 2)
    points = np.vstack((roll, crown, free[:cut], end))
    points[:, 0] *= side
    return points * 0.001


# The glTF primitive uses the same naming convention as Eye_Interior_L.
# The material role is the sole key used in shader, shadow and color bindings.
SCALP_MATERIAL = "HairScalp"
HAIR_PARTS = {
    "base": ("Hair_Scalp", SCALP_MATERIAL),
    "locks": ("Hair_Combed", "HairCombed"),
    "temple": ("Hair_Temples", "HairBaby"),
    "fly": ("Hair_Flyaways", "HairFlyaways"),
}

# One centerline per moving bundle. Use the same space for the guide,
# the joint pivots and the weights so a shoulder lock never follows its
# opposite number. Z is relative to the eyes, positive toward the viewer.
DRAPE_PATHS = {
    "frontL": [[90, -27, -98], [100, -123, -33], [102, -221, 10]],
    "frontR": [[-75, -22, 5], [-78, -139, 19], [-80, -293, 48]],
    "shoulderL": [[97, -30, -91], [97, -142, -164], [94, -258, -184]],
    "shoulderR": [[-98, -30, -99], [-97, -142, -164], [-91, -270, -184]],
    "rearL": [[62, -44, -153], [63, -158, -182], [57, -311, -199]],
    "rearCenter": [[0, -42, -175], [0, -161, -192], [0, -342, -205]],
    "rearR": [[-62, -44, -153], [-63, -158, -182], [-57, -311, -199]],
}
DRAPE_PATHS = {name: np.asarray(path) * 0.001 for name, path in DRAPE_PATHS.items()}
SPRINGS = [
    {
        "name": name,
        "joints": [name + suffix for suffix in ("Root", "Mid", "Tip")],
        "stiffness": 3.75 if name.startswith("shoulder") else 3.4,
        "dragForce": 0.76,
        "gravityPower": 0.037,
        "hitRadius": 0.008 if name.startswith("front") else 0.01,
    }
    for name in DRAPE_PATHS
]


def _edge_guides(sweep, side, rng):
    """A feathered transition growing along the measured frontal hairline."""
    for region, count in (("base", 12), ("temple", 23)):
        for i in range(count):
            az = (i + rng.uniform(0.15, 0.85)) * 73 / count
            root, _ = sweep.perimeter(side * az)
            t = np.linspace(0, 1, 11)
            fine = region == "temple"
            end = rng.uniform(11, 28) if fine else rng.uniform(35, 53)
            phi = az + (0.58 * t + 0.42 * t**2) * end
            # Short hairs spring away from the forehead then fall in the
            # direction of the parted bank. Vary the lift and the free tip.
            _, el = angles(root * 0.001 - sweep.scalp.center)
            slope = (end * 0.33 + 15 * smooth(38, 74, az)) * smooth(0, 1.1, t)
            forehead = smooth(52, 27, az)
            height = el + (4.4 if fine else 11) * np.sin(2.7 * t) + slope * (1 - 0.94 * forehead)
            height += forehead * (2.8 if fine else 6.0) * t
            p, n = sweep.scalp.trace(side * phi, height)
            offset = 0.7 + (rng.uniform(1.4, 4.2) if fine else rng.uniform(4, 8)) * np.sin(2.2 * t)
            p = p + 0.001 * offset[:, None] * n
            p[0] = root * 0.001
            if fine:
                p[:, 1] -= 0.0015 * t**3
                p[:, 0] += side * 0.002 * t**2
            width = rng.uniform(0.003, 0.007) if fine else rng.uniform(0.014, 0.022)
            yield HairGuide(p, width, 1, region)


def _part_underlay(sweep):
    """Overlapping root ribbons following the sagittal arc below the part."""
    for i, side in enumerate((-1, 1, -1)):
        t = np.linspace(0, 1, 13)
        roots = [sweep.part(u, side) for u in 0.006 * i + 0.58 * t]
        p, n = (np.stack(a) for a in zip(*roots, strict=True))
        p[:, 0] += side * (2.4 + 3.3 * i) * np.sin(3.6 * t + 0.55 * i)
        lift = (2.7 + 1.2 * i) * np.sin(2.8 * t)
        yield HairGuide((p + n * lift[:, None]) * 0.001, 0.017 + 0.004 * i, 1, "base")


def fitted_guides(sweep, *, seed=67712):
    """Parted, multi-depth locks. Each guide is a separate native Hair Curve."""
    rng = np.random.default_rng(seed)
    for side in (-1, 1):
        for region, count, spread in (("base", 26, (26, 37)), ("locks", 28, (14, 25)), ("fly", 10, (4, 10))):
            for i in range(count):
                u = (i + rng.uniform(0.02, 0.98)) / count
                level = rng.uniform(0.09, 0.51) if region == "base" else rng.uniform(0.56, 1.10)
                if region == "fly":
                    level = rng.uniform(0.76, 1.1)
                path = _part_wave(sweep, rng, u, side, level, fly=region == "fly")
                if region == "fly" and i % 2:
                    path = path[: rng.integers(6, 10)]
                width = rng.uniform(*spread)
                if region == "locks":
                    width *= 0.94 if path[-1, 2] > -0.10 else 0.83
                if region == "base" and path[-1, 2] > -0.10:
                    width *= 1.12
                yield HairGuide(path, width * 0.001, 1, region)
        yield from _edge_guides(sweep, side, rng)
    yield from _part_underlay(sweep)
    # Wisps rise above the underlying waves near the face.
    # Follow the same part with a little more lift and follow-through.
    for side, u, length in (
        (-1, 0.012, 15),
        (-1, 0.072, 13),
        (-1, 0.193, 14),
        (-1, 0.61, 10),
        (1, 0.029, 12),
        (1, 0.148, 13),
    ):
        path = _part_wave(sweep, rng, u, side, 1.11, fly=True)[: length + 1]
        t = np.linspace(0, 1, len(path))
        path[:, 0] += side * 0.004 * np.sin(11 * t)
        path[:, 2] -= 0.0045 * np.sin(np.pi * t)
        if side < 0 and u < 0.10:
            path[:, 2] -= 0.016 * smooth(-0.032, -0.144, path[:, 1])
        yield HairGuide(path, 0.0102, 1, "fly")


def drape_weights(mesh):
    """Choose one spring per strip, then interpolate down its three joints."""
    p = mesh.positions
    # The V coordinate restarts at each independent strip. Classify by tip
    # once, avoiding a discontinuity when two moving bundles approach.
    ends = np.r_[np.flatnonzero(np.diff(mesh.uv[:, 1]) < 0) + 1, len(p)]
    tips = p[ends - 2]
    paths = np.stack(list(DRAPE_PATHS.values()))
    nearest = np.linalg.norm(tips[:, None] - paths[:, -1], axis=-1).argmin(1)
    index = np.repeat(nearest, np.diff(ends, prepend=0))
    y = p[:, 1]
    start, middle, end = paths[index, :, 1].T
    # Keep the tuck rigid through the helix and release below the lobe.
    root = smooth(-0.039, -0.093, y)
    mid = smooth(start, middle, y)
    tail = smooth(middle, end, y)
    weights = {"head": 1 - root}
    for i, chain in enumerate(SPRINGS):
        w = root * (index == i)
        for name, influence in zip(chain["joints"], (1 - mid, mid - tail, tail), strict=True):
            weights[name] = w * influence
    return weights


def _dress_against_bust(mesh, surface, excursion):
    """Separate each whole cambered row from the actual split skin and crepe.

    Distances are in mm. The shoulder allowance accounts for the motion of
    the cloth relative to the chains. Smooth corrections *along* one strip
    without ever smoothing across the gap to the next root.
    """
    from dataclasses import replace

    positions = mesh.positions.copy() * 1000
    rows = positions.reshape(-1, 3, 3)
    breaks = np.r_[0, np.flatnonzero(np.diff(mesh.uv[1::3, 1]) < 0) + 1, len(rows)]
    # Ease the outer locks into a continuous arch across the front of
    # the part. Move the whole V and transport its frame with the contact edits.
    yz = rows[:, 1, 1:] + [0, 61]
    distance = np.linalg.norm(yz, axis=1)
    elevation = np.degrees(np.arctan2(*yz.T))
    crest = 127.35 + 4.2 * smooth(66, 41, elevation)
    blend = smooth(34, 44, elevation) * smooth(79, 62, elevation)
    correction = 1.35 * blend * np.logaddexp(0, (distance - crest) / 1.55)
    rows[:, :, 1:] -= (unit(yz) * correction[:, None])[:, None]
    # Keep a single rounded return from the vertex to the occiput. The
    # last few banks turn almost sagittally, so a heavy lateral lift there
    # would leave a thin disconnected shelf in the 90 degree silhouette.
    rear = rows[:, 1, 1:] - [14, -63]
    angle = np.degrees(np.arctan2(*rear.T)) % 360
    blend = smooth(91, 113, angle) * smooth(210, 164, angle)
    radius = 119.3 - 2.3 * smooth(97, 121, angle) * smooth(162, 130, angle)
    radius -= 4.1 * smooth(107, 135, angle) * smooth(202, 173, angle)
    shift = 1.75 * blend * np.logaddexp(0, (np.linalg.norm(rear, axis=1) - radius) / 1.75)
    rows[:, :, 1:] -= (unit(rear) * shift[:, None])[:, None]
    # Round the very front of the roll over the hairline.
    _, y, z = rows[:, 1].T
    curl = smooth(67, 90, y) * smooth(106, 95, y)
    rows[:, :, 2] -= (1.75 * curl * np.logaddexp(0, (z - 33) / 2.1))[:, None]
    valid = np.ones(len(rows), bool)
    for _ in range(5):
        ids = np.flatnonzero(valid)
        samples = rows[ids]
        # Also sample the midpoint of each half ribbon to catch a small
        # helix poking between vertices. Endpoints alone are insufficient.
        samples = np.concatenate((samples, (samples[:, :-1] + samples[:, 1:]) * 0.5), 1)
        points = samples.reshape(-1, 3)
        nearest = [surface.find_nearest(p) for p in points.tolist()]
        q, n = (np.asarray([hit[i] for hit in nearest]) for i in (0, 1))
        separation = ((points - q) * n).sum(1)
        distance = np.linalg.norm(points - q, axis=1)
        # At the cut edge the closest-normal sign is ambiguous. An exterior
        # point far beyond the surface cannot be inside the neck or ears.
        separation = np.copysign(distance, np.where(distance > 29, 1, separation))
        margin = 1.18 + 12.0 * smooth(-82, -140, points[:, 1])
        margin += 0.56 * smooth(82, 105, points[:, 1])
        # Let the nearest skin triangle travel outward under its ARKit
        # targets. This is especially important at the lateral jaw, where
        # a closed-mouth neutral scan misses the entire sideways excursion.
        travel = excursion[[hit[2] for hit in nearest]]
        margin = np.maximum(margin, 1.18 + 1.15 * travel)
        # The helix curves more tightly than the skull. A chord connecting
        # two clear rows can still slice its outer rim without extra room.
        x, y, z = points.T
        # At the shoulder crest a pitched turn brings the roots inwards
        # while the tips are already sliding along the fabric.
        margin += 2.0 * smooth(-90, -143, y) * smooth(-213, -178, y)
        # The long ends traverse the front of the top during an incline.
        margin += 5.5 * smooth(-249, -319, y) * smooth(-27, 15, z)
        # A swinging inner edge can meet a lateral jaw target even if
        # either motion separately clears the cheek at rest.
        jaw = smooth(-53, -84, y) * smooth(-135, -107, y) * smooth(-46, -16, z)
        margin += 5.2 * jaw
        # browOuterUp lifts the lateral forehead below the temple roots.
        # Leave room for that excursion on both sides of the face.
        brow = smooth(22, 42, abs(x)) * smooth(24, 50, y) * smooth(96, 71, y)
        margin += 1.55 * brow * smooth(-48, -18, z)
        helix = smooth(60, 74, abs(x)) * smooth(44, 12, y) * smooth(-70, -44, y)
        margin += 4.4 * helix * smooth(-40, -71, z) * smooth(-136, -105, z)
        deficit = (margin - separation).reshape(len(ids), -1)
        worst = deficit.argmax(1)
        amount = deficit.max(1)
        if amount.max() < 0.001:
            break
        delta = np.zeros((len(rows), 3))
        axes = n.reshape(len(ids), -1, 3)[np.arange(len(ids)), worst]
        delta[ids] = axes * np.maximum(0, amount[:, None])
        # Propagate a fraction of the largest adjacent shift to avoid kinks.
        for scale in (0.66, 0.37):
            for a, b in pairwise(breaks):
                segment = delta[a:b]
                mag = np.linalg.norm(segment, axis=1)
                left = np.maximum(np.arange(b - a) - 1, 0)
                right = np.minimum(np.arange(b - a) + 1, b - a - 1)
                best = np.where(mag[left] > mag[right], left, right)
                select = mag[best] * scale > mag
                segment[select] = segment[best[select]] * scale
        rows += delta[:, None]
        valid = np.linalg.norm(delta, axis=1) > 0.0001

    # Parallel-transport the three shading streams with the displaced axis.
    # Keep each V cross section orthogonal to its new local strand direction.
    original = mesh.positions.reshape(-1, 3, 3)

    def tangent(p):
        return unit(np.vstack([np.gradient(p[a:b, 1], axis=0) for a, b in pairwise(breaks)]))

    old, new = tangent(original), tangent(rows)
    axis = np.cross(old, new)[:, None]
    factor = 1 / (1 + (old * new).sum(1))[:, None, None]

    def orient(v):
        vv = v.reshape(-1, 3, 3)
        c = np.cross(axis, vv)
        return (vv + c + np.cross(axis, c) * factor).reshape(v.shape)

    center = rows[:, 1:2]
    rows[:] = center + orient(rows - center)
    return replace(
        mesh,
        positions=positions * 0.001,
        normals=orient(mesh.normals),
        proxy_normals=orient(mesh.proxy_normals),
        tangents=np.column_stack((orient(mesh.tangents[:, :3]), mesh.tangents[:, 3])),
    )


def _root_fade(mesh):
    """Feather short frontal roots in physical space, independent of lock length."""
    color = np.ones((len(mesh.positions), 4))
    uv = mesh.uv.copy()
    starts = np.flatnonzero(uv[:, 1] == uv[0, 1])[::3]
    for a, b in zip(starts, np.r_[starts[1:], len(color)], strict=True):
        path = mesh.positions[a + 1 : b : 3]
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        front = smooth(-0.045, 0.005, path[0, 2]) * smooth(0.013, 0.059, path[0, 1])
        alpha = smooth(0, 0.016 + 0.014 * front, length)
        if length[-1] < 0.15:
            # Use the lighter ash section of the atlas at the margin. The
            # three central underlays stay at root value through their tips.
            cap = path[-1, 1] > 0.093 and abs(path[-1, 0]) < 0.024
            if cap:
                uv[a:b, 1] = 0.145 + 0.062 * uv[a:b, 1]
                alpha = 0.86 * smooth(0, 0.021, length)
            else:
                uv[a:b, 1] += front * 0.145 * (1 - uv[a:b, 1])
                alpha *= 1 - 0.32 * front
        else:
            # The leading full-length strip is visible just above the
            # baby hairs, before the denser locks have fanned out.
            uv[a:b, 1] += front * 0.11 * (1 - uv[a:b, 1])
            alpha *= 1 - 0.37 * front * smooth(0.064, 0.019, length)
        color[a:b, 3] = np.repeat(alpha, 3)
    return color, uv


def hair_parts(meshes, frame, blockers):
    from mathutils.bvhtree import BVHTree

    points, faces, travel = [], [], []
    for p in blockers:
        faces.extend((p.faces + len(points)).tolist())
        points.extend((frame.local(p.xyz) * 1000).tolist())
        if p.morph is None:
            travel.append(np.zeros(len(p.faces)))
        else:
            offsets = np.einsum("kvi,vi->kv", p.morph, p.normal)
            travel.append(1000 * offsets.max(axis=0)[p.faces].max(axis=1))
    surface = BVHTree.FromPolygons(points, faces, all_triangles=True)
    excursion = np.concatenate(travel)
    for region, mesh in meshes.items():
        mesh = _dress_against_bust(mesh, surface, excursion)
        name, material = HAIR_PARTS[region]
        weights = drape_weights(mesh) if region != "temple" else {"head": 1.0}
        if region != "temple":
            # Let the free lengths slide onto the fabric over a broad arc.
            # The outer layers can start following the chest higher up.
            # Release the innermost locks later to clear a sideways jaw.
            x, y, z = mesh.positions.T
            outer = smooth(0.075, 0.129, np.hypot(x, z + 0.05))
            # The hanging ends have the longest lever arm in a nod. Ease
            # more of their motion onto the chest, retaining spring sway.
            support = (0.81 + 0.065 * smooth(-0.085, -0.216, y)) * smooth(-0.072 + 0.024 * outer, -0.184, y)
            shoulder = smooth(0.036, 0.106, abs(x)) * smooth(-0.29, -0.16, y) * 0.8
            # Start the shoulder influence only after the head weight
            # reaches zero. Two spring + two body weights then suffice.
            shoulder *= smooth(-0.093, -0.143, y)
            weights = {k: v * (1 - support) for k, v in weights.items()}
            weights["upperChest"] = support * (1 - shoulder)
            weights["leftShoulder"] = support * shoulder * (x > 0)
            weights["rightShoulder"] = support * shoulder * (x < 0)
        color, uv = None, mesh.uv
        if material == SCALP_MATERIAL:
            color, uv = _root_fade(mesh)
        elif region == "locks":
            # Catch the lighter blonde earlier through the face-framing
            # lengths, leaving the root shadow along the high part intact.
            starts = np.flatnonzero(uv[:, 1] == uv[0, 1])[::3]
            front = smooth(-0.017, 0.018, mesh.positions[starts + 1, 2])
            across = np.repeat(front, np.diff(np.r_[starts, len(uv)]))
            uv = mesh.uv.copy()
            uv[:, 1] += 0.055 * across * smooth(0, 0.084, uv[:, 1]) * (1 - uv[:, 1])
        elif region == "temple":
            uv = mesh.uv.copy()
            uv[:, 1] += 0.11 * (1 - uv[:, 1])
        yield frame.original_part(
            Part(
                name,
                material,
                mesh.positions,
                mesh.triangles.astype(int),
                uv,
                mesh.normals,
                weights,
                proxy=mesh.proxy_normals,
                tangent=mesh.tangents,
                color=color,
            )
        )


def _seat_strands(strands, head, frame):
    """Seat the roots on the final indexed skin, including the split brow."""
    from .cage_baker import bake_cage

    xyz = frame.world(head.xyz)
    ns = head.normal @ frame.rotation.T
    paths = np.stack([s.points for s in strands])
    kind = np.array([s.kind for s in strands])
    t = np.linspace(0, 1, paths.shape[1])
    # Project the full brow arc, the flyaway roots, and the shorter hairline
    # fibers in a single batch. A 2D brow trace alone bridges the temples.
    follow = (kind[:, None] >= 2) | (t == 0)
    cage = bake_cage(paths[follow], xyz, head.faces, backend="numpy")
    indices = head.faces[cage.tri_idx]
    surface = np.zeros_like(paths)
    normal = np.zeros_like(paths)
    surface[follow] = (xyz[indices] * cage.bary[..., None]).sum(1)
    normal[follow] = unit((ns[indices] * cage.bary[..., None]).sum(1))
    brow = kind == 2
    lift = (0.00051 + 0.00023 * np.sin(np.pi * t)) * (1 - (1 - t) ** 10)
    paths[brow] = surface[brow] + normal[brow] * lift[None, :, None]
    free = kind >= 3
    length = np.linalg.norm(np.diff(paths[free], axis=1), axis=2)
    # Leave a chord allowance between samples of the longest crown fibers.
    allowance = np.maximum(0.00028, length**2 / 0.31)
    allowance[:, 0] *= 1.6
    signed = ((paths[free, 1:] - surface[free, 1:]) * normal[free, 1:]).sum(2)
    deficit = np.maximum(0, allowance - signed) * (signed > -0.008)
    paths[free, 1:] += normal[free, 1:] * deficit[:, :, None]
    paths[:, 0] = surface[:, 0]
    for strand, path in zip(strands, paths, strict=True):
        strand.points[:] = path


def micro_guides(guides, frame, parts, *, seed=5017):
    """Stratify the first 256 close-up fibers over both sides of all five regions."""
    from .hair_card_gen import resample_guide
    from .hair_card_gen.curves_groom import MicroStrand

    guides, parts = tuple(guides), tuple(parts)
    head = next((p for p in parts if p.name == "Head"), None)
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, 9)
    strands = []

    def emit(path, kind, radius):
        points = resample_guide(path, 8)
        points += t[:, None] ** 2 * rng.normal(0, 0.00017, 3)
        radii = radius * rng.uniform(0.86, 1.12) * (1 - 0.94 * t**1.4)
        strands.append(MicroStrand(points, radii, kind))

    # Trace the measured upper and lower follicles. Individual lash shafts
    # first travel forward, curling and separating toward their free ends.
    fans_by_material = {
        "Eyelash_Upper": (0, 128, 0.000062),
        "Eyelash_Lower": (1, 64, 0.000042),
        "Eyebrow": (2, 160, 0.000038),
    }
    for part in parts:
        if part.material not in fans_by_material:
            continue
        kind, count, root_radius = fans_by_material[part.material]
        grid = cache("bind_" + part.name)["grid"]
        fans = frame.world(part.xyz).reshape(*grid, 3)
        centers = fans.mean(2)
        sign = 1 if part.name.endswith("_L") else -1
        distribution = (np.arange(count) + rng.uniform(0.08, 0.92, count)) / count
        for u in distribution:
            radius = root_radius
            if kind == 2:
                # Interpolate *along* the complete arch. Seed three layers:
                # rising inner shafts, slanting middle, and a low fine tail.
                j = u * (len(centers) - 1)
                fan = mix(centers[int(j)], centers[min(int(j) + 1, len(centers) - 1)], j % 1)
                root = fan[0].copy()
                tail = smooth(0.60, 1, u)
                height = rng.uniform(-0.16, 0.74) * (1 - 0.88 * tail)
                root[1] += 0.0038 * height
                direction = (fan[-1] - fan[0]) * rng.uniform(0.69, 1.12)
                direction[1] -= height * 0.0028
                direction[0] += sign * rng.normal(0, 0.00051) * (1 - 0.55 * tail)
                path = root + t[:, None] * direction
                path[:, 1] += rng.uniform(0.00032, 0.00115) * (1 - 0.67 * tail) * np.sin(t * np.pi)
                path[:, 0] -= sign * rng.uniform(0.00008, 0.00052) * np.sin(t * np.pi)
                radius *= 1 - 0.31 * tail
            else:
                section = u * len(fans)
                fan = fans[int(section)]
                column = (section % 1) * (fan.shape[1] - 1)
                i = int(column)
                arc = mix(fan[:, i], fan[:, i + 1], column - i)
                path = resample_guide(arc, 8)
                length = rng.uniform(0.70, 1.17) * (1 + 0.10 * np.sin(12 * u))
                path = path[0] + length * (0.97 if kind else 0.985) * (path - path[0])
                scale = 1 if kind == 0 else 0.57
                # Several shafts share a tip direction. Vary the spacing
                # of the groups along the lid so they do not form a comb.
                bunch = (18 if kind == 0 else 16) * u + 0.21 * np.sin(27 * u + sign)
                toward = (np.rint(bunch) - bunch) * 0.00146
                path[:, 0] += sign * t**1.35 * (toward + scale * rng.normal(0, 0.00027))
                path[:, 1] += scale * t**2 * rng.uniform(-0.00082, 0.00112)
                path[:, 2] += scale * rng.uniform(0.00015, 0.00086) * np.sin(t * np.pi)
            emit(path, kind, radius)
        if kind in (0, 1):
            # Follow the curl with loosely gathered fans. Root positions
            # remain distinct on the eyelid, and a few tips break the group.
            groups = np.floor(
                (23 - 4 * kind) * distribution
                + 0.27 * np.sin(31 * distribution + 0.27 * sign)
                + 0.105 * np.sin(57 * distribution - 0.41 * sign)
            )
            fibers = strands[-count:]
            paths = np.stack([s.points for s in fibers])
            for k, strand in enumerate(fibers):
                centerline = paths[groups == groups[k]].mean(0)
                gather = (0.40 if k % 7 == 2 else 0.84 - 0.24 * kind) * smooth(0.03, 0.58, t)
                strand.points[:] = mix(strand.points, centerline, gather[:, None])
                # At the lateral canthus the upper tips turn out towards
                # the temple. Adjacent clusters alternate their curvature.
                u = distribution[k]
                sweep = smooth(0.15, 0.98, u)
                fan = 0.00032 * np.sin(4.7 * groups[k] + sign)
                if kind == 0:
                    strand.points[:, 0] += sign * (
                        (0.0031 * sweep + fan) * t**1.18 + 0.00054 * sweep * np.sin(np.pi * t)
                    )
                    strand.points[:, 1] += t**2 * (1.1 * fan + 0.00064 - 0.00124 * sweep)
                    strand.points[:, 2] += 0.00054 * np.sin(np.pi * t)
                else:
                    strand.points[:, 0] += sign * (0.00148 * (sweep - 0.34) + fan) * t**1.4
                    strand.points[:, 1] += t**2 * (fan - 0.00017)
                    strand.points[:, 0] -= sign * (0.00009 + 0.00061 * sweep) * np.sin(np.pi * t)
                    strand.points[:, 2] += (0.00055 + 0.4 * fan) * np.sin(0.83 * np.pi * t)

    edge = [g.anchors for g in guides if g.region == "temple"]
    part = [g.anchors for g in guides if g.region == "locks" and g.anchors[0, 2] > -0.019]
    fly = [g.anchors for g in guides if g.region == "fly"]
    for group, label in ((edge, "temple"), (fly, "fly")):
        if not group:
            raise ValueError(f"Missing {label} guides for the portrait micro-strands")
    for i in range(256):
        center = bool(part) and i < 80
        paths = part if center else edge
        path = np.array(paths[i % len(paths)], float)
        path = (
            path[: rng.integers(3, 6)] if center else path[: rng.integers(min(5, len(path)), len(path) + 1)]
        )
        if center:
            limit = rng.uniform(0.013, 0.042)
            length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
            path = resample_guide(path, 40)[: max(3, round(40 * limit / length))]
        v = np.linspace(0, 1, len(path))
        path += rng.normal(0, [0.0011, 0.00074, 0.00068], 3)
        path += rng.normal(0, [0.0018, 0.0015, 0.00142], 3) * v[:, None]
        if center:
            # Start in the opposite bank and arc over the narrow part,
            # settling into the direction of the receiving lock.
            side = np.sign(path[-1, 0] - path[0, 0])
            path[:, 0] -= side * (0.0037 + 0.0021 * np.sin(i)) * (1 - v) ** 1.5
            path[:, 1] += (0.0031 + 0.0024 * np.sin(i)) * np.sin(np.pi * v)
            path[:, 2] += 0.0022 * np.sin(3.7 * v + 1.73 * i) * v
        else:
            side = np.sign(path[-1, 0])
            path[:, 0] += side * 0.0044 * np.sin(np.pi * v * 0.69)
            path[:, 1] -= (0.0016 + 0.0009 * np.sin(i)) * np.sin(np.pi * v)
            path[:, 2] += 0.00075 * np.sin(1.14 * np.pi * v)
        emit(path + EYE_ANCHOR, 3, 0.000031 if center else 0.000024)
    long = [path for path in fly if path[-1][1] < -0.163]
    for i in range(64):
        shoulder = bool(long) and i >= 48
        source = long if shoulder else fly
        path = np.array(source[i % len(source)], float)
        # The last 16 glints reach the outside shoulder silhouette. Leave
        # space for the solver, since these follow the follicle triangle.
        limit = -0.161 if shoulder else -0.126
        path = path[: max(2, int(np.count_nonzero(path[:, 1] > limit)))]
        path = path[: rng.integers(min(5, len(path)), len(path) + 1)] if i < 32 else path
        v = np.linspace(0, 1, len(path))
        path += rng.normal(0, 0.0014, 3)
        offset = np.sin(np.pi * v)[:, None] * rng.normal(0, [0.005, 0.002, 0.003], 3)
        offset[:, 1] += rng.uniform(-0.001, 0.004) * np.sin(v * 5.4)
        offset[:, 1] += 0.0022 * np.sin(np.pi * v) * np.sin(17 * v + i)
        if shoulder:
            outward = unit(np.column_stack((path[:, 0], np.zeros(len(path)), path[:, 2] + 0.084)))
            offset += outward * ((0.014 + 0.004 * np.sin(11 * v + i)) * v**2)[:, None]
        emit(path + offset + EYE_ANCHOR, 4, 0.000023)
        # Fair isolated long chords without adding points to the record.
        arc = strands[-1].points
        for _ in range(2):
            arc[1:-1] = 0.18 * (arc[:-2] + arc[2:]) + 0.64 * arc[1:-1]
        if shoulder:
            # These fine tips rotate with their head triangles. Sweep the
            # rear fibers behind the shoulder through a pitched turn.
            extra = smooth(-0.077, arc[-1, 1] - EYE_ANCHOR[1], arc[:, 1] - EYE_ANCHOR[1])
            rear = smooth(-0.035, -0.137, arc[:, 2] - EYE_ANCHOR[2])
            front = 1 - rear
            # End all sixteen shoulder glints just over the moving collar.
            # Follow a forward turn with the cheek bank, leaving the back
            # bank outside the crest during a nod.
            height = -0.140 + 0.0015 * np.sin(i * 3.41)
            arc[:, 1] += (height + EYE_ANCHOR[1] - arc[-1, 1]) * extra
            arc[:, 0] += 0.007 * np.sign(arc[:, 0]) * extra * front
            arc[:, 2] += (0.009 * front - 0.020 * rear) * extra
    if head is not None:
        _seat_strands(strands, head, frame)
    return strands[::4] + [s for i, s in enumerate(strands) if i % 4]
