"""Cut the zip and storm flaps into the body and stand collar."""

import numpy as np
from avatar_rig_kit._tooling import unit

FRONT = [(0.019, 0.038), (0.093, 0.009), (0.145, 0.077), (0.133, 0.212), (0.066, 0.293), (0.019, 0.244)]
BACK = [(0.347, 0.049), (0.426, 0.011), (0.481, 0.104), (0.457, 0.219), (0.387, 0.252), (0.345, 0.153)]


def topstitch(p, b):
    from surface import Surface

    block = Surface(p)
    for sign in [-1, 1]:
        for path, dye in [(FRONT, "gold"), (BACK, "metal")]:
            points = [(0.5 + sign * u, v) for u, v in path[2:]]
            block.welt(points, "seam", dye, pitch=b.lod(10, 13), base=b.lod(1.4, 2.6), crown=b.lod(3.8, 4.6))


def placket(p, b):
    # The opening replaces the centre two quads on every course. The
    # welt and teeth share their boundary with the fitted front, including
    # its cage deformation. There is no floating strip over the rib cage.
    belt_to_neck = p.guides.pop("front")
    centre = [row[1] for row in belt_to_neck]
    path = np.asarray([p.points[i] for i in centre])
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    v = 1 - arc / arc[-1]
    flaps = {}
    rows = []
    # Millimetres from the coil axis and loft above the jacket face.
    profile = [(3.2, 3.4), (5.4, 8.2), (13, 8.6), (16.8, 1.1)]
    if b.mobile:
        profile = [(4.3, 3.4), (8.4, 8), (16.8, 0.9)]
    us = np.array([x for x, _ in profile]) / 33.6
    us = np.r_[-us[::-1], 0, us] + 0.5
    for i, (left, c, right) in enumerate(belt_to_neck):
        mid = path[i]
        near = min(abs(p.points[k][0]) for k in (left, right))
        half = min(16.8, near * 0.78)
        taper = min(1, 0.24 * (len(path) - 1 - i))
        dz = np.array([0, 0, taper])
        ends = []
        for idx in (left, right):
            strip = []
            for x, d in profile:
                t = x * half / (16.8 * near)
                at = mid + t * (p.points[idx] - mid) + dz * d
                strip.append(p.add(at, p.parts[c]).item())
            flaps[idx, c] = (strip[-1], t)
            ends.append(strip)
        p.points[c] = mid + dz * 3.6
        rows.append([*ends[0][::-1], c, *ends[1]])
    for i, face in enumerate(p.faces):
        # Quads on either side of the original centre column become
        # the shoulders of the two lips. Keep the fabric UV density.
        replacement = list(face)
        uv = np.array(p.charts[i])
        for a, c in enumerate(face):
            for j in ((a + 1) % len(face), a - 1):
                if (face[j], c) in flaps:
                    replacement[a], blend = flaps[face[j], c]
                    uv[a] += blend * (uv[j] - uv[a])
        p.faces[i], p.charts[i] = tuple(replacement), uv.tolist()
    for i, row in enumerate(rows[1:]):
        p.join(rows[i], row, "zip", v[i], v[i + 1], wrap=False, us=us)

    # Sliding block and pierced-look pull tab seated above the raised lips.
    k = np.argmin(abs(path[:, 1] - (b.ay + b.pick(2, 0))))
    up = unit(path[k + 1] - path[k - 1])
    across = np.array([1, 0, 0])
    n = np.cross(across, up)
    # Continuous casting, with a stepped brass bail and bevelled steel head.
    levels = [(-33, 5, 14.6), (-30, 7.2, 14.6), (-11, 5.6, 15), (-5, 9.5, 14), (5, 9.5, 14), (7, 7, 14)]
    a = np.arange(b.lod(8, 4)) * np.pi * 2 / b.lod(8, 4) - np.pi * 0.75
    sections = []
    for level, width, stand in levels:
        offset = np.sin(a)[:, None] * across * width + np.cos(a)[:, None] * n * 3.8
        sections.append(path[k] + n * stand + up * level + offset)
    p.loft(sections, "slider", ["gold", "gold", "gold", "metal", "gold"], caps=True)
