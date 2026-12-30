"""Paint the finger, palm and nail islands in the bind space of each hand."""

import numpy as np
from anatomy import SIDES, axes, bell, load, ramp
from avatar_rig_kit._tooling import unit
from paint import mix, u8


def fragments(mesh, selected, size):
    """Sample positions in UV space without resampling across palm cuts."""
    points, addresses = [], []
    for ids, uv in zip(axes(mesh)[selected], mesh["uv"][mesh["triangles"][selected]], strict=True):
        corner = uv * size - 0.5
        lo = np.ceil(corner.min(0)).astype(int)
        hi = np.floor(corner.max(0)).astype(int) + 1
        x, y = np.mgrid[lo[0] : hi[0], lo[1] : hi[1]]
        texels = np.column_stack((x.ravel(), y.ravel()))
        coords = (texels - corner[0]) @ np.linalg.inv(corner[1:] - corner[0])
        bary = np.c_[1 - coords.sum(1), coords]
        valid = bary.min(1) >= -1e-7
        points.append(bary[valid] @ mesh["v"][ids])
        addresses.append(texels[valid])
    return np.vstack(addresses).T, np.vstack(points)


def anatomy(points, mesh, joints, side, scale):
    nail, edge, flush, creases, bone = np.zeros((5, len(points)))
    relief = np.zeros_like(nail)
    back = np.array([0.0, 1.0, 0.0])
    for digit, radius in zip(
        ("Thumb", "Index", "Middle", "Ring", "Little"), (6.2, 4.47, 4.57, 4.29, 3.66), strict=True
    ):
        name = side + digit
        proximal = joints[name + "Proximal"]
        middle = proximal if digit == "Thumb" else joints[name + "Intermediate"]
        distal = joints[name + "Distal"]
        tip = mesh["v"][mesh["g_" + name + "Distal"] > 0.48] / scale
        forward = unit(distal - middle)
        normal = back if digit != "Thumb" else np.array([0, 0.59, 0.81])
        across = unit(np.cross(forward, normal))
        dorsal = unit(np.cross(across, forward))
        # The nail bed follows the longest axis of the distal phalanx.
        end = (tip @ forward).max()
        center = tip[tip @ forward > end - 15].mean(0)
        length = end - points @ forward
        cross = (points - center) @ across
        top = (points - center) @ dorsal
        depth = radius * 1.33
        curve = (abs(length - depth - 1.9) / depth) ** 2.55 + (abs(cross) / radius) ** 2.37
        cover = ramp(0.5, 3.4, top)
        bed = ramp(1.29, 0.71, curve) * cover
        nail += bed
        edge += bed * ramp(4.59, 2.12, length)
        relief += 0.23 * bed - 0.147 * bell(curve, 1.17, 0.39) * cover
        flush += 0.17 * bell(length, 7, 16) * bell(cross, 0, radius * 1.65) * bell(top, 0, 9)
        for joint in (middle, distal, proximal) if digit != "Thumb" else (proximal, distal):
            diff = points - joint
            t = diff @ forward
            mask = bell(diff @ across, 0, radius * 1.85) * bell(diff @ dorsal, 0, 16)
            bone += mask * bell(t, 2, 6.5)
            creases += mask * (bell(t, 0, 1.4) + 0.52 * bell(t, -3, 0.99))
        if digit != "Thumb":
            delta = points - proximal
            t = delta[:, 0] * (1 if side == "left" else -1)
            ridge = bell(delta[:, 2], t * ((proximal[2] - joints[side + "Hand"][2]) / 135), 4.46)
            relief += 0.46 * ridge * bell(t, -34, 28) * ramp(0, 8, delta[:, 1])
    return nail, edge, flush, creases, bone, relief + 0.34 * bone - 0.075 * creases


def paint_hands(figure, folder, atlas):
    mesh, rig = load(folder / "Desktop.npz"), load(folder / "rig.npz")
    joints = dict(zip(rig["names"], rig["positions"] / figure.scale, strict=True))
    size = len(atlas["Normal"])
    f = axes(mesh)
    for side, _, arm, _ in SIDES:
        use = (f.min(1) >= arm + 39 * 32) & (f.max(1) < arm + 1676)
        (x, y), points = fragments(mesh, use, size)
        nail, tip, flush, crease, bone, height = anatomy(
            points / figure.scale, mesh, joints, side, figure.scale
        )
        color = atlas["Albedo"][y, x].astype(float)
        mix(color, (187, 106, 85), flush + 0.143 * bone + 0.16 * crease)
        mix(color, (235, 172, 151), nail)
        mix(color, (249, 214, 191), tip)
        normal = atlas["Normal"][y, x].astype(float) / 127.5 - 1
        # Stay within the current chart for both differences. This keeps
        # creases and nails free of dark lines across the backs of fingers.
        xy = np.c_[y, x]
        yy, xx = (xy - xy.min(0) + 4).T
        relief = np.full((yy.max() + 5, xx.max() + 5), np.nan)
        relief[yy, xx] = height
        for i, (dy, dx) in enumerate(((0, 1), (1, 0))):
            d = relief[yy + dy, xx + dx] - relief[yy - dy, xx - dx]
            normal[:, i] += (-1 if i == 0 else 1) * 0.5 * np.nan_to_num(d)
        atlas["Albedo"][y, x] = u8(color)
        atlas["Normal"][y, x] = u8(127.5 + 127.5 * unit(normal))
        atlas["ORM"][y, x, 1] = u8(atlas["ORM"][y, x, 1] - 45 * nail + 8 * crease)
        if atlas["Tint"][y, x].any() or nail.sum() < size * 0.01:
            raise ValueError("Unexpected fingertip UV registration")
