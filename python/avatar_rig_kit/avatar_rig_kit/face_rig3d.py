"""Fit a 52-channel relative face rig in Blender, in local Z-up millimetres.

The landmark and UV-lining solvers share the final pose constraints, semantic
groups, lash clearance, ink, split and export. Importing the configuration or
numerical helpers does not require Blender.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avatar_rig_kit._face3d import (
    ARKIT_NAMES,
    SIDES,
    adjacency,
    check_paths,
    coordinates,
    indices,
    islands,
    load_config,
    nearest,
    open_base,
    ramp,
    rings,
)
from avatar_rig_kit._face3d_lining import fit_lining, shade_lining
from avatar_rig_kit._face3d_parts import LinedFace, classify
from avatar_rig_kit._face3d_split import split_budget, split_head_and_body_mesh
from avatar_rig_kit._face3d_texture import (
    encode_png,
    pack_png_into_node,
    pbr_nodes,
    rasterize_uv_triangles,
    read_image_u8,
)
from avatar_rig_kit._gltf import Document
from avatar_rig_kit.face3d_ink import semantic_parts, write_ink_attribute

NAMES = ARKIT_NAMES


def trace_loop(adj, cycle, start, end):
    """Split a closed edge loop at two landmarks, including both endpoints."""
    paths = []
    for v in sorted(cycle.intersection(adj[start])):
        path = [start, v]
        while path[-1] != end:
            choices = cycle.intersection(adj[path[-1]]) - set(path)
            if len(choices) != 1:
                raise ValueError("Ambiguous rim, check the edge loop landmarks")
            path.append(choices.pop())
        paths.append(np.asarray(path))
    if len(paths) != 2:
        raise ValueError("Expected a closed loop")
    return paths


class Diffusion:
    """Discrete Dirichlet extension on a patch with fixed outside vertices.

    A small precomputed matrix transfers handles to all free vertices. This
    also fits positions, useful for redistributing tessellation after closure.
    """

    def __init__(self, rig, free, power=0.0):
        self.inner = ii = indices(free)
        self.boundary = bb = indices({j for i in ii for j in rig.adj[i]} - set(ii))
        pos = {v: n for n, v in enumerate(np.r_[ii, bb])}
        lap = np.zeros((len(ii), len(pos)))
        for r, i in enumerate(ii):
            for j in rig.adj[i]:
                lap[r, pos[j]] = -(max(0.6, np.linalg.norm(rig.src[i] - rig.src[j])) ** -power)
            lap[r, r] = -lap[r].sum()
        self.map = np.linalg.solve(lap[:, : len(ii)], -lap[:, len(ii) :])

    def solve(self, field, retain=0.0):
        dest = self.map @ field[self.boundary]
        field[self.inner] = dest * (1 - retain) + retain * field[self.inner]


def lip_coordinates(rig):
    """Propagate coordinates from the UV seam through parallel quad strips."""
    cfg, seam = rig.cfg["mouth"], rig.lip
    if "upper_lip" in rig.parts:
        # A sculpted mouth already has separate upper/lower contact loops.
        # Use the authored contour and do not invent extra lining vertices.
        width = cfg["half_width"]
        ids = indices(seam)
        upper = set(rig.parts["upper_lip"])
        lower = set(rig.parts["lower_lip"])
        sign = np.array([int(i in upper) - int(i in lower) for i in ids])
        yield ids, np.clip(rig.x[ids] / width, -1, 1), sign, 0
        return
    corners = []
    for s in (-1, 1):
        x, y, z = cfg["corner"]
        corners.append(nearest(rig.src, seam, (rig.mid + s * x, y, z)))
    bottom, top = sorted(trace_loop(rig.adj, seam, *corners), key=lambda p: rig.z[p].mean())
    samples = {}
    for sign, path in [(-1, bottom), (1, top)]:
        for i, t in zip(path, np.linspace(-1.0, 1.0, len(path))):
            u = t * (1.16 - 0.16 * t * t)
            samples[i] = (u, sign if i not in corners else 0)
    done = set()
    for k in range(len(cfg["widths"])):
        ii = indices(samples)
        u, sign = np.array([samples[i] for i in ii]).T
        yield ii, u, sign, k
        done.update(ii)
        if k + 1 < len(cfg["widths"]):
            outside = {j: samples[i] for i in ii for j in rig.adj[i] if j in rig.skin and j not in done}
            if len(outside) != len(ii):
                raise ValueError("Too many lip profile rings for the quad strip")
            samples = outside


def articulate_lip(rig, ii, u, side, k):
    c, d = rig.cfg["mouth"], rig.keys
    a = np.abs(u)
    arc = np.maximum(0.0, 1.0 - u * u)
    v = side * np.sqrt(arc)
    upper = (side > 0).astype(float)
    lower = (side < 0).astype(float)
    opening = arc**0.84
    # The two lips meet on the second ring. The rings on either side
    # curve into the mouth and over the vermilion border respectively.
    x = rig.mid + u * (c["half_width"] + c["widths"][k])
    y = c["line_y"] + c["depth_bow"] * u * u + c["depths"][k] + c["lower_setback"] * lower * arc
    z = c["line_z"] + c["bow"] * u * u + c["heights"][k] * v
    if "upper_lip" in rig.parts:
        x, y, z = rig.src[ii].T.copy()
    if rig.cfg["rig"]["lip_seam"] == "sealed_recess" and k == 0:
        y = c["line_y"] + c["depth_bow"] * u * u + c.get("recess_mm", 1.3) * arc
        z = c["line_z"] + c["bow"] * u * u
    rig.base[ii] = np.column_stack((x, y, z))

    def move(name, dx=0.0, dy=0.0, dz=0.0):
        d[name][ii] = np.column_stack(np.broadcast_arrays(dx, dy, dz, u)[:3])

    jaw = 0.35 + (0.65 * lower - 0.35 * upper) * opening
    dz = (
        c["jaw_corner"]
        + (upper * (c["jaw_lift"] - c["jaw_corner"]) - lower * (c["jaw_drop"] + c["jaw_corner"])) * opening
    )
    move("jawOpen", -0.4 * u, 3.7 * jaw, dz)
    move("jawForward", 0, -c["jaw_forward"] * jaw, 0.6 * jaw)
    for s, label in SIDES:
        w = ramp(-0.48, 0.48, s * u)
        corner = w * u * u * (1.54 - 0.54 * u * u)
        move("jaw" + label, s * c["jaw_slide"] * jaw)
        move("mouth" + label, s * c["shift"], s * u * 3.0, -0.35 * s * u)
        move("mouthSmile" + label, s * 4.6 * corner, 1.9 * corner, c["smile"] * corner - 0.85 * w * opening)
        move(
            "mouthFrown" + label, -0.45 * s * corner, 0.75 * corner, -c["frown"] * corner + 1.3 * w * opening
        )
        move("mouthDimple" + label, 3.3 * s * corner, c["dimple"] * w * a**3, 1.4 * corner)
        move("mouthStretch" + label, c["stretch"] * u * w, 1.6 * corner, -0.65 * corner)
        move(
            "mouthPress" + label,
            -1.65 * u * w,
            c["press"] * w * (1.0 - 0.45 * u * u),
            w * (1.45 * arc - 0.8 * u * u) - 0.26 * v * w * c["heights"][k],
        )
        move(
            "mouthLowerDown" + label,
            1.55 * s * w * lower * opening,
            0.65 * w * lower * opening,
            -c["lower_down"] * lower * w * opening * (1.0 + 1.3 * u * u),
        )
        move(
            "mouthUpperUp" + label,
            0.8 * s * w * upper * opening,
            -1.4 * w * upper * opening,
            c["upper_up"] * upper * w * opening * (1.0 + 1.45 * u * u),
        )
    for key, spec in [("mouthPucker", "pucker"), ("mouthFunnel", "funnel")]:
        narrow, push, gap = c[spec]
        move(
            key,
            -narrow * u,
            -push * (1.0 - 0.5 * u * u),
            -c["bow"] * u * u + side * gap * arc**0.72 - 0.5 * lower * arc,
        )
    # Support shapes roll and press the border at the neutral seal.
    move(
        "mouthClose",
        -1.55 * u,
        -1.65 * arc - 1.2 * lower * arc,
        1.85 * arc - c["seal"] * v * (0.5 + 0.32 * c["heights"][k]),
    )
    for label, influence, sign in [("Upper", upper, 1), ("Lower", lower, -1)]:
        roll = influence * arc
        move(
            "mouthRoll" + label,
            -0.55 * u,
            (3.45 - 0.48 * k) * roll + 0.55 * u * u,
            -sign * 0.52 * roll * c["heights"][k] - sign * 0.85 * arc,
        )
        move(
            "mouthShrug" + label,
            -1.1 * u,
            -2.45 * roll,
            (3.25 if sign > 0 else 2.7) * roll + 0.38 * arc - 0.7 * u * u,
        )


def mouth(rig):
    c, d = rig.cfg["mouth"], rig.keys
    skin = indices(rig.skin)
    x, y, z = rig.x[skin], rig.y[skin], rig.z[skin]
    chin = ramp(*c["chin_z"], z) * ramp(*c["chin_x"], abs(x)) * ramp(*c["chin_y"], y)
    d["jawOpen"][skin, 1] = c["chin_back"] * chin
    d["jawOpen"][skin, 2] = -c["chin_drop"] * chin
    d["jawForward"][skin, 1] = -c["jaw_forward"] * chin
    for s, label in SIDES:
        d["jaw" + label][skin, 0] = s * c["jaw_slide"] * chin
    loops = list(lip_coordinates(rig))
    border = set()
    for ii, u, side, k in loops:
        articulate_lip(rig, ii, u, side, k)
        border.update(ii)
    # Fair the compressed patch into the existing chin and philtrum.
    width, floor, roof = c["patch"]
    free = set(skin[(abs(x) < width) & (z > floor) & (z < roof) & (y < c["chin_y"][0])]) - border
    outer = Diffusion(rig, free, 0.81)
    # Interpolate displacements, not positions, away from the aperture.
    # This retains the original curvature and silhouette under the jaw.
    offsets = rig.base - rig.src
    outer.solve(offsets)
    outer.solve(rig.base)
    j = outer.inner
    a = np.abs(rig.x[j])
    fair = ramp(width, c["half_width"] + 2, a) * ramp(
        floor + 3.0 + 0.42 * a, floor + 16.0 + 0.34 * a, rig.z[j]
    )
    fair *= ramp(c["line_y"] + 26, c["line_y"] + 8, rig.y[j])
    rig.base[j] = rig.src[j] + offsets[j] + 0.82 * fair[:, None] * (rig.base[j] - rig.src[j] - offsets[j])

    # First intraoral ring follows the corresponding lip, then blend into
    # the vault and jaw floor. Never include the tongue in this smoothing.
    bag = indices(rig.cavity)
    mouth_inner = {i: indices(set(rig.adj[i]) & rig.lip) for i in bag}
    mouth_inner = {i: j for i, j in mouth_inner.items() if len(j)}
    for i, near in mouth_inner.items():
        rest = rig.src[i] - rig.src[near].mean(0)
        rig.base[i] = rig.base[near].mean(0) + rest * [0.55, 1.0, 0.8]
    interior = Diffusion(
        rig, {i for i in rig.cavity if i not in mouth_inner and rig.y[i] < c["throat"][1] - 18.0}
    )
    interior.solve(rig.base, 0.52)
    floor_weight = ramp(c["line_z"] + 5, c["line_z"] - 12, rig.z[bag])
    d["jawOpen"][bag, 2] = -(1.7 + 6.2 * floor_weight)
    d["jawOpen"][bag, 1] = c["chin_back"] * floor_weight
    d["jawForward"][bag, 1] = -c["jaw_forward"] * floor_weight
    for s, label in SIDES:
        d["jaw" + label][bag, 0] = s * c["jaw_slide"] * floor_weight
    for key, delta in d.items():
        if key.startswith(("jaw", "mouth")):
            outer.solve(delta)
            for i, near in mouth_inner.items():
                delta[i] = delta[near].mean(0)
            interior.solve(delta)

    for upper in (True, False):
        teeth = indices(rig.region("upper_teeth", "teeth") if upper else rig.region("lower_teeth"))
        if not len(teeth):
            continue
        rig.base[teeth, 0] = rig.mid + rig.x[teeth] * 0.94
        rig.base[teeth, 1] += 2.5 if upper else 1.1
        rig.base[teeth, 2] += -3.9 if upper else 3.5
        d["jawOpen"][teeth] = [0, 0, 1.3] if upper else [0, 2.8, -12.7]
        if not upper:
            d["jawForward"][teeth, 1] = -c["jaw_forward"]
            for s, label in SIDES:
                d["jaw" + label][teeth, 0] = s * c["jaw_slide"]
    # The root remains welded. A soft bend along the longitudinal axis
    # turns the tip over the lower incisors, keeping the dorsum rounded.
    t = rig.tongue
    length = c["throat"][1] - c["tongue_tip"][1]
    depth = np.clip((c["throat"][1] - rig.y[t]) / length, 0.0, 1.0)
    ease = ramp(0.05, 0.91, depth)
    rig.base[t, 0] -= 0.13 * rig.x[t] * ease
    rig.base[t, 1] += 2.1 * ease
    rig.base[t, 2] += (c["line_z"] - rig.z[t]) * 0.28 * ease
    d["jawOpen"][t, 1] = 1.6 * ease
    d["jawOpen"][t, 2] = -3.7 - 2.5 * ease
    d["jawForward"][t, 1] = -3.8 * ease
    for s, label in SIDES:
        d["jaw" + label][t, 0] = s * 5.8 * ease
    # Create space between the lips for the tongue even when the input
    # stream supplies no jaw coefficient. Narrow and flatten the dorsum
    # between the incisors, leaving the visible end of the tip full.
    tongue = d["tongueOut"]
    support = indices(rig.skin | rig.cavity)
    drop, lift, stretch = c["tongue_clearance"]
    tongue[support] = (
        drop * d["jawOpen"]
        + lift * (d["mouthUpperUpLeft"] + d["mouthUpperUpRight"])
        + stretch * (d["mouthStretchLeft"] + d["mouthStretchRight"])
    )[support]
    tongue[indices(rig.region("upper_teeth", "teeth")), 2] = 2.2
    tongue[indices(rig.region("lower_teeth")), 2] = -3.65
    curve = ramp(0.09, 0.69, depth)
    narrow = curve * (1.0 - ramp(0.75, 0.97, depth))
    narrow_z = curve * (1.0 - ramp(0.75, 0.94, depth))
    tongue[t, 0] = (0.1 * ease - 0.19 * narrow) * rig.x[t]
    tongue[t, 1] = -c["tongue_reach"] * depth**1.1
    tongue[t, 2] = (
        c["tongue_lift"] * ease
        - c["tongue_curl"] * ramp(0.77, 1.015, depth)
        - 3.4 * np.sin(np.pi * depth)
        - 0.39 * ramp(0.8, 0.96, depth) * np.minimum(1.0, (rig.x[t] / 7.0) ** 2)
        - 2.0 * curve
        - 0.28 * (rig.z[t] - c["line_z"] + 4.0) * narrow_z
    )


def _socket_lids(rig, s, label):
    c, d = rig.cfg["eye"], rig.keys
    pole_x, pole_y, pole_z = c["pole"]
    pole = nearest(rig.src, rig.shell, [rig.mid + s * pole_x, pole_y, pole_z])
    if len(rig.adj[pole]) < 10:
        raise ValueError("The socket landmark must identify the triangle fan")
    n = c["rim_ring"]
    bands = list(rings([pole], rig.adj, n + 1))
    rig.eye_wall.update(set.union(*bands[: c["wall_rings"] + 1]))
    X, Y, Z = s * rig.x, rig.y, rig.z
    blink = d["eyeBlink" + label]
    wide = d["eyeWide" + label]
    squint = d["eyeSquint" + label]
    # The crease and the upper and lower lid share a single closed curve.
    ends = [min(bands[n], key=lambda i: j * X[i]) for j in (1, -1)]
    center = X[ends].mean()
    radius = np.ptp(X[ends]) * 0.5

    def arc(x):
        u = np.clip((x - center) / radius, -1.1, 1.1)
        return c["blink_height"] + c["blink_bow"] * u * u + c["blink_tilt"] * u

    def depth(x):
        t = x - pole_x
        return c["blink_y"] + c["slope"] * t + c["curvature"] * t * t

    lower_rims = []

    def fit_loop(level):
        band = bands[level]
        # At an extraordinary quad junction the next consecutive rim
        # vertex can be an extra edge away from the fan.
        loose = [i for i in band if len(band.intersection(rig.adj[i])) == 1]
        for i in loose:
            for j in loose:
                if j > i:
                    band.update(set(rig.adj[i]).intersection(rig.adj[j]) - bands[level - 1])
        caps = [min(band, key=lambda i: j * X[i]) for j in (1, -1)]
        paths = sorted(trace_loop(rig.adj, band, *caps), key=lambda p: Z[p].mean())
        lower_rims.append(paths[0])
        for sign, path in zip((-1, 1), paths):
            length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(rig.src[path], axis=0), axis=1))]
            f = 2.0 * length / length[-1] - 1.0
            # Leave a little more running room at both canthi as the vertical
            # rim edges turn horizontal. Reuse the same tangent for the roll.
            u = 0.59 * np.maximum.accumulate((X[path] - center) / radius) + 0.41 * f
            x = center + radius * u
            fall = np.maximum(0.0, 1.0 - f * f) ** 0.5
            z = arc(x) - 0.12 * sign * fall
            y = depth(x) - sign * 0.39 * fall
            if level > n:
                z += sign * fall * (2.6 if sign > 0 else 1.25)
                y -= 1.24
            blink[path] = np.column_stack((s * (x - X[path]), y - Y[path], z - Z[path]))

    fit_loop(n)
    fit_loop(n + 1)
    rig.rims.update(bands[n])
    # Fold the socket bevel *behind* the lid edge. Keep a real volume under
    # the closed lid so interpolation never flattens the triangulated wall.
    for b, layer in enumerate(bands[:n]):
        ii = indices(layer)
        t = [0.50, 0.64, 0.815][min(b, 2)]
        blink[ii, 2] = t * (arc(X[ii]) - Z[ii])
        if b < n - 1:
            blink[ii, 1] = c["wall_recess"] * (1.0 - 0.61 * b)
        else:
            blink[ii, 1] = t * (depth(X[ii]) + 5.8 - Y[ii])

    def aperture(ii, detached=False):
        u = (X[ii] - center) / radius
        pad = np.maximum(0.0, 1 - u * u)
        top = ramp(pole_z - 8, pole_z + 7, Z[ii])
        bottom = 1.0 - top
        w = 0.32 + 0.68 * pad
        wide[ii, 2] = w * (c["wide_raise"] * top - c["wide_drop"] * bottom)
        wide[ii, 0] = 1.55 * s * np.clip(u, -1.0, 1.0)
        wide[ii, 1] = -0.5 * w
        # Outer tail tracks the canthus, upper edge relaxes slightly.
        squint[ii, 2] = (0.38 + 0.62 * pad) * c["squint_raise"] * bottom - (
            c["squint_drop"] + 0.55 * u + 0.6 * u * u
        ) * top
        squint[ii, 0] = -s * 1.1 * np.clip(u, -1.0, 1.0)
        squint[ii, 1] = -w * (0.5 + 2.45 * bottom)
        if detached:
            squint[ii, 2] -= 0.4

    moving = set.union(*bands)
    aperture(indices(moving))
    # Fit a shallow smiling lower lid by arc length. A field based on X
    # alone produces a kink at the near-vertical edges of the eye opening.
    path = lower_rims[0]
    dist = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(rig.src[path], axis=0), axis=1))]
    u = 2.0 * dist / dist[-1] - 1.0
    shift = 0.31 * (center + radius * u - X[path])
    target = Z[path].min() + c["squint_raise"] + 1.95 * u - 3.35 * u * u + 3.05 * u**6
    squint[path, 2] = target - Z[path]
    squint[path, 0] += s * shift
    for i in lower_rims[1]:
        near = indices(set(path).intersection(rig.adj[i]))
        if len(near):
            squint[i] = squint[near].mean(0)
    # The fan contracts affinely in Z behind the lid. A logistic falloff
    # across the equator would invert the side triangles during a squint.
    inside = indices(set.union(*bands[:n]))
    u = (X[inside] - center) / radius
    w = 0.38 + 0.62 * np.maximum(0.0, 1.0 - u * u)
    close = c["squint_raise"] + c["squint_drop"]
    squint[inside, 2] = w * (
        0.5 * close - c["squint_drop"] - close * (Z[inside] - pole_z) / (1.95 * radius)
    ) - 1.6 * (1.0 - w)
    w, h = c["falloff"]
    free = {
        i
        for i in rig.shell
        if i not in moving and Y[i] < -145 and abs(X[i] - center) < w and abs(Z[i] - pole_z) < h
    }
    # Smooth the skin only. The edge of a detached lash must remain sharp.
    relax = Diffusion(rig, free, 1.65)
    for shape in (blink, wide, squint):
        relax.solve(shape)

    for role in ("lash", "crease"):
        ii = rig.parts.get(role + label)
        if ii is None:
            continue
        if role == "lash" and rig.cfg["rig"]["lash_mode"] == "sculpted_rim":
            _follow_rim(rig, ii, indices(bands[n]), (blink, wide, squint))
            continue
        x, y, z = X[ii], Y[ii], Z[ii]
        line = np.interp(x, *np.array(c[role + "_line"]).T)
        if role == "lash":
            # Seat the closed lash ribbon snugly along the eyelid seam without floating
            # proud or leaving jagged inner-corner spikes. Let the outer flick taper cleanly.
            edge = np.minimum(z - line, 0.0)
            rise = np.maximum(z - line, 0.0) * 0.34 + np.tanh(edge * 0.28) * 0.42
            new_z = arc(x) + rise - 0.45 + 1.6 * ramp(center + radius, center + radius * 1.56, x)
            medial_tuck = 0.75 * ramp(center - 0.15 * radius, center - 0.95 * radius, x)
            new_y = depth(x) - 1.55 + 0.16 * (y - depth(x)) + medial_tuck
        else:
            # Tuck the detached double-lid crease cleanly behind the taut closed eyelid skin
            # so full blink reads as one smooth anime arc with no floating shelf above the lash.
            new_z = arc(x) + 2.8 + 0.25 * (z - line)
            new_y = depth(x) + 1.6
        blink[ii, 1], blink[ii, 2] = new_y - y, new_z - z
        aperture(ii, True)
        if role == "lash":
            # Follow the corner continuously, including the little tail
            # curling back below it. Avoid snapping between nearest vertices.
            tail = ii[(X[ii] > center) & (Z[ii] < pole_z + 9.0)]
            t = Z[tail] - pole_z
            w = ramp(9.0, 4.0, t)
            target = -0.38 + 0.33 * t + 0.13 * (X[tail] - center - radius)
            squint[tail, 2] += w * (target - t - squint[tail, 2])
            squint[tail, 0] -= s * 0.6 * w
            squint[tail, 1] -= 0.85 * w

    # Glabellar tension tilts the upper lid with the inner brow. The
    # outer canthus remains lifted even when the brow hides under hair.
    lid = indices(
        moving | free | set(rig.parts.get("lash" + label, ())) | set(rig.parts.get("crease" + label, ()))
    )
    upper = ramp(pole_z - 6.0, pole_z + 10.0, Z[lid]) * ramp(pole_z + 36.0, pole_z + 21.0, Z[lid])
    extent = c["falloff"][0]
    horizontal = ramp(center - extent, center - radius, X[lid]) * ramp(
        center + extent, center + radius, X[lid]
    )
    slope = ramp(center - radius, center + 0.6 * radius, X[lid])
    d["browDown" + label][lid, 2] += upper * horizontal * rig.cfg["brow"]["tension"] * (1.21 * slope - 1.0)

    if rig.cfg["rig"]["eye_mode"] == "spherical_eyeball":
        return
    _disc_slide(rig, s, label, depth)


def _disc_slide(rig, s, label, depth):
    c, d = rig.cfg["eye"], rig.keys
    pole_x, _, pole_z = c["pole"]
    X = s * rig.x
    # Some Tripo highlights straddle the edge of the disc. Seat the
    # offending mark just inside the ellipse, preserving its UV and size.
    iris = rig.parts["iris" + label]
    spark = rig.parts.get("spark" + label, np.empty(0, dtype=int))
    center = rig.src[iris].mean(0)
    radius = 0.5 * np.ptp(rig.src[iris], axis=0)
    offset = rig.src[spark].mean(0) - center if len(spark) else np.zeros(3)
    r = np.linalg.norm(offset[[0, 2]] / radius[[0, 2]])
    if r > c["highlight_radius"]:
        tx, _, tz = (c["highlight_radius"] / r - 1.0) * offset
        rig.base[spark, 0] += tx
        rig.base[spark, 2] += tz
        rig.base[spark, 1] += depth(X[spark] + s * tx) - depth(X[spark]) + c["vertical_slope"] * tz
    # Translate the disc and both catchlights as one assembly along
    # the differential of the local curved surface.
    ii = np.concatenate([iris, rig.parts.get("glint" + label, np.empty(0, dtype=int)), spark])
    dx, dz = s * (rig.base[ii, 0] - rig.mid) - pole_x, rig.base[ii, 2] - pole_z
    for direction, tx, tz in [
        ("In", -c["look_in"], 0.0),
        ("Out", c["look_out"], 0.0),
        ("Up", 0.0, c["look_up"]),
        ("Down", 0.0, -c["look_down"]),
    ]:
        key = d["eyeLook" + direction + label]
        key[ii, 0] = s * tx
        key[ii, 2] = tz
        key[ii, 1] = (c["slope"] + c["curvature"] * (2.0 * dx + tx)) * tx + c["vertical_slope"] * tz
    blink, squint, wide = (d["eye" + name + label] for name in ("Blink", "Squint", "Wide"))
    blink[ii, 1] = c["disc_recess"]
    squint[ii, 1] = 1.25
    wide[ii, 0], wide[ii, 2] = -0.048 * dx * s, -0.048 * dz


def brow(rig, s, side):
    b = rig.cfg["brow"]
    z0, sigma = b["ridge"]
    for detached in (False, True):
        ii = rig.parts.get("brow" + side) if detached else rig.shell
        if ii is None:
            continue
        x, y, z = s * rig.x[ii], rig.y[ii], rig.z[ii]
        t = ramp(b["inner"], b["outer"], x)
        w = np.ones(len(ii))
        if not detached:
            strength = 0.85 if rig.cfg["rig"]["brow_mode"] == "surface_skin" else 0.34
            w = (
                strength
                * np.exp(-(((z - z0) / sigma) ** 2))
                * ramp(2, b["inner"], x)
                * ramp(b["outer"] + 12, b["outer"] - 12, x)
                * ramp(-143, -182, y)
            )
        if not detached and rig.cfg["rig"]["brow_mode"] == "surface_skin":
            rig.brow_skin.update(ii[w > 0.6])
            # A tagged, welded brow already receives the skin field.
            if "brow" + side in rig.parts:
                w[np.isin(ii, rig.parts["brow" + side])] = 0
        for name, dx, dz in [
            ("browDown" + side, -b["pinch"] * (1.0 - t), b["down"] * (1.27 * t - 1.0)),
            ("browInnerUp", -0.9 * (1.0 - t), b["inner_up"] * (1.0 - 1.1 * t)),
            ("browOuterUp" + side, 1.85 * t, b["outer_up"] * (0.09 + t)),
        ]:
            # Follow the rounding forehead as the detached strip travels.
            dy = -0.29 * dz + (0.23 + 0.57 * t) * dx - (1.65 if detached else 1.1)
            rig.keys[name][ii] += np.column_stack([s * dx * w, dy * w, dz * w])


def cheeks(rig):
    cfg = rig.cfg["cheek"]
    ii = indices(rig.shell_set - rig.cavity - set(rig.tongue))
    center, size = np.array(cfg["pad"]), np.array(cfg["size"])
    for s, label in SIDES:
        xyz = np.column_stack((rig.x[ii] * s, rig.y[ii], rig.z[ii]))
        x, y, z = xyz.T
        front = ramp(*rig.cfg["head"]["front_depth"], y)

        def pad(target, radii, xyz=xyz, front=front):
            q = np.sum(((xyz - target) / radii) ** 2, axis=1)
            return np.exp(-q) * ramp(6.0, 3.0, q) * front

        puff = pad(center, size) * ramp(13.0, 37.0, x) * ramp(center[2] + 33.0, center[2] + 10.0, z)
        lift = pad(center + [0, -5, 21], size) * ramp(8.0, 35.0, x)
        sneer = pad(cfg["ala"], cfg["ala_size"]) * ramp(-4.0, 8.0, x)
        for key, wt, vec in [
            ("cheekPuff", puff, "puff"),
            ("cheekSquint" + label, lift, "squint"),
            ("noseSneer" + label, sneer, "sneer"),
        ]:
            rig.keys[key][ii] += wt[:, None] * np.array(cfg[vec]) * [s, 1.0, 1.0]


def shade_contours(rig):
    """Style the thin ribbons with coherent split normals, retaining their UV art.

    On the upper lip, compensate for the steep shading direction of the
    source's open vermilion roll after the geometry is brought into contact.
    """
    me, cfg = rig.obj.data, rig.cfg["shading"]
    vertex = np.array([lp.vertex_index for lp in me.loops])
    normals = np.array([corner.vector[:] for corner in me.corner_normals])
    changed = np.zeros(len(rig.src), bool)
    for name in ("brow", "crease", "lash"):
        if (
            name not in cfg
            or (name == "brow" and rig.cfg["rig"]["brow_mode"] == "surface_skin")
            or (name == "lash" and rig.cfg["rig"]["lash_mode"] == "sculpted_rim")
        ):
            continue
        forward, mix = cfg[name]
        idx = indices(rig.region(name))
        target = np.array([0.0, -forward, -np.sqrt(1.0 - forward**2)])
        jj = np.isin(vertex, idx)
        normals[jj] += mix * (target - normals[jj])
        if name == "lash" and "lash_wing" in cfg:
            # Keep the outer lash flick from flashing as it turns over.
            x0, x1 = cfg["lash_wing"]
            t = ramp(x0, x1, abs(rig.x[vertex[jj]]))
            normals[jj] += t[:, None] * (np.array([0.0, 0.19, -0.982]) - normals[jj])
        changed[idx] = True
    lip_outer = list(lip_coordinates(rig))[-1]
    ids, _, side, _ = lip_outer
    upper = ids[side > 0]
    # Only correct the outward-facing transition to the philtrum.
    layers = list(rings(upper, rig.adj, 3))
    for layer, weight in zip(layers, (1.0, 0.91, 0.42, 0.08)):
        candidates = indices(layer.intersection(rig.skin))
        idx = candidates[rig.base[candidates, 2] > rig.cfg["mouth"]["line_z"] + 0.5]
        jj = np.isin(vertex, idx)
        t = rig.x[vertex[jj]] / rig.cfg["mouth"]["half_width"]
        w = weight * ramp(1.16, 0.73, np.abs(t))
        target = np.column_stack([0.32 * t, np.full(len(t), -0.92), cfg["lip_roll"] - 0.12 * np.cos(t * 5.0)])
        normals[jj] += w[:, None] * (target - normals[jj])
        changed[idx] = True
    # Smooth lower-cheek and chin split normals toward a gentle anime face ellipsoid so hard
    # 2-tone cel lighting ("As in a shot") sweeps smoothly across the compressed closed-mouth chin
    # without jagged shadow steps (keep the nose tip and eye-socket bevels crisp).
    skin_ids = indices(rig.skin - rig.eye_wall)
    sx = rig.base[skin_ids, 0] - rig.mid
    sy = rig.base[skin_ids, 1]
    sz = rig.base[skin_ids, 2]
    nose_mm = np.array(rig.cfg["head"]["nose"], dtype=np.float64)
    nose_dist = np.linalg.norm(rig.base[skin_ids] - nose_mm[None, :], axis=1)
    chin_band = (
        ramp(-155.0, -182.0, sy)
        * ramp(1368.0, 1345.0, sz)
        * ramp(1265.0, 1284.0, sz)
        * ramp(82.0, 56.0, np.abs(sx))
        * ramp(7.0, 15.0, nose_dist)
    )
    active_skin = skin_ids[chin_band > 0.01]
    if len(active_skin):
        w_map = np.zeros(len(rig.src), dtype=np.float64)
        w_map[active_skin] = 0.72 * chin_band[chin_band > 0.01]
        jj = np.isin(vertex, active_skin)
        v_jj = vertex[jj]
        px = rig.base[v_jj, 0] - rig.mid
        pz = rig.base[v_jj, 2] - 1345.0
        template = np.column_stack([0.0052 * px, np.full(len(v_jj), -1.0), 0.0038 * pz])
        template /= np.maximum(1.0e-8, np.linalg.norm(template, axis=1, keepdims=True))
        blend = w_map[v_jj][:, None]
        normals[jj] = normals[jj] + blend * (template - normals[jj])
        changed[active_skin] = True

    normals /= np.maximum(1.0e-8, np.linalg.norm(normals, axis=1, keepdims=True))
    untouched = ~changed[vertex]
    if me.has_custom_normals and me.attributes["custom_normal"].data_type == "INT16_2D":
        old = [a.value[:] for a in me.attributes["custom_normal"].data]
    else:
        old = None
    me.normals_split_custom_set(normals)
    # Avoid even a re-quantization of the packed source normals off the face.
    if old is not None:
        data = me.attributes["custom_normal"].data
        for i in np.flatnonzero(untouched):
            if data[i].value[:] != old[i]:
                data[i].value = old[i]
    me.update()


def _follow_rim(rig, vertices, rim, shapes):
    """Carry a sculpted lash ridge with nearby skin, preserving its relief."""
    ids = np.setdiff1d(vertices, rim)
    if not len(ids):
        return
    dist = np.linalg.norm(rig.src[ids, None] - rig.src[rim], axis=2)
    nearest_ids = np.argsort(dist, axis=1)[:, :3]
    weights = 1 / np.maximum(np.take_along_axis(dist, nearest_ids, axis=1), 0.05) ** 2
    weights /= weights.sum(axis=1, keepdims=True)
    for delta in shapes:
        delta[ids] = np.sum(delta[rim[nearest_ids]] * weights[:, :, None], axis=1)


def _eye_parts(rig, sign):
    ids = indices(
        rig.region(
            "eye", "iris", "eyeball", "cornea", "sclera", "glint", "spark", "back_eye", "back_glint", "pupil"
        )
    )
    return ids[sign * rig.x[ids] > 0]


def _pivot(rig, sign, ids):
    eye = rig.cfg["eye"]
    if "pivot_mm" in eye:
        x, y, z = eye["pivot_mm"]
        return np.array([rig.mid + sign * x, y, z])
    globe = indices(rig.region("eyeball", "eye", "back_eye"))
    globe = globe[sign * rig.x[globe] > 0]
    if len(globe):
        return (rig.src[globe].max(0) + rig.src[globe].min(0)) * 0.5
    if not len(ids):
        raise ValueError("spherical_eyeball requires paired eye parts")
    center = np.mean(rig.src[ids], axis=0)
    center[1] += eye.get("radius_mm", 0.5 * np.ptp(rig.src[ids, 2]))
    return center


def spherical_gaze(points, pivot, yaw_deg, pitch_deg):
    """Rigid gaze about the globe center. Positive yaw looks toward +X."""
    yaw, pitch = np.radians([yaw_deg, pitch_deg])
    x, y, z = (np.asarray(points) - pivot).T
    x, y = np.cos(yaw) * x - np.sin(yaw) * y, np.sin(yaw) * x + np.cos(yaw) * y
    y, z = np.cos(pitch) * y + np.sin(pitch) * z, -np.sin(pitch) * y + np.cos(pitch) * z
    return np.column_stack((x, y, z)) + pivot


def _spherical_eye(rig, sign, side):
    ids = _eye_parts(rig, sign)
    if not len(ids):
        raise ValueError(f"Missing spherical eye assembly for {side}")
    pivot = _pivot(rig, sign, ids)
    angles = rig.cfg["eye"].get("gaze_degrees", [18.0, 22.0, 16.0, 18.0])
    for direction, angle in zip(("In", "Out", "Up", "Down"), angles, strict=True):
        yaw = {"In": -sign * angle, "Out": sign * angle}.get(direction, 0.0)
        pitch = {"Up": angle, "Down": -angle}.get(direction, 0.0)
        target = spherical_gaze(rig.base[ids], pivot, yaw, pitch)
        rig.keys["eyeLook" + direction + side][ids] = target - rig.base[ids]
    for pose in ("Blink", "Wide", "Squint"):
        rig.keys["eye" + pose + side][ids] = 0


def _sculpted_lids(rig, sign, side):
    """Close authored rim groups over a cornea without a Tripo socket fan."""
    c = rig.cfg["eye"]
    pivot = _pivot(rig, sign, _eye_parts(rig, sign))
    radius = float(c["radius_mm"])
    blink, wide, squint = [rig.keys["eye" + k + side] for k in ("Blink", "Wide", "Squint")]
    rim = set()
    for name, vertical in (("upper_lid", 1), ("lower_lid", -1)):
        ids = rig.parts[name + side]
        rim.update(ids)
        x, _, z = (rig.src[ids] - pivot).T
        u = np.clip(x / radius, -1, 1)
        contact = c.get("lid_drop_mm", -0.18 * radius) * (1 - u * u)
        for shape, dest in (
            (blink, contact),
            (wide, z + vertical * 0.13 * radius * (1 - u * u)),
            (squint, z + (0.24 if vertical < 0 else 0.12) * (contact - z)),
        ):
            shape[ids, 2] = dest - z
            # Preserve the authored lid-to-globe separation along Y.
            front = np.sqrt(np.maximum(0.0, radius**2 - x * x - z * z))
            shape[ids, 1] = front - np.sqrt(np.maximum(0.0, radius**2 - x * x - dest * dest))
    rig.rims.update(rim)
    layers = list(rings(rim, rig.adj, 3))
    patch = set.union(*layers[1:]) & rig.shell_set - rim
    if patch:
        relax = Diffusion(rig, patch, 1.0)
        for shape in (blink, wide, squint):
            relax.solve(shape)
    for role in ("lash", "crease"):
        if role + side in rig.parts:
            _follow_rim(rig, rig.parts[role + side], indices(rim), (blink, wide, squint))


def tag_face_parts(rig):
    """Keep existing part tags and add the solver's exact vertex sets."""
    obj = rig.obj
    parts = semantic_parts(obj)
    parts["_face_eye"].update(rig.eye_wall, rig.rims, *(_eye_parts(rig, s) for s, _ in SIDES))
    for role in ("lash", "brow", "crease", "nostril"):
        parts["_face_" + role].update(rig.region(role))
    if rig.cfg["rig"]["lash_mode"] == "sculpted_rim":
        parts["_face_lash"].update(rig.rims)
    parts["_face_brow"].update(rig.brow_skin)
    parts["_face_teeth"].update(rig.region("upper_teeth", "lower_teeth", "teeth"))
    parts["_face_tongue"].update(rig.tongue)
    parts["_face_lip_seam"].update(rig.lip)
    parts["_face_glasses"].update(rig.glasses)
    parts["_face_no_ink"].update(rig.cavity, *parts.values())
    for name, members in parts.items():
        group = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
        if members:
            group.add(indices(members).tolist(), 1.0, "REPLACE")
    return {name: len(ids) for name, ids in parts.items()}


def fix_neko_lash_clearance(mesh, *, shell=None, lashes=None):
    """Seat detached lashes over the evaluated blink, squint and cheek bulge.

    Inputs are mesh indices. For already-built rigs use the semantic lash
    tag, or identify untagged legacy ribbons by their blink displacement.
    A welded rim belongs to the skin and must never be moved independently.
    """
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    me = mesh.data
    keys = me.shape_keys.key_blocks
    basis = coordinates(keys["Basis"].data).astype(float)

    def read_delta(name):
        return coordinates(keys[name].data) - basis

    blink = {side: read_delta("eyeBlink" + side) for _, side in SIDES}
    # An explicitly empty region means there is no ribbon to fix. Only
    # untagged legacy callers need the blink-based component search.
    if lashes is None:
        lashes = semantic_parts(mesh)["_face_lash"]
        if not lashes and mesh.vertex_groups.get("_face_lash") is not None:
            return {}
    else:
        lashes = set(lashes)
        if not lashes:
            return {}
    if shell is None or not lashes:
        comps = [indices(c) for c in islands(range(len(basis)), adjacency(me))]
        if shell is None:
            candidates = [
                ids
                for ids in comps
                if all(np.linalg.norm(d[ids], axis=1).max() > 0.005 for d in blink.values())
            ]
            if not candidates:
                raise ValueError("Cannot find a skin shell moved by both blink keys")
            shell = set(max(candidates, key=len))
        if not lashes:
            for ids in comps:
                if ids[0] in shell:
                    continue
                if any(
                    np.linalg.norm(d[ids], axis=1).max() > 0.015 and d[ids, 1].mean() < 0.005
                    for d in blink.values()
                ):
                    lashes.update(ids)
    detached = set(lashes) - set(shell)
    if not detached:
        return {}
    head = set(shell)
    # Match the upstream ray surface, including its quad diagonal.
    triangles = []
    for polygon in me.polygons:
        verts = polygon.vertices[:]
        if head.issuperset(verts):
            triangles.extend((verts[0], verts[i], verts[i + 1]) for i in range(1, len(verts) - 1))
    if not triangles:
        raise ValueError("Empty head surface for lash clearance")

    def ray(bvh, x, y, z):
        hit = bvh.ray_cast(Vector((x, y - 0.05, z)), Vector((0.0, 1.0, 0.0)), 0.15)[0]
        return hit.y if hit is not None else None

    stats = {}
    for _, side in SIDES:
        b = blink[side]
        s, c = read_delta("eyeSquint" + side), read_delta("cheekSquint" + side)
        lash = [i for i in detached if np.any(b[i])]
        if not lash:
            continue
        pos = basis + b
        bvh, bvh_s, bvh_c = (
            BVHTree.FromPolygons(points.tolist(), triangles, all_triangles=True)
            for points in (pos, pos + s, pos + c)
        )
        adjusted = 0
        for i in lash:
            x, y, z = pos[i]
            skin = ray(bvh, x, y, z)
            if skin is None:
                continue
            proximity = 1 - ramp(0.0035, 0.014, skin - y)
            if proximity <= 0:
                continue
            adjusted += 1
            b[i, 1] -= 0.00045 * proximity
            cheek = ray(bvh_c, x, y, z)
            if cheek is not None and cheek - skin < -0.0001:
                c[i, 1] += (max(-0.0045, cheek - skin) - 0.0004) * proximity
            squint = ray(bvh_s, x + s[i, 0], y, z + s[i, 2])
            if squint is not None and squint - skin < -0.0001:
                shift = (max(-0.0045, squint - skin) - 0.0005) * proximity
                s[i, 1] = min(s[i, 1], shift)
        for stem, delta in (("eyeBlink", b), ("eyeSquint", s), ("cheekSquint", c)):
            keys[stem + side].data.foreach_set("co", (basis + delta).astype(np.float32).ravel())
        stats[side] = adjusted
    me.update()
    return stats


def _write_shapes(face):
    """Write only head-carried parts. Keep the source coordinates exact elsewhere."""
    obj, head = face.obj, face.cfg["head"]
    allowed = np.zeros(len(face.src), bool)
    allowed[np.concatenate(list(face.parts.values()))] = True
    allowed &= face.allowed
    face.base[~allowed] = face.src[~allowed]
    basis = (face.base * 0.001).astype(np.float32)
    obj.data.vertices.foreach_set("co", basis.ravel())
    obj.data.update()
    if isinstance(face, LinedFace):
        shade_lining(face)
    elif face.cfg["rig"]["shader_mode"] == "cel" and "lip_roll" in face.cfg["shading"]:
        shade_contours(face)
    obj.shape_key_add(name="Basis", from_mix=False)
    spherical = face.cfg["rig"]["eye_mode"] == "spherical_eyeball"
    for name, delta in face.keys.items():
        delta[~allowed] = 0
        if isinstance(face, LinedFace):
            delta[np.linalg.norm(delta, axis=1) < 0.001] = 0
        target = face.base + delta
        # A per-vertex depth clamp shears the globe. Preserve its rigid
        # rotation and let QA flag any conflict with the glasses.
        if "lens" in head and not (spherical and name.startswith("eyeLook")):
            lens_x, lens_z, radius = head["lens"]
            x, y, z = target.T
            near = ((abs(x - face.mid) - lens_x) ** 2 + (z - lens_z) ** 2 < radius**2) & (delta[:, 1] < 0)
            y[near] = np.maximum(y[near], np.minimum(face.base[near, 1], head["clearance_y"]))
        target = (target * 0.001).astype(np.float32)
        if not np.isfinite(target).all() or np.array_equal(target, basis):
            raise ValueError(f"Invalid or empty shape {name}")
        key = obj.shape_key_add(name=name, from_mix=False)
        key.data.foreach_set("co", target.ravel())
        key.value = 0.0
    obj.active_shape_key_index = 0
    obj.data.update()


def build(obj, cfg):
    """Build the face in memory, ready for splitting or export."""
    import bpy

    if obj.data.shape_keys:
        raise ValueError("Expected a rest mesh without shape keys")
    face = classify(obj, cfg)
    face.base = face.src.copy()
    face.keys = {name: np.zeros_like(face.src) for name in NAMES}
    face.rims, face.brow_skin = set(), set()
    rig = face.cfg["rig"]
    if isinstance(face, LinedFace):
        fit_lining(face)
    else:
        mouth(face)
        for sign, side in SIDES:
            if "upper_lid" + side in face.parts:
                _sculpted_lids(face, sign, side)
                if rig["eye_mode"] == "disc_slide":
                    eye = face.cfg["eye"]

                    def depth(x, eye=eye):
                        t = x - eye["pole"][0]
                        return eye["blink_y"] + eye["slope"] * t + eye["curvature"] * t * t

                    _disc_slide(face, sign, side, depth)
            else:
                _socket_lids(face, sign, side)
            brow(face, sign, side)
        cheeks(face)
    if rig["eye_mode"] == "spherical_eyeball":
        for sign, side in SIDES:
            _spherical_eye(face, sign, side)
    _write_shapes(face)
    face.groups = tag_face_parts(face)
    face.lash_clearance = {}
    if rig["lash_mode"] == "ribbon":
        face.lash_clearance = fix_neko_lash_clearance(obj, shell=face.shell_set, lashes=face.region("lash"))
    obj["face3d_shader_mode"] = rig["shader_mode"]
    obj["face3d_eye_mode"] = rig["eye_mode"]
    obj["face3d_porcelain"] = face.cfg["clean"]["stylized_porcelain_flatten"]
    bpy.context.view_layer.update()
    write_ink_attribute(obj.find_armature(), obj)
    return face


def _export_glb(glb, split):
    """Blender can choose dense accessors even with try_sparse. Enforce the wire contract."""
    import bpy

    bpy.ops.export_scene.gltf(
        filepath=str(glb),
        export_format="GLB",
        export_yup=True,
        export_skins=True,
        export_animations=False,
        export_morph=True,
        export_morph_normal=False,
        export_morph_tangent=False,
        export_try_sparse_sk=True,
        export_extras=True,
        export_attributes=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
    )
    doc = Document.read(glb)
    changed = False
    head_count = 0
    for mesh in doc.data["meshes"]:
        moving = not split or mesh["name"] == "Head"
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            if "_INK" not in attrs:
                raise ValueError("Missing _INK on exported primitive")
            targets = prim.get("targets", [])
            if not moving:
                if targets:
                    raise ValueError("Found body morphs after split")
                continue
            if len(targets) != 52 or tuple(mesh["extras"]["targetNames"]) != ARKIT_NAMES:
                raise ValueError("Exported target names differ from ARKit-52")
            head_count += doc.accessors[attrs["POSITION"]]["count"]
            for target in targets:
                index = target["POSITION"]
                if "sparse" not in doc.accessors[index]:
                    values = doc.array(index)
                    if not np.any(values):
                        # A separate material primitive may be static in this pose.
                        continue
                    target["POSITION"] = doc.add(values, "VEC3", bounds=True, sparse=True)
                    changed = True
    if split and not split_budget(head_count, 52, 0)["passed"]:
        raise ValueError(f"Exported split head exceeds budget after UV/normal splits ({head_count} vertices)")
    if changed:
        doc.compact()
        doc.write(glb)
    return head_count


def _prepare_albedo(face, folder):
    nodes = pbr_nodes(face.me.materials[0])
    eye = face.cfg["eye"]
    if not eye.get("bake_sclera", False) or not face.eye_wall:
        return nodes.get("rgb")
    node = nodes["rgb"]
    rgb = read_image_u8(node.image)
    h, w = rgb.shape[:2]
    mask, xyz = rasterize_uv_triangles(face.me, face.eye_wall, w, h, face.src)
    z = eye["pole"][2]
    t = ramp(z - 7.0, z + 22.0, xyz[mask, 2])
    white, shade = np.array(eye["ivory"]), np.array(eye["upper_shade"])
    rgb[mask] = np.rint(white + t[:, None] * (shade - white))
    pack_png_into_node(node, folder, encode_png(rgb), "sRGB", "FaceBaseColor.png")
    normal = read_image_u8(nodes["nrm"].image)
    normal[mask] = (128, 128, 255)
    pack_png_into_node(nodes["nrm"], folder, encode_png(normal), "Non-Color", "FaceNormal.png")
    return node


def export(face, blend, glb, *, split_head=False, neck_z=None):
    """Keep GLB bytes in sRGB before optional Blender working-space conversion."""
    import bpy

    blend, glb = Path(blend).resolve(), Path(glb).resolve()
    check_paths(blend, glb)
    for output in (blend, glb):
        output.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.scene["look"] = "texture"
    with TemporaryDirectory(dir=blend.parent) as temp:
        folder = Path(temp)
        node = _prepare_albedo(face, folder)
        if split_head:
            split_head_and_body_mesh(face.obj, neck_z=neck_z)
        staging = folder / "rig.glb"
        count = _export_glb(staging, split_head)
        space = face.cfg["eye"].get("working_space", "sRGB")
        if space != "sRGB":
            import PyOpenColorIO as ocio

            transform = ocio.GetCurrentConfig().getProcessor("sRGB", space).getDefaultCPUProcessor()
            rgb = read_image_u8(node.image)
            for offset in range(0, len(rgb), 128):
                slab = rgb[offset : offset + 128].astype(np.float32) / 255
                transform.applyRGB(slab)
                rgb[offset : offset + 128] = np.clip(np.rint(slab * 255), 0, 255).astype(np.uint8)
            pack_png_into_node(node, folder, encode_png(rgb), space, "FaceBaseColor.png")
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=str(blend), relative_remap=False)
        staging.replace(glb)
    return count


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "config", "out-blend", "out-glb"):
        ap.add_argument("--" + name, required=True, type=Path)
    ap.add_argument("--split-head", action="store_true")
    ap.add_argument("--neck-z", type=float, help="Mesh-local split height in metres")
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    if args.neck_z is not None and not args.split_head:
        ap.error("--neck-z requires --split-head")
    check_paths(args.input, args.config, args.out_blend, args.out_glb)
    cfg = load_config(args.config)
    face = build(open_base(args.input), cfg)
    count = export(face, args.out_blend, args.out_glb, split_head=args.split_head, neck_z=args.neck_z)
    print(
        "RIG_SUMMARY",
        json.dumps(
            {
                "groups": face.groups,
                "lash_clearance": face.lash_clearance,
                "morph_vertices": count,
                "split": args.split_head,
            }
        ),
    )


if __name__ == "__main__":
    main()
