"""Compile the evaluated Blender guide trees to one indexed, skinned draw."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace

import numpy as np

from .._tooling import require, write_json
from . import curves_groom
from ._geometry import (
    HairMesh,
    build_hair_cards,
    hairline_elevation,
    resample_guide,
    shade_fitted_mesh,
    smooth,
)
from .atlas_baker import ATLAS_LANES
from .fit import BAND_SLOPE, BAND_Y, CENTER, GOGGLE_OFFSET, Registration
from .styles import CHAINS, STYLES, guide_locks

BUDGETS = {"desktop": 12000, "mobile": 6000}
TUCKS = ("hatTuck", "goggleTuck")


@dataclass(frozen=True, slots=True)
class Groom:
    mesh: HairMesh
    hat: np.ndarray
    goggles: np.ndarray
    joints: np.ndarray
    weights: np.ndarray
    chains: np.ndarray
    clearance: dict
    layout: dict


def swing(style, index):
    return 0.049 if style in (STYLES[2], STYLES[5]) and index >= 2 else 0.032


def _weights(style, cards, count, cap_size, xyz, hat, goggles):
    """Root-pin the growth band and gradually free the distal three hinges."""
    js = np.zeros((count, 4), dtype=np.uint16)
    ws = np.zeros_like(js, dtype=float)
    ws[:, 0] = 1.0
    groups = [[] for _ in range(CHAINS[style])]
    start = cap_size
    for card in cards:
        length = len(card.points) * card.columns
        section = slice(start, start + length)
        centers = xyz[section].reshape(-1, card.columns, 3).mean(1)
        groups[card.chain].append(resample_guide(centers, 6)[2:5])
        idx = 1 + 3 * card.chain
        js[section, 1:] = [idx, idx + 1, idx + 2]
        t = np.linspace(0, 1, len(centers))
        motion = 0.34 if card.region == "knot" else 0.86
        free = smooth(0.35, 1.0, t) * motion
        b = smooth(0.39, 0.70, t)
        c = smooth(0.70, 1.0, t)
        w = np.column_stack((1 - free, free * (1 - b), free * (b - c), free * c))
        ws[section] = np.repeat(w, card.columns, axis=0)
        start += length
    chains = []
    motion_bounds = np.zeros((3, count))
    for i, paths in enumerate(groups):
        mid = np.median(paths, axis=0)
        # A mean of opposing loops may place a pivot inside a collider.
        chain = min(paths, key=lambda q: np.linalg.norm(q - mid))
        chains.append(chain)
        mask = js[:, 1] == 1 + 3 * i
        angles = swing(style, i) * np.array([1.0, 1.45 * 1.27, 1.9])
        cumulative = np.cumsum(ws[mask, 1:][:, ::-1], axis=1)[:, ::-1]

        def travel(pos, chain=chain, angles=angles, cumulative=cumulative):
            return (cumulative * angles * np.linalg.norm(pos[:, None] - chain, axis=2)).sum(1)

        _, y, z = (goggles[mask] - GOGGLE_OFFSET).T
        free = smooth(0.016, 0.039, abs(y - BAND_Y - BAND_SLOPE * z))
        limit = 0.00006 + free * (0.0014 + 0.006 * smooth(0.08, -0.044, y))
        reach = np.stack([travel(p[mask]) for p in (xyz, hat, goggles)])
        scale = np.minimum(1, limit / np.maximum(reach.max(0), 1e-7))
        motion_bounds[:, mask] = reach * scale
        ws[mask, 1:] *= scale[:, None]
        ws[mask, 0] = 1.0 - ws[mask, 1:].sum(1)
    return js, ws, np.stack(chains), motion_bounds


def evaluate(registration, style):
    """One editable native Hair Curves object per style drives both LODs."""
    locks = guide_locks(registration.scalp, style)
    obj = curves_groom.create_hair_curves(
        style,
        [p.guide for p in locks],
        surface=registration.surface,
        node_groups=("Set Hair Curve Profile",),
    )
    # Keep authoring metadata beside the native curve profiles.
    for field, values in (
        ("atlas_lane", [lock.lane for lock in locks]),
        ("protected_boundary", [int(lock.protected) for lock in locks]),
        ("spring_chain", [lock.chain for lock in locks]),
        ("strip_profile", [("v", "cross", "tube").index(lock.profile) for lock in locks]),
    ):
        attr = obj.data.attributes.new(field, "INT", "CURVE")
        attr.data.foreach_set("value", np.array(values, np.int32))
    fitted = curves_groom.read_hair_curves(obj)
    return [replace(lock, guide=g) for lock, g in zip(locks, fitted, strict=True)]


def _pigment(cap, growth, cards):
    """Feather the chart and let the first visible fibres carry the hairline."""
    x, y, z = (cap - CENTER).T
    yaw = np.rad2deg(np.arctan2(x, z))
    pitch = np.rad2deg(np.arctan2(y, np.hypot(x, z)))
    front = smooth(78, 47, abs(yaw))
    # Delay the cap until well inside the hair. Its edge follows the
    # follicles independently of the geodesic feather on the source chart.
    start = hairline_elevation(yaw) + 7.0
    cap_alpha = smooth(0, 0.96, growth) * (1 - front * (1 - smooth(start, start + 19, pitch)))
    gray = 0.98 - 0.27 * cap_alpha
    colors = [np.column_stack((gray, gray, gray, cap_alpha))]
    for card in cards:
        t = np.linspace(0, 1, len(card.points))
        phase = np.sin(2.18 * card.parent)
        shadow = (0.82 + 0.14 * smooth(0.0, 0.42, t)) * (0.90 + 0.09 * phase)
        fade = 0.075 + 0.925 * smooth(0, 0.21, t)
        fade *= 1 - 0.76 * smooth(0.85, 1.0, t)
        if card.protected:
            shadow = 0.985 - (0.10 - 0.074 * phase) * smooth(0, 0.57, t)
        if card.seated_rows > 1:
            # The renderer alpha-tests the product of the atlas and the
            # vertex fade. Cross cutoff on the seated lead-in, before
            # letting the guide roll away from the skull.
            fade[0] = 0.012
            fade[1] = 0.36 + 0.064 * phase
            fade[2] = 0.75 + 0.08 * phase
        if card.region == "baby":
            fade *= 0.49 + 0.10 * phase
        if card.region in ("loc", "front_loc") and card.profile == "tube":
            fade[2:-1] = 1
            fade[-1] = 0.67
        color = np.column_stack((shadow, shadow, shadow, fade))
        strip = np.repeat(color, card.columns, axis=0)
        if card.region in ("hairline", "inner"):
            # A shallow slope across the first exposed row breaks the
            # horizontal alpha-test edge of a single ribbon.
            edge = np.linspace(-1, 1, card.columns)
            strip[card.columns : 2 * card.columns, 3] += edge * 0.038 * np.cos(4.8 * card.parent)
        if card.region == "brush":
            # This low strip follows the webbing only in the tucked pose.
            strip[:, 3].reshape(-1, card.columns)[1:-1] = (0.31, 1, 0.31)
        colors.append(strip)
    return np.vstack(colors)


def _strand_uv(uv, card):
    """Place exposed roots past the dark heel of the unchanged strand atlas."""
    if card.region == "brush":
        uv[:, :, 0] = np.array([0.38, 0.47, 0.56]) / ATLAS_LANES
        uv[1:-1, :, 1] = np.linspace(0.225, 0.686, len(uv) - 2)[:, None]
        return
    if card.region in ("inner", "earline", "seam", "ear", "occipital"):
        # Dense central fibres close the coverage layer. Neighbouring
        # locks and wisps still use the full broken edges of the lane.
        u = uv[:, :, 0] * ATLAS_LANES - card.lane
        width = 0.23 if card.region in ("earline", "occipital", "seam") else 0.55
        uv[:, :, 0] = (card.lane + 0.5 + (u - 0.5) * width) / ATLAS_LANES
    if card.protected or card.region in ("loc", "base", "drape", "sweep"):
        first = 0.30 if card.seated_rows > 1 else 0.21
        last = (
            0.69
            if card.region in ("earline", "ear", "inner", "seam", "loc", "front_loc", "occipital")
            else 0.85
        )
        uv[1:-1, :, 1] = np.linspace(first, last, len(uv) - 2)[:, None]


def _dome(p, fixed):
    """Ease protruding ribbon edges into a shared crown before contact fitting."""
    local = p - [0, 0.097, -0.012]
    radius = np.linalg.norm(local / [0.107, 0.106, 0.130], axis=1)
    surplus = np.maximum(radius - 0.973, 0)
    pressure = surplus**2 / (0.027 + surplus)
    # Keep the front rolls a little asymmetric on either side of the part.
    weight = np.tanh(local[:, 0] / 0.015) * smooth(0.092, 0.028, abs(local[:, 0]))
    pressure -= 0.017 * weight * smooth(-0.04, 0.076, local[:, 2])
    blend = smooth(0.110, 0.152, p[:, 1]) * ~fixed
    return p - local * (pressure * blend / radius)[:, None]


def _sweep_back(p, cards):
    """Let the helmet draw the loose front lengths toward the angle of the jaw."""
    loose = np.repeat(
        [c.region in ("frame", "part", "drape", "feather", "fringe", "front_loc", "loc") for c in cards],
        [c.columns * len(c.points) for c in cards],
    )
    x, y, z = p.T
    turn = 0.43 * np.sign(x) * smooth(0.090, 0.009, y) * smooth(0.015, 0.084, z) * loose
    c, s = np.cos(turn), np.sin(turn)
    return np.column_stack((x * c + z * s, y, z * c - x * s))


def compile_groom(r, style, tier, locks):
    mobile = tier == "mobile"
    cards = curves_groom.hierarchical_clumps(locks, r.scalp, BUDGETS[tier] - len(r.faces), mobile=mobile)
    strands = build_hair_cards(cards, r.scalp, columns=ATLAS_LANES, camber=0.20)
    n = len(r.cap)
    roots = strands.uv[:, 1] < 0.008
    seated = roots.copy()
    seams = []
    boundaries = {}
    start = 0
    for card in cards:
        length = len(card.points) * card.columns
        if card.protected:
            boundaries.setdefault(card.region, []).append(n + start)
        seated[start : start + card.columns * card.seated_rows] = True
        _strand_uv(strands.uv[start : start + length].reshape(-1, card.columns, 2), card)
        if card.profile == "tube":
            seams.append(np.arange(start, start + length).reshape(-1, card.columns)[:, [0, -1]])
        start += length
    constraints = (strands.triangles, tier, seated, seams)
    points = strands.positions
    if style == STYLES[2]:
        parting = np.repeat([c.region == "seam" for c in cards], [c.columns * len(c.points) for c in cards])
        points = _dome(points, seated | parting)
    p = r.resolve(r.dress(points, roots, cards), *constraints)
    shell, strap = r.gear[tier]
    g = r.resolve(r.goggles(p, tier, seated, cards), *constraints, strap, rest=p)
    tucked = _sweep_back(p, cards) if style in (STYLES[2], STYLES[5]) else p
    h = r.resolve(r.helmet(tucked, tier, seated), *constraints, shell, rest=p)
    seams = [pair + n for pair in seams]
    start += n
    # Keep the feathered cap on the softly lit middle of the root lane.
    cap_uv = (r.uv * [0.66, 0.46] + [0.17, 0.245]) / [ATLAS_LANES, 1]
    positions = np.vstack((r.cap, p))
    faces = np.vstack((r.faces, strands.triangles + n))
    uv = np.vstack((cap_uv, strands.uv))
    hat = np.vstack((r.cap, h))
    goggles = np.vstack((r.cap, g))
    tip = np.r_[np.zeros(n), (strands.uv[:, 1] - 0.007) / 0.986]
    mesh = shade_fitted_mesh(
        positions, faces, uv, CENTER, tip, _pigment(r.cap, r.growth, cards), tube_seams=seams
    )
    j, w, chains, travel = _weights(style, cards, start, n, positions, hat, goggles)
    scale = r.spring_scale(tier, (positions, hat, goggles), faces, travel)
    for pair in seams:
        scale[pair] = scale[pair].min(axis=1, keepdims=True)
    w[:, 1:] *= scale[:, None]
    w[:, 0] = 1.0 - w[:, 1:].sum(1)
    layout = {
        "capVertexCount": n,
        "capTriangleCount": len(r.faces),
        "cranialCenterM": CENTER.tolist(),
        "guides": len(locks),
        "protectedStarts": boundaries,
        "profiles": dict(Counter(c.profile for c in cards)),
        "lanes": np.bincount([c.lane for c in cards], minlength=ATLAS_LANES).tolist(),
    }
    require(start == len(positions) and len(faces) <= BUDGETS[tier], "Layout exceeds budget")
    return Groom(
        replace(mesh, positions=positions + r.head),
        hat - positions,
        goggles - positions,
        j,
        w,
        chains + r.head,
        r.clearance(),
        layout,
    )


def native(library, work, styles, *, save_curves=False):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    work.mkdir(parents=True, exist_ok=True)
    r = Registration(library)
    for style in styles:
        locks = evaluate(r, style)
        for tier in BUDGETS:
            g = compile_groom(r, style, tier, locks)
            prefix = work / f"{style}_{tier}"
            np.savez(
                prefix,
                **g.mesh.attributes,
                triangles=g.mesh.triangles,
                hatTuck=g.hat,
                goggleTuck=g.goggles,
                joints=g.joints,
                weights=g.weights,
                chains=g.chains,
            )
            write_json(prefix.with_suffix(".json"), {"clearance": g.clearance, "layout": g.layout})
            protected = sum(map(len, g.layout["protectedStarts"].values()))
            print(style, tier, len(g.mesh.triangles), "triangles", protected, "protected cards", flush=True)
        bpy.data.objects[style].hide_set(style != styles[0])
    if save_curves:
        bpy.ops.wm.save_as_mainfile(filepath=str(work / "guides.blend"), compress=True)
