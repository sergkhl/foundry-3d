"""Finish the two equipment targets of the shared Feathered Layers cards in Blender."""

import json

import numpy as np
from avatar_rig_kit._tooling import require, smooth
from avatar_rig_kit.hair_card_gen.build import BUDGETS, swing
from avatar_rig_kit.hair_card_gen.fit import (
    BAND_SLOPE,
    BAND_Y,
    BASES,
    GOGGLE_OFFSET,
    HEAD_FITS,
    Registration,
    _spring_scale,
)
from avatar_rig_kit.hair_card_gen.quality import front_attachments

STYLE = "hair_feathered_layers"


def liner(p):
    """Gather the free ends up inside the lining, above the lower shell opening.

    Work in the common socket frame. A radial fit by itself lets the longer
    lengths pass out of the neck hole without intersecting a single triangle.
    """
    x, y, z = (p * 1000).T
    a = np.arctan2(x, z)
    r = np.hypot(x, z)
    # Sweep the cheek pieces across the ear and roll their tips under the crown.
    blend = smooth(86, 41, y)
    turn = 0.17 * np.sin(a) * blend * smooth(62, -8, y)
    limit = np.interp(
        abs(a + turn),
        np.radians([0, 45, 63, 73, 80, 89, 105, 140, 180]),
        [116, 112, 100, 93, 94, 97, 96, 96, 96],
    )
    radius = limit + 2.0 * np.tanh((r - 100) / 25)
    r = r + (radius - r) * blend
    y = np.interp(y, [-150, -30, 15, 48, 67, 86, 220], [43, 50, 54, 61, 70, 86, 220])
    return np.c_[r * np.sin(a + turn), y, r * np.cos(a + turn)] * 0.001


def webbing(p):
    """Recess both temples and the upper forehead behind the brass lens seats."""
    x, y, z = ((p - GOGGLE_OFFSET) * 1000).T
    r = np.hypot(x, z)
    a = abs(np.arctan2(x, z))
    dy = y - (1000 * BAND_Y + BAND_SLOPE * z)
    front = smooth(1.47, 0.75, a)
    strength = smooth(51 + 13 * front, 18 + 14 * front, abs(dy)) * smooth(2.07, 1.50, a)
    limit = np.interp(a, np.radians([0, 23, 41, 50, 65, 85, 110]), [107, 107, 101, 98, 93, 92, 94])
    excess = np.maximum(r - limit, 0)
    ease = 1 - strength * excess**2 / (2.0 + excess) / np.maximum(r, 1)
    return GOGGLE_OFFSET + np.c_[x * ease, y, z * ease] * 0.001


def limit_travel(fit, tier, data):
    """Recheck the finished tucks, retaining the guide motion wherever it clears."""
    weights = data["weights"]
    poses = [data["POSITION"] - fit.head + data[key] for key in ("hatTuck", "goggleTuck")]
    travel = np.zeros((len(poses), len(weights)))
    for i, pivots in enumerate(data["chains"] - fit.head):
        moving = data["joints"][:, 1] == 1 + 3 * i
        # Each child inherits all upstream swing. Compose the middle
        # joint's orthogonal pitch and yaw limits from the packed rig.
        downstream = np.cumsum(weights[moving, 1:][:, ::-1], axis=1)[:, ::-1]
        root = swing(STYLE, i)
        yaw = 1.45 * root
        middle = 2 * np.arccos(np.cos(yaw / 2) * np.cos(0.77 * yaw / 2))
        angles = np.array([root, middle, 1.9 * root])
        for row, pose in zip(travel, poses, strict=True):
            arms = np.linalg.norm(pose[moving, None] - pivots, axis=2)
            row[moving] = (downstream * angles * arms).sum(1)
    stretch = max(max(f["scale"]) / min(f["scale"]) for f in HEAD_FITS.values())
    skin = [fit.geometry[table[base, tier]] for base in BASES for table in (fit.trees, fit.bodies)]
    scale = np.ones(len(weights))
    for pose, radius, gear in zip(poses, travel, fit.gear[tier], strict=True):
        obstacles = np.vstack([*skin, fit.geometry[gear]])
        limit = _spring_scale(pose, data["triangles"], radius * stretch, obstacles)
        scale = np.minimum(scale, limit)
    # Reserve a small packing margin only on the corners that can touch.
    limited = scale < 1
    weights[limited, 1:] *= 0.96 * scale[limited, None]
    weights[limited, 0] = 1 - weights[limited, 1:].sum(1)


def finish(library, guides):
    fit = Registration(library)
    for tier in BUDGETS:
        prefix = guides / f"{STYLE}_{tier}"
        layout = json.loads(prefix.with_suffix(".json").read_text())["layout"]
        with np.load(prefix.with_suffix(".npz")) as a:
            data = dict(a)
        p = data["POSITION"] - fit.head
        faces = data["triangles"]
        protected = layout["protectedStarts"]
        roots = data["TEXCOORD_0"][:, 1] < 0.008
        starts = np.flatnonzero(roots & ~np.roll(roots, 1))
        fixed = roots.copy()
        fixed[: layout["capVertexCount"]] = True
        fixed[front_attachments(STYLE, p, data, protected, None)] = True
        require(set(layout["profiles"]) <= {"v", "flat"}, "Unexpected seam on feathered cards")
        for i, (name, refine) in enumerate((("hatTuck", liner), ("goggleTuck", webbing))):
            if i:
                # Keep the seated contact strips exactly on the inner strap.
                for start in protected["brush"]:
                    fixed[start : starts[np.searchsorted(starts, start) + 1]] = True
            original = p + data[name]
            target = refine(original)
            target[fixed] = original[fixed]
            q = fit.resolve(target, faces, tier, fixed, [], fit.gear[tier][i], rest=p)
            if not i:
                require(q[:, 1].min() > 0.030, "Hair below helmet liner")
            data[name] = q - p
        limit_travel(fit, tier, data)
        np.savez(prefix, **data)
