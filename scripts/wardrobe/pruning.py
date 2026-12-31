"""Delete groups address the decoded, unpruned Body element buffer."""

import numpy as np
from avatar_rig_kit.garment_fitter import build_delete_json, compute_delete_regions_from_coverage


def covered(b, item):
    """Keep a return of skin inside open cuffs, collar, waist and ankles.

    Use whole regions only where *every* triangle is hidden. Exact index
    lists handle the transition rings of each base and each decimation.
    """
    reg = b.reg
    arm = (reg >= 8) & (reg < 20)
    leg = reg >= 20
    wrist = np.isin(reg, [12, 13, 18, 19])
    tri = b.v[b.f] * 1000
    x, y, z = tri.mean(axis=1).T
    inside = np.zeros(len(reg), bool)
    if item in ("tshirt", "tech-jacket", "ceramic-suit"):
        tee = item == "tshirt"
        short = abs(x) < b.sh + 0.64 * (b.elbow - b.sh)
        neckline = b.pick(1450, 1380) - np.clip(z / 65, 0, 1) ** 2 * b.pick(56, 46)
        if not tee:
            neckline = np.full_like(y, b.pick(1470, 1401))
        if item == "tech-jacket":
            # Turn the skin under the stand collar. A cut at the collar lip
            # exposes the decimated body edge when the neck pivots forward.
            neckline -= 54 * np.clip((160 - abs(x)) / 48, 0, 1)
        lower = b.pick(1005, 963) if tee else b.pick(1012, 970)
        inside |= arm & (short if tee else ~wrist)
        inside |= (reg < 8) & (y < neckline) & (y > lower)
        if item == "ceramic-suit":
            inside |= (reg < 8) & (y <= lower)
    if item in ("field-pants", "ceramic-suit"):
        waist = b.pick(991, 950)
        inside |= (reg < 8) & ((y < waist) | (tri[:, :, 1].max(1) < b.pick(1010, 966)))
        inside |= leg & (y > b.pick(178, 174))
    if item == "boots":
        inside |= leg & (y < b.pick(425, 414))
    if item == "ceramic-suit":
        inside |= leg
    return inside


def deletion(b, item):
    mask = covered(b, item)
    vertices = np.ones(len(b.v), bool)
    vertices[b.f[~mask]] = False
    ids = np.flatnonzero(mask)
    region = compute_delete_regions_from_coverage(b.r, b.f, ids, min_region_coverage=1.0)
    return build_delete_json(
        {
            "source_triangles": len(b.f),
            "source_vertices": len(b.v),
            "triangle_indices": ids,
            "vertex_indices": np.flatnonzero(vertices),
        },
        asset=b.asset,
        tier=b.tier,
        coverage="tailored",
        hide_region_mask=region["hide_region_mask"],
        hidden_regions=region["hidden_regions"],
    )
