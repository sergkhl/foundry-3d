"""Reduce only the desktop ceramic draft after fitting the full sculpt.

The saved Blender object stays at authoring resolution. Every retained vertex
keeps its original position, polished normal and four-weight skin. Retopology
never moves a cuff, a seam, a mitre, a throat rib or the edge of the gold fork.
"""

from itertools import pairwise

import numpy as np
from armour import boundary
from patterns import Pattern, theta, uv_rect

# Preserve the complete outline of the largest shells. On the smaller
# plates keep the two corners and the crown, including on each vertebra.
COLUMNS = {
    "cuirass": tuple(range(8)),
    "clavicle": (0, 1, 2, 4, 5),
    "epaulette": (0, 1, 3, 5),
    "fauld": (0, 1, 3, 5),
    "scapula": (0, 2, 3, 5, 6),
    "lumbar": (0, 2, 4, 5),
    "vertebra": (0, 2, 4),
    "pauldron": tuple(range(13)),
    "bracer": (0, 1, 3, 5, 6, 7, 9, 11, 12),
    "coude": (0, 1, 3, 5, 7, 9, 11, 12),
    "cuisses": tuple(range(12)),
    "poleyn": tuple(range(10)),
    "hamstring": (0, 1, 3, 5, 7, 8),
    "greave": tuple(range(13)),
    "counter": (0, 2, 4, 6, 8),
    "toe": (0, 1, 3, 5, 6, 7, 9, 11, 12),
    "instep": (0, 1, 3, 5, 7, 8),
    "haunch": (0, 1, 3, 5, 6),
    "hip": (0, 1, 3, 5, 6),
    "sacrum": (0, 1, 3, 5, 6),
}


def plates(pattern, out, omit):
    for part, blank, lip, foot, face, edge, wall, flip in pattern.guides["shells"]:
        ny, nx = blank.shape
        cols = COLUMNS[part] if part != "calf" else (0, 1, 3, nx - 2, nx - 1)
        if cols[-1] != nx - 1:
            raise ValueError(f"Changed ceramic plate outline for {part}")
        if len(cols) == nx:
            continue
        rows = np.arange(ny) if part != "counter" else np.array([0, 1, 3, 5, 6])
        crown = blank[rows][:, cols]
        omit[blank] = True
        for a, b, low, high in zip(crown[:-1], crown[1:], rows[:-1], rows[1:], strict=True):
            out.join(
                a,
                b,
                face,
                low / (ny - 1),
                high / (ny - 1),
                flip=flip,
                wrap=False,
                us=np.array(cols) / (nx - 1),
            )
        rim = boundary(crown)
        stations = np.flatnonzero(np.isin(boundary(blank), rim))
        np.testing.assert_array_equal(boundary(blank)[stations], rim)
        u = np.r_[stations, len(lip)] / len(lip)
        out.join(rim, lip[stations], edge, 0, 1, us=u, flip=not flip)
        out.join(lip[stations], foot[stations], wall, 0, 1, us=u, flip=not flip)
        omit[lip] = omit[foot] = True


def fractions(mesh, chart, item):
    """Use the pattern fractions to preserve the hinge and armhole UVs."""
    use = mesh["tiles"] == chart
    v0 = uv_rect(chart, (0, 0), item)[1]
    v1 = uv_rect(chart, (1, 1), item)[1]
    values = np.zeros(len(mesh["v"]))
    # Undo the atlas transform in double precision. Rounding twice here
    # splits the shared UV edge at the base of the armhole by one ULP.
    values[mesh["f"][use]] = (mesh["uv"][use, :, 1].astype(float) - v0) / (v1 - v0)
    return values


def ribcage(mesh, out, omit):
    # Keep all 48 meridians where the waist locks to the seat and where
    # the upper panel becomes the armhole. Ease to 28 under the plates.
    n = 48
    grid = np.flatnonzero(mesh["parts"] == "trunk")[: 11 * n].reshape(-1, n)
    omit[grid[1:-1]] = True
    v = fractions(mesh, "body", out.item)
    grid = np.delete(grid, 8, axis=0)
    keep = np.flatnonzero(np.isin(np.arange(n) % 12, [0, 2, 4, 5, 7, 8, 10]))
    u = np.r_[keep, n] / n
    for i, (start, end) in enumerate(pairwise(grid)):
        a, b = v[start[0]], v[end[0]]
        if 0 < i < len(grid) - 2:
            out.join(start[keep], end[keep], "body", a, b, us=u)
        elif i == 0:
            taper(out, start, end, a, b, keep, "body", False)
        else:
            taper(out, end, start, b, a, keep, "body", True)


def taper(out, start, end, a, b, columns, chart, flip):
    """Connect adjacent courses with a one- or two-interval step."""
    n = len(start)
    if columns[0] or np.diff(np.r_[columns, n]).max() > 2:
        raise ValueError("Taper needs a continuous seam and at most one skipped column")
    for i, j in zip(columns, np.r_[columns[1:], n], strict=True):
        if j - i == 2:
            out.face(
                (start[i], start[i + 1], end[i]), [(i / n, a), ((i + 1) / n, a), (i / n, b)], chart, flip=flip
            )
            out.face(
                (start[i + 1], start[j % n], end[j % n], end[i]),
                [((i + 1) / n, a), (j / n, a), (j / n, b), (i / n, b)],
                chart,
                flip=flip,
            )
        else:
            out.face(
                (start[i], start[j % n], end[j % n], end[i]),
                [(i / n, a), (j / n, a), (j / n, b), (i / n, b)],
                chart,
                flip=flip,
            )


def liner(mesh, out, omit):
    """Dissolve intermediate courses. Keep the complete armhole and saddle."""
    parts = mesh["parts"]
    for name, n, chart in (("sleeve", 32, "sleeve"), ("trouser", 28, "leg"), ("shoe", 28, "boot")):
        values = fractions(mesh, chart, out.item)
        for sign, ids in zip((-1, 1), np.split(np.flatnonzero(parts == name), 2), strict=True):
            if name == "shoe":
                ids, centre = ids[:-1], ids[-1]
                omit[centre] = True
            grid = ids.reshape(-1, n)
            omit[grid[1:]] = True
            columns = np.arange(n)
            if name == "shoe":
                omit[grid] = True
                columns = np.flatnonzero(~np.isin(columns % 7, [2, 5]))
                arc = theta(n)[columns]
                uv = np.c_[0.5 + 0.495 * np.sin(arc), 0.5 - 0.495 * np.cos(arc)]
                ring = grid[0, columns]
                grid = np.delete(grid, [7], axis=0)
                for i, j in enumerate(np.roll(ring, -1)):
                    out.face(
                        (centre, ring[i], j),
                        ((0.5, 0.5), uv[i], uv[(i + 1) % len(ring)]),
                        "sole",
                        flip=sign > 0,
                    )
            elif name == "trouser":
                # Keep the pressure liner dense on both sides of the knee
                # hinge, under the leading edge of the moving kneecap.
                grid = grid[np.sort(np.r_[0 : len(grid) : 2, 13, 15])]
            else:
                # Preserve the elbow rolls at full longitudinal resolution.
                grid = grid[np.sort(np.r_[0 : len(grid) : 2, 15, 17])]
            for r, (start, end) in enumerate(pairwise(grid)):
                a, b = values[start[0]], values[end[0]]
                if name == "sleeve" and r == 5:
                    # Ease 32 shoulder meridians into 24 on the forearm.
                    columns = np.flatnonzero(columns % 4 != 2)
                    taper(out, start, end, a, b, columns, chart, sign < 0)
                    continue
                flip = sign < 0
                out.join(start[columns], end[columns], chart, a, b, us=np.r_[columns, n] / n, flip=flip)


def reduce_desktop(pattern, mesh):
    if pattern.item != "ceramic-suit":
        raise ValueError("Only the ceramic suit has these template courses")
    out = Pattern(pattern.item, pattern.name, points=pattern.points)
    omit = np.zeros(len(mesh["v"]), bool)
    plates(pattern, out, omit)
    ribcage(mesh, out, omit)
    liner(mesh, out, omit)
    keep = ~omit[mesh["f"]].any(axis=1)
    f, uv, tiles = out.triangles()
    triangles = np.vstack((mesh["f"][keep], f))
    if len(triangles) > 13500:
        raise ValueError(f"Ceramic desktop budget exceeded at {len(triangles)} triangles")
    ids, remap = np.unique(triangles, return_inverse=True)
    result = {k: mesh[k][ids] for k in ("v", "w", "n", "parts")}
    result.update(
        f=remap.reshape(-1, 3), uv=np.vstack((mesh["uv"][keep], uv)), tiles=np.r_[mesh["tiles"][keep], tiles]
    )
    return result
