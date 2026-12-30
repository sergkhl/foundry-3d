"""Shared topology operations for the two skinned primitives."""

import numpy as np
from anatomy import axes
from avatar_rig_kit._tooling import unit

MIN_ALTITUDE_RATIO = 0.01


def face_domains(b):
    return np.repeat(np.arange(len(b["sizes"])), b["sizes"])


def polygons(mesh):
    return np.split(mesh["loops"], np.cumsum(mesh["sizes"])[:-1])


def normals(v, tris):
    """Corner-angle weighting keeps smooth curvature through UV and zone splits."""
    sums = np.zeros_like(v, dtype=float)
    for i in range(3):
        a, b, c = np.roll(tris, -i, axis=1).T
        e1, e2 = v[b] - v[a], v[c] - v[a]
        cp = np.cross(e1, e2)
        angle = np.arctan2(np.linalg.norm(cp, axis=1), (e1 * e2).sum(1))
        np.add.at(sums, a, unit(cp) * angle[:, None])
    return unit(sums)


def fair_neck(body, head):
    """Relax the trapezius and the nape as one continuous 64-sector surface."""
    from anatomy import trunk

    rows = np.stack([ids for row, ids, _ in trunk() if row >= 34])
    h = np.arange(6 * 64).reshape(-1, 64)
    np.testing.assert_array_equal(body["v"][:64], head["v"][h[0]])
    rings = np.concatenate((body["v"][rows], head["v"][h]))
    # The underlying UVs converge faster on the front. Fair along the
    # meridians, retaining the larynx, the jaw and both outer rings.
    span = np.linspace(0, 1, len(rings))
    side = np.sin(np.arange(64) * np.pi / 32) ** 2
    strength = (np.sin(np.pi * span) ** 2)[:, None] * (0.38 + 0.62 * side)
    for _ in range(12):
        curvature = (rings[:-2] + rings[2:]) * 0.5 - rings[1:-1]
        rings[1:-1] += 0.65 * strength[1:-1, :, None] * curvature
    body["v"][rows] = rings[: len(rows)]
    q = rings[len(rows) :]
    shift = q - head["v"][h]
    for key in head:
        if key.startswith("k_"):
            head[key][h] += shift
            head[key][:64] = q[0]
    head["v"][h] = q
    body["v"][:64] = q[0]


def smooth_join(body, head):
    """A shared, exactly matched normal at every cervical seam vertex."""
    for m in (head, body):
        m["n"] = normals(m["v"], axes(m))
    ib = np.flatnonzero(body["g_NeckSeam"])
    ih = np.flatnonzero(head["g_NeckSeam"])
    np.testing.assert_array_equal(body["v"][ib], head["v"][ih])
    np.testing.assert_array_equal(body["w"][ib], head["w"][ih])
    common = unit(body["n"][ib] + head["n"][ih])
    body["n"][ib] = head["n"][ih] = common


def triangle_quality(v, tris):
    a, b, c = v[tris].transpose(1, 0, 2)
    return edge_quality(b - a, c - a)


def edge_quality(ab, ac):
    """Shortest altitude divided by longest side, independent of position."""
    area2 = np.linalg.norm(np.cross(ab, ac), axis=-1)
    longest2 = np.maximum.reduce([(e * e).sum(-1) for e in (ab, ac, ac - ab)])
    return area2 / np.maximum(longest2, 1e-20)


def check_surface(vertices, tris):
    v, weld = np.unique(vertices, axis=0, return_inverse=True)
    f = weld.reshape(-1)[tris]
    edges = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    _, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    bad_edges = int((count != 2).sum())
    double = len(edges) - len(np.unique(edges, axis=0))
    q = triangle_quality(v, f)
    return {
        "nonManifoldEdges": bad_edges,
        "duplicateDirectedEdges": double,
        "slivers": int((q < MIN_ALTITUDE_RATIO).sum()),
        "minAltitudeRatio": float(q.min()),
    }


def new_faces(mesh, keep, polys, uv):
    """Preserve the source's authored quad diagonals wherever untouched."""
    i = np.flatnonzero(keep[face_domains(mesh)])
    src = mesh["triangles"]
    used = keep[face_domains(mesh)[src[:, 0]]]
    remap = np.full(len(mesh["loops"]), -1, int)
    remap[i] = np.arange(len(i))
    sizes = np.array([len(p) for p in polys])
    starts = len(i) + np.cumsum(sizes) - sizes
    additional = []
    for start, p in zip(starts, polys, strict=True):
        additional.append([start, start + 1, start + 2])
        if len(p) == 4:
            additional.append([start, start + 2, start + 3])
    mesh["sizes"] = np.r_[mesh["sizes"][keep], sizes]
    mesh["loops"] = np.r_[mesh["loops"][i], np.concatenate(polys)]
    mesh["triangles"] = np.vstack((remap[src[used]], additional))
    mesh["uv"] = np.vstack((mesh["uv"][i], np.concatenate(uv)))
    mesh.pop("normals", None)


def prune(mesh, used):
    mapping = np.full(len(mesh["v"]), -1, int)
    mapping[used] = np.arange(len(used))
    mesh["loops"] = mapping[mesh["loops"]]
    if mesh["loops"].min() < 0:
        raise ValueError("Removed a referenced vertex")
    for name, value in mesh.items():
        if name.startswith(("k_", "g_")) or name in ("v", "w", "n", "_INK", "source"):
            mesh[name] = value[used]


# Each sector is a whole fan of polygons. Splitting on the final per-corner
# attribute (including UV seams) makes both GPU discard and deletion exact.
REGIONS = [
    "Head",
    "Torso.Neck",
    "Torso.Clavicle",
    "Torso.Chest",
    "Torso.Ribs",
    "Torso.Waist",
    "Torso.Hem",
    "Torso.Pelvis",
    *(
        f"{region}.{side}.{part}"
        for side in ("Left", "Right")
        for region, part in (
            ("UpperArms", "Deltoid"),
            ("UpperArms", "Biceps"),
            ("Forearms", "Elbow"),
            ("Forearms", "Radius"),
            ("Forearms", "Cuff"),
            ("Hands", "PalmAndFingers"),
        )
    ),
    *(
        f"{region}.{side}.{part}"
        for side in ("Left", "Right")
        for region, part in (
            ("UpperLegs", "Shorts"),
            ("UpperLegs", "Thigh"),
            ("LowerLegs", "Knee"),
            ("LowerLegs", "Calf"),
            ("LowerLegs", "Ankle"),
            ("Feet", "Sock"),
        )
    ),
]


def zones(body, head, *, shorts_ring=10):
    from anatomy import SIDES, trunk

    # Measure along original edge loops so a bent arm cannot switch sectors.
    head["_REGION_ID"] = np.zeros(len(head["sizes"]), np.uint8)
    corners = body["loops"]
    starts = np.cumsum(body["sizes"]) - body["sizes"]
    first = np.minimum.reduceat(corners, starts)
    last = np.maximum.reduceat(corners, starts)
    row = np.zeros(len(body["v"]))
    row[:64] = 41
    for i, ids, _ in trunk():
        row[ids] = i
    center = np.add.reduceat(row[corners], starts) / body["sizes"]
    region = np.searchsorted([5, 8, 14, 21, 30, 37], center)  # pelvis to neck
    region = 7 - region
    for j, (_, _, arm, leg) in enumerate(SIDES):
        # A corner on a cut lies in the next patch only if that polygon
        # extends beyond the ring. The saddle and gusset belong to pelvis.
        is_arm = (last >= arm) & (last < arm + 1676)
        station = (last[is_arm] - arm) // 32
        region[is_arm] = 8 + 6 * j + np.searchsorted([11, 20, 24, 34, 38], station)
        is_leg = (first >= leg) & (last < leg + 2601)
        station = (last[is_leg] - leg) // 40
        region[is_leg] = 20 + 6 * j + np.searchsorted([shorts_ring, 18, 24, 35, 44], station)
    if set(region) != set(range(1, len(REGIONS))):
        raise ValueError("Incomplete region map")
    body["_REGION_ID"] = region.astype(np.uint8)
    for m in (body, head):
        m["source"] = np.arange(len(m["v"]))


def split_corners(mesh):
    """Return a unique position/UV/zone stream and its triangle indices."""
    region = np.repeat(mesh["_REGION_ID"], mesh["sizes"])
    data = np.c_[mesh["loops"], mesh["uv"].astype(np.float32), region]
    _, idx, inv = np.unique(data, axis=0, return_index=True, return_inverse=True)
    return (mesh["loops"][idx], mesh["uv"][idx], region[idx], inv.ravel()[mesh["triangles"]])
