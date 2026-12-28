"""Garment/body poke-through checks on bind meshes, XYZ sculpts and animation.

Use Blender's BVHTree when available. The standalone NumPy backend uses AABBs
only for candidate selection and intersects the triangles in each candidate.
Both count pairs of faces, ignoring degenerate faces and coplanar overlays.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import product

import numpy as np

from ._tooling import require
from ._wearable_geometry import TriangleIndex, bvh_type, dot, face_normals, mesh_pair, vertices
from .cage_baker import CageData, CageProjector

SCULPT_CORNERS = tuple(product((0.90, 1.10), repeat=3))


def _interval(tris, distance, line):
    """Project each triangle's plane-cut segment onto the common line."""
    position = np.einsum("ijk,ik->ij", tris, line)
    other = np.roll(distance, -1, axis=1)
    crosses = (distance * other) <= 0
    denominator = distance - other
    t = np.divide(distance, denominator, out=np.zeros_like(distance), where=denominator != 0)
    points = position + t * (np.roll(position, -1, axis=1) - position)
    lo = np.where(crosses, points, np.inf).min(axis=1)
    hi = np.where(crosses, points, -np.inf).max(axis=1)
    return lo, hi


def _intersections(a, b, normal_a, normal_b):
    # First reject pairs strictly on one side of either plane. Parallel
    # planes (including coplanar overlays) cannot cut across each other.
    da = np.einsum("ijk,ik->ij", a - b[:, :1], normal_b)
    db = np.einsum("ijk,ik->ij", b - a[:, :1], normal_a)
    line = np.cross(normal_a, normal_b)
    cut = dot(line, line) > 1e-24
    for distance in (da, db):
        cut &= (distance.min(axis=1) <= 0) & (distance.max(axis=1) >= 0)
    if not cut.any():
        return 0
    # The intersections with the two infinite planes must overlap along
    # their common line. This rejects skew triangles with overlapping boxes.
    a_lo, a_hi = _interval(a[cut], da[cut], line[cut])
    b_lo, b_hi = _interval(b[cut], db[cut], line[cut])
    return int(np.count_nonzero((a_lo <= b_hi) & (b_lo <= a_hi)))


def _count(garment, garment_faces, body, body_faces, tree_class):
    g, b = garment[garment_faces], body[body_faces]
    gn, gv = face_normals(g)
    bn, bv = face_normals(b)
    require(gv.any() and bv.any(), "Cannot verify an entirely degenerate mesh")
    if tree_class is not None:
        gt = tree_class.FromPolygons(garment.tolist(), garment_faces[gv].tolist(), all_triangles=True)
        bt = tree_class.FromPolygons(body.tolist(), body_faces[bv].tolist(), all_triangles=True)
        return len(gt.overlap(bt))

    g, gn, b, bn = g[gv], gn[gv], b[bv], bn[bv]
    index = TriangleIndex(b)
    return sum(_intersections(g[i], b[j], gn[i], bn[j]) for i, j in index.pairs(g.min(axis=1), g.max(axis=1)))


def check_bvh_intersections(
    garment_verts,
    garment_tris,
    body_verts,
    body_tris,
    *,
    check_corners=False,
    cage: CageData | None = None,
    poses=None,
    backend="auto",
) -> int:
    """Return the largest number of intersecting face pairs in any sample.

    By default evaluate only the supplied meshes. Set check_corners=True to
    include all eight sculpt extremes. See check_wearable_fit for pose inputs
    and per-sample diagnostics. Use a common coordinate space. A garment
    entirely inside a closed body needs a separate containment check.
    """
    report = check_wearable_fit(
        garment_verts,
        garment_tris,
        body_verts,
        body_tris,
        check_corners=check_corners,
        cage=cage,
        poses=poses,
        backend=backend,
    )
    return report["max_intersections"]


def check_wearable_fit(
    garment_verts,
    garment_tris,
    body_verts,
    body_tris,
    *,
    check_corners=True,
    cage: CageData | None = None,
    poses=None,
    backend="auto",
) -> dict:
    """Check rest and every supplied pose at bind and all eight XYZ extremes.

    Without a cage the garment stays fixed as the body changes underneath.
    With a cage, scale the garment's bind displacement with the body as in
    P0-C. Pass the full, unpruned body in the original triangle order.

    Map pose names to functions (garment, body) -> (posed_garment, posed_body)
    to skin each sculpt independently. Already evaluated vertex pairs are
    also accepted and inherit the same owner-space scaling as the bind pair.
    Keep vertex order and counts fixed. The returned report is JSON-ready.
    """
    g, gf, b, bf = mesh_pair(garment_verts, garment_tris, body_verts, body_tris)
    tree_class = bvh_type(backend)
    projector = CageProjector(cage, b, bf, g) if cage is not None else None
    poses = {} if poses is None else poses
    if not isinstance(poses, Mapping):
        raise TypeError("poses must map names to vertex pairs or pose functions")
    require(
        not any(not isinstance(name, str) or not name or name == "rest" for name in poses),
        "Use nonempty pose names other than 'rest'",
    )
    results = {}
    corners = SCULPT_CORNERS if check_corners else ()
    for factors in ((1.0, 1.0, 1.0), *corners):
        scale = np.asarray(factors)
        name = "bind" if factors == (1.0, 1.0, 1.0) else "xyz_" + "_".join(str(round(x * 100)) for x in scale)
        body = b * scale
        garment = g if projector is None else projector.project(body, scale=scale)
        counts = {"rest": _count(garment, gf, body, bf, tree_class)}
        for pose_name, pose in poses.items():
            pg, pb = pose(garment.copy(), body.copy()) if callable(pose) else pose
            pg = vertices(pg, "posed_garment")
            pb = vertices(pb, "posed_body")
            if pg.shape != g.shape or pb.shape != b.shape:
                raise ValueError(f"Pose {pose_name!r} changed mesh topology")
            if not callable(pose):
                pg = pg * scale if projector is not None else pg
                pb = pb * scale
            counts[pose_name] = _count(pg, gf, pb, bf, tree_class)
        results[name] = counts
    samples = [n for counts in results.values() for n in counts.values()]
    return {
        "ok": not any(samples),
        "backend": "blender" if tree_class is not None else "numpy",
        "corners_tested": len(corners),
        "samples": len(samples),
        "max_intersections": max(samples),
        "intersections": results,
    }
