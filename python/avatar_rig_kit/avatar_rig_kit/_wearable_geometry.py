"""Shared mesh checks and a bounded-memory NumPy triangle broad phase."""

from __future__ import annotations

import numpy as np

from ._tooling import require


def bvh_type(backend):
    """Select one backend for both nearest-face binding and intersection QA."""
    if backend == "numpy":
        return None
    if backend not in ("blender", "auto"):
        raise ValueError("backend must be 'auto', 'blender' or 'numpy'")
    try:
        from mathutils.bvhtree import BVHTree
    except ImportError as exc:
        if backend == "blender":
            raise RuntimeError("Run the Blender backend inside Blender with mathutils.bvhtree") from exc
        return None
    return BVHTree


def vertices(values, name, dtype=np.float64):
    a = np.asarray(values)
    require(
        a.dtype.kind in "iuf" and a.ndim == 2 and a.shape[1] == 3 and len(a),
        f"{name} must be a nonempty (N, 3) array of XYZ positions",
    )
    a = np.ascontiguousarray(a, dtype=dtype)
    require(np.isfinite(a).all(), f"{name} contains nonfinite positions")
    return a


def triangles(values, name, vertex_count):
    a = np.asarray(values)
    require(
        a.dtype.kind in "iu" and a.ndim == 2 and a.shape[1] == 3 and len(a),
        f"{name} must be a nonempty (M, 3) array of integer indices",
    )
    require(a.min() >= 0 and a.max() < vertex_count, f"{name} contains out-of-range vertex indices")
    return a


def mesh_pair(garment_verts, garment_tris, body_verts, body_tris):
    """Validate and coerce a paired garment/body mesh in a shared coordinate space."""
    g = vertices(garment_verts, "garment_verts")
    b = vertices(body_verts, "body_verts")
    return g, triangles(garment_tris, "garment_tris", len(g)), b, triangles(body_tris, "body_tris", len(b))


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def face_normals(tris):
    """Return unit normals and a mask of usable faces in original index order."""
    a, b, c = tris.transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    length = np.sqrt(dot(n, n))
    valid = length > 1e-12
    n[valid] /= length[valid, None]
    return n, valid


class TriangleIndex:
    """Group nearby face boxes into leaves for point, ray and triangle queries.

    Test boxes against leaves first, then against individual faces. Bound both
    temporary arrays, even on meshes with large overlapping triangles.
    """

    _WIDTH = 32

    def __init__(self, tris):
        self.lo = tris.min(axis=1)
        self.hi = tris.max(axis=1)
        centers = (self.lo + self.hi) * 0.5
        width = self._WIDTH

        def partition(ids):
            if len(ids) <= width:
                return ids
            xyz = centers[ids]
            axis = np.ptp(xyz, axis=0).argmax()
            middle = ((len(ids) + width - 1) // width // 2) * width
            ids = ids[np.argpartition(xyz[:, axis], middle)]
            return np.concatenate((partition(ids[:middle]), partition(ids[middle:])))

        self.order = partition(np.arange(len(tris)))
        starts = np.arange(0, len(tris), width)
        self.representatives = self.order[starts]
        self.leaf_lo = np.minimum.reduceat(self.lo[self.order], starts, axis=0)
        self.leaf_hi = np.maximum.reduceat(self.hi[self.order], starts, axis=0)

    def pairs(self, lo, hi):
        """Yield query and original face indices whose closed AABBs overlap."""
        width = self._WIDTH
        batch = max(1, 512_000 // len(self.leaf_lo))
        for start in range(0, len(lo), batch):
            a, b = lo[start : start + batch], hi[start : start + batch]
            overlap = a[:, 0, None] <= self.leaf_hi[:, 0]
            for axis in range(3):
                if axis:
                    overlap &= a[:, axis, None] <= self.leaf_hi[:, axis]
                overlap &= b[:, axis, None] >= self.leaf_lo[:, axis]
            query, leaf = np.nonzero(overlap)
            for pos in range(0, len(query), 2048):
                section = slice(pos, pos + 2048)
                slots = leaf[section, None] * width + np.arange(width)
                row, col = np.nonzero(slots < len(self.order))
                face = self.order[slots[row, col]]
                q = query[section][row] + start
                keep = (lo[q] <= self.hi[face]).all(axis=1) & (hi[q] >= self.lo[face]).all(axis=1)
                if keep.any():
                    yield q[keep], face[keep]
