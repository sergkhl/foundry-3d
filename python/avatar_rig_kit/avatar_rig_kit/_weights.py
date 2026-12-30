"""Shared glTF skeleton hierarchy, LBS skinning, and <= 4-influence weight helpers.

All arrays use glTF axes (+Y up, +Z forward), meters, and column transforms.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._gltf import hierarchy

MAX_JOINTS = 96
MAX_INFLUENCES = 4


@dataclass(frozen=True, eq=False)
class Skeleton:
    """Joint palette, parent indices (-1 for roots), and world bind transforms."""

    names: tuple[str, ...]
    parents: np.ndarray
    rest: np.ndarray

    def __post_init__(self):
        n = len(self.names)
        p, r = np.asarray(self.parents), np.asarray(self.rest, float)
        if not 1 <= n <= MAX_JOINTS or len(set(self.names)) != n:
            raise ValueError("Expected 1 to 96 unique joint names")
        if p.shape != (n,) or p.dtype.kind not in "iu" or p.min() < -1 or p.max() >= n:
            raise ValueError("Invalid parent indices")
        if r.shape != (n, 4, 4) or not np.isfinite(r).all() or not np.allclose(r[:, 3], [0, 0, 0, 1]):
            raise ValueError("Invalid rest transforms")
        if np.any(np.abs(np.linalg.det(r[:, :3, :3])) < 1e-10):
            raise ValueError("Singular rest transform")
        order = []
        for i in range(n):
            chain = []
            while i >= 0 and i not in order:
                if i in chain:
                    raise ValueError("Cyclic joint hierarchy")
                chain.append(i)
                i = int(p[i])
            order.extend(reversed(chain))
        object.__setattr__(self, "names", tuple(self.names))
        object.__setattr__(self, "parents", p.astype(np.intp))
        object.__setattr__(self, "rest", r.copy())
        object.__setattr__(self, "_order", order)

    def transforms(self, rotations):
        """Turn local joint rotations into world-space LBS matrices."""
        local = np.asarray(rotations, float)
        if local.shape != (len(self.names), 3, 3) or not np.isfinite(local).all():
            raise ValueError("Expected one finite 3x3 rotation per joint")
        inv = np.linalg.inv(self.rest)
        delta = np.broadcast_to(np.eye(4), self.rest.shape).copy()
        delta[:, :3, :3] = local
        m = self.rest @ delta @ inv
        for i in self._order:
            if self.parents[i] >= 0:
                m[i] = m[self.parents[i]] @ m[i]
        return m

    @classmethod
    def from_gltf(cls, document, skin=0):
        """Resolve through any unskinned ancestors of the palette nodes."""
        nodes = document.data["nodes"]
        ids = document.data["skins"][skin]["joints"]
        parent, world = hierarchy(nodes)
        indices = {node: i for i, node in enumerate(ids)}
        parents = []
        for node in ids:
            p = parent.get(node)
            while p is not None and p not in indices:
                p = parent.get(p)
            parents.append(indices.get(p, -1))
        return cls(tuple(nodes[i]["name"] for i in ids), np.array(parents), world[ids])


def _rotation(axis: str, degrees: float) -> np.ndarray:
    """Right-handed 3x3 rotation matrix around cardinal axis 'X', 'Y', or 'Z'."""
    a = np.eye(3)["XYZ".index(axis)]
    cross = np.cross(np.eye(3), a)
    t = np.deg2rad(degrees)
    return np.eye(3) + np.sin(t) * cross + (1.0 - np.cos(t)) * (cross @ cross)


def _check_weights(weights) -> np.ndarray:
    w = np.asarray(weights, float)
    if w.ndim != 2 or not len(w) or not 1 <= w.shape[1] <= MAX_JOINTS or not np.isfinite(w).all():
        raise ValueError("Invalid weight matrix")
    if w.min() < 0 or np.any(np.count_nonzero(w, axis=1) > MAX_INFLUENCES):
        raise ValueError("Expected at most four nonnegative influences")
    if not np.allclose(w.sum(axis=1), 1, rtol=0, atol=2e-6):
        raise ValueError("Weights must sum to one")
    return w


def unpack_weights(joints, weights, joint_count: int) -> np.ndarray:
    """Expand glTF VEC4 streams. Repeated indices, including padding, are additive."""
    ids, values = np.asarray(joints), np.asarray(weights, float)
    if not 1 <= joint_count <= MAX_JOINTS or ids.ndim != 2 or not len(ids) or ids.shape[1] != 4:
        raise ValueError("Invalid skin palette or joint stream")
    if ids.shape != values.shape or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= joint_count:
        raise ValueError("Invalid joint indices")
    _check_weights(values)
    result = np.zeros((len(ids), joint_count))
    np.add.at(result, (np.arange(len(ids))[:, None], ids), values)
    return result


def pack_weights(weights) -> tuple[np.ndarray, np.ndarray]:
    """Pack validated <= 4-influence dense weights into glTF VEC4 (uint8, float32) streams."""
    w = _check_weights(weights)
    ids = np.argsort(-w, axis=1, kind="stable")[:, :MAX_INFLUENCES]
    values = np.take_along_axis(w, ids, axis=1)
    pad = ((0, 0), (0, MAX_INFLUENCES - ids.shape[1]))
    return np.pad(np.where(values > 0, ids, 0), pad).astype(np.uint8), np.pad(values, pad).astype(np.float32)


def top_four(weights) -> tuple[np.ndarray, np.ndarray]:
    """Clamp dense weights to top-4 normalized glTF VEC4 (uint16, float32) attributes.

    Stable ties follow palette order. Zero-weight slots are zero-padded.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 2 or not len(w) or w.shape[1] < 1:
        raise ValueError("Expected a nonempty 2D weight matrix")
    if not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("Non-finite or negative bone weights")
    indices = np.argsort(-w, axis=1, kind="stable")[:, :MAX_INFLUENCES]
    values = np.take_along_axis(w, indices, axis=1)
    totals = values.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("Vertex without any skin influence")
    indices = np.where(values > 0, indices, 0)
    normed = values / totals
    if indices.shape[1] < MAX_INFLUENCES:
        pad = ((0, 0), (0, MAX_INFLUENCES - indices.shape[1]))
        indices = np.pad(indices, pad)
        normed = np.pad(normed, pad)
    return indices.astype(np.uint16), normed.astype(np.float32)


def skin_vertices(vertices, weights, transforms) -> np.ndarray:
    """Evaluate the same affine linear blend skinning used by glTF runtimes."""
    w = _check_weights(weights)
    m = np.asarray(transforms, float)
    v = np.asarray(vertices, float)
    if (
        m.shape != (w.shape[1], 4, 4)
        or v.shape != (len(w), 3)
        or not np.isfinite(m).all()
        or not np.isfinite(v).all()
    ):
        raise ValueError("Incompatible vertices, weights and transforms")
    blended = (w @ m[:, :3].reshape(len(m), 12)).reshape(-1, 3, 4)
    return np.einsum("nij,nj->ni", blended[:, :, :3], v) + blended[:, :, 3]
