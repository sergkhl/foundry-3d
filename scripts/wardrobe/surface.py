"""Parametric attachment to the actual panel triangles, before UV splitting."""

from dataclasses import dataclass

import numpy as np
from avatar_rig_kit._tooling import unit
from patterns import uv_rect


@dataclass
class Sample:
    face: np.ndarray
    weights: np.ndarray
    position: np.ndarray
    normal: np.ndarray

    def bind(self, p, ids):
        table = p.guides.setdefault("stays", [])
        for ring, f, w in zip(ids, self.face, self.weights, strict=True):
            table.append((ring, f, w))


class Surface:
    """Query XYZ and skin support in the original two-dimensional cutting pattern."""

    def __init__(self, p):
        self.p = p
        self.v = np.asarray(p.points)
        self.f, self.uv, self.tiles = p.triangles()
        a, b, c = self.v[self.f].transpose(1, 0, 2)
        face_normal = unit(np.cross(b - a, c - a))
        n = np.zeros_like(self.v)
        for col in self.f.T:
            np.add.at(n, col, face_normal)
        self.n = unit(n)
        self.index = {}

    def chart(self, tile, sign=0):
        if (tile, sign) not in self.index:
            mask = self.tiles == tile
            if sign:
                mask &= self.v[self.f, 0].mean(1) * sign > 0
            f = self.f[mask]
            uv = self.uv[mask].astype(float)
            lo, hi = np.array([uv_rect(tile, (k, k), self.p.item) for k in [0, 1]])
            uv = (uv - lo) / (hi - lo)
            uv = np.concatenate([uv, np.ones((*uv.shape[:2], 1))], 2)
            self.index[tile, sign] = f, np.linalg.inv(uv)
        return self.index[tile, sign]

    def sample(self, path, tile="body", sign=0):
        f, inv = self.chart(tile, sign)
        uv = np.asarray(path)
        loc = np.c_[uv, np.ones(len(uv))]
        bary = np.einsum("ij,ajk->iak", loc, inv)
        pick = np.argmax(bary.min(2), axis=1)
        w = bary[np.arange(len(pick)), pick]
        if w.min() < -0.002:
            raise ValueError(f"Outside {tile} chart at {uv[w.min(1).argmin()]} ({w.min():.4f})")
        w = np.maximum(0, w)
        w /= w.sum(1, keepdims=True)
        pos = np.einsum("ij,ijk->ik", w, self.v[f[pick]])
        n = unit(np.einsum("ij,ijk->ik", w, self.n[f[pick]]))
        return Sample(f[pick], w, pos, n)

    def welt(self, path, part, finish, *, tile="body", sign=0, pitch=11, width=4.8, base=1.4, crown=3.8):
        knots = self.sample(path, tile, sign)
        dist = np.linalg.norm(np.diff(knots.position, axis=0), axis=1)
        steps = np.maximum(1, np.ceil(dist / pitch)).astype(int)
        subdivided = np.vstack(
            [np.linspace(path[i], path[i + 1], k, endpoint=False) for i, k in enumerate(steps)] + [path[-1]]
        )
        surface = self.sample(subdivided, tile, sign)
        tangent = unit(np.gradient(surface.position, axis=0))
        across = unit(np.cross(tangent, surface.normal))
        edge = surface.position + surface.normal * base
        ridge = surface.position + surface.normal * crown
        rows = np.stack([edge - width * 0.5 * across, ridge, edge + width * 0.5 * across], 1)
        ids = self.p.loft(rows, part, finish, wrap=False)
        surface.bind(self.p, ids)
        return ids
