"""Shared hair geometry, scalp projection, resampling, and card strip math. See NOTICE."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._tooling import smooth

Floats = NDArray[np.float64]
Indices = NDArray[np.uint32]
SurfaceSampler = Callable[[Floats], tuple[ArrayLike, ArrayLike]]


@dataclass(frozen=True, slots=True, eq=False)
class HairMesh:
    """Indexed glTF-space mesh in meters. Tangent W is the bitangent sign."""

    positions: Floats
    normals: Floats
    tangents: Floats
    uv: Floats
    triangles: Indices
    proxy_normals: Floats | None = None

    @property
    def attributes(self) -> dict[str, Floats]:
        streams = {
            "POSITION": self.positions,
            "NORMAL": self.normals,
            "TANGENT": self.tangents,
            "TEXCOORD_0": self.uv,
        }
        if self.proxy_normals is not None:
            streams["_PROXY_NORMAL"] = self.proxy_normals
        return streams


@dataclass(frozen=True, slots=True, eq=False)
class HairGuide:
    """One authored lock in meters with ordered XYZ anchors and full width."""

    anchors: ArrayLike
    width: float
    layers: int = 1
    region: str = "sweep"


@dataclass(frozen=True, slots=True, eq=False)
class CardGuide:
    """One sampled strip centerline with an atlas column and roll in radians."""

    points: Floats
    width: float
    lane: int
    twist: Floats
    region: str
    layer: int


def unit(vectors: ArrayLike) -> Floats:
    values = np.asarray(vectors, dtype=np.float64)
    lengths = np.linalg.norm(values, axis=-1, keepdims=True)
    if not np.isfinite(lengths).all() or np.any(lengths < 1e-12):
        raise ValueError("Expected finite, nonzero vectors")
    return values / lengths


def grid(rows: int, columns: int) -> Indices:
    """Two counterclockwise triangles per cell, advancing across then along."""
    cells = np.arange(rows * columns, dtype=np.uint32).reshape(rows, columns)[:-1, :-1]
    a = cells.ravel()
    faces = np.column_stack((a, a + 1, a + columns, a + 1, a + columns + 1, a + columns))
    return faces.reshape(-1, 3)


def curve_points(points: ArrayLike) -> Floats:
    """Coalesce coincident knots before computing tangents and arc length."""
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError("A guide needs at least two finite XYZ points")
    p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-10]]
    if len(p) < 2:
        raise ValueError("A guide needs at least two distinct points")
    return p


def resample_guide(anchors: ArrayLike, segments: int) -> Floats:
    """Fit a chord-length cubic Hermite curve and sample by traveled distance."""
    if segments < 1:
        raise ValueError("A guide must have at least one segment")
    p = curve_points(anchors)
    chords = np.linalg.norm(np.diff(p, axis=0), axis=1)
    derivative = np.gradient(p, np.r_[0, np.cumsum(chords)], axis=0)
    u = np.linspace(0, 1, max(12, 2 * segments // len(chords)), endpoint=False)[None, :, None]
    h = u * u * (3 - 2 * u)
    start = p[:-1, None] * (1 - h) + p[1:, None] * h
    slope = derivative[:-1, None] * (1 - u) - derivative[1:, None] * u
    samples = start + chords[:, None, None] * u * (1 - u) * slope
    dense = np.vstack((samples.reshape(-1, 3), p[-1]))
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
    steps = np.linspace(0, length[-1], segments + 1)
    return np.column_stack([np.interp(steps, length, column) for column in dense.T])


def bishop_frames(tangents: ArrayLike, proxy_normals: ArrayLike) -> tuple[Floats, Floats]:
    """Transport a normal along the strand, gently following the scalp.

    The strand points from root to tip. S = T x N and N = S x T. When a
    bristle grows along the scalp normal, use the least aligned cardinal axis.
    """
    tangent = np.asarray(tangents, dtype=np.float64)
    if tangent.ndim != 2 or tangent.shape[1] != 3 or len(tangent) == 0:
        raise ValueError("Expected an array of XYZ tangents")
    tangent = unit(tangent)
    proxy = unit(np.broadcast_to(proxy_normals, tangent.shape))
    normals = np.empty_like(tangent)
    previous = proxy[0]
    for i, (t, up) in enumerate(zip(tangent, proxy, strict=True)):
        projected = previous - t * (previous @ t)
        guide = up - t * (up @ t)
        if projected @ projected < 1e-10:
            projected = guide
        if projected @ projected < 1e-10:
            axis = np.eye(3)[np.abs(t).argmin()]
            projected = axis - t * (axis @ t)
        n = projected / np.linalg.norm(projected)
        if guide @ guide > 0.05**2:
            n = 0.65 * n + 0.35 * guide / np.linalg.norm(guide)
            n /= np.linalg.norm(n)
        normals[i] = previous = n
    side = unit(np.cross(tangent, normals))
    return side, unit(np.cross(side, tangent))


class Scalp:
    """Ellipsoidal scalp or a fitted surface supplied by a head baker.

    A custom sampler takes an (N, 3) array of unit directions from center
    and returns corresponding world positions and outward normals.
    """

    def __init__(
        self,
        center: ArrayLike = (0.0, 0.0, 0.0),
        radii: ArrayLike = (0.085, 0.105, 0.1),
        *,
        sampler: SurfaceSampler | None = None,
    ) -> None:
        self.center = np.array(center, dtype=np.float64)
        self.radii = np.array(radii, dtype=np.float64)
        if self.center.shape != (3,) or not np.isfinite(self.center).all():
            raise ValueError("Scalp center must be a finite XYZ point")
        if self.radii.shape != (3,) or not np.isfinite(self.radii).all() or np.any(self.radii <= 0):
            raise ValueError("Expected three positive, finite scalp radii")
        self.sampler = sampler

    def _sample(self, direction: Floats) -> tuple[Floats, Floats]:
        if self.sampler is None:
            local = direction / np.linalg.norm(direction / self.radii, axis=-1, keepdims=True)
            return self.center + local, unit(local / self.radii**2)
        rays = direction.reshape(-1, 3)
        positions, normals = self.sampler(rays)
        points = np.asarray(positions, dtype=np.float64)
        normals = np.asarray(normals, dtype=np.float64)
        if points.shape != rays.shape or normals.shape != rays.shape or not np.isfinite(points).all():
            raise ValueError("Scalp sampler must return one finite position and normal per ray")
        return points.reshape(direction.shape), unit(normals).reshape(direction.shape)

    def project(self, points: ArrayLike) -> tuple[Floats, Floats]:
        """Return surface points and unit normals on rays through the input."""
        p = np.asarray(points, dtype=np.float64)
        if p.shape[-1:] != (3,):
            raise ValueError("Expected XYZ coordinates")
        return self._sample(unit(p - self.center))

    def trace(self, azimuth: ArrayLike, elevation: ArrayLike) -> tuple[Floats, Floats]:
        """Sample angles in degrees. Zero faces +Z and the crown is +90 elevation."""
        a, e = np.deg2rad(np.broadcast_arrays(azimuth, elevation))
        direction = np.stack((np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)), axis=-1)
        return self._sample(direction)


def bake_proxy_normals(points: ArrayLike, scalp: Scalp, *, guide_normals: ArrayLike | None = None) -> Floats:
    """Transfer cranial shading independently of strip roll or card face normals."""
    _, cranial = scalp.project(points)
    if guide_normals is None:
        return cranial
    return unit(0.75 * unit(np.broadcast_to(guide_normals, cranial.shape)) + 0.25 * cranial)


def strip_uvs(segments: int, lane: int = 0, columns: int = 8) -> Floats:
    """Use a padded atlas lane with V increasing from the root to the tip."""
    if segments < 1 or not 0 <= lane < columns:
        raise ValueError("Expected at least one segment and a lane inside the atlas")
    u = (lane + np.array([0.024, 0.5, 0.976])) / columns
    v = np.linspace(0.007, 0.993, segments + 1)
    return np.column_stack((np.tile(u, segments + 1), np.repeat(v, 3)))


def build_card_strip(
    points: ArrayLike,
    scalp: Scalp,
    *,
    width: float,
    lane: int = 0,
    columns: int = 8,
    twist: ArrayLike = 0.0,
    camber: float = 0.31,
    long_profile: bool = False,
) -> HairMesh:
    """Bake one root-to-tip path into an indexed V with three vertices per row."""
    if not np.isfinite([width, camber]).all() or width <= 0 or camber < 0:
        raise ValueError("Expected a positive width and nonnegative camber")
    center = curve_points(points)
    count = len(center)
    uv = strip_uvs(count - 1, lane, columns)
    _, proxy = scalp.project(center)
    tangent = unit(np.gradient(center, axis=0))
    sides, normals = bishop_frames(tangent, proxy)
    angle = np.broadcast_to(np.asarray(twist, dtype=np.float64), (count,))[:, None]
    if not np.isfinite(angle).all():
        raise ValueError("Twist angles must be finite")
    normals = normals * np.cos(angle) + sides * np.sin(angle)
    sides = unit(np.cross(tangent, normals))
    t = np.linspace(0, 1, count)
    if long_profile:
        profile = (0.39 + 0.61 * smooth(0, 0.11, t)) * (1 - 0.88 * smooth(0.74, 1.03, t))
    else:
        profile = (0.15 + 0.85 * smooth(0, 0.20, t)) * (1 - 0.84 * smooth(0.62, 1.04, t))
    bend = np.linalg.norm(np.diff(tangent, axis=0), axis=1)
    radius = np.linalg.norm(np.diff(center, axis=0), axis=1) / np.maximum(bend, 1e-8)
    radius = np.minimum(np.r_[radius[0], radius], np.r_[radius, radius[-1]])
    half_width = np.minimum(width * 0.5 * profile, 0.54 * radius)
    if long_profile:
        for _ in range(7):
            avg = (half_width[:-2] + 2 * half_width[1:-1] + half_width[2:]) * 0.25
            half_width[1:-1] = np.minimum(0.54 * radius[1:-1], avg)
    ridge = np.minimum(half_width * camber, 0.00285)
    x = np.array([-1.0, 0.0, 1.0])
    offset = ridge[:, None] * (0.45 - 0.95 * x**2)
    vertices = (
        center[:, None]
        + sides[:, None] * (half_width[:, None] * x)[..., None]
        + normals[:, None] * offset[..., None]
    )
    tilt = (1.1 * ridge / half_width)[:, None] * x
    normal = unit(normals[:, None] + sides[:, None] * tilt[..., None])
    tangent_u = unit(sides[:, None] - normal * np.sum(sides[:, None] * normal, axis=-1, keepdims=True))
    cranial = bake_proxy_normals(vertices, scalp, guide_normals=proxy[:, None])
    return HairMesh(
        vertices.reshape(-1, 3),
        normal.reshape(-1, 3),
        np.column_stack((tangent_u.reshape(-1, 3), np.ones(count * 3))),
        uv,
        grid(count, 3),
        cranial.reshape(-1, 3),
    )


def build_hair_cards(
    guides: Iterable[CardGuide], scalp: Scalp, *, columns: int = 8, camber: float = 0.31
) -> HairMesh:
    """Join independent strips without welding atlas seams or connecting tips."""
    meshes = []
    triangles = []
    offset = 0
    for guide in guides:
        mesh = build_card_strip(
            guide.points,
            scalp,
            width=guide.width,
            lane=guide.lane,
            columns=columns,
            twist=guide.twist,
            camber=camber,
            long_profile=guide.region in ("base", "locks", "fly") and np.ptp(guide.points[:, 1]) > 0.18,
        )
        meshes.append(mesh)
        triangles.append(mesh.triangles + offset)
        offset += len(mesh.positions)
    if not meshes:
        raise ValueError("At least one card guide is required")
    return HairMesh(
        np.vstack([m.positions for m in meshes]),
        np.vstack([m.normals for m in meshes]),
        np.vstack([m.tangents for m in meshes]),
        np.vstack([m.uv for m in meshes]),
        np.vstack(triangles),
        np.vstack([m.proxy_normals for m in meshes]),
    )
