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


def hairline_elevation(azimuth):
    """Frontal growth line in scalp angles, with a shallow asymmetric peak."""
    a = np.asarray(azimuth)
    recess = 6.4 * np.exp(-(((abs(a) - 30) / 14) ** 2))
    temple = 19.5 * smooth(35, 71, abs(a))
    return 16.7 + recess - temple - 1.35 * np.exp(-(((a - 3) / 8) ** 2)) + 0.6 * np.sin(0.17 * a)


@dataclass(frozen=True, slots=True, eq=False)
class HairMesh:
    """Indexed glTF-space mesh in meters. Tangent W is the bitangent sign."""

    positions: Floats
    normals: Floats
    tangents: Floats
    uv: Floats
    triangles: Indices
    proxy_normals: Floats | None = None
    colors: Floats | None = None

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
        if self.colors is not None:
            streams["COLOR_0"] = self.colors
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
    profile: str = "v"
    taper: ArrayLike | None = None
    chain: int = 0
    parent: int = 0
    frame_origin: ArrayLike | None = None
    protected: bool = False
    sides: int = 3

    @property
    def seated_rows(self):
        if self.region == "front_loc":
            return 3
        return 2 if self.region in ("inner", "hairline", "part", "frame", "seam", "fringe") else 1

    @property
    def columns(self):
        if self.profile == "tube":
            return self.sides + 1
        return {"flat": 2, "v": 3, "cross": 4}[self.profile]

    @property
    def triangles_per_span(self):
        return 4 if self.profile == "cross" else 2 * (self.columns - 1)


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
    profile: str = "v",
    taper: ArrayLike | None = None,
    frame_origin: ArrayLike | None = None,
    tube_sides: int = 3,
) -> HairMesh:
    """Sweep a cambered V, fine ribbon, seamed tube or crossed pair."""
    if profile not in ("v", "flat", "tube", "cross") or tube_sides < 3:
        raise ValueError(f"Unsupported strip profile {profile!r}")
    if not np.isfinite([width, camber]).all() or width <= 0 or camber < 0:
        raise ValueError("Expected a positive width and nonnegative camber")
    center = curve_points(points)
    count = len(center)
    uv = strip_uvs(count - 1, lane, columns)
    _, proxy = scalp.project(center)
    if frame_origin is not None:
        proxy = unit(center - frame_origin)
    tangent = unit(np.gradient(center, axis=0))
    sides, normals = bishop_frames(tangent, proxy)
    angle = np.broadcast_to(np.asarray(twist, dtype=np.float64), (count,))[:, None]
    if not np.isfinite(angle).all():
        raise ValueError("Twist angles must be finite")
    normals = normals * np.cos(angle) + sides * np.sin(angle)
    sides = unit(np.cross(tangent, normals))
    t = np.linspace(0, 1, count)
    if taper is not None:
        envelope = np.broadcast_to(np.asarray(taper, float), t.shape)
        if not np.isfinite(envelope).all() or np.min(envelope) <= 0:
            raise ValueError("Strip taper must be positive and finite")
    elif long_profile:
        envelope = (0.39 + 0.61 * smooth(0, 0.11, t)) * (1 - 0.88 * smooth(0.74, 1.03, t))
    else:
        envelope = (0.15 + 0.85 * smooth(0, 0.20, t)) * (1 - 0.84 * smooth(0.62, 1.04, t))
    bend = np.linalg.norm(np.diff(tangent, axis=0), axis=1)
    radius = np.linalg.norm(np.diff(center, axis=0), axis=1) / np.maximum(bend, 1e-8)
    radius = np.minimum(np.r_[radius[0], radius], np.r_[radius, radius[-1]])
    half_width = np.minimum(width * 0.5 * envelope, (0.72 if profile == "tube" else 0.54) * radius)
    if long_profile:
        for _ in range(7 if taper is None else 3):
            avg = (half_width[:-2] + 2 * half_width[1:-1] + half_width[2:]) * 0.25
            half_width[1:-1] = np.minimum(0.54 * radius[1:-1], avg)
    if profile != "v":
        if profile == "tube":
            # Duplicate the seam only. Wrap a single dense lane around
            # the whole tube without a transparent border at every edge.
            theta = np.arange(tube_sides + 1) % tube_sides * (2 * np.pi / tube_sides)
            normal = normals[:, None] * np.cos(theta)[:, None] + sides[:, None] * np.sin(theta)[:, None]
            vertices = center[:, None] + normal * half_width[:, None, None]
            tangent_u = np.cross(tangent[:, None], normal)
            section = np.linspace(0.12, 0.88, tube_sides + 1)
            faces = grid(count, len(section))
        elif profile == "flat":
            # A wisp has no useful transverse camber. Spend its triangles
            # following the curve instead of adding another column.
            vertices = center[:, None] + sides[:, None] * (half_width[:, None] * [-1, 1])[..., None]
            tangent_u = np.repeat(sides[:, None], 2, axis=1)
            normal = np.repeat(normals[:, None], 2, axis=1)
            section = np.array([0.024, 0.976])
            faces = grid(count, 2)
        else:
            # Two independent ribbons. Never connect their inner edges.
            spans = np.stack((sides, sides, -normals, -normals), axis=1)
            normal = np.cross(spans, tangent[:, None])
            vertices = center[:, None] + spans * (half_width[:, None] * [-1, 1, -1, 1])[..., None]
            tangent_u = spans
            section = np.array([0.024, 0.976] * 2)
            faces = grid(count, 4).reshape(-1, 3, 2, 3)[:, [0, 2]].reshape(-1, 3)
        uv = np.column_stack(
            (np.tile((lane + section) / columns, count), np.repeat(0.007 + 0.986 * t, len(section)))
        )
    else:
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
        faces = grid(count, 3)
    cranial = bake_proxy_normals(vertices, scalp, guide_normals=proxy[:, None])
    return HairMesh(
        vertices.reshape(-1, 3),
        normal.reshape(-1, 3),
        np.column_stack((tangent_u.reshape(-1, 3), np.ones(len(uv)))),
        uv,
        faces,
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
            profile=guide.profile,
            tube_sides=guide.sides,
            taper=guide.taper,
            frame_origin=guide.frame_origin,
            long_profile=guide.region in ("drape", "frame", "part", "feather")
            or (guide.region in ("base", "locks", "fly") and np.ptp(guide.points[:, 1]) > 0.18),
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


def tuck_slivers(rest, tucked, faces, *, minimum=0.011):
    """Certify areas over a full linear morph, including between sampled poses.

    The cross product of two moving edges is a quadratic Bezier curve.
    Project the three control points onto the mid-interval normal. Their
    minimum bounds twice the triangle area from below, and squared edge
    lengths are convex. Subdivide ambiguous intervals only. Return a
    witness fraction for every violation or unresolved interval.
    """

    def edges(p):
        a, b, c = p[faces].transpose(1, 0, 2)
        u, v = b - a, c - a
        length = np.maximum.reduce([(e * e).sum(1) for e in (u, v, c - b)])
        return u, v, np.maximum(3e-9, minimum * length)

    u, v, left = edges(rest)
    s, t, right = edges(tucked)
    a, b, c = np.cross(u, v), (np.cross(u, t) + np.cross(s, v)) * 0.5, np.cross(s, t)
    idx = np.arange(len(faces))
    center = np.full(len(idx), 0.5)
    witness = np.zeros_like(center)
    for depth in range(14):
        ab, bc = 0.5 * (a + b), 0.5 * (b + c)
        mid = (ab + bc) * 0.5
        half = (left + right) * 0.5
        area = np.linalg.norm(mid, axis=1)
        proven = ((a * mid).sum(1) > area * left) & ((b * mid).sum(1) > area * half)
        proven &= (c * mid).sum(1) > area * right
        if proven.all():
            break
        bad = (area <= half) | ((depth == 13) & ~proven)
        witness[idx[bad]] = center[bad]
        keep = ~proven & (witness[idx] == 0)
        if not keep.any():
            break

        def halves(lower, upper, keep=keep):
            return np.concatenate((lower[keep], upper[keep]))

        a, b, c = halves(a, mid), halves(ab, bc), halves(mid, c)
        left, right = halves(left, half), halves(half, right)
        shift = 0.25 / 2**depth
        center = halves(center - shift, center + shift)
        idx = halves(idx, idx)
    return witness


def _relax_frame(faces, normal, tangent, hand, surface, across, along, seams):
    """Keep interpolated frames in the UV hemisphere through sharp turns.

    At the inside of a coil the large face on the outside can dominate an
    area-weighted normal. Project just the violating corners back into the
    hemisphere of the face normal, dP/du and dP/dv, keeping the seam smooth.
    """

    def dot(a, b):
        return (a * b).sum(-1)

    n, t, w = normal.copy(), tangent.copy(), hand[:, None]
    for _ in range(64):
        cosine = np.stack(
            (
                dot(n[faces].mean(1), surface),
                dot(t[faces].mean(1), across),
                dot((np.cross(n, t) * w)[faces].mean(1), along),
            )
        )
        bad = cosine.min(0) < 0.015
        if not bad.any():
            return n, t
        sn, su, sv = np.maximum(0.035 - cosine[:, bad], 0)[:, :, None, None]
        ids = faces[bad]
        dv = along[bad, None] * w[ids]
        dn = surface[bad, None] * sn + np.cross(t[ids], dv) * sv * 0.65
        dt = across[bad, None] * su + np.cross(dv, n[ids]) * sv * 0.65
        np.add.at(n, ids, 1.15 * dn)
        np.add.at(t, ids, 1.15 * dt)
        if len(seams):
            n[seams] = n[seams].mean(1, keepdims=True)
        n = unit(n)
        t = unit(t - n * dot(t, n)[:, None])
    raise ValueError("Inconsistent card shading frame")


def shade_fitted_mesh(positions, faces, uv, center, tip, colors, *, tube_seams=()):
    """Bake the material frame on the final geometry in the cranial bind frame.

    The root normal is spherical, independent of which way the card rolls.
    The last section inherits the surface tangent plane. Rejoin only the
    normals of a tube's UV seam. All other locks remain independent.
    """
    from .._portrait import normals

    normal = normals(positions, faces)
    for seam in tube_seams:
        normal[seam] = unit(normal[seam].sum(axis=1))[:, None]
    u, v, w = uv[faces].transpose(1, 0, 2)
    a, b, c = positions[faces].transpose(1, 0, 2)
    du, dv = (v - u).T
    eu, ev = (w - u).T
    det = du * ev - dv * eu
    if np.min(abs(det)) < 1e-12:
        raise ValueError("Degenerate hair UV triangle")
    sign = np.sign(det)
    across = unit((b - a) * ev[:, None] - (c - a) * dv[:, None]) * sign[:, None]
    tangent = np.zeros_like(positions)
    hand = np.zeros(len(uv))
    for corner in faces.T:
        np.add.at(tangent, corner, across)
        hand[corner] = sign
    if not np.all(hand[faces] == sign[:, None]):
        raise ValueError("Mirrored UV frames need a split at the seam")
    tangent = unit(tangent - normal * (normal * tangent).sum(1, keepdims=True))
    along = unit((c - a) * du[:, None] - (b - a) * eu[:, None]) * sign[:, None]
    normal, tangent = _relax_frame(
        faces,
        normal,
        tangent,
        hand,
        unit(np.cross(b - a, c - a)),
        across,
        along,
        np.vstack(tube_seams) if tube_seams else (),
    )
    sphere = unit(positions - center)
    # Follow a great-circle arc to avoid a zero vector on an inward tube wall.
    fraction = smooth(0.06, 1.0, tip)[:, None]
    dot = (sphere * normal).sum(1, keepdims=True).clip(-1, 1)
    angle = np.arccos(dot) * fraction
    direction = normal - sphere * dot
    pole = np.linalg.norm(direction, axis=1) < 1e-8
    axis = np.eye(3)[abs(sphere[pole]).argmin(1)]
    direction[pole] = np.cross(sphere[pole], axis)
    proxy = unit(sphere * np.cos(angle) + unit(direction) * np.sin(angle))
    return HairMesh(positions, unit(normal), np.column_stack((tangent, hand)), uv, faces, proxy, colors)
