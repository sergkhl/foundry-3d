"""Quad solids and swept leatherwork for the editable field harness.

The cutting table uses millimetres, +X toward the wearer's left, +Y up,
+Z forward. Convert to Blender space only once when creating the objects.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from avatar_rig_kit._tooling import unit

X, Y, Z = np.eye(3)


def plane(x=X, y=Y, z=Z):
    return np.array([x, y, z])


def rotate(angle=0):
    ca, sa = np.cos(angle), np.sin(angle)
    return plane([ca, sa, 0], [-sa, ca, 0])


@dataclass
class Frame:
    at: np.ndarray
    axes: np.ndarray

    def __call__(self, xyz):
        return self.at + np.asarray(xyz) @ self.axes

    def shift(self, x=0, y=0, z=0, angle=0):
        return Frame(self([x, y, z]), rotate(angle) @ self.axes)

    def turn(self, axes):
        return Frame(self.at, axes @ self.axes)


def spline(points, steps=10, *, closed=False):
    """Cubic interpolation with the supplied end positions preserved."""
    p = np.asarray(points, dtype=float)
    if closed:
        slope = 0.5 * (np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0))
        p = np.vstack([p, p[0]])
        slope = np.vstack([slope, slope[0]])
    else:
        slope = np.gradient(p, axis=0)
    n = len(p) - 1
    t = np.arange(n * steps + int(not closed)) / steps
    i = np.minimum(t.astype(int), n - 1)
    h = (t - i)[:, None]
    return (
        (1 - 3 * h * h + 2 * h**3) * p[i]
        + h * (1 - h) ** 2 * slope[i]
        + (3 * h * h - 2 * h**3) * p[i + 1]
        - h * h * (1 - h) * slope[i + 1]
    )


class Rail:
    """Arc-length parameter and right-handed local frame along a curved path."""

    def __init__(self, points, front=Z, *, closed=False):
        self.closed = closed
        p = np.asarray(points, float)
        tangent = unit(np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0) if closed else np.gradient(p, axis=0))
        up = unit(np.cross(front, tangent))
        self.samples = np.stack((p, tangent, up, np.cross(tangent, up)), axis=1)
        if closed:
            self.samples = np.concatenate([self.samples, self.samples[:1]])
        self.s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.samples[:, 0], axis=0), axis=-1))]
        self.length = self.s[-1]

    def axes(self, s):
        t = np.asarray(s, float)
        if self.closed:
            t = t % self.length
        i = np.clip(np.searchsorted(self.s, t) - 1, 0, len(self.s) - 2)
        h = ((t - self.s[i]) / (self.s[i + 1] - self.s[i]))[..., None, None]
        p = self.samples[i] * (1 - h) + self.samples[i + 1] * h
        a = unit(p[..., 1, :])
        b = unit(np.cross(p[..., 3, :], a))
        return p[..., 0, :], np.stack([a, b, np.cross(a, b)], axis=-2)

    def __call__(self, s, y=0, z=0):
        origin, axes = self.axes(s)
        return (
            origin + np.asarray(y)[..., None] * axes[..., 1, :] + np.asarray(z)[..., None] * axes[..., 2, :]
        )

    def frame(self, s, y=0, z=0, angle=0):
        p, axes = self.axes(s)
        return Frame(p + y * axes[1] + z * axes[2], rotate(angle) @ axes)


def circle(n, phase=0.0):
    a = np.arange(n) * 2 * np.pi / n + phase
    return np.stack((np.cos(a), np.sin(a)), axis=1)


def rounded(width, height, radius, n=4):
    """Round rectangle, starting on a diagonal so the cap grid is regular."""
    half = np.asarray([width, height]) * 0.5
    radius = min(radius, *half)
    if n >= 8 and min(half) - radius > 0.07:
        # Keep stations along the straight sections for leather folds.
        end = 3
        mid = n - 2 * end
        start = np.linspace(-np.pi / 4, 0, end + 1)
        corner = half - radius
        pts = []
        for i in range(4):
            tangent = np.array([np.cos(i * np.pi / 2), np.sin(i * np.pi / 2)])
            across = tangent[::-1] * [-1, 1]
            center0 = corner * (tangent - across)
            center1 = corner * (tangent + across)
            for t in start[:-1]:
                pts.append(center0 + radius * (np.cos(t) * tangent + np.sin(t) * across))
            for z in np.arange(mid) / mid:
                pts.append(center0 * (1 - z) + center1 * z + radius * tangent)
            for t in -start[:0:-1]:
                pts.append(center1 + radius * (np.cos(t) * tangent + np.sin(t) * across))
        return np.array(pts)
    arc = circle(4 * n, -np.pi * 0.5 + np.pi / (4 * n))
    outline = arc * radius + np.sign(arc) * (half - radius)
    return np.roll(outline, -(n // 2), axis=0)


def distances(a, axis):
    steps = np.linalg.norm(np.diff(a, axis=axis), axis=-1).mean(1 - axis)
    return np.r_[0, np.cumsum(steps)]


def grid_faces(grid):
    return np.stack([grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]], axis=2)


@dataclass
class Island:
    faces: np.ndarray
    uv: np.ndarray
    finishes: np.ndarray
    packed: np.ndarray | None = None


class Solid:
    """One closed component. Every chart has a metric, non-folding UV grid."""

    def __init__(self):
        self.vertices = []
        self.islands = []

    def add(self, points):
        a = np.asarray(points)
        offset = len(self.vertices)
        self.vertices.extend(a.reshape(-1, 3))
        return np.arange(offset, len(self.vertices)).reshape(a.shape[:-1])

    def grid(self, ids, finish, *, flip=False, skip=None, project=False):
        points = np.asarray(self.vertices)[ids]
        if project:
            # A rigid end face can use its own plane directly.
            centered = points - points.mean((0, 1))
            span = centered.reshape(-1, 3)
            _, _, basis = np.linalg.svd(span, full_matrices=False)
            uv = centered @ basis[:2].T
        else:
            uv = np.stack(np.meshgrid(distances(points, 1), distances(points, 0)), axis=-1)
        f = grid_faces(ids)
        u = np.stack([uv[:-1, :-1], uv[:-1, 1:], uv[1:, 1:], uv[1:, :-1]], axis=2)
        mat = np.broadcast_to(finish, f.shape[:2])
        if skip is not None:
            f, u, mat = f[~skip], u[~skip], mat[~skip]
        f = f.reshape(-1, 4)
        u = u.reshape(-1, 4, 2)
        if flip:
            f, u = f[:, ::-1], u[:, ::-1]
        self.islands.append(Island(f, u, mat.ravel()))

    def cap(self, rim, finish, *, flip=False):
        """Fill a convex end with a transfinite quad grid, without a centre pole."""
        n = len(rim) // 4
        if n < 1 or n * 4 != len(rim):
            raise ValueError("Cap needs four equally sampled sides")
        grid = np.empty((n + 1, n + 1), dtype=int)
        grid[0, :-1], grid[:-1, -1], grid[-1, :0:-1], grid[:0:-1, 0] = rim.reshape(4, n)
        if n > 1:
            p = np.asarray(self.vertices)
            u = np.arange(1, n)[None, :, None] / n
            v = u.transpose(1, 0, 2)
            top, bottom = p[grid[0]], p[grid[-1]]
            left, right = p[grid[:, 0]], p[grid[:, -1]]
            along = (1 - v) * top[1:-1] + v * bottom[1:-1]
            across = (1 - u) * left[1:-1, None] + u * right[1:-1, None]
            corners = (1 - v) * ((1 - u) * top[0] + u * top[-1]) + v * ((1 - u) * bottom[0] + u * bottom[-1])
            grid[1:-1, 1:-1] = self.add(along + across - corners)
        self.grid(grid, finish, flip=flip, project=True)

    def wrap(self, rows, finish, *, closed=False, cap=None):
        grid = self.add(rows)
        ids = grid
        if closed:
            ids = np.vstack([grid, grid[0]])
        self.grid(np.c_[ids, ids[:, 0]], finish)
        if not closed:
            if cap is None and not isinstance(finish, str):
                raise ValueError("Specify a finish for the ends")
            self.cap(grid[0], cap or finish, flip=True)
            self.cap(grid[-1], cap or finish)
        return grid

    def freeze(self):
        f = np.concatenate([u.faces for u in self.islands])
        p = np.asarray(self.vertices)
        # Hole punches remove the interior of a regular patch.
        used = np.unique(f)
        if len(used) != len(p):
            p = p[used]
            for chart in self.islands:
                chart.faces = np.searchsorted(used, chart.faces)
        a, b, c, d = (np.asarray(self.vertices)[f[:, i]] - p.mean(0) for i in range(4))
        volume = ((np.cross(b, c) + np.cross(c, d)) * a).sum() / 6
        if not np.isfinite(volume) or abs(volume) < 1e-7:
            raise ValueError("Open or collapsed solid")
        for chart in self.islands:
            if volume < 0:
                chart.faces = chart.faces[:, ::-1]
                chart.uv = chart.uv[:, ::-1]
            uv = chart.uv.copy()
            area = (
                uv[:, :, 0] * np.roll(uv[:, :, 1], -1, axis=1)
                - uv[:, :, 1] * np.roll(uv[:, :, 0], -1, axis=1)
            ).sum(1)
            if area.sum() < 0:
                uv[:, :, 1] *= -1
                area *= -1
            if area.min() < 1.0e-10:
                raise ValueError(f"Folded UV on {chart.finishes[0]} ({area.min()})")
            chart.uv = uv - uv.min((0, 1))
        return p, self.islands


class Part:
    """A named, individually selectable part with one or more solids."""

    def __init__(self, group, name):
        self.group = group
        self.name = name
        self.solids = []

    def solid(self):
        obj = Solid()
        self.solids.append(obj)
        return obj

    def wrap(self, *args, **kw):
        return self.solid().wrap(*args, **kw)

    def box(self, frame, size, r, bevel, finish, *, n=4):
        w, h, d = size
        bevel = min(bevel, d * 0.48, r * 0.94)
        if bevel <= 0:
            raise ValueError("Rounded box needs positive edge radii")
        layers = [
            (-d / 2, bevel),
            (-d / 2 + 0.28 * bevel, 0.29 * bevel),
            (-d / 2 + bevel, 0),
            (d / 2 - bevel, 0),
            (d / 2 - 0.28 * bevel, 0.29 * bevel),
            (d / 2, bevel),
        ]
        rows = []
        for z, cut in layers:
            xy = rounded(w - 2 * cut, h - 2 * cut, r - cut, n)
            rows.append(frame(np.c_[xy, np.full(len(xy), z)]))
        self.wrap(rows, finish)

    def lathe(self, frame, section, finish, n=32, *, ring=False, cap=None):
        """Revolve a radius / depth section about the local positive Z axis."""
        xy = circle(n, np.pi / 4)
        rows = [frame(np.c_[xy * r, np.full(n, z)]) for r, z in section]
        self.wrap(rows, finish, closed=ring, cap=cap)

    def stud(self, frame, radius, depth, finish, n=12):
        r = radius
        self.lathe(
            frame,
            [
                (0.84 * r, -0.35),
                (0.99 * r, 0),
                (r, 0.49 * depth),
                (0.81 * r, 0.84 * depth),
                (0.52 * r, depth),
            ],
            finish,
            n,
        )

    def wire(self, path, r, finish, *, front=Z, closed=False, n=8):
        rail = Rail(path, front, closed=closed)
        self.pipe(rail, rail.s if not closed else rail.s[:-1], r, finish, closed=closed, n=n)

    def pipe(self, rail, s, r, finish, *, closed=False, n=8):
        yz = circle(n) * r
        self.wrap(rail(np.asarray(s)[:, None], yz[:, 0], yz[:, 1]), finish, closed=closed)

    def stitch(self, rail, start, stop, y, z, finish="Flax", *, pitch=5.65, r=0.42):
        """Individual tapered stitches slant into the recessed channel."""
        centers = np.linspace(start, stop, max(2, int((stop - start) / pitch) + 1))
        span = min(pitch * 0.375, (centers[1] - centers[0]) * 0.375)
        c = np.array([-1, -0.76, 0.76, 1])
        u = centers[:, None, None] + span * c[None, :, None]
        vec = circle(4, np.pi / 4) * r
        size = np.array([0.39, 1, 1, 0.39])[:, None]
        h = np.asarray(y) + 0.24 * c[:, None] + size * vec[:, 0]
        t = np.asarray(z) + np.array([-0.39, 0.02, 0.02, -0.39])[:, None] + size * vec[:, 1]
        for rows in rail(u, h, t):
            self.wrap(rows, finish)

    def freeze(self):
        verts = []
        charts = []
        offset = 0
        for solid in self.solids:
            v, islands = solid.freeze()
            for item in islands:
                item.faces += offset
            offset += len(v)
            charts.extend(islands)
            verts.append(v)
        self.vertices = np.vstack(verts)
        self.charts = charts


def strap(part, rail, s, width, depth, finish, *, holes=(), accent="Rim", edge="Burnish", thread=True):
    """A bevelled, stitched strap with real eyelets through both skins."""
    s = np.asarray(s)
    hole_half = 5.7
    if holes:
        spacing = hole_half * np.array([-1, 1 - np.sqrt(2), 0, np.sqrt(2) - 1, 1])
        for c in holes:
            s = s[np.abs(s - c) > hole_half + 2.25]
            s = np.sort(np.r_[s, c + spacing])
    half = width * 0.5
    if width < 23:
        base = np.array([0, 0.31, 0.47, 0.59, 0.692, 0.78, 0.85, 0.94, 1.0])
        base *= half
    else:
        base = np.r_[
            0,
            hole_half * (np.sqrt(2) - 1),
            hole_half,
            half * np.array([0.545, 0.648, 0.694, 0.747, 0.775, 0.87, 0.955, 1.0]),
        ]
    y = np.r_[-base[:0:-1], base]
    alpha = abs(y) / half
    outer = depth * (
        0.5
        - 0.043 * alpha * alpha
        - 0.094 * np.exp(-(((alpha - 0.716) / 0.038) ** 2))
        - 0.215 * np.clip((alpha - 0.86) / 0.14, 0, 1) ** 2
    )
    inner = depth * (-0.5 + 0.155 * np.clip((alpha - 0.86) / 0.14, 0, 1) ** 2)
    x = rail(s[:, None], y, outer)
    back = rail(s[:, None], y, inner)
    shell = part.solid()
    top, low = shell.add(x), shell.add(back)
    omit = np.zeros((len(s) - 1, len(y) - 1), bool)
    # Keep the edge stitching continuous outside the perforations.
    k = len(y) // 2
    for c in holes:
        j = np.argmin(abs(s - c))
        omit[j - 2 : j + 2, k - 2 : k + 2] = True

        def rim(grid, j=j, k=k):
            return np.r_[
                grid[j - 2, k - 2 : k + 2],
                grid[j - 2 : j + 2, k + 2],
                grid[j + 2, k + 2 : k - 2 : -1],
                grid[j + 2 : j - 2 : -1, k - 2],
            ]

        # Rings proceed from the skin down the rolled edge into the bore
        # and back out through a small chamfer on the reverse side.
        cs = circle(16, -3 * np.pi / 4)
        rows = [rim(top)]
        for rad, z in (
            (4.75, 0.495),
            (4.12, 0.52),
            (3.91, 0.626),
            (3.36, 0.652),
            (2.84, 0.59),
            (2.62, 0.467),
            (2.62, -0.44),
            (2.91, -0.539),
            (3.48, -0.572),
            (4.14, -0.49),
        ):
            rows.append(shell.add(rail(c + rad * cs[:, 1], rad * cs[:, 0], z * depth)))
        rows.append(rim(low))
        for a, b, mat in ((0, 2, finish), (2, 9, accent), (9, 11, edge)):
            strip = np.array(rows[a : b + 1])
            shell.grid(np.c_[strip, strip[:, 0]], mat)
    codes = np.where(alpha[1:] + alpha[:-1] > 1.74, edge, finish)
    shell.grid(top, codes, skip=omit)
    shell.grid(low, edge, skip=omit, flip=True)
    shell.grid(np.c_[low[:, 0], top[:, 0]], edge)
    shell.grid(np.c_[top[:, -1], low[:, -1]], edge)
    shell.grid(np.stack([low[0], top[0]]), edge)
    shell.grid(np.stack([top[-1], low[-1]]), edge)
    if thread:
        for sign in [-1, 1]:
            part.stitch(
                rail,
                s[0] + 2.6,
                s[-1] - 2.6,
                sign * half * 0.718,
                0.43 * depth,
                pitch=5.1 if width > 18 else 4.2,
                r=0.42 if width > 18 else 0.32,
            )


def rectangle_loop(part, frame, width, height, bend, band, depth, finish, *, bevel=0.68):
    """Rolled frame hardware, open in the middle with flat milled faces."""
    profile = rounded(band, depth, bevel, 4)
    outline = rounded(width, height, bend, 10)
    path = frame(np.c_[outline, np.zeros(len(outline))])
    rail = Rail(path, frame.axes[2], closed=True)
    part.wrap(rail(rail.s[:-1, None], profile[:, 0], profile[:, 1]), finish, closed=True)
