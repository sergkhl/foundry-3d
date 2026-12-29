"""Shared portrait mesh, projection and linear image math.

Coordinates are in meters, Y up, +Z forward. Image and UV origins are at
the top left. Only the offline projection steps require OpenCV.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from avatar_rig_kit import _tooling

# Keep the portrait builders' shared math imports stable.
require, smooth, unit = _tooling.require, _tooling.smooth, _tooling.unit


def mix(a, b, t):
    return a + (b - a) * t


def rgb8(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def normals(points, faces):
    a, b, c = points[faces].transpose(1, 0, 2)
    # Angle weights avoid the irregular-valence bias of area averaging near
    # nostrils, on the boundary of a reduced patch and at the skull seams.
    face_norm = unit(np.cross(b - a, c - a))
    result = np.zeros_like(points, dtype=np.float64)
    for i, (p, q, r) in enumerate(((a, b, c), (b, c, a), (c, a, b))):
        cos = np.sum(unit(q - p) * unit(r - p), axis=-1)
        np.add.at(result, faces[:, i], face_norm * np.arccos(cos.clip(-1, 1))[:, None])
    return unit(result)


def transported_normals(bind, current, authored):
    """Rotate artist normals by the shortest rotation of the geometric normal."""
    axis = np.cross(bind, current)
    cross = np.cross(axis, authored)
    factor = 1 / np.maximum(1 + (bind * current).sum(-1), 1e-6)
    return unit(authored + cross + np.cross(axis, cross) * factor[..., None])


@dataclass
class Part:
    name: str
    material: str
    xyz: np.ndarray
    faces: np.ndarray
    uv: np.ndarray
    normal: np.ndarray
    weights: dict
    morph: np.ndarray | None = None
    proxy: np.ndarray | None = None
    tangent: np.ndarray | None = None
    source: np.ndarray | None = None
    color: np.ndarray | None = None


def boundaries(faces):
    """Ordered, oriented boundary loops of a triangle manifold."""
    edges = np.concatenate((faces[:, :2], faces[:, 1:], faces[:, [2, 0]]))
    _, idx, count = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    external = edges[idx[count == 1]]
    next_id = {int(a): int(b) for a, b in external}
    if len(next_id) != len(external):
        raise ValueError("Pinched boundary")
    loops = []
    while next_id:
        origin = min(next_id)
        ring = [origin]
        while (other := next_id.pop(ring[-1])) != origin:
            ring.append(other)
        loops.append(np.array(ring))
    return sorted(loops, key=len, reverse=True)


def split_uv(h, mask):
    """Retain source vertex correspondence through all UV splits."""
    src = h.faces[mask].reshape(-1)
    uv = h.uv[mask].reshape(-1, 2)
    corners, inv = np.unique(np.column_stack((src, uv)), axis=0, return_inverse=True)
    return corners[:, 0].astype(int), corners[:, 1:], inv.reshape(-1, 3)


@dataclass
class Camera:
    R: np.ndarray
    t: np.ndarray
    K: np.ndarray

    def camera(self, p):
        return p @ self.R.T + self.t

    def project(self, p):
        v = self.camera(p) @ self.K.T
        return v[..., :2] / v[..., 2:]

    @property
    def origin(self):
        return -self.t @ self.R

    def ppm(self, p):
        """Local pixels per mm at the point's depth, using fitted GNM scale."""
        return self.K[0, 0] * 0.001 / self.camera(p)[..., 2]

    def rays(self, p):
        cp = self.camera(p)
        return self.R[None, :2] - cp[:, :2, None] / cp[:, 2:, None] * self.R[2]

    def depths(self, z, weights):
        return 1 / (weights / z).sum(1)


@dataclass
class OrthographicCamera(Camera):
    """Metric parallel projection, with K in pixels per meter."""

    yaw: float

    def project(self, p):
        return self.camera(p)[..., :2] * self.K[0, 0] + self.K[:2, 2]

    def ppm(self, p):
        return np.full(p.shape[:-1], self.K[0, 0] * 0.001)

    def rays(self, p):
        return np.broadcast_to(self.R[:2], (*p.shape[:-1], 2, 3))

    def depths(self, z, weights):
        return (weights * z).sum(1)


def pixels(triangles, width, height):
    """Chunked CPU barycentric rasterizer. Integer coordinates are pixel centers."""
    lo = np.ceil(triangles.min(1)).astype(int).clip(0, [width, height])
    hi = np.floor(triangles.max(1)).astype(int).clip(-1, [width - 1, height - 1])
    wh = np.maximum(hi + 1 - lo, 0)
    sizes = np.prod(wh, axis=1)
    ends = np.cumsum(sizes)
    i = 0
    while i < len(triangles):
        start = 0 if i == 0 else ends[i - 1]
        j = max(i + 1, np.searchsorted(ends, start + 260000, side="right"))
        f = np.repeat(np.arange(i, j), sizes[i:j])
        i = j
        if not len(f):
            continue
        off = np.arange(start, ends[j - 1]) - (ends[f] - sizes[f])
        y = lo[f, 1] + off // wh[f, 0]
        x = lo[f, 0] + off % wh[f, 0]
        a, b, c = triangles[f].transpose(1, 0, 2)
        u, v = (b - a).T
        s, t = (c - a).T
        det = u * t - s * v
        dx, dy = x - a[:, 0], y - a[:, 1]
        inv = np.divide(1.0, det, where=abs(det) > 1e-10, out=np.zeros_like(det))
        w1, w2 = (dx * t - dy * s) * inv, (dy * u - dx * v) * inv
        weights = np.column_stack((1 - w1 - w2, w1, w2))
        inside = (weights >= -1e-6).all(1) & (inv != 0)
        yield y[inside], x[inside], f[inside], weights[inside]


def depth_buffer(cam, points, tri, scale=1):
    z = cam.camera(points)[:, 2]
    image = np.full((1024 * scale, 768 * scale), np.inf, np.float32)
    xy = cam.project(points) * scale
    for y, x, i, w in pixels(xy[tri], image.shape[1], image.shape[0]):
        np.minimum.at(image, (y, x), cam.depths(z[tri[i]], w))
    return image


def sample(array, xy):
    """Bilinear lookup without OpenCV's signed-short destination size limit."""
    x, y = xy.T
    x = x.clip(0, array.shape[1] - 1.00001)
    y = y.clip(0, array.shape[0] - 1.00001)
    i, j = x.astype(int), y.astype(int)
    a, b = (x - i).astype(np.float32), (y - j).astype(np.float32)
    if array.ndim == 3:
        a, b = a[:, None], b[:, None]
    top = mix(array[j, i].astype(np.float32), array[j, i + 1], a)
    bottom = mix(array[j + 1, i].astype(np.float32), array[j + 1, i + 1], a)
    return mix(top, bottom, b)


def grid_faces(n, m):
    from avatar_rig_kit.hair_card_gen._geometry import grid

    return grid(n, m).astype(int)


def use_winding(p, tri, n):
    a, b, c = p[tri].transpose(1, 0, 2)
    if np.sum(np.cross(b - a, c - a) * n[tri[:, 0]]) < 0:
        return tri[:, ::-1]
    return tri


def anchors(skin, ids):
    # The first occurrence belongs to the original surface. Interior UV
    # copies on the rolled lip edge must never steal the exterior binding.
    remap = {}
    for i, v in enumerate(skin.source):
        remap.setdefault(v, i)
    return np.vectorize(remap.__getitem__)(ids)


def bary(data, weights):
    return np.sum(data * weights[..., None], axis=-2)


def tangents(part):
    a, b, c = part.xyz[part.faces].transpose(1, 0, 2)
    uv, qr, st = part.uv[part.faces].transpose(1, 0, 2)
    u, v = (qr - uv).T
    s, t = (st - uv).T
    sign = np.sign(u * t - s * v)[:, None]
    dp = unit((b - a) * t[:, None] - (c - a) * v[:, None]) * sign
    dq = unit((c - a) * u[:, None] - (b - a) * s[:, None]) * sign
    U, V = np.zeros_like(part.xyz), np.zeros_like(part.xyz)
    for ids in part.faces.T:
        np.add.at(U, ids, dp)
        np.add.at(V, ids, dq)
    n = part.normal
    U = unit(U - n * np.sum(U * n, axis=1, keepdims=True))
    bad = np.linalg.norm(U, axis=1) < 0.9
    U[bad] = unit(np.cross(n[bad], np.eye(3)[np.argmin(abs(n[bad]), axis=1)]))
    hand = np.where(np.sum(np.cross(n, U) * V, axis=1) >= 0, 1, -1)
    return np.column_stack((U, hand))


def blender_coords(xyz):
    return np.asarray(xyz)[..., [0, 2, 1]] * [1.0, -1.0, 1.0]


def polar(azimuth, elevation):
    a, e = np.deg2rad(np.broadcast_arrays(azimuth, elevation))
    return np.stack((np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)), axis=-1)


def angles(rays):
    x, y, z = np.moveaxis(rays, -1, 0)
    return np.rad2deg(np.arctan2(x, z)), np.rad2deg(np.arctan2(y, np.hypot(x, z)))


def srgb_to_linear(rgb):
    """Convert 0..255 sRGB to 0..1 linear light. Do not pass alpha here."""
    c = np.asarray(rgb)
    c = c.astype(np.result_type(c.dtype, np.float32), copy=False).clip(0, 255) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(linear):
    """Encode linear light as 0..255 sRGB, leaving rounding to the writer."""
    c = np.clip(linear, 0, 1)
    return 255 * np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def area_resize(pixels, height: int, width: int):
    """Box-filter spatial axes independently, including fractional edge pixels.

    No channel is special. In particular, alpha never weights RGB in a data
    texture. For color maps decode sRGB before averaging and encode once after.
    """
    image = np.asarray(pixels)
    if image.ndim not in (2, 3) or image.dtype.kind not in "uif":
        raise ValueError("Expected a numeric image with two spatial axes")
    image = image.astype(np.result_type(image.dtype, np.float32), copy=False)
    for axis, size in enumerate((height, width)):
        n = image.shape[axis]
        if not isinstance(size, (int, np.integer)) or not 0 < size <= n:
            raise ValueError("Area filter needs positive output dimensions no larger than its input")
        if n == size:
            continue
        src = np.moveaxis(image, axis, 0)
        if n % size == 0:
            dest = src.reshape(size, n // size, *src.shape[1:]).mean(axis=1)
        else:
            # Integrate the piecewise-constant signal at exact box boundaries.
            # Accumulate in double precision to avoid cancellation in the last box.
            integral = np.empty((n + 1, *src.shape[1:]), dtype=np.float64)
            integral[0] = 0
            np.cumsum(src, axis=0, dtype=np.float64, out=integral[1:])
            left, fraction = np.divmod(np.arange(size + 1) * n, size)
            edge = integral[left]
            weights = (fraction[:-1] / size).reshape(-1, *([1] * (src.ndim - 1)))
            edge[:-1] += src[left[:-1]] * weights
            dest = (np.diff(edge, axis=0) * (size / n)).astype(image.dtype)
        image = np.moveaxis(dest, 0, axis)
    return image


def silhouette_mask(img):
    import cv2

    fg = ((np.ptp(img, axis=-1) > 14) | (img[..., 0] < 94) | (img[..., 0] > 153)).astype(np.uint8)
    _, label, stats, _ = cv2.connectedComponentsWithStats(fg)
    return label == np.argmax(stats[1:, 4]) + 1


def blur(x, sigma):
    import cv2

    return cv2.GaussianBlur(x, (0, 0), sigma)
