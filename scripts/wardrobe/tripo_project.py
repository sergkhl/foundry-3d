"""Bake correspondence and tangent frames for the two field LODs in Blender.

All UVs below are in glTF coordinates (the image origin is top left).
Sample each mirrored chart once. The projection never uses a shaded
photograph as a source of colour.
"""

import json
import sys
from pathlib import Path

sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(Path(__file__).resolve().parents[2] / "python/avatar_rig_kit"),
]

import numpy as np
from avatar_rig_kit._tooling import require, smooth, unit
from mathutils.bvhtree import BVHTree
from patterns import GARMENTS, TIERS, stem
from tripo_cut import RECTS
from tripo_harness import frame, guide

BELT = {
    "band": ("Saddle |", "Recessed double", "Turned keeper", "Rear join", "Cut leather"),
    "dial": ("Circular lock", "Index marks", "Diagonal slash"),
    "sling": ("Cross strap", "Three-bar", "Latch |", "Buckled keeper", "Front hanger", "Rear hanger"),
    "vial": ("Vial 01",),
    "lid": ("Vial 01",),
    "case": ("Moulded satchel", "Rolled lid", "Tongue |", "Box stitch"),
    "gusset": ("Moulded satchel", "Rolled lid"),
    "bracket": ("Two-place sample",),
    "stabilizer": ("Left stabilizer",),
    "hanger": ("Pair of rear suspension",),
}
CLOTH = ("leg", "seat")


def dot(x, y):
    return (x * y).sum(-1)


def gradients(v, uv):
    a, b, c = np.moveaxis(v, 1, 0)
    x, y, z = np.moveaxis(uv, 1, 0)
    d, e = y - x, z - x
    hand = np.sign(d[:, 0] * e[:, 1] - e[:, 0] * d[:, 1])[:, None]
    # Flip one derivative to account for glTF's top-left image origin.
    return (
        unit((b - a) * e[:, 1:2] - (c - a) * d[:, 1:2]) * hand,
        unit((b - a) * e[:, 0:1] - (c - a) * d[:, 0:1]) * hand,
    )


def basis(u, v, n):
    n = unit(n)
    t = unit(u - n * dot(u, n)[:, None])
    b = unit(np.cross(n, t))
    b *= np.where(dot(b, v) < 0, -1, 1)[:, None]
    return np.stack([t, b, n], axis=1)


def raster(mesh, tile, width):
    """Rasterize target triangles at pixel centres with interpolated guides."""
    scale = width / 1024
    x, y, w, h = np.rint(np.asarray(RECTS[tile]) * scale).astype(int)
    ids = np.full((h - y, w - x), -1, np.int32)
    bary = np.zeros((*ids.shape, 3), np.float32)
    f = mesh["f"]
    use = mesh["tiles"] == tile
    if tile in CLOTH:
        use &= mesh["v"][f, 0].mean(1) > 0
    if tile in ("upper", "sole"):
        use &= mesh["v"][f, 0].mean(1) < 0
    if tile == "vial":
        use &= mesh["parts"][f[:, 0]] == "sample_1"
    f = f[use]
    uv = mesh["uv"][use].astype(float) * width - [x + 0.5, y + 0.5]
    for k, tri in enumerate(uv):
        x0, y0 = np.maximum(0, np.ceil(tri.min(0) - 1e-4).astype(int))
        x1, y1 = np.minimum([w - x, h - y], np.floor(tri.max(0) + 1e-4).astype(int) + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        inv = np.linalg.inv(np.c_[tri, np.ones(3)])
        a, b = np.ogrid[y0:y1, x0:x1]
        coeff = b[:, :, None] * inv[0] + a[:, :, None] * inv[1] + inv[2]
        region = coeff.min(2) >= -1.0e-5
        ids[y0:y1, x0:x1][region] = k
        bary[y0:y1, x0:x1][region] = coeff[region]
    i, j = np.nonzero(ids >= 0)
    fi = ids[i, j]
    tri = f[fi]
    weights = bary[i, j]

    def interp(values):
        return np.einsum("ij,ijk->ik", weights, values[tri])

    pos = mesh["native"].astype(float)
    if tile == "sole":
        # A single planar bottom view preserves the sculpted tread.
        center = mesh["v"][tri].mean(1)
        at = interp(mesh["v"]) * 1000
        lateral = at[:, 0] + 159 + np.maximum(at[:, 2], 0) * 0.05
        points = np.c_[lateral / 0.365 + 21, 0 * center[:, 1] + 18, (at[:, 2] - 11) / 0.336]
        axes = np.broadcast_to([0.0, -1.0, 0.0], points.shape)
        return (
            i + y,
            j + x,
            points,
            axes,
            basis(
                np.broadcast_to([1.0, 0.0, 0.0], points.shape),
                np.broadcast_to([0.0, 0.0, 1.0], points.shape),
                axes,
            ),
        )
    axis = unit(interp(mesh["axis"].astype(float)))
    u, v = gradients(pos[f], uv)

    def field(dir):
        vec = np.zeros_like(pos)
        for col in f.T:
            np.add.at(vec, col, dir)
        return unit(interp(unit(vec)))

    t, b = field(u), field(v)
    n = np.cross(t, b)
    n *= np.where(dot(n, axis) < 0, -1, 1)[:, None]
    return i + y, j + x, interp(pos), axis, basis(t, b, unit(n) + axis * 0.25)


def chart(mesh, tile, size, data):
    """Keep curved straps at constant distance per texel. Project the
    instrument and rolled satchel orthographically to retain fine cuts."""
    if tile in (*CLOTH, "upper", "sole"):
        return raster(mesh, tile, size)
    x, y, r, b = np.rint(np.asarray(RECTS[tile]) * size / 1024).astype(int)
    i, j = np.mgrid[y:b, x:r].reshape(2, -1)
    u, v = (j - x + 0.5) / (r - x), (i - y + 0.5) / (b - y)
    if tile in ("sling", "band"):
        path = guide(data["sling" if tile == "sling" else "waist"])
        if tile == "sling":
            s = v * path.length
            centre = path.s[20] + 18
            extent = np.abs(s - centre)
            width = 31.2 + 11.3 * smooth(31, 23, extent)
            width += 8.5 * smooth(14, 8, abs(np.minimum(s, path.length - s) - 26))
            height, depth = (0.5 - u) * width, 3.2
            pts = path(s, height, depth)
            _, axes = path.axes(s)
            # U runs from top to bottom, V from front tab to back.
            axes = np.stack([-axes[:, 1], -axes[:, 0], axes[:, 2]], axis=1)
        else:
            s = u * path.length
            pts = path(s, (0.5 - v) * 48.4, 8.0)
            _, axes = path.axes(s)
    elif tile == "vial":
        f = frame(data, "vials").shift(-18.94, -6, 38.34)
        a = 2 * np.pi * u - np.pi
        radial = np.c_[np.sin(a), 0 * a, np.cos(a)]
        along = np.c_[np.cos(a), 0 * a, -np.sin(a)]
        up = np.broadcast_to([0, 1, 0], radial.shape)
        pts = f(radial * 17 + up * ((0.5 - v) * 88)[:, None])
        axes = np.stack([along, up, radial], axis=1) @ f.axes
    else:
        if tile == "dial":
            f = frame(data, "compass").shift(z=23)
            width, height = 85.3, 85.3
        elif tile == "lid":
            f = (
                frame(data, "vials")
                .shift(-18.94, 38, 38.34)
                .turn(np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]))
            )
            width, height = 36, 36
        elif tile == "bracket":
            f = frame(data, "vials").shift(y=-6, z=18)
            width, height = 88, 64
        elif tile == "hanger":
            f = frame(data, "pouch").shift(x=31, y=-17, z=14.5)
            width, height = 17, 67
        elif tile == "stabilizer":
            # Cast from the actual outer face of the secondary diagonal.
            from belt_geometry import Rail, spline

            mount = frame(data, "stabilizer")
            back = data["slingMounts"]["stabilizer"]
            tip = np.array(back["position"])
            points = spline([mount([0, -18, 11.5]), mount([12, -51, 18]), tip + [14, 43, -5], tip], 9)
            path = Rail(points, unit(np.linspace(mount.axes[2], back["axes"][2], len(points))))
            s = path.length * v
            width = 18 + 4.5 * smooth(0.4, 0.35, v) * smooth(0.215, 0.27, v)
            pts = path(s, (u - 0.5) * width, 2.34)
            _, frame1 = path.axes(s)
            axes = np.stack([frame1[:, 1], -frame1[:, 0], frame1[:, 2]], axis=1)
            return i, j, pts, axes[:, 2], axes
        else:
            from belt_geometry import Frame, Y, plane

            f = Frame(
                np.array([data["pouchX"], -90, 13]),
                plane([0.16, 0, 0.987117], Y, [-0.987117, 0, 0.16]),
            )
            if tile == "gusset":
                f = f.shift(x=-50, z=24).turn(np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]]))
                width, height = 130, 50
            else:
                f = f.shift(z=52)
                width, height = 110, 131
        pts = f(np.c_[(u - 0.5) * width, (0.5 - v) * height, 0 * u])
        axes = np.broadcast_to(f.axes, (len(i), 3, 3))
    return i, j, pts, axes[:, 2], axes


def project_batch(tree, v, faces, pts, norm, reach):
    n = len(pts)
    ids = np.zeros(n, dtype=int)
    pos = np.empty((n, 3), float)
    near = tree.find_nearest
    cast = tree.ray_cast
    maxdist = reach * 2
    fallback = 0
    for k, (start, direction) in enumerate(zip((pts + norm * reach).tolist(), (-norm).tolist(), strict=True)):
        hit, _, face, _ = cast(start, direction, maxdist)
        if face is None:
            hit, _, face, _ = near(pts[k].tolist())
            fallback += 1
        ids[k], pos[k] = face, hit
    a, b, c = v[faces[ids]].transpose(1, 0, 2)
    p, q, r = b - a, c - a, pos - a
    pp, pq, qq = dot(p, p), dot(p, q), dot(q, q)
    den = np.maximum(1.0e-12, pp * qq - pq * pq)
    u = (dot(p, r) * qq - dot(q, r) * pq) / den
    v = (dot(q, r) * pp - dot(p, r) * pq) / den
    return ids, np.c_[1 - u - v, u, v], fallback


def project(source, mesh, tile, size, info, destination):
    i, j, pts, axis, frame0 = chart(mesh, tile, size, info)
    # Do not shoot through a trouser leg, across the inseam or into a
    # canister on the opposite side of the carrier.
    ids = np.arange(len(source["f"]))
    reach = 49.0
    if tile in BELT:
        labels = source["part"]
        names = [s for s in np.unique(labels) if s.startswith(BELT[tile])]
        ids = ids[np.isin(labels, names)]
        reach = {"band": 17, "sling": 19, "vial": 10, "dial": 26, "case": 52, "lid": 11}.get(tile, 28)
    elif tile in CLOTH:
        allowed = source["v"][source["f"], 0].mean(1) > -0.025
        ids = ids[allowed]
        reach = 33
    if tile == "upper":
        reach = 47
    faces = source["f"][ids]
    tree = BVHTree.FromPolygons(source["v"].tolist(), faces.tolist(), all_triangles=True)
    require(len(faces) > 0 and len(i) > 0, "Empty projection " + tile)
    samples = []
    fallback = 0
    for start in range(0, len(i), 65536):
        sub = slice(start, start + 65536)
        idx, w, count = project_batch(tree, source["v"], faces, pts[sub], axis[sub], reach)
        fallback += count
        idx = ids[idx]
        f = source["f"][idx]
        uv = source["uv"][idx].astype(float)
        normal = unit(np.einsum("ij,ijk->ik", w, source["n"][f]))
        pixel = np.einsum("ij,ijk->ik", w, uv)
        if tile in BELT:
            t = source["finish"][idx]
            n = np.einsum("nij,nj->ni", frame0[sub], normal)
            samples.append(np.c_[pixel, t, n])
        else:
            t, b = gradients(source["v"][f], uv)
            axes = basis(t, b, normal)
            rotation = np.einsum("nid,njd->nij", frame0[sub], axes)
            samples.append(np.c_[pixel, rotation.reshape(-1, 9), pts[sub]])
    result = np.concatenate(samples).astype("f4")
    np.savez(destination / (tile + ".npz"), x=j.astype("u2"), y=i.astype("u2"), data=result)
    print(tile, len(i), "texels", fallback, "nearest fills", flush=True)


def run(work, tier, items):
    src = work / "capture"
    fits = json.loads((src / "mounts.json").read_text())["fits"]
    size = 1024 if tier == "desktop" else 512
    destination = work / "projection" / tier
    destination.mkdir(parents=True, exist_ok=True)
    for item in items:
        file = stem(item, "masculine", tier) + "_" + GARMENTS[item][1] + ".npz"
        with np.load(work / "drafts" / file) as draft:
            mesh = dict(draft)
        with np.load(src / (item + ".npz")) as raw:
            source = dict(raw)
        for tile in ("upper", "sole") if item == "boots" else CLOTH:
            project(source, mesh, tile, size, None, destination)
        if item == "field-pants":
            # The two sculpts have different keeper spacing, tessellation
            # and source UVs. Transfer each onto the common chart first.
            for base, center in (("masculine", -209.0), ("feminine", -189.0)):
                folder = destination / base
                folder.mkdir(exist_ok=True)
                info = dict(fits[base], pouchX=center)
                with np.load(src / f"belt-{base}.npz") as raw:
                    belt = dict(raw)
                for tile in BELT:
                    project(belt, None, tile, size, info, folder)


if __name__ == "__main__":
    output, tier, *selection = sys.argv[sys.argv.index("--") + 1 :]
    require(tier in TIERS, "Invalid tier")
    run(Path(output), tier, selection or ["boots", "field-pants"])
