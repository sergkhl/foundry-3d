"""Measure the finished Cycles pixels using visible, decoded G-mask interiors."""

import json

import numpy as np

STEP = 2


def subject(shot):
    if "Helmet_Shell" in shot["objects"]:
        return "Helmet_Shell"
    if "ceramic-suit" in shot["objects"] and shot["group"] != "gear":
        return "ceramic-suit"
    return None


def project(work, shot, camera):
    """Cast orthographic rays through pixel centres against every posed mesh.

    Store only hits whose nearest surface is the ceramic item. Treat all
    intervening objects as opaque, including the visor and hair cards.
    """
    from mathutils.bvhtree import BVHTree

    target = subject(shot)
    if not target:
        return
    view = np.asarray(camera.matrix_world.inverted())
    objects = shot["objects"]
    faces, vertices = [], []
    offset = 0
    for name in (target, *(key for key in objects if key != target)):
        with np.load(work / objects[name][0]) as geo:
            p = geo["p"][:, [0, 2, 1]] * [1, -1, 1]
            vertices.append(p @ view[:3, :3].T + view[:3, 3])
            faces.append(geo["f"].astype(np.int32) + offset)
            offset += len(p)
            if name == target:
                uv = geo["uv"].astype(float)
    v = np.vstack(vertices)
    scene = BVHTree.FromPolygons(v.tolist(), np.vstack(faces).tolist(), all_triangles=True)
    width, height = shot["size"]
    scale = camera.data.ortho_scale / height
    xs = (np.arange(0, width, STEP) + 0.5 - width / 2) * scale
    ys = (height / 2 - np.arange(0, height, STEP) - 0.5) * scale
    first = np.full((len(ys), len(xs)), -1, np.int32)
    for j, y in enumerate(ys.tolist()):
        for i, x in enumerate(xs.tolist()):
            index = scene.ray_cast((x, y, 0), (0, 0, -1))[2]
            if index is not None and index < len(faces[0]):
                first[j, i] = index

    # Barycentrics in camera XY are exact for this orthographic projection.
    j, i = np.nonzero(first >= 0)
    tri = faces[0][first[j, i]]
    a, b, c = v[tri, :2].transpose(1, 0, 2)
    bx, by = (b - a).T
    cx, cy = (c - a).T
    dx, dy = (np.column_stack((xs[i], ys[j])) - a).T
    det = bx * cy - by * cx
    ub, uc = (dx * cy - dy * cx) / det, (dy * bx - dx * by) / det
    coeff = np.column_stack((1 - ub - uc, ub, uc))
    coords = np.einsum("ti,tij->tj", coeff, uv[tri])
    np.savez(work / "frames" / (shot["id"] + ".hits.npz"), uv=coords, i=i, j=j)


def stats(values):
    rgb = values.astype(int)
    delta = np.abs(rgb[:, 0] - rgb[:, 2])
    return {
        "samples": len(rgb),
        "medianRGB": np.median(rgb, axis=0).tolist(),
        "meanRGB": np.round(np.mean(rgb, axis=0), 3).tolist(),
        "p95RedBlueDelta": float(np.percentile(delta, 95)),
        "maxRedBlueDelta": int(delta.max()),
        "over12": int((delta > 12).sum()),
    }


def measure(work):
    """Use spatial erosion to exclude mixed edges, independent of pixel color."""
    from avatar_rig_kit._tooling import require
    from PIL import Image, ImageFilter

    def interior(mask, size):
        return np.array(Image.fromarray(mask.astype(np.uint8)).filter(ImageFilter.MinFilter(size)), bool)

    masks, samples, frames = {}, {}, {}
    for shot in json.loads((work / "shots.json").read_text()):
        key = subject(shot)
        if not key:
            continue
        name = shot["id"]
        if key not in masks:
            tag = shot["objects"][key][1]
            with Image.open(work / (tag + "_mask.png")) as image:
                pure = np.all(np.asarray(image) == [0, 255, 0, 0], axis=2)
                masks[key] = interior(pure, 3)
        with Image.open(work / "frames" / (name + ".png")) as image:
            require(list(image.size) == shot["size"], "Unexpected render dimensions " + name)
            rgb = np.asarray(image)[::STEP, ::STEP, :3]
        mask = masks[key]
        selected = np.zeros(rgb.shape[:2], bool)
        with np.load(work / "frames" / (name + ".hits.npz")) as data:
            xy = (data["uv"] * mask.shape[::-1]).astype(int)
            selected[data["j"], data["i"]] = mask[xy[:, 1], xy[:, 0]]
        values = rgb[interior(selected, 5)]
        require(len(values) > 0, "Missing visible plate interior " + name)
        frames[name] = stats(values)
        samples.setdefault(key, []).append(values)
    if not frames:
        return
    totals = {key: stats(np.vstack(values)) for key, values in samples.items()}
    result = {
        "method": "Display RGB8 at alternate pixel centres. First surface, pure G over a 3x3 texel "
        "neighbourhood and a 5x5 sample neighbourhood. No brightness or hue filtering.",
        "frames": frames,
        "aggregate": totals,
    }
    (work.parent / "wave3_render_rgb.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for key, summary in totals.items():
        print("Cycles", key, summary, flush=True)
        require(summary["maxRedBlueDelta"] <= 12, "Broadcast White cast on " + key)
