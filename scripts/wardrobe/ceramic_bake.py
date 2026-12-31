"""Transfer dense ceramic bevels and short-range AO to the desktop game atlas.

The painter reuses each plate chart for several separate islands. Unstack
those charts before ray tracing. Bake the entire fitted high surface in
place so the plate returns shadow the liner. Resolve each island into its
own reduced tangent frame before combining repeated material coordinates.
"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(Path(__file__).resolve().parents[2] / "python/avatar_rig_kit"),
]

from avatar_rig_kit._tooling import require, unit
from patterns import BASES, GARMENTS, stem

ITEM = "ceramic-suit"
SIZE = 1024


def islands(data):
    """Separate UV-connected faces at each cut, including mirrored charts."""
    groups = []
    linked = defaultdict(list)
    faces = []
    for i, (tri, uv) in enumerate(zip(data["f"].tolist(), data["uv"].tolist(), strict=True)):
        edges = [(v, *t) for v, t in zip(tri, uv, strict=True)]
        faces.append(edges)
        for edge in edges:
            linked[edge].append(i)
    used = set()
    for start in range(len(faces)):
        if start in used:
            continue
        stack = [start]
        group = []
        while stack:
            i = stack.pop()
            if i in used:
                continue
            group.append(i)
            used.add(i)
            for edge in faces[i]:
                stack.extend(linked.pop(edge, ()))
        groups.append(np.sort(group))
    return groups


def unstack(high):
    uv = high["uv"].astype(float) * SIZE
    charts = []
    for ids in islands(high):
        q = uv[ids]
        x, y = np.floor(q.min(axis=(0, 1))).astype(int)
        w, h = np.ceil(q.max(axis=(0, 1))).astype(int) - [x, y]
        charts.append((w, h, x, y, ids))
    charts.sort(key=lambda c: (-c[1], -c[0]))
    x = y = bottom = 0
    width = 2304
    offset = np.zeros((len(uv), 2), int)
    for w, h, x0, y0, ids in charts:
        if x + w + 8 > width:
            x, y = 0, bottom
        offset[ids] = [x + 4 - x0, y + 4 - y0]
        x += w + 8
        bottom = max(bottom, y + h + 8)
    size = (width, int(np.ceil(bottom / 64)) * 64)
    return size, offset, (uv + offset[:, None]) / size


def capture(path, high):
    """Use two float Cycles emission passes to record AO and rounded normals."""
    import bpy
    from atelier import mesh_object, uv_map
    from tripo_capture import metal

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    devices = metal(scene)
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_auto_tile = True
    scene.cycles.tile_size = 512
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_use_gpu = True
    (width, height), offset, uv = unstack(high)
    print("High surface", path.name, len(high["f"]), width, height, devices, flush=True)
    obj = mesh_object("Ceramic reference", high["v"], high["f"].tolist())
    uv_map(obj.data, uv.reshape(-1, 2))
    obj.data.normals_split_custom_set_from_vertices((high["n"][:, [0, 2, 1]] * [1, -1, 1]).tolist())
    mat = bpy.data.materials.new("Ceramic bake")
    obj.data.materials.append(mat)
    tree = mat.node_tree
    output = tree.nodes["Material Output"].inputs["Surface"]
    emission = tree.nodes.new("ShaderNodeEmission")
    tree.links.new(emission.outputs[0], output)
    pixels = bpy.data.images.new("Projection", width, height, alpha=False, float_buffer=True)
    pixels.colorspace_settings.name = "Non-Color"
    target = tree.nodes.new("ShaderNodeTexImage")
    target.image = pixels
    tree.nodes.active = target
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    def bake(socket):
        tree.links.new(socket, emission.inputs["Color"])
        tree.nodes.active = target
        status = bpy.ops.object.bake(type="EMIT", margin=2, margin_type="EXTEND", use_clear=True)
        require(status == {"FINISHED"}, "Metal bake failed")
        flat = np.empty(width * height * 4, dtype=np.float32)
        pixels.pixels.foreach_get(flat)
        return flat.reshape(height, width, 4)[::-1, :, :3]

    ao = tree.nodes.new("ShaderNodeAmbientOcclusion")
    ao.inputs["Distance"].default_value = 0.027
    ao.samples = 1
    visibility = bake(ao.outputs["AO"])[:, :, 0].copy()
    require(np.isfinite(visibility).all() and visibility.max() > 0.95, "Empty AO bake")
    bevel = tree.nodes.new("ShaderNodeBevel")
    bevel.inputs["Radius"].default_value = 0.00084
    bevel.samples = 6
    encode = tree.nodes.new("ShaderNodeVectorMath")
    encode.operation = "MULTIPLY_ADD"
    tree.links.new(bevel.outputs["Normal"], encode.inputs[0])
    encode.inputs[1].default_value = (0.5, 0.5, 0.5)
    encode.inputs[2].default_value = (0.5, 0.5, 0.5)
    xyz = bake(encode.outputs[0]) * 2 - 1
    normal = xyz[:, :, [0, 2, 1]] * np.array([1, 1, -1], dtype=np.float32)
    # A GPU command can fail even when the Blender operator says FINISHED.
    # Check each fit before its contribution is averaged into the shared atlas.
    length = np.linalg.norm(normal, axis=2)
    covered = (length > 0.7) & (length < 1.01)
    require(
        np.isfinite(length).all() and covered.mean() > 0.8 and (visibility[covered] > 0).mean() > 0.97,
        "Incomplete ceramic bevel or AO bake on " + path.name,
    )
    np.savez(
        path,
        ao=visibility,
        normal=normal,
        offset=offset,
        samples=scene.cycles.samples,
        device=devices,
        api="METAL",
    )
    print("Finished", path.name, int(covered.sum()), "normal texels", flush=True)


def paths(work, base):
    key = stem(ITEM, base, "desktop") + "_" + GARMENTS[ITEM][1]
    return (
        work / "drafts" / (key + "_reference.npz"),
        work / "drafts" / (key + ".npz"),
        work / (key + "_bake.npz"),
    )


def corresponding(high, low):
    """Match repeated islands by the anchor vertices retained during reduction."""
    index = {tuple(p): i for i, p in enumerate(low["v"])}

    def keys(mesh):
        retained = np.array([index.get(tuple(p), -1) for p in mesh["v"]])
        links = {}
        for faces in islands(mesh):
            corners = np.unique(retained[mesh["f"][faces]])
            name = (mesh["tiles"][faces[0]], tuple(corners[corners >= 0]))
            require(name not in links, "Ambiguous ceramic chart")
            links[name] = faces
        return links

    source, target = keys(high), keys(low)
    require(source.keys() == target.keys(), "Ceramic atlas lost an island")
    return [(src, target[k]) for k, src in source.items()]


def fragments(uv):
    """Rasterize one unstacked island with the glTF texel centre convention."""
    coords = uv.astype(float) * SIZE - 0.5
    start = np.floor(coords.min(axis=(0, 1))).astype(int)
    w, h = np.ceil(coords.max(axis=(0, 1))).astype(int) - start + 1
    tri_at = np.full((h, w), -1, np.int32)
    weights = np.empty((h, w, 3), np.float32)
    coords -= start
    inv = np.linalg.inv(np.pad(coords, ((0, 0), (0, 0), (0, 1)), constant_values=1))
    for i, tri in enumerate(coords):
        x, y = np.ceil(tri.min(0)).astype(int)
        x1, y1 = np.floor(tri.max(0)).astype(int) + 1
        if x >= x1 or y >= y1:
            continue
        row, col = np.ogrid[y:y1, x:x1]
        bc = col[..., None] * inv[i, 0] + row[..., None] * inv[i, 1] + inv[i, 2]
        inside = bc.min(-1) >= -1e-6
        tri_at[y:y1, x:x1][inside] = i
        weights[y:y1, x:x1][inside] = bc[inside]
    y, x = np.nonzero(tri_at >= 0)
    return x + start[0], y + start[1], tri_at[y, x], weights[y, x]


def transfer(high, low, bake, accum):
    """Convert the Metal world normal to each island's exported tangent space."""
    from delivery import split_uv, tangents

    require(bake["api"] == "METAL" and bake["samples"] == 48, "Unexpected ceramic bake backend")
    ids, uv, faces = split_uv(low)
    p, n = low["v"][ids], low["n"][ids]
    tangent = tangents(p, n, uv, faces)
    directions = np.c_[n, tangent]
    charts = corresponding(high, low)
    for src, dst in charts:
        u, v, k, bary = fragments(low["uv"][dst])
        if not len(k):
            continue
        a, b, c = p[faces[dst]].transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
        weight = np.sqrt(area / len(k))
        frame = np.einsum("ij,ijk->ik", bary, directions[faces[dst[k]]])
        normal = unit(frame[:, :3])
        tangent = frame[:, 3:6]
        tangent = unit(tangent - normal * (normal * tangent).sum(1, keepdims=True))
        bitangent = np.cross(normal, tangent) * np.sign(frame[:, 6:7])
        x, y = bake["offset"][src[0]]
        fine = bake["normal"][v + y, u + x]
        ao = bake["ao"][v + y, u + x]
        length = np.linalg.norm(fine, axis=1)
        fine = unit(fine)
        # Shading corrections near narrow turned edges must remain in
        # the outward hemisphere, even across adjacent mitred bevels.
        valid = (length > 0.7) & (length < 1.01) & ((normal * fine).sum(1) > 0.72)
        du = (fine * tangent).sum(1)
        dv = (fine * bitangent).sum(1)
        accum[v, u] += np.stack([du * valid, dv * valid, 1 - ao, valid, np.ones(len(k))], axis=1) * weight
    print("Transferred", len(charts), "unstacked ceramic charts", flush=True)


def composite(work):
    """Keep the neutral reflectance and four independent dye channels intact."""
    from avatar_rig_kit import _tooling as tools
    from PIL import Image

    sums = np.zeros((SIZE, SIZE, 5))
    for base in BASES[:2]:
        high, low, bake = paths(work, base)
        with np.load(high) as a, np.load(low) as b, np.load(bake) as c:
            transfer(dict(a), dict(b), dict(c), sums)
    folder = work / "maps" / ITEM / "desktop"
    normal = np.asarray(Image.open(folder / "nrm.png"), float) / 127.5 - 1
    orm = np.array(Image.open(folder / "orm.png"))

    def blur(i, width):
        # Float convolution by separable binomial taps avoids quantising
        # sub-texel gradients in the neutral areas of the glazed face.
        a = sums[:, :, i]
        for _ in range(width):
            for axis in (0, 1):
                a = (np.roll(a, 1, axis) + 2 * a + np.roll(a, -1, axis)) * 0.25
        return a

    coverage = blur(3, 1)
    detail = np.stack([blur(i, 1) for i in (0, 1)], -1) / coverage[:, :, None].clip(1e-9)
    ao = (blur(2, 3) / blur(4, 3).clip(1e-9)).clip(0, 1)
    occupied = sums[:, :, 4] > 0
    require(
        occupied.sum() > 600000 and np.std(detail[occupied]) > 0.003 and np.ptp(ao) > 0.5,
        "Incomplete high-poly transfer",
    )
    # The source is shared between both fits. Limit the tangent correction
    # near very sharp corners, preserving the original engraved line work.
    normal[:, :, :2] += detail.clip(-0.28, 0.28) * normal[:, :, 2:]
    orm[:, :, 0] = np.rint(orm[:, :, 0] * (1 - 0.62 * ao))
    outputs = {"nrm": np.rint(127.5 * (unit(normal) + 1)).astype("uint8"), "orm": orm}
    for name, pixels in outputs.items():
        file = folder / (name + ".png")
        target = file.with_suffix(".ktx2")
        Image.fromarray(pixels).save(file)
        tools.run_toktx(target, file, oetf="linear", primaries="none", extra_args=("--2d",))
        tools.ktx_validate(target)


if __name__ == "__main__":
    output = Path(sys.argv[-1])
    for base in BASES[:2]:
        source, _, result = paths(output, base)
        with np.load(source) as raw:
            capture(result, dict(raw))
