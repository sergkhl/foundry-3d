"""Bottom-up byte maps, channel lookups and conservative UV rasterization."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np


def pbr_nodes(mat):
    """Image nodes for a Principled shader, including packed glTF ORM."""
    if not mat or not mat.node_tree:
        return {}
    shader = next((node for node in mat.node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None)
    if not shader:
        return {}
    nodes = {}
    for key, name in (("rgb", "Base Color"), ("nrm", "Normal"), ("rgh", "Roughness"), ("mtl", "Metallic")):
        socket = shader.inputs[name]
        if not socket.links:
            continue
        node = socket.links[0].from_node
        if node.type in {"NORMAL_MAP", "SEPARATE_COLOR"} and node.inputs["Color"].links:
            node = node.inputs["Color"].links[0].from_node
        if node.type == "TEX_IMAGE" and node.image:
            nodes[key] = node
    return nodes


def read_image_u8(image) -> np.ndarray:
    """Read a Blender image datablock into bottom-up (H, W, 3) uint8 RGB."""
    w, h = image.size
    rgba = np.empty(w * h * 4, dtype=np.float32)
    image.pixels.foreach_get(rgba)
    return np.clip(np.rint(rgba.reshape(h, w, 4)[:, :, :3] * 255.0), 0, 255).astype(np.uint8)


def encode_png(arr, compress_level=5):
    """Lossless 8-bit RGB or grayscale, no colour transform. Blender has row 0 at bottom."""

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    height, width = arr.shape[:2]
    code = 2 if arr.ndim == 3 else 0
    head = struct.pack(">IIBBBBB", width, height, 8, code, 0, 0, 0)
    # PNG Up filter, bounded working set.
    rows = arr[::-1].reshape(height, -1)
    enc = zlib.compressobj(compress_level)
    stream = []
    for s in range(0, height, 128):
        block = rows[s : s + 128]
        residual = np.empty((len(block), block.shape[1] + 1), np.uint8)
        residual[:, 0] = 2
        residual[0, 1:] = block[0] if not s else block[0] - rows[s - 1]
        residual[1:, 1:] = block[1:] - block[:-1]
        stream.append(enc.compress(residual))
    stream.append(enc.flush())
    return (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", b"".join(stream)) + chunk(b"IEND", b"")
    )


def pack_png_into_node(node, folder: Path, png_bytes: bytes, space: str, name: str):
    """Load PNG bytes into a Blender image node, pack into .blend, and assign colorspace."""
    import bpy

    path = folder / name
    path.write_bytes(png_bytes)
    old = node.image
    image = bpy.data.images.load(str(path), check_existing=False)
    image.colorspace_settings.name = space
    image.pack()
    image.filepath_raw = "//" + name
    image.packed_files[0].filepath = image.filepath_raw
    node.image = image
    if old and old.users == 0:
        bpy.data.images.remove(old)
    image.name = name
    return image


def rasterize_uv_triangles(
    me,
    vert_set: set[int],
    w: int,
    h: int,
    src_mm: np.ndarray | None = None,
    *,
    any_vert: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Conservative UV barycentric rasterization of triangles in `vert_set`."""
    uv_data = me.uv_layers.active.data
    mask = np.zeros((h, w), dtype=bool)
    xyz_map = np.zeros((h, w, 3), dtype=np.float32) if src_mm is not None else None
    for tri in me.loop_triangles:
        vs = tri.vertices
        if any_vert:
            if not any(v in vert_set for v in vs):
                continue
        elif not vert_set.issuperset(vs):
            continue
        pts = np.array([uv_data[i].uv[:] for i in tri.loops], dtype=np.float64) * (w, h)
        a, b, c = pts
        mat = np.column_stack([b - a, c - a])
        if abs(np.linalg.det(mat)) < 1e-7:
            continue
        inv_m = np.linalg.inv(mat)
        lo = np.maximum(0, np.floor(pts.min(axis=0)).astype(int))
        hi = np.minimum((w, h), np.ceil(pts.max(axis=0)).astype(int))
        if hi[0] <= lo[0] or hi[1] <= lo[1]:
            continue
        yy, xx = np.mgrid[lo[1] : hi[1], lo[0] : hi[0]]
        q = np.stack([xx + 0.5 - a[0], yy + 0.5 - a[1]], axis=-1)
        u, v = (q @ inv_m.T).transpose(2, 0, 1)
        du, dv = inv_m
        margins = 0.5 * np.abs(np.stack([du, dv, du + dv])).sum(axis=1)
        inside = (u >= -margins[0]) & (v >= -margins[1]) & (u + v <= 1.0 + margins[2])
        if not inside.any():
            continue
        mask[yy[inside], xx[inside]] = True
        if xyz_map is not None:
            p0, p1, p2 = src_mm[list(vs)]
            uu = u[inside][:, None]
            vv = v[inside][:, None]
            xyz_map[yy[inside], xx[inside]] = p0 * (1.0 - uu - vv) + p1 * uu + p2 * vv
    return mask, xyz_map


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Pure-NumPy octagonal 2D binary dilation (fast, zero scipy dependency)."""
    if radius <= 0:
        return mask.copy()
    cur = mask.copy()
    for step in range(radius):
        p = np.pad(cur, 1, mode="constant", constant_values=False)
        nxt = cur | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
        if step % 2 == 0:
            nxt |= p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:]
        cur = nxt
    return cur
