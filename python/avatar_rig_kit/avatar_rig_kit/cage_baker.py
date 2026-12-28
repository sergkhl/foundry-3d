"""Bind garments to an unpruned, triangulated body in a common metre space.

The wire format has no header. Each split garment POSITION, in primitive
order, owns one little-endian <Iffff record. Preserve body triangle order
until after projection, even when a delete group is available for rendering.
"""

from __future__ import annotations

import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._tooling import require, run_toktx
from ._wearable_geometry import TriangleIndex, bvh_type, dot, face_normals, mesh_pair, triangles, vertices

CAGE_DTYPE = np.dtype([("tri_idx", "<u4"), ("bary", "<f4", 3), ("normal_offset", "<f4")], align=False)
CAGE_RECORD_BYTES = CAGE_DTYPE.itemsize


@dataclass(frozen=True, slots=True, eq=False)
class CageData:
    """Validated, contiguous streams for one garment. Offsets are signed metres."""

    tri_idx: np.ndarray
    bary: np.ndarray
    normal_offset: np.ndarray

    def __post_init__(self):
        idx = np.asarray(self.tri_idx)
        if idx.ndim != 1 or not len(idx) or idx.dtype.kind not in "iu":
            raise ValueError("tri_idx must be a nonempty integer vector")
        if idx.min() < 0 or idx.max() > np.iinfo(np.uint32).max:
            raise ValueError("tri_idx is outside the uint32 range")
        bary = np.array(self.bary, dtype=np.float32, order="C", copy=True)
        offset = np.array(self.normal_offset, dtype=np.float32, order="C", copy=True)
        if bary.shape != (len(idx), 3) or offset.shape != idx.shape:
            raise ValueError("Expected one barycentric triple and one offset per record")
        if not np.isfinite(bary).all() or not np.isfinite(offset).all():
            raise ValueError("Nonfinite cage weights or offsets")
        if bary.min() < 0 or bary.max() > 1 or np.any(np.abs(bary.sum(axis=1, dtype=float) - 1) > 5e-7):
            raise ValueError("Barycentric weights must be in [0, 1] and sum to one")
        idx = np.array(idx, dtype=np.uint32, copy=True)
        for name, values in (("tri_idx", idx), ("bary", bary), ("normal_offset", offset)):
            values.flags.writeable = False
            object.__setattr__(self, name, values)

    def __len__(self):
        return len(self.tri_idx)


def write_cage_bin(path: str | Path, cage: CageData) -> None:
    """Write exactly 20 bytes per garment vertex with no padding or header."""
    records = np.empty(len(cage), dtype=CAGE_DTYPE)
    for name in CAGE_DTYPE.names:
        records[name] = getattr(cage, name)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".cage-") as folder:
        packed = Path(folder) / "records.bin"
        records.tofile(packed)
        packed.replace(out)


def read_cage_bin(path: str | Path) -> CageData:
    """Read a P0-C cage. Triangle bounds are checked against the mesh at use."""
    data = Path(path).read_bytes()
    if not data or len(data) % CAGE_RECORD_BYTES:
        raise ValueError("Expected a nonempty sequence of 20-byte cage records")
    records = np.frombuffer(data, dtype=CAGE_DTYPE)
    return CageData(records["tri_idx"], records["bary"], records["normal_offset"])


def _closest_weights(points, tris):
    """Barycentrics of the closest point on each corresponding closed triangle."""
    a, b, c = tris.transpose(1, 0, 2)
    ab, ac, ap = b - a, c - a, points - a
    normal = np.cross(ab, ac)
    normal_sq = dot(normal, normal)
    v = dot(np.cross(ap, ac), normal) / normal_sq
    w = dot(np.cross(ab, ap), normal) / normal_sq
    weights = np.column_stack((1 - v - w, v, w))

    # Outside the face, the minimizer is on a segment (possibly an endpoint).
    # Clamping negative barycentrics and renormalizing can pick a wrong edge.
    outside = np.flatnonzero(weights.min(axis=1) < 0)
    if len(outside):
        faces, p = tris[outside], points[outside]
        best = np.full(len(outside), np.inf)
        for i, j in ((0, 1), (1, 2), (2, 0)):
            edge = faces[:, j] - faces[:, i]
            diff = p - faces[:, i]
            t = np.clip(dot(diff, edge) / dot(edge, edge), 0, 1)
            residual = diff - t[:, None] * edge
            distance = dot(residual, residual)
            improve = distance < best
            rows = outside[improve]
            weights[rows] = 0
            weights[rows, i] = 1 - t[improve]
            weights[rows, j] = t[improve]
            best[improve] = distance[improve]
    return weights


def _nearest_faces(points, tris):
    index = TriangleIndex(tris)
    # A point on any face bounds the true distance from above. Sample one
    # centroid per spatial leaf, then test every box inside the search sphere.
    seeds = tris[index.representatives].mean(axis=1)
    best = np.full(len(points), np.inf)
    winner = np.full(len(points), len(tris), dtype=np.intp)
    batch = max(1, 256_000 // len(seeds))
    for start in range(0, len(points), batch):
        p = points[start : start + batch]
        delta = p[:, None] - seeds
        radius = np.sqrt(np.einsum("ijk,ijk->ij", delta, delta).min(axis=1)) + 1e-10
        for row, face in index.pairs(p - radius[:, None], p + radius[:, None]):
            q = p[row]
            box = np.maximum(0, np.maximum(index.lo[face] - q, q - index.hi[face]))
            keep = dot(box, box) <= radius[row] ** 2
            ids, face = row[keep] + start, face[keep]
            if not len(ids):
                continue
            t = tris[face]
            weights = _closest_weights(points[ids], t)
            error = points[ids] - np.einsum("ij,ijk->ik", weights, t)
            distance = dot(error, error)
            # Multiple faces can share a nearest edge. Break exact ties by
            # source index, including across batches of overlapping leaves.
            winner[ids[distance < best[ids]]] = len(tris)
            np.minimum.at(best, ids, distance)
            tied = distance == best[ids]
            np.minimum.at(winner, ids[tied], face[tied])
    return winner


def _blender_anchors(tree_class, garment, body, faces):
    """Reproduce P0-C's BVH tie breaking and float64 solve on its hit points."""
    tree = tree_class.FromPolygons(body.tolist(), faces.tolist(), all_triangles=True, epsilon=0.0)
    hits, _, indices, _ = zip(*(tree.find_nearest(point) for point in garment.tolist()), strict=True)
    if None in indices:
        raise ValueError("Blender could not find a nearest body surface")
    ids = np.asarray(indices, dtype=np.intp)
    a, b, c = body[faces[ids]].transpose(1, 0, 2)
    u, v, r = b - a, c - a, np.asarray(hits, dtype=float) - a
    uu, uv, vv = dot(u, u), dot(u, v), dot(v, v)
    ru, rv = dot(r, u), dot(r, v)
    det = np.maximum(uu * vv - uv**2, 1e-27)
    i, j = (ru * vv - rv * uv) / det, (rv * uu - ru * uv) / det
    # The float32 BVH hit is already on the triangle up to roundoff.
    bary = np.clip(np.column_stack((1 - i - j, i, j)), 0, 1)
    return ids, bary / bary.sum(axis=1, keepdims=True)


def bake_cage(garment_verts, body_verts, body_tris, *, backend="auto") -> CageData:
    """Find closest surface anchors and solve weights in float64 before packing.

    Zero-area body triangles are ineligible as anchors. Their indices remain
    reserved, so the result always addresses the original unpruned topology.
    Auto uses Blender's BVH when available, otherwise standalone NumPy. At a
    shared edge either incident face can be nearest. Preserve the original
    cage with its fit corrections, or use Blender 5.3.1 for P0-C parity.
    """
    garment = vertices(garment_verts, "garment_verts")
    body = vertices(body_verts, "body_verts")
    faces = triangles(body_tris, "body_tris", len(body))
    tris = body[faces]
    normals, valid = face_normals(tris)
    if not valid.any():
        raise ValueError("Cannot bake against an entirely degenerate body")
    source = np.flatnonzero(valid)
    tree_class = bvh_type(backend)
    if tree_class is None:
        ids = source[_nearest_faces(garment, tris[valid])]
        bary = _closest_weights(garment, tris[ids])
    else:
        selected, bary = _blender_anchors(tree_class, garment, body, faces[valid])
        ids = source[selected]
    anchor = np.einsum("ij,ijk->ik", bary, tris[ids])
    return CageData(ids, bary, dot(garment - anchor, normals[ids]))


def _corners(cage, body_tris, vertex_count):
    faces = triangles(body_tris, "body_tris", vertex_count)
    if cage.tri_idx.max() >= len(faces):
        raise ValueError("Cage triangle index exceeds body topology")
    return np.ascontiguousarray(np.take(faces, cage.tri_idx, axis=0).T, dtype=np.intp)


def _project(cage, body, corners):
    # Three contiguous streams of points make the edge differences cheap.
    t = np.take(body, corners, axis=0)
    pos = np.einsum("nj,jnk->nk", cage.bary, t)
    normal = np.cross(t[1] - t[0], t[2] - t[0])
    length = np.sqrt(np.maximum(dot(normal, normal), np.float32(1e-26)))
    pos += normal * (cage.normal_offset / length)[:, None]
    return pos


def reproject_garment(cage: CageData, deformed_body_verts, body_tris) -> np.ndarray:
    """Evaluate the packed anchor plus signed unit-normal offset in float32.

    A collapsed triangle contributes only its anchor. Use CageProjector with
    the original bind positions to also preserve tangential edge residuals.
    """
    body = vertices(deformed_body_verts, "deformed_body_verts", np.float32)
    return _project(cage, body, _corners(cage, body_tris, len(body)))


class CageProjector:
    """Cache P0-C bind residuals and topology for repeated local sculpts.

    A nearest point clamped to an edge or corner can have a tangential
    residual. Recover it from the garment's bind positions once, outside
    the 20-byte wire record. Project in bind space before skinning.
    """

    def __init__(self, cage: CageData, body_verts, body_tris, garment_verts):
        body = vertices(body_verts, "body_verts", np.float32)
        garment = vertices(garment_verts, "garment_verts", np.float32)
        if len(garment) != len(cage):
            raise ValueError("Expected one cage record per garment vertex")
        self._cage = cage
        self._vertex_count = len(body)
        self._corners = _corners(cage, body_tris, len(body))
        self._residual = garment - _project(cage, body, self._corners)
        self._lever = garment - self._anchor(body)

    def _anchor(self, body):
        return np.einsum("nj,jnk->nk", self._cage.bary, np.take(body, self._corners, axis=0))

    def project(self, deformed_body_verts, *, scale=None) -> np.ndarray:
        """For known XYZ scaling, scale the entire bind displacement as well."""
        body = vertices(deformed_body_verts, "deformed_body_verts", np.float32)
        if len(body) != self._vertex_count:
            raise ValueError("Deformed body vertex count differs from the bind mesh")
        if scale is None:
            return _project(self._cage, body, self._corners) + self._residual
        scale = np.asarray(scale, dtype=np.float32)
        if scale.shape != (3,) or not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Expected three positive XYZ scale factors")
        return self._anchor(body) + self._lever * scale


def _coverage_planes(body, directions, garment, margin):
    """Express each garment hit as five half-planes on its paired body face.

    For a parallel ray at each of the three body corners, compute the garment
    barycentrics and ray distance. All four values interpolate affinely over
    the body face. A hit needs three nonnegative weights and depth in [0, margin].
    """
    a, b, c = garment.transpose(1, 0, 2)
    ab, ac = b - a, c - a
    normal = np.cross(ab, ac)
    det = -dot(normal, directions)
    valid = np.abs(det) > 1e-12
    diff = body - a[:, None]

    def evaluate(axis):
        return np.einsum("ijk,ik->ij", diff, axis) / np.where(valid, det, 1)[:, None]

    u = evaluate(np.cross(directions, ac))
    v = evaluate(np.cross(ab, directions))
    depth = evaluate(normal)
    planes = np.stack((1 - u - v, u, v, depth, margin - depth), axis=1)
    # Ignore roundoff on a shared edge. Discard faces wholly outside any plane.
    planes += 1e-10
    return planes, valid & (planes.max(axis=2) >= 0).all(axis=1)


def _uncovered_parts(polygon, planes):
    """Subtract a convex patch, yielding uncovered polygons in barycentric space."""
    # Do not split an uncovered polygon along the extended lines of an
    # unrelated patch. This matters for fine cloth over a coarse body.
    scores = planes @ polygon.T
    if (scores.max(axis=1) < 0).any():
        yield polygon
        return
    for plane in planes[scores.min(axis=1) < 0]:
        distance = polygon @ plane
        inside = distance >= 0
        if inside.all():
            continue
        if not inside.any():
            yield polygon
            return
        inner, outer = [], []
        for i, point in enumerate(polygon):
            if inside[i] != inside[i - 1]:
                t = distance[i - 1] / (distance[i - 1] - distance[i])
                crossing = polygon[i - 1] + t * (point - polygon[i - 1])
                inner.append(crossing)
                outer.append(crossing)
            (inner if inside[i] else outer).append(point)
        yield np.asarray(outer)
        polygon = np.asarray(inner)


def _fully_covered(patches):
    # Cheap corner checks handle most single-face covers and partial hems.
    corners = (patches >= 0).all(axis=1)
    if not corners.any(axis=0).all():
        return False
    if corners.all(axis=1).any():
        return True
    # Check the entire face. Vertices and centroid alone can miss small holes.
    remaining = [np.eye(3)]
    for planes in patches:
        remaining = [piece for poly in remaining for piece in _uncovered_parts(poly, planes)]
        if not remaining:
            return True
    return False


def compute_delete_group(garment_verts, garment_tris, body_verts, body_tris, margin_m=0.008) -> dict:
    """Return JSON-ready P0-C deletion indices in the original body topology.

    A body face is covered if *every* outward normal ray hits the two-sided
    garment within margin_m metres. Body winding must point outwards. Retain
    vertices used by any surviving face, including those along an open hem.
    This is a bind-space cover test. Verify the result again on animated poses.
    """
    require(np.isfinite(margin_m) and margin_m >= 0, "margin_m must be a finite nonnegative distance")
    g, gf, b, faces = mesh_pair(garment_verts, garment_tris, body_verts, body_tris)
    garment, body = g[gf], b[faces]
    normals, valid = face_normals(body)
    index = TriangleIndex(garment)
    hidden = np.zeros(len(faces), dtype=bool)
    extent = normals * margin_m
    lo = body.min(axis=1) + np.minimum(extent, 0) - 1e-10
    hi = body.max(axis=1) + np.maximum(extent, 0) + 1e-10
    for start in range(0, len(body), 512):
        part = slice(start, start + 512)
        patches = {}
        for row, other in index.pairs(lo[part], hi[part]):
            ids = row + start
            planes, possible = _coverage_planes(body[ids], normals[ids], garment[other], margin_m)
            for i in np.flatnonzero(possible & valid[ids]):
                patches.setdefault(ids[i], []).append(planes[i])
        for face, clips in patches.items():
            hidden[face] = _fully_covered(np.asarray(clips))

    removed = np.zeros(len(b), dtype=bool)
    removed[faces[hidden]] = True
    removed[faces[~hidden]] = False
    tri_ids = np.flatnonzero(hidden).tolist()
    vertex_ids = np.flatnonzero(removed).tolist()
    return {
        "source_triangles": len(faces),
        "source_vertices": len(b),
        "triangle_indices": tri_ids,
        "vertex_indices": vertex_ids,
        "triangles_pruned": len(tri_ids),
        "vertices_pruned": len(vertex_ids),
        "triangles_after_bake": len(faces) - len(tri_ids),
        "vertices_after_bake": len(b) - len(vertex_ids),
    }


_KTX2_MAGIC = b"\xabKTX 20\xbb\r\n\x1a\n"
_KTX2_HEADER = struct.Struct("<12s13I2Q")
_LEVEL = struct.Struct("<3Q")


def _declare_opaque_alpha(path):
    """Keep the fourth channel explicit when all input alpha weights are 1.

    toktx 4.4 drops the RGBA declaration even with --target_type RGBA.
    Opaque UASTC blocks already decode to A=1. Only the channel identifier
    changes, leaving all blocks, model, primaries and transfer untouched.
    The ordinary strict RGBA verifier still checks the entire result.
    """
    with path.open("r+b") as stream:
        header = stream.read(_KTX2_HEADER.size)
        if len(header) != _KTX2_HEADER.size or not header.startswith(_KTX2_MAGIC):
            return
        offset, length = struct.unpack_from("<II", header, 48)
        if offset < _KTX2_HEADER.size or length != 44:
            return
        stream.seek(offset)
        dfd = stream.read(length)
        if dfd[12:16] == bytes((166, 1, 1, 0)) and dfd[28:32] == bytes((0, 0, 127, 0)):
            stream.seek(offset + 31)
            stream.write(b"\x03")  # KHR_DF_CHANNEL_UASTC_RGBA


def verify_linear_uastc_tint_mask(path: str | Path, *, gltf_data: bool = False) -> dict:
    """Validate the KTX2 header, RGBA data format descriptor and mip index.

    This checks the container contract without invoking an external decoder.
    Model 166 is LDR UASTC. Neither ETC1S nor an HDR model is permitted.
    Standalone cage masks carry BT.709 primaries. For a non-color texture
    embedded via KHR_texture_basisu, require unspecified primaries instead.
    """
    data = Path(path).read_bytes()
    if len(data) < _KTX2_HEADER.size or not data.startswith(_KTX2_MAGIC):
        raise ValueError("Missing or truncated KTX2 header")
    (
        _,
        vk,
        size,
        w,
        h,
        depth,
        layers,
        faces,
        levels,
        scheme,
        offset,
        length,
        kv_offset,
        kv_length,
        sgd_offset,
        sgd_length,
    ) = _KTX2_HEADER.unpack_from(data)
    if (vk, size, depth, layers, faces) != (0, 1, 0, 0, 1) or not (w and h):
        raise ValueError("Expected one 2D Basis texture")
    if scheme != 2 or sgd_offset or sgd_length:
        raise ValueError("Expected KTX2 Zstd supercompression")
    if levels != max(w, h).bit_length():
        raise ValueError("Expected a complete mip chain")
    index_end = _KTX2_HEADER.size + _LEVEL.size * levels
    if offset < index_end or offset % 4 or length != 44 or offset + length > len(data):
        raise ValueError("Invalid KTX2 DFD range")
    dfd = data[offset : offset + length]
    if struct.unpack_from("<IIHH", dfd) != (44, 0, 2, 40):
        raise ValueError("Invalid KTX2 basic DFD")
    model, primaries, transfer, flags = dfd[12:16]
    expected = 0 if gltf_data else 1
    label = "unspecified" if gltf_data else "BT.709"
    if (model, primaries, transfer, flags) != (166, expected, 1, 0):
        raise ValueError(f"Expected straight linear LDR UASTC with {label} primaries")
    if dfd[16:28] != bytes([3, 3, 0, 0, 16]) + bytes(7):
        raise ValueError("Expected 4x4 UASTC blocks of 16 bytes")
    if struct.unpack_from("<HBBIII", dfd, 28) != (0, 127, 3, 0, 0, 0xFFFFFFFF):
        raise ValueError("Expected a 128-bit UASTC RGBA sample with four independent weights")
    metadata_end = offset + length
    if kv_length:
        if kv_offset < metadata_end or kv_offset + kv_length > len(data):
            raise ValueError("Invalid KTX2 key/value range")
        metadata_end = kv_offset + kv_length
    # KTX2 stores the smallest mip first, while the index starts at level 0.
    limit = len(data)
    for level in range(levels):
        start, compressed, raw = _LEVEL.unpack_from(data, _KTX2_HEADER.size + _LEVEL.size * level)
        blocks_x = (max(w >> level, 1) + 3) // 4
        blocks_y = (max(h >> level, 1) + 3) // 4
        if start < metadata_end or start + compressed > limit or compressed < 4:
            raise ValueError(f"Invalid KTX2 mip range at level {level}")
        if raw != 16 * blocks_x * blocks_y or data[start : start + 4] != b"\x28\xb5\x2f\xfd":
            raise ValueError(f"Invalid UASTC block size or Zstd frame at level {level}")
        limit = start
    return {
        "dimensions": [w, h],
        "levels": levels,
        "codec": "UASTC",
        "channels": "RGBA",
        "channel_id": dfd[31],
        "transfer": "linear",
        "primaries": "unspecified" if gltf_data else "BT709",
        "supercompression": "Zstd",
        "dfd_model_id": model,
        "dfd_primaries_id": primaries,
        "dfd_transfer_id": transfer,
    }


def encode_linear_uastc_tint_mask(rgba_array, out_ktx2: str | Path) -> dict:
    """Encode linear HxWx4 bytes or [0, 1] floats with local KTX-Software.

    Alpha is a fourth weight. Never premultiply or color-convert the input.
    Only replace the destination once the new file passes verification.
    """
    from PIL import Image

    rgba = np.asarray(rgba_array)
    if rgba.ndim != 3 or rgba.shape[2] != 4 or not rgba.size:
        raise ValueError("Expected a nonempty HxWx4 RGBA tint mask")
    if rgba.dtype.kind == "f":
        if not np.isfinite(rgba).all() or rgba.min() < 0 or rgba.max() > 1:
            raise ValueError("Floating point weights must be finite and in [0, 1]")
        rgba = np.rint(rgba * 255)
    elif rgba.dtype.kind not in "ui" or rgba.min() < 0 or rgba.max() > 255:
        raise ValueError("Integer weights must be in [0, 255]")
    out = Path(out_ktx2)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".tint-") as folder:
        png, encoded = Path(folder) / "mask.png", Path(folder) / "mask.ktx2"
        Image.fromarray(rgba.astype(np.uint8, copy=False)).save(png)
        run_toktx(
            encoded,
            png,
            codec="uastc",
            uastc_quality=2,
            zcmp=18,
            genmipmap=True,
            oetf="linear",
            primaries="bt709",
            threads=1,
            extra_args=("--2d",),
            capture_output=False,
        )
        if np.all(rgba[..., 3] == 255):
            _declare_opaque_alpha(encoded)
        info = verify_linear_uastc_tint_mask(encoded)
        if info["dimensions"] != [rgba.shape[1], rgba.shape[0]]:
            raise ValueError("Encoded tint mask dimensions differ from input")
        encoded.replace(out)
    return info
