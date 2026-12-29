"""Small, uncompressed glTF 2.0 reader/writer shared by the rig tools.

Matrices are mathematical row/column arrays internally. glTF stores MAT4
accessors and node matrices in column-major order. Binary payloads are kept
separate from JSON so image bytes and unknown extension data survive a bake.
"""

from __future__ import annotations

import base64
import json
import struct
from pathlib import Path
from urllib.parse import unquote, unquote_to_bytes, urlsplit

import numpy as np

DTYPES = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963


def _uri(folder: Path, uri: str) -> bytes:
    if uri.startswith("data:"):
        head, data = uri.split(",", 1)
        return base64.b64decode(data, validate=True) if head.endswith(";base64") else unquote_to_bytes(data)
    parsed = urlsplit(uri)
    if parsed.scheme or parsed.netloc:
        raise ValueError("Only local glTF resources are supported")
    return (folder / unquote(parsed.path)).read_bytes()


def _chunks(raw: bytes):
    magic, version, size = struct.unpack_from("<4sII", raw)
    if (magic, version, size) != (b"glTF", 2, len(raw)):
        raise ValueError("Invalid GLB 2.0 header or length")
    offset = 12
    while offset < size:
        length, kind = struct.unpack_from("<I4s", raw, offset)
        offset += 8
        if length % 4 or offset + length > size:
            raise ValueError("Invalid GLB chunk length")
        yield kind, raw[offset : offset + length]
        offset += length


def read_glb_chunks(source: bytes | str | Path) -> tuple[dict, bytes]:
    """Read and validate GLB 2.0 JSON metadata and BIN payload without decoding views."""
    raw = source if isinstance(source, (bytes, bytearray, memoryview)) else Path(source).read_bytes()
    raw_bytes = bytes(raw)
    chunks = list(_chunks(raw_bytes))
    if not chunks or chunks[0][0] != b"JSON":
        raise ValueError("Missing GLB JSON chunk")
    data = json.loads(chunks[0][1])
    if data.get("asset", {}).get("version") != "2.0":
        raise ValueError("Expected glTF 2.0")
    binary = dict(chunks).get(b"BIN\0", b"")
    return data, binary


def write_glb_chunks(path: str | Path, data: dict, binary: bytes = b"") -> None:
    """Write GLB 2.0 JSON and BIN chunks verbatim, preserving Meshopt/extension buffer metadata."""
    raw_json = json.dumps(data, allow_nan=False, separators=(",", ":")).encode("utf-8")
    raw_json += b" " * (-len(raw_json) % 4)
    bin_bytes = bytes(binary)
    if bin_bytes:
        bin_padded = bin_bytes + b"\0" * (-len(bin_bytes) % 4)
        total = 12 + 8 + len(raw_json) + 8 + len(bin_padded)
        payload = (
            struct.pack("<4sII", b"glTF", 2, total)
            + struct.pack("<I4s", len(raw_json), b"JSON")
            + raw_json
            + struct.pack("<I4s", len(bin_padded), b"BIN\0")
            + bin_padded
        )
    else:
        total = 12 + 8 + len(raw_json)
        payload = (
            struct.pack("<4sII", b"glTF", 2, total)
            + struct.pack("<I4s", len(raw_json), b"JSON")
            + raw_json
        )
    Path(path).write_bytes(payload)


class Document:
    """A glTF document with a single local BIN, including sparse morph IO."""

    def __init__(self, data=None, binary=b""):
        self.data = (
            data
            if data is not None
            else {
                "asset": {"version": "2.0", "generator": "foundry-3d / avatar-rig-kit"},
                "scene": 0,
                "scenes": [{"nodes": []}],
                "nodes": [],
                "meshes": [],
                "skins": [],
            }
        )
        self.binary = bytearray(binary)
        self.views = self.data.setdefault("bufferViews", [])
        self.accessors = self.data.setdefault("accessors", [])

    @classmethod
    def read(cls, path):
        path = Path(path)
        raw = path.read_bytes()
        binary = b""
        if raw.startswith(b"glTF"):
            chunks = list(_chunks(raw))
            if not chunks or chunks[0][0] != b"JSON":
                raise ValueError("Missing GLB JSON chunk")
            data = json.loads(chunks[0][1])
            binary = dict(chunks).get(b"BIN\0", b"")
        else:
            data = json.loads(raw)
        if data["asset"]["version"] != "2.0":
            raise ValueError("Expected glTF 2.0")
        if {"EXT_meshopt_compression", "KHR_draco_mesh_compression"} & set(data.get("extensionsUsed", [])):
            raise ValueError("Normalize the uncompressed asset before mesh packing")
        result = cls(data)
        starts = []
        for buf in data.get("buffers", []):
            content = _uri(path.parent, buf["uri"]) if "uri" in buf else binary
            if len(content) < buf["byteLength"]:
                raise ValueError("Truncated glTF buffer")
            result.align()
            starts.append(len(result.binary))
            result.binary.extend(content[: buf["byteLength"]])
        for view in result.views:
            buffer = view["buffer"]
            start = view.get("byteOffset", 0)
            if start < 0 or start + view["byteLength"] > data["buffers"][buffer]["byteLength"]:
                raise ValueError("bufferView outside buffer")
            view.update(buffer=0, byteOffset=start + starts[buffer])
        for img in data.get("images", []):
            if "uri" in img:
                uri = img.pop("uri")
                payload = _uri(path.parent, uri)
                if "mimeType" not in img:
                    if payload.startswith(b"\x89PNG"):
                        img["mimeType"] = "image/png"
                    elif payload.startswith(b"\xff\xd8"):
                        img["mimeType"] = "image/jpeg"
                    else:
                        raise ValueError("Unknown image format, provide mimeType")
                img["bufferView"] = result.view(payload)
        return result

    def align(self):
        self.binary.extend(b"\0" * (-len(self.binary) % 4))

    def view(self, payload, target=None):
        self.align()
        view = {"buffer": 0, "byteOffset": len(self.binary), "byteLength": len(payload)}
        if target is not None:
            view["target"] = target
        self.views.append(view)
        self.binary.extend(payload)
        return len(self.views) - 1

    def add(self, values, kind, component=5126, *, target=None, bounds=False, sparse=False):
        """Append an aligned accessor. Sparse targets have an implicit zero basis."""
        a = np.asarray(values, dtype=DTYPES[component])
        if a.size == 0 or not np.isfinite(a).all():
            raise ValueError("Accessor must be nonempty and finite")
        if kind == "MAT4":
            a = a.reshape(-1, 4, 4).transpose(0, 2, 1)
        a = a.reshape(-1, WIDTHS[kind])
        acc = {"type": kind, "componentType": component, "count": len(a)}
        if bounds:
            acc.update(min=a.min(axis=0).tolist(), max=a.max(axis=0).tolist())
        if sparse:
            ids = np.flatnonzero(np.any(a != 0, axis=1))
            if not len(ids):
                raise ValueError("Empty morph target")
            ctype = 5123 if len(a) <= 65536 else 5125
            acc["sparse"] = {
                "count": len(ids),
                "indices": {
                    "bufferView": self.view(ids.astype(DTYPES[ctype]).tobytes()),
                    "componentType": ctype,
                },
                "values": {"bufferView": self.view(a[ids].tobytes())},
            }
        else:
            acc["bufferView"] = self.view(a.tobytes(), target)
        self.accessors.append(acc)
        return len(self.accessors) - 1

    def _rows(self, ref, count, width, component):
        view = self.views[ref["bufferView"]]
        dtype = np.dtype(DTYPES[component])
        offset = ref.get("byteOffset", 0)
        row = dtype.itemsize * width
        stride = view.get("byteStride", row)
        if (
            count < 1
            or offset < 0
            or stride < row
            or offset + (count - 1) * stride + row > view["byteLength"]
        ):
            raise ValueError("Accessor outside bufferView")
        return np.ndarray(
            (count, width),
            dtype,
            buffer=self.binary,
            offset=view.get("byteOffset", 0) + offset,
            strides=(stride, dtype.itemsize),
        ).copy()

    def array(self, index):
        if index < 0:
            raise ValueError("Invalid accessor index")
        acc = self.accessors[index]
        n, w, c = acc["count"], WIDTHS[acc["type"]], acc["componentType"]
        if "bufferView" in acc:
            a = self._rows(acc, n, w, c)
        else:
            a = np.zeros((n, w), dtype=DTYPES[c])
        if "sparse" in acc:
            sp = acc["sparse"]
            idx = sp["indices"]
            if sp["count"] > n or idx["componentType"] not in (5121, 5123, 5125):
                raise ValueError("Invalid sparse accessor count or index type")
            ids = self._rows(idx, sp["count"], 1, idx["componentType"]).ravel()
            if ids[-1] >= n or np.any(ids[1:] <= ids[:-1]):
                raise ValueError("Sparse indices must be in bounds and strictly increasing")
            a[ids] = self._rows(sp["values"], sp["count"], w, c)
        if acc.get("normalized"):
            a = np.maximum(a.astype(float) / np.iinfo(a.dtype).max, -1.0)
        if acc["type"] == "MAT4":
            return a.reshape(-1, 4, 4).transpose(0, 2, 1)
        return a.ravel() if w == 1 else a

    def write(self, path):
        """Write a self-contained GLB or a glTF with an embedded binary buffer."""
        path = Path(path)
        buf = {"byteLength": len(self.binary)}
        self.data["buffers"] = [buf]
        if path.suffix.lower() == ".gltf":
            buf["uri"] = "data:application/octet-stream;base64," + base64.b64encode(self.binary).decode(
                "ascii"
            )
            path.write_text(json.dumps(self.data, allow_nan=False, separators=(",", ":")), encoding="utf8")
            return
        raw = json.dumps(self.data, allow_nan=False, separators=(",", ":")).encode("utf8")
        raw += b" " * (-len(raw) % 4)
        binary = bytes(self.binary) + b"\0" * (-len(self.binary) % 4)
        header = struct.pack("<4sII", b"glTF", 2, 28 + len(raw) + len(binary))
        path.write_bytes(
            header
            + struct.pack("<I4s", len(raw), b"JSON")
            + raw
            + struct.pack("<I4s", len(binary), b"BIN\0")
            + binary
        )

    def compact(self):
        """Drop replaced joint, weight and bind data without invalidating shared views.

        Skip compaction for unknown extensions. They may reference binary data
        or accessor indices not covered by the core glTF schema.
        """
        known = {
            "VRMC_vrm",
            "VRMC_node_constraint",
            "VRMC_springBone",
            "KHR_materials_unlit",
            "KHR_texture_transform",
        }
        if set(self.data.get("extensionsUsed", [])) - known:
            return
        refs = []
        for mesh in self.data.get("meshes", []):
            for prim in mesh["primitives"]:
                if "indices" in prim:
                    refs.append((prim, "indices"))
                for attrs in [prim["attributes"], *prim.get("targets", [])]:
                    refs.extend((attrs, key) for key in attrs)
        for skin in self.data.get("skins", []):
            if "inverseBindMatrices" in skin:
                refs.append((skin, "inverseBindMatrices"))
        for animation in self.data.get("animations", []):
            for sampler in animation["samplers"]:
                refs.extend(((sampler, "input"), (sampler, "output")))
        keep = sorted({obj[key] for obj, key in refs})
        indices = {old: new for new, old in enumerate(keep)}
        updates = [(obj, key, indices[obj[key]]) for obj, key in refs]
        for obj, key, index in updates:
            obj[key] = index
        self.accessors[:] = [self.accessors[i] for i in keep]
        view_refs = [a for a in self.accessors if "bufferView" in a]
        for acc in self.accessors:
            if "sparse" in acc:
                view_refs.extend([acc["sparse"]["indices"], acc["sparse"]["values"]])
        view_refs.extend(i for i in self.data.get("images", []) if "bufferView" in i)
        binary = self.binary
        self.binary = bytearray()
        views = []
        shifts = {}
        for index in sorted({v["bufferView"] for v in view_refs}):
            view = self.views[index]
            start = view.get("byteOffset", 0)
            self.align()
            shifts[index] = len(views)
            views.append({**view, "byteOffset": len(self.binary)})
            self.binary.extend(binary[start : start + view["byteLength"]])
        for ref in view_refs:
            ref["bufferView"] = shifts[ref["bufferView"]]
        self.views[:] = views


def local_matrix(node):
    if "matrix" in node:
        return np.asarray(node["matrix"], float).reshape(4, 4).T
    x, y, z, w = node.get("rotation", (0, 0, 0, 1))
    matrix = np.eye(4)
    matrix[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    matrix[:3, :3] *= node.get("scale", (1, 1, 1))
    matrix[:3, 3] = node.get("translation", (0, 0, 0))
    return matrix


def hierarchy(nodes):
    """Compute glTF world matrices for arbitrary node order, with cycle checks."""
    parent = {}
    for index, node in enumerate(nodes):
        for child in node.get("children", []):
            if child in parent or not 0 <= child < len(nodes):
                raise ValueError("Invalid child or multiple parents in node graph")
            parent[child] = index
    matrices = np.empty((len(nodes), 4, 4))
    visiting, done = set(), set()

    def visit(i):
        if i in visiting:
            raise ValueError("Cycle in node graph")
        if i not in done:
            visiting.add(i)
            m = local_matrix(nodes[i])
            matrices[i] = visit(parent[i]) @ m if i in parent else m
            done.add(i)
            visiting.remove(i)
        return matrices[i]

    for index in range(len(nodes)):
        visit(index)
    if not np.isfinite(matrices).all():
        raise ValueError("Invalid node transform")
    return parent, matrices
