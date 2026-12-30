"""Static protagonist traits. F3DT v1 IO and offline collision validation.

Indices address the final primitive, including UV and hard-edge splits.
Deltas and the joint/socket offsets are additive, in glTF bind-space metres.
The binary payload begins after the padded JSON. No Python pickles, absolute
paths or Blender vertex identifiers are stored in this format.
"""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass, field
from itertools import combinations, product
from pathlib import Path

import numpy as np

from ._face3d import ARKIT_NAMES
from ._wearable_geometry import TriangleIndex, bvh_type, dot, triangles, vertices
from .cage_baker import _closest_weights

BODY_TRAITS = ("muscle", "weight", "shoulderVolume", "hipVolume", "chestBuild", "agePosture")
FACE_TRAITS = (
    "jawWidth",
    "chinLength",
    "cheekFullness",
    "noseBridge",
    "noseWidth",
    "browHeight",
    "eyeTilt",
    "lipFullness",
)
TRAIT_NAMES = BODY_TRAITS + FACE_TRAITS
MODULAR_BODY_TRAITS = ("build", "age")
MODULAR_FACE_TRAITS = (
    "faceArchetype_angular",
    "faceArchetype_soft",
    "faceArchetype_sculpted",
    "faceArchetype_heroic",
    "faceArchetype_delicate",
    "eyeBrow_arched",
    "eyeBrow_hooded",
    "eyeBrow_defined",
    "nose_aquiline",
    "nose_button",
    "nose_broad",
    "jawChin_square",
    "jawChin_tapered",
    "jawChin_strong",
    "lip_full",
    "lip_defined",
    "lip_subtle",
)
MODULAR_TRAIT_NAMES = MODULAR_BODY_TRAITS + MODULAR_FACE_TRAITS
JOINTS = ("leftEye", "rightEye", "jaw")
SOCKETS = ("Socket_Head", "Socket_HeadTop", "Socket_Forehead", "Socket_EyeBridge")
ALL_SOCKETS = (
    "Socket_Head",
    "Socket_HeadTop",
    "Socket_Forehead",
    "Socket_EyeBridge",
    "Socket_Chest",
    "Socket_Back",
    "Socket_Waist",
)
MESHES = ("Body", "Head")
PREFIX = struct.Struct("<4sIII")
ASSET_ID = "protagonist-human"
ASSET_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")


def _validate_asset_id(asset_id: str) -> str:
    if not isinstance(asset_id, str) or not ASSET_ID_RE.match(asset_id):
        raise ValueError(f"Invalid asset_id {asset_id!r}; expected ^[a-z0-9][a-z0-9-]*$")
    return asset_id


def _select_trait_order(names) -> tuple[str, ...]:
    key_set = set(names)
    if key_set == set(TRAIT_NAMES):
        return TRAIT_NAMES
    if key_set == set(MODULAR_TRAIT_NAMES):
        return MODULAR_TRAIT_NAMES
    raise ValueError(
        f"Expected either the 14 legacy traits or the 19 modular traits (got {len(key_set)})"
    )


@dataclass
class Trait:
    """Dense authoring arrays. Zero displacements are omitted on the wire."""

    meshes: dict[str, np.ndarray]
    joint_deltas: dict = field(default_factory=dict)
    socket_deltas: dict = field(default_factory=dict)


@dataclass
class TraitBasis:
    tier: str
    traits: dict[str, Trait]
    asset_id: str = ASSET_ID

    def __post_init__(self):
        _validate_asset_id(self.asset_id)

    def apply(self, mesh, neutral, values):
        """Evaluate at commit time in canonical order using float32 positions."""
        out = vertices(neutral, mesh, np.float32).copy()
        trait_order = _select_trait_order(self.traits)
        if mesh not in MESHES or set(values) - set(trait_order):
            raise ValueError("Unknown mesh or trait")
        for name in trait_order:
            value = float(values.get(name, 0))
            if not -1 <= value <= 1:
                raise ValueError(f"{name} must be in [-1, 1]")
            delta = self.traits[name].meshes.get(mesh)
            if delta is not None and value:
                if out.shape != delta.shape:
                    raise ValueError("Basis does not match the target primitive")
                out += delta * value
        return out


def _offsets(values, names, *, complete=False):
    if not isinstance(values, dict) or set(values) - set(names) or (complete and set(values) != set(names)):
        raise ValueError(f"Expected offsets for {names}")
    result = {}
    for name in names:
        v = np.asarray(values.get(name, [0, 0, 0]))
        if v.shape != (3,) or v.dtype.kind not in "fiu" or not np.isfinite(v).all():
            raise ValueError(f"Invalid XYZ offset for {name}")
        result[name] = v.astype(float).tolist()
    return result


def _scope(name):
    return "body" if name in BODY_TRAITS or name in MODULAR_BODY_TRAITS else "face"


def _check_meshes(name, meshes):
    if not isinstance(meshes, dict) or not meshes or set(meshes) - set(MESHES):
        raise ValueError(f"Invalid mesh table for {name}")
    if name == "age":
        # Modular age may sculpt Body, Head, or both Body and Head.
        return
    required = "Body" if name in BODY_TRAITS or name in MODULAR_BODY_TRAITS else "Head"
    if required not in meshes:
        raise ValueError(f"Invalid mesh table for {name}")


def _socket_offsets(values, *, complete=False):
    if complete:
        if isinstance(values, dict) and set(values) == set(SOCKETS):
            return _offsets(values, SOCKETS, complete=True)
        if isinstance(values, dict) and set(values) == set(ALL_SOCKETS):
            return _offsets(values, ALL_SOCKETS, complete=True)
        raise ValueError(f"Expected offsets for {SOCKETS} or {ALL_SOCKETS}")
    return _offsets(values, ALL_SOCKETS, complete=False)


def encode_trait_basis(basis: TraitBasis) -> bytes:
    """Pack little-endian int16 XYZ triplets with one scale per trait and mesh."""
    _validate_asset_id(basis.asset_id)
    if basis.tier not in ("desktop", "mobile"):
        raise ValueError("Expected a desktop or mobile basis")
    trait_order = _select_trait_order(basis.traits)
    is_modular = trait_order == MODULAR_TRAIT_NAMES
    torso_sockets = set(ALL_SOCKETS) - set(SOCKETS)
    uses_all_sockets = is_modular or any(
        bool(set(trait.socket_deltas) & torso_sockets) for trait in basis.traits.values()
    )
    socket_names = ALL_SOCKETS if uses_all_sockets else SOCKETS
    payload = bytearray()
    counts, records = {}, []

    def append(data):
        offset = len(payload)
        payload.extend(data.tobytes())
        payload.extend(bytes(-len(payload) % 4))
        return offset

    for name in trait_order:
        trait = basis.traits[name]
        _check_meshes(name, trait.meshes)
        meshes = {}
        for mesh in MESHES:
            if mesh not in trait.meshes:
                continue
            displacement = vertices(trait.meshes[mesh], mesh)
            if counts.setdefault(mesh, len(displacement)) != len(displacement):
                raise ValueError(f"Inconsistent {mesh} vertex count")
            scale = float(np.max(np.abs(displacement)))
            if not 0 < scale <= np.finfo(np.float32).max:
                raise ValueError(f"Empty or out-of-range trait {name}.{mesh}")
            quantized = np.rint((displacement / scale) * 32767).astype("<i2")
            ids = np.flatnonzero(quantized.any(axis=1)).astype("<u4")
            meshes[mesh] = {
                "scale": scale,
                "count": len(ids),
                "indicesByteOffset": append(ids),
                "deltasByteOffset": append(quantized[ids]),
            }
        records.append(
            {
                "name": name,
                "scope": _scope(name),
                "meshes": meshes,
                "jointDeltas": _offsets(trait.joint_deltas, JOINTS),
                "socketDeltas": _offsets(trait.socket_deltas, socket_names),
            }
        )
    header = {
        "version": 1,
        "assetId": basis.asset_id,
        "tier": basis.tier,
        "quantization": "int16_scale",
        "meshes": {k: {"vertexCount": counts[k]} for k in MESHES},
        "traits": records,
    }
    raw = json.dumps(header, separators=(",", ":"), allow_nan=False).encode("utf-8")
    raw += b" " * (-len(raw) % 4)
    return PREFIX.pack(b"F3DT", 1, len(raw), 0) + raw + payload


def write_trait_basis(path: str | Path, basis: TraitBasis) -> None:
    Path(path).write_bytes(encode_trait_basis(basis))


def _positive(value):
    if type(value) is not int or not 0 < value <= 0xFFFFFFFF:
        raise ValueError("Expected a positive uint32 count")
    return value


def _json_object(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate key in F3DT header")
    return dict(pairs)


def read_trait_basis(source: str | Path | bytes, *, expected_counts=None) -> TraitBasis:
    """Decode and validate before scattering. Reject aliased or truncated streams."""
    data = source if isinstance(source, (bytes, bytearray, memoryview)) else Path(source).read_bytes()
    if len(data) < PREFIX.size:
        raise ValueError("Truncated F3DT prefix")
    magic, version, length, reserved = PREFIX.unpack_from(data)
    start = PREFIX.size + length
    if (magic, version, reserved) != (b"F3DT", 1, 0) or not length or length % 4 or start > len(data):
        raise ValueError("Invalid F3DT prefix")
    raw = bytes(data[PREFIX.size : start])
    if not raw.rstrip(b" ").endswith(b"}") or raw.endswith(b"    "):
        raise ValueError("Invalid JSON padding")
    header = json.loads(raw.decode("utf-8"), object_pairs_hook=_json_object)
    payload = memoryview(data)[start:]
    asset_id = header.get("assetId") if isinstance(header, dict) else None
    if (
        not isinstance(header, dict)
        or type(header.get("version")) is not int
        or header["version"] != 1
        or not isinstance(asset_id, str)
        or not ASSET_ID_RE.match(asset_id)
        or header.get("tier") not in ("desktop", "mobile")
        or header.get("quantization") != "int16_scale"
    ):
        raise ValueError("Unsupported F3DT header")
    meta, entries = header.get("meshes"), header.get("traits")
    if (
        not isinstance(meta, dict)
        or set(meta) != set(MESHES)
        or not all(isinstance(m, dict) for m in meta.values())
    ):
        raise ValueError("Invalid F3DT mesh metadata")
    counts = {k: _positive(v.get("vertexCount")) for k, v in meta.items()}
    if expected_counts is not None and counts != expected_counts:
        raise ValueError("F3DT vertex counts differ from the supplied geometry")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Expected either the 14 legacy traits or the 19 modular traits")
    entry_names = [r.get("name") for r in entries if isinstance(r, dict)]
    if len(entry_names) != len(entries):
        raise ValueError("Invalid trait record in F3DT header")
    if tuple(entry_names) == TRAIT_NAMES:
        expected_order = TRAIT_NAMES
    elif tuple(entry_names) == MODULAR_TRAIT_NAMES:
        expected_order = MODULAR_TRAIT_NAMES
    else:
        raise ValueError("Expected the 14 legacy traits or 19 modular traits in canonical order")
    spans = []
    staged = {}
    expected_socket_keys = None

    def stream(offset, dtype, size):
        if type(offset) is not int or offset < 0 or offset % 4:
            raise ValueError("Unaligned payload offset")
        end = offset + np.dtype(dtype).itemsize * size
        padded = end + (-end % 4)
        if padded > len(payload) or any(payload[end:padded]):
            raise ValueError("Truncated stream or invalid padding")
        spans.append((offset, padded))
        return np.frombuffer(payload, dtype=dtype, count=size, offset=offset)

    for name, record in zip(expected_order, entries, strict=True):
        if not isinstance(record, dict) or record.get("name") != name or record.get("scope") != _scope(name):
            raise ValueError(f"Expected canonical trait {name} in order")
        _check_meshes(name, record.get("meshes"))
        meshes = {}
        for key, ref in record["meshes"].items():
            if not isinstance(ref, dict) or not ref:
                raise ValueError("Invalid mesh reference")
            n, scale = _positive(ref.get("count")), ref.get("scale")
            if (
                n > counts[key]
                or type(scale) not in (int, float)
                or not 0 < scale <= float(np.finfo(np.float32).max)
            ):
                raise ValueError("Invalid displacement count or scale")
            ids = stream(ref.get("indicesByteOffset"), "<u4", n)
            q = stream(ref.get("deltasByteOffset"), "<i2", n * 3).reshape(n, 3)
            if ids[-1] >= counts[key] or np.any(ids[1:] <= ids[:-1]) or np.any(q == -32768):
                raise ValueError("Invalid sparse index order, range or signed quantization")
            meshes[key] = (ids, q, scale)
        sockets = _socket_offsets(record.get("socketDeltas"), complete=True)
        if expected_socket_keys is None:
            expected_socket_keys = set(sockets)
        elif set(sockets) != expected_socket_keys:
            raise ValueError("Inconsistent socketDelta key sets across traits")
        staged[name] = (
            meshes,
            _offsets(record.get("jointDeltas"), JOINTS, complete=True),
            sockets,
        )
    end = 0
    for a, b in sorted(spans):
        if a != end:
            raise ValueError("Overlapping or unreferenced payload bytes")
        end = b
    if end != len(payload):
        raise ValueError("Unexpected trailing data")
    # Bound dense expansion even for a corrupt sparse asset with a huge count.
    if sum(counts[k] for streams, _, _ in staged.values() for k in streams) * 12 > 512 * 2**20:
        raise ValueError("Dense basis exceeds 512 MiB")
    result = {}
    for name, (streams, joints, sockets) in staged.items():
        arrays = {}
        for key, (ids, q, scale) in streams.items():
            arrays[key] = np.zeros((counts[key], 3), np.float32)
            arrays[key][ids] = q * (scale / 32767.0)
        result[name] = Trait(arrays, joints, sockets)
    return TraitBasis(header["tier"], result, asset_id=asset_id)


def assert_welded_seam(basis, body, head, seam_pairs):
    """Equal neutral positions and coefficients imply equality for every blend."""
    pairs = np.asarray(seam_pairs)
    if pairs.ndim != 2 or not len(pairs) or pairs.shape[1] != 2 or pairs.dtype.kind not in "iu":
        raise ValueError("Expected pairs of Body and Head vertex indices")
    if pairs.min() < 0 or np.any(pairs.max(axis=0) >= [len(body), len(head)]):
        raise ValueError("Out-of-range seam index")
    i, j = pairs.T
    if not np.array_equal(body[i], head[j]):
        raise ValueError("Unwelded neutral neck")
    for name, trait in basis.traits.items():
        b = trait.meshes["Body"][i] if "Body" in trait.meshes else np.zeros((len(i), 3))
        h = trait.meshes["Head"][j] if "Head" in trait.meshes else np.zeros((len(j), 3))
        if not np.array_equal(b, h):
            raise ValueError(f"Neck seam tears under {name}")


def sphere_clearance(tris, center, radius):
    """Minimum sphere SDF on each triangle, including edges and face interiors."""
    t = np.asarray(tris, float)
    p = np.asarray(center, float)
    if t.ndim != 3 or t.shape[1:] != (3, 3) or not len(t) or p.shape != (3,):
        raise ValueError("Expected triangles and a sphere centre")
    if not np.isfinite(t).all() or not np.isfinite(p).all() or not np.isfinite(radius) or radius <= 0:
        raise ValueError("Nonfinite geometry or invalid sphere")
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    if np.any(dot(normal, normal) <= 1e-28):
        raise ValueError("Degenerate clearance triangle")
    weights = _closest_weights(np.broadcast_to(p, (len(t), 3)), t)
    return np.linalg.norm(np.einsum("ij,ijk->ik", weights, t) - p, axis=1) - radius


def dental_clearance(lip_triangles, teeth, midline, curvature):
    """Conservative signed separation across the curved dental arch.

    z + k*(x-midline)^2 is convex. Its maximum over each tooth occurs at
    a vertex. Its minimum over a lip triangle occurs on a projected edge.
    Divide by a gradient bound to return a lower bound on the gap in metres.
    """
    t = np.asarray(lip_triangles, float)
    points = vertices(teeth, "teeth")
    if t.ndim != 3 or t.shape[1:] != (3, 3) or not len(t) or not np.isfinite(t).all():
        raise ValueError("Invalid lip triangles")
    if curvature < 0 or not np.isfinite([midline, curvature]).all():
        raise ValueError("Invalid dental arch")
    x, z = t[:, :, 0] - midline, t[:, :, 2]
    dx, dz = np.roll(x, -1, 1) - x, np.roll(z, -1, 1) - z
    k = curvature
    h = 2 * k * dx**2
    u = np.clip(np.divide(-dz - 2 * k * x * dx, h, out=np.zeros_like(x), where=h > 0), 0, 1)
    lip = np.minimum(z + k * x * x, z + dz * u + k * (x + dx * u) ** 2).min(axis=1)
    tx = points[:, 0] - midline
    tooth = (points[:, 2] + k * tx**2).max()
    slope = 2 * k * max(np.abs(x).max(), np.abs(tx).max())
    return (lip - tooth) / np.hypot(1, slope)


def _intersecting(a, b):
    """Separating-axis test, including coplanar overlaps."""
    ea = np.roll(a, -1, axis=1) - a
    eb = np.roll(b, -1, axis=1) - b
    na = np.cross(ea[:, 0], ea[:, 1])
    nb = np.cross(eb[:, 0], eb[:, 1])
    hit = np.ones(len(a), bool)
    axes = [na, nb]
    for j in range(3):
        axes.extend((np.cross(na, ea[:, j]), np.cross(nb, eb[:, j])))
        axes.extend(np.cross(ea[:, j], eb[:, k]) for k in range(3))
    for axis in axes:
        da = np.einsum("ijk,ik->ij", a, axis)
        db = np.einsum("ijk,ik->ij", b, axis)
        eps = 1e-10 * np.linalg.norm(axis, axis=1)
        hit &= (da.min(1) <= db.max(1) + eps) & (db.min(1) <= da.max(1) + eps)
    return hit


def self_intersections(points, faces, *, backend="auto"):
    """Return non-adjacent intersecting triangle pairs on a welded mesh."""
    v = vertices(points, "points")
    f = triangles(faces, "faces", len(v))
    cls = bvh_type(backend)
    if cls:
        tree = cls.FromPolygons(v.tolist(), f.tolist(), all_triangles=True)
        candidates = np.asarray(tree.overlap(tree), dtype=np.intp).reshape(-1, 2)
        pairs = [candidates.T]
    else:
        t = v[f]
        index = TriangleIndex(t)
        pairs = index.pairs(index.lo, index.hi)
    result = []
    for i, j in pairs:
        keep = (i < j) & ~(f[i, :, None] == f[j, None, :]).any(axis=(1, 2))
        i, j = i[keep], j[keep]
        if len(i):
            hit = _intersecting(v[f[i]], v[f[j]])
            result.extend(zip(i[hit].tolist(), j[hit].tolist()))
    return sorted(result)


@dataclass(frozen=True)
class Eye:
    """Indices of the globe and the triangles lining its socket."""

    center: tuple[float, float, float]
    globe: np.ndarray
    lid_faces: np.ndarray


def _indices(values, size, label):
    """Reject empty or negative selections before NumPy can wrap them."""
    ids = np.asarray(values)
    if ids.ndim == 1 and ids.dtype.kind == "b" and len(ids) == size:
        ids = np.flatnonzero(ids)
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids) or ids.min() < 0 or ids.max() >= size:
        raise ValueError(f"Invalid {label} selection")
    return ids


def blender_head_groups(head, neutral):
    """Transfer the canonical Blender Head groups into exported primitive order.

    Use the original, unposed object in the world-aligned quad source. The
    export keeps float32 rest positions exactly, including at UV splits. Never
    guess the nearest vertex across a lip seal or a closed eyelid.
    """
    points = vertices(neutral, "Head", np.float32)
    source = {}
    for vertex in head.data.vertices:
        x, y, z = vertex.co
        key = (x, z, -y)
        if key in source:
            raise ValueError("Ambiguous coincident points in the quad source")
        source[key] = vertex
    groups = {g.index: [] for g in head.vertex_groups}
    seen = set()
    for i, p in enumerate(points):
        key = tuple(p)
        if key not in source:
            raise ValueError("Head does not match the canonical Blender rest positions")
        seen.add(key)
        for member in source[key].groups:
            if member.weight > 0:
                groups[member.group].append(i)
    if len(seen) != len(source):
        raise ValueError("Incomplete Head export")
    return {g.name: np.asarray(groups[g.index], dtype=np.intp) for g in head.vertex_groups}


def canonical_face_selections(neutral, faces, landmarks, groups):
    """Recover the canonical SDF regions from named groups, without face IDs.

    Pass the result as keyword arguments to validate_extremes. Start at the
    open lid margins and walk the six concentric bands of the quad source,
    crossing UV splits but staying on the skin. The weld is verified against
    every morph and trait by validate_extremes before collision testing.
    """
    v = vertices(neutral, "Head")
    _, first, inverse = np.unique(v, axis=0, return_index=True, return_inverse=True)
    weld = first[inverse.ravel()]
    f = weld[triangles(faces, "Head", len(v))]

    def group(name):
        return weld[_indices(groups.get(name), len(v), name)]

    skin = np.isin(f, group("SkinShell")).all(axis=1)
    eyes = {}
    for side in ("Left", "Right"):
        name = side.lower() + "Eye"
        region = np.zeros(len(v), dtype=bool)
        region[group("UpperLid" + side)] = True
        region[group("LowerLid" + side)] = True
        for _ in range(6):
            lids = skin & region[f].any(axis=1)
            region[f[lids]] = True
        eyes[name] = Eye(landmarks["joints"][name], group("Globe" + side), np.flatnonzero(lids))
    return {
        "eyes": eyes,
        "lip_faces": np.flatnonzero(skin & np.isin(f, group("Vermilion")).any(axis=1)),
        "teeth": np.concatenate((group("MaxillaryArch"), group("MandibularArch"))),
        "midline": landmarks["joints"]["head"][0],
        "weld": weld,
    }


def expression_extremes(morphs):
    """All channels, bilateral pairs and the full five-control stress grid.

    Opposing smile and funnel displacements can invert a corner of the oral
    cavity while each isolated channel still clears the lips and teeth.
    Evaluate every subset at full strength, including all five together.
    """
    if set(morphs) != set(ARKIT_NAMES):
        raise ValueError("Expected the complete ARKit-52 set")
    result = {"neutral": np.zeros_like(morphs["jawOpen"])}
    result.update((name, np.asarray(morphs[name])) for name in ARKIT_NAMES)
    for name in ("eyeBlink", "mouthSmile", "browDown", "eyeWide", "mouthUpperUp", "mouthLowerDown"):
        result[name] = result[name + "Left"] + result[name + "Right"]
    controls = ("jawOpen", "mouthSmile", "eyeBlink", "mouthFunnel", "browDown")
    aliases = {
        ("jawOpen", "mouthSmile", "eyeBlink"): "openSmileBlink",
        ("eyeBlink", "mouthFunnel", "browDown"): "blinkFunnelFrown",
    }
    for count in range(2, len(controls) + 1):
        for keys in combinations(controls, count):
            result[aliases.get(keys, "+".join(keys))] = sum(result[key] for key in keys)
    return result


def validate_extremes(
    basis,
    neutral,
    faces,
    morphs,
    *,
    eyes,
    lip_faces,
    teeth,
    midline=0.0,
    arch_curvature=28.0,
    weld=None,
    backend="auto",
    margin=0.0,
    fail_fast=True,
):
    """Check every sign combination affecting Head against ARKit and composites.

    'weld' maps split vertices to representative *primitive indices*. It is
    checked against every displacement before merging. Side-only body traits
    are factored out exactly. Pass indices in final exported primitive order.
    """
    v = vertices(neutral, "Head")
    f = triangles(faces, "Head", len(v))
    if set(eyes) != {"leftEye", "rightEye"} or not np.isfinite(margin) or margin < 0:
        raise ValueError("Expected both eye envelopes and a nonnegative margin")
    eyes = {
        name: Eye(
            eye.center,
            _indices(eye.globe, len(v), f"{name} globe"),
            _indices(eye.lid_faces, len(f), f"{name} lid"),
        )
        for name, eye in eyes.items()
    }
    lip_faces = _indices(lip_faces, len(f), "lip")
    teeth = _indices(teeth, len(v), "teeth")
    parts = {name: t for name, t in basis.traits.items() if "Head" in t.meshes}
    for name, trait in basis.traits.items():
        if name not in parts and any(np.any(trait.joint_deltas.get(eye, 0)) for eye in eyes):
            raise ValueError(f"{name} moves an eye pivot without its geometry")
    poses = expression_extremes(morphs)
    arrays = [v, *(t.meshes["Head"] for t in parts.values()), *poses.values()]
    if any(a.shape != v.shape or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Invalid pose or trait arrays")
    if weld is not None:
        weld = np.asarray(weld)
        if weld.shape != (len(v),) or weld.dtype.kind not in "iu" or weld.min() < 0 or weld.max() >= len(v):
            raise ValueError("Invalid weld map")
        if any(not np.array_equal(a[weld], a) for a in arrays):
            raise ValueError("Diverging positions across a primitive split")
        f = weld[f]
    report = {
        "samples": 0,
        "expressions": len(poses),
        "traitCorners": 2 ** len(parts),
        "minEyeClearance": float("inf"),
        "minDentalClearance": float("inf"),
        "clippingCount": 0,
        "selfIntersections": 0,
        "failures": [],
    }
    for signs in product((-1, 1), repeat=len(parts)):
        values = dict(zip(parts, signs, strict=True))
        rest = basis.apply("Head", v, values)
        centers = {
            name: np.asarray(eye.center)
            + sum(sign * np.asarray(parts[k].joint_deltas.get(name, [0, 0, 0])) for k, sign in values.items())
            for name, eye in eyes.items()
        }
        for label, expression in poses.items():
            p = rest + expression
            gaps = []
            for name, eye in eyes.items():
                center = centers[name]
                radius = np.linalg.norm(p[eye.globe] - center, axis=1).max()
                gaps.append(sphere_clearance(p[f[eye.lid_faces]], center, radius).min())
            dental = dental_clearance(p[f[lip_faces]], p[teeth], midline, arch_curvature).min()
            report["minEyeClearance"] = float(min(*gaps, report["minEyeClearance"]))
            report["minDentalClearance"] = float(min(dental, report["minDentalClearance"]))
            report["samples"] += 1
            bad = sum(int(gap < margin) for gap in [*gaps, dental])
            collisions = self_intersections(p, f, backend=backend)
            report["clippingCount"] += bad
            report["selfIntersections"] += len(collisions)
            if bad or collisions:
                failure = {
                    "traits": values,
                    "expression": label,
                    "eye": float(min(gaps)),
                    "dental": float(dental),
                    "pairs": collisions[:8],
                }
                if fail_fast:
                    raise ValueError(f"Face penetration: {failure}")
                if len(report["failures"]) < 20:
                    report["failures"].append(failure)
    report["ok"] = not (report["clippingCount"] or report["selfIntersections"])
    return report


def _ramp(start, end, x):
    t = np.clip((x - start) / (end - start), 0, 1)
    return t * t * (3 - 2 * t)


def _bell(x, center, width):
    return np.exp(-0.5 * ((x - center) / width) ** 2)


def sculpt_face(head, landmarks, groups):
    """Author the eight bilateral face fields on the canonical quad head.

    'groups' maps the semantic Blender group names to arrays of vertex
    indices in the target primitive. Evaluate offsets at the actual joint
    and socket locations as well as the mesh. Internal inserts follow rigid
    motion only. The equality of opposite lid/lip edge deltas is important
    because ARKit is added *after* the neutral sculpt.
    """
    v = vertices(head, "Head")
    pivots = landmarks["joints"]
    handles = np.array([pivots[k] for k in JOINTS] + [landmarks["sockets"][k]["worldPos"] for k in SOCKETS])
    # Express artist distances relative to the eyeline, in millimetres.
    cx = pivots["head"][0]
    eye_y = 0.5 * (pivots["leftEye"][1] + pivots["rightEye"][1])
    eye_x = 500 * (pivots["leftEye"][0] - pivots["rightEye"][0])
    mouth_y = 1000 * (landmarks["face"]["mouthCenter"][1] - eye_y)
    x, y, z = ((np.vstack((v, handles)) - [cx, eye_y, 0]) * 1000).T
    a = np.abs(x)
    sign = np.sign(x)
    shell = np.zeros(len(x), bool)
    shell[groups["SkinShell"]] = True
    shell[len(v) :] = True
    front = _ramp(23, 66, z)
    eye = np.concatenate([groups["GlobeLeft"], groups["GlobeRight"]])
    result = {}

    def store(name, dx=0, dy=0, dz=0, *, eye_shift=0):
        d = np.column_stack(np.broadcast_arrays(dx, dy, dz, x)[:3]).astype(float)
        d[~shell] = 0
        d[eye, 1] = eye_shift
        d[len(v) : len(v) + 2] = [0, eye_shift, 0]
        # The anchored jaw pivot follows mandible edits, never soft tissue.
        if name not in ("jawWidth", "chinLength"):
            d[len(v) + 2] = 0
        d[np.linalg.norm(d, axis=1) < 0.002] = 0
        d *= 0.001
        result[name] = Trait(
            {"Head": d[: len(v)]},
            dict(zip(JOINTS, d[len(v) : len(v) + len(JOINTS)], strict=True)),
            dict(zip(SOCKETS, d[len(v) + len(JOINTS) :], strict=True)),
        )

    jaw = _bell(y, -75, 24) * _ramp(-121, -98, y) * _ramp(-7, -39, y) * _ramp(-42, 25, z)
    store("jawWidth", dx=sign * jaw * _ramp(21, 53, a) * 8.8)
    chin = _ramp(-67, -94, y) * _ramp(-121, -106, y) * _ramp(23, 66, z) * _ramp(56, 18, a)
    store("chinLength", dy=-7.5 * chin, dz=1.6 * chin)
    cheek = _bell(a, 42, 16) * _bell(y, -37, 15) * front * _ramp(22, 39, a) * _ramp(-7, -22, y)
    store("cheekFullness", dx=sign * 5.2 * cheek, dz=7.4 * cheek)
    nose = _ramp(74, 92, z) * _ramp(19, 4, a) * _ramp(-49, -33, y) * _ramp(15, -2, y)
    store("noseBridge", dz=7.6 * nose)
    ala = _ramp(78, 90, z) * _ramp(21, 11, a) * _ramp(-52, -40, y) * _ramp(-9, -31, y)
    store("noseWidth", dx=0.295 * x * ala)
    brow = _ramp(6, 21, a) * _ramp(66, 48, a) * _ramp(25, 69, z) * _ramp(5.7, 20, y) * _ramp(47, 23, y)
    store("browHeight", dy=4.65 * brow, dz=-0.66 * brow)
    orbit = _ramp(6, 17, a) * _ramp(62, 48, a) * front * _ramp(25, 9, abs(y))
    tilt = 0.72 + 0.145 * (a - eye_x)
    store("eyeTilt", dy=orbit * tilt, dz=-orbit * (y / 20) * tilt, eye_shift=0.72)
    # Promote the vermilion on both sides of the lip seal together.
    bow = y - mouth_y + 2.4 * np.minimum(1, (a / 20.205) ** 2)
    lip = _ramp(22, 10, a) * _ramp(14, 6, abs(bow)) * _ramp(79, 91, z)
    shell[groups["MouthCavity"]] = True
    store("lipFullness", dy=0.24 * bow * lip * _ramp(0.5, 3, abs(bow)), dz=2.84 * lip)
    return result


def sculpt_body(body):
    """Six mirrored fields for the canonical Y-up T-pose in metres.

    Work in the measured torso and limb frames of the quad source. The
    shoulder, chest and posture fields fade into the stationary neck ring.
    The inner thigh falloff leaves room for the opposite leg even when
    weight, muscle and hip volume are all at maximum. Hands, boot soles,
    head pivots and accessory attachment points remain at bind.
    """
    x, y, z = (1000 * vertices(body, "Body")).T
    x = x + 1.17 + 0.40 * _ramp(920, 1450, y)
    x = x - 1.12 * _ramp(184, 247, abs(x))
    a = abs(x)
    sign = np.sign(x)
    collar = 1 - _ramp(1386, 1471, y) * _ramp(146, 52, a)
    trunk = _ramp(224, 139, a) * collar
    arm = _ramp(152, 251, a) * _ramp(642, 542, a) * _ramp(1200, 1310, y)
    arm_y = 1401 + 18 * _ramp(235, 650, a)
    arm_z = -49 + 4 * _ramp(440, 650, a)
    front = _ramp(-28, 76, z)
    outward = _ramp(4, 133, a)
    result = {}

    def store(name, lateral, vertical, depth):
        delta = np.column_stack((sign * lateral, vertical, depth))
        delta[(y >= 1477) | (y <= 208) | (a >= 650) | (np.linalg.norm(delta, axis=1) < 0.002)] = 0
        result[name] = Trait({"Body": delta * 0.001})

    thigh = _bell(y, 738, 76) * _ramp(873, 816, y)
    calf = _bell(y, 403, 67) * _ramp(218, 305, y)
    leg_axis = 93 + 44 * _ramp(833, 388, y)
    leg_depth = -4 - 58 * _ramp(749, 400, y)
    bicep = arm * (0.225 * _bell(a, 309, 57) + 0.109 * _bell(a, 505, 37))
    pec = _bell(y, 1304, 69) * trunk * _bell(a, 98, 74)
    store(
        "muscle",
        (a - leg_axis) * _ramp(14, 79, a) * (0.153 * thigh + 0.133 * calf) + 10.5 * pec * outward,
        bicep * (y - arm_y),
        bicep * (z - arm_z)
        + (z - leg_depth) * (0.146 * thigh + 0.132 * calf)
        + pec * (14 * front - 6 * (1 - front)),
    )

    waist = _bell(y, 1094, 128) * trunk
    fullness = _bell(y, 824, 117) * _ramp(510, 633, y)
    sleeve = arm * 0.071 * _bell(a, 333, 122)
    store(
        "weight",
        (25.5 * waist + 10 * fullness) * outward,
        (y - arm_y) * sleeve,
        waist * (0.176 * z + 12.5 * front) + fullness * 0.119 * z + (z - arm_z) * sleeve,
    )

    deltoid = _bell(a, 208, 74) * _bell(y, 1415, 88) * collar
    store(
        "shoulderVolume",
        16 * deltoid * outward,
        (y - 1383) * 0.174 * deltoid,
        (z + 39) * 0.22 * deltoid,
    )
    hip = _bell(y, 918, 95) * _ramp(608, 747, y)
    store(
        "hipVolume",
        22 * hip * outward,
        -3.6 * hip * outward,
        hip * (0.112 * z - 6.9 * _ramp(18, -82, z)),
    )

    chest = trunk * _bell(y, 1308, 78) * _ramp(1025, 1160, y)
    store(
        "chestBuild",
        chest * 12.4 * outward,
        chest * 6.5 * front,
        chest * (23.5 * front - 9.2 * (1 - front)),
    )
    stoop = _ramp(965, 1385, y) * _ramp(633, 205, a) * collar
    store(
        "agePosture",
        -6.5 * outward * stoop,
        -(14 * outward + (z + 32) * 0.052) * stoop,
        (28 * stoop - 9 * waist) + 5.4 * stoop * outward,
    )
    return result
