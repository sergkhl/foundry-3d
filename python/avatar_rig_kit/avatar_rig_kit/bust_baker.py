"""Bake the two stylized tutor portraits from the verified shared asset library.

Run `uv run python -m avatar_rig_kit.bust_baker` in the Foundry workspace.
Requires Blender 5.3, Node with the workspace dependencies, KTX-Software and
Python's compression.zstd (or the zstd executable). All intermediates live in
the destination directory. Only verified files replace an existing delivery.

The body is cut in bind space. Meshopt decoding, sparse target reads and GLB
writing preserve split normals, UV seams and the exact desktop face topology.
Blender authors motion on the source skeleton and checks the packed result.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if __name__ == "__main__" and not __package__:
    # Blender runs this module as a script using its bundled Python.
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(ROOT / "python" / p) for p in ("avatar_rig_kit", "avatar_motion_rig")]

from avatar_rig_kit import ARKIT_NAMES, asset_library
from avatar_rig_kit._gltf import ARRAY_BUFFER, DTYPES, ELEMENT_ARRAY_BUFFER, WIDTHS, Document, hierarchy
from avatar_rig_kit._tooling import (
    PACK_CLI,
    STUDY_CLIPS,
    read_glb,
    run_blender_script,
    run_gltf_asset_pack,
)
from avatar_rig_kit._tooling import image_bytes as _image_bytes
from avatar_rig_kit._tooling import ktx_extract_rgba8 as _extract
from avatar_rig_kit._tooling import read_primitive as primitive
from avatar_rig_kit._tooling import require as _require
from avatar_rig_kit._tooling import unit as _unit
from avatar_rig_kit._tooling import write_json as _json

SCHEMA = ROOT / "contracts" / "tutor-bust.schema.json"
PRESET = "game-etc1s-uastc"
CAT_EXTRAS = ("earTwitchLeft", "earTwitchRight", "earFlatten", "tailWagLeft", "tailWagRight")
CORE = (
    "root",
    "hips",
    "spine",
    "chest",
    "upperChest",
    "neck",
    "head",
    "leftEye",
    "rightEye",
    "leftShoulder",
    "rightShoulder",
    "leftUpperArm",
    "rightUpperArm",
)
SWING = ("spine", "chest", "upperChest", "neck", "head", *CORE[9:])
VRM_EXTENSIONS = ("VRMC_vrm", "VRMC_node_constraint", "VRMC_springBone")
DEFAULT_HAIR_ASSET = "protagonist-hair-v1"
DEFAULT_HAIR_ROLE = "hair_swept_part_glb"
SHEET = "qa_sheet.png"
REPORT = "qa_report.json"
MANIFEST = "manifest.json"


@dataclass(frozen=True)
class Portrait:
    id: str
    title: str
    base: str
    limit: int
    waist: float
    sleeve: float

    @property
    def filename(self):
        return self.id.replace("-", "_") + ".glb"

    @property
    def cat(self):
        return self.base == "neko-scholar-v1"


NEKO = Portrait("neko-scholar-bust-v1", "Neko Scholar", "neko-scholar-v1", 4_500_000, 0.997, 0.282)
HUMAN = Portrait(
    "stylized-human-bust-v1", "Stylized Explorer", "protagonist-human-v1", 5_000_000, 1.132, 0.386
)
PORTRAITS = {p.id: p for p in (NEKO, HUMAN)}


def _palette(doc):
    return [doc.data["nodes"][i]["name"] for i in doc.data["skins"][0]["joints"]]


def _subset(attrs, triangles):
    used, remap = np.unique(triangles, return_inverse=True)
    return {k: a[used] for k, a in attrs.items()}, remap.reshape(-1, 3)


def _influences(joints, weights):
    """Merge duplicate joints before keeping the four largest contributions."""
    w = np.bincount(np.ravel(joints), weights=np.ravel(weights), minlength=4)
    top = np.argsort(-w, kind="stable")[:4]
    return top, w[top] / w[top].sum()


def _cut(attrs, faces, axis, plane, sign):
    """Clip intersected triangles, interpolating all streams along the cut.

    Cache edges by original indices to retain UV splits. Weld coincident
    positions only for tracing cap contours. Each closed skin layer gets its
    own inset cap, and open lapels get a returned hem to the same cut plane.
    """
    pos = attrs["POSITION"].astype(float)
    distance = sign * (pos[:, axis] - plane)
    keep = distance[faces] <= 0
    result = faces[keep.all(1)].tolist()
    crossing = faces[keep.any(1) & ~keep.all(1)]
    _require(len(crossing), "Crop plane missed the source surface")
    added = {k: [] for k in attrs}
    cuts = {}
    edges = []

    def split(i, j):
        i, j = sorted((i, j))
        if (i, j) in cuts:
            return cuts[i, j]
        t = distance[i] / (distance[i] - distance[j])
        new = len(pos) + len(cuts)
        cuts[i, j] = new
        for k, a in attrs.items():
            added[k].append((1 - t) * a[i] + t * a[j])
        added["POSITION"][-1][axis] = plane
        added["NORMAL"][-1] = _unit(added["NORMAL"][-1])
        tangent = added["TANGENT"][-1]
        tangent[:3] = _unit(tangent[:3])
        tangent[3] = 1 if tangent[3] >= 0 else -1
        added["JOINTS_0"][-1], added["WEIGHTS_0"][-1] = _influences(
            attrs["JOINTS_0"][[i, j]], attrs["WEIGHTS_0"][[i, j]] * np.array([[1 - t], [t]])
        )
        return new

    for face in crossing:
        poly = []
        for i, j in zip(face, np.roll(face, -1), strict=True):
            if distance[i] <= 0:
                poly.append(i)
            if (distance[i] <= 0) != (distance[j] <= 0):
                poly.append(split(i, j))
        result.extend((poly[0], poly[k], poly[k + 1]) for k in range(1, len(poly) - 1))
        edges.append([k for k in poly if k >= len(pos)])

    data = {k: np.concatenate((v, added[k])) for k, v in attrs.items()}
    points, mapped, merge = np.unique(
        np.round(added["POSITION"], 6), axis=0, return_index=True, return_inverse=True
    )
    neighbors = defaultdict(list)
    for i, j in merge.reshape(-1)[np.array(edges) - len(pos)]:
        neighbors[i].append(j)
        neighbors[j].append(i)
    _require(all(len(x) in (1, 2) for x in neighbors.values()), "Branched cut boundary")
    # Separate the cap vertices so the normal break does not round off the
    # sleeve. Reuse the edge weights so the closure survives arm animation.
    mapped += len(pos)
    caps = {k: list(v[mapped]) for k, v in data.items()}
    base = len(data["POSITION"])
    loops = 0
    while neighbors:
        tip = min(neighbors, key=lambda i: len(neighbors[i]))
        contour = []
        while tip in neighbors:
            contour.append(tip)
            candidates = [k for k in neighbors.pop(tip) if k in neighbors]
            if not candidates:
                break
            tip = candidates[0]
        _require(len(contour) >= 3, "Unusable cut boundary")
        ids = mapped[contour]
        center = base + len(caps["POSITION"])
        for k, a in data.items():
            caps[k].append(a[ids].mean(axis=0))
        caps["JOINTS_0"][-1], caps["WEIGHTS_0"][-1] = _influences(
            data["JOINTS_0"][ids], data["WEIGHTS_0"][ids]
        )
        # A shallow recessed lining keeps the underlayer and coat separate.
        caps["POSITION"][-1][axis] -= sign * 0.0015 * (1 + loops)
        for i, j in zip(contour, np.roll(contour, -1), strict=True):
            a, b = points[[i, j]] - caps["POSITION"][-1]
            if np.cross(a, b)[axis] * sign < 0:
                i, j = j, i
            result.append((base + i, base + j, center))
        loops += 1
    n = len(caps["POSITION"])
    caps["NORMAL"] = np.tile(np.eye(3)[axis] * sign, (n, 1))
    caps["TANGENT"] = np.tile([*np.eye(3)[2], 1], (n, 1))
    # A single swatch prevents the removed lower body's UVs being sampled.
    caps["TEXCOORD_0"] = np.tile(data["TEXCOORD_0"][mapped[0]], (n, 1))
    combined = {k: np.concatenate((a, caps[k])).astype(a.dtype) for k, a in data.items()}
    return _subset(combined, np.array(result)), {"contours": loops, "cutEdges": len(edges)}


def _remap_nodes(value, mapping):
    """Remap only node references. Collider/group offsets are separate indices."""
    if isinstance(value, list):
        return [_remap_nodes(x, mapping) for x in value]
    if isinstance(value, dict):
        return {
            k: mapping[v]
            if k in ("node", "center", "source") and isinstance(v, int)
            else _remap_nodes(v, mapping)
            for k, v in value.items()
        }
    return value


class _Rig:
    """A single upper-body skin. Node indices and skin slots agree by construction."""

    def __init__(self, doc, source, portrait, hair):
        self.doc = doc
        nodes = doc.data["nodes"]
        self.ids = {}
        data = source.data
        src = data["nodes"]
        links, world = hierarchy(src)
        keep = (*CORE, "jaw", "leftUpperArmTwist", "rightUpperArmTwist")
        by_name = {node["name"]: i for i, node in enumerate(src)}
        for name in keep:
            i = by_name[name]
            self.add(name, src[links[i]]["name"] if i in links else None, world[i, :3, 3])
        remap = {by_name[k]: v for k, v in self.ids.items()}
        for i, j in remap.items():
            if "extensions" in src[i]:
                nodes[j]["extensions"] = _remap_nodes(src[i]["extensions"], remap)
        vrm = deepcopy(data["extensions"]["VRMC_vrm"])
        vrm["meta"]["name"] = portrait.title
        vrm["humanoid"]["humanBones"] = {
            k: {"node": remap[h["node"]]}
            for k, h in vrm["humanoid"]["humanBones"].items()
            if h["node"] in remap
        }
        self.physics = {"specVersion": "1.0", "springs": []}
        doc.data.update(
            extensionsUsed=list(VRM_EXTENSIONS),
            extensions={"VRMC_vrm": vrm, "VRMC_springBone": self.physics},
            extras={"assetId": portrait.id, "base": portrait.base, "rig": "humanoid-rig-v1-bust"},
        )
        if portrait.cat:
            self._cat_springs(data, links, world, remap)
        else:
            self._hair_springs(hair)
        _, self.bind = hierarchy(nodes)
        doc.data["skins"].append(
            {
                "name": portrait.title,
                "skeleton": self.ids["root"],
                "joints": list(range(len(nodes))),
                "inverseBindMatrices": doc.add(np.linalg.inv(self.bind), "MAT4"),
            }
        )
        doc.data["scenes"][0]["nodes"].append(self.ids["root"])

    def add(self, name, parent, position):
        nodes = self.doc.data["nodes"]
        index = self.ids[name] = len(nodes)
        offset = np.asarray(position)
        if parent:
            p = self.ids[parent]
            offset = offset - hierarchy(nodes)[1][p, :3, 3]
            nodes[p].setdefault("children", []).append(index)
        nodes.append({"name": name, "translation": offset.tolist()})
        return index

    def _cat_springs(self, data, parents, world, remap):
        src = data["nodes"]
        old = data["extensions"]["VRMC_springBone"]
        # Fold the source tail up behind the cape so its terminal curl and wag
        # are available in a shoulder portrait without keeping any lower body.
        angle = math.radians(-88)
        c, s = math.cos(angle), math.sin(angle)
        self.turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        self.tail_root = world[next(i for i, n in enumerate(src) if n["name"] == "tail_00"), :3, 3]
        colliders = self.physics["colliders"] = []
        groups = self.physics["colliderGroups"] = []
        cmap = {}
        for spring in old["springs"]:
            name = spring["name"]
            if "CoatTail" in name:
                continue
            for joint in spring["joints"]:
                i = joint["node"]
                pt = world[i, :3, 3]
                if name == "tail":
                    pt = self.lift_tail(pt)
                remap[i] = self.add(src[i]["name"], src[parents[i]]["name"], pt)
            target = _remap_nodes(spring, remap)
            target["colliderGroups"] = []
            for idx in spring.get("colliderGroups", []):
                group = old["colliderGroups"][idx]
                ids = []
                for j in group["colliders"]:
                    collider = old["colliders"][j]
                    if collider["node"] not in remap:
                        continue
                    if j not in cmap:
                        cmap[j] = len(colliders)
                        colliders.append(_remap_nodes(collider, remap))
                    ids.append(cmap[j])
                target["colliderGroups"].append(len(groups))
                groups.append({"name": group["name"], "colliders": ids})
            self.physics["springs"].append(target)

        # The source has a weighted capelet and ears but rigid locks and scarf.
        # Keep the crown and knot attached and allow only the loose ends to lag.
        for side, sign in (("left", 1), ("right", -1)):
            self._chain(
                side + "Hair",
                "head",
                [
                    (0.102 * sign, 1.454, 0.035),
                    (0.116 * sign, 1.354, 0.015),
                    (0.123 * sign, 1.265, 0.005),
                ],
            )
        self._chain(
            "Scarf",
            "upperChest",
            [
                (0, 1.251, 0.083),
                (0, 1.204, 0.101),
                (0, 1.157, 0.105),
            ],
        )

    def lift_tail(self, xyz):
        return (xyz - self.tail_root) @ self.turn.T * 0.51 + [0, 1.04, -0.073]

    def _chain(self, name, parent, points):
        joints = []
        center = self.ids[parent]
        for j, point in enumerate(points):
            key = f"{name}_{j:02}"
            idx = self.add(key, parent, point)
            joints.append(
                {
                    "node": idx,
                    "stiffness": 5.2,
                    "dragForce": 0.58,
                    "gravityPower": 0.032,
                    "gravityDir": [0, -1, 0],
                    "hitRadius": 0.007,
                }
            )
            parent = key
        self.physics["springs"].append({"name": name, "center": center, "joints": joints})

    def _hair_springs(self, hair):
        src = hair.data["nodes"]
        parents, world = hierarchy(src)
        root = next(i for i, n in enumerate(src) if n["name"] == "head")
        self.offset = hierarchy(self.doc.data["nodes"])[1][self.ids["head"], :3, 3] - world[root, :3, 3]
        remap = {root: self.ids["head"]}
        for spring in hair.data["extensions"]["VRMC_springBone"]["springs"]:
            for joint in spring["joints"]:
                i = joint["node"]
                remap[i] = self.add(src[i]["name"], src[parents[i]]["name"], world[i, :3, 3] + self.offset)
            self.physics["springs"].append(_remap_nodes(spring, remap))

    def skin(self, source, attrs):
        # Only cut vertices can inherit influences from joints below the crop.
        # Accumulate those contributions on the surviving proximal joint.
        parents, _ = hierarchy(source.data["nodes"])
        remap = []
        for i in source.data["skins"][0]["joints"]:
            while (name := source.data["nodes"][i]["name"]) not in self.ids:
                i = parents[i]
            remap.append(self.ids[name])
        attrs["JOINTS_0"] = np.asarray(remap, dtype=np.uint8)[attrs["JOINTS_0"]]
        j, w = attrs["JOINTS_0"], attrs["WEIGHTS_0"]
        for i in range(1, 4):
            for k in range(i):
                match = j[:, k] == j[:, i]
                w[match, k] += w[match, i]
                w[match, i] = 0
        w /= w.sum(axis=1, keepdims=True)
        j[w == 0] = 0


def _add_mesh(doc, name, attrs, faces, material=0, targets=None):
    """One material per mesh. Keep full precision on the face and seam."""
    mesh = {"name": name}
    streams = {}
    # Match the rounding on both halves of the neck. The detached groom
    # only blends between the skull and a lock. Clear any influence that
    # went to zero at the storage precision.
    scale = 255 if name in ("Scalp", "Cards") else 65535
    weights = np.rint(attrs["WEIGHTS_0"] * scale).astype(int)
    weights[np.arange(len(weights)), weights.argmax(1)] += scale - weights.sum(1)
    attrs["WEIGHTS_0"] = weights
    attrs["JOINTS_0"][weights == 0] = 0
    for k, values in attrs.items():
        kind = "SCALAR" if values.ndim == 1 else f"VEC{values.shape[1]}"
        component = 5121 if k == "JOINTS_0" else 5126
        if k == "WEIGHTS_0":
            component = 5121 if scale == 255 else 5123
        if doc.data["extras"]["assetId"] == HUMAN.id:
            if k == "TEXCOORD_0":
                values, component = np.rint(values * 65535), 5123
            if k == "TANGENT":
                values, component = np.rint(values * 127), 5120
        streams[k] = doc.add(values, kind, component, target=ARRAY_BUFFER, bounds=k == "POSITION")
        if component != 5126 and k != "JOINTS_0":
            doc.accessors[streams[k]]["normalized"] = True
    prim = {
        "attributes": streams,
        "material": material,
        "indices": doc.add(faces, "SCALAR", 5123, target=ELEMENT_ARRAY_BUFFER),
    }
    if targets:
        mesh["extras"] = {"targetNames": list(targets)}
        mesh["weights"] = [0.0] * len(targets)
        prim["targets"] = [
            {"POSITION": doc.add(v, "VEC3", sparse=True, bounds=True)} for v in targets.values()
        ]
    mesh["primitives"] = [prim]
    doc.data["scenes"][0]["nodes"].append(len(doc.data["nodes"]))
    doc.data["nodes"].append({"name": name, "mesh": len(doc.data["meshes"]), "skin": 0})
    doc.data["meshes"].append(mesh)


def _paint(attrs, ids, joint, amount):
    """Blend a secondary motion influence, keeping a normalized four-slot skin."""
    j, w = attrs["JOINTS_0"], attrs["WEIGHTS_0"]
    for i, a in zip(ids, np.broadcast_to(amount, ids.shape), strict=True):
        j[i], w[i] = _influences(np.append(j[i], joint), np.append((1 - a) * w[i], a))


def _cat_parts(rig, attrs, faces):
    """Use the companion's painted EAR and TAIL islands, never the facial mesh."""
    from avatar_rig_kit._face3d import islands

    regions = attrs.pop("_REGION")
    extra = np.isin(regions, (6, 7))
    _require((extra[faces].all(1) == extra[faces].any(1)).all(), "Cat islands are not disjoint")
    parts, indices = _subset(attrs, faces[extra[faces].all(1)])
    pos = parts["POSITION"]
    tail = pos[:, 1] < 1
    pos[tail] = rig.lift_tail(pos[tail])
    for k in ("NORMAL", "TANGENT"):
        parts[k][tail, :3] = parts[k][tail, :3] @ rig.turn.T
    x, y, _ = pos.T
    t = np.clip((y - 1.466) / 0.116, 0, 1) ** 1.5
    keys = {}
    for side, sign in (("Left", 1), ("Right", -1)):
        strength = t * (sign * x > 0)
        keys["earTwitch" + side] = strength[:, None] * [sign * 0.017, -0.004, 0.014]
    keys["earFlatten"] = t[:, None] * np.column_stack(
        (0.028 * np.sign(x), -0.055 * np.ones(len(x)), -0.044 * np.ones(len(x)))
    )
    # Sweep the actual tail around its new attachment. Keep the base fixed.
    for side, sign in (("Left", 1), ("Right", -1)):
        angle = sign * 0.30 * np.clip((y - 1.04) / 0.20, 0, 1) * tail
        keys["tailWag" + side] = np.column_stack(
            (
                (y - 1.04) * np.sin(angle) + x * (np.cos(angle) - 1),
                (y - 1.04) * (np.cos(angle) - 1) - x * np.sin(angle),
                0.035 * np.sin(2 * angle),
            )
        )
    # Preserve the shoulder, knot, cap and glasses. Isolate only free hair
    # tips and scarf cloth, fading continuous weights along the two segments.
    # The bell sits directly below one hair tip in bind space. Flood UV
    # seams before classifying surface islands so no clasp is pulled apart.
    points, weld = np.unique(attrs["POSITION"], axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    adjacency = [set() for _ in points]
    for triangle in weld[faces]:
        for vertex in triangle:
            adjacency[vertex].update(triangle)
    hair, scarf = set(), set()
    for component in islands(range(len(points)), adjacency):
        piece = points[list(component)]
        low, high = piece.min(0), piece.max(0)
        if high[1] > 1.40 and 1.14 < low[1] < 1.32:
            hair.update(component)
        if 1.14 < low[1] < 1.18 and high[1] < 1.25 and low[2] > 0.045:
            scarf.update(component)
    is_hair = np.isin(weld, list(hair))
    is_scarf = np.isin(weld, list(scarf))
    _require(is_hair.any() and is_scarf.any(), "Missing free hair or scarf islands")
    x, y, _ = attrs["POSITION"].T
    for name, mask, start, span in (
        ("leftHair", is_hair & (x > 0.077), 1.454, 0.19),
        ("rightHair", is_hair & (x < -0.052), 1.454, 0.19),
        ("Scarf", is_scarf, 1.25, 0.098),
    ):
        ids = np.flatnonzero(mask & (y < start))
        u = np.clip((start - y[ids]) / span, 0, 1)
        tip = np.clip(2 * u - 0.65, 0, 1)
        _paint(attrs, ids, rig.ids[name + "_00"], 0.45 * u * (1 - tip))
        _paint(attrs, ids, rig.ids[name + "_01"], 0.54 * u * tip)
    return _subset(attrs, faces[~extra[faces].any(1)]), (parts, indices, keys)


def _geometry(doc, source, portrait, hair):
    rig = _Rig(doc, source, portrait, hair)
    head, faces, targets = primitive(source, "Head")
    _require(tuple(targets) == ARKIT_NAMES, "Source Head is not the canonical ARKit-52 split")
    rig.skin(source, head)
    if portrait.cat:
        # The desktop scan uses sliding iris discs. Give the wire gaze bones
        # a small share of each disc so gaze works both with and without ARKit.
        for side in ("Left", "Right"):
            ids = np.flatnonzero(np.linalg.norm(targets["eyeLookIn" + side], axis=1) > 1e-6)
            _paint(head, ids, rig.ids[side.lower() + "Eye"], 0.15)
    head_faces = faces
    body, faces, _ = primitive(source, "Body")
    rig.skin(source, body)
    if portrait.cat:
        (body, faces), extras = _cat_parts(rig, body, faces)
    else:
        body.pop("_REGION_ID")
    cuts = {}
    for section, axis, val, sign in (
        ("torso", 1, portrait.waist, -1),
        ("leftUpperArm", 0, portrait.sleeve, 1),
        ("rightUpperArm", 0, -portrait.sleeve, -1),
    ):
        (body, faces), cuts[section] = _cut(body, faces, axis, val, sign)
    charts = None if portrait.cat else _portrait_uv((head, head_faces), (body, faces))
    _add_mesh(doc, "Head", head, head_faces, targets=targets)
    # A light rest seal across the companion's parted-roll seam and a
    # relaxed brow on the explorer. Both retain the exact Basis and deltas.
    rest = (
        {"mouthClose": 0.20}
        if portrait.cat
        else {
            "browInnerUp": 0.57,
            "mouthClose": 0.32,
            **_bilateral(mouthSmile=0.48, mouthDimple=0.18, cheekSquint=0.12),
        }
    )
    doc.data["meshes"][-1]["weights"] = [rest.get(k, 0.0) for k in targets]
    _add_mesh(doc, "Body_Bust", body, faces)
    if portrait.cat:
        parts, indices, keys = extras
        _add_mesh(doc, "Ears_Tail", parts, indices, targets=keys)
    if hair:
        # This is the hero's own bind-space wearable. Replace Body_Hair
        # completely and apply the source-to-runtime head translation once.
        for mat, name in enumerate(("Scalp", "Cards"), start=1):
            attrs, faces, _ = primitive(hair, name)
            attrs["POSITION"] += rig.offset
            rig.skin(hair, attrs)
            _add_mesh(doc, name, attrs, faces, mat)
    return rig, cuts, charts


PORTRAIT_SIZE = (2048, 1536)


def _portrait_uv(head, body):
    """Pack the hero face at 4K source density and the torso at 2K density.

    Move whole charts by integer texels only, preserving handedness and
    normals. The compact 2K atlas leaves room for the layered groom even
    when the GPU transcodes *all* opaque ETC1S textures to BC7.
    """
    from avatar_rig_kit._face3d import islands

    charts = []
    for (attrs, faces), size in ((head, 4096), (body, 2048)):
        uv = attrs["TEXCOORD_0"]
        adj = [set() for _ in uv]
        for tri in faces:
            for i in tri:
                adj[i].update(tri)
        for component in islands(range(len(uv)), adj):
            ids = list(component)
            pixels = uv[ids].astype(float) * size
            lo = np.floor(pixels.min(0)).astype(int) - 4
            hi = np.ceil(pixels.max(0)).astype(int) + 4
            w, h = hi - lo
            charts.append((h, w, size, (*lo, *hi), uv, ids, pixels - lo))
    x, y, row = 0, 0, 0
    placements = []
    for h, w, size, box, uv, ids, local in sorted(charts, key=lambda item: item[:2], reverse=True):
        if x + w > PORTRAIT_SIZE[0]:
            x, y, row = 0, y + row, 0
        _require(y + h <= PORTRAIT_SIZE[1], "Hero UV charts exceed the portrait atlas")
        uv[ids] = (local + (x, y)) / PORTRAIT_SIZE
        placements.append((size, box, (x, y)))
        x += w
        row = max(row, h)
    return placements


def _zstd(payload, compress):
    try:
        from compression import zstd
    except ImportError:  # Python 3.12-3.13
        args = ["-18", "-T1"] if compress else ["-d"]
        return subprocess.check_output(["zstd", "-qc", *args], input=payload)
    return zstd.compress(payload, level=18) if compress else zstd.decompress(payload)


def _atlas_mask(doc, size):
    from PIL import Image, ImageDraw

    mask = Image.new("L", size)
    draw = ImageDraw.Draw(mask)
    for mesh in doc.data["meshes"]:
        (p,) = mesh["primitives"]
        if p["material"] != 0:
            continue
        uv = doc.array(p["attributes"]["TEXCOORD_0"])
        _require(uv.min() >= 0 and uv.max() <= 1, "Expected the authored 0..1 atlas")
        corners = uv[doc.array(p["indices"])] * size
        for xy in corners.reshape(-1, 6).tolist():
            draw.polygon(xy, fill=255)
    return mask


def _gutter(mask, level, radius=4):
    """Conservative chart coverage with a wrapping bilinear/anisotropic guard."""
    from PIL import Image, ImageFilter

    dim = mask.width >> level
    pixels = np.asarray(mask.resize((dim, dim), Image.Resampling.BOX)) if level else np.asarray(mask)
    border = Image.fromarray(np.pad(pixels, radius, mode="wrap"))
    padded = np.asarray(border.filter(ImageFilter.MaxFilter(2 * radius + 1)))
    return padded[radius:-radius, radius:-radius] > 0


def _trim_uastc(payload, mask):
    """Preserve every used 4x4 UASTC block byte for byte, including mips.

    KTX2 stores each mip as a separate Zstandard frame in smallest-first
    order. Replace unreachable blocks with a single valid source block so
    the compressor can remove the lower body's data. No resampling or
    generational loss on the surviving portrait.
    """
    levels, scheme, dfd = struct.unpack_from("<3I", payload, 40)
    _require((levels, scheme, payload[dfd + 12]) == (12, 2, 166), "Expected 2K UASTC LDR with Zstd")
    table = [struct.unpack_from("<3Q", payload, 80 + i * 24) for i in range(levels)]
    out = bytearray(payload[: min(row[0] for row in table)])
    for i in reversed(range(levels)):
        offset, size, raw_size = table[i]
        frame = payload[offset : offset + size]
        if i <= 5:
            dim = 2048 >> i
            keep = _gutter(mask, i).reshape(dim // 4, 4, dim // 4, 4).any(axis=(1, 3))
            blocks = np.frombuffer(_zstd(frame, False), np.uint8).reshape(*keep.shape, 16).copy()
            blocks[~keep] = blocks[0, 0]
            frame = _zstd(blocks.tobytes(), True)
        struct.pack_into("<3Q", out, 80 + i * 24, len(out), len(frame), raw_size)
        out.extend(frame)
    return bytes(out)


def _png(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG", compress_level=1)
    return stream.getvalue()


def _texture(doc, name, payload):
    basis = payload.startswith(b"\xabKTX 20")
    index = len(doc.data["images"])
    doc.data["images"].append(
        {"name": name, "mimeType": "image/ktx2" if basis else "image/png", "bufferView": doc.view(payload)}
    )
    tex = {"sampler": 0}
    if basis:
        tex["extensions"] = {"KHR_texture_basisu": {"source": index}}
    else:
        tex["source"] = index
    doc.data["textures"].append(tex)
    return {"index": index}


def _materials(doc, portrait, source, raw, hair, charts):
    from PIL import Image

    doc.data.update(images=[], textures=[], samplers=source.data["samplers"])
    doc.data["extensionsUsed"].append("KHR_texture_basisu")
    doc.data["extensionsRequired"] = ["KHR_texture_basisu"]
    if not portrait.cat:
        for k in ("extensionsUsed", "extensionsRequired"):
            doc.data[k].append("KHR_mesh_quantization")
    mask = _atlas_mask(doc, (2048, 2048) if portrait.cat else PORTRAIT_SIZE)
    if charts:
        unused = ~_gutter(mask, 0, 3)
    slots = []
    for index, name in enumerate(("Normal", "Albedo", "ORM")):
        payload = _image_bytes(source, index)
        if portrait.cat and index != 1:
            payload = _trim_uastc(payload, mask)
        elif not portrait.cat:
            original = Image.open(io.BytesIO(_image_bytes(raw, index))).convert("RGB")
            _require(original.size == (4096, 4096), "Missing hero source atlas")
            layers = {4096: original, 2048: original.resize((2048, 2048), Image.Resampling.LANCZOS)}
            atlas = Image.new("RGB", mask.size)
            for size, box, point in charts:
                atlas.paste(layers[size].crop(box), point)
            pixels = np.array(atlas)
            pixels[unused] = [(128, 128, 255), (99, 72, 59), (255, 174, 0)][index]
            payload = _png(Image.fromarray(pixels))
        slots.append(_texture(doc, name, payload))
    normal, albedo, orm = slots
    doc.data["materials"] = [
        {
            "name": "Avatar",
            "doubleSided": True,
            "pbrMetallicRoughness": {"baseColorTexture": albedo, "metallicRoughnessTexture": orm},
            "normalTexture": normal,
        }
    ]
    if not hair:
        return

    # Retain the full 1024 alpha atlas and _PROXY_NORMAL. The flow, depth
    # and tint controls vary much more slowly than the visible individual
    # strands, so they can share the remaining portrait texture budget.
    maps = {}
    for i, img in enumerate(hair.data["images"]):
        name = img["name"]
        payload = _image_bytes(hair, i)
        if name != "Cards_ColorAlpha":
            size = {
                "Scalp_Color": 512,
                "Scalp_Normal": 16,
                "Scalp_ORM": 64,
                "Scalp_TintMask": 256,
                "Cards_Flow": 256,
                "Cards_Depth": 256,
                "Cards_TintMask": 256,
            }[name]
            # The four tint channels are independent masks. Filter them
            # separately to avoid premultiplying the first three by alpha.
            mode = "RGBA" if name.endswith("TintMask") else "RGB"
            image = Image.open(io.BytesIO(_extract(payload))).convert(mode)
            payload = _png(
                Image.merge(mode, [ch.resize((size, size), Image.Resampling.LANCZOS) for ch in image.split()])
            )
        maps[i] = _texture(doc, name, payload)["index"]
    for mat in deepcopy(hair.data["materials"]):
        for group in (mat, mat["pbrMetallicRoughness"]):
            for slot, ref in group.items():
                if slot.endswith("Texture"):
                    tex = hair.data["textures"][ref["index"]]
                    ref["index"] = maps[tex["extensions"]["KHR_texture_basisu"]["source"]]
        doc.data["materials"].append(mat)


def _pack_cli(work, *options):
    return run_gltf_asset_pack(*options, tmpdir=work, cwd=ROOT, cli=PACK_CLI)


def _validate_ktx(path, *, set_primaries=False):
    """Enforce KHR_texture_basisu on the actual embedded images.

    toktx may mark a linear data map as having BT.709 primaries. KHR_texture_basisu
    requires UNSPECIFIED for these maps. Set just that DFD byte in the temporary
    file, leaving all of the compressed levels, offsets and VRM data intact.
    """
    raw = bytearray(path.read_bytes())
    json_size = struct.unpack_from("<I", raw, 12)[0]
    gltf = json.loads(raw[20 : 20 + json_size])
    changed = []
    for img in gltf["images"]:
        view = gltf["bufferViews"][img["bufferView"]]
        _require(img["mimeType"] == "image/ktx2" and view["buffer"] == 0, "Expected embedded KTX2")
        start = json_size + 28 + view.get("byteOffset", 0)
        dfd = start + struct.unpack_from("<I", raw, start + 48)[0]
        model, primaries, transfer = raw[dfd + 12 : dfd + 15]
        if set_primaries and (model, primaries, transfer) == (166, 1, 1):
            raw[dfd + 13] = 0
            changed.append(img["name"])
        payload = raw[start : start + view["byteLength"]]
        result = subprocess.run(
            ["ktx", "validate", "--gltf-basisu", "-"], input=payload, capture_output=True, check=False
        )
        _require(
            result.returncode == 0,
            f"{img['name']} failed KTX validation {(result.stdout + result.stderr).decode()}",
        )
    if changed:
        path.write_bytes(raw)
    return changed


def verify_glb(path, portrait):
    report = _pack_cli(
        path.parent,
        "verify",
        path,
        "--preset",
        PRESET,
        "--max-size",
        2048,
        "--require-vrm-core",
        "--require-meshopt",
        "--max-bytes",
        portrait.limit,
        "--max-split-head-verts",
        7000,
        "--max-split-head-morph-mib",
        5.8,
    )
    report["file"] = path.name
    geo = report["geometry"]
    head = geo["splitHead"]
    _require(report["ok"] and geo["maxWeightsPerVertex"] <= 4, "Pack verification failed")
    _require(
        head
        and head["morphTargetCount"] == head["sparseMorphTargetCount"] == 52
        and head["morphAttributes"] == ["POSITION"],
        "Invalid morph layout",
    )
    _require(set(VRM_EXTENSIONS) <= set(report["extensionsUsed"]), "Missing VRM extensions")
    _require(tuple(report["animations"]["names"]) == STUDY_CLIPS, "Study clip set mismatch")
    return report


def _sources(portrait, root, *, hair_asset=None, hair_role=None):
    def fetch(name, role):
        return asset_library.resolve_asset_file(name, role, assets_dir=root, tier="desktop")

    paths = {"desktop": fetch(portrait.base, "runtime_glb")}
    paths["labels"] = asset_library.resolve_asset_file(
        portrait.base,
        "split_blend" if portrait.cat else "rig_blend",
        assets_dir=root,
        tier="source" if portrait.cat else "desktop",
    )
    if not portrait.cat:
        paths["raw"] = fetch(portrait.base, "vrm_core_glb")
        hair_override = (os.environ.get("FOUNDRY_BUST_HAIR_GLB") or "").strip()
        if hair_override:
            paths["hair"] = Path(hair_override).expanduser().resolve()
        else:
            selected_asset = (
                hair_asset or (os.environ.get("FOUNDRY_BUST_HAIR_ASSET") or "").strip() or DEFAULT_HAIR_ASSET
            )
            selected_role = (
                hair_role or (os.environ.get("FOUNDRY_BUST_HAIR_ROLE") or "").strip() or DEFAULT_HAIR_ROLE
            )
            paths["hair"] = fetch(selected_asset, selected_role)
    return paths


def _assemble(portrait, paths):
    doc = Document()
    source = read_glb(paths["desktop"])
    hair = read_glb(paths["hair"]) if "hair" in paths else None
    raw = Document.read(paths["raw"]) if "raw" in paths else None
    rig, cuts, charts = _geometry(doc, source, portrait, hair)
    _materials(doc, portrait, source, raw, hair, charts)
    return doc, source, rig, cuts


# 30 fps acting beats. Each row gives the frame, nod, look, tilt, inhalation,
# clavicle lift and the left/right arm opening in degrees. The opening and
# closing poses coincide for clean repeats and gesture-to-idle transitions.
_BEATS = {
    "idle": (
        144,
        [
            (39, -1.1, 0.9, 0.8, 1.2, 1.1, 1, 0),
            (85, 0.9, -1.6, -0.7, -0.4, -0.5, 0, 1),
            (118, -0.4, -1, 0, 0.4, 0.3, 0.5, 1),
        ],
    ),
    "talk": (
        102,
        [
            (12, 3.1, -2, 1, -0.3, 0.4, 0, 4),
            (31, -2.4, 3, -1.5, 0.6, 1.3, 4, 1),
            (43, 2.3, 2, -0.9, 0.3, 0, 2, 0),
            (64, -1, -3, 1.4, 0.7, 0.5, 0, 6),
            (78, 3.2, -1.5, 0.6, -0.3, -0.3, 0, 1),
        ],
    ),
    "talk_ask": (
        88,
        [
            (13, 2, -2, 0.4, -0.4, 0, 1, 0),
            (28, -4, 4, 4, 0.7, 1.1, 2, 6),
            (52, -2, 5, 7, 0.9, 2.5, 2, 11),
            (69, 1, 2, 5, 0, 1.3, 1, 6),
        ],
    ),
    "explain": (
        120,
        [
            (16, -2, 7, -1, 1.1, 2, 11, 1),
            (40, 3, 5, 2, -0.1, 0.6, 6, 1),
            (66, -1, -6, 1, 0.6, 2.3, 0, 13),
            (86, 2, -4, -2, 0, 1.2, 0, 8),
            (103, -1, 1, 0, 0.7, 0, 0, 2),
        ],
    ),
    "listen_think": (
        132,
        [
            (26, 4, -3, 5, -0.8, 0.1, 2, 0),
            (58, 1, -4, 7, 0.6, 0.8, 2, 0),
            (91, 6, -2, 5, 0.2, 0, 0, 1),
            (106, 1, -1, 3, -0.2, 0, 0, 0),
        ],
    ),
    "nod": (
        38,
        [
            (6, -3, 0, -1, 0.6, 0.2, 0, 0),
            (14, 12, 0, -1, -1.1, -0.6, 1, 1),
            (23, -1, 0, 0, 0.4, 0.3, 0, 0),
            (29, 3, 0, 0, -0.2, 0, 0, 0),
        ],
    ),
    "shake_no": (
        51,
        [
            (9, 1, 13, -2, 0, 0.2, 0, 1),
            (21, 2, -12, 1, -0.3, 0.3, 1, 0),
            (32, 1, 8, -1, 0.3, 0.2, 0, 1),
            (41, 0, -3, 0, 0, 0, 0, 0),
        ],
    ),
    "think": (
        91,
        [
            (19, 1, 4, -3, 0.2, 1, 4, 0),
            (39, -6, 10, -7, 0.8, 1.5, 7, 0),
            (62, -4, 9, -6, 0.4, 1, 6, 1),
            (77, 2, 3, -2, -0.5, 0, 1, 0),
        ],
    ),
    "shrug": (
        54,
        [
            (9, 1, 1, 2, -0.4, -1, 1, 1),
            (19, -3, -3, 6, 1.2, 8, 8, 10),
            (31, -1, -3, 6, 0.6, 7, 8, 9),
            (44, 2, 0, 1, -0.3, -0.7, 1, 1),
        ],
    ),
    "surprised": (
        52,
        [
            (6, 2, 0, 1, -0.5, -0.5, 1, 1),
            (13, -10, -3, -4, 2, 5, 10, 8),
            (24, -6, -2, -3, 1.5, 3.5, 6, 6),
            (41, 1, 1, -1, -0.3, 0, 1, 0),
        ],
    ),
    "wave": (
        68,
        [
            (12, -2, -4, 3, 0.6, 3, 0, 12),
            (22, 1, -5, 5, 0.2, 4, 0, 24),
            (30, -1, -4, 6, 0.8, 3, 1, 14),
            (38, 1, -3, 5, 0.4, 4, 1, 23),
            (46, -2, -3, 3, 0.3, 2, 0, 13),
            (56, 2, 0, 1, -0.2, 1, 0, 3),
        ],
    ),
}


def _author_motion(work):
    """Blender worker. Build the full, verified rest skeleton without importing textures."""
    import bpy
    from avatar_motion_rig.clip_npz import CORE_BONES
    from avatar_motion_rig.control_rig import ControlRig

    request = json.loads((work / "motion.json").read_text())
    nodes = request["nodes"]
    parents, world = hierarchy(nodes)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    data = bpy.data.armatures.new("Study")
    arm = bpy.data.objects.new("Study", data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    # All VRM-Core rest rotations are identity. Parallel +Y display tails
    # give the FK controls a neutral Blender basis independent of bone roll.
    for i, node in enumerate(nodes):
        if node["name"] in CORE_BONES:
            bone = data.edit_bones.new(node["name"])
            x, y, z = world[i, :3, 3]
            bone.head, bone.tail = (x, -z, y), (x, -z + 0.04, y)
    for i, j in parents.items():
        if nodes[i]["name"] in CORE_BONES:
            data.edit_bones[nodes[i]["name"]].parent = data.edit_bones[nodes[j]["name"]]
    bpy.ops.object.mode_set(mode="OBJECT")
    rig = ControlRig.attach(arm, auto_shoulder=False)
    rig.arm.pose.bones["CTRL_COG"]["plant"] = 0.0
    groups = (
        ("CTRL_Spine_FK", "CTRL_Spine1_FK", "CTRL_Spine2_FK"),
        ("CTRL_Neck_FK", "CTRL_FK_Shoulder_L", "CTRL_FK_Shoulder_R"),
        ("CTRL_Head", "CTRL_FK_Arm_L"),
        ("CTRL_FK_Arm_R",),
    )
    tracks = {}
    for name in request["clips"]:
        duration, beats = _BEATS[name]
        arm.animation_data.action = None
        rest = (0,) * 7
        for frame, nod, turn, lean, breath, lift, left, right in [(0, *rest), *beats, (duration, *rest)]:
            rig.set_spine(
                spine_euler_deg=(nod * 0.035 - breath * 0.16, lean * 0.035, turn * 0.07),
                spine1_euler_deg=(nod * 0.045 - breath * 0.33, lean * 0.055, turn * 0.10),
                chest_euler_deg=(nod * 0.06 - breath * 0.52, lean * 0.09, turn * 0.13),
                neck_euler_deg=(nod * 0.28 + breath * 0.38, lean * 0.31, turn * 0.31),
                head_euler_deg=(nod * 0.58 + breath * 0.48, lean * 0.51, turn * 0.39),
            )
            for side, sign, spread in (("L", 1, left), ("R", -1, right)):
                rig.set_arm_fk(
                    side,
                    upper_deg=(-3, sign * (66 - 0.65 * spread), -sign * (9 + 0.62 * spread)),
                    lower_deg=(0, 0, -sign * 12),
                    shoulder_deg=(0, sign * (6 - lift), -sign * 3),
                )
            for delay, controls in enumerate(groups):
                rig.keyframe_group(
                    frame, controls, offset=delay if 0 < frame < duration else 0, interpolation=None
                )
        rig.smooth_curves(cyclic=True)
        clip = rig.bake_to_clip_npz(name, 0, duration, None, loop=True, include_root_motion=False)
        tracks[name] = clip.rot_xyzw[:, [clip.bone_names.index(k) for k in SWING]]
    np.savez(work / "motion.npz", **tracks)


def _thin(times, rotations):
    """Reduce a 30 Hz quaternion stream with a 0.02 degree angular error bound."""
    keep = {0, len(times) - 1}
    spans = [(0, len(times) - 1)]
    q = rotations.astype(float)
    while spans:
        a, b = spans.pop()
        if b <= a + 1:
            continue
        t = ((times[a + 1 : b] - times[a]) / (times[b] - times[a]))[:, None]
        theta = math.acos(float(np.clip(q[a] @ q[b], -1, 1)))
        if theta < 1e-5:
            estimate = (1 - t) * q[a] + t * q[b]
        else:
            estimate = (np.sin((1 - t) * theta) * q[a] + np.sin(t * theta) * q[b]) / math.sin(theta)
        error = np.linalg.norm(q[a + 1 : b] - estimate, axis=1)
        if error.max() > math.radians(0.02) / 2:
            i = a + 1 + int(error.argmax())
            keep.add(i)
            spans.extend(((a, i), (i, b)))
    ids = sorted(keep)
    return times[ids], rotations[ids]


def _blender(work, stage):
    run_blender_script(
        Path(__file__).resolve(),
        [stage, str(work)],
        threads=4,
        cwd=ROOT,
        env={**os.environ, "TMPDIR": str(work), "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1"},
    )


def _portrait_sleeve(bone, rotations):
    """Lower the companion's arm arc while preserving the authored timing and twist.

    The original gesturing paws are out of frame. A relaxed, narrower range
    keeps an exposed sleeve end from entering a portrait at oblique angles.
    """
    sign = 1 if bone == "leftUpperArm" else -1
    x, y, z, w = rotations.T
    drop = -sign * np.degrees(2 * np.arctan2(z, w))
    half = -sign * np.radians(19 + 0.68 * (39 - drop)) / 2
    c, s = np.cos(half), np.sin(half)
    return _unit(np.column_stack((x * c - y * s, x * s + y * c, z * c + w * s, w * c - z * s)))


def _animations(work, rig, source, portrait):
    existing = {a["name"]: a for a in source.data["animations"]} if portrait.cat else {}
    authored = [k for k in STUDY_CLIPS if k not in existing]
    values = {}
    if authored:
        _json(work / "motion.json", {"nodes": source.data["nodes"], "clips": authored})
        _blender(work, "motion")
        with np.load(work / "motion.npz") as samples:
            values = dict(samples)
    doc = rig.doc
    doc.data["animations"] = []
    time_streams = {}
    for name in STUDY_CLIPS:
        curves = {}
        if name in existing:
            clip = existing[name]
            for c in clip["channels"]:
                node = source.data["nodes"][c["target"]["node"]]["name"]
                if node in SWING and c["target"]["path"] == "rotation":
                    sm = clip["samplers"][c["sampler"]]
                    _require(sm.get("interpolation", "LINEAR") == "LINEAR", "Unexpected source interpolation")
                    curves[node] = source.array(sm["input"]), source.array(sm["output"])
        else:
            times = np.arange(len(values[name]), dtype=np.float32) / 30
            curves = {n: (times, values[name][:, i]) for i, n in enumerate(SWING)}
        _require({"upperChest", "head"} <= curves.keys(), f"{name} is missing head motion")
        animation = {"name": name, "channels": [], "samplers": []}
        for bone, (times, rotations) in curves.items():
            if name in existing and bone.endswith("UpperArm"):
                rotations = _portrait_sleeve(bone, rotations)
            times, rotations = _thin(times, rotations)
            key = times.tobytes()
            if key not in time_streams:
                time_streams[key] = doc.add(times, "SCALAR", bounds=True)
            animation["channels"].append(
                {
                    "sampler": len(animation["samplers"]),
                    "target": {"node": rig.ids[bone], "path": "rotation"},
                }
            )
            animation["samplers"].append(
                {
                    "input": time_streams[key],
                    "output": doc.add(rotations, "VEC4"),
                    "interpolation": "LINEAR",
                }
            )
        doc.data["animations"].append(animation)
    return authored


def _for_blender(doc, path):
    """Transcode the actual delivery for Blender's uncompressed importer."""
    copy = deepcopy(doc)
    data = copy.data
    for view in copy.views:
        view.pop("extensions", None)
    for tex in data["textures"]:
        tex["source"] = tex.pop("extensions")["KHR_texture_basisu"]["source"]
    for i, image in enumerate(data["images"]):
        image.update(mimeType="image/png", bufferView=copy.view(_extract(_image_bytes(doc, i))))
    for key in ("extensionsUsed", "extensionsRequired"):
        data[key] = [k for k in data[key] if k not in ("EXT_meshopt_compression", "KHR_texture_basisu")]
    if not data["extensionsRequired"]:
        del data["extensionsRequired"]
    copy.write(path)


def framing(doc, portrait):
    """Place the +Z camera at the depth that clears the crown and shoulders."""
    _, world = hierarchy(doc.data["nodes"])
    positions = {node["name"]: mat[:3, 3] for node, mat in zip(doc.data["nodes"], world, strict=True)}
    eyes = np.mean([positions[s + "Eye"] for s in ("left", "right")], axis=0)
    shoulders = np.mean([positions[s + "UpperArm"] for s in ("left", "right")], axis=0)
    vertices = np.vstack(
        [doc.array(p["attributes"]["POSITION"]) for m in doc.data["meshes"] for p in m["primitives"]]
    )
    # Reserve some air above hair and ear tips. The near plane of the
    # shoulder line, below the collar, defines the lower edge.
    fov = 22.0
    slope = math.tan(math.radians(fov * 0.5))
    top = float(np.max(vertices[:, 1] + slope * np.hypot(vertices[:, 0], vertices[:, 2]))) + 0.027
    bottom = shoulders[1] - (0.37 if portrait.cat else 0.41) * (eyes[1] - shoulders[1])
    center = (top + bottom) / 2
    return {
        "eyeHeightM": float(eyes[1]),
        "crownHeightM": round(float(np.max(vertices[:, 1])), 4),
        "bustCenterY": float(center),
        "defaultCameraDistM": float((top - center) / slope),
        "cameraFovDeg": fov,
        "supportsCatExtras": portrait.cat,
    }


def _load_studio(work, frame, *, pixels=576, samples=16):
    import bpy
    from mathutils import Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 30
    bpy.ops.import_scene.gltf(filepath=str(work / "decoded.glb"), merge_vertices=False)
    arm = next(o for o in scene.objects if o.type == "ARMATURE")
    _require(arm.animation_data.action.name == "idle", "Expected the first clip to be idle")
    scene.frame_set(0)
    scene.render.engine = "CYCLES"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 4
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 3
    scene.cycles.transparent_max_bounces = 16
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.sample_clamp_indirect = 4.0
    scene.render.resolution_x = scene.render.resolution_y = pixels
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = -0.42
    scene.world = bpy.data.worlds.new("Portrait studio")
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.42, 0.47, 0.62, 1)
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.52
    center = frame["bustCenterY"]
    for name, xyz, size, energy, rgb in (
        ("Key", (-0.61, -0.72, 0.56), 0.67, 30, (1, 0.85, 0.73)),
        ("Fill", (0.58, -0.63, 0.14), 0.72, 13, (0.75, 0.87, 1)),
        ("Rim", (0.25, 0.45, 0.48), 0.38, 27, (0.74, 0.86, 1)),
    ):
        light = bpy.data.lights.new(name, "AREA")
        light.shape, light.size, light.energy, light.color = "DISK", size, energy, rgb
        obj = bpy.data.objects.new(name, light)
        scene.collection.objects.link(obj)
        obj.location = Vector((0, 0, center)) + Vector(xyz)
        obj.rotation_euler = (-Vector(xyz)).to_track_quat("-Z", "Y").to_euler()
    camera = bpy.data.cameras.new("Portrait")
    scene.camera = bpy.data.objects.new(camera.name, camera)
    scene.collection.objects.link(scene.camera)
    camera.sensor_fit = "VERTICAL"
    camera.sensor_height = 36
    camera.lens = 18 / math.tan(math.radians(frame["cameraFovDeg"] * 0.5))
    return scene, bpy.data.objects["Head"], arm


def _shoot(scene, frame, path, angle, weights, *, tight=False):
    import bpy
    from mathutils import Vector

    for obj in scene.objects:
        if obj.type == "MESH" and obj.data.shape_keys:
            for key in obj.data.shape_keys.key_blocks[1:]:
                key.value = weights.get(key.name, 0)
    turn = math.radians(angle)
    dist = frame["defaultCameraDistM"]
    target = Vector((0, 0, frame["bustCenterY"]))
    if tight:
        target.z = frame["eyeHeightM"] - 0.022
        dist *= 0.77 if frame["supportsCatExtras"] else 0.78
    scene.camera.location = target + Vector((math.sin(turn), -math.cos(turn), 0)) * dist
    scene.camera.rotation_euler = (target - scene.camera.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(path)
    bpy.context.view_layer.update()
    bpy.ops.render.render(write_still=True)


def _probe_regions(doc, portrait, blend):
    """Recover authored semantic groups on the decoded UV-split vertices.

    The delivery carries no expensive debug labels. Its source Head differs
    from the blend only by the study origin and duplicate UV/tangent seams.
    Match *every* vertex before treating a closed result as meaningful.
    """
    import bpy
    from mathutils.kdtree import KDTree

    from avatar_rig_kit._face3d import adjacency, coordinates, islands

    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False, use_scripts=False)
    source = bpy.data.objects["Head"]
    mesh = source.data
    attrs, faces, keys = primitive(doc, "Head")
    pos = attrs["POSITION"]
    xyz = coordinates(mesh.vertices)[:, [0, 2, 1]] * [1, 1, -1]
    offset = pos.min(0) - xyz.min(0)
    tree = KDTree(len(xyz))
    for i, v in enumerate(xyz):
        tree.insert(v + offset, i)
    tree.balance()
    matches = [tree.find(v) for v in pos]
    ids = np.array([idx for _, idx, _ in matches])
    _require(
        max(dist for _, _, dist in matches) < 1e-6 and len(set(ids)) == len(xyz),
        "Could not map packed vertices to the authoring mesh",
    )
    groups = defaultdict(set)
    for v in mesh.vertices:
        for g in v.groups:
            if g.weight > 0:
                groups[source.vertex_groups[g.group].name].add(v.index)
    # Flood the inner lining from the tongue, stopping at the lip contact
    # loop. The hero uses a detached tongue with a separate cavity tag.
    seam = groups["_face_lip_seam"]
    adjacent = adjacency(mesh)
    parts = sorted(islands(set(range(len(xyz))) - seam, adjacent), key=len, reverse=True)
    skin = parts[0] | seam
    mouth = groups["MouthCavity"] | groups["_face_teeth"]
    for part in parts[1:]:
        if part & groups["_face_tongue"]:
            mouth |= part
    eyes = groups["_face_eye"] if portrait.cat else groups["GlobeLeft"] | groups["GlobeRight"]
    _require(seam and eyes and mouth and not (skin & mouth), "Incomplete source face regions")
    # Leave out glasses, brows and detached lashes. Only real eyelid and lip
    # geometry may occlude an interior triangle.
    faces = faces[np.isin(ids[faces], list(skin | mouth | eyes)).all(1)]
    eye_faces = np.isin(ids[faces], list(eyes)).all(1)
    mouth_faces = np.isin(ids[faces], list(mouth)).any(1)
    # face_rig3d.tag_face_parts tags the socket wall AND the outer eyelid
    # contact ring as _face_eye. The ring is the boundary adjacent to skin.
    # Keep its bevel triangles in the BVH and distinguish the two surfaces
    # at the actual hit point. The hero's detached globes have no such rim.
    rim = {i for i in eyes & skin if not set(adjacent[i]) <= eyes} if portrait.cat else set()
    rim_vertices = np.isin(ids[faces], list(rim))
    return pos, faces, keys, eye_faces, mouth_faces, rim_vertices


def _seal_qa(doc, portrait, blend, pitch=0.00005):
    """Scan open controls, blink, winks and sealed lips with the same front rays."""
    from mathutils.bvhtree import BVHTree

    pos, faces, keys, eye_faces, mouth_faces, rim = _probe_regions(doc, portrait, blend)
    bevel = eye_faces & rim.any(1)
    points = hierarchy(doc.data["nodes"])[1][:, :3, 3]
    eyes = points[[_palette(doc).index(k) for k in ("leftEye", "rightEye")]]
    w, h = (0.031, 0.025) if portrait.cat else (0.022, 0.012)
    mouth = (eyes[:, 0].mean(), 1.318 if portrait.cat else 1.55296)
    windows = [(*eye[:2], w, h) for eye in eyes] + [(*mouth, 0.023, 0.011)]
    head = next(m for m in doc.data["meshes"] if m["name"] == "Head")
    rest = dict(zip(head["extras"]["targetNames"], head["weights"], strict=True))
    tests = {
        "open": {"jawOpen": 1},
        "neutral": rest,
        "both": {"eyeBlinkLeft": 1, "eyeBlinkRight": 1, "mouthClose": 1},
        "left": {"eyeBlinkLeft": 1, "mouthClose": 1},
        "right": {"eyeBlinkRight": 1, "mouthClose": 1},
    }
    samples, rays = {}, 0
    rim_contacts, missed = [], 0
    for label, channels in tests.items():
        vertices = pos + sum(keys[k] * weight for k, weight in channels.items())
        tree = BVHTree.FromPolygons(vertices.tolist(), faces.tolist(), all_triangles=True)
        # Linear interpolation of a per-vertex lid mask, identical to an
        # orthographic rasterizer. A majority wall contribution is interior.
        lid = {}
        for j in np.flatnonzero(bevel):
            xy = np.column_stack((vertices[faces[j], :2], np.ones(3)))
            lid[j] = np.linalg.lstsq(xy, rim[j].astype(float), rcond=None)[0].tolist()
        hits = []
        for i, (x, y, width, height) in enumerate(windows):
            interior = eye_faces if i < 2 else mouth_faces
            closed_eye = i < 2 and label in ("both", ("left", "right")[i])
            count = 0
            for u in np.arange(-width, width, pitch) + x:
                for v in np.arange(-height, height, pitch) + y:
                    loc, _, index, _ = tree.ray_cast((u, v, 0.30), (0, 0, -1))
                    rays += 1
                    if index is None or loc.z < 0:
                        missed += 1
                    elif interior[index]:
                        if i < 2 and index in lid:
                            a, b, c = lid[index]
                            weight = float(a * loc.x + b * loc.y + c)
                            if weight > 0.5:
                                if closed_eye:
                                    rim_contacts.append(weight)
                                continue
                        count += 1
            hits.append(count)
        samples[label] = dict(zip(("leftEye", "rightEye", "mouth"), hits, strict=True))
    return {
        "rays": rays,
        "rayPitchM": pitch,
        "samples": samples,
        "eyeInteriorTriangles": int((eye_faces & ~bevel).sum()),
        "lidBevelTriangles": int(bevel.sum()),
        "closedLidRimContacts": len(rim_contacts),
        "minClosedRimWeight": min(rim_contacts, default=None),
        "missedRays": missed,
        "mouthInteriorTriangles": int(mouth_faces.sum()),
        "ok": missed == 0
        and all(samples["open"].values())
        and not any(samples["both"].values())
        and not samples["neutral"]["mouth"]
        and all(
            not samples[side][side + "Eye"]
            and samples[side][other + "Eye"] > 0
            and not samples[side]["mouth"]
            for side, other in (("left", "right"), ("right", "left"))
        ),
    }


def _bilateral(**weights):
    return {k + side: v for k, v in weights.items() for side in ("Left", "Right")}


def _views(doc, portrait):
    head = next(m for m in doc.data["meshes"] if m["name"] == "Head")
    rest = {k: v for k, v in zip(ARKIT_NAMES, head["weights"], strict=True) if v}
    smile = {
        **_bilateral(mouthSmile=0.73, cheekSquint=0.27, mouthDimple=0.3),
        "browInnerUp": 0.28,
        "jawOpen": 0.09 if portrait.cat else 0.0,
        "mouthClose": 0.0 if portrait.cat else 0.20,
    }
    surprise = {
        **_bilateral(eyeWide=0.86, browOuterUp=0.6),
        "jawOpen": 0.38,
        "browInnerUp": 0.65,
        "mouthFunnel": 0.22,
    }
    if portrait.cat:
        surprise["earFlatten"] = 0.42
        smile.update(earTwitchLeft=0.75, tailWagRight=0.70)
    return [
        ("Front", 0, rest),
        ("3/4 Left", 35, rest),
        ("3/4 Right", -35, rest),
        ("Profile", 90, rest),
        ("Smile", 0, smile),
        ("Blink", 0, {**_bilateral(eyeBlink=1), "mouthClose": 1, "browInnerUp": 0.32}),
        ("Jaw Open / Talk", 0, {"jawOpen": 0.74, "browInnerUp": 0.28, **_bilateral(mouthSmile=0.12)}),
        ("Surprised", 0, surprise),
    ]


def _face_qa(doc, portrait, head, arm):
    """Use the face3d_qa geometry checks that apply to a cropped, skinned bust."""
    import bpy

    from avatar_rig_kit import face3d_qa as qa

    report = {"checks": {}, "metrics": {}}
    checks = report["checks"]
    arm.data.pose_position = "REST"
    bpy.context.view_layer.update()
    basis, deltas = qa._read_shapes(head.data.shape_keys, report)
    _, world = hierarchy(doc.data["nodes"])
    cx = np.mean([world[_palette(doc).index(k), 0, 3] for k in ("leftEye", "rightEye")])
    qa._check_mouth(
        head,
        {
            "parts": {"head_shell": list(range(len(basis)))},
            "head_frame": {"head_cx": float(cx), "mouth_z": 1.318 if portrait.cat else 1.55296},
        },
        report,
    )
    arm.data.pose_position = "POSE"
    bpy.context.view_layer.update()
    _, _, packed = primitive(doc, "Head")
    checks["exact_arkit52"] = tuple(deltas) == tuple(packed) == ARKIT_NAMES
    checks["distinct"] = len({d.tobytes() for d in deltas.values()}) == len(ARKIT_NAMES)
    checks["packed_shape_agreement"] = all(
        np.allclose(d, packed[k][:, [0, 2, 1]] * [1, -1, 1], rtol=0, atol=1e-6) for k, d in deltas.items()
    )
    body = bpy.data.objects["Body_Bust"]
    n_body = len(body.data.shape_keys.key_blocks) - 1 if body.data.shape_keys else 0
    budget = qa.split_budget(len(basis), len(deltas), n_body)
    report["metrics"]["split"] = budget
    checks["split_head"] = budget["passed"] and budget["head_morph_vram_mib"] <= 5.8
    _require(all(checks.values()), f"face3d_qa checks failed {checks}")
    return report


def _qa_worker(work):
    """Blender worker. Check the delivered mesh and render each study view."""
    import bpy

    job = json.loads((work / "studio.json").read_text())
    portrait = PORTRAITS[job["id"]]
    doc = read_glb(work / portrait.filename)
    seals = _seal_qa(doc, portrait, Path(job["labels"]))
    _require(seals["ok"], f"Seal check failed {seals}")
    frame = framing(doc, portrait)
    scene, head, arm = _load_studio(work, frame, pixels=job["pixels"], samples=job["samples"])
    face = _face_qa(doc, portrait, head, arm)
    scene.frame_set(0)
    render = {
        "blender": bpy.app.version_string,
        "engine": scene.render.engine,
        "samples": scene.cycles.samples,
        "tilePixels": scene.render.resolution_x,
        "views": [],
    }
    # Keep the turntable and seal view stable. Exercise the actual action
    # stack together with the facial controls in the other three close-ups.
    poses = {"Smile": ("wave", 0.41), "Jaw Open / Talk": ("talk_ask", 0.47), "Surprised": ("surprised", 0.29)}
    for i, (label, angle, weights) in enumerate(_views(doc, portrait)):
        clip, fraction = poses.get(label, ("idle", 0))
        action = bpy.data.actions[clip]
        arm.animation_data.action = action
        scene.frame_set(int(fraction * action.frame_range[-1]))
        tight = i >= 4 and not (portrait.cat and label == "Surprised")
        _shoot(scene, frame, work / f"view-{i}.png", angle, weights, tight=tight)
        render["views"].append(
            {
                "label": label,
                "yawDeg": angle,
                "closeUp": tight,
                "weights": weights,
                "clip": clip,
                "frame": scene.frame_current,
            }
        )
    _json(work / "face.json", {"face3d_qa": face, "sealScan": seals, "render": render})


def _resident(doc, verified):
    """Budget the decoded render buffers and a small independent studio rig.

    Use 8 bpp for every block-compressed map (including all mip levels),
    widened integer joint indices, and dense RGBA32F morph layers. Excludes
    the host's swapchain, viewport attachments and driver overhead.
    """

    def stream(index, joints=False):
        a = doc.accessors[index]
        width = WIDTHS[a["type"]]
        size = 4 if joints else np.dtype(DTYPES[a["componentType"]]).itemsize
        return (a["count"] * width * size + 3) & ~3

    geometry, morphs = 0, {}
    for mesh in doc.data["meshes"]:
        (primitive,) = mesh["primitives"]
        attrs = primitive["attributes"]
        geometry += stream(primitive["indices"])
        geometry += sum(stream(index, name == "JOINTS_0") for name, index in attrs.items())
        n = doc.accessors[attrs["POSITION"]]["count"]
        morphs[mesh["name"]] = n * 16 * len(primitive.get("targets", ()))
    count = len(_palette(doc))
    side = max(4, math.ceil(math.sqrt(4 * count) / 4) * 4)
    # One shared inverse bind table, plus a bone texture per skinned draw.
    rig = count * 64 + side * side * 16 * len(morphs)
    allocated = {
        "textures8bppMipBytes": verified["vram"]["block8bppBytes"],
        "verticesAndIndicesBytes": geometry,
        "denseMorphBytes": sum(morphs.values()),
        "skinBytes": rig,
        "studioReserveBytes": 256 * 1024,
    }
    total = sum(allocated.values())
    _require(total <= 22_000_000, f"Portrait needs {total} bytes of scene memory")
    return {
        "totalBytes": total,
        **allocated,
        "morphBytesByMesh": morphs,
        "scope": "Compressed texture residency, GPU geometry, skin, morph layers and 256 KiB for studio lighting and uniforms. Excludes swapchain, framebuffers and driver overhead.",
    }


def _check_rig(doc, verified):
    (skin,) = doc.data["skins"]
    names = _palette(doc)
    _require(set(CORE) <= set(names) and names[0] == "root", "Incomplete upper body")
    _, world = hierarchy(doc.data["nodes"])
    inv = doc.array(skin["inverseBindMatrices"])
    _require(np.allclose(world[skin["joints"]] @ inv, np.eye(4), atol=1e-6), "Invalid inverse bind")
    vrm = verified["vrm"]
    humanoid = vrm["humanoidBones"]
    _require(
        vrm["nodeConstraintCount"] == 2 and not vrm["invalidNodeReferences"], "Missing twist constraints"
    )
    _require(all(humanoid.get(k) == names.index(k) for k in CORE[1:]), "Invalid humanoid map")
    weights = np.zeros(len(names))
    for mesh in doc.data["meshes"]:
        attrs = mesh["primitives"][0]["attributes"]
        j, w = (doc.array(attrs[k]) for k in ("JOINTS_0", "WEIGHTS_0"))
        _require(j.shape == w.shape and j.shape[1] == 4 and j.max() < len(names), "Invalid skin streams")
        _require(np.allclose(w.sum(1), 1) and not j[w == 0].any(), "Unnormalized or unused skin slots")
        weights += np.bincount(j.ravel(), weights=w.ravel(), minlength=len(weights))
    springs = doc.data["extensions"]["VRMC_springBone"]["springs"]
    driven = [j["node"] for s in springs for j in s["joints"][:-1]]
    driven.extend(names.index(side + "Eye") for side in ("left", "right"))
    _require(springs and (weights[driven] > 0).all(), "Missing gaze or spring influences")
    return {
        "standard": "humanoid-rig-v1-bust",
        "bones": names,
        "hasGazeJoints": True,
        "springBoneChains": [s["name"] for s in springs],
    }


def _check_meshes(doc, portrait, verified):
    meshes = {m["name"]: m for m in doc.data["meshes"]}
    expected = {"Head", "Body_Bust"} | ({"Ears_Tail"} if portrait.cat else {"Scalp", "Cards"})
    _require(set(meshes) == expected, "Unexpected bust mesh")
    for name, mesh in meshes.items():
        (prim,) = mesh["primitives"]
        expected = {"Head": ARKIT_NAMES, "Ears_Tail": CAT_EXTRAS}.get(name, ())
        _require(tuple(mesh.get("extras", {}).get("targetNames", ())) == expected, "Wrong morph names")
        targets = prim.get("targets", [])
        _require(
            len(targets) == len(expected) and all(set(t) == {"POSITION"} for t in targets),
            f"Unexpected targets on {name}",
        )
        deltas = [doc.array(t["POSITION"]) for t in targets]
        _require(all(np.isfinite(d).all() and np.abs(d).max() > 1e-5 for d in deltas), "Empty morph")
        _require(len({d.tobytes() for d in deltas}) == len(expected), "Duplicate morph")
    for t in verified["textures"]:
        color = t["roles"] == ["color"]
        ktx = t["ktx2"]
        _require(
            (ktx["codec"], ktx["transferName"]) == (("ETC1S", "srgb") if color else ("UASTC", "linear")),
            f"Invalid texture encoding for {t['name']}",
        )
        _require(ktx["levels"] == ktx["expectedLevels"], "Incomplete mip pyramid")
    main = {t["name"]: (t["width"], t["height"]) for t in verified["textures"]}
    size = (2048, 2048) if portrait.cat else PORTRAIT_SIZE
    _require(all(main[k] == size for k in ("Albedo", "Normal", "ORM")), "Missing 2K texture")
    if not portrait.cat:
        cards = meshes["Cards"]["primitives"][0]
        mat = doc.data["materials"][cards["material"]]
        _require(
            mat["alphaMode"] == "MASK"
            and "_PROXY_NORMAL" in cards["attributes"]
            and main["Cards_ColorAlpha"] == (1024, 1024),
            "Incomplete hair cards",
        )


def _manifest(path, doc, portrait, verified, memory):
    from jsonschema import Draft202012Validator

    _check_meshes(doc, portrait, verified)
    head = verified["geometry"]["splitHead"]
    _require(path.stat().st_size == verified["bytes"] <= portrait.limit, "GLB size limit exceeded")
    _require(head["vertices"] <= 7000 and head["morphVramMiB"] <= 5.8, "Split-Head budget exceeded")
    _require(memory["morphBytesByMesh"]["Head"] == head["morphVramBytes"], "Morph allocation mismatch")
    data = {
        "schemaVersion": "1.0.0",
        "id": portrait.id,
        "displayName": portrait.title,
        "style": "stylized",
        "version": "1.0.0",
        "glbUrl": path.name,
        "privacyZone": "public_asset",
        "sha256": asset_library.compute_sha256(path),
        "geometry": {
            "headVertices": head["vertices"],
            "morphTargetCount": head["morphTargetCount"],
            "morphVramMiB": head["morphVramMiB"],
            "glbSizeMB": verified["bytes"] / 1e6,
            "sceneVramBudgetMB": memory["totalBytes"] / 1e6,
            "bodyBustMorphs": 0,
            "hasHairCards": not portrait.cat,
            "hasEyeCornea": False,
            "hasTearLine": False,
            "has3dLashes": True,
            "has3dBrows": True,
        },
        "rig": _check_rig(doc, verified),
        "clips": verified["animations"]["names"],
        "framing": framing(doc, portrait),
        "materials": {
            "skinShader": "avatar",
            "eyeShader": "avatar",
            "hairShader": "pbr" if portrait.cat else "avatar-hair",
            "defaultHairAlphaMode": "opaque" if portrait.cat else "mask",
        },
    }
    Draft202012Validator(json.loads(SCHEMA.read_text())).validate(data)
    return data


def _track(times, quats, samples):
    """glTF LINEAR interpolation for rotation tracks uses shortest-arc slerp."""
    _require(len(times) == len(quats) >= 2 and np.all(np.diff(times) > 0), "Invalid sampler times")
    _require(np.allclose(np.linalg.norm(quats, axis=1), 1, atol=1e-5), "Non-unit rotation keys")
    hi = np.clip(times.searchsorted(samples), 1, len(times) - 1)
    a, b = quats[hi - 1].astype(float), quats[hi].astype(float)
    u = np.clip((samples - times[hi - 1]) / (times[hi] - times[hi - 1]), 0, 1)[:, None]
    dots = (a * b).sum(axis=1)
    b[dots < 0] *= -1
    theta = np.arccos(np.clip(np.abs(dots), 0, 1))[:, None]
    # The common slerp denominator cancels on normalization. Use lerp for
    # identical and very close orientations to avoid zero length quaternions.
    return _unit(
        np.where(theta < 1e-5, a * (1 - u) + b * u, np.sin((1 - u) * theta) * a + np.sin(u * theta) * b)
    )


def _motion_qa(doc, portrait):
    """Check the projected crop and crown over the baked motion at 30 Hz.

    For any camera yaw, depth relative to the center is bounded by the XZ
    radius. Use the least favorable depth for each vertex independently.
    Secondary springs and user-driven facial expressions are at rest.
    """
    frame = framing(doc, portrait)
    slope = math.tan(math.radians(frame["cameraFovDeg"] * 0.5))
    half = frame["defaultCameraDistM"] * slope
    bottom, top = frame["bustCenterY"] - half, frame["bustCenterY"] + half
    meshes = {m["name"]: primitive(doc, m["name"])[0] for m in doc.data["meshes"]}
    body = meshes["Body_Bust"]
    x, y, _ = body["POSITION"].T
    # Include the recessed cap centers as well as every newly cut edge.
    rim = (np.abs(x) >= portrait.sleeve - 0.002) | (y <= portrait.waist + 0.007)
    crown_y = max(a["POSITION"][:, 1].max() for a in meshes.values()) - 0.08

    def probes(name):
        return np.concatenate(
            [body[name][rim]] + [a[name][a["POSITION"][:, 1] >= crown_y] for a in meshes.values()]
        )

    coords = probes("POSITION")
    points = np.column_stack((coords, np.ones(len(coords))))
    joints, weights = probes("JOINTS_0"), probes("WEIGHTS_0")
    skin = doc.data["skins"][0]
    inv = doc.array(skin["inverseBindMatrices"])
    split = int(rim.sum())
    results = {}
    for clip in doc.data["animations"]:
        nodes = deepcopy(doc.data["nodes"])
        tracks = {}
        for c in clip["channels"]:
            node = c["target"]["node"]
            sampler = clip["samplers"][c["sampler"]]
            _require(
                nodes[node]["name"] in SWING
                and c["target"]["path"] == "rotation"
                and sampler.get("interpolation", "LINEAR") == "LINEAR",
                "Unexpected study channel",
            )
            tracks[node] = doc.array(sampler["input"]), doc.array(sampler["output"])
        duration = float(max(t[-1] for t, q in tracks.values()))
        times = np.linspace(0, duration, round(30 * duration) + 1)
        rotations = {i: _track(t, q, times) for i, (t, q) in tracks.items()}
        # VRMC roll constraints in this rig extract local X twist.
        for i, node in enumerate(nodes):
            if "VRMC_node_constraint" in node.get("extensions", {}):
                roll = node["extensions"]["VRMC_node_constraint"]["constraint"]["roll"]
                q = rotations[roll["source"]]
                angle = roll["weight"] * np.arctan2(q[:, 0], q[:, 3])
                rotations[i] = np.column_stack((np.sin(angle), np.zeros((len(q), 2)), np.cos(angle)))
        lower, upper = math.inf, math.inf
        for sample in range(len(times)):
            for i, track in rotations.items():
                nodes[i]["rotation"] = track[sample]
            transform = hierarchy(nodes)[1][skin["joints"]] @ inv
            x, y, z = np.einsum("nkij,nj,nk->in", transform[joints, :3], points, weights)
            projected = y + slope * np.hypot(x, z)
            lower = min(lower, bottom - float(projected[:split].max()))
            upper = min(upper, top - float(projected[split:].max()))
        _require(min(lower, upper) > 0, f"Camera crop failed during {clip['name']}")
        results[clip["name"]] = {
            "durationS": duration,
            "samples": len(times),
            "minCapClearanceM": lower,
            "minCrownClearanceM": upper,
            "channels": len(tracks),
        }
    return results


def _sheet(work, portrait, manifest, render):
    """Lay out eight unretouched Cycles views against a soft studio backdrop."""
    from PIL import Image, ImageDraw, ImageFont

    px = render["tilePixels"]
    margin, gap, title, caption = px // 18, px // 40, px // 5, px // 10
    width = 4 * px + 3 * gap + 2 * margin
    height = title + 2 * (px + caption) + gap + margin
    board = Image.new("RGB", (width, height), "#101720")
    ink = ImageDraw.Draw(board)
    bright, dim = "#f3f5f6", "#becbd7"
    accent = "#cce18f" if portrait.cat else "#f1c483"

    def font(size, bold=False):
        family = "Arial Bold.ttf" if bold else "Arial.ttf"
        try:
            return ImageFont.truetype(str(Path("/System/Library/Fonts/Supplemental") / family), size)
        except OSError:
            return ImageFont.load_default(size=size)

    label_font, small_font = font(px // 24, True), font(px // 29)
    ink.text((margin, title // 2), portrait.title, font=font(px // 12, True), fill=bright, anchor="lm")
    geo = manifest["geometry"]
    details = (
        f"{geo['headVertices']:,} head vertices     /     {geo['morphTargetCount']} ARKit channels"
        f"     /     {len(manifest['clips'])} study clips"
    )
    ink.text((width - margin, title // 2), details, font=font(px // 25), fill=dim, anchor="rm")

    y, x = np.mgrid[:px, :px] / px
    fade = np.exp(-3.1 * ((x - 0.5) ** 2 + (y - 0.60) ** 2))[:, :, None]
    color = np.array([38, 41, 61] if portrait.cat else [24, 42, 52])
    backdrop = Image.fromarray((color + fade * [63, 71, 75]).astype("uint8"))
    for i, view in enumerate(render["views"]):
        x = margin + (i % 4) * (px + gap)
        y = title + (i // 4) * (px + caption + gap)
        tile = Image.open(work / f"view-{i}.png").convert("RGBA")
        alpha = tile.getchannel("A")
        _require(tile.size == (px, px) and alpha.getextrema() == (0, 255), "Invalid portrait render")
        board.paste(backdrop, (x, y))
        board.paste(tile, (x, y), alpha)
        cy = y + px + caption // 2
        ink.text((x, cy), f"{i + 1:02}", font=small_font, fill=accent, anchor="lm")
        ink.text((x + px // 14, cy), view["label"], font=label_font, fill=bright, anchor="lm")
    board.save(work / SHEET)
    render.update(sheet=SHEET, width=width, height=height, sha256=asset_library.compute_sha256(work / SHEET))


def _verify_payload(path, portrait):
    verified = verify_glb(path, portrait)
    doc = read_glb(path)
    memory = _resident(doc, verified)
    manifest = _manifest(path, doc, portrait, verified, memory)
    metrics = {
        "id": portrait.id,
        "sha256": manifest["sha256"],
        "glbBytes": verified["bytes"],
        "verifyGlbFile": verified,
        "framing": manifest["framing"],
        "sceneVram": memory,
        "clipClearance30Hz": _motion_qa(doc, portrait),
    }
    return doc, manifest, metrics


def verify_delivery(folder, portrait):
    """Recheck the shipped GLB against its manifest, QA report and sheet."""
    from jsonschema import Draft202012Validator
    from PIL import Image

    path = folder / portrait.filename
    _validate_ktx(path)
    _, expected, metrics = _verify_payload(path, portrait)
    manifest = json.loads((folder / MANIFEST).read_text())
    report = json.loads((folder / REPORT).read_text())
    Draft202012Validator(json.loads(SCHEMA.read_text())).validate(manifest)
    _require(manifest == expected, "Manifest does not match the GLB")
    for clip, measured in metrics.pop("clipClearance30Hz").items():
        recorded = report["clipClearance30Hz"][clip]
        _require(
            all(math.isclose(recorded[k], v, abs_tol=1e-7) for k, v in measured.items()),
            f"Stale motion QA for {clip}",
        )
    for key, value in metrics.items():
        if key == "framing" and "crownHeightM" not in report[key]:
            _require(
                all(report[key][k] == value[k] for k in report[key]),
                "QA metric does not match the GLB (framing)",
            )
        else:
            _require(report[key] == value, f"QA metric does not match the GLB ({key})")
    _require(
        report["ok"] and report["sealScan"]["ok"] and all(report["face3d_qa"]["checks"].values()),
        "Failed QA report",
    )
    render = report["render"]
    _require(render["sha256"] == asset_library.compute_sha256(folder / SHEET), "QA sheet hash mismatch")
    with Image.open(folder / SHEET) as image:
        _require(image.size == (render["width"], render["height"]), "QA sheet size mismatch")
        image.verify()
    return manifest


def _bake(work, root, portrait):
    paths = _sources(portrait, root)
    doc, source, rig, cuts = _assemble(portrait, paths)
    authored = _animations(work, rig, source, portrait)
    doc.write(work / "input.glb")
    path = work / portrait.filename
    packed = _pack_cli(
        work, "pack", "--input", work / "input.glb", "--output", path, "--preset", PRESET, "--max-size", 2048
    )
    _require(set(VRM_EXTENSIONS) <= set(packed["vrmExtensionsPreserved"]), "Pack dropped VRM metadata")
    corrected = _validate_ktx(path, set_primaries=True)
    decoded, manifest, report = _verify_payload(path, portrait)
    # Packing must leave the desktop face geometry and every delta untouched.
    original, _, deltas = primitive(source, "Head")
    actual, _, keys = primitive(decoded, "Head")
    _require(
        np.array_equal(original["POSITION"], actual["POSITION"])
        and all(np.array_equal(deltas[k], keys[k]) for k in ARKIT_NAMES),
        "The packed desktop face changed",
    )
    report.update(
        sources={
            role: {"path": src.relative_to(root).as_posix(), "sha256": asset_library.compute_sha256(src)}
            for role, src in paths.items()
        },
        pack={
            "preset": PRESET,
            "preserved": packed["vrmExtensionsPreserved"],
            "ktxValidated": len(decoded.data["images"]),
            "linearPrimariesCorrected": corrected,
        },
        cuts=cuts,
        waistM=portrait.waist,
        sleeveXM=portrait.sleeve,
        retainedClips=[k for k in STUDY_CLIPS if k not in authored],
        controlRigClips=authored,
        desktopHeadAndDeltasExact=True,
        extraMorphs={"Ears_Tail": list(CAT_EXTRAS)} if portrait.cat else {},
    )
    print(f"{portrait.id} passed packing and rig checks. Rendering the decoded delivery.", flush=True)
    _for_blender(decoded, work / "decoded.glb")
    _json(
        work / "studio.json",
        {"id": portrait.id, "labels": str(paths["labels"]), "pixels": 736, "samples": 48},
    )
    _blender(work, "qa")
    report.update(json.loads((work / "face.json").read_text()))
    _sheet(work, portrait, manifest, report["render"])
    report["ok"] = True
    _json(work / MANIFEST, manifest)
    _json(work / REPORT, report)
    return manifest


def bake(portrait, assets_dir=None):
    """Generate a self-contained public portrait. Never update the shared catalog."""
    root = asset_library.resolve_foundry_assets_dir(assets_dir)
    folder = root / "tutors" / portrait.id
    _require(folder.resolve() == folder, "Refusing to follow a symlinked delivery directory")
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".bake-", dir=folder) as tmp:
        work = Path(tmp)
        manifest = _bake(work, root, portrait)
        for name in (portrait.filename, SHEET, REPORT, MANIFEST):
            (work / name).replace(folder / name)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets-dir",
        type=Path,
        help="Shared asset library (defaults to FOUNDRY_ASSETS_DIR or the workspace cache)",
    )
    parser.add_argument("--tutor", choices=tuple(PORTRAITS), help="Bake just one ID (defaults to both)")
    parser.add_argument(
        "--verify-only", action="store_true", help="Recheck existing deliveries without running Blender"
    )
    args = parser.parse_args(argv)
    root = asset_library.resolve_foundry_assets_dir(args.assets_dir)
    for p in PORTRAITS.values():
        if args.tutor and args.tutor != p.id:
            continue
        folder = root / "tutors" / p.id
        manifest = verify_delivery(folder, p) if args.verify_only else bake(p, root)
        print(
            json.dumps(
                {
                    "id": p.id,
                    "sheet": str(folder / SHEET),
                    "sha256": manifest["sha256"],
                    "geometry": manifest["geometry"],
                    "framing": manifest["framing"],
                },
                indent=2,
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    if not __package__ and "--" in sys.argv:
        stage, directory = sys.argv[sys.argv.index("--") + 1 :]
        {"motion": _author_motion, "qa": _qa_worker}[stage](Path(directory))
    else:
        raise SystemExit(main())
