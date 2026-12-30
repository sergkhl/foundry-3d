"""Lossless Meshopt delivery with one external set of KHR_texture_basisu images."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .. import _tooling as tools
from .._gltf import ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER, Document, read_glb_chunks, write_glb_chunks
from .atlas_baker import GROOM_MAPS, HAIR_CUTOFF
from .build import BUDGETS, TUCKS, swing
from .styles import STYLES


def _material(data):
    data["extensionsRequired"].append("KHR_texture_basisu")
    data["extensionsUsed"].append("KHR_texture_basisu")
    data["images"], data["textures"] = [], []
    data["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
    for i, name in enumerate(GROOM_MAPS):
        data["images"].append({"name": name, "uri": f"{name}.ktx2", "mimeType": "image/ktx2"})
        data["textures"].append(
            {"name": name, "sampler": 0, "extensions": {"KHR_texture_basisu": {"source": i}}}
        )
    data["materials"] = [
        {
            "name": "Hair_Cards",
            "alphaMode": "MASK",
            "alphaCutoff": HAIR_CUTOFF,
            "doubleSided": True,
            "normalTexture": {"index": 1, "scale": 0.085},
            "occlusionTexture": {"index": 2, "strength": 0.38},
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicFactor": 0,
                "roughnessFactor": 0.68,
                "metallicRoughnessTexture": {"index": 2},
            },
            "extras": {
                "flowMap": "hair_flow",
                "depthMap": "hair_depth",
                "depthMapChannels": "rgb",
                "depthPacking": ["depth", "ambientOcclusion", "strandId"],
                "flowPacking": ["flowU", "flowV", "normalZ"],
                "celAlphaMode": "opaque",
            },
        }
    ]


def _spring_rig(doc, chains, head, style):
    """Use the rest head as the sole root. Child offsets are relative, binds are global."""
    nodes = doc.data["nodes"]
    nodes.append({"name": "head", "translation": head.tolist(), "children": []})
    pivots = [head]
    springs = []
    for i, chain in enumerate(chains):
        parent = 0
        joints = []
        loose = style in (STYLES[2], STYLES[5]) and i >= 2
        for j, point in enumerate(chain):
            idx = len(nodes)
            nodes[parent].setdefault("children", []).append(idx)
            nodes.append({"name": f"hair_{i:02d}_{j}", "translation": (point - pivots[parent]).tolist()})
            parent = idx
            pivots.append(point)
            a = swing(style, i) * (1 + j * 0.45)
            if j == 0:
                limit = {"cone": {"angle": a}}
            elif j == 1:
                limit = {"spherical": {"pitch": [-a * 0.56, a * 0.77], "yaw": [-a, a]}}
            else:
                limit = {"hinge": {"angle": a}}
            joints.append(
                {
                    "node": idx,
                    "hitRadius": 0.003,
                    "stiffness": (1.7 if loose else 2.75) - 0.2 * j,
                    "gravityPower": 0.016 if loose else 0.007,
                    "gravityDir": [0, -1, 0],
                    "dragForce": 0.49 if loose else 0.62,
                    "extensions": {"VRMC_springBone_limit": {"specVersion": "1.0", "limit": limit}},
                }
            )
        springs.append({"name": f"{style}_{i:02d}", "joints": joints, "colliderGroups": [0]})
    colliders = []
    for offset, tail, radius in [
        ([0, 0.044, 0.003], [0, 0.12, 0.003], 0.068),
        ([0, 0.046, 0.042], [0, 0.084, 0.042], 0.054),
        ([0, 0.016, -0.012], [0, -0.098, -0.031], 0.049),
    ]:
        colliders.append(
            {"node": 0, "shape": {"capsule": {"offset": offset, "tail": tail, "radius": radius}}}
        )
    doc.data["extensions"] = {
        "VRMC_springBone": {
            "specVersion": "1.0",
            "springs": springs,
            "colliders": colliders,
            "colliderGroups": [{"name": "Head and neck", "colliders": [0, 1, 2]}],
        }
    }
    ibm = np.tile(np.eye(4), (len(nodes), 1, 1))
    ibm[:, :3, 3] = -np.asarray(pivots)
    doc.data["skins"] = [
        {
            "name": "Hair",
            "skeleton": 0,
            "joints": list(range(len(nodes))),
            "inverseBindMatrices": doc.add(ibm, "MAT4"),
        }
    ]
    # VRM solves segments, so the last weighted joint needs a tip to
    # activate its hinge. Tips are neither skinned nor duplicate pivots.
    for i, (spring, chain) in enumerate(zip(springs, chains, strict=True)):
        last = spring["joints"][-1]["node"]
        nodes[last]["children"] = [len(nodes)]
        spring["joints"].append({"node": len(nodes), "hitRadius": 0.002})
        # The last segment points inward at the nape. Limit the unweighted
        # handle to 30 mm so the neck capsule does not preload the hinge.
        arm = chain[-1] - chain[-2]
        tip = arm * min(0.9, 0.030 / np.linalg.norm(arm))
        nodes.append({"name": f"hair_{i:02d}_tip", "translation": tip.tolist()})


def _write_geometry(path, prefix, style):
    meta = json.loads(prefix.with_suffix(".json").read_text())
    doc = Document()
    doc.data["extensionsUsed"] = ["VRMC_springBone", "VRMC_springBone_limit"]
    doc.data["materials"] = [{"name": "Hair_Cards"}]
    with np.load(prefix.with_suffix(".npz")) as arrays:
        _spring_rig(doc, arrays["chains"], np.asarray(meta["clearance"]["sourceHeadM"]), style)
        attrs = {}
        for name in ("POSITION", "NORMAL", "TANGENT", "TEXCOORD_0", "_PROXY_NORMAL", "COLOR_0"):
            v = arrays[name]
            attrs[name] = doc.add(v, f"VEC{v.shape[1]}", target=ARRAY_BUFFER, bounds=name == "POSITION")
        attrs["JOINTS_0"] = doc.add(arrays["joints"], "VEC4", 5123, target=ARRAY_BUFFER)
        attrs["WEIGHTS_0"] = doc.add(arrays["weights"], "VEC4", target=ARRAY_BUFFER)
        indices = doc.add(arrays["triangles"], "SCALAR", 5123, target=ELEMENT_ARRAY_BUFFER)
        targets = [
            {"POSITION": doc.add(arrays[name], "VEC3", target=ARRAY_BUFFER, bounds=True)} for name in TUCKS
        ]
    primitive = {"attributes": attrs, "indices": indices, "material": 0, "targets": targets}
    doc.data["meshes"] = [
        {
            "name": "Body_Hair",
            "primitives": [primitive],
            "weights": [0, 0],
            "extras": {"targetNames": list(TUCKS), **meta},
        }
    ]
    doc.data["scenes"] = [
        {"nodes": [0, len(doc.data["nodes"])], "extras": {"foundryHair": meta["clearance"]}}
    ]
    doc.data["nodes"].append({"name": "Body_Hair", "mesh": 0, "skin": 0})
    doc.write(path)


def verify_with_maps(path: Path, temp: Path, tier: str):
    """Resolve external images for the workspace verifier's readBinary API."""
    doc = Document(*read_glb_chunks(path))
    for image, name in zip(doc.data["images"], GROOM_MAPS, strict=True):
        uri = image.pop("uri")
        tools.require(uri == name + ".ktx2", "Unexpected hair texture URI")
        image["bufferView"] = doc.view((path.parent / uri).read_bytes())
    doc.data["buffers"][0]["byteLength"] = len(doc.binary)
    write_glb_chunks(temp, doc.data, doc.binary)
    return tools.run_gltf_asset_pack(
        "--verify-only",
        temp,
        "--require-meshopt",
        "--require-hat-tuck-morph",
        "--max-triangles",
        str(BUDGETS[tier]),
        "--max-size",
        str(max(w for w, _ in GROOM_MAPS.values())),
    )


def pack_style(work: Path, style: str, tier: str) -> Path:
    name = f"{style}_{tier}"
    destination = work / "hair" / (name + ".glb")
    with TemporaryDirectory(dir=work) as directory:
        source = Path(directory) / "source.glb"
        packed = Path(directory) / "packed.glb"
        _write_geometry(source, work / "guides" / name, style)
        tools.run_gltf_asset_pack(
            "pack", "--input", source, "--output", packed, "--preset", "studio-uastc-lossless"
        )
        data, binary = read_glb_chunks(packed)
        _material(data)
        write_glb_chunks(destination, data, binary)
        verify_with_maps(destination, packed, tier)
    return destination
