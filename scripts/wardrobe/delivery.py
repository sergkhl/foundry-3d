"""Pack final, welded drafts into per-base skinned Meshopt/KTX2 garments."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from avatar_rig_kit import _tooling as tools
from avatar_rig_kit._gltf import (
    ARRAY_BUFFER,
    ELEMENT_ARRAY_BUFFER,
    Document,
    read_glb_chunks,
    write_glb_chunks,
)
from avatar_rig_kit.garment_fitter import clamp_and_normalize_skin_weights
from cloak import CLOTH, add_drape_rig, spring_rig
from patterns import GARMENTS, ROOT, stem, tint_name

sys.path.append(str(ROOT / "scripts/protagonist"))
from export import tangents


def bind(doc, b, chains):
    nodes = doc.data["nodes"]
    for i, n in enumerate(b.sk.names):
        parent = int(b.sk.parents[i])
        pos = b.pivots[i].copy()
        if parent >= 0:
            pos -= b.pivots[parent]
        nodes.append({"name": n, "translation": pos.tolist()})
    doc.data["scenes"][0]["nodes"].append(b.j["root"])
    for i, parent in enumerate(b.sk.parents):
        if parent >= 0:
            nodes[parent].setdefault("children", []).append(i)
    pivots = b.pivots
    if chains is not None:
        nodes.extend([None] * 12)
        pivots = np.vstack((pivots, chains[:, :2].reshape(-1, 3)))
        doc.data["extensions"] = {"VRMC_springBone": add_drape_rig(b, nodes, chains)}
        doc.data["extensionsUsed"] = ["VRMC_springBone", "VRMC_springBone_limit"]
        doc.data["scenes"][0]["extras"] = {"clothSim": CLOTH}
    ibm = np.tile(np.eye(4), (len(pivots), 1, 1))
    ibm[:, :3, 3] = -pivots
    doc.data["skins"].append(
        {
            "name": "humanoid-rig-v1",
            "joints": list(range(len(pivots))),
            "skeleton": b.j["root"],
            "inverseBindMatrices": doc.add(ibm, "MAT4"),
        }
    )


def split_uv(mesh):
    # Geometry and transfer normals stay identical at each seam copy.
    f = mesh["f"]
    src = np.column_stack([f.ravel(), mesh["uv"].reshape(-1, 2)])
    distinct, inverse = np.unique(src, axis=0, return_inverse=True)
    return distinct[:, 0].astype(int), distinct[:, 1:], inverse.reshape(-1, 3)


def geometry(doc, name, mesh):
    idx, uv, triangles = split_uv(mesh)
    v, n = mesh["v"][idx], mesh["n"][idx]
    joints, weights = clamp_and_normalize_skin_weights(None, mesh["w"])
    streams = {
        "POSITION": v,
        "NORMAL": n,
        "TEXCOORD_0": uv,
        "TANGENT": tangents(v, n, uv, triangles),
        "WEIGHTS_0": weights[idx],
        "JOINTS_0": joints[idx],
    }
    if "color" in mesh:
        streams["COLOR_0"] = mesh["color"][idx]
        if len(idx) != CLOTH["vertexCount"]:
            raise ValueError("The panel must remain welded across the entire UV chart")
    attrs = {
        k: doc.add(
            a,
            f"VEC{a.shape[1]}",
            5123 if k == "JOINTS_0" else 5126,
            target=ARRAY_BUFFER,
            bounds=k == "POSITION",
        )
        for k, a in streams.items()
    }
    indices = doc.add(triangles, "SCALAR", 5123, target=ELEMENT_ARRAY_BUFFER)
    primitive = {"attributes": attrs, "indices": indices, "material": 0}
    doc.data["scenes"][0]["nodes"].append(len(doc.data["nodes"]))
    doc.data["nodes"].append({"name": name, "mesh": len(doc.data["meshes"]), "skin": 0})
    doc.data["meshes"].append({"name": name, "primitives": [primitive]})


def material(doc, name, maps):
    data = doc.data
    data["extensionsRequired"].append("KHR_texture_basisu")
    data["extensionsUsed"].append("KHR_texture_basisu")
    data["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
    data["images"], data["textures"] = [], []
    for i, label in enumerate(("albedo", "nrm", "orm")):
        blob = (maps / (label + ".ktx2")).read_bytes()
        data["images"].append(
            {"name": name + "_" + label, "mimeType": "image/ktx2", "bufferView": doc.view(blob)}
        )
        data["textures"].append({"sampler": 0, "extensions": {"KHR_texture_basisu": {"source": i}}})
    data["materials"] = [
        {
            "name": name,
            "doubleSided": True,
            "normalTexture": {"index": 1, "scale": 0.72},
            "occlusionTexture": {"index": 2, "strength": 0.68},
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicRoughnessTexture": {"index": 2},
                "metallicFactor": 1,
                "roughnessFactor": 1,
            },
            "extras": {"tintMode": "garment-rgba", "tintMaskRole": "tint_ktx2"},
        }
    ]


def pack(work, b, item, destination):
    tag = stem(item, b.base, b.tier)
    meshes = {}
    names = [GARMENTS[item][1]]
    if item == "survey-cloak":
        names.append(CLOTH["panelMesh"])
    for name in names:
        with np.load(work / "drafts" / f"{tag}_{name}.npz") as arrays:
            meshes[name] = dict(arrays)
    chains = None
    if item == "survey-cloak":
        m = meshes[CLOTH["panelMesh"]]
        chains, m["w"], m["color"] = spring_rig(b, m["v"])
    doc = Document()
    bind(doc, b, chains)
    doc.data["materials"] = [{"name": names[0]}]
    for name, mesh in meshes.items():
        geometry(doc, name, mesh)
    with TemporaryDirectory(dir=work) as tmp:
        raw, packed = Path(tmp) / "raw.glb", Path(tmp) / "packed.glb"
        doc.write(raw)
        tools.run_gltf_asset_pack(
            "pack", "--input", raw, "--output", packed, "--preset", "studio-uastc-lossless"
        )
        out = Document(*read_glb_chunks(packed))
        material(out, "Explorer_" + item.replace("-", "_"), work / "maps" / item / b.tier)
        for node in out.data["nodes"]:
            if "mesh" not in node:
                continue
            extras = node.setdefault("extras", {})
            extras.update(
                bindPose="T",
                slot=GARMENTS[item][0],
                base="hero_tripo_p2" if b.base == "human" else b.base,
                tintMask=tint_name(item, b.tier),
            )
            if node["name"] == names[0]:
                extras.update(cage=tag + ".cage.bin", deleteGroup=tag + ".delete.json")
            elif node["name"] == CLOTH["panelMesh"]:
                # Commit Bake detects this flag even without an options override.
                extras["clothPanel"] = True
        out.data["buffers"][0]["byteLength"] = len(out.binary)
        write_glb_chunks(destination, out.data, out.binary)
        tools.run_gltf_asset_pack("--verify-only", destination, "--require-meshopt", "--max-size", "2048")
