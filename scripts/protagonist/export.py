"""Lossless skin, sparse facial keys and PBR export for both runtime tiers."""

import io
import json
import subprocess
from pathlib import Path

import numpy as np
from avatar_rig_kit._face3d import ARKIT_NAMES
from avatar_rig_kit._gltf import (
    ARRAY_BUFFER,
    ELEMENT_ARRAY_BUFFER,
    Document,
    read_glb_chunks,
    write_glb_chunks,
)
from avatar_rig_kit._tooling import read_glb, unit
from avatar_rig_kit.cage_baker import encode_linear_uastc_tint_mask
from avatar_rig_kit.normalize_humanoid_rig import (
    ALL_TWIST_NAMES,
    _extensions,
    audit_document,
    inject_khr_character,
    install_twist_constraints,
    spring_joint_indices,
    top_four,
)
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PACKER = ROOT / "packages/gltf-asset-pack/dist/cli.js"
PRESET = "studio-uastc-lossless"
TIERS = {"desktop": 2048, "mobile": 1024}


def dimension(tier, name):
    """Match Commit Bake CompressedArrayTexture tiers (1024px desktop, 512px mobile) for Body and tints."""
    if name.startswith("body_") or name.endswith("_tint"):
        return 1024 if tier == "desktop" else 512
    if name.endswith("_orm"):
        return 512
    return TIERS[tier] if name == "head_albedo" else 1024


def json_file(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def bind(doc, rig, sockets, name, *, weighted_bones=None):
    ids = {str(k): i for i, k in enumerate(rig["names"])}
    if len(ids) != 64 or not np.array_equal(rig["positions"][ids["root"]], np.zeros(3)):
        raise ValueError("Invalid ground root or skin palette")
    nodes = doc.data["nodes"]
    scene = doc.data["scenes"][0]["nodes"]
    positions = rig["positions"]
    for i, bone in enumerate(ids):
        parent = rig["parents"][i]
        pos = positions[i]
        if parent:
            pos = pos - positions[ids[parent]]
        else:
            scene.append(i)
        nodes.append({"name": bone, "translation": pos.tolist(), "rotation": [0, 0, 0, 1]})
    for i, parent in enumerate(rig["parents"]):
        if parent:
            nodes[ids[parent]].setdefault("children", []).append(i)
    for key, socket in sockets.items():
        nodes[ids[socket["parent"]]].setdefault("children", []).append(len(nodes))
        nodes.append({"name": key, "translation": socket["localPos"], "rotation": [0, 0, 0, 1]})
    install_twist_constraints(nodes, ids, weighted_bones=weighted_bones)
    inverse = np.broadcast_to(np.eye(4), (len(ids), 4, 4)).copy()
    inverse[:, :3, 3] = -positions
    skin = {
        "name": "humanoid-rig-v1",
        "joints": list(ids.values()),
        "skeleton": ids["root"],
        "inverseBindMatrices": doc.add(inverse, "MAT4"),
    }
    doc.data["skins"].append(skin)
    # Provide the collision envelope for attachable hair and cloth.
    # No active spring chains or their bones live on the base.
    head = positions[ids["head"]]
    eye = positions[ids["leftEye"]]
    skull_radius = 2.12 * abs(eye[0] - head[0])
    crown = np.asarray(sockets["Socket_HeadTop"]["worldPos"])
    center = crown - head - [0, skull_radius * 1.22, 0]
    width = abs(positions[ids["leftShoulder"], 0])
    colliders = [
        {"node": "head", "shape": {"sphere": {"offset": center.tolist(), "radius": float(skull_radius)}}},
        {
            "node": "upperChest",
            "shape": {
                "capsule": {
                    "offset": [-float(0.8 * width), 0, 0],
                    "tail": [float(0.8 * width), 0, 0],
                    "radius": float(0.79 * width),
                }
            },
        },
    ]
    _extensions(doc.data, ids, {"name": name}, (), colliders)
    inject_khr_character(doc.data)


def tangents(v, n, uv, faces):
    """Angle-weighted chart derivatives. Use the same +V as Blender."""
    a, b, c = faces.T
    e1, e2 = v[b] - v[a], v[c] - v[a]
    s, t = (uv[b] - uv[a]).T
    u, w = (uv[c] - uv[a]).T
    det = s * w - u * t
    if (abs(det) < 1e-13).any():
        raise ValueError("Degenerate UV triangle")
    t1 = unit((e1 * w[:, None] - e2 * t[:, None]) / det[:, None])
    t2 = unit((e1 * u[:, None] - e2 * s[:, None]) / det[:, None])
    ts, bs = np.zeros_like(v), np.zeros_like(v)
    for i in range(3):
        a, b, c = np.roll(faces, -i, axis=1).T
        p, q = v[b] - v[a], v[c] - v[a]
        theta = np.arctan2(np.linalg.norm(np.cross(p, q), axis=1), (p * q).sum(1))
        np.add.at(ts, a, t1 * theta[:, None])
        np.add.at(bs, a, t2 * theta[:, None])
    tangent = unit(ts - (n * ts).sum(1, keepdims=True) * n)
    handed = np.where((np.cross(n, tangent) * bs).sum(1) < 0, -1, 1)
    np.testing.assert_allclose(np.linalg.norm(tangent, axis=1), 1, atol=1.0e-6)
    return np.column_stack((tangent, handed))


def materials(doc, folder, mesh, tier):
    slots = {}
    for role, tag in (("Albedo", "albedo"), ("Normal", "nrm"), ("ORM", "orm")):
        name = mesh.lower() + "_" + tag
        path = folder / f"{mesh}_{role}.png"
        size = dimension(tier, name)
        with Image.open(path) as im:
            if im.size == (size, size):
                data = path.read_bytes()
            else:
                reduced = im.resize((size, size), Image.Resampling.LANCZOS)
                if tag == "nrm":
                    normals = unit(np.asarray(reduced, dtype=np.float32) / 127.5 - 1)
                    reduced = Image.fromarray(np.rint((normals + 1) * 127.5).astype(np.uint8))
                stream = io.BytesIO()
                reduced.save(stream, format="PNG")
                data = stream.getvalue()
        images = doc.data.setdefault("images", [])
        textures = doc.data.setdefault("textures", [])
        slots[role] = {"index": len(textures)}
        textures.append({"name": name, "source": len(images), "sampler": 0})
        images.append({"name": name, "mimeType": "image/png", "bufferView": doc.view(data)})
    mat = doc.data.setdefault("materials", [])
    mat.append(
        {
            "name": "Face" if mesh == "Head" else "Body",
            "pbrMetallicRoughness": {
                "baseColorTexture": slots["Albedo"],
                "metallicRoughnessTexture": slots["ORM"],
                "metallicFactor": 0.0,
            },
            "normalTexture": {**slots["Normal"], "scale": 0.85 if mesh == "Head" else 0.78},
            "occlusionTexture": slots["ORM"],
        }
    )
    return len(mat) - 1


def add_mesh(doc, name, mesh, maps, tier):
    from geometry import split_corners

    vi, uv, reg, f = split_corners(mesh)
    v, n = mesh["v"][vi], mesh["n"][vi]
    j, w = top_four(mesh["w"][vi])
    tangent = tangents(v, n, uv, f)

    def put(a, kind, component=5126, **kw):
        return doc.add(a, kind, component, target=ARRAY_BUFFER, **kw)

    attrs = {
        "POSITION": put(v, "VEC3", bounds=True),
        "NORMAL": put(n, "VEC3"),
        "TEXCOORD_0": put(uv, "VEC2"),
        "TANGENT": put(tangent, "VEC4"),
        "JOINTS_0": put(j, "VEC4", 5123),
        "WEIGHTS_0": put(w, "VEC4"),
        "_INK": put(mesh["_INK"][vi], "SCALAR"),
    }
    # A scalar unsigned byte vertex stream needs a four-byte stride in glTF.
    a = put(np.pad(reg[:, None], ((0, 0), (0, 3))), "VEC4", 5121)
    doc.accessors[a]["type"] = "SCALAR"
    doc.views[doc.accessors[a]["bufferView"]]["byteStride"] = 4
    attrs["_REGION_ID"] = a
    prim = {
        "attributes": attrs,
        "material": materials(doc, maps, name, tier),
        "indices": doc.add(f, "SCALAR", 5123, target=ELEMENT_ARRAY_BUFFER),
    }
    node = {"name": name, "primitives": [prim]}
    if name == "Head":
        node["extras"] = {"targetNames": list(ARKIT_NAMES)}
        node["weights"] = [0.0] * len(ARKIT_NAMES)
        targets = []
        for key in ARKIT_NAMES:
            d = mesh["k_" + key][vi] - v
            if np.any(d[mesh["g_NeckSeam"][vi] > 0]):
                raise ValueError(f"{key} moves the neck seam")
            targets.append({"POSITION": doc.add(d, "VEC3", sparse=True, bounds=True)})
        prim["targets"] = targets
    doc.data["scenes"][0]["nodes"].append(len(doc.data["nodes"]))
    doc.data["nodes"].append({"name": name, "skin": 0, "mesh": len(doc.data["meshes"])})
    doc.data["meshes"].append(node)


def embed_clip_tracks(doc, clip_name, fps, frame_count, tracks, extras):
    """Reject procedural targets before writing any accessors or channels for this clip."""
    ids = {node["name"]: i for i, node in enumerate(doc.data["nodes"]) if "name" in node}
    spring_joints = spring_joint_indices(doc.data)
    for bone, _ in tracks:
        if bone in ALL_TWIST_NAMES:
            raise ValueError(f"{clip_name}: Twists must not be keyframed: {bone}")
        if ids[bone] in spring_joints:
            raise ValueError(f"{clip_name}: Spring joints must not be keyframed: {bone}")

    times = doc.add(np.arange(frame_count) / fps, "SCALAR", bounds=True)
    channels = []
    samplers = []
    for (bone, property_name), track in tracks.items():
        vector = "VEC4" if property_name == "rotation" else "VEC3"
        channels.append({"sampler": len(samplers), "target": {"node": ids[bone], "path": property_name}})
        samplers.append({"input": times, "output": doc.add(track, vector), "interpolation": "LINEAR"})
    doc.data.setdefault("animations", []).append(
        {"name": clip_name, "channels": channels, "samplers": samplers, "extras": extras}
    )


def embed(doc, folder, kind):
    from avatar_motion_rig.clip_npz import load_clip_npz
    from motion import BONUS, animation_tracks

    actions = sorted((folder / "corrected").glob("*.npz"))
    if kind == "human":
        actions.extend(folder / "gestures" / (k + ".npz") for k in BONUS)
    for path in actions:
        clip = load_clip_npz(path)
        tracks, extras = animation_tracks(clip)
        embed_clip_tracks(doc, clip.clip_name, clip.fps, len(clip.rot_xyzw), tracks, extras)


def source_glb(path, kind, rig, body, head, sockets, maps, tier):
    from geometry import REGIONS

    doc = Document()
    doc.data["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
    asset_id = "protagonist-" + kind
    doc.data["asset"]["extras"] = {"assetId": asset_id, "regionNames": REGIONS}
    weighted = np.any(body["w"], axis=0) | np.any(head["w"], axis=0)
    weighted_bones = {str(bone) for bone, used in zip(rig["names"], weighted, strict=True) if used}
    bind(doc, rig, sockets, asset_id, weighted_bones=weighted_bones)
    add_mesh(doc, "Head", head, maps, tier)
    add_mesh(doc, "Body", body, maps, tier)
    if tier == "desktop":
        # The motion authoring and retargeting tests attach controls to
        # an unanimated bind. Keep this input out of the public package.
        bind_data = {**doc.data, "buffers": [{"byteLength": len(doc.binary)}]}
        write_glb_chunks(path.with_name("desktop_bind.glb"), bind_data, bytes(doc.binary))
    embed(doc, maps.parent, kind)
    doc.write(path)
    audit = audit_document(Document.read(path), require_khr_character=True)
    if not audit["ok"]:
        raise ValueError(audit["errors"])
    return audit


def pack(raw, output, tier, report):
    command = [
        "node",
        str(PACKER),
        "pack",
        "--input",
        str(raw),
        "--output",
        str(output),
        "--preset",
        PRESET,
        "--max-size",
        str(TIERS[tier]),
        "--json",
    ]
    with report.open("w") as f:
        subprocess.run(command, check=True, stdout=f)
    # The packer omits identity transforms. The rig contract requires the
    # bind orientation to be explicit. Preserve the compressed BIN verbatim.
    data, binary = read_glb_chunks(output)
    for j in data["skins"][0]["joints"]:
        data["nodes"][j].setdefault("rotation", [0, 0, 0, 1])
    write_glb_chunks(output, data, binary)
    return verify_pack(output, tier)


def verify_pack(path, tier):
    args = [
        "node",
        str(PACKER),
        "pack",
        "--verify-only",
        str(path),
        "--preset",
        PRESET,
        "--max-split-head-verts",
        "7000",
        "--max-split-head-morph-mib",
        "4.5",
        "--require-vrm-core",
        "--require-khr-character",
        "--require-meshopt",
        "--json",
    ]
    if tier == "mobile":
        args.extend(["--max-triangles", "15000"])
    result = subprocess.run(args, stdout=subprocess.PIPE, text=True, check=False)
    if result.returncode:
        raise ValueError(result.stdout)
    doc = read_glb(path)
    audit = audit_document(doc, require_khr_character=True)
    if not audit["ok"]:
        raise ValueError(audit["errors"])
    return json.loads(result.stdout)


def tint(png, out, tier):
    size = dimension(tier, png.stem.lower())
    with Image.open(png) as im:
        # No premultiplication of these four independent scalar masks.
        rgba = np.stack([np.array(c.resize((size, size), Image.Resampling.BOX)) for c in im.split()], axis=2)
    return encode_linear_uastc_tint_mask(rgba, out)
