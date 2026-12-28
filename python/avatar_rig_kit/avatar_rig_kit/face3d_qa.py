"""Pre-rig (4 checks) and ARKit-52 (12 checks) Blender QA.

Use --precheck --blend rig-body.blend --out verify for a diagnostic plate.
For full QA supply --blend rig.blend --base rig-body.blend --glb rig.glb.
--no-render runs the same numeric gates. --check-split-head also audits the
actual exported draw calls and the mesh-local seam correspondence.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avatar_rig_kit._face3d import (
    ARKIT_NAMES,
    CORE_BONES,
    LIMITS,
    adjacency,
    coordinates,
    face_weights,
    islands,
    load_config,
)
from avatar_rig_kit._face3d_parts import classify
from avatar_rig_kit._face3d_split import SOURCE_INDEX, source_indices, split_budget
from avatar_rig_kit._face3d_texture import pbr_nodes, read_image_u8
from avatar_rig_kit._gltf import Document

SYMMETRIC_PAIRS = (
    ("browDownLeft", "browDownRight"),
    ("browOuterUpLeft", "browOuterUpRight"),
    ("cheekSquintLeft", "cheekSquintRight"),
    ("eyeBlinkLeft", "eyeBlinkRight"),
    ("eyeLookDownLeft", "eyeLookDownRight"),
    ("eyeLookInLeft", "eyeLookInRight"),
    ("eyeLookOutLeft", "eyeLookOutRight"),
    ("eyeLookUpLeft", "eyeLookUpRight"),
    ("eyeSquintLeft", "eyeSquintRight"),
    ("eyeWideLeft", "eyeWideRight"),
    ("mouthDimpleLeft", "mouthDimpleRight"),
    ("mouthFrownLeft", "mouthFrownRight"),
    ("mouthLowerDownLeft", "mouthLowerDownRight"),
    ("mouthPressLeft", "mouthPressRight"),
    ("mouthSmileLeft", "mouthSmileRight"),
    ("mouthStretchLeft", "mouthStretchRight"),
    ("mouthUpperUpLeft", "mouthUpperUpRight"),
    ("noseSneerLeft", "noseSneerRight"),
)

OPPOSING_PAIRS = (
    ("jawLeft", "jawRight"),
    ("mouthLeft", "mouthRight"),
)


def _scene(path):
    import bpy

    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    objects = bpy.context.scene.objects
    arms = [o for o in objects if o.type == "ARMATURE"]
    if len(arms) != 1:
        raise ValueError("Expected one armature")
    meshes = [o for o in objects if o.type == "MESH" and o.find_armature() == arms[0]]
    if not meshes:
        raise ValueError("No mesh skinned to the armature")
    meshes.sort(key=lambda obj: obj.name != "Head")
    return arms[0], meshes


def connected_components(mesh_data):
    verts = coordinates(mesh_data.vertices).astype(float)
    result = []
    for comp in islands(range(len(verts)), adjacency(mesh_data)):
        ids = sorted(comp)
        pts = verts[ids]
        result.append(
            {"count": len(ids), "indices": ids, "min": pts.min(0), "max": pts.max(0), "center": pts.mean(0)}
        )
    return sorted(result, key=lambda c: -c["count"])


def classify_base_components(mesh_data) -> dict:
    """Auto-classify head shell, rigid accessories (glasses, hairpins, hair/ears), irises, lashes, brows, teeth.

    Uses character-relative bounds derived from `head_shell` so characters of different head heights,
    with or without glasses/separate lashes, classify cleanly without hardcoded world Z coordinates.
    """
    comps = connected_components(mesh_data)
    out = {
        "head_shell": [],
        "glasses": [],
        "hairpins": [],
        "hair_ears": [],
        "irises": [],
        "brows": [],
        "lashes": [],
        "teeth": [],
        "all_head_detached": [],
    }
    # 1. Locate symmetric head/face shell first to establish character-relative frame
    head_comp = None
    for c in comps:
        n = c["count"]
        lo, hi, ctr = c["min"], c["max"], c["center"]
        span = hi - lo
        if (
            1100 <= n <= 2400
            and abs(float(ctr[0])) < 0.025
            and float(hi[2]) > 1.25
            and 0.17 < float(span[2]) < 0.34
            and float(span[0]) < 0.26
        ):
            head_comp = c
            out["head_shell"].extend(c["indices"])
            break

    if head_comp is not None:
        hz0, hz1 = float(head_comp["min"][2]), float(head_comp["max"][2])
        head_h = max(hz1 - hz0, 0.18)
        front_y = float(head_comp["min"][1])
        head_cx = float(head_comp["center"][0])
    else:
        hz0, hz1, head_h, front_y, head_cx = 1.24, 1.49, 0.25, -0.22, 0.0

    for c in comps:
        if c is head_comp:
            continue
        n = c["count"]
        lo, hi, ctr = c["min"], c["max"], c["center"]
        z0, z1, cz = float(lo[2]), float(hi[2]), float(ctr[2])
        y0, y1 = float(lo[1]), float(hi[1])
        cx = float(ctr[0]) - head_cx
        # Relative vertical fraction within head_shell (0 = chin/neck base, 1 = crown)
        fz = (cz - hz0) / head_h

        # Main hair + cat ears + beret + pigtails + ahoge
        if (
            (n >= 2200 and z1 > hz1 - 0.05)
            or (z0 > hz1 - 0.04 and n >= 45)
            or (z1 > hz1 + 0.03 and n >= 40)
            or (abs(cx) > 0.095 and z1 > hz0 + 0.02 and n >= 45 and y1 > front_y + 0.05)
        ):
            out["hair_ears"].extend(c["indices"])
            continue
        # Glasses rims: thin forward Y ring around eyes (strictly protruding near nose plane)
        if (
            80 <= n <= 240
            and (y1 - y0) < 0.014
            and y0 < front_y + 0.020
            and 0.28 < fz < 0.62
            and (z1 - z0) > 0.045
        ):
            out["glasses"].extend(c["indices"])
            continue
        # Glasses bridge: centered thin forward piece between eyes
        if (
            30 <= n <= 120
            and abs(cx) < 0.012
            and y0 < front_y + 0.020
            and 0.40 < fz < 0.58
            and (y1 - y0) < 0.020
        ):
            out["glasses"].extend(c["indices"])
            continue
        # Glasses temples: thin side arms extending back along Y
        if 40 <= n <= 130 and abs(cx) > 0.070 and (y1 - y0) > 0.06 and 0.35 < fz < 0.65 and (z1 - z0) < 0.045:
            out["glasses"].extend(c["indices"])
            continue
        # Hairpins: forward-most small rigid pieces on bangs above eyes
        if 30 <= n <= 120 and y0 < front_y + 0.002 and 0.60 < fz < 0.88:
            out["hairpins"].extend(c["indices"])
            continue
        # Detached face parts in front half of head
        if z1 > hz0 + 0.15 * head_h and y0 < front_y + 0.085 and abs(cx) < 0.105 and n < 250:
            out["all_head_detached"].extend(c["indices"])
            if (
                35 <= n <= 85
                and 0.025 < abs(cx) < 0.075
                and 0.42 < fz < 0.62
                and (y1 - y0) < 0.025
                and y0 < front_y + 0.060
            ):
                out["irises"].extend(c["indices"])
            elif 25 <= n <= 85 and 0.025 < abs(cx) < 0.075 and 0.63 < fz < 0.80 and y0 < front_y + 0.045:
                out["brows"].extend(c["indices"])
            elif 110 <= n <= 230 and 0.025 < abs(cx) < 0.075 and 0.46 < fz < 0.66 and y0 < front_y + 0.050:
                out["lashes"].extend(c["indices"])
            elif 30 <= n <= 110 and abs(cx) < 0.015 and 0.16 < fz < 0.40 and y0 < front_y + 0.060:
                out["teeth"].extend(c["indices"])
    return out


def inspect_base(base_path: str, cfg=None) -> dict:
    arm, meshes = _scene(base_path)
    mesh = meshes[0]
    me = mesh.data
    verts = coordinates(me.vertices).astype(float)
    head_weights = face_weights(mesh)
    bones = {b.name: np.array(b.matrix_local, dtype=float) for b in arm.data.bones}
    parts = classify_base_components(me)
    region = classify(mesh, cfg) if cfg and cfg["parts"] else None
    if region:
        parts["head_shell"] = region.shell.tolist()
        parts["glasses"] = sorted(region.glasses)
        parts["teeth"] = sorted(region.region("teeth", "lower_teeth", "upper_teeth"))
        parts["lashes"] = sorted(region.region("lash"))
        parts["brows"] = sorted(region.region("brow"))
        parts["irises"] = sorted(region.region("iris", "pupil"))
        mobile = set().union(*region.parts.values())
        for key in ("hairpins", "hair_ears"):
            parts[key] = sorted(set(parts[key]) - mobile)
    elif not parts["head_shell"]:
        # A dense continuous VRM face has no separate low-poly head island.
        parts["head_shell"] = np.flatnonzero(head_weights >= 0.5).tolist()
        parts["hair_ears"] = sorted(set(parts["hair_ears"]) - set(parts["head_shell"]))
    # Edges of head shell with rest length >= 0.5mm
    head_set = set(parts["head_shell"])
    head_pts = verts[list(head_set)] if head_set else verts
    hz0, hz1 = float(head_pts[:, 2].min()), float(head_pts[:, 2].max())
    head_h = max(hz1 - hz0, 0.18)
    head_cx = float(head_pts[:, 0].mean())
    front_y = float(head_pts[:, 1].min())
    eye_z = float(verts[parts["irises"], 2].mean()) if parts["irises"] else (hz0 + 0.52 * head_h)
    mouth_z = float(verts[parts["teeth"], 2].mean()) if parts["teeth"] else (hz0 + 0.29 * head_h)
    face_z = 0.5 * (eye_z + mouth_z) + 0.010

    head_edges = []
    for e in me.edges:
        a, b = e.vertices[0], e.vertices[1]
        if a in head_set and b in head_set:
            d = float(np.linalg.norm(verts[a] - verts[b]))
            if d >= 0.0005:
                head_edges.append((a, b, d))

    # Sclera face indices: prefer the actual eye-socket back-wall fan (rings 0..2 from high-valence socket poles)
    # so outer eyelid/cheek skin is never mixed into sclera checks. Fall back to spatial bounds if no fan exists.
    adj: dict[int, set[int]] = {i: set() for i in head_set}
    for e in me.edges:
        a, b = e.vertices[0], e.vertices[1]
        if a in head_set and b in head_set:
            adj[a].add(b)
            adj[b].add(a)
    sclera_verts: set[int] = set()
    for sign in (1.0, -1.0):
        cands = [
            i
            for i in head_set
            if len(adj[i]) >= 10
            and 0.025 < sign * (verts[i, 0] - head_cx) < 0.072
            and (eye_z - 0.025) < verts[i, 2] < (eye_z + 0.025)
            and (front_y + 0.015) < verts[i, 1] < (front_y + 0.095)
        ]
        if cands:
            pole = max(cands, key=lambda i: len(adj[i]))
            ring = {pole}
            seen = set(ring)
            for _ in range(2):
                ring = {j for i in ring for j in adj[i]} - seen
                seen.update(ring)
            sclera_verts.update(seen)

    sclera_faces = []
    iris_faces = []
    iris_set = set(parts["irises"])
    for p in me.polygons:
        vs = list(p.vertices)
        if sclera_verts:
            if all(i in sclera_verts for i in vs):
                sclera_faces.append(p.index)
        elif all(i in head_set for i in vs):
            c = verts[vs].mean(axis=0)
            if (
                0.028 < abs(c[0] - head_cx) < 0.068
                and (eye_z - 0.020) < c[2] < (eye_z + 0.020)
                and c[1] > front_y + 0.032
            ):
                sclera_faces.append(p.index)
        if iris_set and all(i in iris_set for i in vs):
            iris_faces.append(p.index)

    # Glasses lens rim plane Y threshold (exclude bridge which protrudes further forward at |x| < 0.02)
    rim_verts = [
        i for i in parts["glasses"] if abs(verts[i, 0] - head_cx) > 0.020 and verts[i, 1] < front_y + 0.020
    ]
    glasses_y = (
        float(verts[rim_verts, 1].max())
        if rim_verts
        else (float(verts[parts["glasses"], 1].min()) if parts["glasses"] else front_y - 0.010)
    )
    if region and region.eye_wall:
        sclera_faces = [p.index for p in me.polygons if region.eye_wall.issuperset(p.vertices)]
    return {
        "vert_count": len(me.vertices),
        "source_faces": {i: frozenset(me.polygons[i].vertices) for i in iris_faces + sclera_faces},
        "verts": verts,
        "head_weights": head_weights,
        "bones": bones,
        "parts": parts,
        "head_edges": head_edges,
        "sclera_faces": sclera_faces,
        "iris_faces": iris_faces,
        "glasses_y": glasses_y,
        "porcelain": cfg["clean"]["stylized_porcelain_flatten"]
        if cfg
        else mesh.get("face3d_porcelain", True),
        "cfg": cfg,
        "head_frame": {
            "hz0": hz0,
            "hz1": hz1,
            "head_h": head_h,
            "head_cx": head_cx,
            "front_y": front_y,
            "eye_z": eye_z,
            "mouth_z": mouth_z,
            "face_z": face_z,
            "non_head_z": hz0 - 0.032,
        },
    }


def measure_mouth_open_mm(
    mesh_obj,
    head_indices: list[int],
    weights: dict[str, float] | None = None,
    *,
    mouth_z: float = 1.318,
    head_cx: float = 0.0,
) -> dict:
    """Topology-agnostic BVH +Y raycast probe measuring vertical mouth opening gap in millimeters."""
    import bmesh
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    me = mesh_obj.data
    sk = me.shape_keys
    initial = [kb.value for kb in sk.key_blocks] if sk else []
    if sk:
        for kb in sk.key_blocks:
            if kb.name != "Basis":
                kb.value = float((weights or {}).get(kb.name, 0.0))
    deps = bpy.context.evaluated_depsgraph_get()
    eval_obj = mesh_obj.evaluated_get(deps)
    eval_me = eval_obj.to_mesh()
    bm = bmesh.new()
    try:
        bm.from_mesh(eval_me)
        bm.verts.ensure_lookup_table()
        keep = set(head_indices)
        del_v = [v for v in bm.verts if v.index not in keep]
        bmesh.ops.delete(bm, geom=del_v, context="VERTS")
        bvh = BVHTree.FromBMesh(bm)
        spans = {}
        zs = np.linspace(mouth_z - 0.026, mouth_z + 0.024, 101)
        for x_mm in (-6, 0, 6):
            x = head_cx + x_mm / 1000.0
            hits = []
            for z in zs:
                loc, _, _, _ = bvh.ray_cast(Vector((x, -0.35, z)), Vector((0.0, 1.0, 0.0)))
                if loc:
                    hits.append((float(z), float(loc.y)))
            if not hits:
                spans[str(x_mm)] = 0.0
                continue
            upper_hits = [y for z, y in hits if z > mouth_z + 0.008]
            lower_hits = [y for z, y in hits if z < mouth_z - 0.014]
            lip_y = max(min(upper_hits) if upper_hits else -0.212, min(lower_hits) if lower_hits else -0.205)
            deep = [z for z, y in hits if (mouth_z - 0.022) <= z <= (mouth_z + 0.018) and y > lip_y + 0.004]
            spans[str(x_mm)] = round((max(deep) - min(deep)) * 1000.0, 2) if len(deep) >= 2 else 0.0
        return {
            "center_mm": spans["0"],
            "mean_mm": round(sum(spans.values()) / len(spans), 2),
            "by_x_mm": spans,
        }
    finally:
        bm.free()
        eval_obj.to_mesh_clear()
        if sk:
            for kb, value in zip(sk.key_blocks, initial, strict=True):
                kb.value = value


def sample_basecolor_faces(mesh_obj, face_indices: list[int]) -> dict:
    """Sample BaseColor texture sRGB pixels at UV loop coordinates of given polygon indices."""
    me = mesh_obj.data
    nodes = pbr_nodes(me.materials[0]) if me.materials else {}
    img = nodes["rgb"].image if "rgb" in nodes else None
    if img is None or not face_indices or not me.uv_layers:
        return {"ok": False, "reason": "missing image/uv/faces"}
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    uv_data = me.uv_layers.active.data
    samples = []
    for fi in face_indices:
        if fi >= len(me.polygons):
            continue
        poly = me.polygons[fi]
        for li in poly.loop_indices:
            u, v = uv_data[li].uv
            ix = int(np.clip(u * w, 0, w - 1))
            iy = int(np.clip(v * h, 0, h - 1))
            samples.append(px[iy, ix, :3])
    if not samples:
        return {"ok": False, "reason": "no samples"}
    arr = np.array(samples, dtype=np.float64)
    chroma = arr.max(axis=1) - arr.min(axis=1)
    g_minus_b = arr[:, 1] - arr[:, 2]
    lum = 0.2126 * arr[:, 0] + 0.7152 * arr[:, 1] + 0.0722 * arr[:, 2]
    return {
        "count": len(arr),
        "rgb_mean": [round(float(x), 4) for x in arr.mean(axis=0)],
        "lum_mean": round(float(lum.mean()), 4),
        "chroma_mean": round(float(chroma.mean()), 4),
        "chroma_p90": round(float(np.percentile(chroma, 90)), 4),
        "g_minus_b_mean": round(float(g_minus_b.mean()), 4),
        "g_minus_b_p90": round(float(np.percentile(g_minus_b, 90)), 4),
        "image_name": img.name,
        "image_size": [int(w), int(h)],
    }


def _skeleton_type(names):
    names = set(names)
    if (
        len(names) == 52
        and names.intersection({"mixamorig:Head", "head"})
        and all(n.startswith("mixamorig:") or n == "head" for n in names)
    ):
        return "mixamo"
    if CORE_BONES.issubset(names):
        return "vrm-core"
    return None


def _inspect_glb(doc, size_bytes, check_split_head):
    meshes = doc.data.get("meshes", [])
    skins = doc.data.get("skins", [])
    materials = doc.data.get("materials", [])
    split = len(meshes) == 2
    if split:
        meshes = sorted(meshes, key=lambda m: m.get("name") != "Head")
        if meshes[0].get("name") != "Head" or meshes[1].get("name") not in ("Body", "Body_Wearables"):
            raise ValueError("Expected Head and Body meshes")
    elif len(meshes) != 1 or check_split_head:
        raise ValueError("Expected a split Head and Body" if check_split_head else "Unexpected mesh count")
    if len(skins) != 1:
        raise ValueError("Expected one skin")
    joints = skins[0]["joints"]
    family = _skeleton_type(doc.data["nodes"][j]["name"] for j in joints)
    skinned = {n["mesh"] for n in doc.data["nodes"] if "mesh" in n and n.get("skin") == 0}
    if skinned != set(range(len(meshes))):
        raise ValueError("Every mesh must use the shared skeleton")
    head = meshes[0]
    target_names = head.get("extras", {}).get("targetNames", [])
    missing = sorted(set(ARKIT_NAMES) - set(target_names))
    sparse, has_normals, count, head_vertices = 0, False, 0, 0
    valid = True
    for prim in head["primitives"]:
        count = len(prim.get("targets", []))
        n = doc.accessors[prim["attributes"]["POSITION"]]["count"]
        head_vertices += n
        valid &= count == len(ARKIT_NAMES)
        for target in prim.get("targets", []):
            has_normals |= "NORMAL" in target
            if set(target) != {"POSITION"}:
                valid = False
                continue
            index = target["POSITION"]
            acc = doc.accessors[index]
            delta = doc.array(index)
            valid &= bool(
                acc["componentType"] == 5126
                and delta.shape == (n, 3)
                and np.isfinite(delta).all()
                and np.any(delta)
            )
            sparse += int("sparse" in acc)
    body_targets = sum(len(p.get("targets", [])) for p in meshes[1]["primitives"]) if split else 0
    budget = split_budget(head_vertices, count, body_targets) if split else None
    passed = (
        family is not None
        and len(joints) <= LIMITS["maxTotalSkinJoints"]
        and len(materials) == 1
        and all(len(m["primitives"]) == 1 for m in meshes)
        and tuple(target_names) == ARKIT_NAMES
        and valid
        and not has_normals
        and sparse == len(ARKIT_NAMES)
        and size_bytes <= 30 * 2**20
        and (not split or budget["passed"])
    )
    return {
        "present": True,
        "passed": passed,
        "size_mb": round(size_bytes / 2**20, 2),
        "meshes": len(meshes),
        "materials": len(materials),
        "skeleton": family,
        "joints": len(joints),
        "targets": count,
        "missing_target_names": missing,
        "has_morph_normals": has_normals,
        "sparse_target_accessors": sparse,
        "split_head": budget,
    }


def verify_glb(glb_path, *, check_split_head=False):
    """Validate actual sparse position payloads and expanded RGBA32F memory."""
    if not glb_path or not Path(glb_path).is_file():
        return {"present": False, "passed": False, "reason": "GLB file missing"}
    try:
        return _inspect_glb(Document.read(glb_path), Path(glb_path).stat().st_size, check_split_head)
    except (KeyError, IndexError, ValueError, TypeError, OSError, struct.error) as exc:
        return {"present": True, "passed": False, "reason": str(exc)}


def _split_correspondence(head, body, info):
    """Remap the original observations into the Head's local index space."""
    if SOURCE_INDEX not in head.data.attributes or SOURCE_INDEX not in body.data.attributes:
        raise ValueError("Split QA needs the source index layer from split_head_and_body_mesh")
    hi, bi = source_indices(head.data), source_indices(body.data)
    seam = set(hi) & set(bi)
    complete = set(hi) | set(bi) == set(range(info["vert_count"]))
    if not complete or len(hi) != len(set(hi)) or len(bi) != len(set(bi)):
        raise ValueError("Split is not a complete partition of the source mesh")

    def seam_state(obj, ids):
        out = {}
        for vert in obj.data.vertices:
            i = ids[vert.index]
            if i not in seam:
                continue
            weights = {obj.vertex_groups[g.group].name: g.weight for g in vert.groups}
            out[i] = (vert.co[:], weights, set())
        for loop in obj.data.loops:
            i = ids[loop.vertex_index]
            if i in seam:
                out[i][2].add(obj.data.corner_normals[loop.index].vector[:])
        return out

    head_seam = seam_state(head, hi)
    same = (
        head_seam == seam_state(body, bi)
        and all(len(n) == 1 for _, _, n in head_seam.values())
        and head.matrix_world == body.matrix_world
    )
    stationary = True
    if sk := head.data.shape_keys:
        shared = np.isin(hi, list(seam))
        rest = coordinates(sk.reference_key.data)[shared]
        stationary = all(np.array_equal(coordinates(k.data)[shared], rest) for k in sk.key_blocks)
    body_unchanged = np.array_equal(coordinates(body.data.vertices), info["verts"][bi])
    checks = {
        "seam_vertices": len(seam),
        "identical_seam": same,
        "stationary_seam": stationary,
        "body_unchanged": body_unchanged,
        "body_morph_count": len(body.data.shape_keys.key_blocks) - 1 if body.data.shape_keys else 0,
    }
    checks["passed"] = same and stationary and body_unchanged and not checks["body_morph_count"]

    old_to_new = {int(old): new for new, old in enumerate(hi)}
    info["parts"] = {
        name: [old_to_new[i] for i in vals if i in old_to_new] for name, vals in info["parts"].items()
    }
    info["head_edges"] = [
        (old_to_new[a], old_to_new[b], d)
        for a, b, d in info["head_edges"]
        if a in old_to_new and b in old_to_new
    ]
    for name in ("iris_faces", "sclera_faces"):
        face_indices = {info["source_faces"][i] for i in info[name]}
        info[name] = [
            p.index for p in head.data.polygons if frozenset(hi[j] for j in p.vertices) in face_indices
        ]
    info["verts"] = info["verts"][hi]
    info["head_weights"] = info["head_weights"][hi]
    info["vert_count"] = len(hi)
    info["body_obj"] = body
    return checks


def _check_bones(arm, base_info, report):
    # 2. Check both supported skeleton families and unchanged inverse binds.
    bones = {b.name: np.array(b.matrix_local, dtype=np.float64) for b in arm.data.bones}
    bone_names_match = set(bones.keys()) == set(base_info["bones"].keys())
    bone_max_diff = 0.0
    if bone_names_match:
        for bn, mat in bones.items():
            bone_max_diff = max(bone_max_diff, float(np.abs(mat - base_info["bones"][bn]).max()))
    family = _skeleton_type(bones)
    bones_ok = bool(family and bone_names_match and bone_max_diff < 1e-4)
    report["metrics"]["skeleton"] = family
    report["metrics"]["bone_count"] = len(bones)
    report["metrics"]["bone_max_matrix_diff"] = round(bone_max_diff, 6)
    report["checks"]["vrm_core_bones" if family == "vrm-core" else "strict_52_mixamo_bones"] = bones_ok


def _read_shapes(sk, report):
    # Extract Basis + all ARKit key vertex arrays
    basis = coordinates(sk.key_blocks["Basis"].data).astype(float)

    deltas: dict[str, np.ndarray] = {}
    key_stats: dict[str, dict] = {}
    invalid = [] if np.isfinite(basis).all() else ["Basis"]
    empty_keys = []
    exploding_keys = []
    for name in ARKIT_NAMES:
        if name not in sk.key_blocks:
            continue
        arr = coordinates(sk.key_blocks[name].data).astype(float)
        if not np.isfinite(arr).all():
            invalid.append(name)
            continue
        if "Basis" in invalid:
            continue
        d = arr - basis
        mags = np.linalg.norm(d, axis=1)
        max_d = float(mags.max())
        l2 = float(np.linalg.norm(mags))
        moved = int((mags > 1e-5).sum())
        deltas[name] = d
        key_stats[name] = {
            "max_mm": round(max_d * 1000.0, 2),
            "l2_mm": round(l2 * 1000.0, 2),
            "moved_verts": moved,
        }
        if max_d < 0.00025:
            empty_keys.append(name)
        if max_d > 0.065:
            exploding_keys.append((name, round(max_d * 1000.0, 2)))

    report["metrics"]["nonfinite_keys"] = invalid
    report["metrics"]["empty_keys"] = empty_keys
    report["metrics"]["exploding_keys"] = exploding_keys
    report["metrics"]["key_stats"] = key_stats
    report["checks"]["finite_and_bounded"] = not invalid and not empty_keys and not exploding_keys
    return basis, deltas


def _check_fixed_regions(base_info, basis, deltas, report):
    # 5. Zero non-head deltas
    base_verts = base_info["verts"]
    hf = base_info["head_frame"]
    non_head_mask = (base_info["head_weights"] < 0.001) | (base_verts[:, 2] < hf["non_head_z"])
    basis_non_head_max = (
        float(np.linalg.norm((basis - base_verts)[non_head_mask], axis=1).max())
        if non_head_mask.any()
        else 0.0
    )
    key_non_head_max = 0.0
    worst_non_head_key = ""
    for name, d in deltas.items():
        m = float(np.linalg.norm(d[non_head_mask], axis=1).max()) if non_head_mask.any() else 0.0
        if m > key_non_head_max:
            key_non_head_max, worst_non_head_key = m, name
    report["metrics"]["non_head_max_mm"] = round(max(basis_non_head_max, key_non_head_max) * 1000.0, 4)
    report["metrics"]["worst_non_head_key"] = worst_non_head_key
    report["checks"]["zero_non_head_deltas"] = max(basis_non_head_max, key_non_head_max) < 1e-4

    # 6. Zero rigid accessory deltas (glasses, hairpins, main hair/ears)
    parts = base_info["parts"]
    rigid_idx = np.array(sorted(set(parts["glasses"] + parts["hairpins"])), dtype=np.int64)
    hair_idx = np.array(sorted(set(parts["hair_ears"])), dtype=np.int64)
    rigid_max = (
        float(np.linalg.norm((basis - base_verts)[rigid_idx], axis=1).max()) if len(rigid_idx) else 0.0
    )
    hair_max = float(np.linalg.norm((basis - base_verts)[hair_idx], axis=1).max()) if len(hair_idx) else 0.0
    worst_rigid_key = "Basis" if rigid_max > 0 else ""
    for name, d in deltas.items():
        if len(rigid_idx):
            rm = float(np.linalg.norm(d[rigid_idx], axis=1).max())
            if rm > rigid_max:
                rigid_max, worst_rigid_key = rm, name
        if len(hair_idx):
            hm = float(np.linalg.norm(d[hair_idx], axis=1).max())
            hair_max = max(hair_max, hm)
    report["metrics"]["glasses_hairpin_max_mm"] = round(rigid_max * 1000.0, 4)
    report["metrics"]["worst_rigid_key"] = worst_rigid_key
    report["metrics"]["hair_ears_max_mm"] = round(hair_max * 1000.0, 4)
    report["checks"]["zero_rigid_accessory_deltas"] = rigid_max < 1e-4 and hair_max < 0.0008


def _check_mouth(mesh, base_info, report):
    parts, hf = base_info["parts"], base_info["head_frame"]
    # 7. Neutral mouth closed + jawOpen actually opens
    neutral_mouth = measure_mouth_open_mm(
        mesh, parts["head_shell"], None, mouth_z=hf["mouth_z"], head_cx=hf["head_cx"]
    )
    jawopen_mouth = measure_mouth_open_mm(
        mesh, parts["head_shell"], {"jawOpen": 1.0}, mouth_z=hf["mouth_z"], head_cx=hf["head_cx"]
    )
    report["metrics"]["neutral_mouth_open"] = neutral_mouth
    report["metrics"]["jawopen_mouth_open"] = jawopen_mouth
    report["checks"]["neutral_mouth_closed"] = (
        neutral_mouth["center_mm"] <= 3.5
        and neutral_mouth["mean_mm"] <= 3.5
        and jawopen_mouth["center_mm"] >= 10.0
    )


def _check_symmetry(parts, basis, deltas, report):
    # 9. L/R mirror symmetry & anatomical handedness (+X = Left, -X = Right)
    sym_failures = []
    handed_failures = []
    for lk, rk in SYMMETRIC_PAIRS:
        if lk not in deltas or rk not in deltas:
            continue
        ml = np.linalg.norm(deltas[lk], axis=1)
        mr = np.linalg.norm(deltas[rk], axis=1)
        max_l, max_r = float(ml.max()), float(mr.max())
        l2_l, l2_r = float(np.linalg.norm(ml)), float(np.linalg.norm(mr))
        r_max = min(max_l, max_r) / max(max_l, max_r, 1e-9)
        r_l2 = min(l2_l, l2_r) / max(l2_l, l2_r, 1e-9)
        if r_max < 0.72 or r_l2 < 0.68:
            sym_failures.append({"pair": [lk, rk], "max_ratio": round(r_max, 3), "l2_ratio": round(r_l2, 3)})
        # Weighted X centroid of moved verts: Left should be > 0 (+X), Right < 0 (-X)
        cx_l = float(np.sum(ml * basis[:, 0]) / max(ml.sum(), 1e-9))
        cx_r = float(np.sum(mr * basis[:, 0]) / max(mr.sum(), 1e-9))
        if cx_l <= 0.002 or cx_r >= -0.002:
            handed_failures.append({"pair": [lk, rk], "cx_left": round(cx_l, 4), "cx_right": round(cx_r, 4)})
    for lk, rk in OPPOSING_PAIRS:
        if lk not in deltas or rk not in deltas:
            continue
        ml = np.linalg.norm(deltas[lk], axis=1)
        mr = np.linalg.norm(deltas[rk], axis=1)
        r_max = min(float(ml.max()), float(mr.max())) / max(float(ml.max()), float(mr.max()), 1e-9)
        if r_max < 0.72:
            sym_failures.append({"pair": [lk, rk], "max_ratio": round(r_max, 3)})
        # Mean X displacement: jawLeft/mouthLeft moves +X, jawRight/mouthRight moves -X
        dx_l = float(np.sum(deltas[lk][:, 0] * ml) / max(ml.sum(), 1e-9))
        dx_r = float(np.sum(deltas[rk][:, 0] * mr) / max(mr.sum(), 1e-9))
        if dx_l <= 0.0005 or dx_r >= -0.0005:
            handed_failures.append({"pair": [lk, rk], "dx_left": round(dx_l, 5), "dx_right": round(dx_r, 5)})
    # Eye gaze direction sign check on detached irises
    iris_idx = np.array(parts["irises"], dtype=np.int64)
    if len(iris_idx):
        iris_l = iris_idx[basis[iris_idx, 0] > 0]
        iris_r = iris_idx[basis[iris_idx, 0] < 0]
        gaze_checks = [
            ("eyeLookInLeft", iris_l, 0, -1),  # left eye (+X) looks inward (-X)
            ("eyeLookOutLeft", iris_l, 0, +1),  # left eye (+X) looks outward (+X)
            ("eyeLookInRight", iris_r, 0, +1),  # right eye (-X) looks inward (+X)
            ("eyeLookOutRight", iris_r, 0, -1),  # right eye (-X) looks outward (-X)
            ("eyeLookUpLeft", iris_l, 2, +1),
            ("eyeLookDownLeft", iris_l, 2, -1),
            ("eyeLookUpRight", iris_r, 2, +1),
            ("eyeLookDownRight", iris_r, 2, -1),
        ]
        for k, idxs, axis, sign in gaze_checks:
            if k in deltas and len(idxs):
                mean_shift = float(deltas[k][idxs, axis].mean())
                if mean_shift * sign <= 0.001:
                    handed_failures.append(
                        {"gaze": k, "mean_shift_mm": round(mean_shift * 1000.0, 2), "expected_sign": sign}
                    )

    report["metrics"]["symmetry_failures"] = sym_failures
    report["metrics"]["handedness_failures"] = handed_failures
    report["checks"]["lr_mirror_symmetry_and_handedness"] = (
        len(sym_failures) == 0 and len(handed_failures) == 0
    )


def _check_stretch_and_clearance(base_info, basis, deltas, report):
    parts, hf = base_info["parts"], base_info["head_frame"]
    # 10. Edge stretch & glasses clearance across key poses
    test_poses = {
        "Neutral": {},
        "BlinkBoth": {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0},
        "EyeWide": {"eyeWideLeft": 1.0, "eyeWideRight": 1.0},
        "GazeLeft": {"eyeLookOutLeft": 1.0, "eyeLookInRight": 1.0},
        "GazeRight": {"eyeLookInLeft": 1.0, "eyeLookOutRight": 1.0},
        "GazeUp": {"eyeLookUpLeft": 1.0, "eyeLookUpRight": 1.0},
        "GazeDown": {"eyeLookDownLeft": 1.0, "eyeLookDownRight": 1.0},
        "JawOpen": {"jawOpen": 1.0},
        "Smile": {
            "mouthSmileLeft": 1.0,
            "mouthSmileRight": 1.0,
            "cheekSquintLeft": 0.6,
            "cheekSquintRight": 0.6,
        },
        "Pucker": {"mouthPucker": 1.0},
        "Funnel": {"mouthFunnel": 1.0},
        "VowelA": {"jawOpen": 0.75, "mouthLowerDownLeft": 0.25, "mouthLowerDownRight": 0.25},
        "VowelU": {"mouthPucker": 0.85, "mouthFunnel": 0.35, "jawOpen": 0.18},
        "TongueOut": {"jawOpen": 0.6, "tongueOut": 1.0},
        "Angry": {
            "browDownLeft": 1.0,
            "browDownRight": 1.0,
            "eyeSquintLeft": 0.6,
            "eyeSquintRight": 0.6,
            "noseSneerLeft": 0.7,
            "noseSneerRight": 0.7,
            "mouthFrownLeft": 0.7,
            "mouthFrownRight": 0.7,
        },
    }
    edges = base_info["head_edges"]
    ea = np.array([e[0] for e in edges], dtype=np.int64)
    eb = np.array([e[1] for e in edges], dtype=np.int64)
    # Rest lengths on Basis mesh
    basis_edge_len = np.linalg.norm(basis[ea] - basis[eb], axis=1)
    valid_e = basis_edge_len >= 0.0006
    ea_v, eb_v, bl_v = ea[valid_e], eb[valid_e], basis_edge_len[valid_e]
    # Check face/lash/iris clipping through glasses plane only when character wears glasses
    has_glasses = len(parts["glasses"]) > 0
    face_clip_idx = np.array(
        sorted(set(parts["head_shell"] + parts["lashes"] + parts["irises"])), dtype=np.int64
    )
    glasses_y = base_info["glasses_y"]

    worst_stretch = 1.0
    worst_compress = 1.0
    worst_pose = ""
    glasses_clip_poses = []
    for pname, weights in test_poses.items():
        pos = basis.copy()
        for k, w in weights.items():
            if k in deltas:
                pos += deltas[k] * w
        if len(ea_v):
            cur_len = np.linalg.norm(pos[ea_v] - pos[eb_v], axis=1)
            ratios = cur_len / bl_v
            rmax, rmin = float(ratios.max()), float(ratios.min())
            if rmax > worst_stretch:
                worst_stretch, worst_pose = rmax, pname
            worst_compress = min(worst_compress, rmin)
        if has_glasses:
            fc = pos[face_clip_idx]
            in_left = (fc[:, 0] - (hf["head_cx"] + 0.0495)) ** 2 + (
                fc[:, 2] - (hf["eye_z"] - 0.015)
            ) ** 2 < 0.030**2
            in_right = (fc[:, 0] - (hf["head_cx"] - 0.0490)) ** 2 + (
                fc[:, 2] - (hf["eye_z"] - 0.015)
            ) ** 2 < 0.030**2
            in_lens = in_left | in_right
            if in_lens.any():
                min_y_lens = float(fc[in_lens, 1].min())
                if min_y_lens < glasses_y - 0.0005:
                    glasses_clip_poses.append(
                        {"pose": pname, "min_y": round(min_y_lens, 4), "glasses_y": round(glasses_y, 4)}
                    )

    report["metrics"]["max_edge_stretch_ratio"] = round(worst_stretch, 3)
    report["metrics"]["min_edge_compress_ratio"] = round(worst_compress, 3)
    report["metrics"]["worst_stretch_pose"] = worst_pose
    report["metrics"]["glasses_clip_poses"] = glasses_clip_poses
    report["checks"]["edge_stretch_and_glasses_clearance"] = (
        worst_stretch <= 3.0 and worst_compress >= 0.12 and len(glasses_clip_poses) == 0
    )


def evaluate_checks(blend_path, base_info, glb_path, *, check_split_head=False):
    """Compare a fitted rig to an independent, pre-rig rest capture."""
    import bpy

    arm, meshes = _scene(blend_path)
    mesh = meshes[0]
    me = mesh.data
    report = {
        "blend": str(blend_path),
        "glb": str(glb_path) if glb_path else None,
        "checks": {},
        "metrics": {},
    }
    split = len(meshes) == 2 and mesh.name == "Head" and meshes[1].name == "Body"
    if split:
        seam = _split_correspondence(mesh, meshes[1], base_info)
        report["metrics"]["split_mesh"] = seam
    same_verts = len(me.vertices) == base_info["vert_count"]
    packed = [im for im in bpy.data.images if im.packed_file and min(im.size) >= 4096]
    layout = (len(meshes) == 1 or (split and seam["passed"])) and same_verts
    report["metrics"].update(
        mesh_count=len(meshes),
        material_count=len(me.materials),
        packed_4k_images=len(packed),
        vertex_count=len(me.vertices),
    )
    report["checks"]["split_mesh_single_material" if split else "single_mesh_single_material"] = bool(
        layout and len(me.materials) == 1 and len(packed) >= 3
    )
    _check_bones(arm, base_info, report)

    # 3. Exact ARKit-52 shape keys
    sk = me.shape_keys
    key_names = [kb.name for kb in sk.key_blocks] if sk else []
    missing_keys = [k for k in ARKIT_NAMES if k not in key_names]
    extra_keys = [k for k in key_names if k != "Basis" and k not in ARKIT_NAMES]
    report["metrics"]["shape_key_count"] = max(0, len(key_names) - 1)
    report["metrics"]["missing_arkit_keys"] = missing_keys
    report["metrics"]["extra_shape_keys"] = extra_keys
    report["checks"]["exact_arkit52_keys"] = bool(
        sk and sk.use_relative and key_names == ["Basis", *ARKIT_NAMES]
    )

    readable = same_verts and sk and "Basis" in key_names
    if readable:
        basis, deltas = _read_shapes(sk, report)
    else:
        report["checks"]["finite_and_bounded"] = False
    if not readable or report["metrics"]["nonfinite_keys"]:
        # Do not send nonfinite or mismatched geometry to BVH or to the renderer.
        glb = verify_glb(glb_path, check_split_head=check_split_head)
        report["metrics"]["glb"] = glb
        report["checks"]["glb_export_verified"] = glb["passed"]
        if check_split_head:
            report["checks"]["split_head_budget"] = False
        report["all_passed"] = False
        return report, arm, None

    _check_fixed_regions(base_info, basis, deltas, report)
    _check_mouth(mesh, base_info, report)

    # 8. Sclera cleaned & irises preserved (color-agnostic: supports green, red, blue, heterochromia)
    pbr_res = _sample_pbr_precheck_stats(mesh, base_info)
    report["metrics"]["sclera_texture"] = pbr_res["metrics"]["sclera_texture"]
    report["metrics"]["iris_texture"] = pbr_res["metrics"]["iris_texture"]
    report["checks"]["sclera_cleaned"] = pbr_res["checks"]["sclera_cleaned"]
    _check_symmetry(base_info["parts"], basis, deltas, report)
    _check_stretch_and_clearance(base_info, basis, deltas, report)

    # 11. Apply the same shading criteria as the upstream gate.
    report["metrics"]["base_pbr"] = {
        k: v
        for k, v in pbr_res["metrics"].items()
        if k not in ("sclera_texture", "iris_texture", "lash_texture")
    }
    report["checks"]["base_pbr_clean"] = all(
        ok for key, ok in pbr_res["checks"].items() if key != "sclera_cleaned"
    )

    # 12. Verify the independent export rather than inferring it from Blender.
    glb = verify_glb(glb_path, check_split_head=check_split_head)
    report["metrics"]["glb"] = glb
    report["checks"]["glb_export_verified"] = glb["passed"] and glb.get("meshes") == len(meshes)
    if check_split_head:
        budget = glb.get("split_head") or {}
        report["metrics"]["split_head"] = budget
        report["checks"]["split_head_budget"] = bool(
            split
            and seam["passed"]
            and budget.get("passed")
            and split_budget(len(me.vertices), len(key_names) - 1, seam["body_morph_count"])["passed"]
        )
    report["all_passed"] = all(report["checks"].values())
    return report, arm, mesh


def _pbr_channel_images(mat):
    nodes = pbr_nodes(mat)
    images = {
        full: nodes[key].image if key in nodes else None
        for full, key in (("base_color", "rgb"), ("normal", "nrm"), ("roughness", "rgh"), ("metallic", "mtl"))
    }
    images["orm"] = "rgh" in nodes and nodes["rgh"] == nodes.get("mtl")
    return images


def _sample_pbr_precheck_stats(mesh_obj, base_info: dict) -> dict:
    """Compute numeric PBR cleanliness stats over the face-front head_shell UV region."""
    me = mesh_obj.data
    mat = me.materials[0] if me.materials else None
    imgs = _pbr_channel_images(mat)
    parts = base_info["parts"]
    head_set = set(parts["head_shell"])
    verts = base_info["verts"]
    # Front-facing face-skin polygons on head_shell (relative to head_frame)
    hf = base_info["head_frame"]
    face_polys = []
    for p in me.polygons:
        vs = list(p.vertices)
        if not all(v in head_set for v in vs):
            continue
        c = verts[vs].mean(axis=0)
        if (
            c[1] < hf["front_y"] + 0.080
            and (hf["hz0"] + 0.025) <= c[2] <= (hf["hz1"] - 0.020)
            and abs(c[0] - hf["head_cx"]) <= 0.095
        ):
            face_polys.append(p.index)

    uv_data = me.uv_layers.active.data if me.uv_layers else None
    uvs = []
    if uv_data:
        for fi in face_polys:
            for li in me.polygons[fi].loop_indices:
                uvs.append(uv_data[li].uv[:])
    uv_arr = np.array(uvs, dtype=np.float64) if uvs else np.zeros((0, 2), dtype=np.float64)

    def _sample(arr):
        if arr is None or len(uv_arr) == 0:
            return None
        h, w = arr.shape[:2]
        ix = np.clip((uv_arr[:, 0] * w).astype(np.int64), 0, w - 1)
        iy = np.clip((uv_arr[:, 1] * h).astype(np.int64), 0, h - 1)
        return arr[iy, ix]

    nrm_u8, rgh_u8, mtl_u8 = (
        read_image_u8(imgs[name]) if imgs[name] else None for name in ("normal", "roughness", "metallic")
    )

    stats: dict = {"face_loop_samples": len(uv_arr)}
    if nrm_u8 is not None and len(uv_arr):
        ns = _sample(nrm_u8).astype(np.float64)
        dev = np.linalg.norm(ns - np.array([128.0, 128.0, 255.0]), axis=1)
        stats["normal_back_fraction"] = float(np.mean(ns[:, 2] < 128))
        stats["normal_length_error_p95"] = float(
            np.percentile(abs(np.linalg.norm(ns / 127.5 - 1, axis=1) - 1), 95)
        )
        stats["normal_dev_p50"] = round(float(np.percentile(dev, 50)), 2)
        stats["normal_dev_p90"] = round(float(np.percentile(dev, 90)), 2)
        stats["normal_dev_p99"] = round(float(np.percentile(dev, 99)), 2)
        stats["normal_dev_max"] = round(float(dev.max()), 2)
    if rgh_u8 is not None and len(uv_arr):
        ch = 1 if imgs["orm"] else 0
        rs = _sample(rgh_u8)[:, ch].astype(np.float64) / 255.0
        p05, p50, p95 = np.percentile(rs, [5, 50, 95])
        stats["roughness_p05"] = round(float(p05), 4)
        stats["roughness_p50"] = round(float(p50), 4)
        stats["roughness_p95"] = round(float(p95), 4)
        stats["roughness_span_90"] = round(float(p95 - p05), 4)
    if mtl_u8 is not None and len(uv_arr):
        ch = 2 if imgs["orm"] else 0
        ms = _sample(mtl_u8)[:, ch].astype(np.float64) / 255.0
        stats["metallic_p50"] = round(float(np.percentile(ms, 50)), 4)
        stats["metallic_p95"] = round(float(np.percentile(ms, 95)), 4)
        stats["metallic_max"] = round(float(ms.max()), 4)

    sclera_stat = sample_basecolor_faces(mesh_obj, base_info["sclera_faces"])
    iris_stat = sample_basecolor_faces(mesh_obj, base_info["iris_faces"])
    lash_set = set(parts["lashes"])
    lash_faces = [p.index for p in me.polygons if lash_set and lash_set.issuperset(p.vertices)]
    lash_stat = sample_basecolor_faces(mesh_obj, lash_faces) if lash_faces else {}
    stats["sclera_texture"] = sclera_stat
    stats["iris_texture"] = iris_stat
    stats["lash_texture"] = lash_stat

    checks = {
        "flat_skin_normal": stats.get("normal_dev_p99", 999.0) <= 3.0,
        "matte_uniform_skin_roughness": (
            stats.get("roughness_p05", 0.0) >= 0.78 and stats.get("roughness_span_90", 1.0) <= 0.12
        ),
        "zero_skin_metallic": stats.get("metallic_p95", 1.0) <= 0.02
        and stats.get("metallic_max", 1.0) <= 0.05,
        "sclera_cleaned": (
            "g_minus_b_p90" in sclera_stat
            and abs(sclera_stat["g_minus_b_p90"]) <= 0.055
            and sclera_stat["chroma_p90"] <= 0.095
            and sclera_stat["lum_mean"] >= 0.78
            and ("chroma_mean" not in iris_stat or iris_stat["chroma_mean"] >= 0.14)
        ),
    }
    if not base_info["porcelain"]:
        # Sculpted faces keep their detail and authored roughness range.
        checks.pop("flat_skin_normal")
        checks.pop("matte_uniform_skin_roughness")
        checks["valid_tangent_normals"] = (
            stats.get("normal_back_fraction", 1) < 0.01 and stats.get("normal_length_error_p95", 1) < 0.12
        )
        checks["skin_roughness_in_range"] = (
            stats.get("roughness_p05", 0.0) >= 0.08 and stats.get("roughness_p95", 2.0) <= 1.0
        )
    return {"metrics": stats, "checks": checks, "all_passed": all(checks.values())}


def _save(report, folder, kind, started):
    seconds = round(time.monotonic() - started, 2)
    report[kind + "_seconds"] = seconds
    report["passed"] = sum(report["checks"].values())
    report["total"] = len(report["checks"])
    path = Path(folder) / ("precheck.json" if kind == "precheck" else "checks.json")
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        kind.upper() + "_SUMMARY",
        json.dumps(
            {
                "all_passed": report["all_passed"],
                "checks": report["checks"],
                "score": f"{report['passed']}/{report['total']}",
                "seconds": seconds,
            }
        ),
    )


def run_precheck(blend_path, out_dir, tile_px=512, *, cfg=None, no_render=False, quick=False):
    import bpy

    started = time.monotonic()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    info = inspect_base(blend_path, cfg)
    mesh = next(o for o in bpy.context.scene.objects if o.type == "MESH" and o.find_armature())
    report = _sample_pbr_precheck_stats(mesh, info)
    report["blend"] = str(blend_path)
    if not no_render:
        from avatar_rig_kit._face3d_render import render_precheck

        images = _pbr_channel_images(mesh.data.materials[0])
        report["plate"] = render_precheck(mesh, info, images, out_dir, tile_px, quick)
    _save(report, out_dir, "precheck", started)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("blend", "out", "base", "glb", "config"):
        ap.add_argument("--" + name, type=Path, required=name in ("blend", "out"))
    for flag in ("quick", "no-render", "precheck", "check-split-head"):
        ap.add_argument("--" + flag, action="store_true")
    ap.add_argument("--tile", type=int)
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    if args.precheck and args.check_split_head:
        ap.error("--check-split-head is a post-rig check")
    if args.tile is not None and args.tile < 1:
        ap.error("--tile must be positive")
    cfg = load_config(args.config) if args.config else None
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    tile = args.tile or (384 if args.quick else 512)
    blend = str(args.blend.resolve())
    if args.precheck:
        report = run_precheck(blend, str(out), tile, cfg=cfg, no_render=args.no_render, quick=args.quick)
    else:
        base = (args.base or args.blend.with_name("rig-body.blend")).resolve()
        glb = (args.glb or args.blend.with_suffix(".glb")).resolve()
        started = time.monotonic()
        info = inspect_base(str(base), cfg)
        report, _, mesh = evaluate_checks(blend, info, str(glb), check_split_head=args.check_split_head)
        report["sheets"] = []
        if not args.no_render and mesh is not None:
            from avatar_rig_kit._face3d_render import render_sheets

            report["sheets"] = render_sheets(mesh, info, str(out), tile_px=tile, quick=args.quick)
        _save(report, out, "qa", started)
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
