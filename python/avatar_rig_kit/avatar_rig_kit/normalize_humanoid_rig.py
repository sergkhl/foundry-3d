"""Normalize uncompressed, static humanoid bind poses to Foundry VRM-Core.

Use normalize_glb(source, destination) or verify_vrm_core_glb(path). Blender
callers can build the source skin directly from an evaluated pose using
add_blender_skin(). Neither reading nor auditing a GLB imports bpy.

The input is in glTF metres (Y up, facing +Z). Pose the source at the desired
T-pose before baking. An A-pose cannot be changed to a T-pose and also retain
its original world-space skin surface. Animation retargeting is a separate step.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import struct
from collections import Counter
from pathlib import Path

import numpy as np

if __package__:
    from ._gltf import ARRAY_BUFFER, Document, hierarchy
else:
    from _gltf import ARRAY_BUFFER, Document, hierarchy


def _contracts_dir() -> Path:
    env_dir = (os.environ.get("FOUNDRY_CONTRACTS_DIR") or "").strip()
    if env_dir:
        candidate = Path(env_dir).expanduser().resolve()
        if (candidate / "humanoid-rig-v1.schema.json").is_file():
            return candidate
    here = Path(__file__).resolve()
    local = here.parent / "contracts"
    if (local / "humanoid-rig-v1.schema.json").is_file():
        return local
    for parent in here.parents:
        candidate = parent / "contracts"
        if (candidate / "humanoid-rig-v1.schema.json").is_file():
            return candidate
    raise FileNotFoundError("Could not locate contracts/humanoid-rig-v1.schema.json")


_RIG_SCHEMA = json.loads((_contracts_dir() / "humanoid-rig-v1.schema.json").read_text(encoding="utf-8"))
_CANONICAL_BONES = _RIG_SCHEMA["x-canonical-bones"]

IDENTITY = [0, 0, 0, 1]
SIDES = ("left", "right")
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")
ARM = ("Shoulder", "UpperArm", "LowerArm", "Hand")
LEG = ("UpperLeg", "LowerLeg", "Foot", "Toes")
LIMITS = {k: v["const"] for k, v in _RIG_SCHEMA["properties"]["limits"]["properties"].items()}


def _phalanges(finger):
    if finger == "Thumb":
        return ("Metacarpal", "Proximal", "Distal")
    return ("Proximal", "Intermediate", "Distal")


def _parents():
    result = {}

    def chain(parent, names):
        for name in names:
            result[name] = parent
            parent = name

    chain("root", ("hips", "spine", "chest", "upperChest", "neck", "head"))
    for side in SIDES:
        result[side + "Eye"] = "head"
    for side in SIDES:
        chain("upperChest", [side + part for part in ARM])
        for finger in FINGERS:
            chain(side + "Hand", [side + finger + part for part in _phalanges(finger)])
    for side in SIDES:
        chain("hips", [side + part for part in LEG])
    return result


PARENTS = _parents()
CORE_54 = tuple(str(name) for name in _CANONICAL_BONES["core54"])
if tuple(PARENTS) != CORE_54:
    raise ValueError("Parent hierarchy does not match contracts/humanoid-rig-v1.schema.json core54")
BASE_CORE = (str(_CANONICAL_BONES["root"]), *CORE_54)
BUST_CORE = ("root", "hips", "spine", "chest", "upperChest", "neck", "head", "leftEye", "rightEye") + tuple(
    side + part for side in SIDES for part in ARM
)
# VRM 1.0 expects both leg chains even for an upper-body-only skin.
VRM_LEG_NODES = tuple(side + part for side in SIDES for part in ("UpperLeg", "LowerLeg", "Foot"))
TWIST_BONES = tuple(dict(item) for item in _CANONICAL_BONES["defaultTwist4"])
TWIST_NAMES = tuple(item["name"] for item in TWIST_BONES)
SOCKET_PARENTS = {
    "Socket_Head": "head",
    "Socket_HeadTop": "head",
    "Socket_Forehead": "head",
    "Socket_EyeBridge": "head",
    "Socket_Chest": "upperChest",
    "Socket_Back": "upperChest",
    "Socket_Waist": "hips",
    "Socket_LeftHand": "leftHand",
    "Socket_RightHand": "rightHand",
}

# Legacy Mixamo aliases. Keep the wire names (including the namespace) as keys.
# fmt: off
MIXAMO_TO_VRM_CORE = {
    "mixamorig:Root": "root",
    "mixamorig:Hips": "hips",
    "mixamorig:Spine": "spine", "mixamorig:Spine1": "chest", "mixamorig:Spine2": "upperChest",
    "mixamorig:Neck": "neck", "mixamorig:Head": "head", "mixamorig:Jaw": "jaw",
    **{
        f"mixamorig:{side.title()}{src}": side + dst
        for side in SIDES
        for src, dst in zip(
            ("Eye", "Shoulder", "Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "ToeBase"),
            ("Eye", *ARM, *LEG), strict=True,
        )
    },
    **{
        f"mixamorig:{side.title()}Hand{src}{i}": side + finger + part
        for side in SIDES
        for src, finger in zip(("Thumb", "Index", "Middle", "Ring", "Pinky"), FINGERS, strict=True)
        for i, part in enumerate(_phalanges(finger), 1)
    },
}
# fmt: on

GAME_ENGINE_TO_VRM_CORE = {
    "Root": "root",
    "pelvis": "hips",
    "spine_01": "spine",
    "spine_02": "chest",
    "spine_03": "upperChest",
    "neck_01": "neck",
    "head": "head",
    "jaw": "jaw",
}
DEFAULT_TO_VRM_CORE = {
    "root": "hips",
    "spine04": "spine",
    "spine02": "chest",
    "spine01": "upperChest",
    "neck01": "neck",
    "head": "head",
    "jaw": "jaw",
}
for _side in SIDES:
    _suffix = _side[0]
    for _src, _dst in zip(
        ("eye", "clavicle", "upperarm", "lowerarm", "hand", "thigh", "calf", "foot", "ball"),
        ("Eye", *ARM, *LEG),
        strict=True,
    ):
        GAME_ENGINE_TO_VRM_CORE[f"{_src}_{_suffix}"] = _side + _dst
    for _src, _dst in zip(
        (
            "eye",
            "clavicle",
            "upperarm01",
            "lowerarm01",
            "wrist",
            "upperleg01",
            "lowerleg01",
            "foot",
            "toe2-1",
        ),
        ("Eye", *ARM, *LEG),
        strict=True,
    ):
        DEFAULT_TO_VRM_CORE[f"{_src}.{_suffix.upper()}"] = _side + _dst
    for _digit, _finger in enumerate(FINGERS, 1):
        for _j, _part in enumerate(_phalanges(_finger), 1):
            _name = _side + _finger + _part
            _src = "pinky" if _finger == "Little" else _finger.lower()
            GAME_ENGINE_TO_VRM_CORE[f"{_src}_{_j:02d}_{_suffix}"] = _name
            DEFAULT_TO_VRM_CORE[f"finger{_digit}-{_j}.{_suffix.upper()}"] = _name

CANONICAL = {name: name for name in (*BASE_CORE, "jaw", *TWIST_NAMES)}
RIG_MAPS = {
    "game_engine": GAME_ENGINE_TO_VRM_CORE,
    "default": DEFAULT_TO_VRM_CORE,
    "mixamo": MIXAMO_TO_VRM_CORE,
    "vrm": CANONICAL,
}


def _mapping(names, rig_type):
    if rig_type == "auto":
        if "hips" in names:
            rig_type = "vrm"
        elif "pelvis" in names:
            rig_type = "game_engine"
        elif "spine05" in names or "upperarm01.L" in names:
            rig_type = "default"
        elif "mixamorig:Hips" in names:
            rig_type = "mixamo"
        else:
            rig_type = "vrm"
    return rig_type, {**CANONICAL, **RIG_MAPS[rig_type]}


def _default_helper(name):
    """Fold MPFB default's split limbs and face controls into rigid core regions."""
    trunk = {"neck02": "neck", "neck03": "neck", "spine05": "spine", "spine03": "chest"}
    if name in trunk:
        return trunk[name]
    stem, _, suffix = name.partition(".")
    if stem.startswith(("special", "oculi", "levator", "temporalis", "risorius", "oris", "orbicularis")):
        return "head"
    if stem.startswith("tongue"):
        return "jaw"
    if suffix not in ("L", "R"):
        return None
    side = "left" if suffix == "L" else "right"
    if stem.startswith("toe"):
        return side + "Toes"
    if stem.startswith("metacarpal"):
        return side + "Hand"
    if stem == "breast":
        return "upperChest"
    if stem == "pelvis":
        return "hips"
    return {
        "shoulder01": side + "Shoulder",
        "upperarm02": side + "UpperArm",
        "lowerarm02": side + "LowerArm",
        "upperleg02": side + "UpperLeg",
        "lowerleg02": side + "LowerLeg",
    }.get(stem)


def _translation(position):
    result = np.eye(4)
    result[:3, 3] = position
    return result


def add_blender_skin(document, armature, *, scale=1.0):
    """Append the current bpy pose as a bind skin. Return bone names in palette order.

    Mesh coordinates must be evaluated in world space with the same scale.
    The Blender (X, Y, Z) to glTF (X, Z, -Y) basis conversion happens once.
    """
    import bpy
    from mathutils import Matrix

    if armature.type != "ARMATURE":
        raise TypeError("Expected a Blender armature")
    bpy.context.view_layer.update()
    basis = Matrix(((1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), (0, 0, 0, 1)))
    bones = list(armature.pose.bones)
    nodes = document.data["nodes"]
    indices = {bone.name: len(nodes) + i for i, bone in enumerate(bones)}
    world = {}
    for bone in bones:
        m = basis @ armature.matrix_world @ bone.matrix @ basis.transposed()
        m.translation *= scale
        world[bone.name] = m
    for bone in bones:
        mat = world[bone.name]
        if bone.parent:
            mat = world[bone.parent.name].inverted() @ mat
        else:
            document.data["scenes"][0]["nodes"].append(indices[bone.name])
        node = {"name": bone.name, "matrix": np.array(mat, dtype=float).T.ravel().tolist()}
        if bone.children:
            node["children"] = [indices[child.name] for child in bone.children]
        nodes.append(node)
    inverse = np.linalg.inv(np.array([np.asarray(mat, float) for mat in world.values()]))
    document.data["skins"].append(
        {"joints": list(indices.values()), "inverseBindMatrices": document.add(inverse, "MAT4")}
    )
    return list(indices)


def _skin_matrices(doc, skin, world):
    joints = skin["joints"]
    if not joints or len(joints) != len(set(joints)) or min(joints) < 0 or max(joints) >= len(world):
        raise ValueError("Invalid or duplicate skin joints")
    if "inverseBindMatrices" in skin:
        if doc.accessors[skin["inverseBindMatrices"]]["componentType"] != 5126:
            raise ValueError("Inverse binds must use float components")
        ibm = doc.array(skin["inverseBindMatrices"])
        if (
            ibm.shape != (len(joints), 4, 4)
            or not np.isfinite(ibm).all()
            or not np.allclose(ibm[:, 3], [0, 0, 0, 1], rtol=0.0, atol=1e-7)
        ):
            raise ValueError("inverseBindMatrices must contain a MAT4 for each joint")
    else:
        ibm = np.broadcast_to(np.eye(4), (len(joints), 4, 4))
    # The skinned mesh node transform cancels out in glTF world-space skinning.
    return world[joints] @ ibm


def _influences(doc, prim, njoints):
    attrs = prim["attributes"]
    sets = sorted(key[7:] for key in attrs if key.startswith("JOINTS_"))
    if not sets or set(sets) != {k[8:] for k in attrs if k.startswith("WEIGHTS_")}:
        raise ValueError("Missing paired JOINTS_n / WEIGHTS_n")
    if set(sets) != {str(i) for i in range(len(sets))}:
        raise ValueError("Non-contiguous skin attributes")
    pos = doc.array(attrs["POSITION"]).astype(float)
    joints, weights = [], []
    for key in sets:
        j_desc, w_desc = (doc.accessors[attrs[name + key]] for name in ("JOINTS_", "WEIGHTS_"))
        if j_desc["componentType"] not in (5121, 5123) or j_desc.get("normalized"):
            raise ValueError("JOINTS_n must use unsigned bytes or shorts")
        if w_desc["componentType"] != 5126 and (
            w_desc["componentType"] not in (5121, 5123) or not w_desc.get("normalized")
        ):
            raise ValueError("WEIGHTS_n must be floats or normalized unsigned integers")
        j = doc.array(attrs["JOINTS_" + key])
        w = doc.array(attrs["WEIGHTS_" + key]).astype(float)
        if j.shape != (len(pos), 4) or w.shape != j.shape or j.dtype.kind != "u" or j.max() >= njoints:
            raise ValueError("Invalid VEC4 joint index or weight count")
        if (w < 0).any() or not np.isfinite(w).all():
            raise ValueError("Invalid skin weights")
        joints.append(j)
        weights.append(w)
    if not np.isfinite(pos).all() or pos.shape != (len(pos), 3):
        raise ValueError("Invalid vertex positions")
    return pos, np.hstack(joints), np.hstack(weights)


def _skin(pos, joints, weights, matrices):
    points = np.column_stack((pos, np.ones(len(pos))))
    result = np.zeros_like(pos)
    for j, w in zip(joints.T, weights.T, strict=True):
        result += np.einsum("nij,nj->ni", matrices[j, :3], points) * w[:, None]
    if not np.isfinite(result).all():
        raise ValueError("Non-finite skinned positions")
    return result


def top_four(weights):
    """Stable ties use palette order. Outputs are valid glTF VEC4 attributes."""
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Non-finite or negative bone weights")
    indices = np.argsort(-weights, axis=1, kind="stable")[:, :4]
    values = np.take_along_axis(weights, indices, axis=1)
    totals = values.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("Vertex without any skin influence")
    indices[values == 0] = 0
    return indices.astype(np.uint16), (values / totals).astype(np.float32)


def synthesize_twist_weights(points, weights, names, pivots):
    """Split arm influence along the actual limb, with a cubic smoothstep ramp."""
    out = weights.copy()
    for cfg in TWIST_BONES:
        parent = cfg["parent"]
        child = parent.replace("LowerArm", "Hand").replace("UpperArm", "LowerArm")
        axis = pivots[child] - pivots[parent]
        if np.dot(axis, axis) < 1e-10:
            raise ValueError(f"Degenerate limb {parent}")
        t = np.clip(((points - pivots[parent]) @ axis) / (axis @ axis), 0, 1)
        t = t * t * (3 - 2 * t)
        i, j = names.index(parent), names.index(cfg["name"])
        if not np.any(out[:, j]):
            out[:, j] = out[:, i] * t
            out[:, i] -= out[:, j]
    return top_four(out)


def _source_nodes(data, world, rig_type):
    """Resolve one humanoid shared across all of the avatar's mesh skins."""
    nodes = data["nodes"]
    joint_ids = list(dict.fromkeys(i for skin in data["skins"] for i in skin["joints"]))
    rig_type, aliases = _mapping({nodes[i].get("name") for i in joint_ids}, rig_type)
    vrm = data.get("extensions", {}).get("VRMC_vrm", {})
    by_id = {v["node"]: k for k, v in vrm.get("humanoid", {}).get("humanBones", {}).items()}
    ids, redirects = {}, {}
    for i in joint_ids:
        original = nodes[i].get("name", f"Joint_{i}")
        if original.startswith("Socket_"):
            if original not in SOCKET_PARENTS:
                raise ValueError(f"Cannot skin an unknown rigid socket {original}")
            redirects[i] = SOCKET_PARENTS[original]
            continue
        name = by_id.get(i, aliases.get(original))
        if name is None and rig_type == "default":
            dest = _default_helper(original)
            if dest:
                redirects[i] = dest
                continue
        name = name or original
        if name in ids:
            raise ValueError(f"Ambiguous joint {name}, expected one shared humanoid")
        ids[name] = i
    pivots = {name: world[i, :3, 3].copy() for name, i in ids.items()}
    missing = set(CORE_54) - ids.keys() - {"leftEye", "rightEye", "upperChest"}
    if missing:
        raise ValueError(f"Missing core joints: {sorted(missing)}")
    height = pivots["head"][1] - min(pivots[s + "Foot"][1] for s in SIDES)
    # Standard MPFB game_engine and Mixamo have no eye pivots. Prefer real,
    # fitted eye joints when supplied. The fallback is scaled to head height.
    sign = 1 if pivots["leftUpperArm"][0] > pivots["rightUpperArm"][0] else -1
    for s, side in zip((1, -1), SIDES, strict=True):
        pivots.setdefault(
            side + "Eye", pivots["head"] + height * np.array([s * sign * 0.022, 0.026, sign * 0.05])
        )
    pivots.setdefault("upperChest", (pivots["chest"] + pivots["neck"]) * 0.5)
    for cfg in TWIST_BONES:
        parent = cfg["parent"]
        end = parent.replace("LowerArm", "Hand").replace("UpperArm", "LowerArm")
        pivots[cfg["name"]] = (pivots[parent] + pivots[end]) * 0.5
    pivots["root"] = np.zeros(3)
    for name in (*BASE_CORE, *TWIST_NAMES):
        if name not in ids:
            ids[name] = len(nodes)
            nodes.append({"name": name})
    if len(ids) > LIMITS["maxTotalSkinJoints"]:
        raise ValueError(f"Too many skin joints: {len(ids)} > 96")
    for i, name in redirects.items():
        if name == "jaw" and "jaw" not in ids:
            redirects[i] = "head"
    return rig_type, ids, pivots, redirects, sign


def _install_skeleton(data, ids, pivots, parents, redirects, height):
    nodes = data["nodes"]
    by_index = {i: name for name, i in ids.items()}
    parent_names = {**PARENTS, "jaw": "head", **{t["name"]: t["parent"] for t in TWIST_BONES}}
    for name, i in ids.items():
        if name in parent_names or name == "root":
            continue
        p = parents.get(i)
        while p is not None and p not in by_index and p not in redirects:
            p = parents.get(p)
        parent_names[name] = by_index.get(p, redirects.get(p, "root"))

    # Socket locations are in the glTF bone frame, in metres at 1.74 m.
    eye = (pivots["leftEye"] + pivots["rightEye"]) * 0.5 - pivots["head"]
    unit = height / 1.74
    socket_offsets = {
        "Socket_Head": [0.0, 0.0, 0.0],
        "Socket_HeadTop": [0, height - pivots["head"][1], 0],
        "Socket_Forehead": eye + np.array([0, 0.047, 0.019]) * unit,
        "Socket_EyeBridge": eye + np.array([0, 0, 0.021]) * unit,
        "Socket_Chest": np.array([0, 0.085, 0.125]) * unit,
        "Socket_Back": np.array([0, 0.085, -0.102]) * unit,
        "Socket_Waist": np.array([0, 0.075, 0]) * unit,
        "Socket_LeftHand": np.array([0.082, 0, 0]) * unit,
        "Socket_RightHand": np.array([-0.082, 0, 0]) * unit,
    }
    sockets = {}
    for name in SOCKET_PARENTS:
        existing = [i for i, node in enumerate(nodes) if node.get("name") == name]
        if len(existing) > 1:
            raise ValueError(f"Duplicate socket {name}")
        if not existing:
            existing.append(len(nodes))
            nodes.append({"name": name})
        sockets[name] = existing[0]

    managed = set(ids.values()) | set(sockets.values())
    for node in nodes:
        if "children" in node:
            children = [c for c in node["children"] if c not in managed]
            if children:
                node["children"] = children
            else:
                del node["children"]
    for name, i in {**ids, **sockets}.items():
        node = nodes[i]
        node.pop("matrix", None)
        node.pop("scale", None)
        node.update(name=name, rotation=IDENTITY.copy())
        if name == "root":
            node["translation"] = [0, 0, 0]
            continue
        if name in sockets:
            parent = SOCKET_PARENTS[name]
            offset = socket_offsets[name]
        else:
            parent = parent_names[name]
            offset = pivots[name] - pivots[parent]
        node["translation"] = np.asarray(offset, float).tolist()
        nodes[ids[parent]].setdefault("children", []).append(i)

    for scene in data.setdefault("scenes", [{"nodes": []}]):
        scene["nodes"] = [n for n in scene.get("nodes", []) if n not in managed]
        scene["nodes"].append(ids["root"])
    for cfg in TWIST_BONES:
        roll = {k: cfg[k] for k in ("rollAxis", "weight")}
        roll["source"] = ids[cfg["source"]]
        nodes[ids[cfg["name"]]].setdefault("extensions", {})["VRMC_node_constraint"] = {
            "specVersion": "1.0",
            "constraint": {"roll": roll},
        }


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_node_index(value: object, node_count: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < node_count


def _validate_limit_payload(limit_obj: object, context: str) -> list[str]:
    errors: list[str] = []
    if not isinstance(limit_obj, dict):
        return [f"{context}: limit must be an object"]
    kinds = list(limit_obj.keys())
    if len(kinds) != 1 or kinds[0] not in ("cone", "hinge", "spherical"):
        return [f"{context}: limit must define exactly one of cone, hinge, or spherical"]
    kind = kinds[0]
    cfg = limit_obj[kind]
    if not isinstance(cfg, dict):
        return [f"{context}.{kind}: must be an object"]
    allowed_keys = {"angle", "rotation"} if kind in ("cone", "hinge") else {"pitch", "yaw", "rotation"}
    unknown = sorted(set(cfg) - allowed_keys)
    if unknown:
        errors.append(f"{context}.{kind}: unexpected keys {unknown}")
    if "rotation" in cfg:
        rot = cfg["rotation"]
        if (
            not isinstance(rot, (list, tuple))
            or len(rot) != 4
            or not all(_is_finite_number(v) for v in rot)
        ):
            errors.append(f"{context}.{kind}.rotation: expected 4 finite numbers")
        else:
            norm = math.sqrt(sum(float(v) * float(v) for v in rot))
            if abs(norm - 1.0) > 1e-3:
                errors.append(f"{context}.{kind}.rotation: expected unit quaternion (norm={norm:.6g})")
    if kind in ("cone", "hinge"):
        angle = cfg.get("angle")
        if not _is_finite_number(angle) or not (0.0 <= float(angle) <= math.pi):
            errors.append(f"{context}.{kind}.angle: must be a finite number in [0, pi]")
    else:
        for axis in ("pitch", "yaw"):
            pair = cfg.get(axis)
            if (
                not isinstance(pair, (list, tuple))
                or len(pair) != 2
                or not all(_is_finite_number(v) for v in pair)
            ):
                errors.append(f"{context}.spherical.{axis}: expected [min, max] finite numbers")
            else:
                lo, hi = float(pair[0]), float(pair[1])
                if lo > hi or lo < -math.pi or hi > math.pi:
                    errors.append(
                        f"{context}.spherical.{axis}: expected -pi <= min <= max <= pi, got [{lo}, {hi}]"
                    )
    return errors


def _normalize_spring_limit_extension(spec: object, context: str = "VRMC_springBone_limit") -> dict:
    if not isinstance(spec, dict):
        raise TypeError(f"{context}: expected dict")
    if "limit" in spec:
        version = spec.get("specVersion", "1.0")
        if version != "1.0":
            raise ValueError(f"{context}: unsupported specVersion {version!r}")
        limit_obj = spec["limit"]
    else:
        limit_obj = spec
    errors = _validate_limit_payload(limit_obj, context)
    if errors:
        raise ValueError("; ".join(errors))
    kind = next(iter(limit_obj))
    cfg = limit_obj[kind]
    clean_cfg: dict = {}
    if "rotation" in cfg:
        clean_cfg["rotation"] = [float(v) for v in cfg["rotation"]]
    if kind in ("cone", "hinge"):
        clean_cfg["angle"] = float(cfg["angle"])
    else:
        clean_cfg["pitch"] = [float(cfg["pitch"][0]), float(cfg["pitch"][1])]
        clean_cfg["yaw"] = [float(cfg["yaw"][0]), float(cfg["yaw"][1])]
    return {"specVersion": "1.0", "limit": {kind: clean_cfg}}


def _is_limit_spec(value: object) -> bool:
    return isinstance(value, dict) and bool({"cone", "hinge", "spherical", "limit"} & set(value))


def _count_spring_bone_limits(doc_json: dict) -> int:
    sb = doc_json.get("extensions", {}).get("VRMC_springBone")
    if not isinstance(sb, dict):
        return 0
    count = 0
    for spring in sb.get("springs", []):
        if not isinstance(spring, dict):
            continue
        for joint in spring.get("joints", []):
            if (
                isinstance(joint, dict)
                and isinstance(joint.get("extensions"), dict)
                and "VRMC_springBone_limit" in joint["extensions"]
            ):
                count += 1
    return count


def validate_spring_bone_limits(doc_json: dict) -> list[str]:
    """Validate all VRMC_springBone_limit extensions on spring joints in a glTF JSON dict."""
    errors: list[str] = []
    if not isinstance(doc_json, dict):
        return ["glTF document must be a dict"]
    sb = doc_json.get("extensions", {}).get("VRMC_springBone")
    if sb is None:
        return errors
    if not isinstance(sb, dict):
        return ["VRMC_springBone must be an object"]
    springs = sb.get("springs", [])
    if not isinstance(springs, list):
        return ["VRMC_springBone.springs must be a list"]

    limit_count = 0
    for si, spring in enumerate(springs):
        if not isinstance(spring, dict):
            continue
        joints = spring.get("joints", [])
        if not isinstance(joints, list):
            continue
        for ji, joint in enumerate(joints):
            if not isinstance(joint, dict):
                continue
            exts = joint.get("extensions")
            if not isinstance(exts, dict) or "VRMC_springBone_limit" not in exts:
                continue
            limit_count += 1
            ctx = f"VRMC_springBone.springs[{si}].joints[{ji}].VRMC_springBone_limit"
            ext = exts["VRMC_springBone_limit"]
            if not isinstance(ext, dict):
                errors.append(f"{ctx}: must be an object")
                continue
            if ext.get("specVersion") != "1.0":
                errors.append(f"{ctx}: expected specVersion '1.0'")
            errors.extend(_validate_limit_payload(ext.get("limit"), ctx))

    used = doc_json.get("extensionsUsed", [])
    if limit_count > 0 and (not isinstance(used, list) or "VRMC_springBone_limit" not in used):
        errors.append("VRMC_springBone_limit is used on spring joints but missing from extensionsUsed")
    return errors


def apply_spring_bone_limits(doc_json: dict, limits_by_chain_or_joint: dict) -> int:
    """Attach validated VRMC_springBone_limit extensions to spring joints in place.

    Keys in ``limits_by_chain_or_joint`` may be:
      - spring joint node name (str) -> limit dict
      - spring joint node index (int) -> limit dict
      - spring chain name (str) -> limit dict (applied to every joint in the chain)
      - spring chain name (str) -> {joint_name_or_index: limit dict}

    Adds ``"VRMC_springBone_limit"`` to ``extensionsUsed`` (never ``extensionsRequired``)
    whenever any spring joint carries the extension. Returns the number of updated joints.
    """
    if not isinstance(doc_json, dict):
        raise TypeError("doc_json must be a dict")
    if not isinstance(limits_by_chain_or_joint, dict):
        raise TypeError("limits_by_chain_or_joint must be a dict")
    if not limits_by_chain_or_joint:
        if _count_spring_bone_limits(doc_json) > 0:
            used = doc_json.setdefault("extensionsUsed", [])
            if "VRMC_springBone_limit" not in used:
                used.append("VRMC_springBone_limit")
        return 0

    sb = doc_json.get("extensions", {}).get("VRMC_springBone")
    if sb is None:
        raise ValueError("Document has no VRMC_springBone.springs to attach limits to")
    if not isinstance(sb, dict):
        raise TypeError("VRMC_springBone must be a dict")
    springs_raw = sb.get("springs")
    if springs_raw is None:
        raise ValueError("Document has no VRMC_springBone.springs to attach limits to")
    if not isinstance(springs_raw, list):
        raise TypeError("VRMC_springBone.springs must be a list")

    nodes = doc_json.get("nodes", [])
    springs = sb["springs"]
    chain_joints: dict[str, set[str | int]] = {}
    all_joint_indices: set[int] = set()
    all_joint_names: set[str] = set()
    for spring in springs:
        if not isinstance(spring, dict):
            continue
        cname = spring.get("name")
        cset = chain_joints.setdefault(cname, set()) if isinstance(cname, str) else None
        for joint in spring.get("joints", []):
            if not isinstance(joint, dict):
                continue
            node_idx = joint.get("node")
            if _is_node_index(node_idx, len(nodes)):
                all_joint_indices.add(node_idx)
                if cset is not None:
                    cset.add(node_idx)
                jname = nodes[node_idx].get("name") if isinstance(nodes[node_idx], dict) else None
                if isinstance(jname, str):
                    all_joint_names.add(jname)
                    if cset is not None:
                        cset.add(jname)

    chain_wide: dict[str, dict] = {}
    chain_per_joint: dict[str, dict[str | int, dict]] = {}
    joint_direct: dict[str | int, dict] = {}

    for key, raw_spec in limits_by_chain_or_joint.items():
        if isinstance(key, str) and key in chain_joints and not (key in all_joint_names and _is_limit_spec(raw_spec)):
            if _is_limit_spec(raw_spec):
                chain_wide[key] = _normalize_spring_limit_extension(raw_spec, f"chain[{key}]")
            elif isinstance(raw_spec, dict):
                nested: dict[str | int, dict] = {}
                for j_key, j_spec in raw_spec.items():
                    if j_key not in chain_joints[key]:
                        raise ValueError(f"Unknown joint {j_key!r} in spring chain {key!r}")
                    nested[j_key] = _normalize_spring_limit_extension(j_spec, f"chain[{key}][{j_key}]")
                chain_per_joint[key] = nested
            else:
                raise ValueError(f"chain[{key}]: expected limit dict or per-joint mapping")
        elif (isinstance(key, str) and key in all_joint_names) or (
            isinstance(key, int) and not isinstance(key, bool) and key in all_joint_indices
        ):
            joint_direct[key] = _normalize_spring_limit_extension(raw_spec, f"joint[{key}]")
        else:
            raise ValueError(f"Unknown spring chain or joint: {key!r}")

    updated = 0
    for spring in springs:
        if not isinstance(spring, dict):
            continue
        cname = spring.get("name", "")
        nested = chain_per_joint.get(cname, {})
        for joint in spring.get("joints", []):
            if not isinstance(joint, dict):
                continue
            node_idx = joint.get("node")
            jname = nodes[node_idx].get("name") if _is_node_index(node_idx, len(nodes)) else None
            resolved = None
            if node_idx in joint_direct:
                resolved = joint_direct[node_idx]
            elif jname is not None and jname in joint_direct:
                resolved = joint_direct[jname]
            elif node_idx in nested:
                resolved = nested[node_idx]
            elif jname is not None and jname in nested:
                resolved = nested[jname]
            elif cname in chain_wide:
                resolved = chain_wide[cname]
            if resolved is not None:
                joint.setdefault("extensions", {})["VRMC_springBone_limit"] = copy.deepcopy(resolved)
                updated += 1

    if _count_spring_bone_limits(doc_json) > 0:
        used = doc_json.setdefault("extensionsUsed", [])
        if "VRMC_springBone_limit" not in used:
            used.append("VRMC_springBone_limit")
    return updated


def build_khr_character_extension(doc_json: dict) -> dict:
    """Build a Khronos KHR_character 1.0 extension object from a VRM-Core glTF JSON dict."""
    if not isinstance(doc_json, dict):
        raise TypeError("doc_json must be a dict")
    nodes = doc_json.get("nodes", [])
    if not isinstance(nodes, list):
        raise TypeError("glTF nodes must be a list")
    vrm = doc_json.get("extensions", {}).get("VRMC_vrm", {})
    vrm_bones = vrm.get("humanoid", {}).get("humanBones", {}) if isinstance(vrm, dict) else {}
    if not isinstance(vrm_bones, dict) or not vrm_bones:
        raise ValueError("Cannot build KHR_character without VRMC_vrm.humanoid.humanBones")

    humanoid: dict[str, int] = {}
    for bone_name, info in vrm_bones.items():
        if not isinstance(info, dict) or not _is_node_index(info.get("node"), len(nodes)):
            raise ValueError(f"Invalid VRMC_vrm node index for humanoid bone {bone_name!r}")
        humanoid[str(bone_name)] = int(info["node"])

    parent_map: dict[int, int] = {}
    for idx, node in enumerate(nodes):
        if not isinstance(node, dict):
            continue
        for child in node.get("children", []):
            if _is_node_index(child, len(nodes)):
                parent_map[child] = idx

    root_idx: int | None = None
    skin_skeletons = [
        skin["skeleton"]
        for skin in doc_json.get("skins", [])
        if isinstance(skin, dict) and _is_node_index(skin.get("skeleton"), len(nodes))
    ]
    if skin_skeletons and len(set(skin_skeletons)) == 1:
        root_idx = int(skin_skeletons[0])
    else:
        named_roots = [i for i, n in enumerate(nodes) if isinstance(n, dict) and n.get("name") == "root"]
        if len(named_roots) == 1:
            root_idx = named_roots[0]
        else:
            cur = humanoid.get("hips", next(iter(humanoid.values())))
            visited: set[int] = set()
            while cur in parent_map and cur not in visited:
                visited.add(cur)
                cur = parent_map[cur]
            root_idx = int(cur)

    skin_joints = {
        j
        for skin in doc_json.get("skins", [])
        if isinstance(skin, dict)
        for j in skin.get("joints", [])
        if isinstance(j, int) and not isinstance(j, bool)
    }
    found_sockets: dict[str, int] = {}
    for idx, node in enumerate(nodes):
        if idx in skin_joints or not isinstance(node, dict):
            continue
        name = node.get("name")
        if isinstance(name, str) and name.startswith("Socket_") and name not in found_sockets:
            found_sockets[name] = idx

    sockets: dict[str, int] = {}
    for name in SOCKET_PARENTS:
        if name in found_sockets:
            sockets[name] = found_sockets[name]
    for name in sorted(found_sockets):
        if name not in sockets:
            sockets[name] = found_sockets[name]

    return {
        "specVersion": "1.0",
        "skeleton": {
            "root": root_idx,
            "humanoid": humanoid,
        },
        "sockets": sockets,
    }


def inject_khr_character(doc_json: dict) -> dict:
    """Emit Khronos KHR_character alongside VRMC_vrm and register it in extensionsUsed only."""
    khr = build_khr_character_extension(doc_json)
    doc_json.setdefault("extensions", {})["KHR_character"] = khr
    used = doc_json.setdefault("extensionsUsed", [])
    if "KHR_character" not in used:
        used.append("KHR_character")
    return khr


def _extract_spring_bone_limits_by_node(data: dict, redirects: dict[int, str], ids: dict[str, int]) -> dict[int, dict]:
    sb = data.get("extensions", {}).get("VRMC_springBone")
    if not isinstance(sb, dict):
        return {}
    limits: dict[int, dict] = {}
    for spring in sb.get("springs", []):
        if not isinstance(spring, dict):
            continue
        for joint in spring.get("joints", []):
            if not isinstance(joint, dict):
                continue
            exts = joint.get("extensions")
            if not isinstance(exts, dict) or "VRMC_springBone_limit" not in exts:
                continue
            node = joint.get("node")
            if isinstance(node, int) and not isinstance(node, bool):
                target = ids[redirects[node]] if node in redirects else node
                limits[target] = copy.deepcopy(exts["VRMC_springBone_limit"])
    return limits


def _spring_extension(chains, colliders, ids, prior_limits=None):
    """Convert named spring chains and named sphere/capsule colliders to VRMC."""
    result = {"specVersion": "1.0", "springs": []}
    if colliders:
        entries = [{"node": ids[c["node"]], "shape": c["shape"]} for c in colliders]
        result.update(
            colliders=entries, colliderGroups=[{"name": "body", "colliders": list(range(len(entries)))}]
        )
    prior_limits = prior_limits or {}
    for chain in chains:
        settings = {
            key: chain[key] for key in ("stiffness", "dragForce", "gravityPower", "hitRadius") if key in chain
        }
        chain_limits = chain.get("springBoneLimits") or {}
        chain_default_limit = chain.get("limit")
        joints = []
        for n in chain["joints"]:
            node_idx = ids[n]
            joint = dict(node=node_idx, **settings)
            resolved_limit = None
            if n in chain_limits:
                resolved_limit = chain_limits[n]
            elif chain_default_limit is not None:
                resolved_limit = chain_default_limit
            elif node_idx in prior_limits:
                resolved_limit = prior_limits[node_idx]
            if resolved_limit is not None:
                joint["extensions"] = {
                    "VRMC_springBone_limit": _normalize_spring_limit_extension(
                        resolved_limit, f"spring[{chain.get('name', '')}].joint[{n}]"
                    )
                }
            joints.append(joint)
        spring = {"name": chain["name"], "joints": joints}
        if colliders:
            spring["colliderGroups"] = [0]
        result["springs"].append(spring)
    return result


def _extensions(data, ids, meta, chains, colliders, prior_spring_limits=None):
    extensions = data.setdefault("extensions", {})
    vrm = extensions.setdefault("VRMC_vrm", {})
    human = {name: {"node": ids[name]} for name in (*CORE_54, "jaw") if name in ids}
    default_meta = {
        "name": "Foundry humanoid",
        "version": "1.0",
        "authors": ["Foundry 3D"],
        "licenseUrl": "https://vrm.dev/licenses/1.0/",
    }
    vrm.update(
        specVersion="1.0",
        meta={**default_meta, **vrm.get("meta", {}), **(meta or {})},
        humanoid={"humanBones": human},
    )
    if chains or colliders:
        extensions["VRMC_springBone"] = _spring_extension(
            chains, colliders, ids, prior_limits=prior_spring_limits
        )
    used = data.setdefault("extensionsUsed", [])
    for name in ("VRMC_vrm", "VRMC_node_constraint", "VRMC_springBone"):
        if name == "VRMC_node_constraint" and not any(t in ids for t in TWIST_NAMES):
            continue
        if name not in used and (name != "VRMC_springBone" or name in extensions):
            used.append(name)
    if _count_spring_bone_limits(data) > 0 and "VRMC_springBone_limit" not in used:
        used.append("VRMC_springBone_limit")


def _primitives(data):
    seen = {}
    for node in data["nodes"]:
        if "skin" not in node:
            continue
        mesh, skin = node["mesh"], node["skin"]
        if not 0 <= mesh < len(data["meshes"]) or not 0 <= skin < len(data["skins"]):
            raise ValueError("Invalid mesh or skin reference")
        if mesh in seen:
            if seen[mesh] != skin:
                raise ValueError("A shared mesh cannot be rebound to two different skins")
            continue
        seen[mesh] = skin
        for prim in data["meshes"][mesh]["primitives"]:
            yield mesh, skin, prim
    if not seen:
        raise ValueError("No skinned primitives")


def _replace_attributes(doc, prim, joints, weights):
    attrs = prim["attributes"]
    for key in list(attrs):
        if key.startswith(("JOINTS_", "WEIGHTS_")):
            del attrs[key]
    attrs["JOINTS_0"] = doc.add(joints, "VEC4", 5121, target=ARRAY_BUFFER)
    attrs["WEIGHTS_0"] = doc.add(weights, "VEC4", target=ARRAY_BUFFER)


def normalize_document(doc, *, rig_type="auto", meta=None, spring_chains=(), colliders=()):
    """Bake a Document in place. Return measured bind error and source details.

    For each source joint G with inverse bind B, set B' = inv(G') @ A @ G @ B,
    with A the common ground/centering transform. Thus G' @ B' = A @ G @ B.
    Roll children inherit the parent's complete bind product. Compare actual
    skinned positions after float32 serialization, including weight truncation.
    """
    data = doc.data
    if any(c["target"].get("path") != "weights" for a in data.get("animations", []) for c in a["channels"]):
        raise ValueError("Bake a static bind pose first. Retarget joint animation separately.")
    parents, world = hierarchy(data["nodes"])
    products = [_skin_matrices(doc, skin, world) for skin in data["skins"]]
    original = []
    for _, k, prim in _primitives(data):
        pos, j, w = _influences(doc, prim, len(products[k]))
        if np.max(np.abs(w.sum(axis=1) - 1)) > 1e-4:
            raise ValueError("Source skin weights must sum to one")
        original.append((k, prim, pos, j, w, _skin(pos, j, w, products[k])))
    points = np.concatenate([item[-1] for item in original])
    rig, ids, pivots, redirects, sign = _source_nodes(data, world, rig_type)
    basis = np.array([sign, 1, sign], dtype=float)
    height = float(np.ptp(points[:, 1]))
    delta = np.array([-sign * (points[:, 0].min() + points[:, 0].max()) * 0.5, -points[:, 1].min(), 0])
    align = _translation(delta) @ np.diag([*basis, 1.0])
    pivots = {name: v * basis + delta if name != "root" else v for name, v in pivots.items()}
    prior_spring_limits = _extract_spring_bone_limits_by_node(data, redirects, ids)
    _install_skeleton(data, ids, pivots, parents, redirects, height)
    _extensions(data, ids, meta, spring_chains, colliders, prior_spring_limits=prior_spring_limits)
    palette = [*BASE_CORE, *TWIST_NAMES, *(n for n in ids if n not in BASE_CORE and n not in TWIST_NAMES)]
    by_index = {i: name for name, i in ids.items()} | redirects
    remaps = []
    _, baked = hierarchy(data["nodes"])
    ordered = [ids[n] for n in palette]
    for k, skin in enumerate(data["skins"]):
        old_names = [by_index[i] for i in skin["joints"]]
        remaps.append(np.array([palette.index(n) for n in old_names]))
        bind = {
            by_index[i]: product
            for i, product in zip(skin["joints"], products[k], strict=True)
            if i not in redirects
        }
        for cfg in TWIST_BONES:
            bind.setdefault(cfg["name"], bind.get(cfg["parent"], np.eye(4)))
        targets = np.stack([bind.get(n, np.eye(4)) for n in palette])
        ibm = np.linalg.inv(baked[ordered]) @ align @ targets
        skin.update(skeleton=ids["root"], joints=ordered, inverseBindMatrices=doc.add(ibm, "MAT4"))
        products[k] = _skin_matrices(doc, skin, baked)

    error = 0.0
    for k, prim, pos, old_j, old_w, before in original:
        expected = before * basis + delta
        weights = np.zeros((len(pos), len(palette)))
        np.add.at(weights, (np.arange(len(pos))[:, None], remaps[k][old_j]), old_w)
        j, w = synthesize_twist_weights(expected, weights, palette, pivots)
        _replace_attributes(doc, prim, j, w)
        after = _skin(pos, j, w, products[k])
        error = max(error, float(np.linalg.norm(after - expected, axis=1).max()))
    if error >= 1e-4:
        raise ValueError(f"Rest skinning changed by {error:.8g} m after normalization")
    # KHR_character and VRMC_springBone_limit reference only node indices / inline scalars,
    # so hide them from Document.compact() while preserving any unknown binary extensions.
    non_binary_exts = ("KHR_character", "VRMC_springBone_limit")
    used = data.get("extensionsUsed", [])
    deferred_exts = [name for name in non_binary_exts if name in used]
    if deferred_exts:
        data["extensionsUsed"] = [name for name in used if name not in deferred_exts]
    doc.compact()
    if deferred_exts:
        used_after = data.setdefault("extensionsUsed", [])
        for name in deferred_exts:
            if name not in used_after:
                used_after.append(name)
    inject_khr_character(data)
    if _count_spring_bone_limits(data) > 0:
        used_final = data.setdefault("extensionsUsed", [])
        if "VRMC_springBone_limit" not in used_final:
            used_final.append("VRMC_springBone_limit")
    return {
        "source_rig": rig,
        "max_vertex_error": error,
        "vertices_compared": len(points),
        "alignment_translation": delta.tolist(),
        "yaw_180": sign < 0,
    }


def _audit_springs(data, joint_set, errors):
    ext = data.get("extensions", {}).get("VRMC_springBone")
    if ext is None:
        return []
    if ext.get("specVersion") != "1.0" or "VRMC_springBone" not in data["extensionsUsed"]:
        errors.append("Invalid VRMC_springBone declaration")
    colliders = ext.get("colliders", [])
    groups = ext.get("colliderGroups", [])
    for collider in colliders:
        shape = collider["shape"]
        if collider["node"] not in joint_set or set(shape) not in ({"sphere"}, {"capsule"}):
            errors.append("Invalid spring collider type or joint")
            continue
        definition = next(iter(shape.values()))
        if (
            definition["radius"] < 0
            or len(definition["offset"]) != 3
            or ("capsule" in shape and len(definition["tail"]) != 3)
        ):
            errors.append("Invalid spring collider dimensions")
    for group in groups:
        if any(i < 0 or i >= len(colliders) for i in group["colliders"]):
            errors.append("Invalid collider group")
    result = []
    for chain in ext.get("springs", []):
        joints = chain["joints"]
        if not joints or any(joint["node"] not in joint_set for joint in joints):
            errors.append("Invalid spring joints")
            continue
        if any(
            j["node"] in joint_set and data["nodes"][j["node"]]["name"] in (*BASE_CORE, *TWIST_NAMES)
            for j in joints
        ):
            errors.append("Spring chain must not drive a core joint")
        if any(i < 0 or i >= len(groups) for i in chain.get("colliderGroups", [])):
            errors.append("Invalid spring collider group index")
        if any(
            j.get("stiffness", 1) < 0
            or not 0 <= j.get("dragForce", 0.5) <= 1
            or min(j.get("hitRadius", 0), j.get("gravityPower", 0)) < 0
            for j in joints
        ):
            errors.append("Invalid spring joint settings")
        chain_summary = {
            "name": chain.get("name", ""),
            "joints": [data["nodes"][j["node"]]["name"] for j in joints],
            "stiffness": joints[0].get("stiffness", 1),
            "dragForce": joints[0].get("dragForce", 0.5),
        }
        chain_limits = {}
        for j in joints:
            j_ext = j.get("extensions", {}).get("VRMC_springBone_limit") if isinstance(j, dict) else None
            if isinstance(j_ext, dict) and isinstance(j_ext.get("limit"), dict):
                chain_limits[data["nodes"][j["node"]]["name"]] = copy.deepcopy(j_ext["limit"])
        if chain_limits:
            chain_summary["springBoneLimits"] = chain_limits
        result.append(chain_summary)
    errors.extend(validate_spring_bone_limits(data))
    return result


def _audit_khr_character(data, human, by_name, joint_set, errors, *, require_khr_character=False):
    nodes = data["nodes"]
    used = set(data.get("extensionsUsed", []))
    required_exts = set(data.get("extensionsRequired", []))
    khr = data.get("extensions", {}).get("KHR_character")
    if khr is None:
        if "KHR_character" in used:
            errors.append("KHR_character listed in extensionsUsed but missing from extensions")
        if require_khr_character:
            errors.append("Missing required KHR_character extension")
        return False, 0, None

    if "KHR_character" not in used:
        errors.append("KHR_character present in extensions but missing from extensionsUsed")
    if "KHR_character" in required_exts:
        errors.append("KHR_character must not be listed in extensionsRequired")
    if not isinstance(khr, dict):
        errors.append("KHR_character extension must be an object")
        return True, 0, None
    if khr.get("specVersion") != "1.0":
        errors.append("Invalid KHR_character specVersion, expected '1.0'")

    skeleton = khr.get("skeleton")
    if not isinstance(skeleton, dict):
        errors.append("KHR_character.skeleton must be an object")
        return True, 0, None

    root_idx = skeleton.get("root")
    if not _is_node_index(root_idx, len(nodes)):
        errors.append("Invalid KHR_character.skeleton.root node index")
    elif "root" in by_name and root_idx != by_name["root"]:
        errors.append("KHR_character.skeleton.root does not match root bone node")

    khr_humanoid = skeleton.get("humanoid")
    valid_bones: dict[str, int] = {}
    if not isinstance(khr_humanoid, dict) or not khr_humanoid:
        errors.append("KHR_character.skeleton.humanoid must be a non-empty bone map")
    else:
        invalid_entries = False
        for bone_name, node_idx in khr_humanoid.items():
            if not isinstance(bone_name, str) or not _is_node_index(node_idx, len(nodes)):
                errors.append(f"Invalid KHR_character humanoid node index for {bone_name!r}")
                invalid_entries = True
            else:
                valid_bones[bone_name] = int(node_idx)
        if not invalid_entries and valid_bones != human:
            errors.append("KHR_character.skeleton.humanoid does not match VRMC_vrm.humanoid.humanBones")

    khr_sockets_out: dict[str, int] | None = None
    if "sockets" in khr:
        khr_sockets = khr["sockets"]
        if not isinstance(khr_sockets, dict):
            errors.append("KHR_character.sockets must be an object")
        else:
            khr_sockets_out = {}
            for sock_name, node_idx in khr_sockets.items():
                if not isinstance(sock_name, str) or not _is_node_index(node_idx, len(nodes)):
                    errors.append(f"Invalid KHR_character socket node index for {sock_name!r}")
                elif nodes[node_idx].get("name") != sock_name or node_idx in joint_set:
                    errors.append(f"KHR_character socket {sock_name!r} does not reference rigid socket node")
                else:
                    khr_sockets_out[sock_name] = int(node_idx)

    khr_summary = None
    if _is_node_index(root_idx, len(nodes)) and valid_bones and khr.get("specVersion") == "1.0":
        khr_summary = {
            "specVersion": "1.0",
            "skeleton": {"root": int(root_idx), "humanoid": valid_bones},
        }
        if khr_sockets_out is not None:
            khr_summary["sockets"] = khr_sockets_out
    return True, len(valid_bones), khr_summary


def _audit_rig(data, parents, world, errors, *, bust=False, require_khr_character=False):
    """Audit a full VRM-Core avatar unless the baker explicitly requests the bust palette."""
    nodes = data["nodes"]
    joint_set = {i for skin in data["skins"] for i in skin["joints"]}
    by_name = {nodes[i].get("name"): i for i in sorted(joint_set)}
    if None in by_name or len(by_name) != len(joint_set):
        errors.append("Skin joints must have unique names")
    if len(joint_set) > LIMITS["maxTotalSkinJoints"]:
        errors.append("Skin exceeds 96 joints")
    required = set(BUST_CORE if bust else BASE_CORE + TWIST_NAMES)
    for skin in data["skins"]:
        names = {nodes[i].get("name") for i in skin["joints"]}
        if required - names:
            errors.append(f"Missing skin joints: {sorted(required - names)}")
        if skin.get("skeleton") != by_name.get("root") or "inverseBindMatrices" not in skin:
            errors.append("Invalid skin skeleton or missing inverse binds")
    bad_rotations = [
        nodes[i].get("name", str(i))
        for i in sorted(joint_set)
        if (
            "matrix" in nodes[i]
            or nodes[i].get("rotation") != IDENTITY
            or not np.allclose(world[i, :3, :3], np.eye(3), atol=1e-7, rtol=0)
        )
    ]
    if bad_rotations:
        errors.append(f"Non-identity joint orientation: {bad_rotations}")
    root = by_name.get("root")
    if root is None or root in parents or not np.allclose(world[root], np.eye(4), atol=1e-7):
        errors.append("Expected a ground root at the origin")
    if root not in data["scenes"][data.get("scene", 0)].get("nodes", []):
        errors.append("Missing ground root in active scene")
    for name, parent in {**PARENTS, "jaw": "head"}.items():
        if name in by_name and parents.get(by_name[name]) != by_name.get(parent):
            errors.append(f"Wrong parent for {name}, expected {parent}")
    for side, sign in zip(SIDES, (1, -1), strict=True):
        limb = [side + n for n in ("UpperArm", "LowerArm", "Hand")]
        if set(limb) <= by_name.keys():
            direction = np.diff(world[[by_name[n] for n in limb], :3, 3], axis=0)
            if (sign * direction[:, 0] <= 0).any() or (
                np.linalg.norm(direction[:, 1:], axis=1) > 0.15 * np.abs(direction[:, 0])
            ).any():
                errors.append(f"{side} arm is not in the +Z-facing T-pose")
    used = set(data.get("extensionsUsed", []))
    vrm = data.get("extensions", {}).get("VRMC_vrm", {})
    meta = vrm.get("meta", {})
    if (
        vrm.get("specVersion") != "1.0"
        or "VRMC_vrm" not in used
        or not meta.get("name")
        or not meta.get("authors")
        or meta.get("licenseUrl") != "https://vrm.dev/licenses/1.0/"
    ):
        errors.append("Missing or invalid VRMC_vrm 1.0 metadata")
    human = {name: v["node"] for name, v in vrm.get("humanoid", {}).get("humanBones", {}).items()}
    expected = {name: by_name[name] for name in (*CORE_54, "jaw") if name in by_name}
    if bust:
        # Keep mandatory VRM-only nodes out of the inverse binds and bone textures.
        for name in VRM_LEG_NODES:
            ids = [i for i, node in enumerate(nodes) if node.get("name") == name]
            parent = expected.get(PARENTS[name])
            if len(ids) != 1 or ids[0] in joint_set or parent is None or parents.get(ids[0]) != parent:
                errors.append(f"Invalid unskinned VRM node {name}")
            else:
                expected[name] = ids[0]
        if set(by_name) & (set(BASE_CORE + TWIST_NAMES) - required) or "jaw" in by_name:
            errors.append("Unexpected full-body skin joints on bust")
    if human != expected or (not bust and len(human) < len(CORE_54)):
        errors.append("VRMC_vrm.humanoid.humanBones does not match core palette")
    if not bust and "VRMC_node_constraint" not in used:
        errors.append("Missing VRMC_node_constraint declaration")
    for cfg in TWIST_BONES:
        name = cfg["name"]
        i = by_name.get(name)
        if i is None:
            continue
        ext = nodes[i].get("extensions", {}).get("VRMC_node_constraint", {})
        roll = {"source": by_name.get(cfg["source"]), "rollAxis": "X", "weight": 0.5}
        if (
            parents.get(i) != by_name.get(cfg["parent"])
            or ext.get("specVersion") != "1.0"
            or ext.get("constraint") != {"roll": roll}
        ):
            errors.append(f"Invalid roll constraint for {name}")
    for anim in data.get("animations", []):
        for channel in anim["channels"]:
            target = channel["target"].get("node")
            if target is not None and nodes[target].get("name") in TWIST_NAMES:
                errors.append("Twists must not be keyframed")
    has_khr_ext = isinstance(data.get("extensions", {}).get("KHR_character"), dict)
    sockets = []
    for name, parent in SOCKET_PARENTS.items():
        matches = [i for i, n in enumerate(nodes) if n.get("name") == name]
        if name == "Socket_Head" and not matches and (bust or (not has_khr_ext and not require_khr_character)):
            continue
        if len(matches) != 1 or matches[0] in joint_set or parents.get(matches[0]) != by_name.get(parent):
            errors.append(f"Invalid rigid socket {name}")
        else:
            sockets.append(name)
    if any(str(n).startswith("Socket_") for n in by_name):
        errors.append("Rigid sockets may not be skin joints")
    springs = _audit_springs(data, joint_set, errors)
    spring_limit_count = _count_spring_bone_limits(data)
    has_khr, khr_bones, khr_summary = _audit_khr_character(
        data, human, by_name, joint_set, errors, require_khr_character=require_khr_character
    )
    contract = {
        "schemaVersion": "1.0.0",
        "coordinateSystem": "gltf_yup_plusz_forward",
        "restPose": "zero_roll_world_aligned_t_pose",
        "rootBone": "root",
        "humanoidBones": human,
        "twistBones": [dict(t) for t in TWIST_BONES if t["name"] in by_name],
        "springBoneChains": springs,
        "sockets": sockets,
        "limits": LIMITS.copy(),
    }
    if khr_summary is not None and not bust and len(khr_summary["skeleton"]["humanoid"]) >= len(CORE_54):
        contract["khrCharacter"] = khr_summary
        dual = {"vrm": "VRMC_vrm", "khrCharacter": "KHR_character"}
        if spring_limit_count > 0:
            dual["springBoneLimit"] = "VRMC_springBone_limit"
        contract["dualExtensions"] = dual
    return {
        "rig": contract,
        "total_skin_joints": len(joint_set),
        "base_bones": len(set(BASE_CORE) & by_name.keys()),
        "twist_bones": len(set(TWIST_NAMES) & by_name.keys()),
        "zero_roll": not bad_rotations,
        "extensions": sorted(used),
        "sockets": sockets,
        "has_khr_character": has_khr,
        "khr_character_bones": khr_bones,
        "spring_bone_limit_count": spring_limit_count,
    }


def audit_document(doc, *, require_khr_character=False):
    """Validate actual vertices, palettes, bind matrices and morph payloads."""
    data = doc.data
    parents, world = hierarchy(data["nodes"])
    errors = []
    audit = _audit_rig(data, parents, world, errors, require_khr_character=require_khr_character)
    matrices = [_skin_matrices(doc, skin, world) for skin in data["skins"]]
    max_influences, max_weight_error, count = 0, 0.0, 0
    xyz_min, xyz_max = np.full(3, np.inf), np.full(3, -np.inf)
    head_vertices = body_triangles = body_morphs = vram = 0
    morphs, morph_stats = [], {}
    twist_use = Counter()
    meshes_seen = set()
    for mesh_id, k, prim in _primitives(data):
        meshes_seen.add(mesh_id)
        mesh = data["meshes"][mesh_id]
        name = mesh.get("name", "")
        pos, j, w = _influences(doc, prim, len(matrices[k]))
        max_influences = max(max_influences, int(np.count_nonzero(w, axis=1).max()))
        max_weight_error = max(max_weight_error, float(np.abs(w.sum(axis=1) - 1).max()))
        if w.shape[1] != 4:
            errors.append("Only a single four-influence skin attribute set is allowed")
        for i, node in enumerate(data["skins"][k]["joints"]):
            bone = data["nodes"][node].get("name")
            if bone in TWIST_NAMES:
                twist_use[bone] += int(np.count_nonzero((j == i) & (w > 0)))
        xyz = _skin(pos, j, w, matrices[k])
        xyz_min = np.minimum(xyz_min, xyz.min(axis=0))
        xyz_max = np.maximum(xyz_max, xyz.max(axis=0))
        count += len(pos)
        if prim.get("mode", 4) != 4:
            errors.append(f"{name} must use triangles")
        indices = doc.array(prim["indices"]) if "indices" in prim else np.arange(len(pos))
        if indices.ndim != 1 or len(indices) % 3 or indices.min() < 0 or indices.max() >= len(pos):
            errors.append(f"{name} has invalid triangle indices")
        targets = prim.get("targets", [])
        if name == "Head":
            head_vertices += len(pos)
            vram += len(pos) * len(targets) * 16
            names = mesh.get("extras", {}).get("targetNames", [])
            if len(names) != len(targets) or len(set(names)) != len(names) or (morphs and names != morphs):
                errors.append("Invalid Head target names")
            morphs = names
            for channel, attrs in zip(names, targets, strict=False):
                if set(attrs) != {"POSITION"}:
                    errors.append(f"{channel} must be position-only")
                    continue
                acc = doc.accessors[attrs["POSITION"]]
                delta = doc.array(attrs["POSITION"])
                if delta.shape != pos.shape or not np.isfinite(delta).all() or not np.any(delta):
                    errors.append(f"Invalid or empty {channel} target")
                    continue
                if "sparse" not in acc or acc["componentType"] != 5126:
                    errors.append(f"{channel} is not a sparse float target")
                stats = morph_stats.setdefault(channel, {"affected_vertices": 0, "peak_delta_m": 0.0})
                lengths = np.linalg.norm(delta, axis=1)
                stats["affected_vertices"] += int(np.count_nonzero(lengths))
                stats["peak_delta_m"] = max(stats["peak_delta_m"], float(lengths.max()))
        else:
            # The split head is the only skinned draw outside the dressed body
            # budget. Exporters may split the body across several named meshes.
            body_triangles += len(indices) // 3
            body_morphs = max(body_morphs, len(targets))
    if any(
        i not in meshes_seen and (m.get("name") in ("Head", "Body") or m.get("name", "").startswith("Body_"))
        for i, m in enumerate(data["meshes"])
    ):
        errors.append("Unskinned split mesh")
    height = float(xyz_max[1] - xyz_min[1])
    center = float((xyz_max[0] + xyz_min[0]) * 0.5)
    if abs(xyz_min[1]) > 0.005 or abs(center) >= 0.01 or not 0.5 <= height <= 3:
        errors.append("Out of bounds ground, horizontal center or height")
    if max_influences > 4 or max_weight_error > 1e-5:
        errors.append("Invalid weight count or sum")
    if head_vertices > LIMITS["maxSplitHeadVertices"] or vram > LIMITS["maxSplitHeadMorphVramMiB"] * 2**20:
        errors.append("Split head exceeds vertex or morph memory budget")
    if body_triangles > LIMITS["maxMobileDressedTriangles"]:
        errors.append("Dressed body exceeds mobile triangle budget")
    if body_morphs:
        errors.append("Dressed body contains morphs. Morph targets must be isolated on the Head mesh")
    audit["rig"]["heightM"] = height
    audit.update(
        ok=not errors,
        errors=errors,
        height_m=height,
        min_y=float(xyz_min[1]),
        center_x=center,
        vertices=count,
        max_weights_per_vertex=max_influences,
        max_weight_sum_error=max_weight_error,
        twist_weighted_vertices=dict(sorted(twist_use.items())),
        body_triangles=body_triangles,
        body_morph_count=body_morphs,
        head_vertices=head_vertices,
        head_morph_count=len(morphs),
        head_morph_names=morphs,
        head_morph_vram_bytes=vram,
        head_morph_vram_mib=vram / 2**20,
        morphs=morph_stats,
    )
    return audit


def verify_vrm_core_glb(glb_path, *, require_khr_character=False):
    """Return a deterministic JSON-serializable audit, including failure details."""
    try:
        return audit_document(Document.read(glb_path), require_khr_character=require_khr_character)
    except (
        ValueError,
        TypeError,
        AttributeError,
        IndexError,
        KeyError,
        OSError,
        struct.error,
        OverflowError,
    ) as exc:
        return {"ok": False, "errors": [f"{type(exc).__name__}: {exc}"]}


def normalize_glb(source, destination, **options):
    """Normalize a GLB or glTF and fail before writing if the audit fails."""
    doc = Document.read(source)
    stats = normalize_document(doc, **options)
    audit = audit_document(doc, require_khr_character=True)
    if not audit["ok"]:
        raise ValueError("Invalid normalized rig: " + ", ".join(audit["errors"]))
    doc.write(destination)
    return {**audit, **stats}


normalize_humanoid_rig = normalize_glb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", nargs="?", type=Path, help="omit to verify only")
    parser.add_argument("--rig-type", default="auto", choices=["auto", *RIG_MAPS])
    parser.add_argument("--require-khr-character", action="store_true")
    args = parser.parse_args()
    if args.destination:
        result = normalize_glb(args.source, args.destination, rig_type=args.rig_type)
    else:
        result = verify_vrm_core_glb(args.source, require_khr_character=args.require_khr_character)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
