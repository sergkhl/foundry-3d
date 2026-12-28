"""Shared face config, contracts and mesh utilities. Safe to import outside Blender."""

from __future__ import annotations

import json
import tomllib
from copy import deepcopy
from pathlib import Path

import numpy as np

_CONTRACTS = Path(__file__).resolve().parent / "contracts"
if not _CONTRACTS.is_dir():
    _CONTRACTS = Path(__file__).resolve().parents[3] / "contracts"

ARKIT_NAMES = tuple(json.loads((_CONTRACTS / "arkit52.json").read_text())["channels"])
_RIG = json.loads((_CONTRACTS / "humanoid-rig-v1.schema.json").read_text())
CORE_BONES = frozenset(_RIG["x-canonical-bones"]["core54"])
LIMITS = {k: v["const"] for k, v in _RIG["properties"]["limits"]["properties"].items()}
SIDES = ((1, "Left"), (-1, "Right"))
HEAD_NAMES = ("head", "mixamorig:Head", "Head")
FACE_GROUPS = (
    "_face_eye",
    "_face_lash",
    "_face_brow",
    "_face_crease",
    "_face_teeth",
    "_face_tongue",
    "_face_nostril",
    "_face_lip_seam",
    "_face_glasses",
    "_face_no_ink",
)

# First choice is the v1 default. The two legacy schemas differ in geometry,
# not in runtime channel names or axes (+X left, -Y forward, +Z up).
MODES = {
    "eye_mode": ("disc_slide", "spherical_eyeball"),
    "lash_mode": ("ribbon", "sculpted_rim"),
    "lip_seam": ("parted_roll", "sealed_recess"),
    "brow_mode": ("floating_ribbon", "surface_skin"),
    "shader_mode": ("cel", "stylized-pbr"),
}


def normalize_config(settings: dict) -> dict:
    """Return independent, validated settings. Preserve all authored landmarks.

    v2 puts the five switches in [rig]. Top-level keys and [face] are also
    accepted. The legacy UV lining layout is identified by its landmarks,
    never by a character name or a path.
    """
    cfg = deepcopy(settings)
    for table in ("rig", "head", "clean", "face", "parts", "eye", "mouth", "brow", "shading"):
        if not isinstance(cfg.setdefault(table, {}), dict):
            raise TypeError(f"[{table}] must be a table")
    rig, clean = cfg["rig"], cfg["clean"]
    # Unversioned legacy files have neither of the new cleanup controls.
    has_new_controls = any(k in clean for k in ("defect_inpaint", "stylized_porcelain_flatten")) or any(
        name in section
        for name in MODES
        for section in (rig, cfg, cfg["face"], cfg["eye"], cfg["mouth"], cfg["brow"], cfg["shading"])
    )
    version = cfg.get("version", cfg.get("schema_version", rig.get("version", 2 if has_new_controls else 1)))
    if type(version) is not int or version not in (1, 2):
        raise ValueError(f"Unsupported face3d.toml version {version!r}. Expected 1 or 2")
    cfg["version"] = version
    cfg["head"].setdefault("bone", "head")
    cfg["head"].setdefault("midline", cfg["parts"].get("center_x", 0.0))
    tables = {
        "eye_mode": "eye",
        "lash_mode": "eye",
        "lip_seam": "mouth",
        "brow_mode": "brow",
        "shader_mode": "shading",
    }
    for name, choices in MODES.items():
        values = [section[name] for section in (rig, cfg, cfg["face"], cfg[tables[name]]) if name in section]
        if any(value not in choices for value in values):
            raise ValueError(f"{name} must be one of {choices}, got {values!r}")
        if len(set(values)) > 1:
            raise ValueError(f"Conflicting {name} values: {values!r}")
        rig[name] = values[0] if values else choices[0]

    for flag in (
        "defect_inpaint",
        "stylized_porcelain_flatten",
        "flatten_normal",
        "clean_sclera",
        "clean_glasses_projection",
    ):
        if flag in clean and type(clean[flag]) is not bool:
            raise ValueError(f"clean.{flag} must be a boolean")
    clean.setdefault("defect_inpaint", True)
    clean.setdefault(
        "stylized_porcelain_flatten",
        clean.get("flatten_normal", version == 1 and rig["shader_mode"] == "cel"),
    )
    clean.setdefault("clean_sclera", True)
    clean.setdefault("clean_glasses_projection", True)
    return cfg


def load_config(path: str | Path) -> dict:
    with Path(path).open("rb") as stream:
        return normalize_config(tomllib.load(stream))


def head_group(obj, preferred: str | None = None, *, required=True):
    for name in (preferred, *HEAD_NAMES):
        if name and (group := obj.vertex_groups.get(name)) is not None:
            return group
    if required:
        raise ValueError(f"{obj.name}: missing head weights (expected head or mixamorig:Head)")
    return None


def group_weights(obj, group) -> np.ndarray:
    weights = np.zeros(len(obj.data.vertices), np.float32)
    if group is not None:
        index = group.index
        for v in obj.data.vertices:
            for g in v.groups:
                if g.group == index:
                    weights[v.index] = g.weight
                    break
    return weights


def face_weights(obj, preferred=None):
    """A canonical globe or oral insert may be carried solely by a child joint."""
    weights = group_weights(obj, head_group(obj, preferred))
    for name in ("leftEye", "rightEye", "jaw", "mixamorig:LeftEye", "mixamorig:RightEye", "mixamorig:Jaw"):
        if group := obj.vertex_groups.get(name):
            weights += group_weights(obj, group)
    return np.minimum(weights, 1.0)


def coordinates(points) -> np.ndarray:
    """Read mesh or shape key positions at their exact stored precision."""
    result = np.empty((len(points), 3), np.float32)
    points.foreach_get("co", result.ravel())
    return result


def ramp(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mix(a, b, t):
    t = np.asarray(t)[..., None]
    return (1 - t) * np.asarray(a, float) + t * np.asarray(b, float)


def indices(group):
    return np.array(sorted(group), dtype=np.int32)


def adjacency(me):
    graph = [[] for _ in me.vertices]
    for edge in me.edges:
        a, b = edge.vertices
        graph[a].append(b)
        graph[b].append(a)
    return graph


def flood(start, neighbors, allowed):
    todo, found = [start], {start}
    for i in todo:
        for j in neighbors[i]:
            if j in allowed and j not in found:
                todo.append(j)
                found.add(j)
    return found


def islands(vertices, neighbors):
    remaining = set(vertices)
    for start in sorted(remaining):
        if start in remaining:
            part = flood(start, neighbors, remaining)
            remaining -= part
            yield part


def rings(start, adj, count):
    seen = set()
    ring = set(start)
    for _ in range(count + 1):
        yield ring
        seen.update(ring)
        ring = {j for i in ring for j in adj[i]} - seen


def nearest(xyz, group, landmark):
    ii = indices(group)
    if not len(ii):
        raise ValueError(f"Empty region around landmark {landmark}")
    return int(ii[np.argmin(np.linalg.norm(xyz[ii] - landmark, axis=1))])


def open_base(path):
    """Load a single skinned rest mesh without running embedded scripts."""
    import bpy

    bpy.ops.wm.open_mainfile(filepath=str(Path(path).resolve()), load_ui=False, use_scripts=False)
    bpy.context.preferences.filepaths.save_version = 0
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if len(meshes) != 1 or not meshes[0].find_armature() or meshes[0].data.shape_keys:
        raise ValueError("Expected one skinned base mesh without shape keys")
    return meshes[0]


def check_paths(*paths):
    paths = [Path(p).resolve() for p in paths if p is not None]
    if len(set(paths)) != len(paths):
        raise ValueError("All inputs and outputs must use different paths")
