"""Shared outline mask for live Solidify and exported glTF _INK attributes.

Tagged regions, named parts, materials, shape keys and ink_limit can only
reduce ink. Component size has no effect unless a legacy caller opts in.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avatar_rig_kit._face3d import (
    FACE_GROUPS,
    adjacency,
    coordinates,
    group_weights,
    head_group,
    islands,
)

# Tokenize e.g. CC_Base_UpperTeeth, eyeBall.L, EyeOcclusion and leftEye.
# Match compounds as well as individual words, without matching "glass"
# in "fiberglass" or "iris" in unrelated substrings.
_PARTS = {
    "eye": "eye eyes eyeball eyeballs iris irises sclera scleras cornea corneas pupil pupils glint catchlight eyelid eyelids tearline eyeocclusion eyerim",
    "lash": "lash lashes eyelash eyelashes lashline",
    "brow": "brow brows eyebrow eyebrows",
    "crease": "crease creases",
    "teeth": "teeth tooth dental dentition enamel upperteeth lowerteeth",
    "tongue": "tongue",
    "nostril": "nostril nostrils",
    "lip_seam": "lipseam",
    "glasses": "glasses eyeglasses spectacles eyewear",
}
_TOKEN_ROLE = {token: "_face_" + role for role, words in _PARTS.items() for token in words.split()}


def _part(name):
    if name.lower() in FACE_GROUPS:
        return name.lower()
    words = re.findall(r"[a-z]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", name).lower())
    for word in [*reversed(words), "".join(words)]:
        for candidate in (
            word,
            word.removeprefix("left"),
            word.removeprefix("right"),
            word.removesuffix("left"),
            word.removesuffix("right"),
        ):
            if candidate in _TOKEN_ROLE:
                return _TOKEN_ROLE[candidate]
    return None


def semantic_parts(mesh) -> dict[str, set[int]]:
    """Resolve positive group membership and per-polygon names, at any density."""
    me = mesh.data
    result = {name: set() for name in FACE_GROUPS}
    groups = {g.index: role for g in mesh.vertex_groups if (role := _part(g.name))}
    for v in me.vertices:
        for member in v.groups:
            if member.weight > 0 and member.group in groups:
                result[groups[member.group]].add(v.index)
    materials = {
        i: role
        for i, slot in enumerate(mesh.material_slots)
        if slot.material and (role := _part(slot.material.name))
    }
    for poly in me.polygons:
        if role := materials.get(poly.material_index):
            result[role].update(poly.vertices)
    for name in (mesh.name, me.name, mesh.get("part", ""), me.get("part", "")):
        if isinstance(name, str) and (role := _part(name)):
            result[role].update(range(len(me.vertices)))
    return result


def _shape_mask(me, weights):
    sk = me.shape_keys
    if not sk:
        return
    basis = coordinates(sk.reference_key.data)

    def displacement(*names):
        moved = np.zeros(len(weights), np.float32)
        for name in names:
            if key := sk.key_blocks.get(name):
                delta = coordinates(key.data) - basis
                np.maximum(moved, np.linalg.norm(delta, axis=1), out=moved)
        return moved

    blink = displacement("eyeBlinkLeft", "eyeBlinkRight")
    np.minimum(weights, np.clip((0.0025 - blink) / 0.0017, 0, 1), out=weights)
    tongue = displacement("tongueOut")
    roll = displacement("mouthRollUpper", "mouthRollLower")
    corner = displacement("mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight")
    normals = np.empty_like(basis)
    me.vertices.foreach_get("normal", normals.ravel())
    # Preserve downward-facing chin and side cheeks. A tongue pose can
    # include jaw support, which is not itself part of the tongue.
    front = (normals[:, 2] > -0.45) & (np.abs(normals[:, 0]) < 0.72)
    jaw_support = ~front & (tongue < 0.5 * displacement("jawOpen"))
    weights[(tongue > 0.0005) & ~jaw_support] = 0
    lip_keep = np.minimum((0.0020 - roll) / 0.0012, (0.0046 - corner) / 0.0018)
    weights[front] = np.minimum(weights[front], np.clip(lip_keep[front], 0, 1))


def mesh3d_ink_weights(arm, mesh, *, legacy_fallback: bool = False) -> np.ndarray:
    """Compute per-vertex weights. The arm argument preserves the live rig API."""
    me = mesh.data
    weights = np.ones(len(me.vertices), np.float32)
    if limit := me.attributes.get("ink_limit"):
        if limit.domain != "POINT" or limit.data_type != "FLOAT":
            raise ValueError("ink_limit must be a FLOAT POINT attribute")
        limit.data.foreach_get("value", weights)
        np.clip(weights, 0, 1, out=weights)

    for vertices in semantic_parts(mesh).values():
        if vertices:
            weights[list(vertices)] = 0

    if legacy_fallback and not any(_part(group.name) for group in mesh.vertex_groups):
        head = group_weights(mesh, head_group(mesh, required=False))
        for comp in islands(range(len(weights)), adjacency(me)):
            if len(comp) <= 350 and head[list(comp)].mean() >= 0.5:
                weights[list(comp)] = 0

    _shape_mask(me, weights)
    return weights


def write_ink_attribute(arm, mesh, *, legacy_fallback=False) -> np.ndarray:
    """Write a float point attribute for export with export_attributes=True."""
    weights = mesh3d_ink_weights(arm, mesh, legacy_fallback=legacy_fallback)
    attrs = mesh.data.attributes
    attr = attrs.get("_INK") or attrs.new("_INK", "FLOAT", "POINT")
    if attr.domain != "POINT" or attr.data_type != "FLOAT":
        raise ValueError("_INK must be a FLOAT POINT attribute")
    attr.data.foreach_set("value", weights)
    mesh.data.update()
    return weights


def apply_ink_group(arm, mesh, *, legacy_fallback=False) -> np.ndarray:
    """Bind the same mask to the live outline modifier in 0.01 weight steps."""
    weights = mesh3d_ink_weights(arm, mesh, legacy_fallback=legacy_fallback)
    group = mesh.vertex_groups.get("ink") or mesh.vertex_groups.new(name="ink")
    steps = np.round(weights * 100) / 100
    for weight in np.unique(steps):
        group.add(np.flatnonzero(steps == weight).tolist(), float(weight), "REPLACE")
    if mod := mesh.modifiers.get("outline"):
        mod.vertex_group = group.name
        mod.thickness_vertex_group = 0.0
    return weights
