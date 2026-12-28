"""Partition a rig without re-fitting weights or recalculating neck normals."""

from __future__ import annotations

import numpy as np

from ._face3d import (
    ARKIT_NAMES,
    FACE_GROUPS,
    LIMITS,
    adjacency,
    coordinates,
    face_weights,
    group_weights,
    islands,
)

SOURCE_INDEX = ".face3d_source_vertex"
_LOOP_INDEX = ".face3d_source_loop"


def split_budget(vertices, targets, body_targets):
    # The runtime expands every position morph to an RGBA32F texture layer.
    # Sparse storage reduces transfer size, not the resident allocation.
    size = vertices * targets * 16
    return {
        "head_vertices": vertices,
        "head_morph_count": targets,
        "body_morph_count": body_targets,
        "head_morph_vram_bytes": size,
        "head_morph_vram_mib": size / 2**20,
        "passed": (
            0 < vertices <= LIMITS["maxSplitHeadVertices"]
            and size <= LIMITS["maxSplitHeadMorphVramMiB"] * 2**20
            and targets == len(ARKIT_NAMES)
            and body_targets == 0
        ),
    }


def source_indices(me):
    result = np.empty(len(me.vertices), np.int32)
    me.attributes[SOURCE_INDEX].data.foreach_get("value", result)
    return result


def _partition(obj, neck_z, threshold):
    me = obj.data
    sk = me.shape_keys
    if (
        not sk
        or not sk.use_relative
        or sk.reference_key.name != "Basis"
        or (set(sk.key_blocks.keys()) != {"Basis", *ARKIT_NAMES})
    ):
        raise ValueError("Split requires Basis and exactly 52 relative ARKit keys")
    basis = coordinates(sk.reference_key.data)
    moving = np.zeros(len(basis), bool)
    for name in ARKIT_NAMES:
        key = sk.key_blocks[name]
        pts = coordinates(key.data)
        changed = np.any(pts != basis, axis=1)
        if key.relative_key != sk.reference_key or not changed.any() or not np.isfinite(pts).all():
            raise ValueError(f"Invalid or empty ARKit target {name}")
        moving |= changed

    # Keep the whole face shell when it is an independent head island.
    # Hair, hats and other rigid islands stay on the zero-morph draw call.
    weights = face_weights(obj)
    seeds = moving.copy()
    for name in FACE_GROUPS:
        if group := obj.vertex_groups.get(name):
            seeds |= group_weights(obj, group) > 0
    eligible = np.zeros(len(basis), bool)
    whole = np.zeros_like(eligible)
    for comp in islands(range(len(basis)), adjacency(me)):
        ids = list(comp)
        if not seeds[ids].any():
            continue
        eligible[ids] = True
        if neck_z is None and weights[ids].mean() >= threshold and len(comp) < len(basis):
            whole[ids] = True

    faces = np.zeros(len(me.polygons), bool)
    for p in me.polygons:
        ids = p.vertices[:]
        if not eligible[ids[0]]:
            continue
        ids = list(ids)
        above = weights[ids].mean() >= threshold if neck_z is None else basis[ids, 2].mean() >= neck_z
        # Every face incident on a moving vertex must follow it. This forces
        # all shared vertices to be exactly stationary in every shape.
        faces[p.index] = above or whole[ids[0]] or moving[ids].any()
    if not faces.any() or faces.all():
        raise ValueError("No nonempty Head/Body partition. Check head weights or supply neck_z in metres")
    head, body = set(), set()
    for p in me.polygons:
        (head if faces[p.index] else body).update(p.vertices)
    if len(head | body) != len(basis):
        raise ValueError("Remove loose vertices before splitting the surface")
    if len(head) > LIMITS["maxSplitHeadVertices"]:
        raise ValueError(
            f"Head exceeds split budget ({len(head)} vertices). Reduce topology or adjust neck_z"
        )
    return faces, head & body


def _cut(me, keep, normals):
    """Delete complete polygons on a data copy. Preserve UVs and custom layers."""
    import bmesh

    for name, domain, n in (
        (SOURCE_INDEX, "POINT", len(me.vertices)),
        (_LOOP_INDEX, "CORNER", len(me.loops)),
    ):
        if name in me.attributes:
            raise ValueError(f"Already split or reserved attribute in use: {name}")
        me.attributes.new(name, "INT", domain).data.foreach_set("value", np.arange(n, dtype=np.int32))
    # Encoded split normals are relative to a local fan. A new boundary
    # changes that fan, so restore the original Cartesian values afterwards.
    if attr := me.attributes.get("custom_normal"):
        me.attributes.remove(attr)
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        remove = [face for face in bm.faces if not keep[face.index]]
        bmesh.ops.delete(bm, geom=remove, context="FACES")
        bm.to_mesh(me)
    finally:
        bm.free()
    src = np.empty(len(me.loops), np.int32)
    me.attributes[_LOOP_INDEX].data.foreach_get("value", src)
    me.attributes.remove(me.attributes[_LOOP_INDEX])
    attr = me.attributes.new("custom_normal", "FLOAT_VECTOR", "CORNER")
    attr.data.foreach_set("vector", normals[src].ravel())
    me.update()


def split_head_and_body_mesh(mesh, *, neck_z: float | None = None, head_threshold: float = 0.5):
    """Split a skinned object in place and return (Head, Body).

    Use a mesh-local Z cut (metres) or the mean head weight per polygon.
    Include the complete support of every morph, even below the cut. Both
    objects inherit transforms, armature modifiers, materials and weights.
    No decimation, loose vertices, or silent truncation of shape keys.
    """
    import bpy

    if mesh.mode != "OBJECT" or not 0 < head_threshold <= 1:
        raise ValueError("Split in Object mode with a head_threshold in (0, 1]")
    faces, seam = _partition(mesh, neck_z, head_threshold)
    original = mesh.data
    normals = np.empty((len(original.loops), 3), np.float32)
    original.corner_normals.foreach_get("vector", normals.ravel())
    # Smooth any pre-existing hard split at the cut. Both sides get the
    # exact same float vector even across a UV discontinuity.
    for loop in original.loops:
        if loop.vertex_index in seam:
            normals[loop.index] = original.vertices[loop.vertex_index].normal

    head_data = original.copy()
    body = mesh.copy()
    body.data = original.copy()
    try:
        body.shape_key_clear()
        _cut(head_data, faces, normals)
        _cut(body.data, ~faces, normals)
        if not split_budget(len(head_data.vertices), len(head_data.shape_keys.key_blocks) - 1, 0)["passed"]:
            raise ValueError("Split result exceeds the head budget")
    except Exception:
        bpy.data.meshes.remove(head_data)
        body_data = body.data
        bpy.data.objects.remove(body, do_unlink=True)
        bpy.data.meshes.remove(body_data)
        raise
    mesh.data = head_data
    if original.users == 0:
        bpy.data.meshes.remove(original)
    for collection in mesh.users_collection:
        collection.objects.link(body)
    for part, name in ((mesh, "Head"), (body, "Body")):
        part.name = name
        part.data.name = name
        part.active_shape_key_index = 0
    bpy.context.view_layer.update()
    return mesh, body
