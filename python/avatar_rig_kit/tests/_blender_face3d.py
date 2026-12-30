"""Real Blender fixtures for test_face3d_kit.py. No Blender stubs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avatar_rig_kit._face3d import ARKIT_NAMES, FACE_GROUPS, coordinates
from avatar_rig_kit._face3d_split import source_indices
from avatar_rig_kit._gltf import Document
from avatar_rig_kit.face3d_ink import apply_ink_group, mesh3d_ink_weights, write_ink_attribute
from avatar_rig_kit.face_rig3d import _export_glb, split_head_and_body_mesh


def _object(name, me):
    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    return obj


def _group(obj, name, ids, weight=1.0):
    group = obj.vertex_groups.new(name=name)
    group.add(list(ids), weight, "REPLACE")
    return group


def test_ink():
    # Three dense disconnected UV spheres and small control islands in the
    # same mesh/material. Face suppression must use the authored groups.
    me = bpy.data.meshes.new("Combined")
    obj = _object("Avatar", me)
    bm = bmesh.new()
    parts = {}
    for i, (name, u, v) in enumerate(
        (
            ("eye", 32, 18),
            ("teeth", 30, 16),
            ("tongue", 28, 16),
            ("jaw", 12, 8),
            ("hair", 10, 6),
            ("body", 14, 8),
        )
    ):
        bmesh.ops.create_uvsphere(
            bm, u_segments=u, v_segments=v, radius=0.02, matrix=Matrix.Translation((i * 0.12, 0, 1.4))
        )
        parts[name] = i
    bm.to_mesh(me)
    bm.free()
    x = coordinates(me.vertices)[:, 0]
    parts = {name: np.flatnonzero(abs(x - i * 0.12) < 0.05).tolist() for name, i in parts.items()}
    carried = [v for name, ids in parts.items() if name != "body" for v in ids]
    _group(obj, "head", carried)
    assert len(parts["eye"]) > 500 and len(parts["teeth"]) > 400 and len(parts["tongue"]) > 400
    assert np.all(mesh3d_ink_weights(None, obj) == 1)
    legacy = mesh3d_ink_weights(None, obj, legacy_fallback=True)
    assert np.all(legacy[parts["hair"]] == 0) and np.all(legacy[parts["body"]] == 1)
    for name in ("eye", "teeth", "tongue"):
        _group(obj, "_face_" + name, parts[name])
    weights = write_ink_attribute(None, obj, legacy_fallback=True)
    stored = np.empty_like(weights)
    attr = me.attributes["_INK"]
    assert (attr.domain, attr.data_type) == ("POINT", "FLOAT")
    attr.data.foreach_get("value", stored)
    assert np.array_equal(stored, weights)
    assert np.array_equal(write_ink_attribute(None, obj), weights)
    for label, ids in parts.items():
        assert np.all(stored[ids] == float(label in {"jaw", "hair", "body"})), label
    solid = obj.modifiers.new("outline", "SOLIDIFY")
    assert np.array_equal(apply_ink_group(None, obj), stored)
    assert solid.vertex_group == "ink" and solid.thickness_vertex_group == 0.0
    for i, w in enumerate(stored):
        assert obj.vertex_groups["ink"].weight(i) == w

    # Same geometry, only material names, mixed with skin on another island.
    for group in list(obj.vertex_groups):
        obj.vertex_groups.remove(group)
    _group(obj, "mixamorig:Head", carried)
    for name in ("Skin", "EyeBall.L", "UpperTeeth", "CC_Base_Tongue"):
        me.materials.append(bpy.data.materials.new(name))
    indices = np.zeros(len(me.vertices), np.int32)
    for i, name in enumerate(("eye", "teeth", "tongue"), 1):
        indices[parts[name]] = i
    for p in me.polygons:
        p.material_index = int(indices[p.vertices[0]])
    assert np.array_equal(mesh3d_ink_weights(None, obj), stored)
    for name in ("Sclera", "Iris.L", "Cornea_R", "Lash", "eyebrow", "Glasses", "Nostril", "LipSeam"):
        me.materials[1].name = name
        assert np.array_equal(mesh3d_ink_weights(None, obj), stored), name
    for p in me.polygons:
        p.material_index = 0
    me.materials.clear()
    for name in FACE_GROUPS:
        group = _group(obj, name, parts["eye"])
        assert np.all(mesh3d_ink_weights(None, obj)[parts["eye"]] == 0), name
        obj.vertex_groups.remove(group)
    return {k: len(v) for k, v in parts.items()}


def test_clean_flags(folder):
    """A packed ORM atlas with independent skin, sclera, lip and lash UV charts."""
    from avatar_rig_kit._face3d_texture import encode_png, pack_png_into_node
    from avatar_rig_kit.face3d_clean import clean_pbr_maps

    me = bpy.data.meshes.new("Four charts")
    obj = _object("Face", me)
    square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    me.from_pydata(
        [((2 * k + x) * 0.01, -0.17, 1.35 + z * 0.01) for k in range(4) for x, z in square],
        [],
        [list(range(j, j + 4)) for j in range(0, 16, 4)],
    )
    uv = me.uv_layers.new()
    uv.data.foreach_set(
        "uv", np.array([((k + x) / 4, z) for k in range(4) for x, z in square], np.float32).ravel()
    )
    _group(obj, "head", range(16))
    regions = {
        "shell": range(12),
        "sclera": range(4, 8),
        "upper_lip": [8, 9],
        "lower_lip": [10, 11],
        "lash": range(12, 16),
    }
    for role, members in regions.items():
        _group(obj, role, members)
    mat = bpy.data.materials.new("Atlas")
    me.materials.append(mat)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    shader = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    y, x = np.indices((32, 128), dtype=np.uint8)
    rgb = np.dstack((107 + x // 2, 83 + y, 75 + y))
    nrm = np.dstack((115 + x % 32, 114 + y, np.full_like(x, 254)))
    orm = np.dstack((250 - y, 130 + x % 32, np.zeros_like(x)))
    rgb[16, 16], nrm[16, 16], orm[16, 16, 1:] = 0, [255, 128, 128], [0, 255]

    def image(arr, name, space="Non-Color"):
        node = nodes.new("ShaderNodeTexImage")
        pack_png_into_node(node, folder, encode_png(arr), space, name + ".png")
        return node.outputs["Color"]

    links.new(image(rgb, "RGB", "sRGB"), shader.inputs["Base Color"])
    normal = nodes.new("ShaderNodeNormalMap")
    links.new(image(nrm, "Normal"), normal.inputs["Color"])
    links.new(normal.outputs["Normal"], shader.inputs["Normal"])
    split = nodes.new("ShaderNodeSeparateColor")
    links.new(image(orm, "ORM"), split.inputs["Color"])
    links.new(split.outputs["Green"], shader.inputs["Roughness"])
    links.new(split.outputs["Blue"], shader.inputs["Metallic"])
    for repair in (False, True):
        for flatten in (False, True):
            cfg = {
                "version": 2,
                "parts": {name: {"group": name} for name in regions},
                "clean": {
                    "defect_inpaint": repair,
                    "stylized_porcelain_flatten": flatten,
                    "gutter_px": 0,
                    "defect_dilate_px": 0,
                    "skin_roughness": 0.8,
                    "part_tints": {"lash": {"target_rgb": [29, 24, 18]}},
                },
            }
            maps = clean_pbr_maps(obj, cfg)
            stats = maps["stats"]
            assert np.array_equal(maps["occlusion"], orm[:, :, 0])
            assert bool(stats["flatten_texels"]) == flatten
            assert bool(stats["defect_texels"]) == bool(stats["sclera_texels"]) == repair
            if repair:
                assert maps["rgb"][16, 16].min() > 65 and maps["rgb"][16, 48].min() > 225
                assert maps["rgb"][16, 112].max() < 40
            else:
                assert np.array_equal(maps["rgb"], rgb)
            if flatten:
                assert np.all(maps["nrm"][:, :96] == [128, 128, 255])
                assert np.all(maps["rgh"][:, :96] == 204)
            else:
                assert np.array_equal(maps["nrm"][8, :32], nrm[8, :32])
                assert np.array_equal(maps["rgh"][8, :32], orm[8, :32, 1])
                if repair:
                    assert maps["rgh"][16, 16] == 146 and maps["nrm"][16, 16, 2] > 250
                else:
                    assert np.array_equal(maps["nrm"], nrm)
                    assert np.array_equal(maps["rgh"], orm[:, :, 1])
                    assert np.array_equal(maps["mtl"], orm[:, :, 2])
    return 4


def test_shapes():
    me = bpy.data.meshes.new("Skin")
    # Two quads, one facing forward (-Y) and one downward (-Z).
    me.from_pydata(
        [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1), (0, 1, 0), (0, 2, 0), (1, 2, 0), (1, 1, 0)],
        [],
        [(0, 1, 2, 3), (4, 5, 6, 7)],
    )
    obj = _object("Skinned", me)
    obj.shape_key_add(name="Basis")
    for name, ids, shift in [
        ("eyeBlinkLeft", [0], 0.003),
        ("tongueOut", [1], 0.001),
        ("mouthRollLower", [2, 4], 0.003),
        ("mouthSmileRight", [3, 5], 0.006),
        ("eyeBlinkRight", [6], 0.00165),
    ]:
        key = obj.shape_key_add(name=name, from_mix=False)
        for i in ids:
            key.data[i].co.z += shift
    limit = me.attributes.new("ink_limit", "FLOAT", "POINT")
    limit.data.foreach_set("value", np.array([1] * 7 + [0.27], np.float32))
    weights = write_ink_attribute(None, obj)
    assert np.allclose(weights, [0, 0, 0, 0, 1, 1, 0.5, 0.27], atol=1.0e-5), weights
    return weights.tolist()


def _seam_record(obj, common):
    ids = source_indices(obj.data)
    result = {}
    for i, v in enumerate(obj.data.vertices):
        if ids[i] not in common:
            continue
        w = {obj.vertex_groups[g.group].name: g.weight for g in v.groups}
        result[ids[i]] = (tuple(v.co), w, set())
    for loop in obj.data.loops:
        i = ids[loop.vertex_index]
        if i in common:
            result[i][2].add(tuple(obj.data.corner_normals[loop.index].vector))
    return result


def _assert_exported_seam(count):
    # A UV discontinuity can duplicate a vertex within either primitive.
    # Compare all authored corner values on the coincident boundary.
    glb = Path(bpy.app.tempdir) / "posed-neck.glb"
    _export_glb(glb, True)
    doc = Document.read(glb)
    rows = {}
    for mesh in doc.data["meshes"]:
        (prim,) = mesh["primitives"]
        attrs = {k: doc.array(v) for k, v in prim["attributes"].items()}
        by_point = {}
        for i, point in enumerate(attrs["POSITION"]):
            record = tuple(tuple(attrs[key][i]) for key in ("NORMAL", "JOINTS_0", "WEIGHTS_0"))
            by_point.setdefault(tuple(point), set()).add(record)
        rows[mesh["name"]] = by_point
        if mesh["name"] == "Head":
            assert len(prim["targets"]) == 52
            assert all("sparse" in doc.accessors[t["POSITION"]] for t in prim["targets"])
        else:
            assert not prim.get("targets")
    common = rows["Head"].keys() & rows["Body"].keys()
    assert len(common) == count
    for point in common:
        assert rows["Head"][point] == rows["Body"][point]
        assert len(rows["Head"][point]) == 1


def test_split(*, neck_z=None):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # Non-cylindrical seam with uneven ring spacing, smooth normals and a
    # true two-bone blend. Either half recomputing its normals is detectable.
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.16)
    obj = bpy.context.object
    me = obj.data
    for v in me.vertices:
        v.co.z += 1.25
        if v.co.z > 1.25:
            v.co.x *= 1.11
    for p in me.polygons:
        p.use_smooth = True
    me.update()
    if neck_z is not None:
        # Simulate authored normals that differ from geometry normals. Both
        # halves must retain them exactly wherever the source was smooth.
        custom = me.attributes.new("custom_normal", "FLOAT_VECTOR", "CORNER")
        directions = np.array([v.normal[:] for v in me.vertices])
        directions[:, 2] += 0.23
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        loops = np.array([loop.vertex_index for loop in me.loops])
        custom.data.foreach_set("vector", directions[loops].astype(np.float32).ravel())
        me.update()
    positions = coordinates(me.vertices)
    n_faces = len(me.polygons)
    head = obj.vertex_groups.new(name="head")
    neck = obj.vertex_groups.new(name="neck")
    for v in me.vertices:
        weight = min(1.0, max(0.0, 0.5 + (v.co.z - 1.25) * 8))
        head.add([v.index], weight, "REPLACE")
        neck.add([v.index], 1 - weight, "REPLACE")
    bpy.ops.object.armature_add()
    arm = bpy.context.object
    arm.data.bones[0].name = "neck"
    bpy.ops.object.mode_set(mode="EDIT")
    bone = arm.data.edit_bones.new("head")
    bone.head = (0, 0, 1.25)
    bone.tail = (0, 0, 1.45)
    bone.parent = arm.data.edit_bones["neck"]
    bpy.ops.object.mode_set(mode="OBJECT")
    obj.parent = arm
    obj.modifiers.new("Skin", "ARMATURE").object = arm
    obj.shape_key_add(name="Basis")
    for j, name in enumerate(ARKIT_NAMES):
        key = obj.shape_key_add(name=name, from_mix=False)
        for v in me.vertices:
            if v.co.z > 1.32:
                key.data[v.index].co.y -= (1 + j) * 0.0001
    write_ink_attribute(arm, obj)
    source = {k.name: coordinates(k.data) for k in me.shape_keys.key_blocks}
    source_seam = {}
    for loop in me.loops:
        i = loop.vertex_index
        source_seam.setdefault(i, set()).add(tuple(me.corner_normals[loop.index].vector))
    h, b = split_head_and_body_mesh(obj, neck_z=neck_z)
    hi, bi = source_indices(h.data), source_indices(b.data)
    common = set(hi) & set(bi)
    assert len(common) == 24
    if neck_z is not None:
        # This cut crosses the support of each morph. The whole support
        # must stay in Head and the actual boundary must be stationary.
        assert np.any((positions[:, 2] > 1.32) & (positions[:, 2] < neck_z))
        assert np.all(positions[list(common), 2] <= 1.32)
    assert set(hi) | set(bi) == set(range(len(positions)))
    assert len(h.data.polygons) + len(b.data.polygons) == n_faces
    assert [h.name, b.name] == ["Head", "Body"]
    assert h.data.uv_layers.active and b.data.uv_layers.active
    assert "_INK" in h.data.attributes and "_INK" in b.data.attributes
    assert not b.data.shape_keys and len(h.data.shape_keys.key_blocks) == 53
    assert len(hi) <= 7000
    assert _seam_record(h, common) == _seam_record(b, common)
    for i, (_, _, normals) in _seam_record(h, common).items():
        assert normals == source_seam[i], (i, normals, source_seam[i])
    for name, pts in source.items():
        assert np.array_equal(coordinates(h.data.shape_keys.key_blocks[name].data), pts[hi])
        assert np.array_equal(coordinates(b.data.vertices), pts[bi])
    _assert_exported_seam(len(common))
    h.data.shape_keys.key_blocks["jawOpen"].value = 1.0
    arm.pose.bones["head"].rotation_mode = "XYZ"
    arm.pose.bones["head"].rotation_euler = (0.2, 0.3, 0.4)
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()

    def posed(part, ids):
        pts = coordinates(part.evaluated_get(deps).data.vertices)
        return pts[[np.flatnonzero(ids == i)[0] for i in sorted(common)]]

    assert np.array_equal(posed(h, hi), posed(b, bi))
    assert not np.array_equal(posed(h, hi), positions[sorted(common)])
    return {"seam": len(common), "head": len(hi), "body": len(bi)}


def test_vrm_spheres(rest, config, folder, *, smooth):
    """Add genuine dense eye globes and eye-only skin weights to a canonical VRM-Core base."""
    from avatar_rig_kit._face3d import CORE_BONES, load_config, open_base
    from avatar_rig_kit.face_rig3d import build, export

    obj = open_base(rest)
    arm = obj.find_armature()
    cfg = load_config(config)
    missing = set(CORE_BONES) - {"leftEye", "rightEye"} - set(arm.data.bones.keys())
    assert not missing, f"Expected canonical VRM-Core armature, missing: {sorted(missing)}"
    assert "head" in obj.vertex_groups
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    for name, side in (("leftEye", 1), ("rightEye", -1)):
        bone = arm.data.edit_bones.get(name) or arm.data.edit_bones.new(name)
        bone.head = (0.045 * side, -0.166, 1.373)
        bone.tail = (0.045 * side, -0.181, 1.373)
        bone.parent = arm.data.edit_bones["head"]
    bpy.ops.object.mode_set(mode="OBJECT")
    assert CORE_BONES <= set(arm.data.bones.keys())
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    original = len(bm.verts)
    centers = {}
    for sign, name in ((1, "leftEye"), (-1, "rightEye")):
        pivot = np.array(cfg["eye"]["pivot_mm"]) * [sign, 1, 1]
        pivot[0] += cfg["head"]["midline"]
        centers[name] = pivot * 0.001
        bmesh.ops.create_uvsphere(
            bm, u_segments=32, v_segments=18, radius=0.016, matrix=Matrix.Translation(centers[name])
        )
    bm.verts.index_update()
    for poly in bm.faces:
        if poly.verts[0].index >= original:
            poly.smooth = smooth
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    pos = coordinates(obj.data.vertices)
    for name, pivot in centers.items():
        ids = np.flatnonzero((np.arange(len(pos)) >= original) & (pos[:, 0] * pivot[0] > 0))
        assert len(ids) > 500
        _group(obj, name, ids.tolist())
        _group(obj, "EyeGlobe" + name[:-3].title(), ids.tolist())
    _group(obj, "SocketNostril", [int(np.argmin(np.linalg.norm(pos - [0.008, -0.218, 1.34], axis=1)))])
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "rig-body.blend"), relative_remap=False)
    face = build(obj, cfg)
    assert face.groups["_face_nostril"] == 1
    assert not face.lash_clearance
    keys = obj.data.shape_keys.key_blocks
    for name, pivot in centers.items():
        ids = face.parts["eyeball" + name[:-3].title()]
        origin = coordinates(keys["Basis"].data)[ids]
        for direction in ("In", "Out", "Up", "Down"):
            moved = coordinates(keys["eyeLook" + direction + name[:-3].title()].data)[ids]
            assert np.max(abs(moved - origin)) > 0.002
            assert np.allclose(np.linalg.norm(moved - pivot, axis=1), 0.016, atol=2e-7)
        assert np.array_equal(coordinates(keys["eyeBlink" + name[:-3].title()].data)[ids], origin)
    export(face, folder / "rig.blend", folder / "rig.glb", split_head=True)
    return {"vrm_eye_vertices": len(pos) - original, "eye_mask": face.groups["_face_eye"]}


if __name__ == "__main__":
    assert bpy.app.version == (5, 3, 1)
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if args and args[0] == "atlas":
        result = {"combinations": test_clean_flags(Path(args[1]))}
    elif args:
        result = test_vrm_spheres(*map(Path, args[:3]), smooth=args[3] == "smooth")
    else:
        result = {
            "ink": test_ink(),
            "shapes": test_shapes(),
            "split": test_split(),
            "raised_cut": test_split(neck_z=1.39),
        }
    print("FACE_FIXTURES", json.dumps(result))
