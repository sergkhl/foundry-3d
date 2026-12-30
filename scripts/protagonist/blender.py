"""Construct the editable bind and bake motion in a clean Blender session."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python" / "avatar_motion_rig"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def zup(points):
    return np.asarray(points)[..., (0, 2, 1)] * (1, -1, 1)


def add_object(name, data):
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    return obj


def fresh_bind(rig):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    arm = add_object("Protagonist", bpy.data.armatures.new("humanoid-rig-v1"))
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.data.edit_bones
    for name, pos in zip(rig["names"], zup(rig["positions"]), strict=True):
        bone = eb.new(str(name))
        bone.head = Vector(pos)
        bone.tail = bone.head + Vector((0, 0, 0.014 if name.endswith("Twist") else 0.025))
        bone.roll = 0
    for name, parent in zip(rig["names"], rig["parents"], strict=True):
        if parent:
            eb[str(name)].parent = eb[str(parent)]
    bpy.ops.object.mode_set(mode="OBJECT")
    arm.show_in_front = False
    arm.data.display_type = "STICK"
    return arm


def mesh_object(name, vertices, polygons):
    m = bpy.data.meshes.new(name)
    m.from_pydata(zup(vertices).tolist(), [], polygons)
    m.update()
    m.polygons.foreach_set("use_smooth", np.ones(len(polygons), dtype=bool))
    return add_object(name, m)


def assign_skin(ob, arm, rig, w):
    for name, col in zip(rig["names"], w.T, strict=True):
        if np.any(col):
            group = ob.vertex_groups.new(name=str(name))
            for i in np.flatnonzero(col):
                group.add([int(i)], float(col[i]), "REPLACE")
    ob.parent = arm
    ob.modifiers.new("Skin", "ARMATURE").object = arm


def clips(folder, actions):
    from avatar_motion_rig import bake_protagonist_clip

    rig = np.load(folder / "rig.npz")
    b = np.load(folder / "Body.npz")
    # Grounding only needs the lower limbs. Keep the same vertices and
    # weights as the actual skinned body, including the entire toes.
    ids = np.flatnonzero(b["v"][:, 1] < 0.37)
    lookup = np.full(len(b["v"]), -1)
    lookup[ids] = np.arange(len(ids))
    tris = lookup[b["loops"][b["triangles"]]]
    faces = tris[(tris >= 0).all(axis=1)].tolist()
    out = folder / "clips"
    out.mkdir(exist_ok=True)
    for name in actions:
        arm = fresh_bind(rig)
        body = mesh_object("Body", b["v"][ids], faces)
        assign_skin(body, arm, rig, b["w"][ids])
        bpy.context.view_layer.update()
        clip = bake_protagonist_clip(arm, name, out / f"{name}.npz")
        print(f"Baked {name} ({len(clip.hips_pos)} frames)", flush=True)


def uv_map(m, uv):
    coords = np.asarray(uv, np.float32).copy()
    coords[:, 1] = 1 - coords[:, 1]
    layer = m.uv_layers.new(name="UVMap")
    layer.uv.foreach_set("vector", coords.ravel())


def attribute(mesh, name, kind, domain, values):
    attr = mesh.attributes.new(name=name, type=kind, domain=domain)
    field = "vector" if kind == "FLOAT_VECTOR" else "value"
    attr.data.foreach_set(
        field, np.ascontiguousarray(values, np.int32 if kind == "INT" else np.float32).ravel()
    )


def material(ob, folder, *, packed=True):
    """PBR with a disconnected, linear RGBA swatch for the runtime masks."""
    name = ob.name
    mat = bpy.data.materials.new("Face" if name == "Head" else "Body")
    tree = mat.node_tree
    nodes, links = tree.nodes, tree.links
    shader = nodes.get("Principled BSDF")
    shader.location = (110, 380)
    nodes.get("Material Output").location = (470, 380)
    shader.inputs["Metallic"].default_value = 0.0
    shader.inputs["Specular IOR Level"].default_value = 0.37
    roles = ["Albedo", "Normal", "ORM"]
    if packed:
        roles.append("Tint")
    for i, role in enumerate(roles):
        path = folder / f"{name}_{role}.png"
        if packed:
            # Never put the host path in Blender's fixed-size filepath
            # buffer. Shortening an absolute string leaves its tail in
            # the saved file, even though the UI shows a relative link.
            im = bpy.data.images.new(path.stem, width=1, height=1, alpha=role == "Tint")
            im.source = "FILE"
            im.filepath_raw = "//textures/" + path.name
            raw = path.read_bytes()
            im.pack(data=raw, data_len=len(raw))
        else:
            im = bpy.data.images.load(str(path))
        im.name = name + " " + role
        im.colorspace_settings.name = "sRGB" if role == "Albedo" else "Non-Color"
        if role == "Tint":
            im.alpha_mode = "CHANNEL_PACKED"
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = im
        tex.extension = "EXTEND"
        tex.name = tex.label = im.name
        tex.location = (-600, 520 - i * 340)
        if role == "Albedo":
            links.new(tex.outputs["Color"], shader.inputs["Base Color"])
        if role == "Normal":
            normal = nodes.new("ShaderNodeNormalMap")
            normal.space = "TANGENT"
            normal.uv_map = "UVMap"
            normal.inputs["Strength"].default_value = 0.85 if name == "Head" else 0.78
            normal.location = (-190, 140)
            links.new(tex.outputs["Color"], normal.inputs["Color"])
            links.new(normal.outputs["Normal"], shader.inputs["Normal"])
        if role == "ORM":
            separate = nodes.new("ShaderNodeSeparateColor")
            separate.location = (-190, -215)
            links.new(tex.outputs["Color"], separate.inputs["Color"])
            links.new(separate.outputs["Green"], shader.inputs["Roughness"])
        if role == "Tint":
            tex.label = (
                "Linear masks / reserved alpha" if name == "Head" else "Tank / shorts / trim / stitching"
            )
    ob.data.materials.append(mat)


def source_mesh(folder, name, m, arm, rig):
    polygons = [f.tolist() for f in np.split(m["loops"], np.cumsum(m["sizes"])[:-1])]
    ob = mesh_object(name, m["v"], polygons)
    mesh = ob.data
    if mesh.validate(verbose=True):
        raise ValueError(f"Invalid {name} cage")
    uv_map(mesh, m["uv"])
    mesh.normals_split_custom_set_from_vertices(zup(m["n"]).tolist())
    attribute(mesh, "_REGION_ID", "INT", "FACE", m["_REGION_ID"])
    attribute(mesh, "_INK", "FLOAT", "POINT", m["_INK"])
    assign_skin(ob, arm, rig, m["w"])
    for key in m:
        if key.startswith("g_") and key[2:] not in rig["names"]:
            group = ob.vertex_groups.new(name=key[2:])
            for weight in np.unique(m[key]):
                if weight > 0:
                    group.add(np.flatnonzero(m[key] == weight).tolist(), float(weight), "REPLACE")
    if name == "Head":
        ob.shape_key_add(name="Basis", from_mix=False)
        for key in m:
            if key.startswith("k_"):
                block = ob.shape_key_add(name=key[2:], from_mix=False)
                block.data.foreach_set("co", np.asarray(zup(m[key]), np.float32).ravel())
        ob.active_shape_key_index = 0
    with np.load(folder / (name + "Fields.npz")) as fields:
        for label, delta in fields.items():
            attribute(mesh, "F3DT." + label, "FLOAT_VECTOR", "POINT", zup(delta))
    material(ob, folder / "paint")
    return ob


def source_cap(folder, arm):
    data = np.load(folder / ("GroomGrid.npz" if folder.name == "human" else "Cap.npz"))
    ob = mesh_object("Scalp_Cap", data["vertices"], data["triangles"].tolist())
    uv_map(ob.data, data["uv"][data["triangles"].ravel()])
    ob.data.normals_split_custom_set_from_vertices(zup(data["normals"]).tolist())
    for label, entry in (("_HAIR_GROWTH", "hair_growth"), ("_RADIAL_OFFSET_M", "radial_offset_m")):
        if entry in data:
            attribute(ob.data, label, "FLOAT", "POINT", data[entry])
    if "source_vertex_indices" in data:
        attribute(ob.data, "_SOURCE_HEAD", "INT", "POINT", data["source_vertex_indices"])
    ob.parent = arm
    ob.parent_type = "BONE"
    ob.parent_bone = "head"
    bpy.context.view_layer.update()
    ob.matrix_parent_inverse = ob.matrix_world.inverted()
    ob.display_type = "WIRE"
    ob.hide_render = True
    ob.hide_set(True)


def source(folder, output):
    """Preserve the high-resolution control cage, guides and all sculpt fields."""
    rig = np.load(folder / "rig.npz")
    arm = fresh_bind(rig)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.length_unit = "METERS"
    scene["asset_id"] = "protagonist-" + folder.name
    scene["rig"] = "humanoid-rig-v1"
    scene["region_names"] = (folder / "regions.json").read_text()
    source_mesh(folder, "Body", np.load(folder / "Desktop.npz"), arm, rig)
    source_mesh(folder, "Head", np.load(folder / "Head.npz"), arm, rig)
    source_cap(folder, arm)
    sockets = json.loads((folder / "sockets.json").read_text())
    for name, entry in sockets.items():
        ob = add_object(name, None)
        ob.empty_display_type = "ARROWS"
        ob.empty_display_size = 0.02
        ob.parent = arm
        ob.parent_type = "BONE"
        ob.parent_bone = entry["parent"]
        bpy.context.view_layer.update()
        ob.matrix_parent_inverse = ob.matrix_world.inverted()
        ob.location = Vector(zup(entry["worldPos"]))
        ob.hide_render = True
        ob.hide_set(True)
    bpy.context.view_layer.update()
    arm.select_set(False)
    arm.hide_set(True)
    bpy.context.view_layer.objects.active = bpy.data.objects["Body"]
    for screen in bpy.data.screens:
        for area in screen.areas:
            # Factory Shading workspace remembers the workstation home.
            for space in area.spaces:
                if space.type == "FILE_BROWSER" and space.params:
                    space.params.directory = b"//"
            if area.type == "VIEW_3D":
                view = area.spaces.active
                view.region_3d.view_location = Vector((0, 0, 0.87))
                view.region_3d.view_distance = 2.3
                view.region_3d.view_perspective = "ORTHO"
                view.region_3d.view_rotation = Vector((0.22, 1, -0.09)).to_track_quat("-Z", "Y")
                view.shading.color_type = "TEXTURE"
    bpy.context.preferences.filepaths.save_version = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output), compress=True, relative_remap=False)
    bpy.ops.wm.open_mainfile(filepath=str(output), load_ui=False)
    validate_source(folder)


def validate_source(folder):
    rig = np.load(folder / "rig.npz")
    objects = bpy.data.objects
    arm = objects["Protagonist"]
    if set(arm.data.bones.keys()) != set(rig["names"]) or len(arm.data.bones) != 64:
        raise ValueError("Unexpected source palette")
    sockets = json.loads((folder / "sockets.json").read_text())
    for name, entry in sockets.items():
        ob = objects[name]
        if ob.parent_bone != entry["parent"]:
            raise ValueError(f"Wrong parent for {name}")
        np.testing.assert_allclose(ob.matrix_world.translation, zup(entry["worldPos"]), atol=2e-7)
    np.testing.assert_allclose(objects["Scalp_Cap"].matrix_world, np.eye(4), atol=1e-7)
    if len(bpy.data.images) != 8:
        raise ValueError(f"Unexpected images {bpy.data.images.keys()}")
    for im in bpy.data.images:
        if not im.packed_file or not im.filepath.startswith("//textures/") or min(im.size) != 2048:
            raise ValueError(f"Missing packed reference {im.name} {im.filepath} {im.size[:]}")
        if im.packed_file.data != (folder / "paint" / Path(im.filepath).name).read_bytes():
            raise ValueError(f"Embedded map differs from the painted texture {im.name}")
    for name, source in (("Body", "Desktop"), ("Head", "Head")):
        mesh = objects[name].data
        src = np.load(folder / (source + ".npz"))
        if len(mesh.vertices) != len(src["v"]) or mesh.uv_layers.active.name != "UVMap":
            raise ValueError("Lost source vertex or UV channel")
        if name == "Head":
            keys = mesh.shape_keys.key_blocks
            if set(keys.keys()) != {"Basis", *(k[2:] for k in src if k.startswith("k_"))} or len(keys) != 53:
                raise ValueError("Missing ARKit keys")
            dst = np.empty(3 * len(mesh.vertices), np.float32)
            for key in keys:
                key.data.foreach_get("co", dst)
                pos = src["v" if key.name == "Basis" else "k_" + key.name]
                np.testing.assert_array_equal(dst.reshape(-1, 3), zup(pos).astype(np.float32))
        elif mesh.shape_keys:
            raise ValueError("Unexpected Body keys")
        reg = np.empty(len(mesh.polygons), np.int32)
        mesh.attributes["_REGION_ID"].data.foreach_get("value", reg)
        np.testing.assert_array_equal(reg, src["_REGION_ID"])
        for key, d in np.load(folder / (name + "Fields.npz")).items():
            data = np.empty(d.size, np.float32)
            mesh.attributes["F3DT." + key].data.foreach_get("vector", data)
            np.testing.assert_array_equal(data.reshape(-1, 3), zup(d).astype(np.float32))
    print("Reopened 64-joint source with ARKit-52, 9 sockets, F3DT fields and 8 embedded maps", flush=True)


def body_sweep(path):
    """Check all non-neighboring triangles, including the insides of bent joints."""
    sys.path.insert(0, str(ROOT / "python" / "avatar_rig_kit"))
    from avatar_rig_kit.trait_basis import self_intersections

    with np.load(path, allow_pickle=False) as a:
        weights, faces = a["weights"], a["faces"]
        points, names = a["points"], a["variants"]
        frames, matrices = a["frames"], a["matrices"]
    # Each linear skinning matrix is shared by all build variants.
    for label, matrix in zip(frames, matrices, strict=True):
        blend = (weights @ matrix[:, :3].reshape(len(matrix), 12)).reshape(-1, 3, 4)
        for name, v in zip(names, points, strict=True):
            xyz = np.einsum("nij,nj->ni", blend[:, :, :3], v) + blend[:, :, 3]
            hits = self_intersections(xyz, faces, backend="blender")
            if hits:
                a, b = hits[0]
                raise ValueError(f"Body intersection in {label} at {name}, triangles {a} and {b}")
    print(f"Body BVH passed {len(frames)} poses x {len(names)} builds", flush=True)


if __name__ == "__main__":
    folder_name, command, *args = sys.argv[sys.argv.index("--") + 1 :]
    if command == "clips":
        clips(Path(folder_name), args)
    elif command == "source":
        source(Path(folder_name), Path(args[0]))
    elif command == "validate":
        validate_source(Path(folder_name))
    elif command == "body_sweep":
        body_sweep(Path(args[0]))
    else:
        raise ValueError(command)
