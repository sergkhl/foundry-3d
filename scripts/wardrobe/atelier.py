"""Blender 5.3 worker. Fit the drafts, save editable sources and bake packed cages."""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python/avatar_rig_kit"))

import bpy
import numpy as np
from avatar_rig_kit._tooling import read_glb, read_primitive
from avatar_rig_kit.cage_baker import write_cage_bin
from cloak import CLOTH, spring_rig
from mathutils import Quaternion
from patterns import BASES, GARMENTS, ROOT, TIERS, Form, fits, stem
from pruning import deletion
from tailor import fit, mannequin, mesh_object, patterns, set_weights, sewn_cage

sys.path.append(str(ROOT / "scripts/protagonist"))
from blender import fresh_bind, uv_map


def material(folder, name, *, visor=False):
    m = bpy.data.materials.new(name)
    tree = m.node_tree
    shader = tree.nodes.get("Principled BSDF")

    def image(tag, x, y):
        # Loading a file before packing it would preserve the workstation
        # path in ImagePackedFile, independently of the visible filepath.
        name = tag + ".png"
        payload = (folder / name).read_bytes()
        img = bpy.data.images.new(name, width=1, height=1)
        img.source = "FILE"
        img.filepath_raw = "//" + name
        img.pack(data=payload, data_len=len(payload))
        img.alpha_mode = "CHANNEL_PACKED"
        img.colorspace_settings.name = (
            "sRGB" if tag in ("preview", "albedo", "visor_hud", "helmet_puck_light") else "Non-Color"
        )
        node = tree.nodes.new("ShaderNodeTexImage")
        node.image = img
        node.label = tag
        node.location = (x, y)
        return node.outputs["Color"]

    if visor:
        shader.inputs["Base Color"].default_value = (0.005, 0.009, 0.018, 1)
        shader.inputs["Alpha"].default_value = 0.25
        shader.inputs["Roughness"].default_value = 0.06
        shader.inputs["Metallic"].default_value = 0.15
        hud = image("visor_hud", -840, 140)
        multiply = tree.nodes.new("ShaderNodeVectorMath")
        multiply.operation = "MULTIPLY"
        multiply.location = (-590, 150)
        multiply.inputs[1].default_value = (0.78, 0.546, 0.195)
        tree.links.new(hud, multiply.inputs[0])
        tree.links.new(multiply.outputs[0], shader.inputs["Emission Color"])
        shader.inputs["Emission Strength"].default_value = 0.6
        m["minOpacity"] = 0.15
        m["maxOpacity"] = 0.95
        return m
    preview = image("preview", -860, 240)
    tree.links.new(preview, shader.inputs["Base Color"])
    if name == "Helmet_Shell":
        tree.links.new(image("helmet_puck_light", -1260, -800), shader.inputs["Emission Color"])
        shader.inputs["Emission Strength"].default_value = 1.0
    normal = tree.nodes.new("ShaderNodeNormalMap")
    normal.inputs["Strength"].default_value = 0.72
    normal.location = (-470, -440)
    tree.links.new(image("nrm", -860, -440), normal.inputs["Color"])
    tree.links.new(normal.outputs["Normal"], shader.inputs["Normal"])
    split = tree.nodes.new("ShaderNodeSeparateColor")
    split.location = (-470, -90)
    tree.links.new(image("orm", -860, -90), split.inputs["Color"])
    for i, tag in ((1, "Roughness"), (2, "Metallic")):
        tree.links.new(split.outputs[i], shader.inputs[tag])
    for i, tag in enumerate(("tint", "albedo")):
        if (folder / (tag + ".png")).exists():
            image(tag, -1260, 240 - 340 * i)
    tree.nodes.active = preview.node
    return m


def source_file(work, key, basename):
    folder = work / "sources" / key
    folder.mkdir(exist_ok=True, parents=True)
    bpy.context.preferences.filepaths.save_version = 0
    # Blender serializes the default Shading workspace browser directory
    # including unused bytes in its fixed-size directory field.
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type == "FILE_BROWSER" and space.params:
                    space.params.directory = b"/" * max(2, len(space.params.directory))
                    space.params.directory = b"//"
    editable = [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render]
    bpy.ops.object.select_all(action="DESELECT")
    focus = editable[0]
    bpy.context.view_layer.objects.active = focus
    focus.select_set(True)
    bpy.context.view_layer.update()
    bounds = np.array([o.matrix_world @ v.co for o in editable for v in o.data.vertices])
    middle = (bounds.max(axis=0) + bounds.min(axis=0)) / 2
    distance = np.ptp(bounds, axis=0).max() * 1.58
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.region_3d.view_location = middle
            space.region_3d.view_distance = distance
            space.region_3d.view_perspective = "ORTHO"
            space.region_3d.view_rotation = Quaternion((0, 0, 1), math.radians(-26)) @ Quaternion(
                (1, 0, 0), math.radians(82)
            )
            space.overlay.show_overlays = False
            space.overlay.show_floor = False
            space.shading.color_type = "TEXTURE"
    bpy.ops.wm.save_as_mainfile(
        filepath=str(folder / (basename + ".blend")), compress=True, relative_remap=False
    )


def draft(work, b, item, save_source):
    tag = stem(item, b.base, b.tier)
    pieces = patterns(b, item)
    names = list(b.sk.names)
    pivots = b.pivots
    parents = [names[i] if i >= 0 else "" for i in b.sk.parents]
    if item == "survey-cloak":
        grid = np.asarray(pieces[1].points) / 1000
        chains, drape, color = spring_rig(b, grid)
        for i in range(4):
            names.extend([f"survey_drape_{i}_0", f"survey_drape_{i}_1"])
            parents.extend(["upperChest", f"survey_drape_{i}_0"])
        names.extend([f"survey_drape_{i}_2" for i in range(4)])
        parents.extend([f"survey_drape_{i}_1" for i in range(4)])
        pivots = np.vstack([pivots, chains[:, :2].reshape(-1, 3), chains[:, 2]])
    arm = fresh_bind({"names": names, "parents": parents, "positions": pivots})
    arm["base"] = b.asset
    body = mannequin(b)
    body.parent = arm
    body.modifiers.new("Body bind", "ARMATURE").object = arm
    mat = material(work / "maps" / item / b.tier, item) if save_source else None
    for p in pieces:
        obj, mesh = fit(p, b, body)
        destination = work / "drafts" / f"{tag}_{p.name}.npz"
        if item == "ceramic-suit" and not b.mobile:
            from ceramic_lod import reduce_desktop

            np.savez(destination.with_stem(destination.stem + "_reference"), **mesh)
            np.savez(destination, **reduce_desktop(p, mesh))
        else:
            np.savez(destination, **mesh)
        if not save_source:
            continue
        if p.name == CLOTH["panelMesh"]:
            set_weights(obj, names[:72], drape)
            layer = obj.data.color_attributes.new(name="COLOR_0", type="FLOAT_COLOR", domain="POINT")
            layer.data.foreach_set("color", np.c_[color, np.ones(len(color))].astype("f4").ravel())
            pin = obj.vertex_groups.new(name="Collar_Pins")
            pin.add(np.flatnonzero(color[:, 0] == 0).tolist(), 1.0, "REPLACE")
            obj["clothPanel"] = True
            obj["clothSim"] = json.dumps(CLOTH)
        else:
            set_weights(obj, b.sk.names, mesh["w"])
        for part in np.unique(mesh["parts"]):
            group = obj.vertex_groups.new(name="Pattern_" + str(part))
            group.add(np.flatnonzero(mesh["parts"] == part).tolist(), 1.0, "REPLACE")
        obj.parent = arm
        obj.modifiers.new("Garment bind", "ARMATURE").object = arm
        obj.data.materials.append(mat)
        uv_map(obj.data, np.vstack(p.charts))
    if save_source:
        body.hide_set(True)
        body.hide_render = True
        source_file(work, "explorer-" + item, tag.removesuffix("_desktop"))


def bake(work, b, item):
    folder = work / "wearables" / ("explorer-" + item)
    path = folder / (stem(item, b.base, b.tier) + ".glb")
    doc = read_glb(path)
    attrs, _, _ = read_primitive(doc, GARMENTS[item][1])
    cage = sewn_cage(b, item, attrs["POSITION"])
    write_cage_bin(path.with_suffix(".cage.bin"), cage)
    path.with_suffix(".delete.json").write_text(json.dumps(deletion(b, item), separators=(",", ":")) + "\n")


def equipment(work, key):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    doc = read_glb(work / "wearables" / key / (key.replace("-", "_") + "_desktop.glb"))
    socket = bpy.data.objects.new("Socket_Head", None)
    bpy.context.collection.objects.link(socket)
    socket.empty_display_size = 0.03
    socket.location.z = 1.57
    for m in doc.data["meshes"]:
        name = m["name"]
        a, f, _ = read_primitive(doc, name)
        obj = mesh_object(name, a["POSITION"], f.tolist())
        obj.parent = socket
        uv_map(obj.data, a["TEXCOORD_0"][f].reshape(-1, 2))
        obj.data.materials.append(
            material(work / "maps" / key / "desktop", name, visor=name == "Helmet_Visor")
        )
        obj.data.normals_split_custom_set_from_vertices((a["NORMAL"][:, [0, 2, 1]] * [1, -1, 1]).tolist())
    source_file(work, key, key.replace("-", "_"))


if __name__ == "__main__":
    output, action, *selection = sys.argv[sys.argv.index("--") + 1 :]
    keep_mobile = "--keep-mobile-suit" in selection
    if keep_mobile:
        selection.remove("--keep-mobile-suit")
    folder = Path(output)
    (folder / "drafts").mkdir(exist_ok=True)
    if action == "equipment":
        for key in selection:
            equipment(folder, key)
    else:
        for base in BASES:
            for tier in TIERS:
                todo = [
                    x
                    for x in selection
                    if base in fits(x) and not (keep_mobile and x == "ceramic-suit" and tier == "mobile")
                ]
                if not todo:
                    continue
                form = Form(base, tier)
                for item in todo:
                    if action == "bake":
                        bake(folder, form, item)
                    elif action in ("draft", "source"):
                        draft(folder, form, item, action == "source" and not form.mobile)
                    else:
                        raise ValueError(action)
