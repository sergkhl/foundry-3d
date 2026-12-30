"""Offline Cycles worker for the decoded Wave 2 GLBs and PBR channels."""

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "protagonist"))
from blender import attribute, mesh_object, uv_map, zup
from studio import studio


def connect(tree, output, socket):
    if isinstance(output, bpy.types.NodeSocket):
        tree.links.new(output, socket)
    else:
        socket.default_value = output


def texture(tree, folder, name, *, srgb=False):
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = bpy.data.images.load(str(folder / f"{name}.png"), check_existing=True)
    node.image.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
    node.image.alpha_mode = "CHANNEL_PACKED"
    node.extension = "EXTEND"
    return node.outputs


def op(tree, kind, a, b, *, vector=False):
    node = tree.nodes.new("ShaderNodeVectorMath" if vector else "ShaderNodeMath")
    node.operation = kind
    connect(tree, a, node.inputs[0])
    if kind != "NORMALIZE":
        connect(tree, b, node.inputs[3 if kind == "SCALE" else 1])
    return node.outputs["Vector" if vector and kind != "DOT_PRODUCT" else "Value"]


def split(tree, value):
    separate = tree.nodes.new("ShaderNodeSeparateColor")
    connect(tree, value, separate.inputs[0])
    return separate.outputs


def attr(tree, name):
    node = tree.nodes.new("ShaderNodeAttribute")
    node.attribute_name = name
    return node.outputs["Vector"]


def hair_material(folder, pigment):
    mat = bpy.data.materials.new("Strand lighting")
    tree = mat.node_tree
    shader = tree.nodes["Principled BSDF"].inputs
    color = tree.nodes.new("ShaderNodeVertexColor")
    color.layer_name = "COLOR_0"
    albedo = texture(tree, folder, "hair_albedo", srgb=True)
    flow = split(tree, texture(tree, folder, "hair_flow")[0])
    depth, ao, variation = split(tree, texture(tree, folder, "hair_depth")[0])
    base = op(tree, "MULTIPLY", albedo[0], pigment, vector=True)
    base = op(tree, "MULTIPLY", base, color.outputs[0], vector=True)
    for channel, minimum in [(depth, 0.81), (ao, 0.58), (variation, 0.76)]:
        value = op(tree, "ADD", minimum, op(tree, "MULTIPLY", channel, 1.12 - minimum))
        base = op(tree, "SCALE", base, value, vector=True)
    connect(tree, base, shader["Base Color"])
    alpha = op(tree, "MULTIPLY", color.outputs[1], albedo[1])
    connect(tree, op(tree, "GREATER_THAN", alpha, 0.25), shader["Alpha"])
    # Face-forward the cranial frame on the two-sided cards. Flow is signed
    # in increasing glTF UV, including the top-left texture origin.
    proxy = attr(tree, "_PROXY_NORMAL")
    n = tree.nodes.new("ShaderNodeNewGeometry").outputs["Normal"]
    cosine = op(tree, "DOT_PRODUCT", n, proxy, vector=True)
    sign = op(tree, "ADD", -1, op(tree, "MULTIPLY", 2, op(tree, "GREATER_THAN", cosine, 0)))
    weighted = op(tree, "SCALE", proxy, op(tree, "MULTIPLY", 2.0, sign), vector=True)
    blended = op(tree, "ADD", n, weighted, vector=True)
    connect(tree, op(tree, "NORMALIZE", blended, 0, vector=True), shader["Normal"])
    tx, ty = attr(tree, "dU"), attr(tree, "dV")
    u = op(tree, "SCALE", tx, op(tree, "SUBTRACT", flow[0], 0.5), vector=True)
    v = op(tree, "SCALE", ty, op(tree, "SUBTRACT", flow[1], 0.5), vector=True)
    connect(tree, op(tree, "ADD", u, v, vector=True), shader["Tangent"])
    shader["Anisotropic"].default_value = 0.63
    shader["Sheen Weight"].default_value = 0.068
    shader["Specular IOR Level"].default_value = 0.27
    connect(tree, op(tree, "ADD", 0.352, op(tree, "MULTIPLY", 0.090, variation)), shader["Roughness"])
    return mat


def surface(folder, name, *, gear=False):
    mat = bpy.data.materials.new(name)
    tree = mat.node_tree
    shader = tree.nodes["Principled BSDF"].inputs
    if name == "visor":
        shader["Base Color"].default_value = (0.005, 0.009, 0.018, 1)
        shader["Alpha"].default_value = 0.25
        shader["Roughness"].default_value = 0.06
        shader["Metallic"].default_value = 0.15
        hud = texture(tree, folder, "visor_hud", srgb=True)
        connect(tree, op(tree, "MULTIPLY", hud[0], (0.12, 0.77, 1.0), vector=True), shader["Emission Color"])
        connect(tree, hud[1], shader["Emission Strength"])
        return mat
    albedo = texture(tree, folder, name + "_albedo", srgb=True)[0]
    orm = split(tree, texture(tree, folder, name + "_orm")[0])
    normal = tree.nodes.new("ShaderNodeNormalMap")
    normal.uv_map = "UVMap"
    normal.inputs["Strength"].default_value = 0.93 if gear else 0.92
    connect(tree, texture(tree, folder, name + "_nrm")[0], normal.inputs["Color"])
    connect(tree, normal.outputs[0], shader["Normal"])
    connect(tree, albedo, shader["Base Color"])
    connect(tree, orm[1], shader["Roughness"])
    shader["Specular IOR Level"].default_value = 0.34
    if gear:
        connect(tree, orm[2], shader["Metallic"])
        if name == "helmet":
            light = texture(tree, folder, "helmet_puck_light")[0]
            connect(
                tree, op(tree, "MULTIPLY", light, (0.10, 0.78, 1.0), vector=True), shader["Emission Color"]
            )
            shader["Emission Strength"].default_value = 1.1
    elif name != "body":
        shader["Subsurface Weight"].default_value = 0.075
        shader["Subsurface Scale"].default_value = 0.0011
        shader["Subsurface Radius"].default_value = (1, 0.43, 0.24)
    return mat


def create(name, data, mat):
    faces = data["f"]
    obj = mesh_object(name, data["p"], faces.tolist())
    mesh = obj.data
    uv_map(mesh, data["uv"][faces.ravel()])
    mesh.normals_split_custom_set_from_vertices(zup(data["n"]).tolist())
    if "color" in data:
        col = mesh.color_attributes.new("COLOR_0", "FLOAT_COLOR", "POINT")
        col.data.foreach_set("color", np.ascontiguousarray(data["color"], np.float32).ravel())
        for field in ("_PROXY_NORMAL", "dU", "dV"):
            attribute(mesh, field, "FLOAT_VECTOR", "POINT", zup(data[field]))
    obj.data.materials.append(mat)
    return obj


def render(work, spec, device):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene, camera, backdrop, lamps = studio()
    if device != "CPU":
        config = bpy.context.preferences.addons["cycles"].preferences
        config.compute_device_type = device
        devices = config.get_devices_for_type(device)
        for item in devices:
            item.use = item.type == device
        if any(d.use for d in devices):
            scene.cycles.device = "GPU"
    scene.cycles.transparent_max_bounces = 64
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.adaptive_threshold = 0.018
    scene.cycles.adaptive_min_samples = 8
    scene.render.filter_size = 1.05
    scene.view_settings.exposure = -1.05
    active = {}
    materials = {}
    for panel in spec:
        folder = work / panel["base"]
        items = panel["objects"]
        for key in list(active):
            if key not in items:
                obj = active.pop(key)
                mesh = obj.data
                bpy.data.objects.remove(obj, do_unlink=True)
                bpy.data.meshes.remove(mesh)
        # Each portrait changes several full-resolution material maps.
        # Evict unreferenced images before uploading the next set to Metal.
        for key, mat in list(materials.items()):
            if not mat.users:
                bpy.data.materials.remove(materials.pop(key))
        for image in list(bpy.data.images):
            if not image.users and image.source == "FILE":
                bpy.data.images.remove(image)
        for key, (file, material) in items.items():
            if key not in active:
                cache_key = (material, panel["base"])
                if cache_key not in materials:
                    if material.startswith("hair_"):
                        mat = hair_material(work, panel["pigment"])
                    elif material in ("goggles", "helmet", "visor"):
                        mat = surface(work, material, gear=True)
                    else:
                        mat = surface(folder, material)
                    materials[cache_key] = mat
                with np.load(work / file) as data:
                    active[key] = create(key, data, materials[cache_key])
        target = Vector(zup(panel["target"]))
        rotation = Quaternion((0, 0, 1), math.radians(panel["yaw"]))
        backdrop.rotation_euler.z = math.radians(panel["yaw"])
        for light, at, aim in lamps:
            light.location = rotation @ at
            light.rotation_euler = (rotation @ (aim - at)).to_track_quat("-Z", "Y").to_euler()
        camera.location = target + rotation @ Vector((0, -2.5, 2.5 * math.tan(math.radians(panel["pitch"]))))
        camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()
        camera.data.ortho_scale = panel["span"]
        scene.cycles.samples = panel["samples"]
        scene.render.resolution_x, scene.render.resolution_y = panel["size"]
        scene.render.filepath = str(work / "frames" / (panel["id"] + ".png"))
        bpy.context.view_layer.update()
        print("Cycles", panel["id"], scene.cycles.device, flush=True)
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    directory, backend = sys.argv[-2:]
    render(Path(directory), json.loads((Path(directory) / "panels.json").read_text()), backend)
