"""Blender 5.3 Cycles contact sheet panels. Read only the decoded runtime data."""

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender import add_object, material, mesh_object, uv_map, zup


def sweep():
    """A single continuous studio floor with a curved return."""
    path = [(-16, 0)]
    for t in np.linspace(0, math.pi / 2, 48):
        path.append((0.76 + 1.5 * math.sin(t), 1.5 - 1.5 * math.cos(t)))
    path.append((2.26, 6))
    pts = [(x, y, z) for y, z in path for x in (-8, 8)]
    indices = [(j, j + 1, j + 3, j + 2) for j in range(0, len(pts) - 2, 2)]
    mesh = bpy.data.meshes.new("Cyclorama")
    mesh.from_pydata(pts, [], indices)
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    mat = bpy.data.materials.new("Neutral studio grey")
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.26, 0.277, 0.29, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.91
    mesh.materials.append(mat)
    return add_object("Cyclorama", mesh)


def studio():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.015
    scene.cycles.adaptive_min_samples = 16
    scene.cycles.max_bounces = 5
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 2
    scene.cycles.sample_clamp_indirect = 3.0
    scene.cycles.seed = 194
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 15
    scene.render.film_transparent = False
    scene.render.use_persistent_data = True
    scene.render.use_file_extension = True
    scene.render.use_border = False
    scene.render.use_simplify = False
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = -1.23
    scene.world = bpy.data.worlds.new("Soft ambient")
    background = scene.world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (0.83, 0.91, 1.0, 1)
    background.inputs["Strength"].default_value = 0.135
    camera = add_object("QA", bpy.data.cameras.new("QA"))
    camera.data.type = "ORTHO"
    camera.data.sensor_fit = "VERTICAL"
    camera.data.clip_start = 0.01
    camera.data.clip_end = 50
    scene.camera = camera
    backdrop = sweep()
    lamps = []
    for name, point, target, size, power, color in (
        ("Key", (-1.93, -1.94, 3.35), (0, 0, 1.21), 1.37, 192.0, (1.0, 0.89, 0.79)),
        ("Fill", (1.95, -1.75, 2.18), (0, 0, 1.16), 1.95, 65.0, (0.84, 0.91, 1.0)),
        ("Bounce", (0.11, -1.84, 1.46), (0, 0, 1.47), 0.56, 24.0, (1.0, 0.89, 0.83)),
        ("Catchlight", (-0.46, -1.85, 1.92), (0, 0, 1.58), 0.41, 6.5, (1.0, 0.981, 0.947)),
        ("Rim", (1.1, 1.22, 2.68), (0, 0, 1.33), 1.17, 76.0, (1.0, 0.951, 0.89)),
        ("Top", (-0.45, 0.35, 3.41), (0, 0, 1.18), 1.36, 38.0, (1.0, 0.969, 0.942)),
    ):
        light = bpy.data.lights.new(name, type="AREA")
        light.energy = power
        light.color = color
        light.shape = "DISK"
        light.size = size
        lamps.append((add_object(name, light), Vector(point), Vector(target)))
    return scene, camera, backdrop, lamps


def render(folder):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene, camera, backdrop, lamps = studio()
    views = json.loads((folder / "camera.json").read_text())
    layout = np.load(folder / "layout.npz")
    actors = {}
    for item in views:
        frame = np.load(folder / (item["pose"] + ".npz"))
        for key in ("Body", "Head"):
            v, n = frame[key + "_v"], frame[key + "_n"]
            if key not in actors:
                ob = mesh_object(key, v, layout[key + "_f"].tolist())
                uv_map(ob.data, layout[key + "_uv"])
                material(ob, folder, packed=False)
                actors[key] = ob
            mesh = actors[key].data
            mesh.vertices.foreach_set("co", np.asarray(zup(v), np.float32).ravel())
            mesh.update()
            mesh.normals_split_custom_set_from_vertices(zup(n).tolist())
            mesh.update()
        frame.close()
        target = Vector((item.get("x", 0), -item["z"], item["y"]))
        rotation = Quaternion((0, 0, 1), math.radians(item["yaw"]))
        backdrop.rotation_euler.z = math.radians(item["yaw"])
        for light, at, aim in lamps:
            light.location = rotation @ at
            light.rotation_euler = (rotation @ (aim - at)).to_track_quat("-Z", "Y").to_euler()
        # Leave the bottom ray above the floor even in the near-level profile.
        camera.location = target + rotation @ Vector((0, -14, 14 * math.tan(math.radians(item["pitch"]))))
        camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()
        camera.data.ortho_scale = item["span"]
        scene.render.resolution_x, scene.render.resolution_y = item["size"]
        scene.render.filepath = str(folder / (item["id"] + ".png"))
        bpy.context.view_layer.update()
        print("Cycles", folder.name, item["id"], flush=True)
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    render(Path(sys.argv[-1]))
