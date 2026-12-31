"""Cycles inspection of decoded GLBs, using the shared head and hair shaders."""

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hair"))
from photometry import project
from render import connect, create, hair_material, op, studio, surface, texture, zup


def material(work, frame, tag):
    if tag in ("body", "head"):
        return surface(work / frame["base"], tag)
    if tag.startswith("hair_"):
        return hair_material(work, frame["pigment"])
    if tag.startswith("visor"):
        alpha = int(tag[-2:]) / 100
        mat = bpy.data.materials.new(tag)
        tree = mat.node_tree
        shader = tree.nodes["Principled BSDF"].inputs
        shader["Base Color"].default_value = (0.004, 0.011, 0.024, 1)
        shader["Roughness"].default_value = 0.083
        shader["Metallic"].default_value = 0.18
        shader["Alpha"].default_value = alpha
        hud = texture(tree, work, "visor_hud", srgb=True)
        gold = op(tree, "MULTIPLY", hud[0], (0.78, 0.546, 0.195), vector=True)
        connect(tree, gold, shader["Emission Color"])
        connect(tree, op(tree, "MULTIPLY", hud[1], 3.0 * alpha), shader["Emission Strength"])
        return mat
    return surface(work, tag, gear=True)


def render(work, device):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene, camera, backdrop, lamps = studio()
    if device != "CPU":
        config = bpy.context.preferences.addons["cycles"].preferences
        config.compute_device_type = device
        devices = config.get_devices_for_type(device)
        for entry in devices:
            entry.use = entry.type == device
        if any(d.use for d in devices):
            scene.cycles.device = "GPU"
    scene.cycles.transparent_max_bounces = 64
    scene.cycles.max_bounces = 5
    scene.cycles.diffuse_bounces = 2
    scene.cycles.adaptive_threshold = 0.015
    scene.cycles.adaptive_min_samples = 8
    scene.render.filter_size = 1.1
    scene.view_settings.exposure = -0.68
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.96, 0.98, 1.0, 1)
    # Neutral reference illuminants. Use the same white balance on every outfit.
    paper = backdrop.active_material.node_tree.nodes["Principled BSDF"]
    paper.inputs["Base Color"].default_value = (0.132, 0.153, 0.172, 1)
    for light, _, _ in lamps:
        light.data.color = (1, 1, 1)
        light.data.energy *= {"Rim": 1.28, "Fill": 0.86}.get(light.name, 1.0)
    active, materials = {}, {}
    for frame in json.loads((work / "shots.json").read_text()):
        files = frame["objects"]
        for key in list(active):
            if key not in files or active[key][0] != files[key]:
                _, obj = active.pop(key)
                mesh = obj.data
                bpy.data.objects.remove(obj, do_unlink=True)
                bpy.data.meshes.remove(mesh)
        for key, (source, tag) in files.items():
            if key in active:
                continue
            cache_key = (frame["base"] if tag in ("body", "head") else "", tag)
            if cache_key not in materials:
                materials[cache_key] = material(work, frame, tag)
            with np.load(work / source) as data:
                obj = create(key, data, materials[cache_key])
            active[key] = (files[key], obj)
        target = Vector(zup(frame["target"]))
        rotation = Quaternion((0, 0, 1), math.radians(frame["yaw"]))
        backdrop.rotation_euler.z = math.radians(frame["yaw"])
        # Look up past the floor for the underside diagnostic. Keep the
        # floor in the light transport and aim the bounce under the hem.
        underside = frame.get("underHem", False)
        backdrop.visible_camera = not underside
        for light, at, aim in lamps:
            if light.name == "Bounce":
                light.data.energy = 52 if underside else 24
                if underside:
                    at, aim = Vector((0.62, -1.72, 0.15)), Vector((0, 0, 0.69))
            light.location = rotation @ at
            light.rotation_euler = (rotation @ (aim - at)).to_track_quat("-Z", "Y").to_euler()
        # A wide running stride can put the bottom orthographic rays
        # below the floor. Back up along the same axis, preserving scale
        # and framing, until all of those rays start above the sweep.
        pitch = math.radians(frame["pitch"])
        distance = 3.3
        if pitch > 0:
            low = target.z - frame["span"] * math.cos(pitch) / 2
            distance = max(distance, (0.05 - low) / math.tan(pitch))
        camera.location = target + rotation @ Vector((0, -distance, distance * math.tan(pitch)))
        camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()
        camera.data.ortho_scale = frame["span"]
        scene.cycles.samples = frame["samples"]
        scene.render.resolution_x, scene.render.resolution_y = frame["size"]
        scene.render.filepath = str(work / "frames" / (frame["id"] + ".png"))
        bpy.context.view_layer.update()
        print("Cycles", frame["id"], scene.cycles.device, flush=True)
        bpy.ops.render.render(write_still=True)
        project(work, frame, camera)


if __name__ == "__main__":
    render(Path(sys.argv[-2]), sys.argv[-1])
