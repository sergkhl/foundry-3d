"""Cycles study of each finished harness on a read-only waist form."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "protagonist"))

from belt_harness import silhouette
from build_field_belt import FITS, select_fit, zup
from patterns import Form
from studio import studio

VIEWS = (("front", 0, 6), ("oblique", -48, 11), ("side", 90, 7), ("rear", 180, 7))


def mannequin(b):
    """Dress form only. Do not save the studio or these fit gauges."""
    mat = bpy.data.materials.new("Graphite canvas")
    tree = mat.node_tree
    inputs = tree.nodes["Principled BSDF"].inputs
    inputs["Base Color"].default_value = (0.028, 0.036, 0.051, 1)
    inputs["Roughness"].default_value = 0.87
    inputs["Sheen Weight"].default_value = 0.17
    tex = tree.nodes.new("ShaderNodeTexCoord")
    fibres = tree.nodes.new("ShaderNodeTexNoise")
    fibres.inputs["Scale"].default_value = 1380.0
    tree.links.new(tex.outputs["Object"], fibres.inputs["Vector"])
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.42
    bump.inputs["Distance"].default_value = 0.00023
    tree.links.new(fibres.outputs["Fac"], bump.inputs["Height"])
    tree.links.new(bump.outputs[0], inputs["Normal"])
    # Continue the silhouette at its open top to make a neutral, seamless
    # dress form. Neither guide nor reference is included in the asset.
    v, f = silhouette(b)
    edges = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    edge, count = np.unique(edges, axis=0, return_counts=True)
    rim = np.unique(edge[count == 1])
    rim = rim[v[rim, 1] > b.hip]
    order = np.arctan2(v[rim, 0], v[rim, 2])
    rim = rim[np.argsort(order)]
    profile = v[rim]
    for lift, scale in (
        (12, 0.974),
        (36, 0.929),
        (58, 0.904),
        (82, 0.898),
        (108, 0.91),
        (156, 0.963),
        (220, 1.09),
        (285, 1.16),
    ):
        nxt = np.arange(len(v), len(v) + len(rim))
        v = np.vstack([v, profile * [scale, 1.0, scale] + [0, lift, 0]])
        f = np.vstack([f, np.c_[rim, np.roll(rim, -1), nxt], np.c_[nxt, np.roll(rim, -1), np.roll(nxt, -1)]])
        rim = nxt
    mesh = bpy.data.meshes.new("Fitting form")
    mesh.from_pydata(zup(v).tolist(), [], f.tolist())
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", np.ones(len(f), dtype=bool))
    mesh.materials.append(mat)
    obj = bpy.data.objects.new("Waist", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def views(b):
    for name, yaw, pitch in VIEWS:
        yield (
            name,
            yaw,
            pitch,
            Vector((-0.018 if yaw in (0, 180) else 0, 0, b.hip * 0.001 - 0.084)),
            b.pick(0.422, 0.403),
        )
    if b.fem:
        return
    # Four unclipped hardware studies, with lighting relative to the camera.
    for name, yaw, pitch, point, height in (
        ("clasp", -18, 11, (-0.027, -0.138, 0.004), 0.121),
        ("strap", 4, 11, (0.006, -0.119, -0.102), 0.174),
        ("vials", 32, 13, (0.125, -0.130, -0.012), 0.130),
        ("pouch", -71, 12, (-0.244, -0.018, -0.089), 0.187),
    ):
        yield name, yaw, pitch, Vector(point) + Vector((0, 0, b.hip * 0.001)), height


def render(directory, samples, width):
    directory.mkdir(parents=True, exist_ok=True)
    scene, camera, backdrop, lamps = studio()
    scene.render.filter_size = 1.12
    scene.cycles.samples = samples
    scene.cycles.adaptive_min_samples = min(samples, 12)
    scene.cycles.adaptive_threshold = 0.012
    scene.view_settings.exposure = -0.60
    scene.render.resolution_x = width
    scene.render.resolution_y = round(width * 0.71)
    paper = backdrop.active_material.node_tree.nodes["Principled BSDF"]
    paper.inputs["Base Color"].default_value = (0.132, 0.153, 0.172, 1)
    for lamp, _, _ in lamps:
        lamp.data.color = (1.0, 0.977, 0.955) if lamp.name == "Key" else (0.947, 0.971, 1.0)
        lamp.data.energy *= {"Rim": 1.35, "Fill": 0.9}.get(lamp.name, 1.0)
        if lamp.name == "Catchlight":
            lamp.data.shape = "RECTANGLE"
            lamp.data.size = 0.3
            lamp.data.size_y = 1.27
    for base in FITS:
        select_fit(base)
        b = Form(base, "desktop")
        ref = mannequin(b)
        for name, yaw, pitch, target, height in views(b):
            rotation = Quaternion((0, 0, 1), math.radians(yaw))
            backdrop.rotation_euler.z = math.radians(yaw)
            for lamp, p, aim in lamps:
                lamp.location = rotation @ p
                lamp.rotation_euler = (rotation @ (aim - p)).to_track_quat("-Z", "Y").to_euler()
            camera.location = target + rotation @ Vector((0, -3.3, 3.3 * math.tan(math.radians(pitch))))
            camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()
            camera.data.ortho_scale = height
            path = directory / f"belt_{base}_{name}.png"
            scene.render.filepath = str(path)
            bpy.context.view_layer.update()
            print("Cycles", path.stem, flush=True)
            bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(ref, do_unlink=True)
