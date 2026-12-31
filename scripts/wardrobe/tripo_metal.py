"""Render the wardrobe studio with a required Metal device and a render log."""

import importlib.util
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Quaternion, Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tripo_capture import metal


def render(work):
    # The Blender Cycles add-on already owns the module name "cycles".
    spec = importlib.util.spec_from_file_location("field_studio", HERE / "cycles.py")
    studio = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(studio)
    setup = studio.studio
    material = studio.material
    shots = json.loads((work / "shots.json").read_text())
    if not shots or any(frame["samples"] != 48 for frame in shots):
        raise ValueError("Expected 48 samples throughout")
    records = []

    def start():
        scene, camera, backdrop, lamps = setup()
        metal(scene)
        scene.cycles.use_auto_tile = True
        scene.cycles.tile_size = 1536
        scene.cycles.use_denoising = True
        scene.cycles.denoising_use_gpu = True
        prefs = bpy.context.preferences.addons["cycles"].preferences
        levels = prefs.bl_rna.properties["kernel_optimization_level"].enum_items
        if "OFF" in {level.identifier for level in levels}:
            prefs.kernel_optimization_level = "OFF"
        bpy.app.handlers.render_pre.append(check)
        return scene, camera, backdrop, lamps

    def check(scene, *_):
        cfg = bpy.context.preferences.addons["cycles"].preferences
        shot = shots[len(records)]
        # Move the existing face bounce down to shin height for the
        # isolated detail views. Keep the full figure studio unchanged.
        close = shot.get("group") in ("pair", "detail")
        scene.view_settings.exposure = -0.44 if close else -0.68
        light = scene.objects["Bounce"]
        light.data.size = 1.02 if shot.get("group") == "pair" else 0.56
        if close:
            turn = Quaternion((0, 0, 1), math.radians(shot["yaw"]))
            height = 0.89 if shot["group"] == "pair" else 0.53
            light.location = turn @ Vector((0.76, -1.61, height))
            aim = Vector((0, 0, 0.43))
            light.rotation_euler = (aim - light.location).to_track_quat("-Z", "Y").to_euler()
            light.data.energy = 17
        devices = [d.name for d in cfg.devices if d.use and d.type == "METAL"]
        valid = (
            devices
            and scene.cycles.device == "GPU"
            and cfg.compute_device_type == "METAL"
            and scene.cycles.use_denoising
            and scene.cycles.denoising_use_gpu
            and scene.cycles.samples == 48
            and not any(d.use and d.type == "CPU" for d in cfg.devices)
        )
        if not valid:
            raise RuntimeError("Metal device changed")
        records.append(
            {
                "shot": Path(scene.render.filepath).stem,
                "api": "METAL",
                "devices": devices,
                "renderDevice": scene.cycles.device,
                "samples": scene.cycles.samples,
                "denoise": scene.cycles.use_denoising,
                "gpuDenoise": scene.cycles.denoising_use_gpu,
                "tile": scene.cycles.tile_size,
            }
        )
        (work / "metal.json").write_text(json.dumps(records, indent=2) + "\n")

    def shade(folder, frame, tag):
        mat = material(folder, frame, tag)
        if tag in ("field-pants", "boots"):
            for node in mat.node_tree.nodes:
                if node.type == "NORMAL_MAP":
                    node.inputs["Strength"].default_value = 0.84
        return mat

    studio.studio = start
    studio.material = shade
    studio.render(work, "METAL")
    if [r["shot"] for r in records] != [f["id"] for f in shots]:
        raise RuntimeError("Incomplete Metal inspection")


if __name__ == "__main__":
    render(Path(sys.argv[-1]))
