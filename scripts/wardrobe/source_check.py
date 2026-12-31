"""Reopen every selected Blender file offline and inspect saved editing data."""

import json
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python/avatar_rig_kit"))
from avatar_rig_kit._tooling import require
from cloak import CLOTH
from patterns import GARMENTS, GEAR, fits, stem


def sources(folder, item):
    if item in GEAR:
        yield folder / item / (item.replace("-", "_") + ".blend")
    else:
        for base in fits(item):
            yield (
                folder
                / ("explorer-" + item)
                / (stem(item, base, "desktop").removesuffix("_desktop") + ".blend")
            )


def check(file, item):
    bpy.ops.wm.open_mainfile(filepath=str(file), load_ui=False)
    objects = bpy.context.scene.objects
    images = {i.name: i for i in bpy.data.images if i.source == "FILE"}
    expected = {"preview", "albedo", "nrm", "orm"}
    if item != "forehead-goggles":
        expected.add("tint")
    if item == "explorer-helmet":
        expected.update(("visor_hud", "helmet_puck_light"))
    for tag in expected:
        image = images[tag + ".png"]
        require(len(image.packed_files) == 1 and min(image.size) >= 128, "Incomplete packed " + tag)
        packed = image.packed_files[0]
        require(image.filepath == packed.filepath == "//" + tag + ".png", "Non-portable " + tag)
    for name in (
        ("Helmet_Shell", "Helmet_Visor")
        if item == "explorer-helmet"
        else (("Forehead_Goggles",) if item == "forehead-goggles" else (GARMENTS[item][1],))
    ):
        obj = objects[name]
        require(obj.data.uv_layers.active and obj.active_material, "Missing UVs or material")
        if item in GEAR:
            require(obj.parent.name == "Socket_Head", "Rigid socket lost")
        else:
            require(
                obj.parent.type == "ARMATURE" and obj.find_armature() and len(obj.vertex_groups) >= 64,
                "Lost bind",
            )
            require(
                objects["Body"].hide_render and any(len(f.vertices) == 4 for f in obj.data.polygons),
                "Source topology",
            )
    if item == "survey-cloak":
        obj = objects["Cloak_Panel"]
        require(obj["clothPanel"] and not objects["Cloak_Yoke"].get("clothPanel"), "Panel marker")
        require(len(obj.data.vertices) == 256 and len(obj.data.polygons) == 225, "Unwelded quad grid")
        require(
            "Collar_Pins" in obj.vertex_groups and "COLOR_0" in obj.data.color_attributes, "Missing pin map"
        )
        require(
            json.loads(obj["clothSim"]) == CLOTH and len(obj.find_armature().data.bones) == 76, "Drape chains"
        )
    print("Editable", file.name, flush=True)


if __name__ == "__main__":
    root, *selection = sys.argv[sys.argv.index("--") + 1 :]
    for key in selection or [*GARMENTS, *GEAR]:
        for path in sources(Path(root), key):
            check(path, key)
