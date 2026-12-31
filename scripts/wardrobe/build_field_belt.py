"""Author or reopen the standalone, two-fit explorer field belt in Blender 5.3.

Run from the repository root in background mode with --factory-startup,
--offline-mode and --python-exit-code 1. The default operation writes just
the editable source. No library entry, runtime mesh or trouser is changed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python/avatar_rig_kit"))

import bpy
import numpy as np
from avatar_rig_kit._tooling import require
from belt_harness import CLASP, MAIN, POUCH, SAMPLES, SLING, Harness, silhouette
from belt_materials import ATLAS, DIM, DYES, materials, unwrap
from mathutils import Quaternion
from patterns import BASES, SOURCE, Form
from sweep import tree

FILE = SOURCE / "explorer_field_belt.blend"
GROUPS = (MAIN, CLASP, SLING, SAMPLES, POUCH)
FITS = BASES[:2]


def zup(points):
    return np.asarray(points)[..., [0, 2, 1]] * [0.001, -0.001, 0.001]


def yup(points):
    return np.asarray(points)[..., [0, 2, 1]] * [1000.0, 1000.0, -1000.0]


def collection(parent, name):
    c = bpy.data.collections.new(name)
    parent.children.link(c)
    return c


def fit_name(base):
    return "Explorer field harness | " + base.title()


def select_fit(base):
    layers = bpy.context.view_layer.layer_collection.children
    for key in FITS:
        layer = layers[fit_name(key)]
        if layer.exclude != (base != key):
            layer.exclude = base != key
        if base == key:
            for sub in layer.children:
                if sub.exclude:
                    sub.exclude = False
    bpy.context.view_layer.update()


def component(parent, group, part, mats, prefix):
    name = prefix + " | " + part.name
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    group.objects.link(obj)
    obj.parent = parent
    v = zup(part.vertices)
    origin = (v.min(0) + v.max(0)) * 0.5
    obj.location = origin - np.asarray(parent.location)
    f = np.concatenate([c.faces for c in part.charts])
    mesh.from_pydata((v - origin).tolist(), [], f.tolist())
    mesh.update()
    uv = np.concatenate([c.packed for c in part.charts])
    layer = mesh.uv_layers.new(name="UVMap")
    layer.data.foreach_set("uv", np.ascontiguousarray(uv, np.float32).ravel())
    finish = np.concatenate([c.finishes for c in part.charts])
    palette, index = np.unique(finish, return_inverse=True)
    for key in palette:
        mesh.materials.append(mats[key])
    mesh.polygons.foreach_set("material_index", np.ascontiguousarray(index, np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(f), dtype=bool))
    # Keep mechanical shells, rivets and stitches individually selectable.
    ids = np.concatenate(
        [np.full(sum(len(c.faces) for c in s.islands), i, np.int32) for i, s in enumerate(part.solids)]
    )
    mesh.attributes.new("component", "INT", "FACE").data.foreach_set("value", ids)
    obj["componentGroup"] = part.group
    obj["fit"] = parent["fit"]
    obj["dyeMap"] = ATLAS
    obj["mount"] = "hips" if part.group != SLING else "hips and leftUpperLeg"
    for m in mesh.materials:
        require(m["tintChannel"] in DYES, "Missing tint channel")
    if "through-eyelets" in part.name:
        obj["eyelets"] = 6
    if part.group == SAMPLES and "anodized shell" in part.name:
        obj["sampleCanister"] = True
    if part.group == POUCH and "Moulded" in part.name:
        obj["sidePouch"] = True
    return obj


def populate(base, mats):
    b = Form(base, "desktop")
    harness = Harness(b)
    scales = unwrap(harness.parts)
    top = collection(bpy.context.scene.collection, fit_name(base))
    prefix = base[0].upper()
    groups = {k: collection(top, prefix + " | " + k) for k in GROUPS}
    parent = bpy.data.objects.new("Explorer_Field_Belt_" + base.title(), None)
    top.objects.link(parent)
    parent.empty_display_type = "PLAIN_AXES"
    parent.empty_display_size = 0.047
    parent.location = zup(b.joint["hips"])
    parent["fit"] = b.asset
    parent["mount"] = "hips"
    parent["waistLengthMm"] = float(harness.waist.length)
    parent["crossStrapLengthMm"] = float(harness.diagonal.length)
    parent["uvPixelsPerMm"] = json.dumps(scales, sort_keys=True)
    parent["dyeWeights"] = json.dumps({k: v[0] for k, v in DYES.items()})
    for part in harness.parts:
        component(parent, groups[part.group], part, mats, prefix)
    print("Fitted", base, round(harness.waist.length, 2), "mm", len(harness.parts), "parts", flush=True)


def prepare_workspace():
    select_fit(FITS[0])
    scene = bpy.context.scene
    scene.name = "Field equipment | Explorer"
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.length_unit = "MILLIMETERS"
    scene["purpose"] = "Standalone source. Fit the mounting tabs after importing the final trousers."
    scene["fits"] = "Switch the enabled top-level collection to change waist fit. Use one at a time."
    scene["axes"] = "Z up. Front -Y. Wearer's left +X. Pivots coincide with the corresponding hips joint."
    scene["tint"] = "Edit Field harness | RGBA dye multipliers. Non-color channels are independent."
    scene["artwork"] = "Stitched cowhide, split compass, six punched eyelets, twin vials and right-hand case."
    bpy.ops.object.select_all(action="DESELECT")
    obj = next(o for o in bpy.context.view_layer.objects if "turned edge" in o.name)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type == "FILE_BROWSER" and space.params:
                    space.params.directory = b"/" * max(2, len(space.params.directory))
                    space.params.directory = b"//"
                if space.type == "VIEW_3D":
                    space.region_3d.view_location = (0, 0, 0.885)
                    space.region_3d.view_distance = 0.752
                    space.region_3d.view_perspective = "ORTHO"
                    space.region_3d.view_rotation = Quaternion((0, 0, 1), math.radians(-22)) @ Quaternion(
                        (1, 0, 0), math.radians(80)
                    )
                    space.overlay.show_overlays = False
                    space.overlay.show_floor = False
                    space.shading.color_type = "MATERIAL"
                    space.shading.light = "STUDIO"
                    space.shading.show_cavity = True
                    space.shading.cavity_type = "BOTH"


def build(target):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    mats = materials()
    for base in FITS:
        populate(base, mats)
    prepare_workspace()
    target.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(target), compress=True, relative_remap=False)


def read_stream(prop, attr, size, dtype):
    data = np.empty(len(prop) * size, dtype=dtype)
    prop.foreach_get(attr, data)
    return data.reshape(-1, size) if size != 1 else data


def audit(base):
    """Re-read topology, dye coverage, through holes and fit from saved data."""
    select_fit(base)
    b = Form(base, "desktop")
    body = tree(*silhouette(b))
    torso = tree(b.v * 1000.0, b.f)
    objs = [o for o in bpy.context.view_layer.objects if o.type == "MESH"]
    require({o["componentGroup"] for o in objs} == set(GROUPS), "Missing equipment group")
    root = bpy.data.objects["Explorer_Field_Belt_" + base.title()]
    np.testing.assert_allclose(np.array(root.location), zup(b.joint["hips"]), atol=1e-7)
    checks = {
        "objects": len(objs),
        "quads": 0,
        "nonQuads": 0,
        "nonManifoldEdges": 0,
        "invalidTintUVs": 0,
        "collapsedFaces": 0,
        "bodyIntersections": 0,
        "internalFolds": 0,
        "eyelets": 0,
        "canisters": 0,
        "pouches": 0,
    }
    coverage = dict.fromkeys(DYES, 0)
    for obj in objs:
        mesh = obj.data
        require(obj.parent == root and root["fit"] == b.asset == obj["fit"], "Incorrect fit")
        width = read_stream(mesh.polygons, "loop_total", 1, np.int32)
        checks["nonQuads"] += int((width != 4).sum())
        checks["quads"] += len(width)
        require((width == 4).all(), obj.name + " non-quad topology")
        f = read_stream(mesh.loops, "vertex_index", 1, np.int32).reshape(-1, 4)
        edge = np.stack((f, np.roll(f, 1, axis=1)), 2).reshape(-1, 2)
        # Repeated directed edges indicate inconsistent orientation.
        directed = np.unique(edge, axis=0)
        _, count = np.unique(np.sort(edge, axis=1), axis=0, return_counts=True)
        checks["nonManifoldEdges"] += int((count != 2).sum()) + (len(edge) - len(directed))
        v = read_stream(mesh.vertices, "co", 3, np.float32).astype(float)
        mat = np.array(obj.matrix_world)
        points = yup(v @ mat[:3, :3].T + mat[:3, 3])
        require(len(np.unique(f)) == len(v) and np.isfinite(points).all(), "Orphan or non-finite vertex")
        a, c, d, e = points[f].transpose(1, 0, 2)
        checks["collapsedFaces"] += int((np.linalg.norm(np.cross(d - a, e - c), axis=1) < 1.0e-6).sum())
        ids = read_stream(mesh.attributes["component"].data, "value", 1, np.int32)
        mesh.calc_loop_triangles()
        tris = read_stream(mesh.loop_triangles, "vertices", 3, np.int32)
        tri_id = ids[read_stream(mesh.loop_triangles, "polygon_index", 1, np.int32)]
        live = tree(points, tris)
        touch = len(live.overlap(body)) + len(live.overlap(torso))
        # Rivets deliberately seat in leather. Check folds within each
        # individual solid, plus all parts against the fit reference.
        folded = sum(
            1
            for i, j in live.overlap(live)
            if i < j and tri_id[i] == tri_id[j] and not set(tris[i]).intersection(tris[j])
        )
        if folded or touch:
            print(obj.name, "folds", folded, "fit contacts", touch, flush=True)
        checks["internalFolds"] += folded
        checks["bodyIntersections"] += touch
        uv = read_stream(mesh.uv_layers["UVMap"].data, "uv", 2, np.float32).astype(float).reshape(-1, 4, 2)
        slot = read_stream(mesh.polygons, "material_index", 1, np.int32)
        signed = (
            uv[:, :, 0] * np.roll(uv[:, :, 1], -1, axis=1) - uv[:, :, 1] * np.roll(uv[:, :, 0], -1, axis=1)
        ).sum(1)
        checks["invalidTintUVs"] += int(np.sum((signed <= 0) | ~np.isfinite(signed)))
        for i, material in enumerate(mesh.materials):
            key = material["tintChannel"]
            _, lo, hi = DYES[key]
            u = uv[slot == i] * DIM
            coverage[key] += len(u)
            valid = (u[:, :, 0] > lo) & (u[:, :, 0] < hi) & (u[:, :, 1] > 0) & (u[:, :, 1] < DIM)
            checks["invalidTintUVs"] += int((~valid).any(1).sum())
        if obj.get("eyelets"):
            # Genus measures true perforations even under the brass lip.
            genus = len(np.unique(ids)) - (len(v) - len(mesh.edges) + len(f)) // 2
            require(genus == obj["eyelets"] == 6, "Eyelet topology lost")
            checks["eyelets"] += int(genus)
        checks["canisters"] += int(obj.get("sampleCanister", False))
        checks["pouches"] += int(obj.get("sidePouch", False))
    checks["tintQuads"] = coverage
    checks["waistLengthMm"] = round(root["waistLengthMm"], 2)
    checks["crossStrapLengthMm"] = round(root["crossStrapLengthMm"], 2)
    print(base, checks, flush=True)
    require(min(coverage.values()) > 0, "Empty tint channel")
    require((checks["eyelets"], checks["canisters"], checks["pouches"]) == (6, 2, 1), "Missing equipment")
    return checks


def verify(target, output):
    bpy.ops.wm.open_mainfile(filepath=str(target), load_ui=False)
    atlas = bpy.data.images[ATLAS]
    require(atlas.packed_file and tuple(atlas.size) == (DIM, DIM), "Missing packed atlas")
    require(
        atlas.alpha_mode == "CHANNEL_PACKED" and atlas.colorspace_settings.name == "Non-Color",
        "Tint interpretation",
    )
    for i, (_, lo, hi) in enumerate(DYES.values()):
        start = 4 * ((lo + hi) // 2)
        np.testing.assert_allclose(atlas.pixels[start : start + 4], np.eye(4)[i], atol=1e-5)
    checks = {base: audit(base) for base in FITS}
    if output:
        output.write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n")
    for key in (
        "nonQuads",
        "nonManifoldEdges",
        "invalidTintUVs",
        "collapsedFaces",
        "bodyIntersections",
        "internalFolds",
    ):
        require(all(item[key] == 0 for item in checks.values()), "Field belt failed " + key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=FILE)
    parser.add_argument("--check", type=Path, help="Reopen an existing blend and write the audit JSON.")
    parser.add_argument("--render", type=Path, help="Render inspection frames from an existing blend.")
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--width", type=int, default=1080)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    if args.render:
        from belt_render import render

        bpy.ops.wm.open_mainfile(filepath=str(args.source.resolve()), load_ui=False)
        render(args.render, args.samples, args.width)
    else:
        if not args.check:
            build(args.source.resolve())
        verify(args.source.resolve(), args.check)


if __name__ == "__main__":
    main()
