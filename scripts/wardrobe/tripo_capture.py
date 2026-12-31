"""Read the two approved GLBs and the two original harness assemblies, offline.

The capture is in millimetres, Y up, +Z forward. The only Cycles backend
allowed for this job is Metal. Source UVs, including the packed belt dye
lanes, are sampled before the game charts are made.
"""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python/avatar_rig_kit"))

import bpy
import numpy as np
from avatar_rig_kit._tooling import image_bytes, read_glb, read_primitive, require
from belt_materials import ATLAS, FINISHES
from build_field_belt import FILE, read_stream, select_fit, yup
from patterns import BASES, ROOT, SOURCE
from tailor import mesh_object

sys.path.append(str(ROOT / "scripts/protagonist"))
from blender import uv_map


def metal(scene):
    config = bpy.context.preferences.addons["cycles"].preferences
    config.compute_device_type = "METAL"
    config.get_devices()
    for device in config.devices:
        device.use = device.type == "METAL"
    names = [d.name for d in config.devices if d.use and d.type == "METAL"]
    require(names, "No Metal device available. CPU fallback is disabled.")
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.cycles.seed = 21
    print("Cycles on Metal", names, flush=True)
    return names


def occlusion(path, data, distance):
    """Bake short-range hemisphere visibility in the original, unstacked UVs."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    devices = metal(scene)
    obj = mesh_object(path.stem, data["v"] / 1000, data["f"].tolist())
    uv_map(obj.data, data["uv"].reshape(-1, 2))
    obj.data.normals_split_custom_set_from_vertices((data["n"][:, [0, 2, 1]] * [1, -1, 1]).tolist())
    mat = bpy.data.materials.new("Visibility")
    obj.data.materials.append(mat)
    tree = mat.node_tree
    ao = tree.nodes.new("ShaderNodeAmbientOcclusion")
    ao.inputs["Distance"].default_value = distance
    ao.samples = 1
    emission = tree.nodes.new("ShaderNodeEmission")
    tree.links.new(ao.outputs["AO"], emission.inputs["Color"])
    tree.links.new(emission.outputs[0], tree.nodes["Material Output"].inputs["Surface"])
    target = tree.nodes.new("ShaderNodeTexImage")
    image = bpy.data.images.new("Local visibility", 2048, 2048, alpha=False, float_buffer=True)
    image.colorspace_settings.name = "Non-Color"
    target.image = image
    tree.nodes.active = target
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    print("Baking", path.name, "on", scene.cycles.device, flush=True)
    status = bpy.ops.object.bake(type="EMIT", margin=5, margin_type="EXTEND", use_clear=True)
    require(status == {"FINISHED"}, "Cycles AO bake failed")
    samples = np.empty(2048 * 2048 * 4, dtype=np.float32)
    image.pixels.foreach_get(samples)
    visibility = samples.reshape(2048, 2048, 4)[::-1, :, 0]
    require(np.isfinite(visibility).all() and np.ptp(visibility) > 0.3, "Empty Cycles bake")
    np.save(path, np.rint(255 * visibility.clip(0, 1)).astype(np.uint8))
    print("Baked", path.name, np.percentile(visibility, [25, 50, 75, 95]), flush=True)
    return {"backend": "METAL", "devices": devices, "samples": scene.cycles.samples, "distanceM": distance}


def tripo(folder, key):
    path = SOURCE / "tripo" / ("explorer_" + key.replace("-", "_") + "_pbr_source.glb")
    doc = read_glb(path)
    require(len(doc.data["meshes"]) == 1, "Expected a single source mesh")
    doc.data["meshes"][0]["name"] = key
    a, f, _ = read_primitive(doc, key)
    mat = doc.data["materials"][0]
    pbr = mat["pbrMetallicRoughness"]
    maps = {
        "base": pbr["baseColorTexture"],
        "normal": mat["normalTexture"],
        "rm": pbr["metallicRoughnessTexture"],
    }
    for tag, ref in maps.items():
        index = doc.data["textures"][ref["index"]]["source"]
        (folder / f"{key}-{tag}.img").write_bytes(image_bytes(doc, index))

    # Native +X becomes +Z. Preserve handedness. The sub-mm export
    # translation is a centring offset and the fitting guides are mesh-local.
    def forward(a):
        return a[:, [2, 1, 0]].astype(float) * [-1, 1, 1]

    v = forward(a["POSITION"]) * 1000
    n = forward(a["NORMAL"])
    count = len(np.unique(v, axis=0))
    require(count == {"boots": 3464, "field-pants": 5628}[key], "Unrecognized Tripo topology")
    data = {"v": v, "f": f.astype(np.int32), "n": n, "uv": a["TEXCOORD_0"][f]}
    np.savez(folder / (key + ".npz"), **data)
    return {"source": path.name, "sha256": digest(path), "vertices": count, "triangles": len(f)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def harness(folder, mounts):
    guide = json.loads(mounts.read_text())
    require(guide["sourceSHA256"] == digest(FILE), "The harness guides refer to another sculpt")
    bpy.ops.wm.open_mainfile(filepath=str(FILE), load_ui=False, use_scripts=False)
    pixels = bytes(bpy.data.images[ATLAS].packed_file.data)
    require(hashlib.sha256(pixels).hexdigest() == guide["tint"]["maskSHA256"], "Belt mask changed")
    if (mounts.parent / ATLAS).exists():
        require(pixels == (mounts.parent / ATLAS).read_bytes(), "External and packed belt weights differ")
    (folder / ATLAS).write_bytes(pixels)
    (folder / "mounts.json").write_bytes(mounts.read_bytes())
    record = {"source": FILE.name, "sha256": digest(FILE), "mountsSHA256": digest(mounts)}
    for base in BASES[:2]:
        select_fit(base)
        assembly = guide["fits"][base]
        objects = [bpy.data.objects[row["name"]] for row in assembly["objects"]]
        vs, ns, fs, uvs, tags, finish = [], [], [], [], [], []
        offset = 0
        for obj, row in zip(objects, assembly["objects"], strict=True):
            m = obj.data
            m.calc_loop_triangles()
            world = np.asarray(obj.matrix_world)
            v = read_stream(m.vertices, "co", 3, np.float32)
            n = read_stream(m.vertices, "normal", 3, np.float32)
            points = yup(v @ world[:3, :3].T + world[:3, 3]) - assembly["hipsWorldYUpMm"]
            np.testing.assert_allclose([points.min(0), points.max(0)], row["bounds"], atol=0.001)
            vs.append(points)
            ns.append(yup(n @ world[:3, :3].T) / 1000)
            fs.append(offset + read_stream(m.loop_triangles, "vertices", 3, np.int32))
            offset += len(v)
            uv = read_stream(m.uv_layers.active.data, "uv", 2, np.float32)
            uv[:, 1] = 1 - uv[:, 1]
            uvs.append(uv[read_stream(m.loop_triangles, "loops", 3, np.int32)])
            slots = read_stream(m.loop_triangles, "material_index", 1, np.int32)
            palette = np.array([list(FINISHES).index(mat.name.split(" | ")[-1]) for mat in m.materials])
            finish.append(palette[slots])
            tags.extend([obj.name[4:]] * len(slots))
        data = {
            "v": np.vstack(vs),
            "f": np.vstack(fs),
            "n": np.vstack(ns),
            "uv": np.vstack(uvs),
            "part": np.asarray(tags),
            "finish": np.concatenate(finish),
        }
        require(offset == assembly["checkedVertices"], "Incomplete harness source")
        np.savez(folder / f"belt-{base}.npz", **data)
        record[base] = {"vertices": offset, "quads": len(data["f"]) // 2, "objects": len(objects)}
    (folder / "finishes.json").write_text(json.dumps(FINISHES))
    return record


def capture(work, mounts):
    folder = work / "capture"
    folder.mkdir(exist_ok=True, parents=True)
    report = {k: tripo(folder, k) for k in ("boots", "field-pants")}
    report["belt"] = harness(folder, mounts)
    (folder / "sources.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


def bake(work):
    folder = work / "capture"
    results = {}
    for key, distance in [
        ("boots", 0.058),
        ("field-pants", 0.045),
        ("belt-masculine", 0.019),
        ("belt-feminine", 0.019),
    ]:
        with np.load(folder / (key + ".npz")) as data:
            results[key] = occlusion(folder / (key + "-ao.npy"), data, distance)
    (folder / "bakes.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    work, action, *args = sys.argv[sys.argv.index("--") + 1 :]
    if action == "capture":
        capture(Path(work), Path(args[0]))
    elif action == "bake":
        bake(Path(work))
    else:
        raise ValueError(action)
