"""Rebuild the protagonist family from the canonical local Blender source.

See README.md. Intermediate geometry and compiler reports stay in the
working directory. Installation is separate so verification can fail
without touching existing library files.
"""

import argparse
import json
import subprocess
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import anatomy
import fabric
import geometry
import hands
import head
import landmarks
import mobile
import motion
import numpy as np
import paint
import sculpts
from avatar_rig_kit._tooling import read_glb, read_primitive
from export import PACKER, ROOT, TIERS, json_file, pack, source_glb, tint

HERE = Path(__file__).resolve().parent
KINDS = ("masculine", "feminine", "human")
ACTIONS = ("idle", "walk", "run", "jump", "fall", "land", "idle_happy")
MESH_NAMES = {"desktop": ("Reduced", "ReducedHead"), "mobile": ("Mobile", "MobileHead")}
STAGES = ("extract", "clips", "cages", "lod", "maps", "pack", "traits", "source", "verify", "install")
START = ROOT / "assets-sources/bases/protagonist-human/protagonist_canonical_quad.blend"


def blender(script, *args, scene=None):
    cmd = ["blender", "-b", "--factory-startup", "-t", "4"]
    if scene:
        cmd.append(str(scene))
    cmd.extend(["--python-exit-code", "1", "-P", str(HERE / script), "--", *map(str, args)])
    subprocess.run(cmd, check=True)


def read_meshes(folder, names=("Desktop", "Head")):
    return tuple(anatomy.load(folder / (k + ".npz")) for k in names)


def check_cage(b, h):
    geometry.smooth_join(b, h)
    v = np.vstack((b["v"], h["v"]))
    f = np.vstack((anatomy.axes(b), anatomy.axes(h) + len(b["v"])))
    report = geometry.check_surface(v, f)
    if any(report[k] for k in ("slivers", "nonManifoldEdges", "duplicateDirectedEdges")):
        raise ValueError(report)


def clips(folder):
    figure = anatomy.Figure(folder.name)
    src = folder.parent / "original"
    r = figure.joints(src)
    if figure.legacy:
        # The released guide was calculated before Blender rounded the
        # pivot to float32. Preserve the original double precision bind.
        lm = json.loads((ROOT / "assets-library/bases/protagonist-human/landmarks.json").read_text())
        r["positions"][list(r["names"]).index("head")] = lm["joints"]["head"]
    b = figure.body(src, r)
    np.savez(folder / "rig.npz", **r)
    np.savez(folder / "Body.npz", **b)
    blender("blender.py", folder, "clips", *ACTIONS)
    motion.write_clips(folder / "clips", r, b, folder / "corrected")
    if figure.legacy:
        motion.preserve_actions(
            folder, ROOT / "assets-library/bases/protagonist-human/protagonist_hero_desktop.glb", r, b
        )


def cages(folder):
    # Rebuild both surfaces from the current contour tables. Body.npz
    # contains the earlier bake inputs and only supplies the sole cage.
    r = anatomy.load(folder / "rig.npz")
    figure = anatomy.Figure(folder.name)
    b = figure.body(folder.parent / "original", r)
    if not figure.legacy:
        fabric.shoulder_uv(b)
    h = head.sculpt(figure, r, folder.parent / "original")
    geometry.fair_neck(b, h)
    actions = sorted((folder / "corrected").glob("*.npz"))
    if {p.stem for p in actions} != set(ACTIONS):
        raise ValueError("Baking requires all seven actions")
    anatomy.balance_shoulders(b, r, actions)
    geometry.zones(b, h, shorts_ring=7 if figure.female else 10)
    anatomy.settle_surface(b, r, actions)
    check_cage(b, h)
    cap = landmarks.fit_cap(h, folder, folder / "Scalp.glb")
    if not figure.legacy:
        h["g_ScalpAnchor"] = np.isin(np.arange(len(h["v"])), cap.source_vertex_indices).astype(float)
    np.savez(folder / "Head.npz", **h)
    np.savez(folder / "Desktop.npz", **b)


def lod(folder):
    r = anatomy.load(folder / "rig.npz")
    cap = SimpleNamespace(**anatomy.load(folder / "Cap.npz"))
    actions = folder / "corrected"
    figure = anatomy.Figure(folder.name)
    variants = []
    if not figure.legacy:
        fields = sculpts.body_fields(figure, anatomy.load(folder / "Desktop.npz"))
        # The slim build brings the clavicle closer to the cervical
        # column. Solve the load against both build and age endpoints.
        variants = [
            build * fields["build"]["Body"] + age * fields["age"]["Body"]
            for build in (-1, 1)
            for age in (0, 1)
        ]
    for tier, (body_name, head_name) in MESH_NAMES.items():
        b, h = read_meshes(folder)
        if tier == "mobile":
            h = mobile.head_lod(h, cap)
            limit = 15000
        else:
            limit = 15000 + len(anatomy.axes(h))
        b = mobile.body_lod(b, h, r, actions, limit)
        shapes = [b["v"] + d[b["source"]] for d in variants]
        anatomy.settle_surface(b, r, sorted(actions.glob("*.npz")), shapes)
        check_cage(b, h)
        landmarks.check_cap(cap, h)
        motion.verify_motion(actions, r, b)
        np.savez(folder / (body_name + ".npz"), **b)
        np.savez(folder / (head_name + ".npz"), **h)


def maps(folder):
    figure = anatomy.Figure(folder.name)
    size = 2048
    paint.bake(folder / "paint", "Head", paint.paint_head, figure, size=size)
    binding = fabric.strap_field(folder, figure, size)
    painter = partial(fabric.paint_body, binding=binding)
    paint.bake(folder / "paint", "Body", painter, figure, size=size, finish=hands.paint_hands)


def runtime(folder):
    r = anatomy.load(folder / "rig.npz")
    for tier, names in MESH_NAMES.items():
        b, h = read_meshes(folder, names)
        sockets = landmarks.socket_points(r, b, h)
        raw = folder / (tier + "_raw.glb")
        source_glb(raw, folder.name, r, b, h, sockets, folder / "paint", tier)
        pack(raw, folder / (tier + ".glb"), tier, folder / ("packing_" + tier + ".json"))
        for name in ("Head", "Body"):
            tint(folder / "paint" / (name + "_Tint.png"), folder / (name + "_Tint_" + tier + ".ktx2"), tier)


def traits(folder):
    figure = anatomy.Figure(folder.name)
    r = anatomy.load(folder / "rig.npz")
    b, h = read_meshes(folder)
    fields = sculpts.sculpt_library(figure, r, b, h)
    for name in ("Body", "Head"):
        np.savez(folder / (name + "Fields.npz"), **{k: m[name] for k, m in fields.items() if name in m})
    counts = {}
    for tier in TIERS:
        doc = read_glb(folder / (tier + ".glb"))
        meshes = dict(zip(("Body", "Head"), read_meshes(folder, MESH_NAMES[tier]), strict=True))
        points = {name: read_primitive(doc, name)[0]["POSITION"] for name in meshes}
        counts[tier] = {key: len(array) for key, array in points.items()}
        sculpts.compile_basis(figure, tier, fields, meshes, points, folder / ("traits_" + tier + ".bin"))
    cap = SimpleNamespace(**anatomy.load(folder / "Cap.npz"))
    doc = landmarks.document(figure, r, b, h, cap, counts)
    if figure.legacy:
        landmarks.preserve_groom_grid(folder, doc, ROOT / "assets-library/bases/protagonist-human")
    json_file(folder / "landmarks.json", doc)
    json_file(folder / "sockets.json", landmarks.socket_points(r, b, h))
    json_file(folder / "regions.json", geometry.REGIONS)


def source(folder):
    blender("blender.py", folder, "source", folder / "source.blend")
    from compression import zstd

    content = zstd.decompress((folder / "source.blend").read_bytes())
    forbidden = (str(Path.home()).encode(), str(folder.parent).encode(), b".local/", b"/paint/")
    if any(token in content for token in forbidden):
        raise ValueError("Source contains workstation-specific data")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / ".local/protagonist")
    parser.add_argument("--bases", nargs="+", choices=KINDS, default=KINDS)
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES[:-1])
    options = parser.parse_args()
    work = options.work.resolve()
    work.mkdir(exist_ok=True, parents=True)
    if "pack" in options.stages and not PACKER.is_file():
        raise FileNotFoundError("Build the gltf-asset-pack CLI first")
    if "extract" in options.stages:
        blender("extract.py", work / "original", scene=START)
    tasks = {
        "clips": clips,
        "cages": cages,
        "lod": lod,
        "maps": maps,
        "pack": runtime,
        "traits": traits,
        "source": source,
    }
    for base in options.bases:
        folder = work / base
        folder.mkdir(exist_ok=True)
        for phase in options.stages:
            if phase in tasks:
                print(base, phase, flush=True)
                tasks[phase](folder)
    if "verify" in options.stages or "install" in options.stages:
        from verify import verify

        reports = {kind: verify(work / kind) for kind in options.bases}
        if "install" in options.stages:
            from library import install

            install(work, reports)


if __name__ == "__main__":
    main()
