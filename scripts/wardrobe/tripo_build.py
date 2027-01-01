"""Rebuild only the mirrored boots and the field trousers with harness.

Run from the root with the project Python environment. For example,

    uv run python scripts/wardrobe/tripo_build.py --work STAGE --qa REPORTS

Append --install to copy the two verified entries from the staging tree.
The reference mount export must match the packed sculpt and tint mask.
The Metal bake runs in Blender 5.3 and is never silently sent to the CPU.
The local KTX, Meshopt and compiled cloth tools are the normal repository
packaging and diagnostic dependencies. No remote generation is used.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from avatar_rig_kit import _tooling as tools
from avatar_rig_kit.asset_library import compute_sha256
from delivery import pack
from patterns import BASES, GARMENTS, LIB, SOURCE, TIERS, Form, stem
from probe import probe
from tripo_maps import export
from wardrobe import dump, install, make_entry

HERE = Path(__file__).resolve().parent
ITEMS = ("boots", "field-pants")
FITS = list(product(BASES[:2], TIERS))
BUILD = (
    "capture",
    "bake",
    "draft",
    "project",
    "maps",
    "source",
    "pack",
    "sidecars",
    "manifest",
    "trace",
    "check",
)


def worker(name, *args):
    tools.run_blender_script(HERE / (name + ".py"), args, threads=3, offline=True)


def describe(work):
    sources = json.loads((work / "capture/sources.json").read_text())
    out = {}
    for key in ITEMS:
        e = make_entry(work, key)
        e["version"] = "1.1.0"
        e["description"] = (
            "Mirrored leather ranger boots with twin side buckles, instep straps and lugged soles."
            if key == "boots"
            else "Tapered utility trousers with knee folds, compass belt, two sample canisters, sling and satchel."
        )
        e["source"] = "Foundry 3D / Tripo PBR / Blender 5.3 / Data Transfer"
        md = e["metadata"]
        md["construction"] = {
            "surface": sources[key],
            "skinTransfer": "POLYINTERP_NEAREST",
            "albedo": "ETC1S" if key == "field-pants" else "UASTC",
            "maps": {"normal": "UASTC", "orm": "UASTC", "tint": "UASTC"},
            "ao": "Cycles",
            "atlas": {"desktop": 1024, "mobile": 512},
        }
        if key == "field-pants":
            md["construction"]["harness"] = sources["belt"]
            for base, tier in FITS:
                filename = stem(key, base, tier) + "_" + GARMENTS[key][1] + ".npz"
                with np.load(work / "drafts" / filename) as mesh:
                    count = int(np.count_nonzero(~np.isin(mesh["tiles"], ["seat", "leg"])))
                md["fitFiles"]["protagonist-" + base][tier]["harnessTriangles"] = count
        dump(work / "wearables" / e["id"] / "manifest.json", e)
        out[e["id"]] = e
    return out


def make_package(work, slot):
    base, tier = slot
    form = Form(base, tier)
    for key in ITEMS:
        out = work / "wearables" / ("explorer-" + key)
        out.mkdir(exist_ok=True, parents=True)
        pack(work, form, key, out / (stem(key, base, tier) + ".glb"))


def validate_staging(work, entries):
    for key, entry in entries.items():
        folder = work / "wearables" / key
        tools.require(entry["id"] == key and len(entry["files"]) == 14, "Unexpected field inventory")
        for f in entry["files"]:
            path = work / f["path"]
            tools.require(path.resolve().parent == folder.resolve(), "Payload outside selected garment")
            tools.require(compute_sha256(path) == f["sha256"], "Staged payload changed")
        expected = {
            stem(key.removeprefix("explorer-"), base, "desktop").removesuffix("_desktop") + ".blend"
            for base in BASES[:2]
        }
        staged = {f.name for f in (work / "sources" / key).glob("*.blend")}
        tools.require(expected == staged, "Unexpected editable inventory")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--mounts", type=Path, default=SOURCE / "explorer-field-pants/belt_mounts.json")
    parser.add_argument("--qa", type=Path)
    parser.add_argument("--steps", nargs="+", choices=(*BUILD, "library"), default=BUILD)
    parser.add_argument("--install", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    work = args.work.resolve()
    report = args.qa.resolve() if args.qa else work / "qa"
    for path in (work, report):
        tools.require(
            not any(path.is_relative_to(root.resolve()) for root in (LIB, SOURCE)),
            "Use a separate staging directory",
        )
        path.mkdir(exist_ok=True, parents=True)
    (report / "checks").mkdir(exist_ok=True)

    def parallel(fn, items):
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            list(executor.map(fn, items))

    def check(stage):
        parallel(lambda pair: worker("tripo_check", work, report, stage, *pair), FITS)

    for step in args.steps:
        print("Field set", step, flush=True)
        if step == "capture":
            worker("tripo_capture", work, step, args.mounts.resolve())
        elif step == "bake":
            worker("tripo_capture", work, step)
        elif step in ("draft", "source", "sidecars"):
            worker("tripo_fit", work, step, "boots")
            # The final sling fit also bakes the matching harness cage.
            worker("sling_fit", work, step)
            if step == "source":
                worker("source_check", work / "sources", *ITEMS)
        elif step == "project":
            for tier in TIERS:
                worker("tripo_project", work, tier)
        elif step == "maps":
            parallel(lambda pair: export(work, *pair), product(ITEMS, TIERS))
        elif step == "pack":
            parallel(lambda pair: make_package(work, pair), FITS)
        elif step == "manifest":
            describe(work)
        elif step == "trace":
            probe(report / "checks", LIB / "wearables")
        elif step in ("check", "library"):
            check("stage" if step == "check" else "library")
    if args.install:
        entries = {}
        for item in ITEMS:
            key = "explorer-" + item
            entries[key] = json.loads((work / "wearables" / key / "manifest.json").read_text())
        validate_staging(work, entries)
        if "check" not in args.steps or args.steps[-1] != "check":
            check("stage")
        install(work, entries)


if __name__ == "__main__":
    main()
