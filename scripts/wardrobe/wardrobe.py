"""Local wardrobe build, staging and targeted catalog installation."""

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from avatar_rig_kit import _tooling as tools
from avatar_rig_kit._gltf import read_glb_chunks
from avatar_rig_kit.asset_library import compute_sha256, verify_catalog
from cloak import CLOTH
from delivery import pack
from finish import map_set
from headgear import head_fits, prepare_equipment, preview_maps
from patterns import (
    BASES,
    CHANNELS,
    DYES,
    GARMENTS,
    GEAR,
    LIB,
    PALETTE,
    SOURCE,
    TIERS,
    Form,
    fits,
    stem,
    tint_name,
)

HERE = Path(__file__).resolve().parent
DESCRIPTIONS = {
    "tshirt": "Unbranded heavyweight cotton crewneck with dropped shoulders and a relaxed, turned hem.",
    "field-pants": "Tapered field trousers with a cross-belt, sample canisters and articulated knees.",
    "boots": "Shin-high expedition boots with double buckles, toe guards and a lugged sole.",
    "survey-cloak": "Open-front survey cloak with a folded hood, shoulder insignia and one independent drape panel.",
    "ceramic-suit": "Articulated ceramic explorer armour with a ribbed pressure suit, a gold chest dart and steel fasteners.",
    "tech-jacket": "Refitted explorer jacket with shoulder panels, centre zip, dual pockets and bound cuffs.",
}


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def add(entry, work, path, role, tier):
    relative = path.relative_to(work).as_posix()
    entry["files"].append(
        {
            "role": role,
            "path": relative,
            "sha256": compute_sha256(path),
            "sizeBytes": path.stat().st_size,
            "tier": tier,
        }
    )
    return relative


def metadata(item):
    m = {
        "slot": GARMENTS[item][0] if item in GARMENTS else "headAccessory",
        "fits": {"hero_tripo_p2" if k == "human" else k: "protagonist-" + k for k in fits(item)},
    }
    if item in DYES:
        m.update(
            tintMode="garment-rgba",
            tintMaskRole="tint_ktx2",
            tintChannels=CHANNELS,
            defaultTints=dict(zip(CHANNELS.values(), ["#" + c for c in DYES[item]], strict=True)),
        )
    if item in ("ceramic-suit", "explorer-helmet"):
        m["broadcastWhite"] = {
            "ceramicChannel": "G",
            "neutralAlbedo": 240,
            "palette": dict(zip(CHANNELS.values(), ["#" + c for c in PALETTE], strict=True)),
        }
    if item == "survey-cloak":
        m["clothSim"] = CLOTH
    return m


def make_entry(work, item):
    rigid = item in GEAR
    key = item if rigid else "explorer-" + item
    folder = work / "wearables" / key
    old = LIB / "wearables" / key / "manifest.json"
    m = metadata(item)
    if rigid:
        entry = json.loads(old.read_text())
        if item == "forehead-goggles":
            entry["description"] = (
                "Brass survey goggles with a curved strap fitted over all six modular hairstyles."
            )
            m["foreheadOffsetM"] = [0, 0.008, 0.0015]
        entry["metadata"].update(m, headFits=head_fits())
        old_files = entry["files"]
        entry["files"] = []
        for f in old_files:
            add(entry, work, work / f["path"], f["role"], f["tier"])
    else:
        if item == "tech-jacket":
            m["fabricDeformation"] = json.loads(old.read_text())["metadata"]["fabricDeformation"]
        m.update(
            regionCount=32,
            bodyTopology="canonical-quad-v1",
            cageRecordBytes=20,
            cageMesh=GARMENTS[item][1],
            fitFiles={},
        )
        entry = {
            "id": key,
            "category": "wearable",
            "version": "1.0.0",
            "license": "CC-BY-4.0",
            "description": DESCRIPTIONS[item],
            "source": "Foundry 3D / Blender 5.3 / Data Transfer",
            "files": [],
            "metadata": m,
        }
        for tier in TIERS:
            mask = folder / tint_name(item, tier)
            shutil.copyfile(work / "maps" / item / tier / "tint.ktx2", mask)
            for base in fits(item):
                tag = stem(item, base, tier)
                prefix = "" if base == "human" else base + "_"
                path = folder / (tag + ".glb")
                data, _ = read_glb_chunks(path)
                tris = sum(
                    data["accessors"][p["indices"]]["count"] // 3
                    for mesh in data["meshes"]
                    for p in mesh["primitives"]
                )
                m["fitFiles"].setdefault("protagonist-" + base, {})[tier] = {
                    "glb": add(entry, work, path, "jacket_glb" if not prefix else prefix + "glb", tier),
                    "cage": add(entry, work, folder / (tag + ".cage.bin"), prefix + "cage_bin", tier),
                    "deleteGroup": add(
                        entry, work, folder / (tag + ".delete.json"), prefix + "delete_json", tier
                    ),
                    "tintMask": mask.relative_to(work).as_posix(),
                    "triangles": tris,
                }
            add(entry, work, mask, "tint_ktx2", tier)
    entry["version"] = "1.1.0" if rigid or item == "tech-jacket" else "1.0.0"
    dump(folder / "manifest.json", entry)
    return entry


def manifests(work, items, gear):
    entries = {}
    for item in (*items, *gear):
        e = make_entry(work, item)
        entries[e["id"]] = e
    return entries


def prepare(work, items, gear, *, jobs=3, keep_mobile_suit=False):
    """Build offline into an isolated staging tree. No catalog mutations here."""
    work.mkdir(exist_ok=True, parents=True)

    def worker(action, selection):
        args = [work, action, *selection]
        if keep_mobile_suit or action == "draft":
            args.append("--keep-mobile-suit")
        tools.run_blender_script(HERE / "atelier.py", args, threads=6, offline=True)

    if gear:
        for k in gear:
            prepare_equipment(work, k)
        worker("equipment", gear)
    if items:

        def maps(item):
            map_set(work, item, desktop_only=keep_mobile_suit and item == "ceramic-suit")

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(maps, items))
        if "ceramic-suit" in items:
            from ceramic_bake import composite

            worker("draft", ["ceramic-suit"])
            tools.run_blender_script(HERE / "ceramic_bake.py", [work], threads=5, offline=True)
            composite(work)
            if keep_mobile_suit:
                # Reuse the installed payloads for the combined manifest. The
                # installer skips identical files, including every mobile file.
                src = LIB / "wearables/explorer-ceramic-suit/manifest.json"
                for record in json.loads(src.read_text())["files"]:
                    if record["tier"] != "mobile":
                        continue
                    path = record["path"]
                    tools.require(compute_sha256(LIB / path) == record["sha256"], "Stale " + path)
                    copy_payload(LIB / path, work / path)
                    if record["role"] == "tint_ktx2":
                        copy_payload(LIB / path, work / "maps/ceramic-suit/mobile/tint.ktx2")
        preview_maps(work, items)
        worker("source", items)

        def encode(task):
            item, b = task
            if keep_mobile_suit and item == "ceramic-suit" and b.mobile:
                return
            out = work / "wearables" / ("explorer-" + item)
            out.mkdir(parents=True, exist_ok=True)
            pack(work, b, item, out / (stem(item, b.base, b.tier) + ".glb"))

        forms = [Form(base, tier) for base in BASES for tier in TIERS]
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(encode, [(k, b) for k in items for b in forms if b.base in fits(k)]))
        worker("bake", items)
    tools.run_blender_script(
        HERE / "source_check.py", [work / "sources", *items, *gear], threads=2, offline=True
    )
    return manifests(work, items, gear)


def copy_payload(src, dst):
    dst.parent.mkdir(exist_ok=True, parents=True)
    if not dst.exists() or compute_sha256(src) != compute_sha256(dst):
        shutil.copyfile(src, dst)


def install(work, entries):
    """Only replace selected garment records. Leave concurrently authored records intact."""
    for key, e in entries.items():
        for f in e["files"]:
            path = f["path"]
            tools.require(compute_sha256(work / path) == f["sha256"], f"Changed stage payload {path}")
        for f in e["files"]:
            copy_payload(work / f["path"], LIB / f["path"])
        path = Path("wearables") / key / "manifest.json"
        copy_payload(work / path, LIB / path)
        for src in (work / "sources" / key).glob("*.blend"):
            copy_payload(src, SOURCE / key / src.name)
    path = LIB / "catalog.json"
    catalog = json.loads(path.read_text())
    if any(catalog["assets"].get(k) != e for k, e in entries.items()):
        catalog["assets"].update(entries)
        catalog["updatedAt"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        dump(path, catalog)
    status = verify_catalog(LIB, include_optional=True)
    tools.require(status["ok"], str(status["issues"]))
    print("Verified catalog payloads", status["checkedFiles"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--items", nargs="+", choices=(*GARMENTS, *GEAR))
    parser.add_argument("--install", action="store_true")
    parser.add_argument(
        "--keep-mobile-suit", action="store_true", help="Only rebuild the desktop ceramic suit"
    )
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    chosen = args.items or [*GARMENTS, *GEAR]
    work = args.work.resolve()
    items = [k for k in chosen if k in GARMENTS]
    gear = [k for k in chosen if k in GEAR]
    entries = prepare(work, items, gear, jobs=args.jobs, keep_mobile_suit=args.keep_mobile_suit)
    if args.install:
        install(work, entries)


if __name__ == "__main__":
    main()
