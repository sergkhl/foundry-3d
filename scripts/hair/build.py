"""Build or verify the six canonical grooms using the local offline toolchain."""

import argparse
import hashlib
import json
import struct
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np
from avatar_rig_kit import _tooling as tools
from avatar_rig_kit import sync_shared_assets as sync
from avatar_rig_kit._tooling import require
from avatar_rig_kit.asset_library import assert_public_catalog, verify_catalog
from avatar_rig_kit.hair_card_gen.atlas_baker import GROOM_MAPS, HAIR_CUTOFF, encode_groom_atlas
from avatar_rig_kit.hair_card_gen.build import BUDGETS
from avatar_rig_kit.hair_card_gen.pack import pack_style
from avatar_rig_kit.hair_card_gen.styles import STYLES

HERE = Path(__file__).resolve().parent
LIBRARY = tools.FOUNDRY_ROOT / "assets-library"
ASSET_ID = "protagonist-hair"
DELIVERY = LIBRARY / "wearables" / ASSET_ID
STAGES = ("atlas", "encode", "guides", "pack", "verify")
sys.path.insert(0, str(HERE.parent / "protagonist"))


def verify_atlas(folder):
    result = {}
    for name, (w, h) in GROOM_MAPS.items():
        path = folder / f"{name}.ktx2"
        tools.ktx_validate(path)
        data = path.read_bytes()
        (dfd,) = struct.unpack_from("<I", data, 48)
        color = name == "hair_albedo"
        require(
            struct.unpack_from("<9I", data, 12) == (0, 1, w, h, 0, 0, 1, w.bit_length(), 2),
            f"Invalid KTX2 header for {name}",
        )
        require(
            data[dfd + 12 : dfd + 16] == bytes((166, int(color), 1 + int(color), 0))
            and data[dfd + 31] == (3 if color else 0),
            f"Invalid LDR UASTC descriptor for {name}",
        )
        result[name] = {"width": w, "height": h, "fileBytes": len(data)}
        pixels = np.frombuffer(tools.ktx_extract_raw_level(path, 0), np.uint8).reshape(h, w, 4)
        if color:
            lanes = (pixels[:, :, 3] >= HAIR_CUTOFF * 255).reshape(h, 6, -1).mean(axis=(0, 2))
            require(
                np.all(np.diff(lanes) < 0) and 0.60 < lanes[0] < 0.94 and 0.01 < lanes[-1] < 0.14,
                "Expected six graded strand lanes without an opaque backing",
            )
            result[name]["laneCoverage"] = lanes.round(5).tolist()
            for level in range(1, 7):
                alpha = np.frombuffer(tools.ktx_extract_raw_level(path, level), np.uint8)[3::4]
                require(
                    abs((alpha >= 255 * HAIR_CUTOFF).mean() - lanes.mean()) < 0.015,
                    f"Alpha coverage lost in mip {level}",
                )
        elif name == "hair_flow":
            flow = pixels[:, :, :2].astype(float) / 127.5 - 1
            require(flow[:, :, 1].mean() > 0.85 and flow[:, :, 0].std() > 0.03, "Missing root-to-tip flow")
        else:
            spread = pixels[:, :, :3].std(axis=(0, 1))
            require(spread.min() >= 20, "Missing relief, ambient visibility or strand ID")
            result[name]["stdRGB"] = spread.round(3).tolist()
    return result


def entry_for(folder):
    plan = sync._Promotion()
    sync.register_hair(plan, folder)
    entry = plan.entries[ASSET_ID]
    # This release is authored locally. An external source revision would
    # misidentify the provenance of the generated hair and strand passes.
    entry["metadata"].pop("sourceRevision", None)
    return entry


def verify_face(catalog, work):
    import realism

    report = realism.verify_maps(LIBRARY / realism.SHARED)
    for key in realism.BASES:
        entry = catalog["assets"][key]
        folder = LIBRARY / "bases" / key
        require(entry == json.loads((folder / "manifest.json").read_text()), f"Stale manifest for {key}")
        tints = [item for item in entry["files"] if item["role"] == "head_tint_ktx2"]
        require(sorted(t["tier"] for t in tints) == ["desktop", "mobile"], f"Missing head tint on {key}")
        for item in tints:
            pixels = np.frombuffer(tools.ktx_extract_raw_level(LIBRARY / item["path"], 0), np.uint8)
            require(len(pixels) and not pixels[3::4].any(), f"Invalid head tint alpha on {key}")
        before = json.dumps(entry, sort_keys=True)
        realism.attach(entry, LIBRARY / realism.SHARED)
        require(
            json.dumps(entry, sort_keys=True) == before, f"Incorrect face map digest or metadata for {key}"
        )
    resident = realism.resident_decal(LIBRARY / realism.SHARED / "head_cosmetic_decal.ktx2")
    (work / "head_cosmetic_decal_resident.ktx2").write_bytes(resident)
    return report


def verify(work, folder, *, sweep=False):
    start = perf_counter()
    require(folder.is_dir(), f"Missing hair delivery {folder}")
    with ThreadPoolExecutor(max_workers=2) as pool:
        geom = pool.submit(
            tools.run_blender_script,
            HERE / "native.py",
            ["sweep" if sweep else "verify", LIBRARY, work, folder],
            offline=True,
        )
        atlas = pool.submit(verify_atlas, folder)
        catalog = json.loads((LIBRARY / "catalog.json").read_text())
        entry = entry_for(folder)
        if folder == DELIVERY:
            require(catalog["assets"][ASSET_ID] == entry, "Stale catalog records")
            require(json.loads((folder / "manifest.json").read_text()) == entry, "Stale hair manifest")
            audit = verify_catalog(LIBRARY, include_optional=True)
            require(audit["ok"] and not audit["skippedOptionalFiles"], f"Catalog SHA-256: {audit['issues']}")
        face = verify_face(catalog, work)
        retired = "scalp" + "_groom"
        pkg = tools.FOUNDRY_ROOT / "python/avatar_rig_kit"
        require(not (pkg / "avatar_rig_kit/hair_card_gen" / (retired + ".py")).exists(), "Duplicate groom")
        for root in (tools.FOUNDRY_ROOT / "python", HERE.parent):
            for path in root.rglob("*.py"):
                require(retired.encode() not in path.read_bytes(), f"Retired groom reference in {path.name}")
        geom.result()
        report = {
            "hair": json.loads((work / "grooms.json").read_text()),
            "atlas": atlas.result(),
            "face": face,
        }
        if folder == DELIVERY:
            report["catalog"] = {key: audit[key] for key in ("ok", "checkedFiles", "skippedOptionalFiles")}
    tools.write_json(work / "wave2_metrics.json", report)
    print(
        f"Verified {len(report['hair'])} GLBs, 3 atlas images and 3 face maps in {perf_counter() - start:.3f} s"
    )
    return entry


def install(work, entry):
    from library import copy_checked

    target = LIBRARY / "catalog.json"
    snapshot = target.read_bytes()
    catalog = json.loads(snapshot)
    if entry != catalog["assets"].get(ASSET_ID):
        catalog["assets"][ASSET_ID] = entry
        catalog["updatedAt"] = datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    assert_public_catalog(catalog)
    for record in entry["files"]:
        path = LIBRARY / record["path"]
        source = work / "hair" / path.name
        require(hashlib.sha256(source.read_bytes()).hexdigest() == record["sha256"], "Staged file changed")
        copy_checked(source, path)
    tools.write_json(work / "manifest.json", entry)
    tools.write_json(work / "catalog.json", catalog)
    require(target.read_bytes() == snapshot, "Catalog changed during hair installation")
    copy_checked(work / "manifest.json", DELIVERY / "manifest.json")
    copy_checked(work / "catalog.json", target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, help="Retain Cycles passes, guides.blend and decoded metrics")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    parser.add_argument("--install", action="store_true", help="Verify and promote the entire staged release")
    parser.add_argument("--check", action="store_true", help="Verify the installed library only")
    parser.add_argument("--sweep", action="store_true", help="Additionally check intermediate tuck weights")
    args = parser.parse_args()
    if args.check and args.install:
        parser.error("Select --check or --install")
    if not args.work and not (args.check or args.install):
        parser.error("Provide --work to retain a staged build")
    with tempfile.TemporaryDirectory() as temp:
        work = (args.work or Path(temp)).resolve()
        if work.is_relative_to(LIBRARY):
            parser.error("Stage the build outside the runtime library")
        work.mkdir(parents=True, exist_ok=True)
        if args.check:
            verify(work, DELIVERY, sweep=args.sweep)
            return
        folder = work / "hair"
        folder.mkdir(exist_ok=True)
        for stage in STAGES:
            if stage not in args.stages and not (stage == "verify" and args.install):
                continue
            if stage in ("atlas", "guides"):
                tools.run_blender_script(HERE / "native.py", [stage, LIBRARY, work], offline=True)
            elif stage == "encode":
                encode_groom_atlas(work / "atlas", folder)
            elif stage == "pack":
                for style in STYLES:
                    for tier in BUDGETS:
                        pack_style(work, style, tier)
            elif stage == "verify":
                entry = verify(work, folder, sweep=args.sweep)
                if args.install:
                    install(work, entry)


if __name__ == "__main__":
    main()
