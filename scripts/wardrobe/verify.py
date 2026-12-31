"""Offline wardrobe certification, with a hash-bound, fail-closed fast recheck."""

import argparse
import hashlib
import json
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from avatar_rig_kit import _tooling as tools
from avatar_rig_kit.armpit_qa import _ktx_rgba8
from avatar_rig_kit.asset_library import compute_sha256, verify_catalog
from avatar_rig_kit.hair_card_gen.styles import STYLES
from headgear import tint
from motion import CLIPS, frame_counts
from patterns import BASES, GARMENTS, GEAR, LIB, ROOT, SOURCE, TIERS, base_dir, fits, stem
from probe import probe

HERE = Path(__file__).resolve().parent
REPORT = "wave3_metrics.json"
RUNTIME = ROOT / "packages/avatar-face-runtime/dist"
KEYS = ["explorer-" + k for k in GARMENTS] + [*GEAR, "protagonist-hair"]
CASES = tuple(product(BASES, TIERS))
require = tools.require


def read(path):
    return json.loads(path.read_text())


def digest(paths, root):
    entries = {path.relative_to(root).as_posix(): compute_sha256(path) for path in sorted(set(paths))}
    return hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()


def inputs():
    """Include the actual binary streams, not just their claimed hashes."""
    paths = [LIB / "catalog.json", ROOT / "contracts/check-contracts.mjs", ROOT / "pnpm-lock.yaml"]
    assets = read(paths[0])["assets"]
    for k, entry in assets.items():
        paths.extend(LIB / r["path"] for r in entry["files"])
        if k in KEYS:
            paths.append(LIB / "wearables" / k / "manifest.json")
    for base in BASES:
        paths.extend(base_dir(base) / "clips" / (key + ".npz") for key in CLIPS)
    for item in GARMENTS:
        for base in fits(item):
            file = stem(item, base, "desktop").removesuffix("_desktop") + ".blend"
            paths.append(SOURCE / ("explorer-" + item) / file)
    paths.extend(SOURCE / key / (key.replace("-", "_") + ".blend") for key in GEAR)
    paths.extend(HERE.glob("*.py"))
    paths.extend(HERE.glob("*.mjs"))
    paths.extend(HERE.parent / "hair" / k for k in ("native.py", "feathered.py", "render.py"))
    paths.append(SOURCE / "explorer_field_belt.blend")
    paths.append(ROOT / "python/avatar_rig_kit/tests/test_wave3_wardrobe.py")
    paths += list((ROOT / "python/avatar_rig_kit/avatar_rig_kit").rglob("*.py"))
    paths += [
        RUNTIME / "avatarCustomizerEngine.js",
        RUNTIME / "vrmCoreSolver.js",
        *sorted((RUNTIME / "cloth").glob("*.js")),
    ]
    return digest(paths, ROOT)


def evidence(work):
    paths = [work / "cloth.json"]
    paths.extend(work / (base + suffix) for base in BASES[:2] for suffix in (".f32", ".f32.seek"))
    paths.extend(work / f"{base}_{tier}.json" for base, tier in CASES)
    paths.extend(work / f"hair_{base}_{tier}.json" for base, tier in CASES if base != "human")
    paths.append(work / "field_belt.json")
    return digest(paths, work)


def runtime_checks(data):
    for base in BASES[:2]:
        r = data[base]
        expected = frame_counts(base)
        require(r["clips"] == expected and sum(expected.values()) == r["frames"], base + " incomplete clips")
        require(r["frames"] >= 516 and min(expected.values()) > 0, "Truncated cloth run")
        require((r["particles"], r["hulls"], r["activeDraws"]) == (256, 10, 1), "Invalid panel")
        require((r["stretchEdges"], r["hinges"]) == (705, 645), "Cloth topology changed")
        require(r["invalid"] == r["pinnedHits"] == r["freeHits"] == 0, "Particle penetration or NaN")
        require(
            r["maxTetherResidualM"] <= 1e-5 and 0.35 < r["swingRad"] <= np.hypot(0.641, 0.017), "Cloth limits"
        )
        require(
            r["hullTriangleTests"] == 2 * r["frames"] * 450 * r["hulls"]
            and r["hullTriangleHits"] == 0
            and r["minClearanceM"] >= 0.032,
            "Panel crosses a collision hull or lacks clearance",
        )
        require(r["seeks"] == r["frames"] and r["settleSteps"] == 8, "Incomplete cloth seek checks")
        require(r["xpbdCpu"]["meanMs"] <= 1.2, "XPBD exceeded the 1.2 ms CPU budget")
        require(r["maxPinErrorM"] < 1e-6 and r["maxDisplacementM"] > 0.03, "Pin or motion failure")
        require(r["passes"] == 5, "Incomplete animation samples")
        require(
            max(r["cpu"]["meanMs"], r["wall"]["medianMs"], r["worstPoseMedianCpuMs"]) <= 1.2,
            f"{base} exceeded the 1.2 ms CPU budget: {r}",
        )


def audit_reports(work):
    cloth = read(work / "cloth.json")
    runtime_checks(cloth)
    depths, samples = Counter(), Counter()
    checks, hair, gaps, steps = {}, {}, {}, {}
    trailing = {}
    paths = ("spring", "xpbd", "seekSpring", "seekXpbd")
    for base, tier in CASES:
        r = read(work / f"{base}_{tier}.json")
        label = base + "/" + tier
        require(r["asset"] == "protagonist-" + base and r["tier"] == tier, label)
        require(r["frames"] == sum(frame_counts(base).values()), label + " incomplete motion sweep")
        require(not r["failures"] and not r["first"] and r["corners"] == 8, label)
        counts = r["samples"]
        if base != "human":
            frames = cloth[base]["frames"]
            for suffix in (".f32", ".f32.seek"):
                size = (work / (base + suffix)).stat().st_size
                require(r["frames"] == frames and size == 2 * frames * 256 * 3 * 4, "Missing motion frames")
            require(counts["corners"] == 8 * 4 * 7 and counts["gearCorners"] == 8 * 4 * 3, label)
            shape_frames = (frames + 2) * 3
            require(counts["xpbdCorners"] == 8 * 3, label + " missing posed drape corners")
            require(r["maxSeamOpeningMm"] <= 0.01, label + " separated yoke")
            gaps[label] = r["hemBehindHeelMm"]
            require(set(gaps[label]) == {"rest", *paths}, label + " missing hem measurements")
            trailing[label] = r["farthestHemBehindHeelMm"]
            require(set(trailing[label]) == set(gaps[label]), label + " missing trailing edge")
            steps[label] = r["maxHemStepMm"]
            require(
                set(steps[label]) == set(paths) and max(steps[label].values()) <= 180, label + " hem jump"
            )
            for path, (lo, hi) in gaps[label].items():
                near, far = trailing[label][path]
                require(
                    60 <= lo <= hi <= far <= 140 and lo <= near <= far, label + " hem outside heel envelope"
                )
            hair[label] = read(work / f"hair_{base}_{tier}.json")
            require(not hair[label]["intersections"], label + " hair contact with gear, hood or collar")
            counts_hair = hair[label]["checks"]
            require(counts_hair["minLinerHeightMm"] > 30, label + " free hair below liner")
            require(
                counts_hair["collarChecks"] == 2 * 3 * len(STYLES) * (frames + 1),
                label + " incomplete rigid collar sweep",
            )
            require(
                counts_hair["armourBuildChecks"] == 3 * counts_hair["collarChecks"],
                label + " incomplete hair check across shoulder and back plates",
            )
            for style in STYLES:
                for tuck in ("loose", "hatTuck", "goggleTuck"):
                    require(counts_hair[style + "/" + tuck] == frames + 1, label + " incomplete hair motion")
            for key, number in {
                "visibleBody": 7,
                "head": 7,
                "innerLeg": 2,
                "equipmentLayer": 2,
                "trouserLayer": 2,
                "bootLayer": 1,
                "inverted": 3,
                "armFolds": 3,
                "armRib": 3,
                "ribCrossings": 3,
                "craters": 3,
                "gearHead": 3,
                "gearBody": 3,
                "gearHood": 3,
                "gearCollar": 9,
                "hairHood": 6,
                "tuckHood": 12,
                "shellSelf": 4,
                "yokeLayer": 5,
                "panelLayer": 5,
            }.items():
                require(counts[key] == shape_frames * number, label + " missing " + key)
            for solver in paths:
                require(counts[solver + "Step"] == frames - len(cloth[base]["clips"]), solver + " continuity")
                for channel in ("Body", "Head", "NaN", "Seam", "Self"):
                    require(counts[solver + channel] == 3 * frames, label + " " + solver + channel)
                require(counts[solver + "Layer"] == 15 * frames, solver)
                require(counts[solver + "Hem"] == 3 * cloth[base]["clips"]["idle"], solver + " hem")
            require(counts["restSelf"] == counts["restSeam"] == counts["restHem"] == 6, label + " bind seam")
        else:
            require(counts["gearHead"] == (r["frames"] + 2) * 3 and counts["visibleBody"] > 200, label)
            require(counts["shellSelf"] == r["frames"] + 2, label + " incomplete jacket checks")
        require(all(g["minAltitudeRatio"] >= 0.01 for g in r["geometry"].values()), "Slivers")
        for key, value in r["maxCraterMm"].items():
            item = key.split("/")[0]
            require(value < 5, "Crater at " + label + " " + key)
            depths[item] = max(value, depths[item])
        samples.update(counts)
        checks[label] = {"frames": r["frames"], "cratersMm": r["maxCraterMm"], "failures": r["failures"]}
    belt = read(work / "field_belt.json")
    require(set(belt) == set(BASES[:2]), "Missing harness fit")
    for entry in belt.values():
        invalid = (
            "nonQuads",
            "nonManifoldEdges",
            "invalidTintUVs",
            "collapsedFaces",
            "bodyIntersections",
            "internalFolds",
        )
        require(all(entry[k] == 0 for k in invalid), "Field belt geometry")
        require((entry["eyelets"], entry["canisters"], entry["pouches"]) == (6, 2, 1), "Field belt hardware")
        counts = entry["tintQuads"]
        require(
            set(counts) == set("RGBA")
            and min(counts.values()) > 0
            and sum(counts.values()) == entry["quads"],
            "Field belt UV coverage",
        )
    return {
        "cloth": cloth,
        "maxCraterMm": dict(depths),
        "sampleCounts": dict(samples),
        "checks": checks,
        "hairGear": hair,
        "hemBehindHeelMm": gaps,
        "farthestHemBehindHeelMm": trailing,
        "maxHemStepMm": steps,
        "fieldBelt": belt,
    }


def delivery_report():
    status = verify_catalog(LIB, include_optional=True)
    require(status["ok"], str(status["issues"]))
    code = """
    import { readFileSync } from 'node:fs';
    import { validateWardrobeCatalog } from './contracts/check-contracts.mjs';
    const { assets } = JSON.parse(readFileSync('assets-library/catalog.json'));
    process.stdout.write(JSON.stringify(validateWardrobeCatalog(assets)));
    """
    totals = json.loads(subprocess.check_output(["node", "--input-type=module", "-e", code], cwd=ROOT))
    require(len(totals) == 12 and max(totals.values()) <= 15000, "Mobile outfits")
    entries = read(LIB / "catalog.json")["assets"]
    for k in KEYS:
        require(entries[k] == read(LIB / "wearables" / k / "manifest.json"), "Manifest mismatch " + k)
    details, soles, rigs, finishes = {}, {}, {}, {}
    for tier in TIERS:
        for base in BASES[:2]:
            asset = "protagonist-" + base
            for tag in ("boots", "ceramic-suit", "survey-cloak"):
                path = entries["explorer-" + tag]["metadata"]["fitFiles"][asset][tier]["glb"]
                doc = tools.read_glb(LIB / path)
                if tag in ("boots", "ceramic-suit"):
                    attrs, _, _ = tools.read_primitive(doc, GARMENTS[tag][1])
                    v = attrs["POSITION"]
                    bottoms = [v[v[:, 0] * side > 0, 1].min() for side in (-1, 1)]
                    soles[tag + "/" + base + "/" + tier] = [float(v) * 1000 for v in bottoms]
                    require(min(bottoms) >= 0 and max(bottoms) < 0.002, "Boot soles")
                else:
                    j = doc.data
                    spring = j["extensions"]["VRMC_springBone"]
                    a, f, _ = tools.read_primitive(doc, "Cloak_Panel")
                    rigs[base + "/" + tier] = {
                        "skinJoints": len(j["skins"][0]["joints"]),
                        "springNodes": sum(len(c["joints"]) for c in spring["springs"]),
                        "chains": len(spring["springs"]),
                        "colliders": len(spring["colliders"]),
                        "panelVertices": len(a["POSITION"]),
                        "panelTriangles": len(f),
                        "pins": int((a["TEXCOORD_0"][:, 1] >= 0.93).sum()),
                    }
        for asset, fit in entries["explorer-tech-jacket"]["metadata"]["fitFiles"].items():
            part = tools.read_glb(LIB / fit[tier]["glb"])
            mask = _ktx_rgba8((LIB / fit[tier]["tintMask"]).read_bytes())
            orm = _ktx_rgba8(tools.image_bytes(part, 2))
            a, f, _ = tools.read_primitive(part, GARMENTS["tech-jacket"][1])
            uv = a["TEXCOORD_0"][f].mean(1)
            x, y = np.floor(uv * len(orm)).astype(int).clip(0, len(orm) - 1).T
            navy, white = (float(np.median(orm[y, x, 1][mask[y, x, i] > 240]) / 255) for i in (0, 1))
            require(0.78 <= navy <= 0.84 and 0.35 <= white <= 0.42, "Jacket roughness")
            finishes[asset + "/" + tier] = {"navy": navy, "satin": white}
        for k in ("explorer-ceramic-suit", "explorer-helmet"):
            files = {f["role"]: LIB / f["path"] for f in entries[k]["files"] if f["tier"] == tier}
            mask = _ktx_rgba8(files["tint_ktx2"].read_bytes())
            plate = np.all(mask == [0, 255, 0, 0], axis=2)
            for role, path in files.items():
                if not role.endswith("_glb"):
                    continue
                pixels = _ktx_rgba8(tools.image_bytes(tools.read_glb(path), 0))
                grey = pixels[plate, :3].astype(int)
                rgb = tint(pixels, mask)[plate].astype(int)
                drift = int(np.abs(rgb[:, 0] - rgb[:, 2]).max())
                require(drift <= 12 and np.ptp(grey, axis=1).max() == 0, "Broadcast White drift")
                details[path.stem] = {
                    "pureGreenTexels": len(grey),
                    "albedo": grey.mean(0).tolist(),
                    "prelightRGB": rgb.mean(0).tolist(),
                    "maxRedBlueDelta": drift,
                    "maxAlbedoChannelDrift": int(np.ptp(grey, axis=1).max()),
                }
    return {
        "catalogFilesVerified": status["checkedFiles"],
        "mobileDressedTriangles": totals,
        "groundClearanceMm": soles,
        "rigs": rigs,
        "broadcastWhite": details,
        "jacketRoughness": finishes,
    }


def quick(output):
    work = output / "checks"
    report = read(output / REPORT)
    require(inputs() == report["inputsSHA256"], "Stale inputs. Run the complete check again.")
    require(evidence(work) == report["evidenceSHA256"], "Changed or incomplete check results")
    for k, v in audit_reports(work).items():
        require(report[k] == v, "Inconsistent result " + k)
    expected = report.pop("summarySHA256")
    require(expected == summary_hash(report), "Inconsistent delivery measurements")
    return report


def summary_hash(report):
    return hashlib.sha256(json.dumps(report, sort_keys=True, allow_nan=False).encode()).hexdigest()


def certify(output, jobs):
    work = output / "checks"
    work.mkdir(parents=True, exist_ok=True)
    before = inputs()
    report = delivery_report()
    runtime_checks(probe(work, LIB / "wearables"))
    tools.run_blender_script(
        HERE / "build_field_belt.py", ["--check", work / "field_belt.json"], threads=3, offline=True
    )

    def worker(pair):
        base, tier = pair
        tools.run_blender_script(
            HERE / "sweep.py", [work, LIB / "wearables", base, tier], threads=3, offline=True
        )
        if base != "human":
            tools.run_blender_script(
                HERE / "hair_clearance.py",
                [work, LIB / "wearables/protagonist-hair", base, tier],
                threads=2,
                offline=True,
            )

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(worker, CASES))
    require(before == inputs(), "Inputs changed during certification")
    report.update(audit_reports(work))
    report.update(inputsSHA256=before, evidenceSHA256=evidence(work))
    report["summarySHA256"] = summary_hash(report)
    tmp = output / (REPORT + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(output / REPORT)
    return quick(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--quick", action="store_true", help="Reject any changed inputs or incomplete evidence"
    )
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    start = time.perf_counter()
    output = args.output.resolve()
    report = quick(output) if args.quick else certify(output, args.jobs)
    print("Verified files", report["catalogFilesVerified"])
    print("Maximum dressed triangles", max(report["mobileDressedTriangles"].values()))
    print("Maximum crater depths in mm", report["maxCraterMm"])
    print("Elapsed seconds", round(time.perf_counter() - start, 3))


if __name__ == "__main__":
    main()
