"""Check head-local intersections on both binds after actual VRM spring motion."""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python/avatar_rig_kit"))

from avatar_rig_kit._tooling import read_glb, require
from avatar_rig_kit.cage_baker import CageProjector, read_cage_bin
from avatar_rig_kit.hair_card_gen.binding import bind_hair
from avatar_rig_kit.hair_card_gen.styles import STYLES
from avatar_rig_kit.pis_weights import skin_vertices, unpack_weights
from avatar_rig_kit.trait_basis import read_trait_basis
from motion import CLIPS, motion_poses
from patterns import ARMOUR_TILES, GARMENTS, LIB, ROOT, Form, base_dir, base_path, stem
from sweep import connected_faces, equipment, geometry, tree


def head_poses(b, poses):
    times = {}
    for key in CLIPS:
        with np.load(base_dir(b.base) / "clips" / (key + ".npz")) as clip:
            times[key] = 1 / float(clip["fps"])
    times["turn"] = times["walk"]
    keys = [label.split(":")[0] for label, _ in poses]
    head = np.stack([m[b.j["head"]] for _, m in poses])
    turn = np.flatnonzero(np.array(keys) == "turn")
    t = np.linspace(0, 1, len(turn))
    angle = np.pi * t**2 * (3 - 2 * t)
    rotation = np.tile(np.eye(4), (len(turn), 1, 1))
    rotation[:, 0, 0] = rotation[:, 2, 2] = np.cos(angle)
    rotation[:, 0, 2] = np.sin(angle)
    rotation[:, 2, 0] = -np.sin(angle)
    head[turn] = rotation @ head[turn]
    return {
        "poses": head.transpose(0, 2, 1).reshape(-1, 16).tolist(),
        "head": b.pivots[b.j["head"]].tolist(),
        "dt": [times[key] for key in keys],
        "reset": [i == 0 or key != keys[i - 1] for i, key in enumerate(keys)],
    }


def load_suit(b, folder):
    source = folder / "explorer-ceramic-suit" / (stem("ceramic-suit", b.base, b.tier) + ".glb")
    return source, geometry(read_glb(source), GARMENTS["ceramic-suit"][1], b)


def plate_islands(suit, charts):
    """Trace the ceramic faces across UV splits into every chamfer and return."""
    u, v = 1024 * suit["uv"].T
    surface = np.zeros(len(suit["f"]), bool)
    for tile in charts:
        x0, y0, x1, y1 = ARMOUR_TILES[tile]
        chart = (x0 < u) & (u < x1) & (y0 < v) & (v < y1)
        seeds = chart[suit["f"]].all(axis=1)
        require(seeds.any(), "Missing ceramic faces on " + tile)
        surface |= seeds
    welded = suit["welded"]
    use = connected_faces(welded, np.unique(welded[surface]))
    require(use.sum() > surface.sum(), "Missing ceramic plate returns")
    ids, faces = np.unique(suit["f"][use], return_inverse=True)
    return ids, faces.reshape(-1, 3)


def collar_plates(b, folder):
    """Select the rigid cheek guards independently of the flexible neck seal."""
    _, suit = load_suit(b, folder)
    ids, faces = plate_islands(suit, ("gorget",))
    pos, skin = suit["v"][ids], suit["w"][ids]
    require(np.all(skin[:, b.j["upperChest"]] == 1), "Collar lost its rigid chest mount")
    require(pos[:, 0].min() < -0.05 and pos[:, 0].max() > 0.05, "Missing cheek guard")
    return pos, skin, faces


def fitted_plates(b, folder):
    """Project the collar, shoulder fasteners, pauldrons and dorsal plates at each build."""
    source, suit = load_suit(b, folder)
    ids, faces = plate_islands(suit, ("gorget", "truss", "spine"))
    cage = read_cage_bin(source.with_suffix(".cage.bin"))
    project = CageProjector(cage, b.v, b.f, suit["v"]).project
    traits = read_trait_basis(base_path(b.base, b.tier, traits=True))
    variants = {"default": suit["v"][ids]}
    for key, k in (("Slim", -1), ("Broad", 1)):
        body = traits.apply("Body", b.v, {"build": k})
        variants[key] = project(body)[ids]
    return variants, suit["w"][ids], faces


def check(b, directory):
    gear, _ = equipment(LIB / "wearables", b)
    rigid = {k: tree(v, f) for k, (v, f) in gear.items()}
    poses = motion_poses(b)
    motion = head_poses(b, poses)
    source = stem("survey-cloak", b.base, b.tier) + ".glb"
    yoke = geometry(read_glb(directory.parent / "explorer-survey-cloak" / source), "Cloak_Yoke", b)
    plates, mount, plate_faces = collar_plates(b, directory.parent)
    armour, support, hard_faces = fitted_plates(b, directory.parent)
    failures = Counter()
    report = Counter()
    styles, static = {}, {}
    for style in STYLES:
        doc = read_glb(directory / f"{style}_{b.tier}.glb")
        groom = bind_hair(doc, b.sk, b.asset)
        data = groom.attributes
        skin = unpack_weights(data["JOINTS_0"], data["WEIGHTS_0"], len(groom.skeleton.names))
        skin = skin[:, [b.j["head"], *range(64, skin.shape[1])]]
        payload = dict(
            motion,
            json=doc.data,
            scale=groom.scale.tolist(),
            offset=(groom.origin - b.pivots[b.j["head"]]).tolist(),
        )
        raw = subprocess.check_output(
            ["node", str(Path(__file__).with_name("hair_probe.mjs"))],
            input=json.dumps(payload).encode(),
            cwd=ROOT,
        )
        matrices = np.frombuffer(raw, dtype="<f8").reshape(len(motion["poses"]), -1, 4, 4).swapaxes(-1, -2)
        require(matrices.shape[1] == skin.shape[1] and np.isfinite(matrices).all(), "Invalid hair motion")
        require(np.allclose(matrices[:, 0], np.eye(4)), "Head and mounts do not share a frame")
        matrices = np.concatenate([np.eye(4)[None, None].repeat(skin.shape[1], axis=1), matrices])
        styles[style] = (groom, skin, matrices)

    low = np.inf
    # A spring-driven tip can reach the hood even if the static card clears
    # it. Share one posed hood BVH across the six styles and three states.
    # The world-space turn cancels when moving the hood to head coordinates.
    rest = np.tile(np.eye(4), (len(b.sk.names), 1, 1))
    for frame, (_, pose) in enumerate([("bind", rest), *poses]):
        local = np.linalg.inv(pose[b.j["head"]]) @ pose
        hood = tree(skin_vertices(yoke["v"], yoke["w"], local), yoke["f"])
        collar = tree(skin_vertices(plates, mount, local), plate_faces)
        hard = {key: tree(skin_vertices(v, support, local), hard_faces) for key, v in armour.items()}
        for style, (groom, skin, matrices) in styles.items():
            for tuck in ("loose", "hatTuck", "goggleTuck"):
                tag = style + "/" + tuck
                p = groom.attributes["POSITION"]
                if tuck != "loose":
                    p = p + groom.morphs[tuck]
                points = skin_vertices(p, skin, matrices[frame])
                if style == "hair_feathered_layers" and tuck == "hatTuck":
                    low = min(low, (points[:, 1].min() - groom.origin[1]) / groom.scale[1])
                t = tree(points, groom.faces)
                # Check direct poses as well as animated tips. A long card can
                # emerge below the opaque rear rim even when it clears the hood.
                if frame == 0:
                    static[tag] = t
                for mode, hair in (("fixed", static[tag]), ("spring", t)):
                    if pairs := hair.overlap(collar):
                        failures[f"{tag}/collar/{mode}"] += len(pairs)
                    report["collarChecks"] += 1
                    for key, surface in hard.items():
                        if pairs := hair.overlap(surface):
                            failures[f"{tag}/plates/{key}/{mode}"] += len(pairs)
                        report["armourBuildChecks"] += 1
                if pairs := t.overlap(hood):
                    failures[tag + "/hood"] += len(pairs)
                if tuck != "loose":
                    for key, other in rigid.items():
                        if key.startswith("Helmet_") == (tuck == "hatTuck") and (pairs := t.overlap(other)):
                            failures[tag + "/" + key] += len(pairs)
                report[tag] += 1
    report["minLinerHeightMm"] = 1000 * float(low)
    require(np.isfinite(low) and low > 0.030, "Free length outside the helmet liner")
    print(b.base, b.tier, "hair, gear, hood and ceramic plates", dict(failures), flush=True)
    return {"checks": report, "intersections": dict(failures)}


if __name__ == "__main__":
    dest, path, base, tier = sys.argv[sys.argv.index("--") + 1 :]
    result = check(Form(base, tier), Path(path))
    (Path(dest) / f"hair_{base}_{tier}.json").write_text(json.dumps(result, indent=2) + "\n")
    require(not result["intersections"], str(result["intersections"]))
