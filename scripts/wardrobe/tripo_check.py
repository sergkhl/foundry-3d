"""Offline motion and topology gates scoped to the two field garments.

The same tests can run on the welded fitting meshes and the final decoded
library. In the latter mode the positions, skin, triangles, cage and cuts
are all read back from the installed assets.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(Path(__file__).resolve().parents[2] / "python/avatar_rig_kit"),
]

import numpy as np
from avatar_rig_kit._tooling import read_glb, read_primitive, require, unit
from avatar_rig_kit.armpit_qa import build_standard_pose_transforms
from avatar_rig_kit.cage_baker import CageProjector, read_cage_bin
from avatar_rig_kit.pis_weights import skin_vertices
from avatar_rig_kit.trait_basis import read_trait_basis
from mathutils.bvhtree import BVHTree
from motion import motion_poses
from patterns import GARMENTS, LIB, Form, base_dir, base_path, stem
from pruning import deletion
from sweep import PANEL, geometry, topology
from tripo_cut import RECTS
from tripo_fit import ITEMS, draft_file, fitted_cage, parts_for
from tripo_harness import FABRIC

TOPS = ("tshirt", "tech-jacket", "survey-cloak")
MODES = ("spring", "xpbd", "seekSpring", "seekXpbd")
# Hardware is planted in its mounting pads. Every one of these joints
# must stay engaged, and all other inter-component pairs must stay clear.
JOINS = {
    ("compass", "waist"),
    ("rack", "sample_1"),
    ("rack", "sample_2"),
    ("rack", "waist"),
    ("suspension", "waist"),
    ("pouch", "suspension"),
    ("sling", "waist"),
    ("sling", "stay"),
    ("stay", "waist"),
}
DOUBLE_JOINS = {("sling", "waist"), ("pouch", "suspension"), ("suspension", "waist")}


def mount_sides(pants, faces):
    """Identify each satchel hanger and both ends of the diagonal before motion."""
    points = pants["v"][faces].mean(1)
    labels = pants["parts"][faces[:, 0]]
    hangers = labels == "suspension"
    local = points[hangers] - points[hangers].mean(0)
    sides = points[:, 2] > 0
    sides[hangers] = local @ [-0.734, 0, 0.68] > 0
    return sides


def load(b, work, stage):
    pieces = {}
    for item in (*ITEMS, *TOPS):
        path = LIB / "wearables" / ("explorer-" + item) / (stem(item, b.base, b.tier) + ".glb")
        if item in ITEMS and stage == "draft":
            d = dict(np.load(draft_file(work, b, item)))
            d["first"], d["welded"], d["detail"] = topology(d["v"], d["f"])
            cage = fitted_cage(b, item, d["v"], d["parts"])
            cut = deletion(b, item)
        else:
            if stage == "stage" and item in ITEMS:
                path = work / path.relative_to(LIB)
            doc = read_glb(path)
            name = GARMENTS[item][1]
            d = geometry(doc, name, b)
            cage = read_cage_bin(path.with_suffix(".cage.bin"))
            cut = json.loads(path.with_suffix(".delete.json").read_text())
            if item in ITEMS:
                d["parts"] = parts_for(work, b, item, d["v"])
                d["n"] = read_primitive(doc, name)[0]["NORMAL"]
                require(len(doc.data["meshes"]) == len(doc.data["materials"]) == 1, "Draw split")
                require(len(doc.data["meshes"][0]["primitives"]) == 1, "Multiple draws")
            elif item == "survey-cloak":
                pieces[PANEL] = geometry(doc, PANEL, b)
        d["cp"] = CageProjector(cage, b.v, b.f, d["v"])
        np.testing.assert_allclose(d["cp"].project(b.v), d["v"], atol=1e-6)
        if item in ITEMS:
            visible = np.ones(len(b.f), bool)
            visible[cut["triangle_indices"]] = False
            d["skin"] = b.f[visible]
            np.testing.assert_allclose(d["w"].sum(1), 1, atol=1e-6)
            d["detail"]["maxInfluences"] = int((d["w"] > 0).sum(1).max())
            require(d["detail"]["maxInfluences"] <= 4, "Influence overflow")
            pts = d["v"][d["f"]]
            normals = unit(np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0]))
            dots = (normals[:, None, :] * d["n"][d["f"]]).sum(-1)
            d["detail"]["opposedNormals"] = int((dots <= 0).sum())
            d["detail"]["minNormalDot"] = float(dots.min())
            d["faceNormals"] = normals
            d["joints"] = np.flatnonzero(d["w"].max(0) > 0)
            d["jointWeights"] = d["w"][:, d["joints"]]
            d["faceWeights"] = d["jointWeights"][d["f"]].mean(1)
            d["detail"].update(minPosedFaceDot=1.0, minPosedSmoothDot=1.0, reversedInMotion=0)
            if item == "field-pants":
                rigid = ~np.isin(d["parts"], [*FABRIC, "sling", "stay"])
                require(np.all(d["w"][rigid, b.j["hips"]] == 1), "Non-rigid equipment")
                d["detail"]["harnessTriangles"] = int((~np.isin(d["parts"][d["f"][:, 0]], FABRIC)).sum())
        pieces[item] = d
    return pieces


def check_rotation(d, matrix, shape, label):
    # BVH alone misses a fold in a single triangle fan. Compare the
    # posed surface to both the transported face and the shader normal.
    a, b, c = d["x"][d["f"]].transpose(1, 0, 2)
    direction = unit(np.cross(b - a, c - a))
    rot = matrix[d["joints"], :3, :3].reshape(-1, 9)

    def transform(weights, normals):
        return unit(np.einsum("nij,nj->ni", (weights @ rot).reshape(-1, 3, 3), normals))

    geometric = transform(d["faceWeights"], d["faceNormals"])
    smooth = transform(d["jointWeights"], d["n"])
    face_dot = np.einsum("ij,ij->i", direction, geometric)
    smooth_dot = np.einsum("ij,ij->i", direction, unit(smooth[d["f"]].mean(1)))
    detail = d["detail"]
    for field, dots in (("minPosedFaceDot", face_dot), ("minPosedSmoothDot", smooth_dot)):
        i = int(np.argmin(dots))
        if dots[i] < detail[field]:
            detail[field] = float(dots[i])
            detail[field + "At"] = [shape, label, i, (1000 * d["v"][d["f"][i]].mean(0)).round(2).tolist()]
    detail["reversedInMotion"] += int(np.count_nonzero((face_dot <= 0) | (smooth_dot <= 0)))


class Surface:
    def __init__(self, v, f):
        self.f = f
        self.tree = BVHTree.FromPolygons(v.tolist(), f.tolist(), all_triangles=True)
        self.v = v

    def hits(self, other):
        return self.tree.overlap(other.tree)

    def folds(self, faces):
        return [(i, j) for i, j in self.hits(self) if i < j and not set(faces[i]).intersection(faces[j])]


def subset(points, faces):
    select, local = np.unique(faces, return_inverse=True)
    return Surface(points[select], local.reshape(-1, 3))


def inspect(work, output, b, stage, fast):
    meshes = load(b, work, stage)
    poses = motion_poses(b)
    index = {k: i for i, (k, _) in enumerate(poses)}
    cloth = np.concatenate(
        [
            np.fromfile(output / "checks" / (b.base + name), "<f4").reshape(2, len(poses), 256, 3)
            for name in [".f32", ".f32.seek"]
        ]
    )
    panel = meshes[PANEL]
    control = [
        ("bind", np.tile(np.eye(4), (64, 1, 1))),
        *build_standard_pose_transforms(b.sk, ["lowered_arm_idle"]).items(),
    ]
    if fast:
        poses = [
            (k, m)
            for k, m in poses
            if k
            in {
                "idle:f0",
                "walk:f0",
                "walk:f1",
                "walk:f6",
                "walk:f13",
                "walk:f18",
                "walk:f24",
                "run:f0",
                "run:f8",
                "run:f17",
                "run:f20",
                "run:f28",
                "run:f32",
                "run:f36",
                "run:f48",
                "run:f56",
                "run:f57",
                "run:f58",
                "run:f64",
                "jump:f0",
                "jump:f2",
                "jump:f20",
                "jump:f6",
                "jump:f12",
                "jump:f18",
                "fall:f0",
                "land:f3",
                "land:f6",
                "land:f12",
                "turn:f32",
            }
        ]
    samples = Counter()
    hits = Counter()
    affected = defaultdict(set)
    examples = defaultdict(list)
    stats = {}
    failures = []
    counts = Counter()
    by_pair = Counter()
    clearance = {tag: [] for tag in ("rest", *MODES)}
    ground = []
    joins = Counter()
    contacts = {}
    travel = {}
    for clip in ("idle", "walk", "run", "jump", "idle_happy", "fall", "land"):
        with np.load(base_dir(b.base) / "clips" / (clip + ".npz")) as a:
            contacts[clip] = a["foot_contacts"]
            travel[clip] = a["hips_pos"][:, 1].astype(float) * 1000 - b.hip
    shapes = read_trait_basis(base_path(b.base, b.tier, traits=True))
    pants, boots = (meshes[k] for k in ("field-pants", "boots"))
    fabric_use = np.isin(pants["parts"][pants["f"][:, 0]], FABRIC)
    ff = pants["f"][fabric_use]
    ef = pants["f"][~fabric_use]
    names = pants["parts"][ef[:, 0]]
    endpoints = mount_sides(pants, ef)
    attachments = Counter()
    # The stay enters a seam. A hit on the outer face is a visible
    # defect even if the two parts are mechanically connected.
    uv = pants["uv"][~fabric_use] if stage == "draft" else pants["uv"][ef]
    lo, hi = np.reshape(RECTS["sling"], (2, 2))
    centers = uv.mean(1) * 1024
    exposed = np.all((centers > lo) & (centers < hi), axis=1)
    require(exposed.any() and np.all(names[exposed] == "sling"), "Missing sling surface")
    details = {k: meshes[k]["detail"] for k in ITEMS}

    def record(key, pairs, v, faces, parts, other=None):
        samples[key] += 1
        if not pairs:
            return
        hits[key] += len(pairs)
        affected[key].add((shape, label))
        for i, j in pairs:
            p = parts[faces[i, 0]]
            tag = key + "/" + str(p)
            if other is not None:
                tag += "/" + str(other[j])
            by_pair[tag] += 1
            if len(examples[tag]) < 16:
                examples[tag].append(
                    [shape, label, int(i), int(j), np.round(v[faces[i]].mean(0) * 1000, 2).tolist()]
                )

    for shape, k in [("Default", 0), ("Slim", -1), ("Broad", 1)]:
        body = shapes.apply("Body", b.v, {"build": k}) if k else b.v
        for key, g in meshes.items():
            g["q"] = g["cp"].project(body).astype(float) if "cp" in g else g["v"]
        for label, m in control + poses:
            counts[shape] += 1
            body_live = skin_vertices(body, b.w, m)
            for item in (*ITEMS, *TOPS):
                d = meshes[item]
                d["x"] = skin_vertices(d["q"], d["w"], m)
                d["live"] = Surface(d["x"], d["f"])
            for item in ITEMS:
                d = meshes[item]
                a = d["live"]
                check_rotation(d, m, shape, label)

                def check(key, other, d=d, a=a, item=item):
                    record(item + "/" + key, a.hits(other), d["v"], d["f"], d["parts"])

                check("visibleBody", subset(body_live, d["skin"]))
                for top in TOPS:
                    check(top, meshes[top]["live"])
                if label in index:
                    for path, stream in zip(MODES, cloth, strict=True):
                        live = stream[index[label]]
                        check(path, Surface(live, panel["f"]))
                else:
                    check("panelBind", Surface(skin_vertices(panel["q"], panel["w"], m), panel["f"]))
            record(
                "tuck",
                boots["live"].hits(pants["live"]),
                boots["v"],
                boots["f"],
                boots["parts"],
                pants["parts"][pants["f"][:, 0]],
            )
            record("bootSelf", boots["live"].folds(boots["welded"]), boots["v"], boots["f"], boots["parts"])
            # Test *all* gear against the fabric. Deliberate joins within
            # the harness (rack to vial, panel to gusset) are not cloth.
            fabric = subset(pants["x"], ff)
            equipment = subset(pants["x"], ef)
            record("inseam", fabric.folds(pants["welded"][fabric_use]), pants["v"], ff, pants["parts"])
            record(
                "harness", equipment.hits(fabric), pants["v"], ef, pants["parts"], pants["parts"][ff[:, 0]]
            )
            seated = set()
            connected = set()
            contacts_in_gear = []
            through_leather = []
            for i, j in equipment.folds(pants["welded"][~fabric_use]):
                pair = tuple(sorted((str(names[i]), str(names[j]))))
                if pair in JOINS:
                    seated.add(pair)
                    if pair == ("sling", "stay") and (exposed[i] or exposed[j]):
                        through_leather.append((i, j))
                    if pair in DOUBLE_JOINS:
                        anchor = i if names[i] in ("sling", "suspension") else j
                        connected.add("/".join(pair) + ("/A" if endpoints[anchor] else "/B"))
                else:
                    contacts_in_gear.append((i, j))
            for pair in seated:
                joins["/".join(pair)] += 1
            attachments.update(connected)
            record("keeperFront", through_leather, pants["v"], ef, pants["parts"], names)
            record("equipment", contacts_in_gear, pants["v"], ef, pants["parts"], names)
            sling_mask = names == "sling"
            sf = ef[sling_mask]
            strap = subset(pants["x"], sf)
            record(
                "slingSelf",
                strap.folds(pants["welded"][~fabric_use][sling_mask]),
                pants["v"],
                sf,
                pants["parts"],
            )
            if label == "bind" or label.startswith("idle:"):
                heel = boots["x"][boots["v"][:, 1] < 0.13, 2].min()
                states = (
                    zip(MODES, cloth[:, index[label]], strict=True)
                    if label in index
                    else [("rest", skin_vertices(panel["q"], panel["w"], m))]
                )
                for tag, live in states:
                    hem = live[panel["grid"][-1], 2]
                    clearance[tag].append(
                        [float((heel - hem[6:10].mean()) * 1000), float((heel - hem.min()) * 1000)]
                    )
            if label == "bind" or label in index:
                feet, skin = [], []
                for sign in (1, -1):
                    feet.append(float(1000 * boots["x"][boots["v"][:, 0] * sign > 0, 1].min()))
                    skin.append(float(1000 * body_live[(b.v[:, 0] * sign > 0) & (b.v[:, 1] < 0.2), 1].min()))
                if label == "bind":
                    touch = [True, True]
                    hip = 0.0
                else:
                    clip, frame = label.split(":f")
                    hip = (
                        travel["walk"][int(frame) % (len(contacts["walk"]) - 1)]
                        if clip == "turn"
                        else travel[clip][int(frame)]
                    )
                    touch = (
                        contacts["walk"][int(frame) % (len(contacts["walk"]) - 1)]
                        if clip == "turn"
                        else contacts[clip][int(frame)]
                    ).tolist()
                ground.append(
                    {
                        "build": shape,
                        "pose": label,
                        "feetMm": (np.array(feet) + hip).tolist(),
                        "bodyMm": (np.array(skin) + hip).tolist(),
                        "contacts": touch,
                        "hipTravelMm": float(hip),
                    }
                )
        print(b.base, b.tier, shape, counts[shape], dict(hits), flush=True)
    stats["hemGapMm"] = {k: [float(np.min(v)), float(np.max(v))] for k, v in clearance.items() if v}
    stats["mounted"] = dict(sorted(joins.items()))
    stats["endpoints"] = dict(sorted(attachments.items()))
    for pair in sorted(JOINS):
        key = "/".join(pair)
        if joins[key] != sum(counts.values()):
            failures.append("Floating mount " + key)
    for pair in sorted(DOUBLE_JOINS):
        for suffix in ("/A", "/B"):
            if attachments["/".join(pair) + suffix] != sum(counts.values()):
                failures.append("Detached anchor " + "/".join(pair) + suffix)
    stats["groundMm"] = {}
    for clip in ("bind", "idle", "walk", "run", "jump"):
        h = [
            z
            for r in ground
            if r["pose"].split(":")[0] == clip
            for z, flag in zip(r["feetMm"], r["contacts"], strict=True)
            if flag
        ]
        stats["groundMm"][clip] = [len(h), min(h), max(h)]
        if min(h) < 0 or max(h) >= (1 if clip == "bind" else 2):
            failures.append(clip + " sole plane")
    for key in ITEMS:
        if details[key]["opposedNormals"]:
            failures.append(key + " normal direction")
        if details[key]["reversedInMotion"]:
            failures.append(key + " posed normal direction")
    result = {
        "base": b.base,
        "tier": b.tier,
        "stage": stage,
        "sampled": fast,
        "poses": counts,
        "geometry": details,
        "hits": hits,
        "checks": samples,
        "failedPoses": {k: len(v) for k, v in affected.items()},
        "pairs": by_pair,
        "examples": examples,
        "stats": stats,
        "issues": failures,
    }
    root = work / "debug" if fast or stage == "draft" else output / "checks"
    root.mkdir(exist_ok=True, parents=True)
    name = b.base + "_" + b.tier
    (root / (name + "_contacts.json")).write_text(json.dumps(result, indent=2) + "\n")
    (root / (name + "_ground.json")).write_text(json.dumps(ground) + "\n")
    print(name, dict(by_pair), stats, failures, flush=True)
    if not fast and stage != "draft":
        require(not hits and not failures, "Check detailed contacts report")


if __name__ == "__main__":
    directory, output, stage, base, tier, *flags = sys.argv[sys.argv.index("--") + 1 :]
    require(stage in ("draft", "stage", "library"), "Incorrect check stage")
    inspect(Path(directory), Path(output), Form(base, tier), stage, "fast" in flags)
