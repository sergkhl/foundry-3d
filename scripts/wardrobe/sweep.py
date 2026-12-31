"""Blender BVH certification on decoded assets, after binding and before drawing.

This worker deliberately reads positions from the shipped primitives. Only the
welded adjacency used by the topology and inner-leg tests is reconstructed.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python/avatar_rig_kit"))

import numpy as np
from avatar_rig_kit._tooling import read_glb, read_primitive, require
from avatar_rig_kit.armpit_qa import _prepare_audit, build_standard_pose_transforms
from avatar_rig_kit.cage_baker import CageProjector, read_cage_bin
from avatar_rig_kit.hair_card_gen.binding import bind_hair
from avatar_rig_kit.hair_card_gen.styles import STYLES
from avatar_rig_kit.pis_weights import skin_vertices, unpack_weights
from avatar_rig_kit.trait_basis import read_trait_basis
from avatar_rig_kit.wearable_bvh_qa import SCULPT_CORNERS, check_bvh_intersections
from cloak import CLOTH
from motion import motion_poses
from patterns import GARMENTS, GEAR, Form, base_path, fits, mount, stem
from pruning import deletion

PANEL = "Cloak_Panel"
YOKE = "Cloak_Yoke"
UPPERS = ("tshirt", "ceramic-suit", "tech-jacket")


def topology(v, f):
    """Test the physical surface, joining coincident UV boundaries at 1 um."""
    _, first, remap = np.unique(
        np.rint(v * 1e6).astype(np.int64), axis=0, return_index=True, return_inverse=True
    )
    faces = remap[f]
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    require(len(np.unique(f)) == len(v), "Orphan vertex")
    require(
        len(np.unique(edges, axis=0)) == len(edges), "Same winding or more than two faces on a shared edge"
    )
    sides, multiplicity = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    boundary = sides[multiplicity == 1]
    degrees = np.bincount(boundary.ravel(), minlength=len(first))
    require(np.all((degrees == 0) | (degrees == 2)), "Pinched open boundary")
    # Every vertex link must be one triangle fan, even on closed components.
    links = [{} for _ in first]
    for a, b, c in faces.tolist():
        links[a][b] = c
        links[b][c] = a
        links[c][a] = b
    for link in links:
        roots = set(link) - set(link.values())
        point = next(iter(roots or link))
        for _ in range(len(link)):
            if point not in link:
                break
            point = link.pop(point)
        require(not link, "Disconnected vertex fans")
    a, b, c = v[f].transpose(1, 0, 2)
    denom = np.maximum.reduce([np.sum(e * e, 1) for e in (a - b, b - c, c - a)])
    quality = np.linalg.norm(np.cross(b - a, c - a), axis=1) / denom.clip(1e-20)
    require(quality.min() >= 0.01, f"Sliver or collapsed triangle {quality.min():.5f}")
    return (
        first,
        faces,
        {
            "boundaryEdges": len(boundary),
            "minAltitudeRatio": float(quality.min()),
            "triangles": len(f),
            "vertices": len(v),
            "weldedVertices": len(first),
        },
    )


def connected_faces(welded, seeds):
    """All physical faces touching the seed vertices, across material and UV seams."""
    adj = [set() for _ in range(int(welded.max()) + 1)]
    for a, b, c in welded.tolist():
        adj[a].update((b, c))
        adj[b].update((c, a))
        adj[c].update((a, b))
    group = set(seeds)
    todo = list(group)
    while todo:
        new = adj[todo.pop()] - group
        group.update(new)
        todo.extend(new)
    return np.isin(welded[:, 0], list(group))


def trousers(first, welded, v):
    # Flood the sewn trouser component only. Metal accessories, soles and
    # belt attachments are intentionally set into their respective fabrics.
    seed = np.argmin(np.linalg.norm(v[first] - [0, 0.803, 0], axis=1))
    use = connected_faces(welded, [seed])
    require(use.sum() > 250 and v[first[welded[use]]][:, :, 1].min() < 0.46, "Missing inseam or legs")
    return (first, welded[use]), (first, welded[~use])


def tree(v, f):
    from mathutils.bvhtree import BVHTree

    return BVHTree.FromPolygons(v.tolist(), f.tolist(), all_triangles=True)


def skin(attrs, count=64):
    w = unpack_weights(attrs["JOINTS_0"], attrs["WEIGHTS_0"], count)
    require(np.allclose(w.sum(1), 1, atol=1e-6) and (w >= 0).all(), "Invalid weights")
    require(((w > 0).sum(1) <= 4).all(), "Influence overflow")
    return w


def geometry(doc, name, b):
    a, f, _ = read_primitive(doc, name)
    v = a["POSITION"].astype(float)
    count = len(doc.data["skins"][0]["joints"])
    w = skin(a, count)
    require(count <= 96, "Skin budget exceeded")
    if count > 64:
        # Primary animation before evaluating secondary spring motion.
        w[:, b.j["upperChest"]] += w[:, 64:].sum(1)
        w = w[:, :64]
    first, welded, detail = topology(v, f)
    mesh = {"v": v, "f": f, "w": w, "uv": a["TEXCOORD_0"], "first": first, "welded": welded, "detail": detail}
    if name == PANEL:
        require(len(first) == len(v) == CLOTH["vertexCount"], "Unexpected panel topology")
        u, height = a["TEXCOORD_0"].T
        mesh["grid"] = np.lexsort((u, -height)).reshape(16, 16)
    return mesh


def self_hits(bvh, faces):
    """Only triangles in the same welded vertex fan can touch."""
    return sum(1 for i, j in bvh.overlap(bvh) if i < j and not set(faces[i]).intersection(faces[j]))


def seam_index(panel, yoke):
    """Pair the sixteen actual attachment points through the yoke's UV splits."""
    seam = panel["grid"][0]
    lookup = {tuple(panel["v"][i]): i for i in seam}
    other = np.array([lookup.get(tuple(p), -1) for p in yoke["v"]])
    shared = np.flatnonzero(other >= 0)
    require(set(other[shared]) == set(seam), "Unmatched yoke and drape")
    return shared, other


def seam_hits(panel, yoke, live, other):
    # Exempt only contact on a shared, sewn vertex. A fold from either
    # mesh touching any other part of the opposite mesh is a failure.
    return sum(
        1 for i, j in live.overlap(yoke["tree"]) if not set(panel["f"][i]).intersection(other[yoke["f"][j]])
    )


def hem_gap_mm(panel, cloth, boots):
    # The back of the shin cuff extends further than the heel. Measure
    # the sole and heel counter, using the same vertex IDs in all poses.
    heel = boots["x"][boots["v"][:, 1] < 0.13, 2].min()
    hem = cloth[panel["grid"][-1], 2]
    # A compliant centreline can hide a single pleat sticking out too far.
    return float(1000 * (heel - hem[6:10].mean())), float(1000 * (heel - hem.min()))


def fixtures(folder, b):
    pieces = {}
    for item, (_, name) in GARMENTS.items():
        if b.base not in fits(item):
            continue
        path = folder / ("explorer-" + item) / (stem(item, b.base, b.tier) + ".glb")
        doc = read_glb(path)
        ids = doc.data["skins"][0]["joints"]
        require([doc.data["nodes"][i]["name"] for i in ids[:64]] == list(b.sk.names), "Wrong bind order")
        mesh = geometry(doc, name, b)
        v = mesh["v"]
        cage = read_cage_bin(path.with_suffix(".cage.bin"))
        mesh["cp"] = CageProjector(cage, b.v, b.f, v)
        np.testing.assert_allclose(mesh["cp"].project(b.v), v, atol=3e-7)
        cut = json.loads(path.with_suffix(".delete.json").read_text())
        require(cut == deletion(b, item), "Stale body deletion")
        use = np.ones(len(b.f), bool)
        use[cut["triangle_indices"]] = False
        mesh["visible"] = b.f[use]
        if item in ("field-pants", "ceramic-suit"):
            mesh["legs"], mesh["equipment"] = trousers(mesh["first"], mesh["welded"], v)
        pieces[item] = mesh
        if item == "survey-cloak":
            panel = geometry(doc, PANEL, b)
            panel["visible"] = b.f
            pieces[PANEL] = panel
    return pieces


def equipment(folder, b):
    parts, detail = {}, {}
    for key in GEAR:
        info = json.loads((folder / key / "manifest.json").read_text())["metadata"]
        doc = read_glb(folder / key / (key.replace("-", "_") + "_" + b.tier + ".glb"))
        for piece in doc.data["meshes"]:
            name = piece["name"]
            a, f, _ = read_primitive(doc, name)
            parts[name] = (mount(b, key, a["POSITION"], info), f)
            _, _, detail[name] = topology(a["POSITION"].astype(float), f)
    return parts, detail


def sweep(output, folder, b, *, frames=10000):
    pieces = fixtures(folder, b)
    head, head_f, _ = read_primitive(b.doc, "Head")
    hv, hw = head["POSITION"].astype(float), skin(head)
    gear, gear_detail = equipment(folder, b)
    poses = [
        ("bind", np.tile(np.eye(4), (64, 1, 1))),
        *build_standard_pose_transforms(b.sk, ["lowered_arm_idle"]).items(),
    ]
    poses.extend(motion_poses(b, frames))
    n = len(poses) - 2
    dynamic = None
    hair = {}
    paths = ("spring", "xpbd", "seekSpring", "seekXpbd")
    clearance = {name: [] for name in ("rest", *paths)}
    trailing = {name: [] for name in clearance}
    last, steps = {}, Counter()
    max_opening = 0.0
    frame_index = {}
    if PANEL in pieces:
        panel, yoke = pieces[PANEL], pieces["survey-cloak"]
        shared, other = seam_index(panel, yoke)
        # The two LODs share the exact simulation grid. Both devices can
        # therefore be checked against both spring and XPBD motion samples.
        dynamic = np.concatenate(
            [
                np.fromfile(output / (b.base + suffix), dtype="<f4").reshape(2, -1, 256, 3)
                for suffix in (".f32", ".f32.seek")
            ]
        )
        frame_index = {label: i for i, (label, _) in enumerate(motion_poses(b))}
        require(dynamic.shape[1] == len(frame_index), "Simulation pose count mismatch")
        for style in STYLES:
            path = folder / "protagonist-hair" / (style + "_" + b.tier + ".glb")
            bound = bind_hair(read_glb(path), b.sk, b.asset)
            hair[style] = tree(bound.attributes["POSITION"], bound.faces)
            for key in ("hatTuck", "goggleTuck"):
                hair[style + "/" + key] = tree(bound.attributes["POSITION"] + bound.morphs[key], bound.faces)
    samples = Counter()
    hits = Counter()
    fail = {}
    depths = Counter()
    spikes = Counter()

    def record(group, amount, kind):
        samples[group] += 1
        if amount:
            hits[group] += int(amount)
            fail.setdefault(group, f"{shape} {label} {kind} ({amount})")

    # Evaluate exact directional scales as in P0-C. The projector always
    # receives the original Body. Deletion is a render-index operation.
    shape = "xyz"
    scale_poses = {label: m for label, m in poses if label in ("bind", "idle:f0", "walk:f0", "run:f0")}
    require(len(scale_poses) == 4, "Missing representative locomotion poses")
    for scale in SCULPT_CORNERS:
        scale = np.array(scale)
        for label, m in scale_poses.items():
            body = skin_vertices(b.v, b.w, m) * scale
            for item, d in pieces.items():
                v = (
                    dynamic[0, frame_index[label]]
                    if item == PANEL and label in frame_index
                    else skin_vertices(d["v"], d["w"], m)
                ) * scale
                if label == "bind" and "cp" in d:
                    v = d["cp"].project(body, scale=scale)
                    np.testing.assert_allclose(v, d["v"] * scale, atol=1e-6)
                record(
                    "corners", check_bvh_intersections(v, d["f"], body, d["visible"], backend="blender"), item
                )
                if item == PANEL and label in frame_index:
                    v = dynamic[1, frame_index[label]] * scale
                    record(
                        "xpbdCorners",
                        check_bvh_intersections(v, d["f"], body, d["visible"], backend="blender"),
                        item,
                    )
            for name, (v, f) in gear.items():
                p = (v @ m[6, :3, :3].T + m[6, :3, 3]) * scale
                head_now = skin_vertices(hv, hw, m) * scale
                record(
                    "gearCorners", check_bvh_intersections(p, f, head_now, head_f, backend="blender"), name
                )
    traits = read_trait_basis(base_path(b.base, b.tier, traits=True))
    for k in [0] if b.base == "human" else [0, -1, 1]:
        shape = {0: "bind", -1: "Slim", 1: "Broad"}[k]
        bv = traits.apply("Body", b.v, {"build": k}) if k else b.v
        head_rest = traits.apply("Head", hv, {"build": k}) if k else hv
        for item, d in pieces.items():
            q = d["cp"].project(bv).astype(float) if "cp" in d else d["v"]
            d["q"] = q
            if item in UPPERS:
                limit = 0.005
                d["audit"] = _prepare_audit(
                    q,
                    d["f"],
                    dict(zip(b.sk.names, b.pivots, strict=True)),
                    d["w"],
                    b.sk.names,
                    None,
                    None,
                    None,
                    limit,
                    0,
                    True,
                )
        for frame, (label, m) in enumerate(poses):
            body = skin_vertices(bv, b.w, m)
            posed_head = skin_vertices(head_rest, hw, m)
            head_tree = tree(posed_head, head_f)
            for item, d in pieces.items():
                x = (
                    dynamic[0, frame_index[label]]
                    if item == PANEL and frame >= 2
                    else skin_vertices(d["q"], d["w"], m)
                )
                d["x"] = x
                d["tree"] = tree(x, d["f"])
                record("visibleBody", len(d["tree"].overlap(tree(body, d["visible"]))), item)
                record("head", len(d["tree"].overlap(head_tree)), item)
                if item == "survey-cloak" or item in UPPERS:
                    record("shellSelf", self_hits(d["tree"], d["welded"]), item)
                if item in UPPERS:
                    res = d["audit"](x, m, label)
                    record("inverted", res["inverted_triangle_count"], item)
                    record("armFolds", res["zone_self_intersection_count"], item)
                    record("armRib", res["arm_torso_intersection_count"], item)
                    record("ribCrossings", res["ribcage_crossing_count"], item)
                    key = item + "/" + shape
                    depths[key] = max(depths[key], res["max_crater_depth_m"] * 1000)
                    spikes[key] = max(spikes[key], res["max_concavity_spike_m"] * 1000)
                    record("craters", res["max_crater_depth_m"] >= res["max_allowed_crater_depth_m"], item)
                if "legs" in d:
                    first, f = d["legs"]
                    leg = tree(x[first], f)
                    if item == "field-pants":
                        d["fabric"] = leg
                    bad = [(i, j) for i, j in leg.overlap(leg) if i < j and not set(f[i]).intersection(f[j])]
                    record("innerLeg", len(bad), item)
            if "field-pants" in pieces:
                pants = pieces["field-pants"]
                first, f = pants["equipment"]
                # Check the fabric inside the belt as well as every keeper and pouch.
                belt = tree(pants["x"][first], f)
                for top in ("tshirt", "tech-jacket"):
                    record("trouserLayer", len(pants["fabric"].overlap(pieces[top]["tree"])), top)
                    record("equipmentLayer", len(belt.overlap(pieces[top]["tree"])), top)
                record("bootLayer", len(pants["tree"].overlap(pieces["boots"]["tree"])), "boots")
            for name, (v, f) in gear.items():
                x = v @ m[6, :3, :3].T + m[6, :3, 3]
                t = tree(x, f)
                record("gearHead", len(t.overlap(head_tree)), name)
                record("gearBody", len(t.overlap(tree(body, b.f))), name)
                for top in UPPERS:
                    if top in pieces:
                        record("gearCollar", len(t.overlap(pieces[top]["tree"])), name + "/" + top)
                if PANEL in pieces:
                    record("gearHood", len(t.overlap(pieces["survey-cloak"]["tree"])), name)
            if PANEL not in pieces:
                continue
            local = np.linalg.inv(m[6])
            hood = tree(yoke["x"] @ local[:3, :3].T + local[:3, 3], yoke["f"])
            for name, t in hair.items():
                record("tuckHood" if "/" in name else "hairHood", len(hood.overlap(t)), name)
            for name, d in pieces.items():
                if name not in ("survey-cloak", PANEL):
                    record("yokeLayer", len(yoke["tree"].overlap(d["tree"])), name)
                    record("panelLayer", len(pieces[PANEL]["tree"].overlap(d["tree"])), name)
            states = (
                [("rest", panel["x"])]
                if frame < 2
                else zip(paths, dynamic[:, frame_index[label]], strict=True)
            )
            for tag, v in states:
                record(tag + "NaN", not np.isfinite(v).all(), PANEL)
                live = tree(v, panel["f"])
                opening = float(1000 * np.linalg.norm(v[other[shared]] - yoke["x"][shared], axis=1).max())
                max_opening = max(max_opening, opening)
                record(tag + "Seam", opening > 0.01, PANEL)
                record(tag + "Self", self_hits(live, panel["f"]) + seam_hits(panel, yoke, live, other), PANEL)
                if frame < 2 or label.startswith("idle:"):
                    gap, peak = hem_gap_mm(panel, v, pieces["boots"])
                    clearance[tag].append(gap)
                    trailing[tag].append(peak)
                    record(tag + "Hem", not 60 <= gap <= peak <= 140, f"centre {gap:.3f}, edge {peak:.3f} mm")
                if tag == "rest":
                    continue
                if not k:
                    # A spring can catch on the forward side of a knee for
                    # one frame without producing a triangle intersection.
                    # Measure the whole hem in the moving anchor's frame.
                    clip = label.split(":")[0]
                    anchor = m[b.j[CLOTH["anchorBone"]]]
                    hem = (v[panel["grid"][-1]] - anchor[:3, 3]) @ anchor[:3, :3]
                    if tag in last and last[tag][0] == clip:
                        distance = 1000 * np.linalg.norm(hem - last[tag][1], axis=1).max()
                        steps[tag] = max(steps[tag], float(distance))
                        record(tag + "Step", distance > 180, str(round(distance, 2)))
                    last[tag] = (clip, hem)
                record(tag + "Body", len(live.overlap(tree(body, b.f))), PANEL)
                record(tag + "Head", len(live.overlap(head_tree)), PANEL)
                for name, d in pieces.items():
                    if name not in (PANEL, "survey-cloak"):
                        record(tag + "Layer", len(live.overlap(d["tree"])), name)
        print(b.base, b.tier, shape, dict(fail), flush=True)
    report = {
        "asset": b.asset,
        "tier": b.tier,
        "frames": n,
        "corners": len(SCULPT_CORNERS),
        "samples": dict(samples),
        "failures": dict(hits),
        "first": fail,
        "maxCraterMm": dict(depths),
        "maxConcavitySpikeMm": dict(spikes),
        "maxSeamOpeningMm": max_opening,
        "maxHemStepMm": dict(steps),
        "hemBehindHeelMm": {k: [min(v), max(v)] for k, v in clearance.items() if v},
        "farthestHemBehindHeelMm": {k: [min(v), max(v)] for k, v in trailing.items() if v},
        "geometry": {key: d["detail"] for key, d in pieces.items()} | gear_detail,
    }
    (output / f"{b.base}_{b.tier}.json").write_text(json.dumps(report, indent=2) + "\n")
    require(not fail, str(fail))


if __name__ == "__main__":
    out, root, base, tier, *extra = sys.argv[sys.argv.index("--") + 1 :]
    sweep(Path(out), Path(root), Form(base, tier), frames=int(extra[0]) if extra else 10000)
