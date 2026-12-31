"""Blender worker for the field set. Transfer skin on the welded surfaces."""

import json
import sys
from pathlib import Path

sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(Path(__file__).resolve().parents[2] / "python/avatar_rig_kit"),
]

import numpy as np
from atelier import fresh_bind, material, source_file, uv_map
from avatar_rig_kit._tooling import read_glb, read_primitive, require, smooth, unit
from avatar_rig_kit.cage_baker import CageData, bake_cage, write_cage_bin
from avatar_rig_kit.garment_fitter import clamp_and_normalize_skin_weights
from avatar_rig_kit.pis_weights import unpack_weights
from patterns import BASES, GARMENTS, TIERS, Form, base_dir, stem
from pruning import deletion
from sweep import topology
from tailor import mannequin, set_weights, transfer
from tripo_cut import Surface, footwear, trousers
from tripo_harness import equip

ITEMS = ("boots", "field-pants")


def toe_bend(b, z):
    return smooth(44, 103, z) * b.pick(b.lod(0.90, 0.80), 0.90)


def settle(b, cut):
    """Cut a heel bevel and toe spring against the planted support planes.

    Use the recorded pelvis travel as well as local joint rotation. Reflect
    the planes of one foot, then take their union to keep the last symmetric.
    No floor correction is applied to the animation or the skeleton.
    """
    from avatar_rig_kit.armpit_qa import load_npz_clip_transforms

    points = np.array(cut.points)
    points[:, 2] -= smooth(60, 159, points[:, 2]) * b.pick(6, 9)
    mask = points[:, 1] < 8
    x, y, z = points[mask].T
    toe = toe_bend(b, z)
    planes = []
    for clip in ("idle", "walk", "run", "jump"):
        file = base_dir(b.base) / "clips" / (clip + ".npz")
        poses = load_npz_clip_transforms(file, b.sk, max_frames=10000)
        with np.load(file) as a:
            contacts, hips = a["foot_contacts"], a["hips_pos"][:, 1]
        for i, k in zip(*np.nonzero(contacts), strict=True):
            side = ["left", "right"][k]
            m = poses[i][1]
            row = m[[b.j[side + "Foot"], b.j[side + "Toes"]], 1, :].copy()
            row[:, 0] *= 1 if k == 0 else -1
            row[:, 3] = 1000 * (row[:, 3] + hips[i]) - b.hip
            planes.append(row)
    foot, tip = np.stack(planes).transpose(1, 0, 2)
    mat = foot[:, None, :] * (1 - toe[None, :, None]) + tip[:, None, :] * toe[None, :, None]
    floor = mat[:, :, 0] * abs(x) + mat[:, :, 2] * z + mat[:, :, 3]
    support = ((0.12 - floor) / mat[:, :, 1]).max(0)
    points[mask, 1] = np.maximum(y - 0.52, support)
    cut.points = list(points)


def weights(b, item, parts, p, initial):
    """Preserve the transferred limb fields and tailor them at flexion zones."""
    x, y, z = p.T
    ax = abs(x)
    w = np.zeros_like(initial)
    length = b.hip - b.knee
    behind = smooth(-0.13, 0.12, (-z - 12 - 0.32 * (ax - b.joint["leftLowerLeg"][0])) / length)
    reach = length * (0.16 + 0.50 * behind)
    flex = smooth(-reach, reach, b.knee - y)
    medial = smooth(0.24, 0.025, ax / length)
    thigh = smooth(0.229 + 0.117 * medial, 0.804 + 0.021 * medial, (b.hip - y) / length)
    thigh *= 1 - 0.18 * smooth(225, 120, b.hip - y) * smooth(-55, 55, z)
    # The forward hip crease shortens markedly on the high-stride poses.
    # Start the transition above the saddle and roll the last part of
    # the bend onto the thigh where the fabric is free of the equipment.
    front = np.interp(
        (b.hip - y) / length,
        [0.12, 0.22, 0.38, 0.51, 0.66, 0.78, 0.90],
        [0, 0.065, 0.239, 0.397, 0.648, 0.948, 1],
    )
    thigh += (front - thigh) * smooth(-112, 47, z)
    for side, sgn in [("left", 1), ("right", -1)]:
        upper, lower, foot, toes = [b.j[side + k] for k in ("UpperLeg", "LowerLeg", "Foot", "Toes")]
        use = x * sgn > 0
        if item == "boots":
            # Use the same knee field as the tucked cuff and retain the
            # ankle bend below the hem. The sole hinges around the toe joint.
            shin = smooth(45, 150, y - 0.157 * (z + 38))
            toes_w = toe_bend(b, z) * (1 - smooth(28, 76, y))
            w[use, upper] = (shin * (1 - flex))[use]
            w[use, lower] = (shin * flex)[use]
            w[use, foot] = ((1 - shin) * (1 - toes_w))[use]
            w[use, toes] = ((1 - shin) * toes_w)[use]
            amount = 0.11 * smooth(40, 82, y) * (1 - smooth(116, 146, y)) + 0.055 * smooth(195, 278, y)
        else:
            use &= np.isin(parts, ["leg", "seat"])
            w[use, b.j["hips"]] = 1 - thigh[use]
            w[use, upper] = (thigh * (1 - flex))[use]
            w[use, lower] = (thigh * flex)[use]
            amount = 0.035 * (1 - smooth(b.hip - 210, b.hip - 140, y)) * smooth(155, 245, y)
        # Limit transfer to the limb being covered. The opposite leg and
        # the open back of the waistband are close in the nearest-face solve.
        cols = [upper, lower, foot, toes] if item == "boots" else [b.j["hips"], upper, lower]
        available = initial[use][:, cols]
        total = available.sum(1, keepdims=True)
        k = amount[use, None] * (total > 0.01)
        rows = np.flatnonzero(use)
        w[rows] *= 1 - k
        w[np.ix_(rows, cols)] += k * available / total.clip(1e-10)
    if item == "field-pants":
        stiff = ~np.isin(parts, ["leg", "seat"])
        w[stiff, b.j["hips"]] = 1
        # Match the lower edge of the diagonal to the left thigh. The
        # front and rear tabs and all instrument bodies remain on hips.
        sling = np.isin(parts, ["sling", "stay"])
        pull = np.zeros(len(w))
        strap = np.flatnonzero(parts == "sling").reshape(4, -1)
        s = np.linspace(0, 1, strap.shape[1])
        blend = np.interp(
            s,
            [0, 0.155, 0.222, 0.28, 0.34, 0.402, 0.458, 0.51, 0.58, 0.65, 0.76, 0.88, 1],
            [0, 0, 0.11, 0.279, 0.427, 0.486, 0.495, 0.436, 0.265, 0.149, 0.047, 0, 0],
        )
        blend += b.pick(0.006, 0.033) * np.exp(-(((s - 0.295) / 0.056) ** 2))
        pull[strap] = blend
        stay = np.flatnonzero(parts == "stay").reshape(-1, 4)
        station = round((len(blend) - 1) * 0.352)
        # At full hip flexion the two edges of the sling move at
        # different speeds. Interpolate the attachment for each corner
        # along the same top edge instead of pinning an entire row.
        seam = p[strap[[1, 2]]].mean(0)
        end = np.zeros(4)
        for corner, vertex in enumerate(stay[-1]):
            other = station + (-1 if corner in (0, 3) else 1)
            edge = seam[other] - seam[station]
            u = np.dot(p[vertex] - seam[station], edge) / np.dot(edge, edge)
            end[corner] = blend[station] + (blend[other] - blend[station]) * u
        pull[stay] = np.linspace(0, 1, len(stay))[:, None] * end
        w[sling, b.j["hips"]] = 1 - pull[sling]
        w[sling, b.j["leftUpperLeg"]] = pull[sling]
        w[w.sum(1) == 0, b.j["hips"]] = 1
    indices, amounts = clamp_and_normalize_skin_weights(None, w)
    return unpack_weights(indices, amounts, 64)


def fitted_cage(b, item, v, parts):
    # Only transfer changes to the underlying surface. Folding hardware
    # around changing triangle normals would bend the bezel and reservoirs.
    targets = v.copy()
    if item == "field-pants":
        for group in [("compass",), ("rack", "sample_1", "sample_2"), ("pouch",)]:
            selected = np.isin(parts, group)
            targets[selected] = v[selected].mean(0)
    cage = bake_cage(targets, b.v, b.f, backend="blender")
    return CageData(cage.tri_idx, cage.bary, np.zeros(len(targets)))


def draft_file(work, b, item):
    return work / "drafts" / (stem(item, b.base, b.tier) + "_" + GARMENTS[item][1] + ".npz")


def measurements(work, b, item):
    cut = footwear if item == "boots" else trousers
    source = Surface(work / "capture", item)
    p = cut(b, source)
    if item == "field-pants":
        equip(b, p, work / "capture")
    else:
        settle(b, p)
    return p


def fit(work, b, item, *, save=False):
    p = measurements(work, b, item)
    names = list(b.sk.names)
    arm = fresh_bind(
        {"names": names, "positions": b.pivots, "parents": [names[i] if i >= 0 else "" for i in b.sk.parents]}
    )
    arm["base"] = b.asset
    body = mannequin(b)
    obj, raw, n = transfer(body, p, names)
    f, uv, tiles = p.triangles()
    parts = np.asarray(p.parts)
    v = np.asarray(p.points)
    w = weights(b, item, parts, v, raw)
    v = v / 1000
    _, _, info = topology(v, f)
    print(b.base, b.tier, item, info, flush=True)
    # A sharp bevel should not inherit the Body normal at the open
    # binding. Match the face fans to the final runtime triangulation.
    a, c, d = v[f].transpose(1, 0, 2)
    fn = unit(np.cross(c - a, d - a))
    fans = np.zeros_like(n)
    for col in f.T:
        np.add.at(fans, col, fn)
    n = unit(0.12 * n + 0.88 * unit(fans))
    for _ in range(8):
        delta = np.maximum(0, 0.055 - (fn[:, None, :] * n[f]).sum(-1))
        if not np.any(delta):
            break
        for i, col in enumerate(f.T):
            np.add.at(n, col, fn * delta[:, i, None])
        n = unit(n)
    data = {
        "v": v,
        "f": f,
        "uv": uv,
        "tiles": tiles,
        "n": n,
        "w": w,
        "parts": parts,
        "native": p.native,
        "axis": p.axis,
    }
    if not save:
        np.savez(draft_file(work, b, item), **data)
        return data
    with np.load(draft_file(work, b, item)) as existing:
        for field, values in data.items():
            np.testing.assert_array_equal(existing[field], values)
    body.parent = arm
    body.modifiers.new("Body bind", "ARMATURE").object = arm
    body.hide_render = True
    body.hide_set(True)
    set_weights(obj, names, w)
    for part in np.unique(parts):
        group = obj.vertex_groups.new(name="Pattern_" + part)
        group.add(np.flatnonzero(parts == part).tolist(), 1.0, "REPLACE")
    obj.data.normals_split_custom_set_from_vertices((n[:, [0, 2, 1]] * [1, -1, 1]).tolist())
    obj.parent = arm
    obj.modifiers.new("Garment bind", "ARMATURE").object = arm
    obj.data.materials.append(material(work / "maps" / item / b.tier, item))
    uv_map(obj.data, np.vstack(p.charts))
    source_file(work, "explorer-" + item, stem(item, b.base, b.tier).removesuffix("_desktop"))
    return data


def parts_for(work, b, item, vertices):
    with np.load(draft_file(work, b, item)) as raw:
        lookup = dict(zip(map(tuple, raw["v"].astype("f4")), raw["parts"], strict=True))
    return np.asarray([lookup[tuple(v)] for v in vertices.astype("f4")])


def sidecars(work, b, item):
    root = work / "wearables" / ("explorer-" + item)
    path = root / (stem(item, b.base, b.tier) + ".glb")
    doc = read_glb(path)
    attrs, _, _ = read_primitive(doc, GARMENTS[item][1])
    v = attrs["POSITION"].astype(float)
    parts = parts_for(work, b, item, v)
    write_cage_bin(path.with_suffix(".cage.bin"), fitted_cage(b, item, v, parts))
    cut = deletion(b, item)
    path.with_suffix(".delete.json").write_text(json.dumps(cut, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    output, action, *selection = sys.argv[sys.argv.index("--") + 1 :]
    work = Path(output)
    (work / "drafts").mkdir(exist_ok=True, parents=True)
    require(action in ("draft", "source", "sidecars"), "Unknown operation")
    for base in BASES[:2]:
        for tier in TIERS:
            if action == "source" and tier == "mobile":
                continue
            b = Form(base, tier)
            for item in selection or ITEMS:
                require(item in ITEMS, "Only the two field pieces are built here")
                if action == "sidecars":
                    sidecars(work, b, item)
                else:
                    fit(work, b, item, save=action == "source")
