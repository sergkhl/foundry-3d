"""Blender worker for the field set. Transfer skin on the welded surfaces."""

import json
import sys
from pathlib import Path

sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(Path(__file__).resolve().parents[2] / "python/avatar_motion_rig"),
    str(Path(__file__).resolve().parents[2] / "python/avatar_rig_kit"),
]

import numpy as np
from atelier import fresh_bind, material, source_file, uv_map
from avatar_rig_kit._tooling import read_glb, read_primitive, require, smooth, unit
from avatar_rig_kit._weights import unpack_weights
from avatar_rig_kit.cage_baker import CageData, bake_cage, write_cage_bin
from avatar_rig_kit.garment_fitter import clamp_and_normalize_skin_weights
from patterns import BASES, GARMENTS, TIERS, Form, base_dir, stem
from pruning import deletion
from sweep import topology
from tailor import field_flex, field_thigh, mannequin, set_weights, transfer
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
    from avatar_motion_rig.anim_rig_qa import compute_joint_fk
    from avatar_motion_rig.clip_npz import load_clip_npz, resample_clip

    points = np.array(cut.points)
    depth = points[:, 2]
    depth -= smooth(60, 159, depth) * b.pick(b.lod(6, 5), 9)
    # Give each last a heel-strike edge and a toe-off edge. Keep the
    # bevels at the same angle except at the longer, coarse rear lug.
    parts = np.asarray(cut.parts)
    tread = np.unique(depth[parts == "lug"])
    welt = np.unique(depth[parts == "outsole"])

    def seat_edge(i, target, move_welt=True):
        edge = (parts == "lug") & (depth == tread[i])
        if move_welt:
            edge |= (parts == "outsole") & (depth == welt[i])
        depth[edge] += target - tread[i]

    heel = -b.pick(103, 94)
    seat_edge(b.lod(1, 0), heel, move_welt=not b.mobile)
    if not b.fem:
        seat_edge(-1, b.lod(130, 128))
    mask = points[:, 1] < 8
    x, y, z = points[mask].T
    toe = toe_bend(b, z)
    planes = []
    # A planted sole can dip between keys as the ankle rotates. Use
    # ground-frame FK so the same fit includes both travel and rotation.
    for name in ("idle", "walk", "run", "jump", "land"):
        clip = load_clip_npz(base_dir(b.base) / "clips" / (name + ".npz"))
        clip = resample_clip(clip, 32 if name in ("walk", "run") else 2)
        positions, rotations = compute_joint_fk(clip, b.sk)
        for k, side in enumerate(("left", "right")):
            planted = clip.foot_contacts[:, k]
            pair = []
            for joint in (side + "Foot", side + "Toes"):
                axis = rotations[joint][planted, 1]
                offset = 1000 * positions[joint][planted, 1] - axis @ b.joint[joint]
                axis[:, 0] *= 1 if k == 0 else -1
                pair.append(np.column_stack((axis, offset)))
            planes.append(np.stack(pair))
    foot, tip = np.concatenate(planes, axis=1)
    mat = foot[:, None, :] * (1 - toe[None, :, None]) + tip[:, None, :] * toe[None, :, None]
    floor = mat[:, :, 0] * abs(x) + mat[:, :, 2] * z + mat[:, :, 3]
    support = ((0.04 - floor) / mat[:, :, 1]).max(0)
    # Keep a continuous rocker across the lugs, even when the contact
    # samples skip one. The inner toe rises slightly with the toe-out.
    lugs = parts[mask] == "lug"
    tip_z = z[lugs].max()
    rise = b.lod(1.44, b.pick(2.56, 0.65)) + 0.0025 * (190 - abs(x))
    spring = smooth(tip_z - b.lod(38, 22), tip_z, z) * rise
    profile = np.maximum((heel - z) * 0.19, spring)
    support[lugs] = np.maximum(support[lugs], profile[lugs])
    points[mask, 1] = np.maximum(y - 0.52, support)
    cut.points = list(points)


# Local skin paint for the first courses beneath the rigid fittings.
# The left leg carries the sling and the right passes under its anchor.
# Each stroke gives panel, row, starting column and changes in 1/10000
# of a femur weight. These are sewing coordinates before UV splitting.
# The lateral strokes follow the Body transfer. The inside edges
# leave room for the sling and its keeper in a deep bend. Both the
# transported face normals and the smooth normals constrain this fit.
RISE_PAINT = {
    ("masculine", "desktop"): (
        ("seat", 0, 17, [542, -436, -589, 0, 0, 0, 668]),
        ("left", 0, 8, [82, 1301, 2408, 1851, 762, 465, 749, 587, 205, 0, -495, -374]),
        ("left", 1, 8, [305, 2037, 2797, 2220, 365, -188, -238, -129, -130, 0, -446, 12, 207, 130, 30]),
        ("left", 2, 8, [444, 1995, 2797, 2798, 776, 214, 0, 48, 81, 80, -79, 13, 270, 359, 126, 5]),
        ("left", 3, 8, [24, 121, 213, 153]),
        ("right", 0, 8, [82, 1304, 2413, 2131, 1296, 442, 72, 12, 587, 318, -952, -857]),
        ("right", 1, 8, [310, 2037, 2797, 2797, 1732, 595, 0, 0, 0, 425, -1103, -1074, 148, 130, 31]),
        ("right", 2, 8, [449, 1996, 2797, 2472, 1201, 238, 0, 85, 87, 87, -253, -832, 165, 351, 126, 5]),
        ("right", 3, 8, [16, 138, 90, 178]),
    ),
    ("masculine", "mobile"): (
        ("seat", 0, 10, [524, -595]),
        ("left", 0, 7, [51, 508, 666, 471, -143]),
        ("left", 1, 5, [961, 2797, 845, -223, 465, 558, -154, 184, 248, 5]),
        ("right", 0, 5, [339, 1924, 1486, 645, 816, 358, -1531]),
        ("right", 1, 5, [994, 2797, 1646, 67, 585, 187, -2281, -493, 281, 5]),
    ),
    ("feminine", "desktop"): (
        ("seat", 0, 16, [281, 245, -579, 0, 0, 0, 0, 411, 386, 172]),
        ("left", 0, 8, [98, 1299, 2318, 1465, 514, 532, 1082, 1054, 849, 295, -153, -292, 8, 9]),
        ("left", 1, 8, [361, 2083, 2414, 1871, 282, -41, 0, 0, 98, 129, -78, 33, 247, 337, 167, 5]),
        ("left", 2, 8, [506, 2045, 2414, 2414, 150, 0, -102, 120, 150, 150, -11, 0, 239, 576, 378, 20]),
        ("right", 0, 8, [98, 1299, 2328, 2002, 1304, 633, 261, 678, 307, -447, -700, -1203, -697]),
        (
            "right",
            1,
            8,
            [361, 2084, 2414, 2414, 1781, 855, 181, 22, 337, -464, -1006, -1476, -577, 330, 168, 5],
        ),
        (
            "right",
            2,
            8,
            [506, 2045, 2414, 2414, 1178, 260, 0, 85, 72, -660, -1490, -1235, -499, 586, 385, 20],
        ),
    ),
    ("feminine", "mobile"): (
        # Here a single long quad spans the mid-thigh. The two edges
        # share the load through the cloth below the sling and satchel.
        ("seat", 0, 9, [644, 421, -573, 0, 0, 274]),
        ("left", 0, 2, [91, 457, 641, 1172, 1840, 302, 767, 858, 767, 0, 0, 295, 149]),
        ("left", 1, 3, [456, 875, 2090, 1800, 1538, 351, 794, 826, 0, 1169, 1989, 809, 247]),
        ("right", 0, 5, [1478, 2664, 1824, 683, 767, 785, -855, -515, 0, 120]),
        ("right", 1, 3, [588, 1141, 2431, 3800, 2796, 1040, 1229, 704, -1496, -393, 1734, 771, 244]),
    ),
}


def paint_thigh(layer, strokes, **panels):
    for panel, row, column, changes in strokes:
        ids = panels[panel][row, column : column + len(changes)]
        if len(ids) != len(changes):
            raise ValueError(f"Field skin paint exceeds {panel} row {row}")
        layer[ids] = np.clip(layer[ids] + np.asarray(changes) / 10000, 0, 1)


def weights(b, item, parts, p, initial):
    """Preserve the transferred ankle and tailor the leg at flexion zones."""
    x, y, z = p.T
    w = np.zeros_like(initial)
    if item == "field-pants":
        thigh = field_thigh(b, p)
        flex = field_flex(b, p)
        seat = np.flatnonzero(parts == "seat").reshape(-1, b.lod(40, 24))
        left, right = np.flatnonzero(parts == "leg").reshape(2, -1, b.lod(26, 16))
        paint_thigh(thigh, RISE_PAINT[b.base, b.tier], seat=seat, left=left, right=right)
    for side, sgn in [("left", 1), ("right", -1)]:
        upper, lower, foot, toes = [b.j[side + k] for k in ("UpperLeg", "LowerLeg", "Foot", "Toes")]
        use = x * sgn > 0
        if item == "field-pants":
            use &= np.isin(parts, ["leg", "seat"])
            w[use, b.j["hips"]] = 1 - thigh[use]
            w[use, upper] = (thigh * (1 - flex))[use]
            w[use, lower] = (thigh * flex)[use]
            continue

        # Pin the shaft, binding and buckles to the shin. Only blend
        # transferred ankle weights below the cuff, retaining the toe hinge.
        shin = smooth(45, 150, y - 0.157 * (z + 38))
        toes_w = toe_bend(b, z) * (1 - smooth(28, 76, y))
        w[use, lower] = shin[use]
        w[use, foot] = ((1 - shin) * (1 - toes_w))[use]
        w[use, toes] = ((1 - shin) * toes_w)[use]
        amount = 0.11 * smooth(40, 82, y) * (1 - smooth(116, 146, y))
        cols = [lower, foot, toes]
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
