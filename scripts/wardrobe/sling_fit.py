"""Final leather fit for the field pants, using the captured Tripo cloth.

Run this Blender worker with -- STAGE draft, then -- STAGE source to save
the editable fit. Use the existing field-pants maps and delivery.pack, then
-- STAGE sidecars. Only the sling, the keeper and the rack back are recut.
All construction dimensions are millimetres in the Y-up garment frame.
"""

import sys
from itertools import pairwise
from pathlib import Path

sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(Path(__file__).resolve().parents[2] / "python/avatar_rig_kit"),
]

import numpy as np
from atelier import fresh_bind, material, source_file, uv_map
from avatar_rig_kit._tooling import read_glb, read_primitive, smooth, unit
from avatar_rig_kit._weights import unpack_weights
from avatar_rig_kit.cage_baker import write_cage_bin
from avatar_rig_kit.garment_fitter import clamp_and_normalize_skin_weights
from patterns import BASES, GARMENTS, TIERS, Form, Pattern, stem
from sweep import topology, tree
from tailor import mannequin, mesh_object, set_weights, transfer
from tripo_fit import draft_file, fit, fitted_cage, measurements, paint_thigh, parts_for, sidecars
from tripo_harness import FABRIC

ITEM = "field-pants"
PROFILE = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])


def fair(values, passes=1, rate=0.22):
    q = values.copy()
    for _ in range(passes):
        q[1:-1] += rate * (q[2:] - 2 * q[1:-1] + q[:-2])
    return q


def resample(points, t):
    """Hermite subdivision preserves the ends and the adjuster registration."""
    x = t * (len(points) - 1)
    i = np.minimum(x.astype(int), len(points) - 2)
    u = (x - i)[:, None]
    slope = np.gradient(points, axis=0)
    return (
        points[i] * (1 - u) ** 2 * (1 + 2 * u)
        + points[i + 1] * u**2 * (3 - 2 * u)
        + u * (1 - u) * ((1 - u) * slope[i] - u * slope[i + 1])
    )


def seat(cloth, points, normal, clearance):
    """Set ease against the local trouser surface at each edge of the belt."""
    rows = []
    for point, axis, space in zip(points, normal, clearance, strict=True):
        hit, n, _, _ = cloth.ray_cast(point + 52 * axis, -axis, 130)
        if hit is None:
            raise ValueError("Missing trouser support")
        rows.append(np.asarray(hit) + axis * (space / max(0.80, np.dot(n, axis))))
    return np.array(rows)


def crossover(b, cloth, low, high, t):
    """Shape the two rails below the adjuster, keeping the end sewn in."""
    # Maintain a diagonal across the rise. Lift the crossover over
    # the fold of the raised leg without moving either anchor.
    tilt = smooth(0.024, 0.128, t) * (1 - smooth(0.142, 0.267, t))
    high[:, 1] += 11.5 * tilt
    low[:, 1] += 16.5 * tilt
    front = smooth(0.012, 0.079, t) * (1 - smooth(0.164, 0.22, t))
    bridge = np.exp(-(((t - 0.189) / 0.033) ** 2))
    high[:, 2] -= bridge * 8
    low[:, 2] -= bridge * 9
    ids = front > 0
    axis = np.tile([0, 0, 1], (np.count_nonzero(ids), 1))
    for j, edge in enumerate((high, low)):
        q = edge.copy()
        ease_front = b.lod(5.35, 6.10) + 1.8 * bridge
        if j == 1:
            ease_front += 1.9 + 5.85 * np.exp(-(((t - 0.135) / 0.046) ** 2))
        q[ids] = seat(cloth, q[ids], axis, ease_front[ids])
        edge += fair((q - edge) * front[:, None], b.lod(2, 1), 0.18)
    at_fold = np.exp(-(((t - 0.205) / 0.035) ** 2))
    high[:, 2] += b.lod(4.6, 0.45) * at_fold
    low[:, 2] += b.lod(5.9, 1.4) * at_fold
    low[:, 2] += b.pick(b.lod(1.0, 3.3), b.lod(2.25, 1.0)) * np.exp(-(((t - 0.165) / 0.023) ** 2))
    # Wrap the top edge back towards the fly below the buckle.
    high[:, 2] -= b.lod(b.pick(2.65, 1.8), b.pick(0.8, 0.08)) * np.exp(-(((t - 0.179) / 0.041) ** 2))
    low[:, 2] += b.pick(0, 1.2) * np.exp(-(((t - 0.126) / 0.041) ** 2))
    low[:, 2] -= b.lod(1.40, 0.0) * np.exp(-(((t - 0.206) / 0.022) ** 2))


def return_to_band(b, cloth, low, high, normal, t):
    """Roll the left wrap across the seat to its original back anchor."""
    back = np.exp(-(((t - 0.800) / 0.048) ** 2))
    high[:, 2] += back * b.pick(4, 6)
    low[:, 2] += back * b.pick(2, 3.2)
    # Bridge the centre crease, then pick up the opposite seat.
    back = smooth(0.68, 0.751, t) * (1 - smooth(0.924, 0.974, t))
    back *= 0.82 - b.pick(0.59, b.lod(0.65, 0.85)) * np.exp(-(((t - 0.792) / 0.039) ** 2))
    ids = back > 0
    axis = np.tile([0, 0, -1], (np.count_nonzero(ids), 1))
    for edge in (high, low):
        q = edge.copy()
        q[ids] = seat(cloth, q[ids], axis, np.full(len(axis), b.lod(6.1, 6.5)))
        edge += fair((q - edge) * back[:, None], 1, 0.1)
    # Draw the outer return onto the mobile folds of the left hip.
    release = b.pick(b.lod(1.75, 2.8), b.lod(1.4, 1.5)) * np.exp(-(((t - 0.639) / 0.041) ** 2))
    release += b.pick(b.lod(1.75, 0.65), b.lod(0.76, 3.05)) * np.exp(-(((t - 0.637) / 0.018) ** 2))
    release += b.pick(b.lod(0.0, 0.66), b.lod(0.43, 1.79)) * np.exp(-(((t - 0.586) / 0.026) ** 2))
    low -= normal * release[:, None]
    high -= normal * release[:, None]
    high[:, 2] += b.pick(1.0, 0.2) * np.exp(-(((t - 0.705) / 0.025) ** 2))
    back_tuck = b.pick(0.32, b.lod(1.4, 1.85)) * np.exp(-(((t - 0.865) / 0.04) ** 2))
    high[:, 2] += back_tuck
    low[:, 2] += back_tuck
    # Ease up into the seat before the return to the waistband.
    crest = np.exp(-(((t - 0.686) / 0.055) ** 2))
    high[:, 1] += 8.8 * crest
    low[:, 1] += 4.3 * crest
    low[:, 2] -= 1.6 * crest
    high[:, 2] -= b.pick(1.8, 2.3) * crest
    high[:, 2] += b.pick(0.0, 0.86) * np.exp(-(((t - 0.84) / 0.022) ** 2))
    low[:, 2] += b.pick(0.0, 1.65) * np.exp(-(((t - 0.841) / 0.021) ** 2))


def tighten(cut, b, cloth, old, top):
    # Preserve both anchors and the adjuster UVs. Add stations on the
    # moving thigh to wrap around the hip without faceting the leather.
    count = old.shape[1]
    t = np.linspace(0, 1, count)
    extra = b.lod(np.arange(9, 26), np.array([5, 6, 7, 9, 10, 12, 14, 15, 17]))
    t = np.sort(np.r_[t, (extra + 0.5) / (count - 1)])
    corners = np.array([resample(c, t) for c in old])
    normal = unit(corners[0] - corners[-1])
    fit = smooth(0.162, 0.281, t) * (1 - smooth(0.670, 0.822, t))
    selected = fit > 0
    ease = np.full(len(t), b.lod(6.5, 7.3))
    ease += b.lod(2.4, 4.8) * np.exp(-(((t - 0.273) / 0.055) ** 2))
    ease += b.lod(2.5, 3.0) * np.exp(-(((t - 0.675) / 0.060) ** 2))
    ease += b.lod(0, 2.4) * np.exp(-(((t - 0.581) / 0.048) ** 2))
    ease -= b.lod(0.60, 1.20) * np.exp(-(((t - 0.512) / 0.061) ** 2))
    ease += 1.0 * np.exp(-(((t - 0.369) / 0.046) ** 2))
    # A wrap can be flush along one rail yet float above the other. Set
    # both independently, then smooth along the grain to bridge small folds.
    edges = []
    for edge in ((0, 3), (1, 2)):
        q = corners[list(edge)].mean(0)
        fitted = q.copy()
        fitted[selected] = seat(cloth, q[selected], normal[selected], ease[selected])
        correction = fair(fitted - q, b.lod(2, 1))
        edges.append(q + fit[:, None] * correction)
    low, high = edges
    crossover(b, cloth, low, high, t)
    return_to_band(b, cloth, low, high, normal, t)
    across = unit(high - low)
    middle = (low + high) * 0.5
    tangent = unit(np.gradient(middle, t, axis=0))
    face = unit(np.cross(tangent, across))
    normal = unit(normal + fit[:, None] * (face - normal))
    half = (3.0 - fit * 0.55)[:, None] * normal
    rows = []
    for k, points in enumerate((low + half, high + half, high - half, low - half)):
        rows.append(cut.place(points, "sling", resample(old[k], t), normal))
    for i, row in enumerate(rows):
        tile = "sling" if i == 0 else "strap-edge"
        cut.bridge(row, rows[(i + 1) % 4], tile, 1, 0, rotate=i == 0, wrap=False, us=t)
    cut.face([r[0] for r in rows], PROFILE, "strap-edge")
    cut.face([r[-1] for r in rows], PROFILE, "strap-edge", True)

    # A narrow, tensioned keeper starts under the main band. The lower
    # return sits behind the face of the diagonal, inside its upper welt.
    join = np.argmin(abs(t - 0.434))
    end = high[join] - across[join] * 6.0 - normal[join] * b.lod(1.1, 1.48)
    k = np.linspace(0, 1, b.lod(15, 10))
    u = k[:, None]
    direction = unit(np.array([0.921, 0, 0.39]))
    axis = unit((1 - u) * direction + u * normal[join])
    center = top + u * (end - top)
    center = fair(seat(cloth, center, axis, 3.75 + 0.4 * k + 0.47 * np.sin(np.pi * k) ** 2), 4)
    center += (1 - u) ** 4 * (top - center[0]) + u**4 * (end - center[-1])
    up = -unit(np.gradient(center, axis=0))
    edge = unit(np.cross(up, axis))
    axis = unit(np.cross(edge, up))
    turn = smooth(0.68, 1, k)[:, None]
    edge = unit(edge + turn * (tangent[join] - edge))
    axis = unit(axis + turn * (normal[join] - axis))
    strip = []
    for p, r, n in zip(center, edge, axis, strict=True):
        v = p + np.array([-11, 11, 11, -11])[:, None] * r
        v += np.array([1, 1, -1, -1])[:, None] * n * 1.85
        strip.append(cut.place(v, "stay", v, n))
    for i, (row, other) in enumerate(pairwise(strip)):
        for j in range(4):
            pair = [j, (j + 1) % 4]
            tile = "stabilizer" if j == 0 else "strap-edge"
            cut.bridge(row[pair], other[pair], tile, k[i], k[i + 1], wrap=False, flip=True)
    cut.face(strip[0], PROFILE, "strap-edge")
    cut.face(strip[-1], PROFILE, "strap-edge", True)
    return np.array(rows), np.array(strip), t


# Ease the four leather rails and the keeper after projection. The
# inside edge has a shorter path at the front hip crease. Keep the
# rear wrap, both belt anchors and the rigid equipment on their binds.
WRAP_PAINT = {
    ("masculine", "desktop"): (
        ("sling", 0, 13, [-14, 0, -27, -91, -53, 0, 0, 0, 0, -5, -92, -130, -70]),
        ("sling", 1, 12, [253, 0, 0, 0, 0, 47, 0, 0, 45]),
        ("sling", 2, 9, [245, 0, 103, 428, 64, 41, 0, 4, 112, 67, 24, 27, 0, 30]),
        ("sling", 3, 6, [156, 0, 0, 21, 0, 0, 123, 0, 0, 0, -6]),
    ),
    ("masculine", "mobile"): (
        ("sling", 0, 8, [-10, 0, 0, -90, 0, -72]),
        ("sling", 1, 9, [293, 797, 834, 897, 0, 164, 46]),
        ("sling", 2, 9, [205, 599, 666, 430]),
        ("sling", 3, 4, [28, 0, 0, 0, 0, 0, 0, 0, 110, 0, 63]),
        ("stay", 8, 0, [298]),
        ("stay", 9, 3, [84]),
    ),
    ("feminine", "desktop"): (
        ("sling", 0, 8, [876, 0, 0, 0, -75, -98, 0, -42, 0, 0, 0, 0, 0, 0, -75, -171, -187]),
        ("sling", 1, 13, [167, 0, 0, 0, 0, 9, 0, 173, 346, 119, 11]),
        ("sling", 2, 8, [99, 17, 0, 0, 0, 25, 54, 0, 0, 29, 31, 0, 0, 0, 0, 92]),
        ("sling", 3, 7, [91, 1291, 238, 0, 0, 0, 0, -65, -114]),
    ),
    ("feminine", "mobile"): (
        ("sling", 0, 4, [498, 0, 0, -60, 0, -149, 0, -51]),
        ("sling", 1, 7, [93, 366, 459, 1134, 1046, 733, 0, 195, 48]),
        ("sling", 2, 7, [50, 247, 452, 884, 885, 440, 0, 114]),
        ("sling", 3, 4, [636, 0, 0, 0, 0, -108, 0, 0, 136, 0, 0, 0, 0, -217]),
        ("stay", 8, 0, [553, 0, 0, 76]),
        ("stay", 9, 1, [-76, -97, 51]),
    ),
}


def component_weights(b, cut, fabric, points, faces, weights, rails, tab, t):
    """Project from the finished, skinned trousers, never the bare Body."""
    names = b.sk.names
    source = mesh_object("Trouser surface", points[fabric], faces.tolist())
    set_weights(source, names, weights[fabric])
    strip = Pattern(ITEM, "Left leather")
    start = rails[0, 0]
    strip.points = cut.points[start:]
    strip.faces = [tuple(v - start for v in f) for f in cut.faces if f[0] >= start]
    _, raw, _ = transfer(source, strip, names)
    thigh = b.j["leftUpperLeg"]
    # Keep the opposite anchor on the pelvis. The leather flexes
    # with the left thigh and the pelvis only. Average across the thickness.
    layer = raw[:, thigh]
    sling = rails - start
    keeper = tab - start
    for left, right in ((0, 3), (1, 2)):
        pair = sling[[left, right]]
        field = fair(layer[pair].mean(0), 1, 0.12)
        field += 0.011 * np.exp(-(((t - 0.281) / 0.054) ** 2))
        field *= smooth(0.14, 0.211, t) * (1 - smooth(0.78, 0.87, t))
        layer[pair] = field
    for left, right in ((0, 3), (1, 2)):
        pair = keeper[:, [left, right]]
        field = fair(layer[pair].mean(1), 2, 0.12)
        field += 0.010 * np.exp(-(((np.linspace(0, 1, len(field)) - 0.675) / 0.154) ** 2))
        field[0] = 0
        layer[pair] = field[:, None]
    paint_thigh(layer, WRAP_PAINT[b.base, b.tier], sling=sling, stay=keeper)
    out = np.zeros((len(cut.points), len(names)))
    out[:start] = weights[:start]
    out[start:, thigh] = layer
    out[start:, b.j["hips"]] = 1 - layer
    joints, amounts = clamp_and_normalize_skin_weights(None, out[start:])
    out[start:] = unpack_weights(joints, amounts, len(names))
    return out


def recut(b, cut, original):
    parts = original["parts"]
    p = original["v"] * 1000
    fabric = np.flatnonzero(np.isin(parts, FABRIC))
    assert np.array_equal(fabric, np.arange(len(fabric)))
    ff = original["f"][original["f"][:, 0] < len(fabric)]
    cloth = tree(p, ff)
    start = np.flatnonzero(parts == "sling")[0]
    stop = next(i for i, f in enumerate(cut.faces) if f[0] >= start)
    for stream in (cut.points, cut.native, cut.parts, cut.axis):
        del stream[start:]
    for stream in (cut.faces, cut.charts, cut.tiles):
        del stream[stop:]
    # Pull the plate in by 2.4 mm. Keep a small central boss in contact
    # with both sample cylinders, leaving their approved transforms intact.
    rack = np.flatnonzero(parts == "rack")
    for j in rack:
        depth = 0.35 if j == rack[-2] else 2.4
        if j < rack[len(rack) // 2 - 1] and p[j, 1] < b.hip - 35:
            depth = min(depth, b.lod(1.15, 0.68))
        if b.mobile and j in rack[:4]:
            depth = 0.2
        if j == rack[-1]:
            depth = b.lod(1.3, 0.34)
        cut.points[j] = p[j] - unit([0.495, 0, 0.869]) * depth

    old = p[parts == "sling"].reshape(4, -1, 3)
    top = p[parts == "stay"][:4].mean(0)
    d = unit([0.921, 0, 0.39])
    band = tree(p, original["f"][parts[original["f"][:, 0]] == "waist"])
    hit = band.ray_cast(top + 25 * d + [15, 0, -30], -d, 60)[0]
    top = np.asarray(hit) - d * 2.3
    rails, tab, t = tighten(cut, b, cloth, old, top)
    w = component_weights(b, cut, fabric, original["v"], ff, original["w"], rails, tab, t)
    v = np.asarray(cut.points) / 1000
    f, uv, tiles = cut.triangles()
    topology(v, f)
    # The sewn trouser, fittings and leather belt keep their previous
    # normals exactly. Average the smooth fans only on the new leatherwork.
    a, c, d = v[f].transpose(1, 0, 2)
    fn = unit(np.cross(c - a, d - a))
    n = np.zeros_like(v)
    for col in f.T:
        np.add.at(n, col, fn)
    n = unit(n)
    for _ in range(16):
        delta = np.maximum(0, 0.08 - (fn[:, None, :] * n[f]).sum(-1))
        for i, col in enumerate(f.T):
            np.add.at(n, col, fn * delta[:, i, None])
        n = unit(n)
    fixed = np.setdiff1d(np.arange(start), rack)
    n[fixed] = original["n"][fixed]
    return {
        "v": v,
        "f": f,
        "uv": uv,
        "n": n,
        "tiles": tiles,
        "w": w,
        "parts": np.asarray(cut.parts),
        "native": cut.native,
        "axis": cut.axis,
    }


def editable(work, b, cut, data):
    names = list(b.sk.names)
    arm = fresh_bind(
        {"names": names, "positions": b.pivots, "parents": [names[i] if i >= 0 else "" for i in b.sk.parents]}
    )
    arm["base"] = b.asset
    body = mannequin(b)
    obj = mesh_object(cut.name, data["v"], cut.faces)
    for child in (body, obj):
        child.parent = arm
        child.modifiers.new("Bind", "ARMATURE").object = arm
    body.hide_set(True)
    body.hide_render = True
    set_weights(obj, names, data["w"])
    for part in np.unique(cut.parts):
        group = obj.vertex_groups.new(name="Pattern_" + part)
        group.add(np.flatnonzero(data["parts"] == part).tolist(), 1.0, "REPLACE")
    obj.data.normals_split_custom_set_from_vertices((data["n"][:, [0, 2, 1]] * [1, -1, 1]).tolist())
    obj.data.materials.append(material(work / "maps" / ITEM / b.tier, ITEM))
    uv_map(obj.data, np.vstack(cut.charts))
    source_file(work, "explorer-" + ITEM, stem(ITEM, b.base, b.tier).removesuffix("_desktop"))


def bake(work, b):
    sidecars(work, b, ITEM)
    path = work / "wearables" / ("explorer-" + ITEM) / (stem(ITEM, b.base, b.tier) + ".glb")
    attrs, _, _ = read_primitive(read_glb(path), GARMENTS[ITEM][1])
    v = attrs["POSITION"].astype(float)
    parts = parts_for(work, b, ITEM, v)
    # Use the original rack pivots for trait projection. Otherwise the
    # rigid canisters would inherit part of the plate's small translation.
    rack = parts == "rack"
    original = measurements(work, b, ITEM)
    guide = np.array(original.points)[np.array(original.parts) == "rack"] / 1000
    delta = np.linalg.norm(v[rack, None] - guide[None], axis=2)
    v[rack] = guide[delta.argmin(1)].astype("f4")
    write_cage_bin(path.with_suffix(".cage.bin"), fitted_cage(b, ITEM, v, parts))


def main():
    output, action = sys.argv[sys.argv.index("--") + 1 :]
    work = Path(output)
    (work / "drafts").mkdir(parents=True, exist_ok=True)
    for base in BASES[:2]:
        for tier in TIERS:
            b = Form(base, tier)
            if action == "sidecars":
                bake(work, b)
            elif action == "draft" or (action == "source" and not b.mobile):
                cut = measurements(work, b, ITEM)
                raw = fit(work, b, ITEM)
                data = recut(b, cut, raw)
                np.savez(draft_file(work, b, ITEM), **data)
                if action == "source":
                    editable(work, b, cut, data)
                print(base, tier, action, len(data["f"]), flush=True)


if __name__ == "__main__":
    main()
