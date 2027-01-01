"""Blender fitting on the final body topology, with tailored seam weights."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python/avatar_rig_kit"))

import bpy
import numpy as np
from avatar_rig_kit._tooling import smooth, unit
from avatar_rig_kit._weights import unpack_weights
from avatar_rig_kit.garment_fitter import clamp_and_normalize_skin_weights
from patterns import GARMENTS, Pattern
from upper import bodice


def mesh_object(name, v, faces):
    mesh = bpy.data.meshes.new(name)
    zup = v[:, [0, 2, 1]] * [1, -1, 1]
    mesh.from_pydata(zup.tolist(), [], faces)
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), dtype=bool))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def set_weights(obj, names, w):
    obj.vertex_groups.clear()
    for name, col in zip(names, w.T, strict=True):
        vg = obj.vertex_groups.new(name=name)
        for vid in np.flatnonzero(col):
            vg.add([int(vid)], float(col[vid]), "REPLACE")


def mannequin(b):
    body = mesh_object("Body", b.v, b.f.tolist())
    body.data.normals_split_custom_set_from_vertices((b.n[:, [0, 2, 1]] * [1, -1, 1]).tolist())
    set_weights(body, b.sk.names, b.w)
    return body


def transfer(body, p, names):
    # Keep Blender's interpolation on the welded draft. A standard GLB
    # round trip before this step would split the islands and re-index the
    # body underneath the packed delete groups.
    import bmesh

    v = np.asarray(p.points) / 1000
    obj = mesh_object(p.name, v, p.faces)
    mesh = obj.data
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    dt = obj.modifiers.new(name="TransferSkinWeights", type="DATA_TRANSFER")
    dt.object = body
    dt.use_vert_data = True
    dt.data_types_verts = {"VGROUP_WEIGHTS"}
    dt.vert_mapping = "POLYINTERP_NEAREST"
    dt.layers_vgroup_select_src = "ALL"
    dt.layers_vgroup_select_dst = "NAME"
    bpy.ops.object.datalayout_transfer(modifier=dt.name)
    bpy.ops.object.modifier_apply(modifier=dt.name)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    boundary = sorted({v.index for e in bm.edges if e.is_boundary for v in e.verts})
    bm.free()
    if boundary:
        edge = obj.vertex_groups.new(name="_BoundaryLoops")
        edge.add(boundary, 1.0, "REPLACE")
        dt = obj.modifiers.new(name="TransferBoundaryNormals", type="DATA_TRANSFER")
        dt.object = body
        dt.use_loop_data = True
        dt.data_types_loops = {"CUSTOM_NORMAL"}
        dt.loop_mapping = "POLYINTERP_NEAREST"
        dt.vertex_group = edge.name
        dt.mix_factor = 0.28
        bpy.ops.object.modifier_apply(modifier=dt.name)
        obj.vertex_groups.remove(obj.vertex_groups["_BoundaryLoops"])
    mesh = obj.data
    w = np.zeros((len(v), len(names)))
    idx = {vg.index: names.index(vg.name) for vg in obj.vertex_groups if vg.name in names}
    for vert in mesh.vertices:
        for g in vert.groups:
            if g.group in idx:
                w[vert.index, idx[g.group]] = g.weight
    if w.sum(1).min() < 0.99:
        raise ValueError(f"Blender failed to transfer skin to {p.name}")
    n = np.zeros_like(v)
    loop_v = np.array([loop.vertex_index for loop in mesh.loops])
    loop_n = np.asarray([l.vector[:] for l in mesh.corner_normals])[:, [0, 2, 1]] * [1, 1, -1]
    np.add.at(n, loop_v, loop_n)
    return obj, w, unit(n)


def field_thigh(b, points):
    """Pelvis to femur along the sewn rise, in the Y-up draft frame (mm)."""
    x, y, z = points.T
    length = b.hip - b.knee
    t = (b.hip - y) / length
    offset = abs(x) / length
    medial = smooth(0.21, 0.027, offset)
    # Keep the supported seat and inner seam still under the belt. The
    # hanging cloth below the sling clears the pelvis at 58% of the femur.
    seat = smooth(0.229 + 0.117 * medial, 0.804 + 0.021 * medial, t)
    fly = np.interp(t, [0.12, 0.22, 0.38, 0.51], [0, 0.065, 0.239, 0.397])
    seat += (fly - seat) * smooth(-112, 47, z)
    seat += (1 - seat) * smooth(0.489, 0.583, t)
    # Let the back follow the hamstring below the seat. Taper toward
    # the inseam and outer sling so neither edge rolls under in a tuck.
    hamstring = smooth(-50, -96, z) * smooth(0.07, 0.17, offset) * smooth(0.40, 0.26, offset)
    seat += 0.4 * (1 - seat) * smooth(0.42, 0.58, t) * hamstring

    # Follow the Body's front crease, rolling off the medial seam. A
    # nearest-face transfer across that seam can pick the opposite leg.
    front = np.interp(
        t,
        [0.12, 0.22, 0.304, 0.396, 0.429, 0.491, 0.508, 0.556],
        [0, 0.065, 0.163, 0.455, 0.553, 0.837, 0.887, 1],
    )
    release = smooth(7, 85, z) * smooth(0.034, 0.16, offset)
    return seat + np.maximum(0, front - seat) * release


def field_flex(b, points):
    """Shin share of the knee bend in the Y-up draft frame (mm)."""
    x, y, z = points.T
    h = y - b.knee
    behind = smooth(12, -54, z + 12 + 0.27 * (abs(x) - b.joint["leftLowerLeg"][0]))
    front = smooth(-62, 62, -h)
    # A cubic on the compressed side folds the central faces back through
    # one another in a deep tuck. Spread the load evenly across the hollow.
    rear = np.clip(0.5 - h / b.pick(200, 186), 0, 1)
    return front + (rear - front) * behind


def regularize(p, b, transferred):
    w = transferred.copy()
    parts = np.asarray(p.parts)
    v = np.asarray(p.points)
    x, y, z = v.T
    ax = abs(x)

    def replace(mask, cols, blend=1):
        values = np.zeros_like(w)
        for j, c in cols.items():
            values[:, b.j[j]] = c
        factor = np.broadcast_to(blend, len(w))[mask, None]
        w[mask] = w[mask] * (1 - factor) + values[mask] * factor

    # The surface of the armhole spans the shoulder in an unbroken loop.
    # A nearest sample near a fold can belong to the opposing torso wall.
    # Solve the roll along the sleeve grain to remove this discontinuity.
    upper = np.isin(parts, ["trunk", "collar", "sleeve"])
    t = (ax - b.sh) / (b.elbow - b.sh)
    for side, sign in [("left", 1), ("right", -1)]:
        sleeve = (x * sign > 0) & (parts == "sleeve")
        shoulder = (x * sign > 0) & upper & ~sleeve
        u = 0.18 * smooth(b.sh * 0.42, b.sh * 0.79, ax) * smooth(b.ay - 135, b.ay - 57, y)
        rim = p.guides.get(f"armhole{sign}", [])
        u[rim] = 0.326
        replace(shoulder, {"upperChest": 1 - u, side + "Shoulder": u}, smooth(b.ay - 226, b.ay - 159, y))
        arm = np.interp(t, [-0.2, 0, 0.15, 0.33, 0.54, 0.72, 1], [0, 0.13, 0.39, 0.68, 0.90, 1, 1])
        arm += smooth(0.08, 0.85, (b.ay - y) / (b.s * 82)) * np.interp(
            t, [0, 0.15, 0.33, 0.54, 0.72], [0, 0.025, 0.037, 0.015, 0]
        )
        # Leave room for the biceps when the arm rests against the ribs.
        medial = smooth(0.14, 0.90, (b.ay - y) / (b.s * 82))
        arm -= medial * np.interp(t, [0, 0.15, 0.33, 0.50, 0.69, 0.85], [0, 0.018, 0.073, 0.123, 0.127, 0])
        if p.item == "tshirt":
            arm += medial * np.interp(
                t, [0, 0.33, 0.51, 0.60, 0.69, 0.75, 0.85], [0, 0, 0.085, 0.123, 0.137, 0.107, 0]
            )
        if p.item == "tech-jacket" and b.fem:
            arm -= medial * np.interp(t, [0.4, 0.6, 0.78, 0.89], [0, 0.042, 0.065, 0])
        arm = np.minimum(arm, 1)
        clav = 1 - arm
        # Spread the anterior elbow compression over the entire bend.
        elbow = (ax - b.elbow) / (b.wrist - b.elbow)
        reach = 0.24 + 0.39 * smooth(-22, 50, z - b.az - 0.12 * (y - b.ay))
        bend = smooth(-reach, reach, elbow)
        replace(sleeve, {side + "UpperArm": 1 - bend, side + "LowerArm": bend}, 1 - smooth(0.57, 0.77, elbow))
        replace(
            sleeve,
            {"upperChest": 1 - arm - clav, side + "Shoulder": clav, side + "UpperArm": arm},
            1 - smooth(0.68, 0.85, t),
        )
        if p.item == "ceramic-suit" and b.fem:
            ease = smooth(1.01, 1.28, t) * (1 - smooth(1.59, 1.80, t))
            replace(sleeve, {side + "Shoulder": 1}, 0.051 * medial * ease)
        if p.item == "tech-jacket":
            # Keep the long gauntlet away from the hips on a broad build.
            out = (
                smooth(0.89, 1.18, t)
                * (1 - smooth(1.82, 2.04, t))
                * b.pick(0.061, 0.058 + 0.022 * (1 - smooth(1.57, 1.74, t)))
                * medial
            )
            replace(sleeve, {side + "Shoulder": 1}, out)
    # Ease the jacket onto the same support as the equipment.
    # A rigid belt should not cut through the hem when the spine twists.
    if p.item in ("tshirt", "tech-jacket", "ceramic-suit"):
        # Spread flexion across the full flank. A sharp hip/chest
        # transition can fold the placket into itself in a deep tuck.
        high = b.ay - b.pick(236, 211)
        amount = ((y - b.hip - 24) / (high - b.hip - 24)).clip(0, 1)
        prime = smooth(high - 25, high + 21, y)
        replace(parts == "trunk", {"hips": 1 - amount, "upperChest": amount}, 1 - prime)
        replace(upper & (ax < 0.01) & ~np.isin(parts, ["sleeve"]), {"upperChest": 1}, prime)
    replace(np.isin(parts, ["buckle", "keeper", "waistband"]), {"hips": 1})
    replace(parts == "slider", {"upperChest": 1})
    if p.item == "ceramic-suit":
        replace(
            np.isin(parts, ["collar", "flange", "louvre"]) | ((ax < 0.01) & (y > b.ay - 175)),
            {"upperChest": 1},
        )
    field = p.item in ("field-pants", "boots")
    if field:
        thigh = field_thigh(b, v)
        flex = field_flex(b, v)
    else:
        # Keep the pressure suit's existing spread under its rigid plates.
        length = b.hip - b.knee
        behind = smooth(-0.13, 0.12, (-z - 12 - 0.32 * (ax - b.joint["leftLowerLeg"][0])) / length)
        reach = length * (0.16 + 0.50 * behind)
        flex = smooth(-reach, reach, b.knee - y)
        medial = smooth(0.24, 0.025, ax / length)
        thigh = smooth(0.075 + 0.25 * medial, 0.605 + 0.17 * medial, (b.hip - y) / length)
    for side, sign in [("left", 1), ("right", -1)]:
        on_side = x * sign > 0
        leg = np.isin(parts, ["seat", "trouser", "sling", "saddle"]) & on_side
        replace(
            leg,
            {"hips": 1 - thigh, side + "UpperLeg": thigh * (1 - flex), side + "LowerLeg": thigh * flex},
            1 if field else 0.94 * (1 - smooth(b.hip - 70, b.hip + 5, y)),
        )
        if p.item == "ceramic-suit":
            replace(parts == "seat", {"hips": 1}, smooth(b.hip - 109, b.hip - 70, y))
        replace(parts == "saddle", {"hips": 1})
        # Keep attached solids rigid across the moving belts.
        case = (parts == "case") & on_side
        replace(case, {"hips": 0.65, side + "UpperLeg": 0.35})
        replace((parts == "vial") & on_side, {"hips": 0.8, side + "UpperLeg": 0.2})
        shaft = on_side & np.isin(parts, ["strap", "shaft", "shoe"])
        if p.item == "boots":
            replace(shaft, {side + "LowerLeg": 1})
        else:
            replace(shaft, {side + "UpperLeg": 1 - flex, side + "LowerLeg": flex}, 0.84)
        foot = on_side & np.isin(parts, ["shoe", "tread", "ankle"])
        ankle = smooth(175, 52, y - 0.47 * (z + 60))
        if p.item == "boots":
            # Flex the instep below the tucked cuff. The shaft and the
            # trouser leg must keep the same shin pivot during toe-off.
            ankle *= 1 - smooth(95, 145, y)
        replace(foot, {side + "LowerLeg": 1 - ankle, side + "Foot": ankle}, 1 - smooth(180, 240, y))
    if p.item == "survey-cloak":
        replace(np.isin(parts, ["hood", "clasp", "train", "mantle"]), {"upperChest": 1})
        for rows, joints, weights in p.guides.get("binding", ()):
            w[rows] = 0
            w[np.ix_(rows, [b.j[j] for j in joints])] = weights
    for idx, triangle, bary in p.guides.get("badge", []):
        w[idx] = bary @ w[triangle]
    for idx, triangle, bary in p.guides.get("stays", []):
        w[idx] = bary @ w[triangle]
    if p.item == "ceramic-suit":
        # The fastener is riveted to the upper chest. Only the flexible
        # shoulder strap behind it should roll with a raised arm.
        replace(parts == "epaulette", {"upperChest": 1})
    j, s = clamp_and_normalize_skin_weights(None, w)
    return unpack_weights(j, s, w.shape[1])


def patterns(b, item):
    p = Pattern(item, GARMENTS[item][1])
    if item in ("tshirt", "tech-jacket", "ceramic-suit"):
        bodice(p, b)
    if item == "tech-jacket":
        from jacket import topstitch

        topstitch(p, b)
    if item in ("field-pants", "boots", "ceramic-suit"):
        from field import lower

        lower(p, b)
    if item == "ceramic-suit":
        from armour import armour

        armour(p, b)
    if item == "survey-cloak":
        from cloak import drape

        return drape(p, b)
    return [p]


def sewn_cage(b, item, vertices):
    """Keep the cut edge of a stiff facing from following individual skin facets."""
    from avatar_rig_kit.cage_baker import CageData, bake_cage

    if item == "survey-cloak":
        # Hang the folds and the uncaged train seam from a fixed neckline.
        # Let only the shoulder cap follow the deltoid on Slim and Broad.
        # Ease that projection out before the arm slit and keep the cloth
        # allowance in the bind residual rather than the face normal.
        angle = np.arctan2(vertices[:, 0], vertices[:, 2])
        neck = np.c_[0.059 * np.sin(angle), np.full(len(angle), b.top * 0.001 - 0.049), 0.057 * np.cos(angle)]
        x, y, z = vertices.T
        reach = b.pick(1.0, 0.847)
        across = np.abs(x) / reach
        rise = (y - b.ay * 0.001) / b.pick(1.0, 0.89)
        cap = smooth(0.178, 0.231, across) * (1 - smooth(0.34, 0.42, across))
        cap *= smooth(-0.021, 0.096, rise) * (1 - smooth(0.070, 0.151, np.abs(z) / reach))
        anchors = neck + (vertices - neck) * cap[:, None]
        cage = bake_cage(anchors, b.v, b.f, backend="blender")
        return CageData(cage.tri_idx, cage.bary, np.zeros_like(cage.normal_offset))
    cage = bake_cage(vertices, b.v, b.f, backend="blender")
    if item == "tech-jacket":
        # Use the same barycentric anchors as the underlying knit. Only
        # the lining conforms to changes of the local normal. The outer
        # loft remains in the CageProjector bind residual.
        x, _, z = (vertices * 1000).T
        facing = (1 - smooth(19, 55, abs(x))) * smooth(32, 46, z)
        change = np.clip(cage.normal_offset, -0.001, 0.001) - cage.normal_offset
        cage = CageData(cage.tri_idx, cage.bary, cage.normal_offset + change * facing)
    elif item == "ceramic-suit":
        # Hold the projected offset in the rigid shell, leaving a small
        # compliant normal allowance for the underlying pressure layer.
        cage = CageData(cage.tri_idx, cage.bary, np.clip(cage.normal_offset, -0.001, 0.001))
    return cage


def fit(p, b, body):
    obj, w, n = transfer(body, p, b.sk.names)
    w = regularize(p, b, w)
    for ids, face in p.guides.get("polish", []):
        n[ids] = unit(face * 0.92 + n[ids] * 0.08)
    if "polish" in p.guides:
        obj.data.normals_split_custom_set_from_vertices((n[:, [0, 2, 1]] * [1, -1, 1]).tolist())
    f, uv, tiles = p.triangles()
    return obj, {
        "v": np.asarray(p.points) / 1000,
        "n": n,
        "f": f,
        "uv": uv,
        "tiles": tiles,
        "parts": np.asarray(p.parts),
        "w": w,
    }
