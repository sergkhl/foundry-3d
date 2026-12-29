"""Offline geometry, contact, pose, texture and round-trip checks for the studio bust."""

from __future__ import annotations

import itertools
import json
import math
import subprocess
import sys

import numpy as np

from avatar_rig_kit._face3d import ARKIT_NAMES as CHANNELS
from avatar_rig_kit._gnm_detail import (
    check_extras,
    coverage_metrics,
    crown_silhouette,
    data_metrics,
    ear_visibility,
    garment_metrics,
    jaw_metrics,
    strand_metrics,
    wrinkle_metrics,
)
from avatar_rig_kit._gnm_export import (
    KTX_LINEAR,
    KTX_SRGB,
    load_glb,
    resident_bytes,
    unpacked_parts,
)
from avatar_rig_kit._gnm_eyes import IRIS_MM, IRIS_UV_CENTER, IRIS_UV_RADIUS
from avatar_rig_kit._gnm_hair import HAIR_PARTS
from avatar_rig_kit._gnm_io import (
    CHECKPOINTS,
    CLIPS,
    DECODED,
    ENV,
    EYE_ANCHOR,
    GLB,
    KTX_DIR,
    PACKED,
    QA_PLATES,
    RAW_GLB,
    ROUNDTRIP,
    WORK,
    Frame,
    Head,
    cache,
    cameras,
    check_reference,
    check_style,
    checkpoint,
    dump,
    fitted_cameras,
    read_part,
    record,
    reference_path,
    sha,
    style_path,
    turntable,
)
from avatar_rig_kit._gnm_lips import LIP_CONTROLS as _LIP_CONTROLS
from avatar_rig_kit._gnm_lips import (
    ORAL_CENTER,
    ORAL_LINING_RECT,
    WET_RADII,
    _lip_rings,
    contact_pairs,
    contact_points,
    contact_segments,
    lip_support,
)
from avatar_rig_kit._gnm_plates import EXPRESSIONS, SPEECH_CLOSEUP, VISEMES, checked_render
from avatar_rig_kit._gnm_rig import MOTION_BONES
from avatar_rig_kit._gnm_runtime import SWEEPS, groom_studies, three_playback
from avatar_rig_kit._portrait import (
    OrthographicCamera,
    Part,
    anchors,
    bary,
    blender_coords,
    boundaries,
    mix,
    normals,
    pixels,
    require,
    sample,
    transported_normals,
    unit,
)
from avatar_rig_kit._wearable_geometry import TriangleIndex
from avatar_rig_kit.hair_card_gen.atlas_baker import ATLAS_LANES
from avatar_rig_kit.portrait_face import (
    CONJUNCTIVA_COLOR,
    aperture_mask,
    concha_weight,
    deform,
    feature_loops,
    gaze_rotation,
    lip_contact_rows,
    lip_faces,
    lip_margin,
    nostril_pockets,
    surface_clearance,
    triangle_distance_squared,
)
from avatar_rig_kit.portrait_skin import _vermilion_masks


def roundtrip_check():
    """Check each stream, including proxy normals and empty accessory channels."""
    from avatar_rig_kit._gltf import Document, hierarchy
    from avatar_rig_kit.normalize_humanoid_rig import _audit_rig

    src, dst = (Document.read(p) for p in (RAW_GLB, ROUNDTRIP))
    packed, payload = load_glb(PACKED)
    audit = json.loads((WORK / "packing.json").read_text())["verification"]
    require(audit["ok"] and audit["hasMeshopt"] and audit["hasBasisu"], "Invalid packed GLB")
    require(PACKED.stat().st_size == audit["bytes"] <= 6_000_000, "GLB exceeds 6 MB")
    memory = resident_bytes(packed, audit["vram"]["block8bppBytes"])
    require(memory["totalBytes"] <= 22_000_000, "Studio scene memory limit exceeded")
    require(memory["denseMorphBytes"] / 2**20 <= 5.8, "Morph memory limit exceeded")
    require(
        memory["activeMorphBytes"] / 2**20 <= 4.5 and memory["reclaimableMorphBytes"] >= 1_330_000,
        "Active morph memory limit exceeded",
    )
    require(memory["microStrandBytes"] == 90_112, "Strand data missing from residency")
    require(
        audit["geometry"]["maxSkinJoints"] <= 96 and audit["geometry"]["maxWeightsPerVertex"] <= 4,
        "Skin joint budget exceeded",
    )
    require(len(packed["extensions"]["VRMC_springBone"]["springs"]) == 7, "Expected seven drape chains")
    split = audit["geometry"]["splitHead"]
    require(
        split["vertices"] <= 7000
        and split["morphTargetCount"] == 52
        and split["morphAttributes"] == ["POSITION"],
        "Split head contract violation",
    )
    errors = []
    rig = _audit_rig(packed, *hierarchy(packed["nodes"]), errors, bust=True)
    require(not errors, str(errors))
    require(src.data["extensions"] == packed["extensions"], "VRM metadata lost during packing")
    check_extras(RAW_GLB, src.data)
    check_extras(ROUNDTRIP, dst.data)
    encoded = check_extras(PACKED, packed)
    require(tuple(packed["meshes"][0]["extras"]["targetNames"]) == CHANNELS, "ARKit order changed")
    require(tuple(a["name"] for a in packed["animations"]) == CLIPS, "Clip mismatch")
    for tex in packed["images"]:
        view = packed["bufferViews"][tex["bufferView"]]
        i = view.get("byteOffset", 0)
        embedded = payload[i : i + view["byteLength"]]
        require(
            embedded == (KTX_DIR / (tex["name"].removesuffix("_data") + ".ktx2")).read_bytes(),
            "KTX2 payload changed for " + tex["name"],
        )
        subprocess.run(
            ["ktx", "validate", "--gltf-basisu", "--warnings-as-errors", "--stdin"],
            input=embedded,
            check=True,
        )

    comparisons = 0

    def same(i, j, sem):
        nonlocal comparisons
        a, b = src.array(i), dst.array(j)
        require(a.shape == b.shape and np.array_equal(a, b), "Round-trip mismatch " + sem)
        comparisons += 1

    same(src.data["skins"][0]["inverseBindMatrices"], dst.data["skins"][0]["inverseBindMatrices"], "binds")
    for m, n in zip(src.data["meshes"], dst.data["meshes"], strict=True):
        for p, q in zip(m["primitives"], n["primitives"], strict=True):
            require(p["extras"] == q["extras"], "Lost primitive name")
            for sem, i in p["attributes"].items():
                same(i, q["attributes"][sem], sem)
            # Triangle codecs may rotate corners without changing the face.
            a, b = (d.array(t["indices"]).reshape(-1, 3) for d, t in ((src, p), (dst, q)))
            require(
                np.logical_or.reduce([(np.roll(a, k, axis=1) == b).all(1) for k in range(3)]).all(),
                "Triangle topology changed",
            )
            comparisons += 1
            for t, u in zip(p.get("targets", []), q.get("targets", []), strict=True):
                same(t["POSITION"], u["POSITION"], "morph")
    for a, b in zip(src.data["animations"], dst.data["animations"], strict=True):
        require(a["channels"] == b["channels"], "Animation bindings changed")
        for s, t in zip(a["samplers"], b["samplers"], strict=True):
            same(s["input"], t["input"], "times")
            same(s["output"], t["output"], "quaternions")
    three_playback(memory)
    dump(
        WORK / "roundtrip.json",
        {
            "accessorComparisons": comparisons,
            "rig": rig,
            "memory": memory,
            "microStrands": strand_metrics(encoded, unpacked_parts()[0]),
            "hairAlpha": coverage_metrics(),
            "dataMaps": data_metrics(),
            "verified": True,
        },
    )
    print("Verified", comparisons, "accessors,", memory["totalBytes"], "scene bytes")


def raster_contact(cam, part, deformation, origin, size, scale):
    p = deform(part, deformation)
    xy = (cam.project(p) - origin) * scale
    z = cam.camera(p)[:, 2]
    width, height = (size * scale).astype(int)
    depth = np.full((height, width), np.inf, dtype=float)
    for y, x, i, w in pixels(xy[part.faces], width, height):
        np.minimum.at(depth, (y, x), cam.depths(z[part.faces[i]], w))
    return depth


def exposed(cam, parts, names, expr, scale=2):
    # The full projected component bounds, including behind the jaw. No
    # aperture mask that could silently hide a protrusion elsewhere.
    charts = [cam.project(deform(parts[n], expr)) for n in names]
    xy = np.concatenate(charts)
    origin = np.floor(xy.min(0)) - 2
    size = (np.ceil(xy.max(0)) + 2 - origin).astype(int)
    support = raster_contact(cam, parts["Head"], expr, origin, size, scale)
    channels = {name: raster_contact(cam, parts[name], expr, origin, size, scale) for name in names}
    return {k: int(np.count_nonzero(z < support - 1.0e-7)) for k, z in channels.items()}


ORAL = ("Teeth_Gums_Upper", "Teeth_Gums_Lower", "Tongue")
EYES = ("Eye_Interior_L", "Eye_Interior_R", "Eye_Cornea_L", "Eye_Cornea_R", "Eye_Conjunctiva", "Eye_Caruncle")


_MATCHED_SEALS = {
    "matchedHalf": {"jawOpen": 0.5, "mouthClose": 0.5},
    "matchedFull": {"jawOpen": 1.0, "mouthClose": 1.0},
}


def contact_scan():
    parts = {p.name: p for p in unpacked_parts()}
    cams = {
        "front": cameras()[0],
        "fittedRight": cameras()[1],
        **{str(yaw): turntable(yaw) for yaw in (36, -36, -68, 90, -90)},
        "above": turntable(0, pitch=25),
        "below": turntable(0, pitch=-26),
    }
    result = {}
    for name, c in cams.items():
        blink = EXPRESSIONS["Blink"]
        close = EXPRESSIONS["Mouth close"]
        row = {
            "blink": exposed(c, parts, EYES, blink),
            "blinkWithSmile": exposed(c, parts, EYES, {**blink, **EXPRESSIONS["Smile"]}),
            "mouthClose": exposed(c, parts, ORAL, close),
            "neutralMouth": exposed(c, parts, ORAL, {}),
            "PBM": exposed(c, parts, ORAL, VISEMES["PBM"]),
            "halfJawFullClose": exposed(c, parts, ORAL, {"jawOpen": 0.5, "mouthClose": 1.0}),
            **{k: exposed(c, parts, ORAL, pose) for k, pose in _MATCHED_SEALS.items()},
        }
        print(name, {k: sum(v.values()) for k, v in row.items()}, flush=True)
        result[name] = row
    controls = {
        "neutralEyes": exposed(cams["front"], parts, EYES, {}),
        "jawOpen": exposed(cams["front"], parts, ORAL, EXPRESSIONS["Jaw open"]),
        "smile": exposed(cams["front"], parts, ORAL, EXPRESSIONS["Smile"]),
        "tongueOut": exposed(cams["front"], parts, ORAL, {"tongueOut": 1.0}),
    }
    print(controls)
    dump(WORK / "contact.json", {"resolutionScale": 2, "views": result, "positiveControls": controls})


def piercing_depth_mm(surface, tri, strips):
    """Intersect every lengthwise edge and centerline with the deformed skin.

    The root itself is in the triangle by design. Report distance from the
    follicle to any secondary penetration, ignoring sub-micron roundoff.
    """
    spans = np.concatenate((strips, 0.5 * (strips[:, :, 1:] + strips[:, :, :-1])), axis=2)
    start = spans[:, :-1].reshape(-1, 3)
    end = spans[:, 1:].reshape(-1, 3)
    root = np.broadcast_to(spans[:, :1], spans[:, :-1].shape).reshape(-1, 3)
    corners = surface[tri]
    subset = ((corners.max(1) >= start.min(0) - 0.012) & (corners.min(1) <= start.max(0) + 0.012)).all(1)
    corners = corners[subset]
    overlap = (
        (np.maximum(start, end)[:, None] >= corners.min(1) - 1.0e-8)
        & (np.minimum(start, end)[:, None] <= corners.max(1) + 1.0e-8)
    ).all(2)
    ii, jj = np.where(overlap)
    if not len(ii):
        return np.empty(0)
    a, b, c = corners[jj].transpose(1, 0, 2)
    x = start[ii] - a
    direction = end[ii] - start[ii]
    edge1, edge2 = b - a, c - a
    h = np.cross(direction, edge2)
    det = np.sum(edge1 * h, axis=1)
    r = np.divide(1.0, det, out=np.zeros_like(det), where=abs(det) > 1.0e-16)
    q = np.cross(x, edge1)
    u, v = r * np.sum(x * h, axis=1), r * np.sum(direction * q, axis=1)
    t = r * np.sum(edge2 * q, axis=1)
    hit = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t >= 0.0) & (t <= 1.0) & (r != 0)
    dist = np.linalg.norm(start[ii] - root[ii] + t[:, None] * direction, axis=1) * 1e3
    return dist[hit & (dist > 0.001)]


def face_checks():
    """Exercise the Blender face3d_qa probes on the actual decoded skin."""
    import bpy

    from avatar_rig_kit import face3d_qa as qa

    bpy.ops.wm.read_factory_settings(use_empty=True)
    frame, parts = Frame(), unpacked_parts()
    face = parts[0]
    mesh = bpy.data.meshes.new("Decoded neutral")
    world = frame.world(face.xyz)
    mesh.from_pydata(blender_coords(world).tolist(), [], face.faces.tolist())
    mesh.update()
    obj = bpy.data.objects.new("Head", mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.shape_key_add(name="Basis", from_mix=False)
    for k, d in zip(CHANNELS, face.morph, strict=True):
        key = obj.shape_key_add(name=k, from_mix=False)
        value = blender_coords(frame.world(face.xyz + d))
        key.data.foreach_set("co", value.astype(np.float32).ravel())
    bpy.context.view_layer.update()
    report = {"checks": {}, "metrics": {}}
    checks = report["checks"]
    basis, deltas = qa._read_shapes(mesh.shape_keys, report)
    checks["canonicalOrder"] = tuple(deltas) == tuple(qa.ARKIT_NAMES) == CHANNELS
    checks["distinct"] = len({d.tobytes() for d in deltas.values()}) == 52
    checks["positionAgreement"] = all(
        np.allclose(deltas[k], blender_coords(d @ frame.rotation.T), atol=2.0e-7, rtol=0.0)
        for k, d in zip(CHANNELS, face.morph, strict=True)
    )
    # The BVH sweeps the actual head shell, independent of the teeth and
    # tongue. Its mouth origin comes from the fitted inner vermilion ring.
    lip, rolled = lip_contact_rows(Head(), face)
    center = world[lip.perimeter()].mean(0)
    # Preserve the original 50 mm whole-head heuristic alongside exact
    # separation of homologous points on the upper and lower lip margins.
    frame_info = {"head_cx": float(center[0]), "mouth_z": float(center[1])}
    legacy = {"checks": {}, "metrics": {}}
    qa._check_mouth(obj, {"parts": {"head_shell": list(range(len(basis)))}, "head_frame": frame_info}, legacy)
    report["wholeHeadProbe"] = legacy
    contact = {}
    for name, expr in {
        "neutral": {},
        "closure": {"mouthClose": 1.0},
        "open": {"jawOpen": 1.0},
        "PBM": VISEMES["PBM"],
        **_MATCHED_SEALS,
    }.items():
        # The inner margin rolls behind the opposing lip at a full
        # press. Verify contact on the exposed lower fold there.
        rim = contact_points(frame.world(deform(face, expr)), rolled if name in ("closure", "PBM") else lip)
        distances = np.linalg.norm(rim[0] - rim[1], axis=1) * 1000
        contact[name] = {
            "centerMm": float(distances[len(distances) // 2]),
            "maxMm": float(distances.max()),
            "meanMm": float(distances.mean()),
        }
    report["metrics"]["lipContact"] = contact
    checks["lipContact"] = (
        all(row["maxMm"] < 0.001 for key, row in contact.items() if key != "open")
        and contact["open"]["centerMm"] > 10.0
    )
    total = sum(len(p.xyz) for p in parts if p.morph is not None)
    budget = qa.split_budget(total, len(deltas), 0)
    checks["splitHead"] = budget["passed"] and budget["head_morph_vram_mib"] <= 5.8
    report["metrics"]["split"] = budget
    poses = [*speech_poses().values(), *lid_combinations().values(), *({k: 1} for k in CHANNELS)]
    groom = report["groom"] = groom_studies(parts, expressions=poses)
    checks["groom"] = (
        groom["minCrownClearanceMm"] >= 0.2
        and groom["minScalpClearanceMm"] >= 0.2
        and groom["buriedCrownVertices"] == 0
        and groom["buriedCrownTriangles"] == groom["invertedCardTriangles"] == 0
        and groom["staticIntersections"] == groom["intersections"] == 0
        and groom["garmentIntersections"] == 0
        and groom["maxSeamGapMm"] == 0.0
        and groom["expressionIntersections"] == groom["flyawayIntersections"] == 0
        and groom["expressionPoses"] == len(poses)
        and groom["combinedFrames"] == groom["frames"]
        and groom["combinedIntersections"] == groom["combinedFlyawayIntersections"] == 0
        and groom["extremePoses"] == 2 * len(SWEEPS) * len(poses)
        and groom["extremeIntersections"] == 0
        and groom["shoulderFlyaways"] == 16
        and groom["frames"] == record("runtime")["frames"]
    )
    report["legacyVerifier"] = qa.verify_glb(ROUNDTRIP, check_split_head=True)
    report["scope"] = (
        "Blender shape and BVH probes on the decoded skin, full primitive count for split_budget. "
        "The legacy GLB convenience verifier expects one material and two single-primitive meshes "
        "named Head and Body. This bust has Body_Bust, independent Hair and material-specific draws."
    )
    print("Face QA", checks, contact)
    dump(WORK / "face.json", report)
    require(all(checks.values()), "Blender face checks failed")


def surface_edges_intersect(source, target, pose):
    """Count real finite edge/triangle crossings, including hidden oral geometry."""
    import trimesh

    s = trimesh.Trimesh(deform(source, pose), source.faces, process=False)
    t = trimesh.Trimesh(deform(target, pose), target.faces, process=False)
    a, b = s.vertices[s.edges_unique].transpose(1, 0, 2)
    extent = np.linalg.norm(b - a, axis=1)
    location, ray, _ = t.ray.intersects_location(a, unit(b - a), multiple_hits=False)
    distance = np.linalg.norm(location - a[ray], axis=1)
    return int(np.sum((distance > 1.0e-8) & (distance < extent[ray] - 1.0e-8)))


def lid_combinations():
    """Challenge the medial fold during a glance and the corners at closure."""
    # The lower brow rolls over its follicles when both elevators
    # contract. Separate ARKit channels miss this combined contact.
    combos = {"browRaise": {"browInnerUp": 1.0, "browOuterUpLeft": 1.0, "browOuterUpRight": 1.0}}
    for weight in (0.25, 0.5, 0.75, 1.0):
        # Both orbicularis actions can load the same inferior socket wall.
        combos[f"eyeSquintWithCheek/{weight}"] = {
            action + side: weight for side in ("Left", "Right") for action in ("eyeSquint", "cheekSquint")
        }
        up = {"eyeLookUp" + side: weight for side in ("Left", "Right")}
        for wide in (0.25, 0.5, 0.75, 1.0):
            combos[f"up/{weight}/wide/{wide}"] = {**up, "eyeWideLeft": wide, "eyeWideRight": wide}
        for action in ("browDown", "cheekSquint", "eyeSquint", "eyeLookIn", "eyeLookOut"):
            combos[f"up/{weight}/{action}"] = {**up, action + "Left": 1.0, action + "Right": 1.0}
    for direction in ("Up", "Down", "In", "Out"):
        for weight in (0.25, 0.5, 0.75):
            expr = {"eyeLook" + direction + side: weight for side in ("Left", "Right")}
            blink = {key: 1 - weight for key in EXPRESSIONS["Blink"]}
            combos[f"eyeLook{direction}/blink/{weight}"] = {**expr, **blink}
    for blink in (0.80, 0.85, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99, 0.995):
        combos[f"blink/{blink}"] = {key: blink for key in EXPRESSIONS["Blink"]}
    return combos


def fiber_contact(parts):
    head = parts["Head"]
    cases = [*EXPRESSIONS.items(), *((name, {name: 1.0}) for name in CHANNELS)]
    probes = [("blink", EXPRESSIONS["Blink"]), ("brow", EXPRESSIONS["Brows down"])]
    probes += [(k, {k: 1.0}) for k in CHANNELS if k.startswith(("eye", "cheek", "brow"))]
    cases.extend(
        (f"{name}@{t}", {k: t * v for k, v in w.items()}) for name, w in probes for t in (0.25, 0.5, 0.75)
    )
    cases.extend(lid_combinations().items())
    result = {}
    for part in parts.values():
        if not part.name.startswith(("Eyelash", "Eyebrow")):
            continue
        info = cache("bind_" + part.name)
        idx, w, roots, grid = (info[k] for k in ("idx", "weights", "roots", "grid"))
        require(w.min() > -1.0e-6 and np.allclose(w.sum(1), 1.0), "Root outside its triangle")
        projected = bary(head.xyz[idx], w)
        offset = part.xyz[roots] - projected
        error = part.morph[:, roots] - bary(head.morph[:, idx], w)
        worst = float(1000 * np.linalg.norm(error + offset[None], axis=2).max())
        residual = 0
        corrections = {}
        for tag, weights in cases:
            strips = deform(part, weights).reshape(*grid, 3)
            skin = deform(head, weights)
            dist = piercing_depth_mm(skin, head.faces, strips)
            if len(dist):
                corrections[tag] = round(float(dist.max()), 5)
            residual += len(dist)
        result[part.name] = {
            "roots": len(idx),
            "maxRootGapMm": worst,
            "poses": len(cases),
            "skinCrossings": residual,
            "crossingsByPoseMm": corrections,
        }
    return result


def material_samples(h, head):
    """Bilinear probes using the shipping UVs and decoded KTX2 data channels."""
    import cv2
    from PIL import Image

    with Image.open(DECODED / "skin_orm_sss.png") as image:
        orm = np.array(image, float) / 255
        values = sample(orm, head.uv * image.size - 0.5)
        centers = sample(orm, head.uv[head.faces].mean(1) * image.size - 0.5)
    source = head.source
    master = read_part("Head")
    x, y, z = (Frame().local(head.xyz) * 1000).T
    tx, ty, tz = (h.xyz[source] * 1000).T
    fields = cache("skin_fields")
    depth = fields["vertex_depth_mm"][source]
    ears = h.g["ears"][source]
    # The GNM group straddles the red border. Select vertices and face
    # centers by photographed pigment, independent of the decoded material.
    # Stay past the full lip falloff and one ORM row onto the skin.
    wet = lip_margin(2048, h, master)
    chart = fields["zones"]
    pigment, _, _ = _vermilion_masks(fields["rgb"], chart[..., 3], wet, chart[..., 5], chart[..., 1])
    region = (pigment > 0.5).astype(np.uint8)
    distance = cv2.distanceTransform(region, cv2.DIST_L2, 5) - cv2.distanceTransform(
        1 - region, cv2.DIST_L2, 5
    )
    uv = np.vstack((master.uv, master.uv[head.faces].mean(1))) * 2048 - 0.5
    samples = np.vstack((values, centers))
    inset = sample(distance, uv)
    exterior = uv[:, 1] > 2048 * 0.10
    probes = {
        "outerLip": samples[exterior & (inset >= 10) & (sample(wet, uv) < 0.05)],
        "cutaneousLip": samples[exterior & (inset <= -3) & (inset >= -7)],
    }
    vermilion = (h.g["upper_lip"] | h.g["lower_lip"])[source] & (master.uv[:, 1] > 0.10)
    zones = {
        "wetMargin": np.unique(feature_loops(h)[2].anchored(head).perimeter()),
        "pinkReturn": cache("bind_Mucosa")["wet"],
        "cavity": cache("bind_Mucosa")["inner"],
        "concha": concha_weight(*(h.xyz[source] * 1000).T) * ears > 0.8,
        "helix": ears & (abs(x) > 74),
        "earlobe": ears & (y < -30),
        "alae": (abs(x) > 7) & (abs(x) < 18) & (y > -48) & (y < -35) & (z > 30),
        "columella": (abs(tx) < 10) & (ty >= 254) & (ty <= 260.5) & (tz > 122),
        "lipFront": vermilion & (z > 39),
        "solidSkull": (y > 40) & (z > 0),
    }
    probes.update({name: values[indices] for name, indices in zones.items()})
    result = {}
    for name, data in probes.items():
        require(len(data) > 0, "Missing skin probes for " + name)
        result[name] = {"samples": len(data)}
        if name in ("helix", "earlobe", "alae", "lipFront", "solidSkull"):
            result[name]["rayDepthMm"] = dict(
                zip(
                    ("p25", "median", "p75"),
                    np.percentile(depth[zones[name]], [25, 50, 75]).tolist(),
                    strict=True,
                )
            )
        for channel, v in zip(("ao", "roughness", "thickness", "oil"), data.T, strict=True):
            result[name][channel] = {
                "min": float(v.min()),
                "median": float(np.median(v)),
                "max": float(v.max()),
            }
    return result


def nostril_metrics(h, head):
    """Check both nasal pockets on the decoded mesh and its shipping texture charts."""
    from PIL import Image

    inside, rim = nostril_pockets(h)
    fixed = np.r_[rim, h.landmarks[inside[h.landmarks]]]
    require(np.isin(fixed, head.source).all(), "Lost a nasal landmark or rim vertex")
    pocket = inside[head.source]
    faces = head.faces[pocket[head.faces].any(1)]
    core = faces[pocket[faces].all(1)]
    uv = head.uv[core].mean(1)
    with Image.open(DECODED / "skin_albedo.png") as image:
        rgb = sample(np.asarray(image), uv * image.size - 0.5)[:, :3]
    with Image.open(DECODED / "skin_orm_sss.png") as image:
        orm = sample(np.asarray(image), uv * image.size - 0.5) / 255
    sides = {}
    for side, sign in (("left", 1), ("right", -1)):
        selected = (sign * h.xyz[head.source[core], 0] > 0).all(1)
        require(selected.any(), "No recessed triangles in the " + side + " nostril")
        ao, rough, trans, oil = orm[selected].T
        sides[side] = {
            "samples": int(selected.sum()),
            "maxSrgb": rgb[selected].max(0).tolist(),
            "ao": [float(ao.min()), float(ao.max())],
            "roughness": [float(rough.min()), float(rough.max())],
            "maxTransmission": float(trans.max()),
            "maxOil": float(oil.max()),
        }

    # Include the transition to the exterior. A thin shelf can fold across
    # the opening under sneer, even when the neutral mesh is well separated.
    poses = _contact_poses().values()
    neutral = head.xyz[faces] * 1000
    edges = np.diff(neutral[:, [0, 1, 2, 0]], axis=1)
    reference = unit(np.cross(edges[:, 0], edges[:, 1]))
    hits, min_dot = 0, 1.0
    for pose in poses:
        p = deform(head, pose) * 1000
        mesh, patch = p[head.faces], p[faces]
        a, b, c = patch.transpose(1, 0, 2)
        normal = unit(np.cross(b - a, c - a))
        min_dot = min(min_dot, float((reference * normal).sum(1).min()))
        for i, j in TriangleIndex(mesh).pairs(patch.min(1), patch.max(1)):
            adjacent = (faces[i, :, None] == head.faces[j, None, :]).any((1, 2))
            d2 = triangle_distance_squared(patch[i[~adjacent]], mesh[j[~adjacent]])
            hits += int((d2 <= 1e-12).sum())
    return {
        "sides": sides,
        "maxEdgeMm": float(np.linalg.norm(edges, axis=2).max()),
        "poses": len(poses),
        "minNormalDot": min_dot,
        "intersections": hits,
    }


def commissure_metrics(h, head):
    """Inspect the actual compressed color and occlusion on both outer returns."""
    from PIL import Image

    with Image.open(DECODED / "skin_albedo.png") as tex:
        rgb = np.asarray(tex)
    with Image.open(DECODED / "skin_orm_sss.png") as tex:
        ao = np.asarray(tex)[..., 0]
    loops = _lip_rings(h).anchored(head)
    corners = {}
    for side, sel in (("L", slice(0, 5)), ("R", slice(-5, None))):
        # Sample both lips all the way out to the fourth ring, including
        # face interiors where the old shadow survived vertex-only tests.
        vertices = np.unique(np.concatenate([band[:, sel].ravel() for band in loops]))
        faces = head.faces[np.isin(head.faces, vertices).all(1)]
        # Cover short edges as well as centers, at sub-texel intervals
        # on the final (repacked) chart.
        chart = head.uv[faces]
        longest = (np.ptp(chart, axis=1) * rgb.shape[1::-1]).max()
        n = int(np.ceil(2 * longest))
        i, j = np.tril_indices(n + 1)
        grid = np.column_stack((n - i, i - j, j)) / n
        uv = (grid @ chart).reshape(-1, 2)
        colors = sample(rgb, uv * rgb.shape[1::-1] - 0.5)
        occlusion = sample(ao, uv * ao.shape[1::-1] - 0.5)
        corners[side] = {
            "vertices": len(vertices),
            "triangles": len(faces),
            "samples": len(uv),
            "minRgb": colors.min(0).tolist(),
            "minAo": float(occlusion.min() / 255),
        }
    lining = cache("bind_Mucosa")
    chart = head.uv[lining["faces"]].reshape(-1, 2)
    lo, hi = np.array(ORAL_LINING_RECT).reshape(2, 2)
    ellipse = (head.uv[lining["wet"]] - ORAL_CENTER) / WET_RADII
    edge, wet = (head.normal[lining[key]] for key in ("lip", "wet"))
    # Measure each actual opposing pair once. The two extra knots on
    # the upper lip subdivide existing edges. The shared tips stay shut.
    upper, lower = contact_pairs(loops.row(0))
    opened = deform(head, {"jawOpen": 1})
    gaps = np.linalg.norm(opened[upper[1:-1]] - opened[lower[1:-1]], axis=1) * 1000
    shape = Frame().local(head.xyz) * 1000
    seam = shape[upper[::-1]]
    x, y, z = shape.T
    height = y - np.interp(x, seam[:, 0], seam[:, 1])
    depth = z - np.interp(x, seam[:, 0], seam[:, 2])
    center = (abs(x) < 7) & (z > 30) & (abs(height) < 12)
    return {
        "corners": corners,
        "jawMedianGapMm": float(np.median(gaps)),
        "jawMaxGapMm": float(gaps.max()),
        "upperProjectionMm": float(depth[center & (height > 0)].max()),
        "lowerProjectionMm": float(depth[center & (height < 0)].max()),
        "outsideLiningRect": int(np.count_nonzero((chart < lo) | (chart > hi))),
        "maxWetEllipseError": float(abs(np.linalg.norm(ellipse, axis=1) - 1).max()),
        "minSeamNormalDot": float((edge * wet).sum(1).min()),
    }


def scleral_color(side):
    """Verify the narrow tissue transition after Basis compression."""
    from PIL import Image

    with Image.open(DECODED / f"eye_{side}.png") as tex:
        rgb = np.asarray(tex)[..., :3]
    y, x = np.indices(rgb.shape[:2])
    u, v = IRIS_UV_CENTER
    r = np.hypot((x + 0.5) / rgb.shape[1] - u, (y + 0.5) / rgb.shape[0] - v) / IRIS_UV_RADIUS
    mean = rgb[(r > 1.23) & (r < 1.32)].mean(axis=0)
    lining = (1.055 * np.array(CONJUNCTIVA_COLOR[:3]) ** (1 / 2.4) - 0.055) * 255
    return {"scleraSrgb": mean.tolist(), "maxLiningDifferenceSrgb": float(np.max(abs(lining - mean)))}


def optical_metrics(cornea, interior, pivot, frame):
    """Fit the decoded corneal cap independently of the generator's design radii."""
    shell = (cornea.xyz - pivot) @ frame.rotation.T * 1000
    pigment = (interior.xyz - pivot) @ frame.rotation.T * 1000
    cap = shell[(np.linalg.norm(shell[:, :2], axis=1) < 5.3) & (shell[:, 2] > 0)]
    matrix = np.column_stack((2 * cap, np.ones(len(cap))))
    sphere, _, rank, _ = np.linalg.lstsq(matrix, (cap * cap).sum(1), rcond=None)
    require(rank == 4, "Insufficient corneal curvature samples")
    shell_radius = np.median(np.linalg.norm(shell, axis=1))
    pole = shell[shell[:, 2].argmax()]
    uv = interior.uv - IRIS_UV_CENTER
    radius = np.linalg.norm(uv, axis=1) / IRIS_UV_RADIUS
    pupil = pigment[radius.argmin()]
    disk = radius <= 1.0001
    error = pigment[disk, :2] - uv[disk] * [1, -1] * (IRIS_MM / IRIS_UV_RADIUS)

    def axis_degrees(v):
        return float(np.degrees(np.arctan2(np.linalg.norm(v[:2]), v[2])))

    return {
        "corneaAxisDegrees": axis_degrees(pole),
        "irisAxisDegrees": axis_degrees(pupil),
        "scleralRadiusMm": float(shell_radius),
        "cornealRadiusMm": float(np.sqrt(sphere[3] + sphere[:3] @ sphere[:3])),
        "protrusionMm": float(pole[2] - shell_radius),
        "irisSamples": int(disk.sum()),
        "maxIrisUvErrorMm": float(np.linalg.norm(error, axis=1).max()),
    }


def profile_limbus(h, interior, frame):
    """Report every observed profile marker against the forward-facing rim.

    With the independent right camera, a level limbus has constant depth.
    The standard deviation about the measured mean bounds the RMS error
    from below for *any* such plane, even with perfect vertical alignment.
    """
    glr = cache("glr")
    mask = h.g["right_eye"][glr["ids"]] & cache("neutral")["masks"][1]
    ids = anchors(interior, glr["ids"][mask])
    points = interior.xyz[ids]
    target = glr["points"][1, mask]
    profile = cameras()[1]
    ppm = profile.ppm(points[0])
    depth = (target - profile.K[:2, 2]) @ (profile.R[:2] @ frame.rotation[2]) / ppm
    errors = np.linalg.norm(profile.project(points) - target, axis=1) / ppm
    return {
        "landmarks": len(points),
        "observedDepthSpanMm": float(np.ptp(depth)),
        "fittedDepthSpanMm": float(np.ptp(frame.local(points)[:, 2]) * 1000),
        "planarRmsFloorMm": float(np.std(depth)),
        "rmsMm": float(np.sqrt(np.mean(errors**2))),
        "maxMm": float(errors.max()),
    }


def anatomy():
    import trimesh

    h, frame = Head(), Frame()
    parts = {p.name: p for p in unpacked_parts()}
    head = parts["Head"]
    ring = feature_loops(h)[0]
    summary = {"follicles": fiber_contact(parts), "eyes": {}, "oral": {}}
    summary["skinSamples"] = material_samples(h, head)
    summary["commissures"] = commissure_metrics(h, head)
    summary["optics"] = {}
    summary["profileLimbus"] = profile_limbus(h, parts["Eye_Interior_R"], frame)
    pivots = cache("neutral")["joints"][2:]
    summary["nostrils"] = nostril_metrics(h, head)
    summary["wrinkles"] = wrinkle_metrics(head)
    summary["mandible"] = jaw_metrics(h, head)
    info = cache("bind_Eye_TearLine")
    motion = bary(head.morph[:, info["idx"]], info["weights"])
    diff = motion[:, ::3] - parts["Eye_TearLine"].morph[:, ::3]
    tear = parts["Eye_TearLine"]
    normals = tear.normal.reshape(-1, 3, 3)
    a, b, c = tear.xyz.reshape(-1, 3, 3).transpose(1, 0, 2)
    angle = np.arccos((normals[:, 0] * normals[:, -1]).sum(1).clip(-1, 1))
    summary["tearLine"] = {
        "rimMotionErrorMm": float(np.linalg.norm(diff, axis=2).max() * 1e3),
        "medianBowMm": float(np.median(np.linalg.norm(b - (a + c) / 2, axis=1)) * 1000),
        "minNormalArcDegrees": float(np.degrees(angle.min())),
        "maxVError": float(np.max(abs(tear.uv[:, 1].reshape(-1, 3) - [0, 0.5, 1]))),
        "minConcavityMm": float((((a + c) / 2 - b) * normals[:, 1]).sum(1).min() * 1000),
    }
    for side in ("L", "R"):
        c = parts["Eye_Cornea_" + side]
        interior = parts["Eye_Interior_" + side]
        pivot = pivots[0 if side == "L" else 1]
        summary["optics"][side] = optical_metrics(c, interior, pivot, frame) | scleral_color(side)
        upper, lower = parts["Eyelash_Upper_" + side], parts["Eyelash_Lower_" + side]
        ids = anchors(head, ring if side == "L" else h.mirror[ring])
        mesh = trimesh.Trimesh(c.xyz, c.faces, process=False)
        near = trimesh.proximity.closest_point(mesh, interior.xyz)[1]
        metrics = {
            "corneaCrossings": surface_edges_intersect(interior, c, {})
            + surface_edges_intersect(c, interior, {}),
            "scleraVertexToCorneaMinMm": float(near.min() * 1000),
        }
        for state, weight in (
            ("rest", 0.0),
            ("quarter", 0.25),
            ("half", 0.5),
            ("closing", 0.75),
            ("closed", 1.0),
        ):
            pose = {key: weight for key in EXPRESSIONS["Blink"]}
            inner = deform(head, pose)[ids]
            # Sample both margins and every eighth of each edge.
            samples = mix(inner[:, :-1, None], inner[:, 1:, None], np.arange(9)[None, None, :, None] / 8)
            pts = samples.reshape(-1, 3)
            nearest, distance, tri = trimesh.proximity.closest_point(mesh, pts)
            signs = np.sign(((pts - nearest) * mesh.face_normals[tri]).sum(1))
            sep = np.linalg.norm(inner[0] - inner[1], axis=1) * 1e3
            fan = deform(upper, pose).reshape(*cache("bind_" + upper.name)["grid"], 3)
            hits = piercing_depth_mm(deform(lower, pose), lower.faces, fan)
            metrics[state] = {
                "maxApertureMm": float(sep.max()),
                "minLidToCorneaMm": float((distance * signs).min() * 1e3),
                "upperLowerLashCrossings": len(hits),
            }
        summary["eyes"][side] = metrics

    lp, rolled = lip_contact_rows(h, head)
    for label, expr in [
        *[(k, EXPRESSIONS[k]) for k in ("Neutral", "Mouth close", "Smile", "Jaw open", "Pucker")],
        ("Tongue out", {"tongueOut": 1.0}),
        ("Tongue with 70% jaw", {"tongueOut": 1.0, "jawOpen": 0.7}),
        *_MATCHED_SEALS.items(),
        *VISEMES.items(),
    ]:
        contact = contact_points(deform(head, expr), rolled if label in ("Mouth close", "PBM") else lp)
        sep = np.linalg.norm(contact[0] - contact[1], axis=1) * 1e3
        height = (contact[0] - contact[1]) @ frame.rotation[1] * 1e3
        oral = [parts[name] for name in ORAL]
        hits = {}
        for i, p in enumerate(oral):
            for q in oral[i + 1 :]:
                count = surface_edges_intersect(p, q, expr) + surface_edges_intersect(q, p, expr)
                hits[p.name + "/" + q.name] = count
        summary["oral"][label] = {
            "maxApertureMm": float(sep.max()),
            "verticalGapMm": float(height.max()),
            "crossings": hits,
        }

    budget = len(head.xyz)
    _, starts = np.unique(head.source, return_index=True)
    lookup = anchors(head, head.source)
    normals_mm = 1000 * np.linalg.norm(head.normal - head.normal[lookup], axis=1)
    neck = parts["Neck"]
    ids, i, j = np.intersect1d(head.source, neck.source, return_indices=True)
    shared = (
        np.array_equal(head.xyz[i], neck.xyz[j])
        and np.array_equal(head.normal[i], neck.normal[j])
        and np.array_equal(head.uv[i], neck.uv[j])
        and np.array_equal(head.tangent[i], neck.tangent[j])
        and all(np.array_equal(head.weights[k][i], neck.weights[k][j]) for k in head.weights)
        and not head.morph[:, i].any()
    )
    summary["seams"] = {
        "neckVertices": len(ids),
        "exactSkinnedSeam": bool(shared),
        "skinUvDuplicates": budget - len(starts),
        "normalDisagreement": float(normals_mm.max() / 1000),
    }
    summary["boatNeck"] = garment_metrics(parts)
    summary["frontEarProjection"] = ear_visibility(h, parts)
    summary["crownSilhouette"] = crown_silhouette(parts)
    dump(WORK / "anatomy.json", summary)
    print("Crossings", {k: v["crossingsByPoseMm"] for k, v in summary["follicles"].items()})
    print("Eye clearance", summary["eyes"])
    print("Teeth and tongue", summary["oral"])
    print("Seams", summary["seams"])


def pose_palette(doc, clip):
    """Evaluate the exported glTF animation itself, including inverse binds."""
    from scipy.spatial.transform import Rotation

    from avatar_rig_kit._gltf import hierarchy

    nodes = doc.data["nodes"]
    skin = doc.data["skins"][0]
    ids = skin["joints"]
    parents, rest = hierarchy(nodes)
    samplers = clip["samplers"]
    t = doc.array(samplers[0]["input"])
    require(t[0] == 0.0 and (np.diff(t) > 0.0).all(), "Unordered motion samples")
    keyframes, degrees = {}, {}
    for channel in clip["channels"]:
        i = channel["target"]["node"]
        s = samplers[channel["sampler"]]
        name = nodes[i]["name"]
        require(
            channel["target"]["path"] == "rotation" and name in MOTION_BONES,
            "Unexpected travel or lower-body track",
        )
        q = doc.array(s["output"])
        require(
            np.allclose(np.linalg.norm(q, axis=1), 1.0, atol=2.0e-6)
            and np.array_equal(q[0], q[-1])
            and np.array_equal(t, doc.array(s["input"])),
            "Nonunit or discontinuous clip " + clip["name"],
        )
        keyframes[i] = Rotation.from_quat(q).as_matrix()
        degrees[name] = round(float(np.degrees(2 * np.arcsin(np.linalg.norm(q[:, :3], axis=1).max()))), 4)
    world = np.broadcast_to(np.eye(4), (len(t), len(ids), 4, 4)).copy()
    for j, i in enumerate(ids):
        require(i == j, "Skin order changed")
        if i in keyframes:
            world[:, j, :3, :3] = keyframes[i]
        if i in parents:
            parent = parents[i]
            require(parent < j, "Need a topologically sorted skeleton")
            world[:, j, :3, 3] = rest[i, :3, 3] - rest[parent, :3, 3]
            world[:, j] = world[:, parent] @ world[:, j]
    bones = world @ doc.array(skin["inverseBindMatrices"])
    require(np.allclose(bones[[0, -1]], np.eye(4), rtol=0, atol=2.0e-7), "Rest endpoints lost")
    return bones, {"durationSeconds": float(t[-1]), "samples": len(t), "peakDegrees": degrees}


def move_mesh(part, frame, indices, palette):
    p = frame.world(part.xyz)
    result = np.zeros((len(palette), len(p), 3))
    for name, w in part.weights.items():
        m = palette[:, indices[name]]
        result += (p @ m[:, :3, :3].transpose(0, 2, 1) + m[:, None, :3, 3]) * w[None, :, None]
    return result


def study_check():
    import trimesh

    from avatar_rig_kit._gltf import Document

    doc, frame = Document.read(ROUNDTRIP), Frame()
    parts = {p.name: p for p in unpacked_parts()}
    names = {doc.data["nodes"][i]["name"]: i for i in doc.data["skins"][0]["joints"]}
    body, neck, head = (parts[k] for k in ("Body_Bust", "Neck", "Head"))
    _, h, n = np.intersect1d(head.source, neck.source, return_indices=True)
    seam = Part(
        "seam",
        "",
        head.xyz[h],
        np.empty((0, 3)),
        head.uv[h],
        head.normal[h],
        {k: v[h] for k, v in head.weights.items()},
    )
    result = {}
    for clip in doc.data["animations"]:
        palette, info = pose_palette(doc, clip)
        scalp = move_mesh(seam, frame, names, palette)
        extension = move_mesh(neck, frame, names, palette)
        garment = move_mesh(body, frame, names, palette)
        gap = np.linalg.norm(scalp - extension[:, n], axis=2)
        info["maxSeamGapMm"] = float(gap.max() * 1000.0)
        # Check the pose of greatest upper-body displacement and the two
        # most extreme shoulder rotations. The binding joins the neck at
        # the turned edge. The main fabric must stay clear of exposed skin.
        angles = 3 - np.trace(palette[:, :, :3, :3], axis1=2, axis2=3)
        peak = int(angles[:, [names[k] for k in MOTION_BONES[:9]]].sum(1).argmax())
        probes = sorted({0, peak, *[int(angles[:, names[k]].argmax()) for k in MOTION_BONES[3:7]]})
        crossings = 0
        for i in probes:
            neckline = trimesh.Trimesh(extension[i], neck.faces, process=False)
            shell = trimesh.Trimesh(garment[i], body.faces, process=False)
            a, b = neckline.vertices[neckline.edges_unique].transpose(1, 0, 2)
            selected = np.maximum(a[:, 1], b[:, 1]) >= shell.bounds[0, 1]
            selected &= np.minimum(a[:, 1], b[:, 1]) < shell.bounds[1, 1]
            a, b = a[selected], b[selected]
            hit, index, _ = shell.ray.intersects_location(a, unit(b - a), multiple_hits=False)
            crossings += int(
                np.sum(np.linalg.norm(hit - a[index], axis=1) < np.linalg.norm(b[index] - a[index], axis=1))
            )
        info["peakFrame"], info["garmentProbeFrames"], info["yokeIntersections"] = peak, probes, crossings
        result[clip["name"]] = info
        print(clip["name"], len(gap), info["maxSeamGapMm"], "yoke hits", crossings, flush=True)
    dump(WORK / "studies.json", result)


def projected_pupil_margin(pupil, rim):
    """Distances to the two rim crossings in a front orthographic view."""
    end = np.roll(rim, -1, axis=0)
    crossing = (rim[:, 0] <= pupil[0]) != (end[:, 0] <= pupil[0])
    a, b = rim[crossing], end[crossing]
    require(len(a) == 2, "Open or folded pupil aperture")
    t = (pupil[0] - a[:, 0]) / (b[:, 0] - a[:, 0])
    y = mix(a[:, 1], b[:, 1], t)
    return float((y.max() - pupil[1]) * 1000), float((pupil[1] - y.min()) * 1000)


def _swept_eye_clearance(part, center, radius_mm, action, *, start_action=None):
    """Lower bound for the gap at any gaze rotation and any lid weight.

    Project each triangle onto a separating axis chosen at the midpoint
    of a weight interval. Each vertex moves linearly, so the smaller of
    its two endpoint projections bounds the entire trajectory, including
    every barycentric point. The rotating cornea stays inside its sphere.
    """
    from trimesh.triangles import closest_point

    source = part.xyz if start_action is None else deform(part, {start_action: 1})
    start = (source[part.faces] - center) * 1000
    move = (deform(part, {action: 1}) - source)[part.faces] * 1000
    lower = float("inf")
    for t in np.arange(0.1, 1, 0.2):
        mid = start + t * move
        axis = unit(closest_point(mid, np.zeros((len(mid), 3))))[:, None]
        projection = (mid * axis).sum(2)
        drift = 0.1 * abs((move * axis).sum(2))
        lower = min(lower, float((projection - drift).min()))
    return lower - radius_mm


def gaze_clearance():
    """Check independent gaze rotations, lid following and blink attenuation."""
    import trimesh
    from scipy.spatial.transform import Rotation

    h, frame = Head(), Frame()
    parts = {p.name: p for p in unpacked_parts()}
    head = parts["Head"]
    ring = feature_loops(h)[0]
    joints = cache("neutral")["joints"]
    details = {}
    visibility = {}
    lag = {}
    bounds = {}
    retained = {}
    for i, side in enumerate(("Left", "Right")):
        sign = 1 - 2 * i
        ids = anchors(head, ring if not i else h.mirror[ring])
        eye = parts["Eye_Cornea_" + side[0]]
        iris = parts["Eye_Interior_" + side[0]]
        pupil = iris.xyz[np.argmin(np.linalg.norm(iris.uv - 0.5, axis=1))]
        # A renderer may interpolate the lid first and apply the gaze
        # joint a frame later. Test triangle interiors as well as the rim.
        center = joints[2 + i]
        local = np.linalg.norm(head.xyz - center, axis=1) < 0.04
        patch = head.faces[local[head.faces].any(1)]
        down = "eyeLookDown" + side
        radius = float(np.linalg.norm(eye.xyz - center, axis=1).max() * 1000)
        bounds[side] = {
            name: _swept_eye_clearance(parts[name], center, radius, down)
            for name in ("Head", "Eye_Conjunctiva", "Eye_TearLine", "Eye_Caruncle")
        }
        lag[side] = {}
        for lead in (0.0, 0.25, 0.5, 0.75, 1.0):
            minimum = float("inf")
            hits = 0
            for weight in np.linspace(0, 1, 11):
                r = gaze_rotation(frame.rotation, i, {down: weight * lead})
                shell = (eye.xyz - center) @ r.T + center
                lid = deform(head, {down: weight})
                distance, count = surface_clearance(lid[patch] * 1000, shell[eye.faces] * 1000)
                minimum = min(minimum, distance)
                hits += count
            lag[side][str(lead)] = {"minMm": minimum, "fullLidMm": distance, "contacts": hits}
        for direction, angles_ in (
            ("Up", (0.0, -0.45, 0.0)),
            ("Down", (0.0, 0.45, 0.0)),
            ("In", (-0.55 * sign, 0.0, 0.0)),
            ("Out", (0.55 * sign, 0.0, 0.0)),
        ):
            name = "eyeLook" + direction + side
            # The live driver retains globe rotation during a blink and
            # attenuates only the directional eyelid morph. Certify the
            # entire path from that morph to full closure at any rotation.
            retained[name] = {
                key: _swept_eye_clearance(parts[key], center, radius, name, start_action="eyeBlink" + side)
                for key in bounds[side]
            }
            samples = []
            visibility[name] = {}
            for weight in (0.25, 0.5, 0.75, 1.0):
                rot = Rotation.from_euler("YXZ", np.asarray(angles_) * weight).as_matrix()
                r = frame.rotation.T @ rot @ frame.rotation
                p = (eye.xyz - joints[2 + i]) @ r.T + joints[2 + i]
                tm = trimesh.Trimesh(p, eye.faces, process=False)
                for blink in sorted({0.0, 1 - weight}):
                    lid = deform(head, {name: weight, "eyeBlink" + side: blink})[ids]
                    if not blink:
                        projected = frame.world((pupil - joints[2 + i]) @ r.T + joints[2 + i])
                        outline = frame.world(np.r_[lid[0], lid[1, -2:0:-1]])
                        upper, lower = projected_pupil_margin(projected, outline)
                        visibility[name][str(weight)] = {"upper": upper, "lower": lower}
                    pts = mix(
                        lid[:, :-1, None], lid[:, 1:, None], np.arange(9)[None, None, :, None] / 8
                    ).reshape(-1, 3)
                    near, d, f = trimesh.proximity.closest_point(tm, pts)
                    sign_ = np.sign(((pts - near) * tm.face_normals[f]).sum(1))
                    samples.append(float(np.min(d * sign_) * 1000))
            details[name] = min(samples)
            print(name, details[name], flush=True)
    dump(WORK / "gaze.json", details)
    dump(WORK / "pupil.json", visibility)
    dump(WORK / "pitch_lag.json", {"samples": lag, "boundsMm": bounds, "blinkGazeMm": retained})


# Inspection renders always come from the decoded draw streams and KTX2
# texels. Never paste photographic features over the rendered mesh.


def crossing_edges(vertices, faces, surface, tolerance_mm=0.004):
    """Intersect each finite edge with a mesh, ignoring contact at its endpoints."""
    edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    a, b = vertices[edges].transpose(1, 0, 2)
    v = b - a
    length = np.linalg.norm(v, axis=1)
    loc, idx, _ = surface.ray.intersects_location(a, unit(v))
    s = ((loc - a[idx]) * v[idx]).sum(1) / length[idx].clip(1.0e-12)
    inside = np.minimum(s, length[idx] - s) * 1000 > tolerance_mm
    return edges[idx[inside]]


def lining_check():
    """The lid and lining must form a closed surface even at grazing angles."""
    import trimesh

    parts = {p.name: p for p in unpacked_parts()}
    head, lining = parts["Head"], parts["Eye_Conjunctiva"]
    centers = cache("neutral")["joints"][2:]
    frame = Frame()
    h = Head()
    pairs = feature_loops(h)[0]
    margins = [anchors(head, ids) for ids in (pairs, h.mirror[pairs])]
    edge = np.concatenate([np.r_[m[0], m[1, -2:0:-1]] for m in margins])
    support = np.r_[0:40, 81:121]
    offset = head.xyz[edge] - lining.xyz[support]
    drift = head.morph[:, edge] - lining.morph[:, support]
    summary = {
        "maxAttachmentGapMm": float(np.linalg.norm(drift + offset, axis=2).max() * 1e3),
        "finiteEdgeContactToleranceMm": 0.004,
        "poses": {},
    }
    # The annulus closes every rim edge, including behind the nasal canthus.
    loops = boundaries(lining.faces)
    require(
        len(loops) == 2 and np.array_equal(np.sort(np.concatenate(loops)), support),
        "Open seam in the socket return",
    )
    actions = (
        "eyeLookDown",
        "eyeLookUp",
        "eyeLookIn",
        "eyeLookOut",
        "eyeWide",
        "eyeSquint",
        "cheekSquint",
        "browDown",
    )
    poses = dict(EXPRESSIONS)
    for action in ("eyeBlink",) + actions:
        for weight in (0.25, 0.5, 0.75, 1.0):
            expr = {action + side: weight for side in ("Left", "Right")}
            poses[f"{action}/{weight}"] = expr
    poses.update(lid_combinations())
    distance = np.minimum.reduce([np.linalg.norm(head.xyz - c, axis=1) for c in centers])
    face = head.faces[(distance[head.faces] < 0.040).any(1)]
    folds = head.faces[(distance[head.faces] < 0.023).all(1)]
    for label, pose in poses.items():
        p, q = deform(head, pose), deform(lining, pose)
        skin = trimesh.Trimesh(p, face, process=False)
        socket = trimesh.Trimesh(q, lining.faces, process=False)
        hits = crossing_edges(q, lining.faces, skin)
        count = len(hits) + len(crossing_edges(p, face, socket))
        eyes = 0
        for i, side in enumerate("LR"):
            eye = parts["Eye_Cornea_" + side]
            r = gaze_rotation(frame.rotation, i, pose)
            xyz = (eye.xyz - centers[i]) @ r.T + centers[i]
            mesh = trimesh.Trimesh(xyz, eye.faces, process=False)
            eyes += len(crossing_edges(xyz, eye.faces, skin)) + len(crossing_edges(p, face, mesh))
            eyes += len(crossing_edges(xyz, eye.faces, socket)) + len(crossing_edges(q, lining.faces, mesh))
        # Coincident opposing edges at closure can round to opposite
        # sides of the same triangle when added to float32 positions.
        # Weld only proven contact pairs for this self-intersection test.
        surface = p.copy()
        for side, ids in zip(("Left", "Right"), margins, strict=True):
            if pose.get("eyeBlink" + side, 0) == 1.0:
                gap = np.linalg.norm(p[ids[0]] - p[ids[1]], axis=1)
                require(gap.max() < 1.0e-6, "Blink contact drifted by over one micron")
                surface[ids] = p[ids].mean(0)
        crossed = len(crossing_edges(surface, folds, trimesh.Trimesh(surface, folds, process=False)))
        summary["poses"][label] = {
            "liningToSkin": count,
            "corneaToSocketOrLid": eyes,
            "lidSelfCrossings": crossed,
            "liningSelfCrossings": _self_crossings(q * 1000, lining.faces),
        }
        if any(summary["poses"][label].values()):
            print(label, summary["poses"][label], (hits % 81).tolist(), flush=True)
    dump(WORK / "lining.json", summary)
    print("Checked orbital lining in", len(poses), "poses", flush=True)


def mouth_sightlines(head, points, lip, cam, lining, scale=1):
    """Test front-facing coverage behind the lips, even with teeth and tongue removed."""
    uv = cam.project(points)
    loop = uv[lip.perimeter()]
    lo = np.floor(loop.min(0)) - 1
    width, height = np.ceil((np.ceil(loop.max(0)) + 1 - lo) * scale).astype(int)
    opening = aperture_mask((loop - lo) * scale, (height, width))
    tri = (uv[head.faces] - lo) * scale
    a, b, c = tri.transpose(1, 0, 2)
    dx, dy = (b - a).T
    ex, ey = (c - a).T
    # The rear cranium cannot serve as an oral backing. Use an anatomical
    # depth limit and the same backface culling as the runtime material.
    limit = cam.camera(Frame().original([0, -0.07, -0.067]))[2] + 0.035
    z = cam.camera(points)[:, 2]
    valid = (dx * ey - ex * dy < 0) & (z[head.faces].min(1) < limit)
    f = head.faces[valid]
    inside = np.isin(f, lining).any(1)
    hit = np.zeros_like(opening)
    original = hit.copy()
    for y, x, i, w in pixels(tri[valid], width, height):
        ok = cam.depths(z[f[i]], w) < limit
        hit[y[ok], x[ok]] = True
        ok &= ~inside[i]
        original[y[ok], x[ok]] = True
    return {
        "raysThroughAperture": int(opening.sum()),
        "missedRays": int((opening & ~hit).sum()),
        "withoutLining": int((opening & ~original).sum()),
    }


def speech_poses():
    poses = {**EXPRESSIONS, **VISEMES, "Speech closeup": SPEECH_CLOSEUP}
    poses.update(
        {
            "Speaking smile": {"jawOpen": 0.43, "mouthSmileLeft": 0.65, "mouthSmileRight": 0.65},
            "Rounded": {"mouthPucker": 0.63, "mouthFunnel": 0.48, "jawOpen": 0.20},
            "Wide vowel": {
                "jawOpen": 0.60,
                "mouthUpperUpLeft": 0.21,
                "mouthUpperUpRight": 0.21,
                "mouthLowerDownLeft": 0.2,
                "mouthLowerDownRight": 0.2,
            },
            "Open smile": {"jawOpen": 1.0, "mouthSmileLeft": 1.0, "mouthSmileRight": 1.0},
            "Full rounding": {"mouthPucker": 1.0, "mouthFunnel": 1.0},
            "Open round": {"jawOpen": 1.0, "mouthPucker": 1.0, "mouthFunnel": 1.0},
            "Open tongue": {"jawOpen": 1.0, "tongueOut": 1.0},
            "Tongue with 70% jaw": {"jawOpen": 0.7, "tongueOut": 1.0},
            "Half jaw full close": {"jawOpen": 0.5, "mouthClose": 1.0},
            **{
                k: {k + "Left": 1, k + "Right": 1}
                for k in (
                    "mouthSmile",
                    "mouthLowerDown",
                    "mouthUpperUp",
                    "mouthPress",
                    "mouthStretch",
                    "mouthFrown",
                )
            },
        }
    )
    for weight in (0.25, 0.5, 0.75, 1.0):
        poses[f"mouthSmile + mouthFrown/{weight}"] = {
            action + side: weight for action in ("mouthSmile", "mouthFrown") for side in ("Left", "Right")
        }
        poses[f"mouthShrugLower + mouthRollLower/{weight}"] = {
            "mouthShrugLower": weight,
            "mouthRollLower": weight,
        }
        poses[f"jawOpen + mouthClose/{weight}"] = {"jawOpen": weight, "mouthClose": weight}
        # The return must slide past the upper crease just as the jaw
        # starts to release from a matched seal, including at small gaps.
        poses[f"Releasing jaw/{weight}"] = {"jawOpen": weight - 0.025, "mouthClose": weight}
        poses[f"jawOpen + tongueOut/{weight}"] = {"jawOpen": weight, "tongueOut": 1.0}
    for name in CHANNELS:
        if name.startswith(("mouth", "jaw", "tongue", "nose", "cheek")):
            steps = 40 if name == "tongueOut" else 10 if name.startswith("jaw") else 4
            for k in range(1, steps + 1):
                poses[f"{name}/{k}"] = {name: k / steps}
    # Test the changing point of contact as a rounded or spread mouth
    # moves into a bilabial seal, including unilateral lower-lip motion.
    seal = VISEMES["PBM"]
    for label in ("UW", "OW", "mouthSmile", "mouthLowerDown", "mouthLowerDownLeft", "mouthLowerDownRight"):
        source = poses.get(label, {label: 1.0})
        for t in (0.25, 0.5, 0.75):
            poses[f"{label} to PBM/{t}"] = {
                key: (1 - t) * source.get(key, 0) + t * seal.get(key, 0)
                for key in CHANNELS
                if key in source or key in seal
            }
    return poses


def _contact_poses():
    """Check the nasal pockets and oral surfaces under the same loads."""
    poses = {
        **speech_poses(),
        **_MATCHED_SEALS,
        **{key: {key: 1.0} for key in CHANNELS},
        "Closed smile": {
            "mouthSmileLeft": 0.85,
            "mouthSmileRight": 0.85,
            "cheekSquintLeft": 0.30,
            "cheekSquintRight": 0.30,
        },
        "Open speech": {
            "jawOpen": 0.62,
            "mouthFunnel": 0.18,
            "mouthLowerDownLeft": 0.25,
            "mouthLowerDownRight": 0.25,
        },
        "Bilabial": {"mouthClose": 1, "mouthPressLeft": 0.32, "mouthPressRight": 0.32},
    }
    sneers = ((1, 0), (0, 1), (1, 1), (0.5, 0.5))
    for (left, right), jaw, smile in itertools.product(sneers, (0, 0.6, 1), (0, 0.65, 1)):
        poses[f"Sneer {left}/{right} jaw {jaw} smile {smile}"] = {
            "noseSneerLeft": left,
            "noseSneerRight": right,
            "jawOpen": jaw,
            "mouthSmileLeft": smile,
            "mouthSmileRight": smile,
        }
    return poses


def _self_crossings(xyz_mm, faces):
    """Count finite edges piercing a non-adjacent triangle in one surface."""
    edges = np.vstack([faces[:, [k, (k + 1) % 3]] for k in range(3)])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    segments, triangles = xyz_mm[edges], xyz_mm[faces]
    lo, hi = segments.min(1), segments.max(1)
    low, high = triangles.min(1), triangles.max(1)
    overlap = (lo[:, None, 1] <= high[:, 1]) & (hi[:, None, 1] >= low[:, 1])
    for axis in (0, 2):
        overlap &= (lo[:, None, axis] <= high[:, axis]) & (hi[:, None, axis] >= low[:, axis])
    i, j = np.nonzero(overlap)
    separate = ~(edges[i, :, None] == faces[j, None]).any((1, 2))
    a, b = segments[i[separate]].transpose(1, 0, 2)
    tri = triangles[j[separate]]
    sides = np.roll(tri, -1, axis=1) - tri
    normal = unit(np.cross(sides[:, 0], sides[:, 1]))
    start = ((a - tri[:, 0]) * normal).sum(1)
    slope = ((b - a) * normal).sum(1)
    t = np.divide(-start, slope, out=np.zeros_like(start), where=abs(slope) > 1e-10)
    # A shared boundary or endpoint is intentional. Retain the same
    # 4 micron finite-edge tolerance as the accessory crossing checks.
    interior = np.minimum(t, 1 - t) * np.linalg.norm(b - a, axis=1) > 0.004
    point = a + (b - a) * t[:, None]
    inward = unit(np.cross(normal[:, None], sides))
    inside = ((point[:, None] - tri) * inward).sum(2).min(1) > 1e-6
    return int(np.count_nonzero(inside & interior))


def _face_vectors(points, triangles):
    a, b, c = points[triangles].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def _signed_area_bound(sample, square=False):
    """Bound a quadratic signed area over an entire segment or unit square.

    Morph positions are affine, so a triangle's oriented area is quadratic.
    Its Bernstein coefficients enclose the range, including between samples.
    Positive lower bounds certify that no triangle can go through zero.
    """
    basis = np.array([[1, 0, 0], [-0.5, 2, -0.5], [0, 0, 1]])
    grid = (0.0, 0.5, 1.0)
    if square:
        values = np.array([[sample(x, y) for y in grid] for x in grid])
        return float(np.einsum("ik,jl,kl...->ij...", basis, basis, values).min())
    return float(np.tensordot(basis, [sample(t) for t in grid], axes=1).min())


_COMPOUND_POSES = ("Speech closeup", "Open smile", "Open round", "matchedFull")
_SEAL_SAMPLES = 41
_TRANSITION_STEPS = 20


def _speech_transitions(poses):
    """Include blends into and out of all four compound poses."""
    return itertools.combinations(((key, poses[key]) for key in (*VISEMES, *_COMPOUND_POSES)), 2)


def _lip_inbetweens(poses):
    """Use the same intermediates for fold crossings and normal transport."""
    # A fold can intersect the opposing lip only in the last few percent
    # before contact. Include the 97.5% press and every partial opening.
    for a, b in itertools.product(np.linspace(0, 1, _SEAL_SAMPLES), repeat=2):
        yield f"jaw {a:.3f} close {b:.3f}", {"jawOpen": a, "mouthClose": b}
    for (a, first), (b, second) in _speech_transitions(poses):
        for step in range(1, _TRANSITION_STEPS):
            t = step / _TRANSITION_STEPS
            yield (
                f"blend {a} {b}/{t}",
                {
                    key: (1 - t) * first.get(key, 0) + t * second.get(key, 0)
                    for key in CHANNELS
                    if key in first or key in second
                },
            )


def _lower_return_metrics(h, head):
    """Bound texture stretch even when every face is upright and the lips seal.

    The length of an affine edge is convex. The maximum over the entire
    jaw/close square is attained at one of the four corner poses.
    """
    rows = _lip_rings(h).anchored(head).lower

    def lengths(pose):
        return np.linalg.norm(np.diff(deform(head, pose)[rows], axis=0), axis=2) * 1000

    rest = lengths({})
    require(rest.min() > 0, "Collapsed lower return in neutral")
    result = {}
    for name, pose in {
        "neutral": {},
        "jawOpen": {"jawOpen": 1},
        "mouthClose": {"mouthClose": 1},
        "matchedFull": _MATCHED_SEALS["matchedFull"],
    }.items():
        edges = lengths(pose)
        result[name] = {"maxEdgeMm": float(edges.max()), "maxStretchRatio": float((edges / rest).max())}
    return result


def _box_area_bound(minimum, quadratic):
    """Enclose a quadratic over the continuous box from its corner minima.

    Multilinear interpolation agrees with every linear and cross term.
    Only the diagonal terms differ, by q_ii * t_i * (1 - t_i), at most
    max(0, q_ii) / 4. Apply that correction per face and projection.
    """
    return float(np.min(minimum - np.maximum(quadratic, 0).sum(axis=0) / 4))


def lip_orientation(h, head, faces, poses, frame):
    """Sweep the whole exterior from the inner edge through the commissures."""
    xyz = frame.local(head.xyz) * 1000
    ids = np.unique(faces)
    # The last ring also shades the lip. A fold there can rotate the
    # boundary normal even when every vermilion triangle is upright.
    region, frontal = lip_support(h, head, xyz, ids)
    fan = region[frontal]
    rest = _face_vectors(xyz, region)
    directions = unit(rest)
    authored = head.normal[ids] @ frame.rotation.T

    def frames(points):
        accum = np.zeros_like(points)
        face = _face_vectors(points, fan)
        for corner in fan.T:
            np.add.at(accum, corner, face)
        return np.stack((normals(points, fan)[ids], unit(accum[ids])))

    def signed(points):
        vectors = _face_vectors(points, region)
        return np.concatenate((vectors[frontal, 2], (directions * vectors).sum(1))) / 2

    def delta(key):
        return head.morph[CHANNELS.index(key)] @ frame.rotation.T * 1000

    jaw, press = delta("jawOpen"), delta("mouthClose")
    square = _signed_area_bound(lambda a, b: signed(xyz + a * jaw + b * press), square=True)
    # Also sample the shading frame throughout the independent control
    # square. It is nonlinear even when all three edges remain affine.
    sweep = {**poses, **dict(_lip_inbetweens(poses))}
    # Each pair of poses is one quadratic transition. Bound the area
    # for the full transition and exercise the transported shading frame
    # between the endpoints, including speech sliding into a pressed seal.
    transitions = {}
    for (a, first), (b, second) in _speech_transitions(poses):
        start, end = (frame.local(deform(head, pose)) * 1000 for pose in (first, second))
        transitions[a, b] = _signed_area_bound(lambda t, p=start, q=end: signed(mix(p, q, t)))
    # All independent unilateral extremes, including simultaneous rounding,
    # spreading, elevation and depression. Signed area is quadratic in the
    # morph weights. Its pure quadratic term is the cross product of the
    # edge *displacements*, with no contribution from the rest positions.
    quadratic = np.stack([signed(delta(key)) for key in _LIP_CONTROLS])
    minimum = np.full_like(quadratic[0], np.inf)

    def extrema():
        for flags in itertools.product((0, 1), repeat=len(_LIP_CONTROLS)):
            pose = dict.fromkeys(itertools.compress(_LIP_CONTROLS, flags), 1.0)
            yield " + ".join(pose) or "rest", pose

    bind = frames(xyz)
    flipped = backward = 0
    bound = alignment = forward = area = np.inf
    failures = {}
    count = 0
    for name, pose in itertools.chain(sweep.items(), extrema()):
        count += 1
        moved = frame.local(deform(head, pose)) * 1000
        posed = _face_vectors(moved, region)
        cos = (directions * unit(posed)).sum(1)
        n = transported_normals(bind, frames(moved), authored)
        wrong = int(np.count_nonzero((cos <= 0) | (frontal & (posed[:, 2] <= 0))))
        away = int(np.count_nonzero(n[:, :, 2].min(0) <= 0))
        flipped += wrong
        backward += away
        require(np.isfinite(n).all() and np.isfinite(cos).all(), f"Non-finite lip orientation at {name}")
        if count <= len(sweep):
            # Include all neutral-to-pose paths outside the control box.
            lower = _signed_area_bound(lambda t, q=moved: signed(mix(xyz, q, t)))
        else:
            projection = signed(moved)
            minimum = np.minimum(minimum, projection)
            lower = float(projection.min())
        if wrong or away or lower <= 0:
            failures[name] = {"reversed": wrong, "backwardNormals": away, "areaBoundMm2": lower}
        bound = min(bound, lower)
        alignment = min(alignment, float(cos.min()))
        forward = min(forward, float(n[:, :, 2].min()))
        area = min(area, float(np.linalg.norm(posed, axis=1).min()) / 2)
    return {
        "poses": count,
        "jawCloseSamplesPerAxis": _SEAL_SAMPLES,
        "visemeTransitions": sum(a in VISEMES and b in VISEMES for a, b in transitions),
        "speechTransitions": len(transitions),
        "intermediatesPerTransition": _TRANSITION_STEPS - 1,
        "transitionSignedAreaLowerBoundMm2": min(transitions.values()),
        "independentControls": list(_LIP_CONTROLS),
        "extremeCombinations": count - len(sweep),
        "controlBoxSignedAreaLowerBoundMm2": _box_area_bound(minimum, quadratic),
        "compoundPoses": [label for label in _COMPOUND_POSES if label in sweep],
        "singleChannels": sum(sweep.get(name) == {name: 1} for name in CHANNELS),
        "heldVisemes": [key for key, pose in VISEMES.items() if sweep.get(key) == pose],
        "triangles": len(faces),
        "incidentTriangles": len(fan),
        "supportTriangles": len(region),
        "vertices": len(ids),
        "reversedTriangles": flipped,
        "backwardNormals": backward,
        "minTransportedNormalZ": forward,
        "minTriangleNormalDot": alignment,
        "minTriangleAreaMm2": area,
        "sweepSignedAreaLowerBoundMm2": bound,
        "jawCloseSignedAreaLowerBoundMm2": square,
        "failures": failures,
    }


def _split_contact_edges(faces, joints):
    """Make measured T-junctions conforming in the intersection test only."""
    if not joints:
        return faces
    triangles = faces
    for mid, a, b in joints:
        shared = (triangles == a).any(1) & (triangles == b).any(1)
        band = triangles[shared]
        triangles = np.vstack(
            (triangles[~shared], np.where(band == a, mid, band), np.where(band == b, mid, band))
        )
    return triangles


def _contact_mesh(xyz_mm, lip, rolled, mucosa, folds, outer):
    """Weld only actual contacts. Preserve every other edge for the sweep."""
    weld = np.arange(len(xyz_mm))
    joints = []
    for row in (lip, rolled):
        upper, lower = contact_pairs(row)
        touching = np.linalg.norm(xyz_mm[upper] - xyz_mm[lower], axis=1) < 0.001
        weld[lower[touching]] = upper[touching]
        for mid, a, b in contact_segments(row):
            if (
                weld[a] != a
                and weld[b] != b
                and np.linalg.norm(xyz_mm[mid] - (xyz_mm[a] + xyz_mm[b]) / 2) < 0.001
            ):
                joints.append((mid, weld[a], weld[b]))
    weld[mucosa["wet"]] = weld[mucosa["lip"]]
    return (
        _split_contact_edges(weld[folds], joints),
        _split_contact_edges(weld[outer], joints),
        weld[mucosa["faces"]],
    )


def oral_clearance():
    """Physical contact through speech and isolated dental excursions.

    Check both edge directions to catch a cusp crossing a large face.
    Include the lips and palate, not just the three accessory meshes.
    """
    import trimesh

    h = Head()
    parts = {p.name: p for p in unpacked_parts()}
    actors = [parts[key] for key in ("Head", *ORAL)]
    head = actors[0]
    source = head.source[head.faces]
    p = h.xyz[source]
    mouth = h.g["mouth_sock"][source].any(1) | (
        (p[:, :, 2].max(1) > 0.076) & (p[:, :, 1].max(1) > 0.174) & (p[:, :, 1].min(1) < 0.273)
    )
    faces = [head.faces[mouth], *(part.faces for part in actors[1:])]
    vermilion = lip_faces(h, head)
    exterior_lip = vermilion[
        h.g["skin_exterior"][head.source[vermilion]].all(1) & (head.uv[vermilion, 1] > 0.1).all(1)
    ]
    lip, rolled = lip_contact_rows(h, head)
    tongue_root = cache("bind_Tongue")["idx"]
    mucosa = cache("bind_Mucosa")
    # Sweep both returns, from the wet edge through the vestibule to the
    # palate and floor. The first ring duplicates the edge at a UV seam.
    folds = np.vstack((exterior_lip, mucosa["faces"]))
    # Exclude the joined edge itself. The remaining exterior must never
    # meet the lining, including in an open smile or a sideways jaw pose.
    outer = head.faces[~h.g["mouth_sock"][source].any(1) & ~np.isin(head.faces, lip.perimeter()).any(1)]
    local = Frame().local(head.xyz)
    outer = outer[(local[outer, 2].max(1) > -0.010) & (local[outer, 1].min(1) < -0.040)]
    # A long diagonal can fold below the lip without touching a tooth or
    # crossing the lining. Check the transition into the chin in every pose.
    x, y, z = (h.xyz * 1000).T
    border = (abs(x) < 21) & (y >= 216) & (y < 227.5) & (z > 112) & h.g["skin_exterior"]
    lower = head.faces[border[source].all(1)]

    def areas(xyz, triangles):
        a, b, c = xyz[triangles].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    rest = areas(head.xyz, lower)
    reversed_border = 0
    exterior_hits = {}
    minimum = dict.fromkeys(ORAL, float("inf"))
    touched = dict.fromkeys(ORAL, 0)
    root_gap = seam_gap = 0.0
    views = {}
    poses = _contact_poses()
    lip_hits = {}
    tongue_hits = {}
    dental_gap = dict.fromkeys(ORAL[:2], float("inf"))
    rows = {}

    def check_folds(label, skin_mm):
        joined, outside, lining = _contact_mesh(skin_mm, lip, rolled, mucosa, folds, outer)
        count = _self_crossings(skin_mm, joined)
        if count:
            lip_hits[label] = count
        _, intersections = surface_clearance(skin_mm[lining], skin_mm[outside], topology=(lining, outside))
        if intersections:
            exterior_hits[label] = intersections

    intermediates = dict(_lip_inbetweens(poses))
    for label, pose in intermediates.items():
        check_folds(label, deform(head, pose) * 1000)
    for label, pose in poses.items():
        moved = [deform(actor, pose) for actor in actors]
        check_folds(label, moved[0] * 1000)
        tongue_mm = moved[-1] * 1000
        count = _self_crossings(tongue_mm, faces[-1])
        if count:
            tongue_hits[label] = count
        for arch, teeth in zip(actors[1:3], moved[1:3], strict=True):
            gap, _ = surface_clearance(teeth[arch.faces] * 1000, tongue_mm[faces[-1]])
            dental_gap[arch.name] = min(dental_gap[arch.name], gap)
        reversed_border += int(((rest * areas(moved[0], lower)).sum(1) <= 0).sum())
        for actor, points in zip(actors[1:], moved[1:], strict=True):
            gap, count = surface_clearance(moved[0][vermilion] * 1000, points[actor.faces] * 1000)
            minimum[actor.name] = min(minimum[actor.name], gap)
            touched[actor.name] += count
        root = moved[-1][: len(tongue_root)] - moved[0][tongue_root]
        seam = moved[0][mucosa["lip"]] - moved[0][mucosa["wet"]]
        root_gap = max(root_gap, float(np.linalg.norm(root, axis=1).max() * 1000))
        seam_gap = max(seam_gap, float(np.linalg.norm(seam, axis=1).max() * 1000))
        if label in ("Jaw open", "Smile", "Speaking smile", "Rounded", "Wide vowel", "tongueOut/40"):
            views[label] = {
                str(yaw): mouth_sightlines(head, moved[0], lip, turntable(yaw), mucosa["inner"])
                for yaw in (-65, -52, -45, -35, -25, -18, 0, 18, 25, 35, 45, 52, 65)
            }
        surfaces = [trimesh.Trimesh(x, t, process=False) for x, t in zip(moved, faces, strict=True)]
        hits = {}
        for i in range(4):
            for j in range(i + 1, 4):
                # Skip unchanged pairs after checking the neutral state.
                if label != "Neutral" and all(np.array_equal(moved[t], actors[t].xyz) for t in (i, j)):
                    continue
                n = len(crossing_edges(moved[i], faces[i], surfaces[j]))
                n += len(crossing_edges(moved[j], faces[j], surfaces[i]))
                if n:
                    hits[actors[i].name + "/" + actors[j].name] = n
        if hits:
            print("Contact", label, hits, flush=True)
            rows[label] = hits
    # Distinguish the chin from the changing contact normals at the lip.
    target = head.faces[(p[:, :, 1].max(1) < 0.218) & h.g["skin_exterior"][source].all(1)]

    a = areas(head.xyz, target)
    b = areas(deform(head, {"jawOpen": 1.0}), target)
    report = {
        "poses": len(poses),
        "tongueOutSteps": 40,
        "jawSteps": 10,
        "otherSteps": 4,
        "finiteEdgeContactToleranceMm": 0.004,
        "lipTriangles": len(vermilion),
        "exteriorLipTriangles": len(exterior_lip),
        "exteriorLipOrientation": lip_orientation(h, head, exterior_lip, poses, Frame()),
        "lowerReturn": _lower_return_metrics(h, head),
        "foldIntermediates": len(intermediates),
        "liningTriangles": len(mucosa["faces"]),
        "lipSelfIntersections": lip_hits,
        "tongueSelfIntersections": tongue_hits,
        "minimumTongueToTeethMm": dental_gap,
        "minimumLipClearanceMm": minimum,
        "lipTriangleContacts": touched,
        "lowerBorderTriangles": len(lower),
        "reversedLowerBorderTriangles": reversed_border,
        "maxTongueRootGapMm": root_gap,
        "maxMucosalSeamGapMm": seam_gap,
        "cheekLiningIntersections": exterior_hits,
        "sightlines": views,
        "crossings": rows,
        "chinAndNeckTriangles": len(a),
        "reversedChinTriangles": int(((a * b).sum(1) <= 0).sum()),
        "minimumChinTriangleAreaRatio": float((np.linalg.norm(b, axis=1) / np.linalg.norm(a, axis=1)).min()),
    }
    dump(WORK / "oral.json", report)
    print({k: v for k, v in report.items() if k != "sightlines"}, flush=True)


def eye_sightlines():
    """Count background rays through the projected open eye at oblique views."""
    h = Head()
    parts = {p.name: p for p in unpacked_parts()}
    rings = feature_loops(h)[0]
    head = parts["Head"]
    centers = cache("neutral")["joints"][2:]
    result = {}
    views = {
        "front": cameras()[0],
        "fittedRight": cameras()[1],
        **{str(yaw): turntable(yaw) for yaw in (37, -37, 55, -55, 68, -68, 82, -82, 90, -90)},
    }
    for name, cam in views.items():
        counts = []
        for i, side in enumerate("LR"):
            ids = anchors(head, rings if i == 0 else h.mirror[rings])
            corner = head.xyz[ids.T].reshape(-1, 3)
            uv = cam.project(corner)
            origin = np.floor(uv.min(0)) - 2
            size = np.ceil(uv.max(0)) + 2 - origin
            scale = 3
            covers = ("Head", "Eye_Caruncle", "Eye_Interior_" + side, "Eye_Conjunctiva")
            z = [raster_contact(cam, parts[key], {}, origin, size, scale) for key in covers]
            # Count signed crossings of the projected boundary. At grazing
            # angles the far rim folds over in projection. Filling the union
            # of triangle strips would count background beyond the silhouette.
            loop = (np.r_[uv[::2], uv[1::2][::-1]] - origin) * scale
            opening = aperture_mask(loop, z[0].shape)
            # Anything beyond the anatomical socket is a missed ray even
            # if it eventually hits the back of the skull.
            limit = cam.camera(centers[i])[2] + 0.030
            missed = opening & (np.minimum.reduce(z[:-1]) > limit)
            exposed_ = missed & (z[-1] > limit)
            counts.append(
                {
                    "eye": side,
                    "raysThroughAperture": int(opening.sum()),
                    "withoutLining": int(missed.sum()),
                    "missedRays": int(exposed_.sum()),
                }
            )
        result[name] = counts
    dump(WORK / "visibility.json", {"resolutionScale": 3, "views": result})
    print("Residual eye gaps", sum(eye["missedRays"] for v in result.values() for eye in v))


def khronos_check():
    """Validate all three GLBs with the independent offline Khronos package."""
    package = ENV / "validator/package"
    require((package / "index.js").is_file(), "Missing offline Khronos glTF Validator")
    js = """
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
const [lib, ...paths] = process.argv.slice(1);
const api = (await import(pathToFileURL(lib))).default;
const out = {available:true, version:api.version()};
for (const path of paths) {
  const report = await api.validateBytes(new Uint8Array(await readFile(path)), {maxIssues:0});
  const {numErrors:errors, numWarnings:warnings, messages} = report.issues;
  const codes = {};
  for (const m of messages.filter(m => m.severity <= 1)) codes[m.code] = (codes[m.code] || 0) + 1;
  out[path.split('/').pop()] = {errors, warnings, codes};
}
console.log(JSON.stringify(out));
"""
    run = subprocess.run(
        [
            "node",
            "--permission",
            f"--allow-fs-read={package}/*",
            f"--allow-fs-read={WORK}/studio.*",
            "--input-type=module",
            "-e",
            js,
            str(package / "index.js"),
            str(RAW_GLB),
            str(PACKED),
            str(ROUNDTRIP),
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd=WORK,
    )
    report = json.loads(run.stdout)
    print(report)
    dump(WORK / "validator.json", report)
    for path in (RAW_GLB, PACKED, ROUNDTRIP):
        require(report[path.name]["errors"] == 0, "Khronos errors in " + path.name)


def mouth_probe():
    """Locate every deep neutral ray in face3d_qa's generic 50 mm sweep."""
    import trimesh

    h = Head()
    head = unpacked_parts()[0]
    pts = Frame().world(head.xyz)
    lip = feature_loops(h)[2].anchored(head).perimeter()
    center = pts[lip].mean(0)
    shell = trimesh.Trimesh(pts, head.faces, process=False)
    result = {}
    for x in (-6, 0, 6):
        y = np.linspace(center[1] - 0.026, center[1] + 0.024, 101)
        origins = np.column_stack((np.full_like(y, center[0] + x * 0.001), y, np.full_like(y, 0.35)))
        hits, idx, faces = shell.ray.intersects_location(
            origins, np.tile([0.0, 0.0, -1.0], (len(y), 1)), multiple_hits=False
        )
        z = -hits[:, 2]
        height = y[idx]
        lip_z = max(z[height > center[1] + 0.008].min(), z[height < center[1] - 0.014].min())
        select = (height >= center[1] - 0.022) & (height <= center[1] + 0.018) & (z > lip_z + 0.004)
        samples = (height[select] - center[1]) * 1000
        vertices = head.source[head.faces[faces[select]]]
        result[str(x)] = {
            "flaggedSamples": len(samples),
            "offsetsFromLipMm": np.sort(samples).round(3).tolist(),
            "spanMm": round(float(np.ptp(samples)), 3) if len(samples) > 1 else 0.0,
            "oralCavityHits": int(h.g["mouth_sock"][vertices].any(1).sum()),
            "vermilionHits": int((h.g["upper_lip"] | h.g["lower_lip"])[vertices].any(1).sum()),
        }
    dump(WORK / "probe.json", result)
    print(result)


def diagnostic_gates():
    contact, anatomy_ = record("contact"), record("anatomy")
    eyes = anatomy_["eyes"].values()
    profile = anatomy_["profileLimbus"]
    lids = [state for eye in eyes for state in eye.values() if isinstance(state, dict)]
    studies = record("studies")
    controls = contact["positiveControls"]
    lining = record("lining")
    seams = anatomy_["seams"]
    samples = anatomy_["skinSamples"]
    nose = anatomy_["nostrils"]
    oral = record("oral")
    orientation = oral["exteriorLipOrientation"]
    commissures = anatomy_["commissures"]
    gaze = record("gaze")
    pupil = record("pupil")
    pitch = record("pitch_lag")
    lag = pitch["samples"]
    roundtrip = record("roundtrip")
    channels = roundtrip["dataMaps"]
    alpha = roundtrip["hairAlpha"]
    boat = anatomy_["boatNeck"]
    runtime = record("runtime")
    groom = record("face")["groom"]
    native = record("fibers")["groom"]
    ears = anatomy_["frontEarProjection"]
    validator = record("validator")
    lips = [samples[k] for k in ("outerLip", "wetMargin")]
    gates = {
        "earPeek": ears["left"]["fraction"] > ears["right"]["fraction"] + 0.2,
        "roundCrown": all(view["cleftDepthMm"] < 1.0 for view in anatomy_["crownSilhouette"].values()),
        "dryNasalRim": samples["columella"]["roughness"]["min"] >= 0.58
        and samples["columella"]["oil"]["max"] <= 0.08,
        "nostrilGeometry": nose["maxEdgeMm"] <= 4.0
        and nose["minNormalDot"] > 0
        and nose["intersections"] == 0
        and nose["poses"] == oral["poses"] >= 304,
        "nostrilInteriors": all(
            side["samples"] >= 10
            and all(c <= limit for c, limit in zip(side["maxSrgb"], (130, 80, 70), strict=True))
            and 0.06 <= side["ao"][0] <= side["ao"][1] <= 0.12
            and 0.88 <= side["roughness"][0] <= side["roughness"][1] <= 0.96
            and side["maxOil"] == side["maxTransmission"] == 0
            for side in nose["sides"].values()
        ),
        "nativeCurves": native["blender"] == "5.3.1"
        and native["nativeType"] == "CURVES"
        and native["asset"] == "procedural_hair_node_assets.blend"
        and "Set Hair Curve Profile" in native["modifiers"]
        and set(native["guidesByRegion"]) == set(HAIR_PARTS),
        "surfaceChannels": all(
            d["samples"] > 50 and d["oil"]["min"] > 0.70 and 0.24 <= d["roughness"]["median"] <= 0.30
            for d in lips
        )
        and samples["wetMargin"]["oil"]["median"] > samples["outerLip"]["oil"]["median"] > 0.78
        and samples["wetMargin"]["roughness"]["median"] < samples["outerLip"]["roughness"]["median"]
        and samples["cutaneousLip"]["samples"] >= 30
        and samples["cutaneousLip"]["roughness"]["min"] >= 0.46
        and samples["cutaneousLip"]["oil"]["max"] <= 0.24
        and samples["cavity"]["ao"]["max"] < samples["pinkReturn"]["ao"]["min"]
        and samples["pinkReturn"]["oil"]["median"] >= 0.70
        and samples["concha"]["roughness"]["min"] >= 0.58
        and samples["cavity"]["oil"]["max"] <= 0.15,
        "thickness": samples["solidSkull"]["rayDepthMm"]["p25"] > 80
        and all(
            5 <= samples[k]["rayDepthMm"]["median"] <= 8
            and samples[k]["thickness"]["median"] > samples["solidSkull"]["thickness"]["median"] + 0.48
            for k in ("helix", "earlobe", "alae", "lipFront")
        ),
        "jaw": anatomy_["mandible"]["maxMm"] <= 11.0 and anatomy_["mandible"]["edges"] > 0,
        "wrinklePlacement": all(d["insideRegion"] for d in anatomy_["wrinkles"].values()),
        "correlatedPores": channels["pores"]["cavityVarianceCorrelation"] > 0.5
        and channels["pores"]["slopeVarianceCorrelation"] > 0.35,
        "skinDataMips": all(
            channels[k]["linearUastcRgba"] for k in ("skin_orm_sss", "skin_micro_pores", "skin_wrinkles")
        )
        and channels["skin_orm_sss"]["meanRoughness"][5] > channels["skin_orm_sss"]["meanRoughness"][0],
        "transparentHair": alpha["opaqueClampedLanes"] == 0
        and alpha["maxCoverageChange"] < 0.04
        and all(0 < f < 1 for row in alpha["levels"] for f in row["fraction"]),
        "microStrands": roundtrip["microStrands"]["maxRootGapMm"] < 0.001
        and record("fibers")["shaftCrossings"] == 0
        and runtime["counts"] == {"standard": [64, 32, 80, 64, 16], "ultra": [256, 128, 320, 256, 64]},
        "threeLoader": runtime["glbSha256"] == sha(PACKED)
        and runtime["stats"]["images"] == len(KTX_LINEAR) + len(KTX_SRGB)
        and runtime["reclaimBytes"] == roundtrip["memory"]["reclaimableMorphBytes"],
        "drape": groom["frames"] == runtime["frames"]
        and runtime["testsDegrees"] == SWEEPS
        and set(groom["clips"]) == {*CLIPS, *SWEEPS}
        and groom["intersections"] == groom["staticIntersections"] == 0
        and groom["expressionIntersections"] == groom["flyawayIntersections"] == 0
        and min(runtime["springMaxMm"].values()) > 0,
        "khronos": validator["available"]
        and all(validator[p.name]["errors"] == 0 for p in (RAW_GLB, PACKED, ROUNDTRIP)),
        "boatNeck": boat["neckHemJoin"] == boat["hemBodyJoin"] == boat["flatCapTriangles"] > 0
        and groom["garmentIntersections"] == 0
        and groom["maxSeamGapMm"] == 0.0
        and boat["pairedHeadNeckEdges"] == seams["neckVertices"]
        and boat["pairedHemEdges"] == 2 * boat["neckHemJoin"]
        and boat["capRecessMm"] > 0
        and boat["capHeightVariationMm"] < 0.001
        and all(
            low <= value <= low + 12
            for value, low in zip(boat["meanCrepeSrgb"], (196, 188, 178), strict=True)
        ),
        "orthographicControl": record("likeness")["fixedRightProfile"]["rmsMm"] < 1.5
        and all(record("likeness")["originalCorrespondences"][v]["rmsMm"] < 1.5 for v in ("front", "right")),
        "calibratedLandmarksAndSilhouette": all(
            record("likeness")[view][key] < 1.5
            for view in ("front", "right")
            for key in ("rmsMm", "silhouetteRmsMm", "landmarkRmsMm")
        ),
        "closedInteriors": len(contact["views"]) >= 9
        and all(_MATCHED_SEALS.keys() <= row.keys() and "PBM" in row for row in contact["views"].values())
        and all(not any(counts.values()) for row in contact["views"].values() for counts in row.values()),
        "positiveControls": all(sum(row.values()) > 0 for row in controls.values())
        and controls["smile"]["Teeth_Gums_Upper"] > 0
        and controls["jawOpen"]["Teeth_Gums_Lower"] > 0,
        "lashesAndBrows": len(anatomy_["follicles"]) == 6
        and all(
            d["skinCrossings"] == 0 and d["maxRootGapMm"] < 0.001 for d in anatomy_["follicles"].values()
        ),
        "tearLine": anatomy_["tearLine"]["rimMotionErrorMm"] < 0.001
        and anatomy_["tearLine"]["minNormalArcDegrees"] > 60
        and anatomy_["tearLine"]["medianBowMm"] > 0.05
        and anatomy_["tearLine"]["minConcavityMm"] > 0
        and anatomy_["tearLine"]["maxVError"] == 0,
        "eyeOptics": profile["landmarks"] >= 5
        and profile["fittedDepthSpanMm"] < 0.001
        and profile["rmsMm"] < profile["planarRmsFloorMm"] + 0.10
        and profile["maxMm"] < 2.0
        and set(anatomy_["optics"]) == {"L", "R"}
        and all(
            max(o["corneaAxisDegrees"], o["irisAxisDegrees"]) < 0.1
            and 11.5 <= o["scleralRadiusMm"] <= 12.5
            and 8.0 <= o["cornealRadiusMm"] <= 8.5
            and 1.0 <= o["protrusionMm"] <= 1.3
            and o["irisSamples"] >= 128
            and o["maxIrisUvErrorMm"] < 0.001
            and o["maxLiningDifferenceSrgb"] < 4.0
            for o in anatomy_["optics"].values()
        ),
        "cornea": all(e["corneaCrossings"] == 0 and e["scleraVertexToCorneaMinMm"] > 0 for e in eyes),
        "blink": all(e["closed"]["maxApertureMm"] < 0.001 for e in eyes)
        and all(e["minLidToCorneaMm"] > 0 and e["upperLowerLashCrossings"] == 0 for e in lids),
        "gaze": len(gaze) == 8 and min(gaze.values()) > 0.0,
        "blinkWithGaze": pitch["blinkGazeMm"].keys() == gaze.keys()
        and all(len(row) == 4 and min(row.values()) > 0 for row in pitch["blinkGazeMm"].values()),
        "delayedEyePitch": set(lag) == {"Left", "Right"}
        and pitch["boundsMm"].keys() == lag.keys()
        and all(min(row.values()) > 0.08 for row in pitch["boundsMm"].values())
        and all(
            len(rows) == 5 and all(r["contacts"] == 0 and r["minMm"] > 0.08 for r in rows.values())
            for rows in lag.values()
        ),
        "pupilVisibility": set(pupil) == set(gaze)
        and all(
            len(steps) == 4 and min(min(d.values()) for d in steps.values()) > 1.5 for steps in pupil.values()
        ),
        "socket": lining["maxAttachmentGapMm"] < 0.001
        and all(not any(d.values()) for d in lining["poses"].values()),
        "obliqueVisibility": all(
            d["missedRays"] == 0 for view in record("visibility")["views"].values() for d in view
        ),
        "speechAperture": 5.0 <= anatomy_["oral"]["Tongue out"]["verticalGapMm"] <= 7.0
        and anatomy_["oral"]["Tongue with 70% jaw"]["verticalGapMm"] <= 28.0
        and all(
            anatomy_["oral"][k]["maxApertureMm"] < 0.001 for k in (*_MATCHED_SEALS, "PBM", "Mouth close")
        ),
        "commissures": commissures["outsideLiningRect"] == 0
        and commissures["maxWetEllipseError"] < 0.0001
        and commissures["minSeamNormalDot"] > 0.99999
        and commissures["jawMedianGapMm"] > 12.0
        and 22.0 < commissures["jawMaxGapMm"] < 26.0
        and 7.2 < commissures["upperProjectionMm"] < 8.1
        and 5.6 < commissures["lowerProjectionMm"] < 6.6
        and set(commissures["corners"]) == {"L", "R"}
        and all(
            c["minAo"] >= 0.88 and c["minRgb"][0] > 140 and c["minRgb"][1] > 95 and c["triangles"] >= 64
            for c in commissures["corners"].values()
        ),
        "exteriorLipOrientation": not orientation["failures"]
        and orientation["singleChannels"] == len(CHANNELS)
        and orientation["heldVisemes"] == list(VISEMES)
        and orientation["supportTriangles"] > orientation["incidentTriangles"] > orientation["triangles"]
        and orientation["triangles"] == oral["exteriorLipTriangles"] >= 900
        and orientation["compoundPoses"] == list(_COMPOUND_POSES)
        and orientation["visemeTransitions"] == math.comb(len(VISEMES), 2)
        and orientation["speechTransitions"] == math.comb(len(VISEMES) + len(_COMPOUND_POSES), 2)
        and orientation["intermediatesPerTransition"] == _TRANSITION_STEPS - 1
        and orientation["transitionSignedAreaLowerBoundMm2"] > 0
        and orientation["independentControls"] == list(_LIP_CONTROLS)
        and orientation["extremeCombinations"] == 2 ** len(_LIP_CONTROLS)
        and orientation["jawCloseSamplesPerAxis"] == _SEAL_SAMPLES
        and orientation["poses"]
        >= oral["poses"] + oral["foldIntermediates"] + orientation["extremeCombinations"]
        and orientation["controlBoxSignedAreaLowerBoundMm2"] > 0
        and orientation["reversedTriangles"] == orientation["backwardNormals"] == 0
        and orientation["minTransportedNormalZ"] > 0
        and orientation["minTriangleNormalDot"] > 0
        and orientation["sweepSignedAreaLowerBoundMm2"] > 0
        and orientation["jawCloseSignedAreaLowerBoundMm2"] > 0,
        "lowerLipReturn": set(oral["lowerReturn"]) == {"neutral", "jawOpen", "mouthClose", "matchedFull"}
        and all(
            0 < row["maxEdgeMm"] < 9.0 and 0 < row["maxStretchRatio"] < 4.0
            for row in oral["lowerReturn"].values()
        ),
        "oralClearance": not oral["crossings"]
        and oral["foldIntermediates"]
        == _SEAL_SAMPLES**2 + (_TRANSITION_STEPS - 1) * orientation["speechTransitions"]
        and oral["exteriorLipTriangles"] > 0
        and oral["liningTriangles"] > 0
        and not oral["lipSelfIntersections"]
        and not oral["tongueSelfIntersections"]
        and min(oral["minimumTongueToTeethMm"].values()) > 0
        and not oral["cheekLiningIntersections"]
        and min(oral["minimumLipClearanceMm"].values()) >= 1.0
        and not any(oral["lipTriangleContacts"].values())
        and oral["lowerBorderTriangles"] > 0
        and oral["reversedLowerBorderTriangles"] == 0
        and max(oral["maxTongueRootGapMm"], oral["maxMucosalSeamGapMm"]) < 0.001
        and all(d["missedRays"] == 0 for row in oral["sightlines"].values() for d in row.values())
        and any(d["withoutLining"] > 0 for row in oral["sightlines"].values() for d in row.values())
        and oral["reversedChinTriangles"] == 0
        and all(not any(row["crossings"].values()) for row in anatomy_["oral"].values()),
        "bodySeam": seams["neckVertices"] > 0
        and seams["exactSkinnedSeam"]
        and seams["normalDisagreement"] == 0.0,
        "studyClips": tuple(studies) == CLIPS
        and all(d["maxSeamGapMm"] < 0.001 and not d["yokeIntersections"] for d in studies.values()),
        "blenderShapeChecks": all(record("face")["checks"].values()),
        "blenderMouth": record("face")["wholeHeadProbe"]["checks"]["neutral_mouth_closed"]
        and all(probe["oralCavityHits"] == 0 for probe in record("probe").values()),
        "roundTrip": roundtrip["verified"] and record("packing")["verification"]["ok"],
    }
    return gates


def release_report(doc, digest, manifest, *, reference_image=None, style_image=None):
    from importlib.metadata import version

    from PIL import Image

    verification = record("packing")["verification"]
    packs = record("packing")
    roundtrip = record("roundtrip")
    likeness_ = record("likeness")
    resolved_ref = reference_path(reference_image)
    resolved_style = style_path(style_image)
    style_digest = check_style(resolved_style)
    require(style_digest == record("palette")["styleSha256"], "Stale hair reference")
    require(likeness_["glbSha256"] == digest, "Stale likeness measurements")
    render = checked_render("portraits", 10)
    for batch, count in (("expressions", 60), ("visemes", len(VISEMES))):
        stills = checked_render(batch, count)
        require(stills["studio"] == render["studio"], f"Inconsistent studio lighting in {batch}")
    require(render["studio"]["viewTransform"] == "AgX", "Studio sheets must use AgX")
    require(render["calibration"]["viewTransform"] == "Standard", "Unexpected calibration transform")
    reports = {}
    for path in QA_PLATES.values():
        with Image.open(path) as sheet:
            reports[path.name] = {"sha256": sha(path), "width": sheet.width, "height": sheet.height}
            sheet.verify()
    geometry_ = {}
    for m in doc["meshes"]:
        geometry_[m["name"]] = {
            prim["extras"]["name"]: {
                "vertices": doc["accessors"][prim["attributes"]["POSITION"]]["count"],
                "triangles": doc["accessors"][prim["indices"]]["count"] // 3,
                "positionTargets": len(prim.get("targets", ())),
            }
            for prim in m["primitives"]
        }
    textures = verification["textures"]
    codecs = [item["ktx2"]["codec"] for item in textures]
    require(
        set(codecs) == {"ETC1S", "UASTC"} and len(textures) == len(KTX_LINEAR) + len(KTX_SRGB),
        "Expected 8-bit KTX2 only",
    )
    master_maps = {}
    for group in ("skin", "hair_blonde"):
        for path in sorted(WORK.glob("master_" + group + "_*.png")):
            with Image.open(path) as src:
                master_maps[path.stem[7:]] = list(src.size)
    require(
        len(master_maps) == 6 and all(r == [2048, 2048] for r in master_maps.values()),
        "Missing square masters",
    )
    gates = diagnostic_gates()
    require(all(gates.values()), "Failed bake checks: " + ", ".join(k for k, v in gates.items() if not v))
    strict_profile = likeness_["fixedRightProfile"]["rmsMm"] < 1.5
    legacy = record("face")
    weights = {name: sha(checkpoint(name)) for name in CHECKPOINTS}
    libraries = (
        "google-gnm",
        "jax",
        "tensorflow",
        "ai-edge-litert",
        "pillow",
        "numpy",
        "scipy",
        "opencv-python",
        "trimesh",
        "rtree",
        "jsonschema",
        "huggingface_hub",
    )

    frame = Frame()

    def parameters(c):
        world_rotation = c.R @ frame.rotation.T
        world_translation = c.camera(frame.eyes) - world_rotation @ EYE_ANCHOR
        return {
            "worldR": world_rotation.tolist(),
            "worldTMeters": world_translation.tolist(),
            "R": c.R.tolist(),
            "tMeters": c.t.tolist(),
            "K": c.K.tolist(),
            "projection": "orthographic" if isinstance(c, OrthographicCamera) else "perspective",
        }

    cameras_ = [parameters(c) for c in cameras()]
    return {
        "schemaVersion": "1.0.0",
        "id": manifest["id"],
        "privacyZone": "local_only",
        "asset": {
            "filename": GLB.name,
            "sizeBytes": PACKED.stat().st_size,
            "sha256": digest,
            "manifest": "manifest.json",
            "privacyZone": manifest["privacyZone"],
        },
        "source": {
            "filename": "reference/" + resolved_ref.name,
            "sha256": check_reference(resolved_ref),
            "style": {"filename": "reference/" + resolved_style.name, "sha256": style_digest},
            "width": 1536,
            "height": 1024,
            "cropBoxes": [[0, 0, 768, 1024], [768, 0, 1536, 1024]],
            "privacyZone": "local_only",
            "offMachineUploads": 0,
            "tripoCredits": 0,
            "apiCredits": 0,
            "handling": "Read-only local file. Only the GLB and manifest are runtime artifacts. "
            "Diagnostic plates, fit data and this report stay local.",
        },
        "gates": gates,
        "review": {
            "fixed90DegreeRmsUnder1_5Mm": strict_profile,
            "legacySingleMaterialLayout": legacy["legacyVerifier"]["passed"],
            "legacyMouthProbe": legacy["wholeHeadProbe"]["checks"]["neutral_mouth_closed"],
            "limits": [
                (
                    "The free-pose fit estimates a side yaw near 68.5 degrees. The final cameras are orthographic "
                    "at 0 and 90 degrees. A second control retains the original correspondences, including "
                    "now-occluded landmarks. The landmark-only RMS is higher for that selection."
                ),
                (
                    "The closed manifest schema has no extensions field. Read scenes[0].extras.foundryTutorBust "
                    "and material extras for shader binding data and iris UVs."
                ),
                (
                    "The old two-mesh verifier rejects multiple material primitives and a separate Hair mesh. "
                    "The separate neutral mouth test includes the crease below the lower lip."
                ),
                (
                    "Matching jawOpen and mouthClose weights seal the wet edges. At mouthClose alone the "
                    "lower wet margin slides behind the upper lip and the third fold seals the opening."
                ),
                (
                    "Cycles approximates the TSL materials. Three.js tests exercise decoding and playback offline. "
                    "GPU frame timing and browser captures are separate integration tests."
                ),
            ],
        },
        "build": {
            "python": sys.version.split()[0],
            "libraries": {k: version(k) for k in libraries},
            "googleGnmRevision": "69a73d4e70c0daacdb2af9e71cc8e52260868781",
            "checkpointLicense": "Apache-2.0",
            "repositories": ["google/gnm-v4", "google/glr-v4", "google/gmr-v4"],
            "checkpointSha256": weights,
            "offline": True,
            "renderer": render["renderer"],
            "studio": render["studio"],
            "referencePair": render["calibration"],
            "threads": 4,
        },
        "identity": {
            "variant": "GNM v4 HEAD",
            "sourceVertices": len(Head().xyz),
            "fit": "GLR vit_large, GMR vit_large, JAX FirstOrderFitter / SINGLE_PERSON_IMAGES",
            "views": 2,
            "sharedIdentityDimensions": int(cache("first_order")["identity"].size),
            "predictionMicrobatch": 1,
            "landmarksPerView": int(cache("glr")["points"].shape[1]),
            "temporalSmoothing": False,
            "independentCameras": cameras_,
            "firstOrderCameras": [parameters(c) for c in fitted_cameras()],
            "cameraConvention": "worldR and worldTMeters transform glTF coordinates into a right-handed "
            "camera looking down positive Z with image Y down. For orthographic views K is in pixels per "
            "meter, with the principal point in pixels. R and tMeters refer to the GNM frame.",
            "postFit": "Shared smooth rest-shape correction followed by a coupled height and depth field "
            "for the calibrated orthographic pair. Both rest mesh and expression endpoints are transformed. "
            "No fitted expression or eye rotation in neutral.",
            "measurement": "In-sample calibrated reprojection against GLR points and exposed skin "
            "contours on the decoded mesh. Visibility and sigma <= 4 px selected "
            "on the first-order shape before residual refinement. Millimeters use fitted GNM scale "
            "and the orthographic camera calibration. This is an in-sample test, not a 3D scan.",
            "beforeAndAfterRefinement": record("fit"),
        },
        "likeness": likeness_,
        "geometry": verification["geometry"],
        "byMesh": geometry_,
        "arkit": {
            "source": "GNMVariant.OPENXR_HEAD",
            "faceActions": 63,
            "additionalTongueActions": 5,
            "order": list(CHANNELS),
            "poses": EXPRESSIONS,
            "visemes": VISEMES,
            "gazeJointRadians": {"yaw": 0.55, "pitch": 0.45},
            "gaze": "The neutral optical axes are parallel. The driver adds convergence, applies YXZ "
            "eye joint rotations and attenuates the directional lid shapes through blinks.",
        },
        "runtimeHints": doc["scenes"][0]["extras"]["foundryTutorBust"],
        "threePlayback": record("runtime"),
        "microStrands": {**record("fibers"), **roundtrip["microStrands"]},
        "textureProjection": record("projection"),
        "textures": {
            "masters": master_maps,
            "dataMaps": roundtrip["dataMaps"],
            "runtime": packs["textures"],
            "counts": {c: codecs.count(c) for c in ("ETC1S", "UASTC", "UASTC_HDR")},
            "packing": "Square 2048 px masters. Hair color uses 2048 x 512 and linear "
            "flow and depth use 1024 x 256. The exposed "
            "facial band retains 1:1 vertical texel density in albedo and normal.",
            "hair": {
                "cyclesStrands": len(cache("guides")["curves"]),
                "stripCount": ATLAS_LANES,
                "palette": record("palette"),
                "layers": list(HAIR_PARTS),
                "coverage": roundtrip["hairAlpha"],
            },
        },
        "pack": {
            "tool": "@foundry-3d/gltf-asset-pack",
            "preset": packs["preset"],
            "ok": verification["ok"],
            "errors": verification["errors"],
            "warnings": verification["warnings"],
            "meshopt": verification["hasMeshopt"],
            "ktx2": verification["hasBasisu"],
            "vrmExtensionsPreserved": packs["vrmExtensionsPreserved"],
            "accessorComparisons": roundtrip["accessorComparisons"],
            "khronos": record("validator"),
            "ktxValidation": "Each packed KTX2 matches its source byte-for-byte and passes "
            "ktx validate --gltf-basisu --warnings-as-errors.",
        },
        "sceneVram": roundtrip["memory"],
        "rig": roundtrip["rig"],
        "clips": record("studies"),
        "locomotionClips": 0,
        "anatomy": record("anatomy"),
        "closure": record("contact"),
        "oralClearance": record("oral"),
        "gazeClearanceMm": record("gaze"),
        "eyeLookDownPitchFollow": record("pitch_lag")["samples"],
        "eyeLookDownClearanceBoundMm": record("pitch_lag")["boundsMm"],
        "blinkGazeClearanceBoundMm": record("pitch_lag")["blinkGazeMm"],
        "pupilToLidVerticalMm": record("pupil"),
        "socketClearance": record("lining"),
        "openEyeSightlines": record("visibility"),
        "blenderFaceQa": legacy,
        "neutralMouthProbeByXMm": record("probe"),
        "qaSheets": reports,
    }
