"""Deterministic checks against the delivered bytes, never preview geometry."""

import hashlib
import json
import tempfile
from itertools import product
from pathlib import Path

import clearance
import geometry
import motion
import numpy as np
import portrait_qa
from anatomy import load
from avatar_rig_kit._face3d import ARKIT_NAMES
from avatar_rig_kit._tooling import image_bytes, read_glb, read_primitive
from avatar_rig_kit.armpit_qa import (
    _ktx_rgba8,
    _prepare_audit,
    audit_glb_shoulder_armpit,
    build_standard_pose_transforms,
    load_npz_clip_transforms,
    skin_vertices,
    unpack_weights,
)
from avatar_rig_kit.bust_baker import _resident
from avatar_rig_kit.cage_baker import verify_linear_uastc_tint_mask
from avatar_rig_kit.normalize_humanoid_rig import audit_document
from avatar_rig_kit.pis_weights import Skeleton
from avatar_rig_kit.scalp_cap_baker import verify_scalp_cap
from avatar_rig_kit.trait_basis import (
    ALL_SOCKETS,
    MODULAR_TRAIT_NAMES,
    TRAIT_NAMES,
    read_trait_basis,
    self_intersections,
)
from export import TIERS, dimension, json_file, verify_pack
from landmarks import anchor_ids
from sculpts import source_map


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_textures(doc, folder, tier, packed, meshes, source, face_groups):
    expected = {s + "_" + m for s in ("body", "head") for m in ("albedo", "nrm", "orm")}
    require(packed["hasBasisu"] and packed["hasMeshopt"], "Missing Basis or meshopt")
    require(
        len(packed["textures"]) == 6 and {t["name"] for t in packed["textures"]} == expected,
        "Unexpected texture set",
    )
    seen = set()
    sides = {}
    for item in packed["textures"]:
        size = dimension(tier, item["name"])
        sides[item["name"]] = size
        data = item["ktx2"]
        require(data["codec"] == "UASTC" and data["width"] == data["height"] == size, "Non-LDR atlas")
        require(
            data["transferName"] == ("srgb" if item["name"].endswith("_albedo") else "linear"),
            "Wrong color space",
        )
    samples = {}
    oral = {}
    head_maps = {}
    mask_bytes = 0
    for mesh, (attrs, _, _) in meshes.items():
        ids = source[mesh]
        uv = attrs["TEXCOORD_0"]
        require(np.all(np.isfinite(uv)) and uv.min() >= 0 and uv.max() <= 1, "Invalid UV chart")
        # Compare both sides after texture encoding, not just the PNG inputs.
        seam = ids < 64
        for i, im in enumerate(doc.data["images"]):
            if im["name"].startswith(mesh.lower() + "_"):
                size = sides[im["name"]]
                y, x = np.clip((uv[:, [1, 0]] * size).astype(int), 0, size - 1).T
                role = im["name"].split("_")[1]
                image = image_bytes(doc, i)
                seen.add(hashlib.sha256(image).digest())
                rgb = _ktx_rgba8(image)
                if mesh == "Head" and role in ("albedo", "orm"):
                    head_maps[role] = rgb
                colors = np.unique(rgb[y[seam], x[seam], :3], axis=0)
                require(len(colors) == 1, "Inconsistent neck color")
                require(
                    samples.setdefault(role, colors[0].tolist()) == colors[0].tolist(),
                    "Different neck colors across the split",
                )
        mask = folder / (mesh + "_Tint_" + tier + ".ktx2")
        name = mesh.lower() + "_tint"
        size = sides[name] = dimension(tier, name)
        y, x = np.clip((uv[:, [1, 0]] * size).astype(int), 0, size - 1).T
        info = verify_linear_uastc_tint_mask(mask)
        mask_bytes += sum(16 * ((max(1, size >> level) + 3) // 4) ** 2 for level in range(info["levels"]))
        image = mask.read_bytes()
        seen.add(hashlib.sha256(image).digest())
        m = _ktx_rgba8(image)
        require(m.shape == (size, size, 4), "Invalid tint atlas shape")
        if mesh == "Head":
            head_maps["tint"] = m
            oral = portrait_qa.oral_materials(meshes[mesh], face_groups, head_maps)
            require(not m[:, :, 3].any() and (m[:, :, :3].max((0, 1)) > 0).all(), "Invalid Face masks")
            require(np.all(m[y[seam], x[seam]] == [255, 0, 0, 0]), "Missing skin tint at neck")
        else:
            leg = np.where(ids >= 8486, 8486, 5885)
            first = 8 if folder.name == "feminine" else 11
            exposed = (
                seam | ((ids >= 2526) & (ids < 5878)) | ((ids >= leg + 40 * first) & (ids < leg + 40 * 44))
            )
            require(not m[y[exposed], x[exposed]].any(), "Body tint on a bare limb or neck")
            require((m.max((0, 1)) > 0).all(), "Unused garment mask")
    require(samples["albedo"] == [230, 190, 158], "Wrong reference skin swatch")
    require(len(seen) == 8, "Duplicate maps")
    # Match the portrait baker's conservative decoded buffer and mip accounting,
    # including the two external masks. This is an estimate, independent of live GPU telemetry.
    total = packed["vram"]["block8bppBytes"] + mask_bytes
    estimate = _resident(doc, {"vram": {"block8bppBytes": total}})
    return {
        "uastcLdr": 8,
        "uastcHdr": 0,
        "duplicateMaps": 0,
        "decodedSeam": samples,
        "oralCharts": oral,
        "mapSizes": sides,
        "estimatedResident": estimate,
    }


def check_cap(folder, head):
    attrs, faces, _ = read_primitive(read_glb(folder / "Scalp.glb"), "Scalp_Cap")
    if folder.name != "human":
        require("_HAIR_GROWTH" in attrs and "_RADIAL_OFFSET_M" in attrs, "Missing scalp attributes")
    a, f, _ = head
    v, weld = np.unique(a["POSITION"], axis=0, return_inverse=True)
    report = verify_scalp_cap(
        attrs["POSITION"],
        faces,
        v,
        weld.ravel()[f],
        uv=attrs["TEXCOORD_0"],
        hair_growth=attrs.get("_HAIR_GROWTH"),
        radial_offset_m=attrs.get("_RADIAL_OFFSET_M"),
    )
    require(report["ok"] and report["max_gap_m"] <= 0.0025, report["failures"])
    return report


def check_geometry(doc, meshes, source, tier, lm):
    audit = audit_document(doc, require_khr_character=True)
    require(audit["ok"], audit["errors"])
    require(len(doc.data["skins"]) == 1 and len(doc.data["skins"][0]["joints"]) == 64, "Skin palette")
    require(set(doc.data["extensions"]) >= {"VRMC_vrm", "KHR_character"}, "Rig extensions")
    require(doc.data["asset"]["extras"]["regionNames"] == geometry.REGIONS, "Region map mismatch")
    require(audit["head_vertices"] <= 7000 and audit["head_morph_vram_mib"] <= 4.5, "Morph budget")
    fields = ("POSITION", "NORMAL", "WEIGHTS_0", "JOINTS_0")
    seams = {}
    vertices = []
    faces = []
    count = 0
    for name, (a, f, m) in meshes.items():
        v = a["POSITION"]
        size = lm["vertexCountsByTier"][tier][name]
        require(len(v) == size, "Landmark size mismatch")
        require(set(m) == (set(ARKIT_NAMES) if name == "Head" else set()), "Nonfacial or missing shapes")
        require(all(np.isfinite(arr).all() for arr in a.values()), "Nonfinite primitive")
        weights = a["WEIGHTS_0"]
        require(
            weights.shape == (len(v), 4) and "WEIGHTS_1" not in a and weights.min() >= 0, "Invalid weights"
        )
        np.testing.assert_allclose(weights.sum(1), 1, atol=2e-7)
        reg = a["_REGION_ID"]
        require(reg.dtype.kind in "ui" and np.all(reg[f] == reg[f[:, :1]]), "Mixed triangle region")
        require(set(reg) == ({0} if name == "Head" else set(range(1, 32))), "Missing anatomical zone")
        idx = source[name]
        for i in range(64):
            zone = idx == i
            require(zone.any(), "Missing seam")
            for key in fields:
                data = a[key][zone]
                ref = seams.setdefault((i, key), data[0])
                require(np.all(data == ref), f"Split neck {key} {i}")
        for delta in m.values():
            require(not delta[idx < 64].any(), "Facial animation moves neck")
        vertices.append(v)
        faces.append(f.astype(int) + count)
        count += len(v)
    triangles = np.concatenate(faces)
    v = np.concatenate(vertices)
    require(tier != "mobile" or len(triangles) <= 15000, "Mobile triangle budget")
    topology = geometry.check_surface(v, triangles)
    require(not any(topology[k] for k in ("nonManifoldEdges", "duplicateDirectedEdges", "slivers")), topology)
    vv, inv = np.unique(v, axis=0, return_inverse=True)
    hits = self_intersections(vv, inv.ravel()[triangles])
    require(not hits, f"Rest intersections {hits[:5]}")
    result = {
        k: audit[k]
        for k in (
            "height_m",
            "max_weights_per_vertex",
            "max_weight_sum_error",
            "body_triangles",
            "head_vertices",
            "head_morph_vram_mib",
            "head_morph_count",
            "body_morph_count",
        )
    }
    return {
        **result,
        **topology,
        "triangles": len(triangles),
        "joints": 64,
        "restIntersections": 0,
        "rawPositionMorphBytes": audit["head_vertices"] * 52 * 12,
    }


def check_registration(doc, basis, source, meshes, lm, legacy):
    nodes = doc.data["nodes"]
    ids = {n["name"]: i for i, n in enumerate(nodes)}
    sk = Skeleton.from_gltf(doc, skin=0)
    expected = {k: sk.rest[i, :3, 3] for i, k in enumerate(sk.names)}
    for k, point in lm["joints"].items():
        np.testing.assert_allclose(expected[k], point, atol=2e-7)
    for key, entry in lm["sockets"].items():
        node = nodes[ids[key]]
        parent = nodes[ids[entry["parent"]]]
        require(ids[key] in parent["children"], "Unattached socket")
        loc = np.asarray(node.get("translation", [0, 0, 0]))
        np.testing.assert_allclose(entry["localPos"], loc, atol=1e-7)
        np.testing.assert_allclose(expected[entry["parent"]] + loc, entry["worldPos"], atol=2e-7)
    if not legacy:
        require(set(lm["sockets"]) == set(ALL_SOCKETS), "Expected seven socket landmarks")
    for key, (mesh, anchors) in anchor_ids().items():
        ids = source[mesh]
        anchors = [np.flatnonzero(ids == i)[0] for i in anchors]
        rest = meshes[mesh][0]["POSITION"][anchors].astype(float).mean(0)
        np.testing.assert_allclose(rest, lm["sockets"][key]["worldPos"], atol=1e-7)
        for trait in basis.traits.values():
            if legacy and key not in trait.socket_deltas:
                continue
            value = trait.meshes.get(mesh)
            d = np.zeros(3) if value is None else value[anchors].astype(float).mean(0)
            np.testing.assert_allclose(trait.socket_deltas[key], d, atol=1e-10)
    for t in basis.traits.values():
        require(not np.any(t.socket_deltas["Socket_Head"]), "Head pivot drift")
        for key, d in t.meshes.items():
            require(not np.any(d[source[key] < 64]), "Neck displaced by a trait")


def closures(h):
    result = {}
    for name, region in (("eyeBlinkLeft", "LidLeft"), ("eyeBlinkRight", "LidRight"), ("neutral", "Contact")):
        p = h["v" if name == "neutral" else "k_" + name]
        upper, lower = [p[h["g_" + key + region] > 0] for key in ("Upper", "Lower")]
        d = np.linalg.norm(upper[:, None] - lower, axis=2)
        gap = max(d.min(0).max(), d.min(1).max())
        require(gap < (0.0003 if name == "neutral" else 0.00003), "Open lip or eyelid seam")
        result[name] = float(gap * 1000)
    return result


def check_body_sweep(folder, doc, mesh, basis):
    """Use Blender's BVH to test the complete skinned Body at full frame rate."""
    from build import blender

    sk = Skeleton.from_gltf(doc, skin=0)
    a, f, _ = mesh
    v, ids, weld = np.unique(a["POSITION"], axis=0, return_index=True, return_inverse=True)
    weld = weld.ravel()
    weights = unpack_weights(a["JOINTS_0"], a["WEIGHTS_0"], len(sk.names))
    np.testing.assert_array_equal(weights[ids][weld], weights)
    variants = {"neutral": v}
    if "build" in basis.traits:
        for build, age in product((-1, 1), (0, 1)):
            values = {"build": build, "age": age}
            points = basis.apply("Body", a["POSITION"], values)
            np.testing.assert_array_equal(points[ids][weld], points)
            variants[f"build{build:+}_age{age}"] = points[ids]
    poses = list(build_standard_pose_transforms(sk).items())
    for path in sorted((folder / "corrected").glob("*.npz")):
        poses.extend(load_npz_clip_transforms(path, sk, max_frames=1000))
    labels, matrices = zip(*poses, strict=True)
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        data = Path(scratch) / "sweep.npz"
        np.savez(
            data,
            points=list(variants.values()),
            variants=list(variants),
            faces=weld[f],
            weights=weights[ids],
            matrices=matrices,
            frames=labels,
        )
        blender("blender.py", folder, "body_sweep", data)
    return {"frames": len(poses), "variants": list(variants), "selfIntersections": 0}


def shoulders_at_extremes(folder, doc, mesh, basis):
    """Also test the moving shoulders after the quantized body edits."""
    if "build" not in basis.traits:
        return {}
    sk = Skeleton.from_gltf(doc, skin=0)
    joints = {name: point for name, point in zip(sk.names, sk.rest[:, :3, 3], strict=True)}
    a, f, _ = mesh
    w = unpack_weights(a["JOINTS_0"], a["WEIGHTS_0"], len(sk.names))
    poses = list(build_standard_pose_transforms(sk).items())
    for path in sorted((folder / "corrected").glob("*.npz")):
        poses.extend(load_npz_clip_transforms(path, sk, max_frames=1000))
    result = {}
    for build, age in product((-1, 1), (0, 1)):
        v = basis.apply("Body", a["POSITION"], {"build": build, "age": age}).astype(float)
        audit = _prepare_audit(v, f, joints, w, sk.names, None, None, None, 0.005, 0.0, True)
        worst = 0.0
        minimum = 1.0
        for name, matrices in poses:
            report = audit(skin_vertices(v, w, matrices), matrices, name)
            require(report["ok"], (build, age, report["failures"]))
            worst = max(worst, report["max_crater_depth_m"])
            minimum = min(minimum, report["min_normal_dot"])
        require(worst < 0.005, "Crater depth at build or age limit")
        result[f"build{build:+}_age{age}"] = {
            "maxCraterMm": worst * 1000,
            "poses": len(poses),
            "minNormalDot": minimum,
        }
    return result


def verify_tier(folder, tier, landmarks):
    from build import ACTIONS, MESH_NAMES

    path = folder / (tier + ".glb")
    doc = read_glb(path)
    packed = verify_pack(path, tier)
    meshes = {k: read_primitive(doc, k) for k in ("Body", "Head")}
    source = {}
    cages = {}
    for name, src in zip(("Body", "Head"), MESH_NAMES[tier], strict=True):
        cages[name] = m = load(folder / (src + ".npz"))
        a, _, keys = meshes[name]
        order = source_map(m, a["POSITION"])
        source[name] = m["source"][order]
        if name == "Head":
            groups = {k[2:]: np.flatnonzero(g[order] > 0) for k, g in m.items() if k.startswith("g_")}
        for k, d in keys.items():
            rest = m["v"][order]
            np.testing.assert_allclose(d, m["k_" + k][order] - rest, atol=5e-8)
    legacy = folder.name == "human"
    binary = folder / ("traits_" + tier + ".bin")
    basis = read_trait_basis(binary, expected_counts=landmarks["vertexCountsByTier"][tier])
    require(basis.asset_id == landmarks["assetId"] and basis.tier == tier, "Wrong F3DT identity")
    require(set(basis.traits) == set(TRAIT_NAMES if legacy else MODULAR_TRAIT_NAMES), "Trait names")
    check_registration(doc, basis, source, meshes, landmarks, legacy)
    result = {
        "traitBytes": binary.stat().st_size,
        "geometry": check_geometry(doc, meshes, source, tier, landmarks),
        "cap": check_cap(folder, meshes["Head"]),
        "textures": check_textures(doc, folder, tier, packed, meshes, source, groups),
        "closureMm": closures(cages["Head"]),
    }
    if not legacy:
        result["portrait"] = portrait_qa.measure(meshes["Head"], groups, landmarks)
    rig = load(folder / "rig.npz")
    clips = folder / "corrected"
    a = meshes["Body"][0]
    result["motion"] = motion.verify_motion(
        clips, rig, {"v": a["POSITION"].astype(float), "w": unpack_weights(a["JOINTS_0"], a["WEIGHTS_0"], 64)}
    )
    require(set(result["motion"]) == set(ACTIONS), "Clip collection")
    print(folder.name, tier, "surface, registration, motion and textures passed", flush=True)
    result["embeddedFrames"] = check_embedded(folder, doc, meshes["Body"])
    result["wholeBody"] = check_body_sweep(folder, doc, meshes["Body"], basis)
    if legacy:
        gestures = audit_glb_shoulder_armpit(
            path,
            clip_paths=sorted((folder / "gestures").glob("*.npz")),
            include_standard_poses=False,
            max_frames_per_clip=1000,
        )
        require(gestures["ok"], gestures["failures"][:8])
        result["additionalGestures"] = {
            k: v for k, v in gestures.items() if k not in ("poses", "glb", "elapsed_s")
        }
    result["face"] = clearance.check(folder, tier)
    print(folder.name, tier, "facial sweep passed", flush=True)
    full = audit_glb_shoulder_armpit(
        path,
        clip_paths=sorted(clips.glob("*.npz")),
        max_frames_per_clip=1000,
        check_head_normal=True,
        max_crater_depth_m=0.005,
        min_head_normal_std_u8=10.0,
    )
    json_file(folder / ("shoulders_" + tier + ".json"), full)
    require(full["ok"], full["failures"][:8])
    require(full["max_crater_depth_m"] < 0.005, "Crater depth at neutral build")
    result["armpit"] = {k: v for k, v in full.items() if k not in ("poses", "glb", "elapsed_s")}
    require(full["poses_tested"] == 4 + sum(a["frames"] for a in result["motion"].values()), "Frame count")
    print(folder.name, tier, "all frames passed", flush=True)
    result["buildExtremes"] = shoulders_at_extremes(folder, doc, meshes["Body"], basis)
    json_file(folder / ("verified_" + tier + ".json"), result)
    return result


def verify(folder):
    from build import blender

    blender("blender.py", folder, "validate", scene=folder / "source.blend")
    lm = json.loads((folder / "landmarks.json").read_text())
    return {tier: verify_tier(folder, tier, lm) for tier in TIERS}


def check_embedded(folder, doc, mesh):
    """Test names, stride, duration, translations and every non-static rotation."""
    from avatar_motion_rig.clip_npz import load_clip_npz
    from motion import BONUS, animation_tracks

    animations = {a["name"]: a for a in doc.data["animations"]}
    paths = sorted((folder / "corrected").glob("*.npz"))
    if folder.name == "human":
        paths.extend(folder / "gestures" / (name + ".npz") for name in BONUS)
    require({p.stem for p in paths} == set(animations), "Missing embedded performance")
    spring = doc.data["extensions"]["VRMC_springBone"]
    require(not spring["springs"] and len(spring["colliders"]) == 2, "Unexpected base spring response")
    frames = {}
    for path in paths:
        clip = load_clip_npz(path)
        tracks, extras = animation_tracks(clip)
        take = animations[clip.clip_name]
        require(take["extras"] == extras, "Different motion metadata")
        frames[clip.clip_name] = len(clip.hips_pos)
        timeline = np.arange(len(clip.hips_pos)) / clip.fps
        for chan in take["channels"]:
            node = doc.data["nodes"][chan["target"]["node"]]["name"]
            key = (node, chan["target"]["path"])
            sampler = take["samplers"][chan["sampler"]]
            require(sampler.get("interpolation", "LINEAR") == "LINEAR", "Unexpected playback mode")
            np.testing.assert_array_equal(doc.array(sampler["input"]).ravel(), timeline.astype(np.float32))
            np.testing.assert_allclose(doc.array(sampler["output"]), tracks.pop(key), atol=2.0e-7, rtol=0)
        require(not tracks, "Missing motion track")
    return frames
