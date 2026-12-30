"""Author the bind sidecars and promote only the verified public files."""

import hashlib
import json
import shutil
import tempfile
import tomllib
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from anatomy import Figure, load
from avatar_rig_kit._face3d import load_config
from avatar_rig_kit.asset_library import assert_public_asset_entry, assert_public_catalog
from export import ROOT, TIERS, json_file
from jsonschema import Draft202012Validator

LIBRARY = ROOT / "assets-library"
BIND = ROOT / "assets-sources" / "bases"
TEMPLATE = LIBRARY / "bases" / "protagonist-human" / "face3d.toml"


def blender_mm(v):
    return np.asarray(v)[..., (0, 2, 1)] * [1000, -1000, 1000]


def rest_pose(folder):
    rig = load(folder / "rig.npz")
    reference = load(folder.parent / "original" / "rig.npz")
    points = np.concatenate([load(folder / (mesh + ".npz"))["v"] for mesh in ("Head", "Desktop")])
    pos = rig["positions"]
    names = rig["names"].tolist()
    if names != reference["names"].tolist():
        raise ValueError("Unstable joint order")
    world = dict(zip(names, pos.tolist(), strict=True))
    fitted = blender_mm(pos)
    before = blender_mm(reference["positions"])
    mat = np.repeat(np.eye(4)[None], len(pos), axis=0)
    mat[:, :3, 3] = fitted - before
    bounds = blender_mm(points)
    return {
        "source_bone_nodes": len(reference["names"]),
        "deform_bones": len(names),
        "target_bones": len(names),
        "source_pivots_mm": dict(zip(names, before.tolist(), strict=True)),
        "fitted_pivots_mm": dict(zip(names, fitted.tolist(), strict=True)),
        "source_to_rest_matrices_mm": dict(zip(names, mat.tolist(), strict=True)),
        "max_weights": 4,
        "bounds_mm": [bounds.min(0).tolist(), bounds.max(0).tolist()],
        "canonical": {
            "coordinateSystem": "gltf_yup_plusz_forward",
            "jointCount": len(names),
            "jointWorldPositions": world,
            "parents": dict(zip(names, rig["parents"].tolist(), strict=True)),
            "bodyVertexOrder": "canonical-quad-v1",
            "zeroRoll": True,
            "soleY": 0.0,
        },
    }


def face_config(folder):
    """Fit the common v2 named-group selectors to the sculpt's bind landmarks."""
    text = TEMPLATE.read_text()
    figure = Figure(folder.name)
    if figure.legacy:
        return text
    cfg = tomllib.loads(text)
    scale = figure.scale * 1000
    h = load(folder / "Head.npz")
    lm = json.loads((folder / "landmarks.json").read_text())
    eye = blender_mm(lm["joints"]["leftEye"])
    nose = blender_mm(lm["face"]["noseTip"])
    center = blender_mm(lm["face"]["mouthCenter"])
    mouth = blender_mm(h["v"][h["g_UpperContact"] > 0])
    corner = mouth[mouth[:, 0].argmax()]
    jaw_scale = corner[0] / cfg["mouth"]["half_width"]
    radius = cfg["eye"]["radius_mm"] * scale * figure.eye_scale
    delta_eye = eye[2] - scale * cfg["eye"]["pivot_mm"][2]
    delta_mouth = center[2] - scale * cfg["mouth"]["line_z"]

    def fit_position(value):
        x, y, z = value
        return blender_mm(figure.head_fit(np.array([[x, z, -y]], float))[0] * figure.scale)

    changes = {
        "head": {
            "midline": center[0],
            "nose": nose,
            "floor": h["v"][:, 1].min() * 1000 - 22 * scale,
            "front_depth": np.asarray(cfg["head"]["front_depth"]) * scale,
        },
        "eye": {"pivot_mm": eye, "radius_mm": radius, "pole": eye - [0, radius, 0]},
        "brow": {"ridge": np.array(cfg["brow"]["ridge"]) * scale + [delta_eye, 0]},
        "mouth": {
            "corner": corner,
            "half_width": corner[0],
            "line_z": center[2],
            "line_y": center[1] - scale * cfg["mouth"]["recess_mm"],
            "teeth_half_width": np.ptp(h["v"][h["g_MaxillaryArch"] > 0, 0]) * 500,
        },
        "cheek": {},
    }
    for section, keys in {
        "eye": "lid_drop_mm lid_up_mm lid_down_mm iris_radius pupil_radius",
        "brow": "inner outer down pinch tension inner_up outer_up",
        "mouth": "throat_radius depth_bow bow recess_mm heights lower_setback jaw_drop jaw_lift "
        "jaw_corner chin_x chin_y chin_drop chin_back jaw_slide jaw_forward shift smile frown "
        "stretch dimple press seal lower_down upper_up pucker funnel tongue_clearance "
        "tongue_reach tongue_lift tongue_curl",
        "cheek": "ala_size size puff squint sneer",
    }.items():
        for key in keys.split():
            changes[section][key] = np.asarray(cfg[section][key]) * scale
    for field in ("lid_drop_mm", "lid_up_mm", "lid_down_mm", "iris_radius", "pupil_radius"):
        changes["eye"][field] *= figure.eye_scale
    changes["mouth"]["throat"] = fit_position(cfg["mouth"]["throat"])
    for field, arch in (("upper_incisor_mm", "MaxillaryArch"), ("lower_incisor_mm", "MandibularArch")):
        incisor = np.flatnonzero(h["g_" + arch])[11]
        changes["mouth"][field] = blender_mm(h["v"][incisor])
    for field, pose in (("rest_tip_mm", "v"), ("extended_tip_mm", "k_tongueOut")):
        tongue = h[pose][h["g_Tongue"] > 0]
        changes["mouth"][field] = blender_mm(tongue[tongue[:, 2].argmax()])
    changes["mouth"]["tongue_tip"] = changes["mouth"]["rest_tip_mm"]
    for field, region in (("jaw_lift", "UpperContact"), ("jaw_drop", "LowerContact")):
        center_vertex = (h["g_" + region] > 0) & (abs(h["v"][:, 0]) < 0.0001)
        delta = (h["k_jawOpen"] - h["v"])[center_vertex, 1]
        changes["mouth"][field] = float(np.max(abs(delta)) * 1000)
    changes["mouth"]["patch"] = np.asarray(cfg["mouth"]["patch"]) * [jaw_scale, scale, scale] + [
        0,
        delta_mouth,
        delta_mouth,
    ]
    changes["mouth"]["chin_z"] = np.asarray(cfg["mouth"]["chin_z"]) * scale + delta_mouth
    for field in ("round_o", "purse"):
        changes["mouth"][field] = np.asarray(cfg["mouth"][field]) * [
            jaw_scale,
            scale,
            scale,
            scale,
            scale,
            1,
        ] + [0, delta_mouth, 0, 0, 0, 0]
    for field in ("ala", "pad"):
        changes["cheek"][field] = fit_position(cfg["cheek"][field])
    section = ""
    lines = []
    for line in text.splitlines():
        if line.startswith("["):
            section = line[1:-1]
        key = line.partition("=")[0].strip()
        if key in changes.get(section, {}):
            array = np.round(np.asarray(changes[section][key], float), 6)
            line = key + " = " + json.dumps(array.tolist(), allow_nan=False)
        lines.append(line)
    return "\n".join(lines) + "\n"


def naming(kind):
    return ("protagonist_hero", "protagonist") if kind == "human" else ("protagonist_" + kind,) * 2


def targets(folder):
    from build import ACTIONS

    glb, stem = naming(folder.name)
    yield "rest_pose_json", "source", "rest_pose.json", folder / "rest_pose.json"
    yield "face_config", "source", "face3d.toml", folder / "face3d.toml"
    for tier in TIERS:
        yield "runtime_glb", tier, f"{glb}_{tier}.glb", folder / (tier + ".glb")
    yield "scalp_cap_glb", "shared", stem + "_scalp_cap.glb", folder / "Scalp.glb"
    yield "landmarks_json", "shared", "landmarks.json", folder / "landmarks.json"
    for tier in TIERS:
        yield "trait_basis_bin", tier, f"{stem}_traits_{tier}.bin", folder / ("traits_" + tier + ".bin")
    for name in ("Head", "Body"):
        for tier in TIERS:
            suffix = "_mobile" if tier == "mobile" else ""
            key = name.lower() + "_tint"
            yield (
                key + "_ktx2",
                tier,
                f"{stem}_{key}{suffix}.ktx2",
                folder / (name + "_Tint_" + tier + ".ktx2"),
            )
    for clip in ACTIONS:
        yield clip + "_npz", "shared", f"clips/{clip}.npz", folder / "corrected" / (clip + ".npz")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(folder, reports):
    kind = folder.name
    key = "protagonist-" + kind
    legacy = kind == "human"
    traits = 14 if legacy else 19
    metrics = {tier: reports[tier]["armpit"]["head_normal"]["std_u8"] for tier in TIERS}
    files = []
    for role, tier, relative, path in targets(folder):
        files.append(
            {
                "role": role,
                "path": f"bases/{key}/{relative}",
                "sha256": digest(path),
                "sizeBytes": path.stat().st_size,
                "tier": tier,
            }
        )
    text = "Legacy-compatible" if legacy else "Athletic " + kind
    entry = {
        "id": key,
        "category": "base",
        "version": "1.0.0",
        "license": "CC-BY-4.0",
        "visibility": "public",
        "description": f"{text} protagonist with a split ARKit-52 head, fitted scalp guide, {traits} sculpt traits and seven motion clips.",
        "source": "Foundry 3D / Blender canonical quad base",
        "files": files,
        "metadata": {
            "archetype": "hero_tripo_p2",
            "rig": "humanoid-rig-v1",
            "expressions": "ARKit-52",
            "motion": "avatar-clip-npz-v1",
            "tintMode": "linear-luma",
            "topology": "canonical-quad-v1",
            "skinReferenceColor": "#e6be9e",
            "regionCount": 32,
            "traitBasis": "F3DT-v1",
            "skinJoints": 64,
            "modularTraits": True,
            "traitCount": traits,
            "traitSchema": "legacy-14" if legacy else "modular-19",
            "headNormalStdU8": metrics["desktop"],
            "headNormalStd255": metrics["desktop"],
            "headNormalStdU8ByTier": metrics,
        },
    }

    from realism import attach

    attach(entry, folder.parent / "face_maps")
    return entry


def copy_checked(src, dst):
    dst.parent.mkdir(exist_ok=True, parents=True)
    if dst.is_file() and digest(dst) == digest(src):
        return
    with tempfile.TemporaryDirectory(dir=dst.parent) as staging:
        temp = Path(staging) / dst.name
        shutil.copyfile(src, temp)
        if digest(temp) != digest(src):
            raise OSError(f"Checksum mismatch for {dst.name}")
        temp.replace(dst)


def install(work, reports):
    from realism import BASES, SHARED, SIZES, attach, bake

    face_maps = work / "face_maps"
    bake(face_maps)
    entries = {}
    plans = [(p, LIBRARY / SHARED / p.name) for p in (face_maps / f"head_{key}.ktx2" for key in SIZES)]
    for kind, tiers in reports.items():
        folder = work / kind
        json_file(folder / "rest_pose.json", rest_pose(folder))
        config = folder / "face3d.toml"
        config.write_text(face_config(folder))
        load_config(config)
        data = manifest(folder, tiers)
        key = data["id"]
        assert_public_asset_entry(data)
        entries[key] = data
        json_file(folder / "manifest.json", data)
        dest = LIBRARY / "bases" / key
        for _, _, name, source in targets(folder):
            plans.append((source, dest / name))
        plans.append((folder / "manifest.json", dest / "manifest.json"))
        name = "protagonist_hero_refreshed" if kind == "human" else "protagonist_" + kind + "_canonical"
        plans.append((folder / "source.blend", BIND / key / (name + ".blend")))
    # Re-read immediately before promotion. Never reset unrelated catalog entries.
    path = LIBRARY / "catalog.json"
    snapshot = path.read_bytes()
    catalog = json.loads(snapshot)
    # A single-base rebuild can still replace the shared texture payloads.
    # Keep every registered consumer on the same digests and UV contract.
    for key in BASES:
        if key in entries or key not in catalog["assets"]:
            continue
        entry = deepcopy(catalog["assets"][key])
        attach(entry, face_maps)
        if entry != catalog["assets"][key]:
            entries[key] = entry
            staged = face_maps / key / "manifest.json"
            staged.parent.mkdir(exist_ok=True)
            json_file(staged, entry)
            plans.append((staged, LIBRARY / "bases" / key / "manifest.json"))
    changed = any(catalog["assets"].get(k) != v for k, v in entries.items())
    catalog["assets"].update(entries)
    if changed:
        catalog["updatedAt"] = datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    schema = json.loads((ROOT / "contracts/shared-asset-library.schema.json").read_text())
    Draft202012Validator(schema).validate(catalog)
    assert_public_catalog(catalog)
    json_file(work / "catalog.json", catalog)
    for src, dst in plans:
        copy_checked(src, dst)
    if path.read_bytes() != snapshot:
        raise RuntimeError("Catalog changed concurrently. Re-read before merging.")
    copy_checked(work / "catalog.json", path)
    for data in entries.values():
        for f in data["files"]:
            if digest(LIBRARY / f["path"]) != f["sha256"]:
                raise OSError("Installed payload checksum mismatch")
    print("Registered", ", ".join(entries), flush=True)
