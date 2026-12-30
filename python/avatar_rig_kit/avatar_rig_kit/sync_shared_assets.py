"""Promote verified Wave 2 shared assets or verify a populated cache offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from ._gltf import read_glb_chunks
from .asset_library import (
    LOCAL_ASSETS_CONFIG_FILENAME,
    PrivacyBoundaryError,
    _asset_path,
    _is_private_reference_path,
    _parse_local_assets_config,
    _resolve_layered_record,
    _validate_catalog,
    assert_public_asset_entry,
    assert_public_catalog,
    compute_sha256,
    load_catalog,
    resolve_foundry_assets_dir,
    verify_catalog,
)
from .hair_card_gen.atlas_baker import GROOM_MAPS, HAIR_CUTOFF
from .hair_card_gen.build import BUDGETS, TUCKS
from .hair_card_gen.fit import BASES as HAIR_BASES
from .hair_card_gen.styles import STYLES as _HAIR_STYLES

_ROOT = Path(__file__).resolve().parents[3]
_SCHEMA_VERSION = "1.0.0"
_HERO = "protagonist-human"
_NEKO = "neko-scholar"
_JACKET = "explorer-tech-jacket"
_GOGGLES = "forehead-goggles"
_HELMET = "explorer-helmet"
_HAIR = "protagonist-hair"
_TIERS = ("desktop", "mobile")
_HERO_CLIPS = ("walk", "run", "jump", "fall", "land", "idle", "idle_happy")
_NEKO_CLIPS = ("walk", "run")
_WAVE2_HAIR_MAX_SKIN_JOINTS = 30

# Verified Wave 2 release revision and deterministic UTC timestamps.
_RELEASE = "40f277d894f5e80ddcdf55eea81c3fd2f1e3cb9a"
_UPDATED_AT = "2026-12-29T20:14:47Z"
_MANIFEST_DIGESTS = {
    "41581de1f9aae184ad3b12c08e16be80484943f809c24f36ba8429ada47c1793",
}
_EXTERNAL_SHA = {
    "companion_desktop.glb": "4c66be138235d69cb54f7552356544b3391e3b5a46d7f32408b1d29d7d4818b1",
    "companion_mobile.glb": "3b66e7dc7a88f39a127a6f55449f433308e7d0cca6100ea72d4dcc0932b86c53",
    "companion/walk.npz": "eb6b7d8c7d14933ab821c0f5e4c375e3a2d57610d0f2e52f3b56dd44b269e32e",
    "companion/run.npz": "5f9a86a9b50ac81b3280e339e138514bacbd40147f58eb84a599446953ae3418",
    "protagonist_hero/walk.npz": "8827f9c1643f5729b761ad4b388be449071d04f7376d0ac5effc7114ab83402f",
    "protagonist_hero/run.npz": "a3f24e0b2e82529e625c304f20a261174f596e68df04aeec7ee78a08fb2d8a66",
    "protagonist_hero/jump.npz": "d4dc05c303258a13586ddc772e4cb2a47f7bd5353fb7b92a0da94949acd7f196",
    "protagonist_hero/fall.npz": "510956d0f539f6f7ee5a02d5f536b14fb93f006d4a741aabc6e1f9720c480905",
    "protagonist_hero/land.npz": "677ca706931611c0d6b3c900f06271205b5e5360c772f74fa1407981813bb0a6",
    "protagonist_hero/idle.npz": "cb826d4d27a8ab565473644c0a6a9e7cbe77109352b611f7f43d10d9a02fa667",
    "protagonist_hero/idle_happy.npz": "8bb7b86487d01d8ade825f259a79b58d3a5db476d73981a214bbdb2e906dec8d",
}
_TUTORS_AT = "2026-12-29T20:14:47Z"
_REALISTIC = "realistic-female"
_TUTOR_GLBS = {
    "neko-scholar-bust": "neko_scholar_bust.glb",
    "stylized-human-bust": "stylized_human_bust.glb",
    _REALISTIC: "realistic_female.glb",
}


def _check_asset_id(asset_id: str) -> None:
    if not asset_id or asset_id.endswith("-v1"):
        raise ValueError(f"Legacy -v1 or empty asset ID is forbidden: {asset_id!r}")


def _entry(
    asset_id: str, category: str, license: str, description: str, source: str, **metadata: object
) -> dict:
    _check_asset_id(asset_id)
    return {
        "id": asset_id,
        "category": category,
        "version": _SCHEMA_VERSION,
        "license": license,
        "description": description,
        "source": source,
        "files": [],
        "metadata": metadata if category == "tutor" else {"sourceRevision": _RELEASE, **metadata},
    }


def _entries() -> dict[str, dict]:
    base = {"rig": "humanoid-rig-v1", "expressions": "ARKit-52", "motion": "avatar-clip-npz-v1"}
    fits = {"hero_tripo_p2": _HERO}
    return {
        _HERO: _entry(
            _HERO,
            "base",
            "CC-BY-4.0",
            "Canonical quad protagonist with a split ARKit-52 head, a UV scalp guide, a 14-trait basis and reference locomotion.",
            "Foundry 3D / protagonist_hero P2.0 / Blender canonical quad base",
            archetype="hero_tripo_p2",
            tintMode="linear-luma",
            topology="canonical-quad-v1",
            skinReferenceColor="#e6be9e",
            regionCount=32,
            traitBasis="F3DT-v1",
            skinJoints=84,
            **base,
        ),
        _NEKO: _entry(
            _NEKO,
            "base",
            "CC-BY-4.0",
            "Neko Scholar companion with humanoid character metadata, constrained ear, coat and tail springs, and locomotion.",
            "Foundry 3D / Neko Scholar companion",
            sourceSkeleton="mixamo",
            springChains=7,
            springJointLimits=27,
            **base,
        ),
        _JACKET: _entry(
            _JACKET,
            "wearable",
            "CC-BY-4.0",
            "Explorer tech jacket fitted to the canonical quad protagonist with bind-space cages, region deletion and linear RGBA tint masks.",
            "Foundry 3D / explorer tech jacket / Blender canonical fit",
            fits=fits,
            cageRecordBytes=20,
            tintMode="linear-luma",
            bodyTopology="canonical-quad-v1",
            regionCount=32,
            fabricDeformation={
                "sourceTopology": "manifold, welded",
                "loosePanels": "Keep separable by material, region or pin weight before merging.",
                "tier0": "Barycentric .cage.bin on the unpruned body, then apply the matching delete group.",
                "tier1": {
                    "solver": "VRMC_springBone",
                    "colliders": ["sphere", "capsule"],
                    "rig": "VRM-Core",
                    "keyframeSpringChains": False,
                    "maxSkinJoints": 96,
                },
                "tier2": "Optional offline multi-layer cloth simulation on separable panels.",
            },
        ),
        _GOGGLES: _entry(
            _GOGGLES,
            "wearable",
            "CC-BY-4.0",
            "Brass and slate survey goggles with a continuous curved strap shared by all four hairstyles.",
            "Foundry 3D / Blender 5.3 / Socket_Head",
            fits=fits,
            mount="rigid",
            socket="Socket_Head",
            parentBone="head",
            positioning="socket_plus_hair_clearance",
        ),
        _HELMET: _entry(
            _HELMET,
            "wearable",
            "CC-BY-4.0",
            "Open-neck ceramic explorer helmet with twin ear sensors, recessed crown vents and a curved electrochromic HUD visor.",
            "Foundry 3D / Blender 5.3 / Socket_Head",
            fits=fits,
            mount="rigid",
            socket="Socket_Head",
            parentBone="head",
            hairModeDefault="tuck",
            hairModes=["tuck", "hide"],
            hairMorph="hatTuck",
            helmetSafeTuck=1.0,
            shell="Helmet_Shell",
            tintMode="garment-rgba",
            tintMaskRole="tint_ktx2",
            tintChannels={
                "R": "suitPrimaryHex",
                "G": "suitSecondaryHex",
                "B": "suitAccentHex",
                "A": "metalTrimHex",
            },
            visor={
                "mesh": "Helmet_Visor",
                "visorMaterial": True,
                "minOpacity": 0.15,
                "maxOpacity": 0.95,
                "defaultOpacity": 0.25,
                "hudMask": "emissiveTexture",
                "hudEmissiveHexSource": "suitAccentHex",
            },
        ),
        _HAIR: _entry(
            _HAIR,
            "wearable",
            "CC-BY-4.0",
            "Six layered, single-draw haircuts with a fitted root fade, limited springs and independent helmet and goggle tucks.",
            "Foundry 3D / Scalp_Cap / Blender 5.3 Hair Curves and Cycles",
            fits={base.removeprefix("protagonist-"): base for base in HAIR_BASES},
            styles=list(_HAIR_STYLES),
            proxyNormal="_PROXY_NORMAL",
            geometryStyle="cards",
            mesh="Body_Hair",
            alphaMode="MASK",
            alphaCutoff=HAIR_CUTOFF,
            celAlphaMode="OPAQUE",
            morphTarget="hatTuck",
            morphTargets=list(TUCKS),
            atlas={
                "lanes": 6,
                "maps": list(GROOM_MAPS),
                "depthPacking": ["depth", "ambientOcclusion", "strandId"],
            },
        ),
    }


def _require_digest(path: Path, expected: str) -> None:
    if compute_sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch for verified source {path}, expected {expected}")


def _release_files(avatar: Path) -> dict[str, str]:
    """Use the checked delivery manifest, never decoded QA, replay or retired fit directories."""
    manifest = avatar / "manifest.json"
    if compute_sha256(manifest) not in _MANIFEST_DIGESTS:
        raise ValueError(f"SHA-256 mismatch for verified source {manifest}")
    hashes: dict[str, str] = {}

    def collect(node: object) -> None:
        if isinstance(node, dict):
            if "file" in node and "sha256" in node:
                hashes[node["file"]] = node["sha256"]
            for value in node.values():
                collect(value)
        elif isinstance(node, list):
            for item in node:
                collect(item)

    collect(json.loads(manifest.read_text(encoding="utf-8")))
    return hashes


class _Promotion:
    """Describe and check every input before replacing any cache files."""

    def __init__(self) -> None:
        self.entries = _entries()
        self.updated_at = _UPDATED_AT
        self.payloads: dict[str, Path | bytes] = {}

    def add(
        self,
        asset_id: str,
        role: str,
        source: Path | bytes,
        tier: str = "source",
        *,
        name: str | None = None,
        expected: str | None = None,
    ) -> None:
        _check_asset_id(asset_id)
        entry = self.entries[asset_id]
        if isinstance(source, Path):
            name = name or source.name
            digest, size = compute_sha256(source), source.stat().st_size
        else:
            if not name:
                raise ValueError("Embedded payloads need a destination name")
            digest, size = hashlib.sha256(source).hexdigest(), len(source)
        if expected is not None and digest != expected:
            raise ValueError(f"SHA-256 mismatch for verified source {name}, expected {expected}")
        path = f"{entry['category']}s/{asset_id}/{name}"
        if _is_private_reference_path(path):
            raise PrivacyBoundaryError(
                f"Privacy boundary violation ({asset_id}): refusing to stage tutors/<id>/reference/ path {path!r}"
            )
        if asset_id == _GOGGLES and ("/fits/" in path or path.endswith("/fits")):
            raise ValueError(f"Retired forehead-goggles fits/ path is forbidden in Wave 2: {path}")
        if any(f["role"] == role and f["tier"] == tier for f in entry["files"]):
            raise ValueError(f"Duplicate role/tier for {path}")
        if path in self.payloads:
            existing = next((f for f in entry["files"] if f["path"] == path), None)
            if existing is None or existing["sha256"] != digest or existing["sizeBytes"] != size:
                raise ValueError(f"Duplicate destination with mismatched content for {path}")
        else:
            self.payloads[path] = source
        entry["files"].append({"role": role, "path": path, "sha256": digest, "sizeBytes": size, "tier": tier})


def _validate_wave2_hair_glb(path: Path) -> dict:
    """Validate Wave 2 single-mesh Body_Hair card GLB contract before cataloging."""
    data, _ = read_glb_chunks(path)
    body_hair = next((m for m in data.get("meshes", []) if m.get("name") == "Body_Hair"), None)
    if body_hair is None:
        raise ValueError(f"Wave 2 hair GLB {path.name} is missing mesh Body_Hair")
    if len(data["meshes"]) != 1 or len(body_hair.get("primitives", [])) != 1:
        raise ValueError(f"{path.name} must be a single draw")
    prim = body_hair["primitives"][0]
    required = {
        "_PROXY_NORMAL",
        "COLOR_0",
        "TANGENT",
        "TEXCOORD_0",
        "JOINTS_0",
        "WEIGHTS_0",
        "POSITION",
        "NORMAL",
    }
    missing = required.difference(prim.get("attributes", {}))
    if missing:
        raise ValueError(f"{path.name} is missing hair attributes {sorted(missing)}")
    targets = prim.get("targets", [])
    if (
        body_hair.get("extras", {}).get("targetNames") != list(TUCKS)
        or len(targets) != len(TUCKS)
        or any(set(t) != {"POSITION"} for t in targets)
    ):
        raise ValueError(f"{path.name} must declare POSITION-only hatTuck and goggleTuck targets")
    images = data.get("images", [])
    if [im.get("uri") for im in images] != [f"{key}.ktx2" for key in GROOM_MAPS] or any(
        "bufferView" in im for im in images
    ):
        raise ValueError(f"{path.name} must reference the shared hair atlas")
    if set(body_hair["extras"]["clearance"]["headFits"]) != set(HAIR_BASES):
        raise ValueError(f"{path.name} needs both modular bind transforms")
    if "VRMC_springBone" not in data.get("extensions", {}) or "VRMC_springBone_limit" not in data.get(
        "extensionsUsed", []
    ):
        raise ValueError(
            f"Wave 2 hair GLB {path.name} must include VRMC_springBone and VRMC_springBone_limit"
        )
    total_joints = sum(len(s.get("joints", [])) for s in data.get("skins", []))
    if not 1 < total_joints <= _WAVE2_HAIR_MAX_SKIN_JOINTS:
        raise ValueError(f"{path.name} must have 2 to {_WAVE2_HAIR_MAX_SKIN_JOINTS} skin joints")
    return data


def _validate_rigid_wearable_glb(path: Path, *, required_meshes: tuple[str, ...] = ()) -> None:
    """Validate Wave 2 rigid Socket_Head wearable GLB (forehead-goggles or explorer-helmet)."""
    data, _ = read_glb_chunks(path)
    if data.get("skins"):
        raise ValueError(f"Rigid wearable GLB {path.name} must not define skins")
    meshes = {m.get("name") for m in data.get("meshes", [])}
    missing = [name for name in required_meshes if name not in meshes]
    if missing:
        raise ValueError(f"Rigid wearable GLB {path.name} is missing required meshes: {missing}")


def _hair_style(plan: _Promotion, style_id: str, path: Path, tier: str, digest: str | None = None) -> None:
    if style_id not in _HAIR_STYLES:
        raise ValueError(f"Unsupported Wave 2 hair style {style_id!r}")
    data = _validate_wave2_hair_glb(path)
    mesh = data["meshes"][0]
    count = data["accessors"][mesh["primitives"][0]["indices"]]["count"]
    if not (0 < count <= BUDGETS[tier] * 3) or count % 3:
        raise ValueError(f"{path.name} exceeds its triangle budget or has incomplete triangles")
    metadata = plan.entries[_HAIR]["metadata"]
    settings = mesh["extras"]["clearance"]
    if metadata.setdefault("stylesClearance", {}).setdefault(style_id, settings) != settings:
        raise ValueError(f"Hair tiers disagree on clearance for {style_id}")
    metadata.setdefault("triangleCounts", {}).setdefault(style_id, {})[tier] = count // 3
    plan.add(_HAIR, f"{style_id}_glb", path, tier, name=f"{style_id}_{tier}.glb", expected=digest)


def register_hair(plan: _Promotion, folder: Path, hashes: dict | None = None) -> None:
    """Register exactly one complete two-tier release with a single atlas."""
    hashes = hashes or {}
    for style in _HAIR_STYLES:
        for tier in _TIERS:
            path = folder / f"{style}_{tier}.glb"
            _hair_style(plan, style, path, tier, hashes.get(f"wearables/{path.name}"))
    for name in GROOM_MAPS:
        path = folder / f"{name}.ktx2"
        plan.add(_HAIR, name, path, "shared", expected=hashes.get(f"wearables/{path.name}"))


def _base_sources(plan: _Promotion, root: Path) -> None:
    """Register optional local authoring config files when present in the workspace."""
    hero_dir = root / "assets-library/bases" / _HERO
    for role, filename in (("rest_pose_json", "rest_pose.json"), ("face_config", "face3d.toml")):
        candidate = hero_dir / filename
        if candidate.is_file():
            plan.add(_HERO, role, candidate, "source")


def _deliveries(plan: _Promotion, source_dir: Path) -> None:
    characters = source_dir / "public/assets/characters"
    avatar = characters / "avatar"
    clips = source_dir / "scripts/assets/neko_clips/npz"
    hashes = _release_files(avatar)

    for tier in _TIERS:
        hero_glb = f"protagonist_hero_{tier}.glb"
        plan.add(_HERO, "runtime_glb", avatar / hero_glb, tier, expected=hashes.get(hero_glb))
        neko_glb = f"companion_{tier}.glb"
        plan.add(_NEKO, "runtime_glb", characters / neko_glb, tier, expected=_EXTERNAL_SHA.get(neko_glb))

        suffix = "_mobile" if tier == "mobile" else ""
        for role, filename in (
            ("trait_basis_bin", f"protagonist_traits_{tier}.bin"),
            ("head_tint_ktx2", f"protagonist_head_tint{suffix}.ktx2"),
            ("body_tint_ktx2", f"protagonist_body_tint{suffix}.ktx2"),
        ):
            candidate = avatar / filename
            if candidate.is_file():
                plan.add(_HERO, role, candidate, tier, name=filename, expected=hashes.get(filename))

    for role, filename in (
        ("scalp_cap_glb", "protagonist_scalp_cap.glb"),
        ("landmarks_json", "landmarks.json"),
    ):
        candidate = avatar / filename
        if candidate.is_file():
            plan.add(_HERO, role, candidate, "shared", name=filename, expected=hashes.get(filename))

    for key, actor, clip_names in (
        (_HERO, "protagonist_hero", _HERO_CLIPS),
        (_NEKO, "companion", _NEKO_CLIPS),
    ):
        for motion in clip_names:
            rel = f"{actor}/{motion}.npz"
            candidate = clips / rel
            if candidate.is_file():
                plan.add(
                    key,
                    motion + "_npz",
                    candidate,
                    "shared",
                    name=f"clips/{motion}.npz",
                    expected=_EXTERNAL_SHA.get(rel),
                )

    def wearable(key: str, role: str, name: str, tier: str) -> Path:
        src = "wearables/" + name
        src_path = avatar / src
        plan.add(key, role, src_path, tier, name=name, expected=hashes.get(src))
        return src_path

    for tier in _TIERS:
        suffix = "_mobile" if tier == "mobile" else ""
        jacket = f"explorer_tech_jacket_{tier}"
        wearable(_JACKET, "jacket_glb", jacket + ".glb", tier)
        wearable(_JACKET, "cage_bin", jacket + ".cage.bin", tier)
        wearable(_JACKET, "delete_json", jacket + ".delete.json", tier)
        wearable(_JACKET, "tint_ktx2", f"explorer_tech_jacket_tint{suffix}.ktx2", tier)

        goggles_name = f"forehead_goggles_{tier}.glb"
        goggles_path = avatar / "wearables" / goggles_name
        _validate_rigid_wearable_glb(goggles_path)
        wearable(_GOGGLES, "goggles_glb", goggles_name, tier)

        helmet_name = f"explorer_helmet_{tier}.glb"
        helmet_path = avatar / "wearables" / helmet_name
        if helmet_path.is_file():
            _validate_rigid_wearable_glb(helmet_path, required_meshes=("Helmet_Shell", "Helmet_Visor"))
            wearable(_HELMET, "helmet_glb", helmet_name, tier)
            wearable(_HELMET, "tint_ktx2", f"explorer_helmet_tint{suffix}.ktx2", tier)

    directory = avatar / "wearables"
    cards = [directory / f"{style}_{tier}.glb" for style in _HAIR_STYLES for tier in _TIERS]
    if _has_shared_groom(directory, cards, hashes):
        register_hair(plan, directory, hashes)
    else:
        plan.entries.pop(_HAIR)


def _has_shared_groom(directory: Path, cards: list[Path], hashes: dict[str, str]) -> bool:
    """Self-contained game cards share style names but cannot replace the shared-atlas release."""
    if any((directory / f"{key}.ktx2").is_file() for key in GROOM_MAPS):
        return True
    for path in cards:
        expected = hashes.get(f"wearables/{path.name}")
        if expected is None:
            if path.is_file():
                return True  # Unlisted cards must pass the complete modular release checks.
            continue
        _require_digest(path, expected)
        images = read_glb_chunks(path)[0].get("images", [])
        if not images or any("bufferView" not in image or "uri" in image for image in images):
            return True
    return False


def _tutor_sources(plan: _Promotion, library: Path) -> None:
    """Validate baked tutor deliverables and catalog ONLY public runtime files (bust_glb + manifest_json)."""
    for key, glb_name in _TUTOR_GLBS.items():
        _check_asset_id(key)
        prefix = f"tutors/{key}/"
        manifest = _asset_path(library, prefix + "manifest.json")
        glb = _asset_path(library, prefix + glb_name)
        bust = json.loads(manifest.read_text(encoding="utf-8"))
        realistic = key == _REALISTIC

        report = (
            (library / prefix / "reference/qa_report.json")
            if realistic
            else _asset_path(library, prefix + "qa_report.json")
        )
        if not report.is_file() and realistic:
            fallback_report = library / prefix / "qa_report.json"
            if fallback_report.is_file():
                report = _asset_path(library, prefix + "qa_report.json")
        qa = json.loads(report.read_text(encoding="utf-8"))

        if realistic:
            valid = (
                qa.get("privacyZone") == "local_only"
                and qa.get("pack", {}).get("ok") is True
                and bool(qa.get("gates"))
                and all(qa["gates"].values())
            )
            digest, size = qa["asset"]["sha256"], qa["asset"]["sizeBytes"]
            sheets = {}
        else:
            valid = qa.get("ok") is True and qa.get("verifyGlbFile", {}).get("ok") is True
            digest, size = qa["sha256"], qa["glbBytes"]
            sheets = {"qa_sheet": qa["render"]["sha256"]}

        if not (
            valid
            and bust.get("schemaVersion") == _SCHEMA_VERSION
            and bust.get("id") == qa.get("id") == key
            and bust.get("version") == _SCHEMA_VERSION
            and bust.get("privacyZone") == "public_asset"
            and bust.get("geometry", {}).get("morphTargetCount") == 52
            and bust.get("glbUrl") == glb_name
            and bust.get("sha256") == digest
            and glb.stat().st_size == size
        ):
            raise ValueError(f"Unverified tutor bust or mismatched QA report for {key}")

        # Verify local QA sheets exist safely (rejecting reference/ symlinks or drift)
        # without adding non-runtime QA sheets or qa_report.json to the public catalog.
        for role, expected in sheets.items():
            sheet_path = _asset_path(library, prefix + role + ".png")
            _require_digest(sheet_path, expected)

        plan.entries[key] = _entry(
            key,
            "tutor",
            "CC-BY-4.0 (delivery), Apache-2.0 (GNM)" if realistic else "CC-BY-4.0",
            f"{bust['displayName']} tutor bust with ARKit-52 expressions and study clips.",
            "Foundry Wave 2 / GNM v4" if realistic else "Foundry Wave 2 / VRM-Core bust baker",
            style=bust["style"],
            rig=bust["rig"]["standard"],
            expressions="ARKit-52",
            materials={
                field: bust["materials"][field]
                for field in ("skinShader", "eyeShader", "hairShader", "defaultHairAlphaMode")
            },
        )
        plan.add(key, "bust_glb", glb, "shared", name=glb_name, expected=digest)
        plan.add(key, "manifest_json", manifest, "shared", name="manifest.json")
    plan.updated_at = _TUTORS_AT


def assert_public_source_root(source_dir: Path, *, search_root: Path | None = None) -> None:
    """Fail-closed check ensuring a source directory is not a private catalog root."""
    resolved_source = source_dir.expanduser().resolve()
    catalog_path = resolved_source / "catalog.json"
    if catalog_path.is_file():
        source_catalog = load_catalog(resolved_source)
        if source_catalog.get("visibility") == "private":
            raise PrivacyBoundaryError(
                f"Privacy boundary violation: source catalog {catalog_path} is marked visibility='private'"
            )
    search_dirs = [Path.cwd().resolve()]
    if search_root is not None:
        search_dirs.insert(0, Path(search_root).expanduser().resolve())
    for base in search_dirs:
        local_cfg = base / LOCAL_ASSETS_CONFIG_FILENAME
        if not local_cfg.is_file():
            continue
        configs, _ = _parse_local_assets_config(local_cfg)
        for cfg in configs:
            if cfg.get("visibility") == "private" and resolved_source.is_relative_to(cfg["path"]):
                raise PrivacyBoundaryError(
                    f"Privacy boundary violation: source {resolved_source} lies inside private root {cfg['path']}"
                )


def _catalog(plan: _Promotion, root: Path, *, public_only: bool = True) -> dict:
    """Retain later waves and reject replacement of an already pinned file."""
    catalog = {"schemaVersion": _SCHEMA_VERSION, "updatedAt": plan.updated_at, "assets": {}}
    if (root / "catalog.json").exists():
        catalog = load_catalog(root)
        if public_only:
            assert_public_catalog(catalog, context=str(root / "catalog.json"))
        if datetime.fromisoformat(catalog["updatedAt"]) < datetime.fromisoformat(plan.updated_at):
            catalog["updatedAt"] = plan.updated_at
    for key, release in plan.entries.items():
        _check_asset_id(key)
        if public_only:
            assert_public_asset_entry(release, catalog, context=key)
        entry = {**release, "files": list(release["files"]), "metadata": dict(release["metadata"])}
        old = catalog["assets"].get(key)
        if old is not None:
            if old["version"] != entry["version"] or old["category"] != entry["category"]:
                raise ValueError(f"Refusing to replace a different asset version or category for {key}")
            pinned = {file["path"]: file for file in entry["files"]}
            roles = {(file["role"], file["tier"]) for file in entry["files"]}
            for previous in old["files"]:
                name = previous["path"]
                if name not in pinned:
                    if (previous["role"], previous.get("tier")) in roles:
                        raise ValueError(f"Refusing to shadow a different catalog file for {name}")
                    entry["files"].append(previous)
                elif previous["sha256"] != pinned[name]["sha256"]:
                    raise ValueError(f"Refusing to overwrite a different catalog digest for {name}")
            # The verified release owns its fields. Preserve additional metadata
            # and the metadata for a previously pinned sculpt basis.
            metadata = old.get("metadata", {})
            for field, value in metadata.items():
                entry["metadata"].setdefault(field, value)
            if "sculptBasis" in metadata and any(f["role"] == "sculpt_bin" for f in old["files"]):
                entry["metadata"]["sculptBasis"] = metadata["sculptBasis"]
        catalog["assets"][key] = entry
    _validate_catalog(catalog)
    if public_only:
        assert_public_catalog(catalog, context=str(root / "catalog.json"))
    return catalog


def _write_plan(
    plan: _Promotion, root: Path, *, staging_dir: Path | None = None, public_only: bool = True
) -> None:
    catalog = _catalog(plan, root, public_only=public_only)
    root.mkdir(parents=True, exist_ok=True)
    changes = []
    # Check every staged copy before installing any payloads. Replacing the
    # catalog last leaves the old manifest authoritative if an input disappears.
    with tempfile.TemporaryDirectory(prefix=".sync-", dir=staging_dir or root) as work:

        def stage(name: str, source: Path | bytes, digest: str) -> None:
            target = _asset_path(root, name)
            if target != root / name:
                raise ValueError(f"Refusing to write through a symlink: {name}")
            if target.exists():
                if not target.is_file():
                    raise ValueError(f"Expected a regular file at {target}")
                if compute_sha256(target) == digest:
                    return
            tmp = Path(work) / name
            tmp.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(source, bytes):
                tmp.write_bytes(source)
            else:
                shutil.copyfile(source, tmp)
            _require_digest(tmp, digest)
            changes.append((tmp, target))

        def stage_json(name: str, obj: dict) -> None:
            raw = (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode("utf-8")
            stage(name, raw, hashlib.sha256(raw).hexdigest())

        for key in plan.entries:
            entry = catalog["assets"][key]
            for file in entry["files"]:
                name = file["path"]
                if name in plan.payloads:
                    stage(name, plan.payloads[name], file["sha256"])
            # A baked tutor manifest is itself a checksummed runtime payload.
            manifest = f"{entry['category']}s/{key}/manifest.json"
            if manifest not in plan.payloads:
                stage_json(manifest, entry)
        stage_json("catalog.json", catalog)
        for tmp, dest in changes:
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp.replace(dest)


def promote_asset_entry(
    asset_id: str,
    target_dir: str | Path | None = None,
    *,
    source_dir: str | Path | None = None,
    source_dirs: list[str | Path | dict] | None = None,
    search_root: str | Path | None = None,
    public_only: bool = True,
) -> dict:
    """Promote a single verified catalog asset into a target library, enforcing public privacy boundaries."""
    dest_root = resolve_foundry_assets_dir(target_dir)
    record = _resolve_layered_record(
        asset_id,
        assets_dir=source_dir,
        assets_dirs=source_dirs,
        search_root=search_root,
    )
    src_root: Path = record["assetsDir"]
    src_entry: dict = record["entry"]
    if public_only:
        assert_public_source_root(
            src_root, search_root=Path(search_root) if search_root is not None else None
        )
        assert_public_asset_entry(record, context=record["scopedId"])
        if (dest_root / "catalog.json").is_file():
            assert_public_catalog(load_catalog(dest_root), context=str(dest_root / "catalog.json"))

    bare_id = record["assetId"]
    _check_asset_id(bare_id)
    plan = _Promotion()
    plan.entries = {bare_id: {k: v for k, v in src_entry.items() if k not in ("files", "rootId")}}
    plan.entries[bare_id]["files"] = []
    plan.entries[bare_id]["metadata"] = dict(src_entry.get("metadata", {}))
    prefix = f"{src_entry['category']}s/{bare_id}/"
    for file in src_entry["files"]:
        rel_path = file["path"]
        if _is_private_reference_path(rel_path):
            raise PrivacyBoundaryError(
                f"Privacy boundary violation ({bare_id}): refusing to promote reference path {rel_path!r}"
            )
        src_path = _asset_path(src_root, rel_path)
        name = rel_path[len(prefix) :] if rel_path.startswith(prefix) else Path(rel_path).name
        plan.add(
            bare_id,
            file["role"],
            src_path,
            file.get("tier", "shared"),
            name=name,
            expected=file["sha256"],
        )
    _write_plan(plan, dest_root, public_only=public_only)
    return verify_catalog(dest_root, include_optional=True)


def sync_shared_assets(
    assets_dir: str | Path | None = None,
    *,
    source_dir: str | Path | None = None,
    public_only: bool = True,
    search_root: str | Path | None = None,
) -> dict:
    """Promote the explicit Wave 2 release allowlist. Never crawl or copy reference media or private roots."""
    root = resolve_foundry_assets_dir(assets_dir)
    raw_source = source_dir or (os.environ.get("FOUNDRY_ASSET_SOURCES_DIR") or "").strip()
    if not raw_source:
        raise ValueError("Set source_dir or FOUNDRY_ASSET_SOURCES_DIR to promote local asset builds")
    sources = Path(raw_source).expanduser().resolve()
    if root.is_relative_to(sources):
        raise ValueError("The source asset checkout is read-only")
    if public_only:
        assert_public_source_root(sources, search_root=Path(search_root) if search_root is not None else None)
    plan = _Promotion()
    _base_sources(plan, _ROOT)
    _deliveries(plan, sources)
    _tutor_sources(plan, _ROOT / "assets-library")
    _write_plan(plan, root, public_only=public_only)
    return verify_catalog(root, include_optional=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, help="Override FOUNDRY_ASSETS_DIR")
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="Read-only source asset checkout (defaults to FOUNDRY_ASSET_SOURCES_DIR)",
    )
    parser.add_argument(
        "--verify-only", "--verify", action="store_true", help="Check all files without copying"
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Enforce strict public-only privacy boundary (reject private roots, visibility='private' entries, and tutor reference paths)",
    )
    parser.add_argument(
        "--promote",
        metavar="ASSET_ID",
        help="Promote a single asset ID (or <rootId>:<assetId>) from configured roots into --assets-dir",
    )
    args = parser.parse_args()
    try:
        if args.verify_only:
            root = resolve_foundry_assets_dir(args.assets_dir)
            if args.public:
                assert_public_catalog(load_catalog(root), context=str(root / "catalog.json"))
            report = verify_catalog(args.assets_dir, include_optional=True)
        elif args.promote:
            report = promote_asset_entry(
                args.promote,
                target_dir=args.assets_dir,
                source_dir=args.source_dir,
                public_only=True,
            )
        else:
            report = sync_shared_assets(args.assets_dir, source_dir=args.source_dir, public_only=True)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Shared asset sync failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
