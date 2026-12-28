"""Promote the verified shared assets or verify a populated cache offline."""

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

from ._gltf import _chunks
from .asset_library import (
    _asset_path,
    _validate_catalog,
    compute_sha256,
    load_catalog,
    resolve_foundry_assets_dir,
    verify_catalog,
)

_ROOT = Path(__file__).resolve().parents[3]
_HERO = "protagonist-human-v1"
_NEKO = "neko-scholar-v1"
_JACKET = "explorer-tech-jacket-v1"
_GOGGLES = "forehead-goggles-v1"
_HAIR = "protagonist-hair-v1"
_TIERS = ("desktop", "mobile")

# Verified locomotion and hair release. Use its UTC commit time so a restored
# checkout with different mtimes produces exactly the same catalog.
_RELEASE = "40f277d894f5e80ddcdf55eea81c3fd2f1e3cb9a"
_UPDATED_AT = "2026-12-26T08:26:28Z"
_MANIFEST_DIGESTS = {
    "406dca81a1eecd2c5dc6d890cffda54a7092b1afa426a9bbed08b0051304df81",
    "a0fba4774915e1fe4951c0af6a9ce9ca22a47f238f43b04451eb78d71a3064c4",
}
# The player manifest covers all wardrobe fits and characters. These files
# live outside it and were rebuilt together in the same release.
_EXTERNAL_SHA = {
    "companion_desktop.glb": "ecb82ec982a40abeaa195c2e30307643f54f897dbff2fb615455fd7b5eb8a487",
    "companion_mobile.glb": "222033d85b2168ecc5c25622ac5bca09960fa85c09669b447d585f2e5ef9537f",
    "companion/walk.npz": "f306598591b3fbcc5ad8044876ada2a25039dffee6cebb9ee0a8e44af2997816",
    "companion/run.npz": "703c330cbf2b6acfec6c89ef50fb6fb4d61e71eda092b62d9ab8906d6028ea1f",
    "protagonist_hero/walk.npz": "6fb9668ad78f27a778ff04da5238c770083c7542df3598bde075d484aa3aa5fb",
    "protagonist_hero/run.npz": "cb6f9bfaf6648ec29af6c31f3417e605131170d89d9e9e2c75e141c7a8ad5785",
}
# Wave 2 bake time. No private input paths or directory scans enter the promotion.
_TUTORS_AT = "2026-12-26T15:15:38Z"
_REALISTIC = "realistic-female-v1"
_TUTOR_GLBS = {
    "neko-scholar-bust-v1": "neko_scholar_bust_v1.glb",
    "stylized-human-bust-v1": "stylized_human_bust_v1.glb",
    _REALISTIC: "realistic_female_v1.glb",
}


def _entry(
    asset_id: str, category: str, license: str, description: str, source: str, **metadata: object
) -> dict:
    return {
        "id": asset_id,
        "category": category,
        "version": "1.0.0",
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
            "Split protagonist rig, rest transforms, packed characters and locomotion.",
            "Foundry P0-B r1 / Tripo Smart Mesh P2.0 protagonist_hero",
            archetype="hero_tripo_p2",
            **base,
        ),
        _NEKO: _entry(
            _NEKO,
            "base",
            "CC-BY-4.0",
            "Neko Scholar face authoring inputs, packed companion and locomotion.",
            "Foundry face3d_kit / Neko Scholar companion",
            sourceSkeleton="mixamo",
            **base,
        ),
        _JACKET: _entry(
            _JACKET,
            "wearable",
            "CC-BY-4.0",
            "Explorer jacket with bind-space cages, deletion masks and independent RGBA tint channels.",
            "Foundry P0-C W1 explorer jacket T-pose fits",
            fits=fits,
            cageRecordBytes=20,
            tintSharedAcrossFits=True,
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
            "Rigid CAD forehead goggles with calibrated head-local transforms.",
            "Foundry P0-C W2 CAD mount socket fits",
            fits=fits,
            mount="rigid",
            sourceSocket="Socket_Forehead",
            socket="Socket_Head",
            parentBone="head",
        ),
        _HAIR: _entry(
            _HAIR,
            "wearable",
            "CC-BY-4.0",
            "Canonical sculpted protagonist hairstyles with KTX2 maps and VRMC spring physics.",
            "Foundry Wave 2B sculpted protagonist hairstyles",
            fits=fits,
            proxyNormal="_PROXY_NORMAL",
            geometryStyle="sculpted",
        ),
    }


def _require_digest(path: Path, expected: str) -> None:
    if compute_sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch for verified source {path}, expected {expected}")


def _release_files(avatar: Path) -> dict[str, str]:
    """Use the checked delivery manifest, never the decoded QA, replay or fit directories."""
    manifest = avatar / "manifest.json"
    if compute_sha256(manifest) not in _MANIFEST_DIGESTS:
        raise ValueError(f"SHA-256 mismatch for verified source {manifest}")
    hashes = {}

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
        entry = self.entries[asset_id]
        if isinstance(source, Path):
            name = name or source.name
            digest, size = compute_sha256(source), source.stat().st_size
        else:
            if not name:
                raise ValueError("Embedded textures need a destination name")
            digest, size = hashlib.sha256(source).hexdigest(), len(source)
        if expected is not None and digest != expected:
            raise ValueError(f"SHA-256 mismatch for verified source {name}, expected {expected}")
        path = f"{entry['category']}s/{asset_id}/{name}"
        if any(f["role"] == role and f["tier"] == tier for f in entry["files"]):
            raise ValueError(f"Duplicate role/tier for {path}")
        if path in self.payloads:
            existing = next((f for f in entry["files"] if f["path"] == path), None)
            if existing is None or existing["sha256"] != digest or existing["sizeBytes"] != size:
                raise ValueError(f"Duplicate destination with mismatched content for {path}")
        else:
            self.payloads[path] = source
        entry["files"].append({"role": role, "path": path, "sha256": digest, "sizeBytes": size, "tier": tier})


def _base_sources(plan: _Promotion, root: Path) -> None:
    phase = root / "scratch/verify/phase0"
    hero = phase / "p0b_protagonist"
    report = json.loads((hero / "p0b_report.json").read_text())
    if not (
        report["fix_iteration"] == 1
        and report["build_ok"]
        and report["repro_ok"]
        and report["iteration_verification"]["ok"]
        and report["consumer_checks"]["ok"]
    ):
        raise ValueError("Expected the verified P0-B r1 protagonist")
    plan.add(_HERO, "rest_pose_json", hero / "rest_pose.json")
    plan.add(_HERO, "face_config", hero / "face3d.toml")
    split = report["reproduction"]["comparison"]["before_wire_sha256"]
    for tier in _TIERS:
        mobile = tier == "mobile"
        plan.add(_HERO, "rig_blend", hero / ("mobile.blend" if mobile else "p0b_protagonist_rig.blend"), tier)
        name = f"{tier}_raw.glb"
        plan.add(_HERO, "split_glb", hero / name, tier, expected=split[name])
        name = "p0b_protagonist" + ("_mobile" if mobile else "") + "_vrm_core.glb"
        plan.add(_HERO, "vrm_core_glb", hero / name, tier, expected=report["exports"][tier]["sha256"])

    neko = phase / "face3d_kit/neko-scholar"
    checks = json.loads((neko / "split-qa/checks.json").read_text())
    if not checks["all_passed"] or not checks["checks"]["split_head_budget"]:
        raise ValueError("Neko Scholar split QA did not pass")
    for name in ("model.glb", "rig.glb", "split.glb", "rig-body.blend", "rig.blend", "split.blend"):
        plan.add(_NEKO, name.replace(".", "_").replace("-", "_"), neko / name)


def _wearable_sources(plan: _Promotion, root: Path) -> None:
    gear = root / "scratch/verify/phase0/p0c_wearable_ab"
    sums = {
        name: digest
        for digest, name in (s.split(maxsplit=1) for s in (gear / "SHA256SUMS").read_text().splitlines())
    }
    plan.add(
        _GOGGLES, "source_glb", gear / "w2_forehead_goggles.glb", expected=sums["w2_forehead_goggles.glb"]
    )
    # The W2 comparison arrays stay separate from the winning W1 garment.
    # Both are used for byte-exact Blender cage regression checks.
    for role, name in {
        "source_glb": "w1_tripo_jacket.glb",
        "source_tint_ktx2": "w1_tint_mask.ktx2",
        "source_delete_json": "w1_delete_group.json",
        "protagonist_basis": "support/protagonist_basis.npz",
        "mpfb2_basis": "support/mpfb2_basis.npz",
        "w1_cage": "w1_jacket.cage.bin",
        "w2_cage": "w2_jacket.cage.bin",
        "w1_glb_basis": "support/w1_glb_basis.npz",
        "w2_glb_basis": "support/w2_glb_basis.npz",
        "w1_mpfb2_cage": "support/w1_mpfb2.cage.bin",
        "w2_mpfb2_cage": "support/w2_mpfb2.cage.bin",
        "w1_mpfb2_fit": "support/w1_mpfb2_fit.npz",
        "w2_mpfb2_fit": "support/w2_mpfb2_fit.npz",
    }.items():
        plan.add(_JACKET, role, gear / name, name=name, expected=sums[name])


def _hair(plan: _Promotion, path: Path, tier: str, digest: str) -> None:
    # Both roles share the canonical verified GLB bytes without duplicating payloads on disk.
    plan.add(_HAIR, "cards_glb", path, tier, expected=digest)
    plan.add(_HAIR, "hybrid_glb", path, tier, expected=digest)
    chunks = dict(_chunks(path.read_bytes()))
    data = json.loads(chunks[b"JSON"])
    binary = chunks[b"BIN\0"]
    roles = {
        "Scalp_Color": "scalp_color",
        "Scalp_TintMask": "scalp_tint",
        "Scalp_Normal": "scalp_normal",
        "Scalp_ORM": "scalp_orm",
        "Cards_ColorAlpha": "cards_color_alpha",
        "Cards_Flow": "cards_flow",
        "Cards_Depth": "cards_depth",
        "Cards_TintMask": "cards_tint",
    }
    images = {image["name"]: image for image in data["images"]}
    if images.keys() != roles.keys():
        raise ValueError(f"Unexpected scalp or card texture set in {path}")
    for name, role in roles.items():
        image = images[name]
        view = data["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        texture = binary[start : start + view["byteLength"]]
        if (
            view["buffer"] != 0
            or len(texture) != view["byteLength"]
            or not texture.startswith(b"\xabKTX 20\xbb\r\n\x1a\n")
        ):
            raise ValueError(f"Invalid embedded KTX2 texture {name} in {path}")
        plan.add(_HAIR, role + "_ktx2", texture, tier, name=f"textures/{tier}/{name}.ktx2")


def _deliveries(plan: _Promotion, source_dir: Path) -> None:
    characters = source_dir / "public/assets/characters"
    avatar = characters / "avatar"
    clips = source_dir / "scripts/assets/neko_clips/npz"
    hashes = _release_files(avatar)
    for key, actor in ((_HERO, "protagonist_hero"), (_NEKO, "companion")):
        for tier in _TIERS:
            name = f"{actor}_{tier}.glb"
            if key == _NEKO:
                plan.add(key, "runtime_glb", characters / name, tier, expected=_EXTERNAL_SHA[name])
            else:
                plan.add(key, "runtime_glb", avatar / name, tier, expected=hashes[name])
        for motion in ("walk", "run"):
            name = f"{actor}/{motion}.npz"
            plan.add(
                key,
                motion + "_npz",
                clips / name,
                "shared",
                name=f"clips/{motion}.npz",
                expected=_EXTERNAL_SHA[name],
            )

    def wearable(key: str, role: str, name: str, tier: str) -> None:
        src = "wearables/" + name
        plan.add(key, role, avatar / src, tier, name=name, expected=hashes[src])

    for tier in _TIERS:
        suffix = "_mobile" if tier == "mobile" else ""
        jacket = f"explorer_tech_jacket{suffix}"
        wearable(_JACKET, "jacket_glb", jacket + ".glb", tier)
        wearable(_JACKET, "cage_bin", jacket + ".cage.bin", tier)
        wearable(_JACKET, "delete_json", jacket + ".delete.json", tier)
        wearable(_GOGGLES, "goggles_glb", f"forehead_goggles{suffix}.glb", tier)
        wearable(_JACKET, "tint_ktx2", f"explorer_tech_jacket_tint{suffix}.ktx2", tier)
        name = f"wearables/hair_swept_hero_cards_{tier}.glb"
        if name in hashes:
            _hair(plan, avatar / name, tier, hashes[name])


def _tutor_sources(plan: _Promotion, library: Path) -> None:
    """Register only the baked deliverables. Never discover files from disk or QA input paths."""
    for key, glb_name in _TUTOR_GLBS.items():
        prefix = f"tutors/{key}/"
        manifest = _asset_path(library, prefix + "manifest.json")
        report = _asset_path(library, prefix + "qa_report.json")
        glb = _asset_path(library, prefix + glb_name)
        bust = json.loads(manifest.read_text(encoding="utf-8"))
        qa = json.loads(report.read_text(encoding="utf-8"))
        realistic = key == _REALISTIC
        if realistic:
            valid = (
                qa["privacyZone"] == "local_only"
                and qa["pack"]["ok"]
                and qa["gates"]
                and all(qa["gates"].values())
            )
            digest, size = qa["asset"]["sha256"], qa["asset"]["sizeBytes"]
            sheets = {
                role: qa["qaSheets"][role + ".png"]["sha256"]
                for role in ("qa_likeness_overlay", "qa_portrait_sheet", "qa_arkit52_sheet")
            }
        else:
            valid = qa["ok"] and qa["verifyGlbFile"]["ok"]
            digest, size = qa["sha256"], qa["glbBytes"]
            sheets = {"qa_sheet": qa["render"]["sha256"]}
        if not (
            valid
            and bust["id"] == qa["id"] == key
            and bust["version"] == "1.0.0"
            and bust["privacyZone"] == "public_asset"
            and bust["geometry"]["morphTargetCount"] == 52
            and bust["glbUrl"] == glb_name
            and bust["sha256"] == digest
            and glb.stat().st_size == size
        ):
            raise ValueError(f"Unverified tutor bust or mismatched QA report for {key}")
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
            localOnlyRoles=["qa_report", *sheets] if realistic else [],
        )
        plan.add(key, "bust_glb", glb, "shared", name=glb_name, expected=digest)
        plan.add(key, "manifest_json", manifest, "shared", name="manifest.json")
        plan.add(key, "qa_report", report, "shared", name="qa_report.json")
        for role, expected in sheets.items():
            name = role + ".png"
            plan.add(key, role, _asset_path(library, prefix + name), "shared", name=name, expected=expected)
    plan.updated_at = _TUTORS_AT


def _catalog(plan: _Promotion, root: Path) -> dict:
    """Retain later waves and reject replacement of an already pinned file."""
    catalog = {"schemaVersion": "1.0.0", "updatedAt": plan.updated_at, "assets": {}}
    if (root / "catalog.json").exists():
        catalog = load_catalog(root)
        if datetime.fromisoformat(catalog["updatedAt"]) < datetime.fromisoformat(plan.updated_at):
            catalog["updatedAt"] = plan.updated_at
    for key, release in plan.entries.items():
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
    return catalog


def _write_plan(plan: _Promotion, root: Path, *, staging_dir: Path | None = None) -> None:
    catalog = _catalog(plan, root)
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


def sync_shared_assets(
    assets_dir: str | Path | None = None, *, source_dir: str | Path | None = None
) -> dict:
    """Promote the explicit release allowlist. Never crawl the library or copy reference media."""
    root = resolve_foundry_assets_dir(assets_dir)
    raw_source = source_dir or (os.environ.get("FOUNDRY_ASSET_SOURCES_DIR") or "").strip()
    if not raw_source:
        raise ValueError("Set source_dir or FOUNDRY_ASSET_SOURCES_DIR to promote local asset builds")
    sources = Path(raw_source).expanduser().resolve()
    if root.is_relative_to(sources):
        raise ValueError("The source asset checkout is read-only")
    plan = _Promotion()
    _base_sources(plan, _ROOT)
    _wearable_sources(plan, _ROOT)
    _deliveries(plan, sources)
    _tutor_sources(plan, _ROOT / "assets-library")
    _write_plan(plan, root)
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
    args = parser.parse_args()
    try:
        if args.verify_only:
            report = verify_catalog(args.assets_dir, include_optional=True)
        else:
            report = sync_shared_assets(args.assets_dir, source_dir=args.source_dir)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Shared asset sync failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
