"""Shared catalog, migration and NumPy-only groom regression checks."""

from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from avatar_rig_kit import (
    compute_sha256,
    load_catalog,
    resolve_asset_entry,
    resolve_asset_file,
    resolve_foundry_assets_dir,
    sync_shared_assets,
    verify_catalog,
)
from avatar_rig_kit._gltf import read_glb_chunks
from avatar_rig_kit.hair_card_gen import (
    HairGuide,
    HairMesh,
    Scalp,
    atlas_baker,
    bishop_frames,
    curves_groom,
    resample_guide,
)
from avatar_rig_kit.hair_card_gen._geometry import bake_proxy_normals, build_card_strip, strip_uvs
from jsonschema import Draft202012Validator, FormatChecker

ROOT = Path(__file__).resolve().parents[3]
LIBRARY = ROOT / "assets-library"
ASSET = "fixture"
ROLE = "rig_glb"


def _save(root: Path, catalog: dict) -> None:
    (root / "catalog.json").write_text(json.dumps(catalog), encoding="utf-8")


@pytest.fixture
def cache(tmp_path, monkeypatch):
    root = tmp_path / "cache"
    folder = root / "bases" / ASSET
    folder.mkdir(parents=True)
    files = []
    for tier, data in (("desktop", b"abc"), ("mobile", b"xyz")):
        path = folder / f"{tier}.glb"
        path.write_bytes(data)
        files.append(
            {
                "role": ROLE,
                "tier": tier,
                "path": path.relative_to(root).as_posix(),
                "sizeBytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    entry = {
        "id": ASSET,
        "version": "1.0.0",
        "category": "base",
        "license": "CC0-1.0",
        "source": "pytest",
        "description": "Synthetic test rig",
        "metadata": {"private": False},
        "r2Prefix": f"foundry-3d/assets-library/bases/{ASSET}",
        "files": files,
    }
    _save(root, {"schemaVersion": "1.0.0", "updatedAt": "2026-12-26T09:00:00Z", "assets": {ASSET: entry}})
    monkeypatch.setenv("FOUNDRY_ASSETS_DIR", str(root))
    return root


def test_cache_resolution_hash_and_tiers(cache, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert resolve_foundry_assets_dir() == cache
    assert resolve_foundry_assets_dir(LIBRARY) == LIBRARY
    assert resolve_foundry_assets_dir("cache") == cache
    assert load_catalog(cache)["assets"][ASSET] == resolve_asset_entry(ASSET)
    path = resolve_asset_file(ASSET, ROLE)
    assert path == cache / "bases/fixture/desktop.glb"
    assert compute_sha256(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert resolve_asset_file(ASSET, ROLE, tier="mobile").read_bytes() == b"xyz"
    with pytest.raises(KeyError):
        resolve_asset_entry("absent")
    with pytest.raises(KeyError):
        resolve_asset_file(ASSET, "absent")
    with pytest.raises(KeyError):
        resolve_asset_file(ASSET, ROLE, tier="shared")
    with pytest.raises(ValueError, match="tier"):
        resolve_asset_file(ASSET, ROLE, tier="unknown")
    monkeypatch.delenv("FOUNDRY_ASSETS_DIR")
    assert resolve_foundry_assets_dir() == LIBRARY
    assert resolve_asset_file(ASSET, ROLE, assets_dir=cache) == path


@pytest.mark.parametrize(
    ("level", "key", "bad"),
    [
        ("root", "schemaVersion", "2.0.0"),
        ("root", "updatedAt", "2026-02-30T10:00:00Z"),
        ("root", "updatedAt", "2026-12-26"),
        ("root", "assets", []),
        ("root", "unknown", False),
        ("entry", "id", "different"),
        ("entry", "category", "character"),
        ("entry", "version", "1.0"),
        ("entry", "license", ""),
        ("entry", "description", 1),
        ("entry", "source", {}),
        ("entry", "r2Prefix", 7),
        ("entry", "metadata", []),
        ("entry", "files", []),
        ("entry", "unknown", None),
        ("file", "role", ""),
        ("file", "sha256", "1" * 63),
        ("file", "sha256", "A" * 64),
        ("file", "sizeBytes", -1),
        ("file", "sizeBytes", True),
        ("file", "sizeBytes", 1.1),
        ("file", "tier", "web"),
        ("file", "optional", 1),
        ("file", "unknown", False),
    ],
)
def test_schema_rejects_invalid_catalog(cache, level, key, bad):
    catalog = load_catalog()
    entry = catalog["assets"][ASSET]
    obj = {"root": catalog, "entry": entry, "file": entry["files"][0]}[level]
    obj[key] = bad
    _save(cache, catalog)
    # Neither a bad catalog nor a checksum error can be hidden by a fallback.
    with pytest.raises(ValueError):
        resolve_asset_file(ASSET, ROLE, legacy_fallback=cache / "bases/fixture/mobile.glb")


def test_missing_fields_duplicate_keys_and_non_json_numbers(cache):
    catalog = load_catalog()
    entry = catalog["assets"][ASSET]
    del entry["files"][0]["sha256"]
    _save(cache, catalog)
    with pytest.raises(ValueError, match="sha256"):
        load_catalog()
    for text in ('{"assets": {}, "assets": {}}', '{"assets": NaN}'):
        (cache / "catalog.json").write_text(text)
        with pytest.raises(ValueError, match="Duplicate|Invalid JSON"):
            load_catalog()


@pytest.mark.parametrize(
    "path",
    [
        "",
        "/outside.glb",
        "C:/outside",
        "a\\b",
        "..",
        "../x",
        "x/../z",
        "a/./z",
        "a//b",
        "a/",
        "a\rb",
        "a\nb",
        "a\x00b",
        "tutors/demo/reference/metadata.json",
        "Tutors/demo/Reference/no.txt",
    ],
)
def test_catalog_rejects_unsafe_and_private_paths(cache, path):
    catalog = load_catalog()
    catalog["assets"][ASSET]["files"][0]["path"] = path
    _save(cache, catalog)
    with pytest.raises(ValueError):
        load_catalog()


@pytest.mark.parametrize("private", [False, True])
def test_symlinks_cannot_escape_or_alias_private_files(cache, tmp_path, private):
    target = cache / "tutors/demo/reference" if private else tmp_path / "outside"
    target.mkdir(parents=True)
    (target / "secret").write_bytes(b"abc")
    (cache / "alias").symlink_to(target, target_is_directory=True)
    catalog = load_catalog()
    catalog["assets"][ASSET]["files"][0]["path"] = "alias/secret"
    _save(cache, catalog)
    with pytest.raises(ValueError):
        resolve_asset_file(
            ASSET, ROLE, verify_sha256=False, legacy_fallback=cache / "bases/fixture/mobile.glb"
        )
    assert verify_catalog()["issues"][0]["code"] == "invalid_path"


def test_detects_same_size_and_length_tampering(cache, tmp_path):
    fallback = tmp_path / "old.glb"
    fallback.write_bytes(b"abc")
    path = resolve_asset_file(ASSET, ROLE)
    path.write_bytes(b"xyz")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        resolve_asset_file(ASSET, ROLE, legacy_fallback=fallback)
    assert resolve_asset_file(ASSET, ROLE, verify_sha256=False) == path
    assert [i["code"] for i in verify_catalog()["issues"]] == ["sha256_mismatch"]
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="Size mismatch"):
        resolve_asset_file(ASSET, ROLE, legacy_fallback=fallback)
    (cache / "bases/fixture/mobile.glb").unlink()
    result = verify_catalog()
    assert not result["ok"] and result["checkedFiles"] == 2
    assert [i["code"] for i in result["issues"]] == ["size_mismatch", "sha256_mismatch", "missing_file"]


def test_only_absent_optional_files_are_skipped(cache):
    catalog = load_catalog()
    catalog["assets"][ASSET]["files"][1]["optional"] = True
    _save(cache, catalog)
    path = resolve_asset_file(ASSET, ROLE, tier="mobile")
    path.write_bytes(b"bad")
    assert not verify_catalog()["ok"]
    path.unlink()
    result = verify_catalog()
    assert result["ok"] and result["skippedOptionalFiles"] == 1 and result["checkedFiles"] == 1
    strict = verify_catalog(include_optional=True)
    assert not strict["ok"] and strict["issues"][0]["code"] == "missing_file"


@pytest.mark.parametrize("missing", ["catalog", "entry", "role", "file"])
def test_explicit_legacy_fallback_only_on_absence(cache, tmp_path, missing):
    fallback = tmp_path / "old.glb"
    fallback.write_bytes(b"legacy")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert resolve_asset_file(ASSET, ROLE, legacy_fallback=fallback) != fallback
    if missing == "catalog":
        (cache / "catalog.json").unlink()
    elif missing == "file":
        resolve_asset_file(ASSET, ROLE).unlink()
    key = "missing" if missing == "entry" else ASSET
    role = "missing" if missing == "role" else ROLE
    with pytest.warns(DeprecationWarning, match="legacy fallback"):
        assert resolve_asset_file(key, role, legacy_fallback=fallback) == fallback
    fallback.unlink()
    with pytest.raises((FileNotFoundError, KeyError)):
        resolve_asset_file(key, role, legacy_fallback=fallback)


def test_cli_verification_is_read_only(cache, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["sync_shared_assets", "--verify-only"])
    assert sync_shared_assets.main() == 0
    assert json.loads(capsys.readouterr().out)["checkedFiles"] == 2
    path = resolve_asset_file(ASSET, ROLE)
    path.write_bytes(b"bad")
    assert sync_shared_assets.main() == 1
    assert json.loads(capsys.readouterr().out)["issues"][0]["code"] == "sha256_mismatch"
    assert path.read_bytes() == b"bad"


def test_sync_rejects_destination_in_read_only_checkout(tmp_path):
    source = tmp_path / "asset-sources"
    source.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match="read-only"):
        sync_shared_assets.sync_shared_assets(alias / "cache", source_dir=source)
    assert not list(source.iterdir())


@pytest.mark.parametrize("obstruction", ["directory", "symlink"])
def test_sync_preflights_every_destination_before_installing(cache, obstruction):
    key = "neko-scholar"
    plan = sync_shared_assets._Promotion()
    plan.entries = {key: plan.entries[key]}
    plan.add(key, "rig_glb", b"rig", name="rig.glb")
    plan.add(key, "split_glb", b"split", name="split.glb")
    directory = cache / "bases" / key
    directory.mkdir()
    obstacle = directory / "split.glb"
    original = (cache / "catalog.json").read_bytes()
    if obstruction == "directory":
        obstacle.mkdir()
    else:
        obstacle.symlink_to(cache / "catalog.json")
    with pytest.raises(ValueError, match="symlink|regular file"):
        sync_shared_assets._write_plan(plan, cache)
    assert not (directory / "rig.glb").exists()
    assert (cache / "catalog.json").read_bytes() == original


def test_staged_sync_is_repeatable_and_rejects_source_drift(cache, tmp_path):
    src = tmp_path / "raw.glb"
    src.write_bytes(b"new")
    asset_id = "protagonist-human"

    def plan():
        p = sync_shared_assets._Promotion()
        p.entries = {asset_id: p.entries[asset_id]}
        p.add(asset_id, "rig_glb", src)
        return p

    original = resolve_asset_entry(ASSET)
    sentinel = cache / "tutors/test-only/reference/local.txt"
    sentinel.parent.mkdir(parents=True)
    sentinel.write_bytes(b"private")
    first = plan()
    sync_shared_assets._write_plan(first, cache)
    payload = resolve_asset_file(asset_id, "rig_glb")
    original_stamp = payload.stat().st_mtime_ns
    catalog = (cache / "catalog.json").read_bytes()
    sync_shared_assets._write_plan(plan(), cache)
    assert (cache / "catalog.json").read_bytes() == catalog
    assert payload.stat().st_mtime_ns == original_stamp
    assert resolve_asset_entry(ASSET) == original
    assert b"private" not in json.dumps(resolve_asset_entry(asset_id)).encode()
    assert sentinel.read_bytes() == b"private"
    # A partial copy of the metadata must converge to the fresh catalog, even
    # if the remaining keys were written in a different order.
    incomplete = load_catalog(cache)
    del incomplete["assets"][asset_id]["metadata"]["sourceRevision"]
    _save(cache, incomplete)
    sync_shared_assets._write_plan(first, cache)
    assert (cache / "catalog.json").read_bytes() == catalog
    # A corrupted cache object can be restored from its pinned source.
    payload.write_bytes(b"bad")
    sync_shared_assets._write_plan(plan(), cache)
    assert payload.read_bytes() == b"new"
    # Neither a changed source nor a change after preflight can reset a pin.
    prepared = plan()
    src.write_bytes(b"old")
    with pytest.raises(ValueError, match="different catalog digest"):
        sync_shared_assets._write_plan(plan(), cache)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        sync_shared_assets._write_plan(prepared, tmp_path / "other-cache")
    assert not (tmp_path / "other-cache/catalog.json").exists()
    assert (cache / "catalog.json").read_bytes() == catalog
    assert payload.read_bytes() == b"new"


def test_sync_preserves_future_sculpt_basis_and_refuses_a_downgrade(cache):
    asset_id = "protagonist-human"

    def plan():
        p = sync_shared_assets._Promotion()
        p.entries = {asset_id: p.entries[asset_id]}
        p.add(asset_id, "vrm_core_glb", b"source", name="rig.glb")
        return p

    previous = plan()
    previous.add(asset_id, "sculpt_bin", b"sculpt", "shared", name="sculpt.sculpt.bin")
    metadata = previous.entries[asset_id]["metadata"]
    metadata["sculptBasis"] = {"role": "sculpt_bin", "version": "1.0.0"}
    metadata["futureKey"] = True
    metadata["sourceRevision"] = "outdated"
    sync_shared_assets._write_plan(previous, cache)
    sync_shared_assets._write_plan(plan(), cache)
    current = resolve_asset_entry(asset_id)
    assert current["metadata"]["sourceRevision"] == sync_shared_assets._RELEASE
    assert current["metadata"]["sculptBasis"] == metadata["sculptBasis"]
    assert current["metadata"]["futureKey"]
    assert resolve_asset_file(asset_id, "sculpt_bin").read_bytes() == b"sculpt"
    assert verify_catalog()["ok"]
    catalog = load_catalog(cache)
    catalog["assets"][asset_id]["version"] = "1.1.0"
    _save(cache, catalog)
    with pytest.raises(ValueError, match="version"):
        sync_shared_assets._write_plan(plan(), cache)
    assert load_catalog(cache) == catalog


def test_tracked_catalog_contract_and_manifests():
    catalog = load_catalog(LIBRARY)
    schema = json.loads((ROOT / "contracts/shared-asset-library.schema.json").read_text())
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(catalog)
    expected = {
        "shared",
        "protagonist-masculine",
        "protagonist-feminine",
        "neko-scholar",
        "explorer-tech-jacket",
        "forehead-goggles",
        "protagonist-hair",
    }
    assert expected <= catalog["assets"].keys()
    assert "protagonist-human" not in catalog["assets"]
    assert not any(key.endswith("-v1") for key in catalog["assets"])
    assert "mpfb2-anny-hm08" not in catalog["assets"]
    assert "mpfb2-anny-hm08-v1" not in catalog["assets"]
    assert "hair-hybrid-cards-v1" not in catalog["assets"]
    shared_face_paths = {f["path"] for f in catalog["assets"]["shared"]["files"]}
    for name in expected:
        entry = catalog["assets"][name]
        prefix = f"{entry['category']}s/{name}"
        assert json.loads((LIBRARY / prefix / "manifest.json").read_text()) == entry
        assert all(
            f["path"].startswith(prefix + "/")
            or (name in ("protagonist-masculine", "protagonist-feminine") and f["path"] in shared_face_paths)
            for f in entry["files"]
        )
        assert len({(f["role"], f["tier"]) for f in entry["files"]}) == len(entry["files"])
    fabric = catalog["assets"]["explorer-tech-jacket"]["metadata"]["fabricDeformation"]
    assert set(fabric["tier1"]["colliders"]) == {"sphere", "capsule"}
    assert not fabric["tier1"]["keyframeSpringChains"]
    hair_meta = catalog["assets"]["protagonist-hair"]["metadata"]
    assert hair_meta["styles"] == [
        "hair_swept_part",
        "hair_textured_crop",
        "hair_feathered_layers",
        "hair_bound_knot",
        "hair_curly_crown",
        "hair_coily_locs",
    ]


@pytest.mark.parametrize(
    "key",
    ["neko-scholar-bust", "stylized-human-bust", "realistic-female"],
)
def test_tutor_catalog_tracks_the_baked_manifest_and_only_deliverables(key):
    entry = resolve_asset_entry(key, LIBRARY)
    prefix = f"tutors/{key}/"
    assert entry["category"] == "tutor"
    names = {
        "bust_glb": key.replace("-", "_") + ".glb",
        "manifest_json": "manifest.json",
    }
    files = {f["role"]: f for f in entry["files"]}
    assert len(entry["files"]) == len(names)
    assert {role: f["path"] for role, f in files.items()} == {
        role: prefix + name for role, name in names.items()
    }
    assert all(f["tier"] == "shared" for f in files.values())
    assert "reference/" not in json.dumps(entry)
    assert "qa_report" not in files
    manifest = json.loads(resolve_asset_file(key, "manifest_json", assets_dir=LIBRARY).read_text())
    assert manifest["id"] == key
    assert manifest["glbUrl"] == names["bust_glb"]
    assert manifest["sha256"] == files["bust_glb"]["sha256"]


@pytest.fixture
def tutor_bake(cache, monkeypatch):
    key = "neko-scholar-bust"
    folder = cache / "tutors" / key
    folder.mkdir(parents=True)
    runtime = json.loads((LIBRARY / "tutors" / key / "manifest.json").read_text())
    monkeypatch.setattr(sync_shared_assets, "_TUTOR_GLBS", {key: runtime["glbUrl"]})
    glb = folder / runtime["glbUrl"]
    glb.write_bytes(b"glb")
    (folder / "qa_sheet.png").write_bytes(b"sheet")
    runtime["sha256"] = compute_sha256(glb)
    (folder / "manifest.json").write_text(json.dumps(runtime))
    qa = {
        "id": key,
        "ok": True,
        "verifyGlbFile": {"ok": True},
        "glbBytes": glb.stat().st_size,
        "sha256": runtime["sha256"],
        "render": {"sha256": compute_sha256(folder / "qa_sheet.png")},
    }
    (folder / "qa_report.json").write_text(json.dumps(qa))
    return folder


def test_sync_preserves_runtime_manifest_bytes_and_ignores_reference(cache, tutor_bake):
    plan = sync_shared_assets._Promotion()
    plan.entries = {}
    secret = tutor_bake / "reference" / "input.jpg"
    secret.parent.mkdir()
    secret.write_bytes(b"private")
    manifest = tutor_bake / "manifest.json"
    original = manifest.read_bytes()
    sync_shared_assets._tutor_sources(plan, cache)
    sync_shared_assets._write_plan(plan, cache)
    assert manifest.read_bytes() == original
    assert secret.read_bytes() == b"private"
    assert "reference" not in (cache / "catalog.json").read_text()
    assert verify_catalog(cache)["ok"]
    sheet = tutor_bake / "qa_sheet.png"
    sheet.unlink()
    sheet.symlink_to(secret)
    with pytest.raises(ValueError, match="Private tutor reference"):
        sync_shared_assets._tutor_sources(sync_shared_assets._Promotion(), cache)


@pytest.mark.parametrize("file", ["neko_scholar_bust.glb", "qa_sheet.png", "qa_report.json"])
def test_sync_rejects_tutor_bake_drift(cache, tutor_bake, file):
    target = tutor_bake / file
    if file == "qa_report.json":
        report = json.loads(target.read_text())
        report["verifyGlbFile"]["ok"] = False
        target.write_text(json.dumps(report))
    else:
        target.write_bytes(b"x" * target.stat().st_size)
    with pytest.raises(ValueError, match="SHA-256 mismatch|Unverified tutor bust"):
        sync_shared_assets._tutor_sources(sync_shared_assets._Promotion(), cache)


def test_sync_rejects_unreviewed_delivery_manifest(tmp_path):
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        sync_shared_assets._release_files(tmp_path)


def test_shared_groom_distinguishes_pinned_embedded_cards_from_a_partial_atlas(tmp_path, monkeypatch):
    card = tmp_path / "hair_swept_part_desktop.glb"
    card.write_bytes(b"card")
    pins = {f"wearables/{card.name}": compute_sha256(card)}
    data = {"images": [{"bufferView": 0}]}
    monkeypatch.setattr(sync_shared_assets, "read_glb_chunks", lambda path: (data, b""))
    has_atlas = sync_shared_assets._has_shared_groom
    assert not has_atlas(tmp_path, [card], pins)
    assert has_atlas(tmp_path, [card], {})
    data["images"] = [{"uri": "hair_albedo.ktx2"}]
    assert has_atlas(tmp_path, [card], pins)
    card.write_bytes(b"drift")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        has_atlas(tmp_path, [card], pins)
    (tmp_path / "hair_flow.ktx2").write_bytes(b"flow")
    assert has_atlas(tmp_path, [card], pins)


def test_catalog_and_sync_enforce_wave2_entries_and_reject_legacy_ids_and_goggles_fits(cache):
    # Catalog validator rejects legacy -v1 asset IDs.
    catalog = load_catalog(cache)
    legacy_id = "protagonist-human-v1"
    entry = dict(catalog["assets"][ASSET])
    entry["id"] = legacy_id
    catalog["assets"][legacy_id] = entry
    _save(cache, catalog)
    with pytest.raises(ValueError, match="-v1"):
        load_catalog(cache)

    # Sync promotion entries cover Wave 2 explorer-helmet, 4-style protagonist-hair,
    # single-GLB forehead-goggles, and strict schemaVersion 1.0.0.
    plan = sync_shared_assets._Promotion()
    assert {
        "protagonist-human",
        "neko-scholar",
        "explorer-tech-jacket",
        "forehead-goggles",
        "explorer-helmet",
        "protagonist-hair",
    } == set(plan.entries)
    assert plan.entries["explorer-helmet"]["metadata"]["hairModes"] == ["tuck", "hide"]
    assert plan.entries["explorer-helmet"]["metadata"]["visor"]["defaultOpacity"] == 0.25
    assert plan.entries["forehead-goggles"]["metadata"]["positioning"] == "socket_plus_hair_clearance"
    assert plan.entries["protagonist-hair"]["metadata"]["geometryStyle"] == "cards"
    assert plan.entries["protagonist-hair"]["metadata"]["styles"] == [
        "hair_swept_part",
        "hair_textured_crop",
        "hair_feathered_layers",
        "hair_bound_knot",
        "hair_curly_crown",
        "hair_coily_locs",
    ]
    assert all(e["version"] == "1.0.0" for e in plan.entries.values())

    with pytest.raises(ValueError, match="fits/"):
        plan.add("forehead-goggles", "goggles_glb", b"glb", "desktop", name="fits/hero/goggles.glb")
    with pytest.raises(ValueError, match="-v1"):
        plan.add("explorer-helmet-v1", "helmet_glb", b"glb", "desktop", name="helmet.glb")

    # Verify live Wave 2 GLB validators when local Wave 2 assets are present on disk.
    helmet = LIBRARY / "wearables/explorer-helmet/explorer_helmet_desktop.glb"
    goggles = LIBRARY / "wearables/forehead-goggles/forehead_goggles_desktop.glb"
    hair = LIBRARY / "wearables/protagonist-hair/hair_swept_part_desktop.glb"
    if helmet.is_file():
        sync_shared_assets._validate_rigid_wearable_glb(
            helmet, required_meshes=("Helmet_Shell", "Helmet_Visor")
        )
    if goggles.is_file():
        sync_shared_assets._validate_rigid_wearable_glb(goggles)
    if hair.is_file():
        sync_shared_assets._validate_wave2_hair_glb(hair)


@pytest.fixture(scope="module")
def synced():
    # Metadata-only checkouts still exercise the schema and synthetic cache.
    root = resolve_foundry_assets_dir()
    if not (root / "catalog.json").exists():
        pytest.skip("The configured cache has no catalog yet")
    files = [f for a in load_catalog(root)["assets"].values() for f in a["files"]]
    if not any(f["path"].endswith(".glb") and (root / f["path"]).exists() for f in files):
        pytest.skip("Sync the local Wave 0 payloads for delivery checks")
    report = verify_catalog(include_optional=True)
    assert report["ok"], report["issues"]
    assert report["checkedFiles"] == len(files)


@pytest.mark.usefixtures("synced")
@pytest.mark.parametrize("tier", ["desktop", "mobile"])
@pytest.mark.parametrize(
    "base", ["protagonist-masculine", "protagonist-feminine", "neko-scholar"]
)
def test_released_motion_matches_npz(tier, base):
    glb = resolve_asset_file(base, "runtime_glb", tier=tier)
    doc, _ = read_glb_chunks(glb)
    animations = {a["name"]: a for a in doc["animations"]}
    springs = doc["extensions"]["VRMC_springBone"]["springs"]
    spring_nodes = {j["node"] for chain in springs for j in chain["joints"]}
    twists = {i for i, node in enumerate(doc["nodes"]) if node.get("name", "").endswith("Twist")}
    assert len(twists) == (4 if base == "neko-scholar" else 8)
    assert "jog" not in animations and "mix" not in animations
    for anim in animations.values():
        assert not (spring_nodes | twists).intersection(c["target"]["node"] for c in anim["channels"])
        assert anim["extras"]["fps"] == (60 if anim["name"] == "run" else 30)
    for motion in ("walk", "run"):
        anim = animations[motion]
        with np.load(resolve_asset_file(base, motion + "_npz", tier="shared")) as clip:
            assert str(clip["clip_name"]) == motion
            assert json.loads(str(clip["meta_json"]))["author_tool"] == "avatar_motion_rig.locomotion"
            assert anim["extras"]["strideMeters"] == pytest.approx(float(clip["root_pos"][-1, 2]))
            assert anim["extras"]["fps"] == clip["fps"]
            for sampler in anim["samplers"]:
                assert doc["accessors"][sampler["input"]]["count"] == len(clip["root_pos"])


@pytest.mark.usefixtures("synced")
@pytest.mark.parametrize("tier", ["desktop", "mobile"])
def test_jacket_sidecars_and_rigid_mount(tier):
    key = "explorer-tech-jacket"
    for gender in ("masculine", "feminine"):
        path = resolve_asset_file(key, f"{gender}_glb", tier=tier)
        doc, _ = read_glb_chunks(path)
        extras = next(n["extras"] for n in doc["nodes"] if "mesh" in n)
        slots = {
            "cage": f"{gender}_cage_bin",
            "deleteGroup": f"{gender}_delete_json",
            "tintMask": "tint_ktx2",
        }
        for field, role in slots.items():
            assert (path.parent / extras[field]).resolve() == resolve_asset_file(key, role, tier=tier)
        index = doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
        assert (path.parent / extras["cage"]).stat().st_size == 20 * doc["accessors"][index]["count"]
    goggles = resolve_asset_file("forehead-goggles", "goggles_glb", tier=tier)
    mount, _ = read_glb_chunks(goggles)
    assert not mount.get("skins") and len(mount["nodes"]) == 1
    assert mount["nodes"][0]["extras"]["mount"] == "rigid"
    assert mount["nodes"][0]["extras"]["socket"] == "Socket_Head"
    assert mount["nodes"][0]["extras"].get("positioning") == "socket_plus_hair_clearance"
    assert not (goggles.parent / "fits").exists()

    helmet = resolve_asset_file("explorer-helmet", "helmet_glb", tier=tier)
    h_doc, _ = read_glb_chunks(helmet)
    assert not h_doc.get("skins")
    mesh_names = {m["name"] for m in h_doc["meshes"]}
    assert {"Helmet_Shell", "Helmet_Visor"}.issubset(mesh_names)
    assert resolve_asset_file("explorer-helmet", "tint_ktx2", tier=tier).is_file()


@pytest.mark.usefixtures("synced")
@pytest.mark.parametrize("tier", ["desktop", "mobile"])
@pytest.mark.parametrize(
    "style_id",
    ["hair_swept_part", "hair_textured_crop", "hair_feathered_layers", "hair_bound_knot", "hair_curly_crown", "hair_coily_locs"],
)
def test_protagonist_hair_deliverables(tier, style_id):
    delivery = resolve_asset_file("protagonist-hair", f"{style_id}_glb", tier=tier)
    doc, _ = read_glb_chunks(delivery)
    body_hair = next(m for m in doc["meshes"] if m["name"] == "Body_Hair")
    assert "_PROXY_NORMAL" in body_hair["primitives"][0]["attributes"]
    assert body_hair.get("extras", {}).get("targetNames") == ["hatTuck", "goggleTuck"]
    assert len(body_hair["primitives"][0].get("targets", [])) == 2
    assert "VRMC_springBone" in doc.get("extensions", {})
    assert "VRMC_springBone_limit" in doc.get("extensionsUsed", [])
    assert len(doc["skins"][0]["joints"]) <= 30
    if style_id == "hair_swept_part":
        assert len(doc["extensions"]["VRMC_springBone"]["springs"]) == 4
    elif style_id == "hair_feathered_layers":
        assert len(doc["extensions"]["VRMC_springBone"]["springs"]) == 6


def _assert_mesh(mesh: HairMesh) -> None:
    n = len(mesh.positions)
    assert mesh.positions.shape == mesh.normals.shape == (n, 3)
    assert mesh.tangents.shape == (n, 4) and mesh.uv.shape == (n, 2)
    assert mesh.triangles.dtype == np.uint32 and mesh.triangles.shape[1] == 3
    assert set(mesh.triangles.ravel()) == set(range(n))
    for stream in mesh.attributes.values():
        assert np.isfinite(stream).all()
    for stream in (mesh.normals, mesh.tangents[:, :3], mesh.proxy_normals):
        if stream is not None:
            np.testing.assert_allclose(np.linalg.norm(stream, axis=1), 1, atol=1e-9)
    np.testing.assert_allclose((mesh.normals * mesh.tangents[:, :3]).sum(1), 0, atol=1e-9)
    assert np.all((mesh.uv >= 0) & (mesh.uv <= 1))
    a, b, c = mesh.positions[mesh.triangles].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    assert np.linalg.norm(cross, axis=1).min() > 2e-9  # area > 0.001 square mm
    assert np.all(np.sum(cross * mesh.normals[mesh.triangles].mean(1), axis=1) > 0)


def test_resample_keeps_endpoints_and_collapses_repeated_knots():
    knots = np.array([[0, 1, 1], [0, 1, 1], [0.01, 1, 1], [1.0, 1, 1], [1.2, 1, 1]])
    original = knots.copy()
    curve = resample_guide(knots, 24)
    np.testing.assert_array_equal(knots, original)
    np.testing.assert_array_equal(curve[[0, -1]], knots[[0, -1]])
    np.testing.assert_allclose(np.linalg.norm(np.diff(curve, axis=0), axis=1), 0.05)
    with pytest.raises(ValueError, match="distinct"):
        resample_guide(knots[:2], 2)
    with pytest.raises(ValueError, match="finite"):
        resample_guide([[1, 2, 3], [1, 2, np.nan]], 5)


def test_parallel_transport_handles_radial_bristles():
    tangent = np.tile([0, 0, 1.0], (8, 1))
    side, normal = bishop_frames(tangent, [0, 0, 1])
    np.testing.assert_allclose(np.cross(side, tangent), normal)
    np.testing.assert_allclose(np.cross(tangent, normal), side)
    np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1)
    np.testing.assert_allclose(np.diff(side, axis=0), 0)
    points = np.column_stack((np.zeros((8, 2)), np.linspace(0.1, 0.14, 8)))
    _assert_mesh(build_card_strip(points, Scalp(), width=0.007))


def test_v_camber_uvs_normals_and_roll():
    s = Scalp(radii=[0.1] * 3)
    knots = np.column_stack((np.zeros(9), np.linspace(0.04, -0.04, 9), np.full(9, 0.1)))
    m = build_card_strip(knots, s, width=0.012, lane=3, columns=6)
    _assert_mesh(m)
    assert set(m.attributes) == {"POSITION", "NORMAL", "TANGENT", "TEXCOORD_0", "_PROXY_NORMAL"}
    assert len(m.triangles) == 8 * 4
    row = m.positions.reshape(-1, 3, 3)
    assert np.all(row[:, 1, 2] > row[:, (0, 2), 2].mean(1))
    widths = np.linalg.norm(row[:, -1] - row[:, 0], axis=1)
    assert widths[4] == pytest.approx(0.012) and max(widths[0], widths[-1]) < widths[4] / 3
    assert np.all(m.tangents[:, 3] == 1)
    uv = m.uv.reshape(-1, 3, 2)
    np.testing.assert_allclose(uv[:, 1, 1], np.linspace(0.007, 0.993, 9))
    np.testing.assert_allclose(uv[0, :, 0], (3 + np.array([0.024, 0.5, 0.976])) / 6)
    assert np.all((uv[..., 0] > 0.5) & (uv[..., 0] < 4 / 6))
    assert np.all(np.diff(uv[..., 0], axis=1) > 0)
    # Roll changes the ribbon normal, while the cranial lighting remains stable.
    rolled = build_card_strip(knots, s, width=0.012, twist=np.pi / 3)
    _assert_mesh(rolled)
    assert m.normals[13] @ rolled.normals[13] == pytest.approx(0.5)
    assert np.min(np.sum(m.proxy_normals * rolled.proxy_normals, axis=1)) > 0.999
    assert np.all(np.sum(m.positions * m.proxy_normals, axis=1) > 0)


def test_proxy_normal_matches_ellipsoid_gradient():
    s = Scalp(center=[0.2, 1.6, 0.1], radii=[0.08, 0.11, 0.095])
    pts = np.array([[0.2, 1.8, 0.1], [0.31, 1.65, 0.3], [0.17, 1.6, -0.1]])
    surface, normals = s.project(pts)
    np.testing.assert_allclose(np.linalg.norm((surface - s.center) / s.radii, axis=1), 1)
    gradient = (surface - s.center) / s.radii**2
    expected = gradient / np.linalg.norm(gradient, axis=1)[:, None]
    np.testing.assert_allclose(bake_proxy_normals(pts, s), expected)
    np.testing.assert_allclose(normals[0], [0, 1, 0])
    with pytest.raises(ValueError, match="nonzero"):
        bake_proxy_normals(s.center, s)


def test_hair_card_gen_exports_only_active_curves_pipeline():
    pkg_dir = Path(curves_groom.__file__).parent
    for removed in ("cards.py", "guides.py", "scalp.py", "hero_guides_mm.json"):
        assert not (pkg_dir / removed).exists()
    assert hasattr(atlas_baker, "bake_strand_atlas")
    assert hasattr(curves_groom, "build_groom_cards")


def test_fitted_scalp_sampler_and_validation():
    center = np.array([0, 1.635, 0])

    def sample(rays):
        np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1)
        return center + 0.11 * rays, rays * 3

    s = Scalp(center, sampler=sample)
    pts, norms = s.trace([0, 90, -90, 180], [0, 30, 30, 0])
    np.testing.assert_allclose(np.linalg.norm(pts - center, axis=1), 0.11)
    np.testing.assert_allclose(bake_proxy_normals(pts, s), norms, atol=1e-12)
    guide = HairGuide(pts, width=0.014, layers=2, region="locks")
    mesh = curves_groom.build_groom_cards([guide], s, columns=6, seed=42)["locks"]
    _assert_mesh(mesh)
    points = [[0, 0, 0.1], [0, 0.1, 0.1]]
    with pytest.raises(ValueError, match="radii"):
        Scalp(radii=(0.1, -0.1, 0.2))
    with pytest.raises(ValueError, match="width"):
        build_card_strip(points, Scalp(), width=0)
    with pytest.raises(ValueError, match="lane"):
        strip_uvs(3, 4, 4)
    with pytest.raises(ValueError, match="twist|Twist"):
        build_card_strip(points, Scalp(), width=0.01, twist=np.nan)
