"""Multi-root layered asset registry and fail-closed privacy boundary tests."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest
from avatar_rig_kit import (
    DEFAULT_PUBLIC_ROOT_ID,
    LOCAL_ASSETS_CONFIG_FILENAME,
    CatalogValidationError,
    PrivacyBoundaryError,
    assert_public_asset_entry,
    assert_public_catalog,
    is_private_asset_entry,
    load_asset_roots,
    load_catalog,
    load_layered_catalog,
    parse_scoped_asset_id,
    resolve_asset_entry,
    resolve_asset_file,
    resolve_foundry_assets_dir,
    resolve_foundry_assets_dirs,
    sync_shared_assets,
)
from jsonschema import Draft202012Validator, FormatChecker, ValidationError

ROOT = Path(__file__).resolve().parents[3]
LIBRARY = ROOT / "assets-library"
SCHEMA = json.loads((ROOT / "contracts/shared-asset-library.schema.json").read_text(encoding="utf-8"))


def _write_root_catalog(
    root_dir: Path,
    *,
    assets: list[dict],
    root_id: str | None = None,
    visibility: str | None = None,
) -> dict:
    root_dir.mkdir(parents=True, exist_ok=True)
    catalog_assets: dict[str, dict] = {}
    for spec in assets:
        asset_id = spec["id"]
        category = spec.get("category", "base")
        payload = spec["payload"]
        rel_path = f"{category}s/{asset_id}/rig.glb"
        full_path = root_dir / rel_path
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_bytes(payload)
        entry: dict = {
            "id": asset_id,
            "category": category,
            "version": "1.0.0",
            "license": "CC-BY-4.0",
            "description": f"Synthetic test asset {asset_id}",
            "files": [
                {
                    "role": "rig_glb",
                    "path": rel_path,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "sizeBytes": len(payload),
                    "tier": "desktop",
                }
            ],
        }
        if "visibility" in spec:
            entry["visibility"] = spec["visibility"]
        if "rootId" in spec:
            entry["rootId"] = spec["rootId"]
        catalog_assets[asset_id] = entry
    catalog: dict = {
        "schemaVersion": "1.0.0",
        "updatedAt": "2026-12-30T00:00:00Z",
        "assets": catalog_assets,
    }
    if root_id is not None:
        catalog["rootId"] = root_id
    if visibility is not None:
        catalog["visibility"] = visibility
    (root_dir / "catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    return catalog


def test_schema_accepts_optional_root_id_and_visibility_and_rejects_invalid_values(tmp_path):
    validator = Draft202012Validator(SCHEMA, format_checker=FormatChecker())
    valid = _write_root_catalog(
        tmp_path / "vault",
        root_id="studio-vault",
        visibility="private",
        assets=[
            {
                "id": "vault-hero",
                "payload": b"hero",
                "visibility": "private",
                "rootId": "studio-vault",
            }
        ],
    )
    validator.validate(valid)
    assert load_catalog(tmp_path / "vault")["visibility"] == "private"

    bad_vis = json.loads(json.dumps(valid))
    bad_vis["visibility"] = "internal"
    with pytest.raises(ValidationError):
        validator.validate(bad_vis)

    bad_root_id = json.loads(json.dumps(valid))
    bad_root_id["rootId"] = "Bad_Root"
    with pytest.raises(ValidationError):
        validator.validate(bad_root_id)


def test_resolve_foundry_assets_dirs_precedence_env_and_local_config(tmp_path, monkeypatch):
    dir_a = tmp_path / "root-a"
    dir_b = tmp_path / "root-b"
    workspace = tmp_path / "workspace"
    dir_a.mkdir()
    dir_b.mkdir()
    workspace.mkdir()

    monkeypatch.delenv("FOUNDRY_ASSETS_DIRS", raising=False)
    monkeypatch.delenv("FOUNDRY_ASSETS_DIR", raising=False)
    monkeypatch.chdir(workspace)

    # Default workspace when no env var or .foundry-assets.local.json is present.
    assert resolve_foundry_assets_dirs() == [LIBRARY.resolve()]

    # .foundry-assets.local.json with { "roots": [...] } and relative paths.
    (workspace / LOCAL_ASSETS_CONFIG_FILENAME).write_text(
        json.dumps(
            {
                "roots": [
                    {"id": "private-vault", "path": "../root-a", "visibility": "private"},
                    {"id": "public-mirror", "path": "../root-b", "visibility": "public"},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert resolve_foundry_assets_dirs() == [dir_a.resolve(), dir_b.resolve()]

    # .foundry-assets.local.json with { "dirs": [...] } and includeDefault.
    (workspace / LOCAL_ASSETS_CONFIG_FILENAME).write_text(
        json.dumps({"dirs": ["../root-b", "../root-a"], "includeDefault": True}),
        encoding="utf-8",
    )
    assert resolve_foundry_assets_dirs(search_root=workspace) == [
        dir_b.resolve(),
        dir_a.resolve(),
        LIBRARY.resolve(),
    ]

    # FOUNDRY_ASSETS_DIR overrides .foundry-assets.local.json.
    monkeypatch.setenv("FOUNDRY_ASSETS_DIR", str(dir_b))
    assert resolve_foundry_assets_dirs() == [dir_b.resolve()]

    # FOUNDRY_ASSETS_DIRS overrides FOUNDRY_ASSETS_DIR (OS pathsep and explicit pathsep).
    monkeypatch.setenv("FOUNDRY_ASSETS_DIRS", f"{dir_a}{os.pathsep}{dir_b}{os.pathsep}")
    assert resolve_foundry_assets_dirs() == [dir_a.resolve(), dir_b.resolve()]
    assert resolve_foundry_assets_dir() == dir_a.resolve()
    assert resolve_foundry_assets_dirs(env={"FOUNDRY_ASSETS_DIRS": f"{dir_b};{dir_a}"}, pathsep=";") == [
        dir_b.resolve(),
        dir_a.resolve(),
    ]

    # Explicit assets_dirs overrides environment variables.
    assert resolve_foundry_assets_dirs([dir_b, dir_a]) == [dir_b.resolve(), dir_a.resolve()]


def test_layered_precedence_and_scoped_root_lookup(tmp_path, monkeypatch):
    private_dir = tmp_path / "private-vault"
    public_dir = tmp_path / "public-mirror"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    _write_root_catalog(
        private_dir,
        root_id="studio-vault",
        visibility="private",
        assets=[
            {"id": "shared-hero", "payload": b"private-hero-bytes"},
            {"id": "vault-only", "payload": b"vault-only-bytes"},
        ],
    )
    _write_root_catalog(
        public_dir,
        root_id="public-mirror",
        visibility="public",
        assets=[
            {"id": "shared-hero", "payload": b"public-hero-bytes"},
            {"id": "public-only", "payload": b"public-only-bytes"},
        ],
    )

    monkeypatch.setenv("FOUNDRY_ASSETS_DIRS", f"{private_dir}{os.pathsep}{public_dir}")
    monkeypatch.delenv("FOUNDRY_ASSETS_DIR", raising=False)

    roots = load_asset_roots()
    assert [(r["rootId"], r["visibility"]) for r in roots] == [
        ("studio-vault", "private"),
        ("public-mirror", "public"),
    ]

    layered = load_layered_catalog()
    # Earlier root shadows later root for unscoped asset ID.
    assert layered["entries"]["shared-hero"]["rootId"] == "studio-vault"
    assert layered["entries"]["shared-hero"]["visibility"] == "private"
    assert layered["scopedEntries"]["public-mirror:shared-hero"]["visibility"] == "public"

    assert resolve_asset_entry("shared-hero")["files"][0]["sha256"] == hashlib.sha256(b"private-hero-bytes").hexdigest()
    assert (
        resolve_asset_entry("public-mirror:shared-hero")["files"][0]["sha256"]
        == hashlib.sha256(b"public-hero-bytes").hexdigest()
    )
    assert resolve_asset_file("shared-hero", "rig_glb").read_bytes() == b"private-hero-bytes"
    assert resolve_asset_file("public-mirror:shared-hero", "rig_glb").read_bytes() == b"public-hero-bytes"
    assert resolve_asset_file("public-only", "rig_glb").read_bytes() == b"public-only-bytes"
    assert resolve_asset_file("studio-vault:vault-only", "rig_glb").read_bytes() == b"vault-only-bytes"

    assert parse_scoped_asset_id("public-mirror:shared-hero") == ("public-mirror", "shared-hero")
    with pytest.raises(CatalogValidationError):
        parse_scoped_asset_id("bad:too:many")
    with pytest.raises(KeyError):
        resolve_asset_entry("unknown-root:shared-hero")
    with pytest.raises(KeyError):
        resolve_asset_entry("public-mirror:vault-only")

    # Default workspace root gets rootId="foundry-public" and visibility="public".
    monkeypatch.delenv("FOUNDRY_ASSETS_DIRS", raising=False)
    monkeypatch.chdir(workspace)
    default_roots = load_asset_roots()
    assert len(default_roots) == 1
    assert default_roots[0]["rootId"] == DEFAULT_PUBLIC_ROOT_ID
    assert default_roots[0]["visibility"] == "public"


def test_fail_closed_privacy_boundary_checks(tmp_path):
    public_dir = tmp_path / "pub"
    private_dir = tmp_path / "priv"
    mount_private_dir = tmp_path / "mount-priv"
    mixed_dir = tmp_path / "mixed"

    _write_root_catalog(
        public_dir,
        root_id="clean-pub",
        visibility="public",
        assets=[{"id": "open-hero", "payload": b"open"}],
    )
    _write_root_catalog(
        private_dir,
        root_id="priv-cat",
        visibility="private",
        assets=[{"id": "secret-hero", "payload": b"secret", "visibility": "public"}],
    )
    _write_root_catalog(
        mount_private_dir,
        root_id="mount-priv",
        assets=[{"id": "mounted-secret", "payload": b"mounted"}],
    )
    _write_root_catalog(
        mixed_dir,
        root_id="mixed-pub",
        visibility="public",
        assets=[
            {"id": "open-hero", "payload": b"open", "visibility": "public"},
            {"id": "private-entry", "payload": b"hidden", "visibility": "private"},
        ],
    )

    pub_layered = load_layered_catalog([public_dir])
    assert_public_catalog(pub_layered)
    assert not is_private_asset_entry(pub_layered["entries"]["open-hero"])
    assert_public_asset_entry(pub_layered["entries"]["open-hero"])

    # Private catalog fails closed even when entry sets visibility="public".
    priv_layered = load_layered_catalog([private_dir])
    assert is_private_asset_entry(priv_layered["entries"]["secret-hero"])
    with pytest.raises(PrivacyBoundaryError):
        assert_public_asset_entry(priv_layered["entries"]["secret-hero"])
    with pytest.raises(PrivacyBoundaryError):
        assert_public_catalog(priv_layered)

    # Root marked private via root config fails closed even when catalog omits visibility.
    mounted_layered = load_layered_catalog(
        [{"id": "mount-priv", "path": mount_private_dir, "visibility": "private"}]
    )
    assert mounted_layered["roots"][0]["visibility"] == "private"
    assert is_private_asset_entry(mounted_layered["entries"]["mounted-secret"])
    with pytest.raises(PrivacyBoundaryError):
        assert_public_catalog(mounted_layered)

    # Public catalog with one private entry fails closed.
    mixed_layered = load_layered_catalog([mixed_dir])
    assert not is_private_asset_entry(mixed_layered["entries"]["open-hero"])
    assert is_private_asset_entry(mixed_layered["entries"]["private-entry"])
    with pytest.raises(PrivacyBoundaryError):
        assert_public_asset_entry(mixed_layered["entries"]["private-entry"])
    with pytest.raises(PrivacyBoundaryError):
        assert_public_catalog(mixed_layered)

    # Unvalidated entry referencing tutors/<id>/reference/ fails closed.
    ref_entry = {
        "id": "demo-tutor",
        "category": "tutor",
        "version": "1.0.0",
        "license": "CC-BY-4.0",
        "description": "Reference leak",
        "files": [
            {
                "role": "ref",
                "path": "tutors/demo-tutor/reference/face.png",
                "sha256": "a" * 64,
                "sizeBytes": 12,
            }
        ],
    }
    assert is_private_asset_entry(ref_entry)
    with pytest.raises(PrivacyBoundaryError, match="reference"):
        assert_public_asset_entry(ref_entry)


def test_sync_shared_assets_public_guard_rejects_private_roots_entries_and_reference_paths(
    tmp_path, monkeypatch, capsys
):
    private_root = tmp_path / "private-vault"
    public_root = tmp_path / "public-source"
    target_public = tmp_path / "target-public"
    workspace = tmp_path / "ws"
    workspace.mkdir()

    _write_root_catalog(
        private_root,
        root_id="studio-private",
        visibility="private",
        assets=[{"id": "vault-hero", "payload": b"vault-glb"}],
    )
    _write_root_catalog(
        public_root,
        root_id="public-source",
        visibility="public",
        assets=[
            {"id": "open-hero", "payload": b"open-glb", "visibility": "public"},
            {"id": "marked-private", "payload": b"hidden-glb", "visibility": "private"},
        ],
    )

    # 1. --verify-only --public hard-rejects a private catalog.
    monkeypatch.setattr(
        sys,
        "argv",
        ["sync_shared_assets", "--verify-only", "--public", "--assets-dir", str(private_root)],
    )
    assert sync_shared_assets.main() == 1
    assert "Privacy boundary" in capsys.readouterr().err

    # 2. Promoting from a private root is hard-rejected (Python API and CLI --public --promote).
    with pytest.raises(PrivacyBoundaryError):
        sync_shared_assets.promote_asset_entry(
            "studio-private:vault-hero",
            target_dir=target_public,
            source_dirs=[private_root, public_root],
        )

    monkeypatch.setenv("FOUNDRY_ASSETS_DIRS", f"{private_root}{os.pathsep}{public_root}")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sync_shared_assets",
            "--public",
            "--promote",
            "studio-private:vault-hero",
            "--assets-dir",
            str(target_public),
        ],
    )
    assert sync_shared_assets.main() == 1
    assert "Privacy boundary" in capsys.readouterr().err
    assert not (target_public / "catalog.json").exists()

    # 3. Promoting an entry with visibility="private" from a public root is hard-rejected.
    with pytest.raises(PrivacyBoundaryError):
        sync_shared_assets.promote_asset_entry(
            "public-source:marked-private",
            target_dir=target_public,
            source_dirs=[public_root],
        )
    assert not (target_public / "catalog.json").exists()

    # 4. Source directory configured as private in .foundry-assets.local.json is rejected by sync_shared_assets.
    local_private = tmp_path / "local-private-dir"
    local_private.mkdir()
    (workspace / LOCAL_ASSETS_CONFIG_FILENAME).write_text(
        json.dumps({"roots": [{"id": "local-priv", "path": str(local_private), "visibility": "private"}]}),
        encoding="utf-8",
    )
    with pytest.raises(PrivacyBoundaryError):
        sync_shared_assets.sync_shared_assets(
            target_public, source_dir=local_private, search_root=workspace
        )

    # 5. Staging a tutors/<id>/reference/ path is hard-rejected.
    plan = sync_shared_assets._Promotion()
    plan.entries = {
        "demo-tutor": sync_shared_assets._entry(
            "demo-tutor", "tutor", "CC-BY-4.0", "Demo tutor", "pytest"
        )
    }
    with pytest.raises(PrivacyBoundaryError, match="reference"):
        plan.add("demo-tutor", "ref_img", b"secret", "shared", name="reference/photo.png")

    # 6. Staging an entry marked visibility="private" is hard-rejected by _write_plan.
    priv_plan = sync_shared_assets._Promotion()
    priv_entry = sync_shared_assets._entry("open-hero", "base", "CC-BY-4.0", "Private entry", "pytest")
    priv_entry["visibility"] = "private"
    priv_plan.entries = {"open-hero": priv_entry}
    priv_plan.add("open-hero", "rig_glb", b"bytes", "desktop", name="rig.glb")
    with pytest.raises(PrivacyBoundaryError):
        sync_shared_assets._write_plan(priv_plan, target_public)

    # 7. Promoting a verified public entry from a public root succeeds and passes --verify-only --public.
    report = sync_shared_assets.promote_asset_entry(
        "public-source:open-hero",
        target_dir=target_public,
        source_dirs=[private_root, public_root],
    )
    assert report["ok"] is True
    assert_public_catalog(load_catalog(target_public))
    monkeypatch.setattr(
        sys,
        "argv",
        ["sync_shared_assets", "--verify-only", "--public", "--assets-dir", str(target_public)],
    )
    assert sync_shared_assets.main() == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
