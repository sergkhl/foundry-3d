"""Resolve the shared asset catalog in Python or Blender, without a network client."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import warnings
from datetime import datetime
from pathlib import Path

_DEFAULT = Path(__file__).resolve().parents[3] / "assets-library"
_TIERS = ("source", "desktop", "mobile", "shared")
_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?")
_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})")
_PATH = str | Path


def resolve_foundry_assets_dir(explicit_dir: _PATH | None = None) -> Path:
    """Prefer an explicit directory, then FOUNDRY_ASSETS_DIR, then the workspace cache."""
    for candidate in (explicit_dir, os.environ.get("FOUNDRY_ASSETS_DIR")):
        if candidate is not None and str(candidate).strip():
            return Path(str(candidate).strip()).expanduser().resolve()
    return _DEFAULT.resolve()


def compute_sha256(path: Path) -> str:
    """Hash a payload without loading an entire rig into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class CatalogValidationError(ValueError):
    """The JSON is not a valid shared asset catalog."""


def _object(value: object, where: str, required: set[str], optional: set[str]) -> None:
    if not isinstance(value, dict):
        raise CatalogValidationError(f"{where} must be an object")
    if missing := required - value.keys():
        raise CatalogValidationError(f"{where} is missing {sorted(missing)}")
    if extra := value.keys() - required - optional:
        raise CatalogValidationError(f"{where} has unexpected fields {sorted(extra)}")


def _check_relative_path(name: str) -> None:
    parts = name.split("/")
    if (
        any(part in ("", ".", "..") for part in parts)
        or any(c in name for c in "\\\x00\r\n")
        or re.match(r"^[A-Za-z]:", name)
    ):
        raise CatalogValidationError(f"Expected a relative POSIX asset path, got {name!r}")
    if len(parts) >= 3 and parts[0].casefold() == "tutors" and parts[2].casefold() == "reference":
        raise CatalogValidationError("Private tutor reference media cannot be cataloged")


def _asset_path(root: Path, name: str) -> Path:
    """Enforce the cache and privacy boundaries even through symlinked directories."""
    _check_relative_path(name)
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise CatalogValidationError(f"Asset path escapes the library: {name!r}")
    _check_relative_path(path.relative_to(root).as_posix())
    return path


def _validate_file(file: dict, where: str) -> None:
    _object(file, where, {"role", "path", "sha256", "sizeBytes"}, {"tier", "optional"})
    for field in ("role", "path", "sha256"):
        if not isinstance(file[field], str) or not file[field]:
            raise CatalogValidationError(f"{where}.{field} must be a nonempty string")
    _check_relative_path(file["path"])
    if not re.fullmatch(r"[0-9a-f]{64}", file["sha256"]):
        raise CatalogValidationError(f"{where}.sha256 must be 64 lowercase hex digits")
    if type(file["sizeBytes"]) is not int or file["sizeBytes"] < 0:
        raise CatalogValidationError(f"{where}.sizeBytes must be a nonnegative integer")
    if "tier" in file and file["tier"] not in _TIERS:
        raise CatalogValidationError(f"{where}.tier must be one of {_TIERS}")
    if "optional" in file and not isinstance(file["optional"], bool):
        raise CatalogValidationError(f"{where}.optional must be a boolean")


def _validate_catalog(catalog: dict) -> None:
    # Mirror shared-asset-library.schema.json. Blender has no jsonschema dependency.
    _object(catalog, "catalog", {"schemaVersion", "updatedAt", "assets"}, set())
    if catalog["schemaVersion"] != "1.0.0":
        raise CatalogValidationError("Unsupported catalog schemaVersion, expected 1.0.0")
    stamp = catalog["updatedAt"]
    if not isinstance(stamp, str) or not _TIMESTAMP.fullmatch(stamp):
        raise CatalogValidationError("catalog.updatedAt must be an ISO 8601 timestamp with a time zone")
    try:
        datetime.fromisoformat(stamp)
    except ValueError as exc:
        raise CatalogValidationError(f"Invalid catalog.updatedAt {stamp!r}") from exc
    if not isinstance(catalog["assets"], dict):
        raise CatalogValidationError("catalog.assets must be an object")
    for key, entry in catalog["assets"].items():
        where = f"assets[{key!r}]"
        _object(
            entry,
            where,
            {"id", "category", "version", "license", "description", "files"},
            {"source", "r2Prefix", "metadata"},
        )
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", key) or entry["id"] != key or key.endswith("-v1"):
            raise CatalogValidationError(
                f"{where}.id must be a valid asset ID matching its key without a legacy -v1 suffix"
            )
        if entry["category"] not in ("base", "wearable", "tutor"):
            raise CatalogValidationError(f"{where}.category must be base, wearable or tutor")
        if not isinstance(entry["version"], str) or not _VERSION.fullmatch(entry["version"]):
            raise CatalogValidationError(f"{where}.version must be a semantic version")
        for field in ("license", "description"):
            if not isinstance(entry[field], str) or not entry[field]:
                raise CatalogValidationError(f"{where}.{field} must be a nonempty string")
        for field in ("source", "r2Prefix"):
            if field in entry and not isinstance(entry[field], str):
                raise CatalogValidationError(f"{where}.{field} must be a string")
        if not isinstance(entry.get("metadata", {}), dict):
            raise CatalogValidationError(f"{where}.metadata must be an object")
        if not isinstance(entry["files"], list) or not entry["files"]:
            raise CatalogValidationError(f"{where}.files must be a nonempty array")
        for i, file in enumerate(entry["files"]):
            _validate_file(file, f"{where}.files[{i}]")


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise CatalogValidationError(f"Duplicate catalog key {key!r}")
        result[key] = value
    return result


def _invalid_number(value: str) -> None:
    raise CatalogValidationError(f"Invalid JSON number {value}")


def load_catalog(assets_dir: _PATH | None = None) -> dict:
    """Read and validate catalog.json. The cache may be empty of binary payloads."""
    root = resolve_foundry_assets_dir(assets_dir)
    with _asset_path(root, "catalog.json").open(encoding="utf-8") as stream:
        catalog = json.load(stream, object_pairs_hook=_unique_object, parse_constant=_invalid_number)
    _validate_catalog(catalog)
    return catalog


def resolve_asset_entry(asset_id: str, assets_dir: _PATH | None = None) -> dict:
    """Return an asset entry or raise KeyError for an unregistered ID."""
    return load_catalog(assets_dir)["assets"][asset_id]


def _check_payload(path: Path, file: dict, verify: bool = True) -> list[dict]:
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular file at {path}")
    issues = []
    if verify:
        if info.st_size != file["sizeBytes"]:
            issues.append(
                {
                    "code": "size_mismatch",
                    "message": f"Size mismatch for {path}: expected {file['sizeBytes']}, got {info.st_size}",
                    "expectedSizeBytes": file["sizeBytes"],
                    "actualSizeBytes": info.st_size,
                }
            )
        digest = compute_sha256(path)
        if digest != file["sha256"]:
            issues.append(
                {
                    "code": "sha256_mismatch",
                    "message": f"SHA-256 mismatch for {path}: expected {file['sha256']}, got {digest}",
                    "expectedSha256": file["sha256"],
                    "actualSha256": digest,
                }
            )
    return issues


def resolve_asset_file(
    asset_id: str,
    role: str,
    *,
    assets_dir: _PATH | None = None,
    tier: str | None = None,
    verify_sha256: bool = True,
    legacy_fallback: _PATH | None = None,
) -> Path:
    """Select the first matching role and optional tier, in catalog order.

    An explicit legacy file may cover a missing catalog, entry, role or payload.
    Invalid catalogs, unsafe paths, read failures and corruption always surface.
    """
    root = resolve_foundry_assets_dir(assets_dir)
    if tier is not None and tier not in _TIERS:
        raise ValueError(f"Unknown asset tier {tier!r}")
    try:
        entry = resolve_asset_entry(asset_id, root)
        file = next(
            (f for f in entry["files"] if f["role"] == role and (tier is None or f.get("tier") == tier)),
            None,
        )
        if file is None:
            raise KeyError(f"No role {role!r} with tier {tier!r} for {asset_id!r}")
        path = _asset_path(root, file["path"])
        issues = _check_payload(path, file, verify_sha256)
        if issues:
            raise ValueError("\n".join(issue["message"] for issue in issues))
        return path
    except (FileNotFoundError, KeyError):
        if legacy_fallback is None:
            raise
        fallback = Path(legacy_fallback).expanduser().resolve()
        if not fallback.is_file():
            raise
        if fallback.is_relative_to(root):
            _check_relative_path(fallback.relative_to(root).as_posix())
        warnings.warn(
            f"Using deprecated legacy fallback {fallback} for {asset_id}/{role}. "
            "Run python -m avatar_rig_kit.sync_shared_assets to populate the library.",
            DeprecationWarning,
            stacklevel=2,
        )
        return fallback


def verify_catalog(assets_dir: _PATH | None = None, include_optional: bool = False) -> dict:
    """Collect every size and digest issue. Only absent optional files may be skipped."""
    root = resolve_foundry_assets_dir(assets_dir)
    catalog = load_catalog(root)
    checked = skipped = 0
    issues = []
    for asset_id, entry in catalog["assets"].items():
        for file in entry["files"]:
            name = file["path"]
            try:
                failures = _check_payload(_asset_path(root, name), file)
            except FileNotFoundError as exc:
                if file.get("optional") and not include_optional:
                    skipped += 1
                    continue
                failures = [{"code": "missing_file", "message": str(exc)}]
            except ValueError as exc:
                failures = [{"code": "invalid_path", "message": str(exc)}]
            except OSError as exc:
                failures = [{"code": "read_error", "message": str(exc)}]
            checked += 1
            for issue in failures:
                issues.append(
                    {
                        "assetId": asset_id,
                        "role": file["role"],
                        "path": name,
                        "absolutePath": str(root / name),
                        **issue,
                    }
                )
    return {
        "ok": not issues,
        "assetsDir": str(root),
        "catalogPath": str(root / "catalog.json"),
        "checkedFiles": checked,
        "skippedOptionalFiles": skipped,
        "issues": issues,
    }
