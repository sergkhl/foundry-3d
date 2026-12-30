"""Resolve the shared asset catalog in Python or Blender, without a network client."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import warnings
from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path

_DEFAULT = Path(__file__).resolve().parents[3] / "assets-library"
_TIERS = ("source", "desktop", "mobile", "shared")
_VISIBILITIES = ("public", "private")
_ID_RE = re.compile(r"[a-z0-9][a-z0-9-]*")
_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?")
_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})")
_PATH = str | Path

LOCAL_ASSETS_CONFIG_FILENAME = ".foundry-assets.local.json"
DEFAULT_PUBLIC_ROOT_ID = "foundry-public"


class CatalogValidationError(ValueError):
    """The JSON is not a valid shared asset catalog."""


class PrivacyBoundaryError(CatalogValidationError):
    """A private root, private entry, or reference media path crossed a public boundary."""


def _default_workspace_dir() -> Path:
    return _DEFAULT.resolve()


def _split_env_dirs(raw: str, pathsep: str) -> list[str]:
    return [part.strip() for part in raw.split(pathsep) if part.strip()]


def _validate_root_id(value: object, where: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise CatalogValidationError(f"{where} must match ^[a-z0-9][a-z0-9-]*$")
    return value


def _validate_visibility(value: object, where: str) -> str:
    if not isinstance(value, str) or value not in _VISIBILITIES:
        raise CatalogValidationError(f"{where} must be 'public' or 'private'")
    return value


def _slugify_root_id(dir_path: Path, fallback_index: int) -> str:
    raw = re.sub(r"[^a-z0-9-]+", "-", dir_path.name.lower()).strip("-")
    raw = re.sub(r"-{2,}", "-", raw)
    if raw and _ID_RE.fullmatch(raw):
        return raw
    return f"root-{fallback_index}"


def _parse_local_assets_config(config_path: Path) -> tuple[list[dict], bool]:
    try:
        with config_path.open(encoding="utf-8") as stream:
            parsed = json.load(stream, object_pairs_hook=_unique_object, parse_constant=_invalid_number)
    except json.JSONDecodeError as exc:
        raise CatalogValidationError(f"Invalid JSON in {config_path}: {exc}") from exc

    if not isinstance(parsed, dict):
        raise CatalogValidationError(f"Local assets config {config_path} must be a JSON object")
    if extra := parsed.keys() - {"roots", "dirs", "includeDefault"}:
        raise CatalogValidationError(f"{config_path} has unexpected fields {sorted(extra)}")

    has_roots = "roots" in parsed
    has_dirs = "dirs" in parsed
    if not has_roots and not has_dirs:
        raise CatalogValidationError(f"{config_path} must define 'roots' or 'dirs'")
    if has_roots and has_dirs:
        raise CatalogValidationError(f"{config_path} must not define both 'roots' and 'dirs'")

    include_default = False
    if "includeDefault" in parsed:
        if not isinstance(parsed["includeDefault"], bool):
            raise CatalogValidationError(f"{config_path}.includeDefault must be a boolean")
        include_default = parsed["includeDefault"]

    base_dir = config_path.parent
    default_dir = _default_workspace_dir()
    configs: list[dict] = []

    if has_roots:
        roots_raw = parsed["roots"]
        if not isinstance(roots_raw, list) or not roots_raw:
            raise CatalogValidationError(f"{config_path}.roots must be a nonempty array")
        for idx, item in enumerate(roots_raw):
            where = f"{config_path}.roots[{idx}]"
            _object(item, where, {"path"}, {"id", "visibility"})
            if not isinstance(item["path"], str) or not item["path"].strip():
                raise CatalogValidationError(f"{where}.path must be a nonempty string")
            raw_path = Path(item["path"].strip()).expanduser()
            resolved = raw_path.resolve() if raw_path.is_absolute() else (base_dir / raw_path).resolve()
            entry: dict = {"path": resolved, "isDefaultWorkspace": resolved == default_dir}
            if "id" in item:
                entry["id"] = _validate_root_id(item["id"], f"{where}.id")
            if "visibility" in item:
                entry["visibility"] = _validate_visibility(item["visibility"], f"{where}.visibility")
            configs.append(entry)
    else:
        dirs_raw = parsed["dirs"]
        if not isinstance(dirs_raw, list) or not dirs_raw:
            raise CatalogValidationError(f"{config_path}.dirs must be a nonempty array")
        for idx, item in enumerate(dirs_raw):
            if not isinstance(item, str) or not item.strip():
                raise CatalogValidationError(f"{config_path}.dirs[{idx}] must be a nonempty string")
            raw_path = Path(item.strip()).expanduser()
            resolved = raw_path.resolve() if raw_path.is_absolute() else (base_dir / raw_path).resolve()
            configs.append({"path": resolved, "isDefaultWorkspace": resolved == default_dir})

    return configs, include_default


def _normalize_root_spec(item: object, where: str) -> dict:
    default_dir = _default_workspace_dir()
    if isinstance(item, (str, Path)):
        text = str(item).strip()
        if not text:
            raise CatalogValidationError(f"{where} must be a nonempty path")
        resolved = Path(text).expanduser().resolve()
        return {"path": resolved, "isDefaultWorkspace": resolved == default_dir}
    if isinstance(item, Mapping):
        _object(dict(item), where, {"path"}, {"id", "visibility"})
        raw_path = item["path"]
        if not isinstance(raw_path, (str, Path)) or not str(raw_path).strip():
            raise CatalogValidationError(f"{where}.path must be a nonempty path")
        resolved = Path(str(raw_path).strip()).expanduser().resolve()
        cfg: dict = {"path": resolved, "isDefaultWorkspace": resolved == default_dir}
        if "id" in item:
            cfg["id"] = _validate_root_id(item["id"], f"{where}.id")
        if "visibility" in item:
            cfg["visibility"] = _validate_visibility(item["visibility"], f"{where}.visibility")
        return cfg
    raise CatalogValidationError(f"{where} must be a path or root spec mapping")


def _deduplicate_root_configs(configs: list[dict]) -> list[dict]:
    by_path: dict[Path, dict] = {}
    ordered: list[dict] = []
    for cfg in configs:
        resolved = cfg["path"]
        existing = by_path.get(resolved)
        if existing is None:
            copy = dict(cfg)
            by_path[resolved] = copy
            ordered.append(copy)
        else:
            # Fail-closed: if any declaration marks the root private, keep it private.
            if cfg.get("visibility") == "private":
                existing["visibility"] = "private"
            if "id" not in existing and "id" in cfg:
                existing["id"] = cfg["id"]
    return ordered


def _resolve_root_configs(
    explicit_dirs: Iterable[_PATH | Mapping[str, object]] | None = None,
    *,
    explicit_dir: _PATH | None = None,
    search_root: _PATH | None = None,
    include_default: bool | None = None,
    env: Mapping[str, str] | None = None,
    pathsep: str | None = None,
) -> list[dict]:
    default_dir = _default_workspace_dir()
    effective_env = os.environ if env is None else env
    sep = os.pathsep if pathsep is None else pathsep
    append_default = bool(include_default)
    configs: list[dict] | None = None

    if explicit_dirs is not None:
        if isinstance(explicit_dirs, (str, Path)):
            raise CatalogValidationError("assets_dirs must be a sequence of paths, not a single string/Path")
        items = list(explicit_dirs)
        if items:
            configs = [_normalize_root_spec(item, f"assets_dirs[{idx}]") for idx, item in enumerate(items)]

    if configs is None and explicit_dir is not None and str(explicit_dir).strip():
        resolved = Path(str(explicit_dir).strip()).expanduser().resolve()
        configs = [{"path": resolved, "isDefaultWorkspace": resolved == default_dir}]

    if configs is None:
        env_dirs = effective_env.get("FOUNDRY_ASSETS_DIRS")
        if env_dirs is not None and _split_env_dirs(env_dirs, sep):
            configs = []
            for part in _split_env_dirs(env_dirs, sep):
                resolved = Path(part).expanduser().resolve()
                configs.append({"path": resolved, "isDefaultWorkspace": resolved == default_dir})

    if configs is None:
        env_dir = effective_env.get("FOUNDRY_ASSETS_DIR")
        if env_dir is not None and env_dir.strip():
            resolved = Path(env_dir.strip()).expanduser().resolve()
            configs = [{"path": resolved, "isDefaultWorkspace": resolved == default_dir}]

    if configs is None:
        base_search = Path(search_root).expanduser().resolve() if search_root is not None else Path.cwd().resolve()
        local_cfg = base_search / LOCAL_ASSETS_CONFIG_FILENAME
        if local_cfg.is_file():
            configs, cfg_include_default = _parse_local_assets_config(local_cfg)
            if include_default is None:
                append_default = cfg_include_default

    if not configs:
        configs = [
            {
                "path": default_dir,
                "id": DEFAULT_PUBLIC_ROOT_ID,
                "visibility": "public",
                "isDefaultWorkspace": True,
            }
        ]
    elif append_default:
        configs.append(
            {
                "path": default_dir,
                "id": DEFAULT_PUBLIC_ROOT_ID,
                "visibility": "public",
                "isDefaultWorkspace": True,
            }
        )

    return _deduplicate_root_configs(configs)


def parse_scoped_asset_id(asset_ref: str) -> tuple[str | None, str]:
    """Parse an optional `<rootId>:<assetId>` reference into `(root_id, asset_id)`."""
    if not isinstance(asset_ref, str) or not asset_ref:
        raise CatalogValidationError("Asset ID must be a nonempty string")
    if ":" not in asset_ref:
        return None, asset_ref
    parts = asset_ref.split(":")
    if len(parts) != 2 or not _ID_RE.fullmatch(parts[0]) or not _ID_RE.fullmatch(parts[1]):
        raise CatalogValidationError(
            f"Invalid scoped asset reference {asset_ref!r}; expected '<rootId>:<assetId>'"
        )
    return parts[0], parts[1]


def resolve_foundry_assets_dir(explicit_dir: _PATH | None = None) -> Path:
    """Prefer an explicit directory, then FOUNDRY_ASSETS_DIRS[0], then FOUNDRY_ASSETS_DIR, then workspace cache."""
    if explicit_dir is not None and str(explicit_dir).strip():
        return Path(str(explicit_dir).strip()).expanduser().resolve()
    env_dirs = os.environ.get("FOUNDRY_ASSETS_DIRS")
    if env_dirs is not None:
        parts = _split_env_dirs(env_dirs, os.pathsep)
        if parts:
            return Path(parts[0]).expanduser().resolve()
    env_dir = os.environ.get("FOUNDRY_ASSETS_DIR")
    if env_dir is not None and env_dir.strip():
        return Path(env_dir.strip()).expanduser().resolve()
    return _default_workspace_dir()


def resolve_foundry_assets_dirs(
    explicit_dirs: Iterable[_PATH | Mapping[str, object]] | None = None,
    *,
    explicit_dir: _PATH | None = None,
    search_root: _PATH | None = None,
    include_default: bool | None = None,
    env: Mapping[str, str] | None = None,
    pathsep: str | None = None,
) -> list[Path]:
    """Resolve the ordered stack of catalog root directories."""
    return [
        cfg["path"]
        for cfg in _resolve_root_configs(
            explicit_dirs,
            explicit_dir=explicit_dir,
            search_root=search_root,
            include_default=include_default,
            env=env,
            pathsep=pathsep,
        )
    ]


def compute_sha256(path: Path) -> str:
    """Hash a payload without loading an entire rig into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _object(value: object, where: str, required: set[str], optional: set[str]) -> None:
    if not isinstance(value, dict):
        raise CatalogValidationError(f"{where} must be an object")
    if missing := required - value.keys():
        raise CatalogValidationError(f"{where} is missing {sorted(missing)}")
    if extra := value.keys() - required - optional:
        raise CatalogValidationError(f"{where} has unexpected fields {sorted(extra)}")


def _is_private_reference_path(name: str) -> bool:
    parts = name.replace("\\", "/").split("/")
    return len(parts) >= 3 and parts[0].casefold() == "tutors" and parts[2].casefold() == "reference"


def _check_relative_path(name: str) -> None:
    parts = name.split("/")
    if (
        any(part in ("", ".", "..") for part in parts)
        or any(c in name for c in "\\\x00\r\n")
        or re.match(r"^[A-Za-z]:", name)
    ):
        raise CatalogValidationError(f"Expected a relative POSIX asset path, got {name!r}")
    if _is_private_reference_path(name):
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
    _object(catalog, "catalog", {"schemaVersion", "updatedAt", "assets"}, {"rootId", "visibility"})
    if catalog["schemaVersion"] != "1.0.0":
        raise CatalogValidationError("Unsupported catalog schemaVersion, expected 1.0.0")
    stamp = catalog["updatedAt"]
    if not isinstance(stamp, str) or not _TIMESTAMP.fullmatch(stamp):
        raise CatalogValidationError("catalog.updatedAt must be an ISO 8601 timestamp with a time zone")
    try:
        datetime.fromisoformat(stamp)
    except ValueError as exc:
        raise CatalogValidationError(f"Invalid catalog.updatedAt {stamp!r}") from exc
    if "rootId" in catalog:
        _validate_root_id(catalog["rootId"], "catalog.rootId")
    if "visibility" in catalog:
        _validate_visibility(catalog["visibility"], "catalog.visibility")
    if not isinstance(catalog["assets"], dict):
        raise CatalogValidationError("catalog.assets must be an object")
    for key, entry in catalog["assets"].items():
        where = f"assets[{key!r}]"
        _object(
            entry,
            where,
            {"id", "category", "version", "license", "description", "files"},
            {"source", "r2Prefix", "metadata", "visibility", "rootId"},
        )
        if not _ID_RE.fullmatch(key) or entry["id"] != key or key.endswith("-v1"):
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
        if "visibility" in entry:
            _validate_visibility(entry["visibility"], f"{where}.visibility")
        if "rootId" in entry:
            _validate_root_id(entry["rootId"], f"{where}.rootId")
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


def _load_catalog_exact(root: Path) -> dict:
    with _asset_path(root, "catalog.json").open(encoding="utf-8") as stream:
        catalog = json.load(stream, object_pairs_hook=_unique_object, parse_constant=_invalid_number)
    _validate_catalog(catalog)
    return catalog


def load_catalog(assets_dir: _PATH | None = None) -> dict:
    """Read and validate catalog.json. The cache may be empty of binary payloads."""
    root = resolve_foundry_assets_dir(assets_dir)
    return _load_catalog_exact(root)


def load_asset_roots(
    assets_dirs: Iterable[_PATH | Mapping[str, object]] | None = None,
    *,
    assets_dir: _PATH | None = None,
    search_root: _PATH | None = None,
    include_default: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> list[dict]:
    """Load and validate every configured catalog root in precedence order."""
    configs = _resolve_root_configs(
        assets_dirs,
        explicit_dir=assets_dir,
        search_root=search_root,
        include_default=include_default,
        env=env,
    )
    used_ids: set[str] = set()
    loaded: list[dict] = []
    for idx, cfg in enumerate(configs):
        root_path: Path = cfg["path"]
        catalog = _load_catalog_exact(root_path)
        explicit_id = cfg.get("id") or catalog.get("rootId")
        if explicit_id is not None:
            if explicit_id in used_ids:
                raise CatalogValidationError(f"Duplicate asset rootId {explicit_id!r} across configured roots")
            root_id = explicit_id
        else:
            base_id = DEFAULT_PUBLIC_ROOT_ID if cfg.get("isDefaultWorkspace") else _slugify_root_id(root_path, idx)
            root_id = base_id
            suffix = 2
            while root_id in used_ids:
                root_id = f"{base_id}-{suffix}"
                suffix += 1
        used_ids.add(root_id)

        effective_visibility = (
            "private"
            if cfg.get("visibility") == "private" or catalog.get("visibility") == "private"
            else "public"
        )
        loaded.append(
            {
                "rootId": root_id,
                "assetsDir": root_path,
                "catalogPath": root_path / "catalog.json",
                "visibility": effective_visibility,
                "catalog": catalog,
            }
        )
    return loaded


def load_layered_catalog(
    assets_dirs: Iterable[_PATH | Mapping[str, object]] | None = None,
    *,
    assets_dir: _PATH | None = None,
    search_root: _PATH | None = None,
    include_default: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> dict:
    """Build a multi-root layered catalog where earlier roots override later roots."""
    roots = load_asset_roots(
        assets_dirs,
        assets_dir=assets_dir,
        search_root=search_root,
        include_default=include_default,
        env=env,
    )
    merged_assets: dict[str, dict] = {}
    scoped_assets: dict[str, dict] = {}
    layered_entries: dict[str, dict] = {}
    scoped_entries: dict[str, dict] = {}

    for root in roots:
        root_id = root["rootId"]
        root_vis = root["visibility"]
        for asset_id, entry in root["catalog"]["assets"].items():
            effective_vis = "private" if root_vis == "private" or entry.get("visibility") == "private" else "public"
            scoped_id = f"{root_id}:{asset_id}"
            record = {
                "assetId": asset_id,
                "scopedId": scoped_id,
                "rootId": root_id,
                "assetsDir": root["assetsDir"],
                "visibility": effective_vis,
                "entry": entry,
            }
            scoped_assets[scoped_id] = entry
            scoped_entries[scoped_id] = record
            if asset_id not in merged_assets:
                merged_assets[asset_id] = entry
                layered_entries[asset_id] = record

    return {
        "roots": roots,
        "assets": merged_assets,
        "scopedAssets": scoped_assets,
        "entries": layered_entries,
        "scopedEntries": scoped_entries,
    }


def _unwrap_layered_entry(entry: dict) -> tuple[dict, str | None]:
    if isinstance(entry, dict) and "entry" in entry and "scopedId" in entry and isinstance(entry["entry"], dict):
        return entry["entry"], entry.get("visibility")
    return entry, None


def _extract_root_visibility(catalog_or_root: dict | None) -> tuple[bool, object | None]:
    if catalog_or_root is None:
        return False, None
    if not isinstance(catalog_or_root, dict):
        return True, catalog_or_root
    candidates: list[object] = []
    if "visibility" in catalog_or_root and catalog_or_root["visibility"] is not None:
        candidates.append(catalog_or_root["visibility"])
    if isinstance(catalog_or_root.get("catalog"), dict):
        nested = catalog_or_root["catalog"]
        if "visibility" in nested and nested["visibility"] is not None:
            candidates.append(nested["visibility"])
    for vis in candidates:
        if vis == "private":
            return True, None
        if vis != "public":
            return True, vis
    return False, None


def _first_private_reference_path(entry: dict) -> str | None:
    files = entry.get("files")
    if not isinstance(files, list):
        return None
    for file in files:
        if isinstance(file, dict) and isinstance(file.get("path"), str) and _is_private_reference_path(file["path"]):
            return file["path"]
    return None


def is_private_asset_entry(entry: dict, catalog_or_root: dict | None = None) -> bool:
    """Return True if an entry is private via root/catalog visibility, entry visibility, or reference path."""
    root_private, _ = _extract_root_visibility(catalog_or_root)
    if root_private:
        return True
    if not isinstance(entry, dict):
        return True
    raw_entry, layered_vis = _unwrap_layered_entry(entry)
    if layered_vis is not None and layered_vis != "public":
        return True
    entry_vis = raw_entry.get("visibility")
    if entry_vis is not None and entry_vis != "public":
        return True
    return _first_private_reference_path(raw_entry) is not None


def assert_public_asset_entry(
    entry: dict,
    catalog_or_root: dict | None = None,
    *,
    context: str = "",
) -> None:
    """Fail-closed privacy boundary check for an asset entry."""
    if not isinstance(entry, dict):
        raise PrivacyBoundaryError(f"Privacy boundary violation ({context or 'asset'}): invalid entry object")
    raw_entry, layered_vis = _unwrap_layered_entry(entry)
    label = context or (entry.get("scopedId") if "scopedId" in entry else raw_entry.get("id")) or "asset"

    root_private, invalid_root_vis = _extract_root_visibility(catalog_or_root)
    if invalid_root_vis is not None:
        raise PrivacyBoundaryError(
            f"Privacy boundary violation ({label}): invalid root/catalog visibility {invalid_root_vis!r}"
        )
    if root_private:
        raise PrivacyBoundaryError(
            f"Privacy boundary violation ({label}): asset belongs to a private catalog root and cannot be published"
        )

    if layered_vis is not None and layered_vis != "public":
        raise PrivacyBoundaryError(
            f"Privacy boundary violation ({label}): effective visibility is {layered_vis!r} and cannot be published"
        )

    entry_vis = raw_entry.get("visibility")
    if entry_vis is not None and entry_vis != "public":
        raise PrivacyBoundaryError(
            f"Privacy boundary violation ({label}): entry visibility is {entry_vis!r} and cannot be published"
        )

    ref_path = _first_private_reference_path(raw_entry)
    if ref_path is not None:
        raise PrivacyBoundaryError(
            f"Privacy boundary violation ({label}): file {ref_path!r} references private tutors/<id>/reference/ media"
        )


def assert_public_catalog(catalog_or_layered: dict, *, context: str = "catalog") -> None:
    """Fail-closed privacy boundary check for a single catalog, loaded root, or layered catalog."""
    if not isinstance(catalog_or_layered, dict):
        raise PrivacyBoundaryError(f"Privacy boundary violation ({context}): invalid catalog object")

    if isinstance(catalog_or_layered.get("roots"), list):
        for root in catalog_or_layered["roots"]:
            root_id = root.get("rootId", "unknown") if isinstance(root, dict) else "invalid"
            assert_public_catalog(root, context=f"{context}[{root_id}]")
        return

    if isinstance(catalog_or_layered.get("catalog"), dict) and "assetsDir" in catalog_or_layered:
        root_label = f"{context}({catalog_or_layered.get('rootId', 'unknown')})"
        if catalog_or_layered.get("visibility") != "public":
            raise PrivacyBoundaryError(
                f"Privacy boundary violation ({root_label}): root visibility is "
                f"{catalog_or_layered.get('visibility')!r} and cannot be published"
            )
        assert_public_catalog(catalog_or_layered["catalog"], context=root_label)
        return

    cat_vis = catalog_or_layered.get("visibility")
    if cat_vis is not None and cat_vis != "public":
        raise PrivacyBoundaryError(
            f"Privacy boundary violation ({context}): catalog visibility is {cat_vis!r} and cannot be published"
        )
    assets = catalog_or_layered.get("assets")
    if not isinstance(assets, dict):
        raise PrivacyBoundaryError(f"Privacy boundary violation ({context}): catalog missing assets map")
    for asset_id, entry in assets.items():
        assert_public_asset_entry(entry, catalog_or_layered, context=f"{context}:{asset_id}")


def _resolve_layered_record(
    asset_id: str,
    *,
    assets_dir: _PATH | None = None,
    assets_dirs: Iterable[_PATH | Mapping[str, object]] | None = None,
    search_root: _PATH | None = None,
    include_default: bool | None = None,
) -> dict:
    requested_root_id, bare_id = parse_scoped_asset_id(asset_id)
    layered = load_layered_catalog(
        assets_dirs,
        assets_dir=assets_dir,
        search_root=search_root,
        include_default=include_default,
    )
    if requested_root_id is not None:
        if not any(r["rootId"] == requested_root_id for r in layered["roots"]):
            raise KeyError(f"Asset root {requested_root_id!r} not found in configured roots")
        scoped_key = f"{requested_root_id}:{bare_id}"
        if scoped_key not in layered["scopedEntries"]:
            raise KeyError(f"Asset {bare_id!r} not found in root {requested_root_id!r}")
        return layered["scopedEntries"][scoped_key]
    if bare_id not in layered["entries"]:
        raise KeyError(bare_id)
    return layered["entries"][bare_id]


def resolve_asset_entry(
    asset_id: str,
    assets_dir: _PATH | None = None,
    *,
    assets_dirs: Iterable[_PATH | Mapping[str, object]] | None = None,
    search_root: _PATH | None = None,
    include_default: bool | None = None,
) -> dict:
    """Return an asset entry (supporting `<rootId>:<assetId>` and multi-root stacks) or raise KeyError."""
    return _resolve_layered_record(
        asset_id,
        assets_dir=assets_dir,
        assets_dirs=assets_dirs,
        search_root=search_root,
        include_default=include_default,
    )["entry"]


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
    assets_dirs: Iterable[_PATH | Mapping[str, object]] | None = None,
    search_root: _PATH | None = None,
    include_default: bool | None = None,
    tier: str | None = None,
    verify_sha256: bool = True,
    legacy_fallback: _PATH | None = None,
) -> Path:
    """Select the first matching role and optional tier, in catalog/root precedence order.

    Supports `<rootId>:<assetId>` scoped lookup and multi-root stacks via `assets_dirs`,
    `FOUNDRY_ASSETS_DIRS`, or `.foundry-assets.local.json`.
    An explicit legacy file may cover a missing catalog, entry, role or payload.
    Invalid catalogs, unsafe paths, read failures and corruption always surface.
    """
    if tier is not None and tier not in _TIERS:
        raise ValueError(f"Unknown asset tier {tier!r}")
    configs = _resolve_root_configs(
        assets_dirs,
        explicit_dir=assets_dir,
        search_root=search_root,
        include_default=include_default,
    )
    roots = [cfg["path"] for cfg in configs]
    try:
        record = _resolve_layered_record(
            asset_id,
            assets_dir=assets_dir,
            assets_dirs=assets_dirs,
            search_root=search_root,
            include_default=include_default,
        )
        entry = record["entry"]
        root = record["assetsDir"]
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
        for root in roots:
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
