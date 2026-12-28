"""Deterministic CPU Avatar Finalize Bake service (POST /v1/avatar/bake).

Validates AvatarRecipe payloads against contracts/avatar-recipe.schema.json, computes
a canonical SHA-256 recipeHash, checks an immutable local/R2 cache, and dispatches a
pluggable deterministic bake runner (Blender/MPFB2 + KTX2 pack backend or local GLB stub).
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Protocol

from compute_fabric.config import contracts_dir

BakeTier = Literal["desktop", "mobile"]
VALID_BAKE_TIERS: frozenset[str] = frozenset({"desktop", "mobile"})


class AvatarBakeValidationError(ValueError):
    """Raised when an AvatarRecipe or bake request violates the canonical schema."""

    def __init__(self, message: str, errors: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.errors = errors or [{"message": message}]


@lru_cache(maxsize=1)
def load_avatar_recipe_schema() -> dict[str, Any]:
    """Load contracts/avatar-recipe.schema.json from the monorepo contracts folder."""
    schema_path = contracts_dir() / "avatar-recipe.schema.json"
    return json.loads(schema_path.read_text(encoding="utf-8"))


def validate_avatar_recipe(recipe: Any) -> dict[str, Any]:
    """Validate an AvatarRecipe object strictly against avatar-recipe.schema.json."""
    if not isinstance(recipe, Mapping):
        raise AvatarBakeValidationError(
            "AvatarRecipe must be a JSON object.",
            errors=[{"path": "$", "message": "Expected JSON object"}],
        )

    recipe_dict = dict(recipe)
    schema = load_avatar_recipe_schema()

    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:  # pragma: no cover - jsonschema is installed in workspace
        raise RuntimeError("jsonschema is required for AvatarRecipe validation") from exc

    validator = Draft202012Validator(schema)
    validation_errors = sorted(validator.iter_errors(recipe_dict), key=lambda e: list(e.path))
    if validation_errors:
        formatted = [
            {
                "path": ".".join(str(part) for part in err.path) or "$",
                "message": err.message,
            }
            for err in validation_errors
        ]
        raise AvatarBakeValidationError(
            f"AvatarRecipe failed schema validation ({len(formatted)} error(s)).",
            errors=formatted,
        )
    return recipe_dict


def compute_recipe_hash(recipe: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest for an AvatarRecipe (excluding bakedAsset)."""
    canonical_payload = {k: v for k, v in recipe.items() if k != "bakedAsset"}
    encoded = json.dumps(
        canonical_payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_minimal_deterministic_glb(
    recipe: Mapping[str, Any],
    recipe_hash: str,
    tier: BakeTier,
) -> bytes:
    """Build a minimal, deterministic, spec-valid glTF 2.0 binary (.glb) artifact."""
    gltf_doc = {
        "asset": {
            "version": "2.0",
            "generator": "foundry-3d/compute-fabric-avatar-bake",
        },
        "scene": 0,
        "scenes": [{"name": "AvatarBakeRoot", "nodes": [0]}],
        "nodes": [{"name": "root"}],
        "extras": {
            "recipeHash": recipe_hash,
            "tier": tier,
            "baseArchetype": recipe["baseArchetype"],
            "shaderMode": recipe["shaderMode"],
            "textureResolution": 1024 if tier == "desktop" else 512,
        },
    }
    json_bytes = json.dumps(
        gltf_doc,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    # Pad JSON chunk to 4-byte boundary with ASCII space (0x20) per glTF 2.0 spec.
    pad_len = (-len(json_bytes)) % 4
    json_chunk = json_bytes + (b" " * pad_len)

    total_length = 12 + 8 + len(json_chunk)
    header = struct.pack("<III", 0x46546C67, 2, total_length)  # magic='glTF', version=2
    chunk_header = struct.pack("<II", len(json_chunk), 0x4E4F534A)  # type='JSON'
    return header + chunk_header + json_chunk


class BakeRunner(Protocol):
    """Pluggable backend protocol for Blender/MPFB2 + KTX2 deterministic avatar bakes."""

    def run(
        self,
        recipe: Mapping[str, Any],
        recipe_hash: str,
        tier: BakeTier,
        output_path: Path,
    ) -> Path: ...


class DeterministicLocalBakeRunner:
    """Offline deterministic CPU bake runner producing a cached glTF 2.0 .glb artifact."""

    def run(
        self,
        recipe: Mapping[str, Any],
        recipe_hash: str,
        tier: BakeTier,
        output_path: Path,
    ) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        glb_bytes = build_minimal_deterministic_glb(recipe, recipe_hash, tier)
        tmp_path = output_path.with_suffix(".glb.tmp")
        tmp_path.write_bytes(glb_bytes)
        os.replace(tmp_path, output_path)
        return output_path


@dataclass(frozen=True, slots=True)
class AvatarBakeResult:
    """Result returned by POST /v1/avatar/bake."""

    recipe_hash: str
    cache_hit: bool
    glb_url: str
    tier: BakeTier
    elapsed_ms: float
    local_path: Path

    def to_response_dict(self) -> dict[str, Any]:
        return {
            "recipeHash": self.recipe_hash,
            "cacheHit": self.cache_hit,
            "glbUrl": self.glb_url,
            "tier": self.tier,
            "elapsedMs": round(self.elapsed_ms, 3),
        }


class AvatarBakeService:
    """Hash-keyed immutable cache and deterministic CPU bake dispatcher."""

    def __init__(
        self,
        *,
        cache_dir: Path,
        r2_public_base_url: str = "https://media.example.com/projects/foundry-3d/avatars",
        runner: BakeRunner | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.r2_public_base_url = r2_public_base_url.rstrip("/")
        self.runner: BakeRunner = runner or DeterministicLocalBakeRunner()
        self._lock = threading.Lock()
        self._bake_count = 0

    @property
    def bake_count(self) -> int:
        """Number of non-cached bake executions performed by this instance."""
        return self._bake_count

    def _artifact_path(self, recipe_hash: str, tier: BakeTier) -> Path:
        return self.cache_dir / "bakes" / tier / f"{recipe_hash}.glb"

    def _artifact_url(self, recipe_hash: str, tier: BakeTier) -> str:
        return f"{self.r2_public_base_url}/{tier}/{recipe_hash}.glb"

    def bake(
        self,
        recipe: Any,
        *,
        tier: str = "desktop",
    ) -> AvatarBakeResult:
        """Validate recipe, check immutable hash cache, and dispatch bake on miss."""
        t0 = time.perf_counter()

        if tier not in VALID_BAKE_TIERS:
            raise AvatarBakeValidationError(
                f"Invalid bake tier {tier!r}; expected one of {sorted(VALID_BAKE_TIERS)}.",
                errors=[{"path": "tier", "message": f"Unsupported tier: {tier!r}"}],
            )
        typed_tier: BakeTier = tier  # type: ignore[assignment]

        validated_recipe = validate_avatar_recipe(recipe)
        recipe_hash = compute_recipe_hash(validated_recipe)
        artifact_path = self._artifact_path(recipe_hash, typed_tier)
        glb_url = self._artifact_url(recipe_hash, typed_tier)

        with self._lock:
            if artifact_path.is_file() and artifact_path.stat().st_size > 0:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return AvatarBakeResult(
                    recipe_hash=recipe_hash,
                    cache_hit=True,
                    glb_url=glb_url,
                    tier=typed_tier,
                    elapsed_ms=elapsed_ms,
                    local_path=artifact_path,
                )

            self.runner.run(validated_recipe, recipe_hash, typed_tier, artifact_path)
            self._bake_count += 1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return AvatarBakeResult(
            recipe_hash=recipe_hash,
            cache_hit=False,
            glb_url=glb_url,
            tier=typed_tier,
            elapsed_ms=elapsed_ms,
            local_path=artifact_path,
        )
