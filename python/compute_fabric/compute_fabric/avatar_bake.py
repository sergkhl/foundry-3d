"""Deterministic CPU Avatar Finalize Bake service (POST /v1/avatar/bake).

Validates AvatarRecipe payloads against contracts/avatar-recipe.schema.json, computes
a canonical SHA-256 recipeHash, checks an immutable local/R2 cache, and dispatches a
configured deterministic bake runner (Blender + KTX2 pack backend).
"""

from __future__ import annotations

import hashlib
import json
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


class AvatarBakeUnavailableError(RuntimeError):
    """Raised when no real avatar bake backend is configured for a cache miss."""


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


class BakeRunner(Protocol):
    """Pluggable backend protocol for Blender + KTX2 deterministic avatar bakes."""

    def run(
        self,
        recipe: Mapping[str, Any],
        recipe_hash: str,
        tier: BakeTier,
        output_path: Path,
    ) -> Path: ...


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
        self.runner: BakeRunner | None = runner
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

            if self.runner is None:
                raise AvatarBakeUnavailableError(
                    "Avatar bake backend is not configured; provide an explicit BakeRunner implementation."
                )

            self.runner.run(validated_recipe, recipe_hash, typed_tier, artifact_path)
            if not artifact_path.is_file() or artifact_path.stat().st_size == 0:
                raise RuntimeError(
                    f"Configured BakeRunner did not produce a non-empty artifact at {artifact_path}"
                )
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
