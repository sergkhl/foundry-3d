"""Configuration, endpoint tiers, privacy zones, and ONNX provider guardrails."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class ComputeEndpoint(StrEnum):
    """Supported ComputeFabric execution endpoints (ADR 0003)."""

    LOCAL_ONLY = "local_only"
    VPS_SELF_HOSTED = "vps_self_hosted"
    CLOUD_GPU = "cloud_gpu"


class PrivacyZone(StrEnum):
    """Data residency and biometric privacy boundary."""

    LOCAL_ONLY = "local_only"
    VPS_SELF_HOSTED = "vps_self_hosted"
    CLOUD_GPU = "cloud_gpu"


class SensitivityLevel(StrEnum):
    """Request data sensitivity classification."""

    PUBLIC = "public"
    INTERNAL = "internal"
    BIOMETRIC_PRIVATE = "biometric_private"


FORBIDDEN_ONNX_PROVIDERS: frozenset[str] = frozenset({"CoreMLExecutionProvider"})
ALLOWED_LAM_ONNX_PROVIDERS: tuple[str, ...] = ("CPUExecutionProvider",)
BIOMETRIC_PRIVACY_ERROR_CODE = "biometric_private_requires_local_only"
SENSITIVITY_HEADER = "X-Foundry-Sensitivity"


def repo_root() -> Path:
    """Return the foundry-3d monorepo root directory."""
    return Path(__file__).resolve().parents[3]


def contracts_dir() -> Path:
    """Return the language-agnostic contracts directory."""
    env_override = (os.environ.get("COMPUTE_FABRIC_CONTRACTS_DIR") or "").strip()
    if env_override:
        return Path(env_override).expanduser()

    repo_contracts = repo_root() / "contracts"
    if repo_contracts.is_dir():
        return repo_contracts

    for candidate in (Path.cwd() / "contracts", Path("/app/contracts")):
        if candidate.is_dir():
            return candidate
    return repo_contracts


def validate_onnx_providers(
    providers: Sequence[str],
    *,
    cpu_only: bool = True,
) -> tuple[str, ...]:
    """Validate ONNX Runtime execution providers for optional user-supplied lam-int8.onnx.

    Explicitly forbids CoreMLExecutionProvider (ADR 0003: dynamic INT8 lam-int8
    degrades and spikes unified memory under Apple CoreML EP; always use SIMD CPU EP).
    When no model file is provided, ComputeFabric falls back to the built-in
    pure-NumPy DeterministicAudioA2F synthesizer.
    """
    normalized = tuple(str(provider).strip() for provider in providers if str(provider).strip())
    if not normalized:
        raise ValueError("At least one ONNX execution provider must be configured.")

    for provider in normalized:
        if provider in FORBIDDEN_ONNX_PROVIDERS or "coreml" in provider.lower():
            raise ValueError(
                f"ONNX provider {provider!r} is explicitly forbidden for lam-int8.onnx; "
                "use CPUExecutionProvider only."
            )
        if cpu_only and provider not in ALLOWED_LAM_ONNX_PROVIDERS:
            raise ValueError(
                f"Unsupported ONNX provider {provider!r} for Lane 1 SIMD CPU; "
                f"allowed providers: {ALLOWED_LAM_ONNX_PROVIDERS}."
            )
    return normalized


def _default_cache_dir() -> Path:
    return Path.home() / ".cache" / "foundry-3d" / "compute-fabric"


@dataclass(slots=True)
class ComputeFabricConfig:
    """Runtime configuration for the 3-tier ComputeFabric server."""

    endpoint: ComputeEndpoint = ComputeEndpoint.LOCAL_ONLY
    privacy_zone: PrivacyZone | None = None
    host: str = "127.0.0.1"
    port: int = 8790
    lam_model_path: Path | None = None
    lam_threads: int = 2
    max_lane1_mib: int = 400
    lane2_idle_evict_sec: float = 300.0
    allowed_onnx_providers: tuple[str, ...] = ("CPUExecutionProvider",)
    cache_dir: Path = field(default_factory=_default_cache_dir)
    r2_public_base_url: str = "https://media.example.com/projects/foundry-3d/avatars"

    def __post_init__(self) -> None:
        self.endpoint = ComputeEndpoint(self.endpoint)
        if self.privacy_zone is None:
            self.privacy_zone = PrivacyZone(self.endpoint.value)
        else:
            self.privacy_zone = PrivacyZone(self.privacy_zone)

        if (
            self.endpoint != ComputeEndpoint.LOCAL_ONLY
            and self.privacy_zone == PrivacyZone.LOCAL_ONLY
        ):
            raise ValueError(
                f"ComputeEndpoint {self.endpoint.value!r} cannot use privacy_zone='local_only'."
            )

        if not (1 <= int(self.port) <= 65535):
            raise ValueError(f"port must be in 1..65535, got {self.port!r}")
        self.port = int(self.port)

        if int(self.lam_threads) < 1:
            raise ValueError(f"lam_threads must be >= 1, got {self.lam_threads!r}")
        self.lam_threads = int(self.lam_threads)

        if int(self.max_lane1_mib) <= 0:
            raise ValueError(f"max_lane1_mib must be > 0, got {self.max_lane1_mib!r}")
        self.max_lane1_mib = int(self.max_lane1_mib)

        if float(self.lane2_idle_evict_sec) <= 0:
            raise ValueError(
                f"lane2_idle_evict_sec must be > 0, got {self.lane2_idle_evict_sec!r}"
            )
        self.lane2_idle_evict_sec = float(self.lane2_idle_evict_sec)

        self.allowed_onnx_providers = validate_onnx_providers(
            self.allowed_onnx_providers,
            cpu_only=True,
        )

        if self.lam_model_path is not None:
            self.lam_model_path = Path(self.lam_model_path)
        self.cache_dir = Path(self.cache_dir)
        self.r2_public_base_url = self.r2_public_base_url.rstrip("/")

    @property
    def biometric_private_allowed(self) -> bool:
        """Return True only when executing inside the local_only privacy zone."""
        return self.privacy_zone == PrivacyZone.LOCAL_ONLY

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        **overrides: Any,
    ) -> ComputeFabricConfig:
        """Build configuration from environment variables with optional overrides."""
        source = os.environ if env is None else env

        endpoint_raw = (
            (source.get("COMPUTE_ENDPOINT") or "").strip() or ComputeEndpoint.LOCAL_ONLY.value
        )
        privacy_raw = (source.get("COMPUTE_PRIVACY_ZONE") or "").strip()
        host_raw = (source.get("COMPUTE_FABRIC_HOST") or "").strip() or "127.0.0.1"
        port_raw = (source.get("COMPUTE_FABRIC_PORT") or "").strip() or "8790"
        providers_raw = (source.get("COMPUTE_ONNX_PROVIDERS") or "").strip()
        lam_path_raw = (source.get("LAM_MODEL_PATH") or "").strip()
        lam_threads_raw = (source.get("LAM_THREADS") or "").strip() or "2"
        max_lane1_raw = (source.get("MAX_LANE1_MIB") or "").strip() or "400"
        lane2_evict_raw = (source.get("LANE2_IDLE_EVICT_SEC") or "").strip() or "300.0"
        cache_dir_raw = (source.get("COMPUTE_FABRIC_CACHE_DIR") or "").strip()
        r2_base_raw = (
            (source.get("COMPUTE_FABRIC_R2_BASE_URL") or "").strip()
            or "https://media.example.com/projects/foundry-3d/avatars"
        )

        kwargs: dict[str, Any] = {
            "endpoint": ComputeEndpoint(endpoint_raw),
            "privacy_zone": PrivacyZone(privacy_raw) if privacy_raw else None,
            "host": host_raw,
            "port": int(port_raw),
            "lam_model_path": Path(lam_path_raw).expanduser() if lam_path_raw else None,
            "lam_threads": int(lam_threads_raw),
            "max_lane1_mib": int(max_lane1_raw),
            "lane2_idle_evict_sec": float(lane2_evict_raw),
            "allowed_onnx_providers": (
                tuple(p.strip() for p in providers_raw.split(",") if p.strip())
                if providers_raw
                else ("CPUExecutionProvider",)
            ),
            "cache_dir": (
                Path(cache_dir_raw).expanduser() if cache_dir_raw else _default_cache_dir()
            ),
            "r2_public_base_url": r2_base_raw,
        }
        kwargs.update(overrides)
        return cls(**kwargs)
