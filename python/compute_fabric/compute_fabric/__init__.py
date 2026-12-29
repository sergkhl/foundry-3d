"""Foundry 3D ComputeFabric (local daemon :8790, optional lam-int8.onnx WS streamer with pure-NumPy DeterministicAudioA2F fallback, CPU avatar bake)."""

from compute_fabric.app import create_app
from compute_fabric.avatar_bake import (
    AvatarBakeResult,
    AvatarBakeService,
    AvatarBakeUnavailableError,
    AvatarBakeValidationError,
    compute_recipe_hash,
    validate_avatar_recipe,
)
from compute_fabric.config import (
    BIOMETRIC_PRIVACY_ERROR_CODE,
    FORBIDDEN_ONNX_PROVIDERS,
    ComputeEndpoint,
    ComputeFabricConfig,
    PrivacyZone,
    SensitivityLevel,
    validate_onnx_providers,
)
from compute_fabric.governor import (
    ComputeGovernor,
    Lane1CpuPool,
    Lane2ExclusiveMetal,
    LaneBudgetExceededError,
)
from compute_fabric.lam_streamer import (
    ARKIT52_CHANNELS,
    ARKIT_COUNT,
    FRAME_PACKET_BYTES,
    DeterministicAudioA2F,
    LamAudioStreamer,
    LamStreamSession,
    dequantize_arkit52,
    pack_frame,
    quantize_arkit52,
    unpack_frame,
)

__version__ = "0.1.0"

__all__ = [
    "ARKIT52_CHANNELS",
    "ARKIT_COUNT",
    "BIOMETRIC_PRIVACY_ERROR_CODE",
    "FORBIDDEN_ONNX_PROVIDERS",
    "FRAME_PACKET_BYTES",
    "AvatarBakeResult",
    "AvatarBakeService",
    "AvatarBakeUnavailableError",
    "AvatarBakeValidationError",
    "ComputeEndpoint",
    "ComputeFabricConfig",
    "ComputeGovernor",
    "DeterministicAudioA2F",
    "LamAudioStreamer",
    "LamStreamSession",
    "Lane1CpuPool",
    "Lane2ExclusiveMetal",
    "LaneBudgetExceededError",
    "PrivacyZone",
    "SensitivityLevel",
    "__version__",
    "compute_recipe_hash",
    "create_app",
    "dequantize_arkit52",
    "pack_frame",
    "quantize_arkit52",
    "unpack_frame",
    "validate_avatar_recipe",
    "validate_onnx_providers",
]
