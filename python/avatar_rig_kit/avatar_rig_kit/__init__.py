"""Foundry 3D VRM-Core, ARKit-52 and wearable binding tools."""

from ._face3d import ARKIT_NAMES
from .asset_library import (
    compute_sha256,
    load_catalog,
    resolve_asset_entry,
    resolve_asset_file,
    resolve_foundry_assets_dir,
    verify_catalog,
)
from .cage_baker import (
    CAGE_DTYPE,
    CAGE_RECORD_BYTES,
    CageData,
    CageProjector,
    bake_cage,
    compute_delete_group,
    encode_linear_uastc_tint_mask,
    read_cage_bin,
    reproject_garment,
    verify_linear_uastc_tint_mask,
    write_cage_bin,
)
from .normalize_humanoid_rig import CORE_54, normalize_glb, verify_vrm_core_glb
from .wearable_bvh_qa import SCULPT_CORNERS, check_bvh_intersections, check_wearable_fit

__version__ = "0.1.0"

__all__ = [
    "ARKIT_NAMES",
    "CAGE_DTYPE",
    "CAGE_RECORD_BYTES",
    "CORE_54",
    "SCULPT_CORNERS",
    "CageData",
    "CageProjector",
    "bake_cage",
    "check_bvh_intersections",
    "check_wearable_fit",
    "compute_delete_group",
    "compute_sha256",
    "encode_linear_uastc_tint_mask",
    "load_catalog",
    "normalize_glb",
    "read_cage_bin",
    "reproject_garment",
    "resolve_asset_entry",
    "resolve_asset_file",
    "resolve_foundry_assets_dir",
    "verify_catalog",
    "verify_linear_uastc_tint_mask",
    "verify_vrm_core_glb",
    "write_cage_bin",
]
