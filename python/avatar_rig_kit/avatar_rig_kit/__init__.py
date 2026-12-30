"""Foundry 3D VRM-Core, ARKit-52 and wearable binding tools."""

from importlib import import_module
from typing import TYPE_CHECKING

from ._face3d import ARKIT_NAMES
from .asset_library import (
    DEFAULT_PUBLIC_ROOT_ID,
    LOCAL_ASSETS_CONFIG_FILENAME,
    CatalogValidationError,
    PrivacyBoundaryError,
    assert_public_asset_entry,
    assert_public_catalog,
    compute_sha256,
    is_private_asset_entry,
    load_asset_roots,
    load_catalog,
    load_layered_catalog,
    parse_scoped_asset_id,
    resolve_asset_entry,
    resolve_asset_file,
    resolve_foundry_assets_dir,
    resolve_foundry_assets_dirs,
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
from .scalp_cap_baker import (
    DEFAULT_MAX_GAP_M,
    DEFAULT_RADIAL_OFFSET_M,
    MAX_RADIAL_OFFSET_M,
    MIN_RADIAL_OFFSET_M,
    ScalpCapBakeResult,
    bake_scalp_cap_in_blender,
    count_overlapping_uv_triangles,
    extract_scalp_cap,
    verify_scalp_cap,
    write_scalp_cap_glb,
)
from .trait_basis import (
    ALL_SOCKETS,
    ASSET_ID,
    BODY_TRAITS,
    FACE_TRAITS,
    JOINTS,
    MODULAR_BODY_TRAITS,
    MODULAR_FACE_TRAITS,
    MODULAR_TRAIT_NAMES,
    SOCKETS,
    TRAIT_NAMES,
    Trait,
    TraitBasis,
    encode_trait_basis,
    read_trait_basis,
    write_trait_basis,
)
from .wearable_bvh_qa import SCULPT_CORNERS, check_bvh_intersections, check_wearable_fit

# Both modules use the shoulder evaluator. Eager imports here would load
# armpit_qa twice when it is executed as a module via python -m.
if TYPE_CHECKING:
    from .armpit_qa import (
        STANDARD_SHOULDER_POSES,
        audit_glb_head_normal,
        audit_glb_shoulder_armpit,
        audit_normal_map_detail,
        audit_shoulder_armpit_deformation,
        build_standard_pose_transforms,
        load_npz_clip_transforms,
        quat_xyzw_to_matrix,
    )
    from .garment_fitter import (
        DEFAULT_DELETE_MARGIN_M,
        DEFAULT_MIN_CLEARANCE_M,
        MAX_SKIN_INFLUENCES,
        build_delete_json,
        clamp_and_normalize_skin_weights,
        compute_delete_regions_from_coverage,
        fit_garment_in_blender_session,
        fit_garment_offline_numpy,
        fit_garment_to_base_blender,
        resolve_penetrations_bvh,
        transfer_skin_weights_nearest_face,
    )


def __getattr__(name):
    if name in __all__:
        for module in ("armpit_qa", "garment_fitter"):
            exports = vars(import_module(f".{module}", __name__))
            if name in exports:
                globals()[name] = exports[name]
                return exports[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))


__version__ = "0.1.0"

__all__ = [
    "ALL_SOCKETS",
    "ARKIT_NAMES",
    "ASSET_ID",
    "BODY_TRAITS",
    "CAGE_DTYPE",
    "CAGE_RECORD_BYTES",
    "CORE_54",
    "DEFAULT_DELETE_MARGIN_M",
    "DEFAULT_MAX_GAP_M",
    "DEFAULT_MIN_CLEARANCE_M",
    "DEFAULT_PUBLIC_ROOT_ID",
    "DEFAULT_RADIAL_OFFSET_M",
    "FACE_TRAITS",
    "JOINTS",
    "LOCAL_ASSETS_CONFIG_FILENAME",
    "MAX_RADIAL_OFFSET_M",
    "MAX_SKIN_INFLUENCES",
    "MIN_RADIAL_OFFSET_M",
    "MODULAR_BODY_TRAITS",
    "MODULAR_FACE_TRAITS",
    "MODULAR_TRAIT_NAMES",
    "SCULPT_CORNERS",
    "SOCKETS",
    "STANDARD_SHOULDER_POSES",
    "TRAIT_NAMES",
    "CageData",
    "CageProjector",
    "CatalogValidationError",
    "PrivacyBoundaryError",
    "ScalpCapBakeResult",
    "Trait",
    "TraitBasis",
    "assert_public_asset_entry",
    "assert_public_catalog",
    "audit_glb_head_normal",
    "audit_glb_shoulder_armpit",
    "audit_normal_map_detail",
    "audit_shoulder_armpit_deformation",
    "bake_cage",
    "bake_scalp_cap_in_blender",
    "build_delete_json",
    "build_standard_pose_transforms",
    "check_bvh_intersections",
    "check_wearable_fit",
    "clamp_and_normalize_skin_weights",
    "compute_delete_group",
    "compute_delete_regions_from_coverage",
    "compute_sha256",
    "count_overlapping_uv_triangles",
    "encode_linear_uastc_tint_mask",
    "encode_trait_basis",
    "extract_scalp_cap",
    "fit_garment_in_blender_session",
    "fit_garment_offline_numpy",
    "fit_garment_to_base_blender",
    "is_private_asset_entry",
    "load_asset_roots",
    "load_catalog",
    "load_layered_catalog",
    "load_npz_clip_transforms",
    "normalize_glb",
    "parse_scoped_asset_id",
    "quat_xyzw_to_matrix",
    "read_cage_bin",
    "read_trait_basis",
    "reproject_garment",
    "resolve_asset_entry",
    "resolve_asset_file",
    "resolve_foundry_assets_dir",
    "resolve_foundry_assets_dirs",
    "resolve_penetrations_bvh",
    "transfer_skin_weights_nearest_face",
    "verify_catalog",
    "verify_linear_uastc_tint_mask",
    "verify_scalp_cap",
    "verify_vrm_core_glb",
    "write_cage_bin",
    "write_scalp_cap_glb",
    "write_trait_basis",
]
