"""NumPy clip I/O, gait timing, locomotion authoring, and QA for Foundry 3D humanoids."""

from .clip_npz import (
    AvatarClip,
    load_clip_npz,
    resample_clip,
    retarget_clip_height,
    sample_clip,
    save_clip_npz,
    validate_clip,
)
from .gait_timing import (
    GaitTimingSample,
    GaitTransitionSchedule,
    is_in_stance_window,
    progress_integral,
    smoothstep,
)
from .grounding import ground_stride
from .locomotion import (
    CANONICAL_GAITS,
    RUN_TARGET_HZ,
    WALK_TARGET_HZ,
    LocomotionProfile,
    bake_gait_transition,
    bake_locomotion_cycle,
    build_transition_schedule,
    get_locomotion_profile,
)
from .protagonist_clips import bake_protagonist_clip

__all__ = [
    "CANONICAL_GAITS",
    "RUN_TARGET_HZ",
    "WALK_TARGET_HZ",
    "AvatarClip",
    "GaitTimingSample",
    "GaitTransitionSchedule",
    "LocomotionProfile",
    "bake_gait_transition",
    "bake_locomotion_cycle",
    "bake_protagonist_clip",
    "build_transition_schedule",
    "get_locomotion_profile",
    "ground_stride",
    "is_in_stance_window",
    "load_clip_npz",
    "progress_integral",
    "resample_clip",
    "retarget_clip_height",
    "sample_clip",
    "save_clip_npz",
    "smoothstep",
    "validate_clip",
]

__version__ = "0.1.0"
