"""NumPy clip I/O and Blender motion tools for Foundry 3D humanoids."""

from .clip_npz import AvatarClip, load_clip_npz, retarget_clip_height, save_clip_npz, validate_clip
from .locomotion import LocomotionProfile, bake_locomotion_cycle, get_locomotion_profile
from .protagonist_clips import bake_protagonist_clip

__all__ = [
    "AvatarClip",
    "LocomotionProfile",
    "bake_locomotion_cycle",
    "bake_protagonist_clip",
    "get_locomotion_profile",
    "load_clip_npz",
    "retarget_clip_height",
    "save_clip_npz",
    "validate_clip",
]

__version__ = "0.1.0"
