"""VRM-Core bind skeleton, portrait spring chains and Blender motion studies."""

from __future__ import annotations

import numpy as np
from avatar_rig_kit._portrait import require
from avatar_rig_kit.study_motion import (
    REALISTIC_BEATS as BEATS,
)
from avatar_rig_kit.study_motion import (
    REALISTIC_MOTION_BONES as MOTION_BONES,
)
from avatar_rig_kit.study_motion import (
    attach_study_rig,
    author_study_clips,
    key_study_beat,
)

from avatar_portrait_gnm._gnm_hair import DRAPE_PATHS, SPRINGS
from avatar_portrait_gnm._gnm_io import CLIPS, EYE_ANCHOR, Frame, cache, save


def skeleton(*, authoring=False):
    """Use limb controls for Blender IK without packing them into the bust skin."""
    from avatar_rig_kit import normalize_humanoid_rig as vrm

    core = vrm.BUST_CORE
    if authoring:
        core += vrm.VRM_LEG_NODES + ("leftToes", "rightToes")
    parents = {name: vrm.PARENTS.get(name) for name in core}
    eyes = Frame().world(cache("neutral")["joints"][2:])
    pos = {
        "root": [0.0, 0.0, 0.0],
        "hips": [0.0, 0.934, -0.016],
        "spine": [0.0, 1.080, -0.021],
        "chest": [0.0, 1.244, -0.019],
        "upperChest": [0.0, 1.352, -0.017],
        "neck": [0.0, 1.441, -0.012],
        "head": [0.0, 1.532, 0.018],
        "leftEye": eyes[0],
        "rightEye": eyes[1],
    }
    for side, sign in (("left", 1), ("right", -1)):
        for suffix, (x, y, z) in {
            "Shoulder": (0.038, 1.407, -0.008),
            "UpperArm": (0.166, 1.392, -0.008),
            "LowerArm": (0.436, 1.392, -0.008),
            "Hand": (0.680, 1.392, -0.008),
            "UpperLeg": (0.087, 0.926, -0.011),
            "LowerLeg": (0.087, 0.505, 0.008),
            "Foot": (0.087, 0.079, -0.015),
            "Toes": (0.087, 0.029, 0.126),
        }.items():
            pos[side + suffix] = [sign * x, y, z]
    pos = {k: np.asarray(value) for k, value in pos.items()}
    if authoring:
        return parents, pos

    for chain in SPRINGS:
        parent = "head"
        for name, point in zip(chain["joints"], DRAPE_PATHS[chain["name"]], strict=True):
            parents[name] = parent
            pos[name] = EYE_ANCHOR + point
            parent = name
    require(len(parents) <= 96, "Too many joints for the portrait skin")
    return parents, pos


def pivots_for_sockets(pivots):
    return {
        "Socket_HeadTop": EYE_ANCHOR + [0.0, 0.119, -0.071],
        "Socket_Forehead": EYE_ANCHOR + [0.0, 0.046, 0.027],
        "Socket_EyeBridge": EYE_ANCHOR + [0.0, 0.002, 0.026],
        "Socket_Chest": pivots["upperChest"] + [0.0, -0.026, 0.129],
        "Socket_Back": pivots["upperChest"] + [0.0, -0.01, -0.090],
        "Socket_Waist": pivots["hips"] + [0.0, 0.074, 0.087],
        "Socket_LeftHand": pivots["leftHand"] + [0.067, -0.014, 0.002],
        "Socket_RightHand": pivots["rightHand"] + [-0.067, -0.014, 0.002],
    }


def attach_controls():
    parents, pos = skeleton(authoring=True)
    return attach_study_rig(
        parents,
        pos,
        armature_name="Foundry T pose",
        object_name="Studio armature",
        tail_length=0.024,
    )


def key_study(rig, row):
    key_study_beat(rig, row, profile="realistic")


def motion():
    """Sample the actual constrained bones after offset, cyclic Bezier keys."""
    rig = attach_controls()
    names, tracks = author_study_clips(rig, CLIPS, profile="realistic")
    data = {"names": np.asarray(names)}
    for clip in CLIPS:
        value = tracks[clip]
        count = len(value) - 1
        data[clip] = value
        print(
            clip, count, np.round(np.rad2deg(2 * np.arcsin(np.linalg.norm(value[..., :3], axis=2).max(0))), 2)
        )
    save("clips", **data)


__all__ = [
    "BEATS",
    "MOTION_BONES",
    "attach_controls",
    "key_study",
    "motion",
    "pivots_for_sockets",
    "skeleton",
]
