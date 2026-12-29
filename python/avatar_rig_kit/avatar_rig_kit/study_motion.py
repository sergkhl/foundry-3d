"""Unified 11-clip upper-body study motion authorer shared by tutor bust bakers.

Authors looping 30 fps upper-body study motion (idle, talk, talk_ask, explain,
listen_think, nod, shake_no, think, shrug, surprised, wave) via Blender
ControlRig for both stylized and realistic tutor busts, plus shared shortest-arc
quaternion track sampling and error-bounded keyframe thinning.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from avatar_rig_kit._gltf import hierarchy
from avatar_rig_kit._portrait import blender_coords
from avatar_rig_kit._tooling import STUDY_CLIPS, require, unit

STYLIZED_MOTION_BONES: tuple[str, ...] = (
    "spine",
    "chest",
    "upperChest",
    "neck",
    "head",
    "leftShoulder",
    "rightShoulder",
    "leftUpperArm",
    "rightUpperArm",
)

REALISTIC_MOTION_BONES: tuple[str, ...] = (
    *STYLIZED_MOTION_BONES,
    "rightLowerArm",
    "rightHand",
)

# 30 fps stylized acting beats:
# (frame, nod, turn, lean, breath, lift, left_arm, right_arm) in degrees.
STYLIZED_BEATS: dict[str, tuple[int, list[tuple[float, ...]]]] = {
    "idle": (
        144,
        [
            (39, -1.1, 0.9, 0.8, 1.2, 1.1, 1, 0),
            (85, 0.9, -1.6, -0.7, -0.4, -0.5, 0, 1),
            (118, -0.4, -1, 0, 0.4, 0.3, 0.5, 1),
        ],
    ),
    "talk": (
        102,
        [
            (12, 3.1, -2, 1, -0.3, 0.4, 0, 4),
            (31, -2.4, 3, -1.5, 0.6, 1.3, 4, 1),
            (43, 2.3, 2, -0.9, 0.3, 0, 2, 0),
            (64, -1, -3, 1.4, 0.7, 0.5, 0, 6),
            (78, 3.2, -1.5, 0.6, -0.3, -0.3, 0, 1),
        ],
    ),
    "talk_ask": (
        88,
        [
            (13, 2, -2, 0.4, -0.4, 0, 1, 0),
            (28, -4, 4, 4, 0.7, 1.1, 2, 6),
            (52, -2, 5, 7, 0.9, 2.5, 2, 11),
            (69, 1, 2, 5, 0, 1.3, 1, 6),
        ],
    ),
    "explain": (
        120,
        [
            (16, -2, 7, -1, 1.1, 2, 11, 1),
            (40, 3, 5, 2, -0.1, 0.6, 6, 1),
            (66, -1, -6, 1, 0.6, 2.3, 0, 13),
            (86, 2, -4, -2, 0, 1.2, 0, 8),
            (103, -1, 1, 0, 0.7, 0, 0, 2),
        ],
    ),
    "listen_think": (
        132,
        [
            (26, 4, -3, 5, -0.8, 0.1, 2, 0),
            (58, 1, -4, 7, 0.6, 0.8, 2, 0),
            (91, 6, -2, 5, 0.2, 0, 0, 1),
            (106, 1, -1, 3, -0.2, 0, 0, 0),
        ],
    ),
    "nod": (
        38,
        [
            (6, -3, 0, -1, 0.6, 0.2, 0, 0),
            (14, 12, 0, -1, -1.1, -0.6, 1, 1),
            (23, -1, 0, 0, 0.4, 0.3, 0, 0),
            (29, 3, 0, 0, -0.2, 0, 0, 0),
        ],
    ),
    "shake_no": (
        51,
        [
            (9, 1, 13, -2, 0, 0.2, 0, 1),
            (21, 2, -12, 1, -0.3, 0.3, 1, 0),
            (32, 1, 8, -1, 0.3, 0.2, 0, 1),
            (41, 0, -3, 0, 0, 0, 0, 0),
        ],
    ),
    "think": (
        91,
        [
            (19, 1, 4, -3, 0.2, 1, 4, 0),
            (39, -6, 10, -7, 0.8, 1.5, 7, 0),
            (62, -4, 9, -6, 0.4, 1, 6, 1),
            (77, 2, 3, -2, -0.5, 0, 1, 0),
        ],
    ),
    "shrug": (
        54,
        [
            (9, 1, 1, 2, -0.4, -1, 1, 1),
            (19, -3, -3, 6, 1.2, 8, 8, 10),
            (31, -1, -3, 6, 0.6, 7, 8, 9),
            (44, 2, 0, 1, -0.3, -0.7, 1, 1),
        ],
    ),
    "surprised": (
        52,
        [
            (6, 2, 0, 1, -0.5, -0.5, 1, 1),
            (13, -10, -3, -4, 2, 5, 10, 8),
            (24, -6, -2, -3, 1.5, 3.5, 6, 6),
            (41, 1, 1, -1, -0.3, 0, 1, 0),
        ],
    ),
    "wave": (
        68,
        [
            (12, -2, -4, 3, 0.6, 3, 0, 12),
            (22, 1, -5, 5, 0.2, 4, 0, 24),
            (30, -1, -4, 6, 0.8, 3, 1, 14),
            (38, 1, -3, 5, 0.4, 4, 1, 23),
            (46, -2, -3, 3, 0.3, 2, 0, 13),
            (56, 2, 0, 1, -0.2, 1, 0, 3),
        ],
    ),
}

# 30 fps realistic studio beats:
# (frame, pitch, yaw, tilt, torso_bend, left_lift, right_lift, left_arm, right_arm[, wrist]).
REALISTIC_BEATS: dict[str, tuple[int, list[tuple[float, ...]]]] = {
    "idle": (
        138,
        [
            (29, -0.54, 0.51, 0.11, -0.35, 0.44, 0.55, 0.23, 0.11),
            (52, -0.36, 0.94, 0.25, -0.47, 0.73, 0.63, 0.30, 0.16),
            (78, 0.47, -0.18, -0.32, 0.06, 0.18, 0.11, 0.0, -0.09),
            (104, 0.58, -0.59, -0.10, 0.12, -0.12, -0.2, -0.14, -0.25),
        ],
    ),
    "talk": (
        91,
        [
            (11, 1.7, 1.8, -0.9, 0.54, 0.62, 0.35, 0.86, -0.32),
            (23, -0.93, 2.6, -0.56, -0.19, 0.24, 0.52, 0.22, 1.26),
            (39, 2.52, -0.72, 0.84, 0.43, 0.62, 1.18, 0.35, 1.73),
            (57, -0.4, -2.79, 1.08, -0.17, 0.32, 0.6, 0.22, 0.19),
            (72, 1.10, -0.66, 0.21, 0.28, 0.08, 0.14, 0.54, 0.13),
        ],
    ),
    "talk_ask": (
        81,
        [
            (14, 1.65, -2.54, -0.72, 0.47, 0.14, 0.52, 0.38, 1.15),
            (30, -3.36, 3.5, 2.35, -0.31, 1.32, 0.87, 2.35, 0.5),
            (44, -1.86, 4.5, 4.15, 0.93, 1.5, 0.62, 2.0, -0.14),
            (58, 1.12, 2.7, 2.98, 1.23, 0.5, 0.17, 0.34, -0.31),
        ],
    ),
    "explain": (
        111,
        [
            (13, -0.9, 2.6, -1.56, -0.24, 0.17, 0.66, 0.46, 1.45),
            (32, 1.62, -4.6, -0.25, 0.87, 0.95, 2.2, 1.22, 6.3),
            (43, 2.72, -6.85, 1.65, 0.43, 0.71, 2.35, 0.27, 5.7),
            (58, -0.5, -2.09, 1.24, -0.21, 1.14, 1.16, 3.18, 3.21),
            (74, 1.33, 4.78, 0.76, 0.62, 2.1, 0.16, 4.98, 0.28),
            (89, -0.48, 1.29, -0.41, -0.04, 0.82, 0.73, 0.88, 0.51),
        ],
    ),
    "listen_think": (
        119,
        [
            (25, 2.25, 3.95, 3.68, 0.84, -0.44, 0.83, -0.88, 1.15),
            (46, 3.92, 5.72, 4.63, 1.13, -0.36, 0.91, -0.38, 1.32),
            (61, 0.74, 4.64, 3.02, 1.37, 0.13, 0.64, -0.21, 0.65),
            (86, 1.3, 0.82, 1.48, 0.38, 0.24, 0.22, 0.26, 0.14),
        ],
    ),
    "nod": (
        53,
        [
            (7, -1.98, 0.04, 0.22, -0.13, 0.16, 0.14, 0.11, 0.16),
            (16, 9.63, -0.27, -0.47, 0.58, -0.16, -0.24, -0.29, -0.15),
            (26, -0.88, -0.15, -0.55, 0.03, 0.27, 0.34, 0.24, 0.29),
            (34, 3.38, 0.17, 0.16, 0.25, 0.05, -0.11, 0.14, -0.07),
        ],
    ),
    "shake_no": (
        59,
        [
            (9, -0.9, -9.47, -1.38, -0.22, 0.52, -0.17, 0.73, -0.43),
            (20, 0.14, 10.92, 0.98, -0.35, -0.17, 0.5, -0.21, 0.59),
            (32, -0.46, -7.8, -0.77, -0.21, 0.1, 0.34, 0.44, 0.51),
            (43, 0.31, 3.49, 0.48, 0.14, 0.46, 0.25, 0.39, 0.1),
        ],
    ),
    "think": (
        129,
        [
            (21, -0.82, -5.13, 0.94, -0.24, 0.34, 0.93, 0.49, 1.8),
            (43, -4.5, -9.98, 3.17, -1.17, -0.49, 2.24, -0.79, 4.51),
            (68, -3.97, -8.79, 4.35, -0.81, -0.72, 2.04, -1, 3.94),
            (86, 2.03, -3.1, 3.68, 0.34, 0.11, 1.31, 0.02, 2.88),
            (102, 1.44, 1.07, 0.38, 0.47, 0.41, 0.31, 0.52, 0.55),
        ],
    ),
    "shrug": (
        68,
        [
            (10, -0.58, 2.87, 1.72, -0.41, 0.31, 0.86, 0.89, 0.46),
            (20, 1.56, -1.4, -0.85, 0.94, 6.17, 7.19, 2.65, 3.47),
            (29, 0.62, -2.3, -1.45, 0.33, 5.78, 6.2, 2.46, 3.15),
            (42, -0.23, -0.37, -0.66, -0.19, 1.48, 1.74, 0.84, 0.65),
            (51, 0.87, 0.26, -0.36, 0.17, -0.26, -0.33, -0.32, -0.38),
        ],
    ),
    "surprised": (
        70,
        [
            (7, 1.06, -0.31, -0.72, 0.29, 0.14, 0.25, 0.16, 0.47),
            (14, -6.81, 1.28, 0.27, -2.48, 3.74, 3.2, 3.53, 3.91),
            (24, -4.26, 1.84, 1.62, -1.37, 2.41, 2.14, 2.47, 2.93),
            (39, 1.5, -0.88, 0.74, 0.68, 0.86, 0.53, 0.64, 0.72),
        ],
    ),
    "wave": (
        74,
        [
            (12, -1.84, -3.91, 2.28, -0.43, -0.46, 3.76, -0.54, 7.61, 0),
            (21, -0.86, -4.4, 3.33, 0.41, -0.82, 5.24, -1.2, 10.45, 24),
            (29, 1.07, -2.06, 3.81, 0.26, -0.46, 4.39, -0.83, 7.82, -27),
            (37, 0.16, -2.71, 2.3, -0.13, -0.73, 4.96, -0.58, 10.41, 23),
            (45, -0.23, -0.45, 2.0, -0.35, -0.12, 3.92, -0.08, 7.51, -16),
            (55, 1.13, 0.94, 0.52, 0.64, 0.34, 1.69, 0.33, 3.76, 6),
        ],
    ),
}


@dataclass(frozen=True, slots=True)
class StudyMotionProfile:
    name: str
    bones: tuple[str, ...]
    beats: Mapping[str, tuple[int, list[tuple[float, ...]]]]
    fps: int = 30
    close_lead_frames: int = 0
    zero_rest_loop: bool = False


PROFILES: dict[str, StudyMotionProfile] = {
    "stylized": StudyMotionProfile(
        name="stylized",
        bones=STYLIZED_MOTION_BONES,
        beats=STYLIZED_BEATS,
        fps=30,
        close_lead_frames=0,
        zero_rest_loop=False,
    ),
    "realistic": StudyMotionProfile(
        name="realistic",
        bones=REALISTIC_MOTION_BONES,
        beats=REALISTIC_BEATS,
        fps=30,
        close_lead_frames=3,
        zero_rest_loop=True,
    ),
}


def get_profile(name: str = "stylized") -> StudyMotionProfile:
    if name not in PROFILES:
        raise ValueError(f"Unknown study motion profile {name!r}; expected one of {sorted(PROFILES)}")
    return PROFILES[name]


def validate_study_beats(profile: str | StudyMotionProfile = "stylized") -> None:
    """Validate that a profile covers the exact 11 canonical study clips with ordered finite beats."""
    spec = get_profile(profile) if isinstance(profile, str) else profile
    require(tuple(spec.beats) == STUDY_CLIPS, f"{spec.name} study clips do not match STUDY_CLIPS")
    expected_cols = (8,) if spec.name == "stylized" else (9, 10)
    for clip in STUDY_CLIPS:
        duration, rows = spec.beats[clip]
        require(isinstance(duration, int) and duration > spec.close_lead_frames + 2, f"Bad duration on {clip}")
        require(len(rows) >= 2, f"Need at least 2 beats on {clip}")
        prev = 0
        for row in rows:
            require(len(row) in expected_cols, f"Unexpected beat width {len(row)} on {spec.name}/{clip}")
            require(all(math.isfinite(float(v)) for v in row), f"Non-finite beat value on {spec.name}/{clip}")
            frame = row[0]
            require(prev < frame < duration - spec.close_lead_frames, f"Out-of-order frame {frame} on {clip}")
            prev = frame


def key_study_beat(
    rig,
    row: Sequence[float],
    *,
    profile: str = "realistic",
    duration: int | None = None,
) -> None:
    """Apply one study-motion beat onto an attached ControlRig and insert staggered FK keys."""
    if profile == "stylized":
        frame, nod, turn, lean, breath, lift, left, right = row
        rig.set_spine(
            spine_euler_deg=(nod * 0.035 - breath * 0.16, lean * 0.035, turn * 0.07),
            spine1_euler_deg=(nod * 0.045 - breath * 0.33, lean * 0.055, turn * 0.10),
            chest_euler_deg=(nod * 0.06 - breath * 0.52, lean * 0.09, turn * 0.13),
            neck_euler_deg=(nod * 0.28 + breath * 0.38, lean * 0.31, turn * 0.31),
            head_euler_deg=(nod * 0.58 + breath * 0.48, lean * 0.51, turn * 0.39),
        )
        for side, sign, spread in (("L", 1, left), ("R", -1, right)):
            rig.set_arm_fk(
                side,
                upper_deg=(-3, sign * (66 - 0.65 * spread), -sign * (9 + 0.62 * spread)),
                lower_deg=(0, 0, -sign * 12),
                shoulder_deg=(0, sign * (6 - lift), -sign * 3),
            )
        groups = (
            ("CTRL_Spine_FK", "CTRL_Spine1_FK", "CTRL_Spine2_FK"),
            ("CTRL_Neck_FK", "CTRL_FK_Shoulder_L", "CTRL_FK_Shoulder_R"),
            ("CTRL_Head", "CTRL_FK_Arm_L"),
            ("CTRL_FK_Arm_R",),
        )
        for delay, controls in enumerate(groups):
            offset = delay if (duration is None or 0 < frame < duration) else 0
            rig.keyframe_group(frame, controls, offset=offset, interpolation=None)
        return

    if profile != "realistic":
        raise ValueError(f"Unknown study motion profile {profile!r}")

    frame, nod, yaw, roll, bend, l_lift, r_lift, l_arm, r_arm, *wave = row
    rig.set_spine(
        spine_euler_deg=(0.19 * bend, -0.03 * roll, 0.028 * yaw),
        spine1_euler_deg=(0.43 * bend, -0.049 * roll, 0.051 * yaw),
        chest_euler_deg=(0.38 * bend, -0.081 * roll, 0.101 * yaw),
        neck_euler_deg=(0.36 * nod, -0.29 * roll, 0.324 * yaw),
        head_euler_deg=(0.64 * nod, -0.55 * roll, 0.496 * yaw),
    )
    rig.keyframe_group(frame, ["CTRL_Spine_FK", "CTRL_Spine1_FK"], interpolation=None)
    rig.keyframe_group(frame, "CTRL_Spine2_FK", offset=1, interpolation=None)
    rig.keyframe_group(frame, "CTRL_Neck_FK", offset=2, interpolation=None)
    rig.keyframe_group(frame, "CTRL_Head", offset=3, interpolation=None)
    for side, sign, lift, sweep in (("L", 1, l_lift, l_arm), ("R", -1, r_lift, r_arm)):
        wrist = wave[0] if wave and side == "R" else 0.0
        raise_forearm = sweep * 5.5 if wave and side == "R" else 0.0
        rig.set_arm_fk(
            side,
            upper_deg=(0.17 * sweep, -sign * 0.71 * sweep, -sign * 0.58 * sweep),
            lower_deg=(0.07 * wrist, -sign * raise_forearm, -0.17 * raise_forearm),
            hand_deg=(0.52 * wrist, 0.31 * wrist, 0.78 * wrist),
            shoulder_deg=(-0.08 * lift, -sign * lift, -sign * 0.27 * sweep),
        )
        rig.keyframe_group(frame, "CTRL_FK_Shoulder_" + side, offset=1, interpolation=None)
        rig.keyframe_group(frame, "CTRL_FK_Arm_" + side, offset=2, interpolation=None)
        if side == "R":
            rig.keyframe_group(frame, ["CTRL_FK_ForeArm_R", "CTRL_FK_Hand_R"], offset=3, interpolation=None)


def attach_study_rig(
    parents: Mapping[str, str | None],
    positions: Mapping[str, np.ndarray],
    *,
    armature_name: str = "Study",
    object_name: str | None = None,
    tail_length: float = 0.04,
    plant_cog: float | None = None,
):
    """Build a Blender identity-roll armature from glTF world positions and attach ControlRig."""
    import bpy
    from avatar_motion_rig.control_rig import ControlRig

    bpy.ops.wm.read_factory_settings(use_empty=True)
    data = bpy.data.armatures.new(armature_name)
    arm = bpy.data.objects.new(object_name or armature_name, data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    # Parallel +Y display tails give FK controls a neutral Blender basis independent of bone roll.
    for name in parents:
        bone = data.edit_bones.new(name)
        head = blender_coords(positions[name])
        bone.head = head
        bone.tail = head + np.array([0.0, tail_length, 0.0])
    for name, parent in parents.items():
        if parent:
            data.edit_bones[name].parent = data.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    rig = ControlRig.attach(arm, auto_shoulder=False)
    if plant_cog is not None:
        rig.arm.pose.bones["CTRL_COG"]["plant"] = plant_cog
    return rig


def attach_study_rig_from_nodes(nodes: Sequence[dict]):
    """Build a Blender study ControlRig directly from glTF node definitions."""
    from avatar_motion_rig.clip_npz import CORE_BONES

    node_parents, world = hierarchy(nodes)
    parents: dict[str, str | None] = {}
    positions: dict[str, np.ndarray] = {}
    for i, node in enumerate(nodes):
        name = node["name"]
        if name in CORE_BONES:
            parent_idx = node_parents.get(i)
            parent_name = nodes[parent_idx]["name"] if parent_idx is not None else None
            parents[name] = parent_name if parent_name in CORE_BONES else None
            positions[name] = world[i, :3, 3]
    return attach_study_rig(
        parents, positions, armature_name="Study", tail_length=0.04, plant_cog=0.0
    )


def author_study_clips(
    rig,
    clips: Sequence[str] = STUDY_CLIPS,
    *,
    profile: str = "stylized",
) -> tuple[tuple[str, ...], dict[str, np.ndarray]]:
    """Author upper-body study clips on an attached ControlRig and sample wire quaternions."""
    import bpy
    from avatar_motion_rig.control_rig import _wire_rotations

    spec = get_profile(profile)
    validate_study_beats(spec)
    bpy.context.scene.render.fps = spec.fps
    selected = [rig.def_bones.index(name) for name in spec.bones]
    tracks: dict[str, np.ndarray] = {}
    rest_cols = 7 if spec.name == "stylized" else 9
    rest = (0.0,) * rest_cols

    for clip_name in clips:
        require(clip_name in spec.beats, f"Unknown study clip {clip_name!r}")
        if rig.arm.animation_data:
            rig.arm.animation_data.action = None
        duration, beats = spec.beats[clip_name]
        closing_frame = duration - spec.close_lead_frames
        for row in [(0, *rest), *beats, (closing_frame, *rest)]:
            key_study_beat(rig, row, profile=spec.name, duration=duration)
        rig.smooth_curves(cyclic=True)
        if spec.zero_rest_loop:
            frames = list(range(duration + 1))
            world, pose = rig._sample(frames)
            if not np.allclose(world, np.eye(4), atol=1e-6):
                raise ValueError("Unexpected ground travel on " + clip_name)
            value = _wire_rotations(rig, pose)[:, selected]
            value /= np.linalg.norm(value, axis=-1, keepdims=True)
            if np.max(abs(value[[0, -1], :, :3])) > 2e-5:
                raise ValueError("Loop does not settle to rest: " + clip_name)
            value[[0, -1]] = [0, 0, 0, 1]
            value[abs(value) < 1.0e-7] = 0.0
            tracks[clip_name] = value
        else:
            clip = rig.bake_to_clip_npz(
                clip_name, 0, duration, None, loop=True, include_root_motion=False
            )
            tracks[clip_name] = clip.rot_xyzw[:, [clip.bone_names.index(k) for k in spec.bones]]
    return spec.bones, tracks


def sample_rotation_track(times: np.ndarray, quats: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Evaluate a glTF LINEAR rotation sampler using shortest-arc slerp."""
    require(len(times) == len(quats) >= 2 and np.all(np.diff(times) > 0), "Invalid sampler times")
    require(np.allclose(np.linalg.norm(quats, axis=1), 1, atol=1e-5), "Non-unit rotation keys")
    hi = np.clip(times.searchsorted(samples), 1, len(times) - 1)
    a, b = quats[hi - 1].astype(float), quats[hi].astype(float)
    u = np.clip((samples - times[hi - 1]) / (times[hi] - times[hi - 1]), 0, 1)[:, None]
    dots = (a * b).sum(axis=1)
    b[dots < 0] *= -1
    theta = np.arccos(np.clip(np.abs(dots), 0, 1))[:, None]
    return unit(
        np.where(theta < 1e-5, a * (1 - u) + b * u, np.sin((1 - u) * theta) * a + np.sin(u * theta) * b)
    )


def thin_rotation_track(
    times: np.ndarray, rotations: np.ndarray, *, max_error_deg: float = 0.02
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce a 30 Hz quaternion stream within a bounded angular slerp tolerance."""
    keep = {0, len(times) - 1}
    spans = [(0, len(times) - 1)]
    q = rotations.astype(float)
    tol = math.radians(max_error_deg) / 2.0
    while spans:
        a, b = spans.pop()
        if b <= a + 1:
            continue
        t = ((times[a + 1 : b] - times[a]) / (times[b] - times[a]))[:, None]
        theta = math.acos(float(np.clip(q[a] @ q[b], -1, 1)))
        if theta < 1e-5:
            estimate = (1 - t) * q[a] + t * q[b]
        else:
            estimate = (np.sin((1 - t) * theta) * q[a] + np.sin(t * theta) * q[b]) / math.sin(theta)
        error = np.linalg.norm(q[a + 1 : b] - estimate, axis=1)
        if error.max() > tol:
            i = a + 1 + int(error.argmax())
            keep.add(i)
            spans.extend(((a, i), (i, b)))
    ids = sorted(keep)
    return times[ids], rotations[ids]


__all__ = [
    "PROFILES",
    "REALISTIC_BEATS",
    "REALISTIC_MOTION_BONES",
    "STUDY_CLIPS",
    "STYLIZED_BEATS",
    "STYLIZED_MOTION_BONES",
    "StudyMotionProfile",
    "attach_study_rig",
    "attach_study_rig_from_nodes",
    "author_study_clips",
    "get_profile",
    "key_study_beat",
    "sample_rotation_track",
    "thin_rotation_track",
    "validate_study_beats",
]
