"""VRM-Core bind skeleton, portrait spring chains and Blender motion studies."""

from __future__ import annotations

import numpy as np

from avatar_rig_kit._gnm_hair import DRAPE_PATHS, SPRINGS
from avatar_rig_kit._gnm_io import CLIPS, EYE_ANCHOR, Frame, cache, save
from avatar_rig_kit._portrait import blender_coords, mix, require


def skeleton():
    """Retain the standard T-pose palette for retargeting a bust-only skin."""
    from avatar_rig_kit import normalize_humanoid_rig as vrm

    parents = {"root": None, **vrm.PARENTS}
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
        for k, finger in enumerate(vrm.FINGERS):
            for j, segment in enumerate(vrm._phalanges(finger)):
                length = [0.036, 0.081, 0.086, 0.080, 0.072][k]
                pos[side + finger + segment] = [
                    sign * (0.680 + length + 0.027 * j),
                    1.392 - 0.002 * j,
                    [0.037 + 0.013 * j, 0.023, 0.004, -0.015, -0.033][k] - 0.008,
                ]
    pos = {k: np.asarray(pos[k]) for k in parents}
    for cfg in vrm.TWIST_BONES:
        name, parent = cfg["name"], cfg["parent"]
        parents[name] = parent
        next_ = ("left" if parent.startswith("left") else "right") + (
            "Hand" if "Lower" in parent else "LowerArm"
        )
        pos[name] = mix(pos[parent], pos[next_], 0.54)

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
    import bpy
    from avatar_motion_rig.control_rig import ControlRig

    from avatar_rig_kit.normalize_humanoid_rig import BASE_CORE

    bpy.ops.wm.read_factory_settings(use_empty=True)
    data = bpy.data.armatures.new("Foundry T pose")
    arm = bpy.data.objects.new("Studio armature", data)
    bpy.context.scene.collection.objects.link(arm)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    parents, pos = skeleton()
    for name in BASE_CORE:
        b = data.edit_bones.new(name)
        p = blender_coords(pos[name])
        b.head = p
        b.tail = p + [0.0, 0.024, 0.0]
        if parents[name]:
            b.parent = data.edit_bones[parents[name]]
    bpy.ops.object.mode_set(mode="OBJECT")
    return ControlRig.attach(arm, auto_shoulder=False)


# Hand-timed poses in degrees at 30 fps. Each row is a beat, not a baked
# channel. The breathing/clavicle accents lead the neck and settle last.
# frame, pitch, yaw, tilt, torso bend, left/right lift, left/right arm, wrist.
BEATS = {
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

MOTION_BONES = (
    "spine",
    "chest",
    "upperChest",
    "neck",
    "head",
    "leftShoulder",
    "rightShoulder",
    "leftUpperArm",
    "rightUpperArm",
    "rightLowerArm",
    "rightHand",
)


def key_study(rig, row):
    frame, nod, yaw, roll, bend, l, r, a, b, *wave = row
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
    for s, sign, lift, sweep in (("L", 1, l, a), ("R", -1, r, b)):
        wrist = wave[0] if wave and s == "R" else 0.0
        raise_forearm = sweep * 5.5 if wave and s == "R" else 0.0
        rig.set_arm_fk(
            s,
            upper_deg=(0.17 * sweep, -sign * 0.71 * sweep, -sign * 0.58 * sweep),
            lower_deg=(0.07 * wrist, -sign * raise_forearm, -0.17 * raise_forearm),
            hand_deg=(0.52 * wrist, 0.31 * wrist, 0.78 * wrist),
            shoulder_deg=(-0.08 * lift, -sign * lift, -sign * 0.27 * sweep),
        )
        rig.keyframe_group(frame, "CTRL_FK_Shoulder_" + s, offset=1, interpolation=None)
        rig.keyframe_group(frame, "CTRL_FK_Arm_" + s, offset=2, interpolation=None)
        if s == "R":
            rig.keyframe_group(frame, ["CTRL_FK_ForeArm_R", "CTRL_FK_Hand_R"], offset=3, interpolation=None)


def motion():
    """Sample the actual constrained bones after offset, cyclic Bezier keys."""
    import bpy
    from avatar_motion_rig.control_rig import _wire_rotations

    rig = attach_controls()
    bpy.context.scene.render.fps = 30
    data = {"names": np.asarray(MOTION_BONES)}
    selected = [rig.def_bones.index(name) for name in MOTION_BONES]
    for clip in CLIPS:
        if rig.arm.animation_data:
            rig.arm.animation_data.action = None
        count, beats = BEATS[clip]
        for row in [(0, *([0.0] * 9)), *beats, (count - 3, *([0.0] * 9))]:
            key_study(rig, row)
        rig.smooth_curves(cyclic=True)
        frames = list(range(count + 1))
        world, pose = rig._sample(frames)
        if not np.allclose(world, np.eye(4), atol=1e-6):
            raise ValueError("Unexpected ground travel on " + clip)
        value = _wire_rotations(rig, pose)[:, selected]
        value /= np.linalg.norm(value, axis=-1, keepdims=True)
        if np.max(abs(value[[0, -1], :, :3])) > 2e-5:
            raise ValueError("Loop does not settle to rest: " + clip)
        value[[0, -1]] = [0, 0, 0, 1]
        value[abs(value) < 1.0e-7] = 0.0
        data[clip] = value
        print(
            clip, count, np.round(np.rad2deg(2 * np.arcsin(np.linalg.norm(value[..., :3], axis=2).max(0))), 2)
        )
    save("clips", **data)


# Use single-thread RDO. Parallel chunking can change the bytes of a KTX
# between bakes. Runtime dimensions are checked again after serialization.
