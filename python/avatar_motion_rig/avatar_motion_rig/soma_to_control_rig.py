"""Retarget flat-ground Kimodo SOMA motion to an editable ControlRig and AvatarClipNPZ v1.

Run in Blender with --python soma_to_control_rig.py -- --rig avatar.glb
--soma-npz input.npz --clip-name walk --extract-cycle --out-npz walk.npz.
The input is sampled in Y-up meters. Both SOMA-30 and SOMA-77 are supported.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avatar_motion_rig.locomotion import (
    LocomotionProfile,
    _bake_motion,
    _ease,
    _FootTrack,
    _plant_spans,
    _pose_arm,
    get_locomotion_profile,
)

if TYPE_CHECKING:
    from avatar_motion_rig.clip_npz import AvatarClip
    from avatar_motion_rig.control_rig import ControlRig

_SIDES = (("L", "Left"), ("R", "Right"))
_LIMBS = ("Leg", "Shin", "Foot", "ToeBase", "Arm", "ForeArm", "Hand")
_REQUIRED = ("Hips", "Spine1", "Spine2", "Neck1", "Head", *(s + p for _, s in _SIDES for p in _LIMBS))


def _standard_names(full: bool) -> tuple[str, ...]:
    """Kimodo exports can omit joint names. Order follows SOMA's native skeletons."""
    names = ["Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head"]
    if full:
        names.append("HeadEnd")
    names.extend(("Jaw", "LeftEye", "RightEye"))
    for _, side in _SIDES:
        names.extend(side + part for part in ("Shoulder", "Arm", "ForeArm", "Hand"))
        if full:
            for digit in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
                prefix = side + "Hand" + digit
                names.extend(prefix + str(i) for i in range(1, 4 if digit == "Thumb" else 5))
                names.append(prefix + "End")
        else:
            names.extend((side + "HandThumbEnd", side + "HandMiddleEnd"))
    for _, side in _SIDES:
        names.extend(side + part for part in ("Leg", "Shin", "Foot", "ToeBase"))
        if full:
            names.append(side + "ToeEnd")
    return tuple(names)


SOMA30 = _standard_names(False)
SOMA77 = _standard_names(True)


@dataclass
class SomaMotion:
    joints_yup: np.ndarray
    names: tuple[str, ...]
    fps: float
    foot_contacts: np.ndarray | None
    head_axes: np.ndarray | None = None


def load_soma_clip(
    npz_path: str | Path, bone_names_json: str | Path | None = None, *, sample: int = 0
) -> SomaMotion:
    """Resolve embedded names, a generation manifest, or the standard unnamed 30/77 order."""
    manifest = {}
    if bone_names_json is not None:
        manifest = json.loads(Path(bone_names_json).read_text(encoding="utf-8"))
    with np.load(npz_path, allow_pickle=False) as data:
        key = next((k for k in ("posed_joints", "pos") if k in data), None)
        if key is None:
            raise ValueError("Expected 'posed_joints' or 'pos' in SOMA archive")
        joints = np.asarray(data[key], dtype=np.float64)
        if joints.ndim == 3:
            joints = joints[None]
        if joints.ndim != 4 or joints.shape[-1] != 3 or joints.shape[1] < 2 or not 0 <= sample < len(joints):
            raise ValueError("Expected SOMA joints of shape (F, J, 3) or (N, F, J, 3) and a valid sample")
        batch, frames, count, _ = joints.shape
        joints = joints[sample]
        if not np.isfinite(joints).all():
            raise ValueError("Nonfinite SOMA positions")
        names = next((data[k] for k in ("bone_names", "names") if k in data), None)
        if names is None:
            names = manifest.get(f"bone_names_{count}", manifest.get("bone_names"))
        if names is None:
            names = {30: SOMA30, 77: SOMA77}.get(count)
        if names is None or np.shape(names) != (count,):
            raise ValueError(f"Could not resolve {count} SOMA bone names")
        names = tuple(np.asarray(names, dtype=str).tolist())
        if len(set(names)) != count:
            raise ValueError("Duplicate SOMA bone names")
        if missing := set(_REQUIRED).difference(names):
            raise ValueError("Missing SOMA joints: " + ", ".join(sorted(missing)))
        fps = float(data["fps"].item()) if "fps" in data else float(manifest.get("fps", 30.0))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("SOMA fps must be positive and finite")
        contacts = None
        if "foot_contacts" in data:
            flags = np.asarray(data["foot_contacts"])
            if flags.ndim == 2:
                flags = flags[None]
            if flags.shape not in ((batch, frames, 2), (batch, frames, 4)) or not np.isfinite(flags).all():
                raise ValueError("Expected two or four finite SOMA foot_contacts per frame")
            # Kimodo stores left ankle/toe followed by right ankle/toe.
            contacts = (flags[sample].reshape(frames, 2, -1) >= 0.5).any(axis=2)
        axes = None
        if "global_rot_mats" in data:
            rotations = data["global_rot_mats"]
            if rotations.ndim == 4:
                rotations = rotations[None]
            if rotations.shape != (batch, frames, count, 3, 3):
                raise ValueError("SOMA global_rot_mats must match the sampled joint layout")
            axes = rotations[sample, :, names.index("Head"), :, :2].astype(np.float64)
            if not np.isfinite(axes).all():
                raise ValueError("Nonfinite SOMA head orientation")
    return SomaMotion(joints, names, fps, contacts, axes)


def _infer_contacts(pos, idx, fps):
    """Detect a planted ankle or toe before changing the source playback speed."""
    marks = pos[:, [idx[side + part] for _, side in _SIDES for part in ("Foot", "ToeBase")]]
    floor = np.percentile(marks[:, :, 2], 5, axis=0)
    near = marks[:, :, 2] <= floor + 0.02
    speed = np.linalg.norm(np.gradient(marks, axis=0), axis=-1) * fps
    return (near & (speed < 0.20)).reshape(len(pos), 2, 2).any(axis=2)


def _cycle_window(joints, idx, contacts, fps, running):
    """Choose a full stride with similar joint positions, velocities and support feet."""
    length = len(joints)
    lo = max(4, round(fps * (0.4 if running else 0.65)))
    hi = min(length - 1, round(fps * (1.35 if running else 2.0)))
    if hi < lo:
        raise ValueError("SOMA window is too short to extract a full stride")
    local = joints[:, [idx[n] for n in _REQUIRED]].copy()
    local[:, :, :2] -= joints[:, idx["Hips"], None, :2]
    velocity = np.gradient(local, axis=0) * fps
    counts = np.vstack((np.zeros((1, 2), dtype=int), np.cumsum(contacts, axis=0)))
    best = None
    for step in range(lo, hi + 1):
        pose_gap = np.mean((local[step:] - local[:-step]) ** 2, axis=(1, 2))
        speed_gap = np.mean((velocity[step:] - velocity[:-step]) ** 2, axis=(1, 2))
        cost = pose_gap + 0.0025 * speed_gap
        cost[np.any(contacts[step:] != contacts[:-step], axis=1)] = np.inf
        # A full stride includes both support and swing for each foot.
        planted = counts[step:-1] - counts[: -step - 1]
        cost[np.any((planted == 0) | (planted == step), axis=1)] = np.inf
        i = int(cost.argmin())
        candidate = (float(cost[i]), i, i + step)
        if best is None or candidate < best:
            best = candidate
    if not np.isfinite(best[0]):
        raise ValueError("No full stride with matching contact phases in the SOMA window")
    return best[1:]


def _resample(motion, fps, trim_start_s, trim_end_s, duration_s, extract_cycle, running, loop):
    from avatar_motion_rig.control_rig import GLTF_TO_BLENDER

    idx = {n: i for i, n in enumerate(motion.names)}
    pos = motion.joints_yup @ GLTF_TO_BLENDER.T
    contacts = motion.foot_contacts
    first = round((trim_start_s or 0) * motion.fps)
    last = round(trim_end_s * motion.fps) if trim_end_s is not None else len(pos) - 1
    if not 0 <= first < last < len(pos):
        raise ValueError("Trim interval must contain at least two SOMA samples and stay within the clip")
    if contacts is None:
        contacts = _infer_contacts(pos, idx, motion.fps)
    if extract_cycle:
        flags = contacts[first : last + 1]
        i, j = _cycle_window(pos[first : last + 1], idx, flags, motion.fps, running)
        first, last = first + i, first + j
    duration = (last - first) / motion.fps if duration_s is None else duration_s
    if not math.isfinite(duration) or duration <= 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Expected positive, finite duration and fps")
    times = np.linspace(first, last, max(2, round(duration * fps) + 1))
    low = times.astype(int)

    def interpolate(a):
        return a[low] + (a[np.ceil(times).astype(int)] - a[low]) * (times - low)[:, None, None]

    pos = interpolate(pos)
    axes = None if motion.head_axes is None else GLTF_TO_BLENDER @ interpolate(motion.head_axes)
    contacts = contacts[np.rint(times).astype(int)]
    if loop:
        # Share a small seam correction between the two ends in joint space.
        # Keep the measured stride displacement in the separate ground track.
        gap = pos[-1] - pos[0]
        gap[:, :2] -= gap[idx["Hips"], :2].copy()
        count = min(len(pos) // 2, max(2, round(fps * 0.15)))
        w = np.linspace(1.0, 0.0, count) if count > 1 else np.ones(1)
        weights = _ease(w)[:, None, None] * 0.5
        correction = weights * gap
        pos[:count] += correction
        pos[-count:] -= correction[::-1]
        if axes is not None:
            turn = weights * (axes[-1] - axes[0])
            axes[:count] += turn
            axes[-count:] -= turn[::-1]
        contacts[-1] = contacts[0]
    return pos, idx, contacts, axes, (first, last)


def _unit(v, fallback):
    length = np.linalg.norm(v)
    return v / length if length > 1e-7 else np.array(fallback, dtype=float)


def _basis(up, left):
    """Right-handed frame with +X left, -Y forward, +Z up."""
    from mathutils import Matrix

    z = _unit(up, (0, 0, 1))
    y = _unit(np.cross(z, left), (0, 1, 0))
    x = _unit(np.cross(y, z), (1, 0, 0))
    return Matrix((x, y, np.cross(x, y))).transposed()


def _angles(mat, limit):
    return np.clip(np.degrees(mat.to_euler("XYZ")), -np.asarray(limit), limit)


def _spine(rig, j, height, rest, head_axes):
    from mathutils import Matrix

    across = j["LeftLeg"] - j["RightLeg"]
    shoulders = j["LeftArm"] - j["RightArm"]
    hips = _basis(j["Spine1"] - j["Hips"], across)
    spine = _basis(j["Spine2"] - j["Spine1"], across)
    chest = _basis(j["Neck1"] - j["Spine2"], shoulders)
    if head_axes is not None:
        # The rest neck slopes forward. Its chord alone would add a downward
        # nod to a level gaze. Rebuild an orthonormal frame after resampling.
        head = _basis(head_axes[:, 1], head_axes[:, 0])
    else:
        head = _basis(j["Head"] - j["Neck1"], shoulders)

    # Split measured rotations along the chain. Arm swing adds a small
    # counter-twist between the markers without moving the captured gaze.
    def arm_swing(side):
        return _unit(j[side + "ForeArm"] - j[side + "Arm"], (0, 0, -1))[1]

    drive = arm_swing("Left") - arm_swing("Right")

    def split(start, end, twist):
        a, b = start.to_quaternion(), end.to_quaternion()
        return a.slerp(b, 0.5).to_matrix() @ Matrix.Rotation(twist * drive, 3, "Z")

    middle = split(spine, chest, 0.045)
    neck = split(chest, head, -0.024)
    rig.set_cog((-rest.x, -rest.y, height - rest.z), _angles(hips, (45, 25, 35)))
    rig.set_spine(
        _angles(hips.transposed() @ spine, (35, 20, 25)),
        _angles(middle.transposed() @ chest, (40, 22, 35)),
        _angles(neck.transposed() @ head, (35, 22, 40)),
        spine1_euler_deg=_angles(spine.transposed() @ middle, (35, 20, 25)),
        neck_euler_deg=_angles(chest.transposed() @ neck, (35, 22, 40)),
    )


def _scale_and_align(pos, idx, rest, head_axes, leg_lengths):
    """Use segment lengths, independent of the amount of crouch in frame zero."""
    lengths = []
    for _, side in _SIDES:
        leg = pos[:, [idx[side + p] for p in ("Leg", "Shin", "Foot")]]
        lengths.append(np.linalg.norm(np.diff(leg, axis=1), axis=-1).sum(axis=1))
    target = [sum(pair) for pair in leg_lengths.values()]
    source = float(np.median(lengths))
    if source < 1e-5 or min(target) < 1e-5:
        raise ValueError("SOMA and target legs must have nonzero length")
    scale = float(np.mean(target)) / source
    across = pos[:, idx["LeftLeg"]] - pos[:, idx["RightLeg"]]
    yaw = math.atan2(*across[:, [1, 0]].mean(axis=0))
    c, s = math.cos(yaw), math.sin(yaw)
    pos[:, :, :2] -= pos[0, idx["Hips"], :2].copy()
    align = np.array(((c, s), (-s, c)))
    pos[:, :, :2] = pos[:, :, :2] @ align.T
    if head_axes is not None:
        head_axes[:, :2] = align @ head_axes[:, :2]
    pos *= scale
    # SOMA's pelvis origin can sit several cm above the upper leg joints.
    # Preserve bounce while matching the actual hip-to-ankle geometry.
    hips = pos[:, idx["Hips"]]
    legs = pos[:, [idx["LeftLeg"], idx["RightLeg"]], 2]
    ankles = pos[:, [idx["LeftFoot"], idx["RightFoot"]], 2]
    target_height = np.mean([rest[s + "Foot"][2] - rest[s + "UpperLeg"][2] for s in ("left", "right")])
    height = hips[:, 2] + np.median(legs.mean(axis=1) - hips[:, 2]) - np.percentile(ankles, 5)
    height += rest["hips"][2] + target_height
    return height, scale


def _foot_targets(ankle, toe, root_xy, grounded, rest_forward, loop):
    """Compute ground-plane IK marks, keeping a planted foot's pivot fixed in world space."""
    leg = toe - ankle
    yaw = np.arctan2(leg[:, 0], -leg[:, 1]) - math.atan2(rest_forward[0], -rest_forward[1])
    yaw = np.clip(np.degrees(np.arctan2(np.sin(yaw), np.cos(yaw))), -35.0, 35.0)
    a = ankle[:, 2] - np.percentile(ankle[:, 2], 5)
    t = toe[:, 2] - np.percentile(toe[:, 2], 5)
    gap = np.maximum(0.0, np.minimum(a, t))
    gap[grounded] = 0.0
    flat = (a < 0.012) & (t < 0.012)
    # A runner's toes pass behind the ankle in recovery. Preserve the sign
    # of forward travel through vertical instead of flipping yaw by 180 deg.
    forward = -leg[:, 1]
    pitch = np.degrees(np.arctan2(leg[:, 2], forward))
    neutral = np.median(pitch[flat]) if flat.any() else np.median(pitch[np.argsort(a + t)[:3]])
    flex = np.clip(neutral - pitch, -30, 125)
    yaw *= np.clip(forward / np.maximum(1e-6, np.linalg.norm(leg, axis=1)) * 2, 0, 1)
    # Contact rolls around the heel or ball. In flight pitch about the ankle.
    air = _ease(gap / 0.045)
    roll = np.clip(flex, -22, 42) * (1 - air)
    pitch = flex * air
    gap += air * (a - gap)
    # Filter the free ankle after resampling without lifting any planted key.
    pad = np.pad(gap[:-1] if loop else gap, 1, mode="wrap" if loop else "edge")
    smooth = np.convolve(pad, (0.2, 0.6, 0.2), mode="valid")
    gap[: len(smooth)] = np.where(grounded[: len(smooth)], 0.0, smooth)
    base = ankle[:, :2].copy()
    for span in _plant_spans(grounded, loop):
        pivot = span[np.argmin(np.abs(roll[span]))]
        stride = root_xy[-1] - root_xy[0]
        base[span] = base[pivot] + ((span < 0).astype(int) - int(pivot < 0))[:, None] * stride
        yaw[span] = yaw[pivot]
    local = np.column_stack((base - root_xy, gap))
    if loop:
        local[-1], yaw[-1], roll[-1], pitch[-1] = local[0], yaw[0], roll[0], pitch[0]
    return local, yaw, roll, pitch


def _knee_pole(start, joint, end, side, reach):
    """Blend nearly straight limbs toward a stable anatomical pole."""
    sign = 1 if side == "L" else -1
    default = np.array((0.15 * sign, -1.0, 0.0))
    axis = _unit(end - start, (0, 0, -1))
    bend = joint - start
    bend -= axis * (bend @ axis)
    measured = _unit(bend, default)
    weight = min(1.0, np.linalg.norm(bend) / (0.08 * reach))
    weight *= np.clip(measured @ default, 0, 1)
    direction = _unit((1 - weight) * default + weight * measured, default)
    return 0.5 * (start + end) + direction * reach * 1.4


def _fingers(rig, letter, side, j, finger_curl):
    from avatar_motion_rig.control_rig import HAND_SHAPES

    shape = HAND_SHAPES["relaxed"].copy()
    for digit in shape:
        if finger_curl is not None:
            shape[digit] = finger_curl
        prefix = side + "Hand" + digit.title()
        indices = (1, 2, 3) if digit == "thumb" else (2, 3, 4)
        joints = [j.get(prefix + str(n)) for n in indices]
        if all(point is not None for point in joints):
            x, y, z = joints
            ab, bc = y - x, z - y
            length = np.linalg.norm(ab) * np.linalg.norm(bc)
            if length > 1e-8:
                bend = np.degrees(np.arccos(np.clip(ab @ bc / length, -1, 1)))
                shape[digit] = max(finger_curl or 0, bend / (45 if digit == "thumb" else 85))
    rig.set_hand_shape(letter, shape)


def _arm_directions(j, side):
    """Discard absent, zero-filled or implausibly long marker segments."""
    upper, elbow, wrist = (j[side + p] for p in ("Arm", "ForeArm", "Hand"))
    shoulder = j.get(side + "Shoulder")
    middle = j.get(side + "HandMiddle1", j.get(side + "HandMiddleEnd"))

    def marker(a, b, limit):
        if a is not None and b is not None and 1e-5 < np.linalg.norm(b - a) < limit:
            return b - a

    return (
        _unit(elbow - upper, (0, 0, -1)),
        _unit(wrist - elbow, (0, 0, -1)),
        marker(shoulder, upper, 0.35),
        marker(wrist, middle, 0.28),
    )


def retarget_soma_to_control_rig(
    rig: ControlRig,
    soma_npz: str | Path,
    out_npz: str | Path,
    *,
    clip_name: str = "walk",
    bone_names_json: str | Path | None = None,
    sample: int = 0,
    fps: float | None = None,
    loop: bool = False,
    extract_cycle: bool = False,
    in_place: bool = True,
    include_root_motion: bool = True,
    frame_start: int = 1,
    trim_start_s: float | None = None,
    trim_end_s: float | None = None,
    duration_s: float | None = None,
    target_yaw_deg: float = 0.0,
    start_pos: tuple[float, float, float] = (0, 0, 0),
    finger_curl: float | None = None,
    backend_label: str = "kimodo-soma",
    arm_mode: str = "fk",
    profile: LocomotionProfile | str = "human",
) -> AvatarClip:
    """Drive a flat-ground SOMA sample with FK arms or explicit hand IK.

    extract_cycle selects a matching stride inside the optional trim window
    and implies loop. Without it the full window is used. Times are seconds,
    endpoints are inclusive, and the optional trajectory is in meters.
    """
    if arm_mode not in ("fk", "ik"):
        raise ValueError("arm_mode must be 'fk' or 'ik'")
    if isinstance(profile, str):
        profile = get_locomotion_profile(profile, "run" if clip_name == "run" else "walk")
    motion = load_soma_clip(soma_npz, bone_names_json, sample=sample)
    fps = motion.fps if fps is None else fps
    loop = loop or extract_cycle
    pos, idx, contacts, head_axes, window = _resample(
        motion, fps, trim_start_s, trim_end_s, duration_s, extract_cycle, clip_name == "run", loop
    )
    arm = rig.arm
    rest = {name: np.array(arm.data.bones[actual].head_local) for name, actual in rig.names.items()}
    height, scale = _scale_and_align(pos, idx, rest, head_axes, rig.leg_lengths)
    root_xy = pos[:, idx["Hips"], :2].copy()
    local = pos - pos[:, idx["Hips"], None]
    local[:, :, 2] += height[:, None]
    targets = {}
    for col, (letter, side) in enumerate(_SIDES):
        foot = rest[side.lower() + "Foot"]
        forward = rest[side.lower() + "Toes"] - foot
        offset, yaw, roll, pitch = _foot_targets(
            pos[:, idx[side + "Foot"]],
            pos[:, idx[side + "ToeBase"]],
            root_xy,
            contacts[:, col],
            forward,
            loop,
        )
        offset[:, :2] -= foot[:2]
        reach = sum(rig.leg_lengths[letter])
        leg = [idx[side + p] for p in ("Leg", "Shin", "Foot")]
        pole = np.array([_knee_pole(*row[leg], letter, reach) for row in local])
        pole -= arm.data.bones["CTRL_Pole_Knee_" + letter].head_local
        targets[letter] = _FootTrack(offset, yaw, roll, pitch, pole)

    yaw = math.radians(target_yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    ground = np.tile(np.asarray(start_pos, dtype=float), (len(pos), 1))
    ground[:, :2] += root_xy @ np.array(((c, s), (-s, c)))
    hip_rest = arm.data.bones[rig.names["hips"]].head_local

    def joints(i):
        return dict(zip(motion.names, local[i], strict=True))

    def pose_body(i):
        axes = head_axes[i] if head_axes is not None else None
        _spine(rig, joints(i), height[i], hip_rest, axes)

    def pose_arms(i):
        row = joints(i)
        for letter, side in _SIDES:
            upper, lower, shoulder, hand = _arm_directions(row, side)
            _pose_arm(rig, letter, upper, lower, profile, shoulder=shoulder, hand=hand, arm_mode=arm_mode)
            _fingers(rig, letter, side, row, finger_curl)

    metadata = {
        "author_tool": "avatar_motion_rig.soma_to_control_rig",
        "backend": backend_label,
        "preset": profile.preset,
        "source_motion": Path(soma_npz).name,
        "source_window": list(window),
        "source_fps": motion.fps,
        "soma_joints": len(motion.names),
        "contact_source": "inferred" if motion.foot_contacts is None else "soma",
        "scale_char": scale,
        "sample": sample,
        "extracted_cycle": extract_cycle,
    }
    return _bake_motion(
        rig,
        clip_name,
        out_npz,
        fps,
        frame_start,
        ground,
        contacts,
        targets,
        pose_body,
        pose_arms,
        loop=loop,
        yaw_deg=target_yaw_deg,
        arm_mode=arm_mode,
        preserve_gaze=head_axes is not None,
        in_place=in_place,
        include_root_motion=include_root_motion,
        meta=metadata,
    )


def retarget_soma_to_humanoid(
    *,
    soma_npz: str | Path,
    out_npz: str | Path,
    arm=None,
    rig_blend: str | Path | None = None,
    meta_out: str | Path | None = None,
    **options,
) -> AvatarClip:
    """Attach to a scene armature or load a single rig from a .glb or .blend file."""
    import bpy

    from avatar_motion_rig.control_rig import ControlRig, resolve_bones

    if (arm is None) == (rig_blend is None):
        raise ValueError("Supply exactly one armature or rig_blend path")
    if rig_blend is not None:
        path = Path(rig_blend).resolve()
        if path.suffix.lower() == ".blend":
            bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
            objects = bpy.context.scene.objects
        elif path.suffix.lower() in {".glb", ".gltf"}:
            before = set(bpy.context.scene.objects)
            bpy.ops.import_scene.gltf(filepath=str(path))
            objects = set(bpy.context.scene.objects) - before
        else:
            raise ValueError("Expected a .blend, .glb or .gltf humanoid")
        matches = [o for o in objects if o.type == "ARMATURE" and "hips" in resolve_bones(o)]
        if len(matches) != 1:
            raise ValueError(f"Expected one humanoid armature in {path}, found {len(matches)}")
        arm = matches[0]
    rig = ControlRig.attach(arm, auto_shoulder=False)
    clip = retarget_soma_to_control_rig(rig, soma_npz, out_npz, **options)
    if meta_out is not None:
        meta = {**clip.meta, "clip": clip.clip_name, "fps": clip.fps, "frames": len(clip.hips_pos)}
        target = Path(meta_out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(meta, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return clip


def main():
    parser = argparse.ArgumentParser(
        description="Retarget a SOMA-30 or SOMA-77 performance to AvatarClipNPZ v1."
    )
    parser.add_argument("--rig", "--rig-blend", dest="rig_blend", type=Path, required=True)
    parser.add_argument("--soma-npz", type=Path, required=True)
    parser.add_argument("--out-npz", type=Path, required=True)
    parser.add_argument("--clip-name", required=True)
    parser.add_argument("--bone-names-json", type=Path)
    parser.add_argument("--meta-out", type=Path)
    parser.add_argument("--arm-mode", choices=("fk", "ik"), default="fk")
    parser.add_argument("--profile", choices=("human", "mpfb", "scholar", "explorer"), default="human")
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--fps", type=float)
    parser.add_argument("--trim-start", dest="trim_start_s", type=float)
    parser.add_argument("--trim-end", dest="trim_end_s", type=float)
    parser.add_argument("--duration", dest="duration_s", type=float)
    parser.add_argument("--finger-curl", type=float)
    parser.add_argument("--target-yaw-deg", type=float, default=0.0)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--extract-cycle", action="store_true")
    parser.add_argument("--discard-root-motion", dest="include_root_motion", action="store_false")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    clip = retarget_soma_to_humanoid(**vars(args))
    print("SOMA_RETARGET_OK", clip.clip_name, len(clip.hips_pos), args.out_npz)


if __name__ == "__main__":
    main()
