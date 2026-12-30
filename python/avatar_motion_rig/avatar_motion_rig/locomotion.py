"""Flat-ground VRM-Core strides in Blender meters, -Y forward and +Z up.

Profiles and timing are usable without Blender. Both procedural motion and
SOMA use the same bind-aware arm solver, plant correction and control curves.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from .clip_npz import AvatarClip

_SIDES = (("L", "left", 1), ("R", "right", -1))


@dataclass(frozen=True)
class LocomotionProfile:
    """One stride (two steps), in meters, seconds and degrees.

    Defaults describe a human walk. Use get_locomotion_profile to select a
    different gait, then override individual controls as needed. The knee
    floor is an anatomical IK bound. The wire angle is relative to the bind.
    """

    preset: str = "human"
    mode: str = "walk"
    speed_mps: float = 1.85
    cycle_seconds: float = 26 / 30
    support_fraction: float = 0.60
    step_width_m: float = 0.16
    foot_yaw_deg: float = 4.0
    heel_deg: float = 11.0
    toe_deg: float = 44.0
    sway_m: float = 0.032
    lean_deg: float = 4.0
    pelvis_yaw_deg: float = 6.5
    arm_swing_deg: float = 23.0
    elbow_bend_deg: float = 29.0
    elbow_spread_deg: float = 17.0
    wrist_clearance_m: float = 0.29
    min_knee_flex_deg: float = 15.0


def get_locomotion_profile(preset="human", mode="walk", **overrides) -> LocomotionProfile:
    """Build a preset, optionally overriding individual fields such as speed_mps."""
    if mode not in ("walk", "run"):
        raise ValueError("mode must be 'walk' or 'run'")
    if preset not in ("scholar", "explorer", "human"):
        raise ValueError("Unknown locomotion preset: " + str(preset))
    run = mode == "run"
    profile = LocomotionProfile(preset=preset, mode=mode)
    if run:
        profile = replace(
            profile,
            speed_mps=5.0,
            cycle_seconds=16 / 30,
            support_fraction=0.325,
            step_width_m=0.13,
            foot_yaw_deg=2.0,
            heel_deg=-1.0,
            toe_deg=58.0,
            sway_m=0.016,
            lean_deg=13.0,
            pelvis_yaw_deg=8.0,
            arm_swing_deg=37.0,
            elbow_bend_deg=85.0,
        )
    if preset == "scholar":
        profile = replace(
            profile,
            speed_mps=4.85 if run else 1.81,
            step_width_m=0.125,
            arm_swing_deg=34.0 if run else 19.0,
            elbow_bend_deg=83.0 if run else 39.0,
            elbow_spread_deg=38.0,
            wrist_clearance_m=0.335,
        )
    elif preset == "explorer":
        profile = replace(profile, step_width_m=0.16 if run else 0.19, wrist_clearance_m=0.31)
    return replace(profile, **overrides)


class _FootTrack(NamedTuple):
    offset: np.ndarray
    yaw: np.ndarray
    roll: np.ndarray
    pitch: np.ndarray
    pole: np.ndarray


def _ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _clavicle_lift(upper):
    """Clavicle angle in degrees from a root-space humerus direction.

    A hanging arm depresses the acromion. Abduction and forward flexion
    recruit the shoulder girdle progressively. Extension during the back
    half of a stride should leave the shoulder low. Measure in Blender
    axes before solving the local humerus rotation to preserve the IK arc.
    """
    x, y, z = upper
    reach = math.hypot(x, min(y, 0.0))
    elevation = math.degrees(math.atan2(reach, -z))
    return -9.0 + 28.0 * _ease((elevation - 32.0) / 100.0)


def _pose_arm(
    rig,
    letter,
    upper,
    lower,
    profile=None,
    *,
    shoulder=None,
    hand=None,
    arm_mode="fk",
    palm_roll_deg=0.0,
    humerus_roll_deg=0.0,
    shrug_deg=None,
):
    """Fit root-space directions to the bind, with optional axial twist.

    A profile adds conservative clearance to captured or generic paths.
    For authored trajectories, preserve the supplied elbow and wrist arcs.
    """
    from mathutils import Matrix, Vector

    from .control_rig import _frame

    side, sign = ("left", 1) if letter == "L" else ("right", -1)
    bones = rig.arm.pose.bones
    chain = [bones[rig.names[side + p]] for p in ("Shoulder", "UpperArm", "LowerArm", "Hand")]
    clavicle, humerus, forearm, wrist = chain
    rest = [b.bone.head_local for b in chain]
    clav, arm, fore = (b - a for a, b in pairwise(rest))
    root = bones["CTRL_Root"].matrix.inverted()
    parent = clavicle.parent
    chest = (root @ parent.matrix @ parent.bone.matrix_local.inverted()).to_3x3()
    origin = root @ clavicle.head
    # Infer clavicle follow from the upper arm when a capture has no shoulder marker.
    upper, lower = Vector(upper).normalized(), Vector(lower).normalized()
    if shoulder is None:
        turn = sign * (0.15 * upper.y + 0.035)
        if shrug_deg is None:
            shrug_deg = _clavicle_lift(upper)
        lift = Matrix.Rotation(-sign * math.radians(shrug_deg), 3, "Y")
        shoulder = chest @ Matrix.Rotation(turn, 3, "Z") @ lift @ clav
    local_clav = clav.rotation_difference(chest.transposed() @ Vector(shoulder)).to_matrix()
    socket = origin + chest @ local_clav @ clav

    def spread(direction, minimum):
        x = min(0.9, max(sign * direction.x, minimum))
        yz = Vector((0, direction.y, direction.z))
        if yz.length < 1e-6:
            yz.z = -1
        return Vector((sign * x, 0, 0)) + yz.normalized() * math.sqrt(1 - x * x)

    if profile is not None:
        width = abs(rest[1].x - bones[rig.names["hips"]].bone.head_local.x)
        clearance = (width - sign * socket.x) / arm.length + 0.40
        upper = spread(upper, max(clearance, math.sin(math.radians(profile.elbow_spread_deg))))
        elbow = socket + arm.length * upper
        # Open the arc beside the hip. Let the arm cross inward in front of the chest.
        lead = -(elbow.y + fore.length * lower.y) / fore.length
        above_hip = elbow.z + fore.length * lower.z - (root @ bones[rig.names["hips"]].head).z
        crossing = _ease((lead - 1.2) / 0.85) * _ease((above_hip - 0.11) / 0.14)
        clearance = max(profile.wrist_clearance_m, width + 0.55 * fore.length) * (1 - crossing)
        lower = spread(lower, (clearance - sign * elbow.x) / fore.length)
        if upper.angle(lower) < math.radians(10):
            lower = Matrix.Rotation(-math.radians(10), 3, "X") @ upper
    if arm_mode == "ik":
        elbow = socket + arm.length * upper
        target = elbow + fore.length * lower
        pole = elbow + (elbow - (socket + target) / 2).normalized() * (arm.length + fore.length)
        rig.set_hand(letter, target, pole_offset=pole - bones["CTRL_Pole_Elbow_" + letter].bone.head_local)
        return

    # Keep the elbow hinge transverse to the sagittal swing. Using the noisy
    # forearm cross product here can spin the entire chain near full extension.
    upper_world = _frame(upper, (-1, 0, 0)) @ _frame(arm, (0, 0, -sign)).transposed()
    if humerus_roll_deg:
        upper_world = Matrix.Rotation(sign * math.radians(humerus_roll_deg), 3, upper) @ upper_world
    local_upper = (chest @ local_clav).transposed() @ upper_world
    local_lower = fore.rotation_difference(upper_world.transposed() @ lower).to_matrix()
    if palm_roll_deg:
        # Pronation is axial forearm rotation, leaving the wrist center fixed.
        local_lower @= Matrix.Rotation(math.radians(sign * palm_roll_deg), 3, fore)
    drag = Matrix.Rotation(math.radians(4 + 9 * upper.y), 3, "X") @ lower
    if hand is not None:
        # A fingertip marker includes curl. Avoid folding that motion into
        # the wrist a second time when the fingers are also tracked.
        measured = Vector(hand).normalized()
        drag = drag.slerp(measured, min(1.0, math.radians(11) / max(drag.angle(measured), 1e-6)), drag)
    local_hand = fore.rotation_difference((upper_world @ local_lower).transposed() @ drag).to_matrix()

    def angles(bone, control, delta):
        bind = bone.bone.matrix_local.to_3x3()
        rotation = bind.transposed() @ delta @ bind
        previous = bones[f"CTRL_FK_{control}_{letter}"].rotation_euler
        return tuple(map(math.degrees, rotation.to_euler("XYZ", previous)))

    rig.set_arm_fk(
        letter,
        angles(humerus, "Arm", local_upper),
        angles(forearm, "ForeArm", local_lower),
        angles(wrist, "Hand", local_hand),
        angles(clavicle, "Shoulder", local_clav),
    )


def _plant_spans(grounded, loop):
    """Contiguous support intervals. Negative indices refer to the previous stride."""
    edge = np.flatnonzero(np.diff(np.r_[False, grounded, False]))
    spans = [np.arange(i, j) for i, j in edge.reshape(-1, 2)]
    if loop and len(spans) > 1 and grounded[0] and grounded[-1]:
        spans[0] = np.r_[spans.pop() - len(grounded), spans[0]]
    return spans


def _plant_offsets(steps, support, loop):
    """Cancel sole motion within a plant, keeping its average ground mark."""
    offsets = np.zeros_like(steps)
    if not support.any():
        return offsets
    if support.all():
        # Fix double plants to the first sample. A changing lowest vertex
        # can leave a small integration residual. Remove it across a loop.
        drift = steps.cumsum(axis=0)
        return np.linspace(drift[0], drift[-1], len(drift)) - drift if loop else -drift
    for span in _plant_spans(support, loop):
        drift = np.cumsum(steps[span], axis=0)
        offsets[span] = drift.mean(axis=0) - drift
    # Carry the correction continuously through each swing and loop boundary.
    frames = np.arange(len(steps))
    for column in offsets.T:
        column[:] = np.interp(
            frames, frames[support], column[support], period=len(steps) - 1 if loop else None
        )
    return offsets


def _contact_step(previous, current):
    """World displacement of the same loaded vertex through a heel-to-toe roll."""
    vertex = np.maximum(previous[:, 2], current[:, 2]).argmin()
    return current[vertex, :2] - previous[vertex, :2]


def _fit_legs(rig, pose, targets, contacts, root_xy, loop, limit, drops, swing):
    """Settle the planted soles and knee motion together before keying.

    A boot can shear at the ball or inherit shin weights. Use the loaded
    geometry to correct horizontal drift and to reserve the vertical reach
    needed by the next key. Keep only one frame of skin in memory.
    """
    import bpy

    from .control_rig import _knee_pose, _vertical_drop

    letters = tuple(targets)
    bends = np.empty_like(swing)
    offsets = np.empty((*contacts.shape, 3))
    measured = np.empty_like(drops)
    for _ in range(6):
        previous = {}
        steps = {s: np.zeros_like(root_xy) for s in targets}
        for i, root in enumerate(root_xy):
            current, measured[i] = pose(i)
            for side, points in current.items():
                points[:, :2] += root
                if side in previous:
                    steps[side][i] = _contact_step(previous[side], points)
            previous = current
            if limit is not None:
                bpy.context.view_layer.update()
                for col, (_, side, _) in enumerate(_SIDES):
                    knee = _knee_pose(rig.arm, rig.names, side)
                    bends[i, col] = knee.flex_deg
                    offsets[i, col] = knee.hip_from_ankle

        peak = 0.0
        for col, (side, track) in enumerate(targets.items()):
            correction = _plant_offsets(steps[side], contacts[:, col], loop)
            track.offset[:, :2] += correction
            peak = max(peak, np.abs(correction).max())

        if limit is not None:
            required = _anticipate_extension(bends, limit, loop)
            adjust = required > bends + 0.01
            # Share both planted legs' extra reach through the pelvis.
            # In swing the ankle can rise without disturbing the stance leg.
            for i, col in np.argwhere(adjust & contacts):
                lengths = rig.leg_lengths[letters[col]]
                delta = _vertical_drop(lengths, offsets[i, col], required[i, col])
                drops[i] = max(drops[i], measured[i] + delta)
            swing[adjust & ~contacts] = required[adjust & ~contacts]
            if adjust.any():
                continue
        if peak < 1e-6:
            break


def _key_motion(rig, pose, pose_arms, first, period, fps, loop, arm_mode, preserve_gaze, sampled_fk):
    """Keep calibrated feet exact. Stagger the lighter upper-body control keys."""
    from .control_rig import _SPINE

    core = ["CTRL_Root", "CTRL_COG", "CTRL_Hips"]
    groups = {lag: [] for lag in range(4)}
    static = []
    for part, lag in (("spine", 0), ("chest", 1), ("upperChest", 2), ("neck", 2), ("head", 3)):
        (core if preserve_gaze else groups[lag]).append(_SPINE[part])
    for side, _, _ in _SIDES:
        core.extend(("CTRL_IK_Foot_" + side, "CTRL_Pole_Knee_" + side))
        if "CTRL_Fingers_" + side in rig.arm.pose.bones:
            core.append("CTRL_Fingers_" + side)
        if arm_mode == "fk":
            for part, lag in (("Shoulder", 1), ("Arm", 0), ("ForeArm", 1), ("Hand", 3)):
                groups[lag].append(f"CTRL_FK_{part}_{side}")
            static.append("CTRL_IK_Hand_" + side)
        else:
            core.extend(("CTRL_IK_Hand_" + side, "CTRL_Pole_Elbow_" + side))
    if sampled_fk:
        # Explicitly timed poses already contain the shoulder, elbow and wrist delays.
        core.extend(name for group in groups.values() for name in group)
        groups.clear()
    interval = max(1, round(fps / 15))
    for i in range(period + 1):
        pose(i)
        pose_arms(i)
        if i == 0:
            rig.keyframe_group(first, static, interpolation=None)
        rig.keyframe_group(first + i, core, interpolation=None)
        if loop and i == period:
            break
        for lag, group in groups.items():
            dest = i + round(lag * fps / 30)
            if loop:
                dest %= period
            elif i in (0, period):
                dest = i
            elif dest >= period:
                continue
            if dest % interval and dest != period:
                continue
            rig.keyframe_group(first + i, group, offset=dest - i, interpolation=None)
            if loop and dest == 0:
                rig.keyframe_group(first + period, group, interpolation=None)
    rig.smooth_curves(cyclic=loop)


def _anticipate_extension(flex, limit, loop):
    """Smallest increase in flexion keeping successive samples within limit.

    An extension must slow down before the next bend. Propagate that bound
    in both directions, including across a duplicated loop endpoint.
    """
    result = np.tile(flex[:-1], (3, 1)) if loop else flex.copy()
    for rows in (result, result[::-1]):
        for previous, current in pairwise(rows):
            np.maximum(current, previous - limit, out=current)
    if loop:
        result = result[len(flex) - 1 : 2 * len(flex) - 1]
    return result


def _bake_motion(
    rig,
    name,
    destination,
    fps,
    first,
    ground,
    contacts,
    targets,
    pose_body,
    pose_arms,
    *,
    loop=True,
    yaw_deg=0.0,
    arm_mode="fk",
    preserve_gaze=False,
    in_place=True,
    include_root_motion=True,
    meta=None,
    swing_flex=None,
    clearance=0.0002,
    min_flex_deg=15.0,
    max_knee_step_deg=13.5,
    sampled_fk=False,
):
    """Solve loaded feet before recording the editable performance and sampling the wire clip."""
    import bpy

    period = len(ground) - 1
    scene = bpy.context.scene
    scene.render.fps = max(1, round(fps))
    scene.render.fps_base = scene.render.fps / fps
    scene.frame_start, scene.frame_end = first, first + period
    rig.set_auto_shoulder(False)
    rig.arm.pose.bones["CTRL_COG"]["plant"] = 0.0

    letters = tuple(targets)
    drops = np.zeros(len(ground))
    swing = np.column_stack([swing_flex[s] for s in letters]) if swing_flex else np.zeros(contacts.shape)

    def pose(i):
        rig.set_root(ground[i], yaw_deg=yaw_deg)
        pose_body(i)
        for letter, (offset, yaw, roll, pitch, pole) in targets.items():
            rig.set_foot(
                letter, offset[i], yaw_deg=yaw[i], roll_deg=roll[i], pitch_deg=pitch[i], pole_offset=pole[i]
            )
        angles = {s: swing[i, j] for j, s in enumerate(letters) if not contacts[i, j]}
        # Allow for the slight initial bend of a normalized bind.
        drop = rig.soft_knee_cog_drop(min_flex_deg, swing_flex_deg=angles, min_drop_m=drops[i])
        return rig.ground_feet(*contacts[i], clearance_m=clearance), drop

    # Reserve angular travel for the pole and limit the per-key chord sag
    # during impact, even at rates below 30 fps.
    limit = {"walk": 9.5, "run": 16.5}.get(name)
    if limit is not None:
        limit = min(max_knee_step_deg, limit * 30 / fps)
    if rig._soles or limit is not None:
        turn = math.radians(yaw_deg)
        c, s = math.cos(turn), math.sin(turn)
        root_xy = ground[:, :2] @ np.array(((c, -s), (s, c)))
        _fit_legs(rig, pose, targets, contacts, root_xy, loop, limit, drops, swing)
    _key_motion(rig, pose, pose_arms, first, period, fps, loop, arm_mode, preserve_gaze, sampled_fk)
    scene.frame_set(first)
    metadata = {**(meta or {}), "arm_mode": arm_mode, "root_motion": bool(include_root_motion)}
    if limit is not None:
        stride = float(np.linalg.norm(ground[-1, :2] - ground[0, :2]))
        metadata["stride_m"] = stride
        metadata.setdefault("stride_speed_mps", stride * float(fps) / period)
    return rig.bake_to_clip_npz(
        name,
        first,
        first + period,
        destination,
        fps=fps,
        loop=loop,
        in_place=in_place,
        include_root_motion=include_root_motion,
        foot_contacts=contacts,
        meta=metadata,
    )


def _step(phase, stance, stride, lead, profile):
    """Return fore-aft position in root space, lift, rocker roll and free pitch."""
    run = profile.mode == "run"
    swing = np.clip((phase - stance) / (1 - stance), 0, 1)
    step = _ease(swing)
    if run:
        step += 5.5 * swing**2 * (1 - swing) ** 2 * (0.6 - swing)
    forward = lead + stride * (step - phase)
    lift = np.zeros_like(swing) if run else 0.086 * np.sin(np.pi * swing)
    heel = 1 - _ease(phase / (0.09 if run else 0.078)) + _ease((swing - 0.6) / 0.28)
    if run:
        # Reserve at least two intervals for transfer through ball and toe.
        push_span = min(stance, max(0.40 * stance, 2 / (len(phase) - 1)))
        push = _ease(1 + (phase - stance) / push_span)
    else:
        push = _ease((phase / stance - 0.72) / 0.33)
    push -= _ease((swing - 0.12) / 0.52)
    roll = profile.toe_deg * push - profile.heel_deg * heel
    pitch = (16 if run else 6) * np.sin(np.pi * swing) ** 2
    return forward, lift, roll, pitch, swing


def _stride_path(profile, fps):
    """Quantize both halves together. Phase zero is the left heel strike."""
    if not all(math.isfinite(v) and v > 0 for v in (fps, profile.speed_mps, profile.cycle_seconds)):
        raise ValueError("fps, speed_mps and cycle_seconds must be positive and finite")
    if not all(math.isfinite(v) for k, v in vars(profile).items() if k not in ("preset", "mode")):
        raise ValueError("Locomotion profile controls must be finite")
    if not 0 < profile.min_knee_flex_deg < 180:
        raise ValueError("min_knee_flex_deg must be between 0 and 180")
    run = profile.mode == "run"
    # Keep the two halves symmetric. Round up short run contacts so the
    # landing and push-off still have separate keys at lower sample rates.
    quantize = math.ceil if run else round
    period = 2 * quantize(fps * profile.cycle_seconds / 2)
    planted = quantize(period * profile.support_fraction)
    valid_stance = 2 <= planted < period / 2 if run else period / 2 < planted < period - 1
    if not valid_stance:
        raise ValueError("Invalid cadence or support_fraction for this gait")
    t = np.arange(period + 1) / period
    stride = period * profile.speed_mps / fps
    ground = np.column_stack((profile.sway_m * np.sin(math.tau * t), -stride * t, np.zeros_like(t)))
    ground[-1, 0] = 0
    return t, ground, (planted - 1) / period, stride


def _stride_targets(rig, profile, ground, stance, arc, flex=None, *, knee_out_m=0.055):
    """Mirror one boot arc by half a cycle and cancel lateral root motion."""
    forward, lift, roll, pitch = arc
    rest = rig.arm.data.bones
    hips = rest[rig.names["hips"]].head_local
    period = len(ground) - 1
    frames = np.arange(period + 1)
    targets, swing_flex = {}, {}
    contacts = np.empty((len(ground), 2), dtype=bool)
    for col, (letter, side, sign) in enumerate(_SIDES):
        key = (frames + col * (period // 2)) % period
        contacts[:, col] = key / period <= stance
        foot = rest[rig.names[side + "Foot"]].head_local
        track = sign * profile.step_width_m / 2 - ground[:, 0]
        offset = np.column_stack((track - foot.x, -forward[key] - foot.y, lift[key]))
        yaw = np.full_like(track, sign * profile.foot_yaw_deg)
        pole = np.column_stack(
            (track + knee_out_m * sign, -np.ones_like(track), np.full_like(track, hips.z * 0.5))
        )
        pole -= rest["CTRL_Pole_Knee_" + letter].head_local
        targets[letter] = _FootTrack(offset, yaw, roll[key], pitch[key], pole)
        if flex is not None:
            swing_flex[letter] = flex[key]
    return targets, contacts, swing_flex


def bake_locomotion_cycle(
    arm,
    mode="walk",
    profile: LocomotionProfile | str | None = None,
    destination: str | Path | None = None,
    *,
    fps=30.0,
    frame_start=1,
) -> AvatarClip:
    """Attach to a clean armature and bake one closed, +Z-traveling walk or run.

    The last sample repeats the first pose one stride farther forward. The
    lateral weight shift travels on root so hips stay in place per NPZ v1.
    """
    if not isinstance(profile, LocomotionProfile):
        profile = get_locomotion_profile("human" if profile is None else profile, mode)
    if profile.mode != mode or mode not in ("walk", "run"):
        raise ValueError("profile must match walk or run mode")
    t, ground, stance, stride = _stride_path(profile, fps)
    from .control_rig import ControlRig

    rig = ControlRig.attach(arm, auto_shoulder=False)
    rest = arm.data.bones
    hips = rest[rig.names["hips"]].head_local
    beat = np.cos(math.tau * t)
    shift = np.sin(math.tau * t)
    run = mode == "run"
    # Push-off extends behind the hip farther than the landing reaches ahead.
    lead = 0.5 * (stride * stance - 0.275) if run else 0.43 * stride * stance
    length = np.mean([sum(pair) for pair in rig.leg_lengths.values()])
    # Quaternion interpolation bows the leg below the line between planted
    # keys. Near toe-off a run also rotates about the ball of the foot,
    # shortening the effective curvature radius below the walk radius.
    radius = (2.7 if run else 3.0) * length
    margin = min(0.00945, (profile.speed_mps / fps) ** 2 / radius)
    forward, lift, roll, pitch, swing = _step(t, stance, stride, lead, profile)
    # In runs the reach solver derives the free ankle height from knee flexion.
    flex = None
    if run:
        flex = np.where(swing > 0, 36 + 67 * np.sin(np.pi * swing) + 2.5 * np.cos(np.pi * swing), 0)
    targets, contacts, swing_flex = _stride_targets(
        rig, profile, ground, stance, (forward, lift + margin, roll, pitch), flex
    )
    for letter, _, _ in _SIDES:
        rig.set_hand_shape(letter, "soft_clasp" if run else "relaxed")

    if run:
        height = length * (0.822 + 0.045 * np.sin(math.tau * (t - stance / 2)) ** 2)
    else:
        height = length * (0.98 - 0.085 * np.cos(math.tau * (t - 0.02)) ** 2)

    def pose_body(i):
        sway = shift[i]
        turn = profile.pelvis_yaw_deg * beat[i]
        tilt = (2.8 if run else 3.5) * sway
        lean = profile.lean_deg + (1.5 if run else 0.8) * math.sin(2 * math.tau * t[i])
        rig.set_cog((-hips.x, -hips.y, height[i] - length + margin), (0.35 * lean, -tilt, -turn))
        rig.set_spine(
            (0.22 * lean, 0.42 * tilt, 0.58 * turn),
            (0.2 * lean, 0.28 * tilt, 0.58 * turn),
            (-0.40 * lean, -0.12 * tilt, -0.42 * turn),
            spine1_euler_deg=(0.23 * lean, 0.45 * tilt, 0.60 * turn),
            neck_euler_deg=(-0.40 * lean, -0.08 * tilt, -0.32 * turn),
        )

    def segment(sign, angle, spread):
        a, b = math.radians(angle), math.radians(spread)
        return (sign * math.sin(b), math.sin(a) * math.cos(b), -math.cos(a) * math.cos(b))

    drive = np.cos(math.tau * (t + 1 / 6)) if run else beat

    def pose_arms(i):
        for letter, _, sign in _SIDES:
            pulse = sign * drive[i]
            back = (17 if run else 11) + profile.arm_swing_deg * pulse
            bend = profile.elbow_bend_deg - 12 * pulse

            upper = segment(sign, back, profile.elbow_spread_deg + 1.5 * (1 - pulse))
            lower = segment(sign, back - bend, 8 * pulse - 2 if run else 4 + 4 * pulse)
            _pose_arm(rig, letter, upper, lower, profile)

    return _bake_motion(
        rig,
        mode,
        destination,
        fps,
        frame_start,
        ground,
        contacts,
        targets,
        pose_body,
        pose_arms,
        swing_flex=swing_flex,
        clearance=0.0002 + margin,
        min_flex_deg=profile.min_knee_flex_deg,
        meta={
            "author_tool": "avatar_motion_rig.locomotion",
            "preset": profile.preset,
            "stride_speed_mps": float(profile.speed_mps),
        },
    )
