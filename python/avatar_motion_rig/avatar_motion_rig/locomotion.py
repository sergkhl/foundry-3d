"""Flat-ground VRM-Core locomotion authorer in Blender meters, -Y forward and +Z up.

Profiles, monotone key curves, and gait timing are usable without Blender.
Walk, run, and staggered walk <-> run transitions share one declarative
LocomotionProfile, one ControlRig authoring path, and shared arm/spine/leg solvers.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from .gait_timing import GaitTransitionSchedule, progress_integral, smoothstep

if TYPE_CHECKING:
    from .clip_npz import AvatarClip

_SIDES = (("L", "left", 1), ("R", "right", -1))

CANONICAL_GAITS = ("walk", "run")
WALK_TARGET_HZ = 30.0
RUN_TARGET_HZ = 60.0
DEFAULT_STANCE_WINDOW = (0.11, 0.245)


def _walk_rocker(rolls: tuple[float, ...]) -> tuple[tuple[float, float], ...]:
    """Join flat mid-stance to push-off and recovery on a normalized 26-key grid."""
    return (
        (0.0, -13.0),
        (1 / 26, -6.0),
        (2 / 26, 0.0),
        (7 / 26, 0.0),
        *((key / 26, roll) for key, roll in enumerate(rolls, start=8)),
        (20 / 26, 20.0),
        (21 / 26, 12.0),
        (22 / 26, 5.0),
        (23 / 26, -2.0),
        (24.5 / 26, -10.0),
        (1.0, -13.0),
    )


# Roll is the foot's angle to the ground. The trailing shin follows the
# rocker, keeping the ankle mobile through the second foot's touchdown.
_DEFAULT_WALK_ROLL_KEYS = _walk_rocker((0, 0, 2, 6, 13, 23, 35, 48, 53, 51, 43, 30))
_BOOT_WALK_ROLL_KEYS = _walk_rocker((0, 0, 2, 6, 13, 23, 34, 45, 50, 48, 41, 29))

# Run rocker in fractions of stance. Load through the heel, transfer over
# the whole sole and save the fast plantar flexion for the end of support.
_DEFAULT_RUN_ROLL_KEYS: tuple[tuple[float, float], ...] = (
    (-0.15, -13.0),
    (0.0, -13.5),
    (0.124, -1.0),
    (0.255, 0.0),
    (0.50, 0.0),
    (0.62, 2.5),
    (0.75, 11.0),
    (0.88, 29.0),
    (1.0, 42.0),
    (1.14, 55.0),
)

# (swing fraction, forward metres, pitch degrees). The recovering ankle
# stays behind the loaded foot through the weight transfer. Unfold the
# lower leg after the knee has passed the supporting thigh.
_DEFAULT_RUN_RECOVERY_KEYS: tuple[tuple[float, float, float], ...] = (
    (0.18, -0.505, 73.0),
    (0.26, -0.507, 84.0),
    (0.34, -0.448, 87.0),
    (0.43, -0.357, 81.0),
    (0.51, -0.268, 68.0),
    (0.60, -0.142, 50.0),
    (0.67, -0.056, 31.0),
    (0.75, 0.070, 11.0),
)
_SCHOLAR_RUN_RECOVERY_KEYS: tuple[tuple[float, float, float], ...] = (
    (0.18, -0.468, 73.0),
    (0.26, -0.467, 84.0),
    (0.34, -0.400, 87.0),
    (0.43, -0.319, 81.0),
    (0.51, -0.245, 68.0),
    (0.60, -0.167, 50.0),
    (0.67, -0.066, 31.0),
    (0.75, 0.052, 11.0),
)


@dataclass(frozen=True)
class LocomotionProfile:
    """Declarative stride profile (two steps) in meters, seconds, and degrees.

    Defaults describe a canonical human walk at 30 Hz. Use get_locomotion_profile
    to select a preset ('human', 'explorer', 'scholar') and mode ('walk', 'run'),
    then override individual controls as needed. Run profiles default to 60 Hz.
    """

    preset: str = "human"
    mode: str = "walk"
    speed_mps: float = 1.80
    cycle_seconds: float = 26.0 / 30.0
    default_fps: float = WALK_TARGET_HZ
    support_fraction: float = 15.0 / 26.0
    step_width_m: float = 0.156
    foot_yaw_deg: float = 4.0
    heel_deg: float = 13.0
    toe_deg: float = 48.0
    sway_m: float = 0.0275
    lean_deg: float = 6.1
    pelvis_yaw_deg: float = 15.0
    pelvis_tilt_deg: float = 3.6
    arm_swing_deg: float = 20.0
    elbow_bend_deg: float = 25.0
    elbow_spread_deg: float = 21.0
    wrist_clearance_m: float = 0.29
    min_knee_flex_deg: float = 9.0
    max_knee_step_deg: float = 8.7
    knee_out_m: float = 0.038
    lead_ratio: float = 0.394
    lead_m: float | None = None
    hip_drop_base: float = 0.002
    hip_drop_amp: float = 0.046
    recovery_scale: float = 1.0
    release_knee_deg: float = 36.0
    swing_knee_peak_deg: float = 62.0
    coat_clearance: bool = False
    stance_window: tuple[float, float] = DEFAULT_STANCE_WINDOW
    walk_roll_keys: tuple[tuple[float, float], ...] = _DEFAULT_WALK_ROLL_KEYS
    run_roll_keys: tuple[tuple[float, float], ...] = _DEFAULT_RUN_ROLL_KEYS
    run_recovery_keys: tuple[tuple[float, float, float], ...] = _DEFAULT_RUN_RECOVERY_KEYS
    pelvis_yaw_phase_rad: float = 0.0
    hip_drop_phase_rad: float = 0.125
    run_strike_delay_s: float = 0.0


def get_locomotion_profile(preset: str = "human", mode: str = "walk", **overrides) -> LocomotionProfile:
    """Build a declarative preset, optionally overriding individual fields."""
    if mode not in CANONICAL_GAITS:
        raise ValueError("mode must be 'walk' or 'run'")
    if preset not in ("scholar", "explorer", "human"):
        raise ValueError("Unknown locomotion preset: " + str(preset))
    run = mode == "run"
    profile = LocomotionProfile(preset=preset, mode=mode)
    # Register touchdown just before the common single-support window.
    # The released rigs cover their extra travel in three flight keys,
    # keeping both planted marks close throughout the handover.
    if run:
        profile = replace(
            profile,
            speed_mps=5.05,
            cycle_seconds=16.0 / 30.0,
            default_fps=RUN_TARGET_HZ,
            support_fraction=0.248,
            step_width_m=0.146,
            foot_yaw_deg=2.0,
            heel_deg=12.0,
            toe_deg=36.0,
            run_strike_delay_s=0.05,
            sway_m=0.0135,
            lean_deg=15.1,
            pelvis_yaw_deg=17.0,
            pelvis_yaw_phase_rad=-0.12,
            pelvis_tilt_deg=2.35,
            arm_swing_deg=40.0,
            elbow_bend_deg=85.0,
            elbow_spread_deg=18.0,
            min_knee_flex_deg=22.0,
            max_knee_step_deg=15.8,
            lead_m=0.275,
            hip_drop_base=0.022,
            hip_drop_amp=0.018,
            hip_drop_phase_rad=0.5,
            release_knee_deg=36.0,
            swing_knee_peak_deg=61.0,
        )
    if preset == "human" and run:
        # The general-purpose stride lands a key earlier and uses the
        # longer stance to roll farther onto the toes.
        profile = replace(
            profile,
            support_fraction=0.272,
            heel_deg=14.85,
            toe_deg=42.0,
            run_strike_delay_s=1.0 / 30.0,
            lead_m=0.299,
            recovery_scale=1.10,
        )
    elif preset == "explorer":
        profile = replace(
            profile,
            speed_mps=5.10 if run else 1.76,
            cycle_seconds=(15.0 if run else 26.0) / 30.0,
            wrist_clearance_m=0.31,
        )
    elif preset == "scholar":
        # Rotate out of the backswing sooner and keep the recovering calf
        # below the coat tails. Shorter steps keep the forward knee inside
        # the opening without driving the garment bones.
        profile = replace(
            profile,
            speed_mps=4.85 if run else 1.81,
            cycle_seconds=(16.0 if run else 22.0) / 30.0,
            step_width_m=0.130 if run else 0.128,
            elbow_spread_deg=38.5 if run else 41.5,
            wrist_clearance_m=0.335,
            sway_m=0.0135 if run else 0.025,
            pelvis_tilt_deg=1.85 if run else 2.35,
            pelvis_yaw_deg=15.0 if run else 13.0,
            pelvis_yaw_phase_rad=-0.10 if run else 0.0,
            lead_m=0.29 if run else None,
            heel_deg=15.0 if run else 13.0,
            hip_drop_base=0.020 if run else 0.002,
            hip_drop_amp=0.016 if run else 0.039,
            hip_drop_phase_rad=0.38 if run else 0.11,
            min_knee_flex_deg=19.0 if run else 9.6,
            release_knee_deg=32.0,
            swing_knee_peak_deg=51.0,
            run_recovery_keys=_SCHOLAR_RUN_RECOVERY_KEYS,
            coat_clearance=True,
        )
    return replace(profile, **overrides)


class _FootTrack(NamedTuple):
    offset: np.ndarray
    yaw: np.ndarray
    roll: np.ndarray
    pitch: np.ndarray
    pole: np.ndarray


def _mix(a, b, u):
    return a + (b - a) * u


def _ease(t):
    """Clamped cubic Hermite smoothstep, shared with gait_timing."""
    return smoothstep(t)


def _ease_integral(u):
    v = np.clip(u, 0.0, 1.0)
    return v**3 * (1.0 - 0.5 * v) + np.maximum(u - 1.0, 0.0)


def _eval_monotone_keys(frame: float, rows) -> np.ndarray:
    """Evaluate a monotone Fritsch-Carlson cubic Hermite table at one scalar frame."""
    values = np.asarray(rows, dtype=float)
    times, points = values[:, 0], values[:, 1:]
    secant = np.diff(points, axis=0) / np.diff(times)[:, None]
    slopes = np.zeros_like(points)
    a, b = secant[:-1], secant[1:]
    np.divide(2 * a * b, a + b, out=slopes[1:-1], where=a * b > 0)
    clamped = float(np.clip(frame, times[0], times[-1]))
    i = min(len(times) - 2, max(0, int(np.searchsorted(times, clamped, side="right")) - 1))
    span = times[i + 1] - times[i]
    u = (clamped - times[i]) / span
    return (
        points[i]
        + u * u * (3 - 2 * u) * (points[i + 1] - points[i])
        + span * u * (1 - u) * ((1 - u) * slopes[i] - u * slopes[i + 1])
    )


def _eval_monotone_array(times: np.ndarray, rows) -> np.ndarray:
    """Vectorized Fritsch-Carlson cubic Hermite evaluation across an array of query times."""
    values = np.asarray(rows, dtype=float)
    knots, points = values[:, 0], values[:, 1:]
    secant = np.diff(points, axis=0) / np.diff(knots)[:, None]
    slopes = np.zeros_like(points)
    a, b = secant[:-1], secant[1:]
    np.divide(2 * a * b, a + b, out=slopes[1:-1], where=a * b > 0)
    q = np.clip(np.asarray(times, dtype=float), knots[0], knots[-1])
    idx = np.clip(np.searchsorted(knots, q, side="right") - 1, 0, len(knots) - 2)
    span = knots[idx + 1] - knots[idx]
    u = ((q - knots[idx]) / span)[:, None]
    out = (
        points[idx]
        + u * u * (3.0 - 2.0 * u) * (points[idx + 1] - points[idx])
        + span[:, None] * u * (1.0 - u) * ((1.0 - u) * slopes[idx] - u * slopes[idx + 1])
    )
    return out.T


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


def _pose_authored_arm(rig, letter, swing, spread, bend, inward, *, roll=0.0, drag=0.0, shrug=0.0):
    """Swing forward from vertical, then flex in a plane angled toward the ribs."""
    from mathutils import Vector

    sign = 1 if letter == "L" else -1
    a, b, c, d = map(math.radians, (swing, spread, bend, inward))
    down = Vector((0, -math.sin(a), -math.cos(a)))
    forward = Vector((0, -math.cos(a), math.sin(a)))
    out = Vector((sign, 0, 0))
    upper = math.cos(b) * down + math.sin(b) * out
    inward_axis = math.sin(b) * down - math.cos(b) * out
    tangent = math.cos(d) * forward + math.sin(d) * inward_axis

    def direction(angle):
        return math.cos(angle) * upper + math.sin(angle) * tangent

    # Share internal rotation across the two links, leading with the
    # shoulder as the arm rises. Let the hanging hand settle toward the thigh.
    twist = (0.55 + 0.13 * _ease((swing - 32.0) / 52.0)) * inward
    forearm = direction(c)
    hand = direction(c - math.radians(drag)) - out * (0.14 * _ease((-forearm.z - 0.68) / 0.29))
    _pose_arm(
        rig,
        letter,
        upper,
        forearm,
        hand=hand,
        shrug_deg=_clavicle_lift(upper) + shrug * (1.0 - 0.84 * _ease((swing - 56.0) / 46.0)),
        humerus_roll_deg=twist,
        palm_roll_deg=roll - 0.65 * twist,
    )


def _clear_coat_forearms(rig, phase: float, upper_weight: float) -> None:
    """Turn forearm controllers slightly outward on backstroke to clear layered coat sleeves."""
    import bpy
    from mathutils import Matrix, Vector

    bones = rig.arm.pose.bones
    bpy.context.view_layer.update()
    for letter, side, sign in _SIDES:
        backstroke = float(smoothstep((sign * math.cos(phase) + 0.48) / 0.98))
        extra = 4.0 * upper_weight * (1.0 - upper_weight)
        angle = backstroke * (_mix(4.3, 7.8, upper_weight) + 4.2 * extra)
        if angle <= 0.0:
            continue
        forearm = bones[rig.names[side + "LowerArm"]]
        wrist = bones[rig.names[side + "Hand"]]
        axis = (wrist.head - forearm.head).cross(Vector((sign, 0, 0))).normalized()
        local = forearm.matrix.to_3x3().transposed() @ axis
        turn = Matrix.Rotation(math.radians(angle), 3, local)
        control = bones["CTRL_FK_ForeArm_" + letter]
        previous = control.rotation_euler.copy()
        control.rotation_euler = (previous.to_matrix() @ turn).to_euler("XYZ", previous)
    rig.arm.update_tag()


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


def _reconcile_cyclic_euler(rig, controls):
    """Keep cyclic Euler FK tracks on one sheet so endpoints match even near gimbal lock."""
    from mathutils import Euler

    for name in controls:
        if not name.startswith("CTRL_FK_"):
            continue
        pb = rig.arm.pose.bones.get(name)
        if pb is None or pb.rotation_mode != "XYZ":
            continue
        path = pb.path_from_id("rotation_euler")
        curves = sorted(
            (c for c in rig._curves((name,)) if c.data_path == path),
            key=lambda c: c.array_index,
        )
        if len(curves) != 3 or len(curves[0].keyframe_points) < 2:
            continue
        starts = [c.keyframe_points[0].co.y for c in curves]
        ends = [c.keyframe_points[-1].co.y for c in curves]
        if max(abs(e - s) for s, e in zip(starts, ends, strict=True)) < 1e-4:
            continue
        # Rebuild keys on the canonical |y| <= pi/2 sheet, continuous in 2*pi wraps.
        n_keys = len(curves[0].keyframe_points)
        prev = None
        for idx in range(n_keys):
            raw = Euler(tuple(c.keyframe_points[idx].co.y for c in curves), "XYZ")
            canon = raw.to_matrix().to_euler("XYZ")
            vals = list(canon)
            if prev is not None:
                for axis in (0, 2):
                    while vals[axis] - prev[axis] > math.pi:
                        vals[axis] -= math.tau
                    while vals[axis] - prev[axis] < -math.pi:
                        vals[axis] += math.tau
            prev = vals
            for axis, curve in enumerate(curves):
                curve.keyframe_points[idx].co.y = vals[axis]
        # Snap closing endpoint to opening endpoint modulo 2*pi (exact closure for cyclic swings).
        for curve in curves:
            curve.keyframe_points[-1].co.y = curve.keyframe_points[0].co.y
            curve.update()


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
    if loop and period > 0:
        # Prime Euler continuity from the closing predecessor so i == 0 and
        # i == period select the identical Euler branch even on rolled binds.
        pose(period - 1)
        pose_arms(period - 1)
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
    if loop:
        _reconcile_cyclic_euler(rig, core)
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


def _validate_profile(profile: LocomotionProfile, fps: float) -> None:
    if not all(math.isfinite(v) and v > 0 for v in (fps, profile.speed_mps, profile.cycle_seconds)):
        raise ValueError("fps, speed_mps and cycle_seconds must be positive and finite")
    scalar_fields = (
        "default_fps",
        "support_fraction",
        "step_width_m",
        "foot_yaw_deg",
        "heel_deg",
        "toe_deg",
        "sway_m",
        "lean_deg",
        "pelvis_yaw_deg",
        "pelvis_yaw_phase_rad",
        "pelvis_tilt_deg",
        "arm_swing_deg",
        "elbow_bend_deg",
        "elbow_spread_deg",
        "wrist_clearance_m",
        "min_knee_flex_deg",
        "max_knee_step_deg",
        "knee_out_m",
        "lead_ratio",
        "run_strike_delay_s",
        "hip_drop_base",
        "hip_drop_amp",
        "hip_drop_phase_rad",
        "recovery_scale",
        "release_knee_deg",
        "swing_knee_peak_deg",
    )
    if not all(math.isfinite(getattr(profile, k)) for k in scalar_fields):
        raise ValueError("Locomotion profile controls must be finite")
    if profile.lead_m is not None and not math.isfinite(profile.lead_m):
        raise ValueError("Locomotion profile lead_m must be finite")
    if not 0 <= profile.run_strike_delay_s < 0.5 * profile.cycle_seconds:
        raise ValueError("Run strike delay must be shorter than one step")
    if not 0.0 < profile.min_knee_flex_deg < 180.0:
        raise ValueError("min_knee_flex_deg must be between 0 and 180")


def _stride_path(profile: LocomotionProfile, fps: float):
    """Quantize both stride halves together on the shared walk/run phase clock."""
    _validate_profile(profile, fps)
    run = profile.mode == "run"
    quantize = math.ceil if run else round
    period = 2 * quantize(fps * profile.cycle_seconds / 2)
    if period < 4:
        raise ValueError("Invalid cadence or support_fraction for this gait")
    stance = float(profile.support_fraction)
    planted = math.floor(period * stance + 1e-9) + 1
    valid_stance = (
        (0.0 < stance < 0.5 and 2 <= planted < period / 2)
        if run
        else (0.5 < stance < 1.0 and period / 2 < planted < period - 1)
    )
    if not valid_stance:
        raise ValueError("Invalid cadence or support_fraction for this gait")
    t = np.arange(period + 1, dtype=np.float64) / period
    stride = period * profile.speed_mps / fps
    ground = np.column_stack((profile.sway_m * np.sin(math.tau * t), -stride * t, np.zeros_like(t)))
    ground[-1, 0] = 0.0
    return t, ground, stance, stride


def _walk_lead(profile: LocomotionProfile, stance: float, stride: float) -> float:
    if profile.lead_m is not None:
        return float(profile.lead_m)
    return float(profile.speed_mps * (profile.cycle_seconds * stance) * profile.lead_ratio)


def _run_lead(profile: LocomotionProfile, stance: float, stride: float) -> float:
    """Ground mark measured from phase zero, including travel before touchdown."""
    lead = profile.lead_m if profile.lead_m is not None else 0.5 * (stride * stance - 0.275)
    return float(lead + profile.speed_mps * profile.run_strike_delay_s)


def _scaled_walk_roll_keys(profile: LocomotionProfile) -> np.ndarray:
    keys = np.asarray(profile.walk_roll_keys, dtype=np.float64).copy()
    heel_scale = profile.heel_deg / 13.0
    toe_scale = profile.toe_deg / 48.0
    keys[:, 1] = np.where(keys[:, 1] < 0.0, keys[:, 1] * heel_scale, keys[:, 1] * toe_scale)
    return keys


def _scaled_run_roll_keys(profile: LocomotionProfile) -> np.ndarray:
    keys = np.asarray(profile.run_roll_keys, dtype=np.float64).copy()
    keys[:, 1] *= np.where(keys[:, 1] < 0.0, profile.heel_deg / 13.5, profile.toe_deg / 42.0)
    return keys


def _run_recovery(profile: LocomotionProfile, release: float, arrival: float, stride: float, stance: float):
    """Match the outgoing toe and the incoming heel at their own ground marks."""
    stride_scale = stride / (profile.speed_mps * profile.cycle_seconds)
    travel = stride * (1.0 - stance)
    scale = profile.recovery_scale * stride_scale
    heel = profile.heel_deg
    trailing = 0.10 if profile.coat_clearance else 0.093
    # A custom recovery may already specify some or all of the landing.
    # Append only the remaining knots so the time grid stays increasing.
    # Bring the heel back at ground speed before it becomes load-bearing.
    # A forward-moving heel close to the ground acquires an early foot pin.
    approach = (
        (0.83, arrival * 0.47, 3.0 - 0.32 * heel),
        (0.91, arrival + 0.052 * travel, -0.7 * heel),
        (0.953, arrival + 0.058 * travel, -heel - 1.0),
        (0.978, arrival + 0.037 * travel, -heel - 1.0),
    )
    recovery = profile.run_recovery_keys
    last = recovery[-1][0] if recovery else 0.09
    return (
        (-0.05, release + 0.05 * travel, profile.toe_deg - 8.0),
        (0.0, release, profile.toe_deg),
        (0.09, release - trailing * stride_scale, 55.0),
        *((t, z * scale, pitch) for t, z, pitch in recovery),
        *(row for row in approach if row[0] > last),
        (1.0, arrival, -heel),
        (1.05, arrival - 0.05 * travel, 0.0),
    )


@dataclass(frozen=True)
class _GaitPlan:
    name: str
    walk: LocomotionProfile
    run: LocomotionProfile
    fps: float
    loop: bool
    cycles: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    distance: np.ndarray
    walk_stride: float
    run_stride: float
    walk_stance: float
    run_stance: float
    schedule: GaitTransitionSchedule | None = None

    @property
    def run_delay(self) -> float:
        return self.run.run_strike_delay_s * self.run.speed_mps / self.run_stride

    def _transition_distance(self, cycles: np.ndarray) -> np.ndarray:
        a, b = 1.965, 2.46
        pressure = (b - a) * _ease_integral((cycles - a) / (b - a))
        return self.walk_stride * cycles + (self.run_stride - self.walk_stride) * pressure

    def leg(self, column: int):
        w_lead = _walk_lead(self.walk, self.walk_stance, self.walk_stride)
        r_lead = _run_lead(self.run, self.run_stance, self.run_stride)
        arrival = r_lead - self.run_stride * self.run_delay
        shifted = self.cycles - 0.5 * column
        if self.loop:
            is_run = self.name == "run"
            shifted -= self.run_delay if is_run else 0.0
            index = np.floor(shifted + 1.0e-10)
            p = shifted - index
            mark = (index + 0.5 * column) * self.distance[-1] + (r_lead if is_run else w_lead)
            next_mark = mark + self.distance[-1]
            stance = np.full_like(p, self.run_stance if is_run else self.walk_stance)
            interval = 1.0
        else:
            # The leading leg stays planted while the clock changes. Lengthen
            # each last swing to its first delayed strike, never the plant.
            def strike(c):
                return c + np.where(c >= 2.5, self.run_delay, 0.0)

            start = np.floor(shifted + 1.0e-10) + 0.5 * column
            start = np.where(self.cycles < strike(start) - 1.0e-10, start - 1.0, start)
            p = self.cycles - strike(start)
            interval = strike(start + 1.0) - strike(start)
            mark = self._transition_distance(strike(start)) + np.where(start >= 2.5, arrival, w_lead)
            next_mark = self._transition_distance(strike(start + 1.0)) + np.where(start >= 1.5, arrival, w_lead)
            trans_stance = self.run_stance + 0.043
            stance = np.where(start < 2.0, self.walk_stance, np.where(start == 2.0, trans_stance, self.run_stance))

        plant = p <= stance + 1.0e-9
        swing = np.clip((p - stance) / (interval - stance), 0.0, 1.0)

        # Walk curves with double-support trailing-ankle rocker release.
        rocker_phase = np.where(plant, p, stance + (1.0 - stance) * swing)
        (walk_roll,) = _eval_monotone_array(rocker_phase, _scaled_walk_roll_keys(self.walk))
        walk_lift = 0.054 * np.sin(np.pi * swing) * (1.0 + 0.26 * np.cos(np.pi * swing))
        walk_pitch = 3.5 * np.sin(np.pi * swing) ** 2
        # Carry ankle velocity out of the toe rocker. Bias the middle of
        # the swing forward without changing either planted ground mark.
        advance, release_speed = (0.08, 0.04) if self.walk.coat_clearance else (0.22, 0.40)
        reach = smoothstep(swing) + advance * (swing * (1.0 - swing)) ** 2
        walk_forward = mark + (next_mark - mark) * reach - self.distance
        walk_forward += release_speed * swing * (1.0 - swing) ** 7

        # Run curves with continuous plantar-flexion rocker and smooth recovery arc.
        (run_roll,) = _eval_monotone_array(p / stance, _scaled_run_roll_keys(self.run))
        release_roll = float(self.run.toe_deg)
        release = arrival - self.run_stride * self.run_stance
        recovery_rows = _run_recovery(self.run, release, arrival, self.run_stride, self.run_stance)
        air, foot = _eval_monotone_array(swing, recovery_rows)
        run_roll = np.where(plant, run_roll, release_roll * (1.0 - smoothstep(swing / 0.30)))
        run_pitch = np.where(plant, 0.0, foot - run_roll)
        run_forward = np.where(plant, mark - self.distance, air)
        landing_bend = 24.0
        knee = (
            _mix(self.run.release_knee_deg, landing_bend, smoothstep(swing))
            + self.run.swing_knee_peak_deg * np.sin(np.pi * swing) ** 2
        )

        blend = self.lower
        forward = _mix(walk_forward, run_forward, blend)
        flex = np.where(plant, 0.0, knee * blend)
        roll = _mix(walk_roll, run_roll, blend)
        pitch = _mix(walk_pitch, run_pitch, blend)
        lift = walk_lift * (1.0 - blend)

        if not self.loop:
            # Finish the outgoing rocker before the first run strike.
            # Its next ground mark already includes the extra distance.
            right_free = (start == 1.5) & ~plant
            left_free = (start == 2.0) & ~plant
            first_knee = _mix(34.0 if self.walk.coat_clearance else 38.0, 34.0, smoothstep(swing))
            first_knee += (36.0 if self.walk.coat_clearance else 35.0) * np.sin(np.pi * swing) ** 2
            roll = np.where(right_free, walk_roll, roll)
            pitch = np.where(right_free, walk_pitch, pitch)
            forward = np.where(right_free, walk_forward, forward)
            flex = np.where(right_free, first_knee, flex)
            delta = mark - self._transition_distance(start + stance) - release
            forward = np.where(left_free, forward + delta * (1.0 - smoothstep(swing / 0.33)), forward)
            flex = np.where(
                left_free,
                _mix(41.0, 34.0, smoothstep(swing))
                + (47.0 if self.walk.coat_clearance else 51.0) * np.sin(np.pi * swing) ** 2,
                flex,
            )
        return plant, forward, lift, roll, pitch, flex


def _rig_tuple_from_arm(rig):
    """Build a lightweight glTF-space (names, parents, rest) rig tuple from Blender bones."""
    from .control_rig import GLTF_TO_BLENDER

    bones = rig.arm.data.bones
    names = tuple(rig.names)
    idx = {name: i for i, name in enumerate(names)}
    parents = []
    rest = np.broadcast_to(np.eye(4, dtype=np.float64), (len(names), 4, 4)).copy()
    for i, name in enumerate(names):
        b = bones[rig.names[name]]
        rest[i, :3, 3] = np.asarray(b.head_local, dtype=np.float64) @ GLTF_TO_BLENDER
        p = b.parent
        while p is not None and p.name not in idx:
            p = p.parent
        parents.append(idx[p.name] if p is not None else -1)
    return names, np.asarray(parents, dtype=np.intp), rest


def _measure_rig_sole_gaps_mm(rig, frame_start: int, count: int) -> np.ndarray:
    """Read evaluated skinned sole clearances in mm for every keyframe in root space."""
    import bpy

    scene = bpy.context.scene
    original = scene.frame_current, scene.frame_subframe
    gaps = np.zeros((count, 2), dtype=np.float64)
    try:
        for i in range(count):
            scene.frame_set(frame_start + i)
            bpy.context.view_layer.update()
            graph = bpy.context.evaluated_depsgraph_get()
            arm = rig.arm.evaluated_get(graph)
            to_root = (arm.matrix_world @ arm.pose.bones["CTRL_Root"].matrix).inverted()
            for col, (letter, _, _) in enumerate(_SIDES):
                sole = rig._soles.get(letter)
                if sole is not None:
                    pts = sole.evaluated_points(graph, to_root)
                    gaps[i, col] = float(pts[:, 2].min()) * 1000.0
    finally:
        scene.frame_set(original[0], subframe=original[1])
    return gaps


def _fair_leg_controls(
    rig,
    clip: AvatarClip,
    plan: _GaitPlan,
    frame_start: int,
    *,
    destination: str | Path | None = None,
) -> AvatarClip:
    """Jointly regularize native COG height and free-foot IK keys without moving planted feet."""
    from .anim_rig_qa import compute_joint_fk, compute_knee_flex_deg

    n = len(clip.hips_pos) - int(clip.loop)
    if n < 4 or clip.foot_contacts is None:
        return clip

    rig_tuple = _rig_tuple_from_arm(rig)
    positions, _ = compute_joint_fk(clip, rig_tuple)
    flex_map = compute_knee_flex_deg(clip, rig_tuple)
    load = clip.foot_contacts[:n]
    h0 = clip.hips_pos[:n, 1].astype(np.float64) * 1000.0
    if set(rig._soles) == {"L", "R"}:
        gap = _measure_rig_sole_gaps_mm(rig, frame_start, n)
    else:
        names, _, rest = rig_tuple
        gap = np.column_stack(
            [
                (positions[side + "Foot"][:n, 1] - rest[names.index(side + "Foot"), 1, 3]) * 1000.0
                for _, side, _ in _SIDES
            ]
        )

    rate = float(clip.fps) / 30.0
    if clip.loop:
        d1 = (np.roll(np.eye(n), -1, axis=0) - np.eye(n)) * rate
        d2 = (np.roll(np.eye(n), -1, axis=0) + np.roll(np.eye(n), 1, axis=0) - 2.0 * np.eye(n)) * rate**2
    else:
        d1 = np.diff(np.eye(n), axis=0) * rate
        d2 = np.diff(np.eye(n), axis=0, n=2) * rate**2

    size = n + 2 * int(np.count_nonzero(~load))
    if size == n:
        return clip
    m = np.eye(size)[:n]
    next_free = n
    parts = []
    for col, (letter, side, _) in enumerate(_SIDES):
        diff = (positions[side + "UpperLeg"] - positions[side + "Foot"])[:n] * 1000.0
        v = diff[:, 1]
        a_len, b_len = (float(seg) * 1000.0 for seg in rig.leg_lengths[letter])
        k0 = flex_map[side][:n]
        u = np.zeros_like(m)
        free = np.where(~load[:, col])[0]
        u[free, next_free + np.arange(len(free))] = 1.0
        next_free += len(free)
        f_mat = np.zeros_like(m)
        f_mat[free, next_free + np.arange(len(free))] = 1.0
        next_free += len(free)
        foot = positions[side + "Foot"][:n] * 1000.0
        parts.append((v, a_len * b_len, k0, u, free, f_mat, diff[:, 2], foot))

    degree = 180.0 / math.pi
    x = np.zeros(size, dtype=np.float64)
    walk_floor = plan.walk.min_knee_flex_deg
    run_floor = plan.run.min_knee_flex_deg
    for _ in range(6):
        A: list[np.ndarray] = []
        y: list[np.ndarray] = []
        barriers: list[tuple[np.ndarray, np.ndarray, float]] = []

        def prefer(mat, target, sigma, rows=A, rhs_list=y):
            rows.append(mat / sigma)
            rhs_list.append(np.broadcast_to(target, (len(mat),)) / sigma)

        running = plan.loop and plan.name == "run"
        prefer(m, 0.0, 3.2 if running else 5.0)
        prefer(d2 @ m, -d2 @ h0, 2.25 if running else 4.0)
        if plan.loop:
            # Load before the switch and keep rising through it. Include the
            # keys bracketing each edge so interpolation cannot introduce a
            # dip when transferring from the lower run to the higher walk.
            lo, hi = plan.walk.stance_window
            phase = plan.cycles[:n] % 0.5
            transfer = d1[(phase < hi) & (phase + 1.0 / n > lo)]
            barriers.append((-transfer @ m, transfer @ h0 - 0.1, 0.04))
        # Allow one native loading interval before the handover. For
        # later strikes the knee absorbs contact as the pelvis rises.
        if running and plan.run_delay + clip.fps / (RUN_TARGET_HZ * n) <= lo:
            strike = np.flatnonzero(np.any(load & ~np.roll(load, 1, axis=0), axis=1))
            mid = int(np.count_nonzero(load[:, 0])) // 2
            loaded = (strike + mid) % n
            barriers.append((m[loaded] - m[strike], h0[strike] - h0[loaded] - 2.0, 0.075))
            if mid > 1:
                early = (strike + mid // 2) % n
                weight = (mid // 2) / mid
                prefer(
                    m[early] - _mix(m[strike], m[loaded], weight),
                    _mix(h0[strike], h0[loaded], weight) - h0[early],
                    1.6,
                )
        for col, (v, ab, k0, u, free, f_mat, d_z, foot) in enumerate(parts):
            h = x[:n]
            c_val = np.cos(k0 / degree) + (v * h + 0.5 * h * h) / ab
            k = degree * np.arccos(np.clip(c_val, -0.9999, 0.9999))
            g = -degree * (v + h) / (ab * np.sin(k / degree))
            K = g[:, None] * m
            offset = k - g * h
            K[free] = u[free]
            offset[free] = k0[free]
            prefer(K, k0 - offset, 3.1)
            prefer(d2 @ K, -d2 @ offset, 2.9)
            limit = np.where(plan.lower[: len(d1)] > 0.0, 15.25, 9.4)
            floor = np.minimum(k0, np.where(plan.lower[:n] > 0.0, run_floor, walk_floor))
            barriers.extend(
                (
                    (d1 @ K, limit - d1 @ offset, 0.16),
                    (-d1 @ K, limit + d1 @ offset, 0.16),
                    (-K, offset - floor, 0.18),
                )
            )
            newk = k0[free] + u[free] @ x
            offset_z = f_mat[free] @ x
            reach = np.sqrt(
                np.maximum(
                    1.0,
                    v[free] ** 2
                    + 2.0 * ab * (np.cos(newk / degree) - np.cos(k0[free] / degree))
                    + 2.0 * d_z[free] * offset_z
                    - offset_z**2,
                )
            )
            dz = v[free] - reach
            slope = ab * np.sin(newk / degree) / (degree * reach)
            slope_z = (offset_z - d_z[free]) / reach
            q_mat = m[free] + slope[:, None] * u[free] + slope_z[:, None] * f_mat[free]
            off = dz - slope * (newk - k0[free]) - slope_z * offset_z
            prefer(q_mat, -off, 15.0)
            prefer(f_mat[free], 0.0, 10.0)
            prefer(d2 @ f_mat, -d2 @ foot[:, 2], 52.0)
            qfull = np.zeros_like(m)
            qfull[free] = q_mat
            height = foot[:, 1].copy()
            height[free] += off
            prefer(d2 @ qfull, -d2 @ height, 46.0)
            clearance_floor = np.minimum(7.0, np.maximum(2.8, gap[free, col] * 0.36))
            if running:
                # Limit toe rise to 1.5 m/s in the fraction of a frame after
                # release. Otherwise interpolation to a swing knee target
                # just after toe-off can lift the foot a full frame early.
                elapsed = ((plan.cycles[free] - col * 0.5 - plan.run_delay) % 1.0 - plan.run_stance) * n
                first = (elapsed > 0.0) & (elapsed <= 1.0)
                ceiling = gap[free[first] - 1, col] + 1500.0 * elapsed[first] / clip.fps
                clearance_floor[first] = np.minimum(clearance_floor[first], ceiling)
                barriers.append((q_mat[first], ceiling - off[first] - gap[free[first], col], 0.12))
            barriers.append((-q_mat, off + gap[free, col] - clearance_floor, 0.25))

        A_mat = np.vstack(A)
        y_vec = np.concatenate(y)
        lhs = A_mat.T @ A_mat
        rhs = A_mat.T @ y_vec
        x = np.linalg.solve(lhs, rhs)
        active = [np.zeros(len(b), bool) for b, _, _ in barriers]
        for _ in range(12):
            setup = [b_mat @ x > t_vec for b_mat, t_vec, _ in barriers]
            if all(np.array_equal(prev, cur) for prev, cur in zip(setup, active, strict=True)):
                break
            active = setup
            b_sel = [b_mat[idx] / s for idx, (b_mat, _, s) in zip(setup, barriers, strict=True) if idx.any()]
            t_sel = [t_vec[idx] / s for idx, (_, t_vec, s) in zip(setup, barriers, strict=True) if idx.any()]
            if b_sel:
                b_stack = np.vstack(b_sel)
                t_stack = np.concatenate(t_sel)
                x = np.linalg.solve(lhs + b_stack.T @ b_stack, rhs + b_stack.T @ t_stack)
            else:
                x = np.linalg.solve(lhs, rhs)

    delta = np.zeros((n, 5), dtype=np.float64)
    delta[:, 0] = x[:n]
    for col, (v, ab, k0, u, free, f_mat, d_z, _) in enumerate(parts):
        bend = k0[free] + u[free] @ x
        offset_z = f_mat[free] @ x
        reach_sq = (
            v[free] ** 2
            + 2.0 * ab * (np.cos(bend / degree) - np.cos(k0[free] / degree))
            + 2.0 * d_z[free] * offset_z
            - offset_z**2
        )
        if np.any(reach_sq <= 0.0):
            return clip
        reach = np.sqrt(reach_sq)
        delta[free, 3 + col] = -offset_z
        delta[free, 1 + col] = x[free] + v[free] - reach
    if clip.loop:
        delta = np.vstack((delta, delta[0]))
    if not np.isfinite(delta).all() or np.max(np.abs(delta[:, 0])) > 30.0:
        return clip
    delta_m = delta / 1000.0

    controls = ("CTRL_COG", "CTRL_IK_Foot_L", "CTRL_IK_Foot_R")
    updated = 0
    for curve in rig._curves(controls):
        if not curve.data_path.endswith(".location"):
            continue
        col_idx = controls.index(curve.group.name)
        if curve.array_index == 0:
            continue
        if curve.array_index == 1:
            if col_idx == 0:
                continue
            col_idx += 2
        if len(curve.keyframe_points) != len(delta_m):
            continue
        for i, kp in enumerate(curve.keyframe_points):
            kp.co.y += float(delta_m[i, col_idx])
        curve.update()
        updated += 1
    if updated != delta_m.shape[1]:
        return clip
    rig.smooth_curves(controls, cyclic=clip.loop)
    rig.arm.update_tag()
    return rig.bake_to_clip_npz(
        clip.clip_name,
        frame_start,
        frame_start + len(clip.hips_pos) - 1,
        destination,
        fps=clip.fps,
        loop=clip.loop,
        in_place=True,
        include_root_motion=True,
        foot_contacts=clip.foot_contacts,
        meta=clip.meta,
    )


def _close_loop_exact(clip: AvatarClip) -> None:
    """Enforce exact bitwise loop closure while preserving quaternion sign continuity."""
    if not clip.loop or len(clip.hips_pos) < 2:
        return
    q0 = clip.rot_xyzw[0].copy()
    dots = np.sum(clip.rot_xyzw[-2].astype(np.float64) * q0.astype(np.float64), axis=-1)
    q0[dots < 0.0] *= -1.0
    clip.rot_xyzw[-1] = q0
    clip.hips_pos[-1] = clip.hips_pos[0]


def _fit_footwear(plan: _GaitPlan, ankle_height: float, leg_length: float) -> _GaitPlan:
    """Fit the default rocker to the ankle's lever arm above the sole."""
    # Blend from low shoes to tall boots as the ankle pivot rises from
    # 12 to 15 percent of leg length. A higher pivot sweeps farther forward
    # over the same toe, so it needs less roll for the same step.
    boot = float(np.clip((ankle_height / leg_length - 0.12) / 0.03, 0.0, 1.0))
    if plan.walk.walk_roll_keys != _DEFAULT_WALK_ROLL_KEYS:
        return plan
    if plan.walk.coat_clearance:
        # On low shoes a short, coat-safe stride needs more ankle reach
        # to arrive heel first. The lower pivot needs a shorter running
        # reach to accept weight without a deeper landing.
        low = 1.0 - boot
        walk = replace(plan.walk, lead_ratio=plan.walk.lead_ratio + 0.023 * low)
        run = plan.run
        if run.lead_m is not None:
            run = replace(
                run, lead_m=run.lead_m - 0.009 * low, min_knee_flex_deg=run.min_knee_flex_deg + 3 * low
            )
        return replace(plan, walk=walk, run=run)
    if not boot:
        return plan
    rocker = tuple(
        (t, _mix(roll, high, boot))
        for (t, roll), (_, high) in zip(_DEFAULT_WALK_ROLL_KEYS, _BOOT_WALK_ROLL_KEYS, strict=True)
    )
    walk = replace(plan.walk, walk_roll_keys=rocker)
    run = plan.run
    if run.run_roll_keys == _DEFAULT_RUN_ROLL_KEYS:
        run = replace(run, heel_deg=run.heel_deg * (1.0 - 0.51 * boot))
    return replace(plan, walk=walk, run=run)


def _bake_gait_plan(
    rig,
    plan: _GaitPlan,
    destination: str | Path | None,
    *,
    frame_start: int = 1,
    fair_controls: bool = True,
) -> AvatarClip:
    """Author a steady walk, steady run, or staggered walk -> run transition on ControlRig."""
    from .control_rig import blend_hand_shapes

    c = plan.cycles
    lo, up = plan.lower, plan.upper
    bones = rig.arm.data.bones
    hips = bones[rig.names["hips"]].head_local
    length = float(np.mean([sum(pair) for pair in rig.leg_lengths.values()]))
    ankle = float(np.mean([bones[rig.names[side + "Foot"]].head_local.z for _, side, _ in _SIDES]))
    plan = _fit_footwear(plan, ankle, length)
    a = math.tau * (c - lo * plan.run_delay)
    sway = _mix(plan.walk.sway_m, plan.run.sway_m, lo) * np.sin(math.tau * c)
    ground = np.column_stack((sway, -plan.distance, np.zeros_like(c)))
    if plan.loop:
        ground[-1, 0] = 0.0

    # Reserve floor clearance for slerp chord sag between playback keys.
    # The non-looping handover cannot use cyclic key correction. Leave
    # 0.25 mm for support vertex differences between the two soles.
    if plan.fps > 60.0:
        margin = 0.00084
    elif plan.name == "run" and plan.fps < 60.0:
        margin = max(0.00183, min(0.00945, (plan.run.speed_mps / plan.fps) ** 2 / (2.7 * length)))
    elif plan.name == "walk" and plan.fps < 30.0:
        margin = max(0.00183, min(0.005, (plan.walk.speed_mps / plan.fps) ** 2 / (3.0 * length)))
    else:
        margin = 0.00183 if plan.loop else 0.00175

    contacts = np.zeros((len(c), 2), dtype=bool)
    targets = {}
    swing_flex = {}
    half_walk = 0.5 * plan.walk.step_width_m
    half_run = 0.5 * plan.run.step_width_m
    for col, (letter, side, sign) in enumerate(_SIDES):
        plant, forward, lift, roll, pitch, flex = plan.leg(col)
        contacts[:, col] = plant
        swing_flex[letter] = flex
        foot = bones[rig.names[side + "Foot"]].head_local
        track = sign * _mix(half_walk, half_run, lo) - sway
        offset = np.column_stack((track - foot.x, -forward - foot.y, lift + margin))
        yaw = sign * _mix(plan.walk.foot_yaw_deg, plan.run.foot_yaw_deg, lo)
        if not plan.loop:
            # Never turn an already planted sole when the stride changes.
            yaw = np.where(plant & (c < 2.5), sign * plan.walk.foot_yaw_deg, yaw)
        knee_out = _mix(plan.walk.knee_out_m, plan.run.knee_out_m, lo)
        pole = np.column_stack((track + sign * knee_out, -np.ones_like(c), np.full_like(c, hips.z * 0.5)))
        pole -= bones["CTRL_Pole_Knee_" + letter].head_local
        targets[letter] = _FootTrack(offset, yaw, roll, pitch, pole)

    # Rise over the supporting foot. The two-link reach solver reserves
    # only the additional drop actually needed at double support.
    walk_drop = plan.walk.hip_drop_base + plan.walk.hip_drop_amp * np.cos(a - plan.walk.hip_drop_phase_rad) ** 2
    run_drop = plan.run.hip_drop_base + plan.run.hip_drop_amp * np.cos(2.0 * a - plan.run.hip_drop_phase_rad)
    dz = -length * _mix(walk_drop, run_drop, lo)
    lean = _mix(
        plan.walk.lean_deg + 0.52 * np.sin(2.0 * a),
        plan.run.lean_deg + 1.05 * np.sin(2.0 * a - 0.2),
        up,
    )
    tilt = _mix(plan.walk.pelvis_tilt_deg, plan.run.pelvis_tilt_deg, lo) * np.sin(a)
    yaw_curve = _mix(
        plan.walk.pelvis_yaw_deg * np.cos(a + plan.walk.pelvis_yaw_phase_rad),
        plan.run.pelvis_yaw_deg * np.cos(a + plan.run.pelvis_yaw_phase_rad),
        lo,
    )

    def pose_body(i):
        t_val = float(tilt[i])
        y_val = float(yaw_curve[i])
        l_val = float(lean[i])
        hip_l = float(_mix(2.0, 5.0, lo[i]))
        rib = l_val - hip_l
        rig.set_cog((-hips.x, -hips.y, float(dz[i]) + margin), (hip_l, -t_val, -y_val))
        rig.set_spine(
            (0.62 * rib, 0.44 * t_val, 0.62 * y_val),
            (-1.35, 0.35 * t_val, 0.53 * y_val),
            (-0.48 * (l_val - 2.7), -0.10 * t_val, 0.70 * math.cos(float(a[i])) - 0.40 * y_val),
            spine1_euler_deg=(0.38 * rib, 0.42 * t_val, 0.58 * y_val),
            neck_euler_deg=(-0.52 * (l_val - 2.7) + 0.35 * math.sin(2.0 * float(a[i])), -0.11 * t_val, -0.33 * y_val),
        )

    coat = plan.walk.coat_clearance or plan.run.coat_clearance
    walk_spread_base = plan.walk.elbow_spread_deg
    run_spread_base = plan.run.elbow_spread_deg

    def pose_arms(i):
        u_val = float(up[i])
        phase = float(a[i]) + _mix(-0.08, 0.62, u_val)
        for letter, _, sign in _SIDES:
            pulse = sign * math.cos(phase)
            rig.set_hand_shape(
                letter,
                blend_hand_shapes("relaxed", "soft_clasp", u_val),
                scale=1.02 - 0.065 * pulse,
            )
            swing = _mix(
                -5.5 - plan.walk.arm_swing_deg * pulse,
                -14.0 - plan.run.arm_swing_deg * pulse,
                u_val,
            )
            bend = _mix(
                plan.walk.elbow_bend_deg - 4.0 * pulse,
                plan.run.elbow_bend_deg - 8.0 * pulse,
                u_val,
            ) - 1.20 * sign * math.sin(float(a[i]))
            spread = _mix(
                walk_spread_base - 2.0 * pulse,
                run_spread_base + 3.8 * (1.0 - pulse**2),
                u_val,
            )
            inward = _mix(29.0 - 13.0 * pulse, -10.0 + 32.0 * ((1.0 - pulse) / 2.0) ** 2, u_val)
            shrug = 0.0
            if coat:
                swing *= 0.77
                inward *= _mix(0.43, 1.0, u_val)
                shrug = _mix(-4.0, 3.5, u_val)
            _pose_authored_arm(
                rig,
                letter,
                swing,
                spread,
                bend,
                inward,
                roll=_mix(7.0, 10.0, u_val),
                shrug=shrug,
                drag=1.8 + 2.5 * pulse + 1.4 * sign * math.sin(float(a[i])),
            )
        if coat:
            _clear_coat_forearms(rig, phase, u_val)

    active_profile = plan.run if plan.name == "run" else plan.walk
    meta: dict[str, object] = {
        "author_tool": "avatar_motion_rig.locomotion",
        "preset": active_profile.preset,
        "native_fps": float(plan.fps),
    }
    if plan.loop:
        meta["stride_speed_mps"] = float(active_profile.speed_mps)
    else:
        meta["stride_speed_mps"] = float(plan.distance[-1]) * float(plan.fps) / (len(c) - 1)
    if plan.schedule is not None:
        meta["transition_schedule"] = asdict(plan.schedule)

    bake_mode = plan.name if plan.loop else "run"
    max_step = (
        plan.walk.max_knee_step_deg
        if bake_mode == "walk"
        else plan.run.max_knee_step_deg * 30.0 / float(plan.fps)
    )
    min_flex = plan.walk.min_knee_flex_deg if (plan.name == "walk" or not plan.loop) else plan.run.min_knee_flex_deg
    clip = _bake_motion(
        rig,
        bake_mode,
        None,
        plan.fps,
        frame_start,
        ground,
        contacts,
        targets,
        pose_body,
        pose_arms,
        loop=plan.loop,
        swing_flex=swing_flex,
        clearance=margin,
        sampled_fk=True,
        min_flex_deg=min_flex,
        max_knee_step_deg=max_step,
        meta=meta,
    )
    if fair_controls:
        clip = _fair_leg_controls(rig, clip, plan, frame_start, destination=None)
    clip.clip_name = plan.name
    # Matrix decomposition on an imported bind can leave sub-float noise
    # on untouched facial joints. Keep those at rest for runtime expressions.
    for bone in ("leftEye", "rightEye", "jaw"):
        if bone in clip.bone_names:
            rotation = clip.rot_xyzw[:, clip.bone_names.index(bone)]
            if np.max(np.abs(rotation - [0, 0, 0, 1])) < 1e-8:
                rotation[:] = (0, 0, 0, 1)
    _close_loop_exact(clip)
    if destination is not None:
        from .clip_npz import save_clip_npz

        save_clip_npz(destination, clip)
    return clip


def build_transition_schedule(
    walk_profile: LocomotionProfile,
    run_profile: LocomotionProfile,
    *,
    fps: float = RUN_TARGET_HZ,
    total_cycles: float = 4.0,
    lower_cycle: int = 2,
    upper_span_cycles: float = 0.82,
    upper_lead_cycles: float = 0.7,
    stance_window: tuple[float, float] | None = None,
) -> tuple[GaitTransitionSchedule, int]:
    """Build a C1 continuous cadence schedule spanning an exact integer number of frames."""
    w = float(walk_profile.cycle_seconds)
    r = float(run_profile.cycle_seconds)
    window = walk_profile.stance_window if stance_window is None else stance_window
    t_start = w
    span = 1.5 / float(progress_integral(1.0, w, r))
    finish = t_start + span + r * (total_cycles - t_start / w - 1.5)
    frames = round(finish * fps)
    if abs(1.0 - r / w) > 1e-9:
        t_start += (frames / fps - finish) / (1.0 - r / w)
    schedule = GaitTransitionSchedule(
        w,
        r,
        t_start,
        t_start + span,
        upper_lead_cycles=upper_lead_cycles,
        stance_window=window,
        lower_cycle=lower_cycle,
        upper_span_cycles=upper_span_cycles,
    )
    return schedule, frames


def bake_locomotion_cycle(
    arm,
    mode: str = "walk",
    profile: LocomotionProfile | str | None = None,
    destination: str | Path | None = None,
    *,
    fps: float | None = None,
    frame_start: int = 1,
    require_soles: bool = False,
) -> AvatarClip:
    """Attach to a clean armature and bake one closed, +Z-traveling walk or run.

    Defaults to 30 Hz for walk and 60 Hz for run. The last sample
    repeats the first pose one stride farther forward. Lateral weight shift
    travels on root so hips stay in place per AvatarClipNPZ v1.
    """
    if not isinstance(profile, LocomotionProfile):
        profile = get_locomotion_profile("human" if profile is None else profile, mode)
    if profile.mode != mode or mode not in CANONICAL_GAITS:
        raise ValueError("profile must match walk or run mode")
    target_fps = float(profile.default_fps if fps is None else fps)
    t, _, stance, stride = _stride_path(profile, target_fps)
    if mode == "run":
        # Round half-key ties toward the earlier key. At 30 Hz this
        # keeps touchdown before the single-support window opens.
        strike_key = math.ceil(profile.run_strike_delay_s * target_fps - 0.5)
        profile = replace(profile, run_strike_delay_s=strike_key / target_fps)

    from .control_rig import ControlRig

    rig = ControlRig.attach(arm, auto_shoulder=False)
    if require_soles and set(rig._soles) != {"L", "R"}:
        raise ValueError("Locomotion clip requires skinned feet on both sides")

    other = get_locomotion_profile(profile.preset, "walk" if mode == "run" else "run")
    walk_profile = other if mode == "run" else profile
    run_profile = profile if mode == "run" else other
    weight = np.full_like(t, 1.0 if mode == "run" else 0.0)
    plan = _GaitPlan(
        name=mode,
        walk=walk_profile,
        run=run_profile,
        fps=target_fps,
        loop=True,
        cycles=t,
        upper=weight,
        lower=weight,
        distance=t * stride,
        walk_stride=walk_profile.speed_mps * walk_profile.cycle_seconds if mode == "run" else stride,
        run_stride=stride if mode == "run" else run_profile.speed_mps * run_profile.cycle_seconds,
        walk_stance=walk_profile.support_fraction if mode == "run" else stance,
        run_stance=stance if mode == "run" else run_profile.support_fraction,
    )
    return _bake_gait_plan(rig, plan, destination, frame_start=frame_start)


def bake_gait_transition(
    arm,
    preset: str = "explorer",
    destination: str | Path | None = None,
    *,
    walk_profile: LocomotionProfile | None = None,
    run_profile: LocomotionProfile | None = None,
    fps: float = RUN_TARGET_HZ,
    schedule: GaitTransitionSchedule | None = None,
    frame_start: int = 1,
    clip_name: str = "transition_walk_run",
) -> AvatarClip:
    """Author a non-looping staggered walk -> run transition using gait_timing."""
    walk = get_locomotion_profile(preset, "walk") if walk_profile is None else walk_profile
    run = get_locomotion_profile(preset, "run") if run_profile is None else run_profile
    if walk.mode != "walk" or run.mode != "run":
        raise ValueError("walk_profile must be 'walk' and run_profile must be 'run'")
    _validate_profile(walk, fps)
    _validate_profile(run, fps)
    if schedule is None:
        sched, count = build_transition_schedule(walk, run, fps=fps)
    else:
        sched = schedule
        count = max(2, round((sched.t_end + sched.end_duration) * fps))
    times = np.arange(count + 1, dtype=np.float64) / float(fps)
    info = sched.evaluate(times)

    from .control_rig import ControlRig

    rig = ControlRig.attach(arm, auto_shoulder=False)
    walk_stride = walk.speed_mps * walk.cycle_seconds
    run_stride = run.speed_mps * run.cycle_seconds
    a, b = 1.965, 2.46
    cycles = np.asarray(info.cycles, dtype=np.float64)
    pressure = (b - a) * _ease_integral((cycles - a) / (b - a))
    distance = walk_stride * cycles + (run_stride - walk_stride) * pressure
    plan = _GaitPlan(
        name=clip_name,
        walk=walk,
        run=run,
        fps=float(fps),
        loop=False,
        cycles=cycles,
        upper=np.asarray(info.upper_weight, dtype=np.float64),
        lower=np.asarray(info.lower_weight, dtype=np.float64),
        distance=distance,
        walk_stride=walk_stride,
        run_stride=run_stride,
        walk_stance=walk.support_fraction,
        run_stance=run.support_fraction,
        schedule=sched,
    )
    return _bake_gait_plan(rig, plan, destination, frame_start=frame_start)
