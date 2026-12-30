"""Reference-timed, in-place performances for the Explorer humanoid.

Bake on a fresh ControlRig source with the skinned feet present. All phase
marks below are zero-based 30 Hz samples. The first key in Blender is 1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .clip_npz import CORE_BONES, HUMANOID_BONES, AvatarClip, save_clip_npz
from .locomotion import (
    _SIDES,
    _bake_motion,
    _clavicle_lift,
    _ease,
    _FootTrack,
    _pose_arm,
    _step,
    _stride_path,
    _stride_targets,
    get_locomotion_profile,
)

_FPS = 30
_PERIODS = {"jump": 20, "fall": 36, "land": 21, "idle": 150, "idle_happy": 132}
_GAITS = {
    "walk": get_locomotion_profile(
        "explorer",
        "walk",
        cycle_seconds=26 / _FPS,
        speed_mps=1.76,
        support_fraction=0.60,
        step_width_m=0.145,
        sway_m=0.023,
        heel_deg=16,
        toe_deg=49,
        min_knee_flex_deg=9,
        lean_deg=4.5,
        pelvis_yaw_deg=6,
        elbow_spread_deg=20,
        elbow_bend_deg=22,
        arm_swing_deg=21,
    ),
    "run": get_locomotion_profile(
        "explorer",
        "run",
        cycle_seconds=18 / _FPS,
        speed_mps=5.1,
        support_fraction=0.325,
        step_width_m=0.15,
        sway_m=0.014,
        heel_deg=0,
        toe_deg=58,
        min_knee_flex_deg=14,
        lean_deg=19.4,
        pelvis_yaw_deg=9,
        elbow_spread_deg=17,
        elbow_bend_deg=91,
        arm_swing_deg=47,
    ),
}

# Run frames 6..17. Each row gives forward reach (m), knee flexion and
# absolute boot pitch (degrees). Fold the heel up behind the hip before
# bringing the knee through. The last two keys prepare the next contact.
_RUN_RECOVERY = (
    (-0.672, 32, 62),
    (-0.658, 48.5, 79),
    (-0.647, 65, 96),
    (-0.609, 81.5, 105.5),
    (-0.520, 98, 115),
    (-0.371, 114, 108),
    (-0.199, 118, 83),
    (0.032, 104, 54),
    (0.248, 88, 25),
    (0.326, 72, 11),
    (0.358, 56, -3),
    (0.368, 40, -6),
)


def _arm(rig, letter, swing, spread, bend, inward, *, roll=0, drag=0, shrug=0):
    """Swing forward from vertical, then flex in a plane angled towards the ribs."""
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
    twist = (0.55 + 0.13 * _ease((swing - 32) / 52)) * inward
    forearm = direction(c)
    hand = direction(c - math.radians(drag)) - out * (0.14 * _ease((-forearm.z - 0.68) / 0.29))
    _pose_arm(
        rig,
        letter,
        upper,
        forearm,
        hand=hand,
        # Authored breath, recoil and asymmetry ride on top of the
        # scapulohumeral rhythm. Both gaits use the same resting slope.
        shrug_deg=_clavicle_lift(upper) + shrug * (1 - .84 * _ease((swing - 56) / 46)),
        humerus_roll_deg=twist,
        palm_roll_deg=roll - 0.65 * twist,
    )


def _spine(rig, offset, lean, tilt, turn, *, gaze=0, nod=0, look=0, breath=0, flex=(0, 0)):
    """Counter-rotate pelvis and rib cage. Stabilize the gaze independently."""
    # Roll the pelvis back beneath the jacket hem as the knees rise.
    # Distribute the compensating flexion across the lumbar and thoracic spine.
    lumbar, thoracic = flex
    rig.set_cog(offset, (0.60 * lean + 2 - lumbar - thoracic, -tilt, -turn))
    rig.set_spine(
        (0.40 * lean + 5.5 + lumbar, 0.45 * tilt, 0.58 * turn),
        (-4.0 - breath, 0.31 * tilt, 0.58 * turn),
        (0.5 * (gaze - lean - 4) + 0.6 * breath, nod - 0.08 * tilt, look - 0.42 * turn),
        spine1_euler_deg=(0.5 + thoracic, 0.40 * tilt, 0.60 * turn),
        neck_euler_deg=(0.5 * (gaze - lean - 4) + 0.4 * breath, -0.08 * tilt, -0.34 * turn),
    )


def _stride(rig, name):
    profile = _GAITS[name]
    run = name == "run"
    t, ground, stance, stride = _stride_path(profile, _FPS)
    length = np.mean([sum(pair) for pair in rig.leg_lengths.values()])
    hips = rig.arm.data.bones[rig.names["hips"]].head_local
    beat, sway = np.cos(math.tau * t), np.sin(math.tau * t)
    lead = 0.5 * (stride * stance - 0.384) if run else 0.425 * stride * stance
    # Reserve the measured inter-key arc of a planted boot at 30 Hz.
    allowance = 0.0061 if run else 0.002
    forward, lift, roll, pitch, swing = _step(t, stance, stride, lead, profile)
    flex = None
    if run:
        # The roll control still pivots about the toe just after release.
        # Subtract its contribution to keep the authored free-foot pitch.
        air = slice(6, -1)
        frames = np.arange(len(t))
        flex = np.zeros_like(t)
        forward[air], flex[air], pitch[air] = np.asarray(_RUN_RECOVERY).T
        roll[air] = profile.toe_deg * (1 - _ease((frames[air] - 5) / 3))
        pitch[air] -= roll[air]
        # Hip excursion as a fraction of the leg length for one nine-frame step.
        drop = (0.068, 0.072, 0.082, 0.093, 0.074, 0.044, 0.021, 0.012, 0.032)
        height = -length * np.take(drop, frames % len(drop))
    else:
        lift *= 0.73 + 0.22 * np.cos(np.pi * swing)
        height = length * (0.005 - 0.069 * np.cos(math.tau * (t - 0.022)) ** 2)
    targets, contacts, swing_flex = _stride_targets(
        rig, profile, ground, stance, (forward, lift + allowance, roll, pitch), flex, knee_out_m=0.042
    )

    def body(i):
        tilt = (1.9 if run else 2.2) * sway[i]
        turn = profile.pelvis_yaw_deg * (math.cos(math.tau * (t[i] + 0.11)) if run else beat[i])
        lean = profile.lean_deg + (1.3 if run else 0.6) * math.sin(2 * math.tau * t[i])
        _spine(
            rig,
            (-hips.x, -hips.y, height[i] + allowance),
            lean,
            tilt,
            turn,
            gaze=(1.9 if run else 0.8) + 0.56 * math.sin(2 * math.tau * t[i] - 1.3),
            nod=0.65 * sway[i],
            look=0.9 * beat[i],
            flex=(5.67, 1.33) if run else (0, 0),
        )

    def arms(i):
        for letter, _, sign in _SIDES:
            pulse = sign * math.cos(math.tau * (t[i] + (0.125 if run else -0.015)))
            # Keep a loose runner's grip with space for the thumb when
            # the index finger reaches maximum flexion on the upswing.
            rig.set_hand_shape(
                letter,
                "soft_clasp" if run else "relaxed",
                scale=1.05 - 0.06 * pulse if run else 1.05 - 0.085 * pulse,
            )
            bend = profile.elbow_bend_deg - (6 if run else 4) * pulse - 1.35 * sign * sway[i]
            swing = (-16 if run else -5) - profile.arm_swing_deg * pulse
            # Open just enough at the ribs to clear the sleeve. The lead
            # forearm can cross toward the center once in front of the chest.
            spread = profile.elbow_spread_deg + (
                4.8 * (1 - pulse**2) if run else -3.5 * pulse + 2.25 - 3.75 * pulse**2
            )
            inward = -14 + 40 * ((1 - pulse) / 2) ** 2 if run else 37 - 16 * pulse
            _arm(
                rig,
                letter,
                swing,
                spread,
                bend,
                inward,
                roll=10 if run else 7,
                drag=(2 if run else 1.5) + (3 if run else 2) * pulse + 2 * sign * sway[i],
            )

    return _bake_motion(
        rig,
        name,
        None,
        _FPS,
        1,
        ground,
        contacts,
        targets,
        body,
        arms,
        swing_flex=swing_flex,
        clearance=allowance,
        sampled_fk=True,
        min_flex_deg=profile.min_knee_flex_deg,
        max_knee_step_deg=16.5,
        meta={
            "author_tool": "avatar_motion_rig.locomotion",
            "preset": profile.preset,
            "stride_speed_mps": profile.speed_mps,
        },
    )


# Each row is an authored pose at a reference beat. Interpolate monotonically
# so that, e.g., the tuck and the second smaller bounce never overshoot.
def _keys(frame, rows):
    values = np.asarray(rows, dtype=float)
    times, points = values[:, 0], values[:, 1:]
    secant = np.diff(points, axis=0) / np.diff(times)[:, None]
    slopes = np.zeros_like(points)
    a, b = secant[:-1], secant[1:]
    np.divide(2 * a * b, a + b, out=slopes[1:-1], where=a * b > 0)
    i = min(len(times) - 2, np.searchsorted(times, frame, side="right") - 1)
    span = times[i + 1] - times[i]
    u = (frame - times[i]) / span
    return (
        points[i]
        + u * u * (3 - 2 * u) * (points[i + 1] - points[i])
        + span * u * (1 - u) * ((1 - u) * slopes[i] - u * slopes[i + 1])
    )


# Swing, abduction, elbow flexion, inward angle, pronation and clavicle lift.
_REST = (-15.9, 17.95, 20, 28, 10, 0)
_CATCH = (1, 55, 26, 21, 18, 2)
_GLIDE = (22, 66, 45, 24, 23, 5)
# Shared descent mark in the jump and at the seam of the airborne loop.
_DESCENT = (0.026, 10, 14, 0.040, 0.033, 12, 1)


@dataclass(frozen=True)
class _Pose:
    """Root-relative COG rise and sole lift/lead are meters. Angles are degrees."""

    rise: float
    lean: float
    arm: tuple[float, ...]
    tilt: float = 0
    turn: float = 0
    gaze: float = 1
    nod: float = 0
    look: float = 0
    breath: float = 0
    reach: float = 0
    open_hand: float = 0
    lift: float = 0
    lead: float = 0
    pitch: float = 0
    stagger: float = 0


def _idle(f, period, happy):
    angle = math.tau * f / period
    weight, breath = math.sin(angle), math.sin(2 * angle)
    glance = math.sin(angle) * math.sin(0.5 * angle) ** 2
    dip = lift = smile = 0
    if happy:
        # Sink ahead of each buoyant shoulder lift. The second bounce trails off.
        dip, lift, smile = _keys(
            f,
            (
                (0, 0, 0, 0),
                (14, 0, 0, 0),
                (23, 1, 0, 0.17),
                (31, -0.13, 0.86, 0.61),
                (34, -0.06, 1, 0.78),
                (42, 0.62, 0.33, 0.93),
                (51, -0.09, 0.74, 1),
                (59, 0.07, 0.48, 1),
                (73, 0, 0.18, 0.85),
                (102, 0, 0, 0),
                (132, 0, 0, 0),
            ),
        )
    swing, spread, bend, inward, roll, shrug = _REST
    arm = (
        swing + 0.82 * breath + 24 * lift,
        spread + 0.16 * breath + 4.0 * lift + 3.3 * smile,
        bend + breath + 16 * lift,
        inward - 9 * lift - 3 * smile,
        roll + 4 * lift,
        shrug + 1.35 * breath + .65 * lift,
    )
    return _Pose(
        -0.002 + 0.0014 * breath - 0.032 * dip,
        1.35 + 3.0 * dip - 1.7 * smile,
        arm,
        tilt=1.45 * weight + smile,
        turn=1.5 * weight - 2.4 * smile,
        gaze=1 - 0.5 * breath - 4.5 * smile + 2.2 * dip,
        nod=-1.45 * weight - 7.5 * smile,
        look=8 * glance + 5 * smile,
        breath=1.8 * breath,
        reach=1.55 * weight + 3.8 * smile,
        open_hand=0.3 * lift,
    )


def _fall(f):
    phase = math.tau * f / _PERIODS["fall"]
    drift, wave, flutter = math.sin(phase), math.sin(2 * phase), 1 - math.cos(phase)
    rise, lean, gaze, lift, lead, pitch, stagger = _DESCENT
    swing, spread, bend, inward, roll, shrug = _GLIDE
    arm = (
        swing + 7 * drift,
        spread - 4.5 * flutter,
        bend + 5 * wave,
        inward + 4 * drift,
        roll + 4 * flutter,
        shrug + 2 * drift,
    )
    return _Pose(
        rise + 0.0042 * wave,
        lean + 2 * drift,
        arm,
        tilt=1.5 - 2.4 * drift,
        turn=2.1 * wave,
        gaze=gaze - 2 * flutter,
        nod=-2 + 1.6 * wave,
        look=2.8 * drift,
        breath=wave,
        reach=7 + 2 * drift,
        open_hand=0.87 - 0.11 * wave,
        lift=lift + 0.0072 * drift,
        lead=lead + 0.014 * wave,
        pitch=pitch + 3 * wave,
        stagger=stagger - 0.29 * flutter,
    )


def _jump(f):
    # Rapier already owns the vertical trajectory. Launch on the first interval,
    # then draw both knees toward the chest around the physics apex at 0.32 s.
    rise, lean, gaze, lift, lead, pitch, stagger = _keys(
        f,
        (
            (0, -0.016, 8, 4, 0, 0, 0, 0),
            (1, 0.027, 5, 0, 0.010, 0.002, 8, 0.04),
            (2, 0.046, 2, -4, 0.035, 0.009, 13, 0.1),
            (4, 0.038, 9, 0, 0.164, 0.102, 20, 0.38),
            (6, 0.024, 19, 8, 0.298, 0.215, 23, 0.62),
            (9, 0.018, 24, 15, 0.344, 0.284, 25, 0.88),
            (12, 0.013, 19, 17, 0.286, 0.239, 22, 1.08),
            (16, *_DESCENT),
            (19, 0.003, 8, 11, 0.011, 0, 4, 0.15),
            (20, -0.007, 8, 11, 0, 0, 0, 0),
        ),
    )
    arm = tuple(
        _keys(
            f,
            (
                (0, 8, 22, 40, 23, 10, 0),
                (2, 65, 26, 58, 39, 15, 6),
                (4, 108, 32, 71, 57, 28, 6),
                (6, 102, 36, 62, 59, 34, 5),
                (9, 84, 42, 51, 60, 40, 5),
                (12, 59, 54, 45, 43, 35, 6),
                (16, *_GLIDE),
                (20, *_CATCH),
            ),
        )
    )
    return _Pose(
        rise,
        lean,
        arm,
        tilt=1.5 * stagger,
        turn=2.2 * math.sin(math.pi * f / 16) if f < 16 else 0,
        gaze=gaze,
        nod=-2 * stagger,
        reach=7 * stagger,
        open_hand=0.08 + 0.79 * _ease((f - 5) / 8),
        lift=lift,
        lead=lead,
        pitch=pitch,
        stagger=stagger,
    )


def _land(f):
    # The knees catch first, the sternum and hands follow. Return to idle's
    # neutral mark after a small rebound.
    rise, lean, gaze, shift = _keys(
        f,
        (
            (0, -0.007, 8, 11, 0),
            (1, -0.023, 11, 13, 0.2),
            (2, -0.052, 15, 17, 0.4),
            (3, -0.092, 20, 22, 0.6),
            (4, -0.14, 24, 26, 0.75),
            (6, -0.196, 28, 31, 0.95),
            (7, -0.19, 29, 32, 1),
            (11, -0.088, 20, 19, 0.75),
            (17, 0.001, 0.4, -0.7, 0.1),
            (21, -0.002, 1.35, 1, 0),
        ),
    )
    arm = tuple(
        _keys(
            f,
            (
                (0, *_CATCH),
                (2, 0, 46, 23, 28, 23, 4),
                (6, 5, 26, 29, 54, 20, 0),
                (9, 12, 24, 34, 53, 14, -2),
                (14, -5, 21.5, 22, 35, 11, 1),
                (18, -16.4, 18.2, 19, 28, 10, 0.3),
                (21, *_REST),
            ),
        )
    )
    return _Pose(
        rise,
        lean,
        arm,
        tilt=-1.8 * shift,
        turn=3 * shift,
        gaze=gaze,
        reach=4.8 * shift,
        open_hand=0.87 * (1 - _ease(f / 17)),
    )


def _action(rig, name):
    from .control_rig import blend_hand_shapes

    period = _PERIODS[name]
    loop = name in ("fall", "idle", "idle_happy")
    pose = {"jump": _jump, "fall": _fall, "land": _land}.get(name)
    samples = [pose(i) if pose else _idle(i, period, name == "idle_happy") for i in range(period + 1)]
    if loop:
        samples[-1] = samples[0]
    bones = rig.arm.data.bones
    hips = bones["hips"].head_local
    margin = 0.00145
    ground = np.zeros((period + 1, 3))
    contacts = np.repeat([[p.lift == 0] for p in samples], 2, axis=1)
    feet = {}
    for letter, side, sign in _SIDES:
        foot = bones[side + "Foot"].head_local
        sole = rig._soles[letter].points
        pitch = np.array([p.pitch + 4 * sign * p.stagger for p in samples])
        z = np.zeros(period + 1)
        if pitch.any():
            # Counter the toe's arc under free plantar flexion so the lift
            # controls refer to the bottom of the actual boot.
            angle = np.radians(pitch)
            plane = np.stack((np.sin(angle), np.cos(angle)))
            z = -((sole[:, 1:] - np.array(foot)[1:]) @ plane).min(axis=0) - foot.z
        offset = np.array(
            [
                (
                    sign * (0.127 - 0.035 * p.stagger) - foot.x,
                    -foot.y - 0.016 + sign * 0.014 - p.lead + (0.079 - 0.115 * p.lift) * sign * p.stagger,
                    margin + p.lift - sign * 0.012 * p.stagger + z[i],
                )
                for i, p in enumerate(samples)
            ]
        )
        pole = np.array([(sign * (0.23 + 0.20 * p.stagger), -1.18, 0.49) for p in samples])
        pole -= bones["CTRL_Pole_Knee_" + letter].head_local
        yaw = np.full(period + 1, sign * 5.0)
        feet[letter] = _FootTrack(offset, yaw, np.zeros_like(yaw), pitch, pole)

    def body(i):
        p = samples[i]
        fold = _ease((p.lift - 0.08) / 0.25)
        _spine(
            rig,
            (-hips.x, -hips.y, p.rise + margin),
            p.lean,
            p.tilt,
            p.turn,
            gaze=p.gaze,
            look=p.look,
            nod=p.nod,
            breath=p.breath,
            flex=(3 * fold, 29.5 * fold),
        )

    def arms(i):
        p = samples[i]
        swing, spread, bend, inward, roll, shrug = p.arm
        shape = blend_hand_shapes("relaxed", "open_present", p.open_hand)
        for letter, _, sign in _SIDES:
            reach = sign * p.reach
            _arm(
                rig,
                letter,
                swing + reach,
                spread + (0.08 if name.startswith("idle") else 0.48) * reach,
                bend + 0.6 * reach,
                inward,
                roll=roll,
                drag=3 + 5 * p.open_hand,
                shrug=shrug + 0.32 * reach,
            )
            rig.set_hand_shape(letter, shape, scale=1 + 0.05 * p.breath)

    return _bake_motion(
        rig,
        name,
        None,
        _FPS,
        1,
        ground,
        contacts,
        feet,
        body,
        arms,
        loop=loop,
        include_root_motion=False,
        clearance=margin,
        min_flex_deg=8,
        sampled_fk=True,
        meta={"author_tool": "avatar_motion_rig.protagonist_clips", "preset": "explorer"},
    )


def bake_protagonist_clip(arm, name: str, destination: str | Path | None = None) -> AvatarClip:
    """Author a 30 Hz clip on a clean, skinned protagonist-human bind.

    Supported names are walk, run, jump, fall, land, idle and idle_happy.
    The control action stays attached for editing. Only the two gaits carry
    an independent root trajectory. A looping clip includes its closing key.
    """
    if name not in _PERIODS and name not in _GAITS:
        raise ValueError(f"Unknown protagonist clip: {name}")
    from .control_rig import ControlRig

    rig = ControlRig.attach(arm, auto_shoulder=False)
    if set(rig._soles) != {"L", "R"}:
        raise ValueError("Protagonist clips require skinned feet on both sides")
    clip = _stride(rig, name) if name in _GAITS else _action(rig, name)
    if clip.bone_names == CORE_BONES:
        # Match the canonical 56-channel library even on a bind without the optional jaw.
        clip.bone_names = HUMANOID_BONES
        jaw = np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (len(clip.hips_pos), 1, 1))
        clip.rot_xyzw = np.concatenate((clip.rot_xyzw, jaw), axis=1)
    if clip.loop:
        # The baker has already validated angular and positional closure.
        clip.rot_xyzw[-1] = clip.rot_xyzw[0]
        clip.hips_pos[-1] = clip.hips_pos[0]
    if destination is not None:
        save_clip_npz(destination, clip)
    return clip
