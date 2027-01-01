"""Check and ground the avatar on its actual skinned soles, between keys as well.

Delegates quaternion math, resampling, glTF FK sole clearance, and substep
motion QA to avatar_motion_rig.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from anatomy import skeleton
from avatar_motion_rig._quat import quat_conjugate_xyzw, quat_multiply_xyzw
from avatar_motion_rig.anim_rig_qa import (
    compute_sole_clearances,
    verify_clip_grounding,
    verify_clips_folder,
)
from avatar_motion_rig.clip_npz import load_clip_npz, resample_clip, sample_clip, save_clip_npz
from avatar_motion_rig.grounding import ground_stride
from avatar_motion_rig.locomotion import (
    CANONICAL_GAITS,
    RUN_TARGET_HZ,
    LocomotionProfile,
    _contact_step,
    get_locomotion_profile,
)

# Shared single-source-of-truth delegates kept under historic module names for scripts.
sample = sample_clip
resample = resample_clip
multiply = quat_multiply_xyzw


def soles(clip, rig, v, weights, support=None, tracks=None):
    """Independent batched glTF FK sole clearance (delegated to anim_rig_qa)."""
    return compute_sole_clearances(clip, skeleton(rig), v, weights, support=support, tracks=tracks)


def stabilize_run(clip, rig, body):
    """Remove integrated horizontal toe-roll drift while keeping hips in place.

    Derives the horizontal correction from loaded sole vertices at native,
    8x and 32x sample times, fading smoothly in flight so the stride and loop
    endpoints remain unchanged.
    """
    sk = skeleton(rig)
    corrections = []
    for rate in (1, 8, 32):
        dense = resample_clip(clip, rate)
        tracks = []
        compute_sole_clearances(dense, sk, body["v"], body["w"], tracks=tracks)
        offset = np.zeros((len(dense.hips_pos), 2))
        for side, xyz in enumerate(tracks):
            plant = dense.foot_contacts[:, side]
            for i in np.flatnonzero(plant[1:] & plant[:-1]) + 1:
                offset[i] = offset[i - 1] - _contact_step(xyz[i - 1], xyz[i])
        corrections.append(offset[::rate])
    centers = np.flatnonzero(clip.foot_contacts.any(axis=1))
    delta = np.mean(corrections, axis=0)
    root = clip.root_pos.copy()
    for channel, idx, sign in ((0, 0, 1), (1, 2, -1)):
        shift = np.interp(np.arange(len(delta)), centers, delta[centers, channel], period=len(delta) - 1)
        root[:, idx] += sign * (shift - shift[0])
    return replace(clip, root_pos=root)


def ground(
    clip,
    rig,
    body,
    *,
    profile: LocomotionProfile | None = None,
    run_target_hz: float = RUN_TARGET_HZ,
):
    """Fit the native keys at 32x, resampling only a lower-rate run."""
    if clip.clip_name not in CANONICAL_GAITS:
        return clip
    target_hz = float(profile.default_fps if profile is not None else run_target_hz)
    sk = skeleton(rig)
    if clip.clip_name == "run" and float(clip.fps) < target_hz - 1e-6:
        ratio = round(target_hz / float(clip.fps))
        if ratio > 1 and abs(float(clip.fps) * ratio - target_hz) < 1e-4:
            clip = resample_clip(clip, ratio)
    geometry = sk, body["v"], body["w"]
    clip = ground_stride(clip, [geometry])
    report = verify_clip_grounding(clip, *geometry, substeps=32, strict_walk=True, strict_lean=True)
    if clip.clip_name == "run" and not report["checks"]["max_skate_mm"]:
        clip = stabilize_run(clip, rig, body)
        report = verify_clip_grounding(clip, *geometry, substeps=32, strict_walk=True, strict_lean=True)
    if not report["ok"]:
        raise ValueError(f"{clip.clip_name} failed 32x motion QA: {report['checks']}")
    return clip


def verify_motion(folder, rig, body, *, substeps: int = 8):
    """Delegate folder-wide 8x FK sole grounding and biomechanical QA to anim_rig_qa."""
    return verify_clips_folder(folder, skeleton(rig), body, substeps=substeps, strict_walk=True, strict_lean=True)


def write_clips(
    folder,
    rig,
    body,
    output,
    *,
    preset: str = "explorer",
    run_target_hz: float = RUN_TARGET_HZ,
):
    """Write grounded clips using parameterized canonical locomotion profiles and verify."""
    output.mkdir(exist_ok=True, parents=True)
    profiles = {
        mode: get_locomotion_profile(preset, mode, default_fps=run_target_hz if mode == "run" else 30.0)
        for mode in CANONICAL_GAITS
    }
    for path in sorted(folder.glob("*.npz")):
        clip = load_clip_npz(path)
        profile = profiles.get(clip.clip_name)
        grounded = ground(clip, rig, body, profile=profile, run_target_hz=run_target_hz)
        save_clip_npz(output / path.name, grounded)
    return verify_motion(output, rig, body)


BONUS = ("turn_left", "turn_right", "wave")


def preserve_actions(folder, reference, rig, body):
    """Retarget the three GLB-only performances on the previous public base."""
    from avatar_rig_kit._tooling import read_glb

    doc = read_glb(reference)
    neutral = load_clip_npz(folder / "corrected" / "idle.npz")
    existing = {a["name"]: a for a in doc.data["animations"]}
    out = folder / "gestures"
    out.mkdir(exist_ok=True)
    for name in BONUS:
        take = existing[name]
        tracks = {}
        for channel in take["channels"]:
            node = doc.data["nodes"][channel["target"]["node"]]["name"]
            sampler = take["samplers"][channel["sampler"]]
            tracks[node, channel["target"]["path"]] = doc.array(sampler["output"])
        pos = tracks["hips", "translation"].copy()
        rotations = np.zeros((len(pos), len(neutral.bone_names), 4), np.float32)
        rotations[:, :, 3] = 1
        for i, bone in enumerate(neutral.bone_names):
            if (bone, "rotation") in tracks:
                rotations[:, i] = tracks[bone, "rotation"]
        clip = replace(
            neutral,
            clip_name=name,
            rot_xyzw=rotations,
            hips_pos=pos,
            loop=False,
            foot_contacts=None,
            meta={"in_place": False, "author_tool": "avatar_motion_rig"},
        )
        if not take["extras"].get("refittedClavicle"):
            # Conserve the net humeral rotation when transferring excess
            # clavicle swing out of the two pivot turns and the wave.
            for side in ("left", "right"):
                a = rotations[:, neutral.bone_names.index(side + "Shoulder")]
                u = rotations[:, neutral.bone_names.index(side + "UpperArm")]
                goal = quat_multiply_xyzw(a, u)
                limit = np.sin(np.deg2rad(8.0) / 2)
                a[:, :3] *= (limit / np.maximum(limit, np.linalg.norm(a[:, :3], axis=1)))[:, None]
                a[:, 3] = np.sqrt(1.0 - np.sum(a[:, :3] ** 2, axis=1))
                u[:] = quat_multiply_xyzw(quat_conjugate_xyzw(a), goal).astype(np.float32)
            pos[:, 1] += 0.0014 - soles(clip, rig, body["v"], body["w"]).min(1)
        save_clip_npz(out / (name + ".npz"), clip)


def animation_tracks(clip):
    """In-place GLB tracks. Record the distance removed from the root in extras."""
    extras = {"fps": clip.fps, "loop": clip.loop, "schema": "avatar-clip-npz-v1"}
    tracks = {("hips", "translation"): clip.hips_pos}
    if clip.clip_name in BONUS:
        extras["refittedClavicle"] = True
    if clip.root_pos is not None:
        root = clip.root_pos.copy()
        extras["strideMeters"] = float(root[-1, 2])
        root -= np.linspace(0.0, 1.0, len(root))[:, None] * root[-1].astype(float)
        tracks["root", "translation"] = root
    for bone, q in zip(clip.bone_names, clip.rot_xyzw.transpose(1, 0, 2), strict=True):
        # The runtime pins root orientation even for a straight stride.
        if (bone == "root" and clip.clip_name in CANONICAL_GAITS) or np.any(q[:, :3] != 0):
            tracks[bone, "rotation"] = q
    return tracks, extras
