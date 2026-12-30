"""Check and ground the avatar on its actual skinned soles, between keys as well.

Delegates quaternion math, resampling, glTF FK sole clearance, and 8x substep
motion QA to avatar_motion_rig so there is one single source of truth.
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

    Derives the horizontal correction from loaded sole vertices at both native
    and 8x interpolated times, fading smoothly in flight so the stride and loop
    endpoints remain unchanged.
    """
    sk = skeleton(rig)
    corrections = []
    for rate in (1, 8):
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
    for channel, idx, sign in ((0, 0, 1), (1, 2, -1)):
        clip.root_pos[:, idx] += sign * np.interp(np.arange(len(delta)), centers, delta[centers, channel])
    return clip


def ground(
    clip,
    rig,
    body,
    *,
    profile: LocomotionProfile | None = None,
    run_target_hz: float = RUN_TARGET_HZ,
):
    """Ground canonical 2-gait locomotion clips targeting Wave 1's 60 Hz run contract.

    Native 30 Hz walk and 60 Hz run clips from avatar_motion_rig.locomotion
    already pass 8x substep sole grounding and are preserved without upsampling
    or directory-name workarounds. If a lower-rate run clip is provided, refine
    it cleanly to run_target_hz (60 Hz) and settle any residual sole clearance.
    """
    if clip.clip_name not in CANONICAL_GAITS:
        return clip
    target_hz = float(profile.default_fps if profile is not None else run_target_hz)
    sk = skeleton(rig)
    if clip.clip_name == "run":
        if float(clip.fps) < target_hz - 1e-6:
            ratio = round(target_hz / float(clip.fps))
            if ratio > 1 and abs(float(clip.fps) * ratio - target_hz) < 1e-4:
                clip = resample_clip(clip, ratio)
        report = verify_clip_grounding(clip, sk, body["v"], body["w"], substeps=8)
        m = report["metrics"]
        if m["minHeightMm"] < 0.0 or m["maxPlantMm"] >= 2.0:
            gap = compute_sole_clearances(clip, sk, body["v"], body["w"]).min(1)
            plant = clip.foot_contacts.any(axis=1)
            correction = np.interp(np.arange(len(gap)), np.flatnonzero(plant), gap[plant])
            clip.hips_pos[:, 1] += 0.00125 - np.minimum(gap, correction)
            if clip.loop:
                clip.hips_pos[-1] = clip.hips_pos[0]
        if m["maxSkateMm"] >= 2.0:
            clip = stabilize_run(clip, rig, body)
        return clip

    # Canonical walk: preserve native grounded keys unless sub-mm adjustment is needed.
    report = verify_clip_grounding(clip, sk, body["v"], body["w"], substeps=8)
    m = report["metrics"]
    if m["minHeightMm"] < 0.0 or m["maxPlantMm"] >= 2.0:
        gap_m = compute_sole_clearances(clip, sk, body["v"], body["w"]).min(1)
        shift = max(0.00025 - float(m["minHeightMm"]) * 1e-3, 0.0)
        if shift == 0.0 and m["maxPlantMm"] >= 2.0:
            shift = 0.0015 - float(gap_m[clip.foot_contacts.any(axis=1)].max())
        clip.hips_pos[:, 1] += shift
        if clip.loop:
            clip.hips_pos[-1] = clip.hips_pos[0]
    return clip


def verify_motion(folder, rig, body, *, substeps: int = 8):
    """Delegate folder-wide 8x FK sole grounding and biomechanical QA to anim_rig_qa."""
    return verify_clips_folder(folder, skeleton(rig), body, substeps=substeps)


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
        if np.any(q[:, :3] != 0):
            tracks[bone, "rotation"] = q
    return tracks, extras
