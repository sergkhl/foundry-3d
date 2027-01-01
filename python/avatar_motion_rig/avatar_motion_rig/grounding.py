"""Ground a native-rate stride against one or more skinned glTF soles."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

import numpy as np

from ._quat import quat_multiply_xyzw
from .clip_npz import AvatarClip, resample_clip, validate_clip


def _project_keys(gaps, planted, slope, steps):
    """Project the largest subframe violation onto its two adjacent cyclic keys."""
    n = len(planted) // steps
    key, subframe = np.divmod(np.arange(len(planted)), steps)
    mix = subframe / steps
    following = (key + 1) % n
    # Leave 25 microns at both limits for float32 playback. Free feet only
    # have a lower bound. Both feet use the same pelvis translation.
    upper = np.where(planted, 1.975, np.inf)
    delta = np.zeros((n, 3))
    for _ in range(3000):
        shift = delta[key] * (1 - mix[:, None]) + delta[following] * mix[:, None]
        height = gaps + shift[:, :1] + slope * shift[:, 1:]
        error = np.clip(height, 0.025, upper) - height
        tier, i, side = np.unravel_index(np.abs(error).argmax(), error.shape)
        residual = error[tier, i, side]
        if abs(residual) < 0.003:
            return delta
        axis = np.array([1.0, 0.0, 0.0])
        axis[side + 1] = slope[tier, i, side]
        grad = np.outer([1 - mix[i], mix[i]], axis)
        delta[[key[i], following[i]]] += residual * grad / np.sum(grad * grad)
    return None


def ground_stride(
    clip: AvatarClip,
    tiers: Iterable[tuple[object, np.ndarray, np.ndarray]],
    *,
    substeps: int = 32,
) -> AvatarClip:
    """Fit a closed stride to all (skeleton, vertices, dense weights) triples.

    Keep timing, contacts, horizontal travel and loop closure. Return an
    already grounded clip unchanged. Otherwise adjust pelvis height and,
    only if necessary during double support, local ankle pitch. Re-evaluate
    the actual slerped skin after each solve. Check horizontal skate separately
    with verify_clip_grounding on every receiving mesh.
    """
    from .anim_rig_qa import compute_sole_clearances

    validate_clip(clip)
    tiers = tuple(tiers)
    if not tiers:
        raise ValueError("Stride grounding needs at least one mesh tier")
    n = len(clip.hips_pos) - 1
    if not clip.loop or n < 2 or clip.foot_contacts is None or not clip.foot_contacts.any(axis=0).all():
        raise ValueError("Stride grounding needs a closed cycle with contacts on both feet")
    if not all(np.array_equal(track[0], track[-1]) for track in (clip.hips_pos, clip.rot_xyzw, clip.foot_contacts)):
        raise ValueError("Stride grounding requires matching loop endpoints")

    def gaps(dense):
        heights = np.stack([compute_sole_clearances(dense, *rig)[:-1] for rig in tiers]) * 1000.0
        if not np.isfinite(heights).all():
            raise ValueError("Nonfinite sole clearance")
        return heights

    dense = resample_clip(clip, substeps)
    planted = dense.foot_contacts[:-1]

    def grounded(heights):
        return heights.min() >= 0.0 and heights[:, planted].max() < 2.0

    base = gaps(dense)
    if grounded(base):
        return clip

    def adjust(delta):
        # Corrections are in mm and mrad. Repeat key zero at the loop seam.
        shift = delta[np.arange(n + 1) % n]
        hips = clip.hips_pos.copy()
        hips[:, 1] += shift[:, 0] / 1000.0
        if not shift[:, 1:].any():
            return replace(clip, hips_pos=hips)
        feet = [clip.bone_names.index(side + "Foot") for side in ("left", "right")]
        q = clip.rot_xyzw.copy()
        half_angle = shift[:, 1:] / 2000.0
        turn = np.zeros_like(q[:, feet], dtype=float)
        turn[:, :, 0], turn[:, :, 3] = np.sin(half_angle), np.cos(half_angle)
        q[:, feet] = quat_multiply_xyzw(q[:, feet], turn)
        return replace(clip, hips_pos=hips, rot_xyzw=q)

    for pitch_scale in (0.0, 12.0):
        slope = np.zeros_like(base)
        if pitch_scale:
            # Estimate each sole's response to one mrad at its own ankle.
            probe = np.zeros((n, 3))
            probe[:, 1:] = 1.0
            slope = (gaps(resample_clip(adjust(probe), substeps)) - base) * pitch_scale
        delta = _project_keys(base, planted, slope, substeps)
        if delta is None:
            continue
        delta[:, 1:] *= pitch_scale
        if np.abs(delta[:, 0]).max() > 5.0 or np.abs(delta[:, 1:]).max() > np.deg2rad(1) * 1000:
            raise ValueError(f"Excessive stride correction for {clip.clip_name}")
        fitted = adjust(delta)
        if grounded(gaps(resample_clip(fitted, substeps))):
            validate_clip(fitted)
            return fitted
    raise ValueError(f"Cannot ground {clip.clip_name} on all mesh tiers")
