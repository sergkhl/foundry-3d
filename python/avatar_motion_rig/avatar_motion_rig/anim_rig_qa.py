"""Motion QA for AvatarClipNPZ v1, pure-NumPy glTF FK grounding, and Blender 5.3 playback.

The numeric, glTF FK sole-grounding, trunk-lean, stance-window transition, and
telemetry export checks import only NumPy and Python stdlib. For evaluated mesh
collisions and Blender playback checks call run_qa inside Blender.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Mapping, Sequence
from itertools import batched
from pathlib import Path

import numpy as np

from ._quat import (
    normalize_quat,
    quat_chord_angle_deg,
    quat_dot_angle_deg,
    quat_magnitude_deg,
    quat_xyzw_to_matrix,
)
from .clip_npz import (
    DIGITS,
    AvatarClip,
    check_loop_closure,
    load_clip_npz,
    resample_clip,
    validate_channels,
)
from .gait_timing import GaitTransitionSchedule, is_in_stance_window
from .locomotion import _contact_step

# Local rotation magnitudes in degrees from the normalized T-pose. Joint
# direction (in particular a reversed knee) is checked on the evaluated rig.
JOINT_LIMITS_DEG = {
    "spine": 55,
    "chest": 55,
    "upperChest": 65,
    "neck": 80,
    "head": 100,
    "jaw": 45,
    **{
        side + part: limit
        for side in ("left", "right")
        for part, limit in {
            "Eye": 50,
            "Shoulder": 75,
            "UpperArm": 180,
            "LowerArm": 160,
            "Hand": 110,
            "UpperLeg": 145,
            "LowerLeg": 158,
            "Foot": 85,
            "Toes": 70,
            **{part: 105 for chain in DIGITS.values() for part in chain},
        }.items()
    },
}

_KNEE_SPEED_30FPS = {"walk": 12.0, "run": 18.0}
_PLAYBACK_SKATE_M = 0.005
_FK_JOINTS = (
    "chest",
    "neck",
    *(s + p for s in ("left", "right") for p in ("Shoulder", "UpperArm", "LowerArm", "Hand")),
)

# Strictly positive forward chest pitch bounds (+Y tilted toward +Z in glTF).
# General bounds validate both procedural and captured locomotion without
# accepting vertical/backward lean (< 2 deg) or over-hunched posture (> 22 deg).
TRUNK_LEAN_BOUNDS_DEG: dict[str, tuple[float, float]] = {
    "walk": (2.0, 14.0),
    "run": (2.0, 22.0),
    "transition": (2.0, 22.0),
}
STRICT_TRUNK_LEAN_BOUNDS_DEG: dict[str, tuple[float, float]] = {
    "walk": (4.0, 9.0),
    "run": (12.0, 18.0),
    "transition": (2.0, 22.0),
}
_TRUNK_CHAIN = ("hips", "spine", "chest", "upperChest")

TELEMETRY_FIELDS = (
    "frame",
    "time_s",
    "cycles",
    "phase",
    "cycle_duration_s",
    "upper_run",
    "lower_run",
    "left_knee_deg",
    "right_knee_deg",
    "left_sole_mm",
    "right_sole_mm",
    "chest_pitch_deg",
    "left_contact",
    "right_contact",
)


def _is_transition_clip(clip_name: str) -> bool:
    return clip_name.startswith("transition")


def _locomotion_mode(clip_name: str) -> str | None:
    if clip_name in _KNEE_SPEED_30FPS:
        return clip_name
    if _is_transition_clip(clip_name):
        return "transition"
    return None


def _normalize_rig(rig) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    """Normalize a Skeleton-like object, rig.npz mapping, or (names, parents, rest) tuple."""
    if hasattr(rig, "names") and hasattr(rig, "parents") and hasattr(rig, "rest"):
        names = tuple(str(n) for n in rig.names)
        parents = np.asarray(rig.parents, dtype=np.intp)
        rest = np.asarray(rig.rest, dtype=np.float64)
        return names, parents, rest
    if isinstance(rig, Mapping):
        names = tuple(str(n) for n in rig["names"])
        name_to_idx = {n: i for i, n in enumerate(names)}
        raw_parents = rig["parents"]
        parents = np.array(
            [
                int(p)
                if isinstance(p, (int, np.integer))
                else (name_to_idx[str(p)] if str(p) else -1)
                for p in raw_parents
            ],
            dtype=np.intp,
        )
        if "rest" in rig:
            rest = np.asarray(rig["rest"], dtype=np.float64)
        else:
            positions = np.asarray(rig["positions"], dtype=np.float64)
            rest = np.broadcast_to(np.eye(4, dtype=np.float64), (len(names), 4, 4)).copy()
            rest[:, :3, 3] = positions
        return names, parents, rest
    if isinstance(rig, tuple) and len(rig) == 3:
        names, parents, rest = rig
        return tuple(str(n) for n in names), np.asarray(parents, dtype=np.intp), np.asarray(rest, np.float64)
    raise TypeError("Expected a Skeleton-like object, rig mapping, or (names, parents, rest) tuple")


def compute_joint_fk(
    clip: AvatarClip, rig
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute ground-frame glTF joint world positions (F, 3) and rotations (F, 3, 3)."""
    names, parents, rest = _normalize_rig(rig)
    n_frames = len(clip.hips_pos)
    bone_idx = {name: i for i, name in enumerate(clip.bone_names)}
    rotations = quat_xyzw_to_matrix(clip.rot_xyzw)
    eye3 = np.broadcast_to(np.eye(3, dtype=np.float64), (n_frames, 3, 3))
    hips_idx = names.index("hips") if "hips" in names else -1
    hips_delta = clip.hips_pos.astype(np.float64) - rest[hips_idx, :3, 3] if hips_idx >= 0 else None

    cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _eval(index: int) -> tuple[np.ndarray, np.ndarray]:
        if index not in cache:
            name = names[index]
            local_r = rotations[:, bone_idx[name]] if name in bone_idx else eye3
            pos_rest = rest[index, :3, 3]
            parent = int(parents[index])
            if parent >= 0:
                p_xyz, p_rot = _eval(parent)
                rel = pos_rest - rest[parent, :3, 3]
                xyz = p_xyz + np.einsum("fij,j->fi", p_rot, rel)
                rot = p_rot @ local_r
            else:
                xyz = np.broadcast_to(pos_rest, (n_frames, 3)).copy()
                rot = local_r.copy()
            if index == hips_idx and hips_delta is not None:
                xyz = xyz + hips_delta
            cache[index] = (xyz, rot)
        return cache[index]

    positions: dict[str, np.ndarray] = {}
    orientations: dict[str, np.ndarray] = {}
    for idx, name in enumerate(names):
        xyz, rot = _eval(idx)
        positions[name] = xyz
        orientations[name] = rot
    return positions, orientations


def _leg_angles(positions) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Anatomical knee flexion and signed sagittal shin angle (+Z forward, +Y up)."""
    knees, shins = {}, {}
    for side in ("left", "right"):
        names = [side + part for part in ("UpperLeg", "LowerLeg", "Foot")]
        if not all(name in positions for name in names):
            raise ValueError(f"Anatomical QA requires the complete {side} leg chain")
        hip, knee, ankle = (positions[name] for name in names)
        thigh, shin = knee - hip, ankle - knee
        for vector in (thigh, shin):
            if not np.isfinite(vector).all() or np.any(np.linalg.norm(vector, axis=1) < 1e-8):
                raise ValueError(f"Invalid {side} leg geometry")
        knees[side] = np.degrees(
            np.arctan2(np.linalg.norm(np.cross(thigh, shin), axis=1), np.sum(thigh * shin, axis=1))
        )
        shins[side] = np.degrees(np.arctan2(shin[:, 2], -shin[:, 1]))
    return knees, shins


def compute_knee_flex_deg(clip: AvatarClip, rig=None) -> dict[str, np.ndarray]:
    """Compute anatomical 3D flexion with a rig, or local rotation for a wire-only check."""
    if rig is not None:
        return _leg_angles(compute_joint_fk(clip, rig)[0])[0]
    sides = ("left", "right")
    bone_idx = {name: i for i, name in enumerate(clip.bone_names)}
    out = {}
    for side in sides:
        name = side + "LowerLeg"
        if name in bone_idx:
            out[side] = quat_magnitude_deg(clip.rot_xyzw[:, bone_idx[name]])
        else:
            out[side] = np.zeros(len(clip.hips_pos), dtype=np.float64)
    return out


def compute_trunk_pitch_deg(
    clip: AvatarClip,
    rig=None,
    *,
    bones: Sequence[str] = ("spine", "chest", "upperChest"),
) -> dict[str, np.ndarray]:
    """Compute forward trunk pitch (+Y tilted toward +Z in glTF) in degrees per frame."""
    if rig is not None:
        _, orientations = compute_joint_fk(clip, rig)
        out: dict[str, np.ndarray] = {}
        for name in bones:
            if name in orientations:
                up = orientations[name][:, :, 1]
                out[name] = np.degrees(np.arctan2(up[:, 2], up[:, 1]))
        return out

    # Clip-only fallback along the canonical VRM-Core spine chain (root-local).
    n_frames = len(clip.hips_pos)
    bone_idx = {name: i for i, name in enumerate(clip.bone_names)}
    rotations = quat_xyzw_to_matrix(clip.rot_xyzw)
    accum = np.broadcast_to(np.eye(3, dtype=np.float64), (n_frames, 3, 3)).copy()
    world_rots: dict[str, np.ndarray] = {}
    for name in _TRUNK_CHAIN:
        if name in bone_idx:
            accum = accum @ rotations[:, bone_idx[name]]
            world_rots[name] = accum.copy()
    out = {}
    for name in bones:
        if name in world_rots:
            up = world_rots[name][:, :, 1]
            out[name] = np.degrees(np.arctan2(up[:, 2], up[:, 1]))
    return out


def check_trunk_lean(
    clip: AvatarClip,
    *,
    rig=None,
    bone: str = "chest",
    bounds_deg: tuple[float, float] | None = None,
    strict: bool = False,
) -> dict:
    """Verify strictly positive forward trunk pitch within mode-appropriate bounds."""
    mode = _locomotion_mode(clip.clip_name) or "transition"
    table = STRICT_TRUNK_LEAN_BOUNDS_DEG if strict else TRUNK_LEAN_BOUNDS_DEG
    lo, hi = table[mode] if bounds_deg is None else (float(bounds_deg[0]), float(bounds_deg[1]))
    if not (np.isfinite(lo) and np.isfinite(hi) and lo <= hi):
        raise ValueError("Invalid trunk lean bounds")
    pitches = compute_trunk_pitch_deg(clip, rig)
    selected = bone if bone in pitches else next((b for b in ("chest", "upperChest", "spine") if b in pitches), None)
    if selected is None:
        return {
            "ok": False,
            "bone": None,
            "bounds_deg": [lo, hi],
            "min_deg": 0.0,
            "mean_deg": 0.0,
            "max_deg": 0.0,
            "strictly_positive": False,
            "by_bone": {},
        }
    series = pitches[selected]
    lo_val, mean_val, hi_val = float(series.min()), float(series.mean()), float(series.max())
    strictly_positive = lo_val > 0.0
    in_bounds = lo_val >= lo - 1e-5 and hi_val <= hi + 1e-5
    return {
        "ok": bool(strictly_positive and in_bounds),
        "bone": selected,
        "bounds_deg": [lo, hi],
        "min_deg": lo_val,
        "mean_deg": mean_val,
        "max_deg": hi_val,
        "strictly_positive": strictly_positive,
        "by_bone": {
            name: {"min": float(vals.min()), "mean": float(vals.mean()), "max": float(vals.max())}
            for name, vals in pitches.items()
        },
    }


def compute_sole_clearances(
    clip: AvatarClip,
    rig,
    vertices: np.ndarray,
    weights: np.ndarray,
    *,
    support: np.ndarray | None = None,
    tracks: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Batched glTF FK sole clearance in meters (F, 2) for (left, right) skinned feet.

    Optionally marks lowest sole vertices in `support` and appends Blender-space
    sole tracks `(F, V_side, 3)` to `tracks` for `check_foot_motion`.
    """
    names, parents, rest = _normalize_rig(rig)
    v = np.asarray(vertices, dtype=np.float64)
    w_all = np.asarray(weights, dtype=np.float64)
    hip = names.index("hips")
    rotations = quat_xyzw_to_matrix(clip.rot_xyzw)
    bone_idx = {name: i for i, name in enumerate(clip.bone_names)}
    inv_rest = np.linalg.inv(rest)
    cache: dict[int, np.ndarray] = {}

    def _fk(index: int) -> np.ndarray:
        if index not in cache:
            name = names[index]
            t = np.broadcast_to(np.eye(4, dtype=np.float64), (len(rotations), 4, 4)).copy()
            if name in bone_idx:
                t[:, :3, :3] = rotations[:, bone_idx[name]]
            t = rest[index] @ t @ inv_rest[index]
            parent = int(parents[index])
            if parent >= 0:
                t = _fk(parent) @ t
            cache[index] = t
        return cache[index]

    result = []
    for side, sign in (("left", 1), ("right", -1)):
        foot = names.index(side + "Foot")
        ix = (sign * v[:, 0] > 0) & (v[:, 1] <= 1.35 * rest[foot, 1, 3])
        if not ix.any():
            raise ValueError(f"No skinned sole vertices found for {side} foot")
        points = np.column_stack((v[ix], np.ones(int(ix.sum()), dtype=np.float64)))
        w = w_all[ix]
        channels = np.flatnonzero(w.max(0) > 0)
        matrices = np.stack([_fk(int(c))[:, 1, :] for c in channels], axis=1)
        homogeneous = (points[:, None, :] * w[:, channels, None]).reshape(len(points), -1)
        clearance = matrices.reshape(len(matrices), -1) @ homogeneous.T
        if tracks is not None:
            fk3 = np.stack([_fk(int(c))[:, :3, :] for c in channels], axis=2)
            world = fk3.reshape(-1, homogeneous.shape[1]) @ homogeneous.T
            world = world.reshape(len(matrices), 3, -1).transpose(0, 2, 1)
            world += (clip.hips_pos - rest[hip, :3, 3])[:, None]
            if clip.root_pos is not None:
                world += clip.root_pos[:, None]
            tracks.append(world[:, :, (0, 2, 1)] * [1, -1, 1])
        if support is not None:
            support[np.flatnonzero(ix)[clearance.argmin(1)]] = True
        gaps = clearance.min(1)
        result.append(gaps + clip.hips_pos[:, 1] - rest[hip, 1, 3])
    return np.column_stack(result)


def check_stance_window_transition(
    sole_heights_mm: np.ndarray,
    lower_weights: np.ndarray,
    *,
    foot_contacts: np.ndarray | None = None,
    phases: np.ndarray | None = None,
    stance_window: tuple[float, float] | None = None,
    max_stance_gap_mm: float = 2.0,
    min_swing_clearance_mm: float | None = None,
    stance_side: str = "either",
    require_active: bool = True,
) -> dict:
    """Verify lower-body blend (0 < lower_weight < 1) occurs only during contralateral stance.

    In single support, the loaded stance foot must remain below max_stance_gap_mm (< 2 mm)
    while the opposite foot swings cleanly off the ground. Supports 'left', 'right', or
    'either' foot gating (for asymmetric walk <-> run transitions).
    """
    if stance_side not in ("left", "right", "either"):
        raise ValueError("stance_side must be 'left', 'right', or 'either'")
    heights = np.asarray(sole_heights_mm, dtype=np.float64)
    lower = np.asarray(lower_weights, dtype=np.float64)
    if heights.ndim != 2 or heights.shape[1] != 2 or not np.isfinite(heights).all():
        raise ValueError("Expected finite sole_heights_mm of shape (F, 2)")
    if lower.shape != (len(heights),) or not np.isfinite(lower).all():
        raise ValueError("Expected finite lower_weights matching frame count")
    if foot_contacts is not None:
        contacts = np.asarray(foot_contacts, dtype=bool)
        if contacts.shape != heights.shape:
            raise ValueError("foot_contacts shape must match sole_heights_mm")
    else:
        contacts = None

    active = (lower > 0.0) & (lower < 1.0)
    active_ids = np.flatnonzero(active)
    if len(active_ids) == 0:
        return {
            "ok": not require_active,
            "active_samples": 0,
            "violation_count": 0,
            "first_violation_sample": None,
            "max_stance_sole_gap_mm": 0.0,
            "min_swing_sole_gap_mm": 0.0,
            "double_support_violations": 0,
            "flight_violations": 0,
            "window_violations": 0,
        }

    h_act = heights[active_ids]
    if stance_side == "left":
        stance_gap = h_act[:, 0]
        swing_gap = h_act[:, 1]
    elif stance_side == "right":
        stance_gap = h_act[:, 1]
        swing_gap = h_act[:, 0]
    else:
        left_lower = h_act[:, 0] <= h_act[:, 1]
        stance_gap = np.where(left_lower, h_act[:, 0], h_act[:, 1])
        swing_gap = np.where(left_lower, h_act[:, 1], h_act[:, 0])

    stance_ok = (stance_gap >= -1e-6) & (stance_gap < max_stance_gap_mm)
    swing_ok = (
        np.ones(len(active_ids), dtype=bool)
        if min_swing_clearance_mm is None
        else (swing_gap > min_swing_clearance_mm)
    )

    double_support = 0
    flight = 0
    contact_ok = np.ones(len(active_ids), dtype=bool)
    if contacts is not None:
        c_act = contacts[active_ids]
        counts = c_act.sum(axis=1)
        double_support = int(np.count_nonzero(counts == 2))
        flight = int(np.count_nonzero(counts == 0))
        if stance_side == "left":
            contact_ok = (counts == 1) & c_act[:, 0]
        elif stance_side == "right":
            contact_ok = (counts == 1) & c_act[:, 1]
        else:
            contact_ok = counts == 1
            # When contacts specify the planted side, measure that exact side's gap.
            single = counts == 1
            if np.any(single):
                planted_col = np.where(c_act[single, 0], 0, 1)
                swing_col = 1 - planted_col
                rows = np.flatnonzero(single)
                stance_gap = stance_gap.copy()
                swing_gap = swing_gap.copy()
                stance_gap[rows] = h_act[rows, planted_col]
                swing_gap[rows] = h_act[rows, swing_col]
                stance_ok = (stance_gap >= -1e-6) & (stance_gap < max_stance_gap_mm)
                if min_swing_clearance_mm is not None:
                    swing_ok = swing_gap > min_swing_clearance_mm

    window_ok = np.ones(len(active_ids), dtype=bool)
    if phases is not None and stance_window is not None:
        ph = np.asarray(phases, dtype=np.float64)[active_ids]
        if stance_side == "left":
            window_ok = np.asarray(is_in_stance_window(ph, stance_window), dtype=bool)
        elif stance_side == "right":
            window_ok = np.asarray(is_in_stance_window((ph + 0.5) % 1.0, stance_window), dtype=bool)
        else:
            in_left = np.asarray(is_in_stance_window(ph, stance_window), dtype=bool)
            in_right = np.asarray(is_in_stance_window((ph + 0.5) % 1.0, stance_window), dtype=bool)
            window_ok = in_left | in_right

    valid = stance_ok & swing_ok & contact_ok & window_ok
    bad = active_ids[~valid]
    return {
        "ok": len(bad) == 0,
        "active_samples": len(active_ids),
        "violation_count": len(bad),
        "first_violation_sample": int(bad[0]) if len(bad) else None,
        "max_stance_sole_gap_mm": float(stance_gap.max()),
        "min_swing_sole_gap_mm": float(swing_gap.min()),
        "double_support_violations": double_support,
        "flight_violations": flight,
        "window_violations": int(np.count_nonzero(~window_ok)),
    }


def _schedule_from_meta(clip: AvatarClip) -> GaitTransitionSchedule | None:
    raw = (clip.meta or {}).get("transition_schedule")
    if not isinstance(raw, Mapping):
        return None
    return GaitTransitionSchedule(
        start_duration=float(raw["start_duration"]),
        end_duration=float(raw["end_duration"]),
        t_start=float(raw["t_start"]),
        t_end=float(raw["t_end"]),
        upper_lead_cycles=float(raw.get("upper_lead_cycles", 0.7)),
        stance_window=tuple(raw.get("stance_window", (0.11, 0.245))),
        lower_cycle=raw.get("lower_cycle"),
        upper_span_cycles=raw.get("upper_span_cycles"),
    )


def extract_kinematic_telemetry(
    clip: AvatarClip,
    *,
    rig=None,
    vertices: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    schedule: GaitTransitionSchedule | None = None,
) -> list[dict[str, float | int | None]]:
    """Extract per-frame kinematic telemetry rows suitable for CSV or JSON export."""
    n = len(clip.hips_pos)
    times = np.arange(n, dtype=np.float64) / float(clip.fps)
    sched = schedule if schedule is not None else _schedule_from_meta(clip)
    if sched is not None:
        sample = sched.evaluate(times)
        cycles = np.asarray(sample.cycles, dtype=np.float64)
        phase = np.asarray(sample.phase, dtype=np.float64)
        duration = np.asarray(sample.cycle_duration_s, dtype=np.float64)
        upper_run = np.asarray(sample.upper_weight, dtype=np.float64)
        lower_run = np.asarray(sample.lower_weight, dtype=np.float64)
    else:
        total_s = float(times[-1]) if n > 1 and times[-1] > 0 else 1.0 / float(clip.fps)
        duration = np.full(n, total_s, dtype=np.float64)
        cycles = times / total_s
        phase = np.mod(cycles, 1.0)
        flag = 1.0 if clip.clip_name == "run" else 0.0
        upper_run = np.full(n, flag, dtype=np.float64)
        lower_run = np.full(n, flag, dtype=np.float64)

    knees = compute_knee_flex_deg(clip, rig)
    trunk = compute_trunk_pitch_deg(clip, rig)
    chest_key = next((b for b in ("chest", "upperChest", "spine") if b in trunk), None)
    chest_pitch = trunk[chest_key] if chest_key is not None else np.zeros(n, dtype=np.float64)

    sole_mm: np.ndarray | None = None
    if rig is not None and vertices is not None and weights is not None:
        sole_mm = 1e3 * compute_sole_clearances(clip, rig, vertices, weights)
    elif rig is not None:
        positions, _ = compute_joint_fk(clip, rig)
        names, _, rest = _normalize_rig(rig)
        if "leftFoot" in positions and "rightFoot" in positions:
            left_rest_y = rest[names.index("leftFoot"), 1, 3]
            right_rest_y = rest[names.index("rightFoot"), 1, 3]
            sole_mm = 1e3 * np.column_stack(
                (positions["leftFoot"][:, 1] - left_rest_y, positions["rightFoot"][:, 1] - right_rest_y)
            )

    rows: list[dict[str, float | int | None]] = []
    for i in range(n):
        left_c = int(clip.foot_contacts[i, 0]) if clip.foot_contacts is not None else 0
        right_c = int(clip.foot_contacts[i, 1]) if clip.foot_contacts is not None else 0
        rows.append(
            {
                "frame": i,
                "time_s": float(times[i]),
                "cycles": float(cycles[i]),
                "phase": float(phase[i]),
                "cycle_duration_s": float(duration[i]),
                "upper_run": float(upper_run[i]),
                "lower_run": float(lower_run[i]),
                "left_knee_deg": float(knees["left"][i]),
                "right_knee_deg": float(knees["right"][i]),
                "left_sole_mm": float(sole_mm[i, 0]) if sole_mm is not None else None,
                "right_sole_mm": float(sole_mm[i, 1]) if sole_mm is not None else None,
                "chest_pitch_deg": float(chest_pitch[i]),
                "left_contact": left_c,
                "right_contact": right_c,
            }
        )
    return rows


def write_telemetry_csv(path: str | Path, rows: Sequence[Mapping[str, object]]) -> Path:
    """Write per-frame kinematic telemetry rows to CSV."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(TELEMETRY_FIELDS)
        for row in rows:
            formatted = []
            for key in TELEMETRY_FIELDS:
                val = row.get(key)
                if val is None:
                    formatted.append("")
                elif isinstance(val, (int, np.integer)) and not isinstance(val, bool):
                    formatted.append(str(int(val)))
                else:
                    formatted.append(f"{float(val):.15g}")
            writer.writerow(formatted)
    return dest


def write_telemetry_json(path: str | Path, rows: Sequence[Mapping[str, object]]) -> Path:
    """Write per-frame kinematic telemetry rows to deterministic finite JSON."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(list(rows), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return dest


def _locomotion_qa(clip: AvatarClip, checks: dict, metrics: dict) -> None:
    """Measure local rotations on the wire, including the final step into the loop seam."""
    q = normalize_quat(clip.rot_xyzw)
    tracks = dict(zip(clip.bone_names, q.swapaxes(0, 1), strict=True))
    steps = quat_chord_angle_deg(q[1:], q[:-1])
    peak = dict(zip(clip.bone_names, steps.max(axis=0, initial=0.0), strict=True))
    knees = ("leftLowerLeg", "rightLowerLeg")
    limit = _KNEE_SPEED_30FPS[clip.clip_name] * 30.0 / float(clip.fps)
    speed = max(float(peak.get(name, 0.0)) for name in knees)
    metrics["max_knee_vel_deg_per_frame"] = speed
    metrics["knee_vel_limit_deg_per_frame"] = limit
    checks["max_knee_vel_deg_per_frame"] = all(k in tracks for k in knees) and speed <= limit + 1e-5

    # Keep this wire check independent from the angle between the two
    # anatomical segments. The target may have a bent bind pose.
    flex = [float(quat_magnitude_deg(tracks[k]).min()) if k in tracks else 0.0 for k in knees]
    metrics["min_knee_flex_deg"] = min(flex)
    if clip.clip_name == "walk":
        checks["min_knee_flex_deg"] = min(flex) >= 4.0 - 1e-5

    # Count the duplicated closing sample only once.
    contacts = clip.foot_contacts
    matched = True
    if contacts is not None and clip.loop:
        matched = np.array_equal(contacts[0], contacts[-1])
        contacts = contacts[:-1]
    support = contacts.sum(axis=1) if contacts is not None else np.empty(0)
    flight, single, double = (int(np.count_nonzero(support == n)) for n in range(3))
    metrics.update(flight_frames=flight, single_support_frames=single, double_support_frames=double)
    alternating = (
        matched and contacts is not None and bool((contacts.any(axis=0) & ~contacts.all(axis=0)).all())
    )
    if clip.clip_name == "walk":
        checks["walk_gait_phases"] = alternating and double > 0 and flight == 0
    else:
        checks["run_gait_phases"] = alternating and flight > 0 and double == 0

    # Angular diameter catches a moving joint even when its angle to the bind
    # pose stays constant. Bound temporary storage for longer imported takes.
    ranges = {}
    for name in _FK_JOINTS:
        track = tracks.get(name)
        ranges[name] = 0.0
        if track is not None:
            dot = min(np.abs(track[i : i + 256] @ track.T).min() for i in range(0, len(q), 256))
            ranges[name] = float(quat_dot_angle_deg(dot))
    elbows = [clip.bone_names.index(s + "LowerArm") for s in ("left", "right") if s + "LowerArm" in tracks]
    jumps = steps[:, elbows]
    metrics["max_elbow_step_deg"] = float(jumps.max(initial=0.0))
    metrics["elbow_flips"] = int(np.count_nonzero(jumps >= 90.0 - 1e-5))
    metrics["fk_chain_activity"] = ranges
    checks["fk_chain_activity"] = min(ranges.values()) > 0.01 and metrics["elbow_flips"] == 0


def _walk_posture_qa(clip, checks, metrics, flex, shin, drop_mm, *, strict=False):
    """Check both stance legs independently, including strikes across the loop seam."""
    n = len(clip.hips_pos) - int(clip.loop)
    contacts = clip.foot_contacts
    limits = (12.0, 22.0, 10.0, 10.0) if strict else (13.0, 25.0, 8.0, 15.0)
    stance_max, strike_max, shin_min, drop_max = limits
    for name in ("walk_stance_knee", "walk_heel_strike_knee", "walk_forward_shin", "walk_pelvis_drop"):
        checks[name] = False
    if contacts is None or n < 2:
        return
    support = contacts[:n]
    strikes = support & ~np.roll(support, 1, axis=0)
    if not clip.loop:
        strikes[0] = support[0]
    single = support & ~support[:, ::-1]
    if not (single.any(axis=0) & strikes.any(axis=0)).all():
        return
    if not all(np.isfinite(track).all() for track in (flex, shin, drop_mm)):
        return

    # A bent bind pose contributes to anatomical flexion even when the
    # lower-leg rotation is close to identity. A swing key cannot establish
    # stance extension, and one upright side cannot mask a crouched one.
    sides = {}
    for i, side in enumerate(("left", "right")):
        loaded, strike = single[:, i], strikes[:, i]
        sides[side] = {
            "min_stance_knee_deg": float(flex[:n, i][loaded].min()),
            "max_heel_strike_knee_deg": float(flex[:n, i][strike].max()),
            "peak_forward_shin_deg": float(shin[:n, i].max()),
            "min_heel_strike_shin_deg": float(shin[:n, i][strike].min()),
            "min_stance_pelvis_drop_mm": float(drop_mm[:n][loaded].min()),
        }
    metrics["walk_posture"] = sides
    _pelvis_metrics(metrics, drop_mm[:n])
    checks["walk_stance_knee"] = all(s["min_stance_knee_deg"] <= stance_max + 1e-5 for s in sides.values())
    checks["walk_heel_strike_knee"] = all(
        s["max_heel_strike_knee_deg"] <= strike_max + 1e-5 for s in sides.values()
    )
    checks["walk_forward_shin"] = all(
        s["peak_forward_shin_deg"] >= shin_min - 1e-5
        and (not strict or s["min_heel_strike_shin_deg"] >= shin_min - 1e-5)
        for s in sides.values()
    )
    checks["walk_pelvis_drop"] = all(
        s["min_stance_pelvis_drop_mm"] <= drop_max + 1e-4 for s in sides.values()
    )
    if strict:
        checks["walk_pelvis_drop"] &= metrics["mean_pelvis_drop_mm"] < 30 and metrics["max_pelvis_drop_mm"] < 60


def _pelvis_metrics(metrics, drop_mm):
    metrics["min_pelvis_drop_mm"] = float(drop_mm.min())
    metrics["mean_pelvis_drop_mm"] = float(drop_mm.mean())
    metrics["max_pelvis_drop_mm"] = float(drop_mm.max())


def check_joint_limits(clip: AvatarClip, limits_deg: dict[str, float] | None = None) -> dict:
    """Report the peak local swing and first offending sample of each joint."""
    limits = JOINT_LIMITS_DEG | (limits_deg or {})
    degrees = quat_magnitude_deg(clip.rot_xyzw)
    peaks, violations = {}, {}
    for j, name in enumerate(clip.bone_names):
        if name not in limits:
            continue
        peaks[name] = float(degrees[:, j].max())
        bad = np.flatnonzero(degrees[:, j] > limits[name] + 1e-4)
        if len(bad):
            violations[name] = {"first_sample": int(bad[0]), "limit_deg": limits[name]}
    return {"peak_deg": peaks, "violations": violations}


def qa_clip(
    clip: AvatarClip,
    *,
    limits_deg: dict[str, float] | None = None,
    lean_bounds_deg: tuple[float, float] | None = None,
    strict_lean: bool = False,
    rig=None,
    strict_walk: bool = False,
) -> dict:
    """Check wire channels and, with a rig, the actual leg geometry at every strike.

    A wire-only report cannot certify anatomical angles. Request strict_walk
    for release checks, which require a rig and positive shins at touchdown.
    """
    validate_channels(clip)
    closed, angle, distance = check_loop_closure(clip)
    joints = check_joint_limits(clip, limits_deg)
    checks = {"loop_closure": closed or not clip.loop, "joint_limits": not joints["violations"]}
    metrics = {
        "loop": {"required": bool(clip.loop), "max_angle_deg": angle, "hips_gap_m": distance},
        "joints": joints,
    }
    if clip.clip_name in _KNEE_SPEED_30FPS:
        _locomotion_qa(clip, checks, metrics)
        walk = clip.clip_name == "walk"
        if rig is not None:
            names, _, rest = _normalize_rig(rig)
            drop_mm = (rest[names.index("hips"), 1, 3] - clip.hips_pos[:, 1].astype(float)) * 1000
            knees, shins = _leg_angles(compute_joint_fk(clip, rig)[0])
            flex = np.column_stack(tuple(knees.values()))
            metrics["min_anatomical_knee_flex_deg"] = float(flex.min())
            metrics["max_anatomical_knee_flex_deg"] = float(flex.max())
            if walk:
                checks["min_knee_flex_deg"] &= metrics["min_anatomical_knee_flex_deg"] >= 4.0 - 1e-5
                _walk_posture_qa(
                    clip, checks, metrics, flex, np.column_stack(tuple(shins.values())), drop_mm, strict=strict_walk
                )
            else:
                _pelvis_metrics(metrics, drop_mm[:-1] if clip.loop and len(drop_mm) > 1 else drop_mm)
        elif walk:
            if strict_walk:
                raise ValueError("Strict walk posture QA requires a rig")
            drop = clip.source_hips_height_m - clip.hips_pos[:, 1].astype(float)
            metrics["min_pelvis_drop_mm"] = float(drop.min() * 1000)
            checks["walk_pelvis_drop"] = metrics["min_pelvis_drop_mm"] <= 15.0 + 1e-4
    if _locomotion_mode(clip.clip_name) is not None:
        lean = check_trunk_lean(clip, rig=rig, bounds_deg=lean_bounds_deg, strict=strict_lean)
        metrics["trunk_lean"] = lean
        checks["trunk_lean"] = lean["ok"]
    return {
        "ok": all(checks.values()),
        "clip_name": clip.clip_name,
        "frames": len(clip.hips_pos),
        "fps": float(clip.fps),
        "checks": checks,
        "metrics": metrics,
    }


def check_foot_motion(
    points: np.ndarray,
    contacts: np.ndarray | None = None,
    *,
    ground_z: float = 0.0,
    ground_tolerance_m: float = 0.01,
    loop: bool = False,
    cycle_yaw_rad: float = 0.0,
) -> dict:
    """Measure a single evaluated sole (frames, vertices, XYZ) in Blender world space.

    Track the *same* low vertex in each adjacent pair, even across heel-to-toe
    rolls. Integrate horizontal displacement over each uninterrupted plant so
    a slow slide below the per-frame tolerance still fails QA. For a loop,
    the two endpoints describe the same instant one stride apart.
    """
    if (
        points.ndim != 3
        or not points.shape[0]
        or not points.shape[1]
        or points.shape[2] != 3
        or not np.isfinite(points).all()
    ):
        raise ValueError("Expected finite sole vertices of shape (F, V, 3)")
    height = points[:, :, 2].min(axis=1) - ground_z
    if contacts is None:
        contacts = height <= ground_tolerance_m
    if contacts.shape != height.shape or contacts.dtype != np.bool_:
        raise ValueError("Expected a boolean contact flag per frame")
    max_step = max_skate = 0.0
    delta = np.zeros(2)
    steps = np.arange(1, len(points))
    if loop and contacts[0] and contacts[-1] and not contacts.all():
        # Begin in the swing phase so the plant across the seam stays intact.
        # Reorder displacements, never subtract positions a full stride apart.
        steps = np.roll(steps, -int(contacts.argmin()))
    for f in steps:
        if not (contacts[f - 1] and contacts[f]):
            delta[:] = 0.0
            continue
        if f == 1 and loop and cycle_yaw_rad:
            c, s = np.cos(cycle_yaw_rad), np.sin(cycle_yaw_rad)
            delta = np.array([[c, s], [-s, c]]) @ delta
        step = _contact_step(points[f - 1], points[f])
        delta += step
        max_step = max(max_step, float(np.linalg.norm(step)))
        max_skate = max(max_skate, float(np.linalg.norm(delta)))
    return {
        "contact_frames": int(contacts.sum()),
        "max_skate_m": max_skate,
        "max_step_m": max_step,
        "min_clearance_m": float(height.min()),
        "max_penetration_m": max(0.0, float(-height.min())),
        "max_contact_gap_m": float(height[contacts].max(initial=0.0)),
    }


def verify_clip_grounding(
    clip: AvatarClip,
    rig,
    vertices: np.ndarray,
    weights: np.ndarray,
    *,
    substeps: int = 8,
    max_plant_mm: float = 2.0,
    max_skate_mm: float = 2.0,
    min_height_mm: float = 0.0,
    schedule: GaitTransitionSchedule | None = None,
    stance_side: str = "either",
    lean_bounds_deg: tuple[float, float] | None = None,
    strict_lean: bool = False,
    strict_walk: bool = False,
) -> dict:
    """Verify glTF FK sole clearance, subframe anti-skate, and biomechanical QA."""
    report = qa_clip(
        clip, rig=rig, lean_bounds_deg=lean_bounds_deg, strict_lean=strict_lean, strict_walk=strict_walk
    )
    checks, metrics = report["checks"], report["metrics"]

    if clip.loop:
        exact_loop = bool(
            np.array_equal(clip.hips_pos[0], clip.hips_pos[-1])
            and np.array_equal(clip.rot_xyzw[0], clip.rot_xyzw[-1])
            and (clip.foot_contacts is None or np.array_equal(clip.foot_contacts[0], clip.foot_contacts[-1]))
        )
        checks["exact_loop_endpoints"] = exact_loop

    dense = resample_clip(clip, substeps)
    tracks: list[np.ndarray] = []
    heights_mm = 1e3 * compute_sole_clearances(dense, rig, vertices, weights, tracks=tracks)
    feet = {}
    for j, side in enumerate(("left", "right")):
        contacts = dense.foot_contacts[:, j] if dense.foot_contacts is not None else None
        feet[side] = check_foot_motion(tracks[j], contacts, loop=clip.loop)
    skate_mm = max(f["max_skate_m"] for f in feet.values()) * 1000.0
    if dense.foot_contacts is not None:
        plants = heights_mm[dense.foot_contacts]
        gap_mm = float(plants.max(initial=0.0))
    else:
        gap_mm = 0.0
    depth_mm = float(heights_mm.min())

    checks["min_height_mm"] = depth_mm >= min_height_mm
    checks["max_plant_mm"] = gap_mm < max_plant_mm
    checks["max_skate_mm"] = skate_mm < max_skate_mm

    if _locomotion_mode(clip.clip_name) is not None:
        dense_lean = check_trunk_lean(dense, rig=rig, bounds_deg=lean_bounds_deg, strict=strict_lean)
        metrics["trunk_lean_substeps"] = dense_lean
        checks["trunk_lean"] = checks.get("trunk_lean", True) and dense_lean["ok"]

    sched = schedule if schedule is not None else _schedule_from_meta(clip)
    if sched is not None:
        dense_times = np.arange(len(heights_mm), dtype=np.float64) / float(dense.fps)
        timing = sched.evaluate(dense_times)
        transition = check_stance_window_transition(
            heights_mm,
            np.asarray(timing.lower_weight, dtype=np.float64),
            foot_contacts=dense.foot_contacts,
            phases=np.asarray(timing.phase, dtype=np.float64),
            stance_window=sched.stance_window,
            max_stance_gap_mm=max_plant_mm,
            stance_side=stance_side,
        )
        metrics["stance_window_transition"] = transition
        checks["stance_window_transition"] = transition["ok"]

    metrics.update(
        {
            "substeps": substeps,
            "minHeightMm": depth_mm,
            "maxPlantMm": gap_mm,
            "maxSkateMm": skate_mm,
            "feet": feet,
        }
    )
    report["ok"] = all(checks.values())
    return report


def verify_clips_folder(
    folder: str | Path,
    rig,
    body: Mapping[str, np.ndarray],
    *,
    substeps: int = 8,
    max_plant_mm: float = 2.0,
    max_skate_mm: float = 2.0,
    min_height_mm: float = 0.0,
    strict_lean: bool = False,
    strict_walk: bool = False,
) -> dict[str, dict]:
    """Verify every NPZ clip in a folder via glTF FK grounding and fail closed on any error."""
    stats: dict[str, dict] = {}
    for path in sorted(Path(folder).glob("*.npz")):
        clip = load_clip_npz(path)
        report = verify_clip_grounding(
            clip,
            rig,
            body["v"],
            body["w"],
            substeps=substeps,
            max_plant_mm=max_plant_mm,
            max_skate_mm=max_skate_mm,
            min_height_mm=min_height_mm,
            strict_lean=strict_lean,
            strict_walk=strict_walk,
        )
        m = report["metrics"]
        entry = {
            "fps": float(clip.fps),
            "frames": len(clip.rot_xyzw),
            "minHeightMm": m["minHeightMm"],
            "maxPlantMm": m["maxPlantMm"],
            "maxSkateMm": m["maxSkateMm"],
        }
        if "trunk_lean" in m:
            entry["trunkLeanDegRange"] = {
                "min": m["trunk_lean"]["min_deg"],
                "mean": m["trunk_lean"]["mean_deg"],
                "max": m["trunk_lean"]["max_deg"],
            }
        if "walk_posture" in m:
            entry["walkPosture"] = m["walk_posture"]
        stats[clip.clip_name] = entry
        if not report["ok"]:
            failed = {k: v for k, v in report["checks"].items() if not v}
            raise ValueError(f"{path.name} failed motion QA ({failed}): {entry}")
    return stats


def write_qa_report(path: str | Path, report: dict) -> Path:
    """Write deterministic, finite JSON suitable for CI artifacts."""
    path = Path(path)
    data = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data, encoding="utf-8")
    return path


# Compare separate anatomical regions. Triangles on the same region or a shared
# joint include intentional seams, eyeballs, teeth and overlapping garment layers.
_NEIGHBORS = {("torso", "head")}
_REGIONS = {"neck": "head", "head": "head", "leftEye": "head", "rightEye": "head", "jaw": "head"}
for _side in ("left", "right"):
    for _chain in (("UpperArm", "LowerArm", "Hand"), ("UpperLeg", "LowerLeg", "Foot")):
        _previous = "torso"
        for _part in _chain:
            _region = _side + _part
            _REGIONS[_region] = _region
            _NEIGHBORS.add((_previous, _region))
            _previous = _region
    _REGIONS[_side + "Toes"] = _side + "Foot"
    for _digit in DIGITS.values():
        for _part in _digit:
            _REGIONS[_side + _part] = _side + "Hand"


class _Surface:
    """Cache topology and dominant skin regions. Refit BVHs on evaluated vertices."""

    def __init__(self, obj, names, arm=None):
        self.obj = obj
        self.name = obj.name
        reverse = {v: k for k, v in names.items()}
        groups = {
            g.index: _REGIONS.get(reverse[g.name], "torso") for g in obj.vertex_groups if g.name in reverse
        }
        bits = {name: 1 << i for i, name in enumerate(names.values())}
        group_bits = {g.index: bits[g.name] for g in obj.vertex_groups if g.name in bits}
        labels = []
        weights = []
        for v in obj.data.vertices:
            best = max((g for g in v.groups if g.group in groups), key=lambda g: g.weight, default=None)
            labels.append(groups[best.group] if best else "")
            weights.append(sum(group_bits.get(g.group, 0) for g in v.groups if g.weight > 0.001))
        labels = np.asarray(labels, dtype=str)
        self.feet = {}
        if arm is not None:
            # A boot heel may carry more shin weight than ankle or toe weight.
            # Include the full distal leg below the ankle plane in the bind pose.
            xyz = np.empty((len(labels), 3), dtype=np.float32)
            obj.data.vertices.foreach_get("co", xyz.ravel())
            transform = np.asarray(arm.matrix_world.inverted() @ obj.matrix_world)
            z = xyz @ transform[2, :3] + transform[2, 3]
            for side in ("left", "right"):
                ankle = arm.data.bones[names[side + "Foot"]].head_local.z
                foot = (labels == side + "Foot") | ((labels == side + "LowerLeg") & (z <= ankle))
                self.feet[side] = np.flatnonzero(foot)
        obj.data.calc_loop_triangles()
        tri = np.empty((len(obj.data.loop_triangles), 3), dtype=np.int32)
        obj.data.loop_triangles.foreach_get("vertices", tri.ravel())
        self.tri = tri
        self.faces = tri.tolist()
        self.edges = None
        self.influences = np.bitwise_or.reduce(np.asarray(weights, np.uint64)[tri], axis=1)
        a, b, c = labels[tri].T
        self.regions = np.where(b == c, b, a).tolist()

    def sample(self, depsgraph, bvh):
        from mathutils.bvhtree import BVHTree

        evaluated = self.obj.evaluated_get(depsgraph)
        data = evaluated.data
        if len(data.vertices) != len(self.obj.data.vertices):
            raise ValueError(f"Mesh QA requires stable topology on {self.name}")
        xyz = np.empty((len(data.vertices), 3), dtype=np.float32)
        data.vertices.foreach_get("co", xyz.ravel())
        m = np.asarray(evaluated.matrix_world)
        self.points = xyz @ m[:3, :3].T + m[:3, 3]
        if not np.isfinite(self.points).all():
            raise ValueError(f"Nonfinite vertex on {self.name}")
        if bvh:
            self.tree = BVHTree.FromPolygons(self.points.tolist(), self.faces, all_triangles=True)

    def self_overlaps(self, other) -> int:
        count = 0
        for i, j in self.tree.overlap(other.tree):
            if self is other and i >= j:
                continue
            a, b = self.regions[i], other.regions[j]
            if (a and a == b) or (a, b) in _NEIGHBORS or (b, a) in _NEIGHBORS:
                continue
            # The inseam, for example, can be split across opposite "dominant"
            # thighs even though both triangles still deform with the pelvis.
            if self.influences[i] & other.influences[j]:
                continue
            if self is other and not set(self.faces[i]).isdisjoint(self.faces[j]):
                continue
            count += 1
        return count


def _near_edges(coat, body, clearance_m):
    """Find interior edge-to-edge gaps missed by vertex-to-face distances.

    A sphere around each coat edge bounds every face within the clearance.
    Parallel edges and endpoint minima are covered by the vertex probes.
    """
    if coat.edges is None:
        edges = np.concatenate([coat.tri[:, pair] for pair in ((0, 1), (1, 2), (2, 0))])
        coat.edges = np.unique(np.sort(edges, axis=1), axis=0)
    start, end = coat.points[coat.edges].transpose(1, 0, 2)
    centers = 0.5 * (start + end)
    radii = 0.5 * np.linalg.norm(end - start, axis=1) + clearance_m
    candidates = (
        (i, face)
        for i, (center, radius) in enumerate(zip(centers, radii, strict=True))
        for _, _, face, _ in body.tree.find_nearest_range(center, float(radius))
    )
    # Bound peak memory even for a densely tessellated lining.
    return sum(_edge_gaps(start, end, body, pairs, clearance_m) for pairs in batched(candidates, 8192))


def _edge_gaps(start, end, body, pairs, clearance_m):
    edge, face = np.asarray(pairs).T
    # Solve for the closest points on the two supporting lines and require
    # both parameters to lie inside their respective finite segments.
    p = start[edge, None].astype(np.float64)
    u = end[edge, None] - p
    q = body.points[body.tri[face]].astype(np.float64)
    v = np.roll(q, -1, axis=1) - q
    normal = np.cross(u, v)
    denom = np.sum(normal * normal, axis=-1)
    s = np.sum(np.cross(q - p, v) * normal, axis=-1)
    t = np.sum(np.cross(q - p, u) * normal, axis=-1)
    inside = (s > 0) & (s < denom) & (t > 0) & (t < denom)
    close = np.sum((q - p) * normal, axis=-1) ** 2 < clearance_m**2 * denom
    return int(np.count_nonzero(inside & close))


def _collisions(body, coats, clearance_m):
    overlaps = sum(s.self_overlaps(t) for i, s in enumerate(body) for t in body[i:])
    intersections = 0
    near = 0
    edges = 0
    for coat in coats:
        for part in body:
            intersections += len(coat.tree.overlap(part.tree))
            # Triangle intersections are exact. For positive clearance, also
            # probe vertices against the opposite face BVH in both directions.
            if clearance_m > 0:
                for a, b in ((coat, part), (part, coat)):
                    near += sum(b.tree.find_nearest(point, clearance_m)[0] is not None for point in a.points)
                edges += _near_edges(coat, part, clearance_m)
    return {
        "self_intersections": overlaps,
        "coat_intersections": intersections,
        "coat_near_vertices": near,
        "coat_near_edges": edges,
    }


def check_mesh_collisions(body_meshes, coat_meshes=(), *, clearance_m=0.002, arm=None) -> dict:
    """Check the current Blender frame. Omit arm for raw, non-adjacent triangle tests."""
    import bpy

    from .control_rig import resolve_bones

    names = {} if arm is None else resolve_bones(arm)
    body = [_Surface(m, names) for m in body_meshes]
    coats = [_Surface(m, names) for m in coat_meshes]
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for surface in body + coats:
        surface.sample(depsgraph, True)
    return _collisions(body, coats, clearance_m)


def _foot_points(arm, names, body, side):
    points = [s.points[s.feet[side]] for s in body if len(s.feet[side])]
    if points:
        return np.concatenate(points)
    # Bare skeletons have no skinned sole. Project both rest pivots onto the
    # floor before transforming them to get heel and toe support proxies.
    anchors = []
    for part in ("Foot", "Toes"):
        pb = arm.pose.bones[names[side + part]]
        point = pb.bone.head_local.copy()
        point.z = 0
        anchors.append(arm.matrix_world @ pb.matrix @ pb.bone.matrix_local.inverted() @ point)
    return np.asarray(anchors)


def run_qa(
    arm,
    clip: AvatarClip,
    *,
    frame_start: int = 1,
    ground_z: float = 0.0,
    ground_tolerance_m: float = 0.01,
    ground_substeps: int = 1,
    skate_tolerance_m: float = 0.015,
    limits_deg: dict[str, float] | None = None,
    body_meshes=None,
    coat_meshes=None,
    coat_clearance_m: float = 0.002,
    check_collisions: bool = True,
    report_path: str | Path | None = None,
) -> dict:
    """Measure the playing action on every clip frame, restoring the scene time.

    Separate coat, cape and jacket objects are recognized by name or may be
    passed explicitly. Missing geometry checks are omitted from the verdict.
    Set ground_substeps above one to check the interpolated mesh against the
    floor. Contacts, knee motion and collisions are sampled on clip frames.
    """
    import bpy

    from .control_rig import _knee_pose, _meshes, resolve_bones

    if not isinstance(ground_substeps, int) or ground_substeps < 1:
        raise ValueError("ground_substeps must be a positive integer")
    report = qa_clip(clip, limits_deg=limits_deg)
    checks, metrics = report["checks"], report["metrics"]
    names = resolve_bones(arm)
    meshes = list(_meshes(arm) if body_meshes is None else body_meshes)
    if coat_meshes is None:
        coat_meshes = [
            m for m in meshes if any(token in m.name.lower() for token in ("coat", "cape", "jacket"))
        ]
    else:
        coat_meshes = list(coat_meshes)
    coats = [_Surface(m, names) for m in coat_meshes]
    body = [_Surface(m, names, arm) for m in meshes if m not in coat_meshes]
    sides = ("left", "right")
    samples = {s: [] for s in sides}
    knees = {s: [] for s in sides}
    shins = {s: [] for s in sides}
    drop_mm = []
    collisions = []
    lowest = None
    scene = bpy.context.scene
    original = scene.frame_current, scene.frame_subframe
    try:
        for tick in range((len(clip.hips_pos) - 1) * ground_substeps + 1):
            index, sub = divmod(tick, ground_substeps)
            frame = frame_start + index
            scene.frame_set(frame, subframe=sub / ground_substeps)
            graph = bpy.context.evaluated_depsgraph_get()
            for surface in body + coats:
                surface.sample(graph, check_collisions and not sub)
                if len(surface.points):
                    gap = float(surface.points[:, 2].min()) - ground_z
                    if lowest is None or gap < lowest["clearance_m"]:
                        time = frame + sub / ground_substeps if sub else frame
                        lowest = {"mesh": surface.name, "frame": time, "clearance_m": gap}
            if sub:
                continue
            obj = arm.evaluated_get(graph)
            for side in sides:
                samples[side].append(_foot_points(obj, names, body, side))
                knees[side].append(_knee_pose(obj, names, side))
                if clip.clip_name == "walk":
                    bones = obj.pose.bones
                    shin = bones[names[side + "Foot"]].head - bones[names[side + "LowerLeg"]].head
                    shins[side].append(np.degrees(np.arctan2(-shin.y, -shin.z)))
            if clip.clip_name == "walk":
                pelvis = obj.pose.bones[names["hips"]]
                drop_mm.append((pelvis.bone.head_local.z - pelvis.head.z) * 1000)
            if check_collisions and body:
                collisions.append(_collisions(body, coats, coat_clearance_m))
    finally:
        scene.frame_set(original[0], subframe=original[1])

    feet = {}
    yaw = 0.0 if clip.root_yaw is None else float(clip.root_yaw[-1] - clip.root_yaw[0])
    for i, side in enumerate(sides):
        contacts = clip.foot_contacts[:, i] if clip.foot_contacts is not None else None
        feet[side] = check_foot_motion(
            np.stack(samples[side]),
            contacts,
            ground_z=ground_z,
            ground_tolerance_m=ground_tolerance_m,
            loop=clip.loop,
            cycle_yaw_rad=yaw,
        )
        feet[side]["source"] = "mesh" if any(len(m.feet[side]) for m in body) else "joint_proxies"
    metrics["feet"] = feet
    metrics["min_knee_forward_m"] = {s: min(k.forward_m for k in knees[s]) for s in sides}
    checks["knee_direction"] = min(metrics["min_knee_forward_m"].values()) >= -0.01
    checks["foot_skate"] = all(f["max_skate_m"] <= skate_tolerance_m for f in feet.values())
    checks["ground_clearance"] = all(
        max(f["max_penetration_m"], f["max_contact_gap_m"]) <= ground_tolerance_m for f in feet.values()
    )
    if lowest is not None:
        # Guard against missed weights and non-foot geometry crossing the floor.
        metrics["lowest_vertex"] = lowest
        metrics["ground_substeps"] = ground_substeps
        checks["ground_clearance"] &= lowest["clearance_m"] >= -ground_tolerance_m
    if clip.clip_name in _KNEE_SPEED_30FPS:
        flex = np.array([[k.flex_deg for k in knees[s]] for s in sides])
        metrics["min_anatomical_knee_flex_deg"] = float(flex.min())
        metrics["max_anatomical_knee_flex_deg"] = float(flex.max())
        metrics["max_anatomical_knee_vel_deg_per_frame"] = float(np.abs(np.diff(flex)).max(initial=0))
        checks["max_knee_vel_deg_per_frame"] &= (
            metrics["max_anatomical_knee_vel_deg_per_frame"] <= metrics["knee_vel_limit_deg_per_frame"] + 1e-5
        )
        if clip.clip_name == "walk":
            checks["min_knee_flex_deg"] &= metrics["min_anatomical_knee_flex_deg"] >= 4.0
            _walk_posture_qa(
                clip, checks, metrics, flex.T, np.column_stack(tuple(shins.values())), np.array(drop_mm)
            )
        metrics["playback_skate_m"] = max(f["max_skate_m"] for f in feet.values())
        checks["playback_skate"] = metrics["playback_skate_m"] < _PLAYBACK_SKATE_M
        metrics["min_clearance_m"] = min(f["min_clearance_m"] for f in feet.values())
        if lowest is not None:
            metrics["min_clearance_m"] = min(metrics["min_clearance_m"], lowest["clearance_m"])
        checks["min_clearance"] = metrics["min_clearance_m"] >= 0
    metrics["collision_frames"] = len(collisions)
    metrics["coat_meshes"] = [s.name for s in coats]
    if collisions:
        peaks = {k: max(c[k] for c in collisions) for k in collisions[0]}
        metrics["peak_collisions"] = peaks
        metrics["intersection_frames"] = [
            frame_start + i for i, c in enumerate(collisions) if any(c.values())
        ]
        checks["self_collision"] = peaks["self_intersections"] == 0
        if coats:
            checks["coat_clearance"] = not any(peaks[k] for k in peaks if k.startswith("coat_"))
    report["thresholds_m"] = {
        "ground": ground_tolerance_m,
        "foot_skate": skate_tolerance_m,
        "coat_clearance": coat_clearance_m,
    }
    if clip.clip_name in _KNEE_SPEED_30FPS:
        report["thresholds_m"].update(playback_skate=_PLAYBACK_SKATE_M, min_clearance=0.0)
    report["ok"] = all(checks.values())
    if report_path is not None:
        write_qa_report(report_path, report)
    return report


def _load_glb_rig(glb_path: str | Path, mesh_name: str):
    """Lazily load skeleton, body vertices, and dense weights from a GLB for CLI QA."""
    from avatar_rig_kit._tooling import read_glb, read_primitive
    from avatar_rig_kit._weights import Skeleton, unpack_weights

    doc = read_glb(glb_path)
    skel = Skeleton.from_gltf(doc, skin=0)
    attrs, _, _ = read_primitive(doc, mesh_name)
    verts = attrs["POSITION"].astype(np.float64)
    weights = unpack_weights(attrs["JOINTS_0"], attrs["WEIGHTS_0"], len(skel.names))
    return skel, verts, weights


def main(argv: Sequence[str] | None = None) -> int:
    """CLI for fail-closed AvatarClipNPZ QA, glTF FK grounding, and kinematic telemetry export."""
    parser = argparse.ArgumentParser(
        description="Run biomechanical QA, glTF FK sole grounding, and telemetry export on an AvatarClipNPZ."
    )
    parser.add_argument("--clip", type=Path, required=True, help="Path to AvatarClipNPZ v1 file")
    parser.add_argument("--glb", type=Path, default=None, help="Optional skinned avatar GLB for FK grounding")
    parser.add_argument("--mesh", default="Body", help="Skinned mesh name inside --glb (default: Body)")
    parser.add_argument("--substeps", type=int, default=8, help="Substeps per interval for FK grounding")
    parser.add_argument("--strict-lean", action="store_true", help="Enforce strict mode trunk-lean bounds")
    parser.add_argument("--strict-walk", action="store_true", help="Require release walk posture on --glb")
    parser.add_argument("--csv", dest="csv_out", type=Path, default=None, help="Optional telemetry CSV path")
    parser.add_argument(
        "--telemetry-json",
        dest="telemetry_json",
        type=Path,
        default=None,
        help="Optional per-frame telemetry JSON path",
    )
    parser.add_argument("--json", dest="json_out", type=Path, default=None, help="Optional QA report JSON")
    args = parser.parse_args(argv)

    clip = load_clip_npz(args.clip)
    rig = verts = weights = None
    if args.glb is not None:
        rig, verts, weights = _load_glb_rig(args.glb, args.mesh)
        report = verify_clip_grounding(
            clip, rig, verts, weights, substeps=args.substeps, strict_lean=args.strict_lean, strict_walk=args.strict_walk
        )
    else:
        if args.strict_walk and clip.clip_name == "walk":
            parser.error("--strict-walk requires --glb for a walk")
        report = qa_clip(clip, strict_lean=args.strict_lean)

    if args.csv_out is not None or args.telemetry_json is not None:
        rows = extract_kinematic_telemetry(clip, rig=rig, vertices=verts, weights=weights)
        if args.csv_out is not None:
            write_telemetry_csv(args.csv_out, rows)
        if args.telemetry_json is not None:
            write_telemetry_json(args.telemetry_json, rows)

    if args.json_out is not None:
        write_qa_report(args.json_out, report)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
