"""Shared pose order for spring, cloth, skin and photographic checks."""

import numpy as np
from avatar_rig_kit.armpit_qa import load_npz_clip_transforms
from patterns import base_dir

CLIPS = ("idle", "walk", "run", "jump", "idle_happy", "fall", "land")
TURN_LOOPS = 2


def turn_indices(count):
    # Omit the repeated cycle-end sample. Body and mesh traces stay in
    # avatar-local space while the simulation sees a world-space half turn.
    return np.tile(np.arange(count - 1), TURN_LOOPS)


def frame_counts(base):
    """Count the source samples independently of the solver and BVH workers."""
    counts = {}
    for name in CLIPS:
        with np.load(base_dir(base) / "clips" / (name + ".npz")) as arrays:
            counts[name] = len(arrays["rot_xyzw"])
    counts["turn"] = len(turn_indices(counts["walk"]))
    return counts


def motion_poses(b, frames=10000):
    poses = []
    for clip in CLIPS:
        path = base_dir(b.base) / "clips" / (clip + ".npz")
        sequence = load_npz_clip_transforms(path, b.sk, max_frames=frames)
        if clip == "walk":
            walk = sequence
        poses.extend(sequence)
    poses.extend((f"turn:f{n}", walk[i][1]) for n, i in enumerate(turn_indices(len(walk))))
    return poses
