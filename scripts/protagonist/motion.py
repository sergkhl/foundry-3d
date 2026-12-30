"""Check and ground the avatar on its actual skinned soles, between keys as well."""

from dataclasses import replace

import numpy as np
from anatomy import skeleton
from avatar_motion_rig.anim_rig_qa import check_foot_motion, qa_clip
from avatar_motion_rig.clip_npz import load_clip_npz, save_clip_npz
from avatar_motion_rig.locomotion import _contact_step
from avatar_rig_kit.armpit_qa import quat_xyzw_to_matrix


def resample(clip, subdivisions):
    """Preserve authored beats and duration. Slerp through the shortest arc."""
    if subdivisions == 1:
        return clip
    n = len(clip.hips_pos) - 1
    return sample(clip, np.arange(n * subdivisions + 1) / subdivisions, clip.fps * subdivisions)


def sample(clip, times, fps):
    i = times.astype(int)
    j = np.minimum(len(clip.hips_pos) - 1, i + 1)
    t = times - i

    def lerp(track):
        if track is None:
            return None
        u = t.reshape((-1,) + (1,) * (track.ndim - 1))
        return (track[i] + u * (track[j] - track[i])).astype(np.float32)

    r = clip.rot_xyzw.astype(float)
    r /= np.linalg.norm(r, axis=2, keepdims=True)
    dot = (r[i] * r[j]).sum(axis=2)
    theta = np.arccos(np.clip(abs(dot), 0, 1))
    den = np.sinc(theta / np.pi)
    u = t[:, None]
    a = (1 - u) * np.sinc((1 - u) * theta / np.pi) / den
    b = u * np.sinc(u * theta / np.pi) / den * np.where(dot < 0, -1, 1)
    q = (a[..., None] * r[i] + b[..., None] * r[j]).astype(np.float32)
    q[t == 0] = clip.rot_xyzw[i[t == 0]]
    contact = clip.foot_contacts[i] & (clip.foot_contacts[j] | (t == 0)[:, None])
    return replace(
        clip,
        fps=fps,
        rot_xyzw=q,
        hips_pos=lerp(clip.hips_pos),
        root_yaw=lerp(clip.root_yaw),
        root_pos=lerp(clip.root_pos),
        face_arkit52=lerp(clip.face_arkit52),
        foot_contacts=contact,
    )


def soles(clip, rig, v, weights, support=None, tracks=None):
    """Independent, batched glTF FK. Only contacts contribute to the plant gap."""
    sk = skeleton(rig)
    hip = sk.names.index("hips")
    result = []
    rotations = quat_xyzw_to_matrix(clip.rot_xyzw)
    cache = {}

    def fk(index):
        if index not in cache:
            name = sk.names[index]
            t = np.broadcast_to(np.eye(4), (len(rotations), 4, 4)).copy()
            if name in clip.bone_names:
                t[:, :3, :3] = rotations[:, clip.bone_names.index(name)]
            t = sk.rest[index] @ t @ np.linalg.inv(sk.rest[index])
            if sk.parents[index] >= 0:
                t = fk(sk.parents[index]) @ t
            cache[index] = t
        return cache[index]

    for side, sign in (("left", 1), ("right", -1)):
        foot = sk.names.index(side + "Foot")
        ix = (sign * v[:, 0] > 0) & (v[:, 1] <= 1.35 * sk.rest[foot, 1, 3])
        points = np.column_stack((v[ix], np.ones(ix.sum())))
        w = weights[ix]
        channels = np.flatnonzero(w.max(0) > 0)
        matrices = np.stack([fk(c)[:, 1, :] for c in channels], axis=1)
        homogeneous = (points[:, None, :] * w[:, channels, None]).reshape(len(points), -1)
        clearance = matrices.reshape(len(matrices), -1) @ homogeneous.T
        if tracks is not None:
            fk3 = np.stack([fk(c)[:, :3, :] for c in channels], axis=2)
            world = fk3.reshape(-1, homogeneous.shape[1]) @ homogeneous.T
            world = world.reshape(len(matrices), 3, -1).transpose(0, 2, 1)
            world += (clip.hips_pos - sk.rest[hip, :3, 3])[:, None]
            if clip.root_pos is not None:
                world += clip.root_pos[:, None]
            tracks.append(world[:, :, (0, 2, 1)] * [1, -1, 1])
        if support is not None:
            support[np.flatnonzero(ix)[clearance.argmin(1)]] = True
        gaps = clearance.min(1)
        result.append(gaps + clip.hips_pos[:, 1] - sk.rest[hip, 1, 3])
    return np.column_stack(result)


def legacy_run(clip, rig, body):
    """Fit a jog to the existing 30 Hz legacy player with no inter-key sag.

    Reserve ten loaded intervals per step, sampling more closely at
    toe-off. Preserve the paired flight phases and the upper body cadence.
    """
    half = 14
    tick = np.arange(2 * half + 1)
    step = np.interp(np.arange(half), [0, 5, 7, 10, half], [0, 2.64, 3.71, 5, 9])
    phase = np.r_[step, step + 9, 18.0]
    paced = sample(clip, phase, 30.0)
    beat = sample(clip, np.linspace(0, 18, len(tick)), 30.0)
    for j, name in enumerate(clip.bone_names):
        if name not in ("hips", "root") and not name.endswith(("Leg", "Foot", "Toes")):
            paced.rot_xyzw[:, j] = beat.rot_xyzw[:, j]
    # Between plants the root travels at mean speed. Keep the trajectory
    # continuous at the step boundaries and across the loop seam.
    distance = clip.root_pos[5, 2] - clip.root_pos[0, 2]
    stride = 2 * distance * half / 10
    progress = np.interp(step, [0, 5, 9], [0, distance, stride / 2])
    paced.root_pos[:, 2] = np.r_[progress, progress + stride / 2, stride]
    plant = paced.foot_contacts.any(1)
    gap = soles(paced, rig, body["v"], body["w"]).min(1)
    paced.hips_pos[plant, 1] += 0.00185 - gap[plant]
    return replace(
        paced,
        meta={**clip.meta, "stride_m": float(stride), "stride_speed_mps": float(stride * 30 / (half * 2))},
    )


def stabilize_run(clip, rig, body):
    """Remove integrated horizontal toe-roll drift. Leave hips in place.

    Derive the horizontal correction from the loaded vertices. Split the
    residual between knot-time and interpolated contact, and fade out in
    flight so the stride and loop endpoints remain exactly unchanged.
    """
    corrections = []
    for rate in (1, 8):
        dense = resample(clip, rate)
        tracks = []
        soles(dense, rig, body["v"], body["w"], tracks=tracks)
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


def ground(clip, rig, body, *, legacy=False):
    """Correct 30 Hz interpolation sag at toe-off without changing the stride."""
    if clip.clip_name == "walk":
        # The worst inter-key swing through the stance plane is below 1.85 mm.
        clip.hips_pos[:, 1] -= 0.00012
    elif clip.clip_name == "run":
        if legacy:
            return stabilize_run(legacy_run(clip, rig, body), rig, body)
        # Keep all original key times. Refine the curved sole trajectory
        # where the 30 Hz chord through plantar flexion cuts the floor.
        clip = resample(clip, 4)
        gap = soles(clip, rig, body["v"], body["w"]).min(1)
        plant = clip.foot_contacts.any(axis=1)
        correction = np.interp(np.arange(len(gap)), np.flatnonzero(plant), gap[plant])
        clip.hips_pos[:, 1] += 0.00125 - np.minimum(gap, correction)
        return stabilize_run(clip, rig, body)
    return clip


def verify_motion(folder, rig, body, *, substeps=8):
    stats = {}
    for path in sorted(folder.glob("*.npz")):
        clip = load_clip_npz(path)
        report = qa_clip(clip)
        if not report["ok"]:
            raise ValueError(f"{path.name} failed motion QA: {report['checks']}")
        if clip.loop:
            for track in (clip.hips_pos, clip.rot_xyzw, clip.foot_contacts):
                np.testing.assert_array_equal(track[0], track[-1])
        dense = resample(clip, substeps)
        tracks = []
        heights = 1e3 * soles(dense, rig, body["v"], body["w"], tracks=tracks)
        skate = (
            max(
                check_foot_motion(track, dense.foot_contacts[:, j], loop=clip.loop)["max_skate_m"]
                for j, track in enumerate(tracks)
            )
            * 1000
        )
        plants = heights[dense.foot_contacts]
        gap = float(plants.max(initial=0))
        depth = float(heights.min())
        stats[clip.clip_name] = {
            "fps": clip.fps,
            "frames": len(clip.rot_xyzw),
            "minHeightMm": depth,
            "maxPlantMm": gap,
            "maxSkateMm": skate,
        }
        if not (depth >= 0 and gap < 2 and skate < 2):
            raise ValueError(f"Ground contact {clip.clip_name}: {stats[clip.clip_name]}")
    return stats


def write_clips(folder, rig, body, output):
    output.mkdir(exist_ok=True, parents=True)
    for path in sorted(folder.glob("*.npz")):
        save_clip_npz(
            output / path.name, ground(load_clip_npz(path), rig, body, legacy=folder.parent.name == "human")
        )
    return verify_motion(output, rig, body)


def multiply(a, b):
    """Quaternion product in the GLB and motion clip (x, y, z, w) convention."""
    x, y = a[:, :3], b[:, :3]
    w, t = a[:, 3:], b[:, 3:]
    return np.c_[w * y + x * t + np.cross(x, y), w * t - (x * y).sum(1, keepdims=True)]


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
                goal = multiply(a, u)
                limit = np.sin(np.deg2rad(8.0) / 2)
                a[:, :3] *= (limit / np.maximum(limit, np.linalg.norm(a[:, :3], axis=1)))[:, None]
                a[:, 3] = np.sqrt(1.0 - np.sum(a[:, :3] ** 2, axis=1))
                u[:] = multiply(a * [-1, -1, -1, 1], goal)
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
