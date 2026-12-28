"""Motion QA for AvatarClipNPZ v1 and its evaluated Blender 5.3 playback.

The numeric checks import only NumPy. For mesh and ground checks call run_qa
inside Blender with the control action or the reconstructed action playing.
"""

from __future__ import annotations

import json
from itertools import batched
from pathlib import Path

import numpy as np

from .clip_npz import (
    DIGITS,
    AvatarClip,
    check_loop_closure,
    validate_channels,
)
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


def _angle(dot):
    """Shortest arc in SO(3) for a dot product of normalized quaternions."""
    return np.degrees(2 * np.arccos(np.minimum(1.0, np.abs(dot))))


def _locomotion_qa(clip, checks, metrics):
    """Measure local rotations on the wire, including the final step into the loop seam."""
    q = clip.rot_xyzw.astype(np.float64)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    tracks = dict(zip(clip.bone_names, q.swapaxes(0, 1), strict=True))
    steps = _angle(np.sum(q[1:] * q[:-1], axis=-1))
    peak = dict(zip(clip.bone_names, steps.max(axis=0, initial=0), strict=True))
    knees = ("leftLowerLeg", "rightLowerLeg")
    limit = _KNEE_SPEED_30FPS[clip.clip_name] * 30 / float(clip.fps)
    speed = max(float(peak.get(name, 0)) for name in knees)
    metrics["max_knee_vel_deg_per_frame"] = speed
    metrics["knee_vel_limit_deg_per_frame"] = limit
    checks["max_knee_vel_deg_per_frame"] = all(k in tracks for k in knees) and speed <= limit + 1e-5

    # A normalized T-pose has straight legs. Blender additionally measures the
    # actual joint angles on targets with an already bent bind pose.
    flex = [float(_angle(tracks[k][:, 3]).min()) if k in tracks else 0.0 for k in knees]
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
            ranges[name] = float(_angle(dot))
    elbows = [clip.bone_names.index(s + "LowerArm") for s in ("left", "right") if s + "LowerArm" in tracks]
    jumps = steps[:, elbows]
    metrics["max_elbow_step_deg"] = float(jumps.max(initial=0))
    metrics["elbow_flips"] = int(np.count_nonzero(jumps >= 90.0 - 1e-5))
    metrics["fk_chain_activity"] = ranges
    checks["fk_chain_activity"] = min(ranges.values()) > 0.01 and metrics["elbow_flips"] == 0


def check_joint_limits(clip: AvatarClip, limits_deg: dict[str, float] | None = None) -> dict:
    """Report the peak local swing and first offending sample of each joint."""
    limits = JOINT_LIMITS_DEG | (limits_deg or {})
    q = clip.rot_xyzw.astype(np.float64)
    degrees = np.degrees(2 * np.arctan2(np.linalg.norm(q[..., :3], axis=2), np.abs(q[..., 3])))
    peaks, violations = {}, {}
    for j, name in enumerate(clip.bone_names):
        if name not in limits:
            continue
        peaks[name] = float(degrees[:, j].max())
        bad = np.flatnonzero(degrees[:, j] > limits[name] + 1e-4)
        if len(bad):
            violations[name] = {"first_sample": int(bad[0]), "limit_deg": limits[name]}
    return {"peak_deg": peaks, "violations": violations}


def qa_clip(clip: AvatarClip, *, limits_deg: dict[str, float] | None = None) -> dict:
    """Check a clip without a scene. Report an open loop independently of structural errors."""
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
        metrics["max_anatomical_knee_vel_deg_per_frame"] = float(np.abs(np.diff(flex)).max(initial=0))
        checks["max_knee_vel_deg_per_frame"] &= (
            metrics["max_anatomical_knee_vel_deg_per_frame"] <= metrics["knee_vel_limit_deg_per_frame"] + 1e-5
        )
        if clip.clip_name == "walk":
            checks["min_knee_flex_deg"] &= metrics["min_anatomical_knee_flex_deg"] >= 4.0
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
