"""Blender 5.3 ControlRig for canonical VRM-Core humanoids.

Author in Blender ground space (+X left, -Y forward, +Z up), meters and degrees.
Only set_root takes world coordinates. All constraints and drivers are native to
Blender. Bake inclusive frame ranges without removing or keying over the rig.
Use apply_clip_npz_to_armature on a clean armature to create a deform action.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from .clip_npz import (
    DIGITS,
    HUMANOID_BONES,
    IN_PLACE_CLIPS,
    AvatarClip,
    load_clip_npz,
    retarget_clip_height,
    save_clip_npz,
    validate_clip,
)

_SIDES = {"L": "left", "R": "right"}
_SPINE = {
    "hips": "CTRL_Hips",
    "spine": "CTRL_Spine_FK",
    "chest": "CTRL_Spine1_FK",
    "upperChest": "CTRL_Spine2_FK",
    "neck": "CTRL_Neck_FK",
    "head": "CTRL_Head",
}
# Retain the authoring control names used by existing Blender scripts.
_LIMB = {
    "UpLeg": "UpperLeg",
    "Leg": "LowerLeg",
    "Foot": "Foot",
    "ToeBase": "Toes",
    "Shoulder": "Shoulder",
    "Arm": "UpperArm",
    "ForeArm": "LowerArm",
    "Hand": "Hand",
}
_Y, _Z = Vector((0, 1, 0)), Vector((0, 0, 1))
_ZERO = (0.0, 0.0, 0.0)
_ROLL_BREAK = 24.0  # After this many degrees of ball flexion, rock onto the toe.
MIN_KNEE_FLEX_DEG = 6.0


def _reach(a, b, flex_deg):
    """Hip-to-ankle or shoulder-to-wrist distance for a two-link chain."""
    return math.sqrt(a * a + b * b + 2 * a * b * math.cos(math.radians(flex_deg)))


def _vertical_drop(lengths, hip_from_ankle, flex_deg):
    """Vertical displacement to reach a bend without moving the footprint."""
    reach = _reach(*lengths, max(flex_deg, MIN_KNEE_FLEX_DEG))
    dx, dy, dz = hip_from_ankle
    return dz - math.sqrt(max(0.0, reach * reach - dx * dx - dy * dy))


class _KneePose(NamedTuple):
    forward_m: float
    flex_deg: float
    hip_from_ankle: Vector


def _knee_pose(arm, names, side):
    """Signed forward offset from the hip-ankle chord and anatomical flexion."""
    bones = arm.pose.bones
    pelvis = bones[names["hips"]]
    forward = (pelvis.matrix @ pelvis.bone.matrix_local.inverted()).to_3x3() @ -_Y
    hip, knee, ankle = (bones[names[side + p]].head for p in ("UpperLeg", "LowerLeg", "Foot"))
    axis = (ankle - hip).normalized()
    bend = (knee - hip) - axis * axis.dot(knee - hip)
    return _KneePose(bend.dot(forward), math.degrees((knee - hip).angle(ankle - knee)), hip - ankle)


def _check_side(side):
    if side not in _SIDES:
        raise ValueError("side must be 'L' or 'R'")


def resolve_bones(arm) -> dict[str, str]:
    """Return canonical VRM-Core humanoid bones present on the armature."""
    bones = arm.data.bones
    return {n: n for n in HUMANOID_BONES if n in bones}


# Per-digit curl ratios for canonical hand-shape presets.
# fmt: off
HAND_SHAPES: dict[str, dict[str, float]] = {
    "relaxed": {"index": 0.20, "middle": 0.27, "ring": 0.35, "pinky": 0.43, "thumb": 0.16},
    "open_present": {"index": 0.06, "middle": 0.09, "ring": 0.14, "pinky": 0.20, "thumb": 0.06},
    "warm_cup": {"index": 0.24, "middle": 0.30, "ring": 0.36, "pinky": 0.42, "thumb": 0.20},
    "index_point": {"index": 0.04, "middle": 0.72, "ring": 0.80, "pinky": 0.84, "thumb": 0.48},
    "neko_paw": {"index": 0.68, "middle": 0.74, "ring": 0.78, "pinky": 0.82, "thumb": 0.50},
    "chin_ponder": {"index": 0.10, "middle": 0.64, "ring": 0.74, "pinky": 0.80, "thumb": 0.36},
    "soft_clasp": {"index": 0.34, "middle": 0.40, "ring": 0.46, "pinky": 0.52, "thumb": 0.22},
    "soft_count_two": {"index": 0.04, "middle": 0.06, "ring": 0.74, "pinky": 0.80, "thumb": 0.46},
}
# fmt: on


def blend_hand_shapes(
    shape_a: str | dict[str, float], shape_b: str | dict[str, float], alpha: float
) -> dict[str, float]:
    """Linearly interpolate two hand shapes (preset names or dicts) by alpha in [0..1]."""
    a = HAND_SHAPES[shape_a] if isinstance(shape_a, str) else shape_a
    b = HAND_SHAPES[shape_b] if isinstance(shape_b, str) else shape_b
    t = max(0.0, min(1.0, float(alpha)))
    return {k: a[k] * (1.0 - t) + b[k] * t for k in ("index", "middle", "ring", "pinky", "thumb")}


def set_hand_shape(rig: ControlRig, side: str, shape: str | dict[str, float], scale: float = 1.0):
    """Compatibility helper for scripts using the original preset function."""
    rig.set_hand_shape(side, shape, scale)


def _angles(degrees):
    return tuple(math.radians(a) for a in degrees)


def _unit(value):
    return max(0.0, min(float(value), 1.0))


def _frame(forward, up):
    """Construct a right-handed frame with Y forward and Z as close to up as possible."""
    y = Vector(forward).normalized()
    if y.length_squared < 0.5:
        raise ValueError("A direction must be nonzero")
    x = y.cross(Vector(up))
    if x.length_squared < 1e-10:
        x = y.cross(_Y if abs(y.y) < 0.9 else _Z)
    x.normalize()
    return Matrix((x, y, x.cross(y))).transposed()


def _activate(arm):
    view = bpy.context.view_layer
    if bpy.context.object and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    for obj in bpy.context.selected_objects:
        obj.select_set(False)
    arm.select_set(True)
    view.objects.active = arm


def _meshes(arm):
    return [
        ob
        for ob in bpy.context.scene.objects
        if ob.type == "MESH"
        and (ob.parent == arm or any(m.type == "ARMATURE" and m.object == arm for m in ob.modifiers))
    ]


class _Sole(NamedTuple):
    points: np.ndarray
    toe_weight: np.ndarray
    vertices: tuple = ()

    def blend(self, foot_z, toe_z):
        return foot_z + self.toe_weight * (toe_z - foot_z)

    def evaluated_points(self, depsgraph, to_root):
        parts = []
        for mesh, indices in self.vertices:
            obj = mesh.evaluated_get(depsgraph)
            xyz = np.empty((len(obj.data.vertices), 3), dtype=np.float32)
            if len(xyz) != len(mesh.data.vertices):
                raise ValueError(f"Foot grounding requires stable topology on {mesh.name}")
            obj.data.vertices.foreach_get("co", xyz.ravel())
            transform = np.asarray(to_root @ obj.matrix_world)
            parts.append(xyz[indices] @ transform[:3, :3].T + transform[:3, 3])
        return np.concatenate(parts)

    def pivot_points(self, arm, foot, toe):
        """Expected foot/toe deformation under the rigid IK pivots in root space."""
        root_inverse = arm.pose.bones["CTRL_Root"].matrix.inverted()

        def project(name):
            pb = arm.pose.bones[name]
            deform = np.asarray(root_inverse @ pb.matrix @ pb.bone.matrix_local.inverted())
            return self.points @ deform[:3, :3].T + deform[:3, 3]

        heel = project(foot)
        return heel + self.toe_weight[:, None] * (project(toe) - heel)


def _measure_skin(arm, names, weapon=None):
    """Read bind vertices and weights once in armature space."""
    legs = {
        s: tuple(names[side + part] for part in ("LowerLeg", "Foot", "Toes")) for s, side in _SIDES.items()
    }
    groups = {name for leg in legs.values() for name in leg}
    if weapon:
        groups.add(weapon)
    soles = {s: [] for s in _SIDES}
    regions = {s: [] for s in _SIDES}
    prop_points = []
    inverse = arm.matrix_world.inverted()
    for ob in _meshes(arm):
        indices = {g.index: g.name for g in ob.vertex_groups if g.name in groups}
        if not indices:
            continue
        vertices = ob.data.vertices
        weights = {n: np.zeros(len(vertices)) for n in indices.values()}
        for v in vertices:
            for g in v.groups:
                if g.group in indices:
                    weights[indices[g.group]][v.index] = g.weight
        coords = np.empty(3 * len(vertices), dtype=np.float32)
        vertices.foreach_get("co", coords)
        m = np.array(inverse @ ob.matrix_world, dtype=np.float64)
        xyz = coords.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        if weapon in weights:
            prop_points.append(xyz[weights[weapon] > 0.5])
        for s, (shin, foot, toe) in legs.items():
            if not any(part in weights for part in (shin, foot, toe)):
                continue
            total = weights.get(foot, 0) + weights.get(toe, 0)
            # Shoe heels can inherit most of their weight from the lower leg.
            # Include that part of the skin below the rest ankle as well.
            below_ankle = xyz[:, 2] <= arm.data.bones[foot].head_local.z
            mask = (total > 0.5) | (below_ankle & (total + weights.get(shin, 0) > 0.5))
            if mask.any():
                toe_w = (
                    weights[toe][mask] / np.maximum(total[mask], 1e-8)
                    if toe in weights
                    else np.zeros(mask.sum())
                )
                soles[s].append(np.column_stack((xyz[mask], toe_w)))
                regions[s].append((ob, np.flatnonzero(mask)))
    measured = {}
    for s, chunks in soles.items():
        if chunks:
            data = np.concatenate(chunks)
            measured[s] = _Sole(data[:, :3], data[:, 3], tuple(regions[s]))
    return measured, np.concatenate(prop_points) if prop_points else None


class _Prop(NamedTuple):
    """Rest frame measured from the skinned prop. Grip points are in bone space."""

    bone: str
    pivot: Vector
    axes: Matrix
    length: float
    radius: float
    grips: dict[str, Vector]


def _measure_prop(bones, names, name, points):
    """Measure a two-hand grip from the prop profile and the target's reach."""
    if points is None or len(points) < 3:
        raise ValueError(f"Expected a skinned prop with vertices weighted to {name!r}")
    bone = bones[name]
    center = points.mean(axis=0)
    _, _, axes = np.linalg.svd(points - center, full_matrices=False)
    axis, up = axes[:2]
    if axis @ np.array(bone.tail_local - bone.head_local) < 0:
        axis = -axis
    along = (points - center) @ axis
    length = float(np.ptp(along))
    if length < 1e-6:
        raise ValueError(f"Degenerate geometry for {name!r}")

    def _section_stats(subset):
        m = subset.mean(axis=0)
        cl = m - axis * ((m - center) @ axis)
        rad = subset - cl
        rad -= np.outer(rad @ axis, axis)
        return cl, float(np.percentile(np.linalg.norm(rad, axis=1), 85))

    # Compare the distal section with the shaft to recognize head-heavy props.
    front = points[along >= along.min() + 0.65 * length]
    if len(front) < 30:
        front = points
    shaft = points[(along >= along.min() + 0.15 * length) & (along <= along.min() + 0.55 * length)]
    centerline, radius = _section_stats(front)
    is_shafted_melee = False
    if len(shaft) >= 30:
        shaft_cl, shaft_r = _section_stats(shaft)
        if shaft_r > 1e-4 and radius > 1.8 * shaft_r:
            is_shafted_melee = True
            centerline, radius = shaft_cl, shaft_r

    if is_shafted_melee:
        # Anchor pivot on the shaft centerline near the weapon bone's own grip head.
        head_along = float((np.array(bone.head_local) - center) @ axis)
        pivot_along = max(
            float(along.min() + 0.18 * length),
            min(float(along.min() + 0.42 * length), head_along + 0.04 * length),
        )
        pivot = centerline + axis * pivot_along
        bone_up = np.array(bone.matrix_local.to_3x3().col[2], dtype=np.float64)
        up = bone_up if np.linalg.norm(np.cross(axis, bone_up)) > 0.1 else up
    else:
        pivot = centerline + axis * (along.min() + 0.64 * length)
        if up @ (pivot - np.array(bone.head_local)) < 0:
            up = -up

    basis = _frame(axis, up)
    pivot = Vector(pivot)
    grips = {}
    if is_shafted_melee:
        # Place the right hand near the head and the left near the pommel.
        grip_spec = (("L", -0.09, 0.24), ("R", 0.09, 0.24))
    else:
        grip_spec = (("L", 0.18, 0.18), ("R", -0.20, 0.31))
    for s, fraction, reach_fraction in grip_spec:
        upper, lower, hand = (bones[names[_SIDES[s] + p]] for p in ("UpperArm", "LowerArm", "Hand"))
        reach = (lower.head_local - upper.head_local).length + (hand.head_local - lower.head_local).length
        station = math.copysign(min(abs(fraction) * length, reach_fraction * reach), fraction)
        # Wrist heads sit outside the surface. The palm extends inward to meet it.
        palm = min(hand.length, 0.27 * reach)
        lat_scale = 0.32 if is_shafted_melee else 0.43
        lateral = (radius + lat_scale * palm) * (-1 if s == "L" else 1)
        wrist = pivot + basis @ Vector((lateral, station, -0.1 * palm))
        grips[s] = bone.matrix_local.inverted() @ wrist
    return _Prop(name, pivot, basis, length, radius, grips)


def _driver(curve, arm, expression, **variables):
    """Simple expressions only. A pair of names means a world-space distance."""
    driver = curve.driver
    driver.type = "SCRIPTED"
    for name, source in variables.items():
        var = driver.variables.new()
        var.name = name
        if isinstance(source, tuple):
            var.type = "LOC_DIFF"
            for target, bone in zip(var.targets, source):
                target.id = arm
                target.bone_target = bone
        else:
            var.type = "SINGLE_PROP"
            var.targets[0].id = arm
            var.targets[0].data_path = source
    driver.expression = expression


def _prop_path(control, prop):
    return f'pose.bones["{control}"]["{prop}"]'


def _constraint(arm, owner, kind, target, *, weight=None, **options):
    c = arm.pose.bones[owner].constraints.new(kind)
    c.target = arm
    c.subtarget = target
    if kind != "IK":
        c.owner_space = c.target_space = "POSE"
    for key, value in options.items():
        setattr(c, key, value)
    if weight:
        _driver(c.driver_add("influence"), arm, "w", w=weight)
    return c


def _widgets(arm, controls, size):
    """Wire outlines for Pose Mode, shared between bones and never linked into the set."""
    shapes = {}

    def outline(key, *loops):
        vertices, edges = [], []
        for loop in loops:
            start = len(vertices)
            vertices.extend(loop)
            edges.extend((start + i, start + (i + 1) % len(loop)) for i in range(len(loop)))
        mesh = bpy.data.meshes.new("WGT_" + key)
        mesh.from_pydata(vertices, edges, [])
        shapes[key] = bpy.data.objects.new(mesh.name, mesh)

    circle = [(math.cos(t), math.sin(t), 0) for t in np.linspace(0, math.tau, 40, endpoint=False)]
    outline("Ring", circle)
    outline("Root", circle, [(-0.16, -0.98, 0), (0, -1.2, 0), (0.16, -0.98, 0)])
    outline("FK", [(x, 0, y) for x, y, _ in circle])
    outline(
        "Pole", [(1, 0, 0), (0, 0, 1), (-1, 0, 0), (0, 0, -1)], [(0, 1, 0), (0, 0, 1), (0, -1, 0), (0, 0, -1)]
    )
    outline("Hand", circle, [(x, 0, y) for x, y, _ in circle])
    outline("Foot", [(-1, 0.5, 0), (-1, -0.8, 0), (-0.65, -1, 0), (0.65, -1, 0), (1, -0.8, 0), (1, 0.5, 0)])
    outline(
        "Prop",
        [(-0.5, -1, 0), (0.5, -1, 0), (0.5, 0.7, 0), (1, 0.7, 0), (0, 1.35, 0), (-1, 0.7, 0), (-0.5, 0.7, 0)],
    )

    for name in controls:
        pb = arm.pose.bones[name]
        key, scale = "Ring", (1.7, 1.3, 1)
        if name == "CTRL_Root":
            key, scale = "Root", (5.5, 5.5, 1)
        elif name == "CTRL_COG":
            scale = (3.8, 2.7, 1)
        elif name == "CTRL_Hips":
            scale = (2.6, 1.9, 1)
        elif name.startswith("CTRL_FK_"):
            key, scale = "FK", (1.1, 1, 1.1)
            pb.custom_shape_translation.y = pb.bone.length * 0.45
        elif name.startswith("CTRL_IK_Foot_"):
            key, scale = "Foot", (1.4, 4, 1)
        elif name.startswith("CTRL_IK_Hand_"):
            key, scale = "Hand", (1.15,) * 3
        elif name.startswith("CTRL_Pole_"):
            key, scale = "Pole", (0.8,) * 3
        elif name.startswith("CTRL_Fingers_"):
            key, scale = "Hand", (0.55,) * 3
            pb.custom_shape_translation = (0, 1.8 * size, 0)
        elif name == "CTRL_Weapon":
            key, scale = "Prop", (1.5, 2.8, 1)
        pb.custom_shape = shapes[key]
        pb.use_custom_shape_bone_size = False
        pb.custom_shape_scale_xyz = tuple(v * size for v in scale)
    return list(shapes.values())


class _Builder:
    """Build bones in one edit pass, then bind pose channels by name."""

    def __init__(self, arm, names, soles, prop, two_hand, auto_shoulder=1.0):
        self.names = names
        self.arm = arm
        self.soles = soles
        self.prop = prop
        self.two_hand = two_hand
        self.auto_shoulder = _unit(auto_shoulder)
        self.leg_lengths = {}
        self.controls = {}
        self.bindings = []
        self.size = arm.data.bones[names["head"]].head_local.z * 0.05

    def add(self, name, head, parent=None, axes=None, length=None, channels="", **props):
        """Channels T, R and Q select translation, XYZ and quaternion keying."""
        bones = self.arm.data.edit_bones
        b = bones.new(name)
        b.use_deform = False
        b.head = head
        direction = axes.col[1] if axes is not None else _Y
        b.tail = b.head + direction * (length or self.size)
        b.align_roll(axes.col[2] if axes is not None else _Z)
        if parent:
            b.parent = bones[parent]
        if name.startswith("CTRL_"):
            self.controls[name] = (channels, props)
        return name

    def match(self, name, source, parent, **kwargs):
        b = self.arm.data.edit_bones[source]
        return self.add(name, b.head, parent, b.matrix.to_3x3(), b.length, **kwargs)

    def link(self, owner, kind, target, **options):
        self.bindings.append(lambda: _constraint(self.arm, owner, kind, target, **options))

    def drive(self, bone, field, index, expression, **variables):
        def bind():
            pb = self.arm.pose.bones[bone]
            _driver(pb.driver_add(field, index), self.arm, expression, **variables)

        self.bindings.append(bind)

    def build(self):
        _activate(self.arm)
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            self._body()
            if self.prop:
                self._weapon()
            for s in _SIDES:
                self._foot(s)
                self._limb(s, leg=True)
                self._limb(s, leg=False)
                self._fingers(s)
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")

        data = self.arm.data
        controls = data.collections.new("Animation Controls")
        fk = data.collections.new("Limb FK")
        mechanism = data.collections.new("Rig Mechanism")
        original = data.collections.new("Original Bones")
        original.is_visible = mechanism.is_visible = False
        for pb in self.arm.pose.bones:
            if pb.name.startswith("MCH_"):
                pb.rotation_mode = "XYZ"
                mechanism.assign(pb.bone)
            elif pb.name in self.controls:
                (fk if pb.name.startswith("CTRL_FK_") else controls).assign(pb.bone)
                channels, props = self.controls[pb.name]
                pb.rotation_mode = "QUATERNION" if "Q" in channels else "XYZ"
                pb.lock_location = ("T" not in channels,) * 3
                pb.lock_rotation = ("R" not in channels and "Q" not in channels,) * 3
                pb.lock_scale = (True,) * 3
                pb.bone.color.palette = {"_L": "THEME04", "_R": "THEME01"}.get(pb.name[-2:], "THEME03")
                for prop, default in props.items():
                    pb[prop] = float(default)
                    if not prop.endswith("_deg"):
                        pb.id_properties_ui(prop).update(min=0.0, max=1.0, default=float(default))
            elif not pb.bone.collections:
                original.assign(pb.bone)
        self.arm.pose.bones["CTRL_Root"].lock_rotation = (True, True, False)
        for bind in self.bindings:
            bind()
        self.arm.update_tag()
        bpy.context.view_layer.update()
        return (controls.name, fk.name, mechanism.name, original.name)

    def _body(self):
        bones = self.arm.data.edit_bones
        root = self.add("CTRL_Root", _ZERO, length=self.size * 2.5, channels="TR")
        hips = bones[self.names["hips"]].head
        parent = self.add("CTRL_COG", hips, root, length=self.size * 1.6, channels="T", plant=1)
        for part, ctrl in _SPINE.items():
            source = self.names[part]
            parent = self.add(ctrl, bones[source].head, parent, channels="R")
            if part == "hips":
                parent = self.add("MCH_Pelvis", hips, parent)
            # A neutral control frame makes the FK channels independent of bone roll.
            result = self.match("MCH_" + part, source, parent)
            self.link(source, "COPY_TRANSFORMS", result)
        if "root" in self.names:
            base = self.names["root"]
            self.link(base, "COPY_TRANSFORMS", self.match("MCH_Ground", base, root))

    def _name(self, side, part):
        return self.names[_SIDES[side] + _LIMB[part]]

    def _weapon(self):
        p = self.prop
        ctrl = self.add("CTRL_Weapon", p.pivot, "CTRL_Root", p.axes, p.length * 0.35, channels="TQ")
        self.link(p.bone, "COPY_TRANSFORMS", self.match("MCH_Weapon", p.bone, ctrl))
        # Keep co-located legacy attachment sockets aligned with the prop.
        src_bone = self.arm.data.edit_bones[p.bone]
        for b in list(self.arm.data.edit_bones):
            if (
                b.name != p.bone
                and b.name.startswith("weapon_")
                and (b.head - src_bone.head).length < 1e-3
                and (b.tail - src_bone.tail).length < 1e-3
            ):
                self.link(b.name, "COPY_TRANSFORMS", self.match("MCH_WeaponSocket_" + b.name, b.name, ctrl))
        rest = self.arm.data.edit_bones[p.bone].matrix
        for s in _SIDES:
            wrist = rest @ p.grips[s]
            self.add("MCH_Grip_" + s, wrist, ctrl)
            along = (wrist - p.pivot).dot(p.axes.col[1])
            palm = p.pivot + p.axes.col[1] * (along + 0.05 * p.length)
            self.add("MCH_Palm_" + s, palm, ctrl)

    def _foot(self, s):
        bones = self.arm.data.edit_bones
        foot, toe = self._name(s, "Foot"), self._name(s, "ToeBase")
        ankle, ball = bones[foot].head.copy(), bones[toe].head.copy()
        base = Vector((ankle.x, ankle.y, 0))
        ctrl = self.add(
            "CTRL_IK_Foot_" + s, base, "CTRL_Root", channels="TR", roll_deg=0, pitch_deg=0, ik_weight=1
        )
        sole = self.add("MCH_Sole_" + s, base, ctrl)
        surface = self.soles.get(s)
        rear_y = surface.points[:, 1].max() if surface else ankle.y + 0.5 * ankle.z
        front_y = surface.points[:, 1].min() if surface else bones[toe].tail.y
        heel = self.add("MCH_Heel_" + s, (base.x, rear_y, 0), sole)
        tip = self.add("MCH_Tip_" + s, (ball.x, front_y, 0), heel)
        rocker = self.add("MCH_Ball_" + s, ball, tip)
        end = self.add("MCH_Ankle_" + s, ankle, rocker)
        self.match("MCH_Foot_" + s, foot, end)
        # Counterrotate at the ball to keep the toe flat until the break.
        hinge = self.add("MCH_ToeHinge_" + s, ball, end)
        self.match("MCH_ToeBase_" + s, toe, hinge)
        roll = _prop_path(ctrl, "roll_deg")
        flex = f"min(max(r,0),{_ROLL_BREAK})"
        for pivot, expr in (
            (heel, "min(r,0)"),
            (tip, f"max(r-{_ROLL_BREAK},0)"),
            (rocker, flex),
            (hinge, "-" + flex),
        ):
            self.drive(pivot, "rotation_euler", 0, f"radians({expr})", r=roll)
        self.drive(end, "rotation_euler", 0, "radians(p)", p=_prop_path(ctrl, "pitch_deg"))
        if surface:
            # Real soles have rounded edges. Correct only the small vertical
            # clearance left by the three rigid pivots, including between keys.
            heights = _sole_offsets(surface, rear_y, front_y, ball)
            self.bindings.append(lambda: _sole_driver(self.arm, sole, roll, heights))

    def _plant(self, s, origin, target, reach):
        """Allow a small pelvis correction when a grounded foot just exceeds reach."""
        hip = self.arm.data.edit_bones[self.names["hips"]].head
        anchor = self.add("MCH_HipAxes_" + s, self.arm.data.edit_bones[target].head, target)
        self.link(anchor, "COPY_ROTATION", "CTRL_Hips")
        center = self.add("MCH_HipLimit_" + s, self.arm.data.edit_bones[target].head + hip - origin, anchor)
        ctrl = "CTRL_IK_Foot_" + s

        def bind():
            c = _constraint(
                self.arm,
                "MCH_Pelvis",
                "LIMIT_DISTANCE",
                center,
                distance=reach,
                limit_mode="LIMITDIST_INSIDE",
            )
            _driver(
                c.driver_add("influence"),
                self.arm,
                f"w*p*max(0,1-abs(z)/{0.04 * reach})",
                w=_prop_path(ctrl, "ik_weight"),
                p=_prop_path("CTRL_COG", "plant"),
                z=f'pose.bones["{ctrl}"].location[2]',
            )

        self.bindings.append(bind)
        if s == "R":
            self.link(
                "MCH_Pelvis",
                "LIMIT_DISTANCE",
                "CTRL_Hips",
                distance=0.06 * reach,
                limit_mode="LIMITDIST_INSIDE",
            )

    def _shoulder(self, s, ctrl, origin, reach):
        shoulder = self._name(s, "Shoulder")
        parent = self.arm.data.edit_bones[shoulder].parent.name
        fk = self.match(
            "CTRL_FK_Shoulder_" + s, shoulder, parent, channels="R", auto_shoulder=self.auto_shoulder
        )
        socket = self.add("MCH_RestSocket_" + s, origin, fk)
        # In a zero-roll import even the clavicle tail points up. Aim along
        # the actual shoulder-to-arm segment and transfer the swing back.
        head = self.arm.data.edit_bones[shoulder].head
        direction = origin - head
        clavicle = direction.length
        aim = self.add("MCH_Reach_" + s, head, fk, _frame(direction, _Z), clavicle)
        result = self.match("MCH_Clavicle_" + s, shoulder, aim)
        self.link(shoulder, "COPY_ROTATION", result)

        def bind():
            # Reach with the clavicle before the elbow straightens. Measure
            # against the *FK* socket to avoid feedback from the solved chain.
            # Scale by CTRL_FK_Shoulder_{L,R}["auto_shoulder"] so scripts
            # driving clavicles explicitly can disable DAMPED_TRACK cleanly.
            c = _constraint(self.arm, aim, "DAMPED_TRACK", ctrl)
            _driver(
                c.driver_add("influence"),
                self.arm,
                f"a*w*min(0.66,max(0,(d-{0.94 * reach})*{0.85 / clavicle}))",
                a=_prop_path(fk, "auto_shoulder"),
                d=(socket, ctrl),
                w=_prop_path(ctrl, "ik_weight"),
            )

        self.bindings.append(bind)

    def _limb(self, s, leg):
        parts = ("UpLeg", "Leg", "Foot", "ToeBase") if leg else ("Arm", "ForeArm", "Hand")
        bones = self.arm.data.edit_bones
        upper, lower, end = (self._name(s, p) for p in parts[:3])
        start, joint, endpoint = (bones[n].head.copy() for n in (upper, lower, end))
        a, b = (joint - start).length, (endpoint - joint).length
        reach = a + b
        parent = bones[upper].parent.name
        label = parts[2] + "_" + s
        ctrl = "CTRL_IK_" + label
        weight = _prop_path(ctrl, "ik_weight")
        pole_name = "CTRL_Pole_" + ("Knee_" if leg else "Elbow_") + s

        # Stop a little short of the singular straight/folded poses.
        far = _reach(a, b, MIN_KNEE_FLEX_DEG if leg else 3)
        near = _reach(a, b, 153)
        if leg:
            self.leg_lengths[s] = (a, b)
            target = "MCH_Ankle_" + s
            pole = joint - _Y * (1.4 * reach)
            self._plant(s, start, target, far)
        else:
            grip = {"grip": float(self.two_hand)} if self.prop else {}
            target = self.add(ctrl, endpoint, "CTRL_Root", channels="TR", ik_weight=0, **grip)
            if self.prop:
                self.link(ctrl, "COPY_LOCATION", "MCH_Grip_" + s, weight=_prop_path(ctrl, "grip"))
            sign = 1 if s == "L" else -1
            pole = start + Vector((0.83 * sign, 0.55, -1.05)) * reach
            self._shoulder(s, ctrl, start, reach)
        self.add(pole_name, pole, "CTRL_Root", channels="T")

        socket = self.add("MCH_Socket_" + label, start, parent)
        goal = self.add("MCH_Goal_" + label, bones[target].head, target)
        for distance, mode in ((far, "LIMITDIST_INSIDE"), (near, "LIMITDIST_OUTSIDE")):
            self.link(goal, "LIMIT_DISTANCE", socket, distance=distance, limit_mode=mode)

        # Give the native two-bone solver an unambiguous bend even on a
        # perfectly straight T-pose. Its local X points at the pole, so the
        # pole angle is zero on both sides, regardless of imported bone roll.
        chord = (endpoint - start).normalized()
        normal = (pole - start).cross(chord).normalized()
        bend = chord.cross(normal)
        rise = 0.45 * min(a, b)
        mid = start + chord * math.sqrt(a * a - rise * rise) + bend * rise
        tip = mid + chord * math.sqrt(b * b - rise * rise) - bend * rise
        first = self.add("MCH_IK_" + parts[0] + "_" + s, start, socket, _frame(mid - start, normal), a)
        last = self.add("MCH_IK_" + parts[1] + "_" + s, mid, first, _frame(tip - mid, normal), b)
        bones[last].use_connect = True
        self.link(
            last,
            "IK",
            goal,
            pole_target=self.arm,
            pole_subtarget=pole_name,
            chain_count=2,
            pole_angle=0.0,
            iterations=128,
            use_stretch=False,
        )

        # Transfer the solved joint directions with minimum twist. This also
        # handles imports whose tails miss the next joint by several mm.
        swing_parent = parent
        for part, h, t, fraction in ((parts[0], start, joint, 0.0), (parts[1], joint, endpoint, 1.0)):
            swing = self.add(
                "MCH_Swing_" + part + "_" + s, h, swing_parent, _frame(t - h, _Z), (t - h).length
            )
            self.link(swing, "DAMPED_TRACK", last, head_tail=fraction)
            self.match("MCH_" + part + "_" + s, self._name(s, part), swing)
            swing_parent = swing
        if not leg:
            palm = self.match("MCH_Hand_" + s, end, swing_parent)
            if self.prop:
                self.link(palm, "DAMPED_TRACK", "MCH_Palm_" + s, weight=_prop_path(ctrl, "grip"))
            self.link(
                palm, "COPY_ROTATION", ctrl, target_space="LOCAL", owner_space="LOCAL", mix_mode="BEFORE"
            )
        for part in parts:
            source = self._name(s, part)
            suffix = part + "_" + s
            parent = self.match("CTRL_FK_" + suffix, source, parent, channels="R")
            self.link(source, "COPY_ROTATION", parent)
            self.link(source, "COPY_ROTATION", "MCH_" + suffix, weight=weight)

    def _fingers(self, s):
        bones = self.arm.data.edit_bones
        hand = self._name(s, "Hand")
        side = _SIDES[s]
        chains = {
            digit: [bones[self.names[side + p]] for p in parts if side + p in self.names]
            for digit, parts in DIGITS.items()
        }
        if not all(chains[k] for k in ("index", "middle", "pinky")):
            return
        h = bones[hand].head
        relaxed = HAND_SHAPES["relaxed"]
        ctrl = self.add(
            "CTRL_Fingers_" + s,
            h,
            hand,
            length=self.size * 0.6,
            curl=sum(relaxed[k] for k in DIGITS if k != "thumb") / 4,
            **{k + "_curl": v for k, v in relaxed.items()},
        )
        across = (chains["pinky"][0].head - chains["index"][0].head).normalized()
        forward = chains["middle"][0].head - h
        palm = across.cross(forward).normalized() * (1 if s == "L" else -1)
        for digit, chain in chains.items():
            thumb = digit == "thumb"
            toward = (across + 0.75 * palm) if thumb else palm
            angles = (35, 45, 50) if thumb else (68, 85, 55)
            path = _prop_path(ctrl, digit + "_curl")
            for i, b in enumerate(chain):
                # The imported tail is a display convention. Infer the distal
                # tangent from its parent when there is no next joint.
                direction = chain[i + 1].head - b.head if i + 1 < len(chain) else b.head - b.parent.head
                axis = direction.cross(toward).normalized()
                local = b.matrix.to_3x3().transposed() @ axis
                self.bindings.append(lambda n=b.name, v=local: self._curl_axis(n, v))
                self.drive(b.name, "rotation_axis_angle", 0, f"c*{math.radians(angles[i])}", c=path)

    def _curl_axis(self, name, axis):
        pb = self.arm.pose.bones[name]
        pb.rotation_mode = "AXIS_ANGLE"
        pb.rotation_axis_angle = (0, *axis)


def _sole_offsets(surface, rear, front, ball):
    """Ground the lowest skinned vertex at half-degree intervals."""

    def z(angle, pivot_y, pivot_z=0.0):
        return (surface.points[:, 1] - pivot_y) * math.sin(angle) + (
            surface.points[:, 2] - pivot_z
        ) * math.cos(angle)

    heights = []
    for angle in np.arange(-90, 90.01, 0.5):
        r = math.radians(angle)
        if angle <= 0:
            height = z(r, rear).min()
        else:
            t = math.radians(max(0.0, angle - _ROLL_BREAK))
            ball_z = (ball.y - front) * math.sin(t) + ball.z * math.cos(t)
            height = surface.blend(z(r, ball.y, ball.z) + ball_z, z(t, front)).min()
        heights.append((float(angle), -float(height)))
    return heights


def _sole_driver(arm, sole, path, heights):
    curve = arm.pose.bones[sole].driver_add("location", 2)
    _driver(curve, arm, "r", r=path)
    for mod in list(curve.modifiers):
        curve.modifiers.remove(mod)
    curve.keyframe_points.add(len(heights))
    for key, xy in zip(curve.keyframe_points, heights):
        key.co = xy
        key.interpolation = "LINEAR"
    curve.update()


def _smooth_curve(curve, cyclic):
    """Cubic Hermite handles with no overshoot at extrema or a flat plant."""
    keys = curve.keyframe_points
    if len(keys) < 2:
        return
    x, y = np.array([k.co for k in keys]).T
    widths = np.diff(x)
    secants = np.diff(y) / widths
    for i, key in enumerate(keys):
        # A cycle includes the closing key. Use the same neighboring intervals
        # at both ends, even on a translating root track.
        left = i - 1 if i or cyclic else 0
        right = i % len(secants) if cyclic else min(i, len(secants) - 1)
        a, b = secants[left], secants[right]
        slope = 2 * a * b / (a + b) if a * b > 0 else 0.0
        key.interpolation = "BEZIER"
        key.handle_left_type = key.handle_right_type = "FREE"
        before, after = widths[left] / 3, widths[right] / 3
        key.handle_left = (x[i] - before, y[i] - before * slope)
        key.handle_right = (x[i] + after, y[i] + after * slope)
    curve.update()


class ControlRig:
    """Author poses with set_* or manipulate the CTRL_ bones directly.

    The IK targets have an ik_weight slider. At zero, rotate the corresponding
    CTRL_FK_* chain. The COG's plant slider limits pelvis drift needed to keep
    planted legs in reach. Set it to zero for exact, unconstrained COG motion.
    CTRL_FK_Shoulder_{L,R} carry an auto_shoulder slider (0..1, default 1.0)
    that scales automatic clavicle DAMPED_TRACK reach. Set auto_shoulder=False
    in attach() or call set_auto_shoulder(0.0) when driving clavicles directly.
    """

    @classmethod
    def attach(
        cls,
        arm,
        weapon_bone: str | None = None,
        two_hand_weapon: bool = False,
        auto_shoulder: float | bool = True,
    ) -> ControlRig:
        """Attach to a clean character without altering its skin or bind pose.

        Use the unparented, unanimated source armature with unit object
        scale. Shared armature data is made single-user before editing.
        """
        if arm.type != "ARMATURE":
            raise TypeError("Expected an armature object")
        bones = arm.data.bones
        if any(b.name.startswith(("CTRL_", "MCH_")) for b in bones):
            raise ValueError("This armature already has rig controls")
        names = resolve_bones(arm)
        required = set(_SPINE)
        required.update(side + part for side in _SIDES.values() for part in _LIMB.values())
        missing = required.difference(names)
        if weapon_bone and weapon_bone not in bones:
            missing.add(weapon_bone)
        if missing:
            raise ValueError("Missing bones: " + ", ".join(sorted(missing)))
        ad = arm.animation_data
        if ad and (ad.action or ad.nla_tracks):
            raise ValueError("Attach to the source rig before adding animation")
        if ad and ad.drivers:
            paths = tuple(arm.pose.bones[n].path_from_id() for n in names.values())
            if any(driver.data_path.startswith(paths) for driver in ad.drivers):
                raise ValueError("Expected undriven humanoid bones")
        if arm.parent or arm.constraints or any(arm.pose.bones[n].constraints for n in names.values()):
            raise ValueError("Expected an unparented source armature without constraints")
        bpy.context.view_layer.update()
        if not np.allclose(arm.matrix_world.to_scale(), (1, 1, 1), atol=1e-5):
            raise ValueError("Apply object scale before attaching a meter-space rig")
        if arm.data.users > 1:
            arm.data = arm.data.copy()
        arm.data.pose_position = "POSE"
        rig = cls()
        rig.arm = arm
        rig.names = names
        rig.def_bones = tuple(names.values())
        rig._soles, points = _measure_skin(arm, names, weapon_bone)
        rig.weapon = _measure_prop(arm.data.bones, names, weapon_bone, points) if weapon_bone else None
        builder = _Builder(arm, names, rig._soles, rig.weapon, two_hand_weapon, auto_shoulder=auto_shoulder)
        rig._collections = builder.build()
        rig.leg_lengths = builder.leg_lengths
        rig._controls = builder.controls
        rig._widgets = _widgets(arm, rig._controls, builder.size)
        rig._front = arm.show_in_front
        arm.show_in_front = True
        return rig

    def set_root(self, location=(0, 0, 0), yaw_deg=0.0):
        """Set the world ground frame. Keep unwrapped yaw for multi-turn keys."""
        pb = self.arm.pose.bones["CTRL_Root"]
        obj = self.arm.matrix_world
        pb.location = obj.inverted() @ Vector(location)
        pb.rotation_euler = (0, 0, math.radians(yaw_deg) - obj.to_euler("XYZ").z)

    def set_cog(self, offset=(0, 0, 0), hips_euler_deg=(0, 0, 0)):
        """Translate the COG in root space and turn the pelvis about its rest head."""
        pb = self.arm.pose.bones
        pb["CTRL_COG"].location = offset
        pb["CTRL_Hips"].rotation_euler = _angles(hips_euler_deg)

    def set_spine(
        self,
        spine_euler_deg=_ZERO,
        chest_euler_deg=_ZERO,
        head_euler_deg=_ZERO,
        spine1_euler_deg=None,
        neck_euler_deg=None,
    ):
        """Additive torso rotations. The original chest argument drives upperChest.

        Pass spine1_euler_deg for chest. Omitting either new argument preserves
        any existing keys or manual adjustments on that control.
        """
        pb = self.arm.pose.bones
        for part, angles in (
            ("spine", spine_euler_deg),
            ("chest", spine1_euler_deg),
            ("upperChest", chest_euler_deg),
            ("neck", neck_euler_deg),
            ("head", head_euler_deg),
        ):
            if angles is not None:
                pb[_SPINE[part]].rotation_euler = _angles(angles)

    def set_arm_fk(self, side, upper_deg, lower_deg, hand_deg=_ZERO, shoulder_deg=_ZERO):
        """Drive the local XYZ clavicle, upper arm, forearm and wrist in degrees."""
        _check_side(side)
        bones = self.arm.pose.bones
        bones["CTRL_IK_Hand_" + side]["ik_weight"] = 0.0
        bones["CTRL_FK_Shoulder_" + side]["auto_shoulder"] = 0.0
        for part, angles in (
            ("Shoulder", shoulder_deg),
            ("Arm", upper_deg),
            ("ForeArm", lower_deg),
            ("Hand", hand_deg),
        ):
            bones[f"CTRL_FK_{part}_{side}"].rotation_euler = _angles(angles)
        self.arm.update_tag()

    def soft_knee_cog_drop(
        self, min_flex_deg=MIN_KNEE_FLEX_DEG, *, softness_m=0.008, swing_flex_deg=None, min_drop_m=0.0
    ):
        """Lower the pelvis vertically to keep both ankle pivots inside IK reach.

        Call after setting feet and COG with interactive planting disabled.
        A quadratic transition around the reach boundary is C1 and always
        stays on the reachable side, including for unequal thigh/shin lengths.
        min_drop_m reserves additional flexion for the loaded sole.
        Entries in swing_flex_deg mark free ankles. A positive value sets
        their flexion, zero preserves the arc subject to the reach limit.
        """
        bpy.context.view_layer.update()
        bones = self.arm.pose.bones
        excess = -math.inf
        swing = {}
        for s, side in _SIDES.items():
            hip = bones[self.names[side + "UpperLeg"]].head
            offset = hip - bones["MCH_Ankle_" + s].head
            angle = (swing_flex_deg or {}).get(s)
            correction = _vertical_drop(self.leg_lengths[s], offset, angle or min_flex_deg)
            if angle is None:
                excess = max(excess, correction)
            else:
                swing[s] = correction
        drop = max(0.0, excess)
        if abs(excess) < softness_m:
            drop = (excess + softness_m) ** 2 / (4 * softness_m)
        drop = max(drop, min_drop_m)
        bones["CTRL_COG"].location.z -= drop
        for s, correction in swing.items():
            delta = correction - drop
            if not swing_flex_deg[s]:
                delta = max(delta, 0.0)
            bones["CTRL_IK_Foot_" + s].location.z += delta
        return drop

    def set_foot(
        self,
        side: str,
        offset=(0, 0, 0),
        roll_deg=0.0,
        pitch_deg=0.0,
        yaw_deg=0.0,
        pole_offset=(0, 0, 0),
        ik_weight=1.0,
    ):
        """Offset from the rest ground mark. Positive roll raises the heel,
        negative roll raises the toes. Pitch is free rotation about the ankle.
        """
        _check_side(side)
        bones = self.arm.pose.bones
        foot = bones["CTRL_IK_Foot_" + side]
        foot.location = offset
        foot.rotation_euler = (0.0, 0.0, math.radians(yaw_deg))
        foot["roll_deg"] = float(roll_deg)
        foot["pitch_deg"] = float(pitch_deg)
        foot["ik_weight"] = _unit(ik_weight)
        bones["CTRL_Pole_Knee_" + side].location = pole_offset
        self.arm.update_tag()

    def set_hand(
        self, side: str, offset=(0, 0, 0), euler_deg=(0, 0, 0), pole_offset=(0, 0, 0), ik_weight=1.0
    ):
        """Set an absolute root-space wrist target, releasing this hand from the prop.

        Zero wrist rotation continues the forearm's natural rest alignment.
        """
        _check_side(side)
        name = self.names[_SIDES[side] + "Hand"]
        bones = self.arm.pose.bones
        hand = bones["CTRL_IK_Hand_" + side]
        hand.location = Vector(offset) - self.arm.data.bones[name].head_local
        hand.rotation_euler = _angles(euler_deg)
        hand["ik_weight"] = _unit(ik_weight)
        if self.weapon:
            hand["grip"] = 0.0
        bones["CTRL_Pole_Elbow_" + side].location = pole_offset
        self.arm.update_tag()

    def ground_feet(self, left: bool, right: bool, *, clearance_m=0.0002) -> dict[str, np.ndarray]:
        """Correct skinning residuals before keying a pose on a flat floor.

        The roll driver solves the rigid foot and toe pivots. Boots with shin
        weights can still penetrate the floor, especially in deep knee bends.
        Return the planted sole vertices in the control's ground frame.
        """
        if not self._soles:
            return {}
        targets = {}
        planted_points = {}
        for iteration in range(4):
            bpy.context.view_layer.update()
            graph = bpy.context.evaluated_depsgraph_get()
            arm = self.arm.evaluated_get(graph)
            to_root = (arm.matrix_world @ arm.pose.bones["CTRL_Root"].matrix).inverted()
            corrections = {}
            for side, planted in (("L", left), ("R", right)):
                sole = self._soles.get(side)
                if sole is None:
                    continue
                actual = sole.evaluated_points(graph, to_root)
                if planted:
                    planted_points[side] = actual
                if iteration == 3:
                    continue  # Read the result of the last correction.
                z = actual[:, 2].min()
                delta = np.array([0.0, 0.0, clearance_m - float(z)])
                if planted:
                    if side not in targets:
                        foot = self.names[_SIDES[side] + "Foot"]
                        toes = self.names[_SIDES[side] + "Toes"]
                        targets[side] = sole.pivot_points(arm, foot, toes)
                    # A boot may shear relative to its rigid pivots under load.
                    # Recenter the low contact patch without pinning a raised heel.
                    # Use a band proportional to foot size. A single low vertex
                    # is unstable as support changes between heel and toe.
                    band = 0.03 * np.ptp(sole.points[:, 1])
                    weights = np.exp(-(actual[:, 2] - z) / max(band, 1e-4))
                    residual = targets[side][:, :2] - actual[:, :2]
                    delta[:2] = np.average(residual, axis=0, weights=weights)
                if (planted or delta[2] > 0) and np.linalg.norm(delta) > 1e-6:
                    corrections[side] = delta
            if not corrections:
                break
            for side, change in corrections.items():
                self.arm.pose.bones["CTRL_IK_Foot_" + side].location += Vector(change)
            self.arm.update_tag()
        return planted_points

    def set_weapon(
        self,
        location=(0, -1.6, 4.6),
        aim_dir=(0, -1, 0),
        roll_deg=0.0,
        two_hand_ik=True,
        *,
        up_hint=(0, 0, 1),
    ):
        """Place the measured pivot and orient its profile. Roll is about aim_dir."""
        if not self.weapon:
            raise ValueError("Attach with weapon_bone before posing a prop")
        p = self.weapon
        pb = self.arm.pose.bones
        ctrl = pb["CTRL_Weapon"]
        target = _frame(aim_dir, up_hint) @ Matrix.Rotation(math.radians(roll_deg), 3, "Y")
        inverse = p.axes.transposed()
        ctrl.location = inverse @ (Vector(location) - p.pivot)
        rotation = (inverse @ target).to_quaternion()
        rotation.make_compatible(ctrl.rotation_quaternion)
        ctrl.rotation_quaternion = rotation
        for s in _SIDES:
            hand = pb["CTRL_IK_Hand_" + s]
            hand["grip"] = float(bool(two_hand_ik))
            if two_hand_ik:
                # Match the underlying free target to the grasp so releasing
                # the constraint at this key does not jump to an old position.
                grip = pb["MCH_Grip_" + s].bone.head_local
                wrist = Vector(location) + target @ (inverse @ (grip - p.pivot))
                hand.location = wrist - hand.bone.head_local
                hand["ik_weight"] = 1.0
                hand.rotation_euler = _ZERO
        self.arm.update_tag()

    def set_auto_shoulder(self, weight: float | bool = 1.0, side: str | None = None):
        """Scale automatic clavicle DAMPED_TRACK (0..1) on both shoulders or one side ('L'/'R')."""
        val = _unit(weight)
        sides = (side,) if side is not None else tuple(_SIDES.keys())
        for s in sides:
            _check_side(s)
            self.arm.pose.bones["CTRL_FK_Shoulder_" + s]["auto_shoulder"] = val
        self.arm.update_tag()

    def set_finger_curl(
        self,
        side: str,
        curl: float = 0.0,
        thumb_curl: float | None = None,
        *,
        index_curl: float | None = None,
        middle_curl: float | None = None,
        ring_curl: float | None = None,
        pinky_curl: float | None = None,
    ):
        """Set a common 0..1 curl with optional individual overrides."""
        values = {
            "index": index_curl,
            "middle": middle_curl,
            "ring": ring_curl,
            "pinky": pinky_curl,
            "thumb": thumb_curl,
        }
        self.set_hand_shape(side, {k: curl if v is None else v for k, v in values.items()})

    def set_hand_shape(self, side: str, shape: str | dict[str, float], scale: float = 1.0):
        """Pose each digit independently from a preset or a curl dictionary."""
        _check_side(side)
        spec = HAND_SHAPES[shape] if isinstance(shape, str) else shape
        ctrl = self.arm.pose.bones.get("CTRL_Fingers_" + side)
        if ctrl:
            for digit in DIGITS:
                ctrl[digit + "_curl"] = _unit(spec.get(digit, 0.25) * scale)
            ctrl["curl"] = sum(ctrl[k + "_curl"] for k in DIGITS if k != "thumb") / 4
            self.arm.update_tag()

    def bake_to_clip_npz(self, clip_name, frame_start, frame_end, out_npz, **options) -> AvatarClip:
        """Sample this rig without changing the control action."""
        return bake_to_clip_npz(self, clip_name, frame_start, frame_end, out_npz, **options)

    def _curves(self, controls):
        ad = self.arm.animation_data
        if ad and ad.action:
            bag = ad.action.layers[0].strips[0].channelbag(ad.action_slot)
            for curve in bag.fcurves:
                if curve.group and curve.group.name in controls:
                    yield curve

    def keyframe_group(self, frame, controls, *, offset=0, interpolation="BEZIER"):
        """Key selected control names at frame + offset without changing scene time.

        Pass interpolation=None when finishing a batch with smooth_curves().
        """
        controls = (controls,) if isinstance(controls, str) else tuple(controls)
        frame += offset
        fields = {"T": "location", "R": "rotation_euler", "Q": "rotation_quaternion"}
        for name in controls:
            channels, props = self._controls[name]
            pb = self.arm.pose.bones[name]
            for channel in channels:
                pb.keyframe_insert(data_path=fields[channel], frame=frame, group=name)
            for prop in props:
                pb.keyframe_insert(data_path=f'["{prop}"]', frame=frame, group=name)
        if interpolation is None:
            return
        for fc in self._curves(controls):
            for key in reversed(fc.keyframe_points):
                if abs(key.co.x - frame) < 1e-5:
                    key.interpolation = interpolation
                    break

    def smooth_curves(self, controls=None, *, cyclic=False):
        """Fit slope-limited Bezier handles to selected controls, or all controls."""
        if isinstance(controls, str):
            controls = (controls,)
        for curve in self._curves(self._controls if controls is None else controls):
            _smooth_curve(curve, cyclic)

    def keyframe_all(self, frame: int, interpolation: str = "BEZIER"):
        """Key editable channels only. Re-evaluate after inserting so unkeyed input survives."""
        self.keyframe_group(frame, self._controls, interpolation=interpolation)
        bpy.context.scene.frame_set(frame)
        bpy.context.view_layer.update()

    def measure_weapon_grip_error(self) -> dict:
        """Distances in meters from evaluated DEF wrist heads to the two posed prop points."""
        if not self.weapon:
            raise ValueError("No weapon_bone on this rig")
        bpy.context.view_layer.update()
        arm = self.arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
        prop = arm.matrix_world @ arm.pose.bones[self.weapon.bone].matrix
        error = {}
        for s, point in self.weapon.grips.items():
            wrist = arm.matrix_world @ arm.pose.bones[self.names[_SIDES[s] + "Hand"]].head
            error[_SIDES[s].lower() + "_m"] = (wrist - prop @ point).length
        return error

    def _sample(self, frames):
        """Read the evaluated rig before touching constraints or animation data."""
        scene = bpy.context.scene
        names = self.def_bones
        shape = (len(frames), len(names))
        world = np.empty((len(frames), 4, 4), np.float64)
        pose = np.empty((*shape, 4, 4), np.float64)
        for i, frame in enumerate(frames):
            scene.frame_set(frame)
            bpy.context.view_layer.update()
            obj = self.arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
            bones = obj.pose.bones
            ground = np.asarray(bones["CTRL_Root"].matrix, dtype=np.float64)
            world[i] = np.asarray(obj.matrix_world) @ ground
            root_from_arm = np.linalg.inv(ground)
            for j, name in enumerate(names):
                pose[i, j] = root_from_arm @ np.asarray(bones[name].matrix)
        if not np.isfinite(world).all() or not np.isfinite(pose).all():
            raise ValueError("Nonfinite transform while sampling the rig")
        return world, pose

    def _contacts(self, pose):
        """Check both sole sections in root space, including a planted toe during roll."""
        contacts = np.zeros((len(pose), 2), dtype=bool)
        for col, side in enumerate(_SIDES):
            foot, toe = (self.arm.data.bones[self.names[_SIDES[side] + part]] for part in ("Foot", "Toes"))
            tolerance = max(0.01, 0.05 * abs(foot.head_local.z))
            sole = self._soles.get(side)
            if sole is None:
                points = np.array([foot.head_local, toe.tail_local])
                points[:, 2] = 0.0
                sole = _Sole(points, np.array([0, 1]))
            rows = []
            for bone in (foot, toe):
                deform = pose[:, self.def_bones.index(bone.name)] @ np.linalg.inv(np.array(bone.matrix_local))
                rows.append(deform[:, 2])
            for i, (f, t) in enumerate(zip(*rows)):
                z = sole.blend(sole.points @ f[:3] + f[3], sole.points @ t[:3] + t[3])
                contacts[i, col] = abs(z.min()) <= tolerance
        return contacts


# Map a column vector from glTF (+Y up, +Z forward) to Blender (+Z up, -Y forward).
GLTF_TO_BLENDER = np.array(((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)))


def _continuous(q):
    """Normalize and choose the representative nearest the previous sample."""
    q = np.asarray(q, dtype=np.float32)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    high = q.astype(np.float64)
    flips = np.sum(high[1:] * high[:-1], axis=-1, keepdims=True) < 0
    q[1:] *= np.cumprod(np.where(flips, -1, 1), axis=0)
    return q


def _wire_rotations(rig, pose):
    """Cancel each Blender bind orientation, then express the swing in its parent frame.

    This works with either Blender's vertical display tails or a legacy rolled bind.
    A direct copy of matrix_basis would only work for one importer bone heuristic.
    """
    bones = [rig.arm.data.bones[name] for name in rig.def_bones]
    rest = np.array([bone.matrix_local for bone in bones], np.float64)[:, :3, :3]
    deform = pose[:, :, :3, :3] @ rest.transpose(0, 2, 1)
    local = deform.copy()
    index = {b.name: i for i, b in enumerate(bones)}
    for i, bone in enumerate(bones):
        parent = bone.parent
        while parent and parent.name not in index:
            parent = parent.parent
        if parent:
            local[:, i] = deform[:, index[parent.name]].transpose(0, 2, 1) @ deform[:, i]
    gltf = GLTF_TO_BLENDER.T @ local @ GLTF_TO_BLENDER
    wxyz = np.array([Matrix(m).to_quaternion() for m in gltf.reshape(-1, 3, 3)], dtype=np.float32)
    xyzw = wxyz[:, [1, 2, 3, 0]].reshape(*pose.shape[:2], 4)
    return _continuous(xyzw)


def bake_to_clip_npz(
    rig: ControlRig,
    clip_name: str,
    frame_start: int,
    frame_end: int,
    out_npz: str | Path | None,
    *,
    fps: float = 30.0,
    loop: bool = False,
    in_place: bool = False,
    include_root_motion: bool = True,
    foot_contacts: np.ndarray | None = None,
    face_arkit52: np.ndarray | None = None,
    meta: dict | None = None,
) -> AvatarClip:
    """Bake the evaluated inclusive frame range. The control rig stays editable.

    Hips positions are local joint translations, including rest height. Ground
    motion is kept in root_pos and root_yaw, separate from the local rotations.
    The in-place option zeros horizontal hips translation. Set include_root_motion
    to False to discard the separate trajectory as well.
    """
    if frame_end < frame_start:
        raise ValueError("frame_end must be >= frame_start")
    scene = bpy.context.scene
    original = scene.frame_current, scene.frame_subframe
    try:
        world, pose = rig._sample(range(frame_start, frame_end + 1))
    finally:
        scene.frame_set(original[0], subframe=original[1])
    hips = rig.arm.data.bones[rig.names["hips"]]
    hips_pos = (pose[:, rig.def_bones.index(hips.name), :3, 3] @ GLTF_TO_BLENDER).astype(np.float32)
    metadata = {"author_tool": "avatar_motion_rig.ControlRig", **(meta or {})}
    in_place = bool(in_place or clip_name in IN_PLACE_CLIPS or metadata.get("in_place"))
    metadata["in_place"] = in_place
    if in_place:
        hips_pos[:, [0, 2]] = 0.0
    root_pos = root_yaw = None
    if include_root_motion:
        # Remove scene placement. Replaying on the same object must not apply it twice.
        ground = np.linalg.inv(np.asarray(rig.arm.matrix_world)) @ world
        root_pos = (ground[:, :3, 3] @ GLTF_TO_BLENDER).astype(np.float32)
        root_yaw = np.unwrap(np.arctan2(ground[:, 1, 0], ground[:, 0, 0])).astype(np.float32)
    clip = AvatarClip(
        clip_name=clip_name,
        fps=fps,
        loop=loop,
        source_hips_height_m=hips.head_local.z,
        bone_names=tuple(rig.names),
        rot_xyzw=_wire_rotations(rig, pose),
        hips_pos=hips_pos,
        root_pos=root_pos,
        root_yaw=root_yaw,
        foot_contacts=rig._contacts(pose) if foot_contacts is None else foot_contacts,
        face_arkit52=face_arkit52,
        meta=metadata,
    )
    if out_npz is None:
        validate_clip(clip)
    else:
        save_clip_npz(bpy.path.abspath(str(out_npz)), clip)
    return clip


def _write_curves(curves, pb, channel, frames, values):
    """Create a single linear F-curve per channel component in the action slot."""
    coords = np.empty((len(frames), 2), dtype=np.float32)
    coords[:, 0] = frames
    path = pb.path_from_id(channel)
    for axis, column in enumerate(values.T):
        coords[:, 1] = column
        curve = curves.new(path, index=axis, group_name=pb.name)
        curve.keyframe_points.add(len(frames))
        curve.keyframe_points.foreach_set("co", coords.ravel())
        for key in curve.keyframe_points:
            key.interpolation = "LINEAR"
        curve.update()


def _action_channels(arm, names, clip, root_motion):
    """Yield Blender pose channels, folding ground motion into hips on rootless rigs."""
    frames = len(clip.hips_pos)
    rotations = dict(zip(clip.bone_names, clip.rot_xyzw.transpose(1, 0, 2), strict=True))
    ground_pos = clip.root_pos if root_motion else None
    yaw = clip.root_yaw if root_motion else None
    ground_q = rotations.pop("root", None)
    if ground_q is not None or yaw is not None:
        q = []
        for i in range(frames):
            turn = Quaternion((0, 1, 0), float(yaw[i])) if yaw is not None else Quaternion()
            if ground_q is not None:
                x, y, z, w = ground_q[i]
                turn = turn @ Quaternion((w, x, y, z))
            q.append(turn)
        if "root" in names:
            rotations["root"] = np.array(q)[:, [1, 2, 3, 0]]
    else:
        q = None

    hips = clip.hips_pos.astype(np.float64)
    if "root" not in names:
        if q is not None:
            hips = np.array([turn @ Vector(pos) for turn, pos in zip(q, hips, strict=True)])
            local = rotations.get("hips")
            if local is not None:
                q = [turn @ Quaternion((w, x, y, z)) for turn, (x, y, z, w) in zip(q, local, strict=True)]
            rotations["hips"] = np.array(q)[:, [1, 2, 3, 0]]
        if ground_pos is not None:
            hips += ground_pos
    elif ground_pos is not None:
        pb = arm.pose.bones[names["root"]]
        rest = np.array(pb.bone.matrix_local)
        yield pb, "location", (ground_pos @ GLTF_TO_BLENDER.T) @ rest[:3, :3]

    pb = arm.pose.bones[names["hips"]]
    rest = np.array(pb.bone.matrix_local)
    yield pb, "location", (hips @ GLTF_TO_BLENDER.T - rest[:3, 3]) @ rest[:3, :3]
    for name, xyzw in rotations.items():
        if name not in names:  # Optional jaw, or a character without eyes or fingers.
            continue
        pb = arm.pose.bones[names[name]]
        # A basis change rotates only the vector part of a unit quaternion.
        basis = GLTF_TO_BLENDER.T @ np.array(pb.bone.matrix_local)[:3, :3]
        wxyz = np.column_stack((xyzw[:, 3], xyzw[:, :3] @ basis))
        yield pb, "rotation_quaternion", _continuous(wxyz)


def apply_clip_npz_to_armature(
    arm,
    clip: AvatarClip | str | Path,
    action_name: str | None = None,
    *,
    start: int = 1,
    as_nla: bool = False,
    root_motion: bool = True,
):
    """Play the clip on a clean target and return the Blender 5 layered action.

    By default the new action is active with NLA evaluation disabled. With
    as_nla=True it is installed once on a new, non-extrapolating NLA track
    and the active action slot is cleared. Existing tracks are preserved.
    """
    if arm.type != "ARMATURE":
        raise TypeError("Expected an armature object")
    if "CTRL_Root" in arm.pose.bones:
        raise ValueError("Apply a baked action to a clean armature without ControlRig")
    if not isinstance(clip, AvatarClip):
        clip = load_clip_npz(bpy.path.abspath(str(clip)))
    names = resolve_bones(arm)
    if "hips" not in names:
        raise ValueError("Target armature has no hips")
    height = arm.data.bones[names["hips"]].head_local.z
    clip = retarget_clip_height(clip, height)
    frames = np.arange(start, start + len(clip.hips_pos), dtype=np.float32)
    action = bpy.data.actions.new(action_name or clip.clip_name)
    slot = action.slots.new(id_type="OBJECT", name=arm.name)
    strip = action.layers.new("Pose").strips.new(type="KEYFRAME")
    curves = strip.channelbag(slot, ensure=True).fcurves
    for pb, channel, values in _action_channels(arm, names, clip, root_motion):
        _write_curves(curves, pb, channel, frames, values)

    ad = arm.animation_data_create()
    ad.action = None
    ad.use_nla = as_nla
    arm.data.pose_position = "POSE"
    for name in names.values():
        pb = arm.pose.bones[name]
        pb.rotation_mode = "QUATERNION"
        pb.matrix_basis = Matrix.Identity(4)
    if as_nla:
        track = ad.nla_tracks.new()
        track.name = action.name
        nla = track.strips.new(action.name, start, action)
        nla.action_slot = slot
        nla.extrapolation = "NOTHING"
    else:
        ad.action = action
        ad.action_slot = slot
        ad.action_blend_type = "REPLACE"
        ad.action_influence = 1.0
    action.use_fake_user = True
    arm.update_tag()
    scene = bpy.context.scene
    scene.render.fps = max(1, round(clip.fps))
    scene.render.fps_base = scene.render.fps / clip.fps
    scene.frame_start, scene.frame_end = start, start + len(frames) - 1
    scene.frame_set(start)
    bpy.context.view_layer.update()
    return action
