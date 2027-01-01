"""Isolated headless Blender scenarios, launched by test_motion_rig.py."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avatar_motion_rig.anim_rig_qa import check_mesh_collisions, run_qa
from avatar_motion_rig.clip_npz import (
    CORE_BONES,
    DIGITS,
    AvatarClip,
    load_clip_npz,
    validate_clip,
)
from avatar_motion_rig.control_rig import (
    HAND_SHAPES,
    ControlRig,
    apply_clip_npz_to_armature,
    bake_to_clip_npz,
    blend_hand_shapes,
)


def _import(path, *, rootless=False, roll=0.0, jawless=False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    assert "FINISHED" in bpy.ops.import_scene.gltf(filepath=str(path))
    arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    assert set(CORE_BONES) <= set(arm.data.bones.keys())
    # The reference bind carries the four arm rolls. The 64-joint
    # canonical bind adds both upper and lower leg rolls on each side.
    arm_rolls = {f"{side}{part}ArmTwist" for side in ("left", "right") for part in ("Upper", "Lower")}
    leg_rolls = {f"{side}{part}LegTwist" for side in ("left", "right") for part in ("Upper", "Lower")}
    twists = {b.name for b in arm.data.bones if b.name.endswith("Twist")}
    assert twists in (arm_rolls, arm_rolls | leg_rolls)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bones = arm.data.edit_bones
    spring = bones.new("Hair_01")
    spring.parent = bones["head"]
    spring.head = spring.parent.tail
    spring.tail = spring.head + spring.parent.vector * 0.5
    # Select the 55-bone core for the core-only wire-format scenarios.
    # The canonical asset also supports a 56th animation channel (jaw).
    if (jawless or rootless) and "jaw" in bones:
        bones.remove(bones["jaw"])
    if rootless:
        # Model a 52-joint rootless canonical VRM-Core rig with rolled bind bones.
        for remove in ("root", "leftEye", "rightEye"):
            bones.remove(bones[remove])
    if roll:
        for key in CORE_BONES:
            if key in bones:
                bones[key].roll += roll
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()
    return arm


def _sample(arm, names, start, count):
    result = []
    for f in range(start, start + count):
        bpy.context.scene.frame_set(f)
        obj = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
        result.append([obj.matrix_world @ obj.pose.bones[name].matrix for name in names])
    return np.asarray(result, dtype=np.float64)


def _curves(action, count):
    assert len(action.slots) == len(action.layers) == len(action.layers[0].strips) == 1
    strip = action.layers[0].strips[0]
    curves = strip.channelbag(action.slots[0]).fcurves
    for curve in curves:
        assert all(s not in curve.data_path for s in ("Twist", "Hair_01", "CTRL_", "MCH_"))
        assert len(curve.keyframe_points) == count
        assert all(k.interpolation == "LINEAR" for k in curve.keyframe_points)
    return curves


def _check_wire_fk(glb, clip, arm, reference):
    """Reconstruct the glTF hierarchy without using either motion rig transform helper."""
    with glb.open("rb") as stream:
        stream.seek(12)
        length, kind = struct.unpack("<I4s", stream.read(8))
        assert kind == b"JSON"
        nodes = json.loads(stream.read(length))["nodes"]
    root = next(i for i, n in enumerate(nodes) if n.get("name") == "root")
    indices = {name: i for i, name in enumerate(clip.bone_names)}
    expected = np.full_like(reference, np.nan)

    def visit(node_index, parent):
        node = nodes[node_index]
        name = node.get("name")
        if name not in indices:
            return
        j = indices[name]
        assert node.get("rotation", [0, 0, 0, 1]) == [0, 0, 0, 1]
        local = np.tile(np.eye(4), (len(reference), 1, 1))
        local[:, :3, 3] = node.get("translation", [0, 0, 0])
        if name == "hips":
            local[:, :3, 3] = clip.hips_pos
        for f, (x, y, z, w) in enumerate(clip.rot_xyzw[:, j]):
            rot = Quaternion((w, x, y, z)).to_matrix()
            if name == "root":
                local[f, :3, 3] += clip.root_pos[f]
                rot = Matrix.Rotation(clip.root_yaw[f], 3, "Y") @ rot
            local[f, :3, :3] = rot
        expected[:, j] = parent @ local
        for child in node.get("children", ()):
            visit(child, expected[:, j])

    visit(root, np.eye(4))
    # An independent axis check on glTF translations, using Blender (x, z, -y).
    positions = reference[:, :, [0, 2, 1], 3] * [1, 1, -1]
    np.testing.assert_allclose(expected[:, :, :3, 3], positions, atol=5e-6, rtol=0)
    # Also check end joints whose own rotation has no effect on their position.
    basis = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    bind = np.array([arm.data.bones[n].matrix_local.to_3x3() for n in clip.bone_names])
    rotations = basis @ reference[:, :, :3, :3] @ bind.transpose(0, 2, 1) @ basis.T
    np.testing.assert_allclose(expected[:, :, :3, :3], rotations, atol=5e-6, rtol=0)


def wave(path, tmp, out):
    arm = _import(path, jawless=True)
    rig = ControlRig.attach(arm)
    assert rig.def_bones == CORE_BONES
    assert set(HAND_SHAPES) == {
        "relaxed",
        "open_present",
        "warm_cup",
        "index_point",
        "neko_paw",
        "chin_ponder",
        "soft_clasp",
        "soft_count_two",
    }
    assert blend_hand_shapes("relaxed", "open_present", 1.0) == HAND_SHAPES["open_present"]
    rig.set_finger_curl("R", index_curl=0.1, middle_curl=0.2, ring_curl=0.3, pinky_curl=0.4, thumb_curl=0.5)
    np.testing.assert_allclose(
        [
            arm.pose.bones["CTRL_Fingers_R"][d + "_curl"]
            for d in ("index", "middle", "ring", "pinky", "thumb")
        ],
        np.arange(1, 6) / 10,
    )
    scene = bpy.context.scene
    keys = (
        (1, "relaxed", 0.32, 1.08, 0, (4, -5, 8)),
        (9, "index_point", 0.41, 1.42, 4, (-4, 0, -25)),
        (17, "open_present", 0.48, 1.56, 6, (-29, -26, -50)),
        (25, "open_present", 0.33, 1.54, 4, (2, -11, -49)),
        (33, "relaxed", 0.32, 1.08, 0, (4, -5, 8)),
    )
    for frame, shape, x, z, turn, wrist in keys:
        scene.frame_set(frame)
        rig.set_root()
        rig.set_cog()
        rig.set_spine((0, 1, turn / 3), (-2, -2, turn), (2, 1, -turn * 0.7))
        rig.set_foot("L")
        rig.set_foot("R")
        rig.set_hand("L", (0.30, -0.16, 1.0), (2, 4, 5))
        rig.set_hand("R", (-x, -0.28, z), wrist)
        rig.set_hand_shape("L", "relaxed")
        rig.set_hand_shape("R", shape)
        rig.keyframe_all(frame)
    assert all(fc.is_valid for fc in arm.animation_data.drivers)
    reference = _sample(arm, CORE_BONES, 1, 33)
    scene.frame_set(7)
    bake_to_clip_npz(rig, "test_wave", 1, 33, out, fps=30.0, loop=True)
    assert scene.frame_current == 7 and "CTRL_Root" in arm.pose.bones
    clip = load_clip_npz(out)
    validate_clip(clip)
    _check_wire_fk(path, clip, arm, reference)
    # Measure each driven phalanx on the wire, independent of the Blender sliders.
    for frame, shape, *_ in keys:
        for digit, chain in DIGITS.items():
            full = (35, 45, 50) if digit == "thumb" else (68, 85, 55)
            for part, degrees in zip(chain, full, strict=True):
                xyzw = clip.rot_xyzw[frame - 1, clip.bone_names.index("right" + part)]
                actual = np.degrees(2 * np.arctan2(np.linalg.norm(xyzw[:3]), abs(xyzw[3])))
                assert abs(actual - HAND_SHAPES[shape][digit] * degrees) < 0.001
    assert np.ptp(clip.rot_xyzw[:, CORE_BONES.index("spine"), 1]) > 0.01
    assert np.ptp(clip.rot_xyzw[:, CORE_BONES.index("rightUpperArm"), :3], axis=0).max() > 0.1

    arm = _import(path)
    action = apply_clip_npz_to_armature(arm, out, action_name="Wave")
    assert action.name == "Wave" and arm.animation_data.action == action
    assert len(_curves(action, 33)) == 55 * 4 + 6
    assert not arm.animation_data.use_nla
    playback = _sample(arm, CORE_BONES, 1, 33)
    np.testing.assert_allclose(playback, reference, atol=5e-6, rtol=0)
    report = run_qa(
        arm, clip, ground_tolerance_m=0.001, skate_tolerance_m=0.001, report_path=tmp / "wave.json"
    )
    assert report["ok"], report
    assert all(f["source"] == "mesh" for f in report["metrics"]["feet"].values())
    nla_action = apply_clip_npz_to_armature(arm, clip, "Wave NLA", start=5, as_nla=True)
    ad = arm.animation_data
    assert ad.use_nla and ad.action is None and len(ad.nla_tracks) == 1
    strip = ad.nla_tracks[0].strips[0]
    assert strip.action == nla_action and strip.action_slot == nla_action.slots[0]
    assert strip.frame_start == 5 and strip.frame_end == 37 and strip.extrapolation == "NOTHING"
    np.testing.assert_allclose(_sample(arm, CORE_BONES, 5, 33), reference, atol=5e-6, rtol=0)
    print("Wave max joint error in meters", np.linalg.norm((playback - reference)[:, :, :3, 3], axis=2).max())
    # A shorter normalized target keeps all local swings and scales only its hips.
    arm = _import(path)
    arm.data.transform(Matrix.Scale(0.78, 4))
    apply_clip_npz_to_armature(arm, clip)
    smaller = _sample(arm, CORE_BONES, 1, 33)
    np.testing.assert_allclose(smaller[:, :, :3, :3], reference[:, :, :3, :3], atol=5e-6, rtol=0)
    np.testing.assert_allclose(smaller[:, :, :3, 3], 0.78 * reference[:, :, :3, 3], atol=5e-6, rtol=0)


def rootless(path, tmp):
    arm = _import(path, rootless=True, roll=0.3)
    rig = ControlRig.attach(arm)
    names = rig.def_bones
    assert len(names) == 52 and all(name in CORE_BONES for name in names)
    for fr, yaw in ((1, 0), (5, 60), (9, 120)):
        bpy.context.scene.frame_set(fr)
        rig.set_root((yaw / 300, -yaw / 200, 0.0), yaw_deg=yaw)
        rig.set_cog((0.02, 0.03, -0.04))
        rig.set_spine((2, -2, 4), (0, 5, 0))
        rig.set_hand("L", (0.32, -0.35, 1.25))
        rig.set_hand_shape("L", "soft_count_two")
        rig.set_foot("L", roll_deg=yaw / 5)
        rig.keyframe_all(fr, "LINEAR")
    reference = _sample(arm, names, 1, 9)
    output = tmp / "rootless.npz"
    rig.bake_to_clip_npz("turn", 1, 9, output, fps=29.97)
    clip = load_clip_npz(output)
    assert all(n in CORE_BONES for n in clip.bone_names) and "root" not in clip.bone_names
    np.testing.assert_allclose(clip.root_pos[-1], [0.4, 0, 0.6], atol=1e-6)
    np.testing.assert_allclose(clip.root_yaw, np.radians(np.linspace(0, 120, 9)), atol=1e-6)
    arm = _import(path, rootless=True, roll=0.3)
    action = apply_clip_npz_to_armature(arm, clip)
    assert len(_curves(action, 9)) == 52 * 4 + 3
    np.testing.assert_allclose(_sample(arm, names, 1, 9), reference, atol=1e-5, rtol=0)
    fps = bpy.context.scene.render
    assert abs(fps.fps / fps.fps_base - 29.97) < 1e-4

    # Verify legacy mixamorig bone names are no longer resolved or accepted.
    arm = _import(path)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    arm.data.edit_bones["hips"].name = "mixamorig:Hips"
    bpy.ops.object.mode_set(mode="OBJECT")
    try:
        ControlRig.attach(arm)
        raise AssertionError("Expected ControlRig.attach to reject mixamorig:Hips")
    except ValueError as exc:
        assert "Missing bones" in str(exc)
    try:
        apply_clip_npz_to_armature(arm, clip)
        raise AssertionError("Expected apply_clip_npz_to_armature to reject mixamorig:Hips")
    except ValueError as exc:
        assert "no hips" in str(exc)


def sparse(path, tmp):
    """A jaw-less avatar can play a one-frame subset with only implicit root motion."""
    arm = _import(path, jawless=True)
    height = arm.data.bones["hips"].head_local.z
    clip = AvatarClip(
        clip_name="pose",
        fps=30,
        loop=True,
        source_hips_height_m=height,
        bone_names=("spine", "jaw"),
        rot_xyzw=np.array([[[0, 0, 0.5, np.sqrt(3) / 2], [0, 0, 0, 1]]], dtype=np.float32),
        hips_pos=np.array([[0.1, height, -0.2]], dtype=np.float32),
        root_pos=np.array([[0.2, 0, 0.3]], dtype=np.float32),
        root_yaw=np.array([np.pi / 2], dtype=np.float32),
    )
    pose = apply_clip_npz_to_armature(arm, clip, start=4, as_nla=True)
    assert len(_curves(pose, 1)) == 14
    # Independently rotate the horizontal hips offset +90 degrees about Y.
    np.testing.assert_allclose(arm.pose.bones["hips"].head, (0, -0.2, height), atol=1e-6)
    ad = arm.animation_data
    assert ad.nla_tracks[0].strips[0].action == pose
    local = apply_clip_npz_to_armature(arm, clip, start=10, root_motion=False)
    assert len(_curves(local, 1)) == 7
    assert not ad.use_nla and ad.nla_tracks[0].strips[0].action == pose
    np.testing.assert_allclose(arm.pose.bones["hips"].head, (0.1, 0.2, height), atol=1e-6)
    np.testing.assert_allclose(arm.pose.bones["root"].matrix_basis, np.eye(4), atol=1e-6)


def collisions(path, tmp):
    arm = _import(path)

    def surface(name, points):
        data = bpy.data.meshes.new(name)
        data.from_pydata(points, [], [(0, 1, 2)])
        obj = bpy.data.objects.new(name, data)
        bpy.context.collection.objects.link(obj)
        return obj

    horizontal = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    body = surface("Body", horizontal)
    hand = surface("Hand", [(0.1, 0.1, -1), (0.1, 0.1, 1), (0.2, 0.3, 1)])
    coat = surface("Coat", horizontal)
    coat.location.z = 0.001
    crossed = check_mesh_collisions([body, hand], [coat], clearance_m=0.002)
    assert crossed["self_intersections"] > 0 and crossed["coat_intersections"] > 0
    assert crossed["coat_near_vertices"] > 0
    coat.location.z = 0.01
    hand.location.x = -2
    assert not any(check_mesh_collisions([body, hand], [coat], clearance_m=0.002).values())
    # The edge interiors come within 1 mm. Every vertex is farther than 2 mm.
    strip = surface("Collar", [(-1, 0.3, 0.001), (2, 0.4, 0.001), (2, 0.5, 0.001)])
    near = check_mesh_collisions([body], [strip], clearance_m=0.002)
    assert near["coat_near_vertices"] == near["coat_intersections"] == 0
    assert near["coat_near_edges"] > 0
    assert not any(check_mesh_collisions([body], [strip], clearance_m=0.0005).values())

    # Report a one-frame garment failure at its absolute scene frame.
    height = arm.data.bones["hips"].head_local.z
    clip = AvatarClip(
        clip_name="fit",
        fps=30,
        loop=True,
        source_hips_height_m=height,
        bone_names=("hips",),
        rot_xyzw=np.tile(np.array([0, 0, 0, 1], np.float32), (3, 1, 1)),
        hips_pos=np.tile(np.array([0, height, 0], np.float32), (3, 1)),
    )
    apply_clip_npz_to_armature(arm, clip, start=17)
    for frame, gap in [(17, 0.01), (18, 0.001), (19, 0.01)]:
        coat.location.z = gap
        coat.keyframe_insert(data_path="location", frame=frame)
    scene = bpy.context.scene
    scene.frame_set(17, subframe=0.25)
    report = run_qa(arm, clip, frame_start=17, body_meshes=[body, coat], report_path=tmp / "coat.json")
    assert scene.frame_current == 17 and scene.frame_subframe == 0.25
    assert not report["ok"] and not report["checks"]["coat_clearance"]
    assert report["checks"]["self_collision"]
    assert report["metrics"]["intersection_frames"] == [18]
    assert json.loads((tmp / "coat.json").read_text()) == report
    passed = run_qa(
        arm,
        clip,
        frame_start=17,
        body_meshes=[body, coat],
        coat_meshes=iter([coat]),
        coat_clearance_m=0.0005,
    )
    assert passed["checks"]["coat_clearance"] and passed["checks"]["self_collision"]
    # An unweighted vertex still belongs to the mesh, even with no sole groups.
    body.data.vertices[0].co.z = -0.015
    body.data.update()
    buried = run_qa(arm, clip, frame_start=17, body_meshes=[body], check_collisions=False)
    assert not buried["checks"]["ground_clearance"] and not buried["ok"]
    assert buried["metrics"]["feet"]["left"]["source"] == "joint_proxies"
    assert buried["metrics"]["lowest_vertex"]["mesh"] == body.name
    assert abs(buried["metrics"]["lowest_vertex"]["clearance_m"] + 0.015) < 1e-6


def _fk_action(arm, count, *, sparse=True):
    """Verify FK arm keying and smooth cyclic Bezier closure, with no hand IK."""
    action = arm.animation_data.action
    curves = action.layers[0].strips[0].channelbag(action.slots[0]).fcurves
    assert all(k.interpolation == "BEZIER" for c in curves for k in c.keyframe_points)
    for side in ("L", "R"):
        assert arm.pose.bones["CTRL_IK_Hand_" + side]["ik_weight"] == 0
        assert arm.pose.bones["CTRL_FK_Shoulder_" + side]["auto_shoulder"] == 0
        for part in ("Shoulder", "Arm", "ForeArm", "Hand"):
            control = arm.pose.bones[f"CTRL_FK_{part}_{side}"]
            channels = [c for c in curves if c.data_path == control.path_from_id("rotation_euler")]
            assert len(channels) == 3
            for curve in channels:
                if sparse:
                    assert 3 < len(curve.keyframe_points) < count
                else:
                    assert len(curve.keyframe_points) == count
                assert abs(curve.evaluate(1) - curve.evaluate(count)) < 1e-5
    return curves


def soma(path, tmp, clip_name):
    from avatar_motion_rig.soma_to_control_rig import retarget_soma_to_humanoid

    name = str(clip_name)
    out = tmp / f"{name}.npz"
    retarget_soma_to_humanoid(
        rig_blend=path,
        soma_npz=tmp / "source.npz",
        out_npz=out,
        clip_name=name,
        fps=24,
        extract_cycle=True,
        meta_out=tmp / "meta.json",
    )
    source = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    clip = load_clip_npz(out)
    _fk_action(source, len(clip.hips_pos))
    arm = _import(path)
    assert clip.meta["arm_mode"] == "fk"
    action = apply_clip_npz_to_armature(arm, clip)
    _curves(action, len(clip.hips_pos))
    if name == "walk" and clip.meta["contact_source"] == "soma":
        heads = _sample(arm, ("head",), 1, len(clip.hips_pos))[:, 0, :3, :3]
        rest = np.asarray(arm.data.bones["head"].matrix_local)[:3, :3]
        np.testing.assert_allclose(heads, np.broadcast_to(rest, heads.shape), atol=5e-6, rtol=0)
    report = run_qa(arm, clip, report_path=tmp / "qa.json")
    if name == "walk":
        # The synthetic SOMA walk deliberately plants with bent legs. Preserve
        # the retargeted performance, while refusing it as a released walk.
        assert not report["ok"]
        assert {key for key, ok in report["checks"].items() if not ok} == {
            "walk_stance_knee",
            "walk_heel_strike_knee",
            "walk_forward_shin",
            "walk_pelvis_drop",
        }, report
    else:
        assert report["ok"], report
    assert report["metrics"]["lowest_vertex"]["clearance_m"] > -0.001
    apply_clip_npz_to_armature(arm, clip, root_motion=False)
    np.testing.assert_allclose(_sample(arm, ("root",), 1, len(clip.hips_pos))[:, :, :3, 3], 0, atol=1e-5)


def fk_controls(path, tmp):
    from math import cos, radians, sqrt

    from avatar_motion_rig.control_rig import MIN_KNEE_FLEX_DEG

    arm = _import(path)
    rig = ControlRig.attach(arm)
    bones = arm.pose.bones
    scene = bpy.context.scene
    values = ((11, -8, 22), (-18, 3, 9), (2, 4, -7), (-4, 6, 8))
    for side in ("L", "R"):
        rig.set_hand(side, (0.22, -0.5, 1.1))
        rig.set_arm_fk(side, *values)
        assert bones["CTRL_IK_Hand_" + side]["ik_weight"] == 0
        assert bones["CTRL_FK_Shoulder_" + side]["auto_shoulder"] == 0
        for part, xyz in zip(("Arm", "ForeArm", "Hand", "Shoulder"), values, strict=True):
            np.testing.assert_allclose(
                bones[f"CTRL_FK_{part}_{side}"].rotation_euler, np.radians(xyz), atol=1e-6
            )
    rig.set_spine(*values, neck_euler_deg=(1, 2, 3))
    rig.set_spine(*values[:3])
    for name, xyz in zip(
        ("CTRL_Spine_FK", "CTRL_Spine2_FK", "CTRL_Head", "CTRL_Spine1_FK", "CTRL_Neck_FK"),
        (*values, (1, 2, 3)),
        strict=True,
    ):
        np.testing.assert_allclose(bones[name].rotation_euler, np.radians(xyz), atol=1e-6)

    # Derive reach independently from the deform joints, including unequal lengths.
    bones["CTRL_COG"]["plant"] = 0.0
    rig.set_cog((0, 0, 0.05))
    bpy.context.view_layer.update()
    drops = []
    assert MIN_KNEE_FLEX_DEG == 6.0
    for s, side in (("L", "left"), ("R", "right")):
        hip, knee, ankle = (bones[side + p] for p in ("UpperLeg", "LowerLeg", "Foot"))
        a = (hip.bone.head_local - knee.bone.head_local).length
        b = (knee.bone.head_local - ankle.bone.head_local).length
        far = sqrt(a * a + b * b + 2 * a * b * cos(radians(6.0)))
        assert abs(bones["MCH_Goal_Foot_" + s].constraints[0].distance - far) < 1e-6
        x, y, z = hip.head - bones["MCH_Ankle_" + s].head
        drops.append(z - sqrt(far**2 - x**2 - y**2))
    lower = rig.soft_knee_cog_drop(min_flex_deg=3, softness_m=0)
    assert abs(lower - max(drops)) < 1e-6
    assert abs(rig.soft_knee_cog_drop() - 0.002) < 1e-6

    scene.frame_set(7)
    for frame, angle in zip(range(0, 17, 4), (0, 10, 0, -10, 0), strict=True):
        rig.set_spine(spine1_euler_deg=(angle, 0, 0))
        rig.keyframe_group(frame, "CTRL_Spine1_FK", offset=1)
    rig.smooth_curves("CTRL_Spine1_FK", cyclic=True)
    assert scene.frame_current == 7
    action = arm.animation_data.action
    curves = action.layers[0].strips[0].channelbag(action.slots[0]).fcurves
    assert len(curves) == 3
    fc = next(c for c in curves if c.array_index == 0)
    assert fc.data_path == bones["CTRL_Spine1_FK"].path_from_id("rotation_euler")
    keys = fc.keyframe_points
    assert [k.co.x for k in keys] == [1, 5, 9, 13, 17]
    assert all(k.interpolation == "BEZIER" for k in keys)
    start = keys[0].handle_right - keys[0].co
    end = keys[-1].co - keys[-1].handle_left
    assert abs(start.y / start.x - end.y / end.x) < 1e-6 and start.y > 0
    assert keys[1].handle_left.y == keys[1].co.y == keys[1].handle_right.y


def _check_body_mechanics(playback):
    """Measure the world-space pose independently of the authored controls."""
    pos = dict(zip(CORE_BONES, playback[:-1, :, :3, 3].swapaxes(0, 1), strict=True))

    def spread(part):
        return pos["left" + part] - pos["right" + part]

    pelvis = spread("UpperLeg")
    # The stance hip rises, shoulders counter-rotate and elbows oppose knees.
    assert np.corrcoef(pelvis[:, 2], pos["hips"][:, 0])[0, 1] > 0.8
    assert np.corrcoef(pelvis[:, 1], spread("UpperArm")[:, 1])[0, 1] < -0.5
    assert np.corrcoef(spread("LowerArm")[:, 1], spread("LowerLeg")[:, 1])[0, 1] < -0.7
    for side in ("left", "right"):
        upper = pos[side + "LowerArm"] - pos[side + "UpperArm"]
        lower = pos[side + "Hand"] - pos[side + "LowerArm"]
        cosine = np.sum(upper * lower, axis=1) / (
            np.linalg.norm(upper, axis=1) * np.linalg.norm(lower, axis=1)
        )
        assert np.max(cosine) < np.cos(np.deg2rad(8))


def locomotion(path, tmp, preset, mode, rate):
    from avatar_motion_rig import bake_locomotion_cycle, get_locomotion_profile
    from avatar_motion_rig.anim_rig_qa import check_trunk_lean

    fps, name = float(str(rate)), str(mode)
    profile = get_locomotion_profile(str(preset), name)
    out = tmp / "stride.npz"
    bind_roll = 0.3 if fps == 24 else 0.0
    arm = _import(path, roll=bind_roll)
    selected = None if profile.preset == "human" else profile.preset
    clip = bake_locomotion_cycle(arm, name, selected, out, fps=fps)
    count = len(clip.hips_pos)
    curves = _fk_action(arm, count, sparse=False)
    assert all(fc.is_valid for fc in arm.animation_data.drivers)
    for control in ("CTRL_Spine1_FK", "CTRL_Neck_FK", "CTRL_Head"):
        yaw = next(c for c in curves if c.group.name == control and c.array_index == 2)
        assert len(yaw.keyframe_points) == count
        assert abs(yaw.evaluate(1) - yaw.evaluate(count)) < 1e-5
    for side in ("L", "R"):
        roll = next(c for c in curves if c.data_path == f'pose.bones["CTRL_IK_Foot_{side}"]["roll_deg"]')
        assert max(k.co.y for k in roll.keyframe_points) > 24
        if name == "walk":
            assert min(k.co.y for k in roll.keyframe_points) < -5
    reference = _sample(arm, CORE_BONES, 1, count)
    clip = load_clip_npz(out)
    strict_lean = check_trunk_lean(clip, strict=True)
    assert strict_lean["ok"], strict_lean
    arm = _import(path, roll=bind_roll)
    apply_clip_npz_to_armature(arm, clip)
    playback = _sample(arm, CORE_BONES, 1, count)
    np.testing.assert_allclose(playback, reference, atol=8e-6, rtol=0)
    _check_body_mechanics(playback)
    report = run_qa(arm, clip, ground_substeps=4, report_path=tmp / "stride.json")
    assert report["ok"], report


def paired_strides(path, tmp, preset):
    from avatar_motion_rig import bake_locomotion_cycle

    for mode in ("walk", "run"):
        bake_locomotion_cycle(_import(path), mode, str(preset), tmp / f"{mode}.npz")


def transition(path, tmp, preset):
    rig_kit = str(Path(__file__).resolve().parents[2] / "avatar_rig_kit")
    if rig_kit not in sys.path:
        sys.path.insert(0, rig_kit)
    from avatar_motion_rig import bake_gait_transition
    from avatar_motion_rig.anim_rig_qa import (
        check_trunk_lean,
        extract_kinematic_telemetry,
        verify_clip_grounding,
        write_telemetry_csv,
    )
    from avatar_rig_kit._tooling import read_glb, read_primitive
    from avatar_rig_kit._weights import Skeleton, unpack_weights

    arm = _import(path)
    out = tmp / "transition_walk_run.npz"
    clip = bake_gait_transition(arm, preset=str(preset), destination=out)
    assert clip.clip_name == "transition_walk_run" and not clip.loop and clip.fps == 60.0
    assert "transition_schedule" in clip.meta
    lean = check_trunk_lean(clip, strict=True)
    assert lean["ok"], lean
    doc = read_glb(path)
    sk = Skeleton.from_gltf(doc, skin=0)
    attrs, _, _ = read_primitive(doc, "Body")
    verts = attrs["POSITION"].astype(np.float64)
    weights = unpack_weights(attrs["JOINTS_0"], attrs["WEIGHTS_0"], len(sk.names))
    report = verify_clip_grounding(clip, sk, verts, weights, substeps=8, stance_side="left")
    assert report["ok"], report["checks"]
    assert report["metrics"]["stance_window_transition"]["ok"]
    assert report["metrics"]["stance_window_transition"]["active_samples"] > 0
    rows = extract_kinematic_telemetry(clip, rig=sk, vertices=verts, weights=weights)
    assert len(rows) == len(clip.hips_pos)
    write_telemetry_csv(tmp / "transition.csv", rows)


def override(path, tmp):
    from avatar_motion_rig import bake_locomotion_cycle, get_locomotion_profile

    profile = get_locomotion_profile("human", speed_mps=1.75)
    clip = bake_locomotion_cycle(_import(path), profile=profile, frame_start=7)
    assert bpy.context.scene.frame_start == 7
    assert clip.meta["stride_speed_mps"] == 1.75
    arm = _import(path)
    apply_clip_npz_to_armature(arm, clip, start=7)
    report = run_qa(arm, clip, frame_start=7)
    assert report["ok"], report


def soma_ik(path, tmp):
    from avatar_motion_rig.soma_to_control_rig import retarget_soma_to_control_rig

    arm = _import(path)
    rig = ControlRig.attach(arm)
    clip = retarget_soma_to_control_rig(
        rig,
        tmp / "source.npz",
        tmp / "reach.npz",
        clip_name="reach",
        arm_mode="ik",
        trim_end_s=0.25,
        target_yaw_deg=25,
    )
    assert clip.meta["arm_mode"] == "ik" and not clip.loop
    assert all(arm.pose.bones["CTRL_IK_Hand_" + s]["ik_weight"] == 1 for s in ("L", "R"))
    np.testing.assert_allclose(clip.root_yaw, np.radians(25), atol=1e-6)


def protagonist(path, tmp, *actions):
    from avatar_motion_rig import bake_protagonist_clip
    from avatar_motion_rig.anim_rig_qa import qa_clip
    from avatar_motion_rig.clip_npz import HUMANOID_BONES

    def fresh():
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(path), merge_vertices=False)
        return next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")

    for action in actions:
        name = str(action)
        dest = tmp / (name + ".npz")
        bake_protagonist_clip(fresh(), name, dest)
        clip = load_clip_npz(dest)
        expected_fps = 60 if name == "run" else 30
        assert clip.bone_names == HUMANOID_BONES and clip.fps == expected_fps
        assert clip.loop == (name not in ("jump", "land"))
        assert clip.meta["in_place"] and not clip.hips_pos[:, [0, 2]].any()
        assert qa_clip(clip)["ok"]
        if clip.loop:
            np.testing.assert_array_equal(clip.rot_xyzw[0], clip.rot_xyzw[-1])
            np.testing.assert_array_equal(clip.hips_pos[0], clip.hips_pos[-1])
        arm = fresh()
        apply_clip_npz_to_armature(arm, clip)
        report = run_qa(arm, clip, ground_substeps=8)
        m = report["metrics"]
        assert report["ok"] and m["lowest_vertex"]["clearance_m"] >= 0, report
        if name in ("walk", "run"):
            assert clip.root_pos is not None
            assert clip.meta["preset"] == "explorer" and clip.meta["arm_mode"] == "fk"
            assert clip.meta["author_tool"] == "avatar_motion_rig.locomotion"
            assert m["trunk_lean"]["ok"]
            if name == "walk":
                assert clip.foot_contacts[0, 0]
                assert m["min_knee_flex_deg"] >= 4
                assert 6 <= m["min_anatomical_knee_flex_deg"] <= 11
                assert 0.045 <= np.ptp(clip.root_pos[:, 0]) <= 0.055
            else:
                assert 20 <= m["min_anatomical_knee_flex_deg"] <= 38
                assert len(clip.hips_pos) == 31
                np.testing.assert_array_equal(np.flatnonzero(clip.foot_contacts[:-1, 0]), np.arange(3, 11))

            # The player uses the lower ankle on each frame, filters out
            # swing velocities and takes the upper median. Blender +Y is back.
            apply_clip_npz_to_armature(arm, clip, root_motion=False)
            count = len(clip.hips_pos)
            feet = _sample(arm, ("leftFoot", "rightFoot"), 1, count)[:, :, :3, 3]
            lower = np.where(feet[1:, 0, 2] < feet[1:, 1, 2], 0, 1)
            speeds = np.diff(feet[:, :, 1], axis=0)[np.arange(count - 1), lower] * clip.fps
            speeds = np.sort(speeds[speeds > 0.1])
            captured = clip.meta["stride_m"] * clip.fps / (count - 1)
            np.testing.assert_allclose(captured, clip.meta["stride_speed_mps"])
            # During push-off the ankle advances over the planted toe
            # while the sole stays locked.
            assert abs(speeds[len(speeds) // 2] / captured - 1) < (0.01 if name == "walk" else 0.18)
            assert m["playback_skate_m"] < 0.002
        else:
            assert clip.root_pos is None and clip.root_yaw is None
            assert max(foot["max_skate_m"] for foot in m["feet"].values()) < 0.0001
        if name == "jump":
            body = bpy.data.objects["Body_Hair"]
            points = np.empty((len(body.data.vertices), 3), dtype=np.float32)
            body.data.vertices.foreach_get("co", points.ravel())
            left, low = points[:, 0] > 0, points[:, 2] < 0.25
            soles = []
            for f in range(len(clip.hips_pos)):
                bpy.context.scene.frame_set(1 + f)
                obj = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
                obj.data.vertices.foreach_get("co", points.ravel())
                z = points @ np.asarray(obj.matrix_world)[2, :3] + obj.matrix_world[2][3]
                soles.append([z[low & side].min() for side in (left, ~left)])
            heights = np.array(soles)
            apex = heights.min(axis=1).argmax()
            assert heights[[0, -1]].max() < 0.005 and heights[2].min() > 0.02
            assert 5 <= apex <= 9 and 0.25 <= heights[apex].min() <= heights[apex].max() <= 0.40


if __name__ == "__main__":
    case, glb, work, *args = sys.argv[sys.argv.index("--") + 1 :]
    assert bpy.app.version == (5, 3, 1), bpy.app.version_string
    scenarios = {"wave": wave, "rootless": rootless, "collisions": collisions, "soma": soma, "sparse": sparse}
    scenarios.update(
        protagonist=protagonist,
        fk_controls=fk_controls,
        locomotion=locomotion,
        paired_strides=paired_strides,
        transition=transition,
        soma_ik=soma_ik,
        override=override,
    )
    scenarios[case](Path(glb), Path(work), *map(Path, args))
    print("MOTION_RIG_OK", case)
