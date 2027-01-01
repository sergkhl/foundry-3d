"""AvatarClipNPZ wire checks and Blender integration for the motion rig."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from avatar_motion_rig import clip_npz
from avatar_motion_rig.clip_npz import (
    CORE_BONES,
    HUMANOID_BONES,
    AvatarClip,
    load_clip_npz,
    retarget_clip_height,
    save_clip_npz,
    validate_clip,
)

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def clip():
    return AvatarClip(
        clip_name="wave",
        fps=30.0,
        loop=True,
        source_hips_height_m=1.0,
        bone_names=("root", "hips", "leftHand", "jaw"),
        rot_xyzw=np.tile(np.array([0, 0, 0, 1], np.float32), (5, 4, 1)),
        hips_pos=np.array([[0, v, 0] for v in (1.0, 0.95, 1.1, 1.05, 1.0)], np.float32),
    )


def test_canonical_vrm_core_names_and_rejects_legacy_mixamo(clip):
    schema = json.loads((ROOT / "contracts" / "humanoid-rig-v1.schema.json").read_text())
    names = schema["x-canonical-bones"]
    assert CORE_BONES == (names["root"], *names["core54"])
    assert HUMANOID_BONES == (*CORE_BONES, *names["optionalHumanoid"])
    assert not hasattr(clip_npz, "MIXAMO_TO_VRM_CORE")
    validate_clip(clip)
    for bad_name in (
        "mixamorig:Hips",
        "mixamorig:Spine1",
        "mixamorig:Spine2",
        "mixamorig:RightForeArm",
        "mixamorig:LeftUpLeg",
        "mixamorig:LeftHandThumb1",
        "mixamorig:RightHandPinky2",
        "mixamorig:RightToeBase",
        "unknownCustomBone",
    ):
        with pytest.raises(ValueError, match="canonical humanoid bones"):
            validate_clip(replace(clip, bone_names=(*clip.bone_names[:3], bad_name)))


def test_npz_save_keeps_previous_clip_if_encoding_fails(clip, tmp_path, monkeypatch):
    path = tmp_path / "wave.npz"
    save_clip_npz(path, clip)
    before = path.read_bytes()

    def interrupted(stream, **_arrays):
        stream.write(b"incomplete")
        assert path.read_bytes() == before
        raise OSError("interrupted")

    monkeypatch.setattr(np, "savez_compressed", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        save_clip_npz(path, clip)
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("optional", [True, False])
def test_npz_round_trip(clip, tmp_path, optional):
    if optional:
        clip.root_yaw = np.linspace(0.0, 1.5, 5, dtype=np.float32)
        clip.root_pos = np.arange(15, dtype=np.float32).reshape(5, 3)
        clip.foot_contacts = np.array(
            [[True, False], [False, True], [False, True], [True, True], [True, False]]
        )
        clip.face_arkit52 = np.linspace(0.0, 1.0, 260, dtype=np.float32).reshape(5, 52)
        clip.meta = {"author_tool": "tests", "in_place": True, "notes": ["v1", 1]}
    path = tmp_path / "clips" / "wave.npz"
    save_clip_npz(path, clip)
    with np.load(path, allow_pickle=False) as data:
        keys = {
            "schema_version",
            "skeleton",
            "clip_name",
            "fps",
            "loop",
            "source_hips_height_m",
            "bone_names",
            "rot_xyzw",
            "hips_pos",
        }
        if optional:
            keys.update(("root_pos", "root_yaw", "foot_contacts", "face_arkit52", "meta_json"))
        assert set(data.files) == keys
        assert data["schema_version"].item() == "avatar-clip-npz-v1"
        assert data["skeleton"].item() == "humanoid-rig-v1"
        for key in data.files:
            if key in {"schema_version", "skeleton", "clip_name", "bone_names", "meta_json"}:
                assert data[key].dtype.kind == "U"
            elif key in {"loop", "foot_contacts"}:
                assert data[key].dtype == np.bool_
            else:
                assert data[key].dtype == np.float32
            if key in {
                "schema_version",
                "skeleton",
                "clip_name",
                "fps",
                "loop",
                "source_hips_height_m",
                "meta_json",
            }:
                assert data[key].shape == ()
    restored = load_clip_npz(path)
    for key, val in vars(clip).items():
        if isinstance(val, np.ndarray):
            np.testing.assert_array_equal(getattr(restored, key), val)
        else:
            assert getattr(restored, key) == val


@pytest.mark.parametrize(
    "name",
    [
        "leftUpperArmTwist",
        "rightLowerLegTwist",
        "Hair_01",
        "spring_tail",
        "Socket_Chest",
        "mixamorig:Hips",
        "CTRL_Root",
        "MCH_Hand_L",
        "root",
    ],
)
def test_reject_non_humanoid_or_duplicate_tracks(clip, name):
    clip.bone_names = (*clip.bone_names[:3], name)
    with pytest.raises(ValueError, match="canonical|unique"):
        validate_clip(clip)


@pytest.mark.parametrize(
    "field, value",
    [
        ("schema_version", "v2"),
        ("skeleton", "other"),
        ("clip_name", ""),
        ("fps", 0),
        ("fps", float("inf")),
        ("loop", 1),
        ("source_hips_height_m", -0.1),
        ("rot_xyzw", np.empty((0, 4, 4))),
        ("rot_xyzw", np.zeros((5, 4, 4))),
        ("hips_pos", np.zeros((4, 3))),
        ("hips_pos", np.full((5, 3), np.nan)),
        ("root_yaw", np.zeros((5, 1))),
        ("root_pos", np.full((5, 3), np.inf)),
        ("face_arkit52", np.zeros((5, 51))),
        ("foot_contacts", np.zeros((5, 2))),
        ("foot_contacts", np.zeros((5, 1), dtype=bool)),
        ("meta", {"bad": float("nan")}),
    ],
)
def test_reject_bad_fields(clip, field, value):
    with pytest.raises((TypeError, ValueError), match=field):
        validate_clip(replace(clip, **{field: value}))


@pytest.mark.parametrize(
    "key, value",
    [
        ("schema_version", np.str_("v2")),
        ("skeleton", np.str_("arbitrary")),
        ("fps", np.float64(30)),
        ("loop", np.array([True])),
        ("bone_names", np.array(["hips"], object)),
        ("rot_xyzw", np.zeros((5, 4, 4), np.float64)),
        ("hips_pos", None),
        ("meta_json", np.str_("[]")),
        ("meta_json", np.str_("oops")),
        ("extra", np.bool_(True)),
    ],
)
def test_reject_malformed_archives(tmp_path, clip, key, value):
    path = tmp_path / "invalid.npz"
    save_clip_npz(path, clip)
    with np.load(path, allow_pickle=False) as data:
        fields = dict(data)
    if value is None:
        del fields[key]
    else:
        fields[key] = value
    np.savez(path, **fields)
    with pytest.raises(ValueError):
        load_clip_npz(path)


def test_quaternion_sign_continuity(clip):
    clip.rot_xyzw[2:, 1] *= -1
    with pytest.raises(ValueError, match="sign-continuous"):
        validate_clip(clip)
    # A continuous 360 degree turn can have antipodal endpoints.
    half = np.linspace(0, np.pi, 5)
    clip.rot_xyzw[:, 1, 1] = np.sin(half)
    clip.rot_xyzw[:, 1, 3] = np.cos(half)
    validate_clip(clip)


@pytest.mark.parametrize(
    "angle, meters, ok",
    [
        (0.5, 0.002, True),
        (0.501, 0, False),
        (0, 0.00201, False),
        (0.45, 0.0019, True),
    ],
)
def test_loop_closure(clip, angle, meters, ok):
    half = np.radians(angle) / 2
    clip.rot_xyzw[-1, 2] = [np.sin(half), 0, 0, np.cos(half)]
    clip.hips_pos[-1, 0] = meters
    if ok:
        validate_clip(clip)
    else:
        with pytest.raises(ValueError, match="loop closure"):
            validate_clip(clip)
        validate_clip(replace(clip, loop=False))


@pytest.mark.parametrize("axis", [0, 2])
def test_in_place_drift(clip, axis):
    clip.hips_pos[2, axis] = 0.0000099
    validate_clip(clip, in_place=True)
    clip.hips_pos[2, axis] = -0.00001
    validate_clip(clip)
    with pytest.raises(ValueError, match="in-place"):
        validate_clip(clip, in_place=True)
    for name in ("walk", "run", "jump", "fall", "land", "hover"):
        with pytest.raises(ValueError, match="in-place"):
            validate_clip(replace(clip, clip_name=name))


def test_retarget_only_hips(clip):
    clip.hips_pos[2] = [0.5, 1.1, -0.2]
    clip.root_pos = np.ones((5, 3), dtype=np.float32)
    target = retarget_clip_height(clip, 1.25)
    assert target.source_hips_height_m == 1.25 and clip.source_hips_height_m == 1
    assert not np.shares_memory(clip.hips_pos, target.hips_pos)
    np.testing.assert_allclose(target.hips_pos, clip.hips_pos * 1.25)
    np.testing.assert_array_equal(target.rot_xyzw, clip.rot_xyzw)
    np.testing.assert_array_equal(target.root_pos, clip.root_pos)
    np.testing.assert_allclose(retarget_clip_height(target, 1).hips_pos, clip.hips_pos)
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="target_hips_height_m"):
            retarget_clip_height(clip, bad)


def test_qa_reports_open_loop_and_excess_joint_angle(clip, tmp_path):
    from avatar_motion_rig.anim_rig_qa import qa_clip, write_qa_report

    clip.rot_xyzw[2, 2, :] = [1, 0, 0, 0]
    clip.hips_pos[-1, 0] = 0.025
    report = qa_clip(clip)
    assert not report["ok"]
    assert report["checks"] == {"loop_closure": False, "joint_limits": False}
    assert report["metrics"]["joints"]["violations"]["leftHand"]["first_sample"] == 2
    path = write_qa_report(tmp_path / "qa" / "failure.json", report)
    assert json.loads(path.read_text()) == report
    with pytest.raises(TypeError, match="loop"):
        qa_clip(replace(clip, loop="false"))


def test_qa_tracks_slide_and_foot_clearance():
    from avatar_motion_rig.anim_rig_qa import check_foot_motion

    points = np.zeros((6, 2, 3))
    points[:, 0, 1] = 0.15
    points[:4, :, 0] = np.arange(4)[:, None] * 0.007
    points[1, 0, 2] = 0.12  # Heel rises. The toe stays planted.
    points[2, 1, 2] = -0.013
    points[3, :, 2] = 0.019
    points[4, :, 2] = 0.14  # Swing phase.
    points[5, :, 0] = 0.3
    result = check_foot_motion(points, np.array([True, True, True, True, False, True]))
    assert result["max_step_m"] == pytest.approx(0.007)
    assert result["max_skate_m"] == pytest.approx(0.021)
    assert result["max_penetration_m"] == pytest.approx(0.013)
    assert result["max_contact_gap_m"] == pytest.approx(0.019)


@pytest.mark.parametrize("yaw", [0, np.pi / 2])
def test_qa_follows_a_plant_across_the_loop_seam(yaw):
    from avatar_motion_rig.anim_rig_qa import check_foot_motion

    points = np.zeros((5, 1, 3))
    points[1, 0, 0] = 0.009
    points[2, 0] = [0.5, 0, 0.12]
    points[4, 0, 0] = 1.0
    points[3, 0, :2] = points[4, 0, :2] - 0.009 * np.array([np.cos(yaw), np.sin(yaw)])
    assert check_foot_motion(points)["max_skate_m"] == pytest.approx(0.009)
    loop = check_foot_motion(points, loop=True, cycle_yaw_rad=yaw)
    assert loop["max_step_m"] == pytest.approx(0.009)
    assert loop["max_skate_m"] == pytest.approx(0.018)


def _blender(case, tmp_path, *args, glb=None):
    import os
    import shutil
    import subprocess

    blender = (
        os.environ.get("BLENDER")
        or shutil.which("blender")
        or "/Applications/Blender.app/Contents/MacOS/Blender"
    )
    if not shutil.which(blender):
        pytest.skip("Blender 5.3.1 is required")
    if glb is None:
        env_glb = (os.environ.get("FOUNDRY_TEST_RIG_GLB") or "").strip()
        candidate = Path(env_glb).expanduser() if env_glb else None
        if candidate is None or not candidate.is_file():
            pytest.skip("Set FOUNDRY_TEST_RIG_GLB to a local VRM-Core rig GLB to test Blender playback")
        glb = candidate
    script = Path(__file__).with_name("_blender_motion.py")
    result = subprocess.run(
        [
            blender,
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(script),
            "--",
            case,
            str(glb),
            str(tmp_path),
            *map(str, args),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, log
    assert "MOTION_RIG_OK" in result.stdout and "Dependency cycle detected" not in log, log
    return glb


def test_blender_wave_bake_and_playback(tmp_path):
    wave = tmp_path / "test_wave_clip.npz"
    _blender("wave", tmp_path, wave)
    restored = load_clip_npz(wave)
    assert restored.bone_names == CORE_BONES
    assert restored.loop and restored.rot_xyzw.shape == (33, 55, 4)
    assert restored.foot_contacts.all()
    report = json.loads((tmp_path / "wave.json").read_text())
    assert report["ok"] and report["metrics"]["collision_frames"] == 33
    assert all(
        report["checks"][name]
        for name in (
            "self_collision",
            "foot_skate",
            "ground_clearance",
            "knee_direction",
            "loop_closure",
            "joint_limits",
        )
    )


def test_blender_rootless_canonical_rig_and_rejects_mixamo(tmp_path):
    _blender("rootless", tmp_path)


def test_blender_sparse_action_on_existing_nla(tmp_path):
    _blender("sparse", tmp_path)


def test_blender_bvh_collisions_and_coat_gap(tmp_path):
    _blender("collisions", tmp_path)


def _gait(full):
    """Analytic Y-up gait with a planted heel, a swing phase and a moving root."""
    from avatar_motion_rig.soma_to_control_rig import SOMA30, SOMA77

    names = SOMA77 if full else SOMA30
    period, stride, support = (20, 1.4, 0.35) if full else (30, 0.86, 0.55)
    count = period * 2 + 1
    points = np.zeros((count, len(names), 3), np.float32)
    flags = np.zeros((count, 4), bool)
    for k in range(count):
        phase = k / period
        z = stride * phase
        y = 0.94 - (0.03 if full else 0.014) * np.cos(4 * np.pi * phase)
        row = {
            "Hips": [0, y, z],
            "Spine1": [0, y + 0.065, z + 0.005],
            "Spine2": [0, y + 0.16, z + 0.014],
            "Chest": [0, y + 0.24, z + 0.022],
            "Neck1": [0, y + 0.47, z + 0.046],
            "Head": [0, y + 0.6, z + 0.056],
        }
        for i, side in enumerate(("Left", "Right")):
            sign = 1 - 2 * i
            t = (phase + 0.5 * i) % 1
            swing = max(0, (t - support) / (1 - support))
            flags[k, i * 2 : i * 2 + 2] = t < support
            ankle_z = z + stride * (0.5 * support - t + swing * swing * (3 - 2 * swing))
            ankle_y = 0.08 + (0.22 if full else 0.12) * np.sin(np.pi * swing) ** 2
            hip = np.array((0.103 * sign, y - 0.065, z))
            ankle = np.array((0.103 * sign, ankle_y, ankle_z))
            delta = ankle - hip
            forward = np.array([0.0, delta[2], -delta[1]]) / np.linalg.norm(delta)
            bend = np.sqrt(max(0, 0.425**2 - (delta @ delta) / 4))
            row[side + "Leg"] = hip
            row[side + "Shin"] = (hip + ankle) / 2 + forward * bend
            row[side + "Foot"] = ankle
            row[side + "ToeBase"] = ankle + [0, -0.05, 0.135]
            swing_z = -0.095 * np.cos(t * 2 * np.pi)
            shoulder = np.array([0.185 * sign, y + 0.425, z])
            elbow = shoulder + [sign * 0.11, -0.22, swing_z]
            hand = elbow + [sign * 0.04, -0.22, swing_z + 0.1]
            row[side + "Arm"], row[side + "ForeArm"], row[side + "Hand"] = shoulder, elbow, hand
            if full:
                row[side + "Shoulder"] = shoulder - [0.135 * sign, 0, 0.18 * swing_z]
                row[side + "HandMiddle1"] = hand + 0.32 * (hand - elbow) + [0, 0, 0.006]
                for digit, bend_deg in (("Index", 10), ("Middle", 32), ("Ring", 50), ("Pinky", 65)):
                    angle = np.radians(bend_deg)
                    base = side + "Hand" + digit
                    row[base + "2"] = hand + [0, -0.05, 0]
                    row[base + "3"] = hand + [0, -0.08, 0]
                    row[base + "4"] = row[base + "3"] + [0, -0.03 * np.cos(angle), 0.03 * np.sin(angle)]
        for name, pos in row.items():
            points[k, names.index(name)] = pos
    return points, flags


@pytest.mark.parametrize("marker", ["HandMiddle1", "HandMiddleEnd"])
def test_soma_arm_directions_use_valid_markers_and_handle_dropouts(marker):
    from avatar_motion_rig.soma_to_control_rig import _arm_directions

    joints = {
        "LeftShoulder": np.array([0.05, 0, 1.4]),
        "LeftArm": np.array([0.18, 0, 1.4]),
        "LeftForeArm": np.array([0.18, 0, 1.1]),
        "LeftHand": np.array([0.18, -0.25, 1.1]),
        "Left" + marker: np.array([0.18, -0.33, 1.09]),
    }
    upper, lower, clavicle, wrist = _arm_directions(joints, "Left")
    np.testing.assert_allclose([upper, lower], [[0, 0, -1], [0, -1, 0]])
    np.testing.assert_allclose([clavicle, wrist], [[0.13, 0, 0], [0, -0.08, -0.01]])
    joints["LeftShoulder"] = np.zeros(3)
    joints["Left" + marker] = joints["LeftHand"]
    assert _arm_directions(joints, "Left")[2:] == (None, None)


@pytest.mark.parametrize("full", [False, True])
def test_soma_standalone_batched_and_manifest_names(full, tmp_path):
    from avatar_motion_rig.soma_to_control_rig import SOMA30, SOMA77, load_soma_clip

    points, flags = _gait(full)
    path = tmp_path / "source.npz"
    names = SOMA77 if full else SOMA30
    assert len(names) == (77 if full else 30)
    assert names.index("RightShin") == (73 if full else 27)
    flags[0] = [False, True, False, False]
    np.savez(path, posed_joints=points, foot_contacts=flags)
    soma = load_soma_clip(path)
    assert soma.names == names and soma.fps == 30
    assert soma.foot_contacts[0].tolist() == [True, False]
    np.savez(path, pos=np.stack([points, points + 1]), foot_contacts=np.stack([flags, flags]))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({f"bone_names_{len(names)}": names, "fps": 60}))
    soma = load_soma_clip(path, manifest, sample=1)
    np.testing.assert_allclose(soma.joints_yup, points + 1)
    assert soma.fps == 60
    np.savez(path, pos=points[:, ::-1], names=names[::-1], fps=24)
    assert load_soma_clip(path).names == names[::-1]
    with pytest.raises(ValueError, match="sample"):
        load_soma_clip(path, sample=2)


@pytest.mark.parametrize(
    "case", ["empty", "names", "contacts", "unknown", "nonfinite", "fps", "pickle", "axes", "nan_axes"]
)
def test_reject_invalid_soma(case, tmp_path):
    from avatar_motion_rig.soma_to_control_rig import SOMA30, load_soma_clip

    points, flags = _gait(False)
    fields = {"posed_joints": points, "foot_contacts": flags}
    if case == "empty":
        fields.pop("posed_joints")
    elif case == "names":
        fields["bone_names"] = ["missing"] * 30
    elif case == "contacts":
        fields["foot_contacts"] = flags[:, :3]
    elif case == "unknown":
        fields["posed_joints"] = points[:, :29]
    elif case == "nonfinite":
        points[0, 1, 2] = np.nan
    elif case == "fps":
        fields["fps"] = 0
    elif case == "pickle":
        fields["names"] = np.array(SOMA30, object)
    elif case == "axes":
        fields["global_rot_mats"] = np.zeros((*points.shape[:2], 3))
    elif case == "nan_axes":
        fields["global_rot_mats"] = np.full((*points.shape[:2], 3, 3), np.nan)
    path = tmp_path / "bad.npz"
    np.savez(path, **fields)
    with pytest.raises(ValueError):
        load_soma_clip(path)


@pytest.mark.parametrize("full", [False, True], ids=["walk-SOMA30", "run-SOMA77"])
@pytest.mark.parametrize("points_only", [False, True], ids=["contacts", "positions-only"])
def test_blender_soma_retarget_and_replay(full, points_only, tmp_path):
    name = "run" if full else "walk"
    points, flags = _gait(full)
    fields = {"pos": points} if points_only else {"posed_joints": points, "foot_contacts": flags}
    if not full and not points_only:
        # A level gaze with a forward-sloping neck needs an independent head basis.
        fields["global_rot_mats"] = np.tile(np.eye(3, dtype=np.float32), (*points.shape[:2], 1, 1))
    np.savez(tmp_path / "source.npz", **fields)
    _blender("soma", tmp_path, name)
    clip = load_clip_npz(tmp_path / f"{name}.npz")
    validate_clip(clip, in_place=True)
    assert clip.loop and clip.meta["soma_joints"] == points.shape[1]
    assert clip.meta["extracted_cycle"] and clip.fps == 24
    assert clip.meta["contact_source"] == ("inferred" if points_only else "soma")
    assert clip.meta["arm_mode"] == "fk" and clip.meta["root_motion"]
    distance = np.linalg.norm(clip.root_pos[-1] - clip.root_pos[0])
    assert clip.meta["stride_speed_mps"] == pytest.approx(distance * clip.fps / (len(clip.hips_pos) - 1))
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["clip"] == name and meta["frames"] == len(clip.hips_pos)
    assert np.max(np.abs(clip.hips_pos[:, [0, 2]])) == 0
    assert np.ptp(clip.hips_pos[:, 1]) > 0.01
    assert clip.root_pos[-1, 2] > 0.5
    assert np.all(clip.foot_contacts.any(axis=0) & ~clip.foot_contacts.all(axis=0))
    assert np.ptp(clip.rot_xyzw[:, clip.bone_names.index("rightUpperLeg"), 0]) > 0.15
    if full:
        index = clip.bone_names.index("leftIndexIntermediate")
        ring = clip.bone_names.index("leftRingIntermediate")
        assert abs(clip.rot_xyzw[0, ring, 3]) < abs(clip.rot_xyzw[0, index, 3])


@pytest.mark.parametrize("preset", ["scholar", "explorer", "human"])
@pytest.mark.parametrize("mode", ["walk", "run"])
def test_locomotion_presets_are_independent_and_configurable(preset, mode):
    from avatar_motion_rig import RUN_TARGET_HZ, WALK_TARGET_HZ, LocomotionProfile, get_locomotion_profile

    p = get_locomotion_profile(preset, mode)
    assert isinstance(p, LocomotionProfile)
    assert (p.preset, p.mode) == (preset, mode)
    if mode == "walk":
        assert 1.75 <= p.speed_mps <= 1.85
        assert 0.55 <= p.support_fraction <= 0.62
        assert p.default_fps == WALK_TARGET_HZ == 30.0
        assert 4.0 <= p.lean_deg <= 9.0
    else:
        assert 4.8 <= p.speed_mps <= 5.2
        assert 0.22 <= p.support_fraction <= 0.28
        assert p.default_fps == RUN_TARGET_HZ == 60.0
        assert 12.0 <= p.lean_deg <= 18.0
    other = get_locomotion_profile(preset, mode, speed_mps=1.48)
    assert other == replace(p, speed_mps=1.48)
    assert get_locomotion_profile(preset, mode) == p


def test_locomotion_invalid_inputs_fail_before_attaching():
    from avatar_motion_rig import bake_locomotion_cycle, get_locomotion_profile
    from avatar_motion_rig.soma_to_control_rig import retarget_soma_to_control_rig

    with pytest.raises(ValueError, match="preset"):
        get_locomotion_profile("typo", "walk")
    with pytest.raises(ValueError, match="preset"):
        get_locomotion_profile("mpfb", "walk")
    with pytest.raises(ValueError, match="mode"):
        bake_locomotion_cycle(None, "swim")
    with pytest.raises(ValueError, match="mode"):
        bake_locomotion_cycle(None, "run", get_locomotion_profile("human", "walk"))
    with pytest.raises(ValueError, match="positive"):
        bake_locomotion_cycle(None, fps=0)
    with pytest.raises(ValueError, match="finite"):
        bake_locomotion_cycle(None, profile=get_locomotion_profile("human", heel_deg=np.nan))
    with pytest.raises(ValueError, match="support_fraction"):
        bake_locomotion_cycle(None, profile=get_locomotion_profile("human", support_fraction=0.4))
    with pytest.raises(ValueError, match="arm_mode"):
        retarget_soma_to_control_rig(None, "absent", "absent", arm_mode="bad")


@pytest.mark.parametrize("loop", [True, False])
def test_knee_anticipation_limits_both_legs_without_flattening_bends(loop):
    from avatar_motion_rig.locomotion import _anticipate_extension

    flex = np.full((9, 2), 10.0)
    flex[1, 0] = flex[-2, 1] = 45
    original = flex.copy()
    result = _anticipate_extension(flex, 10, loop)
    np.testing.assert_array_equal(flex, original)
    assert np.max(np.abs(np.diff(result, axis=0))) <= 10
    assert np.all(result >= flex)
    expected = [35, 45, 35, 25, 15, 10, 15, 25, 35] if loop else [35, 45, 35, 25, 15, 10, 10, 10, 10]
    np.testing.assert_array_equal(result, np.column_stack((expected, expected[::-1])))


def _rotations(degrees):
    half = np.radians(np.asarray(degrees)) / 2
    zeros = np.zeros_like(half)
    return np.stack((np.sin(half), zeros, zeros, np.cos(half)), axis=-1)


def _qa_stride(mode="walk", fps=30.0):
    bones = (
        "chest",
        "neck",
        *(
            side + part
            for side in ("left", "right")
            for part in ("Shoulder", "UpperArm", "LowerArm", "Hand", "LowerLeg")
        ),
    )
    phase = np.arange(11)
    contacts = np.column_stack((phase % 10, (phase + 5) % 10)) < (6 if mode == "walk" else 4)
    degrees = np.broadcast_to(10 + 3 * np.sin(np.pi * phase[:, None] / 5), (11, len(bones))).copy()
    degrees[:, -1] = 20.0
    return AvatarClip(
        mode,
        fps,
        True,
        1.0,
        bones,
        _rotations(degrees),
        np.tile([0.0, 1.0, 0.0], (11, 1)),
        foot_contacts=contacts,
    )


def _walk_with_bind_bend():
    """Three degrees of bind bend plus six local degrees give nine anatomical degrees."""
    clip = _qa_stride()
    bones = (*clip.bone_names, "leftUpperLeg", "rightUpperLeg")
    q = np.concatenate((clip.rot_xyzw, _rotations(np.full((11, 2), -21.0))), axis=1)
    names = ["hips", "chest"]
    parents = [-1, 0]
    rest = [[0, 1, 0], [0, 1.4, 0]]
    for side, x in (("left", 0.1), ("right", -0.1)):
        q[:, bones.index(side + "LowerLeg")] = _rotations(6)
        parent = len(names)
        names.extend(side + part for part in ("UpperLeg", "LowerLeg", "Foot"))
        parents.extend((0, parent, parent + 1))
        rest.extend(([x, 0.95, 0], [x, 0.55, 0], [x, 0.15, -0.4 * np.tan(np.radians(3))]))
    return replace(clip, bone_names=bones, rot_xyzw=q), {"names": names, "parents": parents, "positions": rest}


def test_walk_posture_rejects_a_crouch_and_measures_the_bind_bend():
    from avatar_motion_rig.anim_rig_qa import qa_clip

    clip, rig = _walk_with_bind_bend()
    upright = qa_clip(clip, rig=rig, strict_walk=True)
    assert upright["ok"]
    assert upright["metrics"]["min_knee_flex_deg"] == pytest.approx(6)
    assert upright["metrics"]["min_anatomical_knee_flex_deg"] == pytest.approx(9)
    for side in ("left", "right"):
        leg = upright["metrics"]["walk_posture"][side]
        assert leg["peak_forward_shin_deg"] == pytest.approx(12)
        assert leg["max_heel_strike_knee_deg"] == pytest.approx(9)
        clip.rot_xyzw[:, clip.bone_names.index(side + "LowerLeg")] = _rotations(41)
    clip.hips_pos[:, 1] -= 0.05
    assert not qa_clip(clip)["checks"]["walk_pelvis_drop"]
    report = qa_clip(clip, rig=rig)
    assert not report["ok"]
    assert {name for name, ok in report["checks"].items() if not ok} == {
        "walk_stance_knee", "walk_heel_strike_knee", "walk_forward_shin", "walk_pelvis_drop"
    }


@pytest.mark.parametrize("side,strike", [("left", 0), ("right", 5)])
@pytest.mark.parametrize("strict", [False, True])
def test_walk_posture_limits_apply_to_each_stance_and_strike(side, strike, strict):
    from avatar_motion_rig.anim_rig_qa import qa_clip

    for gate, limit in (
        ("walk_stance_knee", 12 if strict else 13),
        ("walk_heel_strike_knee", 22 if strict else 25),
        ("walk_forward_shin", 10 if strict else 8),
        ("walk_pelvis_drop", 10 if strict else 15),
    ):
        for delta in (0, 0.01):
            clip, rig = _walk_with_bind_bend()
            knee = clip.bone_names.index(side + "LowerLeg")
            if gate == "walk_stance_knee":
                clip.rot_xyzw[:, knee] = _rotations(limit + delta - 3)
                # Even a fully extended swing must not mask a bent stance.
                free = ~clip.foot_contacts[:, int(side == "right")]
                clip.rot_xyzw[free, knee] = _rotations(6)
            elif gate == "walk_heel_strike_knee":
                clip.rot_xyzw[strike, knee] = _rotations(limit + delta - 3)
                clip.rot_xyzw[-1] = clip.rot_xyzw[0]
            elif gate == "walk_forward_shin":
                clip.rot_xyzw[:, clip.bone_names.index(side + "UpperLeg")] = _rotations(-9 - limit + delta)
            else:
                clip.hips_pos[:, 1] -= (limit + delta) / 1000
            report = qa_clip(clip, rig=rig, strict_walk=strict)
            assert report["checks"][gate] == (delta == 0), (gate, report["metrics"])


def test_walk_posture_requires_leg_geometry_and_actual_strikes():
    from avatar_motion_rig.anim_rig_qa import qa_clip

    clip, rig = _walk_with_bind_bend()
    with pytest.raises(ValueError, match="requires a rig"):
        qa_clip(clip, strict_walk=True)
    for flags in (None, np.ones_like(clip.foot_contacts)):
        report = qa_clip(replace(clip, foot_contacts=flags), rig=rig)
        assert not report["ok"] and not report["checks"]["walk_heel_strike_knee"]
    rig["positions"][-1] = rig["positions"][-2]
    with pytest.raises(ValueError, match="leg geometry"):
        qa_clip(clip, rig=rig)
    rig["names"][-1] = "unmapped"
    with pytest.raises(ValueError, match="complete right leg"):
        qa_clip(clip, rig=rig)


@pytest.mark.parametrize("mode,limit", [("walk", 12.0), ("run", 18.0)])
@pytest.mark.parametrize("fps", [24, 30, 60, 120])
def test_knee_velocity_limit_in_real_time(mode, limit, fps):
    from avatar_motion_rig.anim_rig_qa import qa_clip

    stride = _qa_stride(mode, fps)
    limit *= 30 / fps
    for delta, ok in [(limit, True), (limit + 0.01, False)]:
        stride.rot_xyzw[1, -1] = _rotations(20 + delta)
        report = qa_clip(stride)
        assert report["ok"] == ok
        assert report["checks"]["max_knee_vel_deg_per_frame"] == ok
        assert report["metrics"]["max_knee_vel_deg_per_frame"] == pytest.approx(delta)
        assert report["metrics"]["knee_vel_limit_deg_per_frame"] == limit


def test_qa_rejects_hyperextension_and_counts_unique_contact_samples():
    from avatar_motion_rig.anim_rig_qa import qa_clip

    stride = _qa_stride()
    report = qa_clip(stride)
    assert report["ok"]
    m = report["metrics"]
    assert (m["double_support_frames"], m["single_support_frames"], m["flight_frames"]) == (2, 8, 0)
    stride.rot_xyzw[:, -1] = _rotations(4)
    assert qa_clip(stride)["ok"]
    stride.rot_xyzw[2, -1] = _rotations(3.99)
    assert not qa_clip(stride)["checks"]["min_knee_flex_deg"]
    for contacts in (None, ~stride.foot_contacts, np.ones((11, 2), dtype=bool)):
        assert not qa_clip(replace(stride, foot_contacts=contacts))["checks"]["walk_gait_phases"]
    mismatched = stride.foot_contacts.copy()
    mismatched[-1] = False
    assert not qa_clip(replace(stride, foot_contacts=mismatched))["checks"]["walk_gait_phases"]
    stride.foot_contacts[1] = False
    assert not qa_clip(stride)["checks"]["walk_gait_phases"]
    run = _qa_stride("run")
    assert qa_clip(run)["metrics"]["flight_frames"] == 2
    run.foot_contacts[:, 1] = ~run.foot_contacts[:, 0]
    assert not qa_clip(run)["checks"]["run_gait_phases"]


def test_qa_distinguishes_rotation_range_from_angle_to_bind_and_rejects_flips():
    from avatar_motion_rig.anim_rig_qa import qa_clip

    stride = _qa_stride()
    for name in stride.bone_names:
        if name.endswith("LowerLeg"):
            continue
        q = stride.rot_xyzw.copy()
        q[:, stride.bone_names.index(name)] = _rotations(11.0)
        result = qa_clip(replace(stride, rot_xyzw=q))
        assert not result["checks"]["fk_chain_activity"]
        assert result["metrics"]["fk_chain_activity"][name] < 1e-5
    elbow = stride.bone_names.index("rightLowerArm")
    for delta, ok in [(89.99, True), (90.0, False), (117.0, False)]:
        stride.rot_xyzw[:, elbow] = _rotations(-delta / 2)
        stride.rot_xyzw[5, elbow] = _rotations(delta / 2)
        result = qa_clip(stride)
        assert result["checks"]["fk_chain_activity"] == ok
        assert result["metrics"]["fk_chain_activity"]["rightLowerArm"] == pytest.approx(delta)
        assert result["metrics"]["elbow_flips"] == (0 if ok else 2)


def test_blender_fk_controls_reach_and_cyclic_tangents(tmp_path):
    _blender("fk_controls", tmp_path)


def test_blender_soma_explicit_hand_ik(tmp_path):
    points, flags = _gait(False)
    np.savez(tmp_path / "source.npz", pos=points, foot_contacts=flags)
    _blender("soma_ik", tmp_path)


def test_blender_human_speed_override_in_memory_and_offset_start(tmp_path):
    _blender("override", tmp_path)


@pytest.mark.parametrize(
    "preset, fps",
    [
        ("scholar", 30),
        ("explorer", 30),
        ("human", 30),
        ("human", 60),
        ("human", 120),
        ("human", 24),
    ],
)
@pytest.mark.parametrize("mode", ["walk", "run"])
def test_blender_locomotion_bake_and_replay(preset, mode, fps, tmp_path):
    from avatar_motion_rig import get_locomotion_profile
    from avatar_motion_rig.anim_rig_qa import qa_clip

    _blender("locomotion", tmp_path, preset, mode, fps)
    clip = load_clip_npz(tmp_path / "stride.npz")
    report = json.loads((tmp_path / "stride.json").read_text())
    assert qa_clip(clip)["ok"] and report["ok"]
    assert clip.loop and clip.fps == fps and clip.meta["root_motion"] and clip.meta["preset"] == preset
    speed = get_locomotion_profile(preset, mode).speed_mps
    period = len(clip.hips_pos) - 1
    assert clip.meta["stride_speed_mps"] == speed
    assert clip.meta["arm_mode"] == "fk"
    assert clip.meta["stride_m"] == pytest.approx(speed * period / fps)
    assert clip.root_pos[-1, 2] * fps / period == pytest.approx(speed, abs=1e-6)
    np.testing.assert_allclose(clip.root_pos[:, 2], speed * np.arange(period + 1) / fps, atol=1e-6)
    np.testing.assert_allclose(clip.root_pos[[0, -1], :2], 0, atol=1e-7)
    assert not np.any(clip.root_yaw) and not np.any(clip.hips_pos[:, [0, 2]])
    assert np.ptp(clip.root_pos[:, 0]) > 0.02
    assert np.ptp(clip.hips_pos[:, 1]) > 0.008
    assert np.max(np.abs(np.diff(clip.hips_pos[:, 1]))) * fps < 1.8
    assert np.array_equal(clip.foot_contacts[0], clip.foot_contacts[-1])
    assert np.array_equal(np.roll(clip.foot_contacts[:-1, 0], period // 2), clip.foot_contacts[:-1, 1])
    m = report["metrics"]
    assert m["max_knee_vel_deg_per_frame"] <= (12 if mode == "walk" else 18) * 30 / fps
    assert m["trunk_lean"]["ok"] and m["trunk_lean"]["strictly_positive"]
    if mode == "walk":
        assert m["min_knee_flex_deg"] >= 4
        assert 6 <= m["min_anatomical_knee_flex_deg"] <= 12
        assert 0.15 <= m["double_support_frames"] / period <= 0.26 and m["flight_frames"] == 0
        assert clip.hips_pos[0, 1] < clip.hips_pos[round(period / 4), 1]
    else:
        assert min(m["min_knee_flex_deg"], m["min_anatomical_knee_flex_deg"]) >= 18
        assert 0.35 <= m["flight_frames"] / period <= 0.50 and m["double_support_frames"] == 0
        height = clip.hips_pos[: period // 2, 1]
        stance = clip.foot_contacts[: period // 2, 0]
        assert not stance[height.argmax()] and stance[height.argmin()]
        loaded = height[stance]
        assert height[~stance].mean() > loaded[0] > loaded[len(loaded) // 2]
    assert m["loop"]["max_angle_deg"] <= 0.5 and m["loop"]["hips_gap_m"] <= 0.002
    assert len(m["fk_chain_activity"]) == 10 and min(m["fk_chain_activity"].values()) > 1
    assert m["elbow_flips"] == 0 and m["max_elbow_step_deg"] < 90
    assert m["playback_skate_m"] < 0.0005 and m["min_clearance_m"] >= 0
    assert m["ground_substeps"] == 4 and m["lowest_vertex"]["clearance_m"] >= 0
    assert all(foot["source"] == "mesh" for foot in m["feet"].values())
    assert m["collision_frames"] == period + 1 and not any(m["peak_collisions"].values())


def _assert_paired_strides(rig, clips, *, late_entries=False):
    from avatar_motion_rig import smoothstep
    from avatar_motion_rig._quat import quat_slerp_xyzw
    from avatar_motion_rig.anim_rig_qa import compute_joint_fk
    from avatar_motion_rig.clip_npz import sample_clip

    walk, run = (load_clip_npz(clips / f"{mode}.npz") for mode in ("walk", "run"))
    # Compare in-place FK including the ankle rocker. Comparing key indices
    # instead of phases would sample different instants at 30 and 60 Hz.
    phase = np.linspace(0.11, 0.245, 129)
    for side, (support, swing) in enumerate((("left", "right"), ("right", "left"))):
        heights, swings, samples = [], [], []
        for clip in (walk, run):
            times = (phase + side * 0.5) * (len(clip.hips_pos) - 1)
            sample = sample_clip(clip, times, clip.fps)
            samples.append(sample)
            assert sample.foot_contacts[:, side].all() and not sample.foot_contacts[:, 1 - side].any()
            pos, rot = compute_joint_fk(sample, rig)
            ankle = pos[swing + "Foot"][:, 2]
            assert np.min(pos[support + "Foot"][:, 2] - ankle) > 0.025
            assert ankle[-1] - ankle[0] > 0.08
            assert np.max(np.maximum.accumulate(ankle) - ankle) < 0.015
            foot = rot[support + "Foot"]
            pitch = np.degrees(np.arctan2(foot[:, 2, 1], foot[:, 2, 2]))
            assert np.max(np.abs(pitch[phase <= 0.22])) < 10
            heights.append(sample.hips_pos[:, 1])
            swings.append(ankle)
        assert np.max(np.abs(heights[1] - heights[0])) <= 0.030
        assert np.max(np.abs(swings[1] - swings[0])) <= 0.090
        # Aligned endpoints alone do not prevent a backwards hitch in the
        # interpolated swing, or a second compression when braking.
        slow, fast = samples
        progress = (phase - phase[0]) / np.ptp(phase)
        weight = smoothstep(progress)[:, None]
        blends = [weight, 1.0 - weight]
        if late_entries:
            # The player can start up to 45% into support on acceleration
            # and 55% on braking. A shorter blend can reverse a planted foot
            # even when the full-window switch is clean.
            blends.extend([
                smoothstep((progress - 0.45) / 0.55)[:, None],
                1.0 - smoothstep((progress - 0.55) / 0.45)[:, None],
            ])
        for blend in blends:
            mixed = replace(
                slow,
                hips_pos=(1 - blend) * slow.hips_pos + blend * fast.hips_pos,
                rot_xyzw=quat_slerp_xyzw(slow.rot_xyzw, fast.rot_xyzw, blend),
            )
            pos, _ = compute_joint_fk(mixed, rig)
            ankle = pos[swing + "Foot"][:, 2]
            assert np.min(np.diff(ankle)) >= -1e-7
            assert np.max(np.diff(pos[support + "Foot"][:, 2])) <= 1e-7
            if blend[0, 0] == 1:
                assert np.min(np.diff(mixed.hips_pos[:, 1])) >= -1e-7


@pytest.mark.parametrize("preset", ["explorer", "human", "scholar"])
def test_blender_paired_stride_alignment(tmp_path, preset):
    from avatar_rig_kit._tooling import read_glb
    from avatar_rig_kit._weights import Skeleton

    glb = _blender("paired_strides", tmp_path, preset)
    _assert_paired_strides(Skeleton.from_gltf(read_glb(glb), skin=0), tmp_path)


def _assert_embedded_stride(doc, clip):
    """The packaged pose must be the same one that passed the mesh checks."""
    action = next(a for a in doc.data["animations"] if a["name"] == clip.clip_name)
    assert action["extras"]["strideMeters"] == float(clip.root_pos[-1, 2])
    assert action["extras"]["fps"] == clip.fps and action["extras"]["loop"] is True
    count = len(clip.hips_pos)
    timeline = (np.arange(count) / clip.fps).astype(np.float32)
    # Runtime locomotion provides the net stride, leaving only the closed sway.
    root = clip.root_pos - np.linspace(0.0, 1.0, count)[:, None] * clip.root_pos[-1]
    expected = {("root", "translation"): root.astype(np.float32), ("hips", "translation"): clip.hips_pos}
    for bone, track in zip(clip.bone_names, clip.rot_xyzw.swapaxes(0, 1), strict=True):
        if bone in ("root", "hips") or np.any(track[:, :3]):
            expected[bone, "rotation"] = track
    for channel in action["channels"]:
        target = channel["target"]
        sampler = action["samplers"][channel["sampler"]]
        joint = doc.data["nodes"][target["node"]]["name"]
        assert sampler.get("interpolation", "LINEAR") == "LINEAR"
        np.testing.assert_array_equal(doc.array(sampler["input"]), timeline)
        np.testing.assert_array_equal(doc.array(sampler["output"]), expected.pop((joint, target["path"])))
    assert not expected


@pytest.mark.parametrize(
    "base", ["protagonist-masculine", "protagonist-feminine", "neko-scholar"]
)
@pytest.mark.parametrize("tier", ["desktop", "mobile"])
def test_canonical_stride_alignment(base, tier):
    from avatar_motion_rig.anim_rig_qa import (
        check_foot_motion,
        compute_sole_clearances,
        verify_clip_grounding,
    )
    from avatar_rig_kit._tooling import read_glb, read_primitive
    from avatar_rig_kit._weights import Skeleton, unpack_weights

    folder = ROOT / "assets-library" / "bases" / base
    path = next(folder.glob(f"*_{tier}.glb"), None)
    if path is None:
        pytest.skip("Sync the canonical base to check its packaged gaits")
    doc = read_glb(path)
    rig = Skeleton.from_gltf(doc, skin=0)
    _assert_paired_strides(rig, folder / "clips", late_entries=True)

    # Both meshes share a stride. A simplified sole can change which vertex
    # bears weight as the ankle rolls, even with identical joint rotations.
    body = read_primitive(doc, "Body")[0]
    weights = unpack_weights(body["JOINTS_0"], body["WEIGHTS_0"], len(rig.names))
    for mode in ("walk", "run"):
        clip = load_clip_npz(folder / "clips" / f"{mode}.npz")
        _assert_embedded_stride(doc, clip)
        if mode == "run":
            assert clip.fps == 60 and len(clip.hips_pos) == (33 if base == "neko-scholar" else 31)
        else:
            assert clip.fps == 30 and clip.foot_contacts[0, 0]
        for rate in (8, 32):
            report = verify_clip_grounding(
                clip, rig, body["POSITION"], weights, substeps=rate, strict_lean=True, strict_walk=True
            )
            assert report["ok"], report["checks"]
        if mode == "walk":
            for leg in report["metrics"]["walk_posture"].values():
                assert 6 <= leg["min_stance_knee_deg"] <= 11
                assert 8 <= leg["max_heel_strike_knee_deg"] <= 20
                assert 10 <= leg["peak_forward_shin_deg"] <= 18
        tracks = []
        gaps = compute_sole_clearances(clip, rig, body["POSITION"], weights, tracks=tracks)
        assert gaps.min() >= 0 and gaps[clip.foot_contacts].max() < 0.002
        for foot, points in enumerate(tracks):
            motion = check_foot_motion(points, clip.foot_contacts[:, foot], loop=True)
            assert motion["max_skate_m"] < 0.0005


def test_blender_gait_transition_and_stance_window(tmp_path):
    _blender("transition", tmp_path, "explorer")
    clip = load_clip_npz(tmp_path / "transition_walk_run.npz")
    assert clip.clip_name == "transition_walk_run" and not clip.loop and clip.fps == 60.0
    csv_lines = (tmp_path / "transition.csv").read_text(encoding="utf-8").splitlines()
    assert len(csv_lines) == len(clip.hips_pos) + 1
    assert "chest_pitch_deg" in csv_lines[0] and "lower_run" in csv_lines[0]


def test_protagonist_rejects_unknown_action_before_attaching():
    from avatar_motion_rig import bake_protagonist_clip

    with pytest.raises(ValueError, match="Unknown protagonist clip"):
        bake_protagonist_clip(None, "typo")


def test_whole_cycle_plant_cancels_drift_without_breaking_the_seam():
    from avatar_motion_rig.locomotion import _plant_offsets

    steps = np.array([[0, 0], [2, 1], [-1, 1], [0, -3], [-1, 1]], dtype=float)
    offsets = _plant_offsets(steps, np.ones(len(steps), dtype=bool), loop=True)
    np.testing.assert_allclose(steps.cumsum(axis=0) + offsets, 0)
    np.testing.assert_array_equal(offsets[0], offsets[-1])


@pytest.mark.parametrize("names", [("walk", "run"), ("jump", "fall", "land"), ("idle", "idle_happy")])
def test_blender_protagonist_clips(tmp_path, names):
    glb = ROOT / "assets-sources/bases/protagonist-human/p0b_protagonist_vrm_core.glb"
    if not glb.is_file():
        glb = ROOT / "assets-library/bases/protagonist-human/p0b_protagonist_vrm_core.glb"
    if not glb.is_file():
        pytest.skip("Sync protagonist-human to test reference clips")
    _blender("protagonist", tmp_path, *names, glb=glb)
    clips = {name: load_clip_npz(tmp_path / (name + ".npz")) for name in names}
    if "idle" in clips:
        np.testing.assert_array_equal(clips["idle"].rot_xyzw[0], clips["idle_happy"].rot_xyzw[0])
    if "jump" in clips:
        jump = clips["jump"]
        np.testing.assert_allclose(jump.rot_xyzw[16], clips["fall"].rot_xyzw[0], atol=1e-5)
        np.testing.assert_allclose(jump.rot_xyzw[-1], clips["land"].rot_xyzw[0], atol=1e-5)
        assert clips["land"].hips_pos[:, 1].argmin() in (5, 6, 7)


def test_quat_and_clip_resampling_helpers():
    from avatar_motion_rig._quat import (
        ensure_sign_continuity,
        quat_chord_angle_deg,
        quat_conjugate_xyzw,
        quat_magnitude_deg,
        quat_multiply_xyzw,
        quat_slerp_xyzw,
        quat_xyzw_to_matrix,
    )
    from avatar_motion_rig.clip_npz import resample_clip

    # Product with conjugate yields identity and matches 3x3 matrix multiplication.
    qa = _rotations(35.0)
    qb = np.array([0.0, np.sin(np.radians(20.0) / 2), 0.0, np.cos(np.radians(20.0) / 2)])
    qab = quat_multiply_xyzw(qa, qb)
    np.testing.assert_allclose(quat_xyzw_to_matrix(qab), quat_xyzw_to_matrix(qa) @ quat_xyzw_to_matrix(qb), atol=1e-12)
    np.testing.assert_allclose(quat_multiply_xyzw(qab, quat_conjugate_xyzw(qab)), [0, 0, 0, 1], atol=1e-12)
    assert float(quat_chord_angle_deg(qa, -qa)) == pytest.approx(0.0, abs=1e-12)
    assert float(quat_magnitude_deg(qa)) == pytest.approx(35.0, abs=1e-12)

    # Shortest-arc slerp interpolates midpoint accurately even across antipodal sign.
    mid = quat_slerp_xyzw(_rotations(10.0), -_rotations(50.0), 0.5)
    assert float(quat_magnitude_deg(mid)) == pytest.approx(30.0, abs=1e-10)

    # Sign continuity flips alternating hemisphere jumps.
    seq = np.stack((_rotations(10.0), -_rotations(20.0), _rotations(30.0)))
    cont = ensure_sign_continuity(seq)
    assert np.all(np.sum(cont[1:] * cont[:-1], axis=-1) > 0)

    # resample_clip preserves keys, duration, and exact endpoints.
    stride = _qa_stride("walk", fps=30.0)
    dense = resample_clip(stride, 4)
    assert dense.fps == 120.0 and len(dense.hips_pos) == (len(stride.hips_pos) - 1) * 4 + 1
    np.testing.assert_array_equal(dense.rot_xyzw[::4], stride.rot_xyzw.astype(np.float32))
    np.testing.assert_array_equal(dense.hips_pos[::4], stride.hips_pos.astype(np.float32))


def test_trunk_lean_check_enforces_positive_forward_pitch_and_mode_bounds():
    from avatar_motion_rig.anim_rig_qa import check_trunk_lean, qa_clip

    walk = _qa_stride("walk")
    chest_idx = walk.bone_names.index("chest")
    walk.rot_xyzw[:, chest_idx] = _rotations(6.1)
    assert check_trunk_lean(walk, strict=True)["ok"]
    assert qa_clip(walk)["checks"]["trunk_lean"]

    # Backward (negative) trunk pitch must fail strictly.
    backward = replace(walk, rot_xyzw=walk.rot_xyzw.copy())
    backward.rot_xyzw[3, chest_idx] = _rotations(-3.5)
    rep_back = check_trunk_lean(backward)
    assert not rep_back["ok"] and not rep_back["strictly_positive"]
    assert not qa_clip(backward)["checks"]["trunk_lean"]

    # Vertical / stiff (< 2 deg) fails forward-lean check.
    vertical = replace(walk, rot_xyzw=walk.rot_xyzw.copy())
    vertical.rot_xyzw[:, chest_idx] = _rotations(0.5)
    assert not check_trunk_lean(vertical)["ok"]

    # Over-hunched run (27 deg) fails > 22 deg ceiling; athletic 15.1 deg passes strict bounds.
    run = _qa_stride("run")
    run.rot_xyzw[:, chest_idx] = _rotations(15.1)
    assert check_trunk_lean(run, strict=True)["ok"]
    hunched = replace(run, rot_xyzw=run.rot_xyzw.copy())
    hunched.rot_xyzw[:, chest_idx] = _rotations(27.0)
    assert not check_trunk_lean(hunched)["ok"]
    assert not qa_clip(hunched)["checks"]["trunk_lean"]


def test_stance_window_transition_invariant_and_telemetry_cli(tmp_path):
    from avatar_motion_rig.anim_rig_qa import (
        TELEMETRY_FIELDS,
        check_stance_window_transition,
        extract_kinematic_telemetry,
        write_telemetry_csv,
        write_telemetry_json,
    )
    from avatar_motion_rig.anim_rig_qa import main as anim_qa_main

    # 10 samples; lower_weight is active on samples 2..5 during left single support.
    heights = np.array(
        [
            [0.5, 0.5],
            [0.5, 1.0],
            [0.8, 35.0],
            [1.1, 52.0],
            [1.4, 48.0],
            [1.6, 25.0],
            [20.0, 0.7],
            [45.0, 0.9],
            [30.0, 1.2],
            [0.5, 15.0],
        ],
        dtype=np.float64,
    )
    contacts = np.array(
        [
            [True, True],
            [True, True],
            [True, False],
            [True, False],
            [True, False],
            [True, False],
            [False, True],
            [False, True],
            [False, True],
            [True, False],
        ],
        dtype=bool,
    )
    lower = np.array([0.0, 0.0, 0.15, 0.5, 0.85, 0.95, 1.0, 1.0, 1.0, 1.0])
    phases = np.array([0.02, 0.08, 0.13, 0.17, 0.21, 0.23, 0.40, 0.65, 0.70, 0.90])

    ok_res = check_stance_window_transition(
        heights,
        lower,
        foot_contacts=contacts,
        phases=phases,
        stance_window=(0.11, 0.245),
        max_stance_gap_mm=2.0,
        min_swing_clearance_mm=5.0,
        stance_side="either",
    )
    assert ok_res["ok"] and ok_res["active_samples"] == 4 and ok_res["violation_count"] == 0

    # Contralateral stance hover >= 2 mm during active lower blend must fail.
    hover_heights = heights.copy()
    hover_heights[4, 0] = 2.4
    bad_hover = check_stance_window_transition(hover_heights, lower, foot_contacts=contacts, max_stance_gap_mm=2.0)
    assert not bad_hover["ok"] and bad_hover["first_violation_sample"] == 4

    # Double support during active lower blend must fail.
    ds_contacts = contacts.copy()
    ds_contacts[3, 1] = True
    bad_ds = check_stance_window_transition(heights, lower, foot_contacts=ds_contacts)
    assert not bad_ds["ok"] and bad_ds["double_support_violations"] == 1

    # Either-foot gating accepts right single support in the shifted [0.61, 0.745] window.
    right_lower = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4, 0.8, 1.0])
    right_ok = check_stance_window_transition(
        heights,
        right_lower,
        foot_contacts=contacts,
        phases=phases,
        stance_window=(0.11, 0.245),
        stance_side="either",
    )
    assert right_ok["ok"] and right_ok["active_samples"] == 2
    assert not check_stance_window_transition(
        heights,
        right_lower,
        foot_contacts=contacts,
        phases=phases,
        stance_window=(0.11, 0.245),
        stance_side="left",
    )["ok"]

    # Telemetry extraction + CSV/JSON + CLI exit codes.
    stride = _qa_stride("walk")
    rows = extract_kinematic_telemetry(stride)
    assert len(rows) == len(stride.hips_pos)
    assert tuple(rows[0]) == TELEMETRY_FIELDS
    csv_path = write_telemetry_csv(tmp_path / "walk.csv", rows)
    tjson_path = write_telemetry_json(tmp_path / "walk_frames.json", rows)
    assert csv_path.read_text(encoding="utf-8").splitlines()[0] == ",".join(TELEMETRY_FIELDS)
    assert len(json.loads(tjson_path.read_text(encoding="utf-8"))) == len(stride.hips_pos)

    clip_path = tmp_path / "walk.npz"
    save_clip_npz(clip_path, stride)
    rc = anim_qa_main(
        [
            "--clip",
            str(clip_path),
            "--csv",
            str(tmp_path / "cli.csv"),
            "--telemetry-json",
            str(tmp_path / "cli_frames.json"),
            "--json",
            str(tmp_path / "cli_report.json"),
        ]
    )
    assert rc == 0
    assert json.loads((tmp_path / "cli_report.json").read_text(encoding="utf-8"))["ok"]


def test_protagonist_stride_and_legacy_run_retired(monkeypatch):
    import importlib.util
    import inspect

    from avatar_motion_rig import protagonist_clips

    for retired in ("_stride", "_GAITS", "_RUN_RECOVERY"):
        assert not hasattr(protagonist_clips, retired)

    monkeypatch.syspath_prepend(str(ROOT / "scripts" / "protagonist"))
    spec = importlib.util.spec_from_file_location(
        "protagonist_motion_under_test", ROOT / "scripts" / "protagonist" / "motion.py"
    )
    assert spec and spec.loader
    motion = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(motion)

    assert not hasattr(motion, "legacy_run")
    assert "human" not in inspect.getsource(motion.write_clips)
    assert "human" not in inspect.getsource(motion.ground)
    assert motion.RUN_TARGET_HZ == 60.0
    assert motion.CANONICAL_GAITS == ("walk", "run")
