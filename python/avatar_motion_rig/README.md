# Avatar motion rig

The [clip contract](../../contracts/avatar-clip-npz-v1.md) uses glTF meters,
Y up, +Z forward and local XYZW quaternions. The NumPy API works outside Blender.

```python
from avatar_motion_rig import load_clip_npz, retarget_clip_height, save_clip_npz
from avatar_motion_rig.anim_rig_qa import qa_clip

clip = load_clip_npz("wave.npz")
assert qa_clip(clip)["ok"]
save_clip_npz("wave_short.npz", retarget_clip_height(clip, 0.82))
```

Both I/O functions validate the clip. Height retargeting scales the full hips
translation by the ratio of rest heights. The root trajectory stays in meters.
Use `validate_clip(clip, in_place=True)` to require zero horizontal hips motion
on an additional clip. The contract's six locomotion names enforce it automatically.

## Author and replay in Blender 5.3.1

Add `python/avatar_motion_rig` to Blender's `sys.path` when running from a
checkout. Start with a clean, unparented, unit-scale armature in its normalized
T-pose. The controls use Blender meters, Z up, -Y forward, +X character left
and angles in degrees. Hand targets are absolute in root space. Foot offsets
are relative to the rest marks on the floor.

```python
import bpy
from avatar_motion_rig.control_rig import ControlRig, apply_clip_npz_to_armature
from avatar_motion_rig.anim_rig_qa import run_qa

rig = ControlRig.attach(arm)
for frame, shape in [(1, "relaxed"), (9, "index_point"), (17, "open_present"), (25, "relaxed")]:
    bpy.context.scene.frame_set(frame)
    rig.set_hand("R", (-0.41, -0.28, 1.42), (-4, 0, -25))
    rig.set_hand_shape("R", shape)
    rig.keyframe_all(frame)
clip = rig.bake_to_clip_npz("gesture", 1, 25, "gesture.npz", loop=True, fps=30)

# Use a fresh armature for playback. The original control action stays editable.
action = apply_clip_npz_to_armature(target_arm, clip, action_name="Gesture")
report = run_qa(target_arm, clip, report_path="gesture_qa.json")
```

- `set_finger_curl("L", curl=0.5, index_curl=0.1, thumb_curl=0.25)` sets a
  common curl and per-digit overrides. `HAND_SHAPES` and `blend_hand_shapes`
  also support pose dictionaries with index, middle, ring, pinky and thumb.
- `set_arm_fk(side, upper_deg, lower_deg, hand_deg, shoulder_deg)` uses local
  XYZ angles and turns off hand IK and automatic shoulder reach for that arm.
  Wrist and shoulder angles default to zero. In `set_spine`, the original
  `chest_euler_deg` still drives upperChest. Use `spine1_euler_deg` for chest
  and `neck_euler_deg` for neck.
- `keyframe_group(frame, controls, offset=2)` keys just the named controls
  two frames later. Call `smooth_curves(controls, cyclic=True)` on a closed
  set of keys to match the Bezier tangents at the seam.
- Frame ranges include both endpoints. Action playback sets the scene rate
  and range. It disables NLA evaluation and preserves existing tracks.
  Use `as_nla=True, start=12` to place the clip on a new track, with no
  extrapolation and no duplicate active action. Match `frame_start` in QA.
- Only canonical VRM-Core humanoid bone names are resolved and written to the
  wire. Legacy `mixamorig:` aliases are rejected. A rootless target folds
  ground motion into its hips. Twist, spring and socket bones remain procedural.
- `run_qa` samples the playing action. It measures skinned soles when available,
  otherwise heel and toe proxies. It also checks the lowest vertex on every
  supplied mesh. Defaults allow 15 mm of accumulated slide per uninterrupted
  plant, including across the loop boundary, and 10 mm of ground error.
  Self-collision excludes adjacent skin regions
  and shared joints. For a 2 mm garment clearance check, pass separate
  `body_meshes` and `coat_meshes` with stable topology. Coat, cape and jacket
  objects can also be detected by name. A merged outfit has no separate coat
  verdict. Inspect `checks` and `metrics` in the JSON report.

## Bake a walk or run

Use a fresh source armature for each cycle. The bake leaves the controls
editable and returns a validated `AvatarClip`. Omit `destination` for an
in-memory clip.

```python
from avatar_motion_rig import bake_locomotion_cycle, get_locomotion_profile
from avatar_motion_rig.anim_rig_qa import run_qa
from avatar_motion_rig.control_rig import apply_clip_npz_to_armature

profile = get_locomotion_profile("human", "walk", speed_mps=1.75)
clip = bake_locomotion_cycle(arm, mode="walk", profile=profile, destination="walk.npz")
apply_clip_npz_to_armature(target_arm, clip)
report = run_qa(target_arm, clip, ground_substeps=4)
assert report["ok"], report["checks"]
```

Pass a preset name directly or override fields of the immutable
`LocomotionProfile` with the factory above. Speeds are in m/s.

| Preset | Walk | Run | Fit |
| --- | ---: | ---: | --- |
| `human` (default) | 1.80 | 5.05 | General athletic stride |
| `explorer` | 1.76 | 5.10 | Wider boots and jacket cuffs |
| `scholar` | 1.81 | 4.85 | Extra elbow and wrist clearance for a coat |

The cycle has an even number of intervals at the requested `fps` (30 for
walk and 60 for run by default). The last pose repeats the first one stride
ahead. Count contacts on `foot_contacts[:-1]`. Walk starts at left heel strike.
Run starts in late flight. At 60 Hz the explorer and scholar land on frame 3
and finish left support on frame 10. The human preset lands on frame 2.
This aligns the planted feet during a gait change at cycle phases 0.11 to
0.245 and 0.61 to 0.745.
The in-place hips retain vertical bounce and
`root_pos` carries lateral weight transfer and forward travel. Metadata
includes `preset`, `arm_mode`, `root_motion`, `stride_m` and `stride_speed_mps`.
Loaded soles are fitted to the mesh with a small height allowance for
interpolation between playback keys. Verify the receiving skin after changes
to cadence, speed, proportions or clothing.

For `walk` and `run`, `qa_clip` checks alternating contacts, moving FK chains,
elbow jumps below 90 deg and peak knee steps of at most 12 and 18 deg
respectively at 30 fps. The limits scale by `30 / fps`. Walks require double
support, zero flight and at least 4 deg of knee flexion. Runs require flight
and zero double support. `run_qa` also checks anatomical knee angles, less
than 5 mm of accumulated plant slide and nonnegative floor clearance.
Set `ground_substeps=4` to check the floor at quarter-frame intervals.
Contact counts and collisions remain on whole frames. All loops must
close within 0.5 deg and 2 mm.

### Check the released meshes

Pass `rig=` to `qa_clip` for anatomical measurements. The bind bend can add
several degrees to the lower leg's local rotation. Each leg must extend to
13 deg or less in single support and land at 25 deg or less. Its shin must
reach at least 8 deg forward of vertical. The hips must rise to within
15 mm of rest height in each stance. A wire-only check cannot certify these
angles. Blender `run_qa` measures them on the evaluated bones.

`ground_stride` accepts a sequence of (skeleton, vertices, dense weights)
triples, one per receiving mesh. It fits one closed stride to all tiers at
32x without changing the sample rate or net travel. Verify each mesh
after fitting, including horizontal skate.

```python
from avatar_motion_rig import ground_stride, save_clip_npz
from avatar_motion_rig.anim_rig_qa import verify_clip_grounding

tiers = [desktop_geometry, mobile_geometry]
fitted = ground_stride(clip, tiers)
for geometry in tiers:
    for steps in (8, 32):
        report = verify_clip_grounding(
            fitted, *geometry, substeps=steps, strict_walk=True, strict_lean=True
        )
        if not report["ok"]:
            raise ValueError(report["checks"])
save_clip_npz(output_path, fitted)
```

The CLI accepts `--glb model.glb --clip walk.npz --substeps 32 --strict-walk
--strict-lean`. Strict walk checks require stance extension to 12 deg or
less, landing at 22 deg or less, forward shin reach at touchdown of at least
10 deg and a minimum stance drop of at most 10 mm. Mean and peak drop
must stay below 30 mm and 60 mm. Strict chest lean bounds are 4 to 9 deg
for walk and 12 to 18 deg for run.

## Bake a Kimodo stride

Run from the repository root with a flat-ground SOMA-30 or SOMA-77 clip.

```sh
blender --background --factory-startup --python-exit-code 1 \
  --python python/avatar_motion_rig/avatar_motion_rig/soma_to_control_rig.py -- \
  --rig avatar.glb --soma-npz motion.npz --clip-name walk \
  --extract-cycle --out-npz walk.npz
```

Use `--clip-name run` for the faster stride search. Select a steady region
with `--trim-start` and `--trim-end` in seconds. `--extract-cycle` aligns a
full stride and closes the loop. Without it the converter uses the full
selected interval. The input can contain `posed_joints` or `pos` in Y-up
meters, optionally batched (`--sample`). Embedded names take precedence over
`--bone-names-json` and the standard SOMA joint order. The sampling rate
defaults to the source rate, or 30 Hz when unspecified.

Arms default to FK. Use `--profile scholar` for coat clearance or
`--arm-mode ik` for explicit hand IK. The corresponding Python arguments are
`profile` and `arm_mode`.

Two or four source contact flags per frame are supported. If they are
absent, the converter estimates stance from low ankle and toe speed near
the floor. `clip.meta["contact_source"]` records `soma` or `inferred`.
QA reports phase mismatches in the supplied contacts. Both baking paths
share the loaded-sole, knee reach, arm and curve solvers.

The converter retains bounce in `hips_pos` and saves travel separately.
Evaluate foot skate with the trajectory enabled. Use `root_motion=False`
during playback to preview the stationary cycle, or `--discard-root-motion`
to omit the trajectory from the file.

## Verify

Run `uv run pytest python/avatar_motion_rig` and
`uv run ruff check python/avatar_motion_rig` at the repository root.
The headless tests use `BLENDER`, the `blender` executable on PATH or the
default macOS app, plus an optional local VRM-Core rig GLB (`FOUNDRY_TEST_RIG_GLB`).
They skip if Blender or the rig fixture is absent. Test clips and reports are
written to pytest's temporary directory.
