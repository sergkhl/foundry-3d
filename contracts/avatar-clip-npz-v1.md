# AvatarClipNPZ v1 Specification

- **Status:** Canonical (`foundry-3d/contracts/avatar-clip-npz-v1.md`)
- **Consumers:** `foundry-3d/python/avatar_motion_rig` and downstream WebGPU/Blender applications
- **Target Skeleton:** VRM 1.0 Wire-Standard Core (`humanoid-rig-v1`: `root` + 54 `VRMC_vrm` humanoid bones; optional `jaw`). Procedural roll-twist bones (`*Twist`) and `VRMC_springBone` secondary chains are NEVER keyframed in `.npz` clips.

## Coordinate Convention
- **Canonical storage space:** glTF 2.0 right-handed Y-up, `+Z`-forward (`gltf_yup_plusz_forward`), meters, radians.
- **Rest pose basis:** Zero-roll world-aligned T-pose (`rotation = [0, 0, 0, 1]` on every deform bone at rest). Because rest orientations are identical across all normalized rigs, bone local rotations transfer directly across any humanoid character with only `hips` translation scaled by `target_hips_height / source_hips_height`.
- **Quaternion layout:** `[x, y, z, w]` (glTF / Three.js convention), sign-continuous across frames (`dot(q[t-1], q[t]) >= 0`), unit normalized (`|q| = 1`).

## Required Arrays in `.npz`
| Key | Dtype | Shape | Description |
| :--- | :--- | :--- | :--- |
| `schema_version` | unicode scalar | `()` | `"avatar-clip-npz-v1"` |
| `skeleton` | unicode scalar | `()` | `"humanoid-rig-v1"` |
| `clip_name` | unicode scalar | `()` | Canonical clip identifier (e.g. `"idle"`, `"walk"`, `"explain"`) |
| `fps` | `float32` scalar | `()` | Sampling rate in Hz (default `30.0`) |
| `loop` | `bool_` scalar | `()` | Whether frame `N-1` wraps seamlessly to frame `0` |
| `source_hips_height_m` | `float32` scalar | `()` | Rest height of `hips` joint in meters for height-normalized translation retargeting |
| `bone_names` | unicode array | `(B,)` | Canonical `humanoid-rig-v1` bone names (subset or full 55-bone core; no twist/spring bones) |
| `rot_xyzw` | `float32` | `(F, B, 4)` | Local bone rotations relative to zero-roll T-pose rest in glTF `[x, y, z, w]` |
| `hips_pos` | `float32` | `(F, 3)` | `hips` joint translation in glTF `[x, y, z]` meters (horizontal X/Z zeroed for in-place locomotion clips; Y bounce preserved) |

## Optional Arrays
| Key | Dtype | Shape | Description |
| :--- | :--- | :--- | :--- |
| `root_pos` | `float32` | `(F, 3)` | Optional root-motion translation `[x, y, z]` in meters |
| `root_yaw` | `float32` | `(F,)` | Optional root-motion heading yaw in radians around `+Y` |
| `foot_contacts` | `bool_` | `(F, 2)` | `[leftFoot, rightFoot]` ground contact flags |
| `face_arkit52` | `float32` | `(F, 52)` | Optional synced ARKit-52 facial blendshape track (canonical `arkit52.json` order) |
| `meta_json` | unicode scalar | `()` | JSON metadata string (`author_tool`, `source_motion`, `in_place`, `qa_passed`, `notes`) |

## Deterministic Baking Rules
1. **Static channel pruning:** When baking into glTF animations (`@foundry-3d/gltf-asset-pack`), any bone rotation track with max angular delta `< 1e-4 rad` across all frames and matching identity `[0, 0, 0, 1]` MAY be pruned (except `hips` and `root` tracks required by state machines).
2. **In-place locomotion invariant:** For `walk`, `run`, `jump`, `fall`, `land`, `hover`, horizontal `hips_pos[:, [0, 2]]` drift MUST stay `< 1e-5 m` while vertical bounce `hips_pos[:, 1]` is preserved.
3. **Loop closure invariant:** When `loop == True`, `max_angle(rot_xyzw[0], rot_xyzw[-1]) <= 0.5 deg` and `|hips_pos[0] - hips_pos[-1]| <= 0.002 m`.
