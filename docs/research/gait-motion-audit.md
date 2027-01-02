# Research Note: `na-bey/gait-motion` Safety Audit & Technique Suitability Evaluation

- **Date:** 2026-12-30
- **Source Audited:** `https://github.com/na-bey/gait-motion` at commit `2f1475b6` (preceded by initial commit `2612fc64`, 2026-12-20; 1 upstream issue `#1` fixed in `2f1475b6`)
- **License:** MIT (`Copyright (c) 2026 Gait Motion contributors`; applies strictly to the 7 files in the repository, excluding external media/articles)
- **Scope:** Suitability for `foundry-3d` (`python/avatar_motion_rig`, `packages/avatar-face-runtime`) and downstream WebGPU applications (starting with `glassdome-zero`)

---

## 1. Static Security & Supply-Chain Audit

**Verdict: SAFE (0 security, supply-chain, or execution risks).**

All 7 files in the repository (`LICENSE`, `README.md`, `gait.py`, `generate.py`, `test_gait.py`, `test_generate.py`, `test_lean.py`; ~23 KB total) were audited statically without execution:

- **Dependencies:** Pure Python 3.10+ standard library only (`math`, `typing`, `argparse`, `csv`, `pathlib`, `unittest`). Zero third-party packages, zero `pyproject.toml`/`setup.py`/build hooks, zero compiled binaries.
- **Execution Footprint:** Zero network I/O, zero `os`, `sys`, `subprocess`, `ctypes`, `pickle`, `importlib`, `eval`, or `exec`, and zero file reads.
- **Filesystem Writes:** Only `generate.py` under `if __name__ == '__main__'`, creating a new directory with `mkdir(parents=True, exist_ok=False)` and writing ASCII `.bvh` and `.csv` files exclusively via `.open('x')` (cannot overwrite existing files).
- **Upstream Quality Note:** Upstream Issue #1 caught an inverted sign on forward chest lean (`-mix(3., 7.5, upper)` pitching backward instead of toward `+Z`). Commit `2f1475b6` fixed the sign (`mix(3., 7.5, upper)`) and added `test_lean.py` asserting reconstructed chest sagittal pitch across every frame of `walk`, `run`, and `mix`.

---

## 2. Technique-by-Technique Suitability Against Foundry 3D

| Technique in `na-bey/gait-motion` | Current Foundry 3D / GLASSDOME ZERO Stack | Verdict | Rationale |
| --- | --- | --- | --- |
| **1. Staggered upper-body-first / stance-gated lower-body gait transition + integrated cadence warping (`gait.py::timing`, `_progress`)** | `glassdome-zero` `AnimStateMachine.ts` previously crossfaded `walk <-> run` with one scalar weight (`smoothstep01`) across the full skeleton at arbitrary phase and snapped `timeScale` directly to the incoming clip. `avatar_motion_rig` had no walk-to-run transition timing primitive. | **Evaluate & Adopt (High ROI, ~0 GPU cost)** | Integrating a C1 Hermite cycle-duration curve (`T(u) = start + (end - start) * smoothstep(u)`) yields strictly monotonic phase with zero cadence pop; transitioning trunk lean / chest counter-yaw / arm fold ~0.7 cycles ahead while switching pelvis/legs strictly inside the single-support stance window matches human biomechanics and prevents mid-air or double-support transition pops. Implement lean at runtime (`0` extra draw calls, no bulky 396-frame `mix` GLB) plus expose the timing helper in `avatar_motion_rig` for offline/cutscene clips. |
| **2. Biomechanical gait curves (relaxed jog, pelvis-roll-decoupled knee targets, double-support trailing-ankle reach release) & kinematic regression invariants (`test_lean.py`, CSV metrics)** | `locomotion.py` vs `protagonist_clips.py` diverged on stride authoring; `protagonist-masculine`/`feminine` shipped 120 Hz upsampled `5.1 m/s` runs while legacy bases used a 30 Hz time-warped `legacy_run` jog (`2.55 m/s`). `anim_rig_qa.py` did not assert forward trunk-lean sign/bounds or stance-window transition contact invariants. | **Evaluate A/B + Adopt QA Invariants** | Worth an empirical A/B visual comparison on our VRM-Core `ControlRig` to test whether smoother sagittal knee/foot/double-support trajectories improve walk/run naturalness and eliminate the 4x 120 Hz upsampling workaround on `run`. Adopt `test_lean.py`-style trunk pitch assertions, stance-window transition assertions, and optional per-frame kinematic CSV/JSON diagnostics directly in `anim_rig_qa.py`. |
| **3. 2D sagittal analytical knee IK & hip-height solver (`gait.py::solve_knee`, `hip_height`)** | `control_rig.py` already runs full 3D two-bone IK with pole vectors + `_reach()` / `_vertical_drop()` + `soft_knee_cog_drop()`; runtime `AnimStateMachine` (`StrideBlend.placeAnkle` / `positionFeet`) runs full 3D triangle IK with dynamic limb lengths and smooth-max pelvis drop. | **Reject (Redundant / Weaker)** | Planar 2D only, hardcoded 40/36 cm limb lengths, no 3D lateral sway or abduction projection. |
| **4. Monotone piecewise cubic Hermite table sampling (`generate.py::sample`)** | Already implemented verbatim with harmonic-mean Fritsch-Carlson tangents (`2*u*v/(u+v)`) in `control_rig.py::_smooth_curve()` and `protagonist_clips.py::_keys()`. | **Reject (Already Implemented)** | Zero net new capability. |
| **5. 3-point foot sole approximation (`heel`, `ball`, `tip`)** | `control_rig.py::_sole_offsets()` precomputes a 0.5-deg LUT over all actual skinned sole vertices, `locomotion.py::_contact_step()` cancels horizontal sliding across heel-to-toe roll (`< 2 mm` skate), and runtime `SolePatch` tracks actual skinned foot+toe vertices. | **Reject (Weaker)** | `gait-motion` README explicitly states it does not model horizontal foot slip or real sole geometry. |
| **6. 27-joint synthetic skeleton & BVH export (8-segment spine `L5..L1 + 3 chest`, Euler ZYX, cm)** | ADR 0001 locks `humanoid-rig-v1` (55-bone zero-roll T-pose VRM-Core + `KHR_character`, 3-segment spine, glTF meters, sign-continuous XYZW `AvatarClipNPZ v1`). | **Reject (Incompatible)** | BVH import/retargeting adds lossy conversion and maintenance debt. Port only the mathematical concepts natively onto VRM-Core `ControlRig` and TS runtime. |

---

## 3. Related Codebase Findings Surfaced During Audit

Inspecting the animation, rig, packing, and runtime seams across `foundry-3d` and downstream WebGPU consumers exposed concrete bugs and maintenance debt that directly intersect locomotion quality and GPU/VRAM discipline:

1. **Unconstrained leg-twist bones on protagonist bases:** `scripts/protagonist/anatomy.py` weighted vertices onto `left/rightUpperLegTwist` and `left/rightLowerLegTwist` (64 skin joints total), while `scripts/protagonist/export.py` and `avatar_rig_kit/normalize_humanoid_rig.py` only emitted `VRMC_node_constraint` for `defaultTwist4` (arm twists), leaving all 4 weighted leg-twist joints rigid at runtime and unguarded against keyframing.
2. **Duplicated locomotion generators & divergent `run` formats:** `avatar_motion_rig/locomotion.py::bake_locomotion_cycle` and `protagonist_clips.py::_stride` duplicated stride synthesis with diverging presets; `scripts/protagonist/motion.py` branched on directory name to ship 120 Hz upsampled sprints vs 30 Hz jogs.
3. **Duplicated Python math/weight/QA helpers & dead code:** 3+ quaternion/slerp implementations, 4x top-4 skin-weight clampers, duplicated sole FK checks in `scripts/protagonist/motion.py` vs `anim_rig_qa.py`, and unused `avatar_rig_kit/pis_weights.py`.
4. **Verifier & runtime GPU/UX gaps:** `packages/gltf-asset-pack/src/verify.ts` validated `hatTuck` but not `goggleTuck`; fail-open checks in `ktx2.ts` (`assertNotUastcHdr`) and `cli.ts` (`--verify-only --preset`) overlapped Track 0B of `procedural-scenes-and-webgpu-switching.md`; Wave 2 runtime hazards included `setMicroPoreEnabled()` triggering live shader recompiles (`avatarMaterialTsl.ts`), unenforced 512->256 mip-0 drop on `head_cosmetic_decal.ktx2`, and `AvatarLiveRig` hair swaps mutating `sharedSkeleton.bones` without wiring `VrmCoreSolver.registerHairSprings()`.
