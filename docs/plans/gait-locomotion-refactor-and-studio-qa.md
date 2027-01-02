# Plan: Gait-Motion Evaluation, Lean Locomotion Refactor & Studio QA

- **Status:** Phase A Complete (`0 P0`, `0 P1`; shipping in `v0.2.0`)
- **Last meaningful update:** 2027-01-01
- **Scope:** `foundry-3d` (`python/avatar_motion_rig`, `python/avatar_rig_kit`, `scripts/protagonist`, `packages/{avatar-face-runtime,gltf-asset-pack,visual-qa-harness}`, `assets-library/bases/{protagonist-masculine,protagonist-feminine,neko-scholar}`) and downstream WebGPU consumers (Phase A: [GLASSDOME ZERO](https://github.com/sergkhl/glassdome-zero); Phase B: optional follow-on for other studio rigs).
- **Primary Evidence:** [gait-motion-audit.md](../research/gait-motion-audit.md) (safety verdict `SAFE`, MIT pure stdlib, commit `2f1475b6`)
- **Primary Invariants:** WebGPU-only (`0` WebGL fallback), `<= 3.5 ms` Standard / `<= 4.5 ms` Ultra `THREE.GPUTimer`, `<= 22.0 MiB` VRAM, `0` duplicate textures, `0` `UASTC_HDR`, `<= 256 KiB` swap leak, strict `humanoid-rig-v1` + `AvatarClipNPZ v1` (`0` BVH round-trips, `0` 396-frame baked transition GLBs).

---

## 1. Confirmed Decisions & Architecture

1. **Evidence-First A/B Adoption:** Empirically evaluated the two high-ROI `gait-motion` ideas natively on VRM-Core `ControlRig` and runtime TS:
   - Adopted **staggered split-body `walk <-> run` transitions + continuous C1 integrated cadence warping** (`@foundry-3d/avatar-face-runtime` `gaitTransition.ts` at `< 0.05 ms/frame` CPU, `0` extra draws/buffers; offline `avatar_motion_rig/gait_timing.py`).
   - Adopted **biomechanical gait curves, double-support trailing-ankle release, and kinematic QA invariants** (`anim_rig_qa.py` trunk pitch bounds, stance-window transition checks, and shared `grounding.py`).
   - Explicitly excluded 2D planar knee IK, duplicate Hermite samplers, 3-point sole proxies, 27-joint skeletons, and BVH import/export.
2. **Canonical 2-Gait Runtime Inventory (`walk` 30 Hz + `run` 60 Hz):** Retired the directory-branched `legacy_run()` hack and 4x 120 Hz upsampling in favor of clean 60 Hz `run` clips (`-56%` protagonist NPZ payload, `6/6` stance-window pass, `< 2 mm` plant/skate at 8x/32x/128x substeps).
3. **Maintenance-Debt Cleanup & Leg-Twist Constraints:** Unified `locomotion.py` + `protagonist_clips.py`, retired unused `pis_weights.py`, consolidated shared `_quat.py` / `_weights.py` / `grounding.py`, wired `VRMC_node_constraint` (`roll`, `Y`, `0.5`) on all 4 weighted leg-twist joints (`8` roll constraints total, `0` keyframed twist tracks), closed `gltf-asset-pack` fail-closed checks (`ktx2`, `--verify-only --preset`, `goggleTuck`), and resolved Wave 2 GPU hazards (`setMicroPoreEnabled` uniform gate, load-time 256px cosmetic decal cap, `registerHairSprings`, cached per-mode `AvatarHairMaterial` variants with `0` warm tier-toggle shader recompiles).

---

## 2. Hard Performance, Biomechanical & Geometry Gates

| Metric | Hard Ceiling / Target | Enforcement Mechanism |
| --- | --- | --- |
| **Live GPU Frame Time (`1440x900` Studio/World & `720x900` Portrait)** | Standard `<= 3.5 ms` avg (`p95 <= 4.0 ms`); Desktop Ultra `<= 4.5 ms` avg (`p95 <= 5.0 ms`); `<= 0.10 ms` delta vs baseline | `THREE.GPUTimer` + `assertFrameTimeBudget` (`visual-qa-harness`) |
| **Live VRAM & Shader Hygiene** | Asset VRAM `<= 22.0 MiB` (`23,068,672 B`); `0` `UASTC_HDR`; `0` duplicate textures; `<= 256 KiB` 10-swap leak; `0` warm tier-toggle shader recompiles | `vramGate.ts` + `gltf-asset-pack --verify-only` |
| **Runtime Split-Body Gait Transition CPU** | `< 0.05 ms/frame` CPU; `0` extra draw calls/buffers; `sum(weights) === 1.0` | `cpuPerfBudgets.test.ts` + `gaitTransition.test.ts` |
| **Biomechanical & Ground-Contact Invariants** | `minHeightMm >= 0`, `maxPlantMm < 2.0 mm`, `maxSkateMm < 2.0 mm` at 8x substeps; forward trunk pitch `+2 to +14 deg` walk / `+2 to +22 deg` run; `min_knee_flex_deg >= 4 deg`; `0` inverted armpit tris & crater `< 5 mm` | `anim_rig_qa.py`, `grounding.py`, `armpit_qa.py`, `pytest` |
| **Rig Integrity & Twist Constraints** | All weighted arm + leg twist bones (`8` total) emit `VRMC_node_constraint` roll drivers; `0` keyframed twist/spring tracks | `normalize_humanoid_rig.py`, `contracts/check-contracts.mjs` |

---

## 3. Validation Summary (Phase A - Waves 0 to 4 & Post-Merge Closure)

- **A/B Evaluation & Wave 2 Delivery:**
  - Peak single-frame transition rate jump dropped `74% to 76%` (`97.96% -> 25.45%` on protagonists; `61.78% -> 15.00%` on `neko-scholar`) with `0` stance violations.
  - Pure-TS `gaitTransition.ts` measured `0.0023 ms/frame` (10k iterations, `maxWeightErr <= 1.11e-16`), with asymmetric `Run -> Walk` deceleration lead (`0.28` cycles / `0.22 s`), `U >= 0.35` upper hold, and either-foot stance gating (`[0.11, 0.245]` / `[0.61, 0.745]`).
  - Run clips compacted from 120 Hz (`58.9 KB`) to 60 Hz (`25.7 KB`, `-56.3%`) while holding `maxPlant <= 1.975 mm` and `maxSkate <= 1.259 mm` across 8x/32x/128x probes.
- **Wave 4 GPU/VRAM & Warm Tier-Toggle Closure:**
  - Cached lean per-mode `AvatarHairMaterial` variants (`cloneForAlphaResolution()` / `syncParametersFrom()`, `0` `texture.clone()`) restored Portrait `realistic-female` Standard `THREE.GPUTimer` to `1.8353 ms` (`+0.0838 ms <= +0.10 ms` delta), Ultra to `2.1850 ms`, asset VRAM `17.74 MiB <= 22.0 MiB`, `0 B` 10-swap leak, and **`0` warm shader/pipeline recompiles** across Portrait and Plaza Standard <-> Ultra toggles.
- **Post-Merge 3-Layer Upright Walk & Wardrobe Skinning Fix:**
  - Upright walk kinematics (`locomotion.py` + `anim_rig_qa.py`): Masculine walk knee min `19.99 -> 8.99 deg`, heel-strike knee `45.11 -> 13.93 deg`, midstance pelvis drop `3.17 -> 0.60 cm`; Feminine `19.99 -> 8.99 deg`, strike `43.86 -> 13.39 deg`, drop `3.18 -> 0.65 cm`; Neko Scholar `22.07 -> 9.59 deg`, strike `44.80 -> 17.52 deg`, drop `3.31 -> 0.59 cm`.
  - Wardrobe skinning (`scripts/wardrobe/tailor.py`): cut `Explorer_Field_Pants` mid-thigh `hips` over-weighting `42.7% -> 0.0%` (masculine) / `46.3% -> 1.51%` (feminine) and `Explorer_Boots` rear shaft `UpperLeg` bleed `21.1%/15.8% -> 0.0%`, plus aligned `field-pants` albedo to UASTC+ZSTD for uniform Commit Bake parity across all presets.

---

## 7. Open Findings

### Remaining P0 / P1 Blockers

_None (`0 P0`, `0 P1` verified across Phase A)._

### Tracked P2 Follow-Ups

- **Portrait Cold First Standard -> Ultra Attach:** First cold Portrait Standard -> Ultra transition compiles `26` pipelines / `46` shader modules; all subsequent warm transitions compile `0`. Evaluate optional lazy warm-up if cold frame timing ever becomes user-visible.
- **Portrait Standard GPU Delta Headroom:** `realistic-female` Standard avg is `1.8353 ms` (`+0.0838 ms` vs `<= +0.10 ms` delta ceiling); keep monitoring Standard headroom in future rendering waves.
- **Jump Apex Symmetry & Companion Running Coat Hem Flare:** Minor 0.5x jump-apex double-knee symmetry on protagonists and slight running coat hem stiffness on `neko-scholar` (zero popping, inversion, or clipping).
- **Pre-Existing Companion Mesh Cleanup:** Repair pre-existing bind-pose underarm/coat mesh self-intersections on `neko-scholar` (`1741` bind intersections) at the mesh/skinning layer (current clips already hold `0` coat intersections across `630/630` runtime frames).
