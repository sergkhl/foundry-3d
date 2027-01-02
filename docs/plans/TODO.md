<!-- Plan lifecycle TODO: cap at ~150 lines, at most 10 active workstreams, rolling max 10 COMPLETED items, ~20 lines per active plan-less VALIDATION item. -->

# Active Work & Outcomes

## TODO

- [ ] **Cut `v0.2.0` SDK release** - Follow [RELEASE.md](RELEASE.md) after verifying clean `main` CI gates (build, typecheck, test, contracts, ruff, pytest, tarball inspection).
- [ ] **Follow-up SDK modularization** - Split `contracts/check-contracts.mjs` into focused modules under `contracts/lib/`, break the `avatar_rig_kit` <-> `avatar_motion_rig` runtime import cycle, replace `avatar_portrait_gnm` private `_`-prefixed imports from `avatar_rig_kit` with explicit public APIs, bundle `contracts/` consistently across Python wheels, and decouple `avatar_rig_kit` tests from `scripts/{protagonist,wardrobe}`.
- [ ] **[Gait and Studio QA](gait-locomotion-refactor-and-studio-qa.md#7-open-findings)** - Review remaining P2 findings before optional Phase B follow-on.
- [ ] **Execute Waves 0 to 4 of [procedural-scenes-and-webgpu-switching.md](procedural-scenes-and-webgpu-switching.md)** - Stage-shell contracts + `python/scene_stage_kit` + `@foundry-3d/webgpu-kit/stage` + seamless PBR material library + dual-tier archetypes and hero props.

## COMPLETED

- **2027-01-02:** Hardened public SDK packaging and clean-checkout testability: reordered `build -> typecheck -> test` in CI/release scripts/docs, added explicit `"files"` and browser-safe `@foundry-3d/visual-qa-harness/vram-gate` + `@foundry-3d/webgpu-kit/safari-compile` exports, moved `three` to `peerDependencies` in `@foundry-3d/webgpu-kit`, added synthetic fixtures for clean-checkout avatar tests, and added `vramGate.ts` planar-reflection accounting.
- **2027-01-01:** Completed modular avatar Waves 0 to 4 ([modular-avatars-realism-hair-cloth-and-asset-vault.md](modular-avatars-realism-hair-cloth-and-asset-vault.md)) and gait Phase A ([gait-locomotion-refactor-and-studio-qa.md](gait-locomotion-refactor-and-studio-qa.md)), including upright walk kinematics, wardrobe skinning, grounding, and UASTC Commit Bake parity.
- **2026-12-30:** Consolidated Waves 0 to 3 architecture facts into [docs/ARCHITECTURE.md](../ARCHITECTURE.md) and [README.md](../../README.md).
- **2026-12-30:** Completed empirical Metal 3 WebGPU and Blender 5.3 procedural scene & transition benchmarks in [procedural-scenes-and-webgpu-transitions.md](../research/procedural-scenes-and-webgpu-transitions.md).

## VALIDATION

_None._
