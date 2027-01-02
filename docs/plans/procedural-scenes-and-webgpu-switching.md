# Plan: Procedural 3D Scenes, Dual-Tier Pipelines & WebGPU Scene Switching

- **Status:** Draft - Scheduled Post-`v0.2.0`
- **Last meaningful update:** 2027-01-02
- **Scope:** `foundry-3d` (`contracts/`, new public `python/scene_stage_kit`, `packages/{gltf-asset-pack,webgpu-kit,visual-qa-harness,avatar-face-runtime}`, `assets-library/`) and downstream Three.js `0.188.0` WebGPU applications (including [GLASSDOME ZERO](https://github.com/sergkhl/glassdome-zero)).
- **Primary Evidence:** [procedural-scenes-and-webgpu-transitions.md](../research/procedural-scenes-and-webgpu-transitions.md)
- **Primary Invariants:** WebGPU-only (`0` WebGL fallback), `0` `UASTC_HDR`, `0` duplicate GPU textures (`failOnDuplicateTextures: true`), `0` double-scene VRAM overlap on swaps, `0` swap-time late pipeline compiles, exact `*Bytes` / binary `MiB` (`1024 * 1024`) budgets, closed-vocabulary `SceneRecipe` allowlist sanitization, contact-sheet approval before paid Tripo credits, and `r189` forward-compatibility seams (`compileFor()`, `.setName()`, `SceneLightingRig`, non-cloned `uv1` textures).

---

## 1. Confirmed Architecture & Package Boundaries

1. **Foundry 3D SDK Surfaces:**
   - `contracts/stage-shell.schema.json` + `contracts/stage-shell.v1.json` (SSOT spatial, geometry, tier-byte, socket, and runtime contract) and extended `contracts/shared-asset-library.schema.json` (`1.0.0`, adding `"material" | "stage" | "prop"` categories under `assets-library/{materials,stages,props}/`).
   - New public Python workspace package `python/scene_stage_kit` (registered in root `pyproject.toml`): `audit_stage_shell.py` (25 fail-closed gates), `test_audit_negative.py` (9+ mutation tests), seam-fixed procedural PBR material baker + 3-rule wrap-gradient seam gate, and dual-tier `--tier desktop|mobile` stage/prop export helpers (plus optional `--embed-materials` standalone preview flag).
   - `@foundry-3d/gltf-asset-pack`: single TS validation engine for `KHR_character` / `VRMC_springBone_limit` / `F3DT`, active scene-graph instanced rendered triangle/draw counting (`EXT_mesh_gpu_instancing`), strict `assertNotUastcHdr`, `--verify-only --preset` enforcing `defaultMaxSize` + `requireMeshopt`, and `--verify-only --contract <stage-shell.v1.json> --tier desktop|mobile`.
   - `@foundry-3d/webgpu-kit`: promoted `GpuTimerCollector` (`THREE.GPUTimer` wrapper) and `T1 lut_warp` `transitionPipeline` helper at root, plus `@foundry-3d/webgpu-kit/stage` subpath exporting `PersistentMaterialCache`, `SceneLightingRig` (`r189` LightProbeGrid/ReflectionProbe seam), non-cloning `uv1` AO + Sun-OFF warm bounce binder, micro-grain detail TSL node, planar `reflector(0.5)` helper, and 1-draw volumetric shafts/dust motes helper.
   - `@foundry-3d/avatar-face-runtime/portrait` ([portraitStudioRig.ts](../../packages/avatar-face-runtime/src/portrait/portraitStudioRig.ts)): `SceneRecipe`-driven defocused backdrop KTX2 + lighting preset hook and extracted `createStudioTurntableStage()` helper.
   - `@foundry-3d/visual-qa-harness`: binary `MiB` (`1024 * 1024`) standardization and reusable 2-phase Playwright + GPU-synced `.mp4` helpers.
2. **Texture Deduplication & `r188` `#36127` Zero-Duplicate Strategy:**
   - 8+ canonical seamless procedural PBR material sets (`albedo` sRGB ETC1S + `normal` linear UASTC + `orm` linear UASTC, `2048px` desktop / `1024px` mobile) live once under `assets-library/materials/<materialId>/` and bind via `extras.foundryMaterialId` through `PersistentMaterialCache` (with neutral procedural fallback on offline/404).
   - Per-stage Cycles `uv1` multi-bounce AO (`ao_uv1_{desktop,mobile}.ktx2`, linear UASTC) and Sun-OFF warm practical bounce (`bounce_uv1_{desktop,mobile}.ktx2`, sRGB ETC1S) load via `KTX2Loader` with `tex.channel = 1` and bind without `.clone()` (`0` `#36127` duplicates).
3. **Phase 1 Closed Vocabulary & Hero Props:**
   - **Stage shells (`shellId`):** `strategy_atelier`, `botanical_sanctuary`, `ledger_rotunda`, and `dome_hub` (universal fail-closed fallback).
   - **Moods (`moodId`):** `golden_dusk` | `morning_clarity` | `amber_study` | `twilight_focus`.
   - **Accents (`accentId`):** `brass_gold` | `sage_teal` | `copper_amber` | `cobalt_slate`.
   - **Hero props (`preferredPropIds[]`, runtime-mounted onto `Socket_HeroProp_1..3` / `Socket_HeroTable`, `KHR_materials_variants`):** 9 shared catalog GLBs (`<= 4,000` Desktop / `<= 1,800` Mobile tris; `<= 400 KiB` Desktop / `<= 200 KiB` Mobile): 6 `$0` Blender 5.3 props (`prop_walnut_drafting_console`, `prop_olive_ceramic_vessel`, `prop_basalt_lantern_pair`, `prop_ceramic_tea_set`, `prop_walnut_ledger_podium`, `prop_fluted_stone_planter`) and 3 contact-sheet-gated Tripo H3.5 + P2.0 centerpieces (`prop_gnarled_olive_tree`, `prop_brass_astrolabe_orrery`, `prop_brass_armillary_balance`) per [TRIPO_ASSET_PIPELINE.md](../TRIPO_ASSET_PIPELINE.md).
4. **Tier 1 / Tier 2 / Tier 3 Standard / Tier 3 Ultra Matrix:**
   - **Tier 1 (Edge):** Mobile GLB (`<= 22k` tris, `1024px`), `ao_uv1` + `bounce_uv1`, shadow blobs, `128px` PMREM, `0` bloom/GTAO/reflector/shafts, `T1 lut_warp` (`warpStrength = 0`).
   - **Tier 2 (Mobile):** Mobile GLB (`<= 22k` tris, `1024px`), `ao_uv1` + `bounce_uv1`, `1024px` shadow (every 2 frames), half-res emissive bloom, micro-grain (`0.04`), `256px` 1-shot PMREM, `T1 lut_warp` (`0.011` / `0` reduced-motion).
   - **Tier 3 Standard (Desktop default):** Desktop GLB (`<= 65k` tris, `2048px`), `ao_uv1` + `bounce_uv1`, `2048px` shadow, half-res emissive bloom + lens dirt, micro-grain (`0.08`) + clearcoat (`0.18`), 1-draw shafts + dust motes, `256px` 1-shot PMREM, planar `reflector(0.5)` on `water_reflector` only, `T1 lut_warp` (`0.011` / `0` reduced-motion).
   - **Tier 3 Desktop Ultra (opt-in):** Tier 3 Standard + half-res `GTAONode` (`normalView` MRT, 8 samples) + planar `reflector(0.5)` on `polished_floor` + `TRAA + RCAS`.
5. **Explicit Exclusions:** World Labs Atlas, neural CUDA scene generators (`TRELLIS.2`/`Mira-Scene`), `img2threejs`/`plugin-interior` dependencies, `hullyeah` on rooms or multi-material props, Three `r188` `MeshletDrawingPipeline` & runtime GI bakers, `diegetic_veil`, and `world_dissolve`.

---

## 2. Hard Performance, Spatial & Quality Gates

| Metric | Hard Ceiling / Target | Enforcement Mechanism |
| --- | --- | --- |
| **Stage-Shell Spatial & Geometry (25 SSOT Gates)** | `2.4 m` dais clear, `>= 7.5 m` back clearance, `>= 5.5 m` vault, 10-ray `3x3` watcher cone + `+5 deg` arch-apex LOS, `0` non-manifold, `0` non-exempt boundary edges, `0` slivers, `0` baked sky meshes, `Socket_Lamp_1..4` | `python/scene_stage_kit/audit_stage_shell.py` (`>= 9` negative mutation tests) |
| **Dual-Tier Shell Geometry & Payload (`stage-shell.v1.json`)** | Desktop: `<= 65k` rendered/unique tris, `<= 35` draws, `<= 2.0 MiB` thin GLB / `<= 5.5 MiB` total bundle. Mobile: `<= 22k` tris, `<= 20` draws, `<= 0.9 MiB` thin GLB / `<= 2.2 MiB` total bundle | `audit_stage_shell.py` + `gltf-asset-pack --verify-only --contract` + `contracts/check-contracts.mjs` |
| **Hero Props (Runtime-Mounted `Socket_HeroProp_*`)** | Desktop `<= 4,000` tris / `<= 400 KiB`; Mobile `<= 1,800` tris / `<= 200 KiB`; `0` dais/LOS/walkable intrusion; `KHR_materials_variants` validated | `audit_stage_shell.py` + `gltf-asset-pack --verify-only` |
| **Procedural PBR Seam Gate (3 Rules)** | `0` unlinked `TexWave`/`Noise`/`Voronoi` `Vector` sockets; `0` post-bake `closed(a)` border averaging; fail closed if `max(wrap_dx, dx[0], dx[-1]) / dx_med > 1.5` or `wrap_dx == 0` when `dx_med > 0.2` + `2x2` visual check | `python/scene_stage_kit` seam auditor + `pytest` |
| **Live 3D Stage & Talking-Head Budgets** | Tier 3 Standard `<= 4.2 ms` / Ultra `<= 5.2 ms` / Mobile `<= 4.2 ms` (`1440x900`); `T1 lut_warp` active `<= 9.0 ms`; `head` mode `<= 22 MiB` & `<= 3.5 ms` (`720x900`) | Isolated `THREE.GPUTimer` + `assertFrameTimeBudget` + `vramGate.ts` |
| **Swap Leak, Duplicate Textures & Late Compiles** | `0` duplicate textures (`failOnDuplicateTextures: true`), `0` `UASTC_HDR`, `<= 256 KiB` & `0` resource growth across 4-cycle swap, `0` double-scene VRAM overlap, `0` swap-time late compiles | Metal 3 WebGPU Playwright gates |

---

## 3. Phased Execution Waves

### Wave 0 - SSOT Stage-Shell Contracts, `python/scene_stage_kit` Auditor & Validator Consolidation
- Ship `contracts/stage-shell.schema.json` + `contracts/stage-shell.v1.json`, extend `contracts/shared-asset-library.schema.json` for `"material" | "stage" | "prop"`, and create public `python/scene_stage_kit` (`audit_stage_shell.py` + `test_audit_negative.py` + prop QA helpers).
- Upgrade `@foundry-3d/gltf-asset-pack` with active scene-graph instanced triangle/draw counting, `--verify-only --contract`, fail-closed `assertNotUastcHdr`, and unified `KHR_character`/`VRMC_springBone_limit`/`F3DT` validation delegated from `contracts/check-contracts.mjs`.
- Extract `createStudioTurntableStage()` into `packages/avatar-face-runtime/src/portrait/portraitStudioRig.ts`.

### Wave 1 - Reusable WebGPU Runtime Kit & Shared Seamless Procedural PBR Material Library
- Ship `GpuTimerCollector` (`gpuTimer.ts`), `createLutWarpTransitionPipeline` (`transitionPipeline.ts`), `@foundry-3d/webgpu-kit/stage` (`PersistentMaterialCache`, `SceneLightingRig`, non-cloning `bindStageShellMaterials`, `createVolumetricShaftsAndMotes`), and `PortraitStudioRig.setSceneBackdrop()`.
- Port the 8 seam-fixed procedural Cycles PBR recipes into `python/scene_stage_kit/materials_library.py` with the 3-rule wrap-gradient seam auditor, bake & pack `assets-library/materials/<materialId>/{albedo,normal,orm}_{desktop,mobile}.ktx2`, and register SHA-256 entries in `catalog.json`.

### Wave 2 - Phase 1 Dual-Tier Stage Archetypes, Hero Props & Talking-Head Backdrops
- Author and pack `strategy_atelier`, `botanical_sanctuary`, and `ledger_rotunda` (`python/scene_stage_kit/archetypes/*.py`) with deterministic `--tier desktop|mobile` exports, `ao_uv1` + `bounce_uv1` sidecars, analytic collider manifests, and 12 defocused `512x512` ETC1S `head` backdrops.
- Author and pack the 9 runtime-mountable hero props (6 `$0` Blender 5.3 + 3 contact-sheet-gated Tripo H3.5 + P2.0 centerpieces) and register all stages, backdrops, and props in `assets-library/catalog.json`.

### Wave 3 - Downstream `StageHost`, Closed-Vocabulary `SceneRecipe` & Live Switching Integration
- Integrate `StageHost`, `BoundedStageHost`, 4-profile `PostPipeline`, closed-vocabulary `SceneRecipe` allowlist sanitizer, and `T1 lut_warp` switching across downstream applications (such as `glassdome-zero`) with `AbortController` rapid-switch safety.

### Wave 4 - 2-Phase Verification, Cross-Family Visual QA & Release Tagging
- Run full CPU CI + 2-phase Metal 3 WebGPU verification (parallel UX/video captures + serial `THREE.GPUTimer` / `vramGate` benchmarks) with bidirectional cross-family visual QA (`0 P0`, `0 P1`), update `docs/ARCHITECTURE.md`, and cut the subsequent release tag via `scripts/release-tag.mjs`.

---

## 4. Validation Log

_No waves executed yet._

---

## 5. Open Findings

_None._
