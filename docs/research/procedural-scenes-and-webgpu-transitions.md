# Procedural Scene Pre-Baking, Hybrid Material Authoring & WebGPU Scene Switching

- **Date:** `2026-12-29`
- **Scope:** Reusable scene-stage contracts, offline Blender 5.3 + WebGPU pre-baking pipeline, material look-dev, deterministic verification gates, and WebGPU scene switching for `foundry-3d` and downstream Three.js `0.188.0` WebGPU applications (including [GLASSDOME ZERO](https://github.com/sergkhl/glassdome-zero)).
- **Evidence Standard:** Every external repository, license, Three.js PR, and runtime metric below was verified directly against primary sources (GitHub API + `LICENSE` files, local `three@0.188.0` source, `mrdoob/three.js` `r188...dev`, and live Apple M2 Pro Metal 3 WebGPU Playwright benchmarks with `THREE.GPUTimer` and `renderer.info.resources`).

---

## 1. Nov-Dec 2026 Open-Source Ecosystem & Third-Party Evaluation

### 1.1 `img2threejs/img2threejs` (v2.6.1) Verdict
- **Verified state (`2026-12-29`):** Core [`img2threejs/img2threejs`](https://github.com/img2threejs/img2threejs) (`Apache-2.0`, `24,183` stars) has **zero WebGPU or TSL support** (`ROADMAP.md` Gap `G5` defers WebGPU/TSL; generated factories emit `WebGLRenderer`/`EffectComposer`; `runtime/vfx/*.mjs` uses raw GLSL `ShaderMaterial`). Multi-object routing in `forge/_shared/routing_release.py` is hardcoded `ROUTED_LIFECYCLE_ENABLED = False` (`routing-only`, exit 3) with `52%` measured COCO routing accuracy and documented `227k`-token overruns (`grimoire/intake/routing.md`).
- **License blocker on `plugin-interior`:** [`img2threejs/plugin-interior`](https://github.com/img2threejs/plugin-interior) uses `LicenseRef-img2-Interior-Free-Use-Restricted-Commercialization-1.0` (source-available, non-OSI; prohibits bundling or redistributing the workflow in commercial products/services), pins `bpy==4.3.0` on Python 3.11, and patches `THREE.ShaderChunk.lights_fragment_maps` in `WebGLRenderer` with 16-bit EXR sidecars.
- **Decision:** **Skip** `img2threejs`, `img2`, and `plugin-interior` as dependencies. Clean-room port only high-ROI `Apache-2.0` deterministic QA and normalization patterns (`self_intersection`, `attachment_anchor`, `pairwise_penetration`, `interior_difference`, CIEDE2000 hue-zone parity on post-FX-free renders, and Tripo non-manifold/speck cleanup).

### 1.2 Top Verified Nov-Dec 2026 OSS Repositories (MIT / Apache-2.0)
| Repository | Window / Release | Verified License | Role & Practical Takeaway |
| --- | --- | --- | --- |
| [`wrong-nebula/sculta`](https://github.com/wrong-nebula/sculta) | Created `2026-12-02` (`v0.6.0` `12-28`) | **MIT** (`>= v0.6.0`; older = GPL-3.0) | Pure-Rust B-rep pipe DSL (`41 ms` eval, `49 ms` `sculta lint`, 100% watertight `.glb`). Strong zero-Blender companion for modular hard-surface architectural kits **once paired with post-export `EXT_mesh_gpu_instancing` / `BatchedMesh` merging** (raw `--scene` emitted `455` unbatched draws on a `304`-part room). |
| [`wrong-nebula/hullyeah`](https://github.com/wrong-nebula/hullyeah) | Created `2026-12-03` (`v0.4.0`) | **MIT OR Apache-2.0** | Fast Rust/Metal mesh conditioner & ORM baker (`26 to 400 ms`) for **isolated 1 to 10-part hero props only**. Empirically timed out / hung on `304`-part rooms (`uv_pack` and `1024px` Metal raytrace AO), and single-atlas SDF baking stripped multi-material PBR + `emissiveFactor`. |
| [`EL4CTEO/blender-skills`](https://github.com/EL4CTEO/blender-skills) + [`rust-blender-mcp`](https://github.com/EL4CTEO/rust-blender-mcp) | `v2.1.3` `12-26` / `v0.7.0` `12-23` | **MIT** / **Apache-2.0** | Explicitly tested on Blender `5.3.1`; clean headless QA/baking/export workflow references. |
| [`naddrzz/blender-strata`](https://github.com/naddrzz/blender-strata) | Created `2026-12-05` | **MIT** | High-rigor `stage_gate_audit.py` pattern (`0%` non-manifold, `0%` slivers, narrow-phase `BVHTree` corridor checks). |
| [`elalish/manifold`](https://github.com/elalish/manifold) | `v4.0.0` `2026-12-09` | **Apache-2.0** | Bulletproof manifold CSG boolean kernel (C++/WASM/Python) for architectural cutouts. |
| [`wrong-nebula/hypbr`](https://github.com/wrong-nebula/hypbr) | Created `2026-11-21` (`v1.1.0`) | **MIT** | 500 periodic procedural PBR references emitting glTF 2.0 ORM with real-world meter scale metadata. |
| [`LeanEntropy/cozywater`](https://github.com/LeanEntropy/cozywater) / [`norio/three-gtvbao`](https://github.com/norio/three-gtvbao) | Dec 2026 (`three >=0.187` / `r188`) | **MIT** | WebGPU/TSL stylized shoreline water (`cozywater/webgpu`) and r188-verified visibility-bitmask SSAO (`three-gtvbao`). |
| [`codepawl/asset-gate`](https://github.com/codepawl/asset-gate) / [`typeu910722-gife/nvidia-simready-3d`](https://github.com/typeu910722-gife/nvidia-simready-3d) | Nov-Dec 2026 | **MIT** (pipeline; check asset licenses) | Meter-scaled CC0 asset discovery and automated `xatlas` + `meshoptimizer` + KTX2 prop conditioning references. |

- **Excluded / License-Gated Tools:** World Labs Atlas (`api.atlas.worldlabs.ai/api/v2/`, replacing Marble which sunsets `2027-01-08`) is **ruled out** for primary playable scenes: static baked lighting only (no PBR -> breaks dynamic shadows, Day/Dusk/Night, escalation), `depthWrite: false` splats break additive beams/glass/TRAA velocity MRT, `@sparkjsdev/spark` is WebGL2-only (`@sparkjsdev/radix` is experimental `v0.0.2`), raw 2M `.spz` weighs `~29 MB` (`2x` mobile boot ceiling), refined generation costs `~$5.50 to $9.00+` and `20 to 60+ min` per scene, and ToS Sec 1.12(b) mandates 18+ end-user flow-down terms. Heavy CUDA neural scene pipelines (`TRELLIS.2`, `VAST-AI-Research/Mira-Scene`, `facebookresearch/grog3d` FAIR Noncommercial) require `>= 24 to 48 GB` single-GPU VRAM and OOM on free 16 GB T4 tiers; offline GPL tools (`BradyAJohnston/nodebpy`, `anomalyco/baku`, `sanjaya3d/Mat-Baker`) must never be bundled into MIT packages.

---

## 2. Three.js `r188` Adopt/Skip Matrix & `r189` Forward-Compatibility Seams

Verified against `three@0.188.0` (`2026-12-21`) and `mrdoob/three.js` `r188...dev` (`45` post-r188 commits + `r189` milestone due `2027-02-17`):

- **Adopt right now (`r188`):**
  - `RenderPipeline` + `PassNode` MRT (`emissive` half-res `bloom`, opt-in `normalView` for half-res `GTAONode`, `velocity` MRT for TRAA) + `renderer.dithering = true` (`#35712`).
  - `RTTNode` (`autoUpdate: false` with **explicit fixed `(width, height)`** so `autoResize` does not re-render on window resize) for frozen-frame scene transitions and bake-once GPU textures.
  - Native TSL `reflector({ resolutionScale: 0.5 })` (`ReflectorNode`) for Desktop/Ultra mirror water basins and subtle grazing polished floor sheen.
  - `BatchedMesh` (r188 tangent `#35653`, nested-pass `#35682`, shared node builds `#35981`) for Layer 2 repeating modular blocks, plus `LOD.transition` + `lodDither()` (`#35956`).
  - `GPUTimer` (`#35412`), `renderer.info.resources` (`#35733`), `frameAutoUpdate = false` + `updateFrame(dt)` (`#35742`) for deterministic QA, and `meshopt_decoder 1.3` (`#35802`).
- **Explicitly skip (`r188` - high debt / poor fit):**
  - `MeshletDrawingPipeline` / `ImpostorAtlas` (`#35803`): `6,719` LOC experimental, excludes `SkinnedMesh`, `BatchedMesh`, morphs, transparents, and custom TSL nodes.
  - Runtime `LightMapper` / `RayTracedRadiosity` / `LightProbeGridVoxelBaker` (`#35810`): `LightProbeGridVoxelBaker` ignores `PointLight`/`SpotLight`/`HemisphereLight`, skips KTX2 compressed textures, and skips TSL `colorNode`/`emissiveNode`; `RayTracedRadiosity` ignores texture maps and skinned/batched meshes.
  - Raw multi-octave procedural TSL domain warping: `mx_fractal_noise_float` and `mx_worley_noise_float` default to **3D** in `MaterialXNodes.js` (costing `2.0 to 4.5 ms` on Mobile Safari TBDR), and `mx_unifiednoise3d` eagerly evaluates all 4 noise types unconditionally.
- **Design seams for `r189` (avoid throwaway debt):**
  - Route all `compileAsync` calls through `compileFor()` (`#36075` moves `onProgress` into `{ onProgress, yieldInterval }`).
  - Use `.setName()` everywhere (`.label()` deleted in `#36131`).
  - Do not build a custom shared-sampler registry (`#36168`/`#36181` fixes `texture.clone()` VRAM duplication `#36127`) or custom POM (`#36134` adds built-in TSL POM). Note: until `r189` lands, keep `uv1` `aoMap` on a dedicated non-cloned `THREE.Texture` (`channel = 1`) to avoid `GLTFLoader` triggering `#36127` (`duplicateTextures = 1` confirmed empirically in our V2 benchmark).
  - Wrap scene lighting behind a thin `SceneLightingRig` seam so `r189`'s `LightProbeGrid.toJSON()` (`#33658`), box-projected `ReflectionProbes` (`#35046`), and WebGPU compute `PMREMGenerator` (`#35130`) plug in cleanly. Avoid `node.isTextureNode` checks (`#35681`), `bumpMap` (`#35330`), and `buffer()` (`#35317`).

---

## 3. Spatial Architecture & Closed-Vocabulary Scene Mapping

### 3.1 Unified Hybrid Enclosure Spectrum (Single Engine Pipeline)
Inspecting `glassdome-zero`'s camera, occlusion-dither, sky, cloud, and lighting systems showed that fully windowless rooms break `5.5 to 6.4 m` camera pullbacks, leak additive sky beams through solid ceilings, pay 100% of compute cloud raymarch hidden behind walls, and force a forked indoor lighting engine.
- **Solution:** Support the full enclosure spectrum - *Open Terrace* -> *Covered Pavilion / Conservatory* -> *Intimate Enclosed Room with Panoramic `-Z` Observatory Window / Skylight* - inside **one engine pipeline** via 4 surgical seams:
  1. `StageHost` interface (`BoundedStageHost` for bounded stages, `InfinitePlazaHost` for open-plaza fallback).
  2. Stage-owned `Socket_Lamp_*` practical light mounting (`ClusteredLighting`, `0` extra shadow maps).
  3. Per-shell scalar overrides (`fogStartM`, `hemiIntensity`, `walkableBounds`, `maxExplorePitch`, `interiorGlow`).
  4. Strict metric shell contract (`stage-shell.v1.json`): persistent `2.4 m`-radius (`4.8 m`-diameter) unobstructed Observatory Dais, `>= 7.5 m` back clearance along `+STAGE_BACK_DIR`, `>= 5.5 m` vault height, and `-Z` aperture clearing a `3x3 (+/- 2.5 deg)` sky-watcher cone plus an elevated `+5.0 deg` arch-apex ray so the arch frames cleanly above the sky focal point.
- **Render Mode Parity:** Drive both full `3d` world mode and `head` Talking-Head mode (`PortraitStudioRig`'s existing `preset` + `backgroundNode` hooks, `<= 22 MiB` VRAM, `<= 3.5 ms`) from the same closed-vocabulary `SceneRecipe`.

### 3.2 Closed-Vocabulary Scene Mapping
- Validate generated or user-selected `SceneRecipe` objects (`{ shellId, moodId, accentId, preferredPropIds[], visualBrief }`) through a strict deterministic allowlist sanitizer (preventing arbitrary URLs/GLBs in shared catalogs) with fail-closed fallback to `dome_hub`. Defer MMR-diversified prop shortlisting over `visualBrief` until the shared prop catalog exceeds `~60` items.

---

## 4. Empirical Bakeoff Findings (Apple M2 Pro Metal 3 WebGPU, Three.js `0.188.0`)

All evaluations ran in isolated scratch directories (`0` files modified in active repositories) with `0` WebGPU/console errors across all tiers (`mobile`, `standard`, `ultra`) and bidirectional cross-family visual QA.

### 4.1 V1 4-Way Scene Authoring Bakeoff (`Strategy Atelier`, `1440x900`)
| Candidate | Authoring Approach | Build Time | Packed GLB | GPU Avg / p95 (`ms`) | Draw Calls | Rendered Tris | Non-Manifold | LOS & Clearances | V1 Visual Score |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| **A** | Staged `r0 -> QA -> r1` Blender 5.3 + Shared 2K Trim + `COLOR_0` AO | `60m 35s` (2 runs) | `5.35 MiB` (`~80 KB` shell) | `3.367 / 5.019` | `92` | `45,533` (`10,934` shell) | `0` | PASS (cone); `+5 deg` apex clipped | `8.5 / 10` |
| **C** | `sculta v0.6.0` (MIT) + Trim-UV Projection | `41 ms` eval | `428.6 KB` | `3.846 / 5.686` | **`455`** (`> 400` cap) | `57,381` (`5,940` unique) | `0` | PASS | `7.0 / 10` |
| **B** | Pure Procedural Three r188 `BatchedMesh` + Trim | Runtime | `0 KB` | `3.474 / 4.867` | `114` | `29,567` | `0` | PASS | `5.5 / 10` |
| **D** | **One-Shot** (`0` self-verify) | `14m 25s` | **`15.28 MiB`** | `5.021 / 7.314` | `308` | **`809,455`** (`415k` unique) | **`27,196`** (`63,908` slivers) | **HARD FAIL** (baked sky wall, arch LOS block, back `6.91 m`, dais `r=1.2 m`) | `4.0 / 10` (**Reject**) |

- **Key diagnostic takeaway:** One-shot generation without deterministic gates failed badly (`27,196` non-manifold edges, `63,908` slivers), while its richer materials and warm practical lighting exposed why V1's overcast sky (`0xd9e1df`), `HemisphereLight = 1.15`, dropped `COLOR_0` AO, and generic 6-band trim sheet artificially flattened Candidate A.

### 4.2 Procedural Material Baking vs Real-Time Shaders vs 3D Volumetric Textures
- **Keep KTX2 (`ETC1S` albedo + `UASTC` normal/ORM, `0` `UASTC_HDR`) as primary surface representation:** Hardware mipmaps + anisotropic filtering at `< 0.1 ms` shading cost and `4x to 5x` lower VRAM than uncompressed RGBA8 or 3D textures (`256^3` RGBA8 3D texture = `89.5 MB` for 1 blurry material; `512^3` = `716 MB`). Reserve `Storage3DTexture` strictly for tiny low-frequency volumes (`<= 512 KB`, e.g., volumetric clouds or future `LightProbeGrid`). Reserve procedural TSL shaders for sky/dome ribs, water, parallax facades, escalation veins, and subtle `256px` macro roughness/normal break-up.
- **Mandatory 3-rule material seam gate (discovered in 8-material Cycles bakeoff):** After fixing a 1-line `ShaderNodeTexWave` unlinked-`Vector` bug (which injected aperiodic `Generated` coords and caused a `7.63x` to `14.27x` seam masked by `closed(a)` border averaging), all 8 physical recipes (`american_black_walnut`, `honed_travertine`, `dark_slate_basalt`, `weathered_limestone`, `brushed_brass`, `western_red_cedar`, `anodized_dark_titanium`, `warm_acoustic_plaster`) baked cleanly seamless (`0.96x to 1.00x`). Enforce: (1) never leave `TexWave`/`Noise`/`Voronoi` `Vector` unlinked; (2) forbid post-bake border averaging (`closed(a)`); (3) fail closed if `max(wrap_dx, dx[0], dx[-1]) / dx_med > 1.5` or `wrap_dx == 0` when `dx_med > 0.2`, paired with a `2x2` flat plank visual check.

### 4.3 V2 High-Craft Dual-Tier Desktop + Deterministic Mobile Benchmark (`1440x900` Metal 3)
Combining self-verifying Blender 5.3 authoring + 25 fail-closed SSOT gates (`audit_stage_shell.py`) + seamless baked procedural PBR sets + Cycles `uv1` AO & Sun-OFF warm practical bounce KTX2 (`42 to 123 KB`) + deterministic single-script `--tier desktop|mobile` dual export + V2 WebGPU upgrades (calibrated dusk sky, `hemiLight 0.38`, interior `256px` `PMREM`, selective `emissive` MRT bloom, 1-draw volumetric shafts/dust motes, and Desktop Ultra `reflector(0.5)` + half-res `GTAONode`):

| Stage & Tier | Build Time (Both Tiers) | Shell Tris (GLB) | Shell Draws (Total Scene Draws) | Packed GLB + Bounce KTX2 | GPU Avg / p95 (`ms`) | VRAM Total (`MB`) | 25 SSOT Gates + 10-Ray LOS | Cross-Family Visual Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| **Strategy Atelier D2 (Desktop Ultra)** | `42m 28s` | `46,316` | `10` (`100` total) | `5.21 MiB` + `123 KB` | `5.757 / 9.703` (`4.80` HUD steady) | `154.99` | **25/25 PASS, 10/10 LOS** (`r188` `aoMap` dupe=1*) | **`9.1 / 10`** |
| **Strategy Atelier D2 (Mobile)** | *(same script)* | `18,020` | `10` (`61` total) | **`1.72 MiB`** + `42 KB` | `4.336 / 7.906` (`2.97` HUD steady) | `88.32` | **25/25 PASS, 10/10 LOS** | **`8.4 / 10`** |
| **Botanical Sanctuary V2 (Desktop Ultra)** | `49m 22s` | `57,682` | `12` (`106` total) | `5.36 MiB` + `53 KB` | **`5.738 / 6.899`** (`5.00` HUD steady) | `148.98` | **25/25 PASS, 10/10 LOS** (`r188` `aoMap` dupe=1*) | **`9.3 / 10`** |
| **Botanical Sanctuary V2 (Mobile)** | *(same script)* | `19,920` | `12` (`65` total) | **`1.66 MiB`** + `53 KB` | **`4.205 / 7.419`** (`2.78` HUD steady) | `87.82` | **25/25 PASS, 10/10 LOS** | **`8.7 / 10`** |

*\*Note:* `duplicateTextures = 1` on D2 & Sanctuary V2 was caused by Three.js `r188` `GLTFLoader` calling `texture.clone()` for `uv1` `aoMap` (`#36127`, fixed natively in `r189` `#36168`); avoid in `r188` by binding a dedicated shared `THREE.Texture` (`channel = 1`) without `.clone()`.
- **Organic foliage boundary verified:** Architectural shells reached `9.3 / 10` purely from Blender 5.3 + baked procedural PBR + Cycles `uv1` bounce. Close-up olive leaves and ferns under `0`-boundary watertight rules marked the ceiling where **alpha-masked botanical cards (`extras.stageRole = "foliage_cards"`) or `Tripo H3.5` sculptural hero props** (`2 to 4`/scene with `KHR_materials_variants`) outperform watertight procedural clusters.

### 4.4 3-Way WebGPU Scene-Switching Transition Benchmark (`Atelier <-> Sanctuary`)
| Technique | Steady GPU (`ms`) | Active Avg / p95 (`ms`) | Peak VRAM Spike | Dual Scene @ `0.5` | Leak Check | Cross-Family Score | Verdict |
| --- | ---: | ---: | ---: | --- | --- | ---: | --- |
| **T1 `lut_warp` (Tuned `0.011` + `0.0` ReducedMotion)** | `2.88` (Std) / `2.13` (Mob) | `8.67` (Std) / `5.80` (Mob) | `+0.40 MB` | **NO** | **`0 MB / 0 res`** | **`8.8 / 10`** | **SHIP AS SOLE PRODUCTION TRANSITION** |
| **T2 `diegetic_veil`** | `3.63` (Std) / `2.28` (Mob) | `7.03` (Std) / `3.59` (Mob) | `+0.40 MB` | **NO** | `0 MB / 0 res` | `5.5 / 10` | **REJECT** (opaque whiteout blindfolds live actors at `t=0.50`) |
| **T3 `world_dissolve`** | `4.73` (Std) / `3.45` (Mob) | **`23.89 / 97.04`** (Std) | `+0.50 MB` (`303` peak draws, `3.5x` late pipes) | **YES** | `0 MB / 0 res` | `3.0 / 10` | **REJECT** (torn geometry artifacts + severe GPU/compile tax) |

- **Production transition invariants:** (1) One-shot fixed-size `RTTNode` (`autoUpdate: false`) captures Scene A -> dispose Scene A BEFORE mounting Scene B (`0` double-scene VRAM); (2) keep singleton shared `NodeMaterial`s persistent across swaps (`0` swap-time late pipeline compiles on Safari WebGPU); (3) world-position `2.4 m` dais mask keeps Protagonist + Tutor 100% live and razor-sharp; (4) flip HUD topic label at `t >= 0.50` and sync active camera pills before frame capture; (5) intra-book concept transitions use smooth sky/fog/accent-light lerps without a wipe.

---

## 5. Deterministic-Gate & Maintenance-Debt Audit Summary

Auditing `foundry-3d` and `glassdome-zero` before implementation identified concrete silent-pass holes and debt to eliminate in Phase 0:
1. **Fail-closed live WebGPU QA gaps:** Wire `assertNoVramLeak`, `assertFrameTimeBudget`, `failOnDuplicateTextures: true`, `assertRealMetalWebGpuAdapter`, and `THREE.GPUTimer` consistently across scene and portrait verification scripts.
2. **`gltf-asset-pack` blind spots (`packages/gltf-asset-pack/src/`):** `verify.ts` counts unique `listMeshes()` triangles rather than scene-graph instanced rendered triangles/draw calls; `--verify-only --preset` omits `defaultMaxSize`/`requireMeshopt`; `ktx2.ts` `assertNotUastcHdr` silently returns on `< 80 B` or bad KTX2 magic.
3. **Validator consolidation:** Deduplicate `KHR_character`/`VRMC_springBone_limit`/F3DT checks into `@foundry-3d/gltf-asset-pack` and standardize portrait VRAM limits on binary `22 MiB` (`23,068,672 B`).
4. **Proven SSOT cure (verified 9/9 on negative mutation tests + 3 edge cases):** Ship `foundry-3d/contracts/stage-shell.schema.json` + `stage-shell.v1.json` (explicit `*M`, `*Deg`, `*Bytes`, `*Px`, `*Ms` units) read directly by Python Blender audits (`audit_stage_shell.py`), `gltf-asset-pack --verify-only --contract`, and live WebGPU Playwright harnesses, backed by automated mutation tests proving every gate fails closed.
