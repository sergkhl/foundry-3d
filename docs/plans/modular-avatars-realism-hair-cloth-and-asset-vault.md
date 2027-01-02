# Plan: Modular Male & Female Avatars, Realistic Face & Hair Pipeline, Cloth-Sim Wardrobe & Multi-Root Asset Vault

- **Status:** Complete (Waves 0 to 4 Verified - Shipping in `v0.2.0`)
- **Last meaningful update:** 2027-01-01
- **Scope:** `foundry-3d` (`contracts/`, `packages/{avatar-face-runtime,gltf-asset-pack,webgpu-kit,visual-qa-harness}`, `python/{avatar_rig_kit,avatar_motion_rig}`, `assets-library/`) and downstream WebGPU applications (including [GLASSDOME ZERO](https://github.com/sergkhl/glassdome-zero))
- **Primary Invariants:** WebGPU-only (`0` WebGL fallback), zero meaningful GPU/VRAM regression (`<= 3.5 ms` Standard / `<= 4.5 ms` Ultra `720x900`, `<= 22.0 MiB` VRAM, `0` duplicate textures, `0` `UASTC_HDR`), strict single-version `1.0.0` contracts, `2` opaque / `3` card + `1` `BatchedMesh` + `<= 1` active cloth draw budget, `0` private-root asset leaks into public repos, and visual contact-sheet sign-off before paid Tripo H3.5 generation credits.

---

## 1. Confirmed Architecture & Settled Design Decisions

1. **Multi-Root Layered Asset Registry (Public Open-Source + Private Project Vaults):**
   - Extended `contracts/shared-asset-library.schema.json` (`1.0.0`), `python/avatar_rig_kit/avatar_rig_kit/asset_library.py`, and `packages/gltf-asset-pack/src/assetLibrary.ts` to support an ordered stack of catalog roots via **`FOUNDRY_ASSETS_DIRS`** (colon-separated, backward-compatible with `FOUNDRY_ASSETS_DIR`) and an optional git-ignored `.foundry-assets.local.json`.
   - Every root uses the same `catalog.json` + `<category>/<id>/manifest.json` + SHA-256 schema, adding optional `visibility: "public" | "private"` (default `"public"`) and `rootId` for scoped resolution (`<rootId>:<assetId>`).
   - **Fail-Closed Privacy Boundary:** Generalized the `tutors/<id>/reference/` guard so public sync, pack, contract-check, and release commands (`sync_shared_assets --public`, `contracts/check-contracts.mjs`, `scripts/release-tag.mjs`) hard-reject any asset from a `private` root or marked `visibility: "private"` from entering public `catalog.json` or public releases.

2. **Modular `Masculine` & `Feminine` Anatomical Base Foundation (`protagonist-masculine` & `protagonist-feminine`):**
   - Authored two canonical modular quad base models in Blender 5.3 (`scripts/protagonist/`) sharing `humanoid-rig-v1` (`<= 64` base skin joints; 20 unused embedded hair joints retired; dual `VRMC_vrm` + `KHR_character`), clean shoulder/clavicle/armpit weighting (`0` inverted triangles in lowered-arm rest/locomotion), real sculpted `head_nrm` detail (`std >= 6/255`), shrinkwrapped `Scalp_Cap` (`scalp_cap_baker.py`), frozen `landmarks.json`, and 52 ARKit morphs on split `Head` (`<= 7,000` verts).
   - Mapped anatomical sub-zones (`Head`, `Torso`, `UpperArms`, `Forearms`, `Hands`, `UpperLegs`, `LowerLegs`, `Feet`) 1:1 to 32-region `_REGION_ID` bitmasks and `.delete.json` Commit Bake pruning (`2` opaque / `3` card + `1` `BatchedMesh` + `<= 1` active cloth draw).
   - Added automated headless Blender `garment_fitter.py` (`Data Transfer` `POLYINTERP_NEAREST` weights + boundary custom normals + `<= 4` influences) ahead of `cage_baker.py` and `wearable_bvh_qa.py`.

3. **Curated Modular Sculpt Variations (`F3DT` 19-Trait Basis):**
   - Replaced unconstrained 24-slider freeform morphs with pre-authored, SDF-verified modular sculpt variations compiled into `F3DT` (`0 ms/frame` and `0` trait morphs post-Commit): `bodyType` (`masculine` | `feminine`), `Height`, `Build`, `Age`, curated `Face Archetypes` + `Eyes & Brows` / `Nose` / `Jaw & Chin` / `Lips` pickers, coupled norm clamping, and synchronized `leftEye`/`rightEye`/`jaw`/`Socket_*` + Cel ellipsoid relocation.

4. **Unified Lean Realistic-Capable Face Stack (`0` Extra Draw Calls):**
   - Extracted shared skin-shading TSL mixin (`packages/avatar-face-runtime/src/skinShadingNodes.ts`) reused by `AvatarMaterial` and `RealisticSkinMaterial`: singleton `64x64` Penner SSS LUT, `128x128` tiled RNM `microPoreMap` (Nyquist `fwidth` fade), `128x128` ARKit + Age `wrinkleMap`, `Cool`/`Neutral`/`Warm` undertone + melanin calibration, single-draw `<= 256px` / `<= 88 KiB` cosmetic/scar decal mask (`capCosmeticDecalKtx2Bytes`), and `PoseCorrectNormalsUpdater` (`<= 0.5 ms` changed, `0 ms` idle).

5. **Unified Blender 5.3 Hair Curves Pipeline & 6-Style Catalog:**
   - Consolidated duplicate `scalp_groom.py` math into `python/avatar_rig_kit/avatar_rig_kit/hair_card_gen/` + `scripts/hair/`, fixing all 5 audited root causes: genuine 6-lane wispy/flyaway Cycles atlas, shrinkwrap `Scalp_Cap` + baked hairline `COLOR_0.a` fade, natural scalp seating + explicit `hatTuck` & `goggleTuck` morphs, `_proxy_normal -> proxyNormal` aliasing, and `hair_flow`/`hair_depth` + RGB `strandId` wiring.
   - Shipped 6 canonical hairstyles (`hair_swept_part`, `hair_textured_crop`, `hair_feathered_layers`, `hair_bound_knot`, `hair_curly_crown`, `hair_coily_locs`) shared across both bases (`<= 12k` desktop / `<= 6k` mobile tris, `VRMC_springBone` + `VRMC_springBone_limit`).

6. **Starter Unisex Modular Wardrobe & Declarative Cloth-Sim Cloak:**
   - Authored and fitted 8 modular wearables across both bases (`scripts/wardrobe/`): `explorer-survey-cloak` (Desktop-Ultra `openClothSim` XPBD via strictly isolated `@foundry-3d/avatar-face-runtime/cloth` + Standard/Mobile `VRMC_springBone` fallback, `0` cloth bytes on Standard/Mobile), `explorer-tshirt`, `explorer-field-pants`, `explorer-boots`, `explorer-ceramic-suit` (calibrated `Broadcast White`), `explorer-tech-jacket`, `forehead-goggles`, and `explorer-helmet`.

---

## 2. Hard Performance, Geometry, Visual & Privacy Gates

| Metric | Hard Ceiling / Target | Enforcement Mechanism |
| --- | --- | --- |
| **Live GPU Frame Time (`720x900` Portrait & `1440x900` Studio)** | Standard `<= 3.5 ms` avg (`p95 <= 4.0 ms`); Desktop Ultra `<= 4.5 ms` avg (`p95 <= 5.0 ms`) | `THREE.GPUTimer` + `assertFrameTimeBudget` (`visual-qa-harness`) |
| **Live VRAM & Texture Hygiene** | Bust/Studio asset VRAM `<= 22.0 MiB` (`23,068,672 B`); `0` `UASTC_HDR`; `0` duplicate textures; `<= 256 KiB` leak across 10 rapid swaps | `renderer.info.resources` (`vramGate.ts`) + `gltf-asset-pack --verify-only` |
| **Committed Modular Avatar Budgets** | `2` opaque cel / `3` alpha hair-card + `1` `BatchedMesh` rigid + `<= 1` active cloth draw; Split Head `<= 7,000` verts; Mobile dressed `<= 15,000` tris | `avatarCustomizerEngine.ts` + `contracts/check-contracts.mjs` |
| **Skeleton & Cloth Physics** | Base rig `<= 64` joints, total `<= 96` joints, `<= 4` weights/vert; Desktop-Ultra XPBD cloak `<= 1.2 ms/step` CPU (`0` hull penetrations, `0` NaN); `0` cloth bytes on Standard/Mobile | `normalize_humanoid_rig.py`, `openClothSim.test.ts` |
| **Deformation, Hair & Privacy** | `0` inverted armpit tris, `0` BVH garment poke-through, `< 2 mm` foot grounding, `0` private-root leaks into public catalog/release | `armpit_qa.py`, `wearable_bvh_qa.py`, `contracts/check-contracts.mjs`, `scripts/release-tag.mjs` |

---

## 3. Validation Summary (Waves 0 to 4)

- **Wave 0 (Multi-Root Registry & Debt Cleanup):** Shipped `FOUNDRY_ASSETS_DIRS` + `.foundry-assets.local.json` + fail-closed public privacy boundary, extended `AvatarRecipe` 1.0.0 schema, added `landmarks.json` vertex-count parity checks, deleted legacy `pis_weights.py::_canonical_body()` / Mixamo/MPFB2 tables / `bakeAvatarToTwoDrawCalls`, and eliminated `muscle`/`weight` bone+F3DT double-dipping.
- **Wave 1 (Modular Bases & 19-Trait F3DT):** Shipped `protagonist-masculine` and `protagonist-feminine` (`64` base joints, `0` inverted armpit tris, `<= 4.69 mm` max crater, sculpted `head_nrm` `>= 10.28/255`, `15,000`-tri mobile / `25,464`-tri desktop LODs), `armpit_qa.py`, `scalp_cap_baker.py`, `garment_fitter.py`, and `modular-19` F3DT (`0` penetrations across 4.2M modular face x ARKit-52 combinations).
- **Wave 2 (Shared Realistic Face Stack & 6 Hairstyles):** Shipped `skinShadingNodes.ts`, `PoseCorrectNormalsUpdater` on Explorer `Head`, shared `bases/shared/` KTX2 maps (`head_cosmetic_decal`, `head_micro_pore`, `head_wrinkle`), unified `hair_card_gen/` + `scripts/hair/`, and all 6 canonical hairstyles (`11,999` desktop / `5,999` mobile tris, `hatTuck + goggleTuck`).
- **Wave 3 (Unisex Wardrobe & Declarative Cloth):** Shipped all 8 fitted wearables (`12/12` mobile dressed outfits `<= 14,964 / 15,000` tris, `0` BVH intersections, uniform Commit Bake UASTC parity) and strictly isolated `@foundry-3d/avatar-face-runtime/cloth` (`0.227 ms` mean / `0.314 ms` peak XPBD CPU on 256-vert welded `Cloak_Panel`; `0` cloth bytes on Standard/Mobile).
- **Wave 4 (TRAA Cleanup, Skin Tuning & Final QA):** Fixed `_reprojection._previousDepthRenderTarget` cleanup in `portraitPostPass.ts` (`0.00 KiB` repeat-toggle leak), tuned melanin-calibrated lip/freckle/scar shading in `skinShadingNodes.ts`, retired legacy `protagonist-human`, and verified `0 P0`, `0 P1` across portrait (`0.254-0.950 ms`), Studio (`0.920-1.142 ms`), and Ultra XPBD cloak (`0.278 ms` avg, `0` NaN) Metal-3 WebGPU benchmarks.
