# Tripo H3.5 + Smart Mesh P2.0 Asset Pipeline

Canonical authoring guide for sourcing sculptural 3D wearables and hero props via the connected `tripo` MCP (`tripo-studio-mcp`) into Foundry 3D's reproducible headless Blender 5.3 and Three.js `r188` WebGPU (`glTF`/`KTX2`/`meshopt`) pipeline.

## 1. Boundary: `$0` Blender 5.3 vs. Contact-Sheet-Gated Tripo MCP

Keep strict-contract, topology-critical, and architectural geometry in deterministic `$0` Blender 5.3 Python scripts:
- Canonical modular humanoid bases (`protagonist-masculine`, `protagonist-feminine`), split ARKit-52 `Head` meshes, and `F3DT` static trait sculpt bases ([scripts/protagonist/README.md](../scripts/protagonist/README.md)).
- Hair grooms: unified Blender 5.3 Hair Curves + 6-lane Cycles alpha-card atlases with `hatTuck`/`goggleTuck` and `VRMC_springBone` ([scripts/hair/README.md](../scripts/hair/README.md)) - never use solid Smart Mesh hair.
- Cloth-sim panels (`openClothSim` Desktop-Ultra XPBD meshes such as `explorer-survey-cloak` `Cloak_Panel`, `240 to 280` verts) and clean low-complexity garments (`explorer-tshirt`).
- Bounded architectural stage shells (25-gate `stage-shell.v1.json` contract).

Use contact-sheet-gated Tripo MCP selectively for high-detail sculptural or organic geometry where hand-coded `bmesh` burns agent context or looks overly procedural:
- Sculptural scene hero props (`prop_gnarled_olive_tree`, `prop_brass_astrolabe_orrery`, `prop_brass_armillary_balance`).
- Sculpted modular wearables (`explorer-ceramic-suit`, `explorer-boots`, `explorer-field-pants`) when a `$0` Blender pass is flagged by cross-family visual QA as too procedural or flat.
- Future bespoke non-customizable props, gear packs, or companion assets.

## 2. Stage-by-Stage Pipeline

1. **Part-First Reference Splitting & Contact-Sheet Gate (Mandatory):**
   - Split multi-part concepts before 3D generation (via isolated orthographic `NB3 2K` turnarounds, `tripo_split_image`, or `tripo_generate_multiview_images`) so each part gets its own polygon and texture budget.
   - Use multi-view inputs (`front` + `left`/`right`/`back` via `tripo_multiview_to_model`) whenever back or side silhouettes matter.
   - Present the visual turnaround contact sheet and reference credit estimate for explicit approval before submitting any paid Tripo task.

2. **Untextured H3.5 Geometry Pass (`texture: false`):**
   - Generate with `family: "hd"`, `model_version: "v3.5-20261108"`, and **`texture: false`** (omit `pbr`, `texture_quality`, `texture_mode`, `delight`).
   - H3.5 outputs **triangles only**; skipping textures up front avoids paying for maps that quad retopology and UV unwrapping invalidate.
   - Choose `geometry_quality` per surface type:
     - `"standard"` ("Ultra Mesh Quality off") for smooth stylized or ceramic surfaces (for example, `explorer-ceramic-suit` armor plates) where fine surface noise fights stylized shading.
     - `"detailed"` ("Ultra Mesh Quality on", +15 reference credits) for fabric folds, leather straps, bark, and ornate metalwork (`explorer-boots`, `explorer-field-pants`, sculptural hero props).

3. **Mandatory Untextured H3.5 Inspection Checkpoint & Retry Cap:**
   - Inspect the untextured H3.5 output before paying for retopology or textures.
   - Cap paid retries at **1 user-approved regeneration per part**.
   - If thin nested mechanical geometry (such as concentric brass hoops on `prop_brass_astrolabe_orrery` or `prop_brass_armillary_balance`) fuses or pinches under retopology, fall back to a hybrid asset: `$0` Blender 5.3 procedural rings/hardware paired with the Tripo sculpted core/base.

4. **Quad Retopology (`tripo_smart_low_poly_model`, Smart Mesh P2.0):**
   - Run `tripo_smart_low_poly_model` with `model_version: "P-v4.0-20261209"`, `quad: true`, `do_bake: false`, and an asset-appropriate `face_limit` (up to `25,000` quads).
   - **Symmetrical wearables and props:** Keep `smart_uv: false`, download the untextured quad `.glb` into `assets-sources/`, run `$0` headless Blender 5.3 X-symmetry cleanup and clean UV unwrapping, then round-trip back into Tripo via `tripo_create_model_upload_grant` + `tripo_import_model(use_original_uv=true, skip_normalization=true)` (`0` credits).
   - **Asymmetric organic props** (such as `prop_gnarled_olive_tree` trunk): Enable `smart_uv: true` (+20 reference credits on Pro/Advanced/Max) or unwrap in `$0` headless Blender if on Starter.

5. **Single-Pass Delighted PBR Texturing (No Substance Painter):**
   - Run `tripo_texture_model` with **`delight: true`** (using the approved multi-view references) followed by `tripo_generate_pbr`.
   - Do **not** spend credits on a second `delight: false` pass by default, and do not depend on manual Substance Painter steps.
   - Bake stylized AO/cavity enhancement headlessly in Blender Cycles (`$0` credits).
   - On **recolorable tint-masked wearables**, strictly never overlay a `delight: false` lit pass (to prevent directional shadow and `Broadcast White` tint drift). On **fixed-palette non-recolorable props or NPCs**, an optional headless Blender/Python micro-overlay of a `delight: false` pass is permitted only if cross-family visual QA flags the asset as flat.

6. **Headless Blender 5.3 Conditioning, Fitting & Packing:**
   - Treat `tripo` MCP strictly as an upstream source generator landing approved raw `.glb` files under `assets-sources/`.
   - Keep all downstream conditioning reproducible as headless Blender 5.3 Python scripts (never rely on one-off interactive Blender MCP scene state, and do not use `hullyeah` on hero props so multi-material PBR and `emissiveFactor` stay intact):
     - **Wearables:** `avatar_rig_kit.garment_fitter` (`Data Transfer` `POLYINTERP_NEAREST` weights + boundary custom normals + `<= 4` influences) + `cage_baker.py` (per-base `.cage.bin` + `.delete.json`) + `wearable_bvh_qa.py` (`0` poke-through across both bases, sculpt extremes, and locomotion) + 4-channel linear-UASTC tint mask (`R=suitPrimaryHex`, `G=suitSecondaryHex` / `Broadcast White`, `B=suitAccentHex`, `A=metalTrimHex`).
     - **Hero props:** Headless Blender non-manifold/speck cleanup, `foliage_cards` canopy attachment where botanical, Cycles AO/ORM refinement, and `KHR_materials_variants` (`brass_gold`, `sage_teal`, `copper_amber`, `cobalt_slate`).
     - **Packing & QA:** `@foundry-3d/gltf-asset-pack` (`ETC1S` sRGB color, `UASTC` linear normal/ORM/tint, `0` `UASTC_HDR`, `EXT_meshopt_compression`), desktop/mobile LOD budgets, deterministic geometry/contract gates, and cross-family outer visual QA.

## 3. Per-Asset Part Split & Quality Defaults

| Asset | Sourcing Mode | Part Split & Symmetry | `geometry_quality` | UV / Texture Path |
| --- | --- | --- | --- | --- |
| `explorer-survey-cloak` | `$0` Blender 5.3 only | `Cloak_Yoke` + `240 to 280`-vert `Cloak_Panel` | N/A | Headless Blender PBR + 4-ch tint mask |
| `explorer-tshirt` | `$0` Blender 5.3 only | Single symmetrical top | N/A | Headless Blender PBR + 4-ch tint mask |
| `explorer-boots` | `$0` Blender first; Tripo only on QA escalation | 1 single hero boot -> mirror L/R in Blender | `detailed` | Blender symmetry/UV -> `tripo_import_model(use_original_uv=true)` -> `delight=true` PBR + Blender tint/AO |
| `explorer-field-pants` | `$0` Blender first; Tripo only on QA escalation | Symmetrical trousers in Tripo + `$0` Blender asymmetrical belt/canister | `detailed` | Blender symmetry/UV -> `tripo_import_model(use_original_uv=true)` -> `delight=true` PBR + Blender tint/AO |
| `explorer-ceramic-suit` | `$0` Blender first; Tripo only on QA escalation | 1 full-suit 3-view turnaround -> X-symmetrize + sharpen seams in Blender | `standard` | Blender symmetry/UV -> `tripo_import_model(use_original_uv=true)` -> `delight=true` PBR + Blender `Broadcast White` Channel G tint/AO |
| `prop_gnarled_olive_tree` | Contact-sheet-gated Tripo trunk + `$0` Blender `foliage_cards` | Asymmetric organic trunk + separate alpha-masked leaf canopy | `detailed` | `P2.0` + `smart_uv=true` (Pro+) or Blender UV -> `delight=true` PBR + Cycles AO + `KHR_materials_variants` |
| `prop_brass_astrolabe_orrery`, `prop_brass_armillary_balance` | Contact-sheet-gated Tripo (hybrid `$0` Blender rings if P2.0 merges hoops) | Symmetrical prop; separate procedural rings if needed | `detailed` | Blender symmetry/UV -> `tripo_import_model(use_original_uv=true)` -> `delight=true` PBR + Cycles AO + `KHR_materials_variants` |
