# Foundry 3D Architecture & Invariants

Architectural reference for Foundry 3D and its downstream WebGPU/Blender applications. Policy decisions live in [docs/adr/](adr/) and machine-checked schemas live in [contracts/](../contracts/).

## 1. Humanoid Rig & Motion (`ADR 0001`)

- **Canonical Skeleton (`humanoid-rig-v1`):** Ground `root` at `(0, 0, 0)` plus 54 `VRMC_vrm` humanoid bones normalized to a zero-roll world-aligned T-pose (glTF Y-up, `+Z`-forward, `rotation = [0, 0, 0, 1]`, recomputed inverse bind matrices). Legacy `mixamorig:*` aliases are strictly rejected in `avatar_motion_rig`.
- **Procedural Twist & Secondary Physics:** 4 `VRMC_node_constraint` arm roll-twist bones (`left/rightUpperArmTwist`, `left/rightLowerArmTwist`) synthesized in NumPy (`<= 4` bone weights/vert) and `VRMC_springBone` chains with sphere/capsule colliders (`<= 96` total skin joints). Rigid mounts (`Socket_*`) stay outside `skin.joints`.
- **PBR-First Runtime (No MToon):** `@foundry-3d/avatar-face-runtime` runs a pure-TS `VRMC_node_constraint` + `VRMC_springBone` solver supporting both real-time 60-90 Hz playback and deterministic frame scrubbing.
- **Unified Motion Format:** Locomotion and performance clips use `AvatarClipNPZ v1` (`contracts/avatar-clip-npz-v1.md`), authored via `avatar_motion_rig` (`ControlRig`, `locomotion.py`, `soma_to_control_rig.py`).

## 2. 3D Facial Pipeline, Hair & Modular Avatar Customizer

- **Split-Head ARKit-52 Morphs:** Speaking/hero characters isolate a `<= 7,000`-vertex Head mesh carrying 52 sparse ARKit morph targets (`<= 5.8 MiB` RGBA32F VRAM; hard cap `<= 7.5 MiB`). Background/crowd NPCs use `face_kind = "baked"` (0 morphs).
- **Modular Wearables & Proportions:**
  - *Contract (`contracts/avatar-recipe.schema.json` v`1.1.0`):* Backward-compatible with `1.0.0` via `migrateAvatarRecipe()`, supporting optional `proportions.bodyBones` (`shoulderWidth`, `waistWidth`, `hipWidth`, `torsoLength`, `legLength`, `armLength`, `limbThickness`) alongside signed `[-1, 1]` face controls (`jawWidth`, `noseBridge`, `browHeight`).
  - *Runtime Per-Bone Solver (`AvatarProportionSolver`):* Uses child local rest-position offsets for lengths, automatic `hips.position.y` foot grounding (`< 2 mm` drift), `strideLengthScale` output for slide-free locomotion sync, inverse-parent-compensated bone thickness scaling, and `VrmCoreSolver` / hair-optics refresh.
  - *Swap Live & Bake on Commit:* Shared `THREE.Skeleton`, `.cage.bin` barycentric garment transfer + delete groups + linear-UASTC 4-channel Tint/ID masks, TSL 32-region `maskNode` (`_REGION_ID` stored as WebGPU-legal `SCALAR/5125` `uint32`), and uniform-tier `THREE.CompressedArrayTexture` partial layer uploads (`2` draw calls/avatar) with hidden body triangles physically pruned.
- **Canonical Shared Asset Library (`assets-library/` + `contracts/shared-asset-library.schema.json`):**
  - Tracked `assets-library/catalog.json` SHA-256 manifests (`bases/`, `wearables/`, `tutors/`), resolved via `FOUNDRY_ASSETS_DIR` in `avatar_rig_kit/asset_library.py` and `@foundry-3d/gltf-asset-pack` `assetLibrary.ts`. Heavy binary payloads remain git-ignored locally.
- **Shared Talking-Head Bust Pipeline (`contracts/tutor-bust.schema.json` & `@foundry-3d/avatar-face-runtime/portrait`):**
  - *Shared Portrait Runtime:* Consolidates 3-point studio lighting/PMREM/framing (`portraitStudioRig.ts`), material binding & zero-delta morph VRAM reclaim (`portraitBustBinder.ts`), runtime `POSITION`-only normal/tangent updates (`poseCorrectNormals.ts`, `< 0.5 ms`), Three r187 morph-aware TRAA velocity fix, and 1-draw-call batched GPU `MicroStrandRibbons` (`256` Standard / `1,024` Ultra ribbons, `0` extra morph vertices).
  - *Bust Budgets:* Single self-contained `<= 6.0 MB` GLB, `<= 22.0 MB` static scene VRAM, `<= 7,000` Head verts, `<= 5.8 MiB` raw / `<= 4.5 MiB` active morph VRAM, `<= 96` skin joints, and `0` `UASTC_HDR`.
  - *Photorealistic Human Look-Dev (`gnm_head_bust_baker.py`, `portrait_skin.py`, `portrait_face.py`, `hair_card_gen/{curves_groom,atlas_baker}.py`):* Strictly local `google/gnm` v4 multi-view fit (`privacyZone: "local_only"`), Blender 5.3+ native Hair Curves (CC0 `procedural_hair_node_assets.blend`) with coverage-preserving mipmapped atlases and `VRMC_springBone` shoulder-drape chains, ray-cast geometric thickness, `64x64` pre-integrated RGB curvature skin LUT + dual-normal split, Desktop Ultra `512x512` `depth32float` rim-depth transmission (`@foundry-3d/webgpu-kit`), correlated RNM micro-pore tile, `128x128` ARKit wrinkle tile, lid-position eye occlusion + curved tearline meniscus + `RealisticOralMaterial`.
- **Dual-Mode Hair Quality (`AvatarHairMaterial` + `resolveHairAlphaMode`):**
  - *Hybrid Hair Cards:* Defaults to **B1 (`mask`, `alphaHash: false`, cutoff `0.38..0.45`, optional `alphaToCoverage` on MSAA Standard)** for real-time Standard Desktop & Mobile with zero TRAA overhead; switches to **B2 (`alphaHash: true`, cutoff `0`)** for opt-in Desktop Ultra with `createDesktopUltraTraaNode` (`velocity` MRT + AMD RCAS `denoise: true`) or offline 16spp film renders.
  - *Cel Anime / Ultra-Light Fallback:* Opaque sculpted hair (`uCelStrength = 1.0`) with semantic `_INK` outlines stays `opaque`.

### 3-Tier Wearable Fabric Deformation Seam

- **Tier 0 - Static Body-Proportion Fit (Active):** `.cage.bin` barycentric transfer + delete groups (`avatar_rig_kit/cage_baker.py`, `avatar-face-runtime/src/cage.ts`) handle bind-space fit across body sliders at `0` runtime cost.
- **Tier 1 - Real-Time Browser / Mobile / XR Dynamic Cloth:** Active via `VRMC_springBone` secondary chains + sphere/capsule colliders (`VrmCoreSolver`, within `<= 96` skin joints and 2-draw-call budgets).
- **Tier 2 - Optional Offline Multi-Layer Cloth Simulation:** Keep loose sim-eligible panels separable by material/region or pin-weight before Bake-on-Commit merges fitted static wearables; maintain clean manifold/welded source topology; never keyframe `VRMC_springBone` chains in `AvatarClipNPZ v1`.

## 3. Facial Mocap & 3-Tier `ComputeFabric` (`ADR 0002`, `ADR 0003`)

- **`UnifiedFaceFrame` (`contracts/unified-face-frame.schema.json`):** OpenXR-63 core + 5 tongue scalars + decoupled binocular gaze + head pose + stylized extras (`earTwitch*`, `earFlatten`, `tailWag*`), projecting losslessly to ARKit-52 (`contracts/arkit52.json`).
- **Biometric Privacy Boundary:** `google/gnm` reference-video extraction, MediaPipe (`sandbox-exec` deny-network on macOS), and iPhone TrueDepth UDP (`21412`) run strictly in `privacyZone: "local_only"`. `compute_fabric` returns **HTTP 403** for any `sensitivity: "biometric_private"` request on non-local endpoints.
- **Offload Topology (`COMPUTE_ENDPOINT`):**
  - `local_only`: Local daemon on `127.0.0.1:8790` with a 2-lane 16 GB RAM governor (Lane 1 always-warm SIMD CPU `< 400 MiB`; Lane 2 exclusive GPU/Blender semaphore `= 1`).
  - `vps_self_hosted`: Self-hosted CPU sidecar running built-in pure-NumPy `DeterministicAudioA2F` (or optional user-supplied ONNX audio-to-face weights via `CPUExecutionProvider`, streaming `1.56 to 3.12 KB/s` quantized `Uint8Array[52]`) and CPU avatar finalize bakes.

## 4. Asset Packing & XR-Ready Invariants

- **glTF Packing (`@foundry-3d/gltf-asset-pack`):** KTX2 `ETC1S` for sRGB color maps, `UASTC` for linear normal/ORM/TintMask maps, hard rejection of `UASTC_HDR`, `EXT_meshopt_compression`, static animation channel pruning, and VRM extension index remapping.
- **7 Portable XR-Ready Invariants:** (1) Split Head `<= 7k` verts / `<= 5.8 MiB` morph VRAM, (2) 2-draw-call Bake-on-Commit + pruned hidden body tris, (3) `<= 4` bone weights/vert + `lowerArmTwist`, (4) KTX2 ETC1S/UASTC only (no `UASTC_HDR`), (5) `UnifiedFaceFrame` OpenXR-63 core, (6) decoupled `createForwardScenePass` before post-processing, (7) server-streamed or deterministic DSP audio-to-face.
