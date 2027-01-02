# Foundry 3D

Shared TypeScript and Python SDK for VRM 1.0 + `KHR_character` humanoid rigging, motion retargeting, facial mocap, Three.js `r188` WebGPU avatar and portrait rendering, glTF/KTX2 asset packing, visual QA, opt-in XPBD cloth simulation, and privacy-guarded compute offload.

Built to power WebGPU 3D applications including [GLASSDOME ZERO](https://github.com/sergkhl/glassdome-zero).

## Packages

### TypeScript (`pnpm` workspace, Node 26 LTS, TypeScript `7.1.2`, Three.js `0.188.0`)

- [`packages/avatar-face-runtime`](packages/avatar-face-runtime) (`@foundry-3d/avatar-face-runtime`): Subpath exports (`"."`, `"./recipe"`, `"./portrait"`, `"./cloth"`, `"./cloth-config"`, `"./driver"`, `"./speech"`). Canonical `ARKIT_NAMES`, `AudioFaceDsp`, `NeuralFaceClient`, `TutorFaceDriver`, pure-TS `VRMC_node_constraint` + `VRMC_springBone` / `VRMC_springBone_limit` solver (PBR-first, no MToon), `AvatarProportionSolver`, `F3DT` static trait CPU Commit Bake (`traitBasis.ts`), `.cage.bin` garment reprojection, `RigidSocketBatch` (`BatchedMesh`), `LOD.transition` + `lodDither` (`avatarLod.ts`), dual-mode `stylized-pbr` / `cel` TSL `AvatarMaterial`, `AvatarVisorMaterial`, MIT `mesh-2-hair` TSL `AvatarHairMaterial`, photorealistic `RealisticSkinMaterial` / `RealisticEyeMaterial` / `RealisticOralMaterial`, shared `./portrait` studio rig, data-driven bust binder, pose-correct normal/tangent updater, uniform-driven 1-draw GPU `MicroStrandRibbons`, and lazy opt-in Desktop-Ultra `./cloth` XPBD `OpenClothSim` + 26-DOP `buildBoneConvexHulls`.
- [`packages/avatar-mocap-sdk`](packages/avatar-mocap-sdk) (`@foundry-3d/avatar-mocap-sdk`): Canonical `UnifiedFaceFrame` (`OpenXR-63 Core -> ARKit-52`), MediaPipe web adapter, and iPhone TrueDepth UDP (`21412`) bridge client.
- [`packages/gltf-asset-pack`](packages/gltf-asset-pack) (`@foundry-3d/gltf-asset-pack`): `@gltf-transform` KTX2 packer (`ETC1S` sRGB + `UASTC` linear, hard-rejecting `UASTC_HDR`), `EXT_meshopt_compression`, static animation channel pruner, dual `VRMC_vrm` + `KHR_character` extension index remapper, `assetLibrary.ts` SHA-256 catalog resolver, and `--verify-only` profiles (`game-etc1s-uastc`, `studio-uastc-lossless`, `demo-webp-exp`, `--require-rigid-socket`, `--require-hat-tuck-morph`).
- [`packages/webgpu-kit`](packages/webgpu-kit) (`@foundry-3d/webgpu-kit`): Subpath exports (`"."`, `"./gpu-trouble"`, `"./safari-compile"`). Safari WebGPU compile stabilization (`quickYields`, `compileFor`, `GpuDone`), canonical `GPU_TROUBLE_PATTERN` tracker, decoupled `createForwardScenePass`, dual-mode hair quality (`resolveHairAlphaMode`, `createDesktopUltraTraaNode`), and Desktop Ultra `createRimDepthTransmissionPass` (`depth32float`).
- [`packages/visual-qa-harness`](packages/visual-qa-harness) (`@foundry-3d/visual-qa-harness`): Subpath exports (`"."`, browser-safe `"./vram-gate"`). Worktree-hashed Playwright ports (`5300..5899`), macOS sandbox and Metal WebGPU preflight probes, cached Chromium discovery, frame-synced `.mp4` `videoCapture.ts`, `THREE.GPUTimer` + `renderer.info.resources` live VRAM / duplicate-texture gates (`vramGate.ts`), and `sharp` contact-sheet / subtle-highlight before-after comparison plate composition.

### Python (`uv` workspace, Python 3.12+, Blender 5.3+ headless)

- [`python/avatar_rig_kit`](python/avatar_rig_kit): `normalize_humanoid_rig.py` (VRM 1.0 + `KHR_character`), `pis_weights.py`, `trait_basis.py`, `face3d_clean.py`, `face_rig3d.py`, semantic vertex-group `face3d_ink.py`, `face3d_qa.py`, `.cage.bin` garment fitter (`cage_baker.py`, `wearable_bvh_qa.py`), `asset_library.py` / `sync_shared_assets.py`, `bust_baker.py`, shared `study_motion.py`, and `hair_card_gen/` (`curves_groom.py`, `atlas_baker.py`, `scalp_groom.py`).
- [`python/avatar_portrait_gnm`](python/avatar_portrait_gnm): Dedicated offline photorealistic GNM talking-head bust baker (`gnm_head_bust_baker.py`, `portrait_skin.py`, `portrait_face.py`, declarative `subject_config.py`).
- [`python/avatar_motion_rig`](python/avatar_motion_rig): `ControlRig` on canonical VRM-Core (per-digit finger controls, zero legacy `mixamorig:` aliases), `locomotion.py`, `protagonist_clips.py`, `soma_to_control_rig.py`, `anim_rig_qa.py`, and `AvatarClipNPZ v1` I/O.
- [`python/avatar_mocap_py`](python/avatar_mocap_py): `UnifiedFaceFrame` Python codec, MediaPipe adapter, iPhone UDP bridge, and strictly local `google/gnm` `3.0.0` reference-video extractor (`privacyZone: "local_only"`).
- [`python/compute_fabric`](python/compute_fabric): FastAPI offload service (`COMPUTE_ENDPOINT`) with a 2-lane 16 GB RAM governor, built-in pure-NumPy `DeterministicAudioA2F` (plus optional user-supplied ONNX audio-to-face streaming), and HTTP 403 biometric privacy guard.

## Quick Verification

```sh
pnpm install && uv sync --all-packages
pnpm contracts:check
pnpm -r run build && pnpm -r run typecheck && pnpm -r run test
uv run ruff check python && uv run pytest python -q
```

Tests that require optional local binaries (`toktx`, `ffmpeg` with `libx264`, Blender, or git-ignored asset caches) skip cleanly on a fresh checkout. Run `pnpm test:perf` serially to enforce strict local CPU microbenchmark budgets.

## Documentation & Contracts

- [Architecture & Invariants](docs/ARCHITECTURE.md)
- [Tripo H3.5 + Smart Mesh P2.0 Asset Pipeline](docs/TRIPO_ASSET_PIPELINE.md)
- [Contracts](contracts/) (`arkit52.json`, `unified-face-frame.schema.json`, `humanoid-rig-v1.schema.json`, `avatar-recipe.schema.json`, `shared-asset-library.schema.json`, `tutor-bust.schema.json`, `avatar-clip-npz-v1.md`) - strict single-version `1.0.0` with `ajv` Draft 2020-12 checks
- [Shared Asset Library Metadata](assets-library/README.md) ([catalog.json](assets-library/catalog.json))
- [ADRs](docs/adr/) (`0001` VRM-Core, `0002` UnifiedFaceFrame & GNM, `0003` ComputeFabric & Privacy)
- Release tags (`v0.2.0`+): cut with `node scripts/release-tag.mjs <tag>` (builds `packages/*/dist/` onto the immutable tag commit while keeping `main` clean).

## License

MIT License. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md) for third-party component attributions.
